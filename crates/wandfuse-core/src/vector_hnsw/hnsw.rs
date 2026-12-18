//! Multi-layer flat-arena HNSW with deterministic level assignment, Algorithm 4 heuristic
//! neighbor selection, O(1)-reset visited stamp table, and Anytime SLA `ef_eff` governance.
//!
//! Reference: Malkov & Yashunin (IEEE TPAMI 2020).

use crate::anytime::AnytimeController;
use crate::vector_hnsw::quantize::{
    PreparedQuery, QuantMode, QuantizedVectorStore, VectorMemoryStats,
};
use crate::SplitMix64;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Hyperparameters for deterministic multi-layer HNSW construction & search.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct HnswConfig {
    pub m: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    pub seed: u64,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 64,
            ef_search: 200,
            seed: 42,
        }
    }
}

/// Statistics emitted per HNSW search call.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HnswSearchStats {
    pub distance_evals: u64,
    pub hops: u64,
    pub rescore_evals: u64,
    #[serde(default)]
    pub ef_base: usize,
    pub ef_eff_final: usize,
}

/// Candidate ordered with HIGHEST similarity at top of BinaryHeap (for candidate exploration).
#[derive(Debug, Clone, Copy)]
struct MaxCand {
    sim: f32,
    id: u32,
}

impl PartialEq for MaxCand {
    fn eq(&self, other: &Self) -> bool {
        self.sim.to_bits() == other.sim.to_bits() && self.id == other.id
    }
}
impl Eq for MaxCand {}
impl PartialOrd for MaxCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MaxCand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sim
            .total_cmp(&other.sim)
            .then_with(|| other.id.cmp(&self.id))
    }
}

/// Result ordered with LOWEST similarity at top of BinaryHeap (min-heap for pruning worst result).
#[derive(Debug, Clone, Copy)]
struct MinCand {
    sim: f32,
    id: u32,
}

impl PartialEq for MinCand {
    fn eq(&self, other: &Self) -> bool {
        self.sim.to_bits() == other.sim.to_bits() && self.id == other.id
    }
}
impl Eq for MinCand {}
impl PartialOrd for MinCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MinCand {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .sim
            .total_cmp(&self.sim)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Reusable O(1)-reset visited generation stamp table + heaps for zero-alloc search.
#[derive(Debug, Clone, Default)]
pub struct HnswSearchScratch {
    visited_stamp: Vec<u32>,
    stamp: u32,
    candidates: BinaryHeap<MaxCand>,
    results: BinaryHeap<MinCand>,
}

impl HnswSearchScratch {
    pub fn new(num_nodes: usize) -> Self {
        Self {
            visited_stamp: vec![0; num_nodes],
            stamp: 0,
            candidates: BinaryHeap::with_capacity(256),
            results: BinaryHeap::with_capacity(256),
        }
    }

    fn reset(&mut self, num_nodes: usize) -> u32 {
        if self.visited_stamp.len() < num_nodes {
            self.visited_stamp.resize(num_nodes, 0);
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.visited_stamp.fill(0);
            self.stamp = 1;
        }
        self.candidates.clear();
        self.results.clear();
        self.stamp
    }
}

/// Flat-arena multi-layer HNSW index over a quantized vector store (`FP32`, `SQ8`, or `BQ1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HnswIndex {
    pub config: HnswConfig,
    pub store: QuantizedVectorStore,
    pub entry_point: Option<u32>,
    pub max_level: usize,
    pub m_max: usize,
    pub m_max0: usize,
    /// Per-node assigned maximum layer (`0..=max_level`).
    pub node_levels: Vec<u8>,
    /// Flat contiguous layer-0 neighbor arena (`num_nodes * m_max0`).
    pub layer0_neighbors: Vec<u32>,
    /// Active neighbor count in layer 0 per node (`0..=m_max0`).
    pub layer0_len: Vec<u8>,
    /// Compact flat storage for upper layers (`level >= 1`).
    /// For node `id` with `level >= 1`, `upper_node_base[id]` gives the starting slot in
    /// `upper_neighbors` / `upper_len` (each upper layer `1..=node_levels[id]` occupies `m_max` slots).
    pub upper_node_base: Vec<u32>,
    pub upper_neighbors: Vec<u32>,
    pub upper_len: Vec<u8>,
}

impl HnswIndex {
    /// Deterministically build an HNSW index from flat row-major raw vectors.
    pub fn build(raw_vectors: &[f32], dim: usize, mode: QuantMode, config: HnswConfig) -> Self {
        let store = QuantizedVectorStore::from_raw_vectors(raw_vectors, dim, mode);
        Self::build_from_store(store, config)
    }

    /// Deterministically build an HNSW index over an already-quantized vector store.
    pub fn build_from_store(store: QuantizedVectorStore, config: HnswConfig) -> Self {
        let num_nodes = store.num_vectors();
        let m_max = config.m.max(4);
        let m_max0 = (m_max * 2).min(255);
        let ml = 1.0 / (m_max as f64).ln();

        // Pre-assign deterministic levels for all nodes so upper-layer arena can be flat-allocated
        let mut node_levels = Vec::with_capacity(num_nodes);
        let mut upper_node_base = vec![u32::MAX; num_nodes];
        let mut total_upper_slots = 0usize;
        let mut global_max_level = 0usize;

        for (doc_id, upper_slot) in upper_node_base.iter_mut().enumerate().take(num_nodes) {
            let mut rng = SplitMix64::new(
                config.seed ^ ((doc_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let u = rng.next_f64_open01();
            let lvl = ((-u.ln() * ml).floor() as usize).min(16);
            node_levels.push(lvl as u8);
            if lvl > global_max_level {
                global_max_level = lvl;
            }
            if lvl > 0 {
                *upper_slot = total_upper_slots as u32;
                total_upper_slots += lvl;
            }
        }

        let mut index = Self {
            config,
            store,
            entry_point: None,
            max_level: 0,
            m_max,
            m_max0,
            node_levels,
            layer0_neighbors: vec![0u32; num_nodes * m_max0],
            layer0_len: vec![0u8; num_nodes],
            upper_node_base,
            upper_neighbors: vec![0u32; total_upper_slots * m_max],
            upper_len: vec![0u8; total_upper_slots],
        };

        let mut scratch = HnswSearchScratch::new(num_nodes);
        for node_id in 0..num_nodes {
            index.insert_node(node_id as u32, &mut scratch);
        }
        index
    }

    /// Approximate total RAM footprint (vectors + HNSW flat neighbor arena).
    pub fn graph_memory_bytes(&self) -> usize {
        self.node_levels.len()
            + self.layer0_neighbors.len() * std::mem::size_of::<u32>()
            + self.layer0_len.len()
            + self.upper_node_base.len() * std::mem::size_of::<u32>()
            + self.upper_neighbors.len() * std::mem::size_of::<u32>()
            + self.upper_len.len()
    }

    pub fn vector_memory_stats(&self) -> VectorMemoryStats {
        self.store.memory_stats()
    }

    #[inline]
    fn neighbors_slice(&self, node: u32, level: usize) -> &[u32] {
        let id = node as usize;
        if level == 0 {
            let len = self.layer0_len[id] as usize;
            let start = id * self.m_max0;
            &self.layer0_neighbors[start..start + len]
        } else {
            let base = self.upper_node_base[id];
            if base == u32::MAX || level > self.node_levels[id] as usize {
                return &[];
            }
            let slot = (base as usize) + (level - 1);
            let len = self.upper_len[slot] as usize;
            let start = slot * self.m_max;
            &self.upper_neighbors[start..start + len]
        }
    }

    fn set_neighbors(&mut self, node: u32, level: usize, new_neighbors: &[u32]) {
        let id = node as usize;
        if level == 0 {
            let cap = self.m_max0;
            let len = new_neighbors.len().min(cap);
            let start = id * cap;
            self.layer0_neighbors[start..start + len].copy_from_slice(&new_neighbors[..len]);
            self.layer0_len[id] = len as u8;
        } else {
            let base = self.upper_node_base[id];
            debug_assert!(base != u32::MAX && level <= self.node_levels[id] as usize);
            let slot = (base as usize) + (level - 1);
            let cap = self.m_max;
            let len = new_neighbors.len().min(cap);
            let start = slot * cap;
            self.upper_neighbors[start..start + len].copy_from_slice(&new_neighbors[..len]);
            self.upper_len[slot] = len as u8;
        }
    }

    fn insert_node(&mut self, node: u32, scratch: &mut HnswSearchScratch) {
        let level = self.node_levels[node as usize] as usize;
        let Some(mut curr_ep) = self.entry_point else {
            self.entry_point = Some(node);
            self.max_level = level;
            return;
        };

        let node_pq = self.store.prepare_node_query(node as usize);
        let mut curr_sim = self.store.nav_similarity(&node_pq, curr_ep as usize);
        let top_level = self.max_level;

        // Phase 1: Greedy descent on upper layers above `level`
        if top_level > level {
            for lc in ((level + 1)..=top_level).rev() {
                let mut changed = true;
                while changed {
                    changed = false;
                    for &nb in self.neighbors_slice(curr_ep, lc) {
                        let s = self.store.nav_similarity(&node_pq, nb as usize);
                        if s > curr_sim || (s.to_bits() == curr_sim.to_bits() && nb < curr_ep) {
                            curr_sim = s;
                            curr_ep = nb;
                            changed = true;
                        }
                    }
                }
            }
        }

        // Phase 2: Beam search + heuristic neighbor wiring from `min(level, top_level)` down to 0
        let ef_c = self.config.ef_construction.max(self.m_max0);
        for lc in (0..=level.min(top_level)).rev() {
            let candidates = self.search_layer_build(&node_pq, curr_ep, ef_c, lc, scratch);
            if let Some(&(best_id, _)) = candidates.first() {
                curr_ep = best_id;
            }
            let max_conn = if lc == 0 { self.m_max0 } else { self.m_max };
            let selected = self.select_neighbors_heuristic(&candidates, max_conn);
            self.set_neighbors(node, lc, &selected);

            // Bidirectional links with heuristic pruning if neighbor overflows `max_conn`
            for &nb in &selected {
                let existing = self.neighbors_slice(nb, lc);
                if existing.contains(&node) {
                    continue;
                }
                if existing.len() < max_conn {
                    let mut updated = existing.to_vec();
                    updated.push(node);
                    self.set_neighbors(nb, lc, &updated);
                } else {
                    let nb_pq = self.store.prepare_node_query(nb as usize);
                    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(existing.len() + 1);
                    for &e in existing {
                        cands.push((e, self.store.nav_similarity(&nb_pq, e as usize)));
                    }
                    cands.push((node, self.store.nav_similarity(&nb_pq, node as usize)));
                    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let pruned = self.select_neighbors_heuristic(&cands, max_conn);
                    self.set_neighbors(nb, lc, &pruned);
                }
            }
        }

        if level > self.max_level {
            self.max_level = level;
            self.entry_point = Some(node);
        }
    }

    fn search_layer_build(
        &self,
        node_pq: &PreparedQuery,
        entry: u32,
        ef: usize,
        level: usize,
        scratch: &mut HnswSearchScratch,
    ) -> Vec<(u32, f32)> {
        let stamp = scratch.reset(self.store.num_vectors());
        scratch.visited_stamp[entry as usize] = stamp;
        let entry_sim = self.store.nav_similarity(node_pq, entry as usize);
        scratch.candidates.push(MaxCand {
            sim: entry_sim,
            id: entry,
        });
        scratch.results.push(MinCand {
            sim: entry_sim,
            id: entry,
        });

        while let Some(curr) = scratch.candidates.pop() {
            if let Some(worst) = scratch.results.peek() {
                if curr.sim < worst.sim && scratch.results.len() >= ef {
                    break;
                }
            }
            for &nb in self.neighbors_slice(curr.id, level) {
                let idx = nb as usize;
                if scratch.visited_stamp[idx] == stamp {
                    continue;
                }
                scratch.visited_stamp[idx] = stamp;
                let sim = self.store.nav_similarity(node_pq, idx);
                let accept = scratch.results.len() < ef
                    || scratch.results.peek().is_some_and(|w| {
                        sim > w.sim || (sim.to_bits() == w.sim.to_bits() && nb < w.id)
                    });
                if accept {
                    scratch.candidates.push(MaxCand { sim, id: nb });
                    scratch.results.push(MinCand { sim, id: nb });
                    if scratch.results.len() > ef {
                        scratch.results.pop();
                    }
                }
            }
        }

        let mut out: Vec<(u32, f32)> = scratch.results.drain().map(|c| (c.id, c.sim)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Malkov & Yashunin (2020) Algorithm 4 diversity-preserving neighbor selection.
    fn select_neighbors_heuristic(&self, sorted_cands: &[(u32, f32)], max_m: usize) -> Vec<u32> {
        if sorted_cands.len() <= max_m {
            return sorted_cands.iter().map(|&(id, _)| id).collect();
        }
        let mut selected: Vec<(u32, PreparedQuery)> = Vec::with_capacity(max_m);
        let mut discarded: Vec<u32> = Vec::new();

        for &(cand_id, cand_sim) in sorted_cands {
            if selected.len() >= max_m {
                break;
            }
            // Keep candidate if it is closer to query than to any already-selected neighbor
            let mut diverse = true;
            for (_, sel_pq) in &selected {
                if self.store.nav_similarity(sel_pq, cand_id as usize) > cand_sim {
                    diverse = false;
                    break;
                }
            }
            if diverse {
                selected.push((cand_id, self.store.prepare_node_query(cand_id as usize)));
            } else {
                discarded.push(cand_id);
            }
        }

        // Fill remaining slots from discarded closest candidates to preserve graph connectivity
        let mut out: Vec<u32> = selected.into_iter().map(|(id, _)| id).collect();
        for id in discarded {
            if out.len() >= max_m {
                break;
            }
            out.push(id);
        }
        out
    }

    /// Search HNSW for top-`k` nearest neighbors with Anytime SLA `ef_eff` governance
    /// and automatic BQ1 top-`R` SQ8/FP32 rescoring when configured.
    pub fn search(
        &self,
        raw_query: &[f32],
        k: usize,
        ef_search_override: Option<usize>,
        controller: &mut AnytimeController,
        scratch: &mut HnswSearchScratch,
    ) -> (Vec<(u32, f32)>, HnswSearchStats) {
        let mut stats = HnswSearchStats::default();
        if k == 0 || self.store.num_vectors() == 0 {
            return (Vec::new(), stats);
        }
        let Some(mut curr_ep) = self.entry_point else {
            return (Vec::new(), stats);
        };

        let rescore_factor = self.store.rescore_factor();
        let nav_k = k
            .saturating_mul(rescore_factor)
            .min(self.store.num_vectors());
        let ef_base = ef_search_override
            .unwrap_or(self.config.ef_search)
            .max(nav_k)
            .min(self.store.num_vectors());
        stats.ef_base = ef_base;
        controller.begin_vec(ef_base);

        let pq = self.store.prepare_query(raw_query);
        let mut curr_sim = self.store.nav_similarity(&pq, curr_ep as usize);
        stats.distance_evals += 1;

        // Greedy descent on upper layers `max_level..=1`
        for lc in (1..=self.max_level).rev() {
            let mut changed = true;
            while changed {
                changed = false;
                stats.hops += 1;
                for &nb in self.neighbors_slice(curr_ep, lc) {
                    let s = self.store.nav_similarity(&pq, nb as usize);
                    stats.distance_evals += 1;
                    if s > curr_sim || (s.to_bits() == curr_sim.to_bits() && nb < curr_ep) {
                        curr_sim = s;
                        curr_ep = nb;
                        changed = true;
                    }
                }
            }
        }

        // Layer-0 beam search with Anytime SLA controller
        let stamp = scratch.reset(self.store.num_vectors());
        scratch.visited_stamp[curr_ep as usize] = stamp;
        scratch.candidates.push(MaxCand {
            sim: curr_sim,
            id: curr_ep,
        });
        scratch.results.push(MinCand {
            sim: curr_sim,
            id: curr_ep,
        });

        let mut ef_eff = ef_base;
        while let Some(curr) = scratch.candidates.pop() {
            let (stop, next_ef) = controller.step_vec(k.min(ef_base), ef_base);
            ef_eff = next_ef;
            if stop {
                break;
            }
            while scratch.results.len() > ef_eff {
                scratch.results.pop();
            }
            if let Some(worst) = scratch.results.peek() {
                if curr.sim < worst.sim && scratch.results.len() >= ef_eff {
                    break;
                }
            }
            stats.hops += 1;
            for &nb in self.neighbors_slice(curr.id, 0) {
                let idx = nb as usize;
                if scratch.visited_stamp[idx] == stamp {
                    continue;
                }
                scratch.visited_stamp[idx] = stamp;
                let sim = self.store.nav_similarity(&pq, idx);
                stats.distance_evals += 1;
                let accept = scratch.results.len() < ef_eff
                    || scratch.results.peek().is_some_and(|w| {
                        sim > w.sim || (sim.to_bits() == w.sim.to_bits() && nb < w.id)
                    });
                if accept {
                    scratch.candidates.push(MaxCand { sim, id: nb });
                    scratch.results.push(MinCand { sim, id: nb });
                    if scratch.results.len() > ef_eff {
                        scratch.results.pop();
                    }
                }
            }
        }
        stats.ef_eff_final = ef_eff;

        let mut nav_results: Vec<(u32, f32)> =
            scratch.results.drain().map(|c| (c.id, c.sim)).collect();
        nav_results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // Optional BQ1 top-R asymmetric rescoring
        let results = if rescore_factor > 1 {
            nav_results.truncate(nav_k);
            let mut rescored: Vec<(u32, f32)> = Vec::with_capacity(nav_results.len());
            for (doc_id, nav_score) in nav_results {
                let s = self
                    .store
                    .rescore_similarity(&pq, doc_id as usize, nav_score);
                stats.rescore_evals += 1;
                rescored.push((doc_id, s));
            }
            rescored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            rescored.truncate(k);
            rescored
        } else {
            nav_results.truncate(k);
            nav_results
        };

        (results, stats)
    }

    /// Exact brute-force linear scan over the stored vectors (used as recall oracle in tests).
    pub fn exact_scan(&self, raw_query: &[f32], k: usize) -> Vec<(u32, f32)> {
        if k == 0 || self.store.num_vectors() == 0 {
            return Vec::new();
        }
        let pq: PreparedQuery = self.store.prepare_query(raw_query);
        let mut heap: BinaryHeap<MinCand> = BinaryHeap::with_capacity(k + 1);
        for doc_id in 0..self.store.num_vectors() {
            let nav_s = self.store.nav_similarity(&pq, doc_id);
            let sim = self.store.rescore_similarity(&pq, doc_id, nav_s);
            let id = doc_id as u32;
            if heap.len() < k {
                heap.push(MinCand { sim, id });
            } else if let Some(&worst) = heap.peek() {
                if sim > worst.sim || (sim.to_bits() == worst.sim.to_bits() && id < worst.id) {
                    heap.pop();
                    heap.push(MinCand { sim, id });
                }
            }
        }
        let mut out: Vec<(u32, f32)> = heap.into_iter().map(|c| (c.id, c.sim)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }
}
