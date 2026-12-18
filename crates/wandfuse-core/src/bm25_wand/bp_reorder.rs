//! Pure-Rust Recursive Graph Bisection (BP) DocID Reordering (`#![forbid(unsafe_code)]`).
//!
//! Minimizes the bipartite log-gap compression objective of Dhulipala et al. (KDD 2016)
//! and Mackenzie et al. (SIGIR 2019) deterministically before constructing block-compressed
//! (`B = 128`) postings, simultaneously shrinking delta-varint posting bytes and tightening
//! per-block `block_max_score` bounds for Block-Max WAND / Block-Max MaxScore pruning.

use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Hyperparameters for deterministic Recursive Graph Bisection (BP) docID reordering.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct BpConfig {
    /// Stop recursing when partition size `<= leaf_size` (default = 16).
    pub leaf_size: usize,
    /// Maximum vertex-swap refinement iterations per recursion level (default = 12).
    pub max_iterations: usize,
    /// Minimum document frequency for a term to participate in bisection (default = 2).
    pub min_df: usize,
    /// Maximum fraction of corpus documents a term may appear in during bisection (default = 0.5).
    pub max_df_fraction: f32,
}

impl Default for BpConfig {
    fn default() -> Self {
        Self {
            leaf_size: 16,
            max_iterations: 12,
            min_df: 2,
            max_df_fraction: 0.5,
        }
    }
}

/// Output permutation and objective diagnostics from BP docID reordering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BpReorderResult {
    /// Maps reordered internal `new_doc_id` -> original corpus `old_doc_id`.
    pub new_to_old: Vec<u32>,
    /// Maps original corpus `old_doc_id` -> reordered internal `new_doc_id`.
    pub old_to_new: Vec<u32>,
    /// Empirical sum of `log2(gap)` across all postings before BP reordering.
    pub initial_log_gap_bits: f64,
    /// Empirical sum of `log2(gap)` across all postings after BP reordering.
    pub reordered_log_gap_bits: f64,
    /// Relative log-gap reduction percentage `(initial - reordered) / initial * 100`.
    pub log_gap_reduction_pct: f64,
    /// Wall-clock BP reordering duration in milliseconds.
    pub build_ms: f64,
}

/// Compute a deterministic Recursive Graph Bisection permutation over `num_docs` documents
/// given per-term sorted posting slices (`term_postings[t]` holds sorted `old_doc_id`s).
pub fn compute_bp_reordering(
    num_docs: usize,
    term_postings: &[Vec<(u32, u32)>],
    cfg: BpConfig,
) -> BpReorderResult {
    let t0 = Instant::now();
    if num_docs <= 2 || term_postings.is_empty() {
        let id: Vec<u32> = (0..num_docs as u32).collect();
        return BpReorderResult {
            new_to_old: id.clone(),
            old_to_new: id,
            initial_log_gap_bits: 0.0,
            reordered_log_gap_bits: 0.0,
            log_gap_reduction_pct: 0.0,
            build_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    let initial_log_gap_bits = empirical_log_gap_bits(term_postings, None);

    // Build compact forward adjacency `doc_terms[old_doc_id]` over informative terms
    let max_df = ((num_docs as f32) * cfg.max_df_fraction)
        .floor()
        .max(cfg.min_df as f32) as usize;
    let mut doc_terms: Vec<Vec<u32>> = vec![Vec::new(); num_docs];
    let mut active_term_count = 0u32;

    for plist in term_postings {
        let df = plist.len();
        if df < cfg.min_df || df > max_df {
            continue;
        }
        let tid = active_term_count;
        active_term_count += 1;
        for &(doc_id, _) in plist {
            doc_terms[doc_id as usize].push(tid);
        }
    }

    let mut perm: Vec<u32> = (0..num_docs as u32).collect();
    if active_term_count > 0 {
        // Deterministic Fisher-Yates shuffle (Dhulipala et al. KDD 2016 Alg. 1) to break
        // periodic/adversarial symmetry in initial half degrees while preserving 100% determinism.
        let mut rng = crate::SplitMix64::new(0xB9_D107_2016);
        for i in (1..num_docs).rev() {
            let j = rng.next_usize(i + 1);
            perm.swap(i, j);
        }
        let mut scratch = BpScratch::new(active_term_count as usize);
        bisect_recursive(&mut perm, &doc_terms, &mut scratch, cfg);
    }

    let mut old_to_new = vec![0u32; num_docs];
    for (new_id, &old_id) in perm.iter().enumerate() {
        old_to_new[old_id as usize] = new_id as u32;
    }

    let reordered_log_gap_bits = empirical_log_gap_bits(term_postings, Some(&old_to_new));
    let log_gap_reduction_pct = if initial_log_gap_bits > 1e-9 {
        100.0 * (initial_log_gap_bits - reordered_log_gap_bits) / initial_log_gap_bits
    } else {
        0.0
    };

    BpReorderResult {
        new_to_old: perm,
        old_to_new,
        initial_log_gap_bits,
        reordered_log_gap_bits,
        log_gap_reduction_pct,
        build_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Reusable O(1)-reset per-level term degree scratchpad (avoids O(|V|) clears at deep recursion).
struct BpScratch {
    stamp: u32,
    term_stamp: Vec<u32>,
    deg_l: Vec<u32>,
    deg_r: Vec<u32>,
    gain_l_to_r: Vec<f32>,
    gain_r_to_l: Vec<f32>,
    active_terms: Vec<u32>,
    left_gains: Vec<(f32, u32)>,
    right_gains: Vec<(f32, u32)>,
}

impl BpScratch {
    fn new(num_terms: usize) -> Self {
        Self {
            stamp: 0,
            term_stamp: vec![0; num_terms],
            deg_l: vec![0; num_terms],
            deg_r: vec![0; num_terms],
            gain_l_to_r: vec![0.0; num_terms],
            gain_r_to_l: vec![0.0; num_terms],
            active_terms: Vec::with_capacity(4096),
            left_gains: Vec::with_capacity(4096),
            right_gains: Vec::with_capacity(4096),
        }
    }

    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.term_stamp.fill(0);
            self.stamp = 1;
        }
        self.active_terms.clear();
        self.stamp
    }
}

/// Exact Dhulipala et al. (KDD 2016) Eq. 2 bipartite log-gap partition cost for one term.
#[inline]
fn term_cost(deg_l: u32, deg_r: u32, log2_nl: f32, log2_nr: f32) -> f32 {
    let cl = if deg_l == 0 {
        0.0
    } else {
        let dl = deg_l as f32;
        dl * (log2_nl - (dl + 1.0).log2())
    };
    let cr = if deg_r == 0 {
        0.0
    } else {
        let dr = deg_r as f32;
        dr * (log2_nr - (dr + 1.0).log2())
    };
    cl + cr
}

fn bisect_recursive(
    docs: &mut [u32],
    doc_terms: &[Vec<u32>],
    scratch: &mut BpScratch,
    cfg: BpConfig,
) {
    let n = docs.len();
    if n <= cfg.leaf_size.max(2) {
        docs.sort_unstable();
        return;
    }

    let mid = n / 2;
    let n_l = mid as f32;
    let n_r = (n - mid) as f32;
    let log2_nl = (n_l + 1.0).log2();
    let log2_nr = (n_r + 1.0).log2();

    // Initialize degrees in L = docs[..mid] and R = docs[mid..]
    let stamp = scratch.next_stamp();
    for &d in &docs[..mid] {
        for &t in &doc_terms[d as usize] {
            let ti = t as usize;
            if scratch.term_stamp[ti] != stamp {
                scratch.term_stamp[ti] = stamp;
                scratch.deg_l[ti] = 1;
                scratch.deg_r[ti] = 0;
                scratch.active_terms.push(t);
            } else {
                scratch.deg_l[ti] += 1;
            }
        }
    }
    for &d in &docs[mid..] {
        for &t in &doc_terms[d as usize] {
            let ti = t as usize;
            if scratch.term_stamp[ti] != stamp {
                scratch.term_stamp[ti] = stamp;
                scratch.deg_l[ti] = 0;
                scratch.deg_r[ti] = 1;
                scratch.active_terms.push(t);
            } else {
                scratch.deg_r[ti] += 1;
            }
        }
    }

    // Iterative greedy vertex-pair swap refinement maximizing exact log-gap reduction
    for _iter in 0..cfg.max_iterations {
        for &t in &scratch.active_terms {
            let ti = t as usize;
            let dl = scratch.deg_l[ti];
            let dr = scratch.deg_r[ti];
            let base = term_cost(dl, dr, log2_nl, log2_nr);
            scratch.gain_l_to_r[ti] = if dl > 0 {
                base - term_cost(dl - 1, dr + 1, log2_nl, log2_nr)
            } else {
                0.0
            };
            scratch.gain_r_to_l[ti] = if dr > 0 {
                base - term_cost(dl + 1, dr - 1, log2_nl, log2_nr)
            } else {
                0.0
            };
        }

        scratch.left_gains.clear();
        for (pos, &d) in docs[..mid].iter().enumerate() {
            let mut g = 0.0_f32;
            for &t in &doc_terms[d as usize] {
                g += scratch.gain_l_to_r[t as usize];
            }
            scratch.left_gains.push((g, pos as u32));
        }

        scratch.right_gains.clear();
        for (pos, &d) in docs[mid..].iter().enumerate() {
            let mut g = 0.0_f32;
            for &t in &doc_terms[d as usize] {
                g += scratch.gain_r_to_l[t as usize];
            }
            scratch.right_gains.push((g, (mid + pos) as u32));
        }

        // Canonical deterministic ordering: highest gain first, ties broken by doc_id ascending
        scratch.left_gains.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| docs[a.1 as usize].cmp(&docs[b.1 as usize]))
        });
        scratch.right_gains.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| docs[a.1 as usize].cmp(&docs[b.1 as usize]))
        });

        let max_pairs = scratch.left_gains.len().min(scratch.right_gains.len());
        let mut swaps = 0usize;
        for i in 0..max_pairs {
            let (gl, pos_l) = scratch.left_gains[i];
            let (gr, pos_r) = scratch.right_gains[i];
            if gl + gr <= 1e-4 {
                break;
            }
            let dl_doc = docs[pos_l as usize];
            let dr_doc = docs[pos_r as usize];
            docs.swap(pos_l as usize, pos_r as usize);

            // Update incremental partition degrees
            for &t in &doc_terms[dl_doc as usize] {
                let ti = t as usize;
                scratch.deg_l[ti] -= 1;
                scratch.deg_r[ti] += 1;
            }
            for &t in &doc_terms[dr_doc as usize] {
                let ti = t as usize;
                scratch.deg_r[ti] -= 1;
                scratch.deg_l[ti] += 1;
            }
            swaps += 1;
        }

        if swaps == 0 || (swaps * 200 < n) {
            break;
        }
    }

    let (left, right) = docs.split_at_mut(mid);
    bisect_recursive(left, doc_terms, scratch, cfg);
    bisect_recursive(right, doc_terms, scratch, cfg);
}

/// Measure exact empirical delta log2-gap bits across all posting lists under optional `old_to_new`.
fn empirical_log_gap_bits(term_postings: &[Vec<(u32, u32)>], old_to_new: Option<&[u32]>) -> f64 {
    let mut total_bits = 0.0_f64;
    let mut mapped: Vec<u32> = Vec::new();
    for plist in term_postings {
        if plist.len() < 2 {
            continue;
        }
        if let Some(map) = old_to_new {
            mapped.clear();
            mapped.extend(plist.iter().map(|&(d, _)| map[d as usize]));
            mapped.sort_unstable();
            for w in mapped.windows(2) {
                let gap = (w[1] - w[0]).max(1) as f64;
                total_bits += gap.log2() + 1.0;
            }
        } else {
            for w in plist.windows(2) {
                let gap = (w[1].0 - w[0].0).max(1) as f64;
                total_bits += gap.log2() + 1.0;
            }
        }
    }
    total_bits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bp_reordering_clusters_interleaved_topics_and_cuts_log_gap() {
        // Construct 4 interleaved topics (doc_id % 4 == topic) so initial gaps are ~4,
        // whereas BP reordering clusters each topic contiguously so gaps shrink to ~1!
        let n = 128usize;
        let mut postings: Vec<Vec<(u32, u32)>> = Vec::new();
        for topic in 0..4u32 {
            for _word in 0..6 {
                let mut pl = Vec::new();
                for d in 0..n as u32 {
                    if d % 4 == topic {
                        pl.push((d, 1));
                    }
                }
                postings.push(pl);
            }
        }

        let res = compute_bp_reordering(n, &postings, BpConfig::default());
        assert_eq!(res.new_to_old.len(), n);
        assert_eq!(res.old_to_new.len(), n);
        // Verify valid bijection
        for (new_id, &old_id) in res.new_to_old.iter().enumerate() {
            assert_eq!(res.old_to_new[old_id as usize], new_id as u32);
        }
        assert!(
            res.log_gap_reduction_pct > 50.0,
            "expected >50% log-gap reduction on interleaved topics, got {:.2}%",
            res.log_gap_reduction_pct
        );
    }
}
