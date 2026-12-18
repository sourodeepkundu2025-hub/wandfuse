//! Exact & SLA-tightened Block-Max WAND dynamic-pruning top-K iterator
//! alongside an exact exhaustive BM25+ baseline (`B0`) over the same posting lists.

use crate::anytime::AnytimeController;
use crate::bm25_wand::postings::{DecodedBlock, PostingList};
use crate::bm25_wand::scorer::{Bm25Params, Bm25Scorer};
use crate::tokenizer::Analyzer;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

const DOC_EXHAUSTED: u32 = u32::MAX;
const EXACT_EPS: f32 = 1e-5;

/// Lexical retrieval execution strategy.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum LexicalSearchMode {
    /// Exhaustive TAAT scan over every posting in all query term lists (`B0` baseline).
    ExhaustiveBm25Plus,
    /// Exact or SLA-tightened Block-Max WAND dynamic block-pruning iterator (`H1`/`H4`).
    BlockMaxWand,
}

/// Statistics returned from a single lexical search call.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Bm25SearchStats {
    pub query_terms: usize,
    pub max_query_idf: f32,
    pub query_idf_specificity: f32,
    pub theoretical_max_score: f32,
    pub postings_evaluated: u64,
    pub blocks_decoded: u64,
    pub blocks_skipped: u64,
    pub wand_pivots: u64,
}

/// Min-heap entry ordering worst top-K element on top so `peek()` is the eviction threshold.
/// Canonical order: higher score wins; ties broken by LOWER `doc_id`.
#[derive(Debug, Clone, Copy)]
struct HeapEntry {
    score: f32,
    doc_id: u32,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.doc_id == other.doc_id
    }
}
impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

/// Reusable scratch memory for zero-allocation exhaustive BM25+ and Block-Max WAND queries.
#[derive(Debug, Clone, Default)]
pub struct LexicalScratch {
    acc_scores: Vec<f64>,
    acc_stamp: Vec<u32>,
    dirty_docs: Vec<u32>,
    stamp: u32,
    block_buf: DecodedBlock,
    /// Reusable per-term decoded block buffers for BMW (keeps `WandCursor` <= 48 bytes!).
    wand_bufs: Vec<DecodedBlock>,
}

impl LexicalScratch {
    pub fn new(num_docs: usize) -> Self {
        Self {
            acc_scores: vec![0.0; num_docs],
            acc_stamp: vec![0; num_docs],
            dirty_docs: Vec::with_capacity(4096),
            stamp: 0,
            block_buf: DecodedBlock::default(),
            wand_bufs: Vec::with_capacity(32),
        }
    }

    fn ensure_len(&mut self, num_docs: usize) {
        if self.acc_scores.len() < num_docs {
            self.acc_scores.resize(num_docs, 0.0);
            self.acc_stamp.resize(num_docs, 0);
        }
    }

    fn ensure_wand_bufs(&mut self, count: usize) {
        if self.wand_bufs.len() < count {
            self.wand_bufs.resize_with(count, DecodedBlock::default);
        }
    }

    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.acc_stamp.fill(0);
            self.stamp = 1;
        }
        self.dirty_docs.clear();
        self.stamp
    }
}

/// Compact (48-byte) cursor over a single term's block-compressed posting list.
/// Decoded blocks live externally in `LexicalScratch::wand_bufs[buf_slot]`, so
/// cursor reordering never copies 1 KB block arrays.
#[derive(Clone, Copy)]
struct WandCursor<'a> {
    list: &'a PostingList,
    q_tf: f32,
    list_max: f32,
    cur_doc: u32,
    block_idx: u32,
    in_block_idx: u16,
    buf_slot: u16,
    decoded_block_idx: u32,
    shallow_block_idx: u32,
}

impl<'a> WandCursor<'a> {
    #[inline]
    fn new(list: &'a PostingList, q_tf: u32, buf_slot: u16) -> Self {
        let q_tf_f = q_tf as f32;
        let first_doc = list
            .blocks
            .first()
            .map(|b| b.first_doc_id)
            .unwrap_or(DOC_EXHAUSTED);
        Self {
            list,
            q_tf: q_tf_f,
            list_max: list.list_max_score * q_tf_f,
            cur_doc: first_doc,
            block_idx: 0,
            in_block_idx: 0,
            buf_slot,
            decoded_block_idx: u32::MAX,
            shallow_block_idx: 0,
        }
    }

    /// Shallow upper bound and validity ceiling at `pivot_doc` without decompressing any block.
    #[inline]
    fn shallow_block_max(&mut self, pivot_doc: u32) -> (f32, u32) {
        let blocks = &self.list.blocks;
        let mut b = (self.shallow_block_idx.max(self.block_idx)) as usize;
        let n = blocks.len();
        if b >= n {
            return (0.0, DOC_EXHAUSTED);
        }
        if blocks[b].last_doc_id < pivot_doc {
            let mut step = 1usize;
            while b + step < n && blocks[b + step].last_doc_id < pivot_doc {
                b += step;
                step <<= 1;
            }
            let hi = (b + step).min(n);
            let rel = blocks[b..hi].partition_point(|m| m.last_doc_id < pivot_doc);
            b += rel;
        }
        self.shallow_block_idx = b as u32;
        if b >= n {
            return (0.0, DOC_EXHAUSTED);
        }
        let meta = &blocks[b];
        if meta.first_doc_id > pivot_doc {
            (0.0, meta.first_doc_id - 1)
        } else {
            (meta.block_max_score * self.q_tf, meta.last_doc_id)
        }
    }

    /// Ensure current block is decoded and return exact TF at `self.cur_doc`.
    #[inline]
    fn current_tf(&mut self, bufs: &mut [DecodedBlock], blocks_decoded: &mut u64) -> u32 {
        let buf = &mut bufs[self.buf_slot as usize];
        if self.decoded_block_idx != self.block_idx {
            self.list.decode_block(self.block_idx as usize, buf);
            self.decoded_block_idx = self.block_idx;
            *blocks_decoded += 1;
        }
        buf.tfs[self.in_block_idx as usize]
    }

    /// Advance cursor by exactly 1 posting.
    #[inline]
    fn next_posting(&mut self, bufs: &mut [DecodedBlock], blocks_decoded: &mut u64) {
        if self.cur_doc == DOC_EXHAUSTED {
            return;
        }
        let b_idx = self.block_idx as usize;
        let meta = &self.list.blocks[b_idx];
        let next_in_block = (self.in_block_idx as usize) + 1;
        if next_in_block < meta.count as usize {
            let buf = &mut bufs[self.buf_slot as usize];
            if self.decoded_block_idx != self.block_idx {
                self.list.decode_block(b_idx, buf);
                self.decoded_block_idx = self.block_idx;
                *blocks_decoded += 1;
            }
            self.in_block_idx = next_in_block as u16;
            self.cur_doc = buf.doc_ids[next_in_block];
        } else {
            let next_b = b_idx + 1;
            self.block_idx = next_b as u32;
            self.in_block_idx = 0;
            if next_b < self.list.blocks.len() {
                self.cur_doc = self.list.blocks[next_b].first_doc_id;
            } else {
                self.cur_doc = DOC_EXHAUSTED;
            }
        }
    }

    /// Advance cursor to the smallest `doc_id >= target`. Returns `true` if a block was decoded.
    #[inline]
    fn advance_to(
        &mut self,
        target: u32,
        bufs: &mut [DecodedBlock],
        blocks_decoded: &mut u64,
        blocks_skipped: &mut u64,
    ) -> bool {
        if self.cur_doc >= target || self.cur_doc == DOC_EXHAUSTED {
            return false;
        }
        let blocks = &self.list.blocks;
        let n = blocks.len();
        let old_block = self.block_idx as usize;

        if blocks[old_block].last_doc_id < target {
            let mut b = old_block + 1;
            let mut step = 1usize;
            while b + step < n && blocks[b + step].last_doc_id < target {
                b += step;
                step <<= 1;
            }
            let hi = (b + step).min(n);
            let rel = blocks[b..hi].partition_point(|m| m.last_doc_id < target);
            let new_b = b + rel;
            self.block_idx = new_b as u32;
            if new_b > old_block + 1 {
                *blocks_skipped += (new_b - old_block - 1) as u64;
            }
            if new_b >= n {
                self.cur_doc = DOC_EXHAUSTED;
                return false;
            }
            self.in_block_idx = 0;
            let first = blocks[new_b].first_doc_id;
            if first >= target {
                self.cur_doc = first;
                return false;
            }
        }

        let buf = &mut bufs[self.buf_slot as usize];
        let mut did_decode = false;
        if self.decoded_block_idx != self.block_idx {
            self.list.decode_block(self.block_idx as usize, buf);
            self.decoded_block_idx = self.block_idx;
            *blocks_decoded += 1;
            did_decode = true;
        }
        let start = self.in_block_idx as usize;
        let slice = &buf.doc_ids[start..buf.len];
        let rel = slice.partition_point(|&d| d < target);
        let new_in = start + rel;
        if new_in < buf.len {
            self.in_block_idx = new_in as u16;
            self.cur_doc = buf.doc_ids[new_in];
        } else {
            let next_b = (self.block_idx as usize) + 1;
            self.block_idx = next_b as u32;
            self.in_block_idx = 0;
            if next_b < n {
                self.cur_doc = blocks[next_b].first_doc_id;
            } else {
                self.cur_doc = DOC_EXHAUSTED;
            }
        }
        did_decode
    }
}

/// Block-Max WAND BM25+ inverted index.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InvertedIndex {
    pub analyzer: Analyzer,
    pub scorer: Bm25Scorer,
    /// Lexicographically sorted vocabulary terms (canonical order for dual-build determinism).
    pub vocab: Vec<String>,
    /// Posting lists aligned 1-to-1 with `vocab`.
    pub postings: Vec<PostingList>,
    /// Document lengths aligned 1-to-1 with internal `doc_id: 0..num_docs`.
    pub doc_lens: Vec<u32>,
    /// Runtime term -> term_id lookup map (rebuilt deterministically on load; skipped in canonical hash).
    #[serde(skip)]
    term_to_id: HashMap<String, usize>,
}

impl InvertedIndex {
    /// Build a deterministic inverted index from documents in canonical `0..N` order.
    pub fn build<S: AsRef<str>>(docs: &[S], analyzer: Analyzer, params: Bm25Params) -> Self {
        let num_docs = docs.len() as u32;
        let mut doc_lens = Vec::with_capacity(docs.len());
        let mut total_len: u64 = 0;
        let mut raw_postings: BTreeMap<String, Vec<(u32, u32)>> = BTreeMap::new();

        for (doc_id, text) in docs.iter().enumerate() {
            let (tfs, dl) = analyzer.term_frequencies(text.as_ref());
            doc_lens.push(dl);
            total_len += dl as u64;
            for (term, tf) in tfs {
                raw_postings
                    .entry(term)
                    .or_default()
                    .push((doc_id as u32, tf));
            }
        }

        let avgdl = if num_docs == 0 {
            1.0
        } else {
            (total_len as f64 / num_docs as f64) as f32
        };
        let scorer = Bm25Scorer::new(params, num_docs, avgdl);

        let mut vocab = Vec::with_capacity(raw_postings.len());
        let mut postings = Vec::with_capacity(raw_postings.len());
        let mut term_to_id = HashMap::with_capacity(raw_postings.len());

        for (term_id, (term, plist)) in raw_postings.into_iter().enumerate() {
            let compressed = PostingList::build(&plist, &doc_lens, &scorer);
            term_to_id.insert(term.clone(), term_id);
            vocab.push(term);
            postings.push(compressed);
        }

        Self {
            analyzer,
            scorer,
            vocab,
            postings,
            doc_lens,
            term_to_id,
        }
    }

    pub fn rebuild_lookup(&mut self) {
        self.term_to_id.clear();
        self.term_to_id.reserve(self.vocab.len());
        for (id, term) in self.vocab.iter().enumerate() {
            self.term_to_id.insert(term.clone(), id);
        }
    }

    pub fn num_docs(&self) -> usize {
        self.doc_lens.len()
    }

    pub fn num_terms(&self) -> usize {
        self.vocab.len()
    }

    pub fn memory_bytes(&self) -> usize {
        let postings_bytes: usize = self.postings.iter().map(PostingList::memory_bytes).sum();
        let vocab_bytes: usize = self.vocab.iter().map(|s| s.len() + 24).sum();
        let dl_bytes = self.doc_lens.len() * std::mem::size_of::<u32>();
        postings_bytes + vocab_bytes + dl_bytes
    }

    pub fn parse_query_terms(&self, query: &str) -> Vec<(usize, u32)> {
        let (tfs, _) = self.analyzer.term_frequencies(query);
        let mut out = Vec::with_capacity(tfs.len());
        for (term, q_tf) in tfs {
            if let Some(&tid) = self.term_to_id.get(&term) {
                out.push((tid, q_tf));
            }
        }
        out
    }

    /// Unified lexical search entry point supporting both exhaustive BM25+ and Block-Max WAND.
    pub fn search(
        &self,
        query: &str,
        k: usize,
        mode: LexicalSearchMode,
        controller: &mut AnytimeController,
        scratch: &mut LexicalScratch,
    ) -> (Vec<(u32, f32)>, Bm25SearchStats) {
        controller.begin_lex();
        if k == 0 || self.doc_lens.is_empty() {
            return (Vec::new(), Bm25SearchStats::default());
        }
        let q_terms = self.parse_query_terms(query);
        if q_terms.is_empty() {
            return (Vec::new(), Bm25SearchStats::default());
        }

        let mut max_idf = 0.0_f32;
        let mut theoretical_max = 0.0_f32;
        for &(tid, q_tf) in &q_terms {
            let pl = &self.postings[tid];
            if pl.idf > max_idf {
                max_idf = pl.idf;
            }
            theoretical_max += pl.list_max_score * (q_tf as f32);
        }
        let mut stats = Bm25SearchStats {
            query_terms: q_terms.len(),
            max_query_idf: max_idf,
            query_idf_specificity: self.scorer.query_specificity(max_idf),
            theoretical_max_score: theoretical_max,
            ..Bm25SearchStats::default()
        };

        let results = match mode {
            LexicalSearchMode::ExhaustiveBm25Plus => {
                self.search_exhaustive(&q_terms, k, scratch, &mut stats)
            }
            LexicalSearchMode::BlockMaxWand => {
                self.search_bmw(&q_terms, k, controller, scratch, &mut stats)
            }
        };

        (results, stats)
    }

    /// Exact exhaustive BM25+ baseline (TAAT scan over every posting of every query term).
    fn search_exhaustive(
        &self,
        q_terms: &[(usize, u32)],
        k: usize,
        scratch: &mut LexicalScratch,
        stats: &mut Bm25SearchStats,
    ) -> Vec<(u32, f32)> {
        scratch.ensure_len(self.doc_lens.len());
        let stamp = scratch.next_stamp();

        for &(tid, q_tf) in q_terms {
            let pl = &self.postings[tid];
            let weight = pl.idf * (q_tf as f32);
            for b in 0..pl.blocks.len() {
                pl.decode_block(b, &mut scratch.block_buf);
                stats.blocks_decoded += 1;
                for i in 0..scratch.block_buf.len {
                    let doc_id = scratch.block_buf.doc_ids[i];
                    let tf = scratch.block_buf.tfs[i];
                    let dl = self.doc_lens[doc_id as usize];
                    let s = self.scorer.term_score(weight, tf, dl) as f64;
                    let d = doc_id as usize;
                    if scratch.acc_stamp[d] != stamp {
                        scratch.acc_stamp[d] = stamp;
                        scratch.acc_scores[d] = s;
                        scratch.dirty_docs.push(doc_id);
                    } else {
                        scratch.acc_scores[d] += s;
                    }
                    stats.postings_evaluated += 1;
                }
            }
        }

        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(k + 1);
        for &doc_id in &scratch.dirty_docs {
            let score = scratch.acc_scores[doc_id as usize] as f32;
            push_top_k(&mut heap, k, score, doc_id);
        }
        finalize_heap(heap)
    }

    /// Exact & SLA-tightened Block-Max WAND dynamic-pruning top-K disjunctive iterator.
    fn search_bmw(
        &self,
        q_terms: &[(usize, u32)],
        k: usize,
        controller: &mut AnytimeController,
        scratch: &mut LexicalScratch,
        stats: &mut Bm25SearchStats,
    ) -> Vec<(u32, f32)> {
        scratch.ensure_wand_bufs(q_terms.len());
        let bufs = &mut scratch.wand_bufs;

        let mut cursors: Vec<WandCursor<'_>> = Vec::with_capacity(q_terms.len());
        for &(tid, q_tf) in q_terms {
            let pl = &self.postings[tid];
            if !pl.blocks.is_empty() {
                let slot = cursors.len() as u16;
                cursors.push(WandCursor::new(pl, q_tf, slot));
            }
        }

        if cursors.is_empty() {
            return Vec::new();
        }

        // Single-term fast path: iterate blocks with block-max pruning directly!
        if cursors.len() == 1 {
            let c = cursors[0];
            let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(k + 1);
            let mut gamma = 1.0_f32;
            let weight = c.list.idf * c.q_tf;
            let n_blocks = c.list.blocks.len();
            for b in 0..n_blocks {
                let meta = &c.list.blocks[b];
                let heap_full = heap.len() == k;
                if heap_full {
                    let raw = heap.peek().map_or(0.0, |e| e.score);
                    let thr = if gamma <= 1.0 {
                        (raw - EXACT_EPS).max(0.0)
                    } else {
                        raw * gamma
                    };
                    if meta.block_max_score * c.q_tf < thr {
                        stats.blocks_skipped += 1;
                        continue;
                    }
                }
                let (stop, next_gamma) = controller.step_lex();
                gamma = next_gamma;
                if stop {
                    break;
                }
                let buf = &mut bufs[0];
                c.list.decode_block(b, buf);
                stats.blocks_decoded += 1;
                for i in 0..buf.len {
                    let doc_id = buf.doc_ids[i];
                    let tf = buf.tfs[i];
                    let s = self
                        .scorer
                        .term_score(weight, tf, self.doc_lens[doc_id as usize]);
                    stats.postings_evaluated += 1;
                    push_top_k(&mut heap, k, s, doc_id);
                }
            }
            return finalize_heap(heap);
        }

        sort_cursors(&mut cursors);
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(k + 1);
        let mut gamma = 1.0_f32;
        let mut skip_streak = 0u32;

        loop {
            while cursors.last().is_some_and(|c| c.cur_doc == DOC_EXHAUSTED) {
                cursors.pop();
            }
            if cursors.is_empty() {
                break;
            }
            stats.wand_pivots += 1;

            let heap_full = heap.len() == k;
            let raw_threshold = if heap_full {
                heap.peek().map_or(0.0, |e| e.score)
            } else {
                0.0
            };
            let threshold = if heap_full {
                if gamma <= 1.0 {
                    (raw_threshold - EXACT_EPS).max(0.0)
                } else {
                    raw_threshold * gamma
                }
            } else {
                0.0
            };

            // Step 1: Select WAND pivot index `p` where sum_{i=0..=p} list_max >= threshold
            let mut pivot_idx = None;
            let mut upper_sum = 0.0_f32;
            for (i, c) in cursors.iter().enumerate() {
                upper_sum += c.list_max;
                if !heap_full || upper_sum >= threshold {
                    pivot_idx = Some(i);
                    break;
                }
            }
            let Some(mut p) = pivot_idx else {
                break;
            };
            let pivot_doc = cursors[p].cur_doc;
            while p + 1 < cursors.len() && cursors[p + 1].cur_doc == pivot_doc {
                p += 1;
            }

            // Step 2: Tighter Block-Max upper bound at `pivot_doc` (zero varint decoding!)
            let mut bm_sum = 0.0_f32;
            let mut d_lim = if p + 1 < cursors.len() {
                cursors[p + 1].cur_doc - 1
            } else {
                DOC_EXHAUSTED
            };

            if heap_full {
                for c in &mut cursors[..=p] {
                    let (bm, valid_until) = c.shallow_block_max(pivot_doc);
                    bm_sum += bm;
                    if valid_until < d_lim {
                        d_lim = valid_until;
                    }
                }
            }

            if heap_full && bm_sum < threshold {
                if d_lim == DOC_EXHAUSTED {
                    break;
                }
                let target = d_lim.saturating_add(1);
                let mut best_i = 0usize;
                let mut best_max = cursors[0].list_max;
                for (i, c) in cursors.iter().enumerate().take(p + 1).skip(1) {
                    if c.list_max > best_max {
                        best_max = c.list_max;
                        best_i = i;
                    }
                }
                let decoded = cursors[best_i].advance_to(
                    target,
                    bufs,
                    &mut stats.blocks_decoded,
                    &mut stats.blocks_skipped,
                );
                sift_right(&mut cursors, best_i);
                skip_streak += 1;
                // Only charge real work units on block decode or every 32 pure metadata skips
                if decoded || skip_streak >= 32 {
                    skip_streak = 0;
                    let (stop, next_gamma) = controller.step_lex();
                    gamma = next_gamma;
                    if stop {
                        break;
                    }
                }
                continue;
            }

            // Step 3: Score aligned `pivot_doc` or advance an earlier cursor to `pivot_doc`
            if cursors[0].cur_doc == pivot_doc {
                let (stop, next_gamma) = controller.step_lex();
                gamma = next_gamma;
                if stop {
                    break;
                }
                skip_streak = 0;

                let dl = self.doc_lens[pivot_doc as usize];
                let mut doc_score = 0.0_f64;
                for c in &mut cursors[..=p] {
                    let tf = c.current_tf(bufs, &mut stats.blocks_decoded);
                    let weight = c.list.idf * c.q_tf;
                    doc_score += self.scorer.term_score(weight, tf, dl) as f64;
                    stats.postings_evaluated += 1;
                    c.next_posting(bufs, &mut stats.blocks_decoded);
                }
                push_top_k(&mut heap, k, doc_score as f32, pivot_doc);
                sort_cursors(&mut cursors);
            } else {
                let mut best_i = 0usize;
                let mut best_max = -1.0_f32;
                for (i, c) in cursors.iter().enumerate().take(p) {
                    if c.cur_doc < pivot_doc && c.list_max > best_max {
                        best_max = c.list_max;
                        best_i = i;
                    }
                }
                let decoded = cursors[best_i].advance_to(
                    pivot_doc,
                    bufs,
                    &mut stats.blocks_decoded,
                    &mut stats.blocks_skipped,
                );
                sift_right(&mut cursors, best_i);
                if decoded {
                    let (stop, next_gamma) = controller.step_lex();
                    gamma = next_gamma;
                    if stop {
                        break;
                    }
                }
            }
        }

        finalize_heap(heap)
    }
}

/// O(m) single-element right-sift after advancing one cursor's `cur_doc` forward.
#[inline]
fn sift_right(cursors: &mut [WandCursor<'_>], mut idx: usize) {
    let n = cursors.len();
    let item = cursors[idx];
    while idx + 1 < n && cursors[idx + 1].cur_doc < item.cur_doc {
        cursors[idx] = cursors[idx + 1];
        idx += 1;
    }
    cursors[idx] = item;
}

#[inline]
fn sort_cursors(cursors: &mut [WandCursor<'_>]) {
    for i in 1..cursors.len() {
        let item = cursors[i];
        let mut j = i;
        while j > 0 && cursors[j - 1].cur_doc > item.cur_doc {
            cursors[j] = cursors[j - 1];
            j -= 1;
        }
        cursors[j] = item;
    }
}

#[inline]
fn push_top_k(heap: &mut BinaryHeap<HeapEntry>, k: usize, score: f32, doc_id: u32) {
    if heap.len() < k {
        heap.push(HeapEntry { score, doc_id });
    } else if let Some(&worst) = heap.peek() {
        let better = score > worst.score
            || (score.to_bits() == worst.score.to_bits() && doc_id < worst.doc_id);
        if better {
            heap.pop();
            heap.push(HeapEntry { score, doc_id });
        }
    }
}

fn finalize_heap(heap: BinaryHeap<HeapEntry>) -> Vec<(u32, f32)> {
    let mut results: Vec<(u32, f32)> = heap.into_iter().map(|e| (e.doc_id, e.score)).collect();
    results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anytime::AnytimeConfig;

    #[test]
    fn bmw_matches_exhaustive_on_small_corpus() {
        let docs = vec![
            "rust hybrid search bm25 block max wand dynamic pruning",
            "vector quantization hnsw scalar binary hamming distance",
            "bm25 plus inverted index block compression varint delta",
            "entropy dispersion adaptive fusion retrieval latency sla",
            "rust block max wand top k search pruning index",
            "perplexity photon rust retrieval ranking latency budget",
        ];
        let idx = InvertedIndex::build(&docs, Analyzer::default(), Bm25Params::default());
        let mut scratch = LexicalScratch::new(idx.num_docs());

        for q in [
            "rust block max wand",
            "bm25 inverted pruning",
            "latency rust search",
            "quantization vector",
        ] {
            let mut c1 = AnytimeController::new(AnytimeConfig::unconstrained());
            let mut c2 = AnytimeController::new(AnytimeConfig::unconstrained());
            let (exact, _) = idx.search(
                q,
                3,
                LexicalSearchMode::ExhaustiveBm25Plus,
                &mut c1,
                &mut scratch,
            );
            let (bmw, _) = idx.search(q, 3, LexicalSearchMode::BlockMaxWand, &mut c2, &mut scratch);
            assert_eq!(exact.len(), bmw.len());
            for (e, b) in exact.iter().zip(bmw.iter()) {
                assert_eq!(e.0, b.0);
                assert!((e.1 - b.1).abs() < 1e-6);
            }
        }
    }
}
