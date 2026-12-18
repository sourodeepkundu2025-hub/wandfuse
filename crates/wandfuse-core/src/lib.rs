#![forbid(unsafe_code)]
//! `wandfuse-core`: Pure-Rust, zero-unsafe Hybrid Retrieval Engine combining:
//! - Deterministic Unicode NFKC/Porter-lite lexical analysis (`tokenizer`)
//! - Block-compressed (`B=128`) BM25+ & exact/anytime Block-Max WAND (`bm25_wand`)
//! - Multi-layer flat-arena FP32 / SQ8 / BQ1(+rescore) HNSW (`vector_hnsw`)
//! - RRF, Convex Combination, DBSF, and novel zero-ML `EDAF` adaptive fusion (`fusion`)
//! - Unified Anytime SLA Controller (`anytime`)
//! - Canonical dual-build SHA-256 `logical_hash` manifests (`manifest`)

pub mod anytime;
pub mod bm25_wand;
pub mod fusion;
pub mod manifest;
pub mod tokenizer;
pub mod vector_hnsw;

use crate::anytime::{AnytimeConfig, AnytimeController, AnytimeTelemetry};
use crate::bm25_wand::{
    Bm25Params, Bm25SearchStats, InvertedIndex, LexicalScratch, LexicalSearchMode,
};
use crate::fusion::{fuse_rankings, EdafDiagnostics, FusionContext, FusionStrategy};
use crate::tokenizer::Analyzer;
use crate::vector_hnsw::{HnswConfig, HnswIndex, HnswSearchScratch, HnswSearchStats, QuantMode};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Deterministic SplitMix64 PRNG for bit-for-bit reproducible builds and resampling across platforms.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0.0, 1.0]` safe for `ln()`.
    #[inline]
    pub fn next_f64_open01(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) + 1;
        (bits as f64) / ((1u64 << 53) as f64)
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

/// Complete hybrid index containing canonical external doc IDs, lexical BMW index, and dense HNSW.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridIndex {
    pub doc_ids: Vec<String>,
    pub lexical: InvertedIndex,
    pub dense: HnswIndex,
}

/// Reusable per-thread scratch space for zero-allocation hybrid query execution.
#[derive(Debug, Clone, Default)]
pub struct HybridScratch {
    pub lex: LexicalScratch,
    pub vec: HnswSearchScratch,
}

impl HybridScratch {
    pub fn new(num_docs: usize) -> Self {
        Self {
            lex: LexicalScratch::new(num_docs),
            vec: HnswSearchScratch::new(num_docs),
        }
    }
}

/// Runtime search configuration for a hybrid query.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridSearchConfig {
    pub top_k: usize,
    pub candidate_depth: usize,
    pub lexical_mode: LexicalSearchMode,
    pub ef_search_override: Option<usize>,
    pub fusion: FusionStrategy,
    pub anytime: AnytimeConfig,
}

impl Default for HybridSearchConfig {
    fn default() -> Self {
        Self {
            top_k: 100,
            candidate_depth: 100,
            lexical_mode: LexicalSearchMode::BlockMaxWand,
            ef_search_override: None,
            fusion: FusionStrategy::default(),
            anytime: AnytimeConfig::unconstrained(),
        }
    }
}

/// Scored document hit returned from hybrid search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub internal_id: u32,
    pub doc_id: String,
    pub score: f32,
}

/// Full hybrid query output with fusion timing, EDAF trace, and Anytime SLA telemetry.
#[derive(Debug, Clone)]
pub struct HybridSearchResult {
    pub hits: Vec<SearchHit>,
    pub lex_stats: Bm25SearchStats,
    pub vec_stats: HnswSearchStats,
    pub edaf_diagnostics: Option<EdafDiagnostics>,
    pub anytime: AnytimeTelemetry,
    pub fusion_elapsed_ns: u64,
}

impl HybridIndex {
    /// Deterministically build a `HybridIndex` from aligned `(doc_ids, doc_texts, flat_embeddings)`.
    #[allow(clippy::too_many_arguments)]
    pub fn build<S1: AsRef<str>, S2: AsRef<str>>(
        doc_ids: &[S1],
        doc_texts: &[S2],
        embeddings: &[f32],
        dim: usize,
        analyzer: Analyzer,
        bm25_params: Bm25Params,
        quant_mode: QuantMode,
        hnsw_config: HnswConfig,
    ) -> Self {
        assert_eq!(doc_ids.len(), doc_texts.len());
        assert_eq!(embeddings.len(), doc_ids.len() * dim);

        let canonical_ids: Vec<String> = doc_ids.iter().map(|s| s.as_ref().to_string()).collect();
        let lexical = InvertedIndex::build(doc_texts, analyzer, bm25_params);
        let dense = HnswIndex::build(embeddings, dim, quant_mode, hnsw_config);
        Self {
            doc_ids: canonical_ids,
            lexical,
            dense,
        }
    }

    pub fn num_docs(&self) -> usize {
        self.doc_ids.len()
    }

    /// Execute hybrid lexical + dense retrieval, adaptive/static fusion, and SLA governance.
    pub fn search(
        &self,
        query_text: &str,
        query_vec: &[f32],
        cfg: &HybridSearchConfig,
        scratch: &mut HybridScratch,
    ) -> HybridSearchResult {
        let mut controller = AnytimeController::new(cfg.anytime.clone());
        let depth = cfg.candidate_depth.max(cfg.top_k);

        let (lex_hits, lex_stats) = self.lexical.search(
            query_text,
            depth,
            cfg.lexical_mode,
            &mut controller,
            &mut scratch.lex,
        );

        let (vec_hits, vec_stats) = self.dense.search(
            query_vec,
            depth,
            cfg.ef_search_override,
            &mut controller,
            &mut scratch.vec,
        );

        let fusion_start = Instant::now();
        let ctx = FusionContext {
            query_idf_specificity: lex_stats.query_idf_specificity,
            theoretical_max_lex: Some(lex_stats.theoretical_max_score),
        };
        let fused = fuse_rankings(&cfg.fusion, &lex_hits, &vec_hits, cfg.top_k, ctx);
        let fusion_elapsed_ns = fusion_start.elapsed().as_nanos() as u64;
        let anytime = controller.finish();

        let hits = fused
            .results
            .into_iter()
            .map(|(internal_id, score)| SearchHit {
                internal_id,
                doc_id: self.doc_ids[internal_id as usize].clone(),
                score,
            })
            .collect();

        HybridSearchResult {
            hits,
            lex_stats,
            vec_stats,
            edaf_diagnostics: fused.edaf_diagnostics,
            anytime,
            fusion_elapsed_ns,
        }
    }
}
