//! Frozen-baseline `/autoresearch` ablation runner (`B0` + `H1..H6`) with unified v0.3 engine
//! (`BP + BMM`, matched-`ef` HNSW quantization, active `ef_eff(r)` contraction + hard-cutoff
//! control, interleaved multi-mode timing, `B = 10,000` paired bootstrap + Holm-Bonferroni,
//! tie-respecting `S_idf` strata, and 5-variant EDAF signal ablation).

use crate::beir_loader::EvalDataset;
use crate::bootstrap::{apply_holm_bonferroni, paired_bootstrap, BootstrapComparison};
use crate::embedder::{
    DeterministicLocalEmbedder, EmbedderConfig, EMBEDDER_RECIPE, MODEL_BACKEND_LOCAL,
};
use crate::latency::{
    benchmark_5rep_warm, benchmark_interleaved_warm, benchmark_warm_sla_coupled,
    percentile_sorted_f64, CoupledSlaQuerySample, LatencyReport, PeakRssTracker,
};
use crate::metrics::{evaluate_rankings, IrEvalResult, IrMetrics};
use crate::neural_loader::PrecomputedEmbeddings;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};
use wandfuse_core::anytime::{AnytimeConfig, AnytimeController, BudgetMode};
use wandfuse_core::bm25_wand::{
    Bm25Params, BpConfig, InvertedIndex, LexicalScratch, LexicalSearchMode,
};
use wandfuse_core::fusion::{
    fuse_rankings, ConvexConfig, ConvexNorm, DbsfConfig, EdafConfig, FusionContext, FusionStrategy,
    RrfConfig,
};
use wandfuse_core::manifest::{compute_logical_hash, sha256_bytes};
use wandfuse_core::tokenizer::Analyzer;
use wandfuse_core::vector_hnsw::{
    Bq1RescoreTier, HnswConfig, HnswIndex, HnswSearchScratch, QuantMode, QuantizedVectorStore,
    VectorMemoryStats,
};
use wandfuse_core::{HybridIndex, HybridScratch, HybridSearchConfig};

pub const ENGINE_VERSION: &str = "v0.3-gate6-hardening";

/// Suite-wide evaluation parameters for reproducible `/autoresearch` sweeps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuiteConfig {
    pub embedder_dim: usize,
    pub bm25_params: Bm25Params,
    pub hnsw_config: HnswConfig,
    pub bq1_rescore_factor: usize,
    pub top_k: usize,
    pub hnsw_anytime_ef_floor: usize,
    pub warmup_reps: usize,
    pub timed_reps: usize,
    pub bootstrap_resamples: usize,
    pub bootstrap_seed: u64,
    pub rrf_k_values: Vec<f32>,
    pub cc_alphas: Vec<f32>,
    pub dbsf_alpha: f32,
    pub edaf_config: EdafConfig,
    pub work_budget_fractions: Vec<f64>,
    pub wall_sla_multipliers: Vec<f64>,
}

impl Default for SuiteConfig {
    fn default() -> Self {
        Self {
            embedder_dim: 256,
            bm25_params: Bm25Params::default(),
            hnsw_config: HnswConfig::default(),
            bq1_rescore_factor: 4,
            top_k: 100,
            hnsw_anytime_ef_floor: 10,
            warmup_reps: 1,
            timed_reps: 5,
            bootstrap_resamples: 10_000,
            bootstrap_seed: 42,
            rrf_k_values: vec![10.0, 30.0, 60.0, 100.0],
            cc_alphas: vec![0.1, 0.3, 0.5, 0.7, 0.9],
            dbsf_alpha: 0.5,
            edaf_config: EdafConfig::default(),
            work_budget_fractions: vec![1.0, 0.75, 0.50, 0.35, 0.25],
            wall_sla_multipliers: vec![1.5, 1.0, 0.75, 0.5],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaselineReceipt {
    pub experiment_id: String,
    pub engine_version: String,
    pub dataset_name: String,
    pub dataset_track: String,
    pub model_backend: String,
    pub embedder_recipe: String,
    pub num_docs: usize,
    pub num_queries: usize,
    pub dataset_sha256s: BTreeMap<String, String>,
    pub index_logical_hash: String,
    pub config_sha256: String,
    pub baseline_metrics: IrMetrics,
    pub baseline_latency: LatencyReport,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H1BmwReport {
    pub eval_k: usize,
    pub fast_mode_name: String,
    pub exhaustive_metrics: IrMetrics,
    pub bmw_metrics: IrMetrics,
    pub exact_top10_matches: usize,
    pub total_queries: usize,
    pub max_top10_score_diff: f32,
    pub ndcg10_diff: f64,
    pub exhaustive_latency: LatencyReport,
    pub bmw_latency: LatencyReport,
    pub p50_speedup: f64,
    pub p95_speedup: f64,
    pub p99_speedup: f64,
    pub avg_blocks_decoded_exhaustive: f64,
    pub avg_blocks_decoded_bmw: f64,
    pub avg_blocks_skipped_bmw: f64,
    pub avg_postings_exhaustive: f64,
    pub avg_postings_bmw: f64,
    pub posting_reduction_ratio: f64,
    pub hypothesis_verdict: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H2TierReport {
    pub tier_name: String,
    pub ef_base: usize,
    pub rescore_candidates: usize,
    pub build_ms: f64,
    pub dense_metrics: IrMetrics,
    pub hybrid_edaf_metrics: IrMetrics,
    pub dense_latency: LatencyReport,
    pub memory: VectorMemoryStats,
    pub hnsw_graph_bytes: usize,
    pub bootstrap_dense_ndcg10_vs_fp32: BootstrapComparison,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap_dense_ndcg10_vs_matched_fp32: Option<BootstrapComparison>,
    pub bootstrap_hybrid_ndcg10_vs_fp32: BootstrapComparison,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H2QuantHnswReport {
    pub matched_ef_search: usize,
    pub tiers: Vec<H2TierReport>,
    pub sq8_ndcg10_loss: f64,
    pub sq8_ram_reduction: f64,
    pub bq1_2k_sq8_ndcg10_loss: f64,
    pub bq1_sq8_ndcg10_loss: f64,
    pub bq1_sq8_4k_vs_matched_fp32_ef400_loss: f64,
    pub bq1_nav_ram_reduction: f64,
    pub hypothesis_verdict: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FusionMethodEntry {
    pub name: String,
    pub metrics: IrMetrics,
    pub bootstrap_vs_rrf60: BootstrapComparison,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdafSignalAblationEntry {
    pub variant_name: String,
    pub w_c: f32,
    pub w_g: f32,
    pub w_i: f32,
    pub metrics: IrMetrics,
    pub mean_lambda: f64,
    pub bootstrap_vs_edaf_full: BootstrapComparison,
    pub bootstrap_vs_rrf60: BootstrapComparison,
}

/// Tie-respecting `S_idf(q)` stratum slice covering ALL evaluated methods + paired bootstrap CIs
/// with Holm-Bonferroni adjusted p-values across strata (fixes Gate 6 Stats P0-3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdfStratumSlice {
    pub stratum_index: usize,
    pub label: String,
    pub num_queries: usize,
    pub s_idf_min: f32,
    pub s_idf_max: f32,
    pub mean_edaf_lambda: f64,
    pub method_ndcg10: BTreeMap<String, f64>,
    pub best_method_name: String,
    pub best_method_ndcg10: f64,
    pub rrf10_ndcg10: f64,
    pub rrf60_ndcg10: f64,
    pub best_cc_ndcg10: f64,
    pub dbsf_ndcg10: f64,
    pub edaf_ndcg10: f64,
    pub delta_edaf_vs_rrf60: f64,
    pub edaf_vs_rrf60: BootstrapComparison,
    pub edaf_vs_rrf10: BootstrapComparison,
    pub edaf_vs_dbsf: BootstrapComparison,
    pub edaf_vs_best_cc: BootstrapComparison,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntentSlice {
    pub intent: String,
    pub num_queries: usize,
    pub mean_s_idf: f64,
    pub mean_edaf_lambda: f64,
    pub lexical_ndcg10: f64,
    pub dense_ndcg10: f64,
    pub rrf10_ndcg10: f64,
    pub rrf60_ndcg10: f64,
    pub dbsf_ndcg10: f64,
    pub best_cc_ndcg10: f64,
    pub edaf_ndcg10: f64,
    pub lexical_recall100: f64,
    pub dense_recall100: f64,
    pub rrf60_recall100: f64,
    pub edaf_recall100: f64,
    pub edaf_vs_rrf60: BootstrapComparison,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H3FusionReport {
    pub methods: Vec<FusionMethodEntry>,
    pub best_cc_name: String,
    pub edaf_vs_rrf60: BootstrapComparison,
    pub edaf_vs_rrf10: BootstrapComparison,
    pub edaf_vs_best_cc: BootstrapComparison,
    pub edaf_vs_dbsf: BootstrapComparison,
    pub edaf_vs_lexical: BootstrapComparison,
    pub edaf_vs_dense: BootstrapComparison,
    pub edaf_signal_ablation: Vec<EdafSignalAblationEntry>,
    pub edaf_overhead_p50_ms: f64,
    pub edaf_overhead_p95_ms: f64,
    pub edaf_overhead_p99_ms: f64,
    pub edaf_overhead_pct_of_b0_p50: f64,
    pub mean_edaf_lambda: f64,
    pub idf_strata: Vec<IdfStratumSlice>,
    pub intent_slices: Vec<IntentSlice>,
    pub hypothesis_verdict: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkBudgetPoint {
    pub budget_fraction: f64,
    pub lex_work_budget: u64,
    pub vec_work_budget: u64,
    pub metrics: IrMetrics,
    pub ndcg10_retention_pct: f64,
    pub latency: LatencyReport,
    pub empty_result_count: usize,
    pub avg_final_ef_eff: f64,
    pub ef_contracted_rate: f64,
    pub avg_max_gamma: f64,
    pub bootstrap_vs_unconstrained: BootstrapComparison,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap_vs_hard_cutoff: Option<BootstrapComparison>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WallSlaPoint {
    pub sla_multiplier: f64,
    pub sla_target_ms: f64,
    pub target_ms_floored: bool,
    pub metrics: IrMetrics,
    pub ndcg10_retention_pct: f64,
    pub latency: LatencyReport,
    pub p99_over_sla_ratio: f64,
    pub empty_result_count: usize,
    pub avg_final_ef_eff: f64,
    pub ef_contracted_rate: f64,
    pub avg_max_gamma: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap_vs_hard_cutoff: Option<BootstrapComparison>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H4AnytimeSlaReport {
    pub lexical_mode: String,
    pub ef_base: usize,
    pub hnsw_ef_floor: usize,
    pub unconstrained_ndcg10: f64,
    pub unconstrained_p50_ms: f64,
    pub unconstrained_p95_ms: f64,
    pub unconstrained_p99_ms: f64,
    pub unconstrained_p90_lex_work: u64,
    pub unconstrained_p90_vec_work: u64,
    pub work_budget_sweep: Vec<WorkBudgetPoint>,
    pub hard_cutoff_work_sweep: Vec<WorkBudgetPoint>,
    pub wall_sla_sweep: Vec<WallSlaPoint>,
    pub hard_cutoff_wall_sweep: Vec<WallSlaPoint>,
    pub retention_at_50pct_work: f64,
    pub hard_cutoff_retention_at_50pct_work: f64,
    pub ef_contracted_rate_at_50pct_work: f64,
    pub hypothesis_verdict: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetAblationReport {
    pub engine_version: String,
    pub bp_reordered: bool,
    pub fast_lexical_mode: String,
    pub hnsw_config: HnswConfig,
    pub dataset_name: String,
    pub dataset_track: String,
    pub model_backend: String,
    pub embedder_recipe: String,
    pub num_docs: usize,
    pub num_queries: usize,
    pub dataset_sha256s: BTreeMap<String, String>,
    pub index_logical_hash: String,
    pub embed_fit_encode_ms: f64,
    pub lexical_build_ms: f64,
    pub peak_rss_mib: f64,
    pub baseline_b0: BaselineReceipt,
    pub h1_bmw: H1BmwReport,
    pub h2_quant_hnsw: H2QuantHnswReport,
    pub h3_fusion: H3FusionReport,
    pub h4_anytime_sla: H4AnytimeSlaReport,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HypothesisLogEntry {
    pub dataset_name: String,
    pub dataset_track: String,
    pub model_backend: String,
    pub hypothesis_id: String,
    pub verdict: String,
    pub summary: String,
    pub primary_metric: f64,
    pub secondary_metric: f64,
}

/// Execute the full unified v0.3 frozen-baseline `B0` + `H1..H4` `/autoresearch` suite on one
/// dataset using the deterministic local embedder and unified `BP + BMM` lexical engine.
pub fn run_full_ablation(dataset: &EvalDataset, cfg: &SuiteConfig) -> DatasetAblationReport {
    run_full_ablation_with_embeddings(dataset, cfg, None, true)
}

/// Execute the full frozen-baseline `B0` + `H1..H4` / `H6` ablation suite using either
/// precomputed real neural embeddings (`Track R-Neural`) or the deterministic local embedder,
/// with optional Recursive Graph Bisection (`BP`) docID reordering + Block-Max MaxScore (`BMM`).
pub fn run_full_ablation_with_embeddings(
    dataset: &EvalDataset,
    cfg: &SuiteConfig,
    embeddings_override: Option<&PrecomputedEmbeddings>,
    use_bp_reorder: bool,
) -> DatasetAblationReport {
    let mut rss = PeakRssTracker::new();
    let analyzer = Analyzer::default();
    let doc_ids: Vec<String> = dataset.docs.iter().map(|d| d.id.clone()).collect();
    let doc_texts: Vec<String> = dataset.docs.iter().map(|d| d.full_text()).collect();
    let query_ids: Vec<String> = dataset.queries.iter().map(|q| q.id.clone()).collect();
    let query_texts: Vec<String> = dataset.queries.iter().map(|q| q.text.clone()).collect();

    // 1. Obtain dense embeddings (either precomputed ONNX neural or fitted deterministic local)
    let mut merged_sha256s = dataset.file_sha256s.clone();
    let (doc_vecs, query_vecs, active_dim, model_backend, embedder_recipe, embed_fit_encode_ms) =
        if let Some(pre) = embeddings_override {
            for (k, v) in &pre.file_sha256s {
                merged_sha256s.insert(k.clone(), v.clone());
            }
            (
                pre.doc_vecs.clone(),
                pre.query_vecs.clone(),
                pre.dim,
                pre.model_backend.clone(),
                pre.model_card.clone(),
                0.0_f64,
            )
        } else {
            let t_emb = Instant::now();
            let embedder = DeterministicLocalEmbedder::fit(
                &doc_texts,
                analyzer.clone(),
                EmbedderConfig {
                    dim: cfg.embedder_dim,
                    ..EmbedderConfig::default()
                },
            );
            let dv = embedder.encode_batch(&doc_texts);
            let qv: Vec<Vec<f32>> = query_texts.iter().map(|q| embedder.encode(q)).collect();
            let dt = t_emb.elapsed().as_secs_f64() * 1000.0;
            (
                dv,
                qv,
                cfg.embedder_dim,
                MODEL_BACKEND_LOCAL.to_string(),
                EMBEDDER_RECIPE.to_string(),
                dt,
            )
        };
    rss.sample();

    // 2. Build inverted index (unified v0.3 default: BP docID reordering + Block-Max MaxScore)
    let t_lex = Instant::now();
    let lexical = if use_bp_reorder {
        let (idx, _bp) = InvertedIndex::build_with_bp_reorder(
            &doc_texts,
            analyzer.clone(),
            cfg.bm25_params,
            BpConfig::default(),
        );
        idx
    } else {
        InvertedIndex::build(&doc_texts, analyzer.clone(), cfg.bm25_params)
    };
    let lexical_build_ms = t_lex.elapsed().as_secs_f64() * 1000.0;
    let (fast_lex_mode, fast_mode_name) = if use_bp_reorder {
        (LexicalSearchMode::BlockMaxMaxScore, "bp_bmm")
    } else {
        (LexicalSearchMode::BlockMaxWand, "unsorted_bmw")
    };
    rss.sample();

    // 3. Build FP32 HNSW (baseline dense index)
    let t_fp32 = Instant::now();
    let hnsw_fp32 = HnswIndex::build(&doc_vecs, active_dim, QuantMode::Fp32, cfg.hnsw_config);
    let fp32_build_ms = t_fp32.elapsed().as_secs_f64() * 1000.0;
    rss.sample();

    let hybrid_fp32 = HybridIndex {
        doc_ids: doc_ids.clone(),
        lexical,
        dense: hnsw_fp32,
    };
    let index_logical_hash = compute_logical_hash(&hybrid_fp32);
    let config_sha256 = sha256_bytes(serde_json::to_string(cfg).unwrap_or_default().as_bytes());

    // Brief thermal settle after index construction before latency benchmarking.
    thread::sleep(Duration::from_millis(500));

    // 4. Freeze Baseline B0: Exhaustive BM25+ + FP32 HNSW + RRF(k=60), unconstrained
    let b0_cfg = HybridSearchConfig {
        top_k: cfg.top_k,
        candidate_depth: cfg.top_k,
        lexical_mode: LexicalSearchMode::ExhaustiveBm25Plus,
        ef_search_override: None,
        fusion: FusionStrategy::Rrf(RrfConfig { k: 60.0 }),
        anytime: AnytimeConfig::unconstrained(),
    };
    let mut scratch = HybridScratch::new(hybrid_fp32.num_docs());
    let b0_rankings: Vec<Vec<String>> = query_texts
        .iter()
        .zip(query_vecs.iter())
        .map(|(qt, qv)| {
            let res = hybrid_fp32.search(qt, qv, &b0_cfg, &mut scratch);
            res.hits.into_iter().map(|h| h.doc_id).collect()
        })
        .collect();
    let b0_eval = evaluate_rankings(&query_ids, &b0_rankings, &dataset.qrels);
    let b0_latency = benchmark_5rep_warm(
        query_texts.len(),
        cfg.warmup_reps,
        cfg.timed_reps,
        None,
        |qi| {
            let res = hybrid_fp32.search(&query_texts[qi], &query_vecs[qi], &b0_cfg, &mut scratch);
            res.anytime.sla_clipped
        },
    );
    rss.sample();

    let baseline_b0 = BaselineReceipt {
        experiment_id: format!("b0_{}_{}", dataset.name, model_backend),
        engine_version: ENGINE_VERSION.to_string(),
        dataset_name: dataset.name.clone(),
        dataset_track: dataset.track.as_str().to_string(),
        model_backend: model_backend.clone(),
        embedder_recipe: embedder_recipe.clone(),
        num_docs: dataset.docs.len(),
        num_queries: dataset.queries.len(),
        dataset_sha256s: merged_sha256s.clone(),
        index_logical_hash: index_logical_hash.clone(),
        config_sha256,
        baseline_metrics: b0_eval.macro_avg,
        baseline_latency: b0_latency,
    };

    // =========================================================================
    // H1: Dynamic-Pruning Exactness & Interleaved Latency vs Exhaustive BM25+
    // =========================================================================
    let mut lex_scratch = LexicalScratch::new(hybrid_fp32.num_docs());
    let mut exh_rankings = Vec::with_capacity(query_texts.len());
    let mut bmw_rankings = Vec::with_capacity(query_texts.len());
    let mut bmw_raw_lists: Vec<Vec<(u32, f32)>> = Vec::with_capacity(query_texts.len());
    let mut query_s_idfs: Vec<f32> = Vec::with_capacity(query_texts.len());
    let mut query_tmax_lex: Vec<f32> = Vec::with_capacity(query_texts.len());

    let mut exact_top10_matches = 0usize;
    let mut max_top10_score_diff = 0.0_f32;
    let mut tot_blocks_exh = 0u64;
    let mut tot_blocks_bmw = 0u64;
    let mut tot_skipped_bmw = 0u64;
    let mut tot_postings_exh = 0u64;
    let mut tot_postings_bmw = 0u64;

    let h1_k = 10usize;
    for qt in &query_texts {
        let mut c1_10 = AnytimeController::new(AnytimeConfig::unconstrained());
        let (exh10, exh10_st) = hybrid_fp32.lexical.search(
            qt,
            h1_k,
            LexicalSearchMode::ExhaustiveBm25Plus,
            &mut c1_10,
            &mut lex_scratch,
        );
        let mut c2_10 = AnytimeController::new(AnytimeConfig::unconstrained());
        let (bmw10, bmw10_st) =
            hybrid_fp32
                .lexical
                .search(qt, h1_k, fast_lex_mode, &mut c2_10, &mut lex_scratch);

        tot_blocks_exh += exh10_st.blocks_decoded;
        tot_blocks_bmw += bmw10_st.blocks_decoded;
        tot_skipped_bmw += bmw10_st.blocks_skipped;
        tot_postings_exh += exh10_st.postings_evaluated;
        tot_postings_bmw += bmw10_st.postings_evaluated;

        let n10 = exh10.len().min(10);
        let mut matched = bmw10.len() >= n10;
        if matched {
            for i in 0..n10 {
                let diff = (exh10[i].1 - bmw10[i].1).abs();
                if diff > max_top10_score_diff {
                    max_top10_score_diff = diff;
                }
                if exh10[i].0 != bmw10[i].0 || diff > 1e-5 {
                    matched = false;
                }
            }
        }
        if matched {
            exact_top10_matches += 1;
        }

        let mut c1 = AnytimeController::new(AnytimeConfig::unconstrained());
        let (exh_hits, _) = hybrid_fp32.lexical.search(
            qt,
            cfg.top_k,
            LexicalSearchMode::ExhaustiveBm25Plus,
            &mut c1,
            &mut lex_scratch,
        );
        let mut c2 = AnytimeController::new(AnytimeConfig::unconstrained());
        let (bmw_hits, bmw_st) =
            hybrid_fp32
                .lexical
                .search(qt, cfg.top_k, fast_lex_mode, &mut c2, &mut lex_scratch);

        query_s_idfs.push(bmw_st.query_idf_specificity);
        query_tmax_lex.push(bmw_st.theoretical_max_score);
        exh_rankings.push(
            exh_hits
                .iter()
                .map(|&(id, _)| doc_ids[id as usize].clone())
                .collect(),
        );
        bmw_rankings.push(
            bmw_hits
                .iter()
                .map(|&(id, _)| doc_ids[id as usize].clone())
                .collect(),
        );
        bmw_raw_lists.push(bmw_hits);
    }

    let exh_lex_eval = evaluate_rankings(&query_ids, &exh_rankings, &dataset.qrels);
    let bmw_lex_eval = evaluate_rankings(&query_ids, &bmw_rankings, &dataset.qrels);

    // Interleaved timing for Exhaustive TAAT vs fast dynamic-pruning mode at top-10 (eliminates thermal drift)
    let h1_lats = benchmark_interleaved_warm(
        2,
        query_texts.len(),
        cfg.warmup_reps,
        cfg.timed_reps,
        |mode_idx, qi| {
            let mode = if mode_idx == 0 {
                LexicalSearchMode::ExhaustiveBm25Plus
            } else {
                fast_lex_mode
            };
            let mut c = AnytimeController::new(AnytimeConfig::unconstrained());
            let _ =
                hybrid_fp32
                    .lexical
                    .search(&query_texts[qi], h1_k, mode, &mut c, &mut lex_scratch);
            false
        },
    );
    let exh_lex_lat = h1_lats[0].clone();
    let bmw_lex_lat = h1_lats[1].clone();

    let p50_speedup = exh_lex_lat.p50_ms.median / bmw_lex_lat.p50_ms.median.max(1e-9);
    let p95_speedup = exh_lex_lat.p95_ms.median / bmw_lex_lat.p95_ms.median.max(1e-9);
    let p99_speedup = exh_lex_lat.p99_ms.median / bmw_lex_lat.p99_ms.median.max(1e-9);
    let qn = query_texts.len().max(1) as f64;
    let ndcg10_diff = (bmw_lex_eval.macro_avg.ndcg_at_10 - exh_lex_eval.macro_avg.ndcg_at_10).abs();
    let h1_verdict = if exact_top10_matches == query_texts.len() && p95_speedup >= 2.5 {
        "PASS"
    } else if exact_top10_matches == query_texts.len() && p95_speedup >= 1.5 {
        "PARTIAL_EXACT_LOWER_SPEEDUP"
    } else {
        "NULL_OR_FAIL"
    };

    let h1_bmw = H1BmwReport {
        eval_k: h1_k,
        fast_mode_name: fast_mode_name.to_string(),
        exhaustive_metrics: exh_lex_eval.macro_avg,
        bmw_metrics: bmw_lex_eval.macro_avg,
        exact_top10_matches,
        total_queries: query_texts.len(),
        max_top10_score_diff,
        ndcg10_diff,
        exhaustive_latency: exh_lex_lat,
        bmw_latency: bmw_lex_lat,
        p50_speedup,
        p95_speedup,
        p99_speedup,
        avg_blocks_decoded_exhaustive: tot_blocks_exh as f64 / qn,
        avg_blocks_decoded_bmw: tot_blocks_bmw as f64 / qn,
        avg_blocks_skipped_bmw: tot_skipped_bmw as f64 / qn,
        avg_postings_exhaustive: tot_postings_exh as f64 / qn,
        avg_postings_bmw: tot_postings_bmw as f64 / qn,
        posting_reduction_ratio: (tot_postings_exh as f64) / (tot_postings_bmw.max(1) as f64),
        hypothesis_verdict: h1_verdict.to_string(),
    };

    // =========================================================================
    // H2: Three-tier Quantized HNSW Pareto (Matched ef=200 + Unclamped 4K vs FP32 ef=400)
    // =========================================================================
    let t_sq8 = Instant::now();
    let hnsw_sq8 = HnswIndex::build(&doc_vecs, active_dim, QuantMode::Sq8, cfg.hnsw_config);
    let sq8_build_ms = t_sq8.elapsed().as_secs_f64() * 1000.0;
    rss.sample();

    let t_bq = Instant::now();
    let mut hnsw_bq = HnswIndex::build(
        &doc_vecs,
        active_dim,
        QuantMode::Bq1 {
            rescore_tier: Bq1RescoreTier::None,
            rescore_factor: 1,
        },
        cfg.hnsw_config,
    );
    let bq_build_ms = t_bq.elapsed().as_secs_f64() * 1000.0;
    rss.sample();

    // Prepare reusable rescore backing stores (zero extra copies during interleaved swap!)
    let mut sq8_rescore_holder = match &hnsw_sq8.store {
        QuantizedVectorStore::Sq8(s) => Some(s.clone()),
        _ => None,
    };
    let mut fp32_rescore_holder = match &hybrid_fp32.dense.store {
        QuantizedVectorStore::Fp32 { data, .. } => Some(data.clone()),
        _ => None,
    };

    // 8 transparent H2 tiers:
    // 0: fp32 (ef=200)
    // 1: sq8 (ef=200)
    // 2: bq1_no_rescore (ef=200)
    // 3: bq1_sq8_2k_rescore (ef=200, matched beam, true 2K=200 rescore)
    // 4: bq1_fp32_2k_rescore (ef=200, matched beam, true 2K=200 rescore)
    // 5: bq1_sq8_4k_rescore (ef=400, true unclamped 4K=400 rescore)
    // 6: bq1_fp32_4k_rescore (ef=400, true unclamped 4K=400 rescore)
    // 7: fp32_ef400 (ef=400, matched-beam FP32 control for 4K tiers)
    const H2_TIER_NAMES: [&str; 8] = [
        "fp32",
        "sq8",
        "bq1_no_rescore",
        "bq1_sq8_2k_rescore",
        "bq1_fp32_2k_rescore",
        "bq1_sq8_4k_rescore",
        "bq1_fp32_4k_rescore",
        "fp32_ef400",
    ];

    let configure_bq1_slot =
        |bq: &mut HnswIndex,
         sq8_buf: &mut Option<wandfuse_core::vector_hnsw::quantize::Sq8Store>,
         fp32_buf: &mut Option<Vec<f32>>,
         slot: usize,
         rescore_4k: usize| {
            if let QuantizedVectorStore::Bq1 {
                ref mut rescore_sq8,
                ref mut rescore_fp32,
                ref mut rescore_factor,
                ..
            } = bq.store
            {
                // Return any currently attached store back to its holder
                if rescore_sq8.is_some() {
                    *sq8_buf = rescore_sq8.take();
                }
                if rescore_fp32.is_some() {
                    *fp32_buf = rescore_fp32.take();
                }
                match slot {
                    2 => {
                        *rescore_factor = 1;
                    }
                    3 => {
                        *rescore_sq8 = sq8_buf.take();
                        *rescore_factor = 2;
                    }
                    4 => {
                        *rescore_fp32 = fp32_buf.take();
                        *rescore_factor = 2;
                    }
                    5 => {
                        *rescore_sq8 = sq8_buf.take();
                        *rescore_factor = rescore_4k;
                    }
                    6 => {
                        *rescore_fp32 = fp32_buf.take();
                        *rescore_factor = rescore_4k;
                    }
                    _ => {}
                }
            }
        };

    let mut h2_dense_raws: Vec<Vec<Vec<(u32, f32)>>> = Vec::with_capacity(8);
    let mut h2_dense_evals: Vec<IrEvalResult> = Vec::with_capacity(8);
    let mut h2_hyb_evals: Vec<IrEvalResult> = Vec::with_capacity(8);
    let mut h2_mems: Vec<VectorMemoryStats> = Vec::with_capacity(8);
    let mut h2_graph_bytes: Vec<usize> = Vec::with_capacity(8);
    let mut h2_ef_bases: Vec<usize> = Vec::with_capacity(8);
    let mut h2_rescore_cands: Vec<usize> = Vec::with_capacity(8);
    let mut h2_build_ms: Vec<f64> = Vec::with_capacity(8);

    for slot in 0..8usize {
        if (2..=6).contains(&slot) {
            configure_bq1_slot(
                &mut hnsw_bq,
                &mut sq8_rescore_holder,
                &mut fp32_rescore_holder,
                slot,
                cfg.bq1_rescore_factor,
            );
        }
        let (idx_ref, ef_override, b_ms) = match slot {
            0 => (&hybrid_fp32.dense, None, fp32_build_ms),
            1 => (&hnsw_sq8, None, sq8_build_ms),
            2..=6 => (&hnsw_bq, None, bq_build_ms),
            _ => (
                &hybrid_fp32.dense,
                Some((cfg.top_k * cfg.bq1_rescore_factor).max(cfg.hnsw_config.ef_search)),
                fp32_build_ms,
            ),
        };
        let (raw, dense_ev, hyb_ev, ef_used, rescore_used) = eval_hnsw_tier_accuracy(
            idx_ref,
            ef_override,
            &doc_ids,
            &query_ids,
            &query_vecs,
            &dataset.qrels,
            &bmw_raw_lists,
            &query_s_idfs,
            &query_tmax_lex,
            cfg,
        );
        h2_dense_raws.push(raw);
        h2_dense_evals.push(dense_ev);
        h2_hyb_evals.push(hyb_ev);
        h2_mems.push(idx_ref.vector_memory_stats());
        h2_graph_bytes.push(idx_ref.graph_memory_bytes());
        h2_ef_bases.push(ef_used);
        h2_rescore_cands.push(rescore_used);
        h2_build_ms.push(b_ms);
    }

    // Interleaved warm timing across ALL 8 HNSW tiers (zero thermal/order bias!)
    thread::sleep(Duration::from_millis(500));
    let mut vec_scratch_h2 = HnswSearchScratch::new(hybrid_fp32.num_docs());
    let mut active_bq_slot = 6usize; // last configured BQ1 slot from accuracy pass
    let h2_lats = benchmark_interleaved_warm(
        8,
        query_vecs.len(),
        cfg.warmup_reps,
        cfg.timed_reps,
        |slot, qi| {
            if (2..=6).contains(&slot) && active_bq_slot != slot {
                configure_bq1_slot(
                    &mut hnsw_bq,
                    &mut sq8_rescore_holder,
                    &mut fp32_rescore_holder,
                    slot,
                    cfg.bq1_rescore_factor,
                );
                active_bq_slot = slot;
            }
            let (idx_ref, ef_override) = match slot {
                0 => (&hybrid_fp32.dense, None),
                1 => (&hnsw_sq8, None),
                2..=6 => (&hnsw_bq, None),
                _ => (
                    &hybrid_fp32.dense,
                    Some((cfg.top_k * cfg.bq1_rescore_factor).max(cfg.hnsw_config.ef_search)),
                ),
            };
            let mut ctrl = AnytimeController::new(AnytimeConfig::unconstrained());
            let _ = idx_ref.search(
                &query_vecs[qi],
                cfg.top_k,
                ef_override,
                &mut ctrl,
                &mut vec_scratch_h2,
            );
            false
        },
    );
    rss.sample();

    let fp32_dense_raw = h2_dense_raws[0].clone();
    let fp32_dense_eval = h2_dense_evals[0].clone();
    let fp32_hyb_eval = h2_hyb_evals[0].clone();
    let fp32_ef400_dense_eval = h2_dense_evals[7].clone();

    let mut h2_tiers: Vec<H2TierReport> = Vec::with_capacity(8);
    for slot in 0..8usize {
        let name = H2_TIER_NAMES[slot];
        let matched_cmp = if slot == 5 || slot == 6 {
            Some(paired_bootstrap(
                "fp32_ef400",
                name,
                "nDCG@10",
                &fp32_ef400_dense_eval.per_query_ndcg10,
                &h2_dense_evals[slot].per_query_ndcg10,
                cfg.bootstrap_resamples,
                cfg.bootstrap_seed,
            ))
        } else {
            None
        };
        h2_tiers.push(H2TierReport {
            tier_name: name.to_string(),
            ef_base: h2_ef_bases[slot],
            rescore_candidates: h2_rescore_cands[slot],
            build_ms: h2_build_ms[slot],
            dense_metrics: h2_dense_evals[slot].macro_avg,
            hybrid_edaf_metrics: h2_hyb_evals[slot].macro_avg,
            dense_latency: h2_lats[slot].clone(),
            memory: h2_mems[slot].clone(),
            hnsw_graph_bytes: h2_graph_bytes[slot],
            bootstrap_dense_ndcg10_vs_fp32: paired_bootstrap(
                "fp32",
                name,
                "nDCG@10",
                &fp32_dense_eval.per_query_ndcg10,
                &h2_dense_evals[slot].per_query_ndcg10,
                cfg.bootstrap_resamples,
                cfg.bootstrap_seed,
            ),
            bootstrap_dense_ndcg10_vs_matched_fp32: matched_cmp,
            bootstrap_hybrid_ndcg10_vs_fp32: paired_bootstrap(
                "fp32_edaf",
                &format!("{name}_edaf"),
                "nDCG@10",
                &fp32_hyb_eval.per_query_ndcg10,
                &h2_hyb_evals[slot].per_query_ndcg10,
                cfg.bootstrap_resamples,
                cfg.bootstrap_seed,
            ),
        });
    }

    // Apply Holm-Bonferroni adjustment across the 6 quantized/control dense tiers vs FP32 (slots 1..=6)
    {
        let mut refs: Vec<&mut BootstrapComparison> = h2_tiers[1..=6]
            .iter_mut()
            .map(|t| &mut t.bootstrap_dense_ndcg10_vs_fp32)
            .collect();
        apply_holm_bonferroni(&mut refs);
    }

    let sq8_ndcg_loss = fp32_dense_eval.macro_avg.ndcg_at_10 - h2_tiers[1].dense_metrics.ndcg_at_10;
    let sq8_ram_reduction = h2_tiers[1].memory.total_compression_ratio;
    let bq1_2k_sq8_ndcg_loss =
        fp32_dense_eval.macro_avg.ndcg_at_10 - h2_tiers[3].dense_metrics.ndcg_at_10;
    let bq1_sq8_ndcg_loss =
        fp32_dense_eval.macro_avg.ndcg_at_10 - h2_tiers[5].dense_metrics.ndcg_at_10;
    let bq1_sq8_4k_vs_matched_loss =
        fp32_ef400_dense_eval.macro_avg.ndcg_at_10 - h2_tiers[5].dense_metrics.ndcg_at_10;
    let bq1_nav_ram_reduction = h2_tiers[3].memory.nav_compression_ratio;
    let bq1_2k_p95_ok =
        h2_tiers[3].dense_latency.p95_ms.median <= h2_tiers[0].dense_latency.p95_ms.median * 1.05;

    drop(hnsw_bq);
    drop(sq8_rescore_holder);
    drop(fp32_rescore_holder);

    let sq8_ok = sq8_ram_reduction >= 3.5 && sq8_ndcg_loss <= 0.01;
    let bq1_ok = bq1_nav_ram_reduction >= 10.0 && bq1_2k_sq8_ndcg_loss <= 0.025 && bq1_2k_p95_ok;
    let h2_verdict = if sq8_ok && bq1_ok {
        "PASS"
    } else if sq8_ok {
        "PARTIAL_SQ8_PASS_BQ1_TRADEOFF"
    } else {
        "NULL_OR_FAIL"
    };

    let h2_quant_hnsw = H2QuantHnswReport {
        matched_ef_search: cfg.hnsw_config.ef_search,
        tiers: h2_tiers,
        sq8_ndcg10_loss: sq8_ndcg_loss,
        sq8_ram_reduction,
        bq1_2k_sq8_ndcg10_loss: bq1_2k_sq8_ndcg_loss,
        bq1_sq8_ndcg10_loss: bq1_sq8_ndcg_loss,
        bq1_sq8_4k_vs_matched_fp32_ef400_loss: bq1_sq8_4k_vs_matched_loss,
        bq1_nav_ram_reduction,
        hypothesis_verdict: h2_verdict.to_string(),
    };

    // =========================================================================
    // H3: Fusion Ablation Grid (`RRF`, `CC-MinMax`, `CC-TMM`, `DBSF`, `EDAF`)
    //     + 5-Variant EDAF Signal Ablation + Tie-Respecting S_idf Strata
    // =========================================================================
    let mut strategies: Vec<(String, FusionStrategy)> = Vec::new();
    for &k_val in &cfg.rrf_k_values {
        strategies.push((
            format!("rrf_k{}", k_val as u32),
            FusionStrategy::Rrf(RrfConfig { k: k_val }),
        ));
    }
    for &alpha in &cfg.cc_alphas {
        strategies.push((
            format!("cc_minmax_a{:.1}", alpha),
            FusionStrategy::Convex(ConvexConfig {
                alpha,
                norm: ConvexNorm::MinMax,
            }),
        ));
    }
    for &alpha in &cfg.cc_alphas {
        strategies.push((
            format!("cc_tmm_a{:.1}", alpha),
            FusionStrategy::Convex(ConvexConfig {
                alpha,
                norm: ConvexNorm::Tmm,
            }),
        ));
    }
    strategies.push((
        format!("dbsf_a{:.1}", cfg.dbsf_alpha),
        FusionStrategy::Dbsf(DbsfConfig {
            alpha: cfg.dbsf_alpha,
        }),
    ));
    strategies.push(("edaf".to_string(), FusionStrategy::Edaf(cfg.edaf_config)));

    let mut eval_by_name: BTreeMap<String, IrEvalResult> = BTreeMap::new();
    let mut edaf_lambdas: Vec<f64> = Vec::with_capacity(query_texts.len());
    let mut edaf_overhead_ms: Vec<f64> = Vec::with_capacity(query_texts.len());

    for (name, strat) in &strategies {
        let mut rankings = Vec::with_capacity(query_texts.len());
        for qi in 0..query_texts.len() {
            let ctx = FusionContext {
                query_idf_specificity: query_s_idfs[qi],
                theoretical_max_lex: Some(query_tmax_lex[qi]),
            };
            let t0 = Instant::now();
            let out = fuse_rankings(
                strat,
                &bmw_raw_lists[qi],
                &fp32_dense_raw[qi],
                cfg.top_k,
                ctx,
            );
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if name == "edaf" {
                edaf_overhead_ms.push(dt_ms);
                edaf_lambdas.push(out.edaf_diagnostics.map_or(0.5, |d| d.lambda as f64));
            }
            rankings.push(
                out.results
                    .into_iter()
                    .map(|(id, _)| doc_ids[id as usize].clone())
                    .collect(),
            );
        }
        let ev = evaluate_rankings(&query_ids, &rankings, &dataset.qrels);
        eval_by_name.insert(name.clone(), ev);
    }

    let rrf10_eval = eval_by_name.get("rrf_k10").expect("rrf_k10 must exist");
    let rrf60_eval = eval_by_name.get("rrf_k60").expect("rrf_k60 must exist");
    let dbsf_key = format!("dbsf_a{:.1}", cfg.dbsf_alpha);
    let dbsf_eval = eval_by_name.get(&dbsf_key).expect("dbsf must exist");
    let edaf_eval = eval_by_name.get("edaf").expect("edaf must exist");

    let (best_cc_name, best_cc_eval) = eval_by_name
        .iter()
        .filter(|(k, _)| k.starts_with("cc_"))
        .max_by(|a, b| {
            a.1.macro_avg
                .ndcg_at_10
                .total_cmp(&b.1.macro_avg.ndcg_at_10)
        })
        .map(|(k, v)| (k.clone(), v))
        .expect("cc methods exist");

    let mut method_entries = Vec::new();
    method_entries.push(FusionMethodEntry {
        name: "lexical_bm25_plus".to_string(),
        metrics: bmw_lex_eval.macro_avg,
        bootstrap_vs_rrf60: paired_bootstrap(
            "rrf_k60",
            "lexical_bm25_plus",
            "nDCG@10",
            &rrf60_eval.per_query_ndcg10,
            &bmw_lex_eval.per_query_ndcg10,
            cfg.bootstrap_resamples,
            cfg.bootstrap_seed,
        ),
    });
    method_entries.push(FusionMethodEntry {
        name: "dense_fp32_hnsw".to_string(),
        metrics: fp32_dense_eval.macro_avg,
        bootstrap_vs_rrf60: paired_bootstrap(
            "rrf_k60",
            "dense_fp32_hnsw",
            "nDCG@10",
            &rrf60_eval.per_query_ndcg10,
            &fp32_dense_eval.per_query_ndcg10,
            cfg.bootstrap_resamples,
            cfg.bootstrap_seed,
        ),
    });
    for (name, _) in &strategies {
        let ev = &eval_by_name[name];
        method_entries.push(FusionMethodEntry {
            name: name.clone(),
            metrics: ev.macro_avg,
            bootstrap_vs_rrf60: paired_bootstrap(
                "rrf_k60",
                name,
                "nDCG@10",
                &rrf60_eval.per_query_ndcg10,
                &ev.per_query_ndcg10,
                cfg.bootstrap_resamples,
                cfg.bootstrap_seed,
            ),
        });
    }
    {
        let mut refs: Vec<&mut BootstrapComparison> = method_entries
            .iter_mut()
            .filter(|m| m.name != "rrf_k60")
            .map(|m| &mut m.bootstrap_vs_rrf60)
            .collect();
        apply_holm_bonferroni(&mut refs);
    }

    let mut edaf_vs_rrf60 = paired_bootstrap(
        "rrf_k60",
        "edaf",
        "nDCG@10",
        &rrf60_eval.per_query_ndcg10,
        &edaf_eval.per_query_ndcg10,
        cfg.bootstrap_resamples,
        cfg.bootstrap_seed,
    );
    let mut edaf_vs_rrf10 = paired_bootstrap(
        "rrf_k10",
        "edaf",
        "nDCG@10",
        &rrf10_eval.per_query_ndcg10,
        &edaf_eval.per_query_ndcg10,
        cfg.bootstrap_resamples,
        cfg.bootstrap_seed,
    );
    let mut edaf_vs_best_cc = paired_bootstrap(
        &best_cc_name,
        "edaf",
        "nDCG@10",
        &best_cc_eval.per_query_ndcg10,
        &edaf_eval.per_query_ndcg10,
        cfg.bootstrap_resamples,
        cfg.bootstrap_seed,
    );
    let mut edaf_vs_dbsf = paired_bootstrap(
        &dbsf_key,
        "edaf",
        "nDCG@10",
        &dbsf_eval.per_query_ndcg10,
        &edaf_eval.per_query_ndcg10,
        cfg.bootstrap_resamples,
        cfg.bootstrap_seed,
    );
    let mut edaf_vs_lexical = paired_bootstrap(
        "lexical_bm25_plus",
        "edaf",
        "nDCG@10",
        &bmw_lex_eval.per_query_ndcg10,
        &edaf_eval.per_query_ndcg10,
        cfg.bootstrap_resamples,
        cfg.bootstrap_seed,
    );
    let mut edaf_vs_dense = paired_bootstrap(
        "dense_fp32_hnsw",
        "edaf",
        "nDCG@10",
        &fp32_dense_eval.per_query_ndcg10,
        &edaf_eval.per_query_ndcg10,
        cfg.bootstrap_resamples,
        cfg.bootstrap_seed,
    );
    apply_holm_bonferroni(&mut [
        &mut edaf_vs_rrf60,
        &mut edaf_vs_rrf10,
        &mut edaf_vs_best_cc,
        &mut edaf_vs_dbsf,
        &mut edaf_vs_lexical,
        &mut edaf_vs_dense,
    ]);

    // 5-variant EDAF signal ablation (Gate 6 P1-4)
    let base_e = cfg.edaf_config;
    let ablation_specs: [(&str, EdafConfig); 5] = [
        ("edaf_full", base_e),
        (
            "edaf_cm_only",
            EdafConfig {
                w_g: 0.0,
                w_i: 0.0,
                ..base_e
            },
        ),
        (
            "edaf_gm_only",
            EdafConfig {
                w_c: 0.0,
                w_i: 0.0,
                ..base_e
            },
        ),
        (
            "edaf_sidf_only",
            EdafConfig {
                w_c: 0.0,
                w_g: 0.0,
                ..base_e
            },
        ),
        ("edaf_cm_gm_no_sidf", EdafConfig { w_i: 0.0, ..base_e }),
    ];
    let mut edaf_signal_ablation = Vec::with_capacity(ablation_specs.len());
    for (vname, vcfg) in ablation_specs {
        let strat = FusionStrategy::Edaf(vcfg);
        let mut rankings = Vec::with_capacity(query_texts.len());
        let mut lam_sum = 0.0_f64;
        for qi in 0..query_texts.len() {
            let ctx = FusionContext {
                query_idf_specificity: query_s_idfs[qi],
                theoretical_max_lex: Some(query_tmax_lex[qi]),
            };
            let out = fuse_rankings(
                &strat,
                &bmw_raw_lists[qi],
                &fp32_dense_raw[qi],
                cfg.top_k,
                ctx,
            );
            lam_sum += out.edaf_diagnostics.map_or(0.5, |d| d.lambda as f64);
            rankings.push(
                out.results
                    .into_iter()
                    .map(|(id, _)| doc_ids[id as usize].clone())
                    .collect(),
            );
        }
        let ev = evaluate_rankings(&query_ids, &rankings, &dataset.qrels);
        edaf_signal_ablation.push(EdafSignalAblationEntry {
            variant_name: vname.to_string(),
            w_c: vcfg.w_c,
            w_g: vcfg.w_g,
            w_i: vcfg.w_i,
            metrics: ev.macro_avg,
            mean_lambda: lam_sum / (query_texts.len().max(1) as f64),
            bootstrap_vs_edaf_full: paired_bootstrap(
                "edaf_full",
                vname,
                "nDCG@10",
                &edaf_eval.per_query_ndcg10,
                &ev.per_query_ndcg10,
                cfg.bootstrap_resamples,
                cfg.bootstrap_seed,
            ),
            bootstrap_vs_rrf60: paired_bootstrap(
                "rrf_k60",
                vname,
                "nDCG@10",
                &rrf60_eval.per_query_ndcg10,
                &ev.per_query_ndcg10,
                cfg.bootstrap_resamples,
                cfg.bootstrap_seed,
            ),
        });
    }
    {
        let mut vs_full: Vec<&mut BootstrapComparison> = edaf_signal_ablation[1..]
            .iter_mut()
            .map(|e| &mut e.bootstrap_vs_edaf_full)
            .collect();
        apply_holm_bonferroni(&mut vs_full);
        let mut vs_rrf: Vec<&mut BootstrapComparison> = edaf_signal_ablation
            .iter_mut()
            .map(|e| &mut e.bootstrap_vs_rrf60)
            .collect();
        apply_holm_bonferroni(&mut vs_rrf);
    }

    edaf_overhead_ms.sort_by(|a, b| a.total_cmp(b));
    let edaf_overhead_p50_ms = percentile_sorted_f64(&edaf_overhead_ms, 0.50);
    let edaf_overhead_p95_ms = percentile_sorted_f64(&edaf_overhead_ms, 0.95);
    let edaf_overhead_p99_ms = percentile_sorted_f64(&edaf_overhead_ms, 0.99);
    let edaf_overhead_pct_of_b0_p50 =
        100.0 * edaf_overhead_p50_ms / baseline_b0.baseline_latency.p50_ms.median.max(1e-9);
    let mean_edaf_lambda = edaf_lambdas.iter().sum::<f64>() / (edaf_lambdas.len().max(1) as f64);

    // Build ALL-method map for tie-respecting S_idf strata (Gate 6 Stats P0-3)
    let mut all_per_query_ndcg10: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    all_per_query_ndcg10.insert(
        "lexical_bm25_plus".to_string(),
        bmw_lex_eval.per_query_ndcg10.clone(),
    );
    all_per_query_ndcg10.insert(
        "dense_fp32_hnsw".to_string(),
        fp32_dense_eval.per_query_ndcg10.clone(),
    );
    for (name, ev) in &eval_by_name {
        all_per_query_ndcg10.insert(name.clone(), ev.per_query_ndcg10.clone());
    }

    let idf_strata = compute_tie_respecting_idf_strata(
        &query_s_idfs,
        &edaf_lambdas,
        &all_per_query_ndcg10,
        &best_cc_name,
        &dbsf_key,
        cfg.bootstrap_resamples,
        cfg.bootstrap_seed,
    );

    let intent_slices = compute_intent_slices(
        &dataset.queries,
        &query_s_idfs,
        &edaf_lambdas,
        &bmw_lex_eval,
        &fp32_dense_eval,
        rrf10_eval,
        rrf60_eval,
        dbsf_eval,
        best_cc_eval,
        edaf_eval,
        cfg.bootstrap_resamples,
        cfg.bootstrap_seed,
    );

    let overhead_ok = edaf_overhead_p99_ms < 0.05;
    let beats_rrf = edaf_vs_rrf60.ci_low_95 > 0.0;
    let beats_all = beats_rrf && edaf_vs_best_cc.ci_low_95 > 0.0 && edaf_vs_dbsf.ci_low_95 > 0.0;
    let h3_verdict = if beats_all && overhead_ok {
        "PASS_BEATS_ALL_STATIC"
    } else if beats_rrf && overhead_ok {
        "PARTIAL_BEATS_RRF60"
    } else {
        "HONEST_NULL_CI_STRADDLES_ZERO"
    };

    let h3_fusion = H3FusionReport {
        methods: method_entries,
        best_cc_name,
        edaf_vs_rrf60,
        edaf_vs_rrf10,
        edaf_vs_best_cc,
        edaf_vs_dbsf,
        edaf_vs_lexical,
        edaf_vs_dense,
        edaf_signal_ablation,
        edaf_overhead_p50_ms,
        edaf_overhead_p95_ms,
        edaf_overhead_p99_ms,
        edaf_overhead_pct_of_b0_p50,
        mean_edaf_lambda,
        idf_strata,
        intent_slices,
        hypothesis_verdict: h3_verdict.to_string(),
    };

    // =========================================================================
    // H4: Anytime SLA Controller Sweep (Unified BP+BMM + SQ8 HNSW ef=200 + EDAF)
    //     Active ef_eff(r) contraction (floor=10) + Hard-Cutoff Control + Coupled Warm Passes
    // =========================================================================
    let hybrid_sq8 = HybridIndex {
        doc_ids: doc_ids.clone(),
        lexical: hybrid_fp32.lexical.clone(),
        dense: hnsw_sq8,
    };
    let mut sq8_scratch = HybridScratch::new(hybrid_sq8.num_docs());
    let uncon_cfg = HybridSearchConfig {
        top_k: cfg.top_k,
        candidate_depth: cfg.top_k,
        lexical_mode: fast_lex_mode,
        ef_search_override: None,
        fusion: FusionStrategy::Edaf(cfg.edaf_config),
        anytime: AnytimeConfig::unconstrained(),
    };
    let ef_base_h4 = cfg
        .hnsw_config
        .ef_search
        .max(cfg.top_k)
        .min(hybrid_sq8.num_docs());
    let ef_floor_h4 = cfg.hnsw_anytime_ef_floor.min(ef_base_h4).max(1);

    let mut uncon_rankings = Vec::with_capacity(query_texts.len());
    let mut lex_works = Vec::with_capacity(query_texts.len());
    let mut vec_works = Vec::with_capacity(query_texts.len());
    for qi in 0..query_texts.len() {
        let res = hybrid_sq8.search(
            &query_texts[qi],
            &query_vecs[qi],
            &uncon_cfg,
            &mut sq8_scratch,
        );
        lex_works.push(res.anytime.lex_work_units as f64);
        vec_works.push(res.anytime.vec_work_units as f64);
        uncon_rankings.push(res.hits.into_iter().map(|h| h.doc_id).collect());
    }
    let uncon_eval = evaluate_rankings(&query_ids, &uncon_rankings, &dataset.qrels);
    let uncon_lat = benchmark_5rep_warm(
        query_texts.len(),
        cfg.warmup_reps,
        cfg.timed_reps,
        None,
        |qi| {
            let res = hybrid_sq8.search(
                &query_texts[qi],
                &query_vecs[qi],
                &uncon_cfg,
                &mut sq8_scratch,
            );
            res.anytime.sla_clipped
        },
    );
    lex_works.sort_by(|a, b| a.total_cmp(b));
    vec_works.sort_by(|a, b| a.total_cmp(b));
    let p90_lex_work = (percentile_sorted_f64(&lex_works, 0.90).round() as u64).max(32);
    let p90_vec_work = (percentile_sorted_f64(&vec_works, 0.90).round() as u64).max(32);

    // 4a. Deterministic Work-Unit Budget Sweep (Smooth Anytime vs Hard-Cutoff Control)
    let mut work_budget_sweep = Vec::new();
    let mut hard_cutoff_work_sweep = Vec::new();
    let mut retention_at_50pct = 0.0_f64;
    let mut hard_retention_at_50pct = 0.0_f64;
    let mut ef_contracted_at_50pct = 0.0_f64;
    let mut any_empty = false;

    for &frac in &cfg.work_budget_fractions {
        let lex_b = ((p90_lex_work as f64 * frac).round() as u64).max(16);
        let vec_b = ((p90_vec_work as f64 * frac).round() as u64).max(16);

        let smooth_cfg = HybridSearchConfig {
            anytime: AnytimeConfig {
                mode: BudgetMode::WorkUnits {
                    lex_budget: lex_b,
                    vec_budget: vec_b,
                },
                hnsw_ef_floor: Some(ef_floor_h4),
                hard_cutoff_only: false,
                ..AnytimeConfig::default()
            },
            ..uncon_cfg.clone()
        };
        let hard_cfg = HybridSearchConfig {
            anytime: AnytimeConfig {
                mode: BudgetMode::WorkUnits {
                    lex_budget: lex_b,
                    vec_budget: vec_b,
                },
                hnsw_ef_floor: Some(ef_floor_h4),
                hard_cutoff_only: true,
                ..AnytimeConfig::default()
            },
            ..uncon_cfg.clone()
        };

        let (mut smooth_pt, smooth_ev) = eval_work_budget_point(
            &hybrid_sq8,
            &query_ids,
            &query_texts,
            &query_vecs,
            &dataset.qrels,
            &smooth_cfg,
            &uncon_eval,
            frac,
            lex_b,
            vec_b,
            cfg,
            &mut sq8_scratch,
        );
        let (hard_pt, hard_ev) = eval_work_budget_point(
            &hybrid_sq8,
            &query_ids,
            &query_texts,
            &query_vecs,
            &dataset.qrels,
            &hard_cfg,
            &uncon_eval,
            frac,
            lex_b,
            vec_b,
            cfg,
            &mut sq8_scratch,
        );

        smooth_pt.bootstrap_vs_hard_cutoff = Some(paired_bootstrap(
            &format!("hard_work_{:.0}pct", frac * 100.0),
            &format!("smooth_work_{:.0}pct", frac * 100.0),
            "nDCG@10",
            &hard_ev.per_query_ndcg10,
            &smooth_ev.per_query_ndcg10,
            cfg.bootstrap_resamples,
            cfg.bootstrap_seed,
        ));

        if smooth_pt.empty_result_count > 0 {
            any_empty = true;
        }
        if (frac - 0.50).abs() < 1e-6 {
            retention_at_50pct = smooth_pt.ndcg10_retention_pct;
            hard_retention_at_50pct = hard_pt.ndcg10_retention_pct;
            ef_contracted_at_50pct = smooth_pt.ef_contracted_rate;
        }
        work_budget_sweep.push(smooth_pt);
        hard_cutoff_work_sweep.push(hard_pt);
    }

    // 4b. Wall-Clock SLA Sweep (Coupled Warm Pass + Smooth vs Hard-Cutoff Control)
    let mut wall_sla_sweep = Vec::new();
    let mut hard_cutoff_wall_sweep = Vec::new();
    let mut wall_sla_ok = false;

    for &mult in &cfg.wall_sla_multipliers {
        let raw_target_ms = uncon_lat.p95_ms.median * mult;
        let target_ms = raw_target_ms.max(0.25);
        let target_ms_floored = raw_target_ms < 0.25;
        let ctrl_us = ((target_ms * 1000.0 * 0.85).round() as u64).max(150);

        let smooth_cfg = HybridSearchConfig {
            anytime: AnytimeConfig {
                mode: BudgetMode::WallClock {
                    total_sla_us: ctrl_us,
                    lex_fraction: 0.45,
                },
                check_interval: 8,
                hnsw_ef_floor: Some(ef_floor_h4),
                hard_cutoff_only: false,
                ..AnytimeConfig::default()
            },
            ..uncon_cfg.clone()
        };
        let hard_cfg = HybridSearchConfig {
            anytime: AnytimeConfig {
                mode: BudgetMode::WallClock {
                    total_sla_us: ctrl_us,
                    lex_fraction: 0.45,
                },
                check_interval: 8,
                hnsw_ef_floor: Some(ef_floor_h4),
                hard_cutoff_only: true,
                ..AnytimeConfig::default()
            },
            ..uncon_cfg.clone()
        };

        let (mut smooth_pt, smooth_ev) = eval_wall_sla_point(
            &hybrid_sq8,
            &query_ids,
            &query_texts,
            &query_vecs,
            &dataset.qrels,
            &smooth_cfg,
            &uncon_eval,
            mult,
            target_ms,
            target_ms_floored,
            cfg,
            &mut sq8_scratch,
        );
        let (hard_pt, hard_ev) = eval_wall_sla_point(
            &hybrid_sq8,
            &query_ids,
            &query_texts,
            &query_vecs,
            &dataset.qrels,
            &hard_cfg,
            &uncon_eval,
            mult,
            target_ms,
            target_ms_floored,
            cfg,
            &mut sq8_scratch,
        );

        smooth_pt.bootstrap_vs_hard_cutoff = Some(paired_bootstrap(
            &format!("hard_sla_{mult:.2}x"),
            &format!("smooth_sla_{mult:.2}x"),
            "nDCG@10",
            &hard_ev.per_query_ndcg10,
            &smooth_ev.per_query_ndcg10,
            cfg.bootstrap_resamples,
            cfg.bootstrap_seed,
        ));

        if smooth_pt.empty_result_count > 0 {
            any_empty = true;
        }
        if (mult - 1.0).abs() < 1e-6 && smooth_pt.latency.sla_violation_rate <= 0.02 {
            wall_sla_ok = true;
        }
        wall_sla_sweep.push(smooth_pt);
        hard_cutoff_wall_sweep.push(hard_pt);
    }

    let h4_verdict = if !any_empty && retention_at_50pct >= 95.0 && wall_sla_ok {
        "PASS"
    } else if !any_empty && retention_at_50pct >= 95.0 {
        "PARTIAL_RETENTION_PASS_TIMER_JITTER"
    } else {
        "NULL_OR_FAIL"
    };

    let h4_anytime_sla = H4AnytimeSlaReport {
        lexical_mode: fast_mode_name.to_string(),
        ef_base: ef_base_h4,
        hnsw_ef_floor: ef_floor_h4,
        unconstrained_ndcg10: uncon_eval.macro_avg.ndcg_at_10,
        unconstrained_p50_ms: uncon_lat.p50_ms.median,
        unconstrained_p95_ms: uncon_lat.p95_ms.median,
        unconstrained_p99_ms: uncon_lat.p99_ms.median,
        unconstrained_p90_lex_work: p90_lex_work,
        unconstrained_p90_vec_work: p90_vec_work,
        work_budget_sweep,
        hard_cutoff_work_sweep,
        wall_sla_sweep,
        hard_cutoff_wall_sweep,
        retention_at_50pct_work: retention_at_50pct,
        hard_cutoff_retention_at_50pct_work: hard_retention_at_50pct,
        ef_contracted_rate_at_50pct_work: ef_contracted_at_50pct,
        hypothesis_verdict: h4_verdict.to_string(),
    };

    rss.sample();

    DatasetAblationReport {
        engine_version: ENGINE_VERSION.to_string(),
        bp_reordered: use_bp_reorder,
        fast_lexical_mode: fast_mode_name.to_string(),
        hnsw_config: cfg.hnsw_config,
        dataset_name: dataset.name.clone(),
        dataset_track: dataset.track.as_str().to_string(),
        model_backend,
        embedder_recipe,
        num_docs: dataset.docs.len(),
        num_queries: dataset.queries.len(),
        dataset_sha256s: merged_sha256s,
        index_logical_hash,
        embed_fit_encode_ms,
        lexical_build_ms,
        peak_rss_mib: rss.peak_mib(),
        baseline_b0,
        h1_bmw,
        h2_quant_hnsw,
        h3_fusion,
        h4_anytime_sla,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_work_budget_point(
    hybrid_sq8: &HybridIndex,
    query_ids: &[String],
    query_texts: &[String],
    query_vecs: &[Vec<f32>],
    qrels: &BTreeMap<String, BTreeMap<String, i32>>,
    run_cfg: &HybridSearchConfig,
    uncon_eval: &IrEvalResult,
    frac: f64,
    lex_b: u64,
    vec_b: u64,
    cfg: &SuiteConfig,
    sq8_scratch: &mut HybridScratch,
) -> (WorkBudgetPoint, IrEvalResult) {
    let mut rankings = Vec::with_capacity(query_texts.len());
    let mut empties = 0usize;
    let mut sum_ef_final = 0u64;
    let mut sum_ef_contracted = 0usize;
    let mut sum_max_gamma = 0.0_f64;

    for qi in 0..query_texts.len() {
        let res = hybrid_sq8.search(&query_texts[qi], &query_vecs[qi], run_cfg, sq8_scratch);
        if res.hits.is_empty() {
            empties += 1;
        }
        sum_ef_final += res.anytime.final_ef_eff as u64;
        if res.anytime.ef_contracted {
            sum_ef_contracted += 1;
        }
        sum_max_gamma += res.anytime.max_gamma_used as f64;
        rankings.push(res.hits.into_iter().map(|h| h.doc_id).collect());
    }
    let ev = evaluate_rankings(query_ids, &rankings, qrels);
    let lat = benchmark_5rep_warm(
        query_texts.len(),
        cfg.warmup_reps,
        cfg.timed_reps,
        None,
        |qi| {
            let res = hybrid_sq8.search(&query_texts[qi], &query_vecs[qi], run_cfg, sq8_scratch);
            res.anytime.sla_clipped
        },
    );
    let retention = if uncon_eval.macro_avg.ndcg_at_10 > 1e-9 {
        100.0 * ev.macro_avg.ndcg_at_10 / uncon_eval.macro_avg.ndcg_at_10
    } else {
        100.0
    };
    let qn = query_texts.len().max(1) as f64;
    let pt = WorkBudgetPoint {
        budget_fraction: frac,
        lex_work_budget: lex_b,
        vec_work_budget: vec_b,
        metrics: ev.macro_avg,
        ndcg10_retention_pct: retention,
        latency: lat,
        empty_result_count: empties,
        avg_final_ef_eff: (sum_ef_final as f64) / qn,
        ef_contracted_rate: (sum_ef_contracted as f64) / qn,
        avg_max_gamma: sum_max_gamma / qn,
        bootstrap_vs_unconstrained: paired_bootstrap(
            "unconstrained",
            &format!("work_{:.0}pct", frac * 100.0),
            "nDCG@10",
            &uncon_eval.per_query_ndcg10,
            &ev.per_query_ndcg10,
            cfg.bootstrap_resamples,
            cfg.bootstrap_seed,
        ),
        bootstrap_vs_hard_cutoff: None,
    };
    (pt, ev)
}

#[allow(clippy::too_many_arguments)]
fn eval_wall_sla_point(
    hybrid_sq8: &HybridIndex,
    query_ids: &[String],
    query_texts: &[String],
    query_vecs: &[Vec<f32>],
    qrels: &BTreeMap<String, BTreeMap<String, i32>>,
    run_cfg: &HybridSearchConfig,
    uncon_eval: &IrEvalResult,
    mult: f64,
    target_ms: f64,
    target_ms_floored: bool,
    cfg: &SuiteConfig,
    sq8_scratch: &mut HybridScratch,
) -> (WallSlaPoint, IrEvalResult) {
    let coupled = benchmark_warm_sla_coupled(
        query_texts.len(),
        cfg.warmup_reps,
        cfg.timed_reps,
        Some(target_ms),
        |qi| {
            let res = hybrid_sq8.search(&query_texts[qi], &query_vecs[qi], run_cfg, sq8_scratch);
            CoupledSlaQuerySample {
                sla_clipped: res.anytime.sla_clipped,
                ef_eff_final: res.anytime.final_ef_eff,
                ef_contracted: res.anytime.ef_contracted,
                max_gamma: res.anytime.max_gamma_used,
                doc_ids: res.hits.into_iter().map(|h| h.doc_id).collect(),
            }
        },
    );
    let ev = evaluate_rankings(query_ids, &coupled.median_rep_rankings, qrels);
    let retention = if uncon_eval.macro_avg.ndcg_at_10 > 1e-9 {
        100.0 * ev.macro_avg.ndcg_at_10 / uncon_eval.macro_avg.ndcg_at_10
    } else {
        100.0
    };
    let p99_over_sla = coupled.latency.p99_ms.median / target_ms.max(1e-6);
    let pt = WallSlaPoint {
        sla_multiplier: mult,
        sla_target_ms: target_ms,
        target_ms_floored,
        metrics: ev.macro_avg,
        ndcg10_retention_pct: retention,
        latency: coupled.latency,
        p99_over_sla_ratio: p99_over_sla,
        empty_result_count: coupled.median_rep_empty_count,
        avg_final_ef_eff: coupled.avg_final_ef_eff,
        ef_contracted_rate: coupled.ef_contracted_rate,
        avg_max_gamma: coupled.avg_max_gamma,
        bootstrap_vs_hard_cutoff: None,
    };
    (pt, ev)
}

type HnswTierAccuracy = (
    Vec<Vec<(u32, f32)>>,
    IrEvalResult,
    IrEvalResult,
    usize,
    usize,
);

#[allow(clippy::too_many_arguments)]
fn eval_hnsw_tier_accuracy(
    hnsw: &HnswIndex,
    ef_search_override: Option<usize>,
    doc_ids: &[String],
    query_ids: &[String],
    query_vecs: &[Vec<f32>],
    qrels: &BTreeMap<String, BTreeMap<String, i32>>,
    bmw_raw_lists: &[Vec<(u32, f32)>],
    query_s_idfs: &[f32],
    query_tmax_lex: &[f32],
    cfg: &SuiteConfig,
) -> HnswTierAccuracy {
    let mut vec_scratch = HnswSearchScratch::new(hnsw.store.num_vectors());
    let mut dense_raw = Vec::with_capacity(query_vecs.len());
    let mut dense_rankings = Vec::with_capacity(query_vecs.len());
    let mut hyb_rankings = Vec::with_capacity(query_vecs.len());
    let edaf_strat = FusionStrategy::Edaf(cfg.edaf_config);
    let mut observed_ef_base = 0usize;
    let mut max_rescore_evals = 0usize;

    for qi in 0..query_vecs.len() {
        let mut ctrl = AnytimeController::new(AnytimeConfig::unconstrained());
        let (hits, st) = hnsw.search(
            &query_vecs[qi],
            cfg.top_k,
            ef_search_override,
            &mut ctrl,
            &mut vec_scratch,
        );
        observed_ef_base = st.ef_base;
        max_rescore_evals = max_rescore_evals.max(st.rescore_evals as usize);
        dense_rankings.push(
            hits.iter()
                .map(|&(id, _)| doc_ids[id as usize].clone())
                .collect(),
        );
        let ctx = FusionContext {
            query_idf_specificity: query_s_idfs[qi],
            theoretical_max_lex: Some(query_tmax_lex[qi]),
        };
        let fused = fuse_rankings(&edaf_strat, &bmw_raw_lists[qi], &hits, cfg.top_k, ctx);
        hyb_rankings.push(
            fused
                .results
                .into_iter()
                .map(|(id, _)| doc_ids[id as usize].clone())
                .collect(),
        );
        dense_raw.push(hits);
    }

    let dense_eval = evaluate_rankings(query_ids, &dense_rankings, qrels);
    let hyb_eval = evaluate_rankings(query_ids, &hyb_rankings, qrels);
    (
        dense_raw,
        dense_eval,
        hyb_eval,
        observed_ef_base,
        max_rescore_evals,
    )
}

/// Partition queries into tie-respecting `S_idf(q)` strata so tied values (especially the
/// `S_idf == 1.0` singleton plateau) are NEVER arbitrarily split by query ID (Gate 6 Stats P0-3).
fn compute_tie_respecting_idf_strata(
    s_idfs: &[f32],
    lambdas: &[f64],
    all_method_ndcg10: &BTreeMap<String, Vec<f64>>,
    best_cc_name: &str,
    dbsf_key: &str,
    bootstrap_resamples: usize,
    bootstrap_seed: u64,
) -> Vec<IdfStratumSlice> {
    let n = s_idfs.len();
    if n == 0 {
        return Vec::new();
    }

    let mut below_top: Vec<usize> = Vec::new();
    let mut singleton_top: Vec<usize> = Vec::new();
    for (i, &s) in s_idfs.iter().enumerate() {
        if s >= 1.0 - 1e-6 {
            singleton_top.push(i);
        } else {
            below_top.push(i);
        }
    }
    below_top.sort_by(|&a, &b| s_idfs[a].total_cmp(&s_idfs[b]).then_with(|| a.cmp(&b)));

    // Group `below_top` into exact tie-blocks so no split ever cuts across identical S_idf values.
    let mut tie_blocks: Vec<Vec<usize>> = Vec::new();
    for idx in below_top {
        if let Some(last) = tie_blocks.last_mut() {
            if (s_idfs[idx] - s_idfs[last[0]]).abs() <= 1e-6 {
                last.push(idx);
                continue;
            }
        }
        tie_blocks.push(vec![idx]);
    }

    let target_lower_bins = if singleton_top.is_empty() {
        5usize
    } else {
        4usize
    };
    let lower_total: usize = tie_blocks.iter().map(Vec::len).sum();
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();

    if lower_total > 0 {
        let mut current: Vec<usize> = Vec::new();
        let mut assigned = 0usize;
        let mut bin_idx = 0usize;
        for blk in tie_blocks {
            let target_end = ((bin_idx + 1) * lower_total) / target_lower_bins.max(1);
            if !current.is_empty() && bin_idx + 1 < target_lower_bins && assigned >= target_end {
                groups.push((format!("S{}", bin_idx + 1), current));
                current = Vec::new();
                bin_idx += 1;
            }
            assigned += blk.len();
            current.extend(blk);
        }
        if !current.is_empty() {
            groups.push((format!("S{}", groups.len() + 1), current));
        }
    }
    if !singleton_top.is_empty() {
        groups.push(("S_max (S_idf=1.0)".to_string(), singleton_top));
    }

    let rrf60_vec = &all_method_ndcg10["rrf_k60"];
    let rrf10_vec = &all_method_ndcg10["rrf_k10"];
    let dbsf_vec = &all_method_ndcg10[dbsf_key];
    let best_cc_vec = &all_method_ndcg10[best_cc_name];
    let edaf_vec = &all_method_ndcg10["edaf"];

    let mut out = Vec::with_capacity(groups.len());
    for (g_idx, (label, idxs)) in groups.into_iter().enumerate() {
        let cnt = idxs.len().max(1) as f64;
        let mut s_min = f32::INFINITY;
        let mut s_max = f32::NEG_INFINITY;
        for &i in &idxs {
            if s_idfs[i] < s_min {
                s_min = s_idfs[i];
            }
            if s_idfs[i] > s_max {
                s_max = s_idfs[i];
            }
        }
        let mut method_ndcg10 = BTreeMap::new();
        let mut best_method_name = String::new();
        let mut best_method_ndcg10 = f64::NEG_INFINITY;
        for (mname, vals) in all_method_ndcg10 {
            let mean = idxs.iter().map(|&i| vals[i]).sum::<f64>() / cnt;
            if mean > best_method_ndcg10 {
                best_method_ndcg10 = mean;
                best_method_name = mname.clone();
            }
            method_ndcg10.insert(mname.clone(), mean);
        }

        let sub = |v: &[f64]| -> Vec<f64> { idxs.iter().map(|&i| v[i]).collect() };
        let sub_edaf = sub(edaf_vec);
        let sub_rrf60 = sub(rrf60_vec);
        let sub_rrf10 = sub(rrf10_vec);
        let sub_dbsf = sub(dbsf_vec);
        let sub_cc = sub(best_cc_vec);

        let rrf60_m = method_ndcg10["rrf_k60"];
        let rrf10_m = method_ndcg10["rrf_k10"];
        let cc_m = method_ndcg10[best_cc_name];
        let dbsf_m = method_ndcg10[dbsf_key];
        let edaf_m = method_ndcg10["edaf"];
        let lam_m = idxs.iter().map(|&i| lambdas[i]).sum::<f64>() / cnt;

        out.push(IdfStratumSlice {
            stratum_index: g_idx + 1,
            label,
            num_queries: idxs.len(),
            s_idf_min: s_min,
            s_idf_max: s_max,
            mean_edaf_lambda: lam_m,
            method_ndcg10,
            best_method_name,
            best_method_ndcg10,
            rrf10_ndcg10: rrf10_m,
            rrf60_ndcg10: rrf60_m,
            best_cc_ndcg10: cc_m,
            dbsf_ndcg10: dbsf_m,
            edaf_ndcg10: edaf_m,
            delta_edaf_vs_rrf60: edaf_m - rrf60_m,
            edaf_vs_rrf60: paired_bootstrap(
                "rrf_k60",
                "edaf",
                "nDCG@10",
                &sub_rrf60,
                &sub_edaf,
                bootstrap_resamples,
                bootstrap_seed,
            ),
            edaf_vs_rrf10: paired_bootstrap(
                "rrf_k10",
                "edaf",
                "nDCG@10",
                &sub_rrf10,
                &sub_edaf,
                bootstrap_resamples,
                bootstrap_seed,
            ),
            edaf_vs_dbsf: paired_bootstrap(
                dbsf_key,
                "edaf",
                "nDCG@10",
                &sub_dbsf,
                &sub_edaf,
                bootstrap_resamples,
                bootstrap_seed,
            ),
            edaf_vs_best_cc: paired_bootstrap(
                best_cc_name,
                "edaf",
                "nDCG@10",
                &sub_cc,
                &sub_edaf,
                bootstrap_resamples,
                bootstrap_seed,
            ),
        });
    }

    // Apply Holm-Bonferroni across all strata within each comparison family.
    {
        let mut r60: Vec<&mut BootstrapComparison> =
            out.iter_mut().map(|s| &mut s.edaf_vs_rrf60).collect();
        apply_holm_bonferroni(&mut r60);
        let mut r10: Vec<&mut BootstrapComparison> =
            out.iter_mut().map(|s| &mut s.edaf_vs_rrf10).collect();
        apply_holm_bonferroni(&mut r10);
        let mut db: Vec<&mut BootstrapComparison> =
            out.iter_mut().map(|s| &mut s.edaf_vs_dbsf).collect();
        apply_holm_bonferroni(&mut db);
        let mut cc: Vec<&mut BootstrapComparison> =
            out.iter_mut().map(|s| &mut s.edaf_vs_best_cc).collect();
        apply_holm_bonferroni(&mut cc);
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn compute_intent_slices(
    queries: &[crate::beir_loader::EvalQuery],
    s_idfs: &[f32],
    lambdas: &[f64],
    lex: &IrEvalResult,
    dense: &IrEvalResult,
    rrf10: &IrEvalResult,
    rrf60: &IrEvalResult,
    dbsf: &IrEvalResult,
    best_cc: &IrEvalResult,
    edaf: &IrEvalResult,
    bootstrap_resamples: usize,
    bootstrap_seed: u64,
) -> Vec<IntentSlice> {
    let mut groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, q) in queries.iter().enumerate() {
        groups.entry(q.intent.as_str()).or_default().push(i);
    }
    let mut out = Vec::new();
    for (intent, idxs) in groups {
        let cnt = idxs.len().max(1) as f64;
        let sub_rrf60: Vec<f64> = idxs.iter().map(|&i| rrf60.per_query_ndcg10[i]).collect();
        let sub_edaf: Vec<f64> = idxs.iter().map(|&i| edaf.per_query_ndcg10[i]).collect();
        out.push(IntentSlice {
            intent: intent.to_string(),
            num_queries: idxs.len(),
            mean_s_idf: idxs.iter().map(|&i| s_idfs[i] as f64).sum::<f64>() / cnt,
            mean_edaf_lambda: idxs.iter().map(|&i| lambdas[i]).sum::<f64>() / cnt,
            lexical_ndcg10: idxs.iter().map(|&i| lex.per_query_ndcg10[i]).sum::<f64>() / cnt,
            dense_ndcg10: idxs.iter().map(|&i| dense.per_query_ndcg10[i]).sum::<f64>() / cnt,
            rrf10_ndcg10: idxs.iter().map(|&i| rrf10.per_query_ndcg10[i]).sum::<f64>() / cnt,
            rrf60_ndcg10: idxs.iter().map(|&i| rrf60.per_query_ndcg10[i]).sum::<f64>() / cnt,
            dbsf_ndcg10: idxs.iter().map(|&i| dbsf.per_query_ndcg10[i]).sum::<f64>() / cnt,
            best_cc_ndcg10: idxs
                .iter()
                .map(|&i| best_cc.per_query_ndcg10[i])
                .sum::<f64>()
                / cnt,
            edaf_ndcg10: idxs.iter().map(|&i| edaf.per_query_ndcg10[i]).sum::<f64>() / cnt,
            lexical_recall100: idxs
                .iter()
                .map(|&i| lex.per_query_recall100[i])
                .sum::<f64>()
                / cnt,
            dense_recall100: idxs
                .iter()
                .map(|&i| dense.per_query_recall100[i])
                .sum::<f64>()
                / cnt,
            rrf60_recall100: idxs
                .iter()
                .map(|&i| rrf60.per_query_recall100[i])
                .sum::<f64>()
                / cnt,
            edaf_recall100: idxs
                .iter()
                .map(|&i| edaf.per_query_recall100[i])
                .sum::<f64>()
                / cnt,
            edaf_vs_rrf60: paired_bootstrap(
                "rrf_k60",
                "edaf",
                "nDCG@10",
                &sub_rrf60,
                &sub_edaf,
                bootstrap_resamples,
                bootstrap_seed,
            ),
        });
    }
    out
}

/// Convert a dataset ablation report into structured JSONL hypothesis log entries (`H1..H4`).
pub fn extract_hypothesis_log(report: &DatasetAblationReport) -> Vec<HypothesisLogEntry> {
    vec![
        HypothesisLogEntry {
            dataset_name: report.dataset_name.clone(),
            dataset_track: report.dataset_track.clone(),
            model_backend: report.model_backend.clone(),
            hypothesis_id: "H1_BMW".to_string(),
            verdict: report.h1_bmw.hypothesis_verdict.clone(),
            summary: format!(
                "mode={} k={} exact={}/{}, max_diff={:.2e}, p95_speedup={:.2}x, posting_red={:.2}x",
                report.h1_bmw.fast_mode_name,
                report.h1_bmw.eval_k,
                report.h1_bmw.exact_top10_matches,
                report.h1_bmw.total_queries,
                report.h1_bmw.max_top10_score_diff,
                report.h1_bmw.p95_speedup,
                report.h1_bmw.posting_reduction_ratio
            ),
            primary_metric: report.h1_bmw.p95_speedup,
            secondary_metric: report.h1_bmw.ndcg10_diff,
        },
        HypothesisLogEntry {
            dataset_name: report.dataset_name.clone(),
            dataset_track: report.dataset_track.clone(),
            model_backend: report.model_backend.clone(),
            hypothesis_id: "H2_QUANT_HNSW".to_string(),
            verdict: report.h2_quant_hnsw.hypothesis_verdict.clone(),
            summary: format!(
                "ef={} sq8_ram={:.2}x (loss={:+.4}), bq1_nav_ram={:.2}x (2k_loss={:+.4}, 4k_vs_ef400={:+.4})",
                report.h2_quant_hnsw.matched_ef_search,
                report.h2_quant_hnsw.sq8_ram_reduction,
                report.h2_quant_hnsw.sq8_ndcg10_loss,
                report.h2_quant_hnsw.bq1_nav_ram_reduction,
                report.h2_quant_hnsw.bq1_2k_sq8_ndcg10_loss,
                report.h2_quant_hnsw.bq1_sq8_4k_vs_matched_fp32_ef400_loss
            ),
            primary_metric: report.h2_quant_hnsw.sq8_ram_reduction,
            secondary_metric: report.h2_quant_hnsw.sq8_ndcg10_loss,
        },
        HypothesisLogEntry {
            dataset_name: report.dataset_name.clone(),
            dataset_track: report.dataset_track.clone(),
            model_backend: report.model_backend.clone(),
            hypothesis_id: "H3_EDAF".to_string(),
            verdict: report.h3_fusion.hypothesis_verdict.clone(),
            summary: format!(
                "edaf_vs_rrf60={:+.4} [{:+.4},{:+.4}] p={:.4}; vs_rrf10={:+.4}; vs_best_cc({})={:+.4}; vs_dbsf={:+.4}; p99_oh={:.4}ms",
                report.h3_fusion.edaf_vs_rrf60.delta,
                report.h3_fusion.edaf_vs_rrf60.ci_low_95,
                report.h3_fusion.edaf_vs_rrf60.ci_high_95,
                report.h3_fusion.edaf_vs_rrf60.p_value_two_sided,
                report.h3_fusion.edaf_vs_rrf10.delta,
                report.h3_fusion.best_cc_name,
                report.h3_fusion.edaf_vs_best_cc.delta,
                report.h3_fusion.edaf_vs_dbsf.delta,
                report.h3_fusion.edaf_overhead_p99_ms
            ),
            primary_metric: report.h3_fusion.edaf_vs_rrf60.delta,
            secondary_metric: report.h3_fusion.edaf_overhead_p99_ms,
        },
        HypothesisLogEntry {
            dataset_name: report.dataset_name.clone(),
            dataset_track: report.dataset_track.clone(),
            model_backend: report.model_backend.clone(),
            hypothesis_id: "H4_ANYTIME_SLA".to_string(),
            verdict: report.h4_anytime_sla.hypothesis_verdict.clone(),
            summary: format!(
                "50pct_work_ret={:.2}% (hard={:.2}%, ef_contracted={:.1}%), uncon_p95={:.3}ms, uncon_p99={:.3}ms",
                report.h4_anytime_sla.retention_at_50pct_work,
                report.h4_anytime_sla.hard_cutoff_retention_at_50pct_work,
                report.h4_anytime_sla.ef_contracted_rate_at_50pct_work * 100.0,
                report.h4_anytime_sla.unconstrained_p95_ms,
                report.h4_anytime_sla.unconstrained_p99_ms
            ),
            primary_metric: report.h4_anytime_sla.retention_at_50pct_work,
            secondary_metric: report.h4_anytime_sla.unconstrained_p99_ms,
        },
    ]
}

/// Single lexical execution mode benchmark inside the H5 BP reordering ablation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BpModeBenchmark {
    pub mode_name: String,
    pub eval_k: usize,
    pub bp_reordered: bool,
    pub exact_top10_matches: usize,
    pub total_queries: usize,
    pub max_top10_score_diff: f32,
    pub ndcg_at_10: f64,
    pub avg_blocks_decoded: f64,
    pub avg_blocks_skipped: f64,
    pub avg_postings_evaluated: f64,
    pub posting_reduction_ratio: f64,
    pub latency: LatencyReport,
    pub p50_speedup_vs_unsorted_exh: f64,
    pub p95_speedup_vs_unsorted_exh: f64,
    pub p99_speedup_vs_unsorted_exh: f64,
    pub p50_speedup_vs_bp_exh: f64,
    pub p95_speedup_vs_bp_exh: f64,
    pub p99_speedup_vs_bp_exh: f64,
}

/// Complete H5 Recursive Graph Bisection (BP) docID reordering report for one dataset
/// with interleaved 6-mode timing (`unsorted/bp` x `exhaustive/bmw/bmm`) at both `k=10` and `k=100`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BpDatasetReport {
    pub engine_version: String,
    pub dataset_name: String,
    pub dataset_track: String,
    pub num_docs: usize,
    pub num_queries: usize,
    pub dataset_sha256s: BTreeMap<String, String>,
    pub unsorted_payload_bytes: usize,
    pub bp_payload_bytes: usize,
    pub payload_compression_ratio: f64,
    pub payload_bytes_saved_pct: f64,
    pub initial_log_gap_bits: f64,
    pub reordered_log_gap_bits: f64,
    pub log_gap_reduction_pct: f64,
    pub bp_build_ms: f64,
    pub peak_rss_mib: f64,
    pub modes: Vec<BpModeBenchmark>,
    pub modes_k100: Vec<BpModeBenchmark>,
    pub best_bp_mode: String,
    pub best_bp_p95_speedup: f64,
    pub best_bp_p50_speedup: f64,
    pub hypothesis_verdict: String,
}

#[allow(clippy::too_many_arguments)]
fn benchmark_bp_modes_at_k(
    unsorted: &InvertedIndex,
    bp_idx: &InvertedIndex,
    doc_ids: &[String],
    query_ids: &[String],
    query_texts: &[String],
    qrels: &BTreeMap<String, BTreeMap<String, i32>>,
    eval_k: usize,
    warmup_reps: usize,
    timed_reps: usize,
) -> Vec<BpModeBenchmark> {
    let specs: [(&str, &InvertedIndex, LexicalSearchMode, bool); 6] = [
        (
            "unsorted_exhaustive",
            unsorted,
            LexicalSearchMode::ExhaustiveBm25Plus,
            false,
        ),
        (
            "unsorted_bmw",
            unsorted,
            LexicalSearchMode::BlockMaxWand,
            false,
        ),
        (
            "unsorted_bmm",
            unsorted,
            LexicalSearchMode::BlockMaxMaxScore,
            false,
        ),
        (
            "bp_exhaustive",
            bp_idx,
            LexicalSearchMode::ExhaustiveBm25Plus,
            true,
        ),
        ("bp_bmw", bp_idx, LexicalSearchMode::BlockMaxWand, true),
        ("bp_bmm", bp_idx, LexicalSearchMode::BlockMaxMaxScore, true),
    ];

    let mut scratch = LexicalScratch::new(doc_ids.len());
    let mut oracle_hits: Vec<Vec<(u32, f32)>> = Vec::with_capacity(query_texts.len());
    let mut oracle_postings = 0u64;

    let mut exact_counts = [0usize; 6];
    let mut max_diffs = [0.0_f32; 6];
    let mut ndcgs = [0.0_f64; 6];
    let mut tot_blks = [0u64; 6];
    let mut tot_skips = [0u64; 6];
    let mut tot_posts = [0u64; 6];

    for (m_idx, &(_, idx, mode, _)) in specs.iter().enumerate() {
        let mut rankings = Vec::with_capacity(query_texts.len());
        for (qi, qt) in query_texts.iter().enumerate() {
            let mut c = AnytimeController::new(AnytimeConfig::unconstrained());
            let (hits, st) = idx.search(qt, eval_k, mode, &mut c, &mut scratch);
            tot_blks[m_idx] += st.blocks_decoded;
            tot_skips[m_idx] += st.blocks_skipped;
            tot_posts[m_idx] += st.postings_evaluated;

            if m_idx == 0 {
                oracle_postings += st.postings_evaluated;
                exact_counts[0] += 1;
                oracle_hits.push(hits.clone());
            } else {
                let ref_hits = &oracle_hits[qi];
                let check_n = ref_hits.len().min(10);
                let mut ok = hits.len() >= check_n;
                if ok {
                    for (a, b) in ref_hits.iter().take(check_n).zip(hits.iter().take(check_n)) {
                        let diff = (a.1 - b.1).abs();
                        if diff > max_diffs[m_idx] {
                            max_diffs[m_idx] = diff;
                        }
                        if a.0 != b.0 || diff > 1e-6 {
                            ok = false;
                        }
                    }
                }
                if ok {
                    exact_counts[m_idx] += 1;
                }
            }
            rankings.push(
                hits.iter()
                    .map(|&(id, _)| doc_ids[id as usize].clone())
                    .collect(),
            );
        }
        let ev = evaluate_rankings(query_ids, &rankings, qrels);
        ndcgs[m_idx] = ev.macro_avg.ndcg_at_10;
    }

    // Interleaved 6-mode timing so all 6 modes experience identical thermal/CPU state (Gate 6 P0-2)
    let lats = benchmark_interleaved_warm(
        6,
        query_texts.len(),
        warmup_reps,
        timed_reps,
        |m_idx, qi| {
            let (_, idx, mode, _) = specs[m_idx];
            let mut c = AnytimeController::new(AnytimeConfig::unconstrained());
            let _ = idx.search(&query_texts[qi], eval_k, mode, &mut c, &mut scratch);
            false
        },
    );

    let qn = query_texts.len().max(1) as f64;
    let u_exh = &lats[0];
    let bp_exh = &lats[3];

    specs
        .iter()
        .enumerate()
        .map(|(m_idx, &(name, _, _, is_bp))| {
            let lat = &lats[m_idx];
            BpModeBenchmark {
                mode_name: name.to_string(),
                eval_k,
                bp_reordered: is_bp,
                exact_top10_matches: exact_counts[m_idx],
                total_queries: query_texts.len(),
                max_top10_score_diff: max_diffs[m_idx],
                ndcg_at_10: ndcgs[m_idx],
                avg_blocks_decoded: tot_blks[m_idx] as f64 / qn,
                avg_blocks_skipped: tot_skips[m_idx] as f64 / qn,
                avg_postings_evaluated: tot_posts[m_idx] as f64 / qn,
                posting_reduction_ratio: (oracle_postings as f64)
                    / (tot_posts[m_idx].max(1) as f64),
                latency: lat.clone(),
                p50_speedup_vs_unsorted_exh: u_exh.p50_ms.median / lat.p50_ms.median.max(1e-9),
                p95_speedup_vs_unsorted_exh: u_exh.p95_ms.median / lat.p95_ms.median.max(1e-9),
                p99_speedup_vs_unsorted_exh: u_exh.p99_ms.median / lat.p99_ms.median.max(1e-9),
                p50_speedup_vs_bp_exh: bp_exh.p50_ms.median / lat.p50_ms.median.max(1e-9),
                p95_speedup_vs_bp_exh: bp_exh.p95_ms.median / lat.p95_ms.median.max(1e-9),
                p99_speedup_vs_bp_exh: bp_exh.p99_ms.median / lat.p99_ms.median.max(1e-9),
            }
        })
        .collect()
}

/// Execute H5 Recursive Graph Bisection (BP) docID reordering ablation comparing ALL 6 modes:
/// `unsorted_exhaustive`, `unsorted_bmw`, `unsorted_bmm`, `bp_exhaustive`, `bp_bmw`, `bp_bmm`
/// with thermal cooldown and interleaved repetition scheduling at both `k=10` and `k=100`.
pub fn run_bp_ablation(dataset: &EvalDataset, cfg: &SuiteConfig) -> BpDatasetReport {
    let mut rss = PeakRssTracker::new();
    let analyzer = Analyzer::default();
    let doc_ids: Vec<String> = dataset.docs.iter().map(|d| d.id.clone()).collect();
    let doc_texts: Vec<String> = dataset.docs.iter().map(|d| d.full_text()).collect();
    let query_ids: Vec<String> = dataset.queries.iter().map(|q| q.id.clone()).collect();
    let query_texts: Vec<String> = dataset.queries.iter().map(|q| q.text.clone()).collect();

    let unsorted = InvertedIndex::build(&doc_texts, analyzer.clone(), cfg.bm25_params);
    rss.sample();
    let (bp_idx, bp_res) = InvertedIndex::build_with_bp_reorder(
        &doc_texts,
        analyzer,
        cfg.bm25_params,
        BpConfig::default(),
    );
    rss.sample();

    // Thermal cooldown after CPU-intensive BP bisection so timed reps start quiescent.
    thread::sleep(Duration::from_secs(2));

    let unsorted_payload_bytes = unsorted.postings_payload_bytes();
    let bp_payload_bytes = bp_idx.postings_payload_bytes();
    let payload_compression_ratio =
        (unsorted_payload_bytes as f64) / (bp_payload_bytes.max(1) as f64);
    let payload_bytes_saved_pct = if unsorted_payload_bytes > 0 {
        100.0 * ((unsorted_payload_bytes as f64) - (bp_payload_bytes as f64))
            / (unsorted_payload_bytes as f64)
    } else {
        0.0
    };

    let modes = benchmark_bp_modes_at_k(
        &unsorted,
        &bp_idx,
        &doc_ids,
        &query_ids,
        &query_texts,
        &dataset.qrels,
        10,
        cfg.warmup_reps,
        cfg.timed_reps,
    );
    rss.sample();

    let modes_k100 = benchmark_bp_modes_at_k(
        &unsorted,
        &bp_idx,
        &doc_ids,
        &query_ids,
        &query_texts,
        &dataset.qrels,
        100,
        cfg.warmup_reps,
        cfg.timed_reps,
    );
    rss.sample();

    let mut best_bp_mode = "bp_bmm".to_string();
    let mut best_bp_p95_speedup = 0.0_f64;
    let mut best_bp_p50_speedup = 0.0_f64;
    let mut all_bp_exact = true;

    for m in &modes {
        if m.bp_reordered && m.exact_top10_matches != query_texts.len() {
            all_bp_exact = false;
        }
        if (m.mode_name == "bp_bmw" || m.mode_name == "bp_bmm")
            && m.p95_speedup_vs_unsorted_exh > best_bp_p95_speedup
        {
            best_bp_p95_speedup = m.p95_speedup_vs_unsorted_exh;
            best_bp_p50_speedup = m.p50_speedup_vs_unsorted_exh;
            best_bp_mode = m.mode_name.clone();
        }
    }

    let verdict = if all_bp_exact && best_bp_p95_speedup >= 2.0 && payload_bytes_saved_pct > 5.0 {
        "PASS"
    } else if all_bp_exact && best_bp_p95_speedup > 1.0 && payload_bytes_saved_pct > 0.0 {
        "PARTIAL_SPEEDUP_AND_COMPRESSION"
    } else {
        "NULL_OR_FAIL"
    };

    BpDatasetReport {
        engine_version: ENGINE_VERSION.to_string(),
        dataset_name: dataset.name.clone(),
        dataset_track: dataset.track.as_str().to_string(),
        num_docs: dataset.docs.len(),
        num_queries: dataset.queries.len(),
        dataset_sha256s: dataset.file_sha256s.clone(),
        unsorted_payload_bytes,
        bp_payload_bytes,
        payload_compression_ratio,
        payload_bytes_saved_pct,
        initial_log_gap_bits: bp_res.initial_log_gap_bits,
        reordered_log_gap_bits: bp_res.reordered_log_gap_bits,
        log_gap_reduction_pct: bp_res.log_gap_reduction_pct,
        bp_build_ms: bp_res.build_ms,
        peak_rss_mib: rss.peak_mib(),
        modes,
        modes_k100,
        best_bp_mode,
        best_bp_p95_speedup,
        best_bp_p50_speedup,
        hypothesis_verdict: verdict.to_string(),
    }
}

/// Extract structured H5 JSONL entry from a BP reordering report.
pub fn extract_h5_log(report: &BpDatasetReport) -> HypothesisLogEntry {
    HypothesisLogEntry {
        dataset_name: report.dataset_name.clone(),
        dataset_track: report.dataset_track.clone(),
        model_backend: "lexical_bm25_plus_bp".to_string(),
        hypothesis_id: "H5_BP_REORDER".to_string(),
        verdict: report.hypothesis_verdict.clone(),
        summary: format!(
            "best={} p50={:.2}x p95={:.2}x, payload_saved={:.1}% ({:.2}x), log_gap_red={:.1}%, bp_build={:.0}ms",
            report.best_bp_mode,
            report.best_bp_p50_speedup,
            report.best_bp_p95_speedup,
            report.payload_bytes_saved_pct,
            report.payload_compression_ratio,
            report.log_gap_reduction_pct,
            report.bp_build_ms
        ),
        primary_metric: report.best_bp_p95_speedup,
        secondary_metric: report.payload_bytes_saved_pct,
    }
}

/// Extract structured H6 JSONL entry from a Track R-Neural dataset ablation report.
pub fn extract_h6_log(report: &DatasetAblationReport) -> HypothesisLogEntry {
    let bm25 = report
        .h3_fusion
        .methods
        .iter()
        .find(|m| m.name == "lexical_bm25_plus")
        .map_or(0.0, |m| m.metrics.ndcg_at_10);
    let dense = report
        .h3_fusion
        .methods
        .iter()
        .find(|m| m.name == "dense_fp32_hnsw")
        .map_or(0.0, |m| m.metrics.ndcg_at_10);
    let rrf60 = report
        .h3_fusion
        .methods
        .iter()
        .find(|m| m.name == "rrf_k60")
        .map_or(0.0, |m| m.metrics.ndcg_at_10);
    let dbsf = report
        .h3_fusion
        .methods
        .iter()
        .find(|m| m.name.starts_with("dbsf_"))
        .map_or(0.0, |m| m.metrics.ndcg_at_10);
    let edaf = report
        .h3_fusion
        .methods
        .iter()
        .find(|m| m.name == "edaf")
        .map_or(0.0, |m| m.metrics.ndcg_at_10);

    HypothesisLogEntry {
        dataset_name: report.dataset_name.clone(),
        dataset_track: "real_public_beir_neural".to_string(),
        model_backend: report.model_backend.clone(),
        hypothesis_id: "H6_NEURAL_EDAF".to_string(),
        verdict: report.h3_fusion.hypothesis_verdict.clone(),
        summary: format!(
            "bm25={:.4}, bge_dense={:.4}, rrf60={:.4}, dbsf={:.4}, edaf={:.4} (vs_rrf60={:+.4} [{:+.4},{:+.4}] p={:.4}; vs_rrf10={:+.4}; vs_best_cc({})={:+.4})",
            bm25,
            dense,
            rrf60,
            dbsf,
            edaf,
            report.h3_fusion.edaf_vs_rrf60.delta,
            report.h3_fusion.edaf_vs_rrf60.ci_low_95,
            report.h3_fusion.edaf_vs_rrf60.ci_high_95,
            report.h3_fusion.edaf_vs_rrf60.p_value_two_sided,
            report.h3_fusion.edaf_vs_rrf10.delta,
            report.h3_fusion.best_cc_name,
            report.h3_fusion.edaf_vs_best_cc.delta
        ),
        primary_metric: edaf,
        secondary_metric: report.h3_fusion.edaf_vs_rrf60.delta,
    }
}

/// Write `SHA256SUMS.json` over every emitted artifact file in `results_dir`.
pub fn write_sha256sums(results_dir: &Path) -> std::io::Result<BTreeMap<String, String>> {
    let mut sums = BTreeMap::new();
    for entry in fs::read_dir(results_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
                if fname == "SHA256SUMS.json" {
                    continue;
                }
                let bytes = fs::read(&path)?;
                sums.insert(fname.to_string(), sha256_bytes(&bytes));
            }
        }
    }
    let json = serde_json::to_string_pretty(&sums).map_err(std::io::Error::other)?;
    fs::write(results_dir.join("SHA256SUMS.json"), json)?;
    Ok(sums)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tie_respecting_idf_strata_never_splits_tied_singleton_plateau() {
        // Gate 6 Stats P0-3 regression: 60 tied S_idf == 1.0 queries must stay in ONE undivided stratum!
        let mut s_idfs = Vec::new();
        for i in 0..40 {
            s_idfs.push(0.4 + (i as f32) * 0.01);
        }
        s_idfs.resize(100, 1.0);
        let n = s_idfs.len();
        let lambdas = vec![0.6; n];
        let mut methods = BTreeMap::new();
        for name in ["rrf_k60", "rrf_k10", "dbsf_a0.5", "cc_minmax_a0.5", "edaf"] {
            methods.insert(name.to_string(), vec![0.5; n]);
        }
        let strata = compute_tie_respecting_idf_strata(
            &s_idfs,
            &lambdas,
            &methods,
            "cc_minmax_a0.5",
            "dbsf_a0.5",
            200,
            42,
        );
        let top = strata.last().expect("non-empty strata");
        assert_eq!(top.label, "S_max (S_idf=1.0)");
        assert_eq!(top.num_queries, 60);
        assert!((top.s_idf_min - 1.0).abs() < 1e-6);
        assert!((top.s_idf_max - 1.0).abs() < 1e-6);
        // Ensure zero other strata contain S_idf == 1.0
        for s in &strata[..strata.len() - 1] {
            assert!(s.s_idf_max < 1.0 - 1e-6);
        }
        assert!(top.edaf_vs_rrf60.p_value_holm_bonferroni.is_some());
    }
}
