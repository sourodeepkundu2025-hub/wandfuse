//! Frozen-baseline `/autoresearch` ablation runner (`B0` + `H1..H4`) with canonical
//! receipt emission (`baseline_receipt.json`, `HYPOTHESIS_LOG.jsonl`, `SHA256SUMS.json`).

use crate::beir_loader::EvalDataset;
use crate::bootstrap::{paired_bootstrap, BootstrapComparison};
use crate::embedder::{
    DeterministicLocalEmbedder, EmbedderConfig, EMBEDDER_RECIPE, MODEL_BACKEND_LOCAL,
};
use crate::latency::{benchmark_5rep_warm, percentile_sorted_f64, LatencyReport, PeakRssTracker};
use crate::metrics::{evaluate_rankings, IrEvalResult, IrMetrics};
use crate::neural_loader::PrecomputedEmbeddings;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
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
    Bq1RescoreTier, HnswConfig, HnswIndex, HnswSearchScratch, QuantMode, VectorMemoryStats,
};
use wandfuse_core::{HybridIndex, HybridScratch, HybridSearchConfig};

/// Suite-wide evaluation parameters for reproducible `/autoresearch` sweeps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuiteConfig {
    pub embedder_dim: usize,
    pub bm25_params: Bm25Params,
    pub hnsw_config: HnswConfig,
    pub bq1_rescore_factor: usize,
    pub top_k: usize,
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
            warmup_reps: 1,
            timed_reps: 5,
            bootstrap_resamples: 2000,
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
    pub build_ms: f64,
    pub dense_metrics: IrMetrics,
    pub hybrid_edaf_metrics: IrMetrics,
    pub dense_latency: LatencyReport,
    pub memory: VectorMemoryStats,
    pub hnsw_graph_bytes: usize,
    pub bootstrap_dense_ndcg10_vs_fp32: BootstrapComparison,
    pub bootstrap_hybrid_ndcg10_vs_fp32: BootstrapComparison,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H2QuantHnswReport {
    pub tiers: Vec<H2TierReport>,
    pub sq8_ndcg10_loss: f64,
    pub sq8_ram_reduction: f64,
    pub bq1_sq8_ndcg10_loss: f64,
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
pub struct IdfDecileSlice {
    pub decile: usize,
    pub num_queries: usize,
    pub s_idf_min: f32,
    pub s_idf_max: f32,
    pub mean_edaf_lambda: f64,
    pub rrf60_ndcg10: f64,
    pub best_cc_ndcg10: f64,
    pub dbsf_ndcg10: f64,
    pub edaf_ndcg10: f64,
    pub delta_edaf_vs_rrf60: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntentSlice {
    pub intent: String,
    pub num_queries: usize,
    pub mean_s_idf: f64,
    pub mean_edaf_lambda: f64,
    pub lexical_ndcg10: f64,
    pub dense_ndcg10: f64,
    pub rrf60_ndcg10: f64,
    pub dbsf_ndcg10: f64,
    pub best_cc_ndcg10: f64,
    pub edaf_ndcg10: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H3FusionReport {
    pub methods: Vec<FusionMethodEntry>,
    pub best_cc_name: String,
    pub edaf_vs_rrf60: BootstrapComparison,
    pub edaf_vs_best_cc: BootstrapComparison,
    pub edaf_vs_dbsf: BootstrapComparison,
    pub edaf_vs_lexical: BootstrapComparison,
    pub edaf_vs_dense: BootstrapComparison,
    pub edaf_overhead_p50_ms: f64,
    pub edaf_overhead_p95_ms: f64,
    pub edaf_overhead_p99_ms: f64,
    pub mean_edaf_lambda: f64,
    pub idf_decile_slices: Vec<IdfDecileSlice>,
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
    pub bootstrap_vs_unconstrained: BootstrapComparison,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WallSlaPoint {
    pub sla_multiplier: f64,
    pub sla_target_ms: f64,
    pub metrics: IrMetrics,
    pub ndcg10_retention_pct: f64,
    pub latency: LatencyReport,
    pub p99_over_sla_ratio: f64,
    pub empty_result_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H4AnytimeSlaReport {
    pub unconstrained_ndcg10: f64,
    pub unconstrained_p95_ms: f64,
    pub unconstrained_p99_ms: f64,
    pub unconstrained_p90_lex_work: u64,
    pub unconstrained_p90_vec_work: u64,
    pub work_budget_sweep: Vec<WorkBudgetPoint>,
    pub wall_sla_sweep: Vec<WallSlaPoint>,
    pub retention_at_50pct_work: f64,
    pub hypothesis_verdict: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetAblationReport {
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

/// Execute the full frozen-baseline `B0` + `H1..H4` `/autoresearch` suite on one dataset
/// using the deterministic local embedder.
pub fn run_full_ablation(dataset: &EvalDataset, cfg: &SuiteConfig) -> DatasetAblationReport {
    run_full_ablation_with_embeddings(dataset, cfg, None, false)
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

    // 2. Build inverted index (with optional BP docID reordering)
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
    let fast_lex_mode = if use_bp_reorder {
        LexicalSearchMode::BlockMaxMaxScore
    } else {
        LexicalSearchMode::BlockMaxWand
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
    // H1: Block-Max WAND exactness & latency speedup vs Exhaustive BM25+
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

    // Collect H1 exact top-10 block/posting telemetry AND full top-K raw lists for H2/H3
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

    // Measure 5-rep lexical latency at top-10 (exact H1 top-10 WAND comparison!)
    let exh_lex_lat = benchmark_5rep_warm(
        query_texts.len(),
        cfg.warmup_reps,
        cfg.timed_reps,
        None,
        |qi| {
            let mut c = AnytimeController::new(AnytimeConfig::unconstrained());
            let _ = hybrid_fp32.lexical.search(
                &query_texts[qi],
                h1_k,
                LexicalSearchMode::ExhaustiveBm25Plus,
                &mut c,
                &mut lex_scratch,
            );
            false
        },
    );
    let bmw_lex_lat = benchmark_5rep_warm(
        query_texts.len(),
        cfg.warmup_reps,
        cfg.timed_reps,
        None,
        |qi| {
            let mut c = AnytimeController::new(AnytimeConfig::unconstrained());
            let _ = hybrid_fp32.lexical.search(
                &query_texts[qi],
                h1_k,
                fast_lex_mode,
                &mut c,
                &mut lex_scratch,
            );
            false
        },
    );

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
    // H2: Three-tier Quantized HNSW Pareto (FP32 vs SQ8 vs BQ1 / BQ1+4K Rescore)
    // =========================================================================
    // First collect FP32 dense raw lists & hybrid EDAF baseline
    let (fp32_dense_raw, fp32_dense_eval, fp32_hyb_eval, fp32_dense_lat) = eval_hnsw_tier(
        &hybrid_fp32.dense,
        &doc_ids,
        &query_ids,
        &query_vecs,
        &dataset.qrels,
        &bmw_raw_lists,
        &query_s_idfs,
        &query_tmax_lex,
        cfg,
    );

    let mut h2_tiers = Vec::new();
    h2_tiers.push(H2TierReport {
        tier_name: "fp32".to_string(),
        build_ms: fp32_build_ms,
        dense_metrics: fp32_dense_eval.macro_avg,
        hybrid_edaf_metrics: fp32_hyb_eval.macro_avg,
        dense_latency: fp32_dense_lat.clone(),
        memory: hybrid_fp32.dense.vector_memory_stats(),
        hnsw_graph_bytes: hybrid_fp32.dense.graph_memory_bytes(),
        bootstrap_dense_ndcg10_vs_fp32: paired_bootstrap(
            "fp32",
            "fp32",
            "nDCG@10",
            &fp32_dense_eval.per_query_ndcg10,
            &fp32_dense_eval.per_query_ndcg10,
            cfg.bootstrap_resamples,
            cfg.bootstrap_seed,
        ),
        bootstrap_hybrid_ndcg10_vs_fp32: paired_bootstrap(
            "fp32_edaf",
            "fp32_edaf",
            "nDCG@10",
            &fp32_hyb_eval.per_query_ndcg10,
            &fp32_hyb_eval.per_query_ndcg10,
            cfg.bootstrap_resamples,
            cfg.bootstrap_seed,
        ),
    });

    // Build and evaluate SQ8 (keep for H4 too!)
    let t_sq8 = Instant::now();
    let hnsw_sq8 = HnswIndex::build(&doc_vecs, active_dim, QuantMode::Sq8, cfg.hnsw_config);
    let sq8_build_ms = t_sq8.elapsed().as_secs_f64() * 1000.0;
    rss.sample();
    let (_, sq8_dense_eval, sq8_hyb_eval, sq8_dense_lat) = eval_hnsw_tier(
        &hnsw_sq8,
        &doc_ids,
        &query_ids,
        &query_vecs,
        &dataset.qrels,
        &bmw_raw_lists,
        &query_s_idfs,
        &query_tmax_lex,
        cfg,
    );
    let sq8_mem = hnsw_sq8.vector_memory_stats();
    let sq8_ndcg_loss = fp32_dense_eval.macro_avg.ndcg_at_10 - sq8_dense_eval.macro_avg.ndcg_at_10;
    let sq8_ram_reduction = sq8_mem.total_compression_ratio;
    h2_tiers.push(H2TierReport {
        tier_name: "sq8".to_string(),
        build_ms: sq8_build_ms,
        dense_metrics: sq8_dense_eval.macro_avg,
        hybrid_edaf_metrics: sq8_hyb_eval.macro_avg,
        dense_latency: sq8_dense_lat.clone(),
        memory: sq8_mem,
        hnsw_graph_bytes: hnsw_sq8.graph_memory_bytes(),
        bootstrap_dense_ndcg10_vs_fp32: paired_bootstrap(
            "fp32",
            "sq8",
            "nDCG@10",
            &fp32_dense_eval.per_query_ndcg10,
            &sq8_dense_eval.per_query_ndcg10,
            cfg.bootstrap_resamples,
            cfg.bootstrap_seed,
        ),
        bootstrap_hybrid_ndcg10_vs_fp32: paired_bootstrap(
            "fp32_edaf",
            "sq8_edaf",
            "nDCG@10",
            &fp32_hyb_eval.per_query_ndcg10,
            &sq8_hyb_eval.per_query_ndcg10,
            cfg.bootstrap_resamples,
            cfg.bootstrap_seed,
        ),
    });

    // Build BQ1 HNSW graph ONCE (graph navigation depends solely on BQ1 Hamming bits)
    // and evaluate raw BQ1, BQ1 + 4K SQ8 rescore, and BQ1 + 4K FP32 rescore cleanly.
    let mut bq1_sq8_ndcg_loss = 0.0_f64;
    let mut bq1_nav_ram_reduction = 0.0_f64;
    let mut bq1_sq8_p95_ok = true;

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

    let sq8_clone_for_rescore = match &hnsw_sq8.store {
        wandfuse_core::vector_hnsw::QuantizedVectorStore::Sq8(s) => Some(s.clone()),
        _ => None,
    };
    let fp32_clone_for_rescore = match &hybrid_fp32.dense.store {
        wandfuse_core::vector_hnsw::QuantizedVectorStore::Fp32 { data, .. } => Some(data.clone()),
        _ => None,
    };

    for (tier_name, attach_mode) in [
        ("bq1_no_rescore", 0u8),
        ("bq1_sq8_4k_rescore", 1u8),
        ("bq1_fp32_4k_rescore", 2u8),
    ] {
        if let wandfuse_core::vector_hnsw::QuantizedVectorStore::Bq1 {
            ref mut rescore_sq8,
            ref mut rescore_fp32,
            ref mut rescore_factor,
            ..
        } = hnsw_bq.store
        {
            match attach_mode {
                0 => {
                    *rescore_sq8 = None;
                    *rescore_fp32 = None;
                    *rescore_factor = 1;
                }
                1 => {
                    *rescore_sq8 = sq8_clone_for_rescore.clone();
                    *rescore_fp32 = None;
                    *rescore_factor = cfg.bq1_rescore_factor;
                }
                _ => {
                    *rescore_sq8 = None;
                    *rescore_fp32 = fp32_clone_for_rescore.clone();
                    *rescore_factor = cfg.bq1_rescore_factor;
                }
            }
        }
        rss.sample();
        let (_, dense_eval, hyb_eval, dense_lat) = eval_hnsw_tier(
            &hnsw_bq,
            &doc_ids,
            &query_ids,
            &query_vecs,
            &dataset.qrels,
            &bmw_raw_lists,
            &query_s_idfs,
            &query_tmax_lex,
            cfg,
        );
        let mem = hnsw_bq.vector_memory_stats();
        if tier_name == "bq1_sq8_4k_rescore" {
            bq1_sq8_ndcg_loss =
                fp32_dense_eval.macro_avg.ndcg_at_10 - dense_eval.macro_avg.ndcg_at_10;
            bq1_nav_ram_reduction = mem.nav_compression_ratio;
            bq1_sq8_p95_ok = dense_lat.p95_ms.median <= fp32_dense_lat.p95_ms.median * 1.05;
        }
        h2_tiers.push(H2TierReport {
            tier_name: tier_name.to_string(),
            build_ms: bq_build_ms,
            dense_metrics: dense_eval.macro_avg,
            hybrid_edaf_metrics: hyb_eval.macro_avg,
            dense_latency: dense_lat,
            memory: mem,
            hnsw_graph_bytes: hnsw_bq.graph_memory_bytes(),
            bootstrap_dense_ndcg10_vs_fp32: paired_bootstrap(
                "fp32",
                tier_name,
                "nDCG@10",
                &fp32_dense_eval.per_query_ndcg10,
                &dense_eval.per_query_ndcg10,
                cfg.bootstrap_resamples,
                cfg.bootstrap_seed,
            ),
            bootstrap_hybrid_ndcg10_vs_fp32: paired_bootstrap(
                "fp32_edaf",
                &format!("{tier_name}_edaf"),
                "nDCG@10",
                &fp32_hyb_eval.per_query_ndcg10,
                &hyb_eval.per_query_ndcg10,
                cfg.bootstrap_resamples,
                cfg.bootstrap_seed,
            ),
        });
    }
    drop(hnsw_bq);
    drop(sq8_clone_for_rescore);
    drop(fp32_clone_for_rescore);

    let sq8_ok = sq8_ram_reduction >= 3.5 && sq8_ndcg_loss <= 0.01;
    let bq1_ok = bq1_nav_ram_reduction >= 10.0 && bq1_sq8_ndcg_loss <= 0.025 && bq1_sq8_p95_ok;
    let h2_verdict = if sq8_ok && bq1_ok {
        "PASS"
    } else if sq8_ok {
        "PARTIAL_SQ8_PASS_BQ1_TRADEOFF"
    } else {
        "NULL_OR_FAIL"
    };

    let h2_quant_hnsw = H2QuantHnswReport {
        tiers: h2_tiers,
        sq8_ndcg10_loss: sq8_ndcg_loss,
        sq8_ram_reduction,
        bq1_sq8_ndcg10_loss: bq1_sq8_ndcg_loss,
        bq1_nav_ram_reduction,
        hypothesis_verdict: h2_verdict.to_string(),
    };

    // =========================================================================
    // H3: Fusion Ablation Grid (`RRF`, `CC-MinMax`, `CC-TMM`, `DBSF`, `EDAF`)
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

    let rrf60_eval = eval_by_name.get("rrf_k60").expect("rrf_k60 must exist");
    let dbsf_key = format!("dbsf_a{:.1}", cfg.dbsf_alpha);
    let dbsf_eval = eval_by_name.get(&dbsf_key).expect("dbsf must exist");
    let edaf_eval = eval_by_name.get("edaf").expect("edaf must exist");

    // Pick best static Convex Combination across all (norm x alpha)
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
    // Include single-branch baselines first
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

    let edaf_vs_rrf60 = paired_bootstrap(
        "rrf_k60",
        "edaf",
        "nDCG@10",
        &rrf60_eval.per_query_ndcg10,
        &edaf_eval.per_query_ndcg10,
        cfg.bootstrap_resamples,
        cfg.bootstrap_seed,
    );
    let edaf_vs_best_cc = paired_bootstrap(
        &best_cc_name,
        "edaf",
        "nDCG@10",
        &best_cc_eval.per_query_ndcg10,
        &edaf_eval.per_query_ndcg10,
        cfg.bootstrap_resamples,
        cfg.bootstrap_seed,
    );
    let edaf_vs_dbsf = paired_bootstrap(
        &dbsf_key,
        "edaf",
        "nDCG@10",
        &dbsf_eval.per_query_ndcg10,
        &edaf_eval.per_query_ndcg10,
        cfg.bootstrap_resamples,
        cfg.bootstrap_seed,
    );
    let edaf_vs_lexical = paired_bootstrap(
        "lexical_bm25_plus",
        "edaf",
        "nDCG@10",
        &bmw_lex_eval.per_query_ndcg10,
        &edaf_eval.per_query_ndcg10,
        cfg.bootstrap_resamples,
        cfg.bootstrap_seed,
    );
    let edaf_vs_dense = paired_bootstrap(
        "dense_fp32_hnsw",
        "edaf",
        "nDCG@10",
        &fp32_dense_eval.per_query_ndcg10,
        &edaf_eval.per_query_ndcg10,
        cfg.bootstrap_resamples,
        cfg.bootstrap_seed,
    );

    edaf_overhead_ms.sort_by(|a, b| a.total_cmp(b));
    let edaf_overhead_p50_ms = percentile_sorted_f64(&edaf_overhead_ms, 0.50);
    let edaf_overhead_p95_ms = percentile_sorted_f64(&edaf_overhead_ms, 0.95);
    let edaf_overhead_p99_ms = percentile_sorted_f64(&edaf_overhead_ms, 0.99);
    let mean_edaf_lambda = edaf_lambdas.iter().sum::<f64>() / (edaf_lambdas.len().max(1) as f64);

    // Build Query-IDF Decile Slices (10 deciles sorted by S_idf(q))
    let idf_decile_slices = compute_idf_deciles(
        &query_s_idfs,
        &edaf_lambdas,
        &rrf60_eval.per_query_ndcg10,
        &best_cc_eval.per_query_ndcg10,
        &dbsf_eval.per_query_ndcg10,
        &edaf_eval.per_query_ndcg10,
    );

    // Build Query-Intent Slices
    let intent_slices = compute_intent_slices(
        &dataset.queries,
        &query_s_idfs,
        &edaf_lambdas,
        &bmw_lex_eval.per_query_ndcg10,
        &fp32_dense_eval.per_query_ndcg10,
        &rrf60_eval.per_query_ndcg10,
        &dbsf_eval.per_query_ndcg10,
        &best_cc_eval.per_query_ndcg10,
        &edaf_eval.per_query_ndcg10,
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
        edaf_vs_best_cc,
        edaf_vs_dbsf,
        edaf_vs_lexical,
        edaf_vs_dense,
        edaf_overhead_p50_ms,
        edaf_overhead_p95_ms,
        edaf_overhead_p99_ms,
        mean_edaf_lambda,
        idf_decile_slices,
        intent_slices,
        hypothesis_verdict: h3_verdict.to_string(),
    };

    // =========================================================================
    // H4: Anytime SLA Controller Sweep (BMW + SQ8 HNSW + EDAF)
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

    // 4a. Deterministic Work-Unit Budget Sweep
    let mut work_budget_sweep = Vec::new();
    let mut retention_at_50pct = 0.0_f64;
    let mut any_empty = false;

    for &frac in &cfg.work_budget_fractions {
        let lex_b = ((p90_lex_work as f64 * frac).round() as u64).max(16);
        let vec_b = ((p90_vec_work as f64 * frac).round() as u64).max(16);
        let run_cfg = HybridSearchConfig {
            anytime: AnytimeConfig::work_units(lex_b, vec_b),
            ..uncon_cfg.clone()
        };
        let mut rankings = Vec::with_capacity(query_texts.len());
        let mut empties = 0usize;
        for qi in 0..query_texts.len() {
            let res = hybrid_sq8.search(
                &query_texts[qi],
                &query_vecs[qi],
                &run_cfg,
                &mut sq8_scratch,
            );
            if res.hits.is_empty() {
                empties += 1;
            }
            rankings.push(res.hits.into_iter().map(|h| h.doc_id).collect());
        }
        if empties > 0 {
            any_empty = true;
        }
        let ev = evaluate_rankings(&query_ids, &rankings, &dataset.qrels);
        let lat = benchmark_5rep_warm(
            query_texts.len(),
            cfg.warmup_reps,
            cfg.timed_reps,
            None,
            |qi| {
                let res = hybrid_sq8.search(
                    &query_texts[qi],
                    &query_vecs[qi],
                    &run_cfg,
                    &mut sq8_scratch,
                );
                res.anytime.sla_clipped
            },
        );
        let retention = if uncon_eval.macro_avg.ndcg_at_10 > 1e-9 {
            100.0 * ev.macro_avg.ndcg_at_10 / uncon_eval.macro_avg.ndcg_at_10
        } else {
            100.0
        };
        if (frac - 0.50).abs() < 1e-6 {
            retention_at_50pct = retention;
        }
        work_budget_sweep.push(WorkBudgetPoint {
            budget_fraction: frac,
            lex_work_budget: lex_b,
            vec_work_budget: vec_b,
            metrics: ev.macro_avg,
            ndcg10_retention_pct: retention,
            latency: lat,
            empty_result_count: empties,
            bootstrap_vs_unconstrained: paired_bootstrap(
                "unconstrained",
                &format!("work_{:.0}pct", frac * 100.0),
                "nDCG@10",
                &uncon_eval.per_query_ndcg10,
                &ev.per_query_ndcg10,
                cfg.bootstrap_resamples,
                cfg.bootstrap_seed,
            ),
        });
    }

    // 4b. Wall-Clock SLA Sweep
    let mut wall_sla_sweep = Vec::new();
    let mut wall_sla_ok = false;
    for &mult in &cfg.wall_sla_multipliers {
        let target_ms = (uncon_lat.p95_ms.median * mult).max(0.25);
        // Set internal controller deadline slightly tight (0.85 * target) to absorb OS timer jitter
        let ctrl_us = ((target_ms * 1000.0 * 0.85).round() as u64).max(150);
        let run_cfg = HybridSearchConfig {
            anytime: AnytimeConfig {
                mode: BudgetMode::WallClock {
                    total_sla_us: ctrl_us,
                    lex_fraction: 0.45,
                },
                check_interval: 8,
                ..AnytimeConfig::default()
            },
            ..uncon_cfg.clone()
        };
        let mut rankings = Vec::with_capacity(query_texts.len());
        let mut empties = 0usize;
        for qi in 0..query_texts.len() {
            let res = hybrid_sq8.search(
                &query_texts[qi],
                &query_vecs[qi],
                &run_cfg,
                &mut sq8_scratch,
            );
            if res.hits.is_empty() {
                empties += 1;
            }
            rankings.push(res.hits.into_iter().map(|h| h.doc_id).collect());
        }
        if empties > 0 {
            any_empty = true;
        }
        let ev = evaluate_rankings(&query_ids, &rankings, &dataset.qrels);
        let lat = benchmark_5rep_warm(
            query_texts.len(),
            cfg.warmup_reps,
            cfg.timed_reps,
            Some(target_ms * 1.05),
            |qi| {
                let res = hybrid_sq8.search(
                    &query_texts[qi],
                    &query_vecs[qi],
                    &run_cfg,
                    &mut sq8_scratch,
                );
                res.anytime.sla_clipped
            },
        );
        let retention = if uncon_eval.macro_avg.ndcg_at_10 > 1e-9 {
            100.0 * ev.macro_avg.ndcg_at_10 / uncon_eval.macro_avg.ndcg_at_10
        } else {
            100.0
        };
        let p99_over_sla = lat.p99_ms.median / target_ms.max(1e-6);
        if (mult - 1.0).abs() < 1e-6 && lat.sla_violation_rate <= 0.02 {
            wall_sla_ok = true;
        }
        wall_sla_sweep.push(WallSlaPoint {
            sla_multiplier: mult,
            sla_target_ms: target_ms,
            metrics: ev.macro_avg,
            ndcg10_retention_pct: retention,
            latency: lat,
            p99_over_sla_ratio: p99_over_sla,
            empty_result_count: empties,
        });
    }

    let h4_verdict = if !any_empty && retention_at_50pct >= 95.0 && wall_sla_ok {
        "PASS"
    } else if !any_empty && retention_at_50pct >= 95.0 {
        "PARTIAL_RETENTION_PASS_TIMER_JITTER"
    } else {
        "NULL_OR_FAIL"
    };

    let h4_anytime_sla = H4AnytimeSlaReport {
        unconstrained_ndcg10: uncon_eval.macro_avg.ndcg_at_10,
        unconstrained_p95_ms: uncon_lat.p95_ms.median,
        unconstrained_p99_ms: uncon_lat.p99_ms.median,
        unconstrained_p90_lex_work: p90_lex_work,
        unconstrained_p90_vec_work: p90_vec_work,
        work_budget_sweep,
        wall_sla_sweep,
        retention_at_50pct_work: retention_at_50pct,
        hypothesis_verdict: h4_verdict.to_string(),
    };

    rss.sample();

    DatasetAblationReport {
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

type HnswTierEval = (
    Vec<Vec<(u32, f32)>>,
    IrEvalResult,
    IrEvalResult,
    LatencyReport,
);

#[allow(clippy::too_many_arguments)]
fn eval_hnsw_tier(
    hnsw: &HnswIndex,
    doc_ids: &[String],
    query_ids: &[String],
    query_vecs: &[Vec<f32>],
    qrels: &BTreeMap<String, BTreeMap<String, i32>>,
    bmw_raw_lists: &[Vec<(u32, f32)>],
    query_s_idfs: &[f32],
    query_tmax_lex: &[f32],
    cfg: &SuiteConfig,
) -> HnswTierEval {
    let mut vec_scratch = HnswSearchScratch::new(hnsw.store.num_vectors());
    let mut dense_raw = Vec::with_capacity(query_vecs.len());
    let mut dense_rankings = Vec::with_capacity(query_vecs.len());
    let mut hyb_rankings = Vec::with_capacity(query_vecs.len());
    let edaf_strat = FusionStrategy::Edaf(cfg.edaf_config);

    for qi in 0..query_vecs.len() {
        let mut ctrl = AnytimeController::new(AnytimeConfig::unconstrained());
        let (hits, _) = hnsw.search(
            &query_vecs[qi],
            cfg.top_k,
            None,
            &mut ctrl,
            &mut vec_scratch,
        );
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
    let dense_lat = benchmark_5rep_warm(
        query_vecs.len(),
        cfg.warmup_reps,
        cfg.timed_reps,
        None,
        |qi| {
            let mut ctrl = AnytimeController::new(AnytimeConfig::unconstrained());
            let _ = hnsw.search(
                &query_vecs[qi],
                cfg.top_k,
                None,
                &mut ctrl,
                &mut vec_scratch,
            );
            false
        },
    );

    (dense_raw, dense_eval, hyb_eval, dense_lat)
}

fn compute_idf_deciles(
    s_idfs: &[f32],
    lambdas: &[f64],
    rrf60: &[f64],
    best_cc: &[f64],
    dbsf: &[f64],
    edaf: &[f64],
) -> Vec<IdfDecileSlice> {
    let n = s_idfs.len();
    if n == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| s_idfs[a].total_cmp(&s_idfs[b]).then_with(|| a.cmp(&b)));

    let num_buckets = 10.min(n);
    let mut out = Vec::with_capacity(num_buckets);
    for d in 0..num_buckets {
        let start = (d * n) / num_buckets;
        let end = ((d + 1) * n) / num_buckets;
        let slice = &order[start..end];
        if slice.is_empty() {
            continue;
        }
        let cnt = slice.len() as f64;
        let rrf_m = slice.iter().map(|&i| rrf60[i]).sum::<f64>() / cnt;
        let cc_m = slice.iter().map(|&i| best_cc[i]).sum::<f64>() / cnt;
        let dbsf_m = slice.iter().map(|&i| dbsf[i]).sum::<f64>() / cnt;
        let edaf_m = slice.iter().map(|&i| edaf[i]).sum::<f64>() / cnt;
        let lam_m = slice.iter().map(|&i| lambdas[i]).sum::<f64>() / cnt;
        out.push(IdfDecileSlice {
            decile: d + 1,
            num_queries: slice.len(),
            s_idf_min: s_idfs[slice[0]],
            s_idf_max: s_idfs[slice[slice.len() - 1]],
            mean_edaf_lambda: lam_m,
            rrf60_ndcg10: rrf_m,
            best_cc_ndcg10: cc_m,
            dbsf_ndcg10: dbsf_m,
            edaf_ndcg10: edaf_m,
            delta_edaf_vs_rrf60: edaf_m - rrf_m,
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn compute_intent_slices(
    queries: &[crate::beir_loader::EvalQuery],
    s_idfs: &[f32],
    lambdas: &[f64],
    lex: &[f64],
    dense: &[f64],
    rrf60: &[f64],
    dbsf: &[f64],
    best_cc: &[f64],
    edaf: &[f64],
) -> Vec<IntentSlice> {
    let mut groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, q) in queries.iter().enumerate() {
        groups.entry(q.intent.as_str()).or_default().push(i);
    }
    let mut out = Vec::new();
    for (intent, idxs) in groups {
        let cnt = idxs.len().max(1) as f64;
        out.push(IntentSlice {
            intent: intent.to_string(),
            num_queries: idxs.len(),
            mean_s_idf: idxs.iter().map(|&i| s_idfs[i] as f64).sum::<f64>() / cnt,
            mean_edaf_lambda: idxs.iter().map(|&i| lambdas[i]).sum::<f64>() / cnt,
            lexical_ndcg10: idxs.iter().map(|&i| lex[i]).sum::<f64>() / cnt,
            dense_ndcg10: idxs.iter().map(|&i| dense[i]).sum::<f64>() / cnt,
            rrf60_ndcg10: idxs.iter().map(|&i| rrf60[i]).sum::<f64>() / cnt,
            dbsf_ndcg10: idxs.iter().map(|&i| dbsf[i]).sum::<f64>() / cnt,
            best_cc_ndcg10: idxs.iter().map(|&i| best_cc[i]).sum::<f64>() / cnt,
            edaf_ndcg10: idxs.iter().map(|&i| edaf[i]).sum::<f64>() / cnt,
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
                "exact_top10={}/{}, max_diff={:.2e}, p95_speedup={:.2}x, posting_red={:.2}x",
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
                "sq8_ram={:.2}x (loss={:+.4}), bq1_nav_ram={:.2}x (sq8_rescore_loss={:+.4})",
                report.h2_quant_hnsw.sq8_ram_reduction,
                report.h2_quant_hnsw.sq8_ndcg10_loss,
                report.h2_quant_hnsw.bq1_nav_ram_reduction,
                report.h2_quant_hnsw.bq1_sq8_ndcg10_loss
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
                "edaf_vs_rrf60={:+.4} [{:+.4},{:+.4}] p={:.4}; vs_best_cc({})={:+.4}; vs_dbsf={:+.4}; p99_oh={:.4}ms",
                report.h3_fusion.edaf_vs_rrf60.delta,
                report.h3_fusion.edaf_vs_rrf60.ci_low_95,
                report.h3_fusion.edaf_vs_rrf60.ci_high_95,
                report.h3_fusion.edaf_vs_rrf60.p_value_two_sided,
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
                "50pct_work_retention={:.2}%, uncon_p95={:.3}ms, uncon_p99={:.3}ms",
                report.h4_anytime_sla.retention_at_50pct_work,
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
}

/// Complete H5 Recursive Graph Bisection (BP) docID reordering report for one dataset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BpDatasetReport {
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
    pub best_bp_mode: String,
    pub best_bp_p95_speedup: f64,
    pub best_bp_p50_speedup: f64,
    pub hypothesis_verdict: String,
}

/// Execute H5 Recursive Graph Bisection (BP) docID reordering ablation comparing:
/// `unsorted_exhaustive`, `unsorted_bmw`, `unsorted_bmm`, `bp_bmw`, and `bp_bmm`
/// on exact top-10 parity, varint posting compression, block skips, and 5-rep warm latency.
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

    let h5_k = 10usize;
    let mut scratch = LexicalScratch::new(dataset.docs.len());

    // Reference exact oracle: unsorted Exhaustive BM25+
    let mut oracle_hits: Vec<Vec<(u32, f32)>> = Vec::with_capacity(query_texts.len());
    let mut oracle_rankings: Vec<Vec<String>> = Vec::with_capacity(query_texts.len());
    let mut oracle_postings = 0u64;
    let mut oracle_blocks = 0u64;
    for qt in &query_texts {
        let mut c = AnytimeController::new(AnytimeConfig::unconstrained());
        let (hits, st) = unsorted.search(
            qt,
            h5_k,
            LexicalSearchMode::ExhaustiveBm25Plus,
            &mut c,
            &mut scratch,
        );
        oracle_postings += st.postings_evaluated;
        oracle_blocks += st.blocks_decoded;
        oracle_rankings.push(
            hits.iter()
                .map(|&(id, _)| doc_ids[id as usize].clone())
                .collect(),
        );
        oracle_hits.push(hits);
    }
    let oracle_eval = evaluate_rankings(&query_ids, &oracle_rankings, &dataset.qrels);
    let oracle_lat = benchmark_5rep_warm(
        query_texts.len(),
        cfg.warmup_reps,
        cfg.timed_reps,
        None,
        |qi| {
            let mut c = AnytimeController::new(AnytimeConfig::unconstrained());
            let _ = unsorted.search(
                &query_texts[qi],
                h5_k,
                LexicalSearchMode::ExhaustiveBm25Plus,
                &mut c,
                &mut scratch,
            );
            false
        },
    );
    rss.sample();

    let qn = query_texts.len().max(1) as f64;
    let mut modes = vec![BpModeBenchmark {
        mode_name: "unsorted_exhaustive".to_string(),
        bp_reordered: false,
        exact_top10_matches: query_texts.len(),
        total_queries: query_texts.len(),
        max_top10_score_diff: 0.0,
        ndcg_at_10: oracle_eval.macro_avg.ndcg_at_10,
        avg_blocks_decoded: oracle_blocks as f64 / qn,
        avg_blocks_skipped: 0.0,
        avg_postings_evaluated: oracle_postings as f64 / qn,
        posting_reduction_ratio: 1.0,
        latency: oracle_lat.clone(),
        p50_speedup_vs_unsorted_exh: 1.0,
        p95_speedup_vs_unsorted_exh: 1.0,
        p99_speedup_vs_unsorted_exh: 1.0,
    }];

    let candidates: [(&str, &InvertedIndex, LexicalSearchMode, bool); 4] = [
        (
            "unsorted_bmw",
            &unsorted,
            LexicalSearchMode::BlockMaxWand,
            false,
        ),
        (
            "unsorted_bmm",
            &unsorted,
            LexicalSearchMode::BlockMaxMaxScore,
            false,
        ),
        ("bp_bmw", &bp_idx, LexicalSearchMode::BlockMaxWand, true),
        ("bp_bmm", &bp_idx, LexicalSearchMode::BlockMaxMaxScore, true),
    ];

    let mut best_bp_mode = "bp_bmm".to_string();
    let mut best_bp_p95_speedup = 0.0_f64;
    let mut best_bp_p50_speedup = 0.0_f64;
    let mut all_bp_exact = true;

    for (name, idx, mode, is_bp) in candidates {
        let mut exact_matches = 0usize;
        let mut max_diff = 0.0_f32;
        let mut tot_blk = 0u64;
        let mut tot_skip = 0u64;
        let mut tot_post = 0u64;
        let mut rankings = Vec::with_capacity(query_texts.len());

        for (qi, qt) in query_texts.iter().enumerate() {
            let mut c = AnytimeController::new(AnytimeConfig::unconstrained());
            let (hits, st) = idx.search(qt, h5_k, mode, &mut c, &mut scratch);
            tot_blk += st.blocks_decoded;
            tot_skip += st.blocks_skipped;
            tot_post += st.postings_evaluated;

            let ref_hits = &oracle_hits[qi];
            let mut ok = hits.len() == ref_hits.len();
            if ok {
                for (a, b) in ref_hits.iter().zip(hits.iter()) {
                    let diff = (a.1 - b.1).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                    if a.0 != b.0 || diff > 1e-6 {
                        ok = false;
                    }
                }
            }
            if ok {
                exact_matches += 1;
            }
            rankings.push(
                hits.iter()
                    .map(|&(id, _)| doc_ids[id as usize].clone())
                    .collect(),
            );
        }

        let ev = evaluate_rankings(&query_ids, &rankings, &dataset.qrels);
        let lat = benchmark_5rep_warm(
            query_texts.len(),
            cfg.warmup_reps,
            cfg.timed_reps,
            None,
            |qi| {
                let mut c = AnytimeController::new(AnytimeConfig::unconstrained());
                let _ = idx.search(&query_texts[qi], h5_k, mode, &mut c, &mut scratch);
                false
            },
        );
        rss.sample();

        let p50_sp = oracle_lat.p50_ms.median / lat.p50_ms.median.max(1e-9);
        let p95_sp = oracle_lat.p95_ms.median / lat.p95_ms.median.max(1e-9);
        let p99_sp = oracle_lat.p99_ms.median / lat.p99_ms.median.max(1e-9);

        if is_bp {
            if exact_matches != query_texts.len() {
                all_bp_exact = false;
            }
            if p95_sp > best_bp_p95_speedup {
                best_bp_p95_speedup = p95_sp;
                best_bp_p50_speedup = p50_sp;
                best_bp_mode = name.to_string();
            }
        }

        modes.push(BpModeBenchmark {
            mode_name: name.to_string(),
            bp_reordered: is_bp,
            exact_top10_matches: exact_matches,
            total_queries: query_texts.len(),
            max_top10_score_diff: max_diff,
            ndcg_at_10: ev.macro_avg.ndcg_at_10,
            avg_blocks_decoded: tot_blk as f64 / qn,
            avg_blocks_skipped: tot_skip as f64 / qn,
            avg_postings_evaluated: tot_post as f64 / qn,
            posting_reduction_ratio: (oracle_postings as f64) / (tot_post.max(1) as f64),
            latency: lat,
            p50_speedup_vs_unsorted_exh: p50_sp,
            p95_speedup_vs_unsorted_exh: p95_sp,
            p99_speedup_vs_unsorted_exh: p99_sp,
        });
    }

    let verdict = if all_bp_exact && best_bp_p95_speedup >= 2.0 && payload_bytes_saved_pct > 5.0 {
        "PASS"
    } else if all_bp_exact && best_bp_p95_speedup > 1.0 && payload_bytes_saved_pct > 0.0 {
        "PARTIAL_SPEEDUP_AND_COMPRESSION"
    } else {
        "NULL_OR_FAIL"
    };

    BpDatasetReport {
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
            "bm25={:.4}, bge_dense={:.4}, rrf60={:.4}, dbsf={:.4}, edaf={:.4} (vs_rrf60={:+.4} [{:+.4},{:+.4}] p={:.4}; vs_best_cc({})={:+.4})",
            bm25,
            dense,
            rrf60,
            dbsf,
            edaf,
            report.h3_fusion.edaf_vs_rrf60.delta,
            report.h3_fusion.edaf_vs_rrf60.ci_low_95,
            report.h3_fusion.edaf_vs_rrf60.ci_high_95,
            report.h3_fusion.edaf_vs_rrf60.p_value_two_sided,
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

#[allow(dead_code)]
fn _duration_helper(ms: f64) -> Duration {
    Duration::from_micros((ms * 1000.0).round() as u64)
}
