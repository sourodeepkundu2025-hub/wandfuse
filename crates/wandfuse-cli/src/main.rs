//! `wandfuse` CLI: `build | query | eval | sweep | bp-sweep | neural-sweep | hash-verify`

use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use wandfuse_core::anytime::AnytimeConfig;
use wandfuse_core::bm25_wand::{Bm25Params, BpConfig, InvertedIndex, LexicalSearchMode};
use wandfuse_core::fusion::{
    ConvexConfig, ConvexNorm, DbsfConfig, EdafConfig, FusionStrategy, RrfConfig,
};
use wandfuse_core::manifest::{load_and_verify_index, save_index};
use wandfuse_core::tokenizer::Analyzer;
use wandfuse_core::vector_hnsw::{Bq1RescoreTier, HnswConfig, HnswIndex, QuantMode};
use wandfuse_core::{HybridIndex, HybridScratch, HybridSearchConfig};
use wandfuse_eval::beir_loader::{load_beir_dataset, EvalDataset};
use wandfuse_eval::embedder::{DeterministicLocalEmbedder, EmbedderConfig};
use wandfuse_eval::neural_loader::load_precomputed_embeddings;
use wandfuse_eval::runner::{
    extract_h5_log, extract_h6_log, extract_hypothesis_log, run_bp_ablation, run_full_ablation,
    run_full_ablation_with_embeddings, write_sha256sums, BaselineReceipt, BpDatasetReport,
    DatasetAblationReport, SuiteConfig,
};
use wandfuse_eval::synth_gen::{generate_synth_dataset, SynthConfig};

#[derive(Parser)]
#[command(
    name = "wandfuse",
    version,
    about = "Hybrid Block-Max WAND/MaxScore BM25+ (with BP Reordering) + Quantized HNSW + EDAF + Anytime SLA Retrieval Engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliQuant {
    Fp32,
    Sq8,
    Bq1,
    Bq1Sq8,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliFusion {
    Rrf,
    CcMinmax,
    CcTmm,
    Dbsf,
    Edaf,
}

#[derive(Subcommand)]
enum Commands {
    /// Build and serialize a canonical HybridIndex + manifest.json from a BEIR dir or synthetic Track S corpus.
    Build {
        /// Path to a BEIR dataset directory (contains corpus.jsonl, queries.jsonl, qrels/*.tsv).
        #[arg(long)]
        beir_dir: Option<PathBuf>,
        /// Alternatively build a synthetic Track S corpus of N docs.
        #[arg(long)]
        synth_docs: Option<usize>,
        /// Output directory where index.json and manifest.json will be written.
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 256)]
        dim: usize,
        #[arg(long, value_enum, default_value_t = CliQuant::Sq8)]
        quant: CliQuant,
        /// Apply Recursive Graph Bisection (BP) docID reordering before block compression.
        #[arg(long, default_value_t = false)]
        bp_reorder: bool,
    },
    /// Query a saved HybridIndex directory with selectable fusion and SLA mode.
    Query {
        #[arg(long)]
        index_dir: PathBuf,
        #[arg(long)]
        beir_dir: Option<PathBuf>,
        #[arg(long)]
        synth_docs: Option<usize>,
        #[arg(long)]
        query: String,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        #[arg(long, value_enum, default_value_t = CliFusion::Edaf)]
        fusion: CliFusion,
        #[arg(long, default_value_t = 256)]
        dim: usize,
    },
    /// Run a single-dataset evaluation (`B0` + `H1..H4`, or `H6` with `--embeddings-bin`) and write report JSON.
    Eval {
        #[arg(long)]
        beir_dir: Option<PathBuf>,
        #[arg(long)]
        dataset_name: Option<String>,
        #[arg(long)]
        synth_docs: Option<usize>,
        #[arg(long, default_value_t = 1000)]
        synth_queries: usize,
        #[arg(long, default_value_t = 256)]
        dim: usize,
        #[arg(long, default_value_t = 5)]
        timed_reps: usize,
        /// Optional precomputed binary `f32` neural embeddings: `<corpus.f32.bin> <queries.f32.bin> <ids.json>`.
        #[arg(long, num_args = 3, value_names = ["CORPUS_BIN", "QUERIES_BIN", "IDS_JSON"])]
        embeddings_bin: Option<Vec<PathBuf>>,
        /// Explicit provenance tag for precomputed neural embeddings (e.g. `onnx_bge_small_en_v1_5`).
        #[arg(long, default_value = "onnx_bge_small_en_v1_5")]
        model_backend: String,
        /// Enable Recursive Graph Bisection (BP) docID reordering + Block-Max MaxScore.
        #[arg(long, default_value_t = true)]
        bp_reorder: bool,
        #[arg(long)]
        out_json: PathBuf,
    },
    /// Execute full `/autoresearch` sweep across Track S and/or multiple Track R BEIR datasets.
    Sweep {
        #[arg(long)]
        beir_root: Option<PathBuf>,
        #[arg(long, default_value = "scifact,nfcorpus,fiqa")]
        beir_datasets: String,
        #[arg(long, default_value_t = true)]
        run_track_s: bool,
        #[arg(long, default_value_t = 50000)]
        synth_docs: usize,
        #[arg(long, default_value_t = 1000)]
        synth_queries: usize,
        #[arg(long, default_value_t = 256)]
        dim: usize,
        #[arg(long, default_value_t = 5)]
        timed_reps: usize,
        #[arg(long, default_value = "results")]
        out_dir: PathBuf,
    },
    /// Execute H5 Recursive Graph Bisection (BP) docID reordering ablation on Track R BEIR + optional Synth-50K.
    BpSweep {
        #[arg(long)]
        beir_root: PathBuf,
        #[arg(long, default_value = "scifact,nfcorpus,fiqa")]
        beir_datasets: String,
        #[arg(long, default_value_t = true)]
        include_synth_50k: bool,
        #[arg(long, default_value_t = 7)]
        timed_reps: usize,
        #[arg(long, default_value = "results")]
        out_dir: PathBuf,
    },
    /// Execute H6 Track R-Neural ablation using precomputed ONNX embeddings (e.g. BGE-small-en-v1.5).
    NeuralSweep {
        #[arg(long)]
        beir_root: PathBuf,
        #[arg(long)]
        neural_dir: PathBuf,
        #[arg(long, default_value = "scifact,nfcorpus")]
        beir_datasets: String,
        #[arg(long, default_value = "bge_small")]
        embed_prefix: String,
        #[arg(long, default_value = "onnx_bge_small_en_v1_5")]
        model_backend: String,
        #[arg(long, default_value_t = true)]
        bp_reorder: bool,
        #[arg(long, default_value_t = 5)]
        timed_reps: usize,
        #[arg(long, default_value = "results")]
        out_dir: PathBuf,
    },
    /// Verify `manifest.json` and `index.json` SHA-256 + `logical_hash` integrity (and optional dual-build comparison).
    HashVerify {
        #[arg(long)]
        index_dir: PathBuf,
        #[arg(long)]
        compare_dir: Option<PathBuf>,
    },
}

#[derive(Serialize)]
struct TrackRBundle {
    dataset_track: String,
    model_backend: String,
    datasets: Vec<DatasetAblationReport>,
    macro_summary: TrackRMacroSummary,
}

#[derive(Serialize)]
struct TrackRMacroSummary {
    num_datasets: usize,
    mean_bm25_ndcg10: f64,
    mean_dense_ndcg10: f64,
    mean_rrf60_ndcg10: f64,
    mean_dbsf_ndcg10: f64,
    mean_best_cc_ndcg10: f64,
    mean_edaf_ndcg10: f64,
    mean_bmw_p95_speedup: f64,
    mean_sq8_ram_reduction: f64,
    mean_50pct_work_retention: f64,
}

#[derive(Serialize)]
struct BpSweepBundle {
    experiment_id: String,
    dataset_track: String,
    datasets: Vec<BpDatasetReport>,
}

fn to_quant_mode(q: CliQuant) -> QuantMode {
    match q {
        CliQuant::Fp32 => QuantMode::Fp32,
        CliQuant::Sq8 => QuantMode::Sq8,
        CliQuant::Bq1 => QuantMode::Bq1 {
            rescore_tier: Bq1RescoreTier::None,
            rescore_factor: 1,
        },
        CliQuant::Bq1Sq8 => QuantMode::Bq1 {
            rescore_tier: Bq1RescoreTier::Sq8,
            rescore_factor: 4,
        },
    }
}

fn load_dataset_from_args(
    beir_dir: Option<PathBuf>,
    dataset_name: Option<String>,
    synth_docs: Option<usize>,
    synth_queries: usize,
) -> Result<EvalDataset, String> {
    if let Some(dir) = beir_dir {
        let name = dataset_name.unwrap_or_else(|| {
            dir.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("beir")
                .to_string()
        });
        load_beir_dataset(&dir, &name).map_err(|e| e.to_string())
    } else {
        let n = synth_docs.unwrap_or(10_000);
        let name = dataset_name.unwrap_or_else(|| format!("wandfuse-synth-{}k", n / 1000));
        Ok(generate_synth_dataset(
            &name,
            SynthConfig {
                num_docs: n,
                num_queries: synth_queries,
                ..SynthConfig::default()
            },
        ))
    }
}

fn summarize_bundle(reports: &[DatasetAblationReport]) -> TrackRMacroSummary {
    let n = reports.len().max(1) as f64;
    let find_ndcg = |r: &DatasetAblationReport, name: &str| {
        r.h3_fusion
            .methods
            .iter()
            .find(|m| m.name == name)
            .map_or(0.0, |m| m.metrics.ndcg_at_10)
    };
    TrackRMacroSummary {
        num_datasets: reports.len(),
        mean_bm25_ndcg10: reports
            .iter()
            .map(|r| find_ndcg(r, "lexical_bm25_plus"))
            .sum::<f64>()
            / n,
        mean_dense_ndcg10: reports
            .iter()
            .map(|r| find_ndcg(r, "dense_fp32_hnsw"))
            .sum::<f64>()
            / n,
        mean_rrf60_ndcg10: reports.iter().map(|r| find_ndcg(r, "rrf_k60")).sum::<f64>() / n,
        mean_dbsf_ndcg10: reports
            .iter()
            .map(|r| {
                r.h3_fusion
                    .methods
                    .iter()
                    .find(|m| m.name.starts_with("dbsf_"))
                    .map_or(0.0, |m| m.metrics.ndcg_at_10)
            })
            .sum::<f64>()
            / n,
        mean_best_cc_ndcg10: reports
            .iter()
            .map(|r| find_ndcg(r, &r.h3_fusion.best_cc_name))
            .sum::<f64>()
            / n,
        mean_edaf_ndcg10: reports.iter().map(|r| find_ndcg(r, "edaf")).sum::<f64>() / n,
        mean_bmw_p95_speedup: reports.iter().map(|r| r.h1_bmw.p95_speedup).sum::<f64>() / n,
        mean_sq8_ram_reduction: reports
            .iter()
            .map(|r| r.h2_quant_hnsw.sq8_ram_reduction)
            .sum::<f64>()
            / n,
        mean_50pct_work_retention: reports
            .iter()
            .map(|r| r.h4_anytime_sla.retention_at_50pct_work)
            .sum::<f64>()
            / n,
    }
}

fn append_hypothesis_lines(out_dir: &Path, lines: &[String]) -> Result<(), String> {
    let log_path = out_dir.join("HYPOTHESIS_LOG.jsonl");
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(|e| e.to_string())?;
    for line in lines {
        writeln!(f, "{line}").map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn main() {
    let cli = Cli::parse();
    if let Err(err) = run(cli) {
        eprintln!("wandfuse error: {err}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Commands::Build {
            beir_dir,
            synth_docs,
            out_dir,
            dim,
            quant,
            bp_reorder,
        } => {
            let dataset = load_dataset_from_args(beir_dir, None, synth_docs, 100)?;
            let doc_ids: Vec<String> = dataset.docs.iter().map(|d| d.id.clone()).collect();
            let doc_texts: Vec<String> = dataset.docs.iter().map(|d| d.full_text()).collect();
            let analyzer = Analyzer::default();
            let embedder = DeterministicLocalEmbedder::fit(
                &doc_texts,
                analyzer.clone(),
                EmbedderConfig {
                    dim,
                    ..EmbedderConfig::default()
                },
            );
            let vecs = embedder.encode_batch(&doc_texts);
            let lexical = if bp_reorder {
                let (idx, _) = InvertedIndex::build_with_bp_reorder(
                    &doc_texts,
                    analyzer,
                    Bm25Params::default(),
                    BpConfig::default(),
                );
                idx
            } else {
                InvertedIndex::build(&doc_texts, analyzer, Bm25Params::default())
            };
            let dense = HnswIndex::build(&vecs, dim, to_quant_mode(quant), HnswConfig::default());
            let index = HybridIndex {
                doc_ids,
                lexical,
                dense,
            };
            let manifest = save_index(&index, &out_dir).map_err(|e| e.to_string())?;
            println!(
                "{}",
                serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?
            );
        }
        Commands::Query {
            index_dir,
            beir_dir,
            synth_docs,
            query,
            top_k,
            fusion,
            dim,
        } => {
            let (index, manifest) = load_and_verify_index(&index_dir).map_err(|e| e.to_string())?;
            let dataset = load_dataset_from_args(beir_dir, None, synth_docs, 10)?;
            let doc_texts: Vec<String> = dataset.docs.iter().map(|d| d.full_text()).collect();
            let embedder = DeterministicLocalEmbedder::fit(
                &doc_texts,
                index.lexical.analyzer.clone(),
                EmbedderConfig {
                    dim,
                    ..EmbedderConfig::default()
                },
            );
            let qv = embedder.encode(&query);
            let strategy = match fusion {
                CliFusion::Rrf => FusionStrategy::Rrf(RrfConfig::default()),
                CliFusion::CcMinmax => FusionStrategy::Convex(ConvexConfig {
                    alpha: 0.5,
                    norm: ConvexNorm::MinMax,
                }),
                CliFusion::CcTmm => FusionStrategy::Convex(ConvexConfig {
                    alpha: 0.5,
                    norm: ConvexNorm::Tmm,
                }),
                CliFusion::Dbsf => FusionStrategy::Dbsf(DbsfConfig::default()),
                CliFusion::Edaf => FusionStrategy::Edaf(EdafConfig::default()),
            };
            let lex_mode = if index.lexical.is_bp_reordered() {
                LexicalSearchMode::BlockMaxMaxScore
            } else {
                LexicalSearchMode::BlockMaxWand
            };
            let cfg = HybridSearchConfig {
                top_k,
                candidate_depth: top_k.max(100),
                lexical_mode: lex_mode,
                ef_search_override: None,
                fusion: strategy,
                anytime: AnytimeConfig::unconstrained(),
            };
            let mut scratch = HybridScratch::new(index.num_docs());
            let res = index.search(&query, &qv, &cfg, &mut scratch);
            let out = serde_json::json!({
                "logical_hash": manifest.logical_hash,
                "query": query,
                "hits": res.hits,
                "edaf_diagnostics": res.edaf_diagnostics,
                "lex_stats": res.lex_stats,
                "vec_stats": res.vec_stats,
                "anytime": res.anytime,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
            );
        }
        Commands::Eval {
            beir_dir,
            dataset_name,
            synth_docs,
            synth_queries,
            dim,
            timed_reps,
            embeddings_bin,
            model_backend,
            bp_reorder,
            out_json,
        } => {
            let dataset =
                load_dataset_from_args(beir_dir, dataset_name, synth_docs, synth_queries)?;
            let pre = if let Some(paths) = embeddings_bin {
                Some(
                    load_precomputed_embeddings(
                        &paths[0],
                        &paths[1],
                        &paths[2],
                        &model_backend,
                        &dataset,
                    )
                    .map_err(|e| e.to_string())?,
                )
            } else {
                None
            };
            let cfg = SuiteConfig {
                embedder_dim: pre.as_ref().map_or(dim, |p| p.dim),
                timed_reps,
                ..SuiteConfig::default()
            };
            let report =
                run_full_ablation_with_embeddings(&dataset, &cfg, pre.as_ref(), bp_reorder);
            if let Some(parent) = out_json.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            let payload = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
            fs::write(&out_json, payload).map_err(|e| e.to_string())?;
            println!(
                "Completed {} ({}, backend={}) | B0 nDCG@10={:.4} | H1={} ({:.2}x) | H2={} | H3={} | H4={}",
                report.dataset_name,
                report.dataset_track,
                report.model_backend,
                report.baseline_b0.baseline_metrics.ndcg_at_10,
                report.h1_bmw.hypothesis_verdict,
                report.h1_bmw.p95_speedup,
                report.h2_quant_hnsw.hypothesis_verdict,
                report.h3_fusion.hypothesis_verdict,
                report.h4_anytime_sla.hypothesis_verdict
            );
        }
        Commands::Sweep {
            beir_root,
            beir_datasets,
            run_track_s,
            synth_docs,
            synth_queries,
            dim,
            timed_reps,
            out_dir,
        } => {
            fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
            let cfg = SuiteConfig {
                embedder_dim: dim,
                timed_reps,
                ..SuiteConfig::default()
            };

            let mut all_baselines: Vec<BaselineReceipt> = Vec::new();
            let mut log_lines: Vec<String> = Vec::new();

            if run_track_s {
                let s_name = format!("wandfuse-synth-{}k", synth_docs / 1000);
                eprintln!("[wandfuse] Running Track S: {s_name} ({synth_docs} docs, {synth_queries} queries)...");
                let ds = generate_synth_dataset(
                    &s_name,
                    SynthConfig {
                        num_docs: synth_docs,
                        num_queries: synth_queries,
                        ..SynthConfig::default()
                    },
                );
                let rep = run_full_ablation(&ds, &cfg);
                all_baselines.push(rep.baseline_b0.clone());
                for entry in extract_hypothesis_log(&rep) {
                    log_lines.push(serde_json::to_string(&entry).map_err(|e| e.to_string())?);
                }
                fs::write(
                    out_dir.join("track_s_report.json"),
                    serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;
            }

            if let Some(root) = beir_root {
                let mut track_r_reports: Vec<DatasetAblationReport> = Vec::new();
                for ds_name in beir_datasets
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let dir = root.join(ds_name);
                    if !dir.exists() {
                        continue;
                    }
                    let ds = load_beir_dataset(&dir, ds_name).map_err(|e| e.to_string())?;
                    let rep = run_full_ablation(&ds, &cfg);
                    all_baselines.push(rep.baseline_b0.clone());
                    for entry in extract_hypothesis_log(&rep) {
                        log_lines.push(serde_json::to_string(&entry).map_err(|e| e.to_string())?);
                    }
                    track_r_reports.push(rep);
                }
                if !track_r_reports.is_empty() {
                    let bundle = TrackRBundle {
                        dataset_track: "real_public_beir".to_string(),
                        model_backend: "deterministic_local".to_string(),
                        macro_summary: summarize_bundle(&track_r_reports),
                        datasets: track_r_reports,
                    };
                    fs::write(
                        out_dir.join("track_r_report.json"),
                        serde_json::to_string_pretty(&bundle).map_err(|e| e.to_string())?,
                    )
                    .map_err(|e| e.to_string())?;
                }
            }

            let baseline_path = out_dir.join("baseline_receipt.json");
            let mut merged_baselines = if baseline_path.exists() {
                fs::read_to_string(&baseline_path)
                    .ok()
                    .and_then(|s| serde_json::from_str::<Vec<BaselineReceipt>>(&s).ok())
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            for b in all_baselines {
                merged_baselines.retain(|existing| existing.experiment_id != b.experiment_id);
                merged_baselines.push(b);
            }
            fs::write(
                &baseline_path,
                serde_json::to_string_pretty(&merged_baselines).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;

            append_hypothesis_lines(&out_dir, &log_lines)?;
            let sums = write_sha256sums(&out_dir).map_err(|e| e.to_string())?;
            eprintln!(
                "[wandfuse] Wrote SHA256SUMS.json ({} artifacts verified).",
                sums.len()
            );
        }
        Commands::BpSweep {
            beir_root,
            beir_datasets,
            include_synth_50k,
            timed_reps,
            out_dir,
        } => {
            fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
            let cfg = SuiteConfig {
                timed_reps,
                ..SuiteConfig::default()
            };
            let mut reports: Vec<BpDatasetReport> = Vec::new();
            let mut log_lines: Vec<String> = Vec::new();

            for ds_name in beir_datasets
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let dir = beir_root.join(ds_name);
                if !dir.exists() {
                    return Err(format!("Missing BEIR directory for {ds_name}"));
                }
                eprintln!("[wandfuse] H5 BP Sweep loading BEIR {ds_name}...");
                let ds = load_beir_dataset(&dir, ds_name).map_err(|e| e.to_string())?;
                let rep = run_bp_ablation(&ds, &cfg);
                eprintln!(
                    "[wandfuse] H5 {ds_name} done | {} | best={} p50={:.2}x p95={:.2}x | saved={:.1}% ({:.2}x) | log_gap=-{:.1}% | bp_build={:.0}ms | RSS={:.1} MiB",
                    rep.hypothesis_verdict,
                    rep.best_bp_mode,
                    rep.best_bp_p50_speedup,
                    rep.best_bp_p95_speedup,
                    rep.payload_bytes_saved_pct,
                    rep.payload_compression_ratio,
                    rep.log_gap_reduction_pct,
                    rep.bp_build_ms,
                    rep.peak_rss_mib
                );
                let h5_entry = extract_h5_log(&rep);
                log_lines.push(serde_json::to_string(&h5_entry).map_err(|e| e.to_string())?);
                reports.push(rep);
            }

            if include_synth_50k {
                eprintln!("[wandfuse] H5 BP Sweep generating wandfuse-synth-50k...");
                let ds = generate_synth_dataset(
                    "wandfuse-synth-50k",
                    SynthConfig {
                        num_docs: 50_000,
                        num_queries: 1000,
                        ..SynthConfig::default()
                    },
                );
                let rep = run_bp_ablation(&ds, &cfg);
                eprintln!(
                    "[wandfuse] H5 synth-50k done | {} | best={} p50={:.2}x p95={:.2}x | saved={:.1}% ({:.2}x) | log_gap=-{:.1}% | bp_build={:.0}ms | RSS={:.1} MiB",
                    rep.hypothesis_verdict,
                    rep.best_bp_mode,
                    rep.best_bp_p50_speedup,
                    rep.best_bp_p95_speedup,
                    rep.payload_bytes_saved_pct,
                    rep.payload_compression_ratio,
                    rep.log_gap_reduction_pct,
                    rep.bp_build_ms,
                    rep.peak_rss_mib
                );
                let h5_entry = extract_h5_log(&rep);
                log_lines.push(serde_json::to_string(&h5_entry).map_err(|e| e.to_string())?);
                reports.push(rep);
            }

            let bundle = BpSweepBundle {
                experiment_id: "h5_bp_docid_reordering_v0_3_interleaved".to_string(),
                dataset_track: "real_public_beir_and_synth_50k".to_string(),
                datasets: reports,
            };
            fs::write(
                out_dir.join("track_r_bp_report.json"),
                serde_json::to_string_pretty(&bundle).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            append_hypothesis_lines(&out_dir, &log_lines)?;
            let sums = write_sha256sums(&out_dir).map_err(|e| e.to_string())?;
            eprintln!(
                "[wandfuse] H5 complete; updated SHA256SUMS.json ({} artifacts).",
                sums.len()
            );
        }
        Commands::NeuralSweep {
            beir_root,
            neural_dir,
            beir_datasets,
            embed_prefix,
            model_backend,
            bp_reorder,
            timed_reps,
            out_dir,
        } => {
            fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
            let mut reports: Vec<DatasetAblationReport> = Vec::new();
            let mut log_lines: Vec<String> = Vec::new();

            for ds_name in beir_datasets
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let beir_dir = beir_root.join(ds_name);
                let corpus_bin =
                    neural_dir.join(format!("{embed_prefix}_{ds_name}_corpus.f32.bin"));
                let queries_bin =
                    neural_dir.join(format!("{embed_prefix}_{ds_name}_queries.f32.bin"));
                let ids_json = neural_dir.join(format!("{embed_prefix}_{ds_name}_ids.json"));

                eprintln!("[wandfuse] H6 Track R-Neural loading {ds_name} ({model_backend})...");
                let ds = load_beir_dataset(&beir_dir, ds_name).map_err(|e| e.to_string())?;
                let pre = load_precomputed_embeddings(
                    &corpus_bin,
                    &queries_bin,
                    &ids_json,
                    &model_backend,
                    &ds,
                )
                .map_err(|e| e.to_string())?;
                let cfg = SuiteConfig {
                    embedder_dim: pre.dim,
                    timed_reps,
                    ..SuiteConfig::default()
                };
                let rep = run_full_ablation_with_embeddings(&ds, &cfg, Some(&pre), bp_reorder);
                let h6_entry = extract_h6_log(&rep);
                eprintln!(
                    "[wandfuse] H6 {ds_name} done | {} | {}",
                    h6_entry.verdict, h6_entry.summary
                );
                log_lines.push(serde_json::to_string(&h6_entry).map_err(|e| e.to_string())?);
                reports.push(rep);
            }

            let baseline_path = out_dir.join("baseline_receipt.json");
            let mut merged_baselines = if baseline_path.exists() {
                fs::read_to_string(&baseline_path)
                    .ok()
                    .and_then(|s| serde_json::from_str::<Vec<BaselineReceipt>>(&s).ok())
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            for r in &reports {
                merged_baselines
                    .retain(|existing| existing.experiment_id != r.baseline_b0.experiment_id);
                merged_baselines.push(r.baseline_b0.clone());
            }
            fs::write(
                &baseline_path,
                serde_json::to_string_pretty(&merged_baselines).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;

            let bundle = TrackRBundle {
                dataset_track: "real_public_beir_neural".to_string(),
                model_backend,
                macro_summary: summarize_bundle(&reports),
                datasets: reports,
            };
            fs::write(
                out_dir.join("track_r_neural_report.json"),
                serde_json::to_string_pretty(&bundle).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            append_hypothesis_lines(&out_dir, &log_lines)?;
            let sums = write_sha256sums(&out_dir).map_err(|e| e.to_string())?;
            eprintln!(
                "[wandfuse] H6 complete; updated SHA256SUMS.json ({} artifacts).",
                sums.len()
            );
        }
        Commands::HashVerify {
            index_dir,
            compare_dir,
        } => {
            let (_, m1) = load_and_verify_index(&index_dir).map_err(|e| e.to_string())?;
            if let Some(dir2) = compare_dir {
                let (_, m2) = load_and_verify_index(&dir2).map_err(|e| e.to_string())?;
                if m1.logical_hash != m2.logical_hash {
                    return Err(format!(
                        "Dual-build mismatch: {} != {}",
                        m1.logical_hash, m2.logical_hash
                    ));
                }
                println!("DUAL-BUILD VERIFIED: logical_hash={}", m1.logical_hash);
            } else {
                println!(
                    "VERIFIED: logical_hash={} payload_sha256={}",
                    m1.logical_hash, m1.payload_sha256
                );
            }
        }
    }
    Ok(())
}
