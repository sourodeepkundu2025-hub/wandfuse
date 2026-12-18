//! `wandfuse` CLI: `build | query | eval | sweep | hash-verify`

use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use wandfuse_core::anytime::AnytimeConfig;
use wandfuse_core::bm25_wand::{Bm25Params, LexicalSearchMode};
use wandfuse_core::fusion::{
    ConvexConfig, ConvexNorm, DbsfConfig, EdafConfig, FusionStrategy, RrfConfig,
};
use wandfuse_core::manifest::{load_and_verify_index, save_index};
use wandfuse_core::tokenizer::Analyzer;
use wandfuse_core::vector_hnsw::{Bq1RescoreTier, HnswConfig, QuantMode};
use wandfuse_core::{HybridIndex, HybridScratch, HybridSearchConfig};
use wandfuse_eval::beir_loader::{load_beir_dataset, EvalDataset};
use wandfuse_eval::embedder::{DeterministicLocalEmbedder, EmbedderConfig};
use wandfuse_eval::runner::{
    extract_hypothesis_log, run_full_ablation, write_sha256sums, BaselineReceipt,
    DatasetAblationReport, SuiteConfig,
};
use wandfuse_eval::synth_gen::{generate_synth_dataset, SynthConfig};

#[derive(Parser)]
#[command(
    name = "wandfuse",
    version,
    about = "Hybrid Block-Max WAND BM25+ + Quantized HNSW + EDAF + Anytime SLA Retrieval Engine"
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
    /// Run a single-dataset evaluation (`B0` + `H1..H4`) and write report JSON.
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
        #[arg(long)]
        out_json: PathBuf,
    },
    /// Execute full `/autoresearch` sweep across Track S and/or multiple Track R BEIR datasets,
    /// emitting `baseline_receipt.json`, `HYPOTHESIS_LOG.jsonl`, `track_r_report.json`,
    /// `track_s_report.json`, and `SHA256SUMS.json`.
    Sweep {
        /// Optional root directory containing extracted BEIR folders (`scifact`, `nfcorpus`, `fiqa`).
        #[arg(long)]
        beir_root: Option<PathBuf>,
        /// Comma-separated BEIR dataset names under `--beir-root` (e.g. `scifact,nfcorpus,fiqa`).
        #[arg(long, default_value = "scifact,nfcorpus,fiqa")]
        beir_datasets: String,
        /// Run synthetic Track S (`wandfuse-synth-50k` by default).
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
        /// Directory where all receipt and report artifacts are written.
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
    mean_rrf60_ndcg10: f64,
    mean_dbsf_ndcg10: f64,
    mean_edaf_ndcg10: f64,
    mean_bmw_p95_speedup: f64,
    mean_sq8_ram_reduction: f64,
    mean_50pct_work_retention: f64,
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
            let index = HybridIndex::build(
                &doc_ids,
                &doc_texts,
                &vecs,
                dim,
                analyzer,
                Bm25Params::default(),
                to_quant_mode(quant),
                HnswConfig::default(),
            );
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
            let cfg = HybridSearchConfig {
                top_k,
                candidate_depth: top_k.max(100),
                lexical_mode: LexicalSearchMode::BlockMaxWand,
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
            out_json,
        } => {
            let dataset =
                load_dataset_from_args(beir_dir, dataset_name, synth_docs, synth_queries)?;
            let cfg = SuiteConfig {
                embedder_dim: dim,
                timed_reps,
                ..SuiteConfig::default()
            };
            let report = run_full_ablation(&dataset, &cfg);
            if let Some(parent) = out_json.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            let payload = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
            fs::write(&out_json, payload).map_err(|e| e.to_string())?;
            println!(
                "Completed {} ({}) | B0 nDCG@10={:.4} | H1={} ({:.2}x) | H2={} | H3={} | H4={}",
                report.dataset_name,
                report.dataset_track,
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

            // Track S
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
                eprintln!(
                    "[wandfuse] Track S done | RSS={:.1} MiB | H1={} ({:.2}x) | H2={} | H3={} (delta={:+.4}) | H4={} ({:.1}%)",
                    rep.peak_rss_mib,
                    rep.h1_bmw.hypothesis_verdict,
                    rep.h1_bmw.p95_speedup,
                    rep.h2_quant_hnsw.hypothesis_verdict,
                    rep.h3_fusion.hypothesis_verdict,
                    rep.h3_fusion.edaf_vs_rrf60.delta,
                    rep.h4_anytime_sla.hypothesis_verdict,
                    rep.h4_anytime_sla.retention_at_50pct_work
                );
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

            // Track R (real public BEIR)
            if let Some(root) = beir_root {
                let mut track_r_reports: Vec<DatasetAblationReport> = Vec::new();
                for ds_name in beir_datasets
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let dir = root.join(ds_name);
                    if !dir.exists() {
                        eprintln!("[wandfuse] Skipping missing BEIR directory for {ds_name}");
                        continue;
                    }
                    eprintln!("[wandfuse] Loading Track R BEIR dataset: {ds_name}...");
                    let ds = load_beir_dataset(&dir, ds_name).map_err(|e| e.to_string())?;
                    eprintln!(
                        "[wandfuse] Running Track R {ds_name}: {} docs, {} judged queries...",
                        ds.docs.len(),
                        ds.queries.len()
                    );
                    let rep = run_full_ablation(&ds, &cfg);
                    eprintln!(
                        "[wandfuse] Track R {ds_name} done | RSS={:.1} MiB | H1={} ({:.2}x) | H2={} | H3={} (delta={:+.4}) | H4={} ({:.1}%)",
                        rep.peak_rss_mib,
                        rep.h1_bmw.hypothesis_verdict,
                        rep.h1_bmw.p95_speedup,
                        rep.h2_quant_hnsw.hypothesis_verdict,
                        rep.h3_fusion.hypothesis_verdict,
                        rep.h3_fusion.edaf_vs_rrf60.delta,
                        rep.h4_anytime_sla.hypothesis_verdict,
                        rep.h4_anytime_sla.retention_at_50pct_work
                    );
                    all_baselines.push(rep.baseline_b0.clone());
                    for entry in extract_hypothesis_log(&rep) {
                        log_lines.push(serde_json::to_string(&entry).map_err(|e| e.to_string())?);
                    }
                    track_r_reports.push(rep);
                }

                if !track_r_reports.is_empty() {
                    let n = track_r_reports.len() as f64;
                    let mean_rrf60 = track_r_reports
                        .iter()
                        .map(|r| {
                            r.h3_fusion
                                .methods
                                .iter()
                                .find(|m| m.name == "rrf_k60")
                                .map_or(0.0, |m| m.metrics.ndcg_at_10)
                        })
                        .sum::<f64>()
                        / n;
                    let mean_dbsf = track_r_reports
                        .iter()
                        .map(|r| {
                            r.h3_fusion
                                .methods
                                .iter()
                                .find(|m| m.name.starts_with("dbsf_"))
                                .map_or(0.0, |m| m.metrics.ndcg_at_10)
                        })
                        .sum::<f64>()
                        / n;
                    let mean_edaf = track_r_reports
                        .iter()
                        .map(|r| {
                            r.h3_fusion
                                .methods
                                .iter()
                                .find(|m| m.name == "edaf")
                                .map_or(0.0, |m| m.metrics.ndcg_at_10)
                        })
                        .sum::<f64>()
                        / n;
                    let mean_bmw_sp = track_r_reports
                        .iter()
                        .map(|r| r.h1_bmw.p95_speedup)
                        .sum::<f64>()
                        / n;
                    let mean_sq8_ram = track_r_reports
                        .iter()
                        .map(|r| r.h2_quant_hnsw.sq8_ram_reduction)
                        .sum::<f64>()
                        / n;
                    let mean_ret = track_r_reports
                        .iter()
                        .map(|r| r.h4_anytime_sla.retention_at_50pct_work)
                        .sum::<f64>()
                        / n;

                    let bundle = TrackRBundle {
                        dataset_track: "real_public_beir".to_string(),
                        model_backend: "deterministic_local".to_string(),
                        macro_summary: TrackRMacroSummary {
                            num_datasets: track_r_reports.len(),
                            mean_rrf60_ndcg10: mean_rrf60,
                            mean_dbsf_ndcg10: mean_dbsf,
                            mean_edaf_ndcg10: mean_edaf,
                            mean_bmw_p95_speedup: mean_bmw_sp,
                            mean_sq8_ram_reduction: mean_sq8_ram,
                            mean_50pct_work_retention: mean_ret,
                        },
                        datasets: track_r_reports,
                    };
                    fs::write(
                        out_dir.join("track_r_report.json"),
                        serde_json::to_string_pretty(&bundle).map_err(|e| e.to_string())?,
                    )
                    .map_err(|e| e.to_string())?;
                }
            }

            // Write frozen baseline_receipt.json (merged if already present or fresh)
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

            // Append/update HYPOTHESIS_LOG.jsonl
            let log_path = out_dir.join("HYPOTHESIS_LOG.jsonl");
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&log_path)
                .map_err(|e| e.to_string())?;
            for line in log_lines {
                writeln!(f, "{line}").map_err(|e| e.to_string())?;
            }

            let sums = write_sha256sums(&out_dir).map_err(|e| e.to_string())?;
            eprintln!(
                "[wandfuse] Wrote SHA256SUMS.json ({} artifacts verified).",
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
