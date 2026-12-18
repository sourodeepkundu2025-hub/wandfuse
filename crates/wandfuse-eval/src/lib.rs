//! `wandfuse-eval`: BEIR Track R ingestion, deterministic Track S synthetic stress generator,
//! pure-Rust local distributional embedder, exact IR metrics, 5-rep warm median +/- IQR latency
//! + peak RSS benchmarking, paired query-unit bootstrap (`B = 2000`), and `/autoresearch` runner.

pub mod beir_loader;
pub mod bootstrap;
pub mod embedder;
pub mod latency;
pub mod metrics;
pub mod runner;
pub mod synth_gen;
