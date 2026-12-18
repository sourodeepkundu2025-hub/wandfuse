//! `wandfuse-eval`: BEIR Track R ingestion, Track R-Neural precomputed binary `f32` embedding
//! loader, deterministic Track S synthetic stress generator, pure-Rust local distributional
//! embedder, exact IR metrics, interleaved multi-rep warm median +/- IQR latency + peak RSS
//! benchmarking, paired query-unit bootstrap (`B = 10,000`) + Holm-Bonferroni adjustment,
//! and `/autoresearch` runner (`B0`, `H1..H6`).

pub mod beir_loader;
pub mod bootstrap;
pub mod embedder;
pub mod latency;
pub mod metrics;
pub mod neural_loader;
pub mod runner;
pub mod synth_gen;
