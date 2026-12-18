#![forbid(unsafe_code)]
//! `wandfuse`: Hybrid Lexical (Block-Max WAND BM25+) + Quantized Vector (FP32/SQ8/BQ1 HNSW)
//! + Entropy-Dispersion Adaptive Fusion (`EDAF`) + Anytime SLA Retrieval Engine.

pub use wandfuse_core::*;
