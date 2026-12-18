//! Multi-layer flat-arena HNSW with FP32, SQ8 (per-dim affine u8), and
//! BQ1 (u64 bitpacked Hamming popcnt + top-R SQ8/FP32 rescore).

pub mod distance;
pub mod hnsw;
pub mod quantize;

pub use hnsw::{HnswConfig, HnswIndex, HnswSearchScratch, HnswSearchStats};
pub use quantize::{Bq1RescoreTier, QuantMode, QuantizedVectorStore, VectorMemoryStats};
