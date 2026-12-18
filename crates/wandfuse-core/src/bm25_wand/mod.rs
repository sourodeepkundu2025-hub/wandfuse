//! Block-compressed postings (`B = 128`), BM25+ scoring, Recursive Graph Bisection (BP)
//! docID reordering, and exact / SLA-tightened Block-Max WAND & Block-Max MaxScore iterators.

pub mod bmw_iter;
pub mod bp_reorder;
pub mod postings;
pub mod scorer;

pub use bmw_iter::{Bm25SearchStats, InvertedIndex, LexicalScratch, LexicalSearchMode};
pub use bp_reorder::{compute_bp_reordering, BpConfig, BpReorderResult};
pub use postings::{BlockMeta, PostingList, BLOCK_SIZE};
pub use scorer::{Bm25Params, Bm25Scorer};
