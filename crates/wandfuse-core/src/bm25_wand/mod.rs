//! Block-compressed postings (`B = 128`), BM25+ scoring, and exact / SLA-tightened
//! Block-Max WAND dynamic-pruning top-K iterator.

pub mod bmw_iter;
pub mod postings;
pub mod scorer;

pub use bmw_iter::{Bm25SearchStats, InvertedIndex, LexicalScratch, LexicalSearchMode};
pub use postings::{BlockMeta, PostingList, BLOCK_SIZE};
pub use scorer::{Bm25Params, Bm25Scorer};
