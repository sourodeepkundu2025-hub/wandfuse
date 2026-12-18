//! Hybrid lexical + dense candidate fusion algorithms:
//! - Reciprocal Rank Fusion (`RRF`, Cormack et al. 2009)
//! - Convex Combination (`CC`, Bruch et al. 2023; Min-Max & TMM normalization)
//! - Distribution-Based Score Fusion (`DBSF`, Qdrant 2024; `mu +/- 3*sigma`)
//! - Novel zero-ML Entropy-Dispersion Adaptive Fusion (`EDAF`)

pub mod convex;
pub mod dbsf;
pub mod edaf;
pub mod rrf;

pub use convex::{convex_fuse, ConvexConfig, ConvexNorm};
pub use dbsf::{dbsf_fuse, dbsf_normalize, DbsfConfig};
pub use edaf::{edaf_fuse, EdafConfig, EdafDiagnostics};
pub use rrf::{rrf_fuse, RrfConfig};

use serde::{Deserialize, Serialize};

/// Unified fusion strategy selector.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum FusionStrategy {
    Rrf(RrfConfig),
    Convex(ConvexConfig),
    Dbsf(DbsfConfig),
    Edaf(EdafConfig),
}

impl Default for FusionStrategy {
    fn default() -> Self {
        Self::Edaf(EdafConfig::default())
    }
}

/// Optional per-query auxiliary signals supplied to score-aware fusion methods.
#[derive(Debug, Clone, Copy, Default)]
pub struct FusionContext {
    /// Query lexical specificity `S_idf(q) = max_{t in q} IDF(t) / IDF_max in [0, 1]`.
    pub query_idf_specificity: f32,
    /// Optional theoretical BM25+ maximum score `sum_{t in q} list_max(t)` for TMM normalization.
    pub theoretical_max_lex: Option<f32>,
}

/// Output of hybrid fusion including optional EDAF per-query diagnostics.
#[derive(Debug, Clone)]
pub struct FusionOutput {
    pub results: Vec<(u32, f32)>,
    pub edaf_diagnostics: Option<EdafDiagnostics>,
}

/// Execute the configured fusion strategy with canonical `(score DESC, doc_id ASC)` tie-breaking.
pub fn fuse_rankings(
    strategy: &FusionStrategy,
    lex: &[(u32, f32)],
    vec: &[(u32, f32)],
    k: usize,
    ctx: FusionContext,
) -> FusionOutput {
    match strategy {
        FusionStrategy::Rrf(cfg) => FusionOutput {
            results: rrf_fuse(lex, vec, k, *cfg),
            edaf_diagnostics: None,
        },
        FusionStrategy::Convex(cfg) => FusionOutput {
            results: convex_fuse(lex, vec, k, *cfg, ctx.theoretical_max_lex),
            edaf_diagnostics: None,
        },
        FusionStrategy::Dbsf(cfg) => FusionOutput {
            results: dbsf_fuse(lex, vec, k, *cfg),
            edaf_diagnostics: None,
        },
        FusionStrategy::Edaf(cfg) => {
            let (results, diag) = edaf_fuse(lex, vec, k, ctx.query_idf_specificity, *cfg);
            FusionOutput {
                results,
                edaf_diagnostics: Some(diag),
            }
        }
    }
}

/// Canonical descending sort by score with ascending `doc_id` tie-breaking.
#[inline]
pub(crate) fn sort_and_truncate(mut items: Vec<(u32, f32)>, k: usize) -> Vec<(u32, f32)> {
    items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    items.truncate(k);
    items
}
