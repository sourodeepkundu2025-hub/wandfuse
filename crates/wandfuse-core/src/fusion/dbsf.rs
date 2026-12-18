//! Distribution-Based Score Fusion (`DBSF`, Qdrant v1.11+ 2024).
//!
//! Normalizes each branch's candidate scores using `mu +/- 3 * sigma` bounds before combining,
//! preserving score-gap magnitude information discarded by rank-only fusion.

use crate::fusion::sort_and_truncate;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Configuration for static DBSF (`alpha * s_lex_dbsf + (1 - alpha) * s_vec_dbsf`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct DbsfConfig {
    pub alpha: f32,
}

impl Default for DbsfConfig {
    fn default() -> Self {
        Self { alpha: 0.5 }
    }
}

/// Normalize a candidate list via `mu +/- 3 * sigma` clamped to `[0, 1]`.
pub fn dbsf_normalize(items: &[(u32, f32)]) -> Vec<(u32, f32)> {
    if items.is_empty() {
        return Vec::new();
    }
    let n = items.len() as f64;
    let mean = items.iter().map(|&(_, s)| s as f64).sum::<f64>() / n;
    let var = items
        .iter()
        .map(|&(_, s)| {
            let d = (s as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let std = var.sqrt();
    if std < 1e-9 {
        return items.iter().map(|&(d, _)| (d, 0.5)).collect();
    }
    let lo = mean - 3.0 * std;
    let span = 6.0 * std;
    items
        .iter()
        .map(|&(d, s)| {
            let norm = (((s as f64) - lo) / span).clamp(0.0, 1.0) as f32;
            (d, norm)
        })
        .collect()
}

/// Static DBSF fusion over lexical and dense candidate rankings.
pub fn dbsf_fuse(
    lex: &[(u32, f32)],
    vec: &[(u32, f32)],
    top_k: usize,
    cfg: DbsfConfig,
) -> Vec<(u32, f32)> {
    if top_k == 0 {
        return Vec::new();
    }
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let beta = 1.0 - alpha;

    let norm_lex = dbsf_normalize(lex);
    let norm_vec = dbsf_normalize(vec);

    let mut scores: HashMap<u32, f32> = HashMap::with_capacity(lex.len() + vec.len());
    for (doc_id, s) in norm_lex {
        *scores.entry(doc_id).or_insert(0.0) += alpha * s;
    }
    for (doc_id, s) in norm_vec {
        *scores.entry(doc_id).or_insert(0.0) += beta * s;
    }

    sort_and_truncate(scores.into_iter().collect(), top_k)
}
