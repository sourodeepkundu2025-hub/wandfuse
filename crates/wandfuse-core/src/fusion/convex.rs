//! Convex Combination Fusion with Min-Max and Theoretical Min-Max (TMM) normalization.
//!
//! Reference: Bruch, Gai & Ingber (ACM TOIS 2023), "An Analysis of Fusion Functions for Hybrid Retrieval".

use crate::fusion::sort_and_truncate;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Score normalization mode for Convex Combination.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum ConvexNorm {
    /// Empirical per-query min-max normalization over retrieved scores.
    MinMax,
    /// Theoretical Min-Max (TMM): `[0, theoretical_max_lex]` for BM25+ and `[-1, 1]` for cosine.
    Tmm,
}

/// Configuration for Convex Combination (`alpha * s_lex + (1 - alpha) * s_vec`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ConvexConfig {
    pub alpha: f32,
    pub norm: ConvexNorm,
}

impl Default for ConvexConfig {
    fn default() -> Self {
        Self {
            alpha: 0.5,
            norm: ConvexNorm::MinMax,
        }
    }
}

/// Normalize a branch's scores using empirical min-max into `[0, 1]`.
pub fn normalize_minmax(items: &[(u32, f32)]) -> Vec<(u32, f32)> {
    if items.is_empty() {
        return Vec::new();
    }
    let mut min_s = f32::INFINITY;
    let mut max_s = f32::NEG_INFINITY;
    for &(_, s) in items {
        if s < min_s {
            min_s = s;
        }
        if s > max_s {
            max_s = s;
        }
    }
    let span = max_s - min_s;
    if span <= 1e-9 {
        return items.iter().map(|&(d, _)| (d, 1.0)).collect();
    }
    let inv = 1.0 / span;
    items
        .iter()
        .map(|&(d, s)| (d, ((s - min_s) * inv).clamp(0.0, 1.0)))
        .collect()
}

/// Normalize lexical BM25+ scores via TMM (`[0, theoretical_max]`) and cosine via `[-1, 1] -> [0, 1]`.
pub fn convex_fuse(
    lex: &[(u32, f32)],
    vec: &[(u32, f32)],
    top_k: usize,
    cfg: ConvexConfig,
    theoretical_max_lex: Option<f32>,
) -> Vec<(u32, f32)> {
    if top_k == 0 {
        return Vec::new();
    }
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let beta = 1.0 - alpha;

    let norm_lex = match cfg.norm {
        ConvexNorm::MinMax => normalize_minmax(lex),
        ConvexNorm::Tmm => {
            let max_bound = theoretical_max_lex
                .filter(|&m| m > 1e-6)
                .unwrap_or_else(|| lex.iter().map(|&(_, s)| s).fold(1.0_f32, f32::max));
            let inv = 1.0 / max_bound;
            lex.iter()
                .map(|&(d, s)| (d, (s * inv).clamp(0.0, 1.0)))
                .collect()
        }
    };

    let norm_vec = match cfg.norm {
        ConvexNorm::MinMax => normalize_minmax(vec),
        ConvexNorm::Tmm => vec
            .iter()
            .map(|&(d, s)| (d, ((s + 1.0) * 0.5).clamp(0.0, 1.0)))
            .collect(),
    };

    let mut scores: HashMap<u32, f32> = HashMap::with_capacity(lex.len() + vec.len());
    for (doc_id, s) in norm_lex {
        *scores.entry(doc_id).or_insert(0.0) += alpha * s;
    }
    for (doc_id, s) in norm_vec {
        *scores.entry(doc_id).or_insert(0.0) += beta * s;
    }

    sort_and_truncate(scores.into_iter().collect(), top_k)
}
