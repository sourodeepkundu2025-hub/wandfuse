//! Novel Zero-ML Mechanism: Entropy-Dispersion Adaptive Fusion (`EDAF`).
//!
//! Computes a per-query lexical confidence weight `lambda(q) in [lambda_min, lambda_max]`
//! in `O(M log M)` scalar operations (~10-16 microseconds end-to-end) from three scale-invariant signals:
//! 1. Boltzmann Normalized Concentration `C_m(q) = 1 - H(p^(m)) / ln(M)`
//! 2. Top-Gap Dispersion `G_m(q) = (s_(1) - median(s_1..M)) / (IQR(s_1..M) + eps)`
//! 3. Query Lexical Specificity `S_idf(q) = max_{t in q} IDF(t) / IDF_max`
//!
//! Blends DBSF-normalized lexical and dense scores via:
//! `S_EDAF(q, d) = lambda(q) * s_lex^DBSF(q, d) + (1 - lambda(q)) * s_vec^DBSF(q, d)`.

use crate::fusion::dbsf::dbsf_normalize;
use crate::fusion::sort_and_truncate;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Hyperparameters for Entropy-Dispersion Adaptive Fusion (`EDAF`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct EdafConfig {
    /// Top-`M` candidates per branch inspected for entropy & dispersion (spec default = 50).
    pub m: usize,
    /// Boltzmann softmax temperature `tau` over standardized `[0, 1]` scores.
    pub tau: f32,
    /// Weight on normalized inverse-entropy concentration `C_m(q)`.
    pub w_c: f32,
    /// Weight on `tanh(G_m(q))` top-gap dispersion.
    pub w_g: f32,
    /// Weight on lexical query specificity `S_idf(q)`.
    pub w_i: f32,
    /// Neutral center for `S_idf(q)` so balanced queries degenerate smoothly to static DBSF.
    pub idf_pivot: f32,
    /// Sigmoid steepness `beta`.
    pub beta: f32,
    /// Lower clamp on lexical blend weight `lambda(q)`.
    pub lambda_min: f32,
    /// Upper clamp on lexical blend weight `lambda(q)`.
    pub lambda_max: f32,
}

impl Default for EdafConfig {
    fn default() -> Self {
        Self {
            m: 50,
            tau: 0.25,
            w_c: 1.0,
            w_g: 0.65,
            w_i: 1.25,
            idf_pivot: 0.55,
            beta: 2.8,
            lambda_min: 0.15,
            lambda_max: 0.88,
        }
    }
}

/// Full interpretable per-query diagnostic trace emitted by `EDAF`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct EdafDiagnostics {
    pub lambda: f32,
    pub c_lex: f32,
    pub c_vec: f32,
    pub g_lex: f32,
    pub g_vec: f32,
    pub s_idf: f32,
    pub z_lex: f32,
    pub z_vec: f32,
}

/// Compute `(C_m, G_m)` over the top-`M` sorted candidate scores of a single branch.
/// `norm_scores` are DBSF-normalized `[0, 1]` scores; `raw_scores` are the raw branch scores.
fn branch_concentration_and_gap(
    raw_scores: &[(u32, f32)],
    norm_scores: &[(u32, f32)],
    m: usize,
    tau: f32,
) -> (f32, f32) {
    let take = raw_scores.len().min(norm_scores.len()).min(m);
    if take == 0 {
        return (0.0, 0.0);
    }
    if take == 1 {
        return (1.0, 1.0);
    }

    // 1. Boltzmann concentration C_m(q) = 1 - H(p) / ln(M)
    let inv_tau = 1.0 / (tau.max(1e-4) as f64);
    let mut max_ns = f64::NEG_INFINITY;
    for &(_, s) in &norm_scores[..take] {
        let sf = s as f64;
        if sf > max_ns {
            max_ns = sf;
        }
    }

    let mut exps = [0.0_f64; 64];
    let mut exps_vec = Vec::new();
    let weights: &mut [f64] = if take <= 64 {
        &mut exps[..take]
    } else {
        exps_vec.resize(take, 0.0);
        &mut exps_vec
    };

    let mut sum_exp = 0.0_f64;
    for (i, &(_, s)) in norm_scores[..take].iter().enumerate() {
        let w = (((s as f64) - max_ns) * inv_tau).exp();
        weights[i] = w;
        sum_exp += w;
    }

    let mut entropy = 0.0_f64;
    if sum_exp > 0.0 {
        let inv_sum = 1.0 / sum_exp;
        for &w in weights.iter() {
            let p = w * inv_sum;
            if p > 1e-15 {
                entropy -= p * p.ln();
            }
        }
    }
    let max_entropy = (take as f64).ln();
    let concentration = if max_entropy > 0.0 {
        (1.0 - entropy / max_entropy).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };

    // 2. Top-Gap Dispersion G_m(q) = (s_(1) - median(s_1..M)) / (IQR(s_1..M) + eps)
    // Input `raw_scores` is already sorted descending; extract slice and sort ascending for quartiles
    let mut vals = [0.0_f32; 64];
    let mut vals_vec: Vec<f32>;
    let sorted: &mut [f32] = if take <= 64 {
        for (i, &(_, s)) in raw_scores[..take].iter().enumerate() {
            vals[i] = s;
        }
        &mut vals[..take]
    } else {
        vals_vec = raw_scores[..take].iter().map(|&(_, s)| s).collect();
        &mut vals_vec
    };
    sorted.sort_by(|a, b| a.total_cmp(b));

    let s_top = sorted[take - 1];
    let median = percentile_sorted(sorted, 0.50);
    let q1 = percentile_sorted(sorted, 0.25);
    let q3 = percentile_sorted(sorted, 0.75);
    let iqr = (q3 - q1).max(0.0);
    let eps = 1e-6_f32;
    let gap = ((s_top - median).max(0.0)) / (iqr + eps);

    (concentration, gap)
}

#[inline]
fn percentile_sorted(sorted: &[f32], p: f32) -> f32 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((n - 1) as f32);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f32);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Execute Entropy-Dispersion Adaptive Fusion (`EDAF`) and return fused ranking + diagnostics.
pub fn edaf_fuse(
    lex: &[(u32, f32)],
    vec: &[(u32, f32)],
    top_k: usize,
    query_idf_specificity: f32,
    cfg: EdafConfig,
) -> (Vec<(u32, f32)>, EdafDiagnostics) {
    if top_k == 0 {
        return (Vec::new(), EdafDiagnostics::default());
    }

    let s_idf = query_idf_specificity.clamp(0.0, 1.0);
    // Gate 6 P1-5: Match Algorithm 1 by returning raw top-K when one branch is empty,
    // avoiding DBSF 3-sigma clipping ties that could invert top outlier ordering.
    if lex.is_empty() && vec.is_empty() {
        return (
            Vec::new(),
            EdafDiagnostics {
                lambda: 0.5,
                s_idf,
                ..EdafDiagnostics::default()
            },
        );
    }
    if lex.is_empty() {
        let norm_vec = dbsf_normalize(vec);
        let (c_vec, g_vec) = branch_concentration_and_gap(vec, &norm_vec, cfg.m.max(2), cfg.tau);
        let z_lex = cfg.w_i * (s_idf - cfg.idf_pivot);
        let z_vec = cfg.w_c * c_vec + cfg.w_g * g_vec.tanh();
        let diag = EdafDiagnostics {
            lambda: 0.0,
            c_lex: 0.0,
            c_vec,
            g_lex: 0.0,
            g_vec,
            s_idf,
            z_lex,
            z_vec,
        };
        return (sort_and_truncate(vec.to_vec(), top_k), diag);
    }
    if vec.is_empty() {
        let norm_lex = dbsf_normalize(lex);
        let (c_lex, g_lex) = branch_concentration_and_gap(lex, &norm_lex, cfg.m.max(2), cfg.tau);
        let z_lex = cfg.w_c * c_lex + cfg.w_g * g_lex.tanh() + cfg.w_i * (s_idf - cfg.idf_pivot);
        let diag = EdafDiagnostics {
            lambda: 1.0,
            c_lex,
            c_vec: 0.0,
            g_lex,
            g_vec: 0.0,
            s_idf,
            z_lex,
            z_vec: 0.0,
        };
        return (sort_and_truncate(lex.to_vec(), top_k), diag);
    }

    let norm_lex = dbsf_normalize(lex);
    let norm_vec = dbsf_normalize(vec);

    let (c_lex, g_lex) = branch_concentration_and_gap(lex, &norm_lex, cfg.m.max(2), cfg.tau);
    let (c_vec, g_vec) = branch_concentration_and_gap(vec, &norm_vec, cfg.m.max(2), cfg.tau);

    let z_lex = cfg.w_c * c_lex + cfg.w_g * g_lex.tanh() + cfg.w_i * (s_idf - cfg.idf_pivot);
    let z_vec = cfg.w_c * c_vec + cfg.w_g * g_vec.tanh();

    let lambda =
        cfg.lambda_min + (cfg.lambda_max - cfg.lambda_min) * sigmoid(cfg.beta * (z_lex - z_vec));
    let vec_weight = 1.0 - lambda;

    let mut scores: HashMap<u32, f32> = HashMap::with_capacity(lex.len() + vec.len());
    for (doc_id, s) in norm_lex {
        *scores.entry(doc_id).or_insert(0.0) += lambda * s;
    }
    for (doc_id, s) in norm_vec {
        *scores.entry(doc_id).or_insert(0.0) += vec_weight * s;
    }

    let diag = EdafDiagnostics {
        lambda,
        c_lex,
        c_vec,
        g_lex,
        g_vec,
        s_idf,
        z_lex,
        z_vec,
    };

    (sort_and_truncate(scores.into_iter().collect(), top_k), diag)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edaf_shifts_weight_to_lexical_on_sharp_rare_entity_query() {
        // Sharp lexical spike (rare CVE entity) vs flat/noisy dense scores
        let mut lex = vec![(100, 28.5), (101, 26.0)];
        for i in 0..48u32 {
            lex.push((200 + i, 3.0 - (i as f32) * 0.01));
        }
        let mut vec = Vec::new();
        for i in 0..50u32 {
            vec.push((300 + i, 0.52 - (i as f32) * 0.002));
        }
        let cfg = EdafConfig::default();
        let (_, diag_entity) = edaf_fuse(&lex, &vec, 10, 0.98, cfg);

        // Diffuse lexical vs sharp dense semantic match
        let mut lex_diff = Vec::new();
        for i in 0..50u32 {
            lex_diff.push((200 + i, 5.2 - (i as f32) * 0.02));
        }
        let mut vec_sharp = vec![(400, 0.97), (401, 0.94)];
        for i in 0..48u32 {
            vec_sharp.push((500 + i, 0.35 - (i as f32) * 0.002));
        }
        let (_, diag_semantic) = edaf_fuse(&lex_diff, &vec_sharp, 10, 0.20, cfg);

        assert!(
            diag_entity.lambda > 0.65,
            "expected high lexical weight on entity query, got {}",
            diag_entity.lambda
        );
        assert!(
            diag_semantic.lambda < 0.40,
            "expected low lexical weight on semantic query, got {}",
            diag_semantic.lambda
        );
        assert!(diag_entity.lambda > diag_semantic.lambda + 0.30);
    }

    #[test]
    fn edaf_degenerates_smoothly_when_branches_symmetric() {
        let branch: Vec<(u32, f32)> = (0..30u32).map(|i| (i, 10.0 - (i as f32) * 0.2)).collect();
        let cfg = EdafConfig {
            lambda_min: 0.2,
            lambda_max: 0.8,
            idf_pivot: 0.5,
            ..EdafConfig::default()
        };
        let (_, diag) = edaf_fuse(&branch, &branch, 10, 0.5, cfg);
        assert!((diag.lambda - 0.5).abs() < 1e-5);
    }

    #[test]
    fn edaf_empty_branch_preserves_raw_outlier_order() {
        // Gate 6 P1-5 regression: two outliers both exceeding mu + 3*sigma must keep raw order.
        let mut vec_hits = vec![(20u32, 100.0_f32), (10u32, 50.0_f32)];
        for i in 100..140u32 {
            vec_hits.push((i, 1.0));
        }
        let (res, diag) = edaf_fuse(&[], &vec_hits, 5, 0.5, EdafConfig::default());
        assert_eq!(diag.lambda, 0.0);
        assert_eq!(res[0].0, 20);
        assert_eq!(res[1].0, 10);
    }
}
