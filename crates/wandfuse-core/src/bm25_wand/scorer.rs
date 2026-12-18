//! BM25+ (`k1 = 1.2, b = 0.75, delta = 0.5`) scoring and exact upper-bound calculus.
//!
//! Reference: Lv & Zhai (CIKM 2011), "Lower-Bounding Term Frequency Normalization".

use serde::{Deserialize, Serialize};

/// BM25+ hyperparameters (default: `k1 = 1.2, b = 0.75, delta = 0.5`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Bm25Params {
    pub k1: f32,
    pub b: f32,
    pub delta: f32,
}

impl Default for Bm25Params {
    fn default() -> Self {
        Self {
            k1: 1.2,
            b: 0.75,
            delta: 0.5,
        }
    }
}

/// Stateless BM25+ scorer with precomputed corpus statistics.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Bm25Scorer {
    pub params: Bm25Params,
    pub num_docs: u32,
    pub avgdl: f32,
    pub idf_max: f32,
}

impl Bm25Scorer {
    pub fn new(params: Bm25Params, num_docs: u32, avgdl: f32) -> Self {
        let safe_avgdl = if avgdl > 0.0 { avgdl } else { 1.0 };
        let idf_max = if num_docs == 0 {
            1.0
        } else {
            Self::compute_idf(num_docs, 1)
        };
        Self {
            params,
            num_docs,
            avgdl: safe_avgdl,
            idf_max,
        }
    }

    /// Strict non-negative BM25+ IDF: `ln(1 + (N - df + 0.5) / (df + 0.5)) == ln((N + 1) / (df + 0.5))`.
    #[inline]
    pub fn compute_idf(num_docs: u32, df: u32) -> f32 {
        let n = num_docs as f64;
        let d = df as f64;
        ((n + 1.0) / (d + 0.5)).ln().max(0.0) as f32
    }

    /// Compute the normalized TF + delta factor (without IDF multiplication).
    #[inline]
    pub fn tf_component(&self, tf: u32, doc_len: u32) -> f32 {
        let tf_f = tf as f32;
        let dl_norm = 1.0 - self.params.b + self.params.b * (doc_len as f32 / self.avgdl);
        let denom = tf_f + self.params.k1 * dl_norm;
        if denom <= 0.0 {
            self.params.delta
        } else {
            (tf_f * (self.params.k1 + 1.0)) / denom + self.params.delta
        }
    }

    /// Exact BM25+ contribution of a single term occurrence `(tf, doc_len)` weighted by `idf`.
    #[inline]
    pub fn term_score(&self, idf: f32, tf: u32, doc_len: u32) -> f32 {
        idf * self.tf_component(tf, doc_len)
    }

    /// Query lexical specificity `S_idf(q) = max_{t in q} IDF(t) / IDF_max in [0, 1]`.
    #[inline]
    pub fn query_specificity(&self, max_query_idf: f32) -> f32 {
        if self.idf_max <= 0.0 {
            0.0
        } else {
            (max_query_idf / self.idf_max).clamp(0.0, 1.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bm25_plus_monotonicity_and_lower_bound() {
        let scorer = Bm25Scorer::new(Bm25Params::default(), 1000, 100.0);
        let idf = Bm25Scorer::compute_idf(1000, 10);
        assert!(idf > 4.0);
        let s1 = scorer.term_score(idf, 1, 5000);
        let s2 = scorer.term_score(idf, 2, 5000);
        let s_short = scorer.term_score(idf, 1, 20);
        // BM25+ guarantees strictly > idf * delta even for very long documents
        assert!(s1 > idf * 0.5);
        assert!(s2 > s1);
        assert!(s_short > s1);
    }
}
