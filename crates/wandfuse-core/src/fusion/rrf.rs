//! Reciprocal Rank Fusion (Cormack, Clarke & Büttcher, SIGIR 2009).

use crate::fusion::sort_and_truncate;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Configuration for Reciprocal Rank Fusion (`S(d) = sum_m 1 / (k + rank_m(d))`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct RrfConfig {
    pub k: f32,
}

impl Default for RrfConfig {
    fn default() -> Self {
        Self { k: 60.0 }
    }
}

/// Fuse lexical and dense candidate rankings via RRF.
pub fn rrf_fuse(
    lex: &[(u32, f32)],
    vec: &[(u32, f32)],
    top_k: usize,
    cfg: RrfConfig,
) -> Vec<(u32, f32)> {
    if top_k == 0 {
        return Vec::new();
    }
    let k_rrf = cfg.k.max(1e-6);
    let mut scores: HashMap<u32, f32> = HashMap::with_capacity(lex.len() + vec.len());

    for (rank0, &(doc_id, _)) in lex.iter().enumerate() {
        let contrib = 1.0 / (k_rrf + (rank0 as f32 + 1.0));
        *scores.entry(doc_id).or_insert(0.0) += contrib;
    }
    for (rank0, &(doc_id, _)) in vec.iter().enumerate() {
        let contrib = 1.0 / (k_rrf + (rank0 as f32 + 1.0));
        *scores.entry(doc_id).or_insert(0.0) += contrib;
    }

    sort_and_truncate(scores.into_iter().collect(), top_k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_rewards_dual_branch_consensus() {
        let lex = vec![(1, 10.0), (2, 8.0), (3, 5.0)];
        let vec = vec![(2, 0.9), (4, 0.8), (1, 0.7)];
        let fused = rrf_fuse(&lex, &vec, 4, RrfConfig { k: 60.0 });
        // doc 2 is rank 2 + rank 1; doc 1 is rank 1 + rank 3 -> doc 2 beats doc 1
        assert_eq!(fused[0].0, 2);
        assert_eq!(fused[1].0, 1);
    }
}
