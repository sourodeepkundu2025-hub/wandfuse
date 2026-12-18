//! Standard IR ranking evaluation metrics: `nDCG@10`, `Recall@10`, `Recall@100`, `MRR@10`, `MAP@100`.
//!
//! Returns both macro-averaged scores and per-query metric arrays for paired bootstrap testing.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Macro-averaged IR evaluation metrics.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct IrMetrics {
    pub ndcg_at_10: f64,
    pub recall_at_10: f64,
    pub recall_at_100: f64,
    pub mrr_at_10: f64,
    pub map_at_100: f64,
    pub num_queries: usize,
}

/// Complete IR evaluation result with per-query arrays aligned to input query order.
#[derive(Debug, Clone)]
pub struct IrEvalResult {
    pub macro_avg: IrMetrics,
    pub per_query_ndcg10: Vec<f64>,
    pub per_query_recall10: Vec<f64>,
    pub per_query_recall100: Vec<f64>,
    pub per_query_mrr10: Vec<f64>,
    pub per_query_map100: Vec<f64>,
}

/// Compute exact IR metrics for a single query ranking (`doc_ids` sorted descending by score).
pub fn evaluate_single_query(
    ranked_doc_ids: &[String],
    qrel: &BTreeMap<String, i32>,
) -> (f64, f64, f64, f64, f64) {
    let total_rel = qrel.values().filter(|&&r| r > 0).count();
    if total_rel == 0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }

    // Ideal DCG@10: exponential gain `(2^rel - 1) / log2(rank + 1)`
    let mut rel_grades: Vec<i32> = qrel.values().copied().filter(|&r| r > 0).collect();
    rel_grades.sort_by(|a, b| b.cmp(a));
    let idcg10: f64 = rel_grades
        .iter()
        .take(10)
        .enumerate()
        .map(|(i, &rel)| {
            let gain = (2.0_f64.powi(rel)) - 1.0;
            gain / ((i + 2) as f64).log2()
        })
        .sum();

    let mut dcg10 = 0.0_f64;
    let mut hits10 = 0usize;
    let mut hits100 = 0usize;
    let mut mrr10 = 0.0_f64;
    let mut ap_sum = 0.0_f64;
    let mut running_hits = 0usize;

    for (rank0, doc_id) in ranked_doc_ids.iter().take(100).enumerate() {
        let rel = qrel.get(doc_id).copied().unwrap_or(0);
        if rel > 0 {
            running_hits += 1;
            hits100 += 1;
            ap_sum += (running_hits as f64) / ((rank0 + 1) as f64);
            if rank0 < 10 {
                hits10 += 1;
                let gain = (2.0_f64.powi(rel)) - 1.0;
                dcg10 += gain / ((rank0 + 2) as f64).log2();
                if mrr10 == 0.0 {
                    mrr10 = 1.0 / ((rank0 + 1) as f64);
                }
            }
        }
    }

    let ndcg10 = if idcg10 > 0.0 { dcg10 / idcg10 } else { 0.0 };
    let recall10 = (hits10 as f64) / (total_rel as f64);
    let recall100 = (hits100 as f64) / (total_rel as f64);
    let map100 = ap_sum / (total_rel as f64);

    (ndcg10, recall10, recall100, mrr10, map100)
}

/// Evaluate a full batch of query rankings against `qrels` in canonical query order.
pub fn evaluate_rankings(
    query_ids: &[String],
    rankings: &[Vec<String>],
    qrels: &BTreeMap<String, BTreeMap<String, i32>>,
) -> IrEvalResult {
    assert_eq!(query_ids.len(), rankings.len());
    let n = query_ids.len();
    let mut per_query_ndcg10 = Vec::with_capacity(n);
    let mut per_query_recall10 = Vec::with_capacity(n);
    let mut per_query_recall100 = Vec::with_capacity(n);
    let mut per_query_mrr10 = Vec::with_capacity(n);
    let mut per_query_map100 = Vec::with_capacity(n);

    let empty = BTreeMap::new();
    for (qid, ranked) in query_ids.iter().zip(rankings.iter()) {
        let qrel = qrels.get(qid).unwrap_or(&empty);
        let (ndcg10, r10, r100, mrr10, map100) = evaluate_single_query(ranked, qrel);
        per_query_ndcg10.push(ndcg10);
        per_query_recall10.push(r10);
        per_query_recall100.push(r100);
        per_query_mrr10.push(mrr10);
        per_query_map100.push(map100);
    }

    let denom = n.max(1) as f64;
    let macro_avg = IrMetrics {
        ndcg_at_10: per_query_ndcg10.iter().sum::<f64>() / denom,
        recall_at_10: per_query_recall10.iter().sum::<f64>() / denom,
        recall_at_100: per_query_recall100.iter().sum::<f64>() / denom,
        mrr_at_10: per_query_mrr10.iter().sum::<f64>() / denom,
        map_at_100: per_query_map100.iter().sum::<f64>() / denom,
        num_queries: n,
    };

    IrEvalResult {
        macro_avg,
        per_query_ndcg10,
        per_query_recall10,
        per_query_recall100,
        per_query_mrr10,
        per_query_map100,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_ranking_yields_ones() {
        let mut qrel = BTreeMap::new();
        qrel.insert("d1".to_string(), 2);
        qrel.insert("d2".to_string(), 1);
        let ranked = vec!["d1".to_string(), "d2".to_string(), "d3".to_string()];
        let (ndcg, r10, r100, mrr, map) = evaluate_single_query(&ranked, &qrel);
        assert!((ndcg - 1.0).abs() < 1e-12);
        assert!((r10 - 1.0).abs() < 1e-12);
        assert!((r100 - 1.0).abs() < 1e-12);
        assert!((mrr - 1.0).abs() < 1e-12);
        assert!((map - 1.0).abs() < 1e-12);
    }
}
