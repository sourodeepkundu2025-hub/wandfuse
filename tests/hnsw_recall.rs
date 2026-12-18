//! Integration test: FP32, SQ8, and BQ1+4K SQ8/FP32 rescore HNSW recall parity
//! against exact linear scan and compression ratio verification.

use std::collections::HashSet;
use wandfuse_core::anytime::{AnytimeConfig, AnytimeController};
use wandfuse_core::vector_hnsw::distance::l2_normalize_in_place;
use wandfuse_core::vector_hnsw::{
    Bq1RescoreTier, HnswConfig, HnswIndex, HnswSearchScratch, QuantMode,
};
use wandfuse_core::SplitMix64;

fn recall_at_k(oracle: &[(u32, f32)], approx: &[(u32, f32)], k: usize) -> f64 {
    let truth: HashSet<u32> = oracle.iter().take(k).map(|&(id, _)| id).collect();
    if truth.is_empty() {
        return 1.0;
    }
    let hits = approx
        .iter()
        .take(k)
        .filter(|&&(id, _)| truth.contains(&id))
        .count();
    (hits as f64) / (truth.len() as f64)
}

#[test]
fn hnsw_fp32_sq8_bq1_rescore_recall_and_memory_parity() {
    let dim = 128usize;
    let num_clusters = 24usize;
    let num_docs = 800usize;
    let num_queries = 40usize;
    let mut rng = SplitMix64::new(42);

    // Clustered Gaussian-like semantic manifold (realistic retrieval geometry)
    let mut centers = vec![0.0_f32; num_clusters * dim];
    for c in centers.chunks_exact_mut(dim) {
        for x in c.iter_mut() {
            *x = (rng.next_f64_open01() as f32) * 2.0 - 1.0;
        }
        l2_normalize_in_place(c);
    }

    let mut vectors = vec![0.0_f32; num_docs * dim];
    for i in 0..num_docs {
        let cid = i % num_clusters;
        let center = &centers[cid * dim..(cid + 1) * dim];
        let row = &mut vectors[i * dim..(i + 1) * dim];
        for j in 0..dim {
            let noise = ((rng.next_f64_open01() as f32) * 2.0 - 1.0) * 0.22;
            row[j] = center[j] + noise;
        }
        l2_normalize_in_place(row);
    }

    let mut queries = Vec::with_capacity(num_queries);
    for q in 0..num_queries {
        let cid = q % num_clusters;
        let center = &centers[cid * dim..(cid + 1) * dim];
        let mut qv = vec![0.0_f32; dim];
        for j in 0..dim {
            let noise = ((rng.next_f64_open01() as f32) * 2.0 - 1.0) * 0.18;
            qv[j] = center[j] + noise;
        }
        l2_normalize_in_place(&mut qv);
        queries.push(qv);
    }

    let hnsw_cfg = HnswConfig {
        m: 16,
        ef_construction: 64,
        ef_search: 64,
        seed: 42,
    };

    let idx_fp32 = HnswIndex::build(&vectors, dim, QuantMode::Fp32, hnsw_cfg);
    let idx_sq8 = HnswIndex::build(&vectors, dim, QuantMode::Sq8, hnsw_cfg);
    let idx_bq1_raw = HnswIndex::build(
        &vectors,
        dim,
        QuantMode::Bq1 {
            rescore_tier: Bq1RescoreTier::None,
            rescore_factor: 1,
        },
        hnsw_cfg,
    );
    let idx_bq1_sq8 = HnswIndex::build(
        &vectors,
        dim,
        QuantMode::Bq1 {
            rescore_tier: Bq1RescoreTier::Sq8,
            rescore_factor: 4,
        },
        hnsw_cfg,
    );

    // Check compression targets
    assert!(idx_sq8.vector_memory_stats().total_compression_ratio >= 3.5);
    assert!(idx_bq1_sq8.vector_memory_stats().nav_compression_ratio >= 10.0);

    let mut scratch = HnswSearchScratch::new(num_docs);
    let mut sum_fp32 = 0.0;
    let mut sum_sq8 = 0.0;
    let mut sum_bq1_raw = 0.0;
    let mut sum_bq1_sq8 = 0.0;

    for qv in &queries {
        let oracle = idx_fp32.exact_scan(qv, 10);

        let mut c1 = AnytimeController::new(AnytimeConfig::unconstrained());
        let (r_fp32, _) = idx_fp32.search(qv, 10, Some(64), &mut c1, &mut scratch);

        let mut c2 = AnytimeController::new(AnytimeConfig::unconstrained());
        let (r_sq8, _) = idx_sq8.search(qv, 10, Some(64), &mut c2, &mut scratch);

        let mut c3 = AnytimeController::new(AnytimeConfig::unconstrained());
        let (r_bq1_raw, _) = idx_bq1_raw.search(qv, 10, Some(64), &mut c3, &mut scratch);

        let mut c4 = AnytimeController::new(AnytimeConfig::unconstrained());
        let (r_bq1_sq8, _) = idx_bq1_sq8.search(qv, 10, Some(64), &mut c4, &mut scratch);

        sum_fp32 += recall_at_k(&oracle, &r_fp32, 10);
        sum_sq8 += recall_at_k(&oracle, &r_sq8, 10);
        sum_bq1_raw += recall_at_k(&oracle, &r_bq1_raw, 10);
        sum_bq1_sq8 += recall_at_k(&oracle, &r_bq1_sq8, 10);
    }

    let n = queries.len() as f64;
    let rec_fp32 = sum_fp32 / n;
    let rec_sq8 = sum_sq8 / n;
    let rec_bq1_raw = sum_bq1_raw / n;
    let rec_bq1_sq8 = sum_bq1_sq8 / n;

    assert!(rec_fp32 >= 0.90, "FP32 HNSW Recall@10 too low: {rec_fp32}");
    assert!(rec_sq8 >= 0.88, "SQ8 HNSW Recall@10 too low: {rec_sq8}");
    assert!(
        rec_bq1_sq8 >= rec_bq1_raw,
        "BQ1 + 4K SQ8 rescore ({rec_bq1_sq8}) should meet or beat raw BQ1 ({rec_bq1_raw})"
    );
    assert!(
        rec_bq1_sq8 >= 0.75,
        "BQ1 + 4K SQ8 rescore Recall@10 too low: {rec_bq1_sq8}"
    );
}

#[test]
fn bq1_4k_rescore_is_unclamped_and_anytime_ef_contracts_at_k100() {
    // Gate 6 P0-4 & P0-1 regression:
    // 1) BQ1 + 4K at K=100 must execute true unclamped 400-candidate rescore (never clamped to 160).
    // 2) BQ1 + 2K at K=100 with ef_search=200 runs at matched ef_base=200 with 200 rescore evals.
    // 3) Anytime SLA with ef_search=200, K=100, hnsw_ef_floor=Some(10) genuinely contracts ef_eff < ef_base.
    let dim = 64usize;
    let num_docs = 600usize;
    let mut rng = SplitMix64::new(999);
    let mut vectors = vec![0.0_f32; num_docs * dim];
    for row in vectors.chunks_exact_mut(dim) {
        for x in row.iter_mut() {
            *x = (rng.next_f64_open01() as f32) * 2.0 - 1.0;
        }
        l2_normalize_in_place(row);
    }
    let cfg = HnswConfig::default(); // ef_construction=64, ef_search=200

    let idx_2k = HnswIndex::build(
        &vectors,
        dim,
        QuantMode::Bq1 {
            rescore_tier: Bq1RescoreTier::Sq8,
            rescore_factor: 2,
        },
        cfg,
    );
    let idx_4k = HnswIndex::build(
        &vectors,
        dim,
        QuantMode::Bq1 {
            rescore_tier: Bq1RescoreTier::Sq8,
            rescore_factor: 4,
        },
        cfg,
    );
    let idx_sq8 = HnswIndex::build(&vectors, dim, QuantMode::Sq8, cfg);

    let q = &vectors[0..dim];
    let mut scratch = HnswSearchScratch::new(num_docs);

    let mut c2 = AnytimeController::new(AnytimeConfig::unconstrained());
    let (hits_2k, st_2k) = idx_2k.search(q, 100, None, &mut c2, &mut scratch);
    assert_eq!(hits_2k.len(), 100);
    assert_eq!(st_2k.ef_base, 200);
    assert_eq!(st_2k.rescore_evals, 200);

    let mut c4 = AnytimeController::new(AnytimeConfig::unconstrained());
    let (hits_4k, st_4k) = idx_4k.search(q, 100, None, &mut c4, &mut scratch);
    assert_eq!(hits_4k.len(), 100);
    assert_eq!(st_4k.ef_base, 400);
    assert_eq!(st_4k.rescore_evals, 400);

    // Active beam contraction under work budget
    let mut c_any = AnytimeController::new(AnytimeConfig {
        mode: wandfuse_core::anytime::BudgetMode::WorkUnits {
            lex_budget: 200,
            vec_budget: 64,
        },
        check_interval: 8,
        hnsw_ef_floor: Some(10),
        hard_cutoff_only: false,
        ..AnytimeConfig::default()
    });
    let (hits_any, st_any) = idx_sq8.search(q, 100, None, &mut c_any, &mut scratch);
    let tel = c_any.finish();
    assert!(!hits_any.is_empty());
    assert_eq!(st_any.ef_base, 200);
    assert!(
        st_any.ef_eff_final < st_any.ef_base,
        "expected ef_eff_final ({}) < ef_base ({})",
        st_any.ef_eff_final,
        st_any.ef_base
    );
    assert!(tel.ef_contracted);
}
