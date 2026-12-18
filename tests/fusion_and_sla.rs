//! Integration tests for RRF, Convex Combination (MinMax/TMM), DBSF, EDAF adaptive fusion,
//! and Anytime SLA Controller invariants (zero panics / zero empty results at tightest budgets).

use std::time::Duration;
use wandfuse_core::anytime::AnytimeConfig;
use wandfuse_core::bm25_wand::{Bm25Params, LexicalSearchMode};
use wandfuse_core::fusion::{
    fuse_rankings, ConvexConfig, ConvexNorm, DbsfConfig, EdafConfig, FusionContext, FusionStrategy,
    RrfConfig,
};
use wandfuse_core::tokenizer::Analyzer;
use wandfuse_core::vector_hnsw::{HnswConfig, QuantMode};
use wandfuse_core::{HybridIndex, HybridScratch, HybridSearchConfig};
use wandfuse_eval::embedder::{DeterministicLocalEmbedder, EmbedderConfig};
use wandfuse_eval::synth_gen::{generate_synth_dataset, SynthConfig};

#[test]
fn all_four_fusion_families_produce_valid_deterministic_rankings() {
    let lex = vec![(10, 18.0), (11, 12.0), (12, 8.0), (13, 4.0), (14, 2.0)];
    let vec = vec![(12, 0.92), (15, 0.89), (10, 0.70), (11, 0.55), (16, 0.40)];
    let ctx = FusionContext {
        query_idf_specificity: 0.72,
        theoretical_max_lex: Some(25.0),
    };

    for strat in [
        FusionStrategy::Rrf(RrfConfig { k: 10.0 }),
        FusionStrategy::Rrf(RrfConfig { k: 60.0 }),
        FusionStrategy::Convex(ConvexConfig {
            alpha: 0.5,
            norm: ConvexNorm::MinMax,
        }),
        FusionStrategy::Convex(ConvexConfig {
            alpha: 0.5,
            norm: ConvexNorm::Tmm,
        }),
        FusionStrategy::Dbsf(DbsfConfig { alpha: 0.5 }),
        FusionStrategy::Edaf(EdafConfig::default()),
    ] {
        let out = fuse_rankings(&strat, &lex, &vec, 5, ctx);
        assert_eq!(out.results.len(), 5);
        for w in out.results.windows(2) {
            assert!(w[0].1 >= w[1].1);
        }
    }
}

#[test]
fn anytime_sla_tightest_budgets_never_panic_or_return_empty() {
    let ds = generate_synth_dataset(
        "sla-test",
        SynthConfig {
            num_docs: 600,
            num_queries: 30,
            seed: 77,
        },
    );
    let doc_ids: Vec<String> = ds.docs.iter().map(|d| d.id.clone()).collect();
    let doc_texts: Vec<String> = ds.docs.iter().map(|d| d.full_text()).collect();
    let emb = DeterministicLocalEmbedder::fit(
        &doc_texts,
        Analyzer::default(),
        EmbedderConfig {
            dim: 128,
            ..EmbedderConfig::default()
        },
    );
    let vecs = emb.encode_batch(&doc_texts);
    let index = HybridIndex::build(
        &doc_ids,
        &doc_texts,
        &vecs,
        128,
        Analyzer::default(),
        Bm25Params::default(),
        QuantMode::Sq8,
        HnswConfig::default(),
    );
    let mut scratch = HybridScratch::new(index.num_docs());

    // Extreme tight work budget (1 unit each) AND extreme tight wall-clock SLA (1 microsecond)
    for anytime in [
        AnytimeConfig::work_units(1, 1),
        AnytimeConfig::work_units(16, 16),
        AnytimeConfig::wall_clock(Duration::from_micros(1), 0.5),
    ] {
        let cfg = HybridSearchConfig {
            top_k: 10,
            candidate_depth: 50,
            lexical_mode: LexicalSearchMode::BlockMaxWand,
            ef_search_override: None,
            fusion: FusionStrategy::Edaf(EdafConfig::default()),
            anytime,
        };
        for q in &ds.queries {
            let qv = emb.encode(&q.text);
            let res = index.search(&q.text, &qv, &cfg, &mut scratch);
            assert!(
                !res.hits.is_empty(),
                "tight anytime SLA returned empty result for query {}",
                q.id
            );
        }
    }

    // Gate 6 P0-1 regression: smooth anytime genuinely contracts ef_eff < ef_base at K=100, ef=200,
    // while hard_cutoff_only=true keeps ef_eff == ef_base until abrupt cutoff.
    let smooth_cfg = HybridSearchConfig {
        top_k: 100,
        candidate_depth: 100,
        lexical_mode: LexicalSearchMode::BlockMaxMaxScore,
        ef_search_override: None,
        fusion: FusionStrategy::Edaf(EdafConfig::default()),
        anytime: AnytimeConfig {
            mode: wandfuse_core::anytime::BudgetMode::WorkUnits {
                lex_budget: 100,
                vec_budget: 64,
            },
            check_interval: 8,
            hnsw_ef_floor: Some(10),
            hard_cutoff_only: false,
            ..AnytimeConfig::default()
        },
    };
    let hard_cfg = HybridSearchConfig {
        anytime: AnytimeConfig {
            hard_cutoff_only: true,
            ..smooth_cfg.anytime.clone()
        },
        ..smooth_cfg.clone()
    };
    let mut smooth_contracted = 0usize;
    let mut hard_contracted = 0usize;
    for q in &ds.queries {
        let qv = emb.encode(&q.text);
        let r_s = index.search(&q.text, &qv, &smooth_cfg, &mut scratch);
        let r_h = index.search(&q.text, &qv, &hard_cfg, &mut scratch);
        assert!(!r_s.hits.is_empty() && !r_h.hits.is_empty());
        if r_s.anytime.ef_contracted {
            smooth_contracted += 1;
        }
        if r_h.anytime.ef_contracted {
            hard_contracted += 1;
        }
    }
    assert!(
        smooth_contracted > ds.queries.len() / 2,
        "expected majority of queries to contract ef_eff, got {smooth_contracted}/{}",
        ds.queries.len()
    );
    assert_eq!(hard_contracted, 0);
}
