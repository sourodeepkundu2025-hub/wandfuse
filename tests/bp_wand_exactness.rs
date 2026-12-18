//! Exactness & compression regression test for Recursive Graph Bisection (BP) docID reordering:
//! Verifies that BP-reordered Block-Max WAND AND Block-Max MaxScore match unsorted exhaustive
//! BM25+ top-10 to `1e-6` across 500 random multi-term queries, strictly reduce posting bytes,
//! and remain bit-for-bit deterministic across independent clean builds.

use wandfuse_core::anytime::{AnytimeConfig, AnytimeController};
use wandfuse_core::bm25_wand::{
    Bm25Params, BpConfig, InvertedIndex, LexicalScratch, LexicalSearchMode,
};
use wandfuse_core::tokenizer::Analyzer;
use wandfuse_core::SplitMix64;

#[test]
fn bp_reordered_bmw_and_bmm_match_unsorted_exhaustive_to_1e6_across_500_queries() {
    let mut rng = SplitMix64::new(0xB9_2026_0500);
    let num_docs = 3_600usize;
    let num_clusters = 60usize;
    let vocab_size = 240usize;

    // Interleaved multi-topic corpus (`stride = 60`, avg per-term gap ~180 > 128 LEB128 1-byte threshold)
    // so BP reordering clusters topics contiguously and shrinks BOTH log-gap bits and varint payload bytes.
    let mut docs = Vec::with_capacity(num_docs);
    for d in 0..num_docs {
        let topic = d % num_clusters;
        let len = 14 + rng.next_usize(18);
        let mut words = Vec::with_capacity(len);
        // Topic-specific terms (each appears in ~20 docs of its topic -> unsorted gap ~180 = 2B varint, BP gap ~3 = 1B!)
        for _ in 0..8 {
            let sub = rng.next_usize(16);
            words.push(format!("top{topic:02}w{sub:02}"));
        }
        // Background shared terms
        for _ in 0..(len - 8) {
            let rank = rng.next_usize(vocab_size);
            words.push(format!("bg{rank:03}"));
        }
        if d % 40 == 0 {
            words.push(format!("ent{:03}", d / 40));
        }
        docs.push(words.join(" "));
    }

    let unsorted = InvertedIndex::build(&docs, Analyzer::default(), Bm25Params::default());
    let (bp_idx_a, bp_res_a) = InvertedIndex::build_with_bp_reorder(
        &docs,
        Analyzer::default(),
        Bm25Params::default(),
        BpConfig::default(),
    );
    let (bp_idx_b, bp_res_b) = InvertedIndex::build_with_bp_reorder(
        &docs,
        Analyzer::default(),
        Bm25Params::default(),
        BpConfig::default(),
    );

    // 1. Determinism: identical permutation & posting payload across independent builds
    assert_eq!(bp_res_a.new_to_old, bp_res_b.new_to_old);
    assert_eq!(
        bp_idx_a.postings_payload_bytes(),
        bp_idx_b.postings_payload_bytes()
    );

    // 2. Compression: BP strictly shrinks log-gap bits and varint posting payload bytes
    assert!(
        bp_res_a.log_gap_reduction_pct > 5.0,
        "expected BP log-gap reduction > 5%, got {:.2}%",
        bp_res_a.log_gap_reduction_pct
    );
    assert!(
        bp_idx_a.postings_payload_bytes() < unsorted.postings_payload_bytes(),
        "expected BP payload bytes ({}) < unsorted ({})",
        bp_idx_a.postings_payload_bytes(),
        unsorted.postings_payload_bytes()
    );

    // 3. Exactness across 500 random multi-term queries (2..=9 terms)
    let mut scratch_u = LexicalScratch::new(num_docs);
    let mut scratch_bp = LexicalScratch::new(num_docs);
    for q_idx in 0..500usize {
        let n_terms = 2 + rng.next_usize(8);
        let topic = rng.next_usize(num_clusters);
        let mut q_words = Vec::with_capacity(n_terms);
        for t in 0..n_terms {
            if t == 0 && q_idx % 4 == 0 {
                q_words.push(format!("ent{:03}", rng.next_usize(num_docs / 40)));
            } else if t < 2 {
                q_words.push(format!("top{topic:02}w{:02}", rng.next_usize(16)));
            } else {
                q_words.push(format!("bg{:03}", rng.next_usize(vocab_size)));
            }
        }
        let query = q_words.join(" ");

        let mut c_exh = AnytimeController::new(AnytimeConfig::unconstrained());
        let (exh, _) = unsorted.search(
            &query,
            10,
            LexicalSearchMode::ExhaustiveBm25Plus,
            &mut c_exh,
            &mut scratch_u,
        );

        let mut c_bmw = AnytimeController::new(AnytimeConfig::unconstrained());
        let (bp_bmw, _) = bp_idx_a.search(
            &query,
            10,
            LexicalSearchMode::BlockMaxWand,
            &mut c_bmw,
            &mut scratch_bp,
        );

        let mut c_bmm = AnytimeController::new(AnytimeConfig::unconstrained());
        let (bp_bmm, _) = bp_idx_a.search(
            &query,
            10,
            LexicalSearchMode::BlockMaxMaxScore,
            &mut c_bmm,
            &mut scratch_bp,
        );

        assert_eq!(exh.len(), bp_bmw.len(), "q={q_idx} bmw len mismatch");
        assert_eq!(exh.len(), bp_bmm.len(), "q={q_idx} bmm len mismatch");
        for rank in 0..exh.len() {
            let (de, se) = exh[rank];
            let (db, sb) = bp_bmw[rank];
            let (dm, sm) = bp_bmm[rank];
            assert_eq!(de, db, "q={q_idx} rank={rank} bp_bmw doc_id mismatch");
            assert_eq!(de, dm, "q={q_idx} rank={rank} bp_bmm doc_id mismatch");
            assert!(
                (se - sb).abs() <= 1e-6,
                "q={q_idx} rank={rank} bp_bmw score diff {}",
                (se - sb).abs()
            );
            assert!(
                (se - sm).abs() <= 1e-6,
                "q={q_idx} rank={rank} bp_bmm score diff {}",
                (se - sm).abs()
            );
        }
    }
}

#[test]
fn bmm_exact_when_first_essential_exceeds_64_terms() {
    // Gate 6 P0-6 regression: 75-term query where >= 65 non-essential terms have global list_max
    // strictly larger than their local shallow_block_max in later blocks (doc >= 128).
    let num_docs = 420usize;
    let mut docs = Vec::with_capacity(num_docs);

    for d in 0..num_docs {
        let mut words = Vec::new();
        if d < 12 {
            // Short docs in block 0 with high repeated tf of common terms -> inflates global list_max
            for t in 0..70 {
                if (t + d) % 4 == 0 {
                    for _ in 0..6 {
                        words.push(format!("lowterm{t:02}"));
                    }
                }
            }
            // High-IDF rare anchor terms to populate top-10 heap with strong threshold
            for r in 0..5 {
                words.push(format!("rareanchor{r:02}"));
            }
        } else if d == 300 || d == 305 || d == 310 {
            // Target documents in block 2: moderate tf=1 across ALL 70 non-essential terms + 3 anchors
            // True total score exceeds top-10 threshold, even though local block_max < global list_max!
            for t in 0..70 {
                words.push(format!("lowterm{t:02}"));
            }
            for r in 0..3 {
                words.push(format!("rareanchor{r:02}"));
            }
            for pad in 0..20 {
                words.push(format!("filler{pad:02}"));
            }
        } else {
            // Background documents across blocks 0..3
            for t in 0..70 {
                if (d + t) % 5 == 0 {
                    words.push(format!("lowterm{t:02}"));
                }
            }
            for pad in 0..25 {
                words.push(format!("bgpad{:02}", (d + pad) % 30));
            }
        }
        docs.push(words.join(" "));
    }

    let unsorted = InvertedIndex::build(&docs, Analyzer::default(), Bm25Params::default());
    let (bp_idx, _) = InvertedIndex::build_with_bp_reorder(
        &docs,
        Analyzer::default(),
        Bm25Params::default(),
        BpConfig::default(),
    );

    let mut q_words = Vec::with_capacity(75);
    for t in 0..70 {
        q_words.push(format!("lowterm{t:02}"));
    }
    for r in 0..5 {
        q_words.push(format!("rareanchor{r:02}"));
    }
    let query = q_words.join(" ");

    let mut scratch = LexicalScratch::new(num_docs);
    let mut c_exh = AnytimeController::new(AnytimeConfig::unconstrained());
    let (exh, _) = unsorted.search(
        &query,
        10,
        LexicalSearchMode::ExhaustiveBm25Plus,
        &mut c_exh,
        &mut scratch,
    );

    let mut c_ubmm = AnytimeController::new(AnytimeConfig::unconstrained());
    let (u_bmm, _) = unsorted.search(
        &query,
        10,
        LexicalSearchMode::BlockMaxMaxScore,
        &mut c_ubmm,
        &mut scratch,
    );

    let mut c_bpbmm = AnytimeController::new(AnytimeConfig::unconstrained());
    let (bp_bmm, _) = bp_idx.search(
        &query,
        10,
        LexicalSearchMode::BlockMaxMaxScore,
        &mut c_bpbmm,
        &mut scratch,
    );

    assert_eq!(exh.len(), 10);
    assert_eq!(u_bmm.len(), 10);
    assert_eq!(bp_bmm.len(), 10);
    // Verify the block-2 target docs actually enter top-10 and are never falsely pruned!
    assert!(
        exh.iter()
            .any(|&(id, _)| id == 300 || id == 305 || id == 310),
        "crafted block-2 target doc should rank in top-10"
    );
    for rank in 0..10 {
        assert_eq!(
            exh[rank].0, u_bmm[rank].0,
            "unsorted_bmm rank {rank} mismatch"
        );
        assert_eq!(exh[rank].0, bp_bmm[rank].0, "bp_bmm rank {rank} mismatch");
        assert!(
            (exh[rank].1 - u_bmm[rank].1).abs() <= 1e-5,
            "unsorted_bmm rank {rank} score diff"
        );
        assert!(
            (exh[rank].1 - bp_bmm[rank].1).abs() <= 1e-5,
            "bp_bmm rank {rank} score diff"
        );
    }
}
