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
