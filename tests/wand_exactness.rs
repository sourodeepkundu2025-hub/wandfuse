//! Property test: Block-Max WAND (`B = 128`) top-10 matches brute-force BM25+ oracle
//! to `1e-6` across 500 random multi-term queries on a multi-block Zipfian corpus.

use wandfuse_core::anytime::{AnytimeConfig, AnytimeController};
use wandfuse_core::bm25_wand::{Bm25Params, InvertedIndex, LexicalScratch, LexicalSearchMode};
use wandfuse_core::tokenizer::Analyzer;
use wandfuse_core::SplitMix64;

#[test]
fn bmw_exact_top10_matches_exhaustive_across_500_random_queries() {
    let mut rng = SplitMix64::new(0xBEEF_CAFE_0500);
    let num_docs = 2_400usize; // Guarantees 10-18 blocks of B=128 per frequent term
    let vocab_size = 180usize;

    // Zipfian cumulative weights
    let mut cdf = Vec::with_capacity(vocab_size);
    let mut total = 0.0_f64;
    for r in 1..=vocab_size {
        total += 1.0 / ((r as f64) + 1.5).powf(1.0);
        cdf.push(total);
    }
    for v in &mut cdf {
        *v /= total;
    }

    let mut docs = Vec::with_capacity(num_docs);
    for d in 0..num_docs {
        let len = 12 + rng.next_usize(45);
        let mut words = Vec::with_capacity(len);
        for _ in 0..len {
            let u = rng.next_f64_open01();
            let rank = cdf.partition_point(|&c| c < u).min(vocab_size - 1);
            words.push(format!("term{rank:03}"));
        }
        // Inject occasional rare entities to test mixed rare + common WAND pivots
        if d % 40 == 0 {
            words.push(format!("rareent{:03}", d / 40));
        }
        docs.push(words.join(" "));
    }

    let index = InvertedIndex::build(&docs, Analyzer::default(), Bm25Params::default());
    let mut scratch = LexicalScratch::new(index.num_docs());
    let mut total_blocks_skipped = 0u64;

    for q_idx in 0..500usize {
        let n_terms = 2 + rng.next_usize(6); // 2..=7 terms (including repeated and rare)
        let mut q_words = Vec::with_capacity(n_terms);
        for t in 0..n_terms {
            if t == 0 && q_idx % 5 == 0 {
                q_words.push(format!("rareent{:03}", rng.next_usize(num_docs / 40)));
            } else {
                let rank = rng.next_usize(vocab_size);
                q_words.push(format!("term{rank:03}"));
            }
        }
        // Occasionally inject an OOV term and a duplicate query term
        if q_idx % 11 == 0 {
            q_words.push("oovmissingtoken".to_string());
        }
        if q_idx % 7 == 0 {
            let dup = q_words[0].clone();
            q_words.push(dup);
        }
        let query = q_words.join(" ");

        let mut c_exh = AnytimeController::new(AnytimeConfig::unconstrained());
        let (exh, _) = index.search(
            &query,
            10,
            LexicalSearchMode::ExhaustiveBm25Plus,
            &mut c_exh,
            &mut scratch,
        );

        let mut c_bmw = AnytimeController::new(AnytimeConfig::unconstrained());
        let (bmw, bmw_stats) = index.search(
            &query,
            10,
            LexicalSearchMode::BlockMaxWand,
            &mut c_bmw,
            &mut scratch,
        );
        total_blocks_skipped += bmw_stats.blocks_skipped;

        assert_eq!(
            exh.len(),
            bmw.len(),
            "query {q_idx} (`{query}`): len mismatch exh={} bmw={}",
            exh.len(),
            bmw.len()
        );
        for (rank, (&(d_e, s_e), &(d_b, s_b))) in exh.iter().zip(bmw.iter()).enumerate() {
            let diff = (s_e - s_b).abs();
            assert!(
                diff <= 1e-6,
                "query {q_idx} (`{query}`) rank {rank}: score diff {diff} > 1e-6 (exh=({d_e},{s_e}), bmw=({d_b},{s_b}))"
            );
            assert_eq!(
                d_e, d_b,
                "query {q_idx} (`{query}`) rank {rank}: doc_id mismatch exh={d_e} ({s_e}) vs bmw={d_b} ({s_b})"
            );
        }
    }

    assert!(
        total_blocks_skipped > 0,
        "expected Block-Max WAND to skip blocks across 500 queries"
    );
}
