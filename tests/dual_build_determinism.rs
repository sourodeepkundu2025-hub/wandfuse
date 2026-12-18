//! Clean-room dual-build determinism test:
//! Two independent index builds in distinct temp directories produce bit-for-bit identical
//! SHA-256 `logical_hash` and `payload_sha256` manifests.

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};
use wandfuse_core::bm25_wand::Bm25Params;
use wandfuse_core::manifest::{load_and_verify_index, save_index};
use wandfuse_core::tokenizer::Analyzer;
use wandfuse_core::vector_hnsw::{HnswConfig, QuantMode};
use wandfuse_core::HybridIndex;
use wandfuse_eval::embedder::{DeterministicLocalEmbedder, EmbedderConfig};
use wandfuse_eval::synth_gen::{generate_synth_dataset, SynthConfig};

#[test]
fn dual_clean_builds_produce_identical_logical_hash() {
    let ds = generate_synth_dataset(
        "determinism-test",
        SynthConfig {
            num_docs: 400,
            num_queries: 20,
            seed: 9999,
        },
    );
    let doc_ids: Vec<String> = ds.docs.iter().map(|d| d.id.clone()).collect();
    let doc_texts: Vec<String> = ds.docs.iter().map(|d| d.full_text()).collect();

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let base = std::env::temp_dir().join(format!("wandfuse_dual_build_{stamp}"));
    let dir_a = base.join("build_alpha");
    let dir_b = base.join("build_beta");

    // Independent build A
    let emb_a = DeterministicLocalEmbedder::fit(
        &doc_texts,
        Analyzer::default(),
        EmbedderConfig {
            dim: 128,
            ..EmbedderConfig::default()
        },
    );
    let vecs_a = emb_a.encode_batch(&doc_texts);
    let idx_a = HybridIndex::build(
        &doc_ids,
        &doc_texts,
        &vecs_a,
        128,
        Analyzer::default(),
        Bm25Params::default(),
        QuantMode::Sq8,
        HnswConfig::default(),
    );
    let manifest_a = save_index(&idx_a, &dir_a).expect("save build A");

    // Independent build B from scratch
    let emb_b = DeterministicLocalEmbedder::fit(
        &doc_texts,
        Analyzer::default(),
        EmbedderConfig {
            dim: 128,
            ..EmbedderConfig::default()
        },
    );
    let vecs_b = emb_b.encode_batch(&doc_texts);
    let idx_b = HybridIndex::build(
        &doc_ids,
        &doc_texts,
        &vecs_b,
        128,
        Analyzer::default(),
        Bm25Params::default(),
        QuantMode::Sq8,
        HnswConfig::default(),
    );
    let manifest_b = save_index(&idx_b, &dir_b).expect("save build B");

    // Verify load & tamper-free verification on both directories
    let (_loaded_a, verified_a) = load_and_verify_index(&dir_a).expect("verify build A");
    let (_loaded_b, verified_b) = load_and_verify_index(&dir_b).expect("verify build B");

    assert_eq!(manifest_a.logical_hash, manifest_b.logical_hash);
    assert_eq!(manifest_a.payload_sha256, manifest_b.payload_sha256);
    assert_eq!(verified_a.logical_hash, verified_b.logical_hash);
    assert_eq!(verified_a.logical_hash.len(), 64);

    // Clean up temp dirs
    let _ = fs::remove_dir_all(&base);
}
