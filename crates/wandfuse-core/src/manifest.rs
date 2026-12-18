//! Canonical deterministic serialization and dual-build SHA-256 `logical_hash` receipts.
//!
//! Guarantees that two clean index builds in completely independent temp directories produce
//! bit-for-bit identical `logical_hash` values (zero timestamps, paths, or HashMap order leaks).

use crate::bm25_wand::InvertedIndex;
use crate::vector_hnsw::{HnswIndex, QuantizedVectorStore};
use crate::HybridIndex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use thiserror::Error;

const FORMAT_VERSION: u32 = 1;
const MAGIC_HEADER: &[u8; 8] = b"WANDFUSE";

#[derive(Debug, Error)]
pub enum ManifestError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Logical hash mismatch: manifest expected {expected}, computed {actual}")]
    HashMismatch { expected: String, actual: String },
    #[error("Payload file hash mismatch: expected {expected}, actual {actual}")]
    PayloadHashMismatch { expected: String, actual: String },
}

/// Persistent canonical metadata receipt written alongside `index.json` / `index.bin`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct IndexManifest {
    pub format_version: u32,
    pub logical_hash: String,
    pub payload_sha256: String,
    pub num_docs: usize,
    pub num_terms: usize,
    pub vector_dim: usize,
    pub quant_mode: String,
    pub lexical_memory_bytes: usize,
    pub vector_nav_bytes: usize,
    pub vector_rescore_bytes: usize,
    pub hnsw_graph_bytes: usize,
}

/// Compute deterministic SHA-256 `logical_hash` directly over canonical little-endian fields
/// of a `HybridIndex` (excluding runtime hashmaps, paths, and wall-clock timestamps).
pub fn compute_logical_hash(index: &HybridIndex) -> String {
    let mut h = Sha256::new();
    h.update(MAGIC_HEADER);
    h.update(FORMAT_VERSION.to_le_bytes());

    // 1. Canonical external doc IDs (in internal doc_id 0..N order)
    h.update((index.doc_ids.len() as u64).to_le_bytes());
    for doc_id in &index.doc_ids {
        h.update((doc_id.len() as u32).to_le_bytes());
        h.update(doc_id.as_bytes());
    }

    // 2. Inverted index canonical stream
    hash_inverted_index(&index.lexical, &mut h);

    // 3. HNSW & quantized vectors canonical stream
    hash_hnsw_index(&index.dense, &mut h);

    hex_encode(&h.finalize())
}

fn hash_inverted_index(inv: &InvertedIndex, h: &mut Sha256) {
    // Analyzer & BM25+ config
    h.update([
        u8::from(inv.analyzer.config().remove_stopwords),
        u8::from(inv.analyzer.config().stem),
    ]);
    h.update((inv.analyzer.config().min_token_len as u32).to_le_bytes());
    h.update(inv.scorer.params.k1.to_bits().to_le_bytes());
    h.update(inv.scorer.params.b.to_bits().to_le_bytes());
    h.update(inv.scorer.params.delta.to_bits().to_le_bytes());
    h.update(inv.scorer.num_docs.to_le_bytes());
    h.update(inv.scorer.avgdl.to_bits().to_le_bytes());

    // Doc lengths
    h.update((inv.doc_lens.len() as u64).to_le_bytes());
    for &dl in &inv.doc_lens {
        h.update(dl.to_le_bytes());
    }

    // Optional BP docID reordering permutation map
    match &inv.internal_to_external {
        Some(map) => {
            h.update([1u8]);
            h.update((map.len() as u64).to_le_bytes());
            for &ext_id in map {
                h.update(ext_id.to_le_bytes());
            }
        }
        None => h.update([0u8]),
    }

    // Sorted vocabulary & compressed block postings
    h.update((inv.vocab.len() as u64).to_le_bytes());
    for (term, pl) in inv.vocab.iter().zip(inv.postings.iter()) {
        h.update((term.len() as u32).to_le_bytes());
        h.update(term.as_bytes());
        h.update(pl.idf.to_bits().to_le_bytes());
        h.update(pl.df.to_le_bytes());
        h.update(pl.list_max_score.to_bits().to_le_bytes());
        h.update((pl.blocks.len() as u32).to_le_bytes());
        for b in &pl.blocks {
            h.update(b.first_doc_id.to_le_bytes());
            h.update(b.last_doc_id.to_le_bytes());
            h.update(b.block_max_score.to_bits().to_le_bytes());
            h.update(b.data_offset.to_le_bytes());
            h.update(b.data_len.to_le_bytes());
            h.update(b.count.to_le_bytes());
        }
        h.update((pl.payload.len() as u64).to_le_bytes());
        h.update(&pl.payload);
    }
}

fn hash_hnsw_index(hnsw: &HnswIndex, h: &mut Sha256) {
    h.update((hnsw.config.m as u32).to_le_bytes());
    h.update((hnsw.config.ef_construction as u32).to_le_bytes());
    h.update((hnsw.config.ef_search as u32).to_le_bytes());
    h.update(hnsw.config.seed.to_le_bytes());
    h.update(hnsw.entry_point.unwrap_or(u32::MAX).to_le_bytes());
    h.update((hnsw.max_level as u32).to_le_bytes());
    h.update((hnsw.m_max as u32).to_le_bytes());
    h.update((hnsw.m_max0 as u32).to_le_bytes());

    // Graph topology flat arenas
    h.update((hnsw.node_levels.len() as u64).to_le_bytes());
    h.update(&hnsw.node_levels);
    h.update(&hnsw.layer0_len);
    for &nb in &hnsw.layer0_neighbors {
        h.update(nb.to_le_bytes());
    }
    for &b in &hnsw.upper_node_base {
        h.update(b.to_le_bytes());
    }
    h.update(&hnsw.upper_len);
    for &nb in &hnsw.upper_neighbors {
        h.update(nb.to_le_bytes());
    }

    // Quantized vector store payload
    match &hnsw.store {
        QuantizedVectorStore::Fp32 {
            dim,
            num_vectors,
            data,
        } => {
            h.update([0u8]);
            h.update((*dim as u32).to_le_bytes());
            h.update((*num_vectors as u64).to_le_bytes());
            for &x in data {
                h.update(x.to_bits().to_le_bytes());
            }
        }
        QuantizedVectorStore::Sq8(s) => {
            h.update([1u8]);
            hash_sq8(s, h);
        }
        QuantizedVectorStore::Bq1 {
            nav,
            rescore_sq8,
            rescore_fp32,
            rescore_factor,
        } => {
            h.update([2u8]);
            h.update((*rescore_factor as u32).to_le_bytes());
            h.update((nav.dim as u32).to_le_bytes());
            h.update((nav.words_per_vec as u32).to_le_bytes());
            h.update((nav.num_vectors as u64).to_le_bytes());
            for &m in &nav.means {
                h.update(m.to_bits().to_le_bytes());
            }
            for &w in &nav.bits {
                h.update(w.to_le_bytes());
            }
            match rescore_sq8 {
                Some(sq) => {
                    h.update([1u8]);
                    hash_sq8(sq, h);
                }
                None => h.update([0u8]),
            }
            match rescore_fp32 {
                Some(fp) => {
                    h.update([1u8]);
                    h.update((fp.len() as u64).to_le_bytes());
                    for &x in fp {
                        h.update(x.to_bits().to_le_bytes());
                    }
                }
                None => h.update([0u8]),
            }
        }
    }
}

fn hash_sq8(s: &crate::vector_hnsw::quantize::Sq8Store, h: &mut Sha256) {
    h.update((s.dim as u32).to_le_bytes());
    h.update((s.num_vectors as u64).to_le_bytes());
    for &m in &s.mins {
        h.update(m.to_bits().to_le_bytes());
    }
    for &sc in &s.scales {
        h.update(sc.to_bits().to_le_bytes());
    }
    h.update(&s.codes);
}

/// Save a `HybridIndex` and its canonical `manifest.json` into `dir`.
pub fn save_index(index: &HybridIndex, dir: &Path) -> Result<IndexManifest, ManifestError> {
    fs::create_dir_all(dir)?;
    let logical_hash = compute_logical_hash(index);
    let payload_bytes = serde_json::to_vec(index)?;
    let payload_sha256 = sha256_bytes(&payload_bytes);

    let vec_stats = index.dense.vector_memory_stats();
    let manifest = IndexManifest {
        format_version: FORMAT_VERSION,
        logical_hash,
        payload_sha256,
        num_docs: index.doc_ids.len(),
        num_terms: index.lexical.num_terms(),
        vector_dim: vec_stats.dim,
        quant_mode: format!("{:?}", index.dense.store.quant_mode()),
        lexical_memory_bytes: index.lexical.memory_bytes(),
        vector_nav_bytes: vec_stats.navigation_vector_bytes,
        vector_rescore_bytes: vec_stats.rescore_vector_bytes,
        hnsw_graph_bytes: index.dense.graph_memory_bytes(),
    };

    fs::write(dir.join("index.json"), &payload_bytes)?;
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    Ok(manifest)
}

/// Load a `HybridIndex` from `dir` and strictly verify both payload SHA-256 and `logical_hash`.
pub fn load_and_verify_index(dir: &Path) -> Result<(HybridIndex, IndexManifest), ManifestError> {
    let manifest_text = fs::read_to_string(dir.join("manifest.json"))?;
    let manifest: IndexManifest = serde_json::from_str(&manifest_text)?;

    let payload_bytes = fs::read(dir.join("index.json"))?;
    let actual_payload_sha = sha256_bytes(&payload_bytes);
    if actual_payload_sha != manifest.payload_sha256 {
        return Err(ManifestError::PayloadHashMismatch {
            expected: manifest.payload_sha256,
            actual: actual_payload_sha,
        });
    }

    let mut index: HybridIndex = serde_json::from_slice(&payload_bytes)?;
    index.lexical.rebuild_lookup();

    let actual_logical_hash = compute_logical_hash(&index);
    if actual_logical_hash != manifest.logical_hash {
        return Err(ManifestError::HashMismatch {
            expected: manifest.logical_hash,
            actual: actual_logical_hash,
        });
    }

    Ok((index, manifest))
}

/// Compute lowercase hex SHA-256 of arbitrary bytes.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex_encode(&h.finalize())
}

/// Lowercase hex encoding without extra crate dependencies.
pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}
