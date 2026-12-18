//! Precomputed binary `f32` neural embedding loader (`Track R-Neural`, e.g., ONNX `BGE-small-en-v1.5`).
//!
//! Reads raw little-endian `<f4` matrices (`corpus.f32.bin`, `queries.f32.bin`) alongside
//! `ids.json`, aligns every row strictly by external `doc_id` / `query_id` to a canonical
//! `EvalDataset`, verifies dimensions and file byte lengths, and records SHA-256 digests.

use crate::beir_loader::EvalDataset;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use thiserror::Error;
use wandfuse_core::manifest::sha256_bytes;
use wandfuse_core::vector_hnsw::distance::l2_normalize_in_place;

#[derive(Debug, Error)]
pub enum NeuralLoadError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("JSON parse error in {path}: {source}")]
    Json {
        path: String,
        source: serde_json::Error,
    },
    #[error("Binary size mismatch for {path}: expected {expected} bytes, found {actual}")]
    SizeMismatch {
        path: String,
        expected: usize,
        actual: usize,
    },
    #[error("Missing {kind} ID `{id}` in precomputed neural embedding table")]
    MissingId { kind: &'static str, id: String },
}

#[derive(Debug, Deserialize)]
struct NeuralIdsManifest {
    #[serde(default)]
    model: String,
    dim: usize,
    doc_ids: Vec<String>,
    query_ids: Vec<String>,
}

/// Verified precomputed dense neural embeddings aligned 1-to-1 with an `EvalDataset`.
#[derive(Debug, Clone)]
pub struct PrecomputedEmbeddings {
    pub model_backend: String,
    pub model_card: String,
    pub dim: usize,
    /// Flat row-major L2-normalized document embeddings aligned with `dataset.docs`.
    pub doc_vecs: Vec<f32>,
    /// Per-query L2-normalized embeddings aligned with `dataset.queries`.
    pub query_vecs: Vec<Vec<f32>>,
    /// Filenames -> SHA-256 hex digests of the loaded neural binary & ID files.
    pub file_sha256s: BTreeMap<String, String>,
}

/// Load and strictly align precomputed little-endian `f32` neural embeddings to `dataset`.
pub fn load_precomputed_embeddings(
    corpus_bin: &Path,
    queries_bin: &Path,
    ids_json: &Path,
    model_backend: &str,
    dataset: &EvalDataset,
) -> Result<PrecomputedEmbeddings, NeuralLoadError> {
    let ids_bytes = fs::read(ids_json).map_err(|e| NeuralLoadError::Io {
        path: ids_json.display().to_string(),
        source: e,
    })?;
    let meta: NeuralIdsManifest =
        serde_json::from_slice(&ids_bytes).map_err(|e| NeuralLoadError::Json {
            path: ids_json.display().to_string(),
            source: e,
        })?;

    let corpus_bytes = fs::read(corpus_bin).map_err(|e| NeuralLoadError::Io {
        path: corpus_bin.display().to_string(),
        source: e,
    })?;
    let queries_bytes = fs::read(queries_bin).map_err(|e| NeuralLoadError::Io {
        path: queries_bin.display().to_string(),
        source: e,
    })?;

    let expected_corpus_bytes = meta.doc_ids.len() * meta.dim * std::mem::size_of::<f32>();
    if corpus_bytes.len() != expected_corpus_bytes {
        return Err(NeuralLoadError::SizeMismatch {
            path: corpus_bin.display().to_string(),
            expected: expected_corpus_bytes,
            actual: corpus_bytes.len(),
        });
    }
    let expected_query_bytes = meta.query_ids.len() * meta.dim * std::mem::size_of::<f32>();
    if queries_bytes.len() != expected_query_bytes {
        return Err(NeuralLoadError::SizeMismatch {
            path: queries_bin.display().to_string(),
            expected: expected_query_bytes,
            actual: queries_bytes.len(),
        });
    }

    let raw_doc_f32 = decode_f32_le(&corpus_bytes);
    let raw_query_f32 = decode_f32_le(&queries_bytes);

    let doc_row_map: HashMap<&str, usize> = meta
        .doc_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();
    let query_row_map: HashMap<&str, usize> = meta
        .query_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();

    let dim = meta.dim;
    let mut doc_vecs = Vec::with_capacity(dataset.docs.len() * dim);
    for doc in &dataset.docs {
        let &row = doc_row_map
            .get(doc.id.as_str())
            .ok_or_else(|| NeuralLoadError::MissingId {
                kind: "doc",
                id: doc.id.clone(),
            })?;
        let start = row * dim;
        let mut v = raw_doc_f32[start..start + dim].to_vec();
        l2_normalize_in_place(&mut v);
        doc_vecs.extend_from_slice(&v);
    }

    let mut query_vecs = Vec::with_capacity(dataset.queries.len());
    for q in &dataset.queries {
        let &row = query_row_map
            .get(q.id.as_str())
            .ok_or_else(|| NeuralLoadError::MissingId {
                kind: "query",
                id: q.id.clone(),
            })?;
        let start = row * dim;
        let mut v = raw_query_f32[start..start + dim].to_vec();
        l2_normalize_in_place(&mut v);
        query_vecs.push(v);
    }

    let mut file_sha256s = BTreeMap::new();
    for (label, path, bytes) in [
        ("neural_corpus_bin", corpus_bin, &corpus_bytes),
        ("neural_queries_bin", queries_bin, &queries_bytes),
        ("neural_ids_json", ids_json, &ids_bytes),
    ] {
        let key = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(label)
            .to_string();
        file_sha256s.insert(key, sha256_bytes(bytes));
    }

    let model_card = if meta.model.is_empty() {
        model_backend.to_string()
    } else {
        meta.model
    };

    Ok(PrecomputedEmbeddings {
        model_backend: model_backend.to_string(),
        model_card,
        dim,
        doc_vecs,
        query_vecs,
        file_sha256s,
    })
}

fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::beir_loader::{CorpusDoc, DatasetTrack, EvalQuery};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn loads_and_realigns_binary_f32_embeddings() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("wandfuse_neural_loader_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        // Store docs in reverse order inside binary vs canonical sorted dataset
        let ids_meta = serde_json::json!({
            "model": "test-bge-small",
            "dim": 4,
            "doc_ids": ["d2", "d1"],
            "query_ids": ["q1"]
        });
        let ids_path = dir.join("ids.json");
        fs::write(&ids_path, serde_json::to_vec(&ids_meta).unwrap()).unwrap();

        let doc_raw: [f32; 8] = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let mut doc_bytes = Vec::new();
        for x in doc_raw {
            doc_bytes.extend_from_slice(&x.to_le_bytes());
        }
        let corpus_path = dir.join("corpus.f32.bin");
        fs::write(&corpus_path, &doc_bytes).unwrap();

        let q_raw: [f32; 4] = [0.6, 0.8, 0.0, 0.0];
        let mut q_bytes = Vec::new();
        for x in q_raw {
            q_bytes.extend_from_slice(&x.to_le_bytes());
        }
        let queries_path = dir.join("queries.f32.bin");
        fs::write(&queries_path, &q_bytes).unwrap();

        let ds = EvalDataset {
            name: "unit".to_string(),
            track: DatasetTrack::RealPublicBeir,
            docs: vec![
                CorpusDoc {
                    id: "d1".to_string(),
                    title: String::new(),
                    text: "a".to_string(),
                },
                CorpusDoc {
                    id: "d2".to_string(),
                    title: String::new(),
                    text: "b".to_string(),
                },
            ],
            queries: vec![EvalQuery {
                id: "q1".to_string(),
                text: "a".to_string(),
                intent: "test".to_string(),
            }],
            qrels: BTreeMap::new(),
            file_sha256s: BTreeMap::new(),
        };

        let loaded = load_precomputed_embeddings(
            &corpus_path,
            &queries_path,
            &ids_path,
            "onnx_bge_small_en_v1_5",
            &ds,
        )
        .unwrap();

        assert_eq!(loaded.dim, 4);
        // d1 was row 1 -> [1, 0, 0, 0]; d2 was row 0 -> [0, 1, 0, 0]
        assert!((loaded.doc_vecs[0] - 1.0).abs() < 1e-6);
        assert!((loaded.doc_vecs[5] - 1.0).abs() < 1e-6);
        assert!((loaded.query_vecs[0][0] - 0.6).abs() < 1e-6);
        assert_eq!(loaded.file_sha256s.len(), 3);

        let _ = fs::remove_dir_all(&dir);
    }
}
