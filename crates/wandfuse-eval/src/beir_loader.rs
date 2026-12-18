//! Track R official BEIR dataset loader (`corpus.jsonl`, `queries.jsonl`, `qrels/*.tsv`)
//! with deterministic canonical ordering and SHA-256 integrity receipts.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;
use thiserror::Error;
use wandfuse_core::manifest::sha256_bytes;

#[derive(Debug, Error)]
pub enum BeirError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("JSON parse error in {path} line {line}: {source}")]
    Json {
        path: String,
        line: usize,
        source: serde_json::Error,
    },
    #[error("Missing required BEIR file: {0}")]
    MissingFile(String),
}

/// Strict scientific separation between real public benchmarks (Track R) and synthetic stress suites (Track S).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DatasetTrack {
    RealPublicBeir,
    SyntheticStress,
}

impl DatasetTrack {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RealPublicBeir => "real_public_beir",
            Self::SyntheticStress => "synthetic_stress",
        }
    }
}

/// Canonical document entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusDoc {
    pub id: String,
    pub title: String,
    pub text: String,
}

impl CorpusDoc {
    pub fn full_text(&self) -> String {
        if self.title.is_empty() {
            self.text.clone()
        } else if self.text.is_empty() {
            self.title.clone()
        } else {
            format!("{} {}", self.title, self.text)
        }
    }
}

/// Canonical query entry with optional intent label (used on Track S slices).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalQuery {
    pub id: String,
    pub text: String,
    pub intent: String,
}

/// Complete loaded evaluation dataset with canonical sorted ordering and SHA-256 receipts.
#[derive(Debug, Clone)]
pub struct EvalDataset {
    pub name: String,
    pub track: DatasetTrack,
    pub docs: Vec<CorpusDoc>,
    pub queries: Vec<EvalQuery>,
    /// `qrels[query_id][doc_id] = relevance_grade (> 0)`.
    pub qrels: BTreeMap<String, BTreeMap<String, i32>>,
    /// Relative filename -> lowercase SHA-256 hex digest.
    pub file_sha256s: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct RawBeirDoc {
    #[serde(rename = "_id")]
    id: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    text: String,
}

#[derive(Deserialize)]
struct RawBeirQuery {
    #[serde(rename = "_id")]
    id: String,
    text: String,
}

/// Load a standard BEIR dataset directory containing `corpus.jsonl`, `queries.jsonl`,
/// and `qrels/test.tsv` (falling back to `qrels/dev.tsv` if `test.tsv` is absent).
pub fn load_beir_dataset(dir: &Path, dataset_name: &str) -> Result<EvalDataset, BeirError> {
    let corpus_path = dir.join("corpus.jsonl");
    let queries_path = dir.join("queries.jsonl");
    let qrels_test = dir.join("qrels").join("test.tsv");
    let qrels_dev = dir.join("qrels").join("dev.tsv");
    let (qrels_path, qrels_rel_name) = if qrels_test.exists() {
        (qrels_test, "qrels/test.tsv")
    } else if qrels_dev.exists() {
        (qrels_dev, "qrels/dev.tsv")
    } else {
        return Err(BeirError::MissingFile(
            "qrels/test.tsv or qrels/dev.tsv".to_string(),
        ));
    };

    if !corpus_path.exists() {
        return Err(BeirError::MissingFile("corpus.jsonl".to_string()));
    }
    if !queries_path.exists() {
        return Err(BeirError::MissingFile("queries.jsonl".to_string()));
    }

    let mut file_sha256s = BTreeMap::new();
    for (rel, path) in [
        ("corpus.jsonl", &corpus_path),
        ("queries.jsonl", &queries_path),
        (qrels_rel_name, &qrels_path),
    ] {
        let bytes = fs::read(path).map_err(|e| BeirError::Io {
            path: rel.to_string(),
            source: e,
        })?;
        file_sha256s.insert(rel.to_string(), sha256_bytes(&bytes));
    }

    // Parse corpus.jsonl and sort canonically by doc ID
    let mut docs = Vec::new();
    {
        let f = fs::File::open(&corpus_path).map_err(|e| BeirError::Io {
            path: "corpus.jsonl".to_string(),
            source: e,
        })?;
        let reader = BufReader::new(f);
        for (idx, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|e| BeirError::Io {
                path: "corpus.jsonl".to_string(),
                source: e,
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let raw: RawBeirDoc = serde_json::from_str(trimmed).map_err(|e| BeirError::Json {
                path: "corpus.jsonl".to_string(),
                line: idx + 1,
                source: e,
            })?;
            docs.push(CorpusDoc {
                id: raw.id,
                title: raw.title,
                text: raw.text,
            });
        }
    }
    docs.sort_by(|a, b| a.id.cmp(&b.id));

    // Parse qrels TSV (skip header row if third column isn't an integer)
    let mut qrels: BTreeMap<String, BTreeMap<String, i32>> = BTreeMap::new();
    {
        let f = fs::File::open(&qrels_path).map_err(|e| BeirError::Io {
            path: qrels_rel_name.to_string(),
            source: e,
        })?;
        let reader = BufReader::new(f);
        for line_res in reader.lines() {
            let line = line_res.map_err(|e| BeirError::Io {
                path: qrels_rel_name.to_string(),
                source: e,
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let parts: Vec<&str> = trimmed.split('\t').collect();
            if parts.len() < 3 {
                continue;
            }
            let Ok(score) = parts[2].trim().parse::<i32>() else {
                // Header row (`query-id\tcorpus-id\tscore`)
                continue;
            };
            if score > 0 {
                qrels
                    .entry(parts[0].trim().to_string())
                    .or_default()
                    .insert(parts[1].trim().to_string(), score);
            }
        }
    }

    // Parse queries.jsonl and keep only queries judged in `qrels` (official BEIR split)
    let mut query_map: HashMap<String, String> = HashMap::new();
    {
        let f = fs::File::open(&queries_path).map_err(|e| BeirError::Io {
            path: "queries.jsonl".to_string(),
            source: e,
        })?;
        let reader = BufReader::new(f);
        for (idx, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|e| BeirError::Io {
                path: "queries.jsonl".to_string(),
                source: e,
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let raw: RawBeirQuery = serde_json::from_str(trimmed).map_err(|e| BeirError::Json {
                path: "queries.jsonl".to_string(),
                line: idx + 1,
                source: e,
            })?;
            if qrels.contains_key(&raw.id) {
                query_map.insert(raw.id, raw.text);
            }
        }
    }

    let mut queries: Vec<EvalQuery> = query_map
        .into_iter()
        .map(|(id, text)| EvalQuery {
            id,
            text,
            intent: "beir_real".to_string(),
        })
        .collect();
    queries.sort_by(|a, b| a.id.cmp(&b.id));

    Ok(EvalDataset {
        name: dataset_name.to_string(),
        track: DatasetTrack::RealPublicBeir,
        docs,
        queries,
        qrels,
        file_sha256s,
    })
}
