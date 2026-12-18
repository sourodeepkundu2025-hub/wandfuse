//! Deterministic pure-Rust local dense embedder (`"model_backend": "deterministic_local"`).
//!
//! Combines three genuinely complementary, zero-network deterministic dense signals in `R^D`:
//! 1. Subword character 3/4/5-gram signed random projections (morphology & compound-term recall)
//! 2. Corpus-fitted Random Indexing distributional context vectors (window `+/- 4`, Sahlgren 2005)
//!    so synonyms / paraphrases sharing corpus contexts align in dense space without exact word match
//! 3. Word bigram signed random projections (short phrase semantics).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use wandfuse_core::tokenizer::Analyzer;
use wandfuse_core::vector_hnsw::distance::l2_normalize_in_place;
use wandfuse_core::SplitMix64;

/// Explicit backend provenance string emitted in every evaluation receipt.
pub const MODEL_BACKEND_LOCAL: &str = "deterministic_local";
pub const EMBEDDER_RECIPE: &str = "char_ngram_3_5 + random_indexing_ctx_w4 + word_bigram";

/// Configuration for the deterministic local dense embedder.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct EmbedderConfig {
    pub dim: usize,
    pub max_context_vocab: usize,
    pub window_radius: usize,
    pub sparse_nnz: usize,
    pub seed: u64,
}

impl Default for EmbedderConfig {
    fn default() -> Self {
        Self {
            dim: 256,
            max_context_vocab: 32_768,
            window_radius: 4,
            sparse_nnz: 8,
            seed: 0x5741_4E44_4655_5345, // "WANDFUSE"
        }
    }
}

/// Fitted deterministic local dense embedder.
#[derive(Debug, Clone)]
pub struct DeterministicLocalEmbedder {
    config: EmbedderConfig,
    analyzer: Analyzer,
    /// `term -> (row_idx_in_ctx_matrix, smooth_idf_weight)`.
    vocab_meta: HashMap<String, (usize, f32)>,
    /// Row-major L2-normalized Random Indexing context vectors (`num_vocab * dim`).
    ctx_matrix: Vec<f32>,
}

impl DeterministicLocalEmbedder {
    /// Fit distributional Random Indexing context vectors deterministically over corpus texts.
    pub fn fit<S: AsRef<str>>(docs: &[S], analyzer: Analyzer, config: EmbedderConfig) -> Self {
        let n_docs = docs.len().max(1);
        let dim = config.dim.max(64);

        // Pass 1: Document frequency counts in deterministic BTreeMap
        let mut df_map: BTreeMap<String, u32> = BTreeMap::new();
        let mut doc_tokens: Vec<Vec<String>> = Vec::with_capacity(docs.len());
        for doc in docs {
            let toks = analyzer.tokenize(doc.as_ref());
            let mut seen = BTreeMap::new();
            for t in &toks {
                seen.entry(t.as_str()).or_insert(());
            }
            for (term, ()) in seen {
                *df_map.entry(term.to_string()).or_insert(0) += 1;
            }
            doc_tokens.push(toks);
        }

        // Select top `max_context_vocab` terms with df >= 2 (deterministically sorted by df DESC, term ASC)
        let mut candidates: Vec<(String, u32)> =
            df_map.into_iter().filter(|&(_, df)| df >= 2).collect();
        candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        candidates.truncate(config.max_context_vocab);
        // Re-sort lexicographically so row assignments are 100% canonical
        candidates.sort_by(|a, b| a.0.cmp(&b.0));

        let num_vocab = candidates.len();
        let mut vocab_meta: HashMap<String, (usize, f32)> = HashMap::with_capacity(num_vocab);
        let mut rand_indices: Vec<Vec<(u16, f32)>> = Vec::with_capacity(num_vocab);

        for (idx, (term, df)) in candidates.into_iter().enumerate() {
            let idf = (((n_docs as f64) + 1.0) / ((df as f64) + 1.0))
                .ln()
                .max(0.1) as f32;
            let weight = idf.powf(0.6);
            rand_indices.push(sparse_random_index(
                &term,
                dim,
                config.sparse_nnz,
                config.seed,
            ));
            vocab_meta.insert(term, (idx, weight));
        }

        // Pass 2: Accumulate co-occurrence context vectors over sliding window `+/- window_radius`
        let mut ctx_matrix = vec![0.0_f32; num_vocab * dim];
        let win = config.window_radius.max(1);

        for toks in &doc_tokens {
            let ids: Vec<Option<(usize, f32)>> =
                toks.iter().map(|t| vocab_meta.get(t).copied()).collect();
            let len = ids.len();
            for i in 0..len {
                let Some((center_idx, _)) = ids[i] else {
                    continue;
                };
                let row_start = center_idx * dim;
                let lo = i.saturating_sub(win);
                let hi = (i + win + 1).min(len);
                for (j, item) in ids.iter().enumerate().take(hi).skip(lo) {
                    if j == i {
                        continue;
                    }
                    if let Some((ctx_idx, ctx_w)) = *item {
                        let dist_decay = 1.0 / ((i.abs_diff(j)) as f32);
                        let w = ctx_w * dist_decay;
                        for &(coord, sign) in &rand_indices[ctx_idx] {
                            ctx_matrix[row_start + (coord as usize)] += sign * w;
                        }
                    }
                }
            }
        }

        // L2-normalize each term's context vector
        for row in ctx_matrix.chunks_exact_mut(dim) {
            l2_normalize_in_place(row);
        }

        Self {
            config,
            analyzer,
            vocab_meta,
            ctx_matrix,
        }
    }

    pub fn dim(&self) -> usize {
        self.config.dim
    }

    /// Encode a single document or query string into a unit-normalized `f32` embedding of length `dim`.
    pub fn encode(&self, text: &str) -> Vec<f32> {
        let dim = self.config.dim;
        let tokens = self.analyzer.tokenize(text);
        if tokens.is_empty() {
            return vec![0.0; dim];
        }

        let mut char_vec = vec![0.0_f32; dim];
        let mut dist_vec = vec![0.0_f32; dim];
        let mut bigram_vec = vec![0.0_f32; dim];

        // Sublinear TF deduplication for char & distributional channels
        let mut term_tf: BTreeMap<&str, u32> = BTreeMap::new();
        for tok in &tokens {
            *term_tf.entry(tok.as_str()).or_insert(0) += 1;
        }

        for (&tok, &tf) in &term_tf {
            let tf_w = 1.0 + (tf as f32).ln();
            let (ctx_opt, idf_w) = match self.vocab_meta.get(tok) {
                Some(&(idx, w)) => (Some(idx), w),
                None => (None, 1.8), // OOV / rare token gets moderate weight on subword channel
            };

            // 1. Subword character 3-grams, 4-grams, 5-grams
            let padded = format!("<{tok}>");
            let bytes = padded.as_bytes();
            let char_weight = tf_w * idf_w.powf(0.5);
            for n in [3usize, 4usize, 5usize] {
                if bytes.len() >= n {
                    for win in bytes.windows(n) {
                        let h = fnv1a_64(win) ^ self.config.seed;
                        let coord = (h as usize) % dim;
                        let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
                        char_vec[coord] += sign * char_weight;
                    }
                }
            }

            // 2. Distributional Random-Indexing context vector (synonyms/paraphrases)
            if let Some(row_idx) = ctx_opt {
                let row = &self.ctx_matrix[row_idx * dim..(row_idx + 1) * dim];
                let w = tf_w * idf_w;
                for j in 0..dim {
                    dist_vec[j] += row[j] * w;
                }
            }
        }

        // 3. Word bigram signed random projection
        for pair in tokens.windows(2) {
            let h =
                fnv1a_64_pair(pair[0].as_bytes(), pair[1].as_bytes()) ^ (self.config.seed ^ 0xA5A5);
            let coord = (h as usize) % dim;
            let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
            bigram_vec[coord] += sign;
        }

        l2_normalize_in_place(&mut char_vec);
        l2_normalize_in_place(&mut dist_vec);
        l2_normalize_in_place(&mut bigram_vec);

        let mut out = vec![0.0_f32; dim];
        for j in 0..dim {
            out[j] = 0.45 * char_vec[j] + 0.45 * dist_vec[j] + 0.10 * bigram_vec[j];
        }
        l2_normalize_in_place(&mut out);
        out
    }

    /// Encode a corpus slice into a flat row-major `Vec<f32>` (`docs.len() * dim`).
    pub fn encode_batch<S: AsRef<str>>(&self, docs: &[S]) -> Vec<f32> {
        let mut flat = Vec::with_capacity(docs.len() * self.config.dim);
        for d in docs {
            flat.extend_from_slice(&self.encode(d.as_ref()));
        }
        flat
    }
}

fn sparse_random_index(term: &str, dim: usize, nnz: usize, seed: u64) -> Vec<(u16, f32)> {
    let mut rng = SplitMix64::new(fnv1a_64(term.as_bytes()) ^ seed);
    let mut out = Vec::with_capacity(nnz);
    for _ in 0..nnz {
        let r = rng.next_u64();
        let coord = ((r as usize) % dim) as u16;
        let sign = if (r >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
        out.push((coord, sign));
    }
    out
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn fnv1a_64_pair(a: &[u8], b: &[u8]) -> u64 {
    let mut h = fnv1a_64(a);
    h ^= 0xFF;
    h = h.wrapping_mul(0x0100_0000_01b3);
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use wandfuse_core::vector_hnsw::distance::dot_f32;

    #[test]
    fn distributional_embedder_aligns_context_synonyms() {
        let corpus = vec![
            "mortgage home financing interest rate bank approval",
            "loan home financing interest rate bank approval",
            "mortgage residential property borrowing credit score",
            "loan residential property borrowing credit score",
            "vaccine immune antibody antigen protection clinical",
            "immunization immune antibody antigen protection clinical",
        ];
        let emb = DeterministicLocalEmbedder::fit(
            &corpus,
            Analyzer::default(),
            EmbedderConfig::default(),
        );
        let v_mortgage = emb.encode("mortgage");
        let v_loan = emb.encode("loan");
        let v_vaccine = emb.encode("vaccine");
        let sim_syn = dot_f32(&v_mortgage, &v_loan);
        let sim_unrel = dot_f32(&v_mortgage, &v_vaccine);
        assert!(
            sim_syn > sim_unrel + 0.15,
            "expected synonym similarity {sim_syn} >> unrelated {sim_unrel}"
        );
    }
}
