//! Three-tier vector quantization storage:
//! - `FP32`: Uncompressed unit-normalized `f32` vectors.
//! - `SQ8`: Per-dimension affine `u8` quantization (`4x` memory reduction) with overflow-safe asymmetric `i64` dot.
//! - `BQ1`: Mean-centered `u64` bitpacked binary quantization (`~32x` navigation RAM reduction)
//!   with optional top-`R` SQ8 or FP32 asymmetric rescoring.

use crate::vector_hnsw::distance::{dot_f32, dot_sq8_i64, hamming_sim_bq1, l2_normalize_in_place};
use serde::{Deserialize, Serialize};

/// Precision tier used for HNSW graph navigation and scoring.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum QuantMode {
    Fp32,
    Sq8,
    Bq1 {
        rescore_tier: Bq1RescoreTier,
        rescore_factor: usize,
    },
}

/// Secondary rescoring precision for BQ1 top-`R` candidate refinement.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum Bq1RescoreTier {
    None,
    Sq8,
    Fp32,
}

/// Detailed memory accounting for transparent H2 reporting.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VectorMemoryStats {
    pub num_vectors: usize,
    pub dim: usize,
    pub fp32_equivalent_bytes: usize,
    pub navigation_vector_bytes: usize,
    pub rescore_vector_bytes: usize,
    pub total_vector_bytes: usize,
    #[serde(default)]
    pub navigation_vector_mib: f64,
    #[serde(default)]
    pub total_vector_mib: f64,
    pub nav_compression_ratio: f64,
    pub total_compression_ratio: f64,
}

/// Per-dimension affine SQ8 codebook (`l_j`, `s_j = (u_j - l_j) / 255`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sq8Store {
    pub dim: usize,
    pub num_vectors: usize,
    pub mins: Vec<f32>,
    pub scales: Vec<f32>,
    pub codes: Vec<u8>,
}

/// Precomputed query representation for fast asymmetric `i64` SQ8 dot product.
#[derive(Debug, Clone)]
pub struct Sq8Query {
    pub q_i16: Vec<i16>,
    pub q_scale: f32,
    pub bias: f32,
}

impl Sq8Store {
    pub fn fit_and_encode(vectors: &[f32], dim: usize) -> Self {
        let num_vectors = vectors.len().checked_div(dim).unwrap_or(0);
        if num_vectors == 0 || dim == 0 {
            return Self {
                dim,
                num_vectors: 0,
                mins: vec![0.0; dim],
                scales: vec![1.0; dim],
                codes: Vec::new(),
            };
        }

        let mut mins = vec![f32::INFINITY; dim];
        let mut maxs = vec![f32::NEG_INFINITY; dim];
        for row in vectors.chunks_exact(dim) {
            for j in 0..dim {
                let x = row[j];
                if x < mins[j] {
                    mins[j] = x;
                }
                if x > maxs[j] {
                    maxs[j] = x;
                }
            }
        }

        let mut scales = vec![0.0_f32; dim];
        let mut inv_scales = vec![0.0_f32; dim];
        for j in 0..dim {
            let span = maxs[j] - mins[j];
            if span > 1e-12 {
                scales[j] = span / 255.0;
                inv_scales[j] = 255.0 / span;
            } else {
                scales[j] = 0.0;
                inv_scales[j] = 0.0;
            }
        }

        let mut codes = Vec::with_capacity(num_vectors * dim);
        for row in vectors.chunks_exact(dim) {
            for j in 0..dim {
                let norm = ((row[j] - mins[j]) * inv_scales[j]).clamp(0.0, 255.0);
                codes.push(norm.round() as u8);
            }
        }

        Self {
            dim,
            num_vectors,
            mins,
            scales,
            codes,
        }
    }

    /// Precompute asymmetric query scaling once per query.
    pub fn prepare_query(&self, query: &[f32]) -> Sq8Query {
        let mut bias = 0.0_f32;
        let mut max_abs = 0.0_f32;
        let mut scaled = vec![0.0_f32; self.dim];
        for j in 0..self.dim {
            bias += query[j] * self.mins[j];
            let s = query[j] * self.scales[j];
            scaled[j] = s;
            let a = s.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let q_scale = if max_abs > 1e-12 {
            max_abs / 32767.0
        } else {
            1.0
        };
        let inv_q = if max_abs > 1e-12 {
            32767.0 / max_abs
        } else {
            0.0
        };
        let q_i16: Vec<i16> = scaled
            .iter()
            .map(|&s| (s * inv_q).round().clamp(-32767.0, 32767.0) as i16)
            .collect();
        Sq8Query {
            q_i16,
            q_scale,
            bias,
        }
    }

    #[inline]
    pub fn score_prepared(&self, q: &Sq8Query, doc_id: usize) -> f32 {
        let offset = doc_id * self.dim;
        let code = &self.codes[offset..offset + self.dim];
        dot_sq8_i64(&q.q_i16, code, q.q_scale, q.bias)
    }

    /// Reconstruct approximate FP32 vector for index-time node-to-node comparisons.
    pub fn decode(&self, doc_id: usize, out: &mut [f32]) {
        let offset = doc_id * self.dim;
        let code = &self.codes[offset..offset + self.dim];
        for j in 0..self.dim {
            out[j] = self.mins[j] + self.scales[j] * (code[j] as f32);
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.codes.len() + (self.mins.len() + self.scales.len()) * std::mem::size_of::<f32>()
    }
}

/// Mean-centered binary quantization (`u64` packed bits, `~32x` compression).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bq1Store {
    pub dim: usize,
    pub words_per_vec: usize,
    pub num_vectors: usize,
    pub means: Vec<f32>,
    pub bits: Vec<u64>,
}

impl Bq1Store {
    pub fn fit_and_encode(vectors: &[f32], dim: usize) -> Self {
        let num_vectors = vectors.len().checked_div(dim).unwrap_or(0);
        let words_per_vec = dim.div_ceil(64);
        if num_vectors == 0 || dim == 0 {
            return Self {
                dim,
                words_per_vec,
                num_vectors: 0,
                means: vec![0.0; dim],
                bits: Vec::new(),
            };
        }

        let mut sums = vec![0.0_f64; dim];
        for row in vectors.chunks_exact(dim) {
            for j in 0..dim {
                sums[j] += row[j] as f64;
            }
        }
        let inv_n = 1.0 / (num_vectors as f64);
        let means: Vec<f32> = sums.into_iter().map(|s| (s * inv_n) as f32).collect();

        let mut bits = vec![0u64; num_vectors * words_per_vec];
        for (i, row) in vectors.chunks_exact(dim).enumerate() {
            let base = i * words_per_vec;
            for j in 0..dim {
                if row[j] >= means[j] {
                    bits[base + (j >> 6)] |= 1u64 << (j & 63);
                }
            }
        }

        Self {
            dim,
            words_per_vec,
            num_vectors,
            means,
            bits,
        }
    }

    pub fn encode_query(&self, query: &[f32]) -> Vec<u64> {
        let mut q_bits = vec![0u64; self.words_per_vec];
        for j in 0..self.dim {
            if query[j] >= self.means[j] {
                q_bits[j >> 6] |= 1u64 << (j & 63);
            }
        }
        q_bits
    }

    #[inline]
    pub fn score_query_bits(&self, q_bits: &[u64], doc_id: usize) -> f32 {
        let off = doc_id * self.words_per_vec;
        hamming_sim_bq1(q_bits, &self.bits[off..off + self.words_per_vec], self.dim)
    }

    #[inline]
    pub fn score_pair(&self, a: usize, b: usize) -> f32 {
        let off_a = a * self.words_per_vec;
        let off_b = b * self.words_per_vec;
        hamming_sim_bq1(
            &self.bits[off_a..off_a + self.words_per_vec],
            &self.bits[off_b..off_b + self.words_per_vec],
            self.dim,
        )
    }

    pub fn memory_bytes(&self) -> usize {
        self.bits.len() * std::mem::size_of::<u64>() + self.means.len() * std::mem::size_of::<f32>()
    }
}

/// Active quantized vector store powering HNSW graph navigation & optional rescoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum QuantizedVectorStore {
    Fp32 {
        dim: usize,
        num_vectors: usize,
        data: Vec<f32>,
    },
    Sq8(Sq8Store),
    Bq1 {
        nav: Bq1Store,
        rescore_sq8: Option<Sq8Store>,
        rescore_fp32: Option<Vec<f32>>,
        rescore_factor: usize,
    },
}

/// Precomputed query payload matching the active quantization tier.
#[derive(Debug, Clone)]
pub enum PreparedQuery {
    Fp32(Vec<f32>),
    Sq8(Sq8Query),
    Bq1 {
        bits: Vec<u64>,
        rescore_sq8: Option<Sq8Query>,
        rescore_fp32: Option<Vec<f32>>,
    },
}

impl QuantizedVectorStore {
    /// Construct quantized store from flat row-major vectors (automatically L2-normalized).
    pub fn from_raw_vectors(raw_vectors: &[f32], dim: usize, mode: QuantMode) -> Self {
        let num_vectors = raw_vectors.len().checked_div(dim).unwrap_or(0);
        let mut normalized = raw_vectors[..num_vectors * dim].to_vec();
        for row in normalized.chunks_exact_mut(dim.max(1)) {
            l2_normalize_in_place(row);
        }

        match mode {
            QuantMode::Fp32 => Self::Fp32 {
                dim,
                num_vectors,
                data: normalized,
            },
            QuantMode::Sq8 => Self::Sq8(Sq8Store::fit_and_encode(&normalized, dim)),
            QuantMode::Bq1 {
                rescore_tier,
                rescore_factor,
            } => {
                let nav = Bq1Store::fit_and_encode(&normalized, dim);
                let (rescore_sq8, rescore_fp32) = match rescore_tier {
                    Bq1RescoreTier::None => (None, None),
                    Bq1RescoreTier::Sq8 => (Some(Sq8Store::fit_and_encode(&normalized, dim)), None),
                    Bq1RescoreTier::Fp32 => (None, Some(normalized)),
                };
                Self::Bq1 {
                    nav,
                    rescore_sq8,
                    rescore_fp32,
                    rescore_factor: rescore_factor.max(1),
                }
            }
        }
    }

    pub fn dim(&self) -> usize {
        match self {
            Self::Fp32 { dim, .. } => *dim,
            Self::Sq8(s) => s.dim,
            Self::Bq1 { nav, .. } => nav.dim,
        }
    }

    pub fn num_vectors(&self) -> usize {
        match self {
            Self::Fp32 { num_vectors, .. } => *num_vectors,
            Self::Sq8(s) => s.num_vectors,
            Self::Bq1 { nav, .. } => nav.num_vectors,
        }
    }

    pub fn quant_mode(&self) -> QuantMode {
        match self {
            Self::Fp32 { .. } => QuantMode::Fp32,
            Self::Sq8(_) => QuantMode::Sq8,
            Self::Bq1 {
                rescore_sq8,
                rescore_fp32,
                rescore_factor,
                ..
            } => {
                let tier = if rescore_sq8.is_some() {
                    Bq1RescoreTier::Sq8
                } else if rescore_fp32.is_some() {
                    Bq1RescoreTier::Fp32
                } else {
                    Bq1RescoreTier::None
                };
                QuantMode::Bq1 {
                    rescore_tier: tier,
                    rescore_factor: *rescore_factor,
                }
            }
        }
    }

    pub fn rescore_factor(&self) -> usize {
        match self {
            Self::Bq1 {
                rescore_sq8,
                rescore_fp32,
                rescore_factor,
                ..
            } if rescore_sq8.is_some() || rescore_fp32.is_some() => *rescore_factor,
            _ => 1,
        }
    }

    /// Normalize and precompute query structures once per search.
    pub fn prepare_query(&self, raw_query: &[f32]) -> PreparedQuery {
        let mut q = raw_query.to_vec();
        l2_normalize_in_place(&mut q);
        match self {
            Self::Fp32 { .. } => PreparedQuery::Fp32(q),
            Self::Sq8(s) => PreparedQuery::Sq8(s.prepare_query(&q)),
            Self::Bq1 {
                nav,
                rescore_sq8,
                rescore_fp32,
                ..
            } => PreparedQuery::Bq1 {
                bits: nav.encode_query(&q),
                rescore_sq8: rescore_sq8.as_ref().map(|s| s.prepare_query(&q)),
                rescore_fp32: rescore_fp32.as_ref().map(|_| q),
            },
        }
    }

    /// Precompute a `PreparedQuery` from an already-indexed node for 10x faster SQ8 HNSW construction.
    pub fn prepare_node_query(&self, node_id: usize) -> PreparedQuery {
        match self {
            Self::Fp32 { dim, data, .. } => {
                let off = node_id * (*dim);
                PreparedQuery::Fp32(data[off..off + (*dim)].to_vec())
            }
            Self::Sq8(s) => {
                let mut buf = vec![0.0_f32; s.dim];
                s.decode(node_id, &mut buf);
                PreparedQuery::Sq8(s.prepare_query(&buf))
            }
            Self::Bq1 { nav, .. } => {
                let off = node_id * nav.words_per_vec;
                PreparedQuery::Bq1 {
                    bits: nav.bits[off..off + nav.words_per_vec].to_vec(),
                    rescore_sq8: None,
                    rescore_fp32: None,
                }
            }
        }
    }

    /// Navigation similarity between a prepared query and document `doc_id` (higher is closer).
    #[inline]
    pub fn nav_similarity(&self, query: &PreparedQuery, doc_id: usize) -> f32 {
        match (self, query) {
            (Self::Fp32 { dim, data, .. }, PreparedQuery::Fp32(q)) => {
                let off = doc_id * (*dim);
                dot_f32(q, &data[off..off + (*dim)])
            }
            (Self::Sq8(s), PreparedQuery::Sq8(q)) => s.score_prepared(q, doc_id),
            (Self::Bq1 { nav, .. }, PreparedQuery::Bq1 { bits, .. }) => {
                nav.score_query_bits(bits, doc_id)
            }
            _ => unreachable!("PreparedQuery must match QuantizedVectorStore variant"),
        }
    }

    /// Rescore a candidate retrieved during BQ1 navigation using the secondary SQ8/FP32 tier.
    #[inline]
    pub fn rescore_similarity(&self, query: &PreparedQuery, doc_id: usize, nav_score: f32) -> f32 {
        match (self, query) {
            (
                Self::Bq1 {
                    rescore_sq8: Some(sq8),
                    ..
                },
                PreparedQuery::Bq1 {
                    rescore_sq8: Some(q_sq8),
                    ..
                },
            ) => sq8.score_prepared(q_sq8, doc_id),
            (
                Self::Bq1 {
                    nav,
                    rescore_fp32: Some(fp32),
                    ..
                },
                PreparedQuery::Bq1 {
                    rescore_fp32: Some(q_fp32),
                    ..
                },
            ) => {
                let off = doc_id * nav.dim;
                dot_f32(q_fp32, &fp32[off..off + nav.dim])
            }
            _ => nav_score,
        }
    }

    /// Pairwise similarity between two indexed nodes during HNSW graph construction.
    #[inline]
    pub fn node_similarity(&self, a: usize, b: usize) -> f32 {
        match self {
            Self::Fp32 { dim, data, .. } => {
                let oa = a * (*dim);
                let ob = b * (*dim);
                dot_f32(&data[oa..oa + (*dim)], &data[ob..ob + (*dim)])
            }
            Self::Sq8(s) => {
                let oa = a * s.dim;
                let ob = b * s.dim;
                let ca = &s.codes[oa..oa + s.dim];
                let cb = &s.codes[ob..ob + s.dim];
                let mut acc = [0.0_f32; 8];
                let mut j = 0usize;
                while j + 8 <= s.dim {
                    for (k, slot) in acc.iter_mut().enumerate() {
                        let idx = j + k;
                        let m = s.mins[idx];
                        let sc = s.scales[idx];
                        *slot += (m + sc * (ca[idx] as f32)) * (m + sc * (cb[idx] as f32));
                    }
                    j += 8;
                }
                let mut sum =
                    (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
                while j < s.dim {
                    let va = s.mins[j] + s.scales[j] * (ca[j] as f32);
                    let vb = s.mins[j] + s.scales[j] * (cb[j] as f32);
                    sum += va * vb;
                    j += 1;
                }
                sum
            }
            Self::Bq1 { nav, .. } => nav.score_pair(a, b),
        }
    }

    /// Exact transparent memory accounting for H2 compression claims.
    pub fn memory_stats(&self) -> VectorMemoryStats {
        let num_vectors = self.num_vectors();
        let dim = self.dim();
        let fp32_equiv = num_vectors * dim * std::mem::size_of::<f32>();
        let (nav_bytes, rescore_bytes) = match self {
            Self::Fp32 { data, .. } => (data.len() * std::mem::size_of::<f32>(), 0),
            Self::Sq8(s) => (s.memory_bytes(), 0),
            Self::Bq1 {
                nav,
                rescore_sq8,
                rescore_fp32,
                ..
            } => {
                let r = rescore_sq8.as_ref().map_or(0, Sq8Store::memory_bytes)
                    + rescore_fp32
                        .as_ref()
                        .map_or(0, |v| v.len() * std::mem::size_of::<f32>());
                (nav.memory_bytes(), r)
            }
        };
        let total = nav_bytes + rescore_bytes;
        let nav_ratio = if nav_bytes > 0 {
            fp32_equiv as f64 / nav_bytes as f64
        } else {
            1.0
        };
        let total_ratio = if total > 0 {
            fp32_equiv as f64 / total as f64
        } else {
            1.0
        };
        VectorMemoryStats {
            num_vectors,
            dim,
            fp32_equivalent_bytes: fp32_equiv,
            navigation_vector_bytes: nav_bytes,
            rescore_vector_bytes: rescore_bytes,
            total_vector_bytes: total,
            navigation_vector_mib: (nav_bytes as f64) / 1_048_576.0,
            total_vector_mib: (total as f64) / 1_048_576.0,
            nav_compression_ratio: nav_ratio,
            total_compression_ratio: total_ratio,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sq8_and_bq1_compression_ratios_and_fidelity() {
        let dim = 256usize;
        let n = 500usize;
        let mut vecs = Vec::with_capacity(n * dim);
        let mut state = 123456789u64;
        for _ in 0..(n * dim) {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let f = ((state >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
            vecs.push(f);
        }

        let fp32 = QuantizedVectorStore::from_raw_vectors(&vecs, dim, QuantMode::Fp32);
        let sq8 = QuantizedVectorStore::from_raw_vectors(&vecs, dim, QuantMode::Sq8);
        let bq1 = QuantizedVectorStore::from_raw_vectors(
            &vecs,
            dim,
            QuantMode::Bq1 {
                rescore_tier: Bq1RescoreTier::Sq8,
                rescore_factor: 4,
            },
        );

        assert!(sq8.memory_stats().total_compression_ratio >= 3.8);
        assert!(bq1.memory_stats().nav_compression_ratio >= 28.0);

        let q = &vecs[0..dim];
        let pq_fp = fp32.prepare_query(q);
        let pq_sq = sq8.prepare_query(q);
        let mut max_err = 0.0_f32;
        for i in 0..50 {
            let s_fp = fp32.nav_similarity(&pq_fp, i);
            let s_sq = sq8.nav_similarity(&pq_sq, i);
            max_err = max_err.max((s_fp - s_sq).abs());
        }
        assert!(max_err < 0.03, "SQ8 max dot error too large: {max_err}");
    }

    #[test]
    fn sq8_dim_384_unit_self_match_beats_antipodal_without_overflow() {
        // Gate 6 P0-5 regression: aligned unit vectors at BGE-small dim=384.
        let dim = 384usize;
        let val = 1.0_f32 / (dim as f32).sqrt();
        let mut raw = Vec::with_capacity(2 * dim);
        raw.extend(std::iter::repeat_n(val, dim));
        raw.extend(std::iter::repeat_n(-val, dim));

        let sq8 = QuantizedVectorStore::from_raw_vectors(&raw, dim, QuantMode::Sq8);
        let q = vec![val; dim];
        let pq = sq8.prepare_query(&q);
        let s_pos = sq8.nav_similarity(&pq, 0);
        let s_neg = sq8.nav_similarity(&pq, 1);

        assert!(
            (s_pos - 1.0).abs() < 1e-3,
            "expected unit self-match ~+1.0 at D=384, got {s_pos}"
        );
        assert!(
            (s_neg + 1.0).abs() < 1e-3,
            "expected antipodal ~-1.0 at D=384, got {s_neg}"
        );
        assert!(s_pos > s_neg);
    }
}
