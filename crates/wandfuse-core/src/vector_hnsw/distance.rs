//! Auto-vectorized safe Rust distance/similarity kernels for FP32, SQ8, and BQ1.
//!
//! Structured with 8-wide fixed chunks so LLVM auto-vectorizes cleanly to AVX2/FMA/POPCNT
//! under `#![forbid(unsafe_code)]`.

/// Normalize a vector in-place to unit L2 norm. Returns original norm.
#[inline]
pub fn l2_normalize_in_place(v: &mut [f32]) -> f32 {
    let norm_sq = dot_f32(v, v);
    let norm = norm_sq.sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
    norm
}

/// Exact FP32 inner product (equals cosine similarity for unit-normalized vectors).
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0_f32; 8];
    let mut chunks_a = a.chunks_exact(8);
    let mut chunks_b = b.chunks_exact(8);
    for (ca, cb) in chunks_a.by_ref().zip(chunks_b.by_ref()) {
        acc[0] += ca[0] * cb[0];
        acc[1] += ca[1] * cb[1];
        acc[2] += ca[2] * cb[2];
        acc[3] += ca[3] * cb[3];
        acc[4] += ca[4] * cb[4];
        acc[5] += ca[5] * cb[5];
        acc[6] += ca[6] * cb[6];
        acc[7] += ca[7] * cb[7];
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&x, &y) in chunks_a.remainder().iter().zip(chunks_b.remainder()) {
        sum += x * y;
    }
    sum
}

/// Asymmetric SQ8 dot product using integer `i32` inner accumulation:
/// `bias + q_scale * sum_j (q_i16[j] as i32) * (doc_u8[j] as i32)`.
#[inline]
pub fn dot_sq8_i32(q_i16: &[i16], doc_u8: &[u8], q_scale: f32, bias: f32) -> f32 {
    debug_assert_eq!(q_i16.len(), doc_u8.len());
    let mut acc = [0_i32; 8];
    let mut chunks_q = q_i16.chunks_exact(8);
    let mut chunks_d = doc_u8.chunks_exact(8);
    for (cq, cd) in chunks_q.by_ref().zip(chunks_d.by_ref()) {
        acc[0] += (cq[0] as i32) * (cd[0] as i32);
        acc[1] += (cq[1] as i32) * (cd[1] as i32);
        acc[2] += (cq[2] as i32) * (cd[2] as i32);
        acc[3] += (cq[3] as i32) * (cd[3] as i32);
        acc[4] += (cq[4] as i32) * (cd[4] as i32);
        acc[5] += (cq[5] as i32) * (cd[5] as i32);
        acc[6] += (cq[6] as i32) * (cd[6] as i32);
        acc[7] += (cq[7] as i32) * (cd[7] as i32);
    }
    let mut total = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&q, &d) in chunks_q.remainder().iter().zip(chunks_d.remainder()) {
        total += (q as i32) * (d as i32);
    }
    bias + (total as f32) * q_scale
}

/// Exact asymmetric SQ8 dot product in `f32`: `bias + sum_j scaled_q[j] * (doc_u8[j] as f32)`.
#[inline]
pub fn dot_sq8_f32(scaled_q: &[f32], doc_u8: &[u8], bias: f32) -> f32 {
    debug_assert_eq!(scaled_q.len(), doc_u8.len());
    let mut acc = [0.0_f32; 8];
    let mut chunks_q = scaled_q.chunks_exact(8);
    let mut chunks_d = doc_u8.chunks_exact(8);
    for (cq, cd) in chunks_q.by_ref().zip(chunks_d.by_ref()) {
        acc[0] += cq[0] * (cd[0] as f32);
        acc[1] += cq[1] * (cd[1] as f32);
        acc[2] += cq[2] * (cd[2] as f32);
        acc[3] += cq[3] * (cd[3] as f32);
        acc[4] += cq[4] * (cd[4] as f32);
        acc[5] += cq[5] * (cd[5] as f32);
        acc[6] += cq[6] * (cd[6] as f32);
        acc[7] += cq[7] * (cd[7] as f32);
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&q, &d) in chunks_q.remainder().iter().zip(chunks_d.remainder()) {
        sum += q * (d as f32);
    }
    bias + sum
}

/// Binary Quantization (BQ1) normalized Hamming similarity in `[-1.0, 1.0]`:
/// `(D - 2 * sum_w popcnt(q_w ^ d_w)) / D`.
#[inline]
pub fn hamming_sim_bq1(q_words: &[u64], d_words: &[u64], dim: usize) -> f32 {
    debug_assert_eq!(q_words.len(), d_words.len());
    let mut xor_bits = 0u32;
    let mut chunks_q = q_words.chunks_exact(4);
    let mut chunks_d = d_words.chunks_exact(4);
    for (cq, cd) in chunks_q.by_ref().zip(chunks_d.by_ref()) {
        xor_bits += (cq[0] ^ cd[0]).count_ones()
            + (cq[1] ^ cd[1]).count_ones()
            + (cq[2] ^ cd[2]).count_ones()
            + (cq[3] ^ cd[3]).count_ones();
    }
    for (&qw, &dw) in chunks_q.remainder().iter().zip(chunks_d.remainder()) {
        xor_bits += (qw ^ dw).count_ones();
    }
    let d = dim.max(1) as f32;
    (d - 2.0 * (xor_bits as f32)) / d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_and_hamming_kernels_exact() {
        let a = vec![1.0_f32; 16];
        let b = vec![0.5_f32; 16];
        assert!((dot_f32(&a, &b) - 8.0).abs() < 1e-6);

        let q = [0xFFFF_FFFF_FFFF_FFFFu64, 0u64];
        let same = [0xFFFF_FFFF_FFFF_FFFFu64, 0u64];
        let opp = [0u64, 0xFFFF_FFFF_FFFF_FFFFu64];
        assert!((hamming_sim_bq1(&q, &same, 128) - 1.0).abs() < 1e-6);
        assert!((hamming_sim_bq1(&q, &opp, 128) + 1.0).abs() < 1e-6);
    }
}
