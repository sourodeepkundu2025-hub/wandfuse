//! Paired query-unit bootstrap significance testing (`B = 2,000`, seed `42`).
//!
//! Computes exact point delta, 95% percentile bootstrap confidence interval `[ci_low, ci_high]`,
//! and two-sided paired sign-flip randomization `p`-value, strictly preserving null/negative results.

use serde::{Deserialize, Serialize};
use wandfuse_core::SplitMix64;

/// Statistical significance comparison between a candidate system and a baseline over paired queries.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrapComparison {
    pub baseline_name: String,
    pub candidate_name: String,
    pub metric_name: String,
    pub num_queries: usize,
    pub resamples: usize,
    pub seed: u64,
    pub baseline_mean: f64,
    pub candidate_mean: f64,
    pub delta: f64,
    pub ci_low_95: f64,
    pub ci_high_95: f64,
    pub p_value_two_sided: f64,
    pub verdict: String,
}

/// Run paired query-unit bootstrap (`B` resamples, deterministic `seed`) and two-sided paired sign-flip test.
pub fn paired_bootstrap(
    baseline_name: &str,
    candidate_name: &str,
    metric_name: &str,
    baseline: &[f64],
    candidate: &[f64],
    resamples: usize,
    seed: u64,
) -> BootstrapComparison {
    assert_eq!(baseline.len(), candidate.len());
    let n = baseline.len();
    if n == 0 {
        return BootstrapComparison {
            baseline_name: baseline_name.to_string(),
            candidate_name: candidate_name.to_string(),
            metric_name: metric_name.to_string(),
            num_queries: 0,
            resamples,
            seed,
            baseline_mean: 0.0,
            candidate_mean: 0.0,
            delta: 0.0,
            ci_low_95: 0.0,
            ci_high_95: 0.0,
            p_value_two_sided: 1.0,
            verdict: "null_or_inconclusive".to_string(),
        };
    }

    let nf = n as f64;
    let baseline_mean = baseline.iter().sum::<f64>() / nf;
    let candidate_mean = candidate.iter().sum::<f64>() / nf;
    let diffs: Vec<f64> = candidate
        .iter()
        .zip(baseline.iter())
        .map(|(&c, &b)| c - b)
        .collect();
    let delta = diffs.iter().sum::<f64>() / nf;

    let b_reps = resamples.max(100);
    let mut rng_ci = SplitMix64::new(seed);
    let mut boot_deltas = Vec::with_capacity(b_reps);
    for _ in 0..b_reps {
        let mut sum = 0.0_f64;
        for _ in 0..n {
            let idx = rng_ci.next_usize(n);
            sum += diffs[idx];
        }
        boot_deltas.push(sum / nf);
    }
    boot_deltas.sort_by(|a, b| a.total_cmp(b));

    let lo_idx = ((0.025 * (b_reps as f64)).floor() as usize).min(b_reps - 1);
    let hi_idx = ((0.975 * (b_reps as f64)).ceil() as usize).min(b_reps - 1);
    let ci_low_95 = boot_deltas[lo_idx];
    let ci_high_95 = boot_deltas[hi_idx];

    // Two-sided paired sign-flip randomization test (exact non-parametric p-value)
    let mut rng_perm = SplitMix64::new(seed ^ 0xD1B5_4A32_D192_ED03);
    let obs_abs = delta.abs();
    let mut extreme = 0usize;
    for _ in 0..b_reps {
        let mut sum = 0.0_f64;
        for &d in &diffs {
            let sign = if (rng_perm.next_u64() & 1) == 0 {
                1.0
            } else {
                -1.0
            };
            sum += sign * d;
        }
        if (sum / nf).abs() >= obs_abs - 1e-12 {
            extreme += 1;
        }
    }
    let p_value_two_sided = ((extreme + 1) as f64) / ((b_reps + 1) as f64);

    let verdict = if ci_low_95 > 0.0 {
        "significant_improvement"
    } else if ci_high_95 < 0.0 {
        "significant_regression"
    } else {
        "null_or_inconclusive"
    };

    BootstrapComparison {
        baseline_name: baseline_name.to_string(),
        candidate_name: candidate_name.to_string(),
        metric_name: metric_name.to_string(),
        num_queries: n,
        resamples: b_reps,
        seed,
        baseline_mean,
        candidate_mean,
        delta,
        ci_low_95,
        ci_high_95,
        p_value_two_sided,
        verdict: verdict.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_clear_gain_and_preserves_null() {
        let base = vec![0.40; 100];
        let cand: Vec<f64> = (0..100).map(|i| 0.48 + (i % 5) as f64 * 0.01).collect();
        let res = paired_bootstrap("b0", "h3", "nDCG@10", &base, &cand, 2000, 42);
        assert!(res.ci_low_95 > 0.0);
        assert!(res.p_value_two_sided < 0.01);
        assert_eq!(res.verdict, "significant_improvement");

        // Null case: alternating +/- noise centered at 0
        let null_cand: Vec<f64> = (0..100)
            .map(|i| if i % 2 == 0 { 0.42 } else { 0.38 })
            .collect();
        let null_res = paired_bootstrap("b0", "null", "nDCG@10", &base, &null_cand, 2000, 42);
        assert!(null_res.ci_low_95 <= 0.0 && null_res.ci_high_95 >= 0.0);
        assert_eq!(null_res.verdict, "null_or_inconclusive");
    }
}
