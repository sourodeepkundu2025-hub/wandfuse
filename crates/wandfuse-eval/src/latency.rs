//! 5-rep warm median +/- IQR latency benchmarking (`p50/p95/p99` ms + QPS + peak RSS MiB + SLA violation rate).

use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Summary statistic expressed as `median +/- IQR` across repetitions.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct MedianIqr {
    pub median: f64,
    pub iqr: f64,
    pub min: f64,
    pub max: f64,
}

/// Complete 5-rep warm latency, throughput, memory, and SLA audit report.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LatencyReport {
    pub warmup_reps: usize,
    pub timed_reps: usize,
    pub queries_per_rep: usize,
    pub p50_ms: MedianIqr,
    pub p95_ms: MedianIqr,
    pub p99_ms: MedianIqr,
    pub mean_ms: MedianIqr,
    pub qps: MedianIqr,
    pub peak_rss_mib: f64,
    pub sla_target_ms: Option<f64>,
    /// Violation rate against `1.05 * sla_target_ms` (5% timer-jitter tolerance).
    pub sla_violation_rate: f64,
    /// Strict violation rate against `1.00 * sla_target_ms` (0% tolerance).
    #[serde(default)]
    pub sla_strict_violation_rate: f64,
    pub sla_clipped_rate: f64,
}

/// Query current OS physical RSS in MiB (cross-platform via `memory-stats`).
pub fn current_rss_mib() -> f64 {
    memory_stats::memory_stats()
        .map(|u| (u.physical_mem as f64) / (1024.0 * 1024.0))
        .unwrap_or(0.0)
}

/// Helper tracking peak observed RSS across benchmark phases.
#[derive(Debug, Clone, Copy)]
pub struct PeakRssTracker {
    peak_mib: f64,
}

impl Default for PeakRssTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl PeakRssTracker {
    pub fn new() -> Self {
        Self {
            peak_mib: current_rss_mib(),
        }
    }

    pub fn sample(&mut self) -> f64 {
        let cur = current_rss_mib();
        if cur > self.peak_mib {
            self.peak_mib = cur;
        }
        cur
    }

    pub fn peak_mib(&self) -> f64 {
        self.peak_mib
    }
}

/// Compute linear-interpolated percentile `p in [0.0, 1.0]` over an already-sorted slice.
pub fn percentile_sorted_f64(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Compute `MedianIqr` (`Q2`, `Q3 - Q1`, `min`, `max`) over a set of repetition measurements.
pub fn summarize_median_iqr(values: &[f64]) -> MedianIqr {
    if values.is_empty() {
        return MedianIqr::default();
    }
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let q1 = percentile_sorted_f64(&s, 0.25);
    let med = percentile_sorted_f64(&s, 0.50);
    let q3 = percentile_sorted_f64(&s, 0.75);
    MedianIqr {
        median: med,
        iqr: (q3 - q1).max(0.0),
        min: s[0],
        max: s[s.len() - 1],
    }
}

/// Run `warmup_reps` untimed passes + `timed_reps` independent timed passes over `num_queries`.
///
/// `run_query(q_idx)` executes one query and returns `sla_clipped: bool`.
pub fn benchmark_5rep_warm<F>(
    num_queries: usize,
    warmup_reps: usize,
    timed_reps: usize,
    sla_target_ms: Option<f64>,
    mut run_query: F,
) -> LatencyReport
where
    F: FnMut(usize) -> bool,
{
    let mut rss = PeakRssTracker::new();
    // 1. Untimed warmup passes
    for _ in 0..warmup_reps {
        for q_idx in 0..num_queries {
            let _ = run_query(q_idx);
        }
        rss.sample();
    }

    let mut rep_p50 = Vec::with_capacity(timed_reps);
    let mut rep_p95 = Vec::with_capacity(timed_reps);
    let mut rep_p99 = Vec::with_capacity(timed_reps);
    let mut rep_mean = Vec::with_capacity(timed_reps);
    let mut rep_qps = Vec::with_capacity(timed_reps);
    let mut total_violations = 0usize;
    let mut total_strict_violations = 0usize;
    let mut total_clipped = 0usize;
    let mut total_execs = 0usize;

    let mut per_query_ms = Vec::with_capacity(num_queries);

    // 2. Timed independent repetitions
    for _ in 0..timed_reps {
        per_query_ms.clear();
        let rep_start = Instant::now();
        for q_idx in 0..num_queries {
            let t0 = Instant::now();
            let clipped = run_query(q_idx);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            per_query_ms.push(elapsed_ms);
            total_execs += 1;
            if clipped {
                total_clipped += 1;
            }
            if let Some(sla) = sla_target_ms {
                if elapsed_ms > sla {
                    total_strict_violations += 1;
                }
                if elapsed_ms > sla * 1.05 {
                    total_violations += 1;
                }
            }
        }
        let rep_secs = rep_start.elapsed().as_secs_f64().max(1e-9);
        rss.sample();

        per_query_ms.sort_by(|a, b| a.total_cmp(b));
        let mean = if per_query_ms.is_empty() {
            0.0
        } else {
            per_query_ms.iter().sum::<f64>() / (per_query_ms.len() as f64)
        };
        rep_p50.push(percentile_sorted_f64(&per_query_ms, 0.50));
        rep_p95.push(percentile_sorted_f64(&per_query_ms, 0.95));
        rep_p99.push(percentile_sorted_f64(&per_query_ms, 0.99));
        rep_mean.push(mean);
        rep_qps.push((num_queries as f64) / rep_secs);
    }

    LatencyReport {
        warmup_reps,
        timed_reps,
        queries_per_rep: num_queries,
        p50_ms: summarize_median_iqr(&rep_p50),
        p95_ms: summarize_median_iqr(&rep_p95),
        p99_ms: summarize_median_iqr(&rep_p99),
        mean_ms: summarize_median_iqr(&rep_mean),
        qps: summarize_median_iqr(&rep_qps),
        peak_rss_mib: rss.peak_mib(),
        sla_target_ms,
        sla_violation_rate: if total_execs > 0 {
            (total_violations as f64) / (total_execs as f64)
        } else {
            0.0
        },
        sla_strict_violation_rate: if total_execs > 0 {
            (total_strict_violations as f64) / (total_execs as f64)
        } else {
            0.0
        },
        sla_clipped_rate: if total_execs > 0 {
            (total_clipped as f64) / (total_execs as f64)
        } else {
            0.0
        },
    }
}

/// Benchmark `num_modes` competing modes using interleaved round-robin repetition scheduling.
///
/// Inside each timed repetition `rep`, modes execute in rotated order `(slot + rep) % num_modes`
/// so all compared modes experience identical thermal state, CPU frequency scaling, and OS jitter.
pub fn benchmark_interleaved_warm<F>(
    num_modes: usize,
    num_queries: usize,
    warmup_reps: usize,
    timed_reps: usize,
    mut run_mode_query: F,
) -> Vec<LatencyReport>
where
    F: FnMut(usize, usize) -> bool,
{
    if num_modes == 0 {
        return Vec::new();
    }
    let mut rss = PeakRssTracker::new();
    for _ in 0..warmup_reps {
        for mode in 0..num_modes {
            for q_idx in 0..num_queries {
                let _ = run_mode_query(mode, q_idx);
            }
        }
        rss.sample();
    }

    let mut rep_p50 = vec![Vec::with_capacity(timed_reps); num_modes];
    let mut rep_p95 = vec![Vec::with_capacity(timed_reps); num_modes];
    let mut rep_p99 = vec![Vec::with_capacity(timed_reps); num_modes];
    let mut rep_mean = vec![Vec::with_capacity(timed_reps); num_modes];
    let mut rep_qps = vec![Vec::with_capacity(timed_reps); num_modes];
    let mut total_clipped = vec![0usize; num_modes];
    let mut total_execs = vec![0usize; num_modes];
    let mut per_query_ms = Vec::with_capacity(num_queries);

    for rep in 0..timed_reps {
        for slot in 0..num_modes {
            let mode = (slot + rep) % num_modes;
            per_query_ms.clear();
            let rep_start = Instant::now();
            for q_idx in 0..num_queries {
                let t0 = Instant::now();
                let clipped = run_mode_query(mode, q_idx);
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                per_query_ms.push(elapsed_ms);
                total_execs[mode] += 1;
                if clipped {
                    total_clipped[mode] += 1;
                }
            }
            let rep_secs = rep_start.elapsed().as_secs_f64().max(1e-9);
            rss.sample();

            per_query_ms.sort_by(|a, b| a.total_cmp(b));
            let mean = if per_query_ms.is_empty() {
                0.0
            } else {
                per_query_ms.iter().sum::<f64>() / (per_query_ms.len() as f64)
            };
            rep_p50[mode].push(percentile_sorted_f64(&per_query_ms, 0.50));
            rep_p95[mode].push(percentile_sorted_f64(&per_query_ms, 0.95));
            rep_p99[mode].push(percentile_sorted_f64(&per_query_ms, 0.99));
            rep_mean[mode].push(mean);
            rep_qps[mode].push((num_queries as f64) / rep_secs);
        }
    }

    (0..num_modes)
        .map(|m| LatencyReport {
            warmup_reps,
            timed_reps,
            queries_per_rep: num_queries,
            p50_ms: summarize_median_iqr(&rep_p50[m]),
            p95_ms: summarize_median_iqr(&rep_p95[m]),
            p99_ms: summarize_median_iqr(&rep_p99[m]),
            mean_ms: summarize_median_iqr(&rep_mean[m]),
            qps: summarize_median_iqr(&rep_qps[m]),
            peak_rss_mib: rss.peak_mib(),
            sla_target_ms: None,
            sla_violation_rate: 0.0,
            sla_strict_violation_rate: 0.0,
            sla_clipped_rate: if total_execs[m] > 0 {
                (total_clipped[m] as f64) / (total_execs[m] as f64)
            } else {
                0.0
            },
        })
        .collect()
}

/// Per-query execution sample captured during coupled warm SLA evaluation (Gate 6 P1-3 fix).
pub struct CoupledSlaQuerySample {
    pub sla_clipped: bool,
    pub ef_eff_final: usize,
    pub ef_contracted: bool,
    pub max_gamma: f32,
    pub doc_ids: Vec<String>,
}

/// Aggregated coupled warm SLA benchmark outcome: accuracy rankings come strictly from the
/// median-`p99` warm repetition rather than a decoupled cold pass.
pub struct CoupledSlaRunOutput {
    pub latency: LatencyReport,
    pub median_rep_rankings: Vec<Vec<String>>,
    pub median_rep_empty_count: usize,
    pub avg_final_ef_eff: f64,
    pub ef_contracted_rate: f64,
    pub avg_max_gamma: f64,
}

/// Execute `warmup_reps` untimed passes + `timed_reps` warm passes, coupling reported accuracy
/// rankings directly to the median-`p99` timed repetition.
pub fn benchmark_warm_sla_coupled<F>(
    num_queries: usize,
    warmup_reps: usize,
    timed_reps: usize,
    sla_target_ms: Option<f64>,
    mut run_query: F,
) -> CoupledSlaRunOutput
where
    F: FnMut(usize) -> CoupledSlaQuerySample,
{
    let mut rss = PeakRssTracker::new();
    for _ in 0..warmup_reps {
        for q_idx in 0..num_queries {
            let _ = run_query(q_idx);
        }
        rss.sample();
    }

    let mut rep_p50 = Vec::with_capacity(timed_reps);
    let mut rep_p95 = Vec::with_capacity(timed_reps);
    let mut rep_p99 = Vec::with_capacity(timed_reps);
    let mut rep_mean = Vec::with_capacity(timed_reps);
    let mut rep_qps = Vec::with_capacity(timed_reps);
    let mut rep_rankings: Vec<Vec<Vec<String>>> = Vec::with_capacity(timed_reps);
    let mut rep_empties: Vec<usize> = Vec::with_capacity(timed_reps);

    let mut total_violations = 0usize;
    let mut total_strict_violations = 0usize;
    let mut total_clipped = 0usize;
    let mut total_execs = 0usize;
    let mut sum_ef_final = 0u64;
    let mut sum_ef_contracted = 0usize;
    let mut sum_max_gamma = 0.0_f64;

    let mut per_query_ms = Vec::with_capacity(num_queries);

    for _ in 0..timed_reps {
        per_query_ms.clear();
        let mut this_rankings = Vec::with_capacity(num_queries);
        let mut this_empties = 0usize;
        let rep_start = Instant::now();
        for q_idx in 0..num_queries {
            let t0 = Instant::now();
            let sample = run_query(q_idx);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            per_query_ms.push(elapsed_ms);
            total_execs += 1;
            if sample.sla_clipped {
                total_clipped += 1;
            }
            if let Some(sla) = sla_target_ms {
                if elapsed_ms > sla {
                    total_strict_violations += 1;
                }
                if elapsed_ms > sla * 1.05 {
                    total_violations += 1;
                }
            }
            if sample.doc_ids.is_empty() {
                this_empties += 1;
            }
            sum_ef_final += sample.ef_eff_final as u64;
            if sample.ef_contracted {
                sum_ef_contracted += 1;
            }
            sum_max_gamma += sample.max_gamma as f64;
            this_rankings.push(sample.doc_ids);
        }
        let rep_secs = rep_start.elapsed().as_secs_f64().max(1e-9);
        rss.sample();

        per_query_ms.sort_by(|a, b| a.total_cmp(b));
        let mean = if per_query_ms.is_empty() {
            0.0
        } else {
            per_query_ms.iter().sum::<f64>() / (per_query_ms.len() as f64)
        };
        rep_p50.push(percentile_sorted_f64(&per_query_ms, 0.50));
        rep_p95.push(percentile_sorted_f64(&per_query_ms, 0.95));
        rep_p99.push(percentile_sorted_f64(&per_query_ms, 0.99));
        rep_mean.push(mean);
        rep_qps.push((num_queries as f64) / rep_secs);
        rep_rankings.push(this_rankings);
        rep_empties.push(this_empties);
    }

    // Select the repetition closest to median p99 so accuracy & latency share the same realization.
    let mut order: Vec<usize> = (0..rep_p99.len()).collect();
    order.sort_by(|&a, &b| rep_p99[a].total_cmp(&rep_p99[b]).then_with(|| a.cmp(&b)));
    let median_idx = order.get(order.len() / 2).copied().unwrap_or(0);
    let median_rep_rankings = rep_rankings.swap_remove(median_idx);
    let median_rep_empty_count = rep_empties[median_idx];

    let denom = total_execs.max(1) as f64;
    let latency = LatencyReport {
        warmup_reps,
        timed_reps,
        queries_per_rep: num_queries,
        p50_ms: summarize_median_iqr(&rep_p50),
        p95_ms: summarize_median_iqr(&rep_p95),
        p99_ms: summarize_median_iqr(&rep_p99),
        mean_ms: summarize_median_iqr(&rep_mean),
        qps: summarize_median_iqr(&rep_qps),
        peak_rss_mib: rss.peak_mib(),
        sla_target_ms,
        sla_violation_rate: (total_violations as f64) / denom,
        sla_strict_violation_rate: (total_strict_violations as f64) / denom,
        sla_clipped_rate: (total_clipped as f64) / denom,
    };

    CoupledSlaRunOutput {
        latency,
        median_rep_rankings,
        median_rep_empty_count,
        avg_final_ef_eff: (sum_ef_final as f64) / denom,
        ef_contracted_rate: (sum_ef_contracted as f64) / denom,
        avg_max_gamma: sum_max_gamma / denom,
    }
}
