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
    pub sla_violation_rate: f64,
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
        sla_clipped_rate: if total_execs > 0 {
            (total_clipped as f64) / (total_execs as f64)
        } else {
            0.0
        },
    }
}
