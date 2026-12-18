//! Unified Anytime SLA Deadline Controller for Block-Max WAND and HNSW.
//!
//! Supports both real wall-clock budgets (`Duration`) and hardware-independent
//! deterministic work-unit budgets (`WorkUnits`) for reproducible CI and `/autoresearch` sweeps.

use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

/// Scheduling mode for anytime SLA budgeting.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub enum BudgetMode {
    /// No early exit or threshold escalation (exact BMW + full `ef_search`).
    #[default]
    Unconstrained,
    /// Deterministic work-unit budgets for lexical block steps and vector node expansions.
    WorkUnits { lex_budget: u64, vec_budget: u64 },
    /// Wall-clock SLA deadline with explicit lexical fraction split `(lex_fraction, 1 - lex_fraction)`.
    WallClock {
        total_sla_us: u64,
        lex_fraction: f32,
    },
    /// Joint wall-clock + work-unit cap (whichever triggers first).
    Hybrid {
        total_sla_us: u64,
        lex_budget: u64,
        vec_budget: u64,
        lex_fraction: f32,
    },
}

/// Configuration for the Anytime SLA Controller.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AnytimeConfig {
    pub mode: BudgetMode,
    /// Check budget every `check_interval` hops/blocks (spec default = 16).
    pub check_interval: u32,
    /// Elapsed budget fraction at which WAND begins escalating `gamma` (spec default = 0.70).
    pub wand_ramp_start: f32,
    /// Maximum WAND threshold escalation multiplier `gamma` (spec default = 1.35).
    pub wand_gamma_max: f32,
    /// Elapsed budget fraction at which HNSW starts shrinking `ef_eff` toward `hnsw_ef_floor` (or `k`).
    pub hnsw_shrink_start: f32,
    /// Optional explicit lower floor for HNSW `ef_eff` contraction (e.g. final output `K_out = 10`
    /// when candidate depth `K_cand = 100` and `ef_base = 200`). When `None`, defaults to `k`.
    #[serde(default)]
    pub hnsw_ef_floor: Option<usize>,
    /// Controlled ablation flag: when `true`, disables smooth `gamma(r)` escalation and `ef_eff(r)`
    /// beam contraction, stopping abruptly only at `ratio >= 1.0`.
    #[serde(default)]
    pub hard_cutoff_only: bool,
}

impl Default for AnytimeConfig {
    fn default() -> Self {
        Self {
            mode: BudgetMode::Unconstrained,
            check_interval: 16,
            wand_ramp_start: 0.70,
            wand_gamma_max: 1.35,
            hnsw_shrink_start: 0.40,
            hnsw_ef_floor: None,
            hard_cutoff_only: false,
        }
    }
}

impl AnytimeConfig {
    pub fn unconstrained() -> Self {
        Self::default()
    }

    pub fn work_units(lex_budget: u64, vec_budget: u64) -> Self {
        Self {
            mode: BudgetMode::WorkUnits {
                lex_budget,
                vec_budget,
            },
            ..Self::default()
        }
    }

    pub fn wall_clock(total_sla: Duration, lex_fraction: f32) -> Self {
        Self {
            mode: BudgetMode::WallClock {
                total_sla_us: total_sla.as_micros().max(1) as u64,
                lex_fraction: lex_fraction.clamp(0.1, 0.9),
            },
            ..Self::default()
        }
    }
}

/// Per-query execution telemetry emitted by the Anytime SLA Controller.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AnytimeTelemetry {
    pub sla_clipped: bool,
    pub lex_clipped: bool,
    pub vec_clipped: bool,
    pub lex_work_units: u64,
    pub vec_work_units: u64,
    pub max_gamma_used: f32,
    pub ef_base: usize,
    pub final_ef_eff: usize,
    pub ef_contracted: bool,
    pub elapsed_us: u64,
}

/// Active per-query stateful controller passed into both WAND and HNSW iterators.
#[derive(Debug, Clone)]
pub struct AnytimeController {
    config: AnytimeConfig,
    start: Instant,
    lex_start: Option<Instant>,
    vec_start: Option<Instant>,
    lex_work: u64,
    vec_work: u64,
    lex_clipped: bool,
    vec_clipped: bool,
    cached_gamma: f32,
    max_gamma_used: f32,
    ef_base: usize,
    final_ef_eff: usize,
    ef_contracted: bool,
}

impl AnytimeController {
    pub fn new(config: AnytimeConfig) -> Self {
        Self {
            config,
            start: Instant::now(),
            lex_start: None,
            vec_start: None,
            lex_work: 0,
            vec_work: 0,
            lex_clipped: false,
            vec_clipped: false,
            cached_gamma: 1.0,
            max_gamma_used: 1.0,
            ef_base: 0,
            final_ef_eff: 0,
            ef_contracted: false,
        }
    }

    pub fn is_unconstrained(&self) -> bool {
        matches!(self.config.mode, BudgetMode::Unconstrained)
    }

    pub fn begin_lex(&mut self) {
        self.lex_start = Some(Instant::now());
        self.cached_gamma = 1.0;
    }

    pub fn begin_vec(&mut self, ef_base: usize) {
        self.vec_start = Some(Instant::now());
        self.ef_base = ef_base;
        self.final_ef_eff = ef_base;
        self.ef_contracted = false;
    }

    /// Record one lexical work unit (pivot/block evaluation step).
    /// Returns `(should_stop, current_gamma)`.
    #[inline]
    pub fn step_lex(&mut self) -> (bool, f32) {
        self.lex_work += 1;
        if self.is_unconstrained() {
            return (false, 1.0);
        }
        let interval = self.config.check_interval.max(1) as u64;
        if self.lex_work % interval != 0 {
            return (self.lex_clipped, self.cached_gamma);
        }
        let ratio = self.lex_elapsed_ratio();
        if ratio >= 1.0 {
            self.lex_clipped = true;
            if !self.config.hard_cutoff_only {
                self.cached_gamma = self.config.wand_gamma_max;
                if self.cached_gamma > self.max_gamma_used {
                    self.max_gamma_used = self.cached_gamma;
                }
            }
            return (true, self.cached_gamma);
        }
        if self.config.hard_cutoff_only {
            return (false, 1.0);
        }
        let gamma = if ratio <= self.config.wand_ramp_start {
            1.0
        } else {
            let span = (1.0 - self.config.wand_ramp_start).max(1e-6);
            let frac = ((ratio - self.config.wand_ramp_start) / span).clamp(0.0, 1.0);
            1.0 + (self.config.wand_gamma_max - 1.0) * frac
        };
        self.cached_gamma = gamma;
        if gamma > self.max_gamma_used {
            self.max_gamma_used = gamma;
        }
        (false, gamma)
    }

    /// Record one HNSW vector expansion step.
    /// Returns `(should_stop, ef_eff)`.
    #[inline]
    pub fn step_vec(&mut self, k: usize, ef_base: usize) -> (bool, usize) {
        self.vec_work += 1;
        if self.is_unconstrained() {
            self.final_ef_eff = ef_base;
            return (false, ef_base);
        }
        let ef_floor = self
            .config
            .hnsw_ef_floor
            .unwrap_or(k)
            .clamp(1, ef_base.max(1));
        let interval = self.config.check_interval.max(1) as u64;
        if self.vec_work % interval != 0 {
            return (self.vec_clipped, self.final_ef_eff.max(ef_floor));
        }
        let ratio = self.vec_elapsed_ratio();
        if ratio >= 1.0 {
            self.vec_clipped = true;
            if !self.config.hard_cutoff_only {
                self.final_ef_eff = ef_floor;
                if ef_floor < ef_base {
                    self.ef_contracted = true;
                }
            }
            return (true, self.final_ef_eff);
        }
        if self.config.hard_cutoff_only {
            self.final_ef_eff = ef_base;
            return (false, ef_base);
        }
        let ef_eff = if ratio <= self.config.hnsw_shrink_start {
            ef_base
        } else {
            let r_rem = (1.0 - ratio).clamp(0.0, 1.0);
            let scaled = (ef_base as f32 * r_rem).floor() as usize;
            scaled.clamp(ef_floor, ef_base)
        };
        if ef_eff < ef_base {
            self.ef_contracted = true;
        }
        self.final_ef_eff = ef_eff;
        (false, ef_eff)
    }

    fn lex_elapsed_ratio(&self) -> f32 {
        match self.config.mode {
            BudgetMode::Unconstrained => 0.0,
            BudgetMode::WorkUnits { lex_budget, .. } => {
                if lex_budget == 0 {
                    1.0
                } else {
                    self.lex_work as f32 / lex_budget as f32
                }
            }
            BudgetMode::WallClock {
                total_sla_us,
                lex_fraction,
            } => {
                let budget_us = (total_sla_us as f32 * lex_fraction).max(1.0);
                let elapsed_us = self.lex_start.unwrap_or(self.start).elapsed().as_micros() as f32;
                elapsed_us / budget_us
            }
            BudgetMode::Hybrid {
                total_sla_us,
                lex_budget,
                lex_fraction,
                ..
            } => {
                let w_ratio = if lex_budget == 0 {
                    1.0
                } else {
                    self.lex_work as f32 / lex_budget as f32
                };
                let budget_us = (total_sla_us as f32 * lex_fraction).max(1.0);
                let elapsed_us = self.lex_start.unwrap_or(self.start).elapsed().as_micros() as f32;
                w_ratio.max(elapsed_us / budget_us)
            }
        }
    }

    fn vec_elapsed_ratio(&self) -> f32 {
        match self.config.mode {
            BudgetMode::Unconstrained => 0.0,
            BudgetMode::WorkUnits { vec_budget, .. } => {
                if vec_budget == 0 {
                    1.0
                } else {
                    self.vec_work as f32 / vec_budget as f32
                }
            }
            BudgetMode::WallClock {
                total_sla_us,
                lex_fraction,
            } => {
                // Remaining wall-clock budget after lexical phase (with floor of vec share)
                let total_elapsed = self.start.elapsed().as_micros() as f32;
                let total_budget = (total_sla_us as f32).max(1.0);
                let vec_share = (total_sla_us as f32 * (1.0 - lex_fraction)).max(1.0);
                let vec_elapsed = self.vec_start.unwrap_or(self.start).elapsed().as_micros() as f32;
                (total_elapsed / total_budget).max(vec_elapsed / vec_share)
            }
            BudgetMode::Hybrid {
                total_sla_us,
                vec_budget,
                lex_fraction,
                ..
            } => {
                let w_ratio = if vec_budget == 0 {
                    1.0
                } else {
                    self.vec_work as f32 / vec_budget as f32
                };
                let total_elapsed = self.start.elapsed().as_micros() as f32;
                let total_budget = (total_sla_us as f32).max(1.0);
                let vec_share = (total_sla_us as f32 * (1.0 - lex_fraction)).max(1.0);
                let vec_elapsed = self.vec_start.unwrap_or(self.start).elapsed().as_micros() as f32;
                w_ratio
                    .max(total_elapsed / total_budget)
                    .max(vec_elapsed / vec_share)
            }
        }
    }

    pub fn finish(&self) -> AnytimeTelemetry {
        AnytimeTelemetry {
            sla_clipped: self.lex_clipped || self.vec_clipped,
            lex_clipped: self.lex_clipped,
            vec_clipped: self.vec_clipped,
            lex_work_units: self.lex_work,
            vec_work_units: self.vec_work,
            max_gamma_used: self.max_gamma_used,
            ef_base: self.ef_base,
            final_ef_eff: self.final_ef_eff,
            ef_contracted: self.ef_contracted,
            elapsed_us: self.start.elapsed().as_micros() as u64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wand_gamma_escalates_and_clips_deterministically() {
        let mut ctrl = AnytimeController::new(AnytimeConfig {
            mode: BudgetMode::WorkUnits {
                lex_budget: 100,
                vec_budget: 100,
            },
            check_interval: 10,
            wand_ramp_start: 0.70,
            wand_gamma_max: 1.35,
            hnsw_shrink_start: 0.40,
            hnsw_ef_floor: None,
            hard_cutoff_only: false,
        });
        ctrl.begin_lex();

        let mut saw_exact = false;
        let mut saw_escalated = false;
        let mut clipped_at = None;
        for step in 1..=120 {
            let (stop, gamma) = ctrl.step_lex();
            if step == 50 {
                assert!((gamma - 1.0).abs() < 1e-6);
                saw_exact = true;
            }
            if step == 80 {
                assert!(gamma > 1.0 && gamma < 1.35);
                saw_escalated = true;
            }
            if stop {
                clipped_at = Some(step);
                break;
            }
        }
        assert!(saw_exact);
        assert!(saw_escalated);
        assert_eq!(clipped_at, Some(100));
        let t = ctrl.finish();
        assert!(t.sla_clipped);
        assert!(t.lex_clipped);
        assert!(!t.vec_clipped);
    }

    #[test]
    fn hnsw_ef_shrinks_gracefully() {
        let mut ctrl = AnytimeController::new(AnytimeConfig {
            mode: BudgetMode::WorkUnits {
                lex_budget: 100,
                vec_budget: 100,
            },
            check_interval: 10,
            ..AnytimeConfig::default()
        });
        ctrl.begin_vec(64);
        let mut ef_at_30 = 0;
        let mut ef_at_70 = 0;
        let mut stopped = false;
        for step in 1..=100 {
            let (stop, ef) = ctrl.step_vec(10, 64);
            if step == 30 {
                ef_at_30 = ef;
            }
            if step == 70 {
                ef_at_70 = ef;
            }
            if stop {
                stopped = true;
                break;
            }
        }
        assert_eq!(ef_at_30, 64);
        assert!((10..64).contains(&ef_at_70));
        assert!(stopped);
        assert!(ctrl.finish().ef_contracted);
    }

    #[test]
    fn hnsw_ef_contracts_with_k100_ef200_and_hard_cutoff_stays_flat() {
        // Gate 6 P0-1 regression: K_cand=100, ef_base=200 with hnsw_ef_floor=Some(10)
        let mut smooth = AnytimeController::new(AnytimeConfig {
            mode: BudgetMode::WorkUnits {
                lex_budget: 100,
                vec_budget: 100,
            },
            check_interval: 10,
            hnsw_ef_floor: Some(10),
            hard_cutoff_only: false,
            ..AnytimeConfig::default()
        });
        smooth.begin_vec(200);
        let mut hard = AnytimeController::new(AnytimeConfig {
            mode: BudgetMode::WorkUnits {
                lex_budget: 100,
                vec_budget: 100,
            },
            check_interval: 10,
            hnsw_ef_floor: Some(10),
            hard_cutoff_only: true,
            ..AnytimeConfig::default()
        });
        hard.begin_vec(200);

        let mut smooth_at_70 = 0;
        let mut hard_at_70 = 0;
        for step in 1..=100 {
            let (_, es) = smooth.step_vec(100, 200);
            let (_, eh) = hard.step_vec(100, 200);
            if step == 70 {
                smooth_at_70 = es;
                hard_at_70 = eh;
            }
        }
        assert_eq!(smooth_at_70, 60);
        assert_eq!(hard_at_70, 200);
        assert!(smooth.finish().ef_contracted);
        assert!(!hard.finish().ef_contracted);
    }
}
