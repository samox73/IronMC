use std::sync::Arc;

use nalgebra::Vector3;
use num_complex::Complex64;
use rand::{Rng, RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use rmc_diagmc::weight::{self, WeightRatio};
use rmc_diagmc::{DiagConfig, Diagram, FrohlichModel, Model, run};

struct ComplexModel;

impl Model for ComplexModel {
    fn n_branches(&self) -> usize {
        1
    }

    fn electron_energy(&self, k: Vector3<f64>) -> f64 {
        k.norm_squared() / 2.0
    }

    fn phonon_energy(&self, q: Vector3<f64>, _nu: usize) -> f64 {
        0.8 + 0.1 * q[0].abs()
    }

    fn vertex(&self, k: Vector3<f64>, q: Vector3<f64>, _nu: usize) -> Complex64 {
        Complex64::from_polar(1.0 + 0.1 * q.norm_squared(), k[0] + q[1])
    }

    fn propose_phonon(&self, _rng: &mut dyn Rng) -> (Vector3<f64>, usize, f64) {
        (Vector3::new(0.2, 0.1, -0.1), 0, 1.0)
    }

    fn propose_phonon_pdf(&self, _q: Vector3<f64>, nu: usize) -> f64 {
        f64::from(nu == 0)
    }
}

#[derive(Clone, Copy)]
struct HolsteinFlatModel {
    n: usize,
    gamma: f64,
}

impl Model for HolsteinFlatModel {
    fn n_branches(&self) -> usize {
        1
    }

    fn electron_energy(&self, _k: Vector3<f64>) -> f64 {
        0.0
    }

    fn phonon_energy(&self, _q: Vector3<f64>, _nu: usize) -> f64 {
        1.0
    }

    fn vertex(&self, _k: Vector3<f64>, _q: Vector3<f64>, _nu: usize) -> Complex64 {
        Complex64::new(self.gamma, 0.0)
    }

    fn propose_phonon(&self, rng: &mut dyn Rng) -> (Vector3<f64>, usize, f64) {
        let index = rng.random_range(0..self.n.pow(3));
        let q = Vector3::new(
            (index / self.n.pow(2)) as f64 / self.n as f64,
            (index / self.n % self.n) as f64 / self.n as f64,
            (index % self.n) as f64 / self.n as f64,
        );
        (q, 0, self.propose_phonon_pdf(q, 0))
    }

    fn propose_phonon_pdf(&self, _q: Vector3<f64>, nu: usize) -> f64 {
        if nu == 0 { 1.0 / self.n.pow(3) as f64 } else { 0.0 }
    }

    fn log_momentum_measure(&self) -> f64 {
        (self.n.pow(3) as f64).ln()
    }
}

fn close_complex(a: Complex64, b: Complex64) {
    assert!((a - b).norm() < 1.0e-10, "{a} != {b}");
}

#[test]
fn incremental_bookkeeping_matches_full_weight_after_random_moves() {
    let model = ComplexModel;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(17);
    let mut diagram = Diagram::new(-1.0, Vector3::new(0.1, 0.0, 0.0), 8.0, 0, 8);
    let mut tracked_modulus = weight::weight_modulus(&diagram, &model);
    let mut tracked_phase = weight::phase(&diagram, &model);

    for _ in 0..200 {
        let before = diagram.clone();
        let ratio: WeightRatio =
            if (diagram.order == 0 || rng.random_bool(0.6)) && diagram.order < 8 {
                let mut times = [
                    rng.random_range(0.01..diagram.tau()),
                    rng.random_range(0.01..diagram.tau()),
                ];
                times.sort_by(f64::total_cmp);
                if times[0] == times[1] {
                    continue;
                }
                let q = Vector3::new(
                    rng.random_range(-0.5..0.5),
                    rng.random_range(-0.5..0.5),
                    0.2,
                );
                diagram.insert_arc(times[0], times[1], q, 0);
                weight::add_phonon_ratio(&before, &diagram, &model)
            } else {
                let arcs = diagram.arc_keys();
                let (left, right) = arcs[rng.random_range(0..arcs.len())];
                diagram.remove_arc(left, right);
                weight::remove_phonon_ratio(&before, &diagram, &model)
            };
        tracked_modulus *= ratio.modulus;
        tracked_phase *= ratio.phase;
        let exact_modulus = weight::weight_modulus(&diagram, &model);
        let scale = exact_modulus.abs().max(1.0);
        assert!((tracked_modulus - exact_modulus).abs() < 1.0e-10 * scale);
        close_complex(tracked_phase, weight::phase(&diagram, &model));
    }
}

#[test]
fn frohlich_run_is_exactly_sign_free() {
    let cfg = DiagConfig {
        mu: -1.2,
        max_tau: 8.0,
        tau_fit: 4.0,
        num_bins: 32,
        chains: 2,
        max_steps: 40_000,
        warmup_steps: 5_000,
        steps_per_cycle: 2,
        n_batches: 4,
        ..DiagConfig::default()
    };
    let report = run(Arc::new(FrohlichModel::new(1.0)), cfg).unwrap();
    assert_eq!(report.sign.mean, 1.0);
    assert_eq!(report.sign.stderr, 0.0);
}

#[test]
#[ignore = "statistical A1/A2 correctness run"]
fn holstein_flat_energy_is_grid_independent() {
    let target = -0.36;
    let base = DiagConfig {
        mu: -0.6,
        max_tau: 20.0,
        tau_fit: 10.0,
        num_bins: 40,
        chains: 4,
        max_steps: 1_000_000,
        warmup_steps: 100_000,
        steps_per_cycle: 5,
        n_batches: 20,
        ..DiagConfig::default()
    };
    let model = Arc::new(HolsteinFlatModel { n: 4, gamma: 0.6 });

    let report = run(model.clone(), base.clone()).unwrap();
    assert_within_3sigma("fit", report.e0.unwrap(), target);
    assert_within_3sigma("thermo", report.e0_thermo, target);

    let report = run(
        model,
        DiagConfig {
            fixed_tau: true,
            ..base
        },
    )
    .unwrap();
    assert!(report.e0.is_none());
    assert_within_3sigma("fixed-tau thermo", report.e0_thermo, target);
    // Atomic limit: Z = exp(−γ²/ω²), exactly.
    assert_within_3sigma("fixed-tau Z", report.z.unwrap(), (-0.36_f64).exp());
}

/// Holstein with a deliberately wrong, q-dependent estimate of |g|² = 0.36.
struct BadEstimate(HolsteinFlatModel);

impl Model for BadEstimate {
    fn n_branches(&self) -> usize {
        1
    }
    fn electron_energy(&self, k: Vector3<f64>) -> f64 {
        self.0.electron_energy(k)
    }
    fn phonon_energy(&self, q: Vector3<f64>, nu: usize) -> f64 {
        self.0.phonon_energy(q, nu)
    }
    fn vertex(&self, k: Vector3<f64>, q: Vector3<f64>, nu: usize) -> Complex64 {
        self.0.vertex(k, q, nu)
    }
    fn propose_phonon(&self, rng: &mut dyn Rng) -> (Vector3<f64>, usize, f64) {
        self.0.propose_phonon(rng)
    }
    fn propose_phonon_pdf(&self, q: Vector3<f64>, nu: usize) -> f64 {
        self.0.propose_phonon_pdf(q, nu)
    }
    fn log_momentum_measure(&self) -> f64 {
        self.0.log_momentum_measure()
    }
    fn arc_weight_estimate(&self, q: Vector3<f64>, _nu: usize) -> Option<f64> {
        Some(0.05 + 2.0 * q[0])
    }
}

#[test]
#[ignore = "statistical correctness run"]
fn delayed_acceptance_keeps_the_exact_energy() {
    let config = DiagConfig {
        mu: -0.6,
        max_tau: 20.0,
        tau_fit: 10.0,
        num_bins: 40,
        chains: 4,
        max_steps: 1_000_000,
        warmup_steps: 100_000,
        steps_per_cycle: 5,
        n_batches: 20,
        ..DiagConfig::default()
    };
    let model = Arc::new(BadEstimate(HolsteinFlatModel { n: 4, gamma: 0.6 }));
    let report = run(model.clone(), config.clone()).unwrap();
    assert_within_3sigma("fit", report.e0.unwrap(), -0.36);
    assert_within_3sigma("thermo", report.e0_thermo, -0.36);
    let report = run(
        model,
        DiagConfig {
            fixed_tau: true,
            ..config
        },
    )
    .unwrap();
    assert_within_3sigma("fixed-tau thermo", report.e0_thermo, -0.36);
}

fn assert_within_3sigma(name: &str, estimate: rmc_diagmc::Estimate, target: f64) {
    eprintln!("{name}: {} +/- {}", estimate.mean, estimate.stderr);
    assert!(
        (estimate.mean - target).abs() <= 3.0 * estimate.stderr,
        "{name}: {estimate:?}, target={target}"
    );
}

#[test]
#[ignore = "10M-step statistical correctness run; run explicitly in release mode"]
fn frohlich_mishchenko_stage_zero() {
    // Energy: perturbation theory, −(α + 0.0159196·α² + 0.000806·α³).
    // Z and its error from the self-energy, computed with `rmc-frohlich`: another
    // estimator in another code (12 chains of 6e7 steps).
    for (alpha, target, z_sigma) in [
        (1.0, -1.0167, (0.59247, 0.00085)),
        (2.0, -2.0701, (0.3274, 0.0029)),
    ] {
        let cfg = DiagConfig {
            mu: target - 0.2,
            max_steps: 10_000_000,
            warmup_steps: 1_000_000,
            ..DiagConfig::default()
        };
        let report = run(Arc::new(FrohlichModel::new(alpha)), cfg.clone()).unwrap();
        let e0 = report.e0.unwrap();
        eprintln!("alpha={alpha}: E0={} +/- {}", e0.mean, e0.stderr);
        assert!((e0.mean - target).abs() <= 3.0 * e0.stderr);
        assert!((report.e0_thermo.mean - target).abs() <= 3.0 * report.e0_thermo.stderr);

        let fixed = run(
            Arc::new(FrohlichModel::new(alpha)),
            DiagConfig {
                fixed_tau: true,
                max_tau: 30.0,
                tau_fit: 15.0,
                ..cfg
            },
        )
        .unwrap();
        eprintln!(
            "alpha={alpha}: E_thermo={} +/- {}",
            fixed.e0_thermo.mean, fixed.e0_thermo.stderr
        );
        assert!((fixed.e0_thermo.mean - target).abs() <= 3.0 * fixed.e0_thermo.stderr);
        let z = fixed.z.unwrap();
        eprintln!(
            "alpha={alpha}: Z={} +/- {}, from the self-energy {z_sigma:?}",
            z.mean, z.stderr
        );
        assert!((z.mean - z_sigma.0).abs() <= 3.0 * z.stderr.hypot(z_sigma.1));
        assert_eq!(report.sign.mean, 1.0);
    }
}

/// Stated error bars must reproduce the seed-to-seed scatter of the means. `summarize` jackknifes
/// all batches of all chains as if independent; this is the check that they are.
#[test]
#[ignore = "8-seed calibration run; run explicitly in release mode"]
fn error_bars_match_seed_scatter() {
    use rmc_diagmc::run_seeds;
    use rmc_stats::ErrorBarCalibration;

    let reports = run_seeds(
        Arc::new(FrohlichModel::new(1.0)),
        &stage_zero_fixed_tau_config(10_000_000),
        8,
    )
    .unwrap();
    for (name, pick) in [
        (
            "e0_thermo",
            (|r| r.e0_thermo) as fn(&rmc_diagmc::Report) -> rmc_diagmc::Estimate,
        ),
        ("sign", |r| r.sign),
        ("mean_order", |r| r.mean_order),
        ("z", |r| r.z.unwrap()),
    ] {
        let calibration = ErrorBarCalibration::from_estimates(reports.iter().map(|r| {
            let e = pick(r);
            (e.mean, e.stderr)
        }));
        eprintln!("{name}: {calibration:?}, ratio {:.3}", calibration.ratio());
        // The Fröhlich sign is exactly 1 in every run: 0/0, nothing to calibrate.
        let exact = calibration.empirical_std == 0.0 && calibration.mean_stderr == 0.0;
        assert!(
            exact || (0.6..=1.6).contains(&calibration.ratio()),
            "{name}: {calibration:?}"
        );
    }
}

/// The fixed-τ variant of `frohlich_mishchenko_stage_zero` at α = 1.
pub fn stage_zero_fixed_tau_config(max_steps: u64) -> DiagConfig {
    DiagConfig {
        mu: -1.013 - 0.2,
        max_steps,
        warmup_steps: 1_000_000,
        fixed_tau: true,
        max_tau: 30.0,
        tau_fit: 15.0,
        ..DiagConfig::default()
    }
}

#[test]
#[ignore = "10M-step thermodynamic-estimator curve"]
fn frohlich_alpha_two_energy_curve_flattens() {
    let cfg = DiagConfig {
        mu: -2.3,
        max_tau: 30.0,
        tau_fit: 10.0,
        max_steps: 10_000_000,
        warmup_steps: 1_000_000,
        ..DiagConfig::default()
    };
    let report = run(Arc::new(FrohlichModel::new(2.0)), cfg).unwrap();
    let green = report.green.as_ref().unwrap();
    for (&tau, energy) in green.tau.iter().zip(report.green_energy.as_ref().unwrap()) {
        eprintln!("tau={tau:.3} E={} +/- {}", energy.mean, energy.stderr);
    }
    let e0 = report.e0.unwrap();
    let error = (e0.stderr.powi(2) + report.e0_thermo.stderr.powi(2)).sqrt();
    assert!((e0.mean - report.e0_thermo.mean).abs() <= 3.0 * error);
}

#[test]
fn zero_chains_auto_sizes_to_the_thread_pool() {
    let model: Arc<dyn Model> = Arc::new(FrohlichModel::new(1.0));
    let cfg = DiagConfig {
        chains: 0,
        max_steps: 20_000,
        warmup_steps: 2_000,
        max_tau: 10.0,
        tau_fit: 5.0,
        ..DiagConfig::default()
    };
    let report = run(model, cfg).expect("chains = 0 must auto-size, not fail validation");
    assert!(report.e0.unwrap().mean.is_finite());
    assert!((report.sign.mean - 1.0).abs() < 1.0e-12);
}

#[test]
fn old_config_without_end_time_margin_parses_with_default() {
    let json = serde_json::to_value(DiagConfig::default()).unwrap();
    let mut map = json;
    map.as_object_mut().unwrap().remove("end_time_margin_secs");
    let cfg: DiagConfig = serde_json::from_value(map).unwrap();
    assert_eq!(cfg.end_time_margin_secs, 60.0);
}
