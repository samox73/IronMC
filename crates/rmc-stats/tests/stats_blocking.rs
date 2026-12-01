use rmc_core::Merge;
use rmc_core::random::{ChainId, RngExt, SeedSource};
use rmc_stats::{Blocking, BlockingLevel, LogTrace};

/// Flyvbjerg–Petersen estimate `σ̂² / (n − 1)` of the squared error of the mean, component 0.
fn error_squared(level: &BlockingLevel) -> f64 {
    let n = level.n as f64;
    (level.outer[0] / n - (level.sum[0] / n).powi(2)) / (n - 1.0)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1.0e-12 * a.abs().max(b.abs()).max(1.0)
}

#[test]
fn projection_of_multivariate_moments_matches_scalar_blocking() {
    let mut rng = SeedSource::new(3).rng_for(ChainId(0));
    let mut joint = Blocking::new(2).unwrap();
    let mut projected = Blocking::new(1).unwrap();
    // Not a power of two: exercises unpaired values at several levels.
    for _ in 0..1000 {
        let (x, y) = (rng.random::<f64>(), rng.random::<f64>());
        joint.push(&[x, y]);
        projected.push(&[x - 2.0 * y]);
    }
    let w = [1.0, -2.0];
    let vector = |v: &[f64]| w[0] * v[0] + w[1] * v[1];
    let matrix = |m: &[f64]| {
        w[0] * w[0] * m[0] + w[0] * w[1] * m[1] + w[1] * w[0] * m[2] + w[1] * w[1] * m[3]
    };
    assert_eq!(joint.levels().len(), projected.levels().len());
    assert_eq!(joint.levels().len(), 10);
    for (level, scalar) in joint.levels().iter().zip(projected.levels()) {
        assert_eq!(level.n, scalar.n);
        assert!(close(vector(&level.sum), scalar.sum[0]));
        assert!(close(matrix(&level.outer), scalar.outer[0]));
        assert!(close(matrix(&level.lag), scalar.lag[0]));
        assert!(close(vector(&level.first), scalar.first[0]));
        assert!(close(vector(&level.last), scalar.last[0]));
    }
}

#[test]
fn ar1_blocking_plateau_recovers_integrated_autocorrelation_time() {
    let (rho, n) = (0.9, 1_u64 << 20);
    let mut rng = SeedSource::new(11).rng_for(ChainId(0));
    let mut blocking = Blocking::new(1).unwrap();
    let mut x = 0.0;
    for _ in 0..n {
        x = rho * x + rng.random::<f64>() - 0.5;
        blocking.push(&[x]);
    }
    let levels = blocking.levels();
    assert_eq!(levels.len(), 21);
    // Var(x) = Var(η) / (1 − ρ²) with Var(η) = 1/12; 2 τ_int = (1 + ρ) / (1 − ρ) = 19.
    let variance = 1.0 / 12.0 / (1.0 - rho * rho);
    let naive = variance / n as f64;
    let level0 = error_squared(&levels[0]);
    assert!(
        (level0 / naive - 1.0).abs() < 0.1,
        "level 0: {level0} vs {naive}"
    );
    // Blocks of 2^9 samples (≫ τ_int) with 2^11 block means.
    let plateau = error_squared(&levels[9]);
    assert!(
        (plateau / (19.0 * naive) - 1.0).abs() < 0.1,
        "plateau: {plateau} vs {}",
        19.0 * naive
    );
}

#[test]
fn iid_blocking_levels_agree_within_their_own_error() {
    let mut rng = SeedSource::new(5).rng_for(ChainId(0));
    let mut blocking = Blocking::new(1).unwrap();
    for _ in 0..1 << 16 {
        blocking.push(&[rng.random::<f64>()]);
    }
    let levels = blocking.levels();
    let level0 = error_squared(&levels[0]);
    for level in levels.iter().filter(|level| level.n >= 64) {
        // Relative error of a variance estimate from n values: √(2 / (n − 1)).
        let tolerance = 5.0 * (2.0 / (level.n - 1) as f64).sqrt();
        let ratio = error_squared(level) / level0;
        assert!(
            (ratio - 1.0).abs() < tolerance,
            "n = {}: ratio {ratio}",
            level.n
        );
    }
}

#[test]
fn merge_adds_moments_and_drops_unpaired_values() {
    let mut left = Blocking::new(1).unwrap();
    let mut right = Blocking::new(1).unwrap();
    for value in [1.0, 2.0, 3.0] {
        left.push(&[value]);
    }
    for value in [4.0, 5.0] {
        right.push(&[value]);
    }
    let mut merged = left.merge(right);
    let counts: Vec<_> = merged.levels().iter().map(|level| level.n).collect();
    assert_eq!(counts, vec![5, 2]);
    assert_eq!(merged.levels()[0].sum, vec![15.0]);
    // 1·2 + 2·3 from the left, 4·5 from the right; no 3·4 across the boundary.
    assert_eq!(merged.levels()[0].lag, vec![28.0]);
    assert_eq!(merged.levels()[0].first, vec![1.0]);
    assert_eq!(merged.levels()[0].last, vec![5.0]);
    // The left operand's unpaired 3 is gone: the next value starts a new pair.
    merged.push(&[6.0]);
    assert_eq!(merged.levels()[1].n, 2);
}

#[test]
fn log_trace_blocks_are_contiguous_and_consistent() {
    let cycles = 1_u64 << 22;
    let mut nonempty: Vec<usize> = (0..cycles).map(LogTrace::block_index).collect();
    assert!(
        nonempty.is_sorted(),
        "block index must not decrease with the cycle"
    );
    nonempty.dedup();
    for &index in nonempty.iter().filter(|&&index| index < 200) {
        let start = LogTrace::block_start(index);
        assert_eq!(LogTrace::block_index(start), index);
        if start > 0 {
            assert!(LogTrace::block_index(start - 1) < index);
        }
    }
    // Exact powers of two open a new octave.
    assert_eq!(LogTrace::block_index((1 << 20) - 1), 20 * 8);
    assert_eq!(LogTrace::block_index((1 << 20) - 2), 20 * 8 - 1);
}

#[test]
fn log_trace_sums_account_for_every_cycle() {
    let mut trace = LogTrace::new(2).unwrap();
    let cycles = 12_345_u64;
    for cycle in 0..cycles {
        trace.add(cycle, &[1.0, cycle as f64]);
    }
    let count: f64 = trace.sums().iter().step_by(2).sum();
    let total: f64 = trace.sums().iter().skip(1).step_by(2).sum();
    assert_eq!(count, cycles as f64);
    assert_eq!(total, (cycles * (cycles - 1) / 2) as f64);
    assert_eq!(
        trace.sums().len(),
        2 * (LogTrace::block_index(cycles - 1) + 1)
    );
}
