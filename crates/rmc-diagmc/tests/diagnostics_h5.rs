//! Per-chain diagnostics survive the HDF5 round trip: every dataset has its documented shape
//! and the stored moments are the in-memory ones.
#![cfg(feature = "hdf5")]

use std::sync::Arc;

use hdf5_pure::{AttrValue, File};
use rmc_diagmc::measure::MeasurementData;
use rmc_diagmc::{
    DiagConfig, DiagMeasurement, DiagnosticsAttrs, FrohlichModel, Model, diagnostics_h5,
    first_fit_bin, run_leg,
};

fn attrs(cfg: &DiagConfig, leg_start_cycle: Option<u64>) -> DiagnosticsAttrs {
    DiagnosticsAttrs {
        rank: 1,
        leg: 0,
        chain_offset: 3,
        leg_start_cycle,
        blocking_first_leg: 0,
        warmup_cycles: cfg.warmup_steps / cfg.steps_per_cycle,
        steps_per_cycle: cfg.steps_per_cycle,
        first_fit_bin: first_fit_bin(cfg.num_bins, cfg.max_tau, cfg.tau_fit) as u64,
        code: "test".to_string(),
    }
}

fn shape(file: &File, path: &str) -> Vec<u64> {
    file.dataset(path).unwrap().shape().unwrap()
}

#[test]
fn slotmap_leg_diagnostics_round_trip() {
    let cfg = DiagConfig {
        mu: -1.2,
        max_tau: 8.0,
        tau_fit: 4.0,
        num_bins: 32,
        chains: 3,
        max_steps: 4000,
        warmup_steps: 200,
        steps_per_cycle: 2,
        n_batches: 4,
        ..DiagConfig::default()
    };
    let model: Arc<dyn Model> = Arc::new(FrohlichModel::new(1.0));
    let leg = run_leg(model, cfg.clone(), 3, None, None).unwrap();
    let chains = leg.data.diagnostics();
    assert_eq!(chains.len(), 3);
    for (local, chain) in chains.iter().enumerate() {
        assert_eq!(chain.chain, 3 + local as u64);
        assert_eq!((chain.warmup_cycles, chain.measured_cycles), (100, 2000));
    }

    let file = File::from_bytes(diagnostics_h5(&leg.data, &attrs(&cfg, None)).unwrap()).unwrap();
    // 2100 cycles: last block index 8·11 + ⌊(2100 − 2048)·8 / 2048⌋ = 88; 2000 = 0b11111010000
    // measured cycles fill 11 blocking levels.
    let (c, t, k) = (3, 89, 11);
    assert_eq!(shape(&file, "chain"), [c]);
    assert_eq!(shape(&file, "cycles"), [c, 2]);
    assert_eq!(shape(&file, "trace/sums"), [c, t, 7]);
    assert_eq!(shape(&file, "trace/start"), [t]);
    assert_eq!(shape(&file, "blocking/n"), [c, k]);
    for name in ["sum", "first", "last"] {
        assert_eq!(shape(&file, &format!("blocking/{name}")), [c, k, 8]);
    }
    for name in ["outer", "lag"] {
        assert_eq!(shape(&file, &format!("blocking/{name}")), [c, k, 8, 8]);
    }

    assert_eq!(
        file.dataset("chain").unwrap().read_u64().unwrap(),
        [3, 4, 5]
    );
    assert_eq!(
        file.dataset("cycles").unwrap().read_u64().unwrap(),
        [100, 2000].repeat(3)
    );
    let sum = file.dataset("blocking/sum").unwrap().read_f64().unwrap();
    let n = file.dataset("blocking/n").unwrap().read_u64().unwrap();
    let lag = file.dataset("blocking/lag").unwrap().read_f64().unwrap();
    for (local, chain) in chains.iter().enumerate() {
        let level = &chain.blocking.levels()[0];
        assert_eq!(n[local * k as usize], 2000);
        assert_eq!(sum[local * k as usize * 8..][..8], level.sum[..]);
        assert_eq!(lag[local * k as usize * 64..][..64], level.lag[..]);
    }
    let trace = file.dataset("trace/sums").unwrap().read_f64().unwrap();
    assert_eq!(trace.iter().step_by(7).sum::<f64>(), 3.0 * 2100.0);
    let start = file.dataset("trace/start").unwrap().read_u64().unwrap();
    assert_eq!((start[0], start[8], start[88]), (0, 1, 2047));

    let root = file.root().attrs().unwrap();
    assert_eq!(root["chain_offset"], AttrValue::U64(3));
    assert_eq!(root["warmup_cycles"], AttrValue::U64(100));
    assert_eq!(root["first_fit_bin"], AttrValue::U64(16));
    assert_eq!(root["code"].as_str(), Some("test"));
    assert!(!root.contains_key("leg_start_cycle"));
    // Slotmap chains block the sub-counts too: 4 + 3 + one Fröhlich branch.
    let observables = &file.group("blocking").unwrap().attrs().unwrap()["observables"];
    assert!(
        format!("{observables:?}").contains("n_nu0"),
        "{observables:?}"
    );
    let fields = &file.group("trace").unwrap().attrs().unwrap()["fields"];
    assert!(format!("{fields:?}").contains("re_phase"), "{fields:?}");
}

/// A leg that stops inside warmup has no blocking level (and one that ran no cycle at all has no
/// trace block): zero-extent datasets must serialize and read back.
#[test]
fn warmup_only_and_empty_chains_serialize() {
    let cfg = DiagConfig {
        max_tau: 8.0,
        tau_fit: 4.0,
        num_bins: 32,
        ..DiagConfig::default()
    };
    let model: Arc<dyn Model> = Arc::new(FrohlichModel::new(1.0));
    let measurement =
        |chain| DiagMeasurement::new(model.clone(), 32, 4, 100, 8.0, 4.0).with_diagnostics(chain);

    let mut warm = measurement(0);
    for cycle in 0..5 {
        warm.measure_warmup_sample(cycle as f64, 1, num_complex::Complex64::new(1.0, 0.0), -1.0);
    }
    let data: MeasurementData = warm.into_output();
    let file = File::from_bytes(diagnostics_h5(&data, &attrs(&cfg, Some(40))).unwrap()).unwrap();
    assert_eq!(file.dataset("cycles").unwrap().read_u64().unwrap(), [5, 0]);
    assert_eq!(shape(&file, "blocking/outer"), [1, 0, 4, 4]);
    // Cycle 4 is the last: block index 8·2 + ⌊(5 − 4)·8 / 4⌋ = 18.
    assert_eq!(shape(&file, "trace/sums"), [1, 19, 7]);
    assert_eq!(
        file.root().attrs().unwrap()["leg_start_cycle"],
        AttrValue::U64(40)
    );

    let data = measurement(0).into_output();
    let file = File::from_bytes(diagnostics_h5(&data, &attrs(&cfg, None)).unwrap()).unwrap();
    assert_eq!(shape(&file, "trace/sums"), [1, 0, 7]);
    assert_eq!(shape(&file, "trace/start"), [0]);
}
