//! HDF5 serialization of per-chain [`ChainDiagnostics`](crate::ChainDiagnostics).
//!
//! Layout (`C` chains with diagnostics, `T` trace blocks, `K` blocking levels; shorter chains
//! are zero-padded to the longest):
//!
//! | Dataset | Type, shape | Content |
//! |---|---|---|
//! | `chain` | u64 `(C,)` | global chain id |
//! | `cycles` | u64 `(C, 2)` | warmup cycles, measured cycles |
//! | `trace/sums` | f64 `(C, T, 7)` | block sums of `TRACE_FIELDS` over all cycles |
//! | `trace/start` | u64 `(T,)` | first cycle of each trace block |
//! | `blocking/n` | u64 `(C, K)` | values per blocking level |
//! | `blocking/{sum,first,last}` | f64 `(C, K, D)` | per level: `Σx`, first, last value |
//! | `blocking/{outer,lag}` | f64 `(C, K, D, D)` | per level: `Σ x xᵀ`, `Σ x_i x_{i+1}ᵀ` |
//!
//! `D` is the blocking dimension, its components named by the `blocking` group's `observables`
//! attribute ([`blocking_observables`](crate::blocking_observables)): 4, or more for chains
//! that also block the sub-counts.
//!
//! `blocking/*` covers legs `blocking_first_leg..=leg` (a root attribute; files written before
//! it existed cover their own leg only); everything else covers the file's own leg.
//!
//! [`DiagnosticsAttrs`] become root attributes. Only compact group storage is written, so no
//! group may get more than 8 children: add a group rather than a ninth dataset.

use hdf5_pure::{AttrValue, FileBuilder};
use rmc_core::{Result, RmcError};
use rmc_stats::{LogTrace, TRACE_BLOCKS_PER_OCTAVE};

use crate::measure::{BLOCKING_OBSERVABLES, MeasurementData, TRACE_FIELDS, blocking_observables};

/// Root attributes of a diagnostics file: where its chains sit in the run.
#[derive(Clone, Debug)]
pub struct DiagnosticsAttrs {
    pub rank: u64,
    pub leg: u64,
    pub chain_offset: u64,
    /// Run-global cycle at which this leg started; the attribute is omitted when unknown.
    pub leg_start_cycle: Option<u64>,
    /// Leg in which the blocking accumulators were started: `leg` unless they were continued
    /// from earlier legs, in which case `blocking/*` covers legs `blocking_first_leg..=leg`.
    pub blocking_first_leg: u64,
    /// Configured warmup length of the whole run, in cycles.
    pub warmup_cycles: u64,
    pub steps_per_cycle: u64,
    pub first_fit_bin: u64,
    /// Build provenance of the producing binary.
    pub code: String,
}

/// Serialize `data.diagnostics()` to the bytes of one HDF5 file. Never touches the filesystem:
/// naming and (atomic) writing are the caller's business.
pub fn diagnostics_h5(data: &MeasurementData, attrs: &DiagnosticsAttrs) -> Result<Vec<u8>> {
    let chains = data.diagnostics();
    // All chains of a run record the same observables.
    let dim = chains
        .first()
        .map_or(BLOCKING_OBSERVABLES.len(), |chain| chain.blocking.dim());
    let fields = TRACE_FIELDS.len();
    let blocks = chains
        .iter()
        .map(|chain| chain.trace.sums().len() / fields)
        .max()
        .unwrap_or(0);
    let levels = chains
        .iter()
        .map(|chain| chain.blocking.levels().len())
        .max()
        .unwrap_or(0);

    let (mut ids, mut cycles, mut trace, mut n) = (vec![], vec![], vec![], vec![]);
    let (mut sum, mut first, mut last, mut outer, mut lag) =
        (vec![], vec![], vec![], vec![], vec![]);
    for chain in chains {
        ids.push(chain.chain);
        cycles.extend([chain.warmup_cycles, chain.measured_cycles]);
        trace.extend_from_slice(chain.trace.sums());
        trace.resize(ids.len() * blocks * fields, 0.0);
        for level in chain.blocking.levels() {
            n.push(level.n);
            sum.extend_from_slice(&level.sum);
            first.extend_from_slice(&level.first);
            last.extend_from_slice(&level.last);
            outer.extend_from_slice(&level.outer);
            lag.extend_from_slice(&level.lag);
        }
        n.resize(ids.len() * levels, 0);
        for vector in [&mut sum, &mut first, &mut last] {
            vector.resize(ids.len() * levels * dim, 0.0);
        }
        for matrix in [&mut outer, &mut lag] {
            matrix.resize(ids.len() * levels * dim * dim, 0.0);
        }
    }
    let start: Vec<u64> = (0..blocks).map(LogTrace::block_start).collect();
    let (c, t, k) = (ids.len() as u64, blocks as u64, levels as u64);
    let (f, d) = (fields as u64, dim as u64);
    let names =
        |names: &[&str]| AttrValue::StringArray(names.iter().map(|s| s.to_string()).collect());

    let mut file = FileBuilder::new();
    file.create_dataset("chain").with_u64_data(&ids);
    file.create_dataset("cycles")
        .with_u64_data(&cycles)
        .with_shape(&[c, 2]);

    let mut group = file.create_group("trace");
    group
        .create_dataset("sums")
        .with_f64_data(&trace)
        .with_shape(&[c, t, f]);
    group.create_dataset("start").with_u64_data(&start);
    group.set_attr("fields", names(&TRACE_FIELDS));
    group.set_attr(
        "blocks_per_octave",
        AttrValue::U64(TRACE_BLOCKS_PER_OCTAVE as u64),
    );
    file.add_group(group.finish());

    let mut group = file.create_group("blocking");
    group
        .create_dataset("n")
        .with_u64_data(&n)
        .with_shape(&[c, k]);
    group
        .create_dataset("sum")
        .with_f64_data(&sum)
        .with_shape(&[c, k, d]);
    group
        .create_dataset("first")
        .with_f64_data(&first)
        .with_shape(&[c, k, d]);
    group
        .create_dataset("last")
        .with_f64_data(&last)
        .with_shape(&[c, k, d]);
    group
        .create_dataset("outer")
        .with_f64_data(&outer)
        .with_shape(&[c, k, d, d]);
    group
        .create_dataset("lag")
        .with_f64_data(&lag)
        .with_shape(&[c, k, d, d]);
    group.set_attr(
        "observables",
        AttrValue::StringArray(blocking_observables(dim)),
    );
    file.add_group(group.finish());

    file.set_attr("rank", AttrValue::U64(attrs.rank));
    file.set_attr("leg", AttrValue::U64(attrs.leg));
    file.set_attr("chain_offset", AttrValue::U64(attrs.chain_offset));
    if let Some(cycle) = attrs.leg_start_cycle {
        file.set_attr("leg_start_cycle", AttrValue::U64(cycle));
    }
    file.set_attr(
        "blocking_first_leg",
        AttrValue::U64(attrs.blocking_first_leg),
    );
    file.set_attr("warmup_cycles", AttrValue::U64(attrs.warmup_cycles));
    file.set_attr("steps_per_cycle", AttrValue::U64(attrs.steps_per_cycle));
    file.set_attr("first_fit_bin", AttrValue::U64(attrs.first_fit_bin));
    file.set_attr("code", AttrValue::String(attrs.code.clone()));
    file.finish()
        .map_err(|error| RmcError::Message(format!("diagnostics HDF5: {error}")))
}
