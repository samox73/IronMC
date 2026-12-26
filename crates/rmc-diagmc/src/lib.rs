//! Model-agnostic imaginary-time diagrammatic Monte Carlo.

#[cfg(feature = "hdf5")]
pub mod diagnostics_h5;
pub mod diagram;
pub mod measure;
pub mod model;
pub mod run;
pub mod updates;
pub mod weight;

#[cfg(feature = "hdf5")]
pub use diagnostics_h5::{DiagnosticsAttrs, diagnostics_h5};
pub use diagram::{Diagram, Vertex};
pub use measure::{
    BlockingState, ChainDiagnostics, DiagMeasurement, Estimate, GreenFunction, MeasurementData,
    Report, bare_fraction, blocking_observables, first_fit_bin, sub_counts, summarize,
};
pub use model::{FrohlichModel, Model};
pub use run::{DiagConfig, SHOW_PROGRESS, SlotmapLeg, run, run_leg, run_seeds};
pub use updates::{DiagUpdate, update_set, update_set_fixed_tau};
