//! Deterministic offline snow accumulation, redistribution, weathering and surface baking.
//!
//! This crate is the producer side of the shared terrain-surface contract. It owns connected-grid
//! snowfall, wind transport, gravitational redistribution, compaction, melt–refreeze history,
//! tracks and resolved microrelief. It does not redefine the renderer contract: final output maps
//! to `terrain::SnowState` as radial depth, bulk density, effective grain radius and crust coverage.
//!
//! Proposed extensions for later coordination, deliberately **not** baked as independent state now:
//! sub-cell ripple orientation/phase/amplitude for filtered normals, fractional snow coverage and
//! conditional covered-depth statistics for far-field aggregation, and a track mask/age channel for
//! very fine tracks below terrain-page resolution.

#![warn(missing_docs)]
// Row-major index loops are part of the deterministic fixed-order contract. Iterator-oriented
// rewrites do not improve that invariant and make multi-array donor indexing harder to audit.
#![allow(clippy::needless_range_loop)]
// Word-wise binary decoding is clearer with explicit chunk sizes than with array-chunk adapters.
#![allow(clippy::chunks_exact_to_as_chunks)]

mod analysis;
pub mod bake;
pub mod climate;
pub mod coarse;
pub mod diagnostics;
mod gravity;
pub mod grid;
pub mod io;
pub mod ledger;
mod metamorphism;
mod microrelief;
mod noise;
pub mod partition;
pub mod simulator;
mod snowfall;
pub mod state;
pub mod synthetic;
mod tracks;
mod transfer;
pub mod weather;
pub mod weather_gen;
mod wind;

pub use grid::{DEFAULT_RADIUS_M, GeoCrop, GeoFrame, GeoProjection, TerrainGrid};
pub use simulator::{SimulationResult, simulate};
pub use state::{SnowColumns, SnowGrid};
pub use tracks::TrackEventReport;
pub use weather::{WeatherEvent, WeatherScenario};
