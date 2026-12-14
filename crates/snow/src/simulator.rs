//! Ordered deterministic weather-history execution.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::gravity::apply_gravity;
use crate::ledger::{MassBudgetReport, MassLedger};
use crate::metamorphism::{apply_melt_refreeze, apply_settlement};
use crate::microrelief::apply_ripples;
use crate::partition::PartitionMap;
use crate::snowfall::apply_snowfall;
use crate::state::SnowColumns;
use crate::tracks::{TrackEventReport, apply_tracks};
use crate::weather::{WeatherEvent, WeatherScenario};
use crate::wind::apply_wind;
use crate::{grid::TerrainGrid, noise::splitmix64};

/// Wall-clock timing for one formation event. Timings are diagnostics only; no simulation branch
/// depends on them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventTiming {
    /// Zero-based scenario event index.
    pub event_index: usize,
    /// Event type and snapshot name where present.
    pub label: String,
    /// Elapsed milliseconds on the machine that ran the cook.
    pub milliseconds: f64,
}

/// Complete simulation result. Snapshots share the same grid and mass/depth semantics as final snow.
#[derive(Debug)]
pub struct SimulationResult {
    /// Final mutable-precision columns.
    pub columns: SnowColumns,
    /// Named snapshots in scenario order.
    pub snapshots: Vec<(String, SnowColumns)>,
    /// Measured mass budget over the requested diagnostic partitions.
    pub mass_budget: MassBudgetReport,
    /// Deterministic track placement/impression measurements in scenario order.
    pub track_reports: Vec<TrackEventReport>,
    /// Per-event wall-clock timings.
    pub timings: Vec<EventTiming>,
    /// Simulation-grid cells.
    pub cell_count: usize,
    /// Peak approximate host memory of the principal column arrays, bytes. This is a structural
    /// lower bound measured from array capacities, not a total process RSS claim.
    pub column_bytes: usize,
}

/// Runs a complete scenario on one connected terrain grid.
///
/// Every mutable process uses fixed index order. Wind trajectory integration may use worker
/// threads, but only for independent read-only integration; all deposits are then applied in exact
/// row-major donor order. The unit tests compare multiple worker counts bit-for-bit against the
/// one-worker schedule.
pub fn simulate(
    grid: &TerrainGrid,
    scenario: &WeatherScenario,
    partition_map: &PartitionMap,
) -> Result<SimulationResult, String> {
    scenario.validate()?;
    if partition_map.indices.len() != grid.len() {
        return Err(format!(
            "partition map has {} entries for {} terrain cells",
            partition_map.indices.len(),
            grid.len()
        ));
    }
    let mut columns = SnowColumns::empty(grid.len());
    let mut ledger = MassLedger::new(partition_map.names.len(), grid.cell_area());
    ledger.capture_initial(&columns, &partition_map.indices);
    let mut snapshots = Vec::new();
    let mut track_reports = Vec::new();
    let mut timings = Vec::new();

    for (event_index, event) in scenario.events.iter().enumerate() {
        let started = Instant::now();
        let label = match event {
            WeatherEvent::Snowfall(e) => {
                apply_snowfall(
                    grid,
                    &mut columns,
                    e,
                    &mut ledger,
                    &partition_map.indices,
                    splitmix64(scenario.seed ^ event_index as u64),
                );
                "snowfall".to_string()
            }
            WeatherEvent::Wind(e) => {
                apply_wind(grid, &mut columns, e, &mut ledger, &partition_map.indices)?;
                format!("wind-{:.1}deg", e.direction_deg)
            }
            WeatherEvent::Gravity(e) => {
                apply_gravity(grid, &mut columns, e, &mut ledger, &partition_map.indices);
                "gravity".to_string()
            }
            WeatherEvent::Settle(e) => {
                apply_settlement(grid, &mut columns, e);
                "settle".to_string()
            }
            WeatherEvent::MeltRefreeze(e) => {
                apply_melt_refreeze(grid, &mut columns, e, &mut ledger, &partition_map.indices);
                "melt-refreeze".to_string()
            }
            WeatherEvent::Tracks(e) => {
                track_reports.push(apply_tracks(
                    grid,
                    &mut columns,
                    e,
                    &mut ledger,
                    &partition_map.indices,
                    splitmix64(scenario.seed ^ (10_000 + event_index) as u64),
                ));
                "tracks".to_string()
            }
            WeatherEvent::Ripples(e) => {
                apply_ripples(
                    grid,
                    &mut columns,
                    e,
                    &mut ledger,
                    &partition_map.indices,
                    splitmix64(scenario.seed ^ (20_000 + event_index) as u64),
                )?;
                "ripples".to_string()
            }
            WeatherEvent::Snapshot { name } => {
                columns.validate().map_err(|(index, reason)| {
                    format!("snapshot {name}, column {index}: {reason}")
                })?;
                snapshots.push((name.clone(), columns.clone()));
                format!("snapshot-{name}")
            }
        };
        timings.push(EventTiming {
            event_index,
            label,
            milliseconds: started.elapsed().as_secs_f64() * 1000.0,
        });
    }
    columns
        .validate()
        .map_err(|(index, reason)| format!("final column {index}: {reason}"))?;
    let mass_budget = ledger.finalize(&columns, &partition_map.indices, &partition_map.names);
    let column_bytes = (columns.mass_kg_m2.capacity()
        + columns.density_kg_m3.capacity()
        + columns.grain_radius_m.capacity()
        + columns.crust.capacity())
        * size_of::<f64>();
    Ok(SimulationResult {
        columns,
        snapshots,
        mass_budget,
        track_reports,
        timings,
        cell_count: grid.len(),
        column_bytes,
    })
}
