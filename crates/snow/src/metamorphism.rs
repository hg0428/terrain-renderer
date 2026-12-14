//! Compaction, grain growth, melt loss and refrozen-crust formation.

use crate::analysis::SurfaceAnalysis;
use crate::grid::TerrainGrid;
use crate::ledger::MassLedger;
use crate::state::{ICE_DENSITY_KG_M3, SnowColumns};
use crate::weather::{MeltRefreezeEvent, SettleEvent};

/// Applies dry compaction and temperature-dependent grain growth. Mass is deliberately untouched:
/// settlement changes density and therefore depth, which is the central output contract.
pub fn apply_settlement(grid: &TerrainGrid, columns: &mut SnowColumns, event: &SettleEvent) {
    for index in 0..grid.len() {
        let mass = columns.mass_kg_m2[index];
        if mass <= 0.0 {
            continue;
        }
        let (density, grain) = settle_column(
            mass,
            columns.density_kg_m3[index],
            columns.grain_radius_m[index],
            columns.crust[index],
            event.days,
            event.temperature_c,
        );
        columns.density_kg_m3[index] = density;
        columns.grain_radius_m[index] = grain;
    }
}

/// Dry compaction and grain growth of one column over `days` at a snow temperature, returning
/// the new density and grain radius. Shared by the fine simulator and the coarse cook so both use
/// one compaction law.
pub(crate) fn settle_column(
    mass_kg_m2: f64,
    density_kg_m3: f64,
    grain_radius_m: f64,
    crust: f64,
    days: f64,
    temperature_c: f64,
) -> (f64, f64) {
    // A simple cold-snow compaction time scale. It is not a hidden random process: the same days
    // and temperature always produce the same exponential approach to the overburden target.
    let warm = ((temperature_c + 12.0) / 5.5).exp().clamp(0.25, 3.0);
    let tau_days = (34.0 / warm).max(3.0);
    let approach = 1.0 - (-days / tau_days).exp();
    let grain_approach = 1.0 - (-days / (tau_days * 1.7)).exp();
    let overburden = 1.0 - (-mass_kg_m2 / 260.0).exp();
    let target_density = (325.0 + 155.0 * overburden + 70.0 * crust).min(650.0);
    let density = (density_kg_m3 + (target_density - density_kg_m3) * approach)
        .clamp(20.0, ICE_DENSITY_KG_M3 - 1.0);
    let target_grain = 0.000_42 + 0.000_32 * overburden + 0.000_20 * crust;
    let grain =
        (grain_radius_m + (target_grain - grain_radius_m) * grain_approach).clamp(0.000_04, 0.008);
    (density, grain)
}

/// Applies a melt/refreeze period. `loss_fraction` of produced meltwater leaves the snow column;
/// the rest refreezes in place, increasing density, grain size and crust coverage.
pub fn apply_melt_refreeze(
    grid: &TerrainGrid,
    columns: &mut SnowColumns,
    event: &MeltRefreezeEvent,
    ledger: &mut MassLedger,
    partitions: &[u32],
) {
    let surface = SurfaceAnalysis::snow_surface(grid, columns);
    let mut zmin = f64::INFINITY;
    let mut zmax = f64::NEG_INFINITY;
    for &z in grid.heights() {
        zmin = zmin.min(f64::from(z));
        zmax = zmax.max(f64::from(z));
    }
    let zrange = (zmax - zmin).max(1.0);
    for index in 0..grid.len() {
        let mass = columns.mass_kg_m2[index];
        if mass <= 0.0 {
            continue;
        }
        // South-facing terrain in the northern hemisphere receives more melt energy. Elevation
        // offsets part of that with colder air. This is an energy modulation, not a blue/albedo hack.
        let slope = surface.slope_tan(index).max(1e-9);
        let south_facing = (surface.grad_y[index] / slope).clamp(0.0, 1.0);
        let elevation01 =
            ((f64::from(grid.height_at_index(index)) - zmin) / zrange).clamp(0.0, 1.0);
        let energy = (0.72 + 0.42 * south_facing) * (1.08 - 0.28 * elevation01);
        let produced = (event.melt_mass_kg_m2 * energy).min(mass);
        if produced <= 0.0 {
            continue;
        }
        let loss = produced * event.loss_fraction;
        let removed = columns.remove_mass(index, loss);
        debug_assert_eq!(removed, loss);
        ledger.record_melt_loss(partitions[index], removed);
        let remaining = columns.mass_kg_m2[index];
        if remaining <= 0.0 {
            continue;
        }
        // Refrozen water affects only the surface, so small melt events on deep columns produce a
        // partial coverage value rather than flipping the whole column to crust.
        let affected = ((produced - loss) / (remaining + produced - loss)).clamp(0.0, 1.0);
        let formation = (event.crust_strength * (0.25 + 0.75 * affected)).clamp(0.0, 1.0);
        let crust = columns.crust[index];
        columns.crust[index] = (crust + (1.0 - crust) * formation).clamp(0.0, 1.0);
        let density = columns.density_kg_m3[index];
        columns.density_kg_m3[index] =
            (density + (640.0 - density).max(0.0) * formation * 0.55).min(ICE_DENSITY_KG_M3 - 1.0);
        columns.grain_radius_m[index] = (columns.grain_radius_m[index]
            + event.grain_growth_m * formation)
            .clamp(0.000_04, 0.010);
    }
}
