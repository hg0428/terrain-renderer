//! Orographic snowfall deposition input.

use crate::analysis::SurfaceAnalysis;
use crate::grid::TerrainGrid;
use crate::ledger::MassLedger;
use crate::noise::fbm2;
use crate::state::SnowColumns;
use crate::weather::SnowfallEvent;

/// Applies spatially varying snowfall while preserving the event's area-mean water equivalent.
pub fn apply_snowfall(
    grid: &TerrainGrid,
    columns: &mut SnowColumns,
    event: &SnowfallEvent,
    ledger: &mut MassLedger,
    partitions: &[u32],
    seed: u64,
) {
    let analysis = SurfaceAnalysis::bare(grid);
    let (wind_x, wind_y) = {
        let angle = event.wind_direction_deg.to_radians();
        (angle.sin(), angle.cos())
    };
    let mut zmin = f64::INFINITY;
    let mut zmax = f64::NEG_INFINITY;
    for &z in grid.heights() {
        zmin = zmin.min(f64::from(z));
        zmax = zmax.max(f64::from(z));
    }
    let zrange = (zmax - zmin).max(1.0);
    let mut factors = vec![0.0; grid.len()];
    let mut mean = 0.0;
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let index = grid.index(x, y);
            let z01 = ((f64::from(grid.height_at_index(index)) - zmin) / zrange).clamp(0.0, 1.0);
            let along = analysis.windward_gradient(index, wind_x, wind_y);
            // Positive along-wind slope means forced ascent. Lee descent suppresses snowfall,
            // bounded so the precipitation field never becomes negative or a binary mask.
            let orographic = 1.0 + event.orographic_strength * (along * 2.4).clamp(-0.72, 1.15);
            let elevation = 0.78 + 0.44 * z01;
            let slope = analysis.slope_tan(index);
            let steep01 = ((slope - 0.52) / 0.55).clamp(0.0, 1.0);
            let stick = 1.0 - event.slope_stickiness * steep01 * steep01;
            let (px, py) = grid.cell_position(x, y);
            let n = fbm2(seed, px / 1_700.0, py / 1_700.0, 4, 2.03, 0.52);
            let noise = (1.0 - event.spatial_noise) + 2.0 * event.spatial_noise * n;
            let factor = (orographic * elevation * stick * noise).max(0.02);
            factors[index] = factor;
            mean += factor;
        }
    }
    mean /= grid.len() as f64;
    if mean <= 0.0 || !mean.is_finite() {
        mean = 1.0;
    }
    for index in 0..grid.len() {
        let mass = event.water_equivalent_kg_m2 * factors[index] / mean;
        if mass <= 0.0 {
            continue;
        }
        columns.add_mass(
            index,
            mass,
            event.fresh_density_kg_m3,
            event.fresh_grain_radius_m,
            0.0,
        );
        ledger.record_snowfall(partitions[index], mass);
    }
}
