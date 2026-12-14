//! Resolved wind-ripple and sastrugi microrelief.
//!
//! The ripples are applied as small alternating mass transfers along the forming wind. They are
//! therefore part of the same conserved depth field as drifts and tracks, not a shading cheat or a
//! separate normal-only representation. Features smaller than the grid resolves must be represented
//! by a future filtered-normal extension; this module refuses unresolved wavelengths instead of
//! silently aliasing them.

use crate::grid::TerrainGrid;
use crate::ledger::MassLedger;
use crate::noise::fbm2;
use crate::state::SnowColumns;
use crate::transfer::{ExportKind, deposit_bilinear};
use crate::weather::RippleEvent;

/// Applies resolved directional wind ripples. Returns an error if the wavelength aliases badly at
/// the simulation spacing.
pub fn apply_ripples(
    grid: &TerrainGrid,
    columns: &mut SnowColumns,
    event: &RippleEvent,
    ledger: &mut MassLedger,
    partitions: &[u32],
    seed: u64,
) -> Result<(), String> {
    let spacing = grid.dx().min(grid.dy());
    if event.wavelength_m < spacing * 4.0 {
        return Err(format!(
            "ripple wavelength {} m is unresolved at {:.3} m spacing; use a finer grid or a filtered-normal extension",
            event.wavelength_m, spacing
        ));
    }
    let angle = event.direction_deg.to_radians();
    let (wx, wy) = (angle.sin(), angle.cos());
    let (cx, cy) = (-wy, wx);
    let len = grid.len();
    let donor_mass = columns.mass_kg_m2.clone();
    let donor_density = columns.density_kg_m3.clone();
    let donor_grain = columns.grain_radius_m.clone();
    let donor_crust = columns.crust.clone();
    let mut transfer = vec![0.0; len];
    let mut sign = vec![0.0; len];

    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let index = grid.index(x, y);
            let mass = donor_mass[index];
            if mass <= 0.0 {
                continue;
            }
            let density = donor_density[index];
            let depth = mass / density;
            if depth < event.amplitude_m * 3.0 {
                continue;
            }
            let (px, py) = grid.cell_position(x, y);
            let along = px * wx + py * wy;
            let across = px * cx + py * cy;
            let phase_noise = fbm2(
                seed,
                along / (event.wavelength_m * 3.1),
                across / (event.wavelength_m * 1.7),
                3,
                2.04,
                0.55,
            );
            let phase = std::f64::consts::TAU
                * (along / event.wavelength_m + event.irregularity * 0.19 * (phase_noise - 0.5));
            let wave = phase.sin();
            // Surface flux alternates sign with the waveform. Its convergence creates the
            // asymmetric centimetre-scale depth modulation after one fixed conservative pass.
            let mobility = (event.amplitude_m / depth).clamp(0.0, 0.16);
            let irregular = 0.70 + 0.30 * phase_noise;
            transfer[index] = mass * mobility * irregular * wave.abs();
            sign[index] = wave;
        }
    }

    for index in 0..len {
        if transfer[index] > 0.0 {
            let removed = columns.remove_mass(index, transfer[index]);
            debug_assert_eq!(removed, transfer[index]);
        }
    }
    // Move the eroded volume by one quarter wavelength, not by one grid cell. Ripple flux
    // convergence is a wavelength-scale process; using the grid spacing made long ripples
    // resolution-dependent and almost invisible on fine meshes. At the minimum resolved wavelength
    // (four cells) this reduces exactly to the original one-cell displacement.
    let transfer_step = (event.wavelength_m * 0.25).max(spacing);
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let index = grid.index(x, y);
            let amount = transfer[index];
            if amount <= 0.0 {
                continue;
            }
            let direction = if sign[index] >= 0.0 { 1.0 } else { -1.0 };
            let (px, py) = grid.cell_position(x, y);
            deposit_bilinear(
                grid,
                columns,
                ledger,
                partitions,
                partitions[index],
                px + direction * wx * transfer_step,
                py + direction * wy * transfer_step,
                amount,
                donor_density[index],
                donor_grain[index],
                donor_crust[index],
                ExportKind::Wind,
            );
        }
    }
    Ok(())
}
