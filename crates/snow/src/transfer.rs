//! Shared mass-conserving bilinear transfer helper.

use crate::grid::{TerrainGrid, bilinear_cell_weights};
use crate::ledger::MassLedger;
use crate::state::SnowColumns;

/// Which outer-boundary export ledger receives interpolation weights that leave the domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportKind {
    /// Wind/saltation export.
    Wind,
    /// Gravitational or mechanical downslope export.
    Gravity,
}

/// Deposits mass with exact bilinear area weights. Every inside portion is associated with the
/// receiver cell partition; outside portions are exports. The addition order is the fixed tap order
/// southwest, southeast, northwest, northeast.
#[allow(clippy::too_many_arguments)]
pub(crate) fn deposit_bilinear(
    grid: &TerrainGrid,
    columns: &mut SnowColumns,
    ledger: &mut MassLedger,
    partitions: &[u32],
    donor_partition: u32,
    x: f64,
    y: f64,
    amount: f64,
    density: f64,
    grain: f64,
    crust: f64,
    export_kind: ExportKind,
) {
    if amount <= 0.0 {
        return;
    }
    for (tx, ty, weight) in bilinear_cell_weights(grid, x, y) {
        if weight == 0.0 {
            continue;
        }
        let portion = amount * weight;
        if tx >= 0 && ty >= 0 && (tx as usize) < grid.width() && (ty as usize) < grid.height() {
            let index = ty as usize * grid.width() + tx as usize;
            columns.add_mass(index, portion, density, grain, crust);
            ledger.record_transfer(donor_partition, partitions[index], portion);
        } else {
            match export_kind {
                ExportKind::Wind => ledger.record_wind_export(donor_partition, portion),
                ExportKind::Gravity => ledger.record_gravity_export(donor_partition, portion),
            }
        }
    }
}
