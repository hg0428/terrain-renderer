//! Wind exposure, scour and downwind depositional redistribution.
//!
//! The transport model is deliberately explicit about its approximation: eroded mass follows
//! deterministic downwind trajectories through a deposition-per-metre field. Exposed crests have a
//! low deposition coefficient and lose snow; concave, sheltered lee ground has a high coefficient
//! and receives it. The model is not a cosmetic erosion stamp: every deposited portion is tied to
//! its donor partition in the mass ledger.

use crate::analysis::{SurfaceAnalysis, sample_height};
use crate::grid::TerrainGrid;
use crate::ledger::MassLedger;
use crate::state::SnowColumns;
use crate::transfer::{ExportKind, deposit_bilinear};
use crate::weather::WindEvent;

/// Applies one deterministic wind-redistribution event.
pub fn apply_wind(
    grid: &TerrainGrid,
    columns: &mut SnowColumns,
    event: &WindEvent,
    ledger: &mut MassLedger,
    partitions: &[u32],
) -> Result<(), String> {
    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1);
    apply_wind_with_workers(grid, columns, event, ledger, partitions, workers)
}

fn apply_wind_with_workers(
    grid: &TerrainGrid,
    columns: &mut SnowColumns,
    event: &WindEvent,
    ledger: &mut MassLedger,
    partitions: &[u32],
    worker_count: usize,
) -> Result<(), String> {
    let (wind_x, wind_y) = direction_vector(event.direction_deg);
    let surface = SurfaceAnalysis::snow_surface(grid, columns);
    let morphology = directional_morphology(grid, &surface, wind_x, wind_y);
    let deposition =
        deposition_coefficient(grid, &surface, &morphology, wind_x, wind_y, event.speed_m_s);

    let len = grid.len();
    let mut eroded = vec![0.0; len];
    let mut donor_density = vec![0.0; len];
    let mut donor_grain = vec![0.0; len];
    let mut donor_crust = vec![0.0; len];

    let speed_factor = (event.speed_m_s / 15.0).max(0.05).powf(1.45);
    let duration_factor = (event.duration_hours / 6.0).max(0.02).powf(0.38);
    for index in 0..len {
        let mass = columns.mass_kg_m2[index];
        if mass <= 0.0 {
            continue;
        }
        let density = columns.density_kg_m3[index];
        let grain = columns.grain_radius_m[index];
        let crust = columns.crust[index];
        // Wind moves low-density, uncusted snow most readily. The exponents are deliberately mild:
        // the formation sequence may age snow, but transport must not become binary.
        let density_factor = (230.0 / density).clamp(0.30, 1.45);
        let crust_factor = 1.0 - 0.78 * crust;
        let grain_factor = (0.000_22 / grain).clamp(0.65, 1.35).powf(0.18);
        let exposure = morphology.exposure[index];
        let windward = morphology.windward[index];
        let crest =
            (surface.relief_m[index] / (3.0 + 1.5 * grid.dx().min(grid.dy()))).clamp(0.0, 1.0);
        let slope_exposure = (surface.slope_tan(index) - 0.25).clamp(0.0, 1.0);
        let exposure_term = (0.12 + 0.88 * exposure).powf(1.65);
        let geometry_term = 1.0 + 1.65 * windward + 1.15 * crest + 0.55 * slope_exposure;
        let fraction = 0.18
            * event.erosion_strength
            * speed_factor
            * duration_factor
            * density_factor
            * crust_factor
            * grain_factor
            * exposure_term
            * geometry_term;
        let fraction = fraction.clamp(0.0, 0.78);
        let amount = mass * fraction;
        if amount <= 0.0 {
            continue;
        }
        eroded[index] = amount;
        donor_density[index] = density;
        donor_grain[index] = grain;
        donor_crust[index] = crust;
    }

    // Erosion is a snapshot operation. Removing all of it before any deposition prevents donor
    // order from deciding whether newly deposited snow is re-entrained during the same event.
    for (index, &amount) in eroded.iter().enumerate() {
        if amount > 0.0 {
            let removed = columns.remove_mass(index, amount);
            debug_assert_eq!(removed, amount);
        }
    }

    let step = grid.dx().min(grid.dy()).max(0.1);
    let tiny_mass = 1e-13;

    #[derive(Debug, Clone, Copy)]
    struct PendingDeposit {
        x: f64,
        y: f64,
        amount: f64,
    }

    #[derive(Debug)]
    struct DonorWork {
        deposits: Vec<PendingDeposit>,
        export: f64,
        density: f64,
        grain: f64,
        crust: f64,
    }

    // Trajectory integration is independent for every donor because the surface and deposition
    // coefficient are frozen for the event. We therefore integrate contiguous donor blocks in
    // parallel, but apply the resulting ordered contributions afterwards in exact row-major donor
    // order. This is not an approximate parallel reduction: it is a scheduling transform only, and
    // the mutable column/ledger update sequence is bit-for-bit the serial sequence.
    let worker_count = worker_count.max(1);
    let block_size = (worker_count * 192).max(1_024);
    let mut block_start = 0usize;
    while block_start < grid.len() {
        let block_end = (block_start + block_size).min(grid.len());
        let mut work = (0..block_end - block_start)
            .map(|_| None)
            .collect::<Vec<_>>();
        let chunk_len =
            (block_end - block_start).div_ceil(worker_count.min(block_end - block_start));
        std::thread::scope(|scope| {
            let mut chunks = work.chunks_mut(chunk_len).enumerate();
            for (chunk_index, chunk) in &mut chunks {
                let eroded = &eroded;
                let donor_density = &donor_density;
                let donor_grain = &donor_grain;
                let donor_crust = &donor_crust;
                let morphology = &morphology;
                let deposition = &deposition;
                let first = block_start + chunk_index * chunk_len;
                scope.spawn(move || {
                    for (local, slot) in chunk.iter_mut().enumerate() {
                        let index = first + local;
                        let x = index % grid.width();
                        let y = index / grid.width();
                        let mut remaining = eroded[index];
                        if remaining <= tiny_mass {
                            continue;
                        }
                        let packing =
                            ((event.speed_m_s * event.duration_hours) / 130.0).clamp(0.15, 0.85);
                        let density_add = donor_density[index]
                            + (event.wind_packing_density_kg_m3 - donor_density[index]).max(0.0)
                                * packing;
                        let grain_add = (donor_grain[index] * 0.84).max(0.000_055);
                        let crust_add =
                            (donor_crust[index] + 0.10 * morphology.exposure[index]).min(0.65);
                        let (start_x, start_y) = grid.cell_position(x, y);
                        let mut px = start_x + wind_x * step * 0.5;
                        let mut py = start_y + wind_y * step * 0.5;
                        let mut travelled = 0.0;
                        let mut deposits = Vec::new();
                        let mut export = 0.0;
                        loop {
                            if !grid.contains(px, py) {
                                export = remaining;
                                remaining = 0.0;
                                break;
                            }
                            let coefficient = grid
                                .sample_field(deposition, px, py)
                                .unwrap_or(0.001)
                                .max(0.000_01);
                            let deposit_fraction = 1.0 - (-coefficient * step).exp();
                            let deposit = remaining * deposit_fraction;
                            if deposit > 0.0 {
                                deposits.push(PendingDeposit {
                                    x: px,
                                    y: py,
                                    amount: deposit,
                                });
                                remaining -= deposit;
                            }
                            travelled += step;
                            if remaining <= tiny_mass {
                                break;
                            }
                            if travelled >= event.max_transport_m {
                                if grid.contains(px, py) {
                                    deposits.push(PendingDeposit {
                                        x: px,
                                        y: py,
                                        amount: remaining,
                                    });
                                } else {
                                    export = remaining;
                                }
                                remaining = 0.0;
                                break;
                            }
                            px += wind_x * step;
                            py += wind_y * step;
                        }
                        debug_assert!(remaining <= tiny_mass);
                        *slot = Some(DonorWork {
                            deposits,
                            export,
                            density: density_add,
                            grain: grain_add,
                            crust: crust_add,
                        });
                    }
                });
            }
        });

        for (local, work) in work.into_iter().enumerate() {
            let Some(work) = work else { continue };
            let index = block_start + local;
            let donor_partition = partitions[index];
            for deposit in work.deposits {
                deposit_bilinear(
                    grid,
                    columns,
                    ledger,
                    partitions,
                    donor_partition,
                    deposit.x,
                    deposit.y,
                    deposit.amount,
                    work.density,
                    work.grain,
                    work.crust,
                    ExportKind::Wind,
                );
            }
            if work.export > 0.0 {
                ledger.record_wind_export(donor_partition, work.export);
            }
        }
        block_start = block_end;
    }

    // Wind densifies and polishes the exposed surface in place. This is compaction (mass is
    // unchanged) and supplies one of the two physical crust mechanisms named by the material design.
    for index in 0..len {
        if columns.mass_kg_m2[index] <= 0.0 {
            continue;
        }
        let exposed = morphology.exposure[index] * event.erosion_strength;
        let densify = 0.035 * exposed * speed_factor.min(1.4);
        let target = event.wind_packing_density_kg_m3;
        let density = columns.density_kg_m3[index];
        columns.density_kg_m3[index] = density + (target - density).max(0.0) * densify;
        let crust = columns.crust[index];
        columns.crust[index] = (crust + (0.20 * exposed - crust).max(0.0) * 0.45).clamp(0.0, 1.0);
    }
    Ok(())
}

fn direction_vector(degrees_clockwise_from_north: f64) -> (f64, f64) {
    let angle = degrees_clockwise_from_north.to_radians();
    (angle.sin(), angle.cos())
}

#[derive(Debug)]
struct DirectionalMorphology {
    exposure: Vec<f64>,
    windward: Vec<f64>,
    lee_drop: Vec<f64>,
}

/// Computes directional horizon/shelter morphology by tracing short upwind rays on the current
/// snow surface. The fixed distance ladder is metric, so reversing the wind reverses every ray.
fn directional_morphology(
    grid: &TerrainGrid,
    surface: &SurfaceAnalysis,
    wind_x: f64,
    wind_y: f64,
) -> DirectionalMorphology {
    let spacing = grid.dx().min(grid.dy()).max(0.1);
    let mut exposure = vec![0.0; grid.len()];
    let mut windward = vec![0.0; grid.len()];
    let mut lee_drop = vec![0.0; grid.len()];
    let ladders = [2.0, 4.0, 8.0, 16.0, 32.0, 64.0];
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let index = grid.index(x, y);
            let (px, py) = grid.cell_position(x, y);
            let h0 = surface.height[index];
            let mut horizon = -10.0f64;
            let mut drop_score = 0.0f64;
            for multiple in ladders {
                let distance = spacing * multiple;
                let sx = px - wind_x * distance;
                let sy = py - wind_y * distance;
                let Some(sample) = sample_height(grid, &surface.height, sx, sy) else {
                    continue;
                };
                let rise = sample - h0;
                horizon = horizon.max(rise / distance);
                // A positive score means high ground immediately upwind stands above the local
                // surface even after allowing a small continuing lee slope. It is strongest in the
                // first metres behind a crest, which is where drift lips form.
                let lee = (rise - 0.025 * distance).max(0.0) / (distance + 12.0);
                drop_score = drop_score.max(lee);
            }
            let logistic = (18.0 * horizon).exp();
            exposure[index] = 1.0 / (1.0 + logistic);
            let along = surface.windward_gradient(index, wind_x, wind_y);
            windward[index] = (along * 7.0).clamp(0.0, 1.0);
            let lee_slope = ((-along) * 7.0).clamp(0.0, 1.0);
            lee_drop[index] = (drop_score * (14.0 + 18.0 * lee_slope)).clamp(0.0, 1.0);
        }
    }
    DirectionalMorphology {
        exposure,
        windward,
        lee_drop,
    }
}

/// Per-metre deposition coefficient. Low values carry snow across exposed ground; high values in
/// sheltered lee pockets deposit it close behind crests and inside hollows.
fn deposition_coefficient(
    grid: &TerrainGrid,
    surface: &SurfaceAnalysis,
    morphology: &DirectionalMorphology,
    wind_x: f64,
    wind_y: f64,
    speed: f64,
) -> Vec<f64> {
    let mut out = vec![0.0; grid.len()];
    let speed_carry = (speed / 15.0).max(0.2).powf(0.30);
    for index in 0..grid.len() {
        let along = surface.windward_gradient(index, wind_x, wind_y);
        let lee_slope = ((-along) * 7.0).clamp(0.0, 1.0);
        let hollow =
            ((-surface.relief_m[index]) / (2.0 + grid.dx().min(grid.dy()))).clamp(0.0, 1.0);
        let shelter = 1.0 - morphology.exposure[index];
        let flat = (1.0 - surface.slope_tan(index) * 1.1).clamp(0.0, 1.0);
        let lee_trap = morphology.lee_drop[index] * (0.45 + 0.55 * lee_slope);
        let concavity =
            (surface.laplacian[index] * grid.dx().min(grid.dy()).powi(2)).clamp(0.0, 0.35);
        let drift = (0.62 * lee_trap + 0.24 * hollow + 0.14 * flat * shelter + 0.08 * concavity)
            .clamp(0.0, 1.0);
        // Reference exposed carry length is roughly 500 m at 15 m/s. A perfect lee trap reduces
        // the length scale to a few tens of metres, creating a compact lip rather than a uniform smear.
        let exposed = 1.0 / (500.0 * speed_carry);
        let trapped = 0.028 / speed_carry;
        out[index] = exposed + trapped * drift + 0.006 * hollow / speed_carry;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::TerrainGrid;
    use crate::ledger::MassLedger;
    use crate::synthetic::ridge_test_grid;

    fn initial_columns(grid: &TerrainGrid) -> SnowColumns {
        let mut columns = SnowColumns::empty(grid.len());
        for index in 0..grid.len() {
            columns.add_mass(index, 80.0, 100.0, 0.0001, 0.0);
        }
        columns
    }

    #[test]
    fn parallel_trajectory_scheduling_is_bit_identical_to_one_worker() {
        let grid = ridge_test_grid(48, 48, 5.0).unwrap();
        let partitions = vec![0_u32; grid.len()];
        let event = WindEvent {
            direction_deg: 90.0,
            speed_m_s: 18.0,
            duration_hours: 4.0,
            erosion_strength: 0.7,
            max_transport_m: 300.0,
            wind_packing_density_kg_m3: 290.0,
        };
        let mut one = initial_columns(&grid);
        let mut ledger_one = MassLedger::new(1, grid.cell_area());
        apply_wind_with_workers(&grid, &mut one, &event, &mut ledger_one, &partitions, 1).unwrap();
        for workers in [2, 3, 4, 8, 16] {
            let mut many = initial_columns(&grid);
            let mut ledger_many = MassLedger::new(1, grid.cell_area());
            apply_wind_with_workers(
                &grid,
                &mut many,
                &event,
                &mut ledger_many,
                &partitions,
                workers,
            )
            .unwrap();
            assert_eq!(
                one.mass_kg_m2, many.mass_kg_m2,
                "mass differs at {workers} workers"
            );
            assert_eq!(
                one.density_kg_m3, many.density_kg_m3,
                "density differs at {workers} workers"
            );
            assert_eq!(
                one.grain_radius_m, many.grain_radius_m,
                "grain differs at {workers} workers"
            );
            assert_eq!(one.crust, many.crust, "crust differs at {workers} workers");
        }
    }
}
