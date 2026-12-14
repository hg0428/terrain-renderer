//! Conservative gravitational sloughing and avalanche relaxation.
//!
//! Snow moves downslope when the snow-covered surface exceeds a density/crust-dependent stability
//! angle. Neighbour sweeps represent creep and small sluffs. A separate conservative runout stage
//! handles bedrock interfaces steeper than the event retention cap: cliff snow is stripped,
//! compacted as debris, steered downhill and spread into deterministic runout fans rather than
//! being teleported or hidden. Results do not depend on parallel scheduling or neighbour
//! visitation order. Narrow ledges can retain snow because their interface is below the stability
//! angle while adjacent steep faces shed it.

use crate::analysis::SurfaceAnalysis;
use crate::grid::TerrainGrid;
use crate::ledger::MassLedger;
use crate::state::SnowColumns;
use crate::transfer::{ExportKind, deposit_bilinear};
use crate::weather::GravityEvent;

/// Applies a fixed number of conservative gravitational redistribution sweeps.
pub fn apply_gravity(
    grid: &TerrainGrid,
    columns: &mut SnowColumns,
    event: &GravityEvent,
    ledger: &mut MassLedger,
    partitions: &[u32],
) {
    // The bedrock/interface slope is static during the event. It matters independently of the
    // snow-surface slope: a thin plaster can locally smooth the surface enough to pass a surface
    // stability test while still being unanchored on a cliff. `steep_bare_angle` is therefore an
    // interface retention cap, not merely a cap on the already smoothed surface angle.
    let bare = SurfaceAnalysis::bare(grid);
    // Small sluffs first expose the unstable interface. The rapid avalanche stage then runs once,
    // and the majority of the fixed sweep count relaxes and redistributes its runout fans. Keeping
    // relaxation after deposition is essential: a conserved fan may be deep, but it must not remain
    // a numerical one-cell tower merely because the fast flow deposit arrived after all diffusion.
    let pre_avalanche = (event.iterations / 3).max(1);
    let post_avalanche = event.iterations - pre_avalanche;
    apply_local_sloughing_sweeps(
        grid,
        columns,
        event,
        ledger,
        partitions,
        &bare,
        pre_avalanche,
    );
    apply_interface_avalanches(grid, columns, event, ledger, partitions, &bare);
    if post_avalanche > 0 {
        apply_local_sloughing_sweeps(
            grid,
            columns,
            event,
            ledger,
            partitions,
            &bare,
            post_avalanche,
        );
    }
}

/// Fixed-order local creep/sloughing sweeps. Mass and property contributions are aggregated from
/// a snapshot within each sweep, so donor visitation order does not create a parallel or serial
/// scheduling dependency.
fn apply_local_sloughing_sweeps(
    grid: &TerrainGrid,
    columns: &mut SnowColumns,
    event: &GravityEvent,
    ledger: &mut MassLedger,
    partitions: &[u32],
    bare: &SurfaceAnalysis,
    iterations: u32,
) {
    let len = grid.len();
    for _sweep in 0..iterations {
        let surface = SurfaceAnalysis::snow_surface(grid, columns);
        let density0 = columns.density_kg_m3.clone();
        let grain0 = columns.grain_radius_m.clone();
        let crust0 = columns.crust.clone();
        let mass0 = columns.mass_kg_m2.clone();
        let mut outflow = vec![0.0; len];
        let mut incoming_mass = vec![0.0; len];
        let mut incoming_volume = vec![0.0; len];
        let mut incoming_grain_mass = vec![0.0; len];
        let mut incoming_crust_mass = vec![0.0; len];

        for y in 0..grid.height() {
            for x in 0..grid.width() {
                let index = grid.index(x, y);
                let mass = mass0[index];
                if mass <= 0.0 {
                    continue;
                }
                let density = density0[index].max(20.0);
                let crust = crust0[index].clamp(0.0, 1.0);
                // Loose dry snow sloughs near the mid-30-degree range. Dense and crusted snow can
                // remain on steeper ground, but `steep_bare_angle` is an absolute bedrock-interface
                // retention cap.
                let density_support = ((density - 80.0) / 320.0).clamp(0.0, 1.0);
                let critical_degrees =
                    (35.0 + 10.0 * density_support + 8.0 * crust).min(event.steep_bare_angle_deg);
                let critical = critical_degrees.to_radians().tan();
                let interface_over = (bare.slope_tan(index) - critical).max(0.0);

                let h0 = surface.height[index];
                let mut excess = [0.0; 8];
                let mut receiver_index = [usize::MAX; 8];
                let mut weight_sum = 0.0;
                let mut count = 0usize;
                for (dy, dx) in [
                    (-1isize, -1isize),
                    (-1, 0),
                    (-1, 1),
                    (0, -1),
                    (0, 1),
                    (1, -1),
                    (1, 0),
                    (1, 1),
                ] {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx < 0
                        || ny < 0
                        || nx as usize >= grid.width()
                        || ny as usize >= grid.height()
                    {
                        continue;
                    }
                    let ni = ny as usize * grid.width() + nx as usize;
                    let distance = (dx as f64 * grid.dx()).hypot(dy as f64 * grid.dy());
                    let slope = (h0 - surface.height[ni]) / distance.max(1e-9);
                    let surface_over = slope - critical;
                    // A snow surface can be locally smoother than the cliff beneath it. When the
                    // bedrock interface is beyond the retention cap, treat part of that interface
                    // excess as instability in any genuinely downhill surface direction. The snow
                    // still moves downhill over the actual surface; this is not a teleporting
                    // erosion mask. Ledges whose bare slope is below the cap are unaffected.
                    let downhill_fraction = (slope / critical).clamp(0.0, 1.0);
                    let interface_instability = interface_over * downhill_fraction;
                    let over = surface_over.max(interface_instability);
                    if over > 0.0 {
                        // Weight by both excess slope and available drop. This avoids sawtooth
                        // oscillation where mass repeatedly visits nearly level neighbours.
                        let weight = over * (0.35 + slope.max(0.0));
                        excess[count] = weight;
                        receiver_index[count] = ni;
                        weight_sum += weight;
                        count += 1;
                    }
                }

                let mut boundary_drive = 0.0;
                if x == 0 {
                    boundary_drive += (surface.grad_x[index] - critical).max(0.0);
                }
                if x + 1 == grid.width() {
                    boundary_drive += ((-surface.grad_x[index]) - critical).max(0.0);
                }
                if y == 0 {
                    boundary_drive += (surface.grad_y[index] - critical).max(0.0);
                }
                if y + 1 == grid.height() {
                    boundary_drive += ((-surface.grad_y[index]) - critical).max(0.0);
                }

                if weight_sum <= 0.0 && boundary_drive <= 0.0 {
                    continue;
                }
                let drive = weight_sum + boundary_drive;
                let rate = (event.mobility * (drive / (critical + 0.30)).min(1.0)).min(0.68);
                let mut amount = mass * rate;
                if amount <= 0.0 {
                    continue;
                }

                // Boundary export is a real loss from the finite connected domain. It is usually
                // small because production crops include a transport margin, but it is never hidden.
                let boundary_weight = boundary_drive;
                let total_weight = weight_sum + boundary_weight;
                if boundary_weight > 0.0 && total_weight > 0.0 {
                    let exported = amount * (boundary_weight / total_weight);
                    ledger.record_gravity_export(partitions[index], exported);
                    amount -= exported;
                }
                if weight_sum > 0.0 && amount > 0.0 {
                    for slot in 0..count {
                        let portion = amount * (excess[slot] / weight_sum);
                        if portion <= 0.0 {
                            continue;
                        }
                        let ni = receiver_index[slot];
                        incoming_mass[ni] += portion;
                        incoming_volume[ni] += portion / density;
                        incoming_grain_mass[ni] += portion * grain0[index];
                        incoming_crust_mass[ni] += portion * crust0[index];
                        ledger.record_transfer(partitions[index], partitions[ni], portion);
                    }
                }
                outflow[index] = mass * rate;
            }
        }

        // Apply removal and aggregate addition in fixed index order. Property mixing is exact for
        // the column model because incoming contributions carry mass and volume separately.
        for index in 0..len {
            if outflow[index] > 0.0 {
                columns.mass_kg_m2[index] -= outflow[index];
                if columns.mass_kg_m2[index] == 0.0 {
                    columns.density_kg_m3[index] = 0.0;
                    columns.grain_radius_m[index] = 0.0;
                    columns.crust[index] = 0.0;
                }
            }
        }
        for index in 0..len {
            let added = incoming_mass[index];
            if added <= 0.0 {
                continue;
            }
            let old_mass = columns.mass_kg_m2[index];
            let added_density = added / incoming_volume[index];
            if old_mass <= 0.0 {
                columns.mass_kg_m2[index] = added;
                columns.density_kg_m3[index] = added_density;
                columns.grain_radius_m[index] = incoming_grain_mass[index] / added;
                columns.crust[index] = incoming_crust_mass[index] / added;
                continue;
            }
            let total = old_mass + added;
            let volume = old_mass / columns.density_kg_m3[index] + incoming_volume[index];
            columns.density_kg_m3[index] = total / volume;
            columns.grain_radius_m[index] =
                (old_mass * columns.grain_radius_m[index] + incoming_grain_mass[index]) / total;
            columns.crust[index] = ((old_mass * columns.crust[index] + incoming_crust_mass[index])
                / total)
                .clamp(0.0, 1.0);
            columns.mass_kg_m2[index] = total;
        }
    }
}

/// Cliff-interface avalanche runout after the local sloughing sweeps.
///
/// Neighbour relaxation is intentionally diffusive and represents creep/small sluffs. It cannot
/// by itself represent a slab that leaves a cliff face and travels tens of metres before forming a
/// runout fan. This second conservative stage handles only snow whose bedrock interface exceeds
/// the event retention cap. Trigger masses are snapshotted and removed before any runout deposit,
/// then every donor is integrated and applied in row-major order. No snow is hidden or created at
/// the outer boundary; portions leaving the connected domain enter the gravity-export ledger.
fn apply_interface_avalanches(
    grid: &TerrainGrid,
    columns: &mut SnowColumns,
    event: &GravityEvent,
    ledger: &mut MassLedger,
    partitions: &[u32],
    bare: &SurfaceAnalysis,
) {
    let len = grid.len();
    let surface = SurfaceAnalysis::snow_surface(grid, columns);
    let step = grid.dx().min(grid.dy()).max(0.1);
    let mut eroded = vec![0.0; len];
    let mut donor_density = vec![0.0; len];
    let mut donor_grain = vec![0.0; len];
    let mut donor_crust = vec![0.0; len];
    let mut donor_over_ratio = vec![0.0; len];

    for index in 0..len {
        let mass = columns.mass_kg_m2[index];
        if mass <= 0.0 {
            continue;
        }
        let density = columns.density_kg_m3[index].max(20.0);
        let crust = columns.crust[index].clamp(0.0, 1.0);
        let density_support = ((density - 80.0) / 320.0).clamp(0.0, 1.0);
        let critical_degrees =
            (35.0 + 10.0 * density_support + 8.0 * crust).min(event.steep_bare_angle_deg);
        let critical = critical_degrees.to_radians().tan();
        let interface_over = (bare.slope_tan(index) - critical).max(0.0);
        if interface_over <= 1e-12 {
            continue;
        }
        let over_ratio = (interface_over / critical).clamp(0.0, 1.0);
        // Even a small exceedance of an absolute interface cap sheds a meaningful fraction. Larger
        // exceedances approach nearly complete stripping, while a small residual avoids a binary
        // texture-like bare/snow edge. Mobility still modulates the event without turning it off.
        let strip_fraction =
            ((0.55 + 0.45 * over_ratio) * (0.65 + event.mobility)).clamp(0.0, 0.92);
        let amount = mass * strip_fraction;
        if amount <= 0.0 {
            continue;
        }
        eroded[index] = amount;
        // Runout debris is granulated and compacted while travelling. This changes volume/depth,
        // never mass: small sluffs reach dense-snow values around 260 kg/m³, while large
        // interface failures approach the denser debris observed in major avalanche paths.
        donor_density[index] = density.max(260.0 + 100.0 * over_ratio);
        donor_grain[index] = columns.grain_radius_m[index];
        donor_crust[index] = crust;
        donor_over_ratio[index] = over_ratio;
    }

    for (index, &amount) in eroded.iter().enumerate() {
        if amount > 0.0 {
            let removed = columns.remove_mass(index, amount);
            debug_assert_eq!(removed, amount);
        }
    }

    let runout_slope = 28.0f64.to_radians().tan();
    for index in 0..len {
        let mut remaining = eroded[index];
        if remaining <= 0.0 {
            continue;
        }
        let donor_partition = partitions[index];
        let x = index % grid.width();
        let y = index / grid.width();
        let (start_x, start_y) = grid.cell_position(x, y);
        let start_height = grid
            .sample_field(&surface.height, start_x, start_y)
            .unwrap_or(surface.height[index]);
        let gradient_at = |px: f64, py: f64| {
            let gx = grid
                .sample_field(&bare.grad_x, px, py)
                .unwrap_or(bare.grad_x[index]);
            let gy = grid
                .sample_field(&bare.grad_y, px, py)
                .unwrap_or(bare.grad_y[index]);
            (gx, gy)
        };
        let (gx0, gy0) = gradient_at(start_x, start_y);
        let mut dir_x = -gx0;
        let mut dir_y = -gy0;
        let len0 = dir_x.hypot(dir_y);
        if len0 <= 1e-9 {
            dir_x = -surface.grad_x[index];
            dir_y = -surface.grad_y[index];
        }
        let len1 = dir_x.hypot(dir_y).max(1e-9);
        dir_x /= len1;
        dir_y /= len1;

        let mut px = start_x;
        let mut py = start_y;
        let mut previous_height = start_height;
        let max_runout = 70.0 + 110.0 * donor_over_ratio[index];
        let mut travelled = 0.0;
        while travelled < max_runout {
            let (gx, gy) = gradient_at(px, py);
            let desired_len = gx.hypot(gy);
            if desired_len > 1e-9 {
                let desired_x = -gx / desired_len;
                let desired_y = -gy / desired_len;
                // Bedrock steering dominates but inertia smooths cell-scale gradient noise. The
                // coefficients are fixed; no random or order-dependent behaviour is introduced.
                dir_x = dir_x * 0.45 + desired_x * 0.55;
                dir_y = dir_y * 0.45 + desired_y * 0.55;
                let dir_len = dir_x.hypot(dir_y).max(1e-9);
                dir_x /= dir_len;
                dir_y /= dir_len;
            }
            px += dir_x * step;
            py += dir_y * step;
            travelled += step;
            if !grid.contains(px, py) {
                ledger.record_gravity_export(donor_partition, remaining);
                remaining = 0.0;
                break;
            }
            let height = grid
                .sample_field(&surface.height, px, py)
                .unwrap_or(previous_height);
            let slope = (previous_height - height) / step;
            previous_height = height;
            if slope < runout_slope {
                if slope <= 0.0 {
                    deposit_avalanche_fan(
                        grid,
                        columns,
                        ledger,
                        partitions,
                        donor_partition,
                        px,
                        py,
                        dir_x,
                        dir_y,
                        travelled,
                        remaining,
                        donor_density[index],
                        donor_grain[index],
                        donor_crust[index],
                    );
                    remaining = 0.0;
                    break;
                }
                let coefficient = ((runout_slope - slope) / runout_slope).clamp(0.0, 1.0);
                let fraction = (0.34 * coefficient.powf(1.25)).min(1.0);
                let deposit = remaining * fraction;
                if deposit > 0.0 {
                    deposit_avalanche_fan(
                        grid,
                        columns,
                        ledger,
                        partitions,
                        donor_partition,
                        px,
                        py,
                        dir_x,
                        dir_y,
                        travelled,
                        deposit,
                        donor_density[index],
                        donor_grain[index],
                        donor_crust[index],
                    );
                    remaining -= deposit;
                }
                if remaining <= 1e-13 {
                    remaining = 0.0;
                    break;
                }
            }
        }
        if remaining > 0.0 {
            if grid.contains(px, py) {
                deposit_avalanche_fan(
                    grid,
                    columns,
                    ledger,
                    partitions,
                    donor_partition,
                    px,
                    py,
                    dir_x,
                    dir_y,
                    travelled,
                    remaining,
                    donor_density[index],
                    donor_grain[index],
                    donor_crust[index],
                );
            } else {
                ledger.record_gravity_export(donor_partition, remaining);
            }
        }
    }
}

/// Deposits one avalanche contribution as a deterministic elliptical runout fan.
///
/// A point deposit would conservationally correct but physically overfocus every converging
/// trajectory into a few grid cells. Real runout fans widen with travel distance. The kernel is
/// fixed order and uses power-of-two weights, so the fan is deterministic and the ledger sees the
/// same conserved portions as the columns. Its width scales in metres rather than cells, making
/// the process resolution independent.
#[allow(clippy::too_many_arguments)]
fn deposit_avalanche_fan(
    grid: &TerrainGrid,
    columns: &mut SnowColumns,
    ledger: &mut MassLedger,
    partitions: &[u32],
    donor_partition: u32,
    x: f64,
    y: f64,
    dir_x: f64,
    dir_y: f64,
    travelled: f64,
    amount: f64,
    density: f64,
    grain: f64,
    crust: f64,
) {
    if amount <= 0.0 {
        return;
    }
    let half_width = (8.0 + 0.30 * travelled).min(50.0);
    let along_width = half_width * 0.7;
    let perp_x = -dir_y;
    let perp_y = dir_x;
    // Separable binomial kernel: five across-slope samples by three along-slope samples. Weights
    // are exact binary fractions and are applied in this fixed nested order.
    let across = [
        (-1.0, 0.0625),
        (-0.5, 0.25),
        (0.0, 0.375),
        (0.5, 0.25),
        (1.0, 0.0625),
    ];
    let along = [(-1.0, 0.25), (0.0, 0.5), (1.0, 0.25)];
    for &(af, aw) in &across {
        for &(lf, lw) in &along {
            let portion = amount * aw * lw;
            if portion <= 0.0 {
                continue;
            }
            let px = x + perp_x * af * half_width + dir_x * lf * along_width;
            let py = y + perp_y * af * half_width + dir_y * lf * along_width;
            deposit_bilinear(
                grid,
                columns,
                ledger,
                partitions,
                donor_partition,
                px,
                py,
                portion,
                density,
                grain,
                crust,
                ExportKind::Gravity,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::MassLedger;

    #[test]
    fn steep_interface_sheds_snow_while_low_angle_ledge_retains_it() {
        let width = 48usize;
        let height = 24usize;
        let spacing = 2.0;
        let mut heights = Vec::with_capacity(width * height);
        for _y in 0..height {
            let mut z = 500.0f32;
            for x in 0..width {
                if x > 0 {
                    // Height falls eastward. A four-cell low-angle bench interrupts a 61-degree
                    // planar face; interior cells are unambiguous for the finite-difference slope.
                    let slope = if (12..16).contains(&x) { 0.12 } else { 1.8 };
                    z -= (slope * spacing) as f32;
                }
                heights.push(z);
            }
        }
        let grid =
            TerrainGrid::new(width, height, spacing, spacing, 0.0, 0.0, heights, None).unwrap();
        let mut columns = SnowColumns::empty(grid.len());
        for index in 0..grid.len() {
            columns.add_mass(index, 100.0, 200.0, 0.0002, 0.0);
        }
        let partitions = vec![0u32; grid.len()];
        let mut ledger = MassLedger::new(1, grid.cell_area());
        ledger.capture_initial(&columns, &partitions);
        apply_gravity(
            &grid,
            &mut columns,
            &GravityEvent {
                iterations: 28,
                mobility: 0.30,
                steep_bare_angle_deg: 55.0,
            },
            &mut ledger,
            &partitions,
        );
        let mean_depth = |xs: std::ops::Range<usize>| {
            let mut sum = 0.0;
            let mut count = 0usize;
            for y in 3..height - 3 {
                for x in xs.clone() {
                    let index = grid.index(x, y);
                    sum += columns.depth(index);
                    count += 1;
                }
            }
            sum / count as f64
        };
        let upper_face = mean_depth(4..10);
        let ledge = mean_depth(13..15);
        let lower_face = mean_depth(22..42);
        assert!(upper_face < 0.05, "upper face retained {upper_face} m");
        assert!(lower_face < 0.08, "lower face retained {lower_face} m");
        assert!(
            ledge > upper_face * 3.0 + 0.03,
            "ledge mean {ledge}, upper {upper_face}"
        );

        // Avalanche fans may be deep and compact, but post-deposition relaxation must prevent a
        // numerical one-cell snow tower. On this controlled cliff the snow surface may remain
        // steep, yet not grossly steeper than the bedrock interface that shaped it.
        let bare_analysis = crate::analysis::SurfaceAnalysis::bare(&grid);
        let snow_analysis = crate::analysis::SurfaceAnalysis::snow_surface(&grid, &columns);
        let mut bare_max = 0.0f64;
        let mut snow_max = 0.0f64;
        for index in 0..grid.len() {
            bare_max = bare_max.max(bare_analysis.slope_tan(index));
            snow_max = snow_max.max(snow_analysis.slope_tan(index));
        }
        assert!(
            snow_max <= bare_max * 1.5 + 0.5,
            "snow surface max slope {snow_max}, bare max {bare_max}"
        );
        let budget = ledger.finalize(&columns, &partitions, &["all".into()]);
        assert!(
            budget.closure_error_relative < 1e-12,
            "closure {}",
            budget.closure_error_relative
        );
    }
}
