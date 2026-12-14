//! Procedural downhill tracks embedded in the weather chronology.
//!
//! Tracks compact snow (mass retained, density increased) and displace a configurable fraction
//! into lateral berms (mass moved, not erased). Because they are ordinary events in the scenario,
//! old tracks are naturally buried and rounded by later snowfall, wind and settlement while recent
//! tracks remain sharp.

use crate::analysis::SurfaceAnalysis;
use crate::grid::TerrainGrid;
use crate::ledger::MassLedger;
use crate::noise::{DeterministicRng, splitmix64};
use crate::state::SnowColumns;
use crate::transfer::{ExportKind, deposit_bilinear};
use crate::weather::TracksEvent;

/// Deterministic placement and impression measurements for one track event. These diagnostics are
/// computed from the generated paths/raster mask; they do not feed back into the simulation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TrackEventReport {
    /// Number of continuous paths that survived depth/slope termination criteria.
    pub path_count: usize,
    /// Sum of polyline lengths in metres.
    pub total_path_length_m: f64,
    /// Mean continuous path length in metres.
    pub mean_path_length_m: f64,
    /// Metric bounds of generated path vertices, `(min_x, min_y, max_x, max_y)`.
    pub bounds_m: Option<[f64; 4]>,
    /// Cells receiving a nonzero trough request.
    pub affected_cells: usize,
    /// Mean requested centreline depression over affected cells, metres.
    pub mean_requested_depression_m: f64,
    /// Maximum requested depression, metres.
    pub max_requested_depression_m: f64,
    /// Mass displaced laterally into berms, kilograms.
    pub berm_mass_kg: f64,
}

/// Applies procedural downhill tracks at the current point in the weather sequence.
pub fn apply_tracks(
    grid: &TerrainGrid,
    columns: &mut SnowColumns,
    event: &TracksEvent,
    ledger: &mut MassLedger,
    partitions: &[u32],
    seed: u64,
) -> TrackEventReport {
    let paths = generate_paths(grid, columns, event, seed);
    let mut total_path_length = 0.0;
    let mut bounds: Option<[f64; 4]> = None;
    for path in &paths {
        for point in path {
            bounds = Some(if let Some(mut b) = bounds {
                b[0] = b[0].min(point.0);
                b[1] = b[1].min(point.1);
                b[2] = b[2].max(point.0);
                b[3] = b[3].max(point.1);
                b
            } else {
                [point.0, point.1, point.0, point.1]
            });
        }
        for segment in path.windows(2) {
            total_path_length += (segment[1].0 - segment[0].0).hypot(segment[1].1 - segment[0].1);
        }
    }
    if paths.is_empty() {
        return TrackEventReport {
            path_count: 0,
            total_path_length_m: 0.0,
            mean_path_length_m: 0.0,
            bounds_m: None,
            affected_cells: 0,
            mean_requested_depression_m: 0.0,
            max_requested_depression_m: 0.0,
            berm_mass_kg: 0.0,
        };
    }
    let mut depression = vec![0.0; grid.len()];
    let mut normal_x = vec![0.0; grid.len()];
    let mut normal_y = vec![0.0; grid.len()];
    let spacing = grid.dx().min(grid.dy()).max(0.05);
    let sample_step = (spacing * 0.45).min((event.width_m / 5.0).max(0.05));
    let rail_centre = event.width_m * 0.29;
    let rail_radius = event.width_m * (0.11 + 0.09 * (1.0 - event.sharpness));
    let feather = event.width_m * (0.16 + 0.30 * (1.0 - event.sharpness));
    let outer_radius = rail_centre + rail_radius + feather + spacing;

    for path in &paths {
        if path.len() < 2 {
            continue;
        }
        for segment in path.windows(2) {
            let (x0, y0) = segment[0];
            let (x1, y1) = segment[1];
            let vx = x1 - x0;
            let vy = y1 - y0;
            let length = vx.hypot(vy);
            if length <= 1e-9 {
                continue;
            }
            let tx = vx / length;
            let ty = vy / length;
            let nx = -ty;
            let ny = tx;
            let steps = (length / sample_step).ceil().max(1.0) as usize;
            for step in 0..=steps {
                let t = step as f64 / steps as f64;
                let px = x0 + vx * t;
                let py = y0 + vy * t;
                let min_x = ((px - outer_radius - grid.x0()) / grid.dx()).floor() as isize - 1;
                let max_x = ((px + outer_radius - grid.x0()) / grid.dx()).ceil() as isize + 1;
                let min_y = ((py - outer_radius - grid.y0()) / grid.dy()).floor() as isize - 1;
                let max_y = ((py + outer_radius - grid.y0()) / grid.dy()).ceil() as isize + 1;
                for cy in min_y..=max_y {
                    if cy < 0 || cy as usize >= grid.height() {
                        continue;
                    }
                    for cx in min_x..=max_x {
                        if cx < 0 || cx as usize >= grid.width() {
                            continue;
                        }
                        let index = cy as usize * grid.width() + cx as usize;
                        let (ccx, ccy) = grid.cell_position(cx as usize, cy as usize);
                        let rx = ccx - px;
                        let ry = ccy - py;
                        let along = rx * tx + ry * ty;
                        if along.abs() > sample_step * 1.7 + spacing {
                            continue;
                        }
                        let cross = rx * nx + ry * ny;
                        let rail_distance = (cross.abs() - rail_centre).abs();
                        let q = ((rail_distance - rail_radius) / feather.max(1e-6)).clamp(0.0, 1.0);
                        let rail_profile = 1.0 - q * q * (3.0 - 2.0 * q);
                        // A weak compressed centre joins the pair at resolutions too coarse to
                        // separate rails, while high-resolution output still reads as two ruts.
                        let centre_q = ((cross.abs() - rail_centre * 0.55) / (rail_centre * 0.75))
                            .clamp(0.0, 1.0);
                        let centre_profile =
                            0.30 * (1.0 - centre_q * centre_q * (3.0 - 2.0 * centre_q));
                        let profile = rail_profile.max(centre_profile);
                        if profile <= 0.0 {
                            continue;
                        }
                        let along_falloff = 1.0
                            - ((along.abs() / (sample_step * 1.7 + spacing)).clamp(0.0, 1.0))
                                .powi(2);
                        let amount = event.depth_m * profile * along_falloff;
                        if amount > depression[index] {
                            depression[index] = amount;
                        }
                        normal_x[index] += nx * amount;
                        normal_y[index] += ny * amount;
                    }
                }
            }
        }
    }

    let donor_density = columns.density_kg_m3.clone();
    let donor_grain = columns.grain_radius_m.clone();
    let donor_crust = columns.crust.clone();
    let donor_mass = columns.mass_kg_m2.clone();
    let mut displaced = vec![0.0; grid.len()];
    let mut target_depth = vec![0.0; grid.len()];
    let mut positions = vec![(0.0, 0.0); grid.len()];

    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let index = grid.index(x, y);
            let requested = depression[index];
            if requested <= 0.0 || donor_mass[index] <= 0.0 {
                continue;
            }
            let density = donor_density[index];
            let depth = donor_mass[index] / density;
            let cut = requested.min(depth * 0.82);
            if cut <= 0.0 {
                continue;
            }
            let target = (depth - cut).max(depth * 0.04);
            let mut move_mass = (density * cut * event.berm_fraction).min(donor_mass[index] * 0.30);
            // Do not let the berm removal itself lower bulk density implausibly. If it would,
            // compaction is doing the work instead.
            let minimum_mass_for_density = 0.78 * density * target;
            move_mass = move_mass.min((donor_mass[index] - minimum_mass_for_density).max(0.0));
            let mut remaining = donor_mass[index] - move_mass;
            let mut compacted_density = remaining / target;
            let maximum_density = 850.0;
            if compacted_density > maximum_density {
                let extra = remaining - maximum_density * target;
                move_mass += extra;
                remaining -= extra;
                compacted_density = maximum_density;
            }
            debug_assert!(remaining >= 0.0);
            debug_assert!(compacted_density.is_finite());
            displaced[index] = move_mass;
            target_depth[index] = target;
            positions[index] = grid.cell_position(x, y);
        }
    }

    // Move the berm mass first. Amounts and properties are snapshots, so overlapping contributions
    // do not depend on the order in which paths happened to be rasterised.
    for index in 0..grid.len() {
        let amount = displaced[index];
        if amount <= 0.0 {
            continue;
        }
        let (px, py) = positions[index];
        let mut nx = normal_x[index];
        let mut ny = normal_y[index];
        let len = nx.hypot(ny);
        if len <= 1e-12 {
            // A perfectly centred overlap has no preferred side. Use a deterministic diagonal
            // derived from the cell index rather than randomness outside the event seed.
            let sign = if index % 2 == 0 { 1.0 } else { -1.0 };
            nx = sign * std::f64::consts::FRAC_1_SQRT_2;
            ny = std::f64::consts::FRAC_1_SQRT_2;
        } else {
            nx /= len;
            ny /= len;
        }
        let removed = columns.remove_mass(index, amount);
        debug_assert_eq!(removed, amount);
        let offset = (rail_centre + rail_radius * 1.6).max(grid.dx().min(grid.dy()) * 0.75);
        for side in [-1.0, 1.0] {
            deposit_bilinear(
                grid,
                columns,
                ledger,
                partitions,
                partitions[index],
                px + side * nx * offset,
                py + side * ny * offset,
                amount * 0.5,
                donor_density[index],
                donor_grain[index],
                donor_crust[index],
                ExportKind::Gravity,
            );
        }
    }

    // Then compact the troughs. Mass already removed into berms stays removed; the density update
    // is what turns retained mass into a real surface depression rather than a painted track.
    for index in 0..grid.len() {
        let target = target_depth[index];
        if target <= 0.0 || columns.mass_kg_m2[index] <= 0.0 {
            continue;
        }
        let density = (columns.mass_kg_m2[index] / target).clamp(35.0, 850.0);
        columns.density_kg_m3[index] = density;
        columns.grain_radius_m[index] = (columns.grain_radius_m[index] * 1.08).min(0.01);
        columns.crust[index] = (columns.crust[index] + 0.08 * event.sharpness).min(1.0);
    }

    let mut affected_cells = 0usize;
    let mut requested_sum = 0.0;
    let mut requested_max = 0.0f64;
    for (index, &target) in target_depth.iter().enumerate() {
        if target > 0.0 {
            affected_cells += 1;
            requested_sum += depression[index];
            requested_max = requested_max.max(depression[index]);
        }
    }
    let berm_mass_kg = displaced.iter().sum::<f64>() * grid.cell_area();
    TrackEventReport {
        path_count: paths.len(),
        total_path_length_m: total_path_length,
        mean_path_length_m: total_path_length / paths.len() as f64,
        bounds_m: bounds,
        affected_cells,
        mean_requested_depression_m: if affected_cells > 0 {
            requested_sum / affected_cells as f64
        } else {
            0.0
        },
        max_requested_depression_m: requested_max,
        berm_mass_kg,
    }
}

fn generate_paths(
    grid: &TerrainGrid,
    columns: &SnowColumns,
    event: &TracksEvent,
    seed: u64,
) -> Vec<Vec<(f64, f64)>> {
    let surface = SurfaceAnalysis::snow_surface(grid, columns);
    let spacing = grid.dx().min(grid.dy()).max(0.05);
    let step = (spacing * 1.7).max(event.width_m * 0.5);
    let mut paths = Vec::new();

    // Scan a deterministic stratified subset for viable piste starts. Uniform rejection sampling
    // mostly chose cliffs or ridge tops on real terrain; tracks are recreational/infrastructure
    // features and belong on connected moderate slopes, preferentially lower in the local relief.
    let target_samples = 16_384usize;
    let stride = ((grid.len() / target_samples).max(1) as f64).sqrt().ceil() as usize;
    let mut zmin = f64::INFINITY;
    let mut zmax = f64::NEG_INFINITY;
    for &z in &surface.height {
        zmin = zmin.min(z);
        zmax = zmax.max(z);
    }
    let zrange = (zmax - zmin).max(1.0);
    let mut candidates = Vec::new();
    for y in (stride..grid.height().saturating_sub(stride)).step_by(stride) {
        for x in (stride..grid.width().saturating_sub(stride)).step_by(stride) {
            let index = grid.index(x, y);
            let depth = columns.depth(index);
            let slope = surface.slope_tan(index);
            if depth < event.min_start_depth_m || !(0.07..=0.72).contains(&slope) {
                continue;
            }
            let z01 = (surface.height[index] - zmin) / zrange;
            // A broad preference for 7–24 degree pistes, with lower-elevation terrain weighted
            // higher but not exclusive. This is procedural placement input, not a physical mass rule.
            let slope_score =
                (-((slope - event.preferred_slope_tan) / event.slope_tolerance_tan).powi(2)).exp();
            let lower_score = (1.0 - event.valley_bias) + event.valley_bias * (1.0 - z01);
            let depth_score = (depth / 0.8).clamp(0.35, 1.0);
            // A start at the lower boundary may match every local slope preference yet leave no
            // room for a piste. Prefer starts with plausible downhill runout inside the connected
            // domain. This is geometric placement evidence, not a transport boundary condition.
            let gx = surface.grad_x[index];
            let gy = surface.grad_y[index];
            let glen = gx.hypot(gy).max(1e-9);
            let down_x = -gx / glen;
            let down_y = -gy / glen;
            let (px, py) = grid.cell_position(x, y);
            let mut runout_distance = f64::INFINITY;
            if down_x > 1e-9 {
                runout_distance = runout_distance.min((grid.x1() - px) / down_x);
            } else if down_x < -1e-9 {
                runout_distance = runout_distance.min((px - grid.x0()) / -down_x);
            }
            if down_y > 1e-9 {
                runout_distance = runout_distance.min((grid.y1() - py) / down_y);
            } else if down_y < -1e-9 {
                runout_distance = runout_distance.min((py - grid.y0()) / -down_y);
            }
            let runout = (runout_distance / (event.length_m * 0.55)).clamp(0.0, 1.0);
            let continuity_score = 0.25 + 0.75 * runout;
            let score = slope_score * lower_score * depth_score * continuity_score;
            candidates.push((score, index));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    candidates.truncate(2_048);
    let pool_len = candidates.len().min(512);
    if pool_len == 0 {
        return paths;
    }
    let mut available = candidates[..pool_len].to_vec();
    let mut chosen_metric_positions = Vec::<(f64, f64)>::new();
    let minimum_start_separation = (event.width_m * 4.0).max(event.length_m * 0.08);

    for track in 0..event.count {
        let mut rng =
            DeterministicRng::new(splitmix64(seed ^ (track as u64).wrapping_mul(0x9e37_79b9)));
        if available.is_empty() {
            break;
        }
        // High-scoring starts naturally cluster on the best piste bench. Independent sampling
        // otherwise stamps many copies of nearly the same line. Enforce deterministic spatial
        // diversity first, then relax it if the domain cannot satisfy the separation.
        let mut selected = None;
        for _attempt in 0..32 {
            let choice =
                ((rng.next01() * available.len() as f64) as usize).min(available.len() - 1);
            let (_, candidate_index) = available[choice];
            let cx = candidate_index % grid.width();
            let cy = candidate_index / grid.width();
            let position = grid.cell_position(cx, cy);
            if chosen_metric_positions.iter().all(|&(ox, oy)| {
                (position.0 - ox).hypot(position.1 - oy) >= minimum_start_separation
            }) {
                selected = Some((choice, position));
                break;
            }
        }
        if selected.is_none() {
            let choice =
                ((rng.next01() * available.len() as f64) as usize).min(available.len() - 1);
            let (_, candidate_index) = available[choice];
            let cx = candidate_index % grid.width();
            let cy = candidate_index / grid.width();
            selected = Some((choice, grid.cell_position(cx, cy)));
        }
        let (choice, (cxm, cym)) = selected.expect("non-empty candidate pool");
        let (_, _start_index) = available.swap_remove(choice);
        chosen_metric_positions.push((cxm, cym));
        let start = Some((
            cxm + rng.range(-0.30 * grid.dx(), 0.30 * grid.dx()),
            cym + rng.range(-0.30 * grid.dy(), 0.30 * grid.dy()),
        ));
        let Some((mut px, mut py)) = start else {
            continue;
        };
        let mut path = vec![(px, py)];
        let mut heading: Option<(f64, f64)> = None;
        let mut travelled = 0.0;
        let length = event.length_m * rng.range(0.72, 1.28);
        let turn_wavelength = rng.range(70.0, 125.0);
        let phase_offset = rng.next01();
        let wander_scale = rng.range(0.80, 1.30);
        while travelled < length {
            let Some((cx, cy)) = nearest_cell(grid, px, py) else {
                break;
            };
            let index = grid.index(cx, cy);
            if columns.depth(index) < 0.12 {
                break;
            }
            let gx = surface.grad_x[index];
            let gy = surface.grad_y[index];
            let glen = gx.hypot(gy);
            if glen < 0.035 || glen > 1.15 {
                break;
            }
            let downhill = (-gx / glen, -gy / glen);
            let cross = (-downhill.1, downhill.0);
            // Smooth deterministic wander, biased enough to make tracks human rather than straight
            // numerical fall lines but never independent of slope.
            let phase = phase_offset + travelled / turn_wavelength;
            let wander = ((phase * std::f64::consts::TAU).sin() * 0.42
                + (phase * 2.71 * std::f64::consts::TAU).sin() * 0.13)
                * wander_scale;
            let desired_x = downhill.0 + cross.0 * wander;
            let desired_y = downhill.1 + cross.1 * wander;
            let desired_len = desired_x.hypot(desired_y).max(1e-9);
            let desired = (desired_x / desired_len, desired_y / desired_len);
            let current = if let Some((hx, hy)) = heading {
                let hx = hx * 0.76 + desired.0 * 0.24;
                let hy = hy * 0.76 + desired.1 * 0.24;
                let l = hx.hypot(hy).max(1e-9);
                (hx / l, hy / l)
            } else {
                desired
            };
            heading = Some(current);
            px += current.0 * step;
            py += current.1 * step;
            travelled += step;
            if !grid.contains(px, py) {
                break;
            }
            path.push((px, py));
        }
        if path.len() >= 3 {
            paths.push(path);
        }
    }
    paths
}

fn nearest_cell(grid: &TerrainGrid, x: f64, y: f64) -> Option<(usize, usize)> {
    if !grid.contains(x, y) {
        return None;
    }
    let cx = ((x - grid.x0()) / grid.dx()).floor() as usize;
    let cy = ((y - grid.y0()) / grid.dy()).floor() as usize;
    (cx < grid.width() && cy < grid.height()).then_some((cx, cy))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic::piste_validation_grid;

    #[test]
    fn piste_track_generation_is_spatially_diverse_and_continuous() {
        let grid = piste_validation_grid(512, 512, 1.0, 42).unwrap();
        let mut columns = SnowColumns::empty(grid.len());
        for index in 0..grid.len() {
            columns.add_mass(index, 60.0, 100.0, 0.0001, 0.0);
        }
        let event = TracksEvent {
            count: 14,
            width_m: 0.92,
            depth_m: 0.16,
            length_m: 680.0,
            sharpness: 0.88,
            berm_fraction: 0.24,
            preferred_slope_tan: 0.23,
            slope_tolerance_tan: 0.16,
            valley_bias: 0.62,
            min_start_depth_m: 0.30,
        };
        let paths = generate_paths(&grid, &columns, &event, 123);
        assert!(paths.len() >= 10, "only {} continuous paths", paths.len());
        let mut lengths = Vec::new();
        let mut starts = Vec::new();
        for path in &paths {
            let mut length = 0.0;
            for segment in path.windows(2) {
                length += (segment[1].0 - segment[0].0).hypot(segment[1].1 - segment[0].1);
            }
            lengths.push(length);
            starts.push(path[0]);
        }
        let mean_length = lengths.iter().sum::<f64>() / lengths.len() as f64;
        assert!(
            mean_length > 180.0,
            "mean domain-limited path length {mean_length}"
        );
        assert!(lengths.iter().filter(|&&length| length > 240.0).count() >= 5);
        let mut separated = 0usize;
        let mut pairs = 0usize;
        for (i, &a) in starts.iter().enumerate() {
            for &b in &starts[i + 1..] {
                pairs += 1;
                separated += usize::from((a.0 - b.0).hypot(a.1 - b.1) > 35.0);
            }
        }
        assert!(
            separated * 2 >= pairs,
            "only {separated}/{pairs} start pairs separated by more than 35 m"
        );
    }
}
