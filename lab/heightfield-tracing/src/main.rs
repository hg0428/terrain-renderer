//! Command-line harness for the heightfield tracing experiment.
//!
//! Examples:
//!   cargo run --release -p heightfield-tracing -- bake-grid --cells 4096
//!   cargo run --release -p heightfield-tracing -- validate --rays 2000
//!   cargo run --release -p heightfield-tracing -- bake-horizon --azimuths 16
//!   cargo run --release -p heightfield-tracing -- render --width 1920 --height 1080

use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use glam::DVec3;
use heightfield_tracing::asset::{CookedTerrain, load_grid_cache, save_grid_cache};
use heightfield_tracing::render::{
    Camera, LabLighting, RenderOptions, SkyMode, SunMode, latlon_to_grid,
    measure_indirect_significance, render_reference_image, sun_direction, write_debug_views,
};
use heightfield_tracing::sky::{
    HorizonMap, load_horizon_cache, load_sky_cache, save_horizon_cache, save_sky_cache,
};
use serde_json::json;

const DEFAULT_ASSET: &str = "target/regional-elevation/rosengarten-terrain";
const DEFAULT_GRID: &str = "target/heightfield-tracing/rosengarten-4096x4096-10m.grid";
const DEFAULT_HORIZON: &str = "target/heightfield-tracing/horizon-exact-16x160m.horizon";
const DEFAULT_OUT: &str = "target/heightfield-tracing";
const CENTRE_LAT: f64 = 46.455;
const CENTRE_LON: f64 = 11.670;
const RADIUS: f64 = 6_371_000.0;

fn main() {
    let _ = env_logger::try_init();
    if let Err(error) = run() {
        eprintln!("heightfield-tracing: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(command) = args.first().map(String::as_str) else {
        return Err(usage());
    };
    match command {
        "bake-grid" => bake_grid(&args[1..]),
        "validate" => validate(&args[1..]),
        "bake-horizon" => bake_horizon(&args[1..]),
        "validate-horizon" => validate_horizon(&args[1..]),
        "measure-horizon" => measure_horizon(&args[1..]),
        "measure-sun-refinement" => measure_sun_refinement(&args[1..]),
        "bake-sky" => bake_sky(&args[1..]),
        "measure-sky" => measure_sky(&args[1..]),
        "render" => render(&args[1..]),
        "measure-indirect" => measure_indirect(&args[1..]),
        "gpu-bench" => gpu_bench(&args[1..]),
        "gpu-tap-bench" => gpu_tap_bench(&args[1..]),
        "gpu-sparse-refinement" => gpu_sparse_refinement(&args[1..]),
        "gpu-sky-tap-bench" => gpu_sky_tap_bench(&args[1..]),
        "compare-images" => compare_images_command(&args[1..]),
        _ => Err(usage()),
    }
}

fn usage() -> String {
    "usage: heightfield-tracing <bake-grid|validate|bake-horizon|validate-horizon|measure-horizon|measure-sun-refinement|bake-sky|measure-sky|render|measure-indirect|gpu-bench|gpu-tap-bench|gpu-sparse-refinement|gpu-sky-tap-bench|compare-images> [options]".into()
}

/// Rejects misspelled or unexpected options. The reports are measurements, so silently ignoring
/// an option would be worse than failing before doing any work.
fn check_args(args: &[String], value_flags: &[&str], boolean_flags: &[&str]) -> Result<(), String> {
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if !flag.starts_with("--") {
            return Err(format!("unexpected positional argument `{flag}`"));
        }
        if boolean_flags.contains(&flag) {
            i += 1;
            continue;
        }
        if !value_flags.contains(&flag) {
            return Err(format!("unknown option `{flag}`"));
        }
        if i + 1 >= args.len() {
            return Err(format!("option `{flag}` needs a value"));
        }
        i += 2;
    }
    Ok(())
}

fn bake_grid(args: &[String]) -> Result<(), String> {
    check_args(
        args,
        &["--asset", "--out", "--cells", "--spacing", "--lat", "--lon"],
        &[],
    )?;
    let asset = value(args, "--asset").unwrap_or_else(|| DEFAULT_ASSET.into());
    let out = value(args, "--out").unwrap_or_else(|| DEFAULT_GRID.into());
    let cells = parse_usize(args, "--cells", 4096)?;
    let spacing = parse_f64(args, "--spacing", 10.0)?;
    let lat = parse_f64(args, "--lat", CENTRE_LAT)?;
    let lon = parse_f64(args, "--lon", CENTRE_LON)?;
    let started = Instant::now();
    let terrain = CookedTerrain::load(&asset).map_err(|e| format!("loading {asset}: {e}"))?;
    eprintln!(
        "loaded catalog: {} tiles; baking {cells}x{cells} at {spacing} m",
        terrain.tile_count()
    );
    let bake = terrain
        .bake_local_grid(lat, lon, cells, spacing)
        .map_err(|e| format!("sampling cooked terrain: {e}"))?;
    save_grid_cache(&out, &bake).map_err(|e| format!("writing {out}: {e}"))?;
    let deep = bake
        .level_histogram
        .iter()
        .enumerate()
        .map(|(level, count)| json!({"level": level, "samples": count}))
        .collect::<Vec<_>>();
    let report = json!({
        "asset": asset,
        "grid": out,
        "cells": cells,
        "spacing_m": spacing,
        "center": {"latitude": lat, "longitude": lon},
        "min_height_m": bake.min_height_m,
        "max_height_m": bake.max_height_m,
        "bare_samples": bake.bare_samples,
        "cached_pages": terrain.cached_page_count(),
        "cached_page_bytes": terrain.cached_page_bytes(),
        "level_histogram": deep,
        "bake_cpu_seconds": started.elapsed().as_secs_f64(),
        "grid_bytes": bake.grid.height_bytes(),
        "pyramid_bytes": bake.grid.pyramid_bytes(),
    });
    write_report(DEFAULT_OUT, "bake-grid.json", &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn validate(args: &[String]) -> Result<(), String> {
    check_args(args, &["--grid", "--rays"], &[])?;
    let bake = load_grid(args)?;
    let grid = &bake.grid;
    let rays = parse_usize(args, "--rays", 2_000)?;
    let started_reference = Instant::now();
    let mut mismatches = 0usize;
    let mut hit_distance_error = 0.0f64;
    let mut reference_leaves = 0u64;
    let mut accelerated_leaves = 0u64;
    let mut accelerated_nodes = 0u64;
    let mut fixed_misses = 0usize;
    let mut fixed_false = 0usize;
    let mut occluded_count = 0usize;
    let mut reference_time = std::time::Duration::ZERO;
    let mut accelerated_time = std::time::Duration::ZERO;
    let mut fixed_time = std::time::Duration::ZERO;
    let started_all = Instant::now();
    let _ = started_reference;
    for i in 0..rays {
        let (origin, direction) = validation_ray(grid, i);
        let t = Instant::now();
        let reference_measurement = grid.measure_reference(origin, direction, 0.0, f64::INFINITY);
        let reference_hit = reference_measurement.hit;
        reference_time += t.elapsed();
        let t = Instant::now();
        let accelerated_measurement =
            grid.measure_hierarchical_persistent(origin, direction, 0.0, f64::INFINITY);
        let accelerated_hit = accelerated_measurement.hit;
        accelerated_time += t.elapsed();
        let t = Instant::now();
        let fixed = grid.occluded_fixed_step(origin, direction, 0.0, f64::INFINITY, grid.spacing());
        fixed_time += t.elapsed();
        let reference = reference_hit.is_some();
        occluded_count += usize::from(reference);
        if let (Some(a), Some(b)) = (reference_hit, accelerated_hit) {
            hit_distance_error = hit_distance_error.max((a.distance - b.distance).abs());
        }
        if reference != accelerated_hit.is_some() {
            mismatches += 1;
        }
        if fixed && !reference {
            fixed_false += 1;
        }
        if !fixed && reference {
            fixed_misses += 1;
        }
        reference_leaves += u64::from(reference_measurement.leaf_tests);
        accelerated_leaves += u64::from(accelerated_measurement.leaf_tests);
        accelerated_nodes += u64::from(accelerated_measurement.node_tests);
    }
    let report = json!({
        "rays": rays,
        "occluded_rays": occluded_count,
        "reference_vs_hierarchical_boolean_mismatches": mismatches,
        "reference_vs_hierarchical_closest_hit_max_distance_error_m": hit_distance_error,
        "fixed_step_false_lit": fixed_misses,
        "fixed_step_false_shadowed": fixed_false,
        "hierarchical_method": "persistent-quadtree-exact",
        "reference_leaf_tests_total": reference_leaves,
        "reference_leaf_tests_mean_per_ray": reference_leaves as f64 / rays.max(1) as f64,
        "hierarchical_leaf_tests_total": accelerated_leaves,
        "hierarchical_leaf_tests_mean_per_ray": accelerated_leaves as f64 / rays.max(1) as f64,
        "hierarchical_node_tests_total": accelerated_nodes,
        "hierarchical_node_tests_mean_per_ray": accelerated_nodes as f64 / rays.max(1) as f64,
        "reference_cpu_ms_total": reference_time.as_secs_f64() * 1e3,
        "hierarchical_cpu_ms_total": accelerated_time.as_secs_f64() * 1e3,
        "fixed_step_cpu_ms_total": fixed_time.as_secs_f64() * 1e3,
        "reference_cpu_us_per_ray": reference_time.as_secs_f64() * 1e6 / rays as f64,
        "hierarchical_cpu_us_per_ray": accelerated_time.as_secs_f64() * 1e6 / rays as f64,
        "fixed_step_cpu_us_per_ray": fixed_time.as_secs_f64() * 1e6 / rays as f64,
        "wall_seconds": started_all.elapsed().as_secs_f64(),
    });
    write_report(DEFAULT_OUT, "validate.json", &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn bake_horizon(args: &[String]) -> Result<(), String> {
    check_args(
        args,
        &[
            "--grid",
            "--out",
            "--azimuths",
            "--stride",
            "--max-distance",
        ],
        &["--dense-samples"],
    )?;
    let bake = load_grid(args)?;
    let out = value(args, "--out").unwrap_or_else(|| DEFAULT_HORIZON.into());
    let azimuths = parse_usize(args, "--azimuths", 16)?;
    let stride = parse_usize(args, "--stride", 16)?;
    let max_distance = parse_f64(args, "--max-distance", 25_000.0)?;
    let started = Instant::now();
    let cache = if args.iter().any(|arg| arg == "--dense-samples") {
        HorizonMap::bake(&bake.grid, stride, azimuths, max_distance)
    } else {
        HorizonMap::bake_hierarchical(&bake.grid, stride, azimuths, max_distance)
    };
    save_horizon_cache(&out, &cache).map_err(|e| format!("writing {out}: {e}"))?;
    let report = json!({
        "horizon": out,
        "azimuths": azimuths,
        "stride_cells": stride,
        "texels": cache.width * cache.width,
        "bytes": cache.bytes(),
        "bake_step_m": cache.bake_step_m,
        "bake_method": if cache.bake_step_m == 0.0 { "exact-hierarchical" } else { "dense-samples" },
        "max_distance_m": max_distance,
        "bake_cpu_seconds": started.elapsed().as_secs_f64(),
    });
    write_report(DEFAULT_OUT, "bake-horizon.json", &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn validate_horizon(args: &[String]) -> Result<(), String> {
    check_args(
        args,
        &["--grid", "--positions", "--azimuths", "--max-distance"],
        &[],
    )?;
    let bake = load_grid(args)?;
    let grid = &bake.grid;
    let positions = parse_usize(args, "--positions", 64)?;
    let azimuths = parse_usize(args, "--azimuths", 16)?;
    let max_distance = parse_f64(args, "--max-distance", 25_000.0)?;
    let mut max_error = 0.0f64;
    let mut mean_error = 0.0f64;
    let mut count = 0usize;
    let mut reference_time = std::time::Duration::ZERO;
    let mut accelerated_time = std::time::Duration::ZERO;
    for i in 0..positions {
        let x = grid.spacing() * (12.0 + lattice(i, 0.7548776662) * (grid.cells() - 24) as f64);
        let y = grid.spacing() * (12.0 + lattice(i, 0.5698402909) * (grid.cells() - 24) as f64);
        let origin = DVec3::new(x, y, grid.sample(x, y) + 0.05);
        for az in 0..azimuths {
            let azimuth =
                (az as f64 + lattice(i, 0.4142135624)) * std::f64::consts::TAU / azimuths as f64;
            let started = Instant::now();
            let reference = grid.horizon_slope_reference(origin, azimuth, max_distance);
            reference_time += started.elapsed();
            let started = Instant::now();
            let accelerated = grid.horizon_slope_hierarchical(origin, azimuth, max_distance);
            accelerated_time += started.elapsed();
            let error = (reference - accelerated).abs();
            max_error = max_error.max(error);
            mean_error += error;
            count += 1;
        }
    }
    mean_error /= count.max(1) as f64;
    let report = json!({
        "positions": positions,
        "azimuths_per_position": azimuths,
        "horizon_rays": count,
        "max_distance_m": max_distance,
        "max_slope_error": max_error,
        "mean_slope_error": mean_error,
        "reference_cpu_ms_total": reference_time.as_secs_f64() * 1e3,
        "hierarchical_cpu_ms_total": accelerated_time.as_secs_f64() * 1e3,
        "reference_cpu_us_per_ray": reference_time.as_secs_f64() * 1e6 / count.max(1) as f64,
        "hierarchical_cpu_us_per_ray": accelerated_time.as_secs_f64() * 1e6 / count.max(1) as f64,
    });
    write_report(DEFAULT_OUT, "validate-horizon.json", &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn measure_horizon(args: &[String]) -> Result<(), String> {
    check_args(
        args,
        &["--grid", "--horizon", "--positions", "--directions"],
        &["--quantize8", "--quantized8"],
    )?;
    let bake = load_grid(args)?;
    let horizon_path = value(args, "--horizon").unwrap_or_else(|| DEFAULT_HORIZON.into());
    let cache =
        load_horizon_cache(&horizon_path).map_err(|e| format!("loading {horizon_path}: {e}"))?;
    let quantized8 = args
        .iter()
        .any(|arg| arg == "--quantize8" || arg == "--quantized8");
    let cache = if quantized8 {
        cache.quantized8()
    } else {
        cache
    };
    let positions = parse_usize(args, "--positions", 128)?;
    let directions = parse_usize(args, "--directions", 48)?;
    let started = Instant::now();
    let error = heightfield_tracing::sky::benchmark_horizon_cache(
        &bake.grid, &cache, positions, directions,
    );
    let report = json!({
        "horizon": horizon_path,
        "positions": positions,
        "directions_per_position": directions,
        "rays": error.rays,
        "binary_visibility_mae": error.visibility_mae,
        "false_lit": error.false_lit,
        "false_lit_rate": error.false_lit_rate(),
        "false_lit_within_500m": error.false_lit_within_500m,
        "false_lit_500m_to_2km": error.false_lit_500m_to_2km,
        "false_lit_at_or_beyond_2km": error.false_lit_at_or_beyond_2km,
        "false_shadowed": error.false_shadowed,
        "false_shadow_rate": error.false_shadow_rate(),
        "cosine_visibility_mae": error.cosine_fraction_mae,
        "cosine_visibility_rmse": error.cosine_fraction_rmse,
        "bent_normal_mean_angle_error_degrees": error.bent_normal_mean_angle_degrees,
        "bent_normal_max_angle_error_degrees": error.bent_normal_max_angle_degrees,
        "cache_bytes": cache.bytes(),
        "quantized8": quantized8,
        "measure_cpu_seconds": started.elapsed().as_secs_f64(),
    });
    write_report(DEFAULT_OUT, "measure-horizon.json", &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn measure_sun_refinement(args: &[String]) -> Result<(), String> {
    check_args(
        args,
        &[
            "--grid",
            "--horizon",
            "--positions",
            "--azimuth",
            "--cascade-distance",
        ],
        &["--quantize8", "--quantized8"],
    )?;
    let bake = load_grid(args)?;
    let horizon_path = value(args, "--horizon").unwrap_or_else(|| DEFAULT_HORIZON.into());
    let loaded =
        load_horizon_cache(&horizon_path).map_err(|e| format!("loading {horizon_path}: {e}"))?;
    let quantized8 = args
        .iter()
        .any(|arg| arg == "--quantize8" || arg == "--quantized8");
    let cache = if quantized8 {
        loaded.quantized8()
    } else {
        loaded
    };
    let positions = parse_usize(args, "--positions", 512)?;
    let azimuth = parse_f64(args, "--azimuth", 200.0)?;
    let cascade_distance_m = parse_f64(args, "--cascade-distance", 0.0)?;
    if cascade_distance_m < 0.0 || !cascade_distance_m.is_finite() {
        return Err(format!(
            "--cascade-distance must be a finite nonnegative distance, got {cascade_distance_m}"
        ));
    }
    if cascade_distance_m > 0.0 && cache.distance_codes.is_none() {
        return Err("--cascade-distance requires a version-2 horizon cache with distance metadata; rebake the cache".into());
    }
    let elevations: [f64; 4] = [5.0, 10.0, 20.0, 30.0];
    let margins_degrees: [f64; 9] = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0];
    #[derive(Default)]
    struct Row {
        rays: usize,
        cache_false_lit: usize,
        cache_false_lit_within_500m: usize,
        cache_false_lit_500m_to_2km: usize,
        cache_false_lit_at_or_beyond_2km: usize,
        cache_false_shadowed: usize,
        hybrid_false_lit: usize,
        hybrid_false_lit_within_500m: usize,
        hybrid_false_lit_500m_to_2km: usize,
        hybrid_false_lit_at_or_beyond_2km: usize,
        hybrid_false_shadowed: usize,
        near_shadowed: usize,
        near_owned: usize,
        refined: usize,
        refined_node_tests: u64,
        refined_leaf_tests: u64,
    }
    let mut rows = elevations
        .iter()
        .flat_map(|elevation| {
            margins_degrees
                .iter()
                .map(move |margin| (*elevation, *margin, Row::default()))
        })
        .collect::<Vec<_>>();
    let started = Instant::now();
    for i in 0..positions {
        let rx = lattice(i, 0.7548776662);
        let ry = lattice(i, 0.5698402909);
        let x = bake.grid.spacing() * (8.0 + rx * (bake.grid.cells() - 16) as f64);
        let y = bake.grid.spacing() * (8.0 + ry * (bake.grid.cells() - 16) as f64);
        let z = bake.grid.sample(x, y);
        let normal = bake.grid.normal(x, y);
        let origin = DVec3::new(x, y, z) + normal * 0.05;
        for elevation_degrees in elevations {
            let direction = sun_direction(azimuth, elevation_degrees);
            let trace =
                bake.grid
                    .measure_hierarchical_persistent(origin, direction, 0.0, f64::INFINITY);
            let truth_hit = trace.hit;
            let truth = truth_hit.is_none();
            let horizontal = direction.x.hypot(direction.y);
            let elevation = direction.z.atan2(horizontal);
            let horizon = cache.horizon_angle(origin.x, origin.y, direction.y.atan2(direction.x));
            let delta = elevation - horizon;
            let cache_prediction = delta > 0.0;
            let cache_azimuth = direction.y.atan2(direction.x);
            let horizon_distance =
                cache.conservative_horizon_distance(origin.x, origin.y, cache_azimuth);
            let cascade_horizontal_m = cascade_distance_m * horizontal;
            let horizon_is_near_owned = cascade_distance_m > 0.0
                && horizon_distance
                    .is_some_and(|distance| f64::from(distance) < cascade_horizontal_m);
            let near_occluded = cascade_distance_m > 0.0
                && bake.grid.occluded_hierarchical_persistent(
                    origin,
                    direction,
                    0.0,
                    cascade_distance_m,
                );
            for (row_elevation, margin_degrees, row) in &mut rows {
                if *row_elevation != elevation_degrees {
                    continue;
                }
                let margin = (*margin_degrees).to_radians();
                row.rays += 1;
                match (truth, cache_prediction) {
                    (false, true) => {
                        row.cache_false_lit += 1;
                        let distance = truth_hit.map(|hit| hit.distance).unwrap_or(0.0);
                        if distance < 500.0 {
                            row.cache_false_lit_within_500m += 1;
                        } else if distance < 2_000.0 {
                            row.cache_false_lit_500m_to_2km += 1;
                        } else {
                            row.cache_false_lit_at_or_beyond_2km += 1;
                        }
                    }
                    (true, false) => row.cache_false_shadowed += 1,
                    _ => {}
                }
                let prediction = if cascade_distance_m > 0.0 && near_occluded {
                    row.near_shadowed += 1;
                    false
                } else if cascade_distance_m > 0.0 && horizon_is_near_owned {
                    // Optimistic ownership experiment: skip the far decision when the endpoint
                    // maxima were formed near. This is intentionally not conservative—the distance
                    // of a maximum does not bound lower far horizons under interpolation—but it
                    // measures how much refinement correct ownership could potentially remove.
                    row.near_owned += 1;
                    true
                } else if delta.abs() <= margin {
                    row.refined += 1;
                    let direct = if cascade_distance_m > 0.0 {
                        bake.grid.measure_hierarchical_persistent(
                            origin,
                            direction,
                            cascade_distance_m,
                            f64::INFINITY,
                        )
                    } else {
                        trace
                    };
                    row.refined_node_tests += u64::from(direct.node_tests);
                    row.refined_leaf_tests += u64::from(direct.leaf_tests);
                    direct.hit.is_none()
                } else {
                    cache_prediction
                };
                match (truth, prediction) {
                    (false, true) => {
                        row.hybrid_false_lit += 1;
                        let distance = truth_hit.map(|hit| hit.distance).unwrap_or(0.0);
                        if distance < 500.0 {
                            row.hybrid_false_lit_within_500m += 1;
                        } else if distance < 2_000.0 {
                            row.hybrid_false_lit_500m_to_2km += 1;
                        } else {
                            row.hybrid_false_lit_at_or_beyond_2km += 1;
                        }
                    }
                    (true, false) => row.hybrid_false_shadowed += 1,
                    _ => {}
                }
            }
        }
    }
    let rows_json = rows.iter().map(|(elevation, margin, row)| json!({
        "sun_elevation_degrees": elevation,
        "margin_degrees": margin,
        "rays": row.rays,
        "near_shadowed_rays": row.near_shadowed,
        "near_owned_clear_rays": row.near_owned,
        "refined_rays": row.refined,
        "refinement_rate": row.refined as f64 / row.rays.max(1) as f64,
        "refined_mean_node_tests": row.refined_node_tests as f64 / row.refined.max(1) as f64,
        "refined_mean_leaf_tests": row.refined_leaf_tests as f64 / row.refined.max(1) as f64,
        "cache_false_lit": row.cache_false_lit,
        "cache_false_lit_rate": row.cache_false_lit as f64 / row.rays.max(1) as f64,
        "cache_false_lit_within_500m": row.cache_false_lit_within_500m,
        "cache_false_lit_500m_to_2km": row.cache_false_lit_500m_to_2km,
        "cache_false_lit_at_or_beyond_2km": row.cache_false_lit_at_or_beyond_2km,
        "cache_false_shadowed": row.cache_false_shadowed,
        "cache_false_shadow_rate": row.cache_false_shadowed as f64 / row.rays.max(1) as f64,
        "hybrid_false_lit": row.hybrid_false_lit,
        "hybrid_false_lit_rate": row.hybrid_false_lit as f64 / row.rays.max(1) as f64,
        "hybrid_false_lit_within_500m": row.hybrid_false_lit_within_500m,
        "hybrid_false_lit_500m_to_2km": row.hybrid_false_lit_500m_to_2km,
        "hybrid_false_lit_at_or_beyond_2km": row.hybrid_false_lit_at_or_beyond_2km,
        "hybrid_false_shadowed": row.hybrid_false_shadowed,
        "hybrid_false_shadow_rate": row.hybrid_false_shadowed as f64 / row.rays.max(1) as f64,
    })).collect::<Vec<_>>();
    let report = json!({
        "horizon": horizon_path,
        "positions": positions,
        "sun_azimuth_degrees": azimuth,
        "sun_elevations_degrees": elevations,
        "quantized8": quantized8,
        "cascade_distance_m": cascade_distance_m,
        "cascade_ownership_model": if cascade_distance_m > 0.0 {
            "ideal-exact-near-oracle-plus-nonconservative-argmax-distance-skip"
        } else {
            "none"
        },
        "cascade_ownership_conservative": cascade_distance_m <= 0.0,
        "cascade_ownership_note": "when enabled, the experiment is optimistic: the stored distance belongs to the endpoint maximum horizon and does not bound lower far horizons under interpolation",
        "margins": rows_json,
        "measure_cpu_seconds": started.elapsed().as_secs_f64(),
    });
    write_report(DEFAULT_OUT, "measure-sun-refinement.json", &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn bake_sky(args: &[String]) -> Result<(), String> {
    check_args(
        args,
        &["--grid", "--out", "--texel", "--samples", "--offset"],
        &[],
    )?;
    let bake = load_grid(args)?;
    let texel = parse_f64(args, "--texel", 80.0)?;
    if !texel.is_finite() || texel <= 0.0 {
        return Err(format!("--texel must be positive and finite, got {texel}"));
    }
    let stride = texel_stride(&bake.grid, texel)?;
    let samples = parse_usize(args, "--samples", 64)?;
    let offset = parse_f64(args, "--offset", 0.08)?;
    let out = value(args, "--out").unwrap_or_else(|| {
        format!("target/heightfield-tracing/sky-{samples}samples-{texel:.0}m.sky")
    });
    let started = Instant::now();
    let cache = heightfield_tracing::sky::SkyMap::bake(&bake.grid, stride, samples, offset);
    let bake_cpu_seconds = started.elapsed().as_secs_f64();
    save_sky_cache(&out, &cache).map_err(|e| format!("writing {out}: {e}"))?;
    let report = json!({
        "out": out,
        "width": cache.width,
        "stride_cells": cache.stride_cells,
        "spacing_m": cache.spacing_m,
        "sample_count": cache.sample_count,
        "surface_offset_m": cache.surface_offset_m,
        "f32_bytes": cache.bytes_f32(),
        "packed_rgba8_bytes": cache.bytes_packed_rgba8(),
        "bake_cpu_seconds": bake_cpu_seconds,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn measure_sky(args: &[String]) -> Result<(), String> {
    check_args(
        args,
        &[
            "--grid",
            "--sky",
            "--positions",
            "--samples",
            "--truth-offset",
        ],
        &[],
    )?;
    let bake = load_grid(args)?;
    let sky_path = value(args, "--sky")
        .unwrap_or_else(|| "target/heightfield-tracing/sky-64samples-80m.sky".into());
    let cache = load_sky_cache(&sky_path).map_err(|e| format!("loading {sky_path}: {e}"))?;
    let positions = parse_usize(args, "--positions", 256)?;
    let samples = parse_usize(args, "--samples", cache.sample_count)?;
    let started = Instant::now();
    let truth_offset = if let Some(raw) = value(args, "--truth-offset") {
        raw.parse::<f64>()
            .map_err(|_| format!("--truth-offset must be numeric, got {raw}"))?
    } else {
        cache.surface_offset_m
    };
    if !truth_offset.is_finite() || truth_offset < 0.0 {
        return Err(format!(
            "--truth-offset must be finite and nonnegative, got {truth_offset}"
        ));
    }
    let error = heightfield_tracing::sky::measure_sky_map_with_truth_offset(
        &bake.grid,
        &cache,
        positions,
        samples,
        truth_offset,
    );
    let report = json!({
        "sky": sky_path,
        "positions": positions,
        "direct_samples_per_position": samples,
        "cache_sample_count": cache.sample_count,
        "spacing_m": cache.spacing_m,
        "cache_surface_offset_m": cache.surface_offset_m,
        "direct_truth_surface_offset_m": truth_offset,
        "cosine_visibility_bias_cache_minus_direct": error.cosine_visibility_bias,
        "cosine_visibility_mae": error.cosine_visibility_mae,
        "cosine_visibility_rmse": error.cosine_visibility_rmse,
        "cosine_visibility_p95_error": error.cosine_visibility_p95_error,
        "cosine_visibility_max_error": error.cosine_visibility_max_error,
        "bent_normal_mean_angle_error_degrees": error.bent_normal_mean_angle_degrees,
        "bent_normal_p95_angle_error_degrees": error.bent_normal_p95_angle_degrees,
        "bent_normal_max_angle_error_degrees": error.bent_normal_max_angle_degrees,
        "steep_positions_normal_z_below_0_8": error.steep_positions,
        "steep_cosine_visibility_mae": error.steep_cosine_visibility_mae,
        "steep_cosine_visibility_p95_error": error.steep_cosine_visibility_p95_error,
        "steep_bent_normal_mean_angle_error_degrees": error.steep_bent_normal_mean_angle_degrees,
        "f32_bytes": cache.bytes_f32(),
        "packed_rgba8_bytes": cache.bytes_packed_rgba8(),
        "measure_cpu_seconds": started.elapsed().as_secs_f64(),
    });
    write_report(DEFAULT_OUT, "measure-sky.json", &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn render(args: &[String]) -> Result<(), String> {
    check_args(
        args,
        &[
            "--grid",
            "--horizon",
            "--sky",
            "--width",
            "--height",
            "--stem",
            "--sky-samples",
            "--sun-margin",
            "--sun-cascade-distance",
        ],
        &["--direct-sky", "--quantize8", "--quantized8", "--sun-cache"],
    )?;
    let bake = load_grid(args)?;
    let grid = &bake.grid;
    let width = parse_usize(args, "--width", 1920)?;
    let height = parse_usize(args, "--height", 1080)?;
    let stem = value(args, "--stem").unwrap_or_else(|| "summit".into());
    let use_direct_sky = args.iter().any(|arg| arg == "--direct-sky");
    let sky_path = value(args, "--sky");
    if use_direct_sky && sky_path.is_some() {
        return Err("--direct-sky and --sky are mutually exclusive".into());
    }
    let use_sun_cache = args.iter().any(|arg| arg == "--sun-cache");
    let sun_cascade_distance_m = parse_f64(args, "--sun-cascade-distance", 0.0)?;
    if sun_cascade_distance_m < 0.0 || !sun_cascade_distance_m.is_finite() {
        return Err(format!(
            "--sun-cascade-distance must be finite and nonnegative, got {sun_cascade_distance_m}"
        ));
    }
    if sun_cascade_distance_m > 0.0 && !use_sun_cache {
        return Err("--sun-cascade-distance requires --sun-cache".into());
    }
    let horizon_path = value(args, "--horizon").unwrap_or_else(|| DEFAULT_HORIZON.into());
    let quantized8 = args
        .iter()
        .any(|arg| arg == "--quantize8" || arg == "--quantized8");
    let needs_horizon = use_sun_cache || (!use_direct_sky && sky_path.is_none());
    let cache = if needs_horizon {
        let loaded = load_horizon_cache(&horizon_path)
            .map_err(|e| format!("loading {horizon_path}: {e}"))?;
        let cache = if quantized8 {
            loaded.quantized8()
        } else {
            loaded
        };
        if sun_cascade_distance_m > 0.0 && cache.distance_codes.is_none() {
            return Err(
                "--sun-cascade-distance requires a version-2 horizon cache with distance metadata; rebake the cache"
                    .into(),
            );
        }
        Some(cache)
    } else {
        None
    };
    let sky_cache = if let Some(path) = &sky_path {
        Some(load_sky_cache(path).map_err(|e| format!("loading {path}: {e}"))?)
    } else {
        None
    };
    let lighting = LabLighting::summit_like();
    let options = RenderOptions {
        width,
        height,
        camera: summit_camera(&bake),
        lighting,
        sky: if use_direct_sky {
            SkyMode::Direct {
                samples: parse_usize(args, "--sky-samples", 24)?,
            }
        } else if let Some(sky_cache) = &sky_cache {
            SkyMode::PreintegratedCache(sky_cache)
        } else {
            SkyMode::HorizonCache(cache.as_ref().expect("cache loaded unless direct sky"))
        },
        sun: if use_sun_cache {
            SunMode::HorizonCacheRefined {
                cache: cache
                    .as_ref()
                    .expect("horizon cache loaded for sun refinement"),
                margin_degrees: parse_f64(args, "--sun-margin", 2.0)?,
                cascade_distance_m: sun_cascade_distance_m,
            }
        } else {
            SunMode::Direct
        },
        surface_offset_m: 0.08,
        include_cheap_indirect: true,
    };
    let started = Instant::now();
    let image = render_reference_image(grid, options);
    let elapsed = started.elapsed();
    write_debug_views(&image, DEFAULT_OUT, &stem, 0.00012)
        .map_err(|e| format!("writing debug views: {e}"))?;
    let hits = image.pixels.iter().filter(|p| p.hit).count();
    let lit = image
        .pixels
        .iter()
        .filter(|p| p.hit && p.sun_visibility > 0.5)
        .count();
    let mean_sky = image
        .pixels
        .iter()
        .filter(|p| p.hit)
        .map(|p| f64::from(p.sky_cosine_visibility))
        .sum::<f64>()
        / hits.max(1) as f64;
    let refined = image
        .pixels
        .iter()
        .filter(|p| p.hit && p.sun_refined != 0)
        .count();
    let near_shadowed = image
        .pixels
        .iter()
        .filter(|p| p.hit && p.sun_near_shadowed != 0)
        .count();
    let near_owned_clear = image
        .pixels
        .iter()
        .filter(|p| p.hit && p.sun_near_owned_clear != 0)
        .count();
    let report = json!({
        "width": width,
        "height": height,
        "stem": stem,
        "sky_mode": if use_direct_sky { "direct" } else if sky_cache.is_some() { "preintegrated-sky-cache" } else if quantized8 { "horizon-cache-quantized8" } else { "horizon-cache" },
        "hit_pixels": hits,
        "sunlit_pixels": lit,
        "sun_mode": if use_sun_cache { "horizon-cache-refined" } else { "direct" },
        "sun_margin_degrees": parse_f64(args, "--sun-margin", 2.0)?,
        "sun_cascade_distance_m": sun_cascade_distance_m,
        "sun_near_shadowed_pixels": near_shadowed,
        "sun_near_owned_clear_pixels": near_owned_clear,
        "sun_refined_pixels": refined,
        "sun_refined_fraction_of_hits": refined as f64 / hits.max(1) as f64,
        "mean_sky_cosine_visibility": mean_sky,
        "render_cpu_seconds": elapsed.as_secs_f64(),
        "render_cpu_ms_per_mpixel": elapsed.as_secs_f64() * 1e3 / (width * height) as f64 * 1e6,
    });
    write_report(DEFAULT_OUT, &format!("{stem}-render.json"), &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn measure_indirect(args: &[String]) -> Result<(), String> {
    check_args(
        args,
        &["--grid", "--points", "--directions", "--distance"],
        &[],
    )?;
    let bake = load_grid(args)?;
    let points = parse_usize(args, "--points", 256)?;
    let directions = parse_usize(args, "--directions", 24)?;
    let distance = parse_f64(args, "--distance", 1_000.0)?;
    let started = Instant::now();
    let measurement = measure_indirect_significance(
        &bake.grid,
        LabLighting::summit_like(),
        points,
        directions,
        distance,
    );
    let report = serde_json::to_value(&measurement).map_err(|e| e.to_string())?;
    let report = json!({
        "measurement": report,
        "measure_cpu_seconds": started.elapsed().as_secs_f64(),
    });
    write_report(DEFAULT_OUT, "measure-indirect.json", &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn gpu_bench(args: &[String]) -> Result<(), String> {
    check_args(
        args,
        &["--grid", "--width", "--height", "--iterations"],
        &[],
    )?;
    let bake = load_grid(args)?;
    let report = heightfield_tracing::gpu_bench::run(
        &bake.grid,
        parse_usize(args, "--width", 1920)?,
        parse_usize(args, "--height", 1080)?,
        parse_usize(args, "--iterations", 30)?,
    )?;
    write_report(DEFAULT_OUT, "gpu-bench.json", &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn gpu_tap_bench(args: &[String]) -> Result<(), String> {
    check_args(
        args,
        &["--grid", "--horizon", "--width", "--height", "--iterations"],
        &["--camera-view"],
    )?;
    let bake = load_grid(args)?;
    let horizon_path = value(args, "--horizon").unwrap_or_else(|| DEFAULT_HORIZON.into());
    let cache =
        load_horizon_cache(&horizon_path).map_err(|e| format!("loading {horizon_path}: {e}"))?;
    let report = heightfield_tracing::gpu_bench::run_horizon_taps(
        &bake.grid,
        &cache,
        parse_usize(args, "--width", 1920)?,
        parse_usize(args, "--height", 1080)?,
        parse_usize(args, "--iterations", 30)?,
        args.iter()
            .any(|arg| arg == "--camera-view")
            .then(|| summit_camera(&bake)),
    )?;
    write_report(DEFAULT_OUT, "gpu-tap-bench.json", &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn gpu_sparse_refinement(args: &[String]) -> Result<(), String> {
    check_args(
        args,
        &[
            "--grid",
            "--horizon",
            "--width",
            "--height",
            "--iterations",
            "--azimuth",
            "--elevation",
            "--margin",
            "--cascade-distance",
        ],
        &["--camera-view"],
    )?;
    let bake = load_grid(args)?;
    let horizon_path = value(args, "--horizon").unwrap_or_else(|| DEFAULT_HORIZON.into());
    let cache =
        load_horizon_cache(&horizon_path).map_err(|e| format!("loading {horizon_path}: {e}"))?;
    let camera = args
        .iter()
        .any(|arg| arg == "--camera-view")
        .then(|| summit_camera(&bake));
    let spec = heightfield_tracing::gpu_bench::SparseSunRefinementSpec {
        width: parse_usize(args, "--width", 1920)?,
        height: parse_usize(args, "--height", 1080)?,
        iterations: parse_usize(args, "--iterations", 30)?,
        sun_azimuth_degrees: parse_f64(args, "--azimuth", 200.0)?,
        sun_elevation_degrees: parse_f64(args, "--elevation", 24.0)?,
        margin_degrees: parse_f64(args, "--margin", 2.0)?,
        cascade_distance_m: parse_f64(args, "--cascade-distance", 0.0)?,
        camera,
    };
    let report =
        heightfield_tracing::gpu_bench::run_sparse_sun_refinement(&bake.grid, &cache, spec)?;
    write_report(DEFAULT_OUT, "gpu-sparse-refinement.json", &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn gpu_sky_tap_bench(args: &[String]) -> Result<(), String> {
    check_args(
        args,
        &["--grid", "--sky", "--width", "--height", "--iterations"],
        &[],
    )?;
    let bake = load_grid(args)?;
    let sky_path = value(args, "--sky")
        .unwrap_or_else(|| "target/heightfield-tracing/sky-64samples-20m.sky".into());
    let cache = load_sky_cache(&sky_path).map_err(|e| format!("loading {sky_path}: {e}"))?;
    let report = heightfield_tracing::gpu_bench::run_sky_tap_bench(
        &bake.grid,
        &cache,
        parse_usize(args, "--width", 1920)?,
        parse_usize(args, "--height", 1080)?,
        parse_usize(args, "--iterations", 30)?,
    )?;
    write_report(DEFAULT_OUT, "gpu-sky-tap-bench.json", &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn compare_images_command(args: &[String]) -> Result<(), String> {
    check_args(args, &["--a", "--b", "--out"], &[])?;
    let a_path = value(args, "--a").ok_or("compare-images needs --a")?;
    let b_path = value(args, "--b").ok_or("compare-images needs --b")?;
    let out_path =
        value(args, "--out").unwrap_or_else(|| format!("{DEFAULT_OUT}/image-difference.png"));
    let a = image::open(&a_path)
        .map_err(|e| format!("loading {a_path}: {e}"))?
        .to_rgb8();
    let b = image::open(&b_path)
        .map_err(|e| format!("loading {b_path}: {e}"))?
        .to_rgb8();
    if a.dimensions() != b.dimensions() {
        return Err(format!(
            "image dimensions differ: {:?} versus {:?}",
            a.dimensions(),
            b.dimensions()
        ));
    }
    let mut heat = image::ImageBuffer::<image::Rgb<u8>, Vec<u8>>::new(a.width(), a.height());
    let mut differences = Vec::with_capacity((a.width() * a.height()) as usize);
    let mut mean_rgb = [0.0f64; 3];
    for (x, y, pixel) in heat.enumerate_pixels_mut() {
        let pa = a.get_pixel(x, y).0;
        let pb = b.get_pixel(x, y).0;
        let mut channel_sum = 0.0;
        for channel in 0..3 {
            let error = (f64::from(pa[channel]) - f64::from(pb[channel])).abs() / 255.0;
            mean_rgb[channel] += error;
            channel_sum += error;
        }
        let mean_error = channel_sum / 3.0;
        differences.push(mean_error);
        // Perceptually simple heat scale: black no difference, yellow moderate, red large.
        let scaled = (mean_error * 4.0).min(1.0);
        *pixel = image::Rgb([
            (scaled * 255.0).round() as u8,
            ((1.0 - (scaled - 0.5).abs()) * 220.0).clamp(0.0, 255.0) as u8,
            ((1.0 - scaled) * 80.0).round() as u8,
        ]);
    }
    if let Some(parent) = PathBuf::from(&out_path).parent() {
        fs::create_dir_all(parent).map_err(|e| format!("creating {}: {e}", parent.display()))?;
    }
    heat.save(&out_path)
        .map_err(|e| format!("writing {out_path}: {e}"))?;
    let pixels = differences.len().max(1) as f64;
    differences.sort_by(f64::total_cmp);
    let mut binary_a_true_b_false = 0usize;
    let mut binary_a_false_b_true = 0usize;
    for (pa, pb) in a.pixels().zip(b.pixels()) {
        let va = (u32::from(pa[0]) + u32::from(pa[1]) + u32::from(pa[2])) / 3 >= 128;
        let vb = (u32::from(pb[0]) + u32::from(pb[1]) + u32::from(pb[2])) / 3 >= 128;
        binary_a_true_b_false += usize::from(va && !vb);
        binary_a_false_b_true += usize::from(!va && vb);
    }
    let report = json!({
        "a": a_path,
        "b": b_path,
        "difference_image": out_path,
        "pixels": differences.len(),
        "mean_absolute_channel_error": mean_rgb.map(|v| v / pixels),
        "mean_absolute_mean_rgb_error": differences.iter().sum::<f64>() / pixels,
        "p95_mean_rgb_error": differences.get(((differences.len() - 1) as f64 * 0.95).round() as usize).copied().unwrap_or(0.0),
        "max_mean_rgb_error": differences.last().copied().unwrap_or(0.0),
        "binary_a_true_b_false_pixels": binary_a_true_b_false,
        "binary_a_false_b_true_pixels": binary_a_false_b_true,
        "binary_a_true_b_false_rate": binary_a_true_b_false as f64 / pixels,
        "binary_a_false_b_true_rate": binary_a_false_b_true as f64 / pixels,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn validation_ray(
    grid: &heightfield_tracing::heightfield::HeightGrid,
    index: usize,
) -> (DVec3, DVec3) {
    let rx = lattice(index, 0.7548776662);
    let ry = lattice(index, 0.5698402909);
    let x = grid.spacing() * (8.0 + rx * (grid.cells() - 16) as f64);
    let y = grid.spacing() * (8.0 + ry * (grid.cells() - 16) as f64);
    let z = grid.sample(x, y) + 0.08;
    let azimuth = lattice(index, 0.4142135624) * std::f64::consts::TAU;
    let elevation = (2.0 + 33.0 * lattice(index, 0.7320508076)).to_radians();
    let direction = DVec3::new(
        azimuth.cos() * elevation.cos(),
        azimuth.sin() * elevation.cos(),
        elevation.sin(),
    )
    .normalize();
    (DVec3::new(x, y, z), direction)
}

fn lattice(index: usize, alpha: f64) -> f64 {
    (index as f64 * alpha).fract()
}

fn summit_camera(bake: &heightfield_tracing::asset::GridBake) -> Camera {
    Camera {
        position: latlon_to_grid(
            bake.center_lat_degrees,
            bake.center_lon_degrees,
            RADIUS,
            46.474,
            11.644,
            3030.0,
        ) + DVec3::new(bake.grid.side() * 0.5, bake.grid.side() * 0.5, 0.0),
        heading_degrees: 92.0,
        pitch_degrees: -11.0,
        vertical_fov_degrees: 50.0,
    }
}

fn load_grid(args: &[String]) -> Result<heightfield_tracing::asset::GridBake, String> {
    let path = value(args, "--grid").unwrap_or_else(|| DEFAULT_GRID.into());
    load_grid_cache(&path).map_err(|e| format!("loading {path}: {e}"))
}

fn write_report(directory: &str, name: &str, report: &serde_json::Value) -> Result<(), String> {
    fs::create_dir_all(directory).map_err(|e| format!("creating {directory}: {e}"))?;
    let path = PathBuf::from(directory).join(name);
    fs::write(
        &path,
        serde_json::to_vec_pretty(report).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("writing {}: {e}", path.display()))
}

fn value(args: &[String], name: &str) -> Option<String> {
    args.windows(2)
        .find(|pair| pair[0] == name)
        .map(|pair| pair[1].clone())
}

fn texel_stride(
    grid: &heightfield_tracing::heightfield::HeightGrid,
    texel_m: f64,
) -> Result<usize, String> {
    let stride = (texel_m / grid.spacing()).round();
    if stride < 1.0 || stride.fract() != 0.0 {
        return Err(format!(
            "--texel {texel_m} is not a positive integer multiple of grid spacing {}",
            grid.spacing()
        ));
    }
    let stride = stride as usize;
    if stride == 0 || !grid.cells().is_multiple_of(stride) {
        return Err(format!(
            "--texel {texel_m} gives stride {stride}, which does not divide {} grid cells",
            grid.cells()
        ));
    }
    Ok(stride)
}

fn parse_usize(args: &[String], name: &str, default: usize) -> Result<usize, String> {
    value(args, name)
        .map(|v| {
            v.parse::<usize>()
                .map_err(|e| format!("option `{name}` value `{v}` is not a usize: {e}"))
        })
        .unwrap_or(Ok(default))
}

fn parse_f64(args: &[String], name: &str, default: f64) -> Result<f64, String> {
    let Some(text) = value(args, name) else {
        return Ok(default);
    };
    let parsed = text
        .parse::<f64>()
        .map_err(|e| format!("option `{name}` value `{text}` is not an f64: {e}"))?;
    if parsed.is_finite() {
        Ok(parsed)
    } else {
        Err(format!("option `{name}` must be finite"))
    }
}
