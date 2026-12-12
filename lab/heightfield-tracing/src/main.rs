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
use heightfield_tracing::render::{Camera, LabLighting, RenderOptions, SkyMode, latlon_to_grid, measure_indirect_significance, render_reference_image, write_debug_views};
use heightfield_tracing::sky::{HorizonMap, benchmark_horizon_cache, load_horizon_cache, save_horizon_cache};
use serde_json::json;

const DEFAULT_ASSET: &str = "target/regional-elevation/rosengarten-terrain";
const DEFAULT_GRID: &str = "target/heightfield-tracing/rosengarten-4096x4096-10m.grid";
const DEFAULT_HORIZON: &str = "target/heightfield-tracing/horizon-16x160m.horizon";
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
        "measure-horizon" => measure_horizon(&args[1..]),
        "render" => render(&args[1..]),
        "measure-indirect" => measure_indirect(&args[1..]),
        "gpu-bench" => gpu_bench(&args[1..]),
        _ => Err(usage()),
    }
}

fn usage() -> String {
    "usage: heightfield-tracing <bake-grid|validate|bake-horizon|measure-horizon|render|measure-indirect|gpu-bench> [options]".into()
}

fn bake_grid(args: &[String]) -> Result<(), String> {
    let asset = value(args, "--asset").unwrap_or_else(|| DEFAULT_ASSET.into());
    let out = value(args, "--out").unwrap_or_else(|| DEFAULT_GRID.into());
    let cells = parse_usize(args, "--cells", 4096);
    let spacing = parse_f64(args, "--spacing", 10.0);
    let lat = parse_f64(args, "--lat", CENTRE_LAT);
    let lon = parse_f64(args, "--lon", CENTRE_LON);
    let started = Instant::now();
    let terrain = CookedTerrain::load(&asset).map_err(|e| format!("loading {asset}: {e}"))?;
    eprintln!("loaded catalog: {} tiles; baking {cells}x{cells} at {spacing} m", terrain.tile_count());
    let bake = terrain.bake_local_grid(lat, lon, cells, spacing).map_err(|e| format!("sampling cooked terrain: {e}"))?;
    save_grid_cache(&out, &bake).map_err(|e| format!("writing {out}: {e}"))?;
    let deep = bake.level_histogram.iter().enumerate().map(|(level, count)| json!({"level": level, "samples": count})).collect::<Vec<_>>();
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
    let bake = load_grid(args)?;
    let grid = &bake.grid;
    let rays = parse_usize(args, "--rays", 2_000);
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
        let reference_hit = grid.trace_reference(origin, direction, 0.0, f64::INFINITY);
        reference_time += t.elapsed();
        let t = Instant::now();
        let accelerated_hit = grid.trace_hierarchical(origin, direction, 0.0, f64::INFINITY);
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
        if let Some(hit) = reference_hit {
            reference_leaves += u64::from(hit.leaf_tests);
        }
        if let Some(hit) = accelerated_hit {
            accelerated_leaves += u64::from(hit.leaf_tests);
            accelerated_nodes += u64::from(hit.node_tests);
        }
    }
    let report = json!({
        "rays": rays,
        "occluded_rays": occluded_count,
        "reference_vs_hierarchical_boolean_mismatches": mismatches,
        "reference_vs_hierarchical_closest_hit_max_distance_error_m": hit_distance_error,
        "fixed_step_false_lit": fixed_misses,
        "fixed_step_false_shadowed": fixed_false,
        "reference_leaf_tests_total": reference_leaves,
        "hierarchical_leaf_tests_total": accelerated_leaves,
        "hierarchical_node_tests_total": accelerated_nodes,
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
    let bake = load_grid(args)?;
    let out = value(args, "--out").unwrap_or_else(|| DEFAULT_HORIZON.into());
    let azimuths = parse_usize(args, "--azimuths", 16);
    let stride = parse_usize(args, "--stride", 16);
    let max_distance = parse_f64(args, "--max-distance", 25_000.0);
    let started = Instant::now();
    let cache = HorizonMap::bake(&bake.grid, stride, azimuths, max_distance);
    save_horizon_cache(&out, &cache).map_err(|e| format!("writing {out}: {e}"))?;
    let report = json!({
        "horizon": out,
        "azimuths": azimuths,
        "stride_cells": stride,
        "texels": cache.width * cache.width,
        "bytes": cache.bytes(),
        "bake_step_m": cache.bake_step_m,
        "max_distance_m": max_distance,
        "bake_cpu_seconds": started.elapsed().as_secs_f64(),
    });
    write_report(DEFAULT_OUT, "bake-horizon.json", &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn measure_horizon(args: &[String]) -> Result<(), String> {
    let bake = load_grid(args)?;
    let horizon_path = value(args, "--horizon").unwrap_or_else(|| DEFAULT_HORIZON.into());
    let cache = load_horizon_cache(&horizon_path).map_err(|e| format!("loading {horizon_path}: {e}"))?;
    let positions = parse_usize(args, "--positions", 128);
    let directions = parse_usize(args, "--directions", 48);
    let started = Instant::now();
    let error = benchmark_horizon_cache(&bake.grid, &cache, positions, directions);
    let report = json!({
        "horizon": horizon_path,
        "positions": positions,
        "directions_per_position": directions,
        "rays": error.rays,
        "binary_visibility_mae": error.visibility_mae,
        "false_lit": error.false_lit,
        "false_lit_rate": error.false_lit_rate(),
        "false_shadowed": error.false_shadowed,
        "false_shadow_rate": error.false_shadow_rate(),
        "cosine_visibility_mae": error.cosine_fraction_mae,
        "cosine_visibility_rmse": error.cosine_fraction_rmse,
        "bent_normal_mean_angle_error_degrees": error.bent_normal_mean_angle_degrees,
        "bent_normal_max_angle_error_degrees": error.bent_normal_max_angle_degrees,
        "cache_bytes": cache.bytes(),
        "measure_cpu_seconds": started.elapsed().as_secs_f64(),
    });
    write_report(DEFAULT_OUT, "measure-horizon.json", &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn render(args: &[String]) -> Result<(), String> {
    let bake = load_grid(args)?;
    let grid = &bake.grid;
    let width = parse_usize(args, "--width", 1920);
    let height = parse_usize(args, "--height", 1080);
    let stem = value(args, "--stem").unwrap_or_else(|| "summit".into());
    let use_direct_sky = args.iter().any(|arg| arg == "--direct-sky");
    let horizon_path = value(args, "--horizon").unwrap_or_else(|| DEFAULT_HORIZON.into());
    let cache = if use_direct_sky { None } else { Some(load_horizon_cache(&horizon_path).map_err(|e| format!("loading {horizon_path}: {e}"))?) };
    let camera_position = latlon_to_grid(
        bake.center_lat_degrees,
        bake.center_lon_degrees,
        RADIUS,
        46.474,
        11.644,
        3030.0,
    ) + DVec3::new(grid.side() * 0.5, grid.side() * 0.5, 0.0);
    let lighting = LabLighting::summit_like();
    let options = RenderOptions {
        width,
        height,
        camera: Camera {
            position: camera_position,
            heading_degrees: 92.0,
            pitch_degrees: -11.0,
            vertical_fov_degrees: 50.0,
        },
        lighting,
        sky: if use_direct_sky {
            SkyMode::Direct { samples: parse_usize(args, "--sky-samples", 24) }
        } else {
            SkyMode::HorizonCache(cache.as_ref().expect("cache loaded unless direct sky"))
        },
        surface_offset_m: 0.08,
        include_cheap_indirect: true,
    };
    let started = Instant::now();
    let image = render_reference_image(grid, options);
    let elapsed = started.elapsed();
    write_debug_views(&image, DEFAULT_OUT, &stem, 0.00012).map_err(|e| format!("writing debug views: {e}"))?;
    let hits = image.pixels.iter().filter(|p| p.hit).count();
    let lit = image.pixels.iter().filter(|p| p.hit && p.sun_visibility > 0.5).count();
    let mean_sky = image.pixels.iter().filter(|p| p.hit).map(|p| f64::from(p.sky_cosine_visibility)).sum::<f64>() / hits.max(1) as f64;
    let report = json!({
        "width": width,
        "height": height,
        "stem": stem,
        "sky_mode": if use_direct_sky { "direct" } else { "horizon-cache" },
        "hit_pixels": hits,
        "sunlit_pixels": lit,
        "mean_sky_cosine_visibility": mean_sky,
        "render_cpu_seconds": elapsed.as_secs_f64(),
        "render_cpu_ms_per_mpixel": elapsed.as_secs_f64() * 1e3 / (width * height) as f64 * 1e6,
    });
    write_report(DEFAULT_OUT, &format!("{stem}-render.json"), &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn measure_indirect(args: &[String]) -> Result<(), String> {
    let bake = load_grid(args)?;
    let points = parse_usize(args, "--points", 256);
    let directions = parse_usize(args, "--directions", 24);
    let distance = parse_f64(args, "--distance", 1_000.0);
    let started = Instant::now();
    let measurement = measure_indirect_significance(&bake.grid, LabLighting::summit_like(), points, directions, distance);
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
    let bake = load_grid(args)?;
    let report = heightfield_tracing::gpu_bench::run(&bake.grid, parse_usize(args, "--width", 1920), parse_usize(args, "--height", 1080), parse_usize(args, "--iterations", 30))?;
    write_report(DEFAULT_OUT, "gpu-bench.json", &report)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

fn validation_ray(grid: &heightfield_tracing::heightfield::HeightGrid, index: usize) -> (DVec3, DVec3) {
    let rx = lattice(index, 0.7548776662);
    let ry = lattice(index, 0.5698402909);
    let x = grid.spacing() * (8.0 + rx * (grid.cells() - 16) as f64);
    let y = grid.spacing() * (8.0 + ry * (grid.cells() - 16) as f64);
    let z = grid.sample(x, y) + 0.08;
    let azimuth = lattice(index, 0.4142135624) * std::f64::consts::TAU;
    let elevation = (2.0 + 33.0 * lattice(index, 0.7320508076)).to_radians();
    let direction = DVec3::new(azimuth.cos() * elevation.cos(), azimuth.sin() * elevation.cos(), elevation.sin()).normalize();
    (DVec3::new(x, y, z), direction)
}

fn lattice(index: usize, alpha: f64) -> f64 {
    (index as f64 * alpha).fract()
}

fn load_grid(args: &[String]) -> Result<heightfield_tracing::asset::GridBake, String> {
    let path = value(args, "--grid").unwrap_or_else(|| DEFAULT_GRID.into());
    load_grid_cache(&path).map_err(|e| format!("loading {path}: {e}"))
}

fn write_report(directory: &str, name: &str, report: &serde_json::Value) -> Result<(), String> {
    fs::create_dir_all(directory).map_err(|e| format!("creating {directory}: {e}"))?;
    let path = PathBuf::from(directory).join(name);
    fs::write(&path, serde_json::to_vec_pretty(report).map_err(|e| e.to_string())?)
        .map_err(|e| format!("writing {}: {e}", path.display()))
}

fn value(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|pair| pair[0] == name).map(|pair| pair[1].clone())
}

fn parse_usize(args: &[String], name: &str, default: usize) -> usize {
    value(args, name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn parse_f64(args: &[String], name: &str, default: f64) -> f64 {
    value(args, name).and_then(|v| v.parse().ok()).unwrap_or(default)
}
