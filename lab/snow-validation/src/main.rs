//! Command-line harness for matte snow validation renders.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use serde::Serialize;
use snow::io::read_snow_grid;
use snow_validation::{
    BareComparisonMetrics, MatteLighting, ViewSpec, camera_for_view, compare_images_detailed,
    default_suns, default_views, extract_square_heightfield, render_matte, write_depth_png,
    write_matte_png,
};

fn main() {
    if let Err(error) = run() {
        eprintln!("snow-validation: {error}\n\n{}", usage());
        std::process::exit(1);
    }
}

fn usage() -> &'static str {
    "usage: snow-validation render --snow FILE.snowgrid --out DIR [--cells 512] [--spacing-m M] [--center-x-fraction 0.5] [--center-y-fraction 0.5] [--width 960] [--height 540] [--sky-samples 6] [--exposure 0.000085] [--views ledge-close,mid-distance,summit-wide] [--suns low-south,high-west] [--config cameras.json] [--no-bare-comparison]"
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("render") => render_command(&args[1..]),
        Some("--help") | Some("-h") | Some("help") | None => {
            println!("{}", usage());
            Ok(())
        }
        Some(command) => Err(format!("unknown command {command}")),
    }
}

fn value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == flag)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn parse_usize(args: &[String], flag: &str, default: usize) -> Result<usize, String> {
    value(args, flag).map_or(Ok(default), |text| {
        text.parse()
            .map_err(|_| format!("invalid integer for {flag}: {text}"))
    })
}

fn parse_f64(args: &[String], flag: &str, default: f64) -> Result<f64, String> {
    value(args, flag).map_or(Ok(default), |text| {
        text.parse()
            .map_err(|_| format!("invalid number for {flag}: {text}"))
    })
}

#[derive(serde::Deserialize)]
struct CameraConfig {
    views: Vec<ViewSpec>,
    suns: Vec<snow_validation::SunSpec>,
}

#[derive(Serialize)]
struct RenderedArtifact {
    file: String,
    view: String,
    sun: String,
    bare_comparison: bool,
    wall_clock_milliseconds: f64,
    comparison_vs_bare: Option<BareComparisonMetrics>,
}

fn render_command(args: &[String]) -> Result<(), String> {
    let snow_path = value(args, "--snow").ok_or_else(|| "missing --snow".to_string())?;
    let out = PathBuf::from(value(args, "--out").ok_or_else(|| "missing --out".to_string())?);
    let cells = parse_usize(args, "--cells", 512)?;
    let width = parse_usize(args, "--width", 960)?;
    let height = parse_usize(args, "--height", 540)?;
    let sky_samples = parse_usize(args, "--sky-samples", 6)?;
    let exposure_override = parse_f64(args, "--exposure", f64::NAN)?;
    let centre_x_fraction = parse_f64(args, "--center-x-fraction", 0.5)?;
    let centre_y_fraction = parse_f64(args, "--center-y-fraction", 0.5)?;
    let include_bare = !args.iter().any(|arg| arg == "--no-bare-comparison");
    let snow = read_snow_grid(&PathBuf::from(&snow_path))
        .map_err(|err| format!("reading {snow_path}: {err}"))?;
    let source_spacing = snow.terrain().dx().min(snow.terrain().dy());
    let spacing = parse_f64(args, "--spacing-m", source_spacing)?;
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err(format!(
            "--spacing-m must be positive and finite, got {spacing}"
        ));
    }
    let centre = (
        snow.terrain().x0() + (snow.terrain().x1() - snow.terrain().x0()) * centre_x_fraction,
        snow.terrain().y0() + (snow.terrain().y1() - snow.terrain().y0()) * centre_y_fraction,
    );
    let field = extract_square_heightfield(&snow, cells, spacing, Some(centre), true)?;
    let bare_field = if include_bare {
        Some(extract_square_heightfield(
            &snow,
            cells,
            spacing,
            Some(centre),
            false,
        )?)
    } else {
        None
    };
    let selected_views: Vec<String> = value(args, "--views")
        .map(|text| text.split(',').map(str::to_string).collect())
        .unwrap_or_else(|| {
            default_views()
                .iter()
                .map(|view| view.name.to_string())
                .collect()
        });
    let selected_suns: Vec<String> = value(args, "--suns")
        .map(|text| text.split(',').map(str::to_string).collect())
        .unwrap_or_else(|| {
            default_suns()
                .iter()
                .map(|sun| sun.name.to_string())
                .collect()
        });
    let (configured_views, configured_suns) = if let Some(config_path) = value(args, "--config") {
        let config: CameraConfig = serde_json::from_str(
            &fs::read_to_string(&config_path)
                .map_err(|err| format!("reading camera config {config_path}: {err}"))?,
        )
        .map_err(|err| format!("parsing camera config {config_path}: {err}"))?;
        (config.views, config.suns)
    } else {
        (default_views(), default_suns())
    };
    let valid_view_names = configured_views
        .iter()
        .map(|view| view.name.clone())
        .collect::<Vec<_>>();
    let valid_sun_names = configured_suns
        .iter()
        .map(|sun| sun.name.clone())
        .collect::<Vec<_>>();
    let views: Vec<ViewSpec> = configured_views
        .into_iter()
        .filter(|view| selected_views.iter().any(|name| name == &view.name))
        .collect();
    let suns: Vec<_> = configured_suns
        .into_iter()
        .filter(|sun| selected_suns.iter().any(|name| name == &sun.name))
        .collect();
    if views.len() != selected_views.len() || suns.len() != selected_suns.len() {
        return Err(format!(
            "unknown view or sun selection; valid views are {:?}, valid suns are {:?}",
            valid_view_names, valid_sun_names
        ));
    }
    fs::create_dir_all(&out).map_err(|err| format!("creating {}: {err}", out.display()))?;
    let mut artifacts = Vec::new();
    let mut effective_views = Vec::new();
    let mut maximum_depth = 0.0f32;
    for &depth in &field.depth_m {
        maximum_depth = maximum_depth.max(depth);
    }
    for view in views {
        let camera = camera_for_view(&field, &view)?;
        effective_views.push(serde_json::json!({
            "spec": view,
            "camera": camera,
        }));
        for sun in &suns {
            let mut lighting = MatteLighting::for_sun(sun.clone());
            if exposure_override.is_finite() {
                lighting.exposure = exposure_override;
            }
            let started = Instant::now();
            let image = render_matte(&field, camera, lighting, width, height, sky_samples)?;
            let elapsed = started.elapsed().as_secs_f64() * 1000.0;
            let stem = format!("{}-{}", view.name, sun.name);
            let file = format!("{stem}-matte.png");
            write_matte_png(&image, out.join(&file), lighting.exposure)
                .map_err(|err| format!("writing {file}: {err}"))?;
            write_depth_png(
                &image,
                out.join(format!("{stem}-depth.png")),
                f64::from(maximum_depth),
            )
            .map_err(|err| format!("writing depth diagnostic: {err}"))?;
            let mut comparison = None;
            if let Some(bare) = &bare_field {
                let bare_started = Instant::now();
                let bare_image = render_matte(bare, camera, lighting, width, height, sky_samples)?;
                let bare_file = format!("{stem}-bare-matte.png");
                write_matte_png(&bare_image, out.join(&bare_file), lighting.exposure)
                    .map_err(|err| format!("writing {bare_file}: {err}"))?;
                comparison = Some(compare_images_detailed(&image, &bare_image, 250.0));
                artifacts.push(RenderedArtifact {
                    file: bare_file,
                    view: view.name.clone(),
                    sun: sun.name.clone(),
                    bare_comparison: true,
                    wall_clock_milliseconds: bare_started.elapsed().as_secs_f64() * 1000.0,
                    comparison_vs_bare: None,
                });
            }
            artifacts.push(RenderedArtifact {
                file,
                view: view.name.clone(),
                sun: sun.name.clone(),
                bare_comparison: false,
                wall_clock_milliseconds: elapsed,
                comparison_vs_bare: comparison,
            });
        }
    }
    let report = serde_json::json!({
        "schema_version": 1,
        "snow": snow_path,
        "cells": cells,
        "spacing_m": spacing,
        "centre_fraction": [centre_x_fraction, centre_y_fraction],
        "centre_metric_m": centre,
        "width": width,
        "height": height,
        "sky_samples": sky_samples,
        "exposure_override": if exposure_override.is_finite() { serde_json::Value::from(exposure_override) } else { serde_json::Value::Null },
        "renderer": "exact bilinear heightfield primary rays, exact hierarchical sun visibility, direct uniform-sky occlusion, matte depth-derived coverage",
        "texture_detail": "disabled",
        "views": effective_views,
        "suns": suns,
        "artifacts": artifacts,
    });
    fs::write(
        out.join("render-report.json"),
        serde_json::to_vec_pretty(&report).map_err(|err| err.to_string())?,
    )
    .map_err(|err| format!("writing render-report.json: {err}"))?;
    println!(
        "wrote {} render artifacts to {}",
        artifacts.len(),
        out.display()
    );
    Ok(())
}
