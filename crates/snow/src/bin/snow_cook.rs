//! Offline command line interface for snow simulation, validation and terrain-surface baking.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use serde::Serialize;
use snow::TrackEventReport;
use snow::bake::{SnowBakeOptions, bake_snow_surface};
use snow::diagnostics::{SnowFeatureReport, analyze_snow_grid};
use snow::grid::{GeoCrop, TerrainGrid};
use snow::io::{FileFingerprint, file_fingerprint, read_snow_grid, write_snow_grid};
use snow::ledger::MassBudgetReport;
use snow::partition::{cube_tile_partitions, regular_partitions};
use snow::simulator::{EventTiming, simulate};
use snow::state::SnowGrid;
use snow::synthetic::{alpine_validation_grid, piste_validation_grid, ridge_test_grid};
use snow::weather::{GravityEvent, SnowfallEvent, WeatherEvent, WeatherScenario, WindEvent};
use snow::{DEFAULT_RADIUS_M, simulate as run_simulation};

const USAGE: &str = concat!(
    "snow-cook commands:\n",
    "  simulate --terrain FILE.f32|synthetic:alpine|synthetic:ridge|synthetic:piste --out DIR\n",
    "           [--crop west south east north] --spacing-m M [--width N --height N]\n",
    "           [--wind-deg DEG] [--seed N] [--scenario FILE.json]\n",
    "           [--diagnostic-level LEVEL | --regular-partition-cells N]\n",
    "           [--ripple-wavelength-m M | --no-ripples] [--verify-determinism]\n",
    "  bake --snow FILE.snowgrid --out ASSET_DIR [--heightmap PNG] [--region FILE.f32] ...\n",
    "       [--base-level 5] [--region-level 12] [--region-levels N,N,...] [--detail-level 17]\n",
    "       [--quads 16] [--semantic-audit-tiles 96]\n",
    "       [--snow-edge-blend-width-m 500] [--coarse COARSE_DIR]\n",
    "  coarse --forcing FORCING.json --raster FILE.f32 --crop west south east north --out DIR\n",
    "         [--block 2] [--seed 1] [--first-day 212] [--scene-day 410]\n",
    "         [--holding-scale-m 2] [--holding-angle-deg 55] [--horizon-reach-m 20000]\n",
    "         [--shelter-reach-m 1000] [--reference-raster FILE.f32] [--point lon,lat ...]\n",
    "         [--regeneration-slope-m 30]\n",
    "  analyze --snow FILE.snowgrid [--out FILE.json] [--scales 2,8,32,128,512]\n",
    "  compare --snow-a FILE.snowgrid --snow-b FILE.snowgrid [--out FILE.json]\n",
    "  compare-curtain --snow-a FILE.snowgrid --snow-b FILE.snowgrid [--margins 0,250,500]\n",
    "                  [--out FILE.json]\n",
    "  fingerprint FILE ...\n",
    "  validate --out DIR\n",
);

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}\n\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let Some(command) = args.next() else {
        return Err("missing command".into());
    };
    let args = Args::new(args.collect());
    match command.as_str() {
        "simulate" => command_simulate(&args),
        "bake" => command_bake(&args),
        "coarse" => command_coarse(&args),
        "analyze" => command_analyze(&args),
        "compare" => command_compare(&args),
        "compare-curtain" => command_compare_curtain(&args),
        "fingerprint" => command_fingerprint(&args),
        "validate" => command_validate(&args),
        "--help" | "-h" | "help" => {
            println!("{USAGE}");
            Ok(())
        }
        _ => Err(format!("unknown command {command}")),
    }
}

#[derive(Debug)]
struct Args {
    values: Vec<String>,
}

impl Args {
    fn new(values: Vec<String>) -> Self {
        Self { values }
    }

    fn value(&self, flag: &str) -> Option<&str> {
        let mut found = None;
        let mut index = 0;
        while index < self.values.len() {
            if self.values[index] == flag {
                if index + 1 >= self.values.len() {
                    return Some("");
                }
                if found.is_none() {
                    found = Some(self.values[index + 1].as_str());
                }
                index += 2;
            } else {
                index += 1;
            }
        }
        found
    }

    fn values(&self, flag: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let mut index = 0;
        while index < self.values.len() {
            if self.values[index] == flag && index + 1 < self.values.len() {
                out.push(self.values[index + 1].as_str());
                index += 2;
            } else {
                index += 1;
            }
        }
        out
    }

    fn has(&self, flag: &str) -> bool {
        self.values.iter().any(|value| value == flag)
    }

    fn required(&self, flag: &str) -> Result<&str, String> {
        self.value(flag)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| format!("missing required {flag}"))
    }
}

fn parse_f64(args: &Args, flag: &str, default: f64) -> Result<f64, String> {
    args.value(flag).map_or(Ok(default), |value| {
        value
            .parse()
            .map_err(|_| format!("invalid numeric value for {flag}: {value}"))
    })
}

fn parse_usize(args: &Args, flag: &str, default: usize) -> Result<usize, String> {
    args.value(flag).map_or(Ok(default), |value| {
        value
            .parse()
            .map_err(|_| format!("invalid integer value for {flag}: {value}"))
    })
}

fn parse_u64(args: &Args, flag: &str, default: u64) -> Result<u64, String> {
    args.value(flag).map_or(Ok(default), |value| {
        value
            .parse()
            .map_err(|_| format!("invalid integer value for {flag}: {value}"))
    })
}

fn parse_u8(args: &Args, flag: &str, default: u8) -> Result<u8, String> {
    args.value(flag).map_or(Ok(default), |value| {
        value
            .parse()
            .map_err(|_| format!("invalid level value for {flag}: {value}"))
    })
}

#[derive(Serialize)]
struct DeterminismEvidence {
    checked: bool,
    identical: bool,
    compared_snapshots: usize,
    note: &'static str,
}

#[derive(Serialize)]
struct SimulateReport {
    schema_version: u32,
    terrain_source: String,
    grid_width: usize,
    grid_height: usize,
    spacing_m: f64,
    cell_count: usize,
    seed: u64,
    wind_direction_deg: Option<f64>,
    partition_mode: String,
    wall_clock_milliseconds: f64,
    command_wall_clock_milliseconds: f64,
    column_bytes: usize,
    peak_rss_bytes: Option<u64>,
    artifacts: BTreeMap<String, String>,
    artifact_fingerprints: BTreeMap<String, FileFingerprint>,
    feature_analysis: BTreeMap<String, SnowFeatureReport>,
    mass_budget: MassBudgetReport,
    track_reports: Vec<TrackEventReport>,
    event_timings: Vec<EventTiming>,
    determinism: DeterminismEvidence,
    output_contract: &'static str,
}

#[cfg(unix)]
fn peak_rss_bytes() -> Option<u64> {
    // macOS reports ru_maxrss in bytes; Linux reports KiB. This is process peak RSS, including
    // temporary trajectory/morphology arrays, unlike the structural column-byte lower bound.
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    let ok = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    if ok != 0 {
        return None;
    }
    let usage = unsafe { usage.assume_init() };
    #[cfg(target_os = "macos")]
    return Some(usage.ru_maxrss as u64);
    #[cfg(not(target_os = "macos"))]
    return Some((usage.ru_maxrss as u64).saturating_mul(1024));
}

#[cfg(not(unix))]
fn peak_rss_bytes() -> Option<u64> {
    None
}

fn prepare_empty_output_dir(path: &Path) -> Result<(), String> {
    if path.exists() {
        if !path.is_dir() {
            return Err(format!("output path {} is not a directory", path.display()));
        }
        let mut entries = fs::read_dir(path)
            .map_err(|err| format!("reading output directory {}: {err}", path.display()))?;
        if entries.next().is_some() {
            return Err(format!(
                "output directory {} is not empty; refusing to mix a new run with stale artifacts",
                path.display()
            ));
        }
        return Ok(());
    }
    fs::create_dir_all(path).map_err(|err| format!("creating {}: {err}", path.display()))
}

fn command_simulate(args: &Args) -> Result<(), String> {
    let terrain_spec = args.required("--terrain")?;
    let out = PathBuf::from(args.required("--out")?);
    // Fail before an expensive run if the evidence directory would mix old and new artifacts.
    prepare_empty_output_dir(&out)?;
    let spacing = parse_f64(args, "--spacing-m", 5.0)?;
    let seed = parse_u64(args, "--seed", 42)?;
    let wind = parse_f64(args, "--wind-deg", 235.0)?;
    let terrain = load_simulation_terrain(args, terrain_spec, spacing)?;
    let mut scenario = if let Some(path) = args.value("--scenario") {
        serde_json::from_str(
            &fs::read_to_string(path).map_err(|err| format!("reading scenario {path}: {err}"))?,
        )
        .map_err(|err| format!("parsing scenario {path}: {err}"))?
    } else {
        WeatherScenario::alpine_reference(seed, wind)
    };
    if args.has("--no-ripples") {
        scenario
            .events
            .retain(|event| !matches!(event, WeatherEvent::Ripples(_)));
    } else if let Ok(wavelength) = parse_f64(args, "--ripple-wavelength-m", f64::NAN)
        && wavelength.is_finite()
    {
        for event in &mut scenario.events {
            if let WeatherEvent::Ripples(ripple) = event {
                ripple.wavelength_m = wavelength;
            }
        }
    }
    scenario.validate()?;

    let partition_mode;
    let partitions = if let Some(cells) = args.value("--regular-partition-cells") {
        let cells = cells
            .parse()
            .map_err(|_| format!("invalid --regular-partition-cells value {cells}"))?;
        partition_mode = format!("regular-{cells}");
        regular_partitions(&terrain, cells).map_err(|err| err.to_string())?
    } else {
        let level = parse_u8(args, "--diagnostic-level", 13)?;
        partition_mode = format!("cube-tiles-level-{level}");
        cube_tile_partitions(&terrain, level).map_err(|err| err.to_string())?
    };

    let command_started = Instant::now();
    let result = run_simulation(&terrain, &scenario, &partitions)?;
    let simulation_elapsed_ms = command_started.elapsed().as_secs_f64() * 1000.0;
    let determinism = if args.has("--verify-determinism") {
        let second = simulate(&terrain, &scenario, &partitions)?;
        let identical = result.columns.mass_kg_m2 == second.columns.mass_kg_m2
            && result.columns.density_kg_m3 == second.columns.density_kg_m3
            && result.columns.grain_radius_m == second.columns.grain_radius_m
            && result.columns.crust == second.columns.crust
            && result.snapshots.len() == second.snapshots.len()
            && result
                .snapshots
                .iter()
                .zip(&second.snapshots)
                .all(|(a, b)| {
                    a.0 == b.0
                        && a.1.mass_kg_m2 == b.1.mass_kg_m2
                        && a.1.density_kg_m3 == b.1.density_kg_m3
                        && a.1.grain_radius_m == b.1.grain_radius_m
                        && a.1.crust == b.1.crust
                });
        DeterminismEvidence {
            checked: true,
            identical,
            compared_snapshots: result.snapshots.len(),
            note: "two complete in-process runs compared bitwise before quantisation",
        }
    } else {
        DeterminismEvidence {
            checked: false,
            identical: false,
            compared_snapshots: 0,
            note: "not checked in this run; rerun with --verify-determinism or compare two artifact fingerprints",
        }
    };
    fs::write(
        out.join("scenario.json"),
        serde_json::to_vec_pretty(&scenario).map_err(|err| err.to_string())?,
    )
    .map_err(|err| format!("writing scenario.json: {err}"))?;

    let shared_terrain = Arc::new(terrain);
    let mut artifacts = BTreeMap::new();
    let mut fingerprints = BTreeMap::new();
    let mut features = BTreeMap::new();
    let scales = default_feature_scales(spacing);
    for (name, columns) in &result.snapshots {
        let grid = SnowGrid::from_columns(shared_terrain.clone(), columns)?;
        let filename = format!("{name}.snowgrid");
        let path = out.join(&filename);
        write_snow_grid(&path, &grid)
            .map_err(|err| format!("writing {}: {err}", path.display()))?;
        artifacts.insert(name.clone(), filename.clone());
        fingerprints.insert(
            name.clone(),
            file_fingerprint(&path).map_err(|err| format!("hashing {}: {err}", path.display()))?,
        );
        features.insert(name.clone(), analyze_snow_grid(&grid, &scales)?);
    }
    let final_grid = SnowGrid::from_columns(shared_terrain, &result.columns)?;
    let final_path = out.join("final.snowgrid");
    write_snow_grid(&final_path, &final_grid)
        .map_err(|err| format!("writing {}: {err}", final_path.display()))?;
    artifacts.insert("final".into(), "final.snowgrid".into());
    fingerprints.insert(
        "final".into(),
        file_fingerprint(&final_path)
            .map_err(|err| format!("hashing {}: {err}", final_path.display()))?,
    );
    features.insert("final".into(), analyze_snow_grid(&final_grid, &scales)?);

    let command_elapsed_ms = command_started.elapsed().as_secs_f64() * 1000.0;
    let first_wind_direction = scenario.events.iter().find_map(|event| match event {
        WeatherEvent::Wind(wind) => Some(wind.direction_deg),
        _ => None,
    });
    let report = SimulateReport {
        schema_version: 1,
        terrain_source: terrain_spec.to_string(),
        grid_width: final_grid.terrain().width(),
        grid_height: final_grid.terrain().height(),
        spacing_m: spacing,
        cell_count: result.cell_count,
        seed: scenario.seed,
        wind_direction_deg: first_wind_direction,
        partition_mode,
        wall_clock_milliseconds: simulation_elapsed_ms,
        command_wall_clock_milliseconds: command_elapsed_ms,
        column_bytes: result.column_bytes,
        peak_rss_bytes: peak_rss_bytes(),
        artifacts,
        artifact_fingerprints: fingerprints,
        feature_analysis: features,
        mass_budget: result.mass_budget,
        track_reports: result.track_reports,
        event_timings: result.timings,
        determinism,
        output_contract: "SnowState: depth_m=mass/density radial metres; density_kg_m3; grain_radius_m; crust 0..1; bare samples zero all channels",
    };
    fs::write(
        out.join("report.json"),
        serde_json::to_vec_pretty(&report).map_err(|err| err.to_string())?,
    )
    .map_err(|err| format!("writing report.json: {err}"))?;
    println!(
        "simulated {} cells in {:.1} ms; final mass {:.3} Mg; closure {:.6e} kg ({:.3e}); artifacts in {}",
        report.cell_count,
        report.wall_clock_milliseconds,
        report.mass_budget.final_kg / 1000.0,
        report.mass_budget.closure_error_kg,
        report.mass_budget.closure_error_relative,
        out.display()
    );
    Ok(())
}

fn load_simulation_terrain(args: &Args, spec: &str, spacing: f64) -> Result<TerrainGrid, String> {
    match spec {
        "synthetic:alpine" => alpine_validation_grid(
            parse_usize(args, "--width", 768)?,
            parse_usize(args, "--height", 768)?,
            spacing,
            parse_u64(args, "--seed", 42)?,
        ),
        "synthetic:ridge" => ridge_test_grid(
            parse_usize(args, "--width", 192)?,
            parse_usize(args, "--height", 192)?,
            spacing,
        ),
        "synthetic:piste" => piste_validation_grid(
            parse_usize(args, "--width", 768)?,
            parse_usize(args, "--height", 768)?,
            spacing,
            parse_u64(args, "--seed", 42)?,
        ),
        path => {
            let flag_index = args
                .values
                .iter()
                .position(|value| value == "--crop")
                .ok_or_else(|| {
                    "--crop west south east north is required for raster input".to_string()
                })?;
            if flag_index + 4 >= args.values.len() {
                return Err("--crop needs four separate numbers: west south east north".into());
            }
            let numbers: Vec<f64> = args.values[flag_index + 1..flag_index + 5]
                .iter()
                .map(|part| part.parse::<f64>())
                .collect::<Result<_, _>>()
                .map_err(|_| "invalid numeric value in --crop".to_string())?;
            TerrainGrid::load_regional(
                Path::new(path),
                GeoCrop {
                    west: numbers[0],
                    south: numbers[1],
                    east: numbers[2],
                    north: numbers[3],
                },
                spacing,
                DEFAULT_RADIUS_M,
            )
            .map_err(|err| format!("loading regional terrain {path}: {err}"))
        }
    }
}

fn default_feature_scales(spacing: f64) -> Vec<f64> {
    // Keep the sequence strictly increasing at coarse simulation spacing. The first band is the
    // resolved near-cell scale; subsequent bands cover ripples/tracks, drift lips, folds and broad
    // shoulder-scale form respectively.
    let first = spacing.max(0.5);
    [2.0, 8.0, 32.0, 128.0, 512.0]
        .into_iter()
        .map(|multiple| first * multiple)
        .collect()
}

fn parse_region_levels(
    raw: Option<&str>,
    region_count: usize,
    default_level: u8,
) -> Result<Vec<u8>, String> {
    let validate = |level: u8| {
        if level > lod::TileKey::MAX_LEVEL {
            Err(format!(
                "regional refinement level {level} exceeds {}",
                lod::TileKey::MAX_LEVEL
            ))
        } else {
            Ok(level)
        }
    };
    validate(default_level)?;
    let Some(raw) = raw else {
        return Ok(vec![default_level; region_count]);
    };
    let levels: Vec<u8> = raw
        .split(',')
        .map(|part| {
            part.trim()
                .parse::<u8>()
                .map_err(|_| format!("invalid comma-separated --region-levels `{raw}`"))
                .and_then(validate)
        })
        .collect::<Result<_, _>>()?;
    if levels.len() != region_count {
        return Err(format!(
            "--region-levels supplies {} levels for {region_count} --region inputs",
            levels.len()
        ));
    }
    Ok(levels)
}

fn command_bake(args: &Args) -> Result<(), String> {
    let snow_path = PathBuf::from(args.required("--snow")?);
    let output = PathBuf::from(args.required("--out")?);
    let snow = read_snow_grid(&snow_path)
        .map_err(|err| format!("reading {}: {err}", snow_path.display()))?;
    let heightmap = args.value("--heightmap").map(PathBuf::from);
    let default_region_level = parse_u8(args, "--region-level", 12)?;
    let regional_inputs: Vec<PathBuf> = args
        .values("--region")
        .into_iter()
        .map(PathBuf::from)
        .collect();
    let regional_levels = parse_region_levels(
        args.value("--region-levels"),
        regional_inputs.len(),
        default_region_level,
    )?;
    let options = SnowBakeOptions {
        base_heightmap: heightmap,
        regional_inputs,
        regional_levels,
        radius_m: parse_f64(args, "--radius-m", DEFAULT_RADIUS_M)?,
        quads: parse_usize(args, "--quads", 16)? as u32,
        base_level: parse_u8(args, "--base-level", 5)?,
        region_level: default_region_level,
        detail_level: parse_u8(args, "--detail-level", 17)?,
        blend_width_m: parse_f64(args, "--blend-width-m", 2_500.0)?,
        detail_margin_deg: parse_f64(args, "--detail-margin-deg", 0.003)?,
        snow_edge_blend_width_m: parse_f64(args, "--snow-edge-blend-width-m", 500.0)?,
        semantic_audit_tiles: parse_usize(args, "--semantic-audit-tiles", 96)?,
        coarse_snow: args.value("--coarse").map(PathBuf::from),
    };
    let started = Instant::now();
    let report = bake_snow_surface(&snow, &output, &options)
        .map_err(|err| format!("baking {}: {err}", output.display()))?;
    let report_json = serde_json::json!({
        "cook": report,
        "wall_clock_milliseconds": started.elapsed().as_secs_f64() * 1000.0,
        "source_snow": snow_path.display().to_string(),
    });
    fs::write(
        output.join("snow-bake-report.json"),
        serde_json::to_vec_pretty(&report_json).map_err(|err| err.to_string())?,
    )
    .map_err(|err| format!("writing snow-bake-report.json: {err}"))?;
    println!(
        "baked {} tiles / {} pages / {:.1} MiB in {:.1} ms; ground max difference {:.3} m",
        report.tiles,
        report.pages,
        report.payload_bytes as f64 / 1_048_576.0,
        started.elapsed().as_secs_f64() * 1000.0,
        report.ground_max_abs_difference_m
    );
    Ok(())
}

fn parse_crop(args: &Args) -> Result<[f64; 4], String> {
    let flag_index = args
        .values
        .iter()
        .position(|value| value == "--crop")
        .ok_or_else(|| "--crop west south east north is required".to_string())?;
    if flag_index + 4 >= args.values.len() {
        return Err("--crop needs four separate numbers: west south east north".into());
    }
    let mut crop = [0.0; 4];
    for (k, part) in args.values[flag_index + 1..flag_index + 5].iter().enumerate() {
        crop[k] = part
            .parse::<f64>()
            .map_err(|_| "invalid numeric value in --crop".to_string())?;
    }
    Ok(crop)
}

fn command_coarse(args: &Args) -> Result<(), String> {
    use snow::climate::Forcing;
    use snow::coarse::{CoarseSnow, CookOptions, Raster, Terrain, TerrainOptions, cook};
    let started = Instant::now();
    let output = PathBuf::from(args.required("--out")?);
    prepare_empty_output_dir(&output)?;
    let forcing_path = PathBuf::from(args.required("--forcing")?);
    let forcing = Forcing::load(&forcing_path)
        .map_err(|err| format!("reading forcing {}: {err}", forcing_path.display()))?;
    let raster_path = PathBuf::from(args.required("--raster")?);
    let raster = Raster::load(&raster_path)
        .map_err(|err| format!("reading raster {}: {err}", raster_path.display()))?;
    let terrain_options = TerrainOptions {
        block: parse_usize(args, "--block", 2)?,
        crop: parse_crop(args)?,
        radius_m: forcing.body.radius_m,
        holding_scale_m: parse_f64(args, "--holding-scale-m", 2.0)?,
        holding_angle_deg: parse_f64(args, "--holding-angle-deg", 55.0)?,
        horizon_reach_m: parse_f64(args, "--horizon-reach-m", 20_000.0)?,
        shelter_reach_m: parse_f64(args, "--shelter-reach-m", 1_000.0)?,
    };
    let defaults = CookOptions::default();
    let cook_options = CookOptions {
        seed: parse_u64(args, "--seed", defaults.seed)?,
        first_day: parse_f64(args, "--first-day", defaults.first_day)?,
        scene_day: parse_f64(args, "--scene-day", defaults.scene_day)?,
        ..defaults
    };
    let reference = match args.value("--reference-raster") {
        Some(path) => Some(
            Raster::load(Path::new(path)).map_err(|err| format!("reading reference {path}: {err}"))?,
        ),
        None => None,
    };
    let t = Instant::now();
    let terrain = Terrain::build(&raster, reference.as_ref(), &terrain_options)
        .map_err(|err| format!("preparing terrain: {err}"))?;
    drop(raster);
    drop(reference);
    let terrain_ms = t.elapsed().as_secs_f64() * 1e3;
    println!(
        "terrain: {} x {} cells ({} missing), source H = {:.3}, sub-grid variance x{:.2}, {:.0} ms",
        terrain.grid.width,
        terrain.grid.height,
        terrain.report.missing_cells,
        terrain.report.source_hurst,
        terrain.report.variance_scale,
        terrain_ms
    );
    let t = Instant::now();
    let (state, report) = cook(&terrain, &forcing, &cook_options)?;
    let cook_ms = t.elapsed().as_secs_f64() * 1e3;
    let generator = snow::weather_gen::check_statistics(&forcing, cook_options.seed, 300);
    let summary = serde_json::json!({
        "forcing": {
            "path": forcing_path.display().to_string(),
            "name": forcing.name,
            "kind": forcing.kind,
            "bytes": fs::metadata(&forcing_path).map(|m| m.len()).unwrap_or(0),
        },
        "raster": raster_path.display().to_string(),
        "terrain_options": terrain_options,
        "terrain": terrain.report,
        "cook": report,
        "generator_check": generator,
        "terrain_milliseconds": terrain_ms,
        "cook_milliseconds": cook_ms,
    });
    let mut snow = CoarseSnow::from_cook(
        &terrain,
        &state,
        cook_options.depletion_cv,
        terrain_options.holding_scale_m,
        parse_f64(args, "--regeneration-slope-m", 30.0)?,
        cook_options.seed,
        summary,
    );
    drop(state);
    let coverage = snow.coverage_table(200.0, 1_500.0);
    let points: Vec<serde_json::Value> = args
        .values("--point")
        .into_iter()
        .filter_map(|p| {
            let mut it = p.split(',').filter_map(|v| v.parse::<f64>().ok());
            let (lon, lat) = (it.next()?, it.next()?);
            Some(serde_json::json!({ "lon": lon, "lat": lat, "cell": snow.point(lon, lat) }))
        })
        .collect();
    if let Some(map) = snow.report.as_object_mut() {
        map.insert("coverage".into(), coverage);
        map.insert("points".into(), serde_json::json!(points));
        map.insert("peak_rss_bytes".into(), serde_json::json!(peak_rss_bytes()));
        map.insert(
            "wall_clock_milliseconds".into(),
            serde_json::json!(started.elapsed().as_secs_f64() * 1e3),
        );
    }
    snow.write(&output)
        .map_err(|err| format!("writing {}: {err}", output.display()))?;
    let ledger = &snow.report["cook"]["ledger"];
    println!(
        "cook: {} days in {:.1} s; snowfall {:.3e} kg, export {:.3e}, runoff {:.3e}, stored {:.3e}, relative residual {:.2e}",
        snow.report["cook"]["days"],
        cook_ms / 1e3,
        ledger["snowfall_kg"].as_f64().unwrap_or(0.0),
        ledger["drift_export_kg"].as_f64().unwrap_or(0.0),
        ledger["runoff_kg"].as_f64().unwrap_or(0.0),
        ledger["stored_kg"].as_f64().unwrap_or(0.0),
        ledger["relative_residual"].as_f64().unwrap_or(0.0),
    );
    println!(
        "wrote {} ({} bytes payload); peak RSS {:?} bytes; wall {:.1} s",
        output.display(),
        snow.grid.len() * snow.fields.len() * 4,
        peak_rss_bytes(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn command_analyze(args: &Args) -> Result<(), String> {
    let path = PathBuf::from(args.required("--snow")?);
    let grid = read_snow_grid(&path).map_err(|err| format!("reading {}: {err}", path.display()))?;
    let scales = if let Some(text) = args.value("--scales") {
        text.split(',')
            .map(str::parse::<f64>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| format!("invalid --scales list {text}"))?
    } else {
        default_feature_scales(grid.terrain().dx().min(grid.terrain().dy()))
    };
    let report = analyze_snow_grid(&grid, &scales)?;
    let json = serde_json::to_string_pretty(&report).map_err(|err| err.to_string())?;
    if let Some(out) = args.value("--out") {
        fs::write(out, json).map_err(|err| format!("writing {out}: {err}"))?;
    } else {
        println!("{json}");
    }
    Ok(())
}

fn command_compare(args: &Args) -> Result<(), String> {
    let a_path = PathBuf::from(
        args.value("--snow-a")
            .or_else(|| args.value("--a"))
            .filter(|value| !value.is_empty())
            .ok_or_else(|| "missing required --snow-a".to_string())?,
    );
    let b_path = PathBuf::from(
        args.value("--snow-b")
            .or_else(|| args.value("--b"))
            .filter(|value| !value.is_empty())
            .ok_or_else(|| "missing required --snow-b".to_string())?,
    );
    let a =
        read_snow_grid(&a_path).map_err(|err| format!("reading {}: {err}", a_path.display()))?;
    let b =
        read_snow_grid(&b_path).map_err(|err| format!("reading {}: {err}", b_path.display()))?;
    if a.terrain().width() != b.terrain().width()
        || a.terrain().height() != b.terrain().height()
        || a.terrain().x0() != b.terrain().x0()
        || a.terrain().y0() != b.terrain().y0()
        || a.terrain().dx() != b.terrain().dx()
        || a.terrain().dy() != b.terrain().dy()
    {
        return Err("compared snow grids do not share the same connected grid geometry".into());
    }
    let mut mass_sum_a = 0.0;
    let mut mass_sum_b = 0.0;
    let mut weighted_a = [0.0; 2];
    let mut weighted_b = [0.0; 2];
    let mut sum_abs_mass_diff = 0.0;
    let mut sumsq_mass_diff = 0.0;
    let mut max_gain = 0.0f64;
    let mut max_loss = 0.0f64;
    let mut sum_abs_depth_diff = 0.0;
    let mut max_abs_depth_diff = 0.0f64;
    let mut bare_a = 0usize;
    let mut bare_b = 0usize;
    let mut changed_bare = 0usize;
    for y in 0..a.terrain().height() {
        for x in 0..a.terrain().width() {
            let index = a.terrain().index(x, y);
            let (px, py) = a.terrain().cell_position(x, y);
            let ma = f64::from(a.mass_kg_m2()[index]);
            let mb = f64::from(b.mass_kg_m2()[index]);
            let da = f64::from(a.depth_at_index(index));
            let db = f64::from(b.depth_at_index(index));
            mass_sum_a += ma;
            mass_sum_b += mb;
            weighted_a[0] += ma * px;
            weighted_a[1] += ma * py;
            weighted_b[0] += mb * px;
            weighted_b[1] += mb * py;
            let md = mb - ma;
            sum_abs_mass_diff += md.abs();
            sumsq_mass_diff += md * md;
            max_gain = max_gain.max(md);
            max_loss = max_loss.min(md);
            let dd = db - da;
            sum_abs_depth_diff += dd.abs();
            max_abs_depth_diff = max_abs_depth_diff.max(dd.abs());
            let ba = da < 0.05;
            let bb = db < 0.05;
            bare_a += usize::from(ba);
            bare_b += usize::from(bb);
            changed_bare += usize::from(ba != bb);
        }
    }
    let count = a.terrain().len() as f64;
    let centroid = |weighted: [f64; 2], mass: f64| {
        if mass > 0.0 {
            [weighted[0] / mass, weighted[1] / mass]
        } else {
            [0.0, 0.0]
        }
    };
    let report = serde_json::json!({
        "schema_version": 1,
        "a": a_path.display().to_string(),
        "b": b_path.display().to_string(),
        "cell_count": a.terrain().len(),
        "mass_mean_kg_m2": {"a": mass_sum_a / count, "b": mass_sum_b / count},
        "mass_centroid_m": {"a": centroid(weighted_a, mass_sum_a), "b": centroid(weighted_b, mass_sum_b)},
        "mass_difference_kg_m2": {
            "mean_abs": sum_abs_mass_diff / count,
            "rms": (sumsq_mass_diff / count).sqrt(),
            "max_gain_b_minus_a": max_gain,
            "max_loss_b_minus_a": max_loss,
        },
        "depth_difference_m": {
            "mean_abs": sum_abs_depth_diff / count,
            "max_abs": max_abs_depth_diff,
        },
        "bare_cell_fraction_lt_5cm": {"a": bare_a as f64 / count, "b": bare_b as f64 / count},
        "changed_bare_cell_fraction": changed_bare as f64 / count,
    });
    let json = serde_json::to_string_pretty(&report).map_err(|err| err.to_string())?;
    if let Some(out) = args.value("--out") {
        fs::write(out, json).map_err(|err| format!("writing {out}: {err}"))?;
    } else {
        println!("{json}");
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct CurtainMarginAccumulator {
    cell_count: usize,
    sum_abs_depth_difference: f64,
    sum_signed_depth_difference: f64,
    sumsq_depth_difference: f64,
    max_abs_depth_difference: f64,
    max_location: Option<(usize, usize, f64, f64)>,
    changed_bare_cells: usize,
    bare_a_cells: usize,
    bare_b_cells: usize,
    mass_sum_a: f64,
    mass_sum_b: f64,
    weighted_a: [f64; 2],
    weighted_b: [f64; 2],
}

fn parse_margin_list(raw: Option<&str>) -> Result<Vec<f64>, String> {
    let Some(raw) = raw else {
        return Ok(vec![0.0, 250.0, 500.0, 1000.0, 1500.0]);
    };
    let margins = raw
        .split(',')
        .map(|part| {
            part.trim()
                .parse::<f64>()
                .map_err(|_| format!("invalid comma-separated --margins `{raw}`"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if margins.is_empty()
        || margins
            .iter()
            .any(|margin| !margin.is_finite() || *margin < 0.0)
    {
        return Err("--margins must be nonnegative finite metres".into());
    }
    Ok(margins)
}

fn sampled_depth_mass(snow: &SnowGrid, x: f64, y: f64) -> (f64, f64) {
    let state = snow.sample(x, y);
    let depth = f64::from(state.depth_m);
    (depth, depth * f64::from(state.density_kg_m3))
}

/// Compares a smaller connected grid with a larger curtain simulation by sampling the curtain
/// bilinearly at every original cell centre. This is validation instrumentation for open boundary
/// sensitivity; it does not alter either artifact.
fn command_compare_curtain(args: &Args) -> Result<(), String> {
    let a_path = PathBuf::from(
        args.value("--snow-a")
            .filter(|value| !value.is_empty())
            .ok_or_else(|| "missing required --snow-a".to_string())?,
    );
    let b_path = PathBuf::from(
        args.value("--snow-b")
            .filter(|value| !value.is_empty())
            .ok_or_else(|| "missing required --snow-b".to_string())?,
    );
    let a =
        read_snow_grid(&a_path).map_err(|err| format!("reading {}: {err}", a_path.display()))?;
    let b =
        read_snow_grid(&b_path).map_err(|err| format!("reading {}: {err}", b_path.display()))?;
    let (Some(geo_a), Some(geo_b)) = (a.terrain().geo(), b.terrain().geo()) else {
        return Err("curtain comparison requires georeferenced grids".into());
    };
    let same_projection = geo_a.projection == geo_b.projection;
    let margins = parse_margin_list(args.value("--margins"))?;
    let mut accumulators = vec![CurtainMarginAccumulator::default(); margins.len()];
    let x1 = a.terrain().x0() + a.terrain().width() as f64 * a.terrain().dx();
    let y1 = a.terrain().y0() + a.terrain().height() as f64 * a.terrain().dy();
    for y in 0..a.terrain().height() {
        let (_, py) = a.terrain().cell_position(0, y);
        for x in 0..a.terrain().width() {
            let (px, _) = a.terrain().cell_position(x, y);
            let distance_inside_a = (px - a.terrain().x0())
                .min(x1 - px)
                .min(py - a.terrain().y0())
                .min(y1 - py);
            let index = a.terrain().index(x, y);
            let depth_a = f64::from(a.depth_at_index(index));
            let mass_a = f64::from(a.mass_kg_m2()[index]);
            let (bx, by) = if same_projection {
                (px, py)
            } else {
                let (lon, lat) = a
                    .terrain()
                    .inverse_lon_lat(px, py)
                    .expect("georeferenced original grid");
                b.terrain()
                    .project_lon_lat(lon, lat)
                    .expect("georeferenced curtain grid")
            };
            let (depth_b, mass_b) = sampled_depth_mass(&b, bx, by);
            let depth_difference = depth_b - depth_a;
            let abs_depth_difference = depth_difference.abs();
            for (margin, accumulator) in margins.iter().zip(&mut accumulators) {
                if distance_inside_a < *margin {
                    continue;
                }
                accumulator.cell_count += 1;
                accumulator.sum_abs_depth_difference += abs_depth_difference;
                accumulator.sum_signed_depth_difference += depth_difference;
                accumulator.sumsq_depth_difference += depth_difference * depth_difference;
                if abs_depth_difference > accumulator.max_abs_depth_difference {
                    accumulator.max_abs_depth_difference = abs_depth_difference;
                    accumulator.max_location = Some((x, y, depth_a, depth_b));
                }
                let bare_a = depth_a < 0.05;
                let bare_b = depth_b < 0.05;
                accumulator.bare_a_cells += usize::from(bare_a);
                accumulator.bare_b_cells += usize::from(bare_b);
                accumulator.changed_bare_cells += usize::from(bare_a != bare_b);
                accumulator.mass_sum_a += mass_a;
                accumulator.mass_sum_b += mass_b;
                accumulator.weighted_a[0] += mass_a * px;
                accumulator.weighted_a[1] += mass_a * py;
                accumulator.weighted_b[0] += mass_b * px;
                accumulator.weighted_b[1] += mass_b * py;
            }
        }
    }

    let mut margin_reports = serde_json::Map::new();
    for (margin, accumulator) in margins.iter().zip(&accumulators) {
        if accumulator.cell_count == 0 {
            return Err(format!("margin {margin} leaves no original-grid cells"));
        }
        let count = accumulator.cell_count as f64;
        let centroid = |weighted: [f64; 2], mass: f64| {
            if mass > 0.0 {
                [weighted[0] / mass, weighted[1] / mass]
            } else {
                [0.0, 0.0]
            }
        };
        let centroid_a = centroid(accumulator.weighted_a, accumulator.mass_sum_a);
        let centroid_b = centroid(accumulator.weighted_b, accumulator.mass_sum_b);
        let key = if margin.fract() == 0.0 {
            format!("{}", *margin as u64)
        } else {
            margin.to_string()
        };
        margin_reports.insert(
            key,
            serde_json::json!({
                "cell_count": accumulator.cell_count,
                "mean_abs_depth_difference_m": accumulator.sum_abs_depth_difference / count,
                "mean_signed_depth_difference_curtain_minus_original_m": accumulator.sum_signed_depth_difference / count,
                "rms_depth_difference_m": (accumulator.sumsq_depth_difference / count).sqrt(),
                "max_abs_depth_difference_m": accumulator.max_abs_depth_difference,
                "max_location_xy_and_depths": accumulator.max_location,
                "changed_bare_cell_fraction_lt5cm": accumulator.changed_bare_cells as f64 / count,
                "bare_fraction_original": accumulator.bare_a_cells as f64 / count,
                "bare_fraction_curtain": accumulator.bare_b_cells as f64 / count,
                "mean_mass_original_kg_m2": accumulator.mass_sum_a / count,
                "mean_mass_curtain_sampled_kg_m2": accumulator.mass_sum_b / count,
                "mass_centroid_original_m": centroid_a,
                "mass_centroid_curtain_m": centroid_b,
                "centroid_shift_m": [centroid_b[0] - centroid_a[0], centroid_b[1] - centroid_a[1]],
            }),
        );
    }
    let report = serde_json::json!({
        "schema_version": 1,
        "original": a_path.display().to_string(),
        "curtain": b_path.display().to_string(),
        "original_crop": geo_a.crop,
        "curtain_crop": geo_b.crop,
        "note": "curtain grid sampled bilinearly at original cell centres; positive signed depth difference means the curtain state is deeper",
        "margins": margin_reports,
    });
    let json = serde_json::to_string_pretty(&report).map_err(|err| err.to_string())?;
    if let Some(out) = args.value("--out") {
        fs::write(out, json).map_err(|err| format!("writing {out}: {err}"))?;
    } else {
        println!("{json}");
    }
    Ok(())
}

fn command_fingerprint(args: &Args) -> Result<(), String> {
    if args.values.is_empty() {
        return Err("fingerprint needs at least one file".into());
    }
    for file in &args.values {
        let fingerprint =
            file_fingerprint(Path::new(file)).map_err(|err| format!("{file}: {err}"))?;
        println!(
            "{file} length={} crc32={:08x} fnv1a64={:016x}",
            fingerprint.length_bytes, fingerprint.crc32, fingerprint.fnv1a64
        );
    }
    Ok(())
}

#[derive(Serialize)]
struct ValidationReport {
    deterministic_identical: bool,
    wind_east_mass_centroid_x_m: f64,
    wind_west_mass_centroid_x_m: f64,
    wind_reversal_passed: bool,
    east_mass_budget: MassBudgetReport,
    west_mass_budget: MassBudgetReport,
    notes: Vec<String>,
}

fn command_validate(args: &Args) -> Result<(), String> {
    let out = PathBuf::from(args.required("--out")?);
    prepare_empty_output_dir(&out)?;
    let grid = ridge_test_grid(192, 192, 5.0)?;
    let partition = regular_partitions(&grid, 32).map_err(|err| err.to_string())?;
    let east_scenario = reversal_scenario(42_001, 90.0);
    let west_scenario = reversal_scenario(42_001, 270.0);
    let east = simulate(&grid, &east_scenario, &partition)?;
    let west = simulate(&grid, &west_scenario, &partition)?;
    let repeat = simulate(&grid, &east_scenario, &partition)?;
    let deterministic = east.columns.mass_kg_m2 == repeat.columns.mass_kg_m2
        && east.columns.density_kg_m3 == repeat.columns.density_kg_m3
        && east.columns.grain_radius_m == repeat.columns.grain_radius_m
        && east.columns.crust == repeat.columns.crust;
    let centroid_east = mass_centroid_x(&grid, &east.columns);
    let centroid_west = mass_centroid_x(&grid, &west.columns);
    let shared = Arc::new(grid);
    for (name, columns) in [("east", &east.columns), ("west", &west.columns)] {
        let snow = SnowGrid::from_columns(shared.clone(), columns)?;
        write_snow_grid(&out.join(format!("{name}.snowgrid")), &snow)
            .map_err(|err| format!("writing {name}.snowgrid: {err}"))?;
    }
    let report = ValidationReport {
        deterministic_identical: deterministic,
        wind_east_mass_centroid_x_m: centroid_east,
        wind_west_mass_centroid_x_m: centroid_west,
        wind_reversal_passed: centroid_east > 0.0 && centroid_west < 0.0,
        east_mass_budget: east.mass_budget,
        west_mass_budget: west.mass_budget,
        notes: vec![
            "centroid sign is the hard wind-reversal diagnostic on a symmetric ridge".into(),
            "budget partitions are regular 32-cell diagnostic tiles for this focused validation"
                .into(),
        ],
    };
    fs::write(
        out.join("validation.json"),
        serde_json::to_vec_pretty(&report).map_err(|err| err.to_string())?,
    )
    .map_err(|err| format!("writing validation.json: {err}"))?;
    println!(
        "validation: determinism={} reversal={} centroid east/west {:.3}/{:.3} m; closure {:.3e}/{:.3e}",
        deterministic,
        centroid_east > 0.0 && centroid_west < 0.0,
        centroid_east,
        centroid_west,
        report.east_mass_budget.closure_error_relative,
        report.west_mass_budget.closure_error_relative
    );
    if !deterministic || !(centroid_east > 0.0 && centroid_west < 0.0) {
        return Err("synthetic validation failed".into());
    }
    Ok(())
}

fn reversal_scenario(seed: u64, direction: f64) -> WeatherScenario {
    WeatherScenario {
        version: 1,
        seed,
        events: vec![
            WeatherEvent::Snowfall(SnowfallEvent {
                water_equivalent_kg_m2: 85.0,
                fresh_density_kg_m3: 90.0,
                fresh_grain_radius_m: 0.000_12,
                wind_direction_deg: direction,
                orographic_strength: 0.0,
                spatial_noise: 0.0,
                slope_stickiness: 0.0,
            }),
            WeatherEvent::Wind(WindEvent {
                direction_deg: direction,
                speed_m_s: 20.0,
                duration_hours: 6.0,
                erosion_strength: 0.95,
                max_transport_m: 700.0,
                wind_packing_density_kg_m3: 300.0,
            }),
            WeatherEvent::Gravity(GravityEvent {
                iterations: 18,
                mobility: 0.25,
                steep_bare_angle_deg: 57.0,
            }),
        ],
    }
}

fn mass_centroid_x(grid: &TerrainGrid, columns: &snow::SnowColumns) -> f64 {
    let mut weighted = 0.0;
    let mut total = 0.0;
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let index = grid.index(x, y);
            let mass = columns.mass_kg_m2[index];
            let (px, _) = grid.cell_position(x, y);
            weighted += mass * px;
            total += mass;
        }
    }
    if total > 0.0 { weighted / total } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_levels_parse_defaults_overrides_and_reject_bad_input() {
        assert_eq!(parse_region_levels(None, 2, 12).unwrap(), vec![12, 12]);
        assert_eq!(
            parse_region_levels(Some("8,18"), 2, 12).unwrap(),
            vec![8, 18]
        );
        assert!(parse_region_levels(Some("8"), 2, 12).is_err());
        assert!(parse_region_levels(Some("8,abc"), 2, 12).is_err());
        assert!(parse_region_levels(Some("8,31"), 2, 12).is_err());
        assert!(parse_region_levels(None, 1, 31).is_err());
    }

    #[test]
    fn margin_lists_parse_defaults_and_validate() {
        assert_eq!(
            parse_margin_list(None).unwrap(),
            vec![0.0, 250.0, 500.0, 1000.0, 1500.0]
        );
        assert_eq!(parse_margin_list(Some("0,500")).unwrap(), vec![0.0, 500.0]);
        assert!(parse_margin_list(Some("0,nope")).is_err());
        assert!(parse_margin_list(Some("-1")).is_err());
    }
}
