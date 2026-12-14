use std::path::{Path, PathBuf};
use std::process::ExitCode;

use terrain::{Layout, cook, heightmap::Heightmap, regional::RegionalHeightmap};

const USAGE: &str = concat!(
    "cook-elevation SOURCE.png OUTPUT_DIR [--quads 16] [--levels 5] [--radius-m 6371000]\n",
    "Regional detail: [--region FILE.f32 ...] [--region-level FILE.f32 MAX_LEVEL ...] [--base-level 5] [--blend-width-m 2500]",
);

fn run() -> Result<(), String> {
    let mut args = std::env::args_os().skip(1);
    let source = args.next().ok_or(USAGE)?;
    if source == "--help" || source == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    let output = PathBuf::from(args.next().ok_or(USAGE)?);
    let mut quads = 16;
    let mut levels = 5;
    let mut radius = 6_371_000.0;
    let mut base_level = None;
    let mut feather_metres: f64 = 2500.0;
    let mut regions: Vec<(RegionalHeightmap, Option<u8>)> = Vec::new();
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag:?}"))?;
        if flag == "--region" {
            let path = PathBuf::from(value);
            let region = RegionalHeightmap::load(&path)
                .map_err(|err| format!("{}: {err}", path.display()))?;
            regions.push((region, None));
            continue;
        }
        if flag == "--region-level" {
            let path = PathBuf::from(value);
            let max_level_os = args
                .next()
                .ok_or_else(|| "missing MAX_LEVEL for --region-level".to_string())?;
            let max_level: u8 = max_level_os
                .to_str()
                .ok_or_else(|| "invalid MAX_LEVEL for --region-level".to_string())?
                .parse()
                .map_err(|_| format!("invalid MAX_LEVEL for --region-level: {max_level_os:?}"))?;
            let region = RegionalHeightmap::load(&path)
                .map_err(|err| format!("{}: {err}", path.display()))?;
            regions.push((region, Some(max_level)));
            continue;
        }
        let value = value
            .to_str()
            .ok_or_else(|| format!("invalid value for {flag:?}"))?;
        let invalid = || format!("invalid value for {flag:?}: {value}");
        match flag.to_str() {
            Some("--quads") => quads = value.parse().map_err(|_| invalid())?,
            Some("--base-level") => base_level = Some(value.parse().map_err(|_| invalid())?),
            Some("--blend-width-m") => feather_metres = value.parse().map_err(|_| invalid())?,
            Some("--levels") => {
                levels = value
                    .parse()
                    .map_err(|_| format!("invalid level count: {value}"))?
            }
            Some("--radius-m") => {
                radius = value
                    .parse()
                    .map_err(|_| format!("invalid radius: {value}"))?
            }
            _ => return Err(format!("unknown option {flag:?}")),
        }
    }
    let base_level = base_level.unwrap_or_else(|| {
        if regions.is_empty() {
            levels
        } else {
            5.min(levels)
        }
    });
    if base_level > levels || (regions.is_empty() && base_level != levels) {
        return Err(
            "--base-level must be at most --levels, and lower levels require --region".into(),
        );
    }
    if !feather_metres.is_finite() || feather_metres <= 0.0 {
        return Err("--blend-width-m must be positive and finite".into());
    }
    let heightmap = Heightmap::load(Path::new(&source))?;
    let layout = Layout::new(radius, quads).map_err(|err| err.to_string())?;
    let report = cook::bake(
        &output,
        layout,
        levels,
        |direction| {
            regions
                .iter()
                .fold(heightmap.sample(direction), |base, (region, _)| {
                    region.composite(direction, base, radius, feather_metres)
                })
        },
        |key| {
            key.level() < base_level
                || regions.iter().any(|(region, max_level)| {
                    key.level() < max_level.unwrap_or(levels) && region.intersects(key)
                })
        },
    )
    .map_err(|err| format!("{}: {err}", output.display()))?;
    println!(
        "{} tiles across {} pages, {:.2} MiB of heights",
        report.tiles,
        report.pages,
        report.height_bytes as f64 / 1_048_576.0
    );
    if !regions.is_empty() {
        let sources: Vec<_> = regions.iter().map(|(r, _)| r.source()).collect();
        let provenance = serde_json::to_vec_pretty(&sources).map_err(|err| err.to_string())?;
        let path = output.join("regional-sources.json");
        std::fs::write(&path, provenance).map_err(|err| format!("{}: {err}", path.display()))?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}
