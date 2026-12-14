//! Adds statistical height detail below a regional raster's spacing (`refine.rs`), or
//! checks the refiner against a finer survey that it never sees.
use std::{env, error::Error, fs, path::Path};

use render_core::gpu::{Device, DeviceDesc};
mod refine;

use refine::{RefineSettings, Refined, refine};
use terrain::regional::RegionalHeightmap;

const USAGE: &str = "usage:
  refine-elevation refine SOURCE.f32 OUTPUT.f32 [options]
  refine-elevation validate TRUTH.f32 REPORT.json [options] [--hillshade PREFIX --crop X,Y]
options: --factor N (4)  --seed N (1)  --amplitude C  --hurst H  --patchiness SIGMA  --radius-m R (6371000)

validate block-averages TRUTH by the factor, refines the result back to TRUTH's grid and
compares: the west half is where the defaults were calibrated, the east half is held out.";

struct Options {
    settings: RefineSettings,
    radius_m: f64,
    hillshade: Option<String>,
    crop: (usize, usize),
}

fn parse(args: &[String]) -> Result<Options, Box<dyn Error>> {
    let mut o = Options { settings: RefineSettings::default(), radius_m: 6_371_000.0, hillshade: None, crop: (0, 0) };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        match flag.as_str() {
            "--factor" => o.settings.factor = value.parse()?,
            "--seed" => o.settings.seed = value.parse()?,
            "--amplitude" => o.settings.amplitude = value.parse()?,
            "--hurst" => o.settings.hurst = value.parse()?,
            "--patchiness" => o.settings.patchiness = value.parse()?,
            "--radius-m" => o.radius_m = value.parse()?,
            "--hillshade" => o.hillshade = Some(value.clone()),
            "--crop" => {
                let (x, y) = value.split_once(',').ok_or("--crop takes X,Y")?;
                o.crop = (x.parse()?, y.parse()?);
            }
            _ => return Err(format!("unknown option {flag}\n{USAGE}").into()),
        }
    }
    Ok(o)
}

fn settings_json(o: &Options, refined: &Refined) -> serde_json::Value {
    let s = o.settings;
    serde_json::json!({
        "factor": s.factor, "seed": s.seed, "amplitude": s.amplitude, "hurst": s.hurst,
        "patchiness": s.patchiness, "radius_m": o.radius_m,
        "source_spacing_m": refined.source_spacing_m, "wavelengths_m": refined.wavelengths_m,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let (Some(mode), Some(input), Some(output)) = (args.first(), args.get(1), args.get(2)) else {
        return Err(USAGE.into());
    };
    let options = parse(&args[3..])?;
    let device = Device::new(&DeviceDesc::default())?;
    match mode.as_str() {
        "refine" => refine_file(&device, Path::new(input), Path::new(output), &options),
        "validate" => validate(&device, Path::new(input), Path::new(output), &options),
        _ => Err(USAGE.into()),
    }
}

fn refine_file(device: &Device, input: &Path, output: &Path, o: &Options) -> Result<(), Box<dyn Error>> {
    let meta = output.with_extension("json");
    if output.extension().is_none_or(|e| e != "f32") || output.exists() || meta.exists() {
        return Err("choose an unused .f32 output and sidecar".into());
    }
    let source = RegionalHeightmap::load(input)?;
    let started = std::time::Instant::now();
    let refined = refine(device, &source, o.radius_m, o.settings)?;
    let seconds = started.elapsed().as_secs_f64();
    let bytes: Vec<u8> = refined.heights.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sidecar = serde_json::json!({
        "version": 1, "coordinate_system": "EPSG:4326", "units": "m",
        "width": refined.width, "height": refined.height, "bounds": source.bounds_degrees(),
        "source": format!("Statistical refinement (lab terrain-refinement) of: {}", source.source()),
        "refine": settings_json(o, &refined), "crc32": crc32fast::hash(&bytes),
    });
    fs::write(output, &bytes)?;
    fs::write(meta, serde_json::to_vec_pretty(&sidecar)?)?;
    println!(
        "{} x {} refined samples from {:.2} m source, wavelengths {:?} m, {seconds:.2} s",
        refined.width, refined.height, refined.source_spacing_m, refined.wavelengths_m
    );
    Ok(())
}

/// A row-major grid with its pixel size in metres per row.
struct Grid<'a> {
    w: usize,
    h: usize,
    v: &'a [f32],
}

fn block_mean(g: &Grid, n: usize) -> Vec<f32> {
    let (bw, bh) = (g.w / n, g.h / n);
    let mut out = vec![0.0f32; bw * bh];
    for by in 0..bh {
        for bx in 0..bw {
            let mut sum = 0.0f64;
            for y in 0..n {
                for x in 0..n {
                    sum += f64::from(g.v[(by * n + y) * g.w + bx * n + x]);
                }
            }
            out[by * bw + bx] = (sum / (n * n) as f64) as f32;
        }
    }
    out
}

/// Slope in degrees by central differences, NaN on the border.
fn slopes(g: &Grid, dx_m: &[f64], dy_m: f64) -> Vec<f32> {
    let mut out = vec![f32::NAN; g.w * g.h];
    for y in 1..g.h - 1 {
        for x in 1..g.w - 1 {
            let at = |x: usize, y: usize| f64::from(g.v[y * g.w + x]);
            let gx = (at(x + 1, y) - at(x - 1, y)) / (2.0 * dx_m[y]);
            let gy = (at(x, y + 1) - at(x, y - 1)) / (2.0 * dy_m);
            out[y * g.w + x] = gx.hypot(gy).atan().to_degrees() as f32;
        }
    }
    out
}

fn percentile(mut v: Vec<f64>, p: &[f64]) -> Vec<f64> {
    v.retain(|x| x.is_finite());
    v.sort_by(|a, b| a.total_cmp(b));
    p.iter().map(|q| v[((v.len() - 1) as f64 * q).round() as usize]).collect()
}

fn round(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn validate(device: &Device, input: &Path, output: &Path, o: &Options) -> Result<(), Box<dyn Error>> {
    let truth = RegionalHeightmap::load(input)?;
    let n = o.settings.factor as usize;
    let (tw, th, tv) = truth.grid();
    let (w, h) = ((tw / n) * n, (th / n) * n);
    let [west, _, _, north] = truth.bounds_degrees();
    let [dlon, dlat] = truth.pixel_degrees();
    let bounds = [west, north - h as f64 * dlat, west + w as f64 * dlon, north];
    let crop: Vec<f32> = (0..h).flat_map(|y| tv[y * tw..y * tw + w].iter().copied()).collect();
    let t = Grid { w, h, v: &crop };
    let source = RegionalHeightmap::from_samples(w / n, h / n, bounds, block_mean(&t, n), "block mean of truth".into())?;
    let refined = refine(device, &source, o.radius_m, o.settings)?;
    let (r, u) = (Grid { w, h, v: &refined.heights }, Grid { w, h, v: &refined.interpolated });

    let dy = o.radius_m * dlat.to_radians();
    let dx: Vec<f64> = (0..h)
        .map(|y| o.radius_m * (north - (y as f64 + 0.5) * dlat).to_radians().cos() * dlon.to_radians())
        .collect();
    let (st, su, sr) = (slopes(&t, &dx, dy), slopes(&u, &dx, dy), slopes(&r, &dx, dy));
    let (src, _, _) = source.grid();
    let (sv, bw) = (source.grid().2, src);
    let (agg_r, agg_u) = (block_mean(&r, n), block_mean(&u, n));

    let mut halves = serde_json::Map::new();
    for (name, x0, x1) in [("calibration_west", 0, w / 2), ("held_out_east", w / 2, w)] {
        let inside = |i: usize| (x0..x1).contains(&(i % w));
        let mut fractions = serde_json::Map::new();
        for limit in [30.0f32, 45.0, 60.0, 70.0, 80.0] {
            let frac = |s: &[f32]| {
                let (mut hit, mut all) = (0usize, 0usize);
                for (i, &v) in s.iter().enumerate() {
                    if inside(i) && v.is_finite() {
                        all += 1;
                        hit += usize::from(v > limit);
                    }
                }
                round(hit as f64 / all as f64)
            };
            fractions.insert(format!("over_{limit}"), serde_json::json!({ "truth": frac(&st), "interpolated": frac(&su), "refined": frac(&sr) }));
        }
        let rmse = |a: &Grid| {
            let (mut s, mut c) = (0.0f64, 0usize);
            for i in (0..w * h).filter(|&i| inside(i)) {
                s += (f64::from(a.v[i]) - f64::from(crop[i])).powi(2);
                c += 1;
            }
            round((s / c as f64).sqrt())
        };
        // Local amplitude: rms of the added detail against the true missing detail, in
        // windows of 8 x 8 source cells.
        let win = 8 * n;
        let (mut added, mut missing) = (0.0f64, 0.0f64);
        for i in (0..w * h).filter(|&i| inside(i)) {
            added += (f64::from(r.v[i]) - f64::from(u.v[i])).powi(2);
            missing += (f64::from(crop[i]) - f64::from(u.v[i])).powi(2);
        }
        let mut ratios = Vec::new();
        for wy in 0..h / win {
            for wx in (x0 / win)..(x1 / win) {
                let (mut a, mut b) = (0.0f64, 0.0f64);
                for y in wy * win..(wy + 1) * win {
                    for x in wx * win..(wx + 1) * win {
                        let i = y * w + x;
                        a += (f64::from(r.v[i]) - f64::from(u.v[i])).powi(2);
                        b += (f64::from(crop[i]) - f64::from(u.v[i])).powi(2);
                    }
                }
                if b > 0.0 {
                    ratios.push((a / b).sqrt());
                }
            }
        }
        let agg = |m: &[f32]| {
            let (mut s, mut c) = (0.0f64, 0usize);
            for (i, (&a, &b)) in m.iter().zip(sv).enumerate() {
                if (x0 / n..x1 / n).contains(&(i % bw)) {
                    s += (f64::from(a) - f64::from(b)).powi(2);
                    c += 1;
                }
            }
            round((s / c as f64).sqrt())
        };
        halves.insert(
            name.into(),
            serde_json::json!({
                "slope_fraction": fractions,
                "pointwise_rmse_m": { "interpolated": rmse(&u), "refined": rmse(&r) },
                "detail_rms_ratio_whole_half": round((added / missing).sqrt()),
                "detail_rms_ratio_p10_p50_p90": percentile(ratios, &[0.1, 0.5, 0.9]).into_iter().map(round).collect::<Vec<_>>(),
                "block_mean_error_rms_m": { "interpolated": agg(&agg_u), "refined": agg(&agg_r) },
            }),
        );
    }
    let report = serde_json::json!({ "truth": input, "settings": settings_json(o, &refined), "halves": halves });
    fs::write(output, serde_json::to_vec_pretty(&report)?)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    if let Some(prefix) = &o.hillshade {
        hillshade(&[&t, &u, &r], &dx, dy, o.crop, &format!("{prefix}.png"))?;
    }
    Ok(())
}

/// Truth, interpolated and refined side by side, lit from the north-west at 25 degrees.
fn hillshade(grids: &[&Grid], dx: &[f64], dy: f64, (cx, cy): (usize, usize), path: &str) -> Result<(), Box<dyn Error>> {
    const SIZE: usize = 600;
    let (az, el) = (300f64.to_radians(), 25f64.to_radians());
    let light = [az.sin() * el.cos(), az.cos() * el.cos(), el.sin()];
    let mut image = image::GrayImage::new((SIZE * grids.len() + 6 * (grids.len() - 1)) as u32, SIZE as u32);
    for (k, g) in grids.iter().enumerate() {
        for y in 0..SIZE {
            for x in 0..SIZE {
                let (gx, gy) = (cx + x, cy + y);
                if gx < 1 || gy < 1 || gx + 1 >= g.w || gy + 1 >= g.h {
                    continue;
                }
                let at = |x: usize, y: usize| f64::from(g.v[y * g.w + x]);
                let ex = (at(gx + 1, gy) - at(gx - 1, gy)) / (2.0 * dx[gy]);
                // Rows run south, so north-positive slope is the negative row difference.
                let ny = -(at(gx, gy + 1) - at(gx, gy - 1)) / (2.0 * dy);
                let norm = (ex * ex + ny * ny + 1.0).sqrt();
                let shade = ((-ex * light[0] - ny * light[1] + light[2]) / norm).clamp(0.0, 1.0);
                image.put_pixel((k * (SIZE + 6) + x) as u32, y as u32, image::Luma([(shade.powf(0.8) * 255.0) as u8]));
            }
        }
    }
    image.save(path)?;
    Ok(())
}
