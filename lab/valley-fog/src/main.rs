//! Command-line driver for the isolated valley-fog experiment.
//!
//! `cargo run -p valley-fog -- demo` writes reproducible outside/above/inside/descending frames.
//! `validate` measures the real-time shader against the CPU fine-step reference. `perf` measures
//! the full-resolution cost. Every artifact is written under `target/valley-fog/` by default.

use std::path::PathBuf;
use std::time::Instant;

use serde::Serialize;
use valley_fog::gpu_render::GpuRenderer;
use valley_fog::output::{ErrorStats, PixelError, error_stats, image_errors, worst_pixels, write_error_png, write_png};
use valley_fog::reference::{IntegratorSettings, medium_shadow_optical_depth, render_reference};
use valley_fog::scene::{DEMO_VIEWS, DemoScene, named_camera};

#[derive(Serialize)]
struct ValidationViewReport {
    view: String,
    mirror: ErrorStats,
    quality: ErrorStats,
    mirror_cpu_seconds: f64,
    reference_cpu_seconds: f64,
    worst_quality_pixels: Vec<PixelError>,
}

#[derive(Serialize)]
struct ValidationReport {
    width: u32,
    height: u32,
    realtime_settings: IntegratorSettings,
    reference_settings: IntegratorSettings,
    views: Vec<ValidationViewReport>,
}

#[derive(Serialize)]
struct PerfRow {
    view: String,
    fog_strengths: [f32; 2],
    frames: usize,
    median_submit_wall_ms: f64,
    median_gpu_ms: Option<f64>,
    min_gpu_ms: Option<f64>,
    max_gpu_ms: Option<f64>,
    memory_bytes: u64,
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn arg_u32(args: &[String], name: &str, default: u32) -> u32 {
    arg_value(args, name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn out_dir(args: &[String]) -> PathBuf {
    arg_value(args, "--out").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("target/valley-fog"))
}

fn usage() {
    eprintln!("usage:");
    eprintln!("  cargo run -p valley-fog -- demo [--out target/valley-fog] [--width 1280] [--height 720]");
    eprintln!("  cargo run -p valley-fog -- validate [--width 384] [--height 216]");
    eprintln!("  cargo run -p valley-fog -- perf [--width 1920] [--height 1080] [--frames 10]");
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    Some(v[v.len() / 2])
}

fn demo(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let width = arg_u32(args, "--width", 1280);
    let height = arg_u32(args, "--height", 720);
    let out = out_dir(args);
    let scene = DemoScene::new();
    let mut gpu = GpuRenderer::new(&scene)?;
    let settings = IntegratorSettings::realtime();
    for view in DEMO_VIEWS {
        let camera = named_camera(&scene, view, width, height).ok_or_else(|| format!("unknown view {view}"))?;
        let image = gpu.render(&scene, &camera, &settings, width, height)?;
        let path = out.join(format!("{view}.png"));
        write_png(&path, &image.pixels, width, height, settings.exposure)?;
        let centre = image.pixels[(height / 2 * width + width / 2) as usize];
        let max_lum = image.pixels.iter().map(|p| p.x.max(p.y).max(p.z)).fold(0.0f32, f32::max);
        println!("{view}: {} (wall {:.3} ms, gpu {:?} ms, centre {:?} nits, max {:.0})", path.display(), image.submit_wall_ms, image.pass_gpu_ms, centre, max_lum);
    }

    // Controls prove that the second basin is independent rather than a global uniform-fog toggle.
    let camera = named_camera(&scene, "outside", width, height).expect("outside");
    let mut clear = settings;
    clear.valley_strengths = [0.0, 0.0];
    let image = gpu.render(&scene, &camera, &clear, width, height)?;
    write_png(&out.join("outside-clear-control.png"), &image.pixels, width, height, settings.exposure)?;
    let mut second = settings;
    second.valley_strengths = [0.0, 1.0];
    let image = gpu.render(&scene, &camera, &second, width, height)?;
    write_png(&out.join("outside-second-basin.png"), &image.pixels, width, height, settings.exposure)?;
    println!("controls: {}", out.display());
    Ok(())
}

fn validate(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let width = arg_u32(args, "--width", 384);
    let height = arg_u32(args, "--height", 216);
    let out = out_dir(args);
    let scene = DemoScene::new();
    let mut gpu = GpuRenderer::new(&scene)?;
    let realtime = IntegratorSettings::realtime();
    let reference_settings = IntegratorSettings::reference();
    let mut views = Vec::new();

    for view in DEMO_VIEWS {
        let camera = named_camera(&scene, view, width, height).expect("demo view");
        let gpu_realtime = gpu.render(&scene, &camera, &realtime, width, height)?;

        // Mirror check: identical quadrature settings. This isolates CPU/GPU arithmetic and data
        // sameness from the intentional real-time/step-count approximation.
        let started = Instant::now();
        let cpu_mirror = render_reference(&scene, gpu.cpu_luts(), &realtime, &camera, width, height);
        let mirror_cpu_seconds = started.elapsed().as_secs_f64();
        let mirror_errors = image_errors(&cpu_mirror, &gpu_realtime.pixels, realtime.exposure);
        let mirror = error_stats(mirror_errors, &cpu_mirror, &gpu_realtime.pixels, realtime.exposure);

        // Quality check: the shipped settings against the fine-step CPU reference.
        let started = Instant::now();
        let cpu_reference = render_reference(&scene, gpu.cpu_luts(), &reference_settings, &camera, width, height);
        let reference_cpu_seconds = started.elapsed().as_secs_f64();
        let quality_errors = image_errors(&cpu_reference, &gpu_realtime.pixels, realtime.exposure);
        let worst_quality_pixels = worst_pixels(&cpu_reference, &gpu_realtime.pixels, &quality_errors, width, 12);
        let quality = error_stats(quality_errors.clone(), &cpu_reference, &gpu_realtime.pixels, realtime.exposure);

        write_png(&out.join(format!("validate-{view}-gpu.png")), &gpu_realtime.pixels, width, height, realtime.exposure)?;
        write_png(&out.join(format!("validate-{view}-reference.png")), &cpu_reference, width, height, realtime.exposure)?;
        write_error_png(&out.join(format!("validate-{view}-error.png")), &quality_errors, width, height)?;
        println!(
            "{view}: mirror mean {:.4e}/p95 {:.4e}/max {:.4e}; quality mean {:.4e}/p95 {:.4e}/max {:.4e}",
            mirror.mean, mirror.p95, mirror.max, quality.mean, quality.p95, quality.max
        );
        views.push(ValidationViewReport {
            view: view.to_string(),
            mirror,
            quality,
            mirror_cpu_seconds,
            reference_cpu_seconds,
            worst_quality_pixels,
        });
    }

    let report = ValidationReport { width, height, realtime_settings: realtime, reference_settings, views };
    std::fs::create_dir_all(&out)?;
    std::fs::write(out.join("validation.json"), serde_json::to_string_pretty(&report)?)?;
    println!("report: {}", out.join("validation.json").display());
    Ok(())
}

fn perf(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let width = arg_u32(args, "--width", 1920);
    let height = arg_u32(args, "--height", 1080);
    let frames = arg_u32(args, "--frames", 10).max(1) as usize;
    let out = out_dir(args);
    let scene = DemoScene::new();
    let mut gpu = GpuRenderer::new(&scene)?;
    let base = IntegratorSettings::realtime();
    let mut rows = Vec::new();
    for (view, strengths) in [("outside", [1.0, 0.0]), ("inside", [1.0, 0.0]), ("outside", [0.0, 0.0])] {
        let camera = named_camera(&scene, view, width, height).expect("view");
        let mut settings = base;
        settings.valley_strengths = strengths;
        // Warmup includes one full-resolution dispatch and output allocation.
        let _ = gpu.render(&scene, &camera, &settings, width, height)?;
        let mut walls = Vec::new();
        let mut gpus = Vec::new();
        let mut last = None;
        for _ in 0..frames {
            let image = gpu.render(&scene, &camera, &settings, width, height)?;
            walls.push(image.submit_wall_ms);
            if let Some(g) = image.pass_gpu_ms {
                gpus.push(g);
            }
            last = Some(image);
        }
        let row = PerfRow {
            view: view.to_string(),
            fog_strengths: strengths,
            frames,
            median_submit_wall_ms: median(walls).unwrap_or(0.0),
            median_gpu_ms: median(gpus.clone()),
            min_gpu_ms: gpus.iter().copied().reduce(f64::min),
            max_gpu_ms: gpus.iter().copied().reduce(f64::max),
            memory_bytes: last.as_ref().map(|i| i.memory_bytes).unwrap_or(0),
        };
        println!(
            "{} fog {:?}: median wall {:.3} ms, gpu median {:?} ms, range {:?}..{:?}, memory {:.2} MiB",
            row.view,
            row.fog_strengths,
            row.median_submit_wall_ms,
            row.median_gpu_ms,
            row.min_gpu_ms,
            row.max_gpu_ms,
            row.memory_bytes as f64 / 1048576.0
        );
        rows.push(row);
    }
    std::fs::create_dir_all(&out)?;
    std::fs::write(out.join("performance.json"), serde_json::to_string_pretty(&rows)?)?;
    println!("report: {}", out.join("performance.json").display());
    Ok(())
}

fn scan(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let width = arg_u32(args, "--width", 960);
    let height = arg_u32(args, "--height", 540);
    let scene = DemoScene::new();
    let mut gpu = GpuRenderer::new(&scene)?;
    let camera = named_camera(&scene, "outside", width, height).expect("outside");
    let base = IntegratorSettings::realtime();
    let mut cases: Vec<(&str, IntegratorSettings)> = vec![("base", base)];
    let mut air2 = base;
    air2.air_step_length = 2000.0;
    cases.push(("air 2000m", air2));
    let mut fog128 = base;
    fog128.fog_step_length = 128.0;
    cases.push(("fog 128m", fog128));
    let mut fog256 = base;
    fog256.fog_step_length = 256.0;
    cases.push(("fog 256m", fog256));
    let mut no_medium_shadow = base;
    no_medium_shadow.shadow_steps = 0;
    no_medium_shadow.ambient_steps = 0;
    cases.push(("no fog shadow/ambient rays", no_medium_shadow));
    let mut no_terrain_shadow = base;
    no_terrain_shadow.terrain_shadow_steps = 0;
    cases.push(("no terrain shadow", no_terrain_shadow));
    let mut sparse = base;
    sparse.fog_step_length = 128.0;
    sparse.air_step_length = 2000.0;
    sparse.shadow_steps = 2;
    sparse.ambient_steps = 1;
    sparse.terrain_shadow_steps = 6;
    cases.push(("sparse combined", sparse));
    for (name, settings) in cases {
        let _ = gpu.render(&scene, &camera, &settings, width, height)?;
        let mut times = Vec::new();
        for _ in 0..5 {
            let out = gpu.render(&scene, &camera, &settings, width, height)?;
            times.push(out.pass_gpu_ms.unwrap_or(out.submit_wall_ms));
        }
        println!("{name}: median {:.3} ms", median(times).unwrap_or(0.0));
    }
    Ok(())
}

fn probe() {
    let scene = DemoScene::new();
    for z in [16_000.0, 14_000.0, 12_000.0, 10_000.0, 8_000.0, 6_000.0, 4_000.0, 2_000.0, 0.0, -2_000.0, -6_000.0, -12_000.0] {
        let mut line = format!("z {z:9.0}:");
        for x in [-12_000.0, -8_000.0, -4_000.0, 0.0, 4_000.0, 8_000.0, 12_000.0, 16_000.0] {
            line += &format!(" {:5.0}", scene.heightfield.height(x, z));
        }
        println!("{line}");
    }
    println!("probe points");
    for (x, z) in [(0.0, 8500.0), (2000.0, 9000.0), (4000.0, 9000.0), (5000.0, 9500.0), (-2000.0, 8500.0), (6000.0, 10000.0), (3000.0, 8000.0)] {
        println!("x {x} z {z} h {:.1}", scene.heightfield.height(x, z));
    }
    let settings = IntegratorSettings::realtime();
    println!("fog-top light probes: x z ground terrain_vis tau_shadow density");
    for (x, z) in [(-10_000.0, 0.0), (-10_000.0, 4_000.0), (-11_000.0, 8_000.0), (-7_000.0, 2_000.0), (-5_000.0, 2_500.0)] {
        let p = glam::Vec3::new(x, 2_100.0, z);
        let vis = scene.heightfield.sun_visibility(p, scene.sun_direction, settings.terrain_shadow_distance, settings.terrain_shadow_steps);
        let tau = medium_shadow_optical_depth(&scene, &settings, p);
        let d = valley_fog::medium::medium_density_at(&scene.density, p, settings.valley_strengths);
        println!("{x:.0} {z:.0} {:.0} {vis:.2} {tau:.3} {:.5}", scene.heightfield.height(x, z), d.total());
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("demo") => demo(&args),
        Some("validate") => validate(&args),
        Some("perf") => perf(&args),
        Some("probe") => { probe(); Ok(()) },
        Some("scan") => scan(&args),
        _ => {
            usage();
            std::process::exit(2);
        }
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
