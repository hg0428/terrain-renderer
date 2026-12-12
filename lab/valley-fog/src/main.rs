//! Command-line driver for the isolated valley-fog experiment.
//!
//! `cargo run -p valley-fog -- demo` writes reproducible outside/above/inside/descending frames.
//! `validate` measures the real-time shader against the CPU fine-step reference. `perf` measures
//! the full-resolution cost. Every artifact is written under `target/valley-fog/` by default.

use std::path::PathBuf;
use std::time::Instant;

use serde::Serialize;
use valley_fog::gpu_render::GpuRenderer;
use valley_fog::output::{ErrorStats, compare_images, write_png};
use valley_fog::reference::{IntegratorSettings, render_reference};
use valley_fog::scene::{DEMO_VIEWS, DemoScene, named_camera};

#[derive(Serialize)]
struct ValidationReport {
    width: u32,
    height: u32,
    realtime_settings: IntegratorSettings,
    reference_settings: IntegratorSettings,
    mirror: ErrorStats,
    quality: ErrorStats,
    reference_cpu_seconds: f64,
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
        println!("{view}: {} (wall {:.3} ms, gpu {:?} ms)", path.display(), image.submit_wall_ms, image.pass_gpu_ms);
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
    let camera = named_camera(&scene, "outside", width, height).expect("outside");
    let realtime = IntegratorSettings::realtime();
    let reference_settings = IntegratorSettings::reference();

    // Mirror check: identical quadrature settings. This isolates CPU/GPU arithmetic and data
    // sameness from the intentional real-time/step-count approximation.
    let gpu_mirror = gpu.render(&scene, &camera, &realtime, width, height)?;
    let started = Instant::now();
    let cpu_mirror = render_reference(&scene, gpu.cpu_luts(), &realtime, &camera, width, height);
    let mirror_cpu_seconds = started.elapsed().as_secs_f64();
    let mirror = compare_images(&cpu_mirror, &gpu_mirror.pixels, realtime.exposure);

    // Quality check: the shipped settings against the fine-step CPU reference.
    let started = Instant::now();
    let cpu_reference = render_reference(&scene, gpu.cpu_luts(), &reference_settings, &camera, width, height);
    let reference_cpu_seconds = started.elapsed().as_secs_f64();
    let gpu_realtime = gpu.render(&scene, &camera, &realtime, width, height)?;
    let quality = compare_images(&cpu_reference, &gpu_realtime.pixels, realtime.exposure);

    write_png(&out.join("validate-gpu.png"), &gpu_realtime.pixels, width, height, realtime.exposure)?;
    write_png(&out.join("validate-reference.png"), &cpu_reference, width, height, realtime.exposure)?;
    let report = ValidationReport { width, height, realtime_settings: realtime, reference_settings, mirror, quality, reference_cpu_seconds };
    std::fs::create_dir_all(&out)?;
    std::fs::write(out.join("validation.json"), serde_json::to_string_pretty(&report)?)?;
    println!("mirror ({mirror_cpu_seconds:.2} s CPU): mean {:.4e}, p95 {:.4e}, max {:.4e}, mean abs {:.4e}", mirror.mean, mirror.p95, mirror.max, mirror.mean_absolute);
    println!("quality ({reference_cpu_seconds:.2} s CPU): mean {:.4e}, p95 {:.4e}, max {:.4e}, mean abs {:.4e}", quality.mean, quality.p95, quality.max, quality.mean_absolute);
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
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("demo") => demo(&args),
        Some("validate") => validate(&args),
        Some("perf") => perf(&args),
        Some("probe") => { probe(); Ok(()) },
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
