//! Command-line driver for the isolated valley-fog experiment.
//!
//! `cargo run -p valley-fog -- demo` writes reproducible outside/above/inside/descending frames.
//! `validate` measures the real-time shader against the CPU fine-step reference. `perf` measures
//! the full-resolution cost. Every artifact is written under `target/valley-fog/` by default.

use std::path::PathBuf;
use std::time::Instant;

use glam::Vec3;
use serde::Serialize;
use valley_fog::gpu_render::GpuRenderer;
use valley_fog::medium::{FOG_MAX, FOG_MIN, procedural_unit_density_at};
use valley_fog::output::{
    ErrorStats, PixelError, error_stats, error_stats_subset, image_errors, worst_pixels,
    write_error_png, write_png,
};
use valley_fog::reference::{
    IntegratorSettings, integrate_medium_ray, lowres_edge_mask, lowres_edge_report,
    lowres_luminance_curvature_stats, lowres_refinement_counts, lowres_tau_curvature_stats,
    medium_lighting_at, medium_shadow_optical_depth, medium_vertical_optical_depth,
    render_realtime_cpu, render_reference, shade_surface,
};
use valley_fog::scene::{Camera, DEMO_VIEWS, DemoScene, named_camera};

#[derive(Serialize)]
struct ValidationViewReport {
    view: String,
    mirror: ErrorStats,
    quality: ErrorStats,
    quality_surface_rays: ErrorStats,
    quality_open_rays: ErrorStats,
    mirror_cpu_seconds: f64,
    reference_cpu_seconds: f64,
    worst_quality_pixels: Vec<PixelError>,
    cpu_edge_count: usize,
    gpu_edge_count: usize,
    edge_mismatches: usize,
}

#[derive(Serialize)]
struct ValidationReport {
    width: u32,
    height: u32,
    realtime_settings: IntegratorSettings,
    reference_settings: IntegratorSettings,
    views: Vec<ValidationViewReport>,
}

struct PerfScenario {
    view: &'static str,
    strengths: [f32; 2],
    camera: Camera,
    settings: IntegratorSettings,
    submit_cpus: Vec<f64>,
    walls: Vec<f64>,
    readbacks: Vec<f64>,
    gpus: Vec<f64>,
    depths: Vec<f64>,
    volumes: Vec<f64>,
    composites: Vec<f64>,
    combined_medium: Vec<f64>,
    memory_bytes: Option<u64>,
}

#[derive(Serialize)]
struct PerfRow {
    view: String,
    fog_strengths: [f32; 2],
    frames: usize,
    median_submit_cpu_ms: f64,
    median_submit_wall_ms: f64,
    median_readback_wall_ms: f64,
    median_gpu_ms: Option<f64>,
    min_gpu_ms: Option<f64>,
    max_gpu_ms: Option<f64>,
    split_opaque_depth_ms: Option<f64>,
    split_volume_ms: Option<f64>,
    split_composite_ms: Option<f64>,
    combined_volume_composite_ms: Option<f64>,
    min_opaque_depth_ms: Option<f64>,
    min_volume_ms: Option<f64>,
    min_composite_ms: Option<f64>,
    min_combined_volume_composite_ms: Option<f64>,
    memory_bytes: u64,
}

#[derive(Clone, Copy, Serialize)]
struct MemoryBreakdown {
    density_bytes: u64,
    optical_depth_bytes: u64,
    sun_shadow_bytes: u64,
    fog_owned_persistent_bytes: u64,
    lab_persistent_including_shadow_bytes: u64,
    shared_validation_bytes: u64,
    lowres_target_bytes: u64,
    validation_target_bytes: u64,
}

#[derive(Serialize)]
struct PerfReport {
    width: u32,
    height: u32,
    realtime_settings: IntegratorSettings,
    memory: MemoryBreakdown,
    scenarios: Vec<PerfRow>,
}

#[derive(Serialize)]
struct MotionFrameReport {
    sequence: String,
    frame: u32,
    camera_position: [f32; 3],
    submit_wall_ms: f64,
    gpu_ms: Option<f64>,
    mean_luminance: f32,
    edge_fraction: f32,
    centre_rgb: [f32; 3],
    previous_mean_absolute_delta: Option<f32>,
    previous_mean_relative_delta: Option<f32>,
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn arg_u32(args: &[String], name: &str, default: u32) -> u32 {
    arg_value(args, name)
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn out_dir(args: &[String]) -> PathBuf {
    arg_value(args, "--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/valley-fog"))
}

fn usage() {
    eprintln!("usage:");
    eprintln!(
        "  cargo run -p valley-fog -- demo [--out target/valley-fog] [--width 1280] [--height 720]"
    );
    eprintln!("  cargo run -p valley-fog -- validate [--width 384] [--height 216]");
    eprintln!("  cargo run -p valley-fog -- perf [--width 1920] [--height 1080] [--frames 10]");
    eprintln!("  cargo run -p valley-fog -- qscan|densityscan|lightscan|refconv|refinescan");
    eprintln!("  cargo run -p valley-fog -- surfprobe [--view descending] [--x 13] [--y 44]");
    eprintln!("  cargo run -p valley-fog -- shadowprobe");
    eprintln!("  cargo run -p valley-fog -- edgeprobe [--view above] [--x 226] [--y 115]");
    eprintln!("  cargo run -p valley-fog -- motion [--width 320] [--height 180] [--frames 17]");
    eprintln!("  cargo run -p valley-fog -- bakecost");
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
        let camera = named_camera(&scene, view, width, height)
            .ok_or_else(|| format!("unknown view {view}"))?;
        let image = gpu.render(&scene, &camera, &settings, width, height)?;
        let path = out.join(format!("{view}.png"));
        write_png(&path, &image.pixels, width, height, settings.exposure)?;
        let centre = image.pixels[(height / 2 * width + width / 2) as usize];
        let max_lum = image
            .pixels
            .iter()
            .map(|p| p.x.max(p.y).max(p.z))
            .fold(0.0f32, f32::max);
        println!(
            "{view}: {} (wall {:.3} ms, gpu {:?} ms, centre {:?} nits, max {:.0})",
            path.display(),
            image.submit_wall_ms,
            image.pass_gpu_ms,
            centre,
            max_lum
        );
    }

    // Controls prove that the second basin is independent rather than a global uniform-fog toggle.
    let camera = named_camera(&scene, "outside", width, height).expect("outside");
    let mut clear = settings;
    clear.valley_strengths = [0.0, 0.0];
    let image = gpu.render(&scene, &camera, &clear, width, height)?;
    write_png(
        &out.join("outside-clear-control.png"),
        &image.pixels,
        width,
        height,
        settings.exposure,
    )?;
    let mut second = settings;
    second.valley_strengths = [0.0, 1.0];
    let image = gpu.render(&scene, &camera, &second, width, height)?;
    write_png(
        &out.join("outside-second-basin.png"),
        &image.pixels,
        width,
        height,
        settings.exposure,
    )?;

    let basin_camera = named_camera(&scene, "basins", width, height).expect("basins view");
    let image = gpu.render(&scene, &basin_camera, &settings, width, height)?;
    write_png(
        &out.join("basins-first-only.png"),
        &image.pixels,
        width,
        height,
        settings.exposure,
    )?;
    let image = gpu.render(&scene, &basin_camera, &second, width, height)?;
    write_png(
        &out.join("basins-second-only.png"),
        &image.pixels,
        width,
        height,
        settings.exposure,
    )?;
    println!("controls: {}", out.display());
    Ok(())
}

fn validate(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let width = arg_u32(args, "--width", 384);
    let height = arg_u32(args, "--height", 216);
    let out = out_dir(args);
    let scene = DemoScene::new();
    let mut gpu = GpuRenderer::new(&scene)?;
    let mut realtime = IntegratorSettings::realtime();
    realtime.volume_resolution_divisor =
        arg_u32(args, "--volume-divisor", realtime.volume_resolution_divisor).max(1);
    if let Some(raw) = arg_value(args, "--fog-step") {
        realtime.fog_step_length = raw.parse::<f32>()?.max(1.0);
        realtime.max_fog_steps = ((40_000.0 / realtime.fog_step_length).ceil() as u32).max(1);
    }
    if let Some(raw) = arg_value(args, "--lowres-edge") {
        realtime.lowres_edge_optical_depth = raw.parse::<f32>()?.max(0.0);
    }
    if let Some(raw) = arg_value(args, "--lowres-luminance") {
        realtime.lowres_edge_luminance = raw.parse::<f32>()?.max(0.0);
    }
    let mut reference_settings = IntegratorSettings::reference();
    if args.iter().any(|a| a == "--exact-visibility-reference") {
        // Expensive audit mode: use the binary heightfield oracle for in-volume sun visibility.
        // The default reference intentionally uses the same smooth production shadow-map input so
        // primary-quadrature convergence is measurable; this flag isolates shadow representation error.
        reference_settings.exact_volume_terrain_visibility = true;
    }
    let mut views = Vec::new();
    let selected_view = arg_value(args, "--view");

    for view in DEMO_VIEWS.iter().copied().filter(|view| {
        selected_view
            .as_ref()
            .is_none_or(|selected| selected == *view)
    }) {
        let camera = named_camera(&scene, view, width, height).expect("demo view");
        let gpu_realtime = gpu.render(&scene, &camera, &realtime, width, height)?;

        // Mirror check: identical quadrature settings. This isolates CPU/GPU arithmetic and data
        // sameness from the intentional real-time/step-count approximation.
        let opaque_depth = gpu.read_opaque_depth(width, height)?;
        let started = Instant::now();
        let cpu_mirror = render_realtime_cpu(
            &scene,
            gpu.cpu_luts(),
            &realtime,
            &camera,
            width,
            height,
            Some(&opaque_depth),
        );
        let mirror_cpu_seconds = started.elapsed().as_secs_f64();
        let mirror_errors = image_errors(&cpu_mirror, &gpu_realtime.pixels, realtime.exposure);
        let mirror = error_stats(
            mirror_errors,
            &cpu_mirror,
            &gpu_realtime.pixels,
            realtime.exposure,
        );
        let cpu_edges = lowres_edge_mask(
            &scene,
            gpu.cpu_luts(),
            &realtime,
            &camera,
            width,
            height,
            Some(&opaque_depth),
        );
        let edge_mismatches = cpu_edges
            .iter()
            .zip(&gpu_realtime.edge_mask)
            .filter(|(a, b)| a != b)
            .count();
        let cpu_edge_count = cpu_edges.iter().filter(|&&v| v).count();
        let gpu_edge_count = gpu_realtime.edge_mask.iter().filter(|&&v| v).count();

        // Quality check: the shipped settings against the fine-step CPU reference.
        let started = Instant::now();
        let cpu_reference = render_reference(
            &scene,
            gpu.cpu_luts(),
            &reference_settings,
            &camera,
            width,
            height,
        );
        let reference_cpu_seconds = started.elapsed().as_secs_f64();
        let quality_errors = image_errors(&cpu_reference, &gpu_realtime.pixels, realtime.exposure);
        let worst_quality_pixels = worst_pixels(
            &cpu_reference,
            &gpu_realtime.pixels,
            &quality_errors,
            width,
            12,
        );
        let quality = error_stats(
            quality_errors.clone(),
            &cpu_reference,
            &gpu_realtime.pixels,
            realtime.exposure,
        );
        let terrain_hit: Vec<bool> = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .map(|(x, y)| {
                let dir = camera.ray(x, y, width, height);
                scene
                    .heightfield
                    .intersect(camera.position, dir, 80_000.0)
                    .is_some()
            })
            .collect();
        let quality_surface_rays = error_stats_subset(
            &quality_errors,
            &cpu_reference,
            &gpu_realtime.pixels,
            realtime.exposure,
            |i| terrain_hit[i],
        );
        let quality_open_rays = error_stats_subset(
            &quality_errors,
            &cpu_reference,
            &gpu_realtime.pixels,
            realtime.exposure,
            |i| !terrain_hit[i],
        );

        let edge_visual: Vec<Vec3> = cpu_edges
            .iter()
            .zip(&gpu_realtime.edge_mask)
            .map(|(&c, &g)| match (c, g) {
                (true, true) => Vec3::new(1.0, 1.0, 0.0),
                (true, false) => Vec3::new(1.0, 0.0, 0.0),
                (false, true) => Vec3::new(0.0, 0.5, 1.0),
                (false, false) => Vec3::ZERO,
            })
            .collect();
        write_png(
            &out.join(format!("validate-{view}-edges.png")),
            &edge_visual,
            width,
            height,
            1.0,
        )?;
        write_png(
            &out.join(format!("validate-{view}-gpu.png")),
            &gpu_realtime.pixels,
            width,
            height,
            realtime.exposure,
        )?;
        write_png(
            &out.join(format!("validate-{view}-cpu-realtime.png")),
            &cpu_mirror,
            width,
            height,
            realtime.exposure,
        )?;
        write_png(
            &out.join(format!("validate-{view}-reference.png")),
            &cpu_reference,
            width,
            height,
            realtime.exposure,
        )?;
        write_error_png(
            &out.join(format!("validate-{view}-error.png")),
            &quality_errors,
            width,
            height,
        )?;
        println!(
            "{view}: mirror mean {:.4e}/p95 {:.4e}/max {:.4e}; quality mean {:.4e}/p95 {:.4e}/max {:.4e}; surface {:.4e}/{:.4e}, open {:.4e}/{:.4e}; edges cpu/gpu/mismatch {}/{}/{}",
            mirror.mean,
            mirror.p95,
            mirror.max,
            quality.mean,
            quality.p95,
            quality.max,
            quality_surface_rays.mean,
            quality_surface_rays.p95,
            quality_open_rays.mean,
            quality_open_rays.p95,
            cpu_edge_count,
            gpu_edge_count,
            edge_mismatches
        );
        views.push(ValidationViewReport {
            view: view.to_string(),
            mirror,
            quality,
            quality_surface_rays,
            quality_open_rays,
            mirror_cpu_seconds,
            reference_cpu_seconds,
            worst_quality_pixels,
            cpu_edge_count,
            gpu_edge_count,
            edge_mismatches,
        });
    }

    if views.is_empty() {
        return Err(format!(
            "unknown validation view {:?}; expected one of {:?} or omit --view",
            selected_view, DEMO_VIEWS
        )
        .into());
    }
    let report = ValidationReport {
        width,
        height,
        realtime_settings: realtime,
        reference_settings,
        views,
    };
    std::fs::create_dir_all(&out)?;
    std::fs::write(
        out.join("validation.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    println!("report: {}", out.join("validation.json").display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_motion_sequence(
    gpu: &mut GpuRenderer,
    scene: &DemoScene,
    settings: &IntegratorSettings,
    name: &str,
    cameras: &[Camera],
    width: u32,
    height: u32,
    out: &std::path::Path,
) -> Result<Vec<MotionFrameReport>, Box<dyn std::error::Error>> {
    let mut rows = Vec::new();
    let mut previous: Option<Vec<Vec3>> = None;
    for (frame, camera) in cameras.iter().enumerate() {
        let image = gpu.render(scene, camera, settings, width, height)?;
        let path = out.join(format!("{name}-{frame:02}.png"));
        write_png(&path, &image.pixels, width, height, settings.exposure)?;
        let mean_luminance = image
            .pixels
            .iter()
            .map(|p| (p.x + p.y + p.z) / 3.0)
            .sum::<f32>()
            / image.pixels.len() as f32;
        let centre = image.pixels[(height / 2 * width + width / 2) as usize];
        let edge_fraction = image.edge_mask.iter().filter(|&&v| v).count() as f32
            / image.edge_mask.len().max(1) as f32;
        let (abs_delta, rel_delta) = if let Some(prev) = previous.as_ref() {
            let mut abs_sum = 0.0f32;
            let mut denom = 0.0f32;
            for (a, b) in image.pixels.iter().zip(prev.iter()) {
                abs_sum += (a.x - b.x).abs() + (a.y - b.y).abs() + (a.z - b.z).abs();
                denom += b.x.abs() + b.y.abs() + b.z.abs() + 1e-3;
            }
            (
                Some(abs_sum / (image.pixels.len() * 3) as f32),
                Some(abs_sum / denom),
            )
        } else {
            (None, None)
        };
        rows.push(MotionFrameReport {
            sequence: name.to_string(),
            frame: frame as u32,
            camera_position: [camera.position.x, camera.position.y, camera.position.z],
            submit_wall_ms: image.submit_wall_ms,
            gpu_ms: image.pass_gpu_ms,
            mean_luminance,
            edge_fraction,
            centre_rgb: [centre.x, centre.y, centre.z],
            previous_mean_absolute_delta: abs_delta,
            previous_mean_relative_delta: rel_delta,
        });
        previous = Some(image.pixels);
    }
    Ok(rows)
}

fn motion(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let width = arg_u32(args, "--width", 320);
    let height = arg_u32(args, "--height", 180);
    let frames = arg_u32(args, "--frames", 17).max(2);
    let out = out_dir(args).join("motion");
    std::fs::create_dir_all(&out)?;
    let scene = DemoScene::new();
    let mut gpu = GpuRenderer::new(&scene)?;
    let settings = IntegratorSettings::realtime();
    let aspect = width as f32 / height as f32;
    let fov = 46.0f32.to_radians();

    // Continuous descent through the noisy inversion surface. The target is fixed so the change
    // is medium traversal/parallax, not a cut or a camera re-aim.
    let x = -7_000.0;
    let z = 4_000.0;
    let ground = scene.heightfield.height(x, z);
    let y0 = 2_650.0;
    let y1 = ground + 38.0;
    let target = Vec3::new(-10_500.0, 1_720.0, -1_000.0);
    let descent: Vec<Camera> = (0..frames)
        .map(|i| {
            let t = i as f32 / (frames - 1) as f32;
            Camera::look_at(Vec3::new(x, y0 + (y1 - y0) * t, z), target, fov, aspect)
        })
        .collect();

    // Lateral ridge crossing/parallax path. Terrain-following height is intentional: it exercises
    // occlusion by the near ridge while the fog bank and far summit move at different rates.
    let ox = -3_500.0;
    let target_out = Vec3::new(-10_500.0, 1_500.0, 1_000.0);
    // Keep the same eye height as the canonical outside view. A short 400 m track is enough to
    // test parallax without dropping the camera into the occluding ridge itself.
    let eye_y = scene.heightfield.height(ox, 500.0) + 280.0;
    let lateral: Vec<Camera> = (0..frames)
        .map(|i| {
            let t = i as f32 / (frames - 1) as f32;
            let z = 300.0 + 400.0 * t;
            Camera::look_at(
                Vec3::new(ox, eye_y, z),
                target_out,
                43.0f32.to_radians(),
                aspect,
            )
        })
        .collect();

    let mut rows = render_motion_sequence(
        &mut gpu, &scene, &settings, "descent", &descent, width, height, &out,
    )?;
    rows.extend(render_motion_sequence(
        &mut gpu, &scene, &settings, "lateral", &lateral, width, height, &out,
    )?);
    std::fs::write(
        out.join("motion.json"),
        serde_json::to_string_pretty(&rows)?,
    )?;
    for sequence in ["descent", "lateral"] {
        let deltas: Vec<f32> = rows
            .iter()
            .filter(|r| r.sequence == sequence)
            .filter_map(|r| r.previous_mean_relative_delta)
            .collect();
        let mean_delta = deltas.iter().copied().sum::<f32>() / deltas.len().max(1) as f32;
        let max_delta = deltas.iter().copied().fold(0.0f32, f32::max);
        let edge_fractions: Vec<f32> = rows
            .iter()
            .filter(|r| r.sequence == sequence)
            .map(|r| r.edge_fraction)
            .collect();
        let edge_min = edge_fractions.iter().copied().fold(f32::INFINITY, f32::min);
        let edge_max = edge_fractions.iter().copied().fold(0.0f32, f32::max);
        let edge_step = edge_fractions
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        println!(
            "{sequence}: {} frames, mean frame-to-frame relative delta {mean_delta:.4}, max {max_delta:.4}, edge fraction {edge_min:.3}..{edge_max:.3} max step {edge_step:.3}, artifacts {}",
            frames,
            out.display()
        );
    }
    println!("motion report: {}", out.join("motion.json").display());
    Ok(())
}

fn memory_breakdown(scene: &DemoScene, width: u32, height: u32, divisor: u32) -> MemoryBreakdown {
    let density = scene.density.data.len() as u64 * 2;
    let lighting = scene.lighting.data.len() as u64 * 2;
    let sun_shadow = scene.sun_shadow.depth.len() as u64 * 4;
    let noise = scene.noise.len() as u64 * 2;
    let heights = scene.heightfield.heights.len() as u64 * 4;
    let terrain_blocks = scene.heightfield.block_minmax.len() as u64 * 8;
    let atmosphere = (256u64 * 64 + 32 * 32) * 8;
    let fog_owned = density + lighting;
    let lab_persistent = fog_owned + sun_shadow;
    let shared_validation = noise + heights + terrain_blocks + atmosphere;
    let low_w = width.div_ceil(divisor).max(1) as u64;
    let low_h = height.div_ceil(divisor).max(1) as u64;
    let low = low_w * low_h * 8 * 2;
    let full_target = width as u64 * height as u64 * 16;
    let harness = full_target * 3; // final output plus validation opaque depth and opaque radiance
    println!(
        "memory breakdown MiB: fog density {:.2}, fog optical-depth {:.2}, sun shadow {:.2}; fog-owned persistent {:.2}; lab persistent incl. shadow {:.2}; shared terrain/noise/atmosphere {:.2}; lowres targets {:.2}; validation output+depth+surface {:.2}",
        density as f64 / 1048576.0,
        lighting as f64 / 1048576.0,
        sun_shadow as f64 / 1048576.0,
        fog_owned as f64 / 1048576.0,
        lab_persistent as f64 / 1048576.0,
        shared_validation as f64 / 1048576.0,
        low as f64 / 1048576.0,
        harness as f64 / 1048576.0,
    );
    MemoryBreakdown {
        density_bytes: density,
        optical_depth_bytes: lighting,
        sun_shadow_bytes: sun_shadow,
        fog_owned_persistent_bytes: fog_owned,
        lab_persistent_including_shadow_bytes: lab_persistent,
        shared_validation_bytes: shared_validation,
        lowres_target_bytes: low,
        validation_target_bytes: harness,
    }
}

fn surfprobe(args: &[String]) {
    let width = arg_u32(args, "--width", 96);
    let height = arg_u32(args, "--height", 54);
    let x = arg_u32(args, "--x", 13);
    let y = arg_u32(args, "--y", 44);
    let view_name = arg_value(args, "--view").unwrap_or_else(|| "descending".to_string());
    let scene = DemoScene::new();
    let gpu = GpuRenderer::new(&scene).expect("gpu");
    let camera = named_camera(&scene, &view_name, width, height).expect("view");
    let dir = camera.ray(x, y, width, height);
    let t = scene
        .heightfield
        .intersect(camera.position, dir, 80_000.0)
        .expect("probe pixel must hit terrain");
    let p = camera.position + dir * t;
    let realtime = IntegratorSettings::realtime();
    let reference = IntegratorSettings::reference();
    println!("surface point {p:?}, distance {t:.2}");
    println!(
        "surface shade realtime {:?} reference {:?}",
        shade_surface(&scene, gpu.cpu_luts(), &realtime, p),
        shade_surface(&scene, gpu.cpu_luts(), &reference, p)
    );
    let lighting_p = p + scene.heightfield.normal(p.x, p.z) * 0.6;
    let baked_light = medium_lighting_at(&scene, &realtime, lighting_p);
    let direct_tau_shadow = medium_shadow_optical_depth(&scene, &reference, lighting_p);
    let direct_tau_up = medium_vertical_optical_depth(&scene, &reference, lighting_p);
    println!(
        "surface lighting tau baked sun/up {:.5}/{:.5}, direct {:.5}/{:.5}",
        baked_light.tau_shadow, baked_light.tau_up, direct_tau_shadow, direct_tau_up
    );
    println!(
        "medium realtime {:?} reference {:?}",
        integrate_medium_ray(&scene, gpu.cpu_luts(), &realtime, camera.position, dir, t),
        integrate_medium_ray(&scene, gpu.cpu_luts(), &reference, camera.position, dir, t)
    );
    let mut exact_vis = realtime;
    exact_vis.exact_volume_terrain_visibility = true;
    println!(
        "medium baked-tau exact-visibility {:?}",
        integrate_medium_ray(&scene, gpu.cpu_luts(), &exact_vis, camera.position, dir, t)
    );
    let mut direct = realtime;
    direct.use_baked_lighting = false;
    direct.shadow_steps = 64;
    direct.ambient_steps = 16;
    println!(
        "medium direct64 {:?}",
        integrate_medium_ray(&scene, gpu.cpu_luts(), &direct, camera.position, dir, t)
    );
    let mut direct_fine = direct;
    direct_fine.shadow_steps = 1024;
    direct_fine.ambient_steps = 256;
    println!(
        "medium direct1024 {:?}",
        integrate_medium_ray(
            &scene,
            gpu.cpu_luts(),
            &direct_fine,
            camera.position,
            dir,
            t
        )
    );
    for step in [16.0f32, 32.0, 64.0, 128.0] {
        let mut rs = realtime;
        rs.fog_step_length = step;
        rs.max_fog_steps = if step < 32.0 { 700 } else { 320 };
        println!(
            "medium baked primary {step}m {:?}",
            integrate_medium_ray(&scene, gpu.cpu_luts(), &rs, camera.position, dir, t)
        );
    }
    for n in [32u32, 64, 128, 256, 512, 1024] {
        let mut s = realtime;
        s.surface_shadow_steps = n;
        s.surface_ambient_steps = (n / 4).max(2);
        println!(
            "surface n {n}: {:?}",
            shade_surface(&scene, gpu.cpu_luts(), &s, p)
        );
    }
}

fn perf(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let width = arg_u32(args, "--width", 1920);
    let height = arg_u32(args, "--height", 1080);
    let frames = arg_u32(args, "--frames", 10).max(1) as usize;
    let out = out_dir(args);
    let scene = DemoScene::new();
    let mut gpu = GpuRenderer::new(&scene)?;
    let mut base = IntegratorSettings::realtime();
    base.volume_resolution_divisor =
        arg_u32(args, "--volume-divisor", base.volume_resolution_divisor).max(1);
    if let Some(raw) = arg_value(args, "--fog-step") {
        base.fog_step_length = raw.parse::<f32>()?.max(1.0);
        base.max_fog_steps = ((40_000.0 / base.fog_step_length).ceil() as u32).max(1);
    }
    if let Some(raw) = arg_value(args, "--air-step") {
        base.air_step_length = raw.parse::<f32>()?.max(1.0);
        base.max_air_steps = ((80_000.0 / base.air_step_length).ceil() as u32).max(1);
    }
    if let Some(raw) = arg_value(args, "--air-max-steps") {
        base.max_air_steps = raw.parse::<u32>()?.max(1);
    }
    if let Some(raw) = arg_value(args, "--surface-shadow-steps") {
        base.surface_shadow_steps = raw.parse::<u32>()?.max(1);
    }
    if let Some(raw) = arg_value(args, "--surface-ambient-steps") {
        base.surface_ambient_steps = raw.parse::<u32>()?.max(1);
    }
    if let Some(raw) = arg_value(args, "--lowres-edge") {
        base.lowres_edge_optical_depth = raw.parse::<f32>()?.max(0.0);
    }
    if let Some(raw) = arg_value(args, "--lowres-luminance") {
        base.lowres_edge_luminance = raw.parse::<f32>()?.max(0.0);
    }
    let memory = memory_breakdown(&scene, width, height, base.volume_resolution_divisor);
    let mut scenarios = Vec::new();
    for (view, strengths) in [
        ("outside", [1.0, 0.0]),
        ("inside", [1.0, 0.0]),
        ("descending", [1.0, 0.0]),
        ("outside", [0.0, 0.0]),
        ("inside", [0.0, 0.0]),
        ("descending", [0.0, 0.0]),
    ] {
        let camera = named_camera(&scene, view, width, height).expect("view");
        let mut settings = base;
        settings.valley_strengths = strengths;
        // Warmup includes one full-resolution dispatch and output allocation for every scenario.
        let _ = gpu.render(&scene, &camera, &settings, width, height)?;
        scenarios.push(PerfScenario {
            view,
            strengths,
            camera,
            settings,
            submit_cpus: Vec::new(),
            walls: Vec::new(),
            readbacks: Vec::new(),
            gpus: Vec::new(),
            depths: Vec::new(),
            volumes: Vec::new(),
            composites: Vec::new(),
            combined_medium: Vec::new(),
            memory_bytes: None,
        });
    }

    // Rotate scenario order frame-by-frame. Fixed repeated order can otherwise confuse thermal or
    // GPU-clock ramping with a particular fog state, especially on integrated GPUs.
    let scenario_count = scenarios.len();
    for frame in 0..frames {
        for order in 0..scenario_count {
            let index = (order + frame) % scenario_count;
            let scenario = &mut scenarios[index];
            let image = gpu.render(&scene, &scenario.camera, &scenario.settings, width, height)?;
            scenario.submit_cpus.push(image.submit_cpu_ms);
            scenario.walls.push(image.submit_wall_ms);
            scenario.readbacks.push(image.readback_wall_ms);
            if let Some(g) = image.pass_gpu_ms {
                scenario.gpus.push(g);
            }
            scenario.memory_bytes = Some(image.memory_bytes);
        }
    }
    let split_frames = (frames / 4).clamp(5, 11);
    for frame in 0..split_frames {
        for order in 0..scenario_count {
            let index = (order + frame) % scenario_count;
            let scenario = &mut scenarios[index];
            let split =
                gpu.split_timing_ms(&scene, &scenario.camera, &scenario.settings, width, height)?;
            if let Some(v) = split.0 {
                scenario.depths.push(v);
            }
            if let Some(v) = split.1 {
                scenario.volumes.push(v);
            }
            if let Some(v) = split.2 {
                scenario.composites.push(v);
            }
            if let Some(v) = gpu.volume_composite_timing_ms(
                &scene,
                &scenario.camera,
                &scenario.settings,
                width,
                height,
            )? {
                scenario.combined_medium.push(v);
            }
        }
    }

    let mut rows = Vec::new();
    for scenario in scenarios {
        let min_gpu_ms = scenario.gpus.iter().copied().reduce(f64::min);
        let max_gpu_ms = scenario.gpus.iter().copied().reduce(f64::max);
        let row = PerfRow {
            view: scenario.view.to_string(),
            fog_strengths: scenario.strengths,
            frames,
            median_submit_cpu_ms: median(scenario.submit_cpus).unwrap_or(0.0),
            median_submit_wall_ms: median(scenario.walls).unwrap_or(0.0),
            median_readback_wall_ms: median(scenario.readbacks).unwrap_or(0.0),
            median_gpu_ms: median(scenario.gpus),
            min_gpu_ms,
            max_gpu_ms,
            split_opaque_depth_ms: median(scenario.depths.clone()),
            split_volume_ms: median(scenario.volumes.clone()),
            split_composite_ms: median(scenario.composites.clone()),
            combined_volume_composite_ms: median(scenario.combined_medium.clone()),
            min_opaque_depth_ms: scenario.depths.iter().copied().reduce(f64::min),
            min_volume_ms: scenario.volumes.iter().copied().reduce(f64::min),
            min_composite_ms: scenario.composites.iter().copied().reduce(f64::min),
            min_combined_volume_composite_ms: scenario
                .combined_medium
                .iter()
                .copied()
                .reduce(f64::min),
            memory_bytes: scenario.memory_bytes.unwrap_or(0),
        };
        println!(
            "{} fog {:?}: submit cpu {:.3} ms, blocking wall {:.3} ms, readback {:.3} ms, gpu median {:?} ms, range {:?}..{:?}, memory {:.2} MiB",
            row.view,
            row.fog_strengths,
            row.median_submit_cpu_ms,
            row.median_submit_wall_ms,
            row.median_readback_wall_ms,
            row.median_gpu_ms,
            row.min_gpu_ms,
            row.max_gpu_ms,
            row.memory_bytes as f64 / 1048576.0
        );
        println!(
            "  split serialized diagnostics: opaque depth {:?} ms, volume {:?} ms, fog composite {:?} ms; combined volume+composite {:?} ms; minima depth/volume/composite/combined {:?}/{:?}/{:?}/{:?} ms",
            row.split_opaque_depth_ms,
            row.split_volume_ms,
            row.split_composite_ms,
            row.combined_volume_composite_ms,
            row.min_opaque_depth_ms,
            row.min_volume_ms,
            row.min_composite_ms,
            row.min_combined_volume_composite_ms
        );
        rows.push(row);
    }
    std::fs::create_dir_all(&out)?;
    let report = PerfReport {
        width,
        height,
        realtime_settings: base,
        memory,
        scenarios: rows,
    };
    std::fs::write(
        out.join("performance.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    println!("report: {}", out.join("performance.json").display());
    Ok(())
}

fn quality_scan(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let width = arg_u32(args, "--width", 192);
    let height = arg_u32(args, "--height", 108);
    let view_name = arg_value(args, "--view").unwrap_or_else(|| "outside".to_string());
    let scene = DemoScene::new();
    let mut gpu = GpuRenderer::new(&scene)?;
    let camera = named_camera(&scene, &view_name, width, height)
        .ok_or_else(|| format!("unknown view {view_name}"))?;
    let reference_settings = IntegratorSettings::reference();
    let started = Instant::now();
    let reference = render_reference(
        &scene,
        gpu.cpu_luts(),
        &reference_settings,
        &camera,
        width,
        height,
    );
    println!("reference: {:.2} s", started.elapsed().as_secs_f64());

    let base = IntegratorSettings::realtime();
    let mut cases: Vec<(&str, IntegratorSettings)> = vec![("baked canonical", base)];
    let mut baked_exact_vis = base;
    baked_exact_vis.exact_volume_terrain_visibility = true;
    cases.push(("baked tau exact visibility", baked_exact_vis));
    let mut direct_accurate = base;
    direct_accurate.use_baked_lighting = false;
    direct_accurate.shadow_steps = 64;
    direct_accurate.ambient_steps = 16;
    cases.push(("direct volume lighting 64/16", direct_accurate));
    let mut direct_coarse = base;
    direct_coarse.use_baked_lighting = false;
    cases.push(("direct volume lighting coarse 4/2", direct_coarse));
    let mut baked32 = base;
    baked32.fog_step_length = 32.0;
    baked32.max_fog_steps = 1250;
    cases.push(("baked primary 32m", baked32));
    let mut baked128 = base;
    baked128.fog_step_length = 128.0;
    baked128.max_fog_steps = 320;
    cases.push(("baked primary 128m", baked128));
    let mut direct32 = direct_accurate;
    direct32.fog_step_length = 32.0;
    direct32.max_fog_steps = 1250;
    cases.push(("direct volume light + primary 32m", direct32));
    let mut fullres128 = base;
    fullres128.volume_resolution_divisor = 1;
    cases.push(("baked fullres primary 128m", fullres128));
    let mut fullres32 = fullres128;
    fullres32.fog_step_length = 32.0;
    fullres32.max_fog_steps = 1250;
    cases.push(("baked fullres primary 32m", fullres32));
    let mut surface96 = base;
    surface96.surface_shadow_steps = 96;
    surface96.surface_ambient_steps = 24;
    cases.push(("baked surface 96/24", surface96));
    let mut surface128 = base;
    surface128.surface_shadow_steps = 128;
    surface128.surface_ambient_steps = 32;
    cases.push(("baked surface 128/32", surface128));
    let mut air350_tightcap = base;
    air350_tightcap.air_step_length = 350.0;
    cases.push(("baked air 350m tight cap", air350_tightcap));
    let mut air1000_widecap = base;
    air1000_widecap.max_air_steps = 150;
    cases.push(("baked air 1000m wide cap", air1000_widecap));
    let mut air350 = base;
    air350.air_step_length = 350.0;
    air350.max_air_steps = 450;
    cases.push(("baked air 350m wide cap", air350));
    let mut fullres32_air350 = fullres32;
    fullres32_air350.air_step_length = 350.0;
    fullres32_air350.max_air_steps = 450;
    cases.push(("baked fullres primary32 air350", fullres32_air350));
    let mut direct_reference_lighting = base;
    direct_reference_lighting.use_baked_lighting = false;
    direct_reference_lighting.shadow_steps = reference_settings.shadow_steps;
    direct_reference_lighting.ambient_steps = reference_settings.ambient_steps;
    direct_reference_lighting.terrain_shadow_distance = reference_settings.terrain_shadow_distance;
    cases.push((
        "direct volume reference lighting",
        direct_reference_lighting,
    ));
    for n in [16u32, 32, 96, 128, 192] {
        let mut d = direct_reference_lighting;
        d.shadow_steps = n;
        d.ambient_steps = (n / 4).max(2);
        cases.push((
            match n {
                16 => "direct volume shadow 16",
                32 => "direct volume shadow 32",
                96 => "direct volume shadow 96",
                128 => "direct volume shadow 128",
                _ => "direct volume shadow 192",
            },
            d,
        ));
    }
    let mut direct_ref_all = reference_settings;
    direct_ref_all.use_baked_lighting = false;
    cases.push(("reference quadrature on GPU", direct_ref_all));

    for (name, settings) in cases {
        let image = gpu.render(&scene, &camera, &settings, width, height)?;
        let errors = image_errors(&reference, &image.pixels, settings.exposure);
        let stats = error_stats(errors, &reference, &image.pixels, settings.exposure);
        println!(
            "{name}: mean {:.4e}, p95 {:.4e}, max {:.4e}, mean abs {:.4e}",
            stats.mean, stats.p95, stats.max, stats.mean_absolute
        );
    }
    Ok(())
}

fn density_scan(args: &[String]) {
    use rayon::prelude::*;
    let nx = arg_u32(args, "--nx", 40) as usize;
    let ny = arg_u32(args, "--ny", 24) as usize;
    let nz = arg_u32(args, "--nz", 40) as usize;
    let scene = DemoScene::new();
    let total = nx * ny * nz;
    let rows: Vec<_> = (0..total)
        .into_par_iter()
        .map(|index| {
            let ix = index % nx;
            let iy = (index / nx) % ny;
            let iz = index / (nx * ny);
            // deterministic jitter avoids sampling exactly on bake texel centres
            let h1 = ((index as u32).wrapping_mul(747796405) % 1024) as f32 / 1024.0;
            let h2 = ((index as u32).wrapping_mul(2891336453) % 1024) as f32 / 1024.0;
            let h3 = ((index as u32).wrapping_mul(1103515245) % 1024) as f32 / 1024.0;
            let p = Vec3::new(
                FOG_MIN.x + (ix as f32 + h1) / nx as f32 * (FOG_MAX.x - FOG_MIN.x),
                FOG_MIN.y + (iy as f32 + h2) / ny as f32 * (FOG_MAX.y - FOG_MIN.y),
                FOG_MIN.z + (iz as f32 + h3) / nz as f32 * (FOG_MAX.z - FOG_MIN.z),
            );
            let continuous = procedural_unit_density_at(&scene.heightfield, &scene.noise, p);
            let baked = scene.density.sample(p);
            (p, continuous, baked)
        })
        .collect();
    println!(
        "density bake resolution audit: {} jittered samples, cell {:.1}x{:.1}x{:.1} m",
        total,
        (FOG_MAX.x - FOG_MIN.x) / valley_fog::medium::DENSITY_X as f32,
        (FOG_MAX.y - FOG_MIN.y) / valley_fog::medium::DENSITY_Y as f32,
        (FOG_MAX.z - FOG_MIN.z) / valley_fog::medium::DENSITY_Z as f32,
    );
    for channel in 0..2 {
        let active: Vec<_> = rows
            .iter()
            .filter(|(_, continuous, baked)| continuous[channel] > 0.005 || baked[channel] > 0.005)
            .collect();
        if active.is_empty() {
            println!("channel {channel}: no active samples");
            continue;
        }
        let mut absolute: Vec<f64> = active
            .iter()
            .map(|(_, continuous, baked)| (continuous[channel] - baked[channel]).abs() as f64)
            .collect();
        absolute.sort_by(f64::total_cmp);
        let worst = active
            .iter()
            .max_by(|a, b| {
                (a.1[channel] - a.2[channel])
                    .abs()
                    .total_cmp(&(b.1[channel] - b.2[channel]).abs())
            })
            .expect("active nonempty");
        let continuous_mean = active
            .iter()
            .map(|(_, continuous, _)| continuous[channel] as f64)
            .sum::<f64>()
            / active.len() as f64;
        let baked_mean = active
            .iter()
            .map(|(_, _, baked)| baked[channel] as f64)
            .sum::<f64>()
            / active.len() as f64;
        println!(
            "channel {channel}: active {} samples, continuous mean {:.4}, baked mean {:.4}, abs error mean {:.4}, p95 {:.4}, worst {:.4}",
            active.len(),
            continuous_mean,
            baked_mean,
            absolute.iter().sum::<f64>() / absolute.len() as f64,
            absolute[absolute.len() * 95 / 100],
            absolute[absolute.len() - 1]
        );
        println!(
            "  worst at {:?}: continuous {:.4}, baked {:.4}",
            worst.0, worst.1[channel], worst.2[channel]
        );
    }
}

fn light_scan(args: &[String]) {
    let scene = DemoScene::new();
    let mut settings = IntegratorSettings::reference();
    settings.use_baked_lighting = false;
    // Default region surrounds the foggy main basin seen by the inside camera rather than the
    // whole acceleration box, much of which is empty or irrelevant to the worst visual error.
    let xmin = arg_value(args, "--xmin")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(-12_500.0);
    let xmax = arg_value(args, "--xmax")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(-8_500.0);
    let zmin = arg_value(args, "--zmin")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(-1_500.0);
    let zmax = arg_value(args, "--zmax")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(2_500.0);
    let ymin = arg_value(args, "--ymin")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(1_350.0);
    let ymax = arg_value(args, "--ymax")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(2_150.0);
    let nx = arg_u32(args, "--nx", 10);
    let ny = arg_u32(args, "--ny", 7);
    let nz = arg_u32(args, "--nz", 10);
    let mut rows = Vec::new();
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let p = glam::Vec3::new(
                    xmin + (ix as f32 + 0.5) / nx as f32 * (xmax - xmin),
                    ymin + (iy as f32 + 0.5) / ny as f32 * (ymax - ymin),
                    zmin + (iz as f32 + 0.5) / nz as f32 * (zmax - zmin),
                );
                let unit = scene.density.sample(p);
                if unit[0] < 0.01 {
                    continue;
                }
                let direct_sun = medium_shadow_optical_depth(&scene, &settings, p)
                    - valley_fog::medium::aerosol_optical_depth(
                        p.y,
                        scene.sun_direction.y,
                        24_000.0,
                    );
                let direct_up = medium_vertical_optical_depth(&scene, &settings, p)
                    - valley_fog::medium::aerosol_optical_depth(p.y, 1.0, 2_500.0);
                let l = scene.lighting.sample(p);
                let exact_vis = if scene.heightfield.occluded_exact(
                    p + glam::Vec3::Y * 0.35,
                    scene.sun_direction,
                    0.0,
                    settings.terrain_shadow_distance,
                ) {
                    0.0
                } else {
                    1.0
                };
                let shadow_vis = scene.sun_shadow.visibility_at(p + glam::Vec3::Y * 0.35);
                rows.push((
                    p, unit[0], direct_sun, l[0], direct_up, l[2], exact_vis, shadow_vis,
                ));
            }
        }
    }
    println!(
        "lightscan region x[{xmin},{xmax}] y[{ymin},{ymax}] z[{zmin},{zmax}], dense samples {}",
        rows.len()
    );
    let report = |name: &str, values: Vec<f64>| {
        if values.is_empty() {
            println!("{name}: no samples");
            return;
        }
        let mut v = values;
        v.sort_by(f64::total_cmp);
        println!(
            "{name}: mean {:.4}, p50 {:.4}, p95 {:.4}, max {:.4}",
            v.iter().sum::<f64>() / v.len() as f64,
            v[v.len() / 2],
            v[v.len() * 95 / 100],
            v[v.len() - 1]
        );
    };
    report(
        "sun tau absolute error",
        rows.iter().map(|r| (r.3 - r.2).abs() as f64).collect(),
    );
    report(
        "sun tau relative error",
        rows.iter()
            .map(|r| ((r.3 - r.2).abs() / r.2.max(0.02)) as f64)
            .collect(),
    );
    report(
        "sun transmittance absolute error",
        rows.iter()
            .map(|r| ((-r.3).exp() - (-r.2).exp()).abs() as f64)
            .collect(),
    );
    report(
        "up tau absolute error",
        rows.iter().map(|r| (r.5 - r.4).abs() as f64).collect(),
    );
    report(
        "up transmittance absolute error",
        rows.iter()
            .map(|r| ((-r.5).exp() - (-r.4).exp()).abs() as f64)
            .collect(),
    );
    report(
        "sun shadow-map visibility absolute error",
        rows.iter().map(|r| (r.7 - r.6).abs() as f64).collect(),
    );
    let shadow_false_dark = rows.iter().filter(|r| r.6 > 0.5 && r.7 < 0.5).count();
    let shadow_false_light = rows.iter().filter(|r| r.6 < 0.5 && r.7 > 0.5).count();
    println!(
        "sun shadow-map exact-lit false-dark {shadow_false_dark}/{}; exact-shadow false-light {shadow_false_light}/{}",
        rows.len(),
        rows.len()
    );
    let mut worst = rows.clone();
    worst.sort_by(|a, b| {
        let ea = (a.3 - a.2).abs() + 4.0 * (a.7 - a.6).abs();
        let eb = (b.3 - b.2).abs() + 4.0 * (b.7 - b.6).abs();
        eb.total_cmp(&ea)
    });
    println!(
        "worst tau/visibility rows: pos, fog unit, sun direct/baked, up direct/baked, vis exact/baked"
    );
    for r in worst.iter().take(8) {
        println!(
            "  {:?}: fog {:.3}, sun {:.4}/{:.4}, up {:.4}/{:.4}, vis exact/shadow {:.2}/{:.2}",
            r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7
        );
    }
}

fn reference_convergence(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let width = arg_u32(args, "--width", 128);
    let height = arg_u32(args, "--height", 72);
    let view_name = arg_value(args, "--view").unwrap_or_else(|| "outside".to_string());
    let scene = DemoScene::new();
    let gpu = GpuRenderer::new(&scene)?;
    let camera = named_camera(&scene, &view_name, width, height)
        .ok_or_else(|| format!("unknown view {view_name}"))?;
    let base = IntegratorSettings::reference();

    // Establish a primary-quadrature convergence ladder. Shadow/ambient counts are held at the
    // reference values, so the remaining differences isolate the primary ray quadrature that
    // realtime quality is judged against.
    let air_mode = args.iter().any(|a| a == "--air");
    let mut rows: Vec<(String, IntegratorSettings, Vec<Vec3>, f64)> = Vec::new();
    let ladder: Vec<(&str, f32)> = if air_mode {
        vec![
            ("air", 1400.0),
            ("air", 700.0),
            ("air", 350.0),
            ("air", 175.0),
        ]
    } else {
        vec![
            ("primary", 72.0),
            ("primary", 36.0),
            ("primary", 18.0),
            ("primary", 9.0),
            ("primary", 4.5),
        ]
    };
    for (kind, step) in ladder {
        let mut settings = base;
        if air_mode {
            settings.air_step_length = step;
            // Keep the diagnostic non-truncating even for long horizontal atmosphere rays.
            settings.max_air_steps = 2_000;
        } else {
            settings.fog_step_length = step;
            settings.max_fog_steps = 10_000;
            // Hold atmosphere quadrature at the reference setting; otherwise the ladder measures a
            // mixture of primary-medium and smooth-air quadrature rather than isolating the former.
            settings.air_step_length = base.air_step_length;
            settings.max_air_steps = base.max_air_steps;
        }
        let started = Instant::now();
        let image = render_reference(&scene, gpu.cpu_luts(), &settings, &camera, width, height);
        rows.push((
            format!("{kind} {:.1}m", step),
            settings,
            image,
            started.elapsed().as_secs_f64(),
        ));
    }
    for pair in rows.windows(2) {
        let (coarse_name, coarse_settings, coarse, _) = &pair[0];
        let (fine_name, fine_settings, fine, fine_seconds) = &pair[1];
        let errors = image_errors(fine, coarse, fine_settings.exposure);
        let stats = error_stats(errors, fine, coarse, fine_settings.exposure);
        println!(
            "{coarse_name} vs {fine_name}: difference mean {:.4e}, p95 {:.4e}, max {:.4e}; fine render {:.2} s",
            stats.mean, stats.p95, stats.max, fine_seconds
        );
        let _ = coarse_settings;
    }
    if let Some((name, settings, image, seconds)) = rows.last() {
        write_png(
            std::path::Path::new("target/valley-fog/refconv-finest.png"),
            image,
            width,
            height,
            settings.exposure,
        )?;
        println!("finest {name}: {:.2} s", seconds);
    }
    Ok(())
}

fn refine_scan(args: &[String]) {
    let width = arg_u32(args, "--width", 192);
    let height = arg_u32(args, "--height", 108);
    let scene = DemoScene::new();
    let gpu = GpuRenderer::new(&scene).expect("gpu");
    let settings = IntegratorSettings::realtime();
    for view in DEMO_VIEWS {
        let camera = named_camera(&scene, view, width, height).expect("view");
        for luminance_threshold in [0.025, 0.0175, 0.0125, 0.0075] {
            let mut scan = settings;
            scan.lowres_edge_luminance = luminance_threshold;
            let (tau, luminance, depth, either, total) =
                lowres_refinement_counts(&scene, gpu.cpu_luts(), &scan, &camera, width, height);
            println!(
                "{view} lum-threshold {luminance_threshold:.4}: refine either {either}/{total} ({:.1}%), tau {tau} ({:.1}%), luminance {luminance} ({:.1}%), depth {depth} ({:.1}%)",
                either as f64 * 100.0 / total as f64,
                tau as f64 * 100.0 / total as f64,
                luminance as f64 * 100.0 / total as f64,
                depth as f64 * 100.0 / total as f64
            );
        }
        let (c50, c95, cmax, frac) =
            lowres_tau_curvature_stats(&scene, gpu.cpu_luts(), &settings, &camera, width, height);
        println!(
            "  tau curvature p50 {c50:.4} p95 {c95:.4} max {cmax:.4}; fractions >.02/.05/.1/.2: {:.2}/{:.2}/{:.2}/{:.2}",
            frac[0], frac[1], frac[2], frac[3]
        );
        let (l50, l95, lmax, lfrac) = lowres_luminance_curvature_stats(
            &scene,
            gpu.cpu_luts(),
            &settings,
            &camera,
            width,
            height,
        );
        println!(
            "  luminance curvature p50 {l50:.4} p95 {l95:.4} max {lmax:.4}; fractions >.01/.02/.05/.1: {:.2}/{:.2}/{:.2}/{:.2}",
            lfrac[0], lfrac[1], lfrac[2], lfrac[3]
        );
    }
}

fn edgeprobe(args: &[String]) {
    let width = arg_u32(args, "--width", 384);
    let height = arg_u32(args, "--height", 216);
    let x = arg_u32(args, "--x", 226);
    let y = arg_u32(args, "--y", 115);
    let view_name = arg_value(args, "--view").unwrap_or_else(|| "above".to_string());
    let scene = DemoScene::new();
    let gpu = GpuRenderer::new(&scene).expect("gpu");
    let camera = named_camera(&scene, &view_name, width, height).expect("view");
    let settings = IntegratorSettings::realtime();
    let report = lowres_edge_report(
        &scene,
        gpu.cpu_luts(),
        &settings,
        &camera,
        width,
        height,
        x,
        y,
        None,
    );
    println!(
        "edge probe {view_name} ({x},{y}): tau curvature {:.5} triggered {}, luminance curvature {:.5} triggered {}, depth risk {:.5} triggered {}",
        report.optical_depth_curvature,
        report.optical_depth_triggered,
        report.luminance_curvature,
        report.luminance_triggered,
        report.depth_risk,
        report.depth_triggered,
    );
}

fn bakecost() {
    let _scene = DemoScene::new_with_timing(true);
}

fn shadowprobe() {
    let scene = DemoScene::new();
    let shadow = &scene.sun_shadow;
    println!(
        "sun shadow resolution {} size_u {:.1} size_v {:.1}, nominal texel {:.2}x{:.2} m",
        shadow.resolution,
        shadow.size_u,
        shadow.size_v,
        shadow.size_u / shadow.resolution as f32,
        shadow.size_v / shadow.resolution as f32
    );
    let settings = IntegratorSettings::realtime();
    println!("shadow probe: x z ground exact shadow u v rd td");
    for (x, z) in [
        (-10_000.0, 0.0),
        (-10_000.0, 4_000.0),
        (-8_000.0, 3_500.0),
        (-7_000.0, 2_000.0),
        (-5_000.0, 2_500.0),
        (-3_500.0, 500.0),
    ] {
        let ground = scene.heightfield.height(x, z);
        let n = scene.heightfield.normal(x, z);
        let surface_p = glam::Vec3::new(x, ground, z);
        let exact = if scene.heightfield.occluded_exact(
            surface_p + n * 0.6 + glam::Vec3::Y * 0.35,
            scene.sun_direction,
            0.0,
            settings.terrain_shadow_distance,
        ) {
            0.0
        } else {
            1.0
        };
        let shadow = scene
            .sun_shadow
            .visibility_at(surface_p + n * 0.6 + glam::Vec3::Y * 0.35);
        let (u, v, rd) = scene
            .sun_shadow
            .project(surface_p + n * 0.6 + glam::Vec3::Y * 0.35);
        let res = scene.sun_shadow.resolution;
        let ix = (u * res as f32).floor().clamp(0.0, res as f32 - 1.0) as usize;
        let iy = (v * res as f32).floor().clamp(0.0, res as f32 - 1.0) as usize;
        let td = scene.sun_shadow.depth[iy * res + ix];
        println!(
            "{x:.0} {z:.0} {ground:.1} exact {exact} shadow {shadow} uv {u:.3},{v:.3} rd {rd:.1} td {td:.1} diff {:.1}",
            rd - td
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("demo") => demo(&args),
        Some("validate") => validate(&args),
        Some("surfprobe") => {
            surfprobe(&args);
            Ok(())
        }
        Some("perf") => perf(&args),
        Some("motion") => motion(&args),
        Some("edgeprobe") => {
            edgeprobe(&args);
            Ok(())
        }
        Some("bakecost") => {
            bakecost();
            Ok(())
        }
        Some("shadowprobe") => {
            shadowprobe();
            Ok(())
        }
        Some("qscan") => quality_scan(&args),
        Some("densityscan") => {
            density_scan(&args);
            Ok(())
        }
        Some("lightscan") => {
            light_scan(&args);
            Ok(())
        }
        Some("refconv") => reference_convergence(&args),
        Some("refinescan") => {
            refine_scan(&args);
            Ok(())
        }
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
