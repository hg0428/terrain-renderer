//! first-light: window app, offscreen shots and a capability report.
//!
//! Usage:
//!   first-light [--heightmap PATH] [--radius-km R] [--no-vsync] [--exit-after N [--resize-test]]   open a window
//!   first-light shot --out PATH [--lat D --lon D --alt-km A --heading D --tilt D
//!                    --width W --height H --exag X --time-h T]          render one image
//!   first-light caps                                                     print what the GPU supports
//!   first-light bench [--width W --height H --views N]                  GPU time along a fixed camera path
//!   first-light stats [--heightmap PATH] [--out PREVIEW.png]             elevation statistics
//!   first-light cracks [--width W --height H --out DIR]                 count background pixels
//!                    showing through the terrain, with and without skirts, exact vs legacy
//!
//! Any command: --no-skirts drops chunk-edge skirts; --legacy-positions uses the pre-F2 f32
//! chunk offsets (comparison only).
//!
//! Window controls: left-drag moves over the ground, right-drag turns and tilts, scroll or
//! Q/E change altitude, W/A/S/D travel, arrows turn/tilt, 1-4 set vertical exaggeration
//! (1x, 5x, 20x, 50x), T cycles time speed, P saves a screenshot, Esc quits.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use first_light::camera::GlobeCamera;
use first_light::heightmap::Heightmap;
use first_light::renderer::{create_device, FrameDesc, PositionMode, Renderer, ViewDesc};
use render_core::Target;
use first_light::{mesh, CHUNKS_PER_FACE_EDGE, QUADS_PER_CHUNK_EDGE};
use glam::DVec3;
use gpu::{Format, MemoryPool, PresentMode, SurfaceOptions, TextureDesc, TextureUsage};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

struct Args {
    command: String,
    heightmap: Option<PathBuf>,
    radius_km: f64,
    vsync: bool,
    out: Option<PathBuf>,
    globe: GlobeCamera,
    width: u32,
    height: u32,
    exag: f32,
    time_h: f64,
    /// Window mode: quit after this many frames and print timing (smoke tests).
    exit_after: Option<u32>,
    /// Bench: views rendered per frame (CPU cost per view).
    views: usize,
    skirts: bool,
    legacy_positions: bool,
    /// Window smoke test: resize the window twice during the run and check every frame.
    resize_test: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        command: "window".into(),
        heightmap: None,
        radius_km: 6371.0,
        vsync: true,
        out: None,
        globe: GlobeCamera { lat: 20f64.to_radians(), lon: 0.0, altitude: 12_000e3, heading: 0.0, tilt: 0.0, fov_y: 45f32.to_radians() },
        width: 1280,
        height: 720,
        exag: 1.0,
        time_h: 12.0,
        exit_after: None,
        views: 1,
        skirts: true,
        legacy_positions: false,
        resize_test: false,
    };
    let mut it = std::env::args().skip(1).peekable();
    if let Some(first) = it.next_if(|a| !a.starts_with("--")) {
        args.command = first;
    }
    let num = |v: Option<String>, name: &str| -> Result<f64, String> {
        v.ok_or(format!("{name} needs a value"))?.parse::<f64>().map_err(|e| format!("{name}: {e}"))
    };
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--heightmap" => args.heightmap = Some(it.next().ok_or("--heightmap needs a path")?.into()),
            "--radius-km" => args.radius_km = num(it.next(), &flag)?,
            "--no-vsync" => args.vsync = false,
            "--out" => args.out = Some(it.next().ok_or("--out needs a path")?.into()),
            "--lat" => args.globe.lat = num(it.next(), &flag)?.to_radians(),
            "--lon" => args.globe.lon = num(it.next(), &flag)?.to_radians(),
            "--alt-km" => args.globe.altitude = num(it.next(), &flag)? * 1e3,
            "--heading" => args.globe.heading = num(it.next(), &flag)?.to_radians(),
            "--tilt" => args.globe.tilt = num(it.next(), &flag)?.to_radians(),
            "--fov" => args.globe.fov_y = (num(it.next(), &flag)? as f32).to_radians(),
            "--width" => args.width = num(it.next(), &flag)? as u32,
            "--height" => args.height = num(it.next(), &flag)? as u32,
            "--exag" => args.exag = num(it.next(), &flag)? as f32,
            "--time-h" => args.time_h = num(it.next(), &flag)?,
            "--exit-after" => args.exit_after = Some(num(it.next(), &flag)? as u32),
            "--views" => args.views = num(it.next(), &flag)? as usize,
            "--no-skirts" => args.skirts = false,
            "--legacy-positions" => args.legacy_positions = true,
            "--resize-test" => args.resize_test = true,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(args)
}

fn default_heightmap() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../data/earth_elevation.png")
}

fn load_heightmap(args: &Args) -> Result<Heightmap, String> {
    let path = args.heightmap.clone().unwrap_or_else(default_heightmap);
    if path.exists() {
        Heightmap::load(&path)
    } else if args.heightmap.is_some() {
        Err(format!("{} not found", path.display()))
    } else {
        eprintln!(
            "note: {} not found; using a synthetic planet. Export one with:\n  planet export WORLD --field elevation --gray16 --width 4096 --out {}",
            path.display(),
            path.display()
        );
        Ok(Heightmap::synthetic(2048))
    }
}

fn main() {
    env_logger::init();
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    let result = match args.command.as_str() {
        "caps" => caps(),
        "shot" => shot(&args),
        "stats" => stats(&args),
        "bench" => bench(&args),
        "cracks" => cracks(&args),
        "window" => window(args),
        other => Err(format!("unknown command {other} (expected caps, shot, or nothing)")),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// Prints the adapter and what `gpu` reports about it: the features later foundations depend
/// on, the limits, and whether GPU timing is trusted. (Before F1 this listed raw wgpu features;
/// the ones `gpu` doesn't model are recorded in the README.)
fn caps() -> Result<(), String> {
    let device = gpu::Device::new(&gpu::DeviceDesc { label: "caps".into(), ..Default::default() }).map_err(|e| e.to_string())?;
    let c = device.caps();
    println!("adapter: {} ({:?}, {:?})", c.adapter.name, c.adapter.backend, c.adapter.device_type);
    println!("driver:  {}", c.adapter.driver);
    println!("bindless tables: required and present (decision 0003); capacity {} textures, {} samplers", c.tables.textures_2d, c.tables.samplers);
    let checks: &[(&str, gpu::Features, &str)] = &[
        ("TIMESTAMPS", gpu::Features::TIMESTAMPS, "per-pass GPU timing (trusted on this backend)"),
        ("TEXTURE_INT64_ATOMIC", gpu::Features::TEXTURE_INT64_ATOMIC, "virtual-geometry software raster (F9)"),
        ("SHADER_INT64", gpu::Features::SHADER_INT64, "64-bit integers in shaders"),
        ("SHADER_INT64_ATOMIC_MIN_MAX", gpu::Features::SHADER_INT64_ATOMIC_MIN_MAX, "64-bit buffer atomics (raster fallback)"),
        ("TEXTURE_ATOMIC", gpu::Features::TEXTURE_ATOMIC, "32-bit texture atomics"),
        ("MULTI_DRAW_INDIRECT_COUNT", gpu::Features::MULTI_DRAW_INDIRECT_COUNT, "GPU-driven draw counts (F6)"),
        ("INDIRECT_FIRST_INSTANCE", gpu::Features::INDIRECT_FIRST_INSTANCE, "GPU-driven instancing (F6)"),
        ("SHADER_F16", gpu::Features::SHADER_F16, "f16 in shaders"),
        ("FLOAT32_FILTERABLE", gpu::Features::FLOAT32_FILTERABLE, "filtering f32 textures"),
        ("TEXTURE_COMPRESSION_BC", gpu::Features::TEXTURE_COMPRESSION_BC, "BC textures"),
        ("TEXTURE_COMPRESSION_ASTC", gpu::Features::TEXTURE_COMPRESSION_ASTC, "ASTC textures"),
        ("SUBGROUP", gpu::Features::SUBGROUP, "subgroup operations"),
        ("IMMEDIATES", gpu::Features::IMMEDIATES, "immediate (push) constants"),
    ];
    for (name, flag, why) in checks {
        println!("  {:<28} {:<4} {}", name, if c.features.contains(*flag) { "yes" } else { "no" }, why);
    }
    println!("timers: {}", device.timer_status().note);
    let l = &c.limits;
    println!("limits: max_buffer_size {} MiB, max_storage_binding_size {} MiB, max_texture_dimension_2d {}, max_immediate_size {}",
        l.max_buffer_size >> 20, l.max_storage_binding_size >> 20, l.max_texture_dimension_2d, l.max_immediate_size);
    Ok(())
}

/// Renders a fixed camera path offscreen (orbit → regional → low) and reports GPU time per
/// frame. Same path every run, so numbers are comparable across commits.
fn bench(args: &Args) -> Result<(), String> {
    let device = create_device()?;
    let info = device.caps().adapter.clone();
    let format = Format::Rgba8UnormSrgb;
    let (mut renderer, _) = build_renderer(args, device, &[format])?;
    let (w, h) = (args.width, args.height);
    let texture = renderer
        .device
        .create_texture(&TextureDesc::d2("bench target", w, h, format, TextureUsage::RENDER_TARGET, MemoryPool::TARGETS))
        .map_err(|e| e.to_string())?;
    let frames = 240;
    let mut gpu_ms = Vec::with_capacity(frames);
    let mut cpu_ms = Vec::with_capacity(frames);
    let mut wall_ms = Vec::with_capacity(frames);
    for i in 0..frames {
        let t = i as f64 / (frames - 1) as f64;
        // Altitude falls geometrically from 20,000 km to 5 km while the view tilts to the horizon.
        let globe = GlobeCamera {
            lat: (10.0 + 20.0 * t).to_radians(),
            lon: (-40.0 + 60.0 * t).to_radians(),
            altitude: 20_000e3 * (5e3f64 / 20_000e3).powf(t),
            heading: 0.6 * t,
            tilt: 1.3 * t,
            fov_y: 50f32.to_radians(),
        };
        // Extra views look from nearby headings into the same target: CPU cost per view.
        let views: Vec<ViewDesc> = (0..args.views)
            .map(|v| {
                let mut g = globe;
                g.heading += v as f64 * 0.1;
                ViewDesc { camera: g.camera(renderer.radius()), target: Target::Texture(&texture) }
            })
            .collect();
        let start = Instant::now();
        let stats = renderer.render(&FrameDesc { time: 10.0 * 3600.0, views: &views })?;
        cpu_ms.push(stats.cpu_ms);
        let fresh = renderer.finish()?; // None on Metal: see gpu's timer notes
        wall_ms.push(start.elapsed().as_secs_f64() * 1e3);
        if let Some(g) = fresh {
            gpu_ms.push(g);
        }
    }
    let summary = |v: &mut Vec<f64>| -> String {
        if v.is_empty() {
            return "n/a".into();
        }
        v.sort_by(f64::total_cmp);
        let p = |q: f64| v[((v.len() - 1) as f64 * q) as usize];
        format!("median {:.3} ms, p95 {:.3} ms, max {:.3} ms", p(0.5), p(0.95), p(1.0))
    };
    println!("{} ({:?}), {w}x{h}, {frames} frames, {} view(s) per frame", info.name, info.backend, args.views);
    println!("  GPU (per submission, {} samples): {}", gpu_ms.len(), summary(&mut gpu_ms.clone()));
    for (k, chunk) in gpu_ms.chunks(gpu_ms.len().div_ceil(4).max(1)).enumerate() {
        println!("    path quarter {}: mean {:.3} ms", k + 1, chunk.iter().sum::<f64>() / chunk.len() as f64);
    }
    println!("  CPU (render call, excludes the wait): {}", summary(&mut cpu_ms));
    println!("  wall (render + submit + wait for idle, upper bound on GPU time): {}", summary(&mut wall_ms));
    if gpu_ms.is_empty() {
        println!("  no GPU timestamps on this backend; use the wall time (or an Xcode Metal capture)");
    }
    Ok(())
}

/// Counts "crack" pixels: background showing through the terrain, with terrain within 2 px on
/// both sides (horizontally or vertically). Renders the same views four ways (exact or legacy
/// positions, skirts on or off) against a magenta background. Thin gaps between real
/// silhouettes count too, but equally in every mode, so the comparison is what matters.
fn cracks(args: &Args) -> Result<(), String> {
    let format = Format::Rgba8UnormSrgb;
    let (mut renderer, hm) = build_renderer(args, create_device()?, &[format])?;
    renderer.clear = [1.0, 0.0, 1.0, 1.0];
    let (w, h) = (args.width, args.height);
    // Cameras a few metres above chunk corners in open ocean (flat, at sea level), looking
    // along the chunk edges at grazing angles: where a sub-millimetre gap is closest.
    let (chunks, quads) = (CHUNKS_PER_FACE_EDGE, QUADS_PER_CHUNK_EDGE);
    let res = chunks * quads;
    let mut cameras = Vec::new();
    'search: for k in 0..6 * chunks * chunks {
        let face = (k * 7 % 6) as usize;
        let (ci, cj) = (1 + (k * 13) % (chunks - 1), 1 + (k * 29) % (chunks - 1));
        let (i, j) = (ci * quads, cj * quads);
        let corner = mesh::face_dir(face, i, j, res);
        let ocean = [(0, 0), (1, 0), (0, 1)].iter().all(|&(a, b)| hm.sample(mesh::face_dir(face, i + a, j + b, res)) < -50.0)
            && hm.sample(mesh::face_dir(face, i - 1, j - 1, res)) < -50.0;
        if !ocean {
            continue;
        }
        let (lat, lon) = (corner.z.asin(), corner.y.atan2(corner.x));
        let east = DVec3::new(-lon.sin(), lon.cos(), 0.0);
        let north = corner.cross(east);
        let along_i = mesh::face_dir(face, i + 1, j, res) - corner;
        let along_j = mesh::face_dir(face, i, j + 1, res) - corner;
        for (n, edge) in [along_i, along_j, -along_i, -along_j].into_iter().enumerate() {
            cameras.push(GlobeCamera {
                lat,
                lon,
                altitude: [2.0, 6.0, 20.0, 60.0][(cameras.len() / 4) % 4],
                heading: edge.dot(east).atan2(edge.dot(north)) + [0.0, 0.05, -0.05, 0.02][n],
                tilt: [1.50, 1.45, 1.53, 1.40][n],
                fov_y: 60f32.to_radians(),
            });
            if cameras.len() == 64 {
                break 'search;
            }
        }
    }
    let is_bg = |img: &image::RgbaImage, x: i64, y: i64| -> Option<bool> {
        (x >= 0 && y >= 0 && x < w as i64 && y < h as i64).then(|| img.get_pixel(x as u32, y as u32).0 == [255, 0, 255, 255])
    };
    let count = |img: &image::RgbaImage| -> usize {
        let mut n = 0;
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                if is_bg(img, x, y) != Some(true) {
                    continue;
                }
                let solid = |dx: i64, dy: i64| (1..=2).any(|d| is_bg(img, x + dx * d, y + dy * d) == Some(false));
                if (solid(-1, 0) && solid(1, 0)) || (solid(0, -1) && solid(0, 1)) {
                    n += 1;
                }
            }
        }
        n
    };
    println!("{} views at {w}x{h}, exaggeration {}:", cameras.len(), args.exag);
    println!("{:<22} {:>8} {:>10} {:>14}", "mode", "skirts", "crack px", "views with any");
    for (mode, name) in [(PositionMode::Exact, "exact (F2)"), (PositionMode::LegacyF32, "legacy f32 offsets")] {
        for skirts in [false, true] {
            renderer.positions = mode;
            renderer.skirts = skirts;
            let (mut total, mut views) = (0, 0);
            for (k, g) in cameras.iter().enumerate() {
                let img = renderer.render_to_image(g.camera(renderer.radius()), args.time_h * 3600.0, w, h)?;
                let c = count(&img);
                total += c;
                views += (c > 0) as usize;
                if let (Some(dir), true) = (&args.out, c > 0) {
                    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
                    let tag = if mode == PositionMode::Exact { "exact" } else { "legacy" };
                    img.save(dir.join(format!("{tag}-skirts{}-{k:02}.png", skirts as u8))).map_err(|e| e.to_string())?;
                }
            }
            println!("{name:<22} {:>8} {total:>10} {views:>14}", if skirts { "on" } else { "off" });
        }
    }
    Ok(())
}

/// Area-weighted elevation statistics, and an optional 8-bit preview of the map.
fn stats(args: &Args) -> Result<(), String> {
    let hm = load_heightmap(args)?;
    let (w, h) = (hm.width, hm.height);
    let mut land = Vec::new();
    let mut ocean = Vec::new();
    let (mut land_area, mut total_area) = (0.0f64, 0.0f64);
    for y in 0..h {
        let weight = first_light::heightmap::pixel_direction(0, y, w, h).z.acos().sin();
        for x in 0..w {
            let e = hm.sample(first_light::heightmap::pixel_direction(x, y, w, h));
            total_area += weight;
            if e > 0.0 {
                land_area += weight;
                land.push(e);
            } else {
                ocean.push(e);
            }
        }
    }
    land.sort_by(f64::total_cmp);
    ocean.sort_by(f64::total_cmp);
    let pct = |v: &[f64], p: f64| v.get(((v.len() as f64 * p) as usize).min(v.len().saturating_sub(1))).copied().unwrap_or(f64::NAN);
    println!("{}: {w}x{h}, {:.0}..{:.0} m", hm.source, hm.min, hm.max);
    println!("land area fraction {:.3} (pixel counts are not area-weighted below)", land_area / total_area);
    for p in [0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99] {
        println!("  land  p{:<2} {:>7.0} m    ocean p{:<2} {:>7.0} m", (p * 100.0) as u32, pct(&land, p), (p * 100.0) as u32, pct(&ocean, p));
    }
    if let Some(out) = &args.out {
        let (pw, ph) = (1024u32, 512u32);
        let img = image::GrayImage::from_fn(pw, ph, |x, y| {
            let e = hm.sample(first_light::heightmap::pixel_direction(x, y, pw, ph));
            image::Luma([(((e - hm.min as f64) / (hm.max - hm.min) as f64) * 255.0) as u8])
        });
        img.save(out).map_err(|e| e.to_string())?;
        println!("wrote {}", out.display());
    }
    Ok(())
}

fn build_renderer(args: &Args, device: gpu::Device, formats: &[Format]) -> Result<(Renderer, Arc<Heightmap>), String> {
    let hm = load_heightmap(args)?;
    let t = Instant::now();
    let mesh = mesh::build(&hm, args.radius_km * 1e3, CHUNKS_PER_FACE_EDGE, QUADS_PER_CHUNK_EDGE);
    eprintln!(
        "heightmap {} ({}x{}, {:.0}..{:.0} m); mesh {} vertices, {} triangles, {} chunks in {:.2} s",
        hm.source, hm.width, hm.height, hm.min, hm.max,
        mesh.vertices.len(), mesh.indices.len() / 3, mesh.chunks.len(), t.elapsed().as_secs_f64()
    );
    let mut renderer = Renderer::new(device, Arc::new(mesh), formats)?;
    renderer.look.exaggeration = args.exag;
    renderer.skirts = args.skirts;
    if args.legacy_positions {
        renderer.positions = PositionMode::LegacyF32;
    }
    Ok((renderer, Arc::new(hm)))
}

fn shot(args: &Args) -> Result<(), String> {
    let out = args.out.clone().ok_or("shot needs --out PATH")?;
    let (mut renderer, _) = build_renderer(args, create_device()?, &[Format::Rgba8UnormSrgb])?;
    let camera = args.globe.camera(renderer.radius());
    let img = renderer.render_to_image(camera, args.time_h * 3600.0, args.width, args.height)?;
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    img.save(&out).map_err(|e| format!("writing {}: {e}", out.display()))?;
    println!("wrote {}", out.display());
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Window app

struct Live {
    window: Arc<Window>,
    surface: gpu::Surface,
    renderer: Renderer,
    heightmap: Arc<Heightmap>,
}

struct App {
    args: Args,
    live: Option<Live>,
    globe: GlobeCamera,
    time: f64,
    time_speed_index: usize,
    keys: HashSet<KeyCode>,
    buttons: HashSet<MouseButton>,
    cursor: Option<(f64, f64)>,
    last_frame: Instant,
    title_timer: Instant,
    frame_count: u32,
    cpu_ms: f64,
    gpu_ms: Option<f64>,
    shots: u32,
    error: Option<String>,
    total_frames: u32,
    started: Instant,
    resize: ResizeCheck,
}

/// Render-target memory: host targets plus the graph's transients (the depth buffer).
fn targets_bytes(device: &gpu::Device) -> u64 {
    device.memory_report().pools.iter().filter(|(p, _)| *p == "targets" || *p == "transient").map(|(_, u)| u.bytes).sum()
}

/// What `--resize-test` observed.
#[derive(Default)]
struct ResizeCheck {
    /// `Resized` events that changed the size.
    resizes: u32,
    /// Distinct sizes frames were rendered at, in order.
    sizes: Vec<(u32, u32)>,
    /// Frames whose texture didn't match the surface size.
    mismatched: u32,
    /// Render-target memory (host targets and graph transients) after the first frame.
    targets_bytes_first: Option<u64>,
}

const TIME_SPEEDS: [f64; 4] = [0.0, 600.0, 3600.0, 86_400.0];

impl App {
    fn ground(&self, live: &Live) -> f64 {
        let dir = first_light::heightmap::lat_lon_to_dir(self.globe.lat, self.globe.lon);
        live.heightmap.sample(dir).max(0.0) * live.renderer.look.exaggeration as f64
    }

    fn update(&mut self, dt: f64) {
        let Some(live) = &self.live else { return };
        let ground = self.ground(live);
        let radius = live.renderer.radius();
        let height_above = (self.globe.altitude - ground).max(1.0);
        let speed = height_above * 0.8;
        let k = |c: KeyCode| self.keys.contains(&c);
        let ahead = (k(KeyCode::KeyW) as i32 - k(KeyCode::KeyS) as i32) as f64;
        let right = (k(KeyCode::KeyD) as i32 - k(KeyCode::KeyA) as i32) as f64;
        self.globe.travel(ahead * speed * dt, right * speed * dt, radius);
        if k(KeyCode::KeyQ) {
            self.globe.altitude = ground + height_above * (-1.5 * dt).exp();
        }
        if k(KeyCode::KeyE) {
            self.globe.altitude = ground + height_above * (1.5 * dt).exp();
        }
        let turn = (k(KeyCode::ArrowRight) as i32 - k(KeyCode::ArrowLeft) as i32) as f64;
        let tilt = (k(KeyCode::ArrowUp) as i32 - k(KeyCode::ArrowDown) as i32) as f64;
        self.globe.heading += turn * dt;
        self.globe.tilt = (self.globe.tilt + tilt * dt * 0.7).clamp(0.0, 1.55);
        let live = self.live.as_ref().unwrap();
        let ground = self.ground(live);
        self.globe.altitude = self.globe.altitude.clamp(ground + 2.0, 1.0e8);
        self.time += dt * TIME_SPEEDS[self.time_speed_index];
    }

    fn redraw(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f64().min(0.1);
        self.last_frame = now;
        self.update(dt);
        let Some(live) = &mut self.live else { return };
        let frame = match live.surface.acquire() {
            Ok(Some(frame)) => frame,
            Ok(None) => return, // occluded, timed out, or reconfigured after a resize
            Err(e) => {
                self.error = Some(e.to_string());
                return;
            }
        };
        let capture_this_frame = self.args.exit_after == Some(self.total_frames + 1);
        if frame.texture().size() != live.surface.size() {
            self.resize.mismatched += 1;
        }
        if self.resize.sizes.last() != Some(&frame.texture().size()) {
            self.resize.sizes.push(frame.texture().size());
        }
        let camera = self.globe.camera(live.renderer.radius());
        let views = [ViewDesc { camera, target: Target::Surface(&frame) }];
        match live.renderer.render(&FrameDesc { time: self.time, views: &views }) {
            Ok(stats) => {
                self.cpu_ms += stats.cpu_ms;
                self.gpu_ms = stats.gpu_ms.or(self.gpu_ms);
            }
            Err(e) => self.error = Some(e),
        }
        if capture_this_frame {
            // Smoke test: read back exactly what the window is about to present.
            let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../out/window-last.png");
            if !live.surface.readable() {
                eprintln!("window capture skipped: the surface does not offer COPY_SRC");
            } else {
                match live.renderer.read_rgba8(frame.texture()).and_then(|img| img.save(&out).map_err(|e| e.to_string())) {
                    Ok(()) => eprintln!("captured the presented frame to {}", out.display()),
                    Err(e) => eprintln!("window capture failed: {e}"),
                }
            }
        }
        live.window.pre_present_notify();
        live.renderer.device.present(frame);
        self.frame_count += 1;
        if self.resize.targets_bytes_first.is_none() {
            self.resize.targets_bytes_first = Some(targets_bytes(&live.renderer.device));
        }
        // Resize test: shrink and widen at a third of the run, restore at two thirds.
        if let (true, Some(n)) = (self.args.resize_test, self.args.exit_after) {
            let f = self.total_frames + 1;
            let target = if f == n / 3 {
                Some(winit::dpi::LogicalSize::new(self.args.width * 3 / 4 + 37, self.args.height / 2 + 11))
            } else if f == 2 * n / 3 {
                Some(winit::dpi::LogicalSize::new(self.args.width, self.args.height))
            } else {
                None
            };
            if let Some(size) = target {
                let _ = live.window.request_inner_size(size);
            }
        }

        let since = self.title_timer.elapsed().as_secs_f64();
        if since > 0.5 {
            let fps = self.frame_count as f64 / since;
            let gpu = self.gpu_ms.map(|g| format!("{g:.2} ms")).unwrap_or_else(|| "n/a (no trusted timestamps)".into());
            live.window.set_title(&format!(
                "first light | GPU {gpu} | CPU {:.2} ms | {fps:.0} fps | alt {:.1} km | exag {}x | t {:.1} h",
                self.cpu_ms / self.frame_count as f64,
                self.globe.altitude / 1e3,
                live.renderer.look.exaggeration,
                self.time / 3600.0
            ));
            self.title_timer = Instant::now();
            self.frame_count = 0;
            self.cpu_ms = 0.0;
        }
    }

    fn screenshot(&mut self) {
        let Some(live) = &mut self.live else { return };
        let camera = self.globe.camera(live.renderer.radius());
        let (w, h) = live.surface.size();
        let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("../out/shot-{:03}.png", self.shots));
        self.shots += 1;
        let result = live
            .renderer
            .render_to_image(camera, self.time, w, h)
            .and_then(|img| {
                std::fs::create_dir_all(out.parent().unwrap()).map_err(|e| e.to_string())?;
                img.save(&out).map_err(|e| e.to_string())
            });
        match result {
            Ok(()) => eprintln!("saved {}", out.display()),
            Err(e) => eprintln!("screenshot failed: {e}"),
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.live.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("first light")
            .with_inner_size(winit::dpi::LogicalSize::new(self.args.width, self.args.height));
        let setup = (|| -> Result<Live, String> {
            let window = Arc::new(event_loop.create_window(attrs).map_err(|e| e.to_string())?);
            let device = create_device()?;
            let size = window.inner_size();
            let options = SurfaceOptions {
                present_mode: if self.args.vsync { PresentMode::Vsync } else { PresentMode::NoVsync },
                readable: self.args.exit_after.is_some(), // for the smoke-test capture
            };
            let surface = device.create_surface(window.clone(), size.width, size.height, options).map_err(|e| e.to_string())?;
            let (renderer, heightmap) = build_renderer(&self.args, device, &[surface.format(), Format::Rgba8UnormSrgb])?;
            Ok(Live { window, surface, renderer, heightmap })
        })();
        match setup {
            Ok(live) => {
                let info = &live.renderer.device.caps().adapter;
                eprintln!("adapter: {} ({:?}); surface {:?}", info.name, info.backend, live.surface.format());
                live.window.request_redraw();
                self.live = Some(live);
                self.last_frame = Instant::now();
            }
            Err(e) => {
                self.error = Some(e);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(live) = &mut self.live {
                    let old = live.surface.size();
                    live.surface.resize(size.width, size.height);
                    if live.surface.size() != old {
                        // The depth buffer is a pooled graph transient: the old size is
                        // released after a few frames unused, with nothing to call here.
                        self.resize.resizes += 1;
                    }
                    live.window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                self.redraw();
                self.total_frames += 1;
                if self.args.exit_after == Some(self.total_frames) {
                    let secs = self.started.elapsed().as_secs_f64();
                    if let Some(live) = &self.live {
                        let s = live.window.inner_size();
                        let vsync = if self.args.vsync { "vsync" } else { "no vsync" };
                        eprintln!("window smoke test: {} frames presented at {}x{} ({vsync}) in {secs:.2} s", self.total_frames, s.width, s.height);
                        if self.args.resize_test {
                            let r = &self.resize;
                            let now = targets_bytes(&live.renderer.device);
                            let first = r.targets_bytes_first.unwrap_or(0);
                            eprintln!(
                                "resize test: {} resizes, frame sizes {:?}, {} frames mismatched the surface, render-target memory {:.1} MB after the first frame and {:.1} MB now",
                                r.resizes,
                                r.sizes,
                                r.mismatched,
                                first as f64 / 1e6,
                                now as f64 / 1e6
                            );
                            if r.resizes < 2 || r.sizes.len() < 3 || r.mismatched > 0 || now > first {
                                self.error = Some("resize test failed (see the line above)".into());
                            }
                        }
                    }
                    event_loop.exit();
                }
                if let Some(e) = &self.error {
                    eprintln!("render error: {e}");
                    event_loop.exit();
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else { return };
                if event.state == ElementState::Pressed {
                    if !event.repeat {
                        match code {
                            KeyCode::Escape => event_loop.exit(),
                            KeyCode::KeyT => self.time_speed_index = (self.time_speed_index + 1) % TIME_SPEEDS.len(),
                            KeyCode::KeyP => self.screenshot(),
                            KeyCode::Digit1 | KeyCode::Digit2 | KeyCode::Digit3 | KeyCode::Digit4 => {
                                if let Some(live) = &mut self.live {
                                    live.renderer.look.exaggeration = match code {
                                        KeyCode::Digit1 => 1.0,
                                        KeyCode::Digit2 => 5.0,
                                        KeyCode::Digit3 => 20.0,
                                        _ => 50.0,
                                    };
                                }
                            }
                            _ => {}
                        }
                    }
                    self.keys.insert(code);
                } else {
                    self.keys.remove(&code);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if state == ElementState::Pressed {
                    self.buttons.insert(button);
                } else {
                    self.buttons.remove(&button);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let (Some((x0, y0)), Some(live)) = (self.cursor, &self.live) {
                    let (dx, dy) = (position.x - x0, position.y - y0);
                    let h = live.surface.size().1 as f64;
                    if self.buttons.contains(&MouseButton::Left) {
                        let ground = self.ground(live);
                        let span = (self.globe.altitude - ground).max(1.0) * (self.globe.fov_y as f64 * 0.5).tan() * 2.0;
                        let radius = live.renderer.radius();
                        self.globe.travel(dy / h * span, -dx / h * span, radius);
                    }
                    if self.buttons.contains(&MouseButton::Right) {
                        self.globe.heading += dx / h * 2.0;
                        self.globe.tilt = (self.globe.tilt - dy / h * 2.0).clamp(0.0, 1.55);
                    }
                }
                self.cursor = Some((position.x, position.y));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64,
                    MouseScrollDelta::PixelDelta(p) => p.y / 40.0,
                };
                if let Some(live) = &self.live {
                    let ground = self.ground(live);
                    let above = (self.globe.altitude - ground).max(2.0);
                    self.globe.altitude = ground + above * 0.85f64.powf(lines);
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(live) = &self.live {
            live.window.request_redraw();
        }
    }
}

fn window(args: Args) -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| e.to_string())?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        globe: args.globe,
        time: args.time_h * 3600.0,
        args,
        live: None,
        time_speed_index: 0,
        keys: HashSet::new(),
        buttons: HashSet::new(),
        cursor: None,
        last_frame: Instant::now(),
        title_timer: Instant::now(),
        frame_count: 0,
        cpu_ms: 0.0,
        gpu_ms: None,
        shots: 0,
        error: None,
        total_frames: 0,
        started: Instant::now(),
        resize: ResizeCheck::default(),
    };
    event_loop.run_app(&mut app).map_err(|e| e.to_string())?;
    match app.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}
