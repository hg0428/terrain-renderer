mod alloc;
mod camera;
mod capture;
mod planet;
mod preview;
mod scene;

use std::collections::HashSet;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use capture::{CaptureContext, CaptureMode, capture_frame, terrain_capture};
use glam::Vec3;
use gpu::{Device, DeviceDesc, Surface, SurfaceOptions};
use planet::{PlanetScene, TerrainView};
use preview::{CAPTURE_FORMAT, Frame, PreviewRenderer, capture_formats};
use render_core::{Target, determinism::SimTime};
use scene::Scene;
use winit::application::ApplicationHandler;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

/// Counts allocations so captures can report what a quiet frame costs (see `alloc`).
#[global_allocator]
static ALLOCATOR: alloc::Counting = alloc::Counting;

const CONTROLS: &str = concat!(
    "W/A/S/D move, Space/Ctrl fly vertically, Shift moves faster.\n",
    "Hold right mouse to look. R resets camera, light angle, and exposure.\n",
    "Tab toggles material fixtures. F2 toggles terrain LOD colors. L toggles shadows. Left/Right rotates the light.\n",
    "Brackets adjust exposure. F5 reloads a scene file. P saves a PNG. Esc closes the window.",
);

const USAGE: &str = concat!(
    "explorer [--scene FILE] [--width PIXELS] [--height PIXELS] [--empty] [--no-shadows]\n",
    "Use --shot FILE for a fixed camera or --frames N for a window smoke test.\n",
    "Every saved PNG also writes FILE with its image extension replaced by .capture.json.\n",
    "Terrain: --terrain DIR [--mesh-mib N] [--terrain-view FILE] [--rock PRESET] [--matte-rock] [--wetness 0..1] [--moss 0..1] [--no-snow] [--lod-colors].\n",
    "Or use --latitude DEG --longitude DEG --altitude-m METRES --pitch DEG for a quick view.\n",
    "Use --terrain-flight N for a headless orbit-to-region replay; add --shot FILE to save its last frame.\n",
    "Use --terrain-replay --shot FILE for a return turn and slow pan. --pass-times extends the diagnostic sample.\n",
    "Add --replay-every N to also save every Nth frame of the turn and pan as FILE.replay-STEP.png, for reviewing\n",
    "motion (each save waits for the GPU, so its timings are not budget evidence).\n",
    "Use --max-drawn-error-pixels PIXELS to fail a terrain capture above a screen-error budget.\n",
    "Add --path-trace SAMPLES to a terrain --shot for the reference path tracer: the settled cut is frozen,\n",
    "traced to SAMPLES paths per pixel, and saved with FILE.pathtrace.f32 (linear radiance and error).\n",
    "Add --linear to a --shot to also save the raster's linear radiance (nits, before bloom and tonemap) as FILE.radiance.f32.\n",
    "Use --hide-light-terms LIST (direct-diffuse, direct-specular, sky-diffuse, sky-specular, terrain-fill) to leave surface lighting terms out of a terrain capture;\n",
    "the timing diagnostics shadow-lookup, shadow-filter, shadow-blend and shadow-coarse leave out the sun shadow lookup or parts of it. --vsm-uncached redraws every requested shadow page every frame (a measurement switch).\n",
    "--vsm-pool TEXELS and --vsm-table ENTRIES set the virtual shadow page pool's side and page-table budget (pool pressure tests).\n",
    "Diagnostic modes for a terrain --shot (README, Frame diagnostics): --vsm-stats reads the shadow and light-cluster counters after every frame, --frame-passes times every pass of every frame, --terrain-cut VIEW (with --terrain-replay) cuts the camera to that view's pose and back.\n",
    "Use --sun-azimuth DEG and --sun-elevation DEG to override a terrain view's sun direction.\n",
    "Use --snow-form KEY=VALUE,... to give snow surface forms where the terrain carries none: azimuth (degrees from north of the long axis; omit for isotropic), elongation, rms_mm, wavelength_m, hurst, crest (-1..1), presence (0..1], regularity (0..1).\n",
    "Path options: --path-bounces N (default 32), --path-seed N (default 0; vary for independent trials), --path-direct (sun only, no sky and no bounces), --path-no-sky, --path-no-sun.\n",
    "--path-trace uses world geometry (the cut, a resident skirt, and coarser resident tiles). --path-match traces only the camera cut.\n",
    "If world tiles are still loading after the wait, the capture fails instead of saving a partial reference. --path-partial traces the resident tiles and records geometry_status partial.",
);

struct Options {
    scene: Option<PathBuf>,
    terrain: Option<PathBuf>,
    terrain_flight: Option<u32>,
    terrain_replay: bool,
    /// `--replay-every N`: save every Nth frame of the replay's motion.
    replay_every: Option<u32>,
    mesh_mib: Option<u32>,
    terrain_view: TerrainView,
    terrain_view_path: Option<PathBuf>,
    lod_colors: bool,
    shot: Option<PathBuf>,
    frames: Option<u32>,
    size: (u32, u32),
    empty: bool,
    shadows: bool,
    max_drawn_error_pixels: Option<f64>,
    pass_times: bool,
    /// `--vsm-stats`: read the virtual shadow and light-cluster counters after every frame of a
    /// terrain replay or flight (each read waits for the GPU).
    vsm_stats: bool,
    /// `--frame-passes`: one submission per pass for every frame of a terrain replay or flight,
    /// so each frame has per-pass GPU times (the frame times are then not the shipped ones).
    frame_passes: bool,
    /// `--terrain-cut VIEW`: a terrain replay that cuts the camera to that view's pose, then back.
    terrain_cut: Option<PathBuf>,
    path_trace: Option<trace::PathSettings>,
    /// `--path-match`: trace the camera cut. Without it, `--path-trace` traces world geometry.
    path_match: bool,
    /// `--path-partial`: trace world geometry that still has tiles missing, and record it as partial.
    path_partial: bool,
    /// `--linear`: also save the raster's linear radiance as `FILE.radiance.f32`.
    linear: bool,
    arguments: Vec<String>,
}

impl Options {
    fn parse() -> Result<Option<Self>, String> {
        let arguments = std::env::args().skip(1).collect::<Vec<_>>();
        Self::parse_args(&arguments)
    }

    fn parse_args(arguments: &[String]) -> Result<Option<Self>, String> {
        let mut options = Self {
            scene: None,
            terrain: None,
            terrain_flight: None,
            terrain_replay: false,
            replay_every: None,
            mesh_mib: None,
            terrain_view: TerrainView::default(),
            terrain_view_path: None,
            lod_colors: false,
            shot: None,
            frames: None,
            size: (1280, 720),
            empty: false,
            shadows: true,
            max_drawn_error_pixels: None,
            pass_times: false,
            vsm_stats: false,
            frame_passes: false,
            terrain_cut: None,
            path_trace: None,
            path_match: false,
            path_partial: false,
            linear: false,
            arguments: arguments.to_vec(),
        };
        let mut path = trace::PathSettings::default();
        let mut path_requested = false;
        let mut path_modifiers = false;
        let mut terrain_view_path = None::<PathBuf>;
        let mut rock_override = None::<String>;
        let mut matte_rock = false;
        let mut wetness_override = None::<f32>;
        let mut moss_override = None::<f32>;
        let mut no_snow = false;
        let mut hidden_light_terms = 0u32;
        let mut vsm_uncached = false;
        let mut vsm_pool = None::<u32>;
        let mut vsm_table = None::<u32>;
        let mut snow_form = None::<material::snow::SnowFormGpu>;
        let mut sun_azimuth = None::<f64>;
        let mut sun_elevation = None::<f64>;
        let mut has_pose_flags = false;
        let mut args = arguments.iter();
        while let Some(arg) = args.next() {
            let value = || format!("{arg} needs a value");
            match arg.as_str() {
                "-h" | "--help" => {
                    println!("{USAGE}\n\n{CONTROLS}");
                    return Ok(None);
                }
                "--scene" => options.scene = Some(args.next().ok_or_else(value)?.into()),
                "--terrain" => options.terrain = Some(args.next().ok_or_else(value)?.into()),
                "--terrain-view" => terrain_view_path = Some(args.next().ok_or_else(value)?.into()),
                "--rock" => rock_override = Some(args.next().ok_or_else(value)?.clone()),
                "--matte-rock" => matte_rock = true,
                "--no-snow" => no_snow = true,
                "--vsm-uncached" => vsm_uncached = true,
                "--vsm-pool" | "--vsm-table" => {
                    let raw = args.next().ok_or_else(value)?;
                    let number: u32 = raw.parse().map_err(|_| format!("{arg}: {raw:?} is not a whole number"))?;
                    if arg == "--vsm-pool" { vsm_pool = Some(number) } else { vsm_table = Some(number) }
                }
                "--vsm-stats" => options.vsm_stats = true,
                "--frame-passes" => options.frame_passes = true,
                "--terrain-cut" => options.terrain_cut = Some(args.next().ok_or_else(value)?.into()),
                "--hide-light-terms" => {
                    for name in args.next().ok_or_else(value)?.split(',') {
                        hidden_light_terms |= lighting::light_terms::parse(name.trim()).ok_or_else(|| {
                            format!("--hide-light-terms: unknown term {name:?}; use direct-diffuse, direct-specular, sky-diffuse, sky-specular, terrain-fill, shadow-lookup, shadow-filter, shadow-blend or shadow-coarse")
                        })?;
                    }
                }
                "--sun-azimuth" | "--sun-elevation" => {
                    let raw = args.next().ok_or_else(value)?;
                    let degrees: f64 = raw.parse().map_err(|_| format!("{arg}: {raw:?} is not a number of degrees"))?;
                    if arg == "--sun-azimuth" { sun_azimuth = Some(degrees) } else { sun_elevation = Some(degrees) }
                }
                "--snow-form" => {
                    snow_form = Some(parse_snow_form(args.next().ok_or_else(value)?)?);
                }
                "--wetness" => {
                    let number = args
                        .next()
                        .ok_or_else(value)?
                        .parse::<f32>()
                        .map_err(|_| format!("{arg} needs a number in 0..=1"))?;
                    if !(0.0..=1.0).contains(&number) {
                        return Err(format!("{arg} must be in 0..=1, got {number}"));
                    }
                    wetness_override = Some(number);
                }
                "--moss" => {
                    let number = args
                        .next()
                        .ok_or_else(value)?
                        .parse::<f32>()
                        .map_err(|_| format!("{arg} needs a number in 0..=1"))?;
                    if !(0.0..=1.0).contains(&number) {
                        return Err(format!("{arg} must be in 0..=1, got {number}"));
                    }
                    moss_override = Some(number);
                }
                "--lod-colors" => options.lod_colors = true,
                "--terrain-replay" => options.terrain_replay = true,
                "--pass-times" => options.pass_times = true,
                "--latitude" | "--longitude" | "--altitude-m" | "--pitch" => {
                    has_pose_flags = true;
                    let number = args
                        .next()
                        .ok_or_else(value)?
                        .parse::<f64>()
                        .map_err(|_| format!("{arg} needs a finite number"))?;
                    match arg.as_str() {
                        "--latitude" if (-90.0..=90.0).contains(&number) => {
                            options.terrain_view.latitude = number
                        }
                        "--longitude" if (-180.0..=180.0).contains(&number) => {
                            options.terrain_view.longitude = number
                        }
                        "--altitude-m" if number.is_finite() && number > 0.0 => {
                            options.terrain_view.altitude_m = number
                        }
                        "--pitch" if (-90.0..=90.0).contains(&number) => {
                            options.terrain_view.pitch_degrees = number as f32
                        }
                        _ => return Err(format!("Invalid value for {arg}: {number}")),
                    }
                }
                "--shot" => options.shot = Some(args.next().ok_or_else(value)?.into()),
                "--max-drawn-error-pixels" => {
                    let number = args
                        .next()
                        .ok_or_else(value)?
                        .parse::<f64>()
                        .map_err(|_| format!("{arg} needs a finite number"))?;
                    if !number.is_finite() || number < 0.0 {
                        return Err(format!("{arg} needs a nonnegative finite number"));
                    }
                    options.max_drawn_error_pixels = Some(number);
                }
                "--mesh-mib" | "--frames" | "--terrain-flight" | "--width" | "--height" | "--replay-every" => {
                    let number = args
                        .next()
                        .ok_or_else(value)?
                        .parse::<u32>()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or_else(|| format!("{arg} needs a positive integer"))?;
                    match arg.as_str() {
                        "--mesh-mib" => options.mesh_mib = Some(number),
                        "--frames" => options.frames = Some(number),
                        "--terrain-flight" => options.terrain_flight = Some(number),
                        "--replay-every" => options.replay_every = Some(number),
                        "--width" => options.size.0 = number,
                        _ => options.size.1 = number,
                    }
                }
                "--path-trace" | "--path-bounces" | "--path-seed" => {
                    let number = args
                        .next()
                        .ok_or_else(value)?
                        .parse::<u32>()
                        .map_err(|_| format!("{arg} needs an integer"))?;
                    if arg == "--path-trace" {
                        if !(1..=1 << 24).contains(&number) {
                            return Err("--path-trace needs between 1 and 16777216 samples".into());
                        }
                        path.target_samples = number;
                        path_requested = true;
                    } else {
                        if arg == "--path-seed" {
                            path.seed = number;
                        } else {
                            path.max_bounces = number;
                        }
                        path_modifiers = true;
                    }
                }
                "--path-direct" => {
                    // Sun only. Bounce 0 still samples the sky at the first hit and on misses
                    // unless the sky is left out.
                    path.max_bounces = 0;
                    path.no_sky = true;
                    path_modifiers = true;
                }
                "--path-no-sky" => {
                    path.no_sky = true;
                    path_modifiers = true;
                }
                "--path-no-sun" => {
                    path.no_sun = true;
                    path_modifiers = true;
                }
                "--path-match" => {
                    options.path_match = true;
                    path_modifiers = true;
                }
                "--path-partial" => {
                    options.path_partial = true;
                    path_modifiers = true;
                }
                "--linear" => options.linear = true,
                "--empty" => options.empty = true,
                "--no-shadows" => options.shadows = false,
                _ => return Err(format!("Unknown option {arg}. Run explorer --help.")),
            }
        }
        if options.linear && (options.shot.is_none() || path_requested) {
            return Err("--linear needs --shot and is the raster capture; --path-trace writes its own radiance.".into());
        }
        if path_modifiers && !path_requested {
            return Err("Path options need --path-trace SAMPLES.".into());
        }
        if path_requested {
            if options.terrain.is_none() || options.shot.is_none() {
                return Err("--path-trace needs --terrain and --shot.".into());
            }
            if options.terrain_replay || options.terrain_flight.is_some() {
                return Err("--path-trace traces one fixed view; drop --terrain-replay and --terrain-flight.".into());
            }
            if options.path_match && options.path_partial {
                return Err("--path-partial is for world geometry. --path-match traces the camera cut.".into());
            }
            options.path_trace = Some(path);
        }
        if options.shot.is_some() && options.frames.is_some() {
            return Err(
                "Use --shot for a fixed-camera capture or --frames for a window smoke test.".into(),
            );
        }
        if options.terrain.is_some() && options.scene.is_some() {
            return Err("Choose --terrain or --scene for this Explorer session.".into());
        }
        if options.terrain.is_none()
            && (options.terrain_flight.is_some()
                || options.lod_colors
                || terrain_view_path.is_some()
                || rock_override.is_some()
                || matte_rock
                || wetness_override.is_some()
                || moss_override.is_some()
                || no_snow
                || hidden_light_terms != 0
                || vsm_uncached
                || vsm_pool.is_some()
                || vsm_table.is_some()
                || options.vsm_stats
                || options.frame_passes
                || options.terrain_cut.is_some()
                || snow_form.is_some()
                || sun_azimuth.is_some()
                || sun_elevation.is_some()
                || has_pose_flags
                || options.max_drawn_error_pixels.is_some()
                || options.mesh_mib.is_some()
                || options.terrain_replay
                || options.pass_times)
        {
            return Err(
                "Terrain view, flight, LOD and drawn-error options require --terrain DIR.".into(),
            );
        }
        if options.terrain_replay && (options.shot.is_none() || options.terrain_flight.is_some()) {
            return Err("--terrain-replay requires --shot and cannot run with --terrain-flight".into());
        }
        if options.terrain_cut.is_some() && (!options.terrain_replay || options.path_trace.is_some() || options.replay_every.is_some()) {
            return Err("--terrain-cut is a --terrain-replay motion: no --path-trace or --replay-every.".into());
        }
        if (options.vsm_stats || options.frame_passes) && options.shot.is_none() {
            return Err("--vsm-stats and --frame-passes record into a --shot capture's JSON.".into());
        }
        if options.replay_every.is_some() && !options.terrain_replay {
            return Err("--replay-every needs --terrain-replay".into());
        }
        if options.terrain_flight.is_some() && options.frames.is_some() {
            return Err(
                "Choose --terrain-flight for a headless replay or --frames for a window run."
                    .into(),
            );
        }
        if let Some(path) = &terrain_view_path {
            if has_pose_flags {
                return Err("Choose --terrain-view or individual terrain position flags.".into());
            }
            options.terrain_view = TerrainView::load(path)?;
            options
                .terrain_view
                .validate()
                .map_err(|err| format!("{}: {err}", path.display()))?;
        }
        if let Some(rock) = rock_override {
            options.terrain_view.rock = Some(rock);
            options.terrain_view.validate()?;
        }
        if matte_rock {
            options.terrain_view.matte_rock = true;
        }
        if no_snow {
            options.terrain_view.no_snow = true;
        }
        options.terrain_view.hidden_light_terms = hidden_light_terms;
        options.terrain_view.vsm_uncached = vsm_uncached;
        options.terrain_view.vsm_pool_size = vsm_pool;
        options.terrain_view.vsm_page_table_entries = vsm_table;
        options.terrain_view.snow_form = snow_form;
        if sun_azimuth.is_some() || sun_elevation.is_some() {
            if let Some(azimuth) = sun_azimuth {
                options.terrain_view.sun_azimuth_degrees = azimuth.rem_euclid(360.0);
            }
            if let Some(elevation) = sun_elevation {
                options.terrain_view.sun_elevation_degrees = elevation;
            }
            options.terrain_view.validate()?;
        }
        if let Some(wetness) = wetness_override {
            options.terrain_view.wetness = wetness;
            options.terrain_view.validate()?;
        }
        if let Some(moss) = moss_override {
            options.terrain_view.moss = moss;
            options.terrain_view.validate()?;
        }
        options.terrain_view_path = terrain_view_path;
        Ok(Some(options))
    }
}

struct Live {
    surface: Surface,
    window: Arc<Window>,
    renderer: PreviewRenderer,
}

#[derive(Default)]
struct Input {
    held: HashSet<KeyCode>,
    looking: bool,
    grabbed: bool,
    cursor: Option<PhysicalPosition<f64>>,
}

impl Input {
    fn set_look(&mut self, window: &Window, looking: bool) {
        if self.looking == looking {
            return;
        }
        self.looking = looking;
        self.cursor = None;
        self.grabbed = if looking {
            window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined))
                .is_ok()
        } else {
            let _ = window.set_cursor_grab(CursorGrabMode::None);
            false
        };
        window.set_cursor_visible(!self.grabbed);
    }

    fn movement(&self) -> Vec3 {
        let axis = |key| u8::from(self.held.contains(&key)) as f32;
        Vec3::new(
            axis(KeyCode::KeyD) - axis(KeyCode::KeyA),
            axis(KeyCode::Space) - axis(KeyCode::ControlLeft).max(axis(KeyCode::ControlRight)),
            axis(KeyCode::KeyW) - axis(KeyCode::KeyS),
        )
    }
}

enum World {
    Fixtures(Scene),
    Planet(PlanetScene),
}

impl World {
    fn name(&self) -> &str {
        match self {
            Self::Fixtures(scene) => &scene.name,
            Self::Planet(planet) => &planet.name,
        }
    }

    fn frame(&self, empty: bool, shadows: bool) -> Frame {
        match self {
            Self::Fixtures(scene) => Frame::from_scene(scene, empty, shadows),
            Self::Planet(planet) => planet.frame(shadows),
        }
    }

    fn renderer(
        &self,
        device: &Device,
        formats: &[gpu::Format],
        shadows: bool,
    ) -> Result<PreviewRenderer, String> {
        let renderer = match self {
            Self::Fixtures(scene) => PreviewRenderer::new(device, scene, formats),
            Self::Planet(planet) => PreviewRenderer::for_planet(device, planet, formats, shadows, None),
        };
        renderer.map_err(|err| err.to_string())
    }

    fn fly_speed(&self, frame: Frame, fast: bool) -> f32 {
        match self {
            Self::Fixtures(_) => {
                if fast {
                    12.0
                } else {
                    3.5
                }
            }
            Self::Planet(planet) => {
                let altitude = frame.camera.position().length() - planet.asset.layout().radius();
                (altitude * if fast { 0.9 } else { 0.25 }).clamp(3.5, 2_000_000.0) as f32
            }
        }
    }
}

struct Explorer {
    device: Device,
    world: World,
    frame: Frame,
    options: Options,
    live: Option<Live>,
    input: Input,
    simulation_start: Instant,
    last_redraw: Instant,
    frames: u32,
    capture_pending: bool,
    terrain_failure_events: usize,
    error: Option<String>,
}

impl Explorer {
    fn setup(&self, event_loop: &ActiveEventLoop) -> Result<Live, String> {
        let attributes = Window::default_attributes()
            .with_title(format!("Explorer · {}", self.world.name()))
            .with_inner_size(PhysicalSize::new(self.options.size.0, self.options.size.1));
        let window = Arc::new(
            event_loop
                .create_window(attributes)
                .map_err(|err| err.to_string())?,
        );
        let size = window.inner_size();
        let surface = self
            .device
            .create_surface(
                window.clone(),
                size.width,
                size.height,
                SurfaceOptions::default(),
            )
            .map_err(|err| err.to_string())?;
        let renderer = self.world.renderer(
            &self.device,
            &[surface.format(), CAPTURE_FORMAT],
            self.frame.shadows,
        )?;
        Ok(Live {
            surface,
            window,
            renderer,
        })
    }

    fn redraw(&mut self) -> Result<(), String> {
        let Some(live) = &mut self.live else {
            return Ok(());
        };
        let now = Instant::now();
        let dt = now.duration_since(self.last_redraw).as_secs_f32().min(0.05);
        self.last_redraw = now;
        let movement = self.input.movement();
        let fast = self.input.held.contains(&KeyCode::ShiftLeft)
            || self.input.held.contains(&KeyCode::ShiftRight);
        let speed = self.world.fly_speed(self.frame, fast);
        self.frame.camera.translate(movement, dt * speed);

        let size = live.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        let Some(surface_frame) = live.surface.acquire().map_err(|err| err.to_string())? else {
            if self.options.frames.is_some() || movement != Vec3::ZERO {
                live.window.request_redraw();
            }
            return Ok(());
        };
        let time = SimTime(now.duration_since(self.simulation_start).as_secs_f64());
        live.renderer
            .render(Target::Surface(&surface_frame), time, self.frame)
            .map_err(|err| err.to_string())?;
        if let Some(report) = live.renderer.terrain_report() {
            self.terrain_failure_events =
                self.terrain_failure_events.saturating_add(report.failures);
        }
        self.device.present(surface_frame);
        self.frames += 1;
        if std::mem::take(&mut self.capture_pending) {
            let millis = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|err| err.to_string())?
                .as_millis();
            let path = PathBuf::from(format!("target/explorer-captures/explorer-{millis}.png"));
            let context = CaptureContext {
                device: &self.device,
                world: &self.world,
                options: &self.options,
                mode: CaptureMode::Interactive,
                interactive_terrain_failure_events: Some(&mut self.terrain_failure_events),
            };
            if let Err(err) = capture_frame(
                context,
                &mut live.renderer,
                &path,
                (size.width, size.height),
                time,
                self.frame,
            ) {
                eprintln!("{err}");
            }
        }
        if self.options.frames.is_some_and(|limit| self.frames < limit)
            || movement != Vec3::ZERO
            || live
                .renderer
                .terrain_report()
                .is_some_and(|report| report.refining)
        {
            live.window.request_redraw();
        }
        Ok(())
    }

    fn reload_scene(&mut self) -> Result<(), String> {
        let path = self
            .options
            .scene
            .as_deref()
            .ok_or("To reload an editable scene, start Explorer with --scene FILE.")?;
        let Some(live) = &mut self.live else {
            return Ok(());
        };
        let scene = Scene::load(Some(path))?;
        live.renderer
            .reload(&scene)
            .map_err(|err| err.to_string())?;
        live.window.set_title(&format!("Explorer · {}", scene.name));
        self.world = World::Fixtures(scene);
        println!("Reloaded {}", path.display());
        Ok(())
    }

    fn key(&mut self, code: KeyCode, pressed: bool, repeat: bool, event_loop: &ActiveEventLoop) {
        if pressed {
            self.input.held.insert(code);
            match code {
                KeyCode::Escape => event_loop.exit(),
                KeyCode::KeyR if !repeat => {
                    self.frame = self.world.frame(self.frame.empty, self.frame.shadows);
                    if let Some(live) = &self.live {
                        live.renderer.reset_history();
                    }
                }
                KeyCode::Tab if !repeat && matches!(&self.world, World::Fixtures(_)) => {
                    self.frame.empty = !self.frame.empty
                }
                KeyCode::F2 if !repeat => {
                    if let Some(live) = &mut self.live {
                        live.renderer.toggle_terrain_diagnostic();
                    }
                    // Keep the copy recorded in capture metadata in sync with the feature.
                    if let World::Planet(planet) = &mut self.world {
                        planet.diagnostic_levels = !planet.diagnostic_levels;
                    }
                }
                KeyCode::KeyL if !repeat => self.frame.shadows = !self.frame.shadows,
                KeyCode::ArrowLeft => self.frame.light_turn -= 0.12,
                KeyCode::ArrowRight => self.frame.light_turn += 0.12,
                KeyCode::BracketLeft => {
                    self.frame.exposure_stops = (self.frame.exposure_stops - 0.5).max(-6.0)
                }
                KeyCode::BracketRight => {
                    self.frame.exposure_stops = (self.frame.exposure_stops + 0.5).min(6.0)
                }
                KeyCode::KeyP if !repeat => self.capture_pending = true,
                KeyCode::F5 if !repeat => {
                    if let Err(err) = self.reload_scene() {
                        eprintln!("{err}");
                    }
                }
                _ => {}
            }
        } else {
            self.input.held.remove(&code);
        }
        if let Some(live) = &self.live {
            live.window.request_redraw();
        }
    }
}

impl ApplicationHandler for Explorer {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.live.is_none() {
            match self.setup(event_loop) {
                Ok(live) => {
                    live.window.request_redraw();
                    self.live = Some(live);
                }
                Err(err) => {
                    self.error = Some(err);
                    event_loop.exit();
                }
            }
        }
    }

    fn suspended(&mut self, _: &ActiveEventLoop) {
        self.live = None;
        self.input = Input::default();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let Some(live) = &mut self.live else { return };
        if id != live.window.id() {
            return;
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => {
                if self
                    .options
                    .frames
                    .is_some_and(|limit| self.frames >= limit)
                {
                    return;
                }
                if let Err(err) = self.redraw() {
                    self.error = Some(err);
                    event_loop.exit();
                } else if self
                    .options
                    .frames
                    .is_some_and(|limit| self.frames >= limit)
                {
                    println!("Presented {} sandbox frames", self.frames);
                    if let Some(report) = self
                        .live
                        .as_ref()
                        .and_then(|live| live.renderer.terrain_report())
                    {
                        println!("{report:?}");
                    }
                    event_loop.exit();
                }
            }
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    live.surface.resize(size.width, size.height);
                    live.window.request_redraw();
                }
            }
            WindowEvent::Focused(false) => {
                self.input.set_look(&live.window, false);
                self.input.held.clear();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    self.key(code, event.state.is_pressed(), event.repeat, event_loop);
                }
            }
            WindowEvent::MouseInput {
                button: MouseButton::Right,
                state,
                ..
            } => {
                self.input
                    .set_look(&live.window, state == ElementState::Pressed);
            }
            WindowEvent::CursorMoved { position, .. }
                if self.input.looking && !self.input.grabbed =>
            {
                if let Some(previous) = self.input.cursor.replace(position) {
                    self.frame.camera.turn(
                        (position.x - previous.x) as f32,
                        (position.y - previous.y) as f32,
                    );
                    live.window.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event
            && self.input.looking
            && self.input.grabbed
            && let Some(live) = &self.live
        {
            self.frame.camera.turn(dx as f32, dy as f32);
            live.window.request_redraw();
        }
    }
}

/// Parses `--snow-form KEY=VALUE,...` into the uniform the terrain shades with.
fn parse_snow_form(text: &str) -> Result<material::snow::SnowFormGpu, String> {
    let mut form = material::snow::SnowFormGpu::NONE;
    form.wavelength_m = 0.3;
    for pair in text.split(',').filter(|p| !p.trim().is_empty()) {
        let (key, value) = pair
            .split_once('=')
            .ok_or_else(|| format!("--snow-form: {pair:?} is not KEY=VALUE"))?;
        let number = value
            .trim()
            .parse::<f32>()
            .map_err(|_| format!("--snow-form: {key} needs a number, not {value:?}"))?;
        if !number.is_finite() {
            return Err(format!("--snow-form: {key} must be finite"));
        }
        match key.trim() {
            "azimuth" => {
                let a = number.to_radians();
                // Material frame: x east, y north, z up.
                form.axis = [a.sin(), a.cos(), 0.0];
            }
            "elongation" if number >= 1.0 => form.elongation = number,
            "rms_mm" if number >= 0.0 => form.rms_height_m = number * 1e-3,
            "wavelength_m" if number > 0.0 => form.wavelength_m = number,
            "hurst" if (0.0..=1.0).contains(&number) => form.hurst = number,
            "crest" if (-1.0..=1.0).contains(&number) => form.crest = number,
            "presence" if number > 0.0 && number <= 1.0 => form.presence = number,
            "regularity" if (0.0..=1.0).contains(&number) => form.regularity = number,
            other => return Err(format!("--snow-form: {other}={number} is unknown or out of range")),
        }
    }
    Ok(form)
}

fn run() -> Result<(), String> {
    let Some(options) = Options::parse()? else {
        return Ok(());
    };
    let world = match options.terrain.as_ref() {
        Some(path) => World::Planet(PlanetScene::load(
            path.clone(),
            options.terrain_view.clone(),
            options.lod_colors,
            options.mesh_mib,
        )?),
        None => World::Fixtures(Scene::load(options.scene.as_deref())?),
    };
    let frame = world.frame(options.empty, options.shadows);
    let device = Device::new(&DeviceDesc {
        label: "explorer".into(),
        ..Default::default()
    })
    .map_err(|err| err.to_string())?;
    let max_dimension = device.caps().limits.max_texture_dimension_2d;
    if options.size.0.max(options.size.1) > max_dimension {
        return Err(format!(
            "The requested size exceeds this adapter's {max_dimension}-pixel texture limit."
        ));
    }
    if let World::Planet(planet) = &world
        && (options.terrain_flight.is_some() || options.shot.is_some())
    {
        return terrain_capture(&device, &world, planet, &options);
    }
    if let Some(path) = &options.shot {
        let mut renderer = world.renderer(&device, capture_formats(options.linear), options.shadows)?;
        let context = CaptureContext {
            device: &device,
            world: &world,
            options: &options,
            mode: CaptureMode::Fixed,
            interactive_terrain_failure_events: None,
        };
        return capture_frame(
            context,
            &mut renderer,
            path,
            options.size,
            SimTime(0.0),
            frame,
        );
    }
    let event_loop = EventLoop::new().map_err(|err| err.to_string())?;
    event_loop.set_control_flow(ControlFlow::Wait);
    println!("{CONTROLS}");
    let mut explorer = Explorer {
        device,
        world,
        frame,
        options,
        live: None,
        input: Input::default(),
        simulation_start: Instant::now(),
        last_redraw: Instant::now(),
        frames: 0,
        capture_pending: false,
        terrain_failure_events: 0,
        error: None,
    };
    event_loop
        .run_app(&mut explorer)
        .map_err(|err| err.to_string())?;
    explorer.error.map_or(Ok(()), Err)
}

fn main() -> ExitCode {
    env_logger::init();
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Explorer: {err}");
            ExitCode::FAILURE
        }
    }
}
