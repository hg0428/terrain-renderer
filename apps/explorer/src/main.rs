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
use preview::{CAPTURE_FORMAT, Frame, PreviewRenderer};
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
    "Terrain: --terrain DIR [--mesh-mib N] [--terrain-view FILE] [--lod-colors].\n",
    "Or use --latitude DEG --longitude DEG --altitude-m METRES --pitch DEG for a quick view.\n",
    "Use --terrain-flight N for a headless orbit-to-region replay; add --shot FILE to save its last frame.\n",
    "Use --terrain-replay --shot FILE for a return turn and slow pan. --pass-times extends the diagnostic sample.\n",
    "Use --max-drawn-error-pixels PIXELS to fail a terrain capture above a screen-error budget.",
);

struct Options {
    scene: Option<PathBuf>,
    terrain: Option<PathBuf>,
    terrain_flight: Option<u32>,
    terrain_replay: bool,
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
            arguments: arguments.to_vec(),
        };
        let mut terrain_view_path = None::<PathBuf>;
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
                "--mesh-mib" | "--frames" | "--terrain-flight" | "--width" | "--height" => {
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
                        "--width" => options.size.0 = number,
                        _ => options.size.1 = number,
                    }
                }
                "--empty" => options.empty = true,
                "--no-shadows" => options.shadows = false,
                _ => return Err(format!("Unknown option {arg}. Run explorer --help.")),
            }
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
            Self::Planet(planet) => PreviewRenderer::for_planet(device, planet, formats, shadows),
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

fn run() -> Result<(), String> {
    let Some(options) = Options::parse()? else {
        return Ok(());
    };
    let world = match options.terrain.as_ref() {
        Some(path) => World::Planet(PlanetScene::load(
            path.clone(),
            options.terrain_view,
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
        let mut renderer = world.renderer(&device, &[CAPTURE_FORMAT], options.shadows)?;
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
