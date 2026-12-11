//! A window of tiles, each drawn with a texture and sampler picked by id from the bindless
//! tables. Exercises surfaces, the tables, a `Pool`, immediates and instanced strips.
//!
//! The bottom-right tile holds a bad texture id on purpose: it shows the magenta placeholder.
//!
//! ```text
//! cargo run -p gpu --example tiles               # until closed
//! cargo run -p gpu --example tiles -- --frames 240   # smoke test: exits and prints stats
//! cargo run -p gpu --example tiles -- --frames 60 --shot tiles.png   # also saves the last frame
//! ```

use std::sync::Arc;
use std::time::Instant;

use gpu::*;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

const COLS: u32 = 8;
const ROWS: u32 = 5;

const SHADER: &str = "
struct Tile { tex: u32, smp: u32 };
@group(1) @binding(0) var<storage, read> tiles: array<Tile>;

struct Frame { time: f32, cols: u32, rows: u32, first_tile: u32 };
var<immediate> frame: Frame;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) tile: u32,
};

@vertex
fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> VOut {
    let corner = vec2<f32>(f32(v & 1u), f32((v >> 1u) & 1u));
    let cell = vec2<f32>(f32(i % frame.cols), f32(i / frame.cols));
    let size = vec2<f32>(2.0 / f32(frame.cols), 2.0 / f32(frame.rows));
    let xy = (cell + 0.06 + corner * 0.88) * size;
    var out: VOut;
    out.pos = vec4<f32>(xy.x - 1.0, 1.0 - xy.y, 0.0, 1.0);
    out.uv = corner * (1.0 + f32(i % 3u));
    out.tile = frame.first_tile + i;
    return out;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    let t = tiles[in.tile];
    let drift = vec2<f32>(frame.time * 0.05, 0.0);
    return tex2d_sample(t.tex, t.smp, in.uv + drift);
}
";

struct Live {
    window: Arc<Window>,
    surface: Surface,
    pipeline: RenderPipeline,
    set: BindingSet,
    first_tile: u32,
    // Kept alive: the tables hold slots only while these exist.
    _textures: Vec<Texture>,
    _samplers: Vec<Sampler>,
    _pool: Pool<[u32; 2]>,
}

struct App {
    device: Device,
    live: Option<Live>,
    start: Instant,
    frames: u32,
    exit_after: Option<u32>,
    shot: Option<String>,
    error: Option<String>,
}

fn checker(device: &Device, a: [u8; 4], b: [u8; 4]) -> Result<Texture> {
    let n = 8;
    let tex = device.create_texture(&TextureDesc::d2(
        "checker",
        n,
        n,
        Format::Rgba8UnormSrgb,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        MemoryPool::TEXTURES,
    ))?;
    let mut texels = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            texels.extend_from_slice(if (x + y) % 2 == 0 { &a } else { &b });
        }
    }
    device.write_texture(&tex, 0, &texels)?;
    Ok(tex)
}

impl App {
    fn setup(&self, window: Arc<Window>) -> Result<Live> {
        let d = &self.device;
        let size = window.inner_size();
        let options = SurfaceOptions { readable: self.shot.is_some(), ..Default::default() };
        let surface = d.create_surface(window.clone(), size.width, size.height, options)?;

        let palette = [
            [230, 80, 60, 255],
            [250, 190, 60, 255],
            [90, 180, 90, 255],
            [60, 140, 220, 255],
            [150, 90, 200, 255],
            [240, 240, 240, 255],
        ];
        let mut textures = Vec::new();
        for (i, c) in palette.iter().enumerate() {
            textures.push(checker(d, *c, palette[(i + 2) % palette.len()])?);
        }
        let samplers = vec![
            d.create_sampler(&SamplerDesc { label: "nearest repeat", mag: Filter::Nearest, min: Filter::Nearest, address: AddressMode::Repeat, ..Default::default() })?,
            d.create_sampler(&SamplerDesc { label: "linear mirror", address: AddressMode::Mirror, ..Default::default() })?,
        ];

        // Other data could share the pool; offset the tiles to show ranges are absolute.
        let mut pool: Pool<[u32; 2]> =
            Pool::new(d, &PoolDesc { label: "tiles", capacity: 16, extra_usage: BufferUsage::empty(), memory: MemoryPool::BUFFERS })?;
        let _padding = pool.alloc(3)?;
        let range = pool.alloc(COLS * ROWS)?;
        let mut tiles: Vec<[u32; 2]> = (0..COLS * ROWS)
            .map(|i| {
                let tex = textures[i as usize % textures.len()].id().expect("2D float textures are in the table");
                let smp = samplers[(i / COLS) as usize % samplers.len()].id();
                [tex.index(), smp.index()]
            })
            .collect();
        tiles.last_mut().expect("tiles")[0] = 999_999; // placeholder on purpose
        pool.write(&range, 0, &tiles)?;

        let layout = d.create_binding_layout(&BindingLayoutDesc { label: "tiles", entries: &[BindingKind::Storage { read_only: true }] })?;
        let set = d.create_binding_set(&layout, &[Binding::Buffer(pool.buffer())])?;
        let shader = d.create_shader(&ShaderDesc { label: "tiles", source: SHADER })?;
        let pipeline = d.create_render_pipeline(&RenderPipelineDesc {
            label: "tiles",
            shader: &shader,
            vertex_entry: "vs",
            fragment_entry: Some("fs"),
            vertex_buffers: &[],
            targets: &[ColorTarget { format: surface.format(), blend: Blend::Replace }],
            depth: None,
            primitive: Primitive { topology: Topology::TriangleStrip, cull: Cull::None, ..Default::default() },
            sets: &[&layout],
            immediate_size: 16,
        })?;
        Ok(Live { window, surface, pipeline, set, first_tile: range.offset, _textures: textures, _samplers: samplers, _pool: pool })
    }

    fn draw(&mut self) -> Result<()> {
        let Some(live) = &mut self.live else { return Ok(()) };
        let Some(frame) = live.surface.acquire()? else { return Ok(()) };
        let mut enc = self.device.encoder("frame");
        {
            let mut pass = enc.render_pass(&RenderPassDesc {
                label: "tiles",
                color: &[ColorAttachment { view: frame.view(), load: Load::Clear([0.02, 0.02, 0.03, 1.0]), store: true }],
                depth: None,
                timed: true,
            });
            pass.set_pipeline(&live.pipeline);
            pass.set_binding_set(1, &live.set);
            let t = self.start.elapsed().as_secs_f32();
            let immediates = [t.to_bits(), COLS, ROWS, live.first_tile];
            pass.set_immediates(0, bytemuck::cast_slice(&immediates));
            pass.draw(0..4, 0..COLS * ROWS);
        }
        self.device.submit(QueueKind::Graphics, enc);
        if let (Some(path), true) = (&self.shot, self.exit_after == Some(self.frames + 1)) {
            if !live.surface.readable() {
                return Err(Error::Surface("this surface cannot be read back".into()));
            }
            let (w, h) = frame.texture().size();
            let rgba = self.device.read_texture_rgba8(frame.texture())?;
            image::save_buffer(path, &rgba, w, h, image::ColorType::Rgba8).map_err(|e| Error::Readback(e.to_string()))?;
            println!("saved {path} ({w}x{h})");
        }
        self.device.present(frame);
        self.frames += 1;
        let errors = self.device.take_errors();
        if !errors.is_empty() {
            return Err(Error::Invalid(errors.join("\n")));
        }
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.live.is_some() {
            return;
        }
        let attrs = Window::default_attributes().with_title("gpu: tiles").with_inner_size(winit::dpi::LogicalSize::new(960.0, 600.0));
        let result = event_loop.create_window(attrs).map_err(|e| Error::Surface(e.to_string())).and_then(|w| self.setup(Arc::new(w)));
        match result {
            Ok(live) => {
                live.window.request_redraw();
                self.live = Some(live);
            }
            Err(e) => {
                self.error = Some(e.to_string());
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(live) = &mut self.live {
                    live.surface.resize(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.draw() {
                    self.error = Some(e.to_string());
                    event_loop.exit();
                }
                if self.exit_after.is_some_and(|n| self.frames >= n) {
                    event_loop.exit();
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

fn main() -> std::result::Result<(), String> {
    env_logger::init();
    let mut args = std::env::args().skip(1);
    let mut exit_after = None;
    let mut shot = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--frames" => exit_after = Some(args.next().and_then(|n| n.parse().ok()).ok_or("--frames needs a number")?),
            "--shot" => shot = Some(args.next().ok_or("--shot needs a path")?),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let device = Device::new(&DeviceDesc { label: "tiles".into(), ..Default::default() }).map_err(|e| e.to_string())?;
    let caps = device.caps();
    println!("{} ({:?}), timers: {}", caps.adapter.name, caps.adapter.backend, device.timer_status().note);
    let event_loop = EventLoop::new().map_err(|e| e.to_string())?;
    event_loop.set_control_flow(ControlFlow::Poll);
    if shot.is_some() && exit_after.is_none() {
        return Err("--shot needs --frames (the last frame is saved)".into());
    }
    let mut app = App { device, live: None, start: Instant::now(), frames: 0, exit_after, shot, error: None };
    event_loop.run_app(&mut app).map_err(|e| e.to_string())?;
    let secs = app.start.elapsed().as_secs_f64();
    let t = app.device.table_stats();
    let m = app.device.memory_report();
    println!(
        "{} frames in {secs:.2} s; tables: {} textures / {} bound, {} samplers, {} rebuilds; memory {} KiB",
        app.frames,
        t.textures_live,
        t.textures_bound,
        t.samplers_live,
        t.rebuilds,
        m.total_bytes / 1024
    );
    match app.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}
