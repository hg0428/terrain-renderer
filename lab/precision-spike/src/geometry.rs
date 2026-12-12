//! Isolate vertex bandwidth and triangle addressing. Compare the same triangle
//! order, coverage, depth and provoking vertex before accepting any timing.
use std::f32::consts::TAU;
use std::time::{Duration, Instant};

use glam::Vec3;
use gpu::*;
use ::mesh::{MeshData, VertexGpu};

type Experiment = std::result::Result<(), Box<dyn std::error::Error>>;
const W: u32 = 1920;
const H: u32 = 1080;
const VARIANTS: [&str; 6] = ["full_vs", "split_vs", "pulled_vs", "packed_vs", "shared_vs", "grid_vs"];

struct Geometry {
    vertices: Vec<VertexGpu>,
    indices: Vec<u32>,
    remap: Vec<u32>,
    local: Vec<u8>,
    shared: Vec<u16>,
}

// All pieces have 8x8 quads. Vertices on the boundary belong to both
// pieces but are stored just once. Every piece has a real, independent remap.
fn surface(cols: u32, rows: u32) -> Geometry {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut local = Vec::new();
    let mut remap = Vec::new();
    let template = MeshData::plane(1.0, 8);
    let shared = template.indices.iter().map(|&i| i as u16).collect();
    let (w, h) = (cols * 8, rows * 8);
    for j in 0..=h {
        for i in 0..=w {
            let u = i as f32 / w as f32;
            let v = j as f32 / h as f32;
            let z = (u * 19.0).sin() * (v * 13.0).cos();
            vertices.push(VertexGpu {
                position: [2.0 * u - 1.0, 1.0 - 2.0 * v, z], u, v,
                normal: Vec3::Z.to_array(), tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
    }
    for y in 0..rows {
        for x in 0..cols {
            let base = remap.len();
            for j in 0..9 {
                for i in 0..9 {
                    remap.push((y * 8 + j) * (w + 1) + x * 8 + i);
                }
            }
            for &id in &template.indices {
                local.push(u8::try_from(id).unwrap());
                indices.push(remap[base + id as usize]);
            }
        }
    }
    Geometry { vertices, indices, remap, local, shared }
}

// Cook the mesh frame. Store the reference axis in one spare bit so that
// quantization cannot push the decoder onto the other side of a branch.
fn pack(v: &VertexGpu) -> [u32; 3] {
    let n = Vec3::from(v.normal).normalize();
    let p = n / n.abs().element_sum();
    let fold = |x: f32, y: f32| {
        let value = if p.z < 0.0 { (1.0 - y.abs()).copysign(x) } else { x };
        (value * 32767.0).round() as i16 as u16 as u32
    };
    let oct = fold(p.x, p.y) | (fold(p.y, p.x) << 16);
    let use_y = n.z.abs() > 0.9;
    let axis = if use_y { Vec3::Y } else { Vec3::Z };
    let t0 = axis.cross(n).normalize();
    let tangent = Vec3::from_slice(&v.tangent);
    let phase = tangent.dot(n.cross(t0)).atan2(tangent.dot(t0)).rem_euclid(TAU);
    let angle = (phase * (32768.0 / TAU)).round() as u32 & 32767;
    let flags = (u32::from(v.tangent[3] < 0.0) << 15) | (u32::from(use_y) << 16);
    // Both lab meshes have unit UV boxes. A 2048-wide texture has a step
    // of 0.03125 texel. Tiled UVs need a separate float layout.
    let uv = |a: f32| {
        assert!((0.0..=1.0).contains(&a));
        (a * 65535.0).round() as u32
    };
    [oct, angle | flags, uv(v.u) | (uv(v.v) << 16)]
}

struct Draw {
    set: BindingSet,
    indices: Buffer,
    shared: Buffer,
    count: u32,
}

fn upload(device: &Device, layout: &BindingLayout, g: &Geometry) -> Result<Draw> {
    let buffer = |bytes: &[u8], usage| device.create_buffer_init(&BufferDesc {
        label: "geometry trial", size: 0, usage, pool: MemoryPool::BUFFERS,
    }, bytes);
    let pos: Vec<_> = g.vertices.iter().map(|v| v.position).collect();
    let frames: Vec<_> = g.vertices.iter().map(pack).collect();
    let storage = BufferUsage::STORAGE;
    let full = buffer(bytemuck::cast_slice(&g.vertices), storage)?;
    let positions = buffer(bytemuck::cast_slice(&pos), storage)?;
    let indices = buffer(bytemuck::cast_slice(&g.indices), BufferUsage::INDEX | storage)?;
    let local = buffer(&g.local, storage)?;
    let remap = buffer(bytemuck::cast_slice(&g.remap), storage)?;
    let packed = buffer(bytemuck::cast_slice(&frames), storage)?;
    let shared = buffer(bytemuck::cast_slice(&g.shared), BufferUsage::INDEX)?;
    let bindings = [&full, &positions, &indices, &local, &remap, &packed].map(Binding::Buffer);
    let set = device.create_binding_set(layout, &bindings)?;
    Ok(Draw { set, indices, shared, count: g.indices.len() as u32 })
}

struct Trial {
    device: Device,
    layout: BindingLayout,
    variants: Vec<RenderPipeline>,
    depths: Vec<RenderPipeline>,
    color: Texture,
    depth: Texture,
}

impl Trial {
    fn new() -> Result<Self> {
        let device = Device::new(&DeviceDesc::default())?;
        let layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "geometry", entries: &[BindingKind::Storage { read_only: true }; 6],
        })?;
        let shader = device.create_shader(&ShaderDesc {
            label: "geometry", source: include_str!("geometry.wgsl"),
        })?;
        let pipeline = |name, fragment| {
            device.create_render_pipeline(&RenderPipelineDesc {
                label: name, shader: &shader, vertex_entry: name,
                fragment_entry: Some(fragment),
                vertex_buffers: &[],
                targets: &[ColorTarget { format: Format::Rgba8Unorm, blend: Blend::Replace }],
                depth: Some(DepthState { format: Format::Depth32Float, write: true, compare: Compare::Greater }),
                primitive: Primitive { cull: Cull::None, ..Default::default() },
                sets: &[&layout], immediate_size: 16,
            })
        };
        let mut variants = Vec::new();
        let mut depths = Vec::new();
        for name in VARIANTS {
            variants.push(pipeline(name, "visibility")?);
            depths.push(pipeline(name, "depth_bits")?);
        }
        for name in ["reference_vs", "compact_vs"] {
            variants.push(pipeline(name, "stress")?);
        }
        let color = device.create_texture(&TextureDesc::d2(
            "tag", W, H, Format::Rgba8Unorm,
            TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC, MemoryPool::TARGETS,
        ))?;
        let depth = device.create_texture(&TextureDesc::d2(
            "depth", W, H, Format::Depth32Float, TextureUsage::RENDER_TARGET, MemoryPool::TARGETS,
        ))?;
        Ok(Self { device, layout, variants, depths, color, depth })
    }

    fn submit(&self, draw: &Draw, variant: usize, params: [f32; 4], depth_bits: bool) -> Submission {
        let mut enc = self.device.encoder("geometry");
        {
            let mut pass = enc.render_pass(&RenderPassDesc {
                label: "geometry", timed: true,
                color: &[ColorAttachment { view: self.color.view(), load: Load::Clear([0.0; 4]), store: true }],
                depth: Some(DepthAttachment { view: self.depth.view(), load: Load::Clear(0.0), store: true }),
            });
            pass.set_pipeline(if depth_bits { &self.depths[variant] } else { &self.variants[variant] });
            pass.set_binding_set(1, &draw.set);
            pass.set_immediates(0, bytemuck::cast_slice(&params));
            match variant {
                2 | 3 => pass.draw(0..384, 0..draw.count / 384),
                4 | 5 => {
                    pass.set_index_buffer(&draw.shared, 0, IndexFormat::U16);
                    pass.draw_indexed(0..384, 0, 0..draw.count / 384);
                }
                _ => {
                    pass.set_index_buffer(&draw.indices, 0, IndexFormat::U32);
                    pass.draw_indexed(0..draw.count, 0, 0..1);
                }
            }
        }
        self.device.submit(QueueKind::Graphics, enc)
    }

    fn pixels(&self, draw: &Draw, variant: usize, params: [f32; 4]) -> Result<Vec<u8>> {
        self.submit(draw, variant, params, false);
        self.device.read_texture_rgba8(&self.color)
    }

    fn measure(&self, cols: u32, rows: u32, timed: bool) -> Experiment {
        let g = surface(cols, rows);
        let draw = upload(&self.device, &self.layout, &g)?;
        println!("{} vertices, {} triangles, {} pieces, {} B packed topology incl. remap",
            g.vertices.len(), draw.count / 3, draw.count / 384, g.local.len() + g.remap.len() * 4);
        let params = [0.0, 1.0, 0.25, cols as f32];
        let reference = self.pixels(&draw, 0, params)?;
        if reference.chunks_exact(4).any(|pixel| pixel[3] != 255) {
            return Err("reference has uncovered pixels".into());
        }
        for i in 1..VARIANTS.len() {
            let pixels = self.pixels(&draw, i, params)?;
            if pixels != reference {
                return Err(format!("{} changed coverage or vertex IDs", VARIANTS[i]).into());
            }
        }
        self.submit(&draw, 0, params, true);
        let depth = self.device.read_texture_rgba8(&self.color)?;
        for (i, name) in VARIANTS.iter().enumerate().skip(1) {
            self.submit(&draw, i, params, true);
            if self.device.read_texture_rgba8(&self.color)? != depth {
                return Err(format!("{name} changed fragment depth").into());
            }
        }
        println!("Exact coverage, vertex tags and fragment depth across all paths");
        if !timed { return Ok(()); }
        let mut timings = vec![Vec::new(); VARIANTS.len()];
        // Alternate direction and rotate the first variant so that every path
        // occupies every queue position. Readbacks are outside the timed runs.
        for round in 0..130 {
            let mut pending = Vec::new();
            for j in 0..VARIANTS.len() {
                let k = if round % 2 == 0 { j } else { VARIANTS.len() - 1 - j };
                let i = (round / 2 + k) % VARIANTS.len();
                pending.push((i, self.submit(&draw, i, params, false).number));
            }
            self.device.wait_idle()?;
            let start = Instant::now();
            for (i, id) in pending {
                let ms = loop {
                    if let Some(sample) = self.device.submission_time(id) {
                        break sample.gpu_ms;
                    }
                    if start.elapsed() > Duration::from_secs(2) {
                        return Err(format!("missing GPU submission {id}").into());
                    }
                    self.device.maintain();
                };
                if !ms.is_finite() || ms <= 0.0 { return Err("invalid GPU interval".into()); }
                if round >= 10 { timings[i].push(ms); }
            }
        }
        for (name, mut t) in VARIANTS.iter().zip(timings) {
            t.sort_unstable_by(f64::total_cmp);
            println!("{name:12} n={} p50 {:.4} p95 {:.4} p99 {:.4} ms",
                t.len(), t[59], t[113], t[118]);
        }
        Ok(())
    }

    fn quality(&self) -> Experiment {
        let mut m = MeshData::sphere(0.93, 192);
        let mut total = 0u64;
        let mut errors = [0u64; 3];
        let mut peak = [0u8; 3];
        let mut temporal = [0u16; 3];
        let mut previous = vec![0i16; (W * H * 4) as usize];
        for side in [1.0, -1.0] {
            for v in &mut m.vertices { v.tangent[3] = side; }
            m.validate()?;
            let g = Geometry {
                vertices: std::mem::take(&mut m.vertices),
                indices: std::mem::take(&mut m.indices),
                local: vec![0; 4], remap: vec![0], shared: vec![0; 2],
            };
            let draw = upload(&self.device, &self.layout, &g)?;
            m.vertices = g.vertices;
            m.indices = g.indices;
            for step in 0..24 {
                let params = [step as f32 * TAU / 24.0, H as f32 / W as f32, side * 0.4, 0.0];
                let a = self.pixels(&draw, VARIANTS.len(), params)?;
                let b = self.pixels(&draw, VARIANTS.len() + 1, params)?;
                if step == 3 && side > 0.0 {
                    let dir = std::path::Path::new("target/geometry");
                    std::fs::create_dir_all(dir)?;
                    let diff: Vec<_> = a.iter().zip(&b).enumerate().map(|(i, (x, y))| {
                        if i % 4 == 3 { *x } else { x.abs_diff(*y).saturating_mul(64) }
                    }).collect();
                    for (name, rgba) in [("reference", &a), ("compact", &b), ("error-x64", &diff)] {
                        image::save_buffer(dir.join(format!("{name}.png")), rgba, W, H, image::ColorType::Rgba8)?;
                    }
                }
                let before = total;
                for (k, (a, b)) in a.chunks_exact(4).zip(b.chunks_exact(4)).enumerate() {
                    assert_eq!(a[3], b[3], "packing changed coverage");
                    if a[3] == 0 { continue; }
                    total += 1;
                    for c in 0..3 {
                        let e = i16::from(a[c]) - i16::from(b[c]);
                        errors[c] += (i32::from(e) * i32::from(e)) as u64;
                        peak[c] = peak[c].max(e.unsigned_abs() as u8);
                        let old = &mut previous[k * 4 + c];
                        if step != 0 {
                            temporal[c] = temporal[c].max((e - *old).unsigned_abs());
                        }
                        *old = e;
                    }
                }
                // A projected radius of 0.93 * 540 covers about 792k pixels.
                if !(790_000..=794_000).contains(&(total - before)) {
                    return Err("unexpected sphere coverage".into());
                }
            }
        }
        let rms = errors.map(|sum| (sum as f64 / total as f64).sqrt());
        println!("frame probe: {total} covered samples, RGB8 RMS {rms:.5?}, maximum {peak:?}, change in error {temporal:?}");
        if peak.iter().any(|&x| x > 2) || temporal.iter().any(|&x| x > 3)
            || rms[0] > 0.1 || rms[1] > 0.1 || rms[2] > 0.4
        {
            return Err("packed frame exceeds the RGB8 stress probe tolerance".into());
        }
        Ok(())
    }
}

pub fn run(timed: bool) -> Experiment {
    let trial = Trial::new()?;
    println!("{} {:?}, {W}x{H}", trial.device.caps().adapter.name, trial.device.caps().adapter.backend);
    if timed && !trial.device.timer_status().submissions { return Err("GPU timing unavailable".into()); }
    for (cols, rows) in [(64, 36), (128, 72)] {
        trial.measure(cols, rows, timed)?;
    }
    trial.quality()?;
    let errors = trial.device.take_errors();
    if !errors.is_empty() { return Err(format!("GPU errors: {errors:?}").into()); }
    Ok(())
}
