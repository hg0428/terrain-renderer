//! Two-phase occlusion correctness. These tests drive the real GPU culler through the render
//! graph with synthetic pyramid content, and in the integration-shaped tests the pyramid is
//! rebuilt by the real [`HiZ`] passes between phase 1 and phase 2 and again after phase 2.
//! The scenarios are deliberately mutation-sensitive: skipping phase 2, dropping or reversing
//! the visibility bits, binding the wrong pyramid, using the current transform in the phase-1
//! reprojection, or culling a near-plane sphere each changes the expected output.

use std::collections::HashSet;

use cull::{
    Batch, CullFrame, CullItem, CullOcclusion, CullOutput, CullPyramid, CullView, Culler,
    FrameEntry, HiZ, HiZPyramid, ITEM_CASTS_SHADOWS, mip_chain_len,
};
use glam::{DVec3, Mat4, Vec3, Vec4};
use render_core::gpu::*;
use render_core::graph::{
    BufferAccess, Graph, GraphDesc, Import, PassContext, PassError, PassOwner, PassRunner,
};
use render_core::precision::{FrameView, GpuPos, Pose};
use render_core::{Mode, ShaderLibrary};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 64;
const NEAR: f32 = 0.1;

fn projection() -> Mat4 {
    render_core::reversed_infinite_perspective(std::f32::consts::FRAC_PI_2, 1.0, NEAR)
}

fn mip_size(width: u32, height: u32, mip: u32) -> (u32, u32) {
    ((width >> mip).max(1), (height >> mip).max(1))
}

/// The exact edge-conservative MIN reduction used to initialize a synthetic pyramid.
fn reduce_pyramid(width: u32, height: u32, mip0: &[f32]) -> Vec<Vec<f32>> {
    let levels = mip_chain_len(width, height);
    let mut mips = vec![mip0.to_vec()];
    for level in 1..levels {
        let (sw, sh) = mip_size(width, height, level - 1);
        let (dw, dh) = mip_size(width, height, level);
        let src = &mips[(level - 1) as usize];
        let mut dst = vec![0.0; (dw * dh) as usize];
        for y in 0..dh {
            for x in 0..dw {
                let (bx, by) = (2 * x, 2 * y);
                let ex = if x == dw - 1 { sw } else { (bx + 2).min(sw) };
                let ey = if y == dh - 1 { sh } else { (by + 2).min(sh) };
                let mut farthest = f32::MAX;
                for sy in by..ey {
                    for sx in bx..ex {
                        farthest = farthest.min(src[(sy * sw + sx) as usize]);
                    }
                }
                dst[(y * dw + x) as usize] = farthest;
            }
        }
        mips.push(dst);
    }
    mips
}

fn create_pyramid(device: &Device, width: u32, height: u32, mip0: &[f32]) -> Texture {
    assert_eq!(mip0.len(), (width * height) as usize);
    let texture = device
        .create_texture(&TextureDesc {
            label: "occlusion test pyramid",
            width,
            height,
            depth_or_layers: 1,
            mip_levels: mip_chain_len(width, height),
            dimension: TextureDimension::D2,
            format: Format::R32Float,
            usage: TextureUsage::SAMPLED
                | TextureUsage::STORAGE
                | TextureUsage::COPY_DST
                | TextureUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    for (mip, texels) in reduce_pyramid(width, height, mip0).iter().enumerate() {
        device
            .write_texture(&texture, mip as u32, bytemuck::cast_slice(texels))
            .unwrap();
    }
    texture
}

/// Renders texels into a depth texture through `@builtin(frag_depth)`, as the renderer's depth
/// passes do. wgpu deliberately does not allow CPU writes to depth textures.
fn depth_texture(device: &Device, width: u32, height: u32, texels: &[f32]) -> Texture {
    assert_eq!(texels.len(), (width * height) as usize);
    let depth = device
        .create_texture(&TextureDesc {
            label: "occlusion test depth",
            width,
            height,
            depth_or_layers: 1,
            mip_levels: 1,
            dimension: TextureDimension::D2,
            format: Format::Depth32Float,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    let values = device
        .create_buffer(&BufferDesc {
            label: "occlusion test depth values",
            size: (texels.len() * 4) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    device.write_buffer(&values, 0, bytemuck::cast_slice(texels));
    let source = format!(
        r#"
@vertex
fn vs(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4f {{
    var p = array<vec2f, 3>(vec2f(-1.0, -3.0), vec2f(-1.0, 1.0), vec2f(3.0, 1.0));
    return vec4f(p[vertex], 0.0, 1.0);
}}

@group(1) @binding(0) var<storage, read> depths: array<f32>;

@fragment
fn fs(@builtin(position) at: vec4f) -> @builtin(frag_depth) f32 {{
    let x = u32(at.x);
    let y = u32(at.y);
    return depths[y * {width}u + x];
}}
"#
    );
    let shader = device
        .create_shader_standalone(&ShaderDesc {
            label: "occlusion test depth renderer",
            source: &source,
        })
        .unwrap();
    let layout = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "occlusion test depth values",
            entries: &[BindingKind::Storage { read_only: true }],
        })
        .unwrap();
    let pipeline = device
        .create_render_pipeline(&RenderPipelineDesc {
            label: "occlusion test depth renderer",
            shader: &shader,
            vertex_entry: "vs",
            fragment_entry: Some("fs"),
            vertex_buffers: &[],
            targets: &[],
            depth: Some(DepthState {
                format: Format::Depth32Float,
                write: true,
                compare: Compare::Always,
            }),
            primitive: Primitive {
                topology: Topology::TriangleList,
                cull: Cull::None,
                front_ccw: true,
            },
            sets: &[&layout],
            immediate_size: 0,
        })
        .unwrap();
    let set = device
        .create_binding_set(&layout, &[Binding::Buffer(&values)])
        .unwrap();
    let mut enc = device.encoder("occlusion test depth renderer");
    {
        let depth_attachment = DepthAttachment {
            view: depth.view(),
            load: Load::Clear(0.0),
            store: true,
        };
        let mut rp = enc.render_pass(&RenderPassDesc {
            label: "occlusion test depth",
            color: &[],
            depth: Some(depth_attachment),
            timed: false,
        });
        rp.set_pipeline(&pipeline);
        rp.set_binding_set(1, &set);
        rp.draw(0..3, 0..1);
    }
    let submission = device.submit(QueueKind::Graphics, enc);
    device.wait(&submission).unwrap();
    depth
}

fn uniform_depth_sized(device: &Device, width: u32, height: u32, value: f32) -> Texture {
    depth_texture(
        device,
        width,
        height,
        &vec![value; (width * height) as usize],
    )
}

fn uniform_depth(device: &Device, value: f32) -> Texture {
    uniform_depth_sized(device, WIDTH, HEIGHT, value)
}

/// A depth image with `value` in texels x = x0..x1 and zero (no surface) elsewhere.
fn x_band_depth_sized(
    device: &Device,
    width: u32,
    height: u32,
    x0: u32,
    x1: u32,
    value: f32,
) -> Texture {
    let mut texels = vec![0.0; (width * height) as usize];
    for y in 0..height {
        for x in x0..x1 {
            texels[(y * width + x) as usize] = value;
        }
    }
    depth_texture(device, width, height, &texels)
}

fn x_band_depth(device: &Device, x0: u32, x1: u32, value: f32) -> Texture {
    x_band_depth_sized(device, WIDTH, HEIGHT, x0, x1, value)
}

fn item_in_batch(position: Vec3, radius: f32, payload: u32, batch: u32, slot: u32) -> CullItem {
    CullItem {
        center: GpuPos::from_f64(position.as_dvec3()).unwrap(),
        radius,
        frame: 0,
        batch,
        payload,
        flags: ITEM_CASTS_SHADOWS,
        slot,
    }
}

fn item(position: Vec3, radius: f32, index: u32) -> CullItem {
    item_in_batch(position, radius, index, 0, index)
}

fn identity_entry() -> FrameEntry {
    let view = FrameView::new(DVec3::ZERO, &Pose::WORLD).unwrap();
    FrameEntry::new(Some(view), Some(view))
}

fn occlusion_view(clip: Mat4, previous_clip: Mat4) -> CullView {
    CullView::camera(0, clip).with_occlusion(0, previous_clip)
}

// ---- CPU mirror of the shader's conservative occlusion test -------------------------------
// The mirror exists to make the randomized test sensitive to implementation mutations. It is
// intentionally written at the shader's precision and with the same conservative expansion;
// the scenario margins are wide, so fma/fast-math noise cannot change the expectations.
const INFLATE: f32 = 4.76837158203125e-7;

fn mat_row(m: Mat4, row: usize) -> Vec4 {
    let c = m.to_cols_array_2d();
    Vec4::new(c[0][row], c[1][row], c[2][row], c[3][row])
}

fn xyz(v: Vec4) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

fn ratio_extreme_reference(
    c: Vec3,
    radius: f32,
    numerator: Vec4,
    denominator: Vec4,
    maximum: bool,
) -> f32 {
    let a = xyz(numerator).dot(c) + numerator.w;
    let d = xyz(denominator).dot(c) + denominator.w;
    let gradient = xyz(numerator) * d - xyz(denominator) * a;
    let g2 = gradient.dot(gradient);
    if g2 <= 1e-30 {
        return a / d;
    }
    let mut offset = gradient * (radius / g2.sqrt());
    if !maximum {
        offset = -offset;
    }
    (a + xyz(numerator).dot(offset)) / (d + xyz(denominator).dot(offset))
}

fn crosses_near_reference(m: Mat4, c: Vec3, radius: f32) -> bool {
    let near = mat_row(m, 3) - mat_row(m, 2);
    let nl = xyz(near).length();
    if nl <= 1e-20 {
        return false;
    }
    let distance = (xyz(near).dot(c) + near.w) / nl;
    distance <= radius + INFLATE * (c.length() + near.w.abs() / nl)
}

fn occlusion_reference(
    m: Mat4,
    center: Vec3,
    radius_in: f32,
    width: u32,
    height: u32,
    mips: &[Vec<f32>],
) -> bool {
    let radius = radius_in + INFLATE * center.length();
    let den = mat_row(m, 3);
    let dc = xyz(den).dot(center) + den.w;
    let denominator_margin = radius * xyz(den).length();
    if dc - denominator_margin <= INFLATE * (dc.abs() + denominator_margin + 1.0) {
        return true;
    }
    if crosses_near_reference(m, center, radius) {
        return true;
    }

    let nx = mat_row(m, 0);
    let ny = mat_row(m, 1);
    let nz = mat_row(m, 2);
    let x_min = ratio_extreme_reference(center, radius, nx, den, false);
    let x_max = ratio_extreme_reference(center, radius, nx, den, true);
    let y_min = ratio_extreme_reference(center, radius, ny, den, false);
    let y_max = ratio_extreme_reference(center, radius, ny, den, true);
    let mip0_size = (width as f32, height as f32);
    let px0 = (x_min * 0.5 + 0.5) * mip0_size.0;
    let px1 = (x_max * 0.5 + 0.5) * mip0_size.0;
    let py0 = (0.5 - y_max * 0.5) * mip0_size.1;
    let py1 = (0.5 - y_min * 0.5) * mip0_size.1;
    if px1 <= 0.0 || px0 >= mip0_size.0 || py1 <= 0.0 || py0 >= mip0_size.1 {
        return true;
    }

    let mut mip = 0u32;
    let mut span = (px1 - px0).max(py1 - py0);
    while mip + 1 < mips.len() as u32 && span > 2.0 {
        span *= 0.5;
        mip += 1;
    }
    let (mw, mh) = mip_size(width, height, mip);
    let scale = (mw as f32 / mip0_size.0, mh as f32 / mip0_size.1);
    let mut lx = (px0 * scale.0).floor() as i32 - 1;
    let mut ly = (py0 * scale.1).floor() as i32 - 1;
    let mut hx = (px1 * scale.0).ceil() as i32;
    let mut hy = (py1 * scale.1).ceil() as i32;
    lx = lx.clamp(0, mw as i32 - 1);
    ly = ly.clamp(0, mh as i32 - 1);
    hx = hx.clamp(0, mw as i32 - 1);
    hy = hy.clamp(0, mh as i32 - 1);

    let mut farthest = f32::MAX;
    let mut sampled = false;
    for y in ly..=hy {
        for x in lx..=hx {
            farthest = farthest.min(mips[mip as usize][(y as u32 * mw + x as u32) as usize]);
            sampled = true;
        }
    }
    if !sampled {
        return true;
    }
    let nearest = ratio_extreme_reference(center, radius, nz, den, true) + INFLATE;
    nearest >= farthest
}

fn frustum_reference(view: &CullView, center: Vec3, radius: f32) -> bool {
    let rc = radius + INFLATE * center.length();
    for p in view.planes {
        let n = Vec3::new(p[0], p[1], p[2]);
        if n == Vec3::ZERO {
            continue;
        }
        if n.dot(center) + p[3] < -(rc + INFLATE * p[3].abs()) {
            return false;
        }
    }
    true
}

fn reference_test(
    item: &CullItem,
    view: &CullView,
    entry: &FrameEntry,
    phase1: bool,
    width: u32,
    height: u32,
    mips: &[Vec<f32>],
) -> bool {
    if entry.valid == 0 {
        return false;
    }
    let current = entry.current.to_render(item.center);
    if !frustum_reference(view, current, item.radius) {
        return false;
    }
    if phase1 {
        let c = entry.previous.to_render(item.center);
        occlusion_reference(
            Mat4::from_cols_array_2d(&view.previous_clip_from_render),
            c,
            item.radius,
            width,
            height,
            mips,
        )
    } else {
        occlusion_reference(
            Mat4::from_cols_array_2d(&view.clip_from_render),
            current,
            item.radius,
            width,
            height,
            mips,
        )
    }
}

struct ReferenceSets {
    phase1: HashSet<u32>,
    phase2: HashSet<u32>,
}

/// The two-phase bit flow for one participant camera view. `bits` is updated exactly as the
/// passes should leave it: every item receives a definitive value in phase 1 or phase 2.
fn reference_two_phase(
    items: &[CullItem],
    view: &CullView,
    entry: &FrameEntry,
    width: u32,
    height: u32,
    previous_mips: &[Vec<f32>],
    current_mips: &[Vec<f32>],
    bits: &mut [bool],
    bits_valid: bool,
) -> ReferenceSets {
    let mut out = ReferenceSets {
        phase1: HashSet::new(),
        phase2: HashSet::new(),
    };
    for (i, item) in items.iter().enumerate() {
        let old = if bits_valid { bits[i] } else { true };
        if old {
            let passes = reference_test(item, view, entry, true, width, height, previous_mips);
            bits[i] = passes;
            if passes {
                out.phase1.insert(item.payload);
            }
        }
        if !bits[i] {
            let passes = reference_test(item, view, entry, false, width, height, current_mips);
            bits[i] = passes;
            if passes {
                out.phase2.insert(item.payload);
            }
        }
    }
    out
}

fn bit_bytes(items: u32, views: u32) -> u64 {
    (items as u64 * views as u64)
        .max(1)
        .next_power_of_two()
        .div_ceil(32)
        .max(1)
        * 4
}

struct FrameResult {
    out: CullOutput,
    args: Vec<[u32; 5]>,
    visible: Vec<u32>,
    bits: Vec<u32>,
    bases: Vec<u32>,
}

impl FrameResult {
    fn batch_payloads(&self, row: u32, batch: u32) -> HashSet<u32> {
        let a = self.args[(row * self.out.batch_count + batch) as usize];
        let start = (row * self.out.total + self.bases[batch as usize]) as usize;
        self.visible[start..start + a[1] as usize]
            .iter()
            .copied()
            .collect()
    }

    fn row_payloads(&self, row: u32) -> HashSet<u32> {
        let mut out = HashSet::new();
        for batch in 0..self.out.batch_count {
            for payload in self.batch_payloads(row, batch) {
                assert!(out.insert(payload), "payload {payload} twice in row {row}");
            }
        }
        out
    }

    fn bit(&self, item: u32, hiz: u32, item_count: u32) -> u32 {
        let bit = hiz * item_count + item;
        (self.bits[(bit / 32) as usize] >> (bit % 32)) & 1
    }
}

struct Readback<'a> {
    out: CullOutput,
    args: &'a Buffer,
    visible: &'a Buffer,
    bits: &'a Buffer,
}

struct Runner<'a> {
    culler: &'a Culler,
    hiz: &'a HiZ,
    readback: &'a Readback<'a>,
}

impl PassRunner for Runner<'_> {
    fn run(&self, owner: PassOwner, ctx: &mut PassContext) -> std::result::Result<(), PassError> {
        match owner.0 {
            0 => self.culler.execute(owner.1, ctx),
            1 => self.hiz.execute(owner.1, ctx),
            2 => {
                let args = ctx.buffer(self.readback.out.args)?.clone();
                let visible = ctx.buffer(self.readback.out.visible)?.clone();
                let bits_source = match self.readback.out.visibility {
                    Some(bits) => Some(ctx.buffer(bits)?.clone()),
                    None => None,
                };
                let enc = ctx.encoder()?;
                enc.copy_buffer(
                    &args,
                    0,
                    self.readback.args,
                    0,
                    args.size().min(self.readback.args.size()),
                );
                enc.copy_buffer(
                    &visible,
                    0,
                    self.readback.visible,
                    0,
                    visible.size().min(self.readback.visible.size()),
                );
                if let Some(bits) = bits_source {
                    enc.copy_buffer(
                        &bits,
                        0,
                        self.readback.bits,
                        0,
                        bits.size().min(self.readback.bits.size()),
                    );
                }
                Ok(())
            }
            _ => unreachable!(),
        }
    }
}

struct Harness {
    device: Device,
    culler: Culler,
    hiz: HiZ,
    graph: Graph,
    items: Vec<CullItem>,
    item_buffer: Buffer,
    batches: Vec<Batch>,
    pyramids: Vec<Texture>,
    width: u32,
    height: u32,
}

impl Harness {
    fn new(label: &str, mode: Mode, items: Vec<CullItem>, pyramid_mip0s: &[Vec<f32>]) -> Harness {
        Self::new_sized(label, mode, items, pyramid_mip0s, WIDTH, HEIGHT)
    }

    fn new_sized(
        label: &str,
        mode: Mode,
        items: Vec<CullItem>,
        pyramid_mip0s: &[Vec<f32>],
        width: u32,
        height: u32,
    ) -> Harness {
        Self::new_sized_batches(label, mode, items, pyramid_mip0s, width, height, None)
    }

    fn new_sized_batches(
        label: &str,
        mode: Mode,
        items: Vec<CullItem>,
        pyramid_mip0s: &[Vec<f32>],
        width: u32,
        height: u32,
        batches: Option<Vec<Batch>>,
    ) -> Harness {
        let device = Device::new(&DeviceDesc {
            label: label.into(),
            ..Default::default()
        })
        .expect("a GPU");
        let mut shaders = ShaderLibrary::new();
        let culler = Culler::new(&device, &mut shaders, mode).unwrap();
        let hiz = HiZ::new(&device, &mut shaders).unwrap();
        let item_buffer = device
            .create_buffer(&BufferDesc {
                label: "occlusion test items",
                size: (items.len().max(1) * std::mem::size_of::<CullItem>()) as u64,
                usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
                pool: MemoryPool::BUFFERS,
            })
            .unwrap();
        device.write_buffer(&item_buffer, 0, bytemuck::cast_slice(&items));
        let batches = batches.unwrap_or_else(|| {
            vec![Batch {
                index_count: 36,
                first_index: 0,
                base_vertex: 0,
                capacity: items.len() as u32,
                ..Default::default()
            }]
        });
        let pyramids = pyramid_mip0s
            .iter()
            .map(|mip0| create_pyramid(&device, width, height, mip0))
            .collect();
        let graph = Graph::new(&device, GraphDesc::default());
        Harness {
            device,
            culler,
            hiz,
            graph,
            items,
            item_buffer,
            batches,
            pyramids,
            width,
            height,
        }
    }

    /// Runs one frame. `depths` is per occlusion participant; `Some` depth is built into that
    /// pyramid by the real HiZ passes once before phase 2 and once after it, mirroring the
    /// production pass order. `None` leaves the pyramid as it was at the frame's start.
    fn run_frame(
        &mut self,
        views: &[CullView],
        frames: &[FrameEntry],
        depths: &[Option<&Texture>],
        pyramid_valid: bool,
        use_occlusion: bool,
    ) -> FrameResult {
        self.run_frame_count(
            views,
            frames,
            depths,
            pyramid_valid,
            use_occlusion,
            self.items.len() as u32,
        )
    }

    /// [`Harness::run_frame`] with only the first `item_count` items live. The backing store is
    /// still the full one, which lets a test grow the item count through one persistent culler.
    fn run_frame_count(
        &mut self,
        views: &[CullView],
        frames: &[FrameEntry],
        depths: &[Option<&Texture>],
        pyramid_valid: bool,
        use_occlusion: bool,
        item_count: u32,
    ) -> FrameResult {
        assert_eq!(depths.len(), self.pyramids.len());
        assert!(item_count as usize <= self.items.len());
        let mut fg = self.graph.begin();
        let items_res = fg.import_buffer(&self.item_buffer, Import::READ);
        let pyramid_res: Vec<_> = self
            .pyramids
            .iter()
            .map(|pyramid| fg.import_texture(pyramid, Import::READ_WRITE))
            .collect();
        let cull_pyramids: Vec<_> = pyramid_res
            .iter()
            .map(|&texture| CullPyramid {
                texture,
                valid: pyramid_valid,
            })
            .collect();
        let frame = CullFrame {
            items: items_res,
            item_count,
            views,
            frames,
            frame_count: 1,
            batches: &self.batches,
        };
        let occlusion = CullOcclusion {
            pyramids: &cull_pyramids,
        };
        let out = if use_occlusion {
            self.culler
                .build_phase1(&mut fg, |p| PassOwner(0, p), &frame, &occlusion)
                .unwrap()
        } else {
            self.culler
                .build(&mut fg, |p| PassOwner(0, p), &frame)
                .unwrap()
        };
        let (width, height) = (self.width, self.height);
        let pyramid_info = |texture| HiZPyramid {
            texture,
            valid: pyramid_valid,
            width,
            height,
            mip_levels: mip_chain_len(width, height),
        };
        // Partial pyramids after the phase-1 draws (the draws themselves are the mesh crate's
        // half of the integration; the dependency order is what matters here).
        for (i, depth) in depths.iter().enumerate() {
            if let Some(depth) = depth {
                let depth_res = fg.import_texture(*depth, Import::READ);
                self.hiz
                    .declare_build(
                        &mut fg,
                        |p| PassOwner(1, p),
                        depth_res,
                        &pyramid_info(pyramid_res[i]),
                    )
                    .unwrap();
            }
        }
        if out.two_phase() {
            self.culler
                .build_phase2(&mut fg, |p| PassOwner(0, p))
                .unwrap();
        }
        // Complete pyramids after the phase-2 draws: next frame's occlusion input.
        for (i, depth) in depths.iter().enumerate() {
            if let Some(depth) = depth {
                let depth_res = fg.import_texture(*depth, Import::READ);
                self.hiz
                    .declare_build(
                        &mut fg,
                        |p| PassOwner(1, p),
                        depth_res,
                        &pyramid_info(pyramid_res[i]),
                    )
                    .unwrap();
            }
        }

        let rows = out.view_count + out.phase2_view_count;
        let args_readback = self
            .device
            .create_buffer(&BufferDesc {
                label: "occlusion args readback",
                size: (rows * out.batch_count).max(1) as u64 * 20,
                usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
                pool: MemoryPool::BUFFERS,
            })
            .unwrap();
        let visible_readback = self
            .device
            .create_buffer(&BufferDesc {
                label: "occlusion visible readback",
                size: (rows * out.total).max(1) as u64 * 4,
                usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
                pool: MemoryPool::BUFFERS,
            })
            .unwrap();
        let bits_readback = self
            .device
            .create_buffer(&BufferDesc {
                label: "occlusion bits readback",
                size: bit_bytes(item_count, out.phase2_view_count),
                usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
                pool: MemoryPool::BUFFERS,
            })
            .unwrap();
        let args_res = fg.import_buffer(&args_readback, Import::TARGET);
        let visible_res = fg.import_buffer(&visible_readback, Import::TARGET);
        let bits_res = fg.import_buffer(&bits_readback, Import::TARGET);
        let mut copy = fg
            .transfer_pass("occlusion readback", PassOwner(2, 0))
            .buffer(out.args, BufferAccess::CopySrc)
            .buffer(out.visible, BufferAccess::CopySrc)
            .buffer(args_res, BufferAccess::CopyDst)
            .buffer(visible_res, BufferAccess::CopyDst)
            .buffer(bits_res, BufferAccess::CopyDst);
        if let Some(bits) = out.visibility {
            copy = copy.buffer(bits, BufferAccess::CopySrc);
        }
        copy.finish().unwrap();
        let readback = Readback {
            out,
            args: &args_readback,
            visible: &visible_readback,
            bits: &bits_readback,
        };
        let (submission, _) = fg
            .execute(&Runner {
                culler: &self.culler,
                hiz: &self.hiz,
                readback: &readback,
            })
            .unwrap();
        if let Some(submission) = submission {
            self.device.wait(&submission).unwrap();
        }
        assert_eq!(self.device.take_errors(), Vec::<String>::new());
        let args: Vec<[u32; 5]> = bytemuck::cast_slice(
            &self
                .device
                .read_buffer(&args_readback, 0, args_readback.size())
                .unwrap(),
        )
        .to_vec();
        let visible: Vec<u32> = bytemuck::cast_slice(
            &self
                .device
                .read_buffer(&visible_readback, 0, visible_readback.size())
                .unwrap(),
        )
        .to_vec();
        let bits: Vec<u32> = bytemuck::cast_slice(
            &self
                .device
                .read_buffer(&bits_readback, 0, bits_readback.size())
                .unwrap(),
        )
        .to_vec();
        let mut base = 0;
        let bases = self
            .batches
            .iter()
            .map(|batch| {
                let here = base;
                base += batch.capacity;
                here
            })
            .collect();
        FrameResult {
            out,
            args,
            visible,
            bits,
            bases,
        }
    }
}

#[test]
fn visibility_bits_persist_and_phase2_retests_newly_visible_items() {
    // Depth margins are wide: an occluder at 2 m (depth 0.05), a near object whose nearest
    // point is at 0.9 m (depth ≈0.111), and far objects at 10/20 m (depth ≈0.01/0.005).
    let occluding = vec![0.05; (WIDTH * HEIGHT) as usize];
    let items = vec![
        item(Vec3::new(0.0, 0.0, -1.0), 0.1, 0), // visible every frame
        item(Vec3::new(5.0, 0.0, -10.0), 0.5, 1), // occluded in frame 1, visible in frame 2
        item(Vec3::new(-5.0, 0.0, -20.0), 0.5, 2), // occluded in both frames
    ];
    let mut harness = Harness::new(
        "cull occlusion persistence",
        Mode::Realtime,
        items,
        &[occluding],
    );
    let depth_occluding = uniform_depth(&harness.device, 0.05);
    // Frame 2 removes the occluder only around item 1's screen position. Item 2's band stays
    // occluding, so the two persistent bits must diverge in phase 2.
    let depth_selective = x_band_depth(&harness.device, 16, 32, 0.05);
    let clip = projection();
    let views = [occlusion_view(clip, clip)];
    let frames = [identity_entry()];

    let first = harness.run_frame(&views, &frames, &[Some(&depth_occluding)], true, true);
    assert!(first.out.two_phase());
    assert_eq!(first.out.phase2_view_count, 1);
    assert_eq!(first.row_payloads(0), HashSet::from([0]), "frame 1 phase 1");
    assert_eq!(first.row_payloads(1), HashSet::new(), "frame 1 phase 2");
    assert_eq!(first.bit(0, 0, 3), 1);
    assert_eq!(first.bit(1, 0, 3), 0);
    assert_eq!(first.bit(2, 0, 3), 0);

    let second = harness.run_frame(&views, &frames, &[Some(&depth_selective)], true, true);
    assert_eq!(
        second.row_payloads(0),
        HashSet::from([0]),
        "the previously occluded item must be skipped in phase 1"
    );
    assert_eq!(
        second.row_payloads(1),
        HashSet::from([1]),
        "phase 2 must retest and draw the newly visible item"
    );
    assert_eq!(second.bit(0, 0, 3), 1);
    assert_eq!(second.bit(1, 0, 3), 1);
    assert_eq!(
        second.bit(2, 0, 3),
        0,
        "the still occluded item keeps bit 0"
    );
}

#[test]
fn camera_rotation_and_frame_motion_use_the_previous_transform_in_phase1() {
    // Frame 1 primes the item's bit as visible with an empty pyramid, then writes an occluding
    // band covering x texels 24..40 (the item's previous screen position). In frame 2 the
    // reference frame moves +3 m in x and the camera rotates +0.4 rad about y. Correct phase-1
    // occlusion reprojects through FrameEntry::previous and the previous clip matrix, still
    // landing in that band; using either current transform moves the projection outside it.
    let empty = vec![0.0; (WIDTH * HEIGHT) as usize];
    let items = vec![item(Vec3::new(0.0, 0.0, -10.0), 0.5, 0)];
    let mut harness = Harness::new(
        "cull occlusion reprojection",
        Mode::Realtime,
        items,
        &[empty],
    );
    let depth_band = x_band_depth(&harness.device, 24, 40, 0.05);
    let depth_empty = uniform_depth(&harness.device, 0.0);
    let clip = projection();

    let first_views = [occlusion_view(clip, clip)];
    let first_frames = [identity_entry()];
    let first = harness.run_frame(
        &first_views,
        &first_frames,
        &[Some(&depth_band)],
        true,
        true,
    );
    assert_eq!(first.row_payloads(0), HashSet::from([0]));
    assert_eq!(first.bit(0, 0, 1), 1);

    let rotation = glam::Quat::from_rotation_y(0.4);
    let current_clip = projection() * Mat4::from_quat(rotation.inverse());
    let previous_pose = Pose::new(DVec3::ZERO, glam::DQuat::IDENTITY);
    let current_pose = Pose::new(DVec3::new(3.0, 0.0, 0.0), glam::DQuat::IDENTITY);
    let previous_frame = FrameView::new(DVec3::ZERO, &previous_pose).unwrap();
    let current_frame = FrameView::new(DVec3::ZERO, &current_pose).unwrap();
    let second_frames = [FrameEntry::new(Some(current_frame), Some(previous_frame))];
    let second_views = [occlusion_view(current_clip, clip)];
    let second = harness.run_frame(
        &second_views,
        &second_frames,
        &[Some(&depth_empty)],
        true,
        true,
    );
    assert_eq!(
        second.row_payloads(0),
        HashSet::new(),
        "correct previous-transform reprojection is inside the occluding band"
    );
    assert_eq!(
        second.row_payloads(1),
        HashSet::from([0]),
        "the fresh empty pyramid makes the item newly visible in phase 2"
    );
    assert_eq!(second.bit(0, 0, 1), 1);
}

#[test]
fn spheres_intersecting_the_near_plane_are_never_occluded() {
    let occluding = vec![0.9; (WIDTH * HEIGHT) as usize];
    let items = vec![
        item(Vec3::new(0.0, 0.0, -0.11), 0.05, 0), // crosses the 0.1 m near plane
        item(Vec3::new(0.0, 0.0, -10.0), 0.5, 1),  // ordinary occluded control
    ];
    let mut harness = Harness::new(
        "cull occlusion near plane",
        Mode::Realtime,
        items,
        &[occluding],
    );
    let depth = uniform_depth(&harness.device, 0.9);
    let clip = projection();
    let views = [occlusion_view(clip, clip)];
    let frames = [identity_entry()];
    let result = harness.run_frame(&views, &frames, &[Some(&depth)], true, true);
    assert_eq!(
        result.row_payloads(0),
        HashSet::from([0]),
        "the near-plane sphere is untestable, hence visible"
    );
    assert_eq!(
        result.row_payloads(1),
        HashSet::new(),
        "the control remains occluded in both phases"
    );
    assert_eq!(result.bit(0, 0, 2), 1);
    assert_eq!(result.bit(1, 0, 2), 0);
}

#[test]
fn each_participant_view_binds_its_own_pyramid() {
    let occluding = vec![0.05; (WIDTH * HEIGHT) as usize];
    let empty = vec![0.0; (WIDTH * HEIGHT) as usize];
    let items = vec![item(Vec3::new(0.0, 0.0, -10.0), 0.5, 0)];
    let mut harness = Harness::new(
        "cull occlusion multiple views",
        Mode::Realtime,
        items,
        &[occluding, empty],
    );
    let clip = projection();
    // Deliberately permute the physical cull-view order against the dense participant indices:
    // row 0 is camera view 1/participant 1, row 1 camera view 0/participant 0.
    let views = [
        CullView::camera(1, clip).with_occlusion(1, clip),
        CullView::camera(0, clip).with_occlusion(0, clip),
    ];
    let frames = [identity_entry(), identity_entry()];
    // Frame 1 uses static pyramids: participant 0 occludes and ends with bit 0; participant 1
    // is empty and ends with bit 1.
    let first = harness.run_frame(&views, &frames, &[None, None], true, true);
    assert_eq!(
        first.row_payloads(0),
        HashSet::from([0]),
        "physical row 0 is participant 1's empty pyramid"
    );
    assert_eq!(
        first.row_payloads(1),
        HashSet::new(),
        "physical row 1 is participant 0's occluding pyramid"
    );
    assert_eq!(
        first.row_payloads(2),
        HashSet::new(),
        "participant 0 stays occluded in phase 2"
    );
    assert_eq!(
        first.row_payloads(3),
        HashSet::new(),
        "participant 1 already passed in phase 1"
    );
    assert_eq!(first.bit(0, 0, 1), 0);
    assert_eq!(first.bit(0, 1, 1), 1);

    // Frame 2 builds participant 0's pyramid empty. Its old bit is 0, so it must be absent from
    // its physical phase-1 row and appear in phase-2 row view_count + hiz (row 2). If bits were
    // indexed by the physical view row instead of hiz, it would wrongly pass in phase 1.
    let empty_depth = uniform_depth(&harness.device, 0.0);
    let second = harness.run_frame(&views, &frames, &[Some(&empty_depth), None], true, true);
    assert_eq!(second.row_payloads(0), HashSet::from([0]));
    assert_eq!(
        second.row_payloads(1),
        HashSet::new(),
        "participant 0's 0 bit skips phase 1"
    );
    assert_eq!(
        second.row_payloads(2),
        HashSet::from([0]),
        "phase-2 row 2 belongs to participant 0"
    );
    assert_eq!(
        second.row_payloads(3),
        HashSet::new(),
        "participant 1 already passed in phase 1"
    );
    assert_eq!(
        second.bit(0, 0, 1),
        1,
        "participant 0's phase-2 pass sets its bit"
    );
    assert_eq!(second.bit(0, 1, 1), 1);
}

#[test]
fn shadow_views_are_fully_culled_but_never_occluded() {
    let occluding = vec![0.05; (WIDTH * HEIGHT) as usize];
    let items = vec![item(Vec3::new(0.0, 0.0, -10.0), 0.5, 0)];
    let mut harness = Harness::new(
        "cull occlusion shadow views",
        Mode::Realtime,
        items,
        &[occluding],
    );
    let clip = projection();
    let views = [occlusion_view(clip, clip), CullView::shadow(0, clip)];
    let frames = [identity_entry()];
    let result = harness.run_frame(&views, &frames, &[None], true, true);
    assert_eq!(
        result.row_payloads(0),
        HashSet::new(),
        "the camera occludes the item"
    );
    assert_eq!(
        result.row_payloads(1),
        HashSet::from([0]),
        "the shadow cascade still receives a full frustum cull"
    );
    assert_eq!(
        result.row_payloads(2),
        HashSet::new(),
        "the camera has the only phase-2 row"
    );
}

#[test]
fn invalid_pyramids_fall_back_to_exact_single_phase_culling() {
    let occluding = vec![0.05; (WIDTH * HEIGHT) as usize];
    let items = vec![item(Vec3::new(0.0, 0.0, -10.0), 0.5, 0)];
    let mut harness = Harness::new(
        "cull occlusion invalid fallback",
        Mode::Realtime,
        items.clone(),
        &[occluding.clone()],
    );
    let clip = projection();
    let views = [occlusion_view(clip, clip)];
    let frames = [identity_entry()];
    let with_invalid = harness.run_frame(&views, &frames, &[None], false, true);
    assert!(!with_invalid.out.two_phase());
    assert_eq!(with_invalid.out.phase2_view_count, 0);
    assert_eq!(with_invalid.out.visibility, None);
    assert_eq!(
        with_invalid.row_payloads(0),
        HashSet::from([0]),
        "an invalid pyramid must never occlude"
    );

    let mut baseline = Harness::new(
        "cull occlusion invalid baseline",
        Mode::Realtime,
        items,
        &[occluding],
    );
    let baseline_result = baseline.run_frame(&views, &frames, &[None], true, false);
    assert_eq!(baseline_result.args, with_invalid.args);
    assert_eq!(
        baseline_result.row_payloads(0),
        with_invalid.row_payloads(0)
    );
}

#[test]
fn deterministic_mode_disables_occlusion_with_identical_lists() {
    let occluding = vec![0.05; (WIDTH * HEIGHT) as usize];
    let items = vec![item(Vec3::new(0.0, 0.0, -10.0), 0.5, 0)];
    let clip = projection();
    let views = [occlusion_view(clip, clip)];
    let frames = [identity_entry()];

    let mut occluded = Harness::new(
        "cull deterministic occlusion input",
        Mode::Deterministic,
        items.clone(),
        &[occluding.clone()],
    );
    let with_input = occluded.run_frame(&views, &frames, &[None], true, true);
    assert!(
        !with_input.out.two_phase(),
        "deterministic mode must be single-phase"
    );
    assert_eq!(with_input.row_payloads(0), HashSet::from([0]));
    let repeated = occluded.run_frame(&views, &frames, &[None], true, true);
    assert_eq!(
        with_input.args, repeated.args,
        "deterministic args repeat with occlusion input"
    );
    assert_eq!(
        with_input.visible, repeated.visible,
        "deterministic lists repeat with occlusion input"
    );

    let mut baseline = Harness::new(
        "cull deterministic baseline",
        Mode::Deterministic,
        items,
        &[occluding],
    );
    let without_input = baseline.run_frame(&views, &frames, &[None], true, false);
    assert_eq!(with_input.args, without_input.args);
    assert_eq!(with_input.visible, without_input.visible);
}

struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn f64(&mut self) -> f64 {
        (self.u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f64() as f32
    }
}

/// Zero depth except for overlapping occluding rectangles. The two nonzero depths are far
/// from every generated sphere's nearest depth, so exact CPU/GPU agreement is not a coincidence
/// of the conservative rounding margin.
fn block_depth_image(rng: &mut Rng, width: u32, height: u32, blocks: usize) -> Vec<f32> {
    let mut out = vec![0.0; (width * height) as usize];
    for _ in 0..blocks {
        let bw = 8 + (rng.u64() % 17) as u32;
        let bh = 8 + (rng.u64() % 15) as u32;
        let x0 = (rng.u64() % (width - bw) as u64) as u32;
        let y0 = (rng.u64() % (height - bh) as u64) as u32;
        let value = if rng.u64() & 1 == 0 { 0.01 } else { 0.02 };
        for y in y0..(y0 + bh) {
            for x in x0..(x0 + bw) {
                out[(y * width + x) as usize] = value;
            }
        }
    }
    out
}

#[test]
fn randomized_odd_pyramid_two_phase_output_matches_the_cpu_reference() {
    // 65×63 exercises the non-power-of-two mip dimension ratios in the occlusion footprint.
    // Positions stay well inside the frustum and depths are widely separated; what is tested is
    // projective sphere coverage, odd-mip scaling, phase flow and bit persistence, not rounding.
    let (width, height) = (65, 63);
    let mut rng = Rng(41);
    let initial_image = block_depth_image(&mut rng, width, height, 12);
    let depth1_image = block_depth_image(&mut rng, width, height, 12);
    let depth2_image = block_depth_image(&mut rng, width, height, 12);
    let initial_mips = reduce_pyramid(width, height, &initial_image);
    let depth1_mips = reduce_pyramid(width, height, &depth1_image);
    let depth2_mips = reduce_pyramid(width, height, &depth2_image);

    let mut items = Vec::new();
    for i in 0..160u32 {
        let z = [4.0, 8.0, 12.0, 18.0, 24.0][(rng.u64() % 5) as usize];
        let x = rng.range(-0.35, 0.35) * z;
        let y = rng.range(-0.35, 0.35) * z;
        let radius = if rng.u64() & 1 == 0 { 0.25 } else { 0.5 };
        items.push(item(Vec3::new(x, y, -z), radius, i));
    }
    let mut harness = Harness::new_sized(
        "cull occlusion randomized odd",
        Mode::Realtime,
        items.clone(),
        &[initial_image],
        width,
        height,
    );
    let depth1 = depth_texture(&harness.device, width, height, &depth1_image);
    let depth2 = depth_texture(&harness.device, width, height, &depth2_image);
    let clip = render_core::reversed_infinite_perspective(
        std::f32::consts::FRAC_PI_2,
        width as f32 / height as f32,
        NEAR,
    );
    let views = [occlusion_view(clip, clip)];
    let frames = [identity_entry()];
    let mut bits = vec![false; items.len()];

    let want1 = reference_two_phase(
        &items,
        &views[0],
        &frames[0],
        width,
        height,
        &initial_mips,
        &depth1_mips,
        &mut bits,
        false,
    );
    let got1 = harness.run_frame(&views, &frames, &[Some(&depth1)], true, true);
    assert_eq!(got1.row_payloads(0), want1.phase1, "frame 1 phase 1");
    assert_eq!(got1.row_payloads(1), want1.phase2, "frame 1 phase 2");
    for (i, &want) in bits.iter().enumerate() {
        assert_eq!(
            got1.bit(i as u32, 0, items.len() as u32) != 0,
            want,
            "frame 1 bit {i}"
        );
    }

    let want2 = reference_two_phase(
        &items,
        &views[0],
        &frames[0],
        width,
        height,
        &depth1_mips,
        &depth2_mips,
        &mut bits,
        true,
    );
    let got2 = harness.run_frame(&views, &frames, &[Some(&depth2)], true, true);
    assert_eq!(got2.row_payloads(0), want2.phase1, "frame 2 phase 1");
    assert_eq!(got2.row_payloads(1), want2.phase2, "frame 2 phase 2");
    for (i, &want) in bits.iter().enumerate() {
        assert_eq!(
            got2.bit(i as u32, 0, items.len() as u32) != 0,
            want,
            "frame 2 bit {i}"
        );
    }
    eprintln!(
        "random odd occlusion: frame1 {} + {}, frame2 {} + {} of {} items",
        want1.phase1.len(),
        want1.phase2.len(),
        want2.phase1.len(),
        want2.phase2.len(),
        items.len()
    );
    assert!(
        want1.phase1.len() + want1.phase2.len() > 20,
        "the randomized scene should draw a meaningful number"
    );
    assert!(want2.phase1.len() + want2.phase2.len() > 20);
}

#[test]
fn growing_past_the_rounded_bit_capacity_invalidates_the_bits_safely() {
    // 32 items × 1 participant exactly fill one power-of-two-sized word capacity; item 33
    // recreates the buffer. The new buffer is invalid, so even an item whose old bit was 0 is
    // tested in phase 1 again instead of being deferred to phase 2.
    let occluding = vec![0.05; (WIDTH * HEIGHT) as usize];
    let mut items = vec![item(Vec3::new(0.0, 0.0, -10.0), 0.5, 0)];
    for i in 1..33u32 {
        items.push(item(Vec3::new(0.01 * i as f32, 0.0, -1.0), 0.05, i));
    }
    let mut harness = Harness::new(
        "cull occlusion bit growth",
        Mode::Realtime,
        items,
        &[occluding],
    );
    let depth_occluding = uniform_depth(&harness.device, 0.05);
    let depth_empty = uniform_depth(&harness.device, 0.0);
    let clip = projection();
    let views = [occlusion_view(clip, clip)];
    let frames = [identity_entry()];

    let first = harness.run_frame_count(&views, &frames, &[Some(&depth_occluding)], true, true, 32);
    assert_eq!(first.bit(0, 0, 32), 0, "item 0 starts occluded");
    let second = harness.run_frame_count(&views, &frames, &[Some(&depth_empty)], true, true, 32);
    assert!(
        !second.row_payloads(0).contains(&0),
        "with valid bits item 0 is skipped in phase 1"
    );
    assert!(
        second.row_payloads(1).contains(&0),
        "and first appears in phase 2"
    );

    let third = harness.run_frame_count(&views, &frames, &[Some(&depth_empty)], true, true, 33);
    assert!(
        third.row_payloads(0).contains(&0),
        "the recreated invalid bit buffer treats item 0 as visible in phase 1"
    );
    assert!(
        !third.row_payloads(1).contains(&0),
        "it no longer needs the phase-2 retest"
    );
    let all: HashSet<u32> = (0..33).collect();
    assert_eq!(third.row_payloads(0), all);
    assert_eq!(third.row_payloads(1), HashSet::new());
}

#[test]
fn projections_outside_the_previous_pyramid_are_untestable_and_visible() {
    // The rotated current camera brings the left-side target into view. Last frame's matrix
    // places it wholly outside the pyramid, so there is no occlusion evidence against it even
    // though the synthetic pyramid is a full-screen occluder. The centre control proves the
    // pyramid really is occluding.
    let occluding = vec![0.05; (WIDTH * HEIGHT) as usize];
    let items = vec![
        item(Vec3::new(-13.0, 0.0, -10.0), 0.5, 0),
        item(Vec3::new(0.0, 0.0, -10.0), 0.5, 1),
    ];
    let mut harness = Harness::new(
        "cull occlusion outside pyramid",
        Mode::Realtime,
        items,
        &[occluding],
    );
    let depth = uniform_depth(&harness.device, 0.05);
    let rotation = glam::Quat::from_rotation_y(0.4);
    let current_clip = projection() * Mat4::from_quat(rotation.inverse());
    let previous_clip = projection();
    let views = [occlusion_view(current_clip, previous_clip)];
    let frames = [identity_entry()];
    let result = harness.run_frame(&views, &frames, &[Some(&depth)], true, true);
    assert!(
        result.row_payloads(0).contains(&0),
        "outside last frame's pyramid means visible"
    );
    assert!(
        !result.row_payloads(0).contains(&1),
        "the centre control is occluded"
    );
    assert_eq!(
        result.row_payloads(1),
        HashSet::new(),
        "the control stays occluded in phase 2"
    );
    assert_eq!(result.bit(0, 0, 2), 1);
    assert_eq!(result.bit(1, 0, 2), 0);
}

#[test]
fn phase2_lists_keep_batch_boundaries_and_slots() {
    let occluding = vec![0.05; (WIDTH * HEIGHT) as usize];
    let items = vec![
        item_in_batch(Vec3::new(-2.0, 0.0, -10.0), 0.5, 0, 0, 0),
        item_in_batch(Vec3::new(-0.5, 0.0, -1.0), 0.05, 1, 0, 1),
        item_in_batch(Vec3::new(2.0, 0.0, -10.0), 0.5, 2, 1, 0),
        item_in_batch(Vec3::new(0.5, 0.0, -1.0), 0.05, 3, 1, 1),
    ];
    let batches = vec![
        Batch {
            index_count: 36,
            capacity: 2,
            ..Default::default()
        },
        Batch {
            index_count: 42,
            first_index: 36,
            capacity: 2,
            ..Default::default()
        },
    ];
    let mut harness = Harness::new_sized_batches(
        "cull occlusion batches",
        Mode::Realtime,
        items,
        &[occluding],
        WIDTH,
        HEIGHT,
        Some(batches),
    );
    let depth_occluding = uniform_depth(&harness.device, 0.05);
    let depth_empty = uniform_depth(&harness.device, 0.0);
    let clip = projection();
    let views = [occlusion_view(clip, clip)];
    let frames = [identity_entry()];

    let first = harness.run_frame(&views, &frames, &[Some(&depth_occluding)], true, true);
    assert_eq!(first.batch_payloads(0, 0), HashSet::from([1]));
    assert_eq!(first.batch_payloads(0, 1), HashSet::from([3]));
    assert_eq!(first.row_payloads(1), HashSet::new());

    let second = harness.run_frame(&views, &frames, &[Some(&depth_empty)], true, true);
    assert_eq!(second.batch_payloads(0, 0), HashSet::from([1]));
    assert_eq!(second.batch_payloads(0, 1), HashSet::from([3]));
    assert_eq!(
        second.batch_payloads(1, 0),
        HashSet::from([0]),
        "batch 0's newly visible item is in batch 0's phase-2 list"
    );
    assert_eq!(
        second.batch_payloads(1, 1),
        HashSet::from([2]),
        "batch 1's newly visible item is in batch 1's phase-2 list"
    );
}

#[test]
fn content_motion_false_rejection_is_corrected_in_phase2() {
    // Occlusion reprojection uses the item's current centre with last frame's frame transform:
    // motion of content inside its frame is inherently approximate. Here the item moves from
    // x=5 (outside last frame's occluding band) to x=0 (inside it). Phase 1 must reject it,
    // and the fresh empty pyramid must correct that rejection in phase 2.
    let empty = vec![0.0; (WIDTH * HEIGHT) as usize];
    let mut moving = item(Vec3::new(5.0, 0.0, -10.0), 0.5, 0);
    let items = vec![moving];
    let mut harness = Harness::new(
        "cull occlusion content motion",
        Mode::Realtime,
        items,
        &[empty],
    );
    let depth_band = x_band_depth(&harness.device, 24, 40, 0.05);
    let depth_empty = uniform_depth(&harness.device, 0.0);
    let clip = projection();
    let views = [occlusion_view(clip, clip)];
    let frames = [identity_entry()];

    let first = harness.run_frame(&views, &frames, &[Some(&depth_band)], true, true);
    assert_eq!(first.row_payloads(0), HashSet::from([0]));
    assert_eq!(first.bit(0, 0, 1), 1);

    moving.center = GpuPos::from_f64(glam::DVec3::new(0.0, 0.0, -10.0)).unwrap();
    harness
        .device
        .write_buffer(&harness.item_buffer, 0, bytemuck::bytes_of(&moving));
    let second = harness.run_frame(&views, &frames, &[Some(&depth_empty)], true, true);
    assert_eq!(
        second.row_payloads(0),
        HashSet::new(),
        "the approximate previous position is falsely rejected"
    );
    assert_eq!(
        second.row_payloads(1),
        HashSet::from([0]),
        "phase 2 corrects the false rejection"
    );
    assert_eq!(second.bit(0, 0, 1), 1);
}

#[test]
fn malformed_occlusion_inputs_are_rejected_before_any_pass_is_declared() {
    let empty = vec![0.0; (WIDTH * HEIGHT) as usize];
    let items = vec![item(Vec3::new(0.0, 0.0, -10.0), 0.5, 0)];
    let empty_second = empty.clone();
    let mut harness = Harness::new(
        "cull occlusion input validation",
        Mode::Realtime,
        items,
        &[empty, empty_second],
    );
    let clip = projection();
    let frames = [identity_entry(), identity_entry()];

    let build_error =
        |harness: &mut Harness, views: &[CullView], pyramid_count: usize, share_pyramid: bool| {
            let mut fg = harness.graph.begin();
            let items_res = fg.import_buffer(&harness.item_buffer, Import::READ);
            let pyramid_res: Vec<_> = harness
                .pyramids
                .iter()
                .map(|pyramid| fg.import_texture(pyramid, Import::READ_WRITE))
                .collect();
            let cull_pyramids: Vec<_> = (0..pyramid_count)
                .map(|i| CullPyramid {
                    texture: if share_pyramid {
                        pyramid_res[0]
                    } else {
                        pyramid_res[i.min(pyramid_res.len() - 1)]
                    },
                    valid: true,
                })
                .collect();
            let frame = CullFrame {
                items: items_res,
                item_count: 1,
                views,
                frames: &frames,
                frame_count: 1,
                batches: &harness.batches,
            };
            let occlusion = CullOcclusion {
                pyramids: &cull_pyramids,
            };
            harness
                .culler
                .build_phase1(&mut fg, |p| PassOwner(0, p), &frame, &occlusion)
                .err()
                .map(|e| e.to_string())
        };

    let missing = [CullView::camera(0, clip)];
    assert!(
        build_error(&mut harness, &missing, 1, false)
            .unwrap()
            .contains("no occlusion pyramid")
    );
    let duplicate = [
        CullView::camera(0, clip).with_occlusion(0, clip),
        CullView::camera(1, clip).with_occlusion(0, clip),
    ];
    assert!(
        build_error(&mut harness, &duplicate, 1, false)
            .unwrap()
            .contains("used by two")
    );
    let shared_texture = [
        CullView::camera(0, clip).with_occlusion(0, clip),
        CullView::camera(1, clip).with_occlusion(1, clip),
    ];
    assert!(
        build_error(&mut harness, &shared_texture, 2, true)
            .unwrap()
            .contains("pyramid texture is used by two")
    );
    let out_of_range = [CullView::camera(0, clip).with_occlusion(1, clip)];
    assert!(
        build_error(&mut harness, &out_of_range, 1, false)
            .unwrap()
            .contains("outside")
    );
    let unused = [CullView::camera(0, clip).with_occlusion(0, clip)];
    assert!(
        build_error(&mut harness, &unused, 2, false)
            .unwrap()
            .contains("but only")
    );
    let mut shadow = CullView::shadow(0, clip);
    shadow.hiz = 0;
    let bad_shadow = [shadow];
    assert!(
        build_error(&mut harness, &bad_shadow, 1, false)
            .unwrap()
            .contains("shadow")
    );
}

#[test]
fn a_previously_visible_item_that_becomes_occluded_is_absent_and_ends_bit0() {
    // Prime bit 1 with an empty previous pyramid while writing an occluding pyramid for the
    // next frame. Frame 2 is then the exact required case: old bit set, occluded in phase 1,
    // retested against still-occluding current depth, absent everywhere, final bit 0.
    let empty = vec![0.0; (WIDTH * HEIGHT) as usize];
    let items = vec![item(Vec3::new(0.0, 0.0, -10.0), 0.5, 0)];
    let mut harness = Harness::new(
        "cull occlusion newly occluded",
        Mode::Realtime,
        items,
        &[empty],
    );
    let depth = uniform_depth(&harness.device, 0.05);
    let clip = projection();
    let views = [occlusion_view(clip, clip)];
    let frames = [identity_entry()];

    let first = harness.run_frame(&views, &frames, &[Some(&depth)], true, true);
    assert_eq!(first.row_payloads(0), HashSet::from([0]));
    assert_eq!(first.bit(0, 0, 1), 1);

    let second = harness.run_frame(&views, &frames, &[Some(&depth)], true, true);
    assert_eq!(
        second.row_payloads(0),
        HashSet::new(),
        "the set bit only makes the item phase-1 eligible; it is still occluded"
    );
    assert_eq!(
        second.row_payloads(1),
        HashSet::new(),
        "the current pyramid keeps it occluded in phase 2"
    );
    assert_eq!(second.bit(0, 0, 1), 0);
}
