//! The first-light renderer, ported onto `render-core` (decision 0005).
//!
//! The planet is a [`PlanetFeature`]: a `RenderFeature` like any game's, with its pipelines
//! made in `register`, its view data written in `prepare`, one render pass per view declared in
//! the graph (with a pooled transient depth buffer), and the draw recorded in `execute`.
//! [`Renderer`] is the lab's host: it owns a `render_core::Renderer`, the planet's space and
//! the views, and keeps the lab's old API so the app and tests read as before.
//!
//! Precision (F2, decision 0004): chunk origins are `GpuPos` values uploaded once, stored in
//! the planet's space; each view gets that space's `FrameView` from `render-core`. The vertex
//! shader turns positions into render space itself, so the CPU does no per-chunk work per view.

use std::collections::HashMap;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use determinism::{Seed, SimTime};
use glam::DVec3;
use gpu::{
    Binding, BindingKind, BindingLayoutDesc, BindingSet, Buffer, BufferDesc, BufferUsage, ColorTarget, Compare, Cull, DepthState, Device,
    DeviceDesc, Features, Format, IndexFormat, MemoryPool, Primitive, RenderPipeline, RenderPipelineDesc, ShaderDesc, StepMode, Texture,
    TextureDesc, TextureUsage, Topology, VertexAttribute, VertexFormat, VertexLayout,
};
use graph::{Attach, FrameGraph, PassContext, TextureInfo};
use precision::{FrameView, Pose};
use render_core::{
    BuildContext, FeatureError, FeatureId, Phase, Placement, PrepareContext, Projection, RegisterContext, RenderFeature, SpaceDesc, SpaceId,
    SpaceMotion, Target, ViewId,
};

use crate::camera::Camera;
use crate::mesh::{Chunk, PlanetMesh, Vertex};

const MAX_VIEWS: usize = 16;
const DEPTH_FORMAT: Format = Format::Depth32Float;

/// The device first-light needs: `gpu`'s defaults plus immediates (the per-draw view index).
pub fn create_device() -> Result<Device, String> {
    Device::new(&DeviceDesc { label: "first-light".into(), required: Features::IMMEDIATES, ..Default::default() }).map_err(|e| e.to_string())
}

/// Sun position from an explicit time: no wall clock anywhere in rendering.
///
/// Lab model: time is seconds since 00:00 "UTC" on the vernal equinox. The sub-solar point
/// moves west once per solar day (noon at longitude 0 at 12:00) and its latitude follows the
/// axial tilt over the year. No orbital eccentricity or equation of time.
#[derive(Clone, Copy, Debug)]
pub struct SunModel {
    pub solar_day_s: f64,
    pub year_s: f64,
    pub tilt_rad: f64,
}

impl SunModel {
    pub fn earth_like() -> Self {
        Self { solar_day_s: 86_400.0, year_s: 365.25 * 86_400.0, tilt_rad: 23.44f64.to_radians() }
    }

    /// Unit direction to the sun in body-fixed space at `time` seconds.
    pub fn direction(&self, time: f64) -> DVec3 {
        let lon = -std::f64::consts::TAU * (time / self.solar_day_s - 0.5);
        let dec = self.tilt_rad * (std::f64::consts::TAU * time / self.year_s).sin();
        crate::heightmap::lat_lon_to_dir(dec, lon)
    }
}

/// Look settings that aren't part of the world (lab only).
#[derive(Clone, Copy, Debug)]
pub struct Look {
    pub exaggeration: f32,
    pub exposure: f32,
    pub sun_scale: f32,
    pub ambient: f32,
}

impl Default for Look {
    fn default() -> Self {
        Self { exaggeration: 1.0, exposure: 1.0, sun_scale: 1.6, ambient: 0.01 }
    }
}

/// How vertex positions reach render space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PositionMode {
    /// Exact: chunk `GpuPos` plus the vertex's i32 offset, converted once (decision 0004).
    #[default]
    Exact,
    /// Pre-F2, for comparison only: the chunk origin converted to render space, plus an f32
    /// offset. Neighbouring chunks round shared edges differently.
    LegacyF32,
}

/// One entry of the view array (group 1, binding 0), indexed by the view index immediate.
/// Same layout as `View` in planet.wgsl (192 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewData {
    view_proj: [[f32; 4]; 4],
    sun: [f32; 4],
    params: [f32; 4],
    index: [u32; 4],
    /// The camera in the planet's space.
    frame: FrameView,
}

/// GPU objects, rebuilt by `register` (also after device loss).
struct PlanetGpu {
    pipelines: HashMap<(Format, PositionMode), RenderPipeline>,
    vertex_buffer: Buffer,
    /// `PlanetMesh::legacy_locals`, bound only for `PositionMode::LegacyF32`.
    legacy_buffer: Buffer,
    index_buffer: Buffer,
    views_buffer: Buffer,
    set: BindingSet,
}

/// The planet as a render feature.
pub struct PlanetFeature {
    mesh: Arc<PlanetMesh>,
    formats: Vec<Format>,
    /// The space the planet's mesh is stored in.
    pub space: SpaceId,
    pub sun: SunModel,
    pub look: Look,
    /// How vertex positions reach render space (both modes are prewarmed).
    pub positions: PositionMode,
    /// Draw the skirts under chunk edges (on by default; off to expose cracks).
    pub skirts: bool,
    /// Background colour (linear RGBA).
    pub clear: [f64; 4],
    gpu: Option<PlanetGpu>,
    views_scratch: Vec<ViewData>,
    /// Per declared pass (one per view): the target's format.
    pass_formats: Vec<Format>,
}

impl PlanetFeature {
    /// A planet drawn from `mesh`, stored in `space`, with a pipeline prewarmed for every
    /// colour format in `formats`.
    pub fn new(mesh: Arc<PlanetMesh>, space: SpaceId, formats: &[Format]) -> Self {
        PlanetFeature {
            mesh,
            formats: formats.to_vec(),
            space,
            sun: SunModel::earth_like(),
            look: Look::default(),
            positions: PositionMode::default(),
            skirts: true,
            clear: [0.0, 0.0, 0.0, 1.0],
            gpu: None,
            views_scratch: Vec::with_capacity(MAX_VIEWS),
            pass_formats: Vec::with_capacity(MAX_VIEWS),
        }
    }

    fn create(device: &Device, mesh: &PlanetMesh, formats: &[Format]) -> gpu::Result<PlanetGpu> {
        // The precision library is appended, so line numbers in errors stay planet.wgsl's.
        let source = format!("{}\n{}", include_str!("planet.wgsl"), precision::WGSL);
        let shader = device.create_shader(&ShaderDesc { label: "planet", source: &source })?;
        let layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "planet views",
            entries: &[BindingKind::Storage { read_only: true }, BindingKind::Storage { read_only: true }],
        })?;
        let attributes = [
            VertexAttribute { location: 0, format: VertexFormat::Sint32x3, offset: std::mem::offset_of!(Vertex, local) as u64 },
            VertexAttribute { location: 1, format: VertexFormat::Float32, offset: std::mem::offset_of!(Vertex, height) as u64 },
            VertexAttribute { location: 2, format: VertexFormat::Float32x3, offset: std::mem::offset_of!(Vertex, dir) as u64 },
            VertexAttribute { location: 3, format: VertexFormat::Uint32, offset: std::mem::offset_of!(Vertex, chunk) as u64 },
            VertexAttribute { location: 4, format: VertexFormat::Float32x3, offset: std::mem::offset_of!(Vertex, grad) as u64 },
            VertexAttribute { location: 5, format: VertexFormat::Float32, offset: std::mem::offset_of!(Vertex, skirt) as u64 },
        ];
        let legacy_attributes = [VertexAttribute { location: 6, format: VertexFormat::Float32x3, offset: 0 }];
        // Slot 0: the mesh. Slot 1: the legacy f32 offsets, for the comparison pipeline only.
        let streams = [
            VertexLayout { stride: std::mem::size_of::<Vertex>() as u64, step: StepMode::Vertex, attributes: &attributes },
            VertexLayout { stride: 12, step: StepMode::Vertex, attributes: &legacy_attributes },
        ];
        let mut pipelines = HashMap::new();
        for (&format, mode) in formats.iter().flat_map(|f| [(f, PositionMode::Exact), (f, PositionMode::LegacyF32)]) {
            let pipeline = device.create_render_pipeline(&RenderPipelineDesc {
                label: "planet",
                shader: &shader,
                vertex_entry: match mode {
                    PositionMode::Exact => "vs_main",
                    PositionMode::LegacyF32 => "vs_legacy",
                },
                fragment_entry: Some("fs_main"),
                vertex_buffers: match mode {
                    PositionMode::Exact => &streams[..1],
                    PositionMode::LegacyF32 => &streams[..],
                },
                targets: &[ColorTarget { format, blend: gpu::Blend::Replace }],
                // Reversed-Z: near = 1, infinitely far = 0.
                depth: Some(DepthState { format: DEPTH_FORMAT, write: true, compare: Compare::Greater }),
                primitive: Primitive { topology: Topology::TriangleList, cull: Cull::Back, front_ccw: true },
                sets: &[&layout],
                immediate_size: 4,
            })?;
            pipelines.insert((format, mode), pipeline);
        }

        let vertex_buffer = device.create_buffer_init(
            &BufferDesc { label: "planet vertices", size: 0, usage: BufferUsage::VERTEX, pool: MemoryPool::BUFFERS },
            bytemuck::cast_slice(&mesh.vertices),
        )?;
        let legacy_buffer = device.create_buffer_init(
            &BufferDesc { label: "planet legacy f32 locals", size: 0, usage: BufferUsage::VERTEX, pool: MemoryPool::BUFFERS },
            bytemuck::cast_slice(&mesh.legacy_locals),
        )?;
        let index_buffer = device.create_buffer_init(
            &BufferDesc { label: "planet indices", size: 0, usage: BufferUsage::INDEX, pool: MemoryPool::BUFFERS },
            bytemuck::cast_slice(&mesh.indices),
        )?;
        // Chunk origins never change: uploaded once.
        let chunks_buffer = device.create_buffer_init(
            &BufferDesc { label: "chunk origins", size: 0, usage: BufferUsage::STORAGE, pool: MemoryPool::BUFFERS },
            bytemuck::cast_slice::<Chunk, u8>(&mesh.chunks),
        )?;
        let views_buffer = device.create_buffer(&BufferDesc {
            label: "views",
            size: (MAX_VIEWS * std::mem::size_of::<ViewData>()) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })?;
        let set = device.create_binding_set(&layout, &[Binding::Buffer(&views_buffer), Binding::Buffer(&chunks_buffer)])?;
        Ok(PlanetGpu { pipelines, vertex_buffer, legacy_buffer, index_buffer, views_buffer, set })
    }
}

impl RenderFeature for PlanetFeature {
    fn name(&self) -> &'static str {
        "first-light planet"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        self.gpu = None; // drop the old device's objects first
        self.gpu = Some(Self::create(ctx.device, &self.mesh, &self.formats)?);
        // A lab shortcut (decision 0008 §5): shades in display units straight into the host
        // target, so it is an output-phase feature and doesn't compose with post-processing.
        ctx.build_in(&[Phase::Output]);
        Ok(())
    }

    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), FeatureError> {
        let gpu = self.gpu.as_ref().ok_or("not registered")?;
        if ctx.views.len() > MAX_VIEWS {
            return Err(format!("at most {MAX_VIEWS} views per frame in the lab renderer").into());
        }
        let sun_dir = self.sun.direction(ctx.frame.time.seconds()).as_vec3();
        // One FrameView per view: the only per-view position work on the CPU.
        self.views_scratch.clear();
        for (i, view) in ctx.views.iter().enumerate() {
            let frame = ctx.frame_view(i, self.space).ok_or("the planet's space is not in this view's world")?;
            self.views_scratch.push(ViewData {
                view_proj: view.view_projection.to_cols_array_2d(),
                sun: [sun_dir.x, sun_dir.y, sun_dir.z, self.look.exposure],
                params: [self.look.exaggeration, self.mesh.radius as f32, self.look.sun_scale, self.look.ambient],
                index: [i as u32, 0, 0, 0],
                frame,
            });
        }
        ctx.device.write_buffer(&gpu.views_buffer, 0, bytemuck::cast_slice(&self.views_scratch));
        Ok(())
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        let gpu = self.gpu.as_ref().ok_or("not registered")?;
        self.pass_formats.clear();
        for (i, (view, &target)) in ctx.views.iter().zip(ctx.targets).enumerate() {
            // Depth is a whole-target attachment beside the target, so the lab planet draws
            // whole targets. Split screen needs per-view targets composited into the shared one
            // (the HDR path in F11 works that way).
            if !view.viewport.covers(view.target_size) {
                return Err("the lab planet draws whole targets only (no viewports)".into());
            }
            if !gpu.pipelines.contains_key(&(view.format, self.positions)) {
                return Err(format!("no pipeline was prewarmed for {:?}", view.format).into());
            }
            let depth = graph.create_texture(TextureInfo::d2("planet depth", view.size.0, view.size.1, DEPTH_FORMAT));
            graph.render_pass("planet view", ctx.owner(i as u32)).color(target, Attach::Clear(self.clear)).depth(depth, Attach::Clear(0.0)).finish()?;
            self.pass_formats.push(view.format);
        }
        Ok(())
    }

    fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let gpu = self.gpu.as_ref().ok_or("not registered")?;
        let format = *self.pass_formats.get(pass as usize).ok_or("unknown pass")?;
        let pipeline = gpu.pipelines.get(&(format, self.positions)).ok_or("no pipeline")?;
        let rp = ctx.render()?;
        rp.set_pipeline(pipeline);
        rp.set_binding_set(1, &gpu.set);
        rp.set_immediates(0, bytemuck::bytes_of(&pass));
        rp.set_vertex_buffer(0, &gpu.vertex_buffer, 0);
        if self.positions == PositionMode::LegacyF32 {
            rp.set_vertex_buffer(1, &gpu.legacy_buffer, 0);
        }
        rp.set_index_buffer(&gpu.index_buffer, 0, IndexFormat::U32);
        let count = if self.skirts { self.mesh.indices.len() as u32 } else { self.mesh.surface_index_count };
        rp.draw_indexed(0..count, 0, 0..1);
        Ok(())
    }
}

/// One view of the world: a camera and where its pixels go (format and size come from the
/// target).
pub struct ViewDesc<'a> {
    pub camera: Camera,
    pub target: Target<'a>,
}

/// One frame: a batch of views at an explicit time.
pub struct FrameDesc<'a> {
    pub time: f64,
    pub views: &'a [ViewDesc<'a>],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    /// GPU time of the most recent frame whose time has come back (usually a frame or two
    /// old). `None` until one has, or when the device does no timing (`gpu::TimerStatus`).
    pub gpu_ms: Option<f64>,
    /// CPU time spent inside `render`.
    pub cpu_ms: f64,
}

/// The lab's host: a `render_core::Renderer` with the planet feature, the planet's space and
/// the views. Settings set here are handed to the feature at the start of each frame.
pub struct Renderer {
    pub device: Device,
    core: render_core::Renderer,
    planet: FeatureId<PlanetFeature>,
    space: SpaceId,
    views: Vec<ViewId>,
    radius: f64,
    pub sun: SunModel,
    pub look: Look,
    /// How vertex positions reach render space (both modes are prewarmed).
    pub positions: PositionMode,
    /// Draw the skirts under chunk edges (on by default; off to expose cracks).
    pub skirts: bool,
    /// Background colour (linear RGBA).
    pub clear: [f64; 4],
}

impl Renderer {
    /// Creates the renderer and compiles a pipeline for every colour format in `formats`.
    /// Pipelines are never created later (the prewarm rule, in miniature).
    pub fn new(device: Device, mesh: Arc<PlanetMesh>, formats: &[Format]) -> Result<Self, String> {
        let mut core = render_core::Renderer::new(&device, render_core::RendererDesc::default()).map_err(|e| e.to_string())?;
        // The lab planet doesn't rotate (the sun moves instead), so its space is a fixed root.
        let space = core.queue().create_space(SpaceDesc { label: "planet".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
        let radius = mesh.radius;
        let planet = core.add_feature(PlanetFeature::new(mesh, space, formats)).map_err(|e| e.to_string())?;
        Ok(Renderer {
            device,
            core,
            planet,
            space,
            views: Vec::new(),
            radius,
            sun: SunModel::earth_like(),
            look: Look::default(),
            positions: PositionMode::default(),
            skirts: true,
            clear: [0.0, 0.0, 0.0, 1.0],
        })
    }

    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// The `render-core` renderer underneath.
    pub fn core(&mut self) -> &mut render_core::Renderer {
        &mut self.core
    }

    /// The near plane the lab uses: 2 % of the altitude, within [5 cm, 50 km].
    fn core_camera(&self, camera: &Camera) -> render_core::Camera {
        let altitude = (camera.position.length() - self.radius).max(1.0);
        let near = (altitude * 0.02).clamp(0.05, 50_000.0) as f32;
        render_core::Camera {
            placement: Placement { space: self.space, position: camera.position, rotation: camera.orientation },
            projection: Projection::Perspective { fov_y: camera.fov_y, near },
            ev100: 0.0, // the lab shades in display units and applies `look.exposure` itself
        }
    }

    /// Renders a batch of views at `frame.time`. Returns timings (GPU time lags a few frames).
    pub fn render(&mut self, frame: &FrameDesc) -> Result<FrameStats, String> {
        while self.views.len() < frame.views.len() {
            self.views.push(self.core.queue().create_view());
        }
        let planet = self.core.feature_mut(self.planet).ok_or("planet feature missing")?;
        planet.sun = self.sun;
        planet.look = self.look;
        planet.positions = self.positions;
        planet.skirts = self.skirts;
        planet.clear = self.clear;
        let views: Vec<render_core::ViewDesc> = frame
            .views
            .iter()
            .zip(&self.views)
            .map(|(v, &view)| render_core::ViewDesc { view, camera: self.core_camera(&v.camera), target: v.target, viewport: None, layers: !0 })
            .collect();
        let report = self
            .core
            .render(&render_core::FrameDesc { time: SimTime(frame.time), seed: Seed(0), views: &views })
            .map_err(|e| e.to_string())?;
        let errors = self.core.take_gpu_errors();
        if !errors.is_empty() {
            return Err(errors.join("\n"));
        }
        Ok(FrameStats { gpu_ms: report.gpu.map(|(_, ms)| ms), cpu_ms: report.cpu.total })
    }

    /// GPU time of the most recent frame, once it has come back (None until then).
    pub fn last_frame_gpu_ms(&self) -> Option<f64> {
        let frame = self.core.frame();
        self.core.gpu_time(frame)
    }

    /// Blocks until the GPU has finished all submitted work, then returns the GPU time of the
    /// most recent frame. For benchmarks and tests; interactive code should never wait.
    pub fn finish(&mut self) -> Result<Option<f64>, String> {
        self.core.wait_idle().map_err(|e| e.to_string())?;
        Ok(self.last_frame_gpu_ms())
    }

    /// Renders one view offscreen and reads it back as RGBA8 (sRGB).
    pub fn render_to_image(&mut self, camera: Camera, time: f64, width: u32, height: u32) -> Result<image::RgbaImage, String> {
        let texture = self
            .device
            .create_texture(&TextureDesc::d2(
                "offscreen",
                width,
                height,
                Format::Rgba8UnormSrgb,
                TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
                MemoryPool::TARGETS,
            ))
            .map_err(|e| e.to_string())?;
        self.render(&FrameDesc { time, views: &[ViewDesc { camera, target: Target::Texture(&texture) }] })?;
        self.read_rgba8(&texture)
    }

    /// Reads an 8-bit RGBA or BGRA texture (sRGB or not) back as RGBA8. The texture needs
    /// `COPY_SRC`. Blocks until the GPU is done.
    pub fn read_rgba8(&self, texture: &Texture) -> Result<image::RgbaImage, String> {
        let (width, height) = texture.size();
        let pixels = self.device.read_texture_rgba8(texture).map_err(|e| e.to_string())?;
        image::RgbaImage::from_raw(width, height, pixels).ok_or_else(|| "bad image size".to_string())
    }
}

/// Right-handed perspective with reversed depth and no far plane (now in `render-core`).
pub use render_core::reversed_infinite_perspective;

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat4;

    #[test]
    fn reversed_depth_is_one_at_near_and_falls_toward_zero() {
        let p = reversed_infinite_perspective(1.0, 1.5, 0.5);
        let depth = |z: f32| {
            let c = p * glam::Vec4::new(0.0, 0.0, z, 1.0);
            c.z / c.w
        };
        assert!((depth(-0.5) - 1.0).abs() < 1e-6);
        assert!(depth(-10.0) > depth(-1000.0));
        assert!(depth(-1.0e9) > 0.0 && depth(-1.0e9) < 1e-8);
    }

    /// Projects a body-fixed point the way the renderer does (camera-relative, then rotate).
    fn ndc(camera: &Camera, p: DVec3) -> glam::Vec3 {
        let view = Mat4::from_quat(camera.orientation.as_quat().conjugate());
        let rel = (p - camera.position).as_vec3();
        let c = reversed_infinite_perspective(camera.fov_y, 16.0 / 9.0, 1.0) * view * rel.extend(1.0);
        c.truncate() / c.w
    }

    #[test]
    fn north_is_up_and_east_is_right_looking_down() {
        use crate::camera::GlobeCamera;
        use crate::heightmap::lat_lon_to_dir;
        let r = 6.371e6;
        let g = GlobeCamera { lat: 0.3, lon: 1.0, altitude: 2.0e6, heading: 0.0, tilt: 0.0, fov_y: 1.0 };
        let cam = g.camera(r);
        let east = ndc(&cam, lat_lon_to_dir(0.3, 1.05) * r);
        let north = ndc(&cam, lat_lon_to_dir(0.35, 1.0) * r);
        assert!(east.x > 0.05 && east.y.abs() < 0.05, "east projects to {east}");
        assert!(north.y > 0.05 && north.x.abs() < 0.05, "north projects to {north}");
        // In front of the camera and inside the reversed depth range.
        assert!(east.z > 0.0 && east.z < 1.0);
    }

    #[test]
    fn sun_direction_is_deterministic_and_unit() {
        let s = SunModel::earth_like();
        let a = s.direction(12_345.6);
        assert_eq!(a, s.direction(12_345.6));
        assert!((a.length() - 1.0).abs() < 1e-12);
        // Noon at longitude 0 at 12:00, longitude 90° E at 06:00.
        let noon = s.direction(12.0 * 3600.0);
        assert!(noon.dot(DVec3::X) > 0.9999);
        let six = s.direction(6.0 * 3600.0);
        assert!(six.dot(DVec3::Y) > 0.9999);
    }
}
