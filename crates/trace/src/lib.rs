//! Level 3: the tracing interface's first backend and the reference path tracer (foundations §5,
//! plan step 8).
//!
//! [`PathTracer`] is a render feature. A host hands it the triangles the raster drew
//! ([`TraceGeometry`]: one flat list in a view's render space plus the geometry owner's own
//! per-vertex words); it builds a hardware acceleration structure over them, accumulates paths
//! per pixel over frames, and writes the running mean into the view's HDR colour in place of the
//! raster's shading, before the sky-and-air pass. The surface and micro-occlusion state at a hit
//! come from a WESL module named `trace::hit` that the geometry owner registers (terrain does);
//! the shared material and lighting functions do the rest. See the crate README for what is and
//! is not modelled.

use render_core::gpu::{
    Binding, BindingKind, BindingLayout, BindingLayoutDesc, BindingSet, Blas, BlasDesc, Blend, Buffer, BufferDesc,
    BufferUsage, ColorTarget, ComputePipeline, ComputePipelineDesc, Cull, Device, Features, Instance,
    MemoryPool, Primitive, RenderPipeline, RenderPipelineDesc, SampleKind, TextureDimension, Tlas, TlasDesc,
    TriangleGeometry,
};
use render_core::graph::{
    Attach, BufferAccess, BufferRes, FrameGraph, Import, PassBinding, PassContext, TextureRes,
};
use render_core::shaders::compose::Link;
use render_core::{
    BuildContext, FeatureError, FrameInfo, Phase, PrepareContext, RegisterContext, RenderFeature, ViewTargets,
};

use lighting::{CloudLayer, CloudLayerGpu, GROUP2_ENTRIES, LightingFrame};

/// Memory pool of the path tracer's accumulation buffer.
pub const TRACE_POOL: MemoryPool = MemoryPool("trace");

/// The triangles to trace, in the render space of the view they were exported for (camera at
/// the origin, render axes), with whatever the geometry owner's `trace::hit` module reads.
///
/// `vertices` holds three `f32` per vertex (12-byte stride) and `indices` three `u32` per
/// triangle; both need `BufferUsage::BLAS_INPUT | BufferUsage::STORAGE`. `attributes` and
/// `constants` need `STORAGE`; their layout is the owner's. A new `generation` rebuilds the
/// structure and restarts accumulation.
#[derive(Clone)]
pub struct TraceGeometry {
    pub vertices: Buffer,
    pub indices: Buffer,
    pub attributes: Buffer,
    pub constants: Buffer,
    pub vertex_count: u32,
    pub triangle_count: u32,
    /// The view (index into the frame's views) whose render space the positions are in. That
    /// view is the one traced.
    pub view: u32,
    pub generation: u64,
}

/// How the path tracer samples. The defaults are a converging reference, not a preview.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathSettings {
    /// Paths per pixel added each frame.
    pub samples_per_frame: u32,
    /// Stop adding paths at this many per pixel; the mean keeps being written.
    pub target_samples: u32,
    /// Surface bounces after the first hit. 0 is direct light at the first hit only.
    pub max_bounces: u32,
    /// Raymarch samples for a path that leaves the scene into the sky.
    pub sky_steps: u32,
    /// Leave out light from the sky (directional lights only).
    pub no_sky: bool,
    /// Leave out directional lights (sky only).
    pub no_sun: bool,
    /// Mixed into every pixel's random sequence.
    pub seed: u32,
}

impl Default for PathSettings {
    fn default() -> Self {
        PathSettings { samples_per_frame: 4, target_samples: 1024, max_bounces: 6, sky_steps: 32, no_sky: false, no_sun: false, seed: 0 }
    }
}

/// The one triangle geometry of a scene, as both BLAS creation and build describe it.
fn triangles(g: &TraceGeometry) -> TriangleGeometry<'_> {
    TriangleGeometry {
        vertices: &g.vertices,
        first_vertex: 0,
        vertex_stride: 12,
        vertex_count: g.vertex_count,
        indices: &g.indices,
        first_index: 0,
        index_count: g.triangle_count * 3,
        opaque: true,
    }
}

const FLAG_NO_SKY: u32 = 1;
const FLAG_NO_SUN: u32 = 2;

/// Progress, for capture reports.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PathReport {
    /// Paths per pixel in the mean being written.
    pub samples: u32,
    /// Triangles in the structure being traced (0: none yet).
    pub triangles: u32,
    /// The geometry generation being traced.
    pub generation: u64,
    /// Times accumulation restarted (geometry, view or settings changed).
    pub restarts: u32,
}

/// The traced view's converged image, read back for a capture.
#[derive(Clone, Debug)]
pub struct PathImage {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    /// Mean radiance per pixel, nits, linear RGB, not pre-exposed.
    pub mean: Vec<[f32; 3]>,
    /// Standard error of each pixel's mean luminance, nits.
    pub std_error: Vec<f32>,
}

/// Pixels of the traced view in the last resolved frame: raster geometry, traced centre-ray hits, and
/// pixels where they disagree. A structure that silently misses shows `traced` near 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Coverage {
    pub raster: u32,
    pub traced: u32,
    pub disagree: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PathParams {
    view: u32,
    sample_base: u32,
    samples: u32,
    max_bounces: u32,
    sky_steps: u32,
    flags: u32,
    seed: u32,
    _pad: u32,
    cloud: CloudLayerGpu,
}

const _: () = assert!(size_of::<PathParams>() == 80);

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ResolveParams {
    view: u32,
    samples: u32,
}

struct Scene {
    geometry: TraceGeometry,
    blas: Blas,
    tlas: Tlas,
    stage: Stage,
}

/// Where a new structure is in its build. The BLAS and the TLAS are built in different frames
/// with a wait between. Built in one encoder on Metal (M3 Max, wgpu 31), every ray missed for
/// the whole run in most runs (3 clean of 13 on the Säntis cut); split this way, 0 of 6 failed.
/// The likely reason, not verified: a TLAS reaches its BLAS only through an address in its
/// instances, nothing orders the two builds, and wgpu's AS barrier is empty on Metal.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    /// Record the BLAS build this frame.
    Blas,
    /// The BLAS build is submitted; wait for it before the TLAS build.
    BlasSubmitted,
    /// Record the TLAS build, then trace, this frame.
    Tlas,
    /// Built.
    Ready,
}

impl Stage {
    fn traceable(self) -> bool {
        matches!(self, Stage::Tlas | Stage::Ready)
    }
}

/// What restarts accumulation when it changes: the camera's place, orientation, field of view
/// and render size.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ViewKey {
    camera: [f64; 3],
    rotation: [f64; 4],
    projection: [f32; 16],
    size: (u32, u32),
}

#[derive(Clone, Copy)]
enum PathPass {
    BuildBlas,
    BuildTlas,
    Trace { samples: u32, lighting: LightingFrame },
    Resolve { accum: BufferRes, depth: TextureRes, counters: BufferRes, samples: u32 },
}

/// The reference path tracer. Add it after the feature whose geometry it traces, and give it
/// that geometry with [`PathTracer::set_geometry`]. Traces the one view the geometry is in.
pub struct PathTracer {
    settings: PathSettings,
    cloud_layer: CloudLayer,
    device: Option<Device>,
    lighting_layout: Option<BindingLayout>,
    trace_layout: Option<BindingLayout>,
    resolve_layout: Option<BindingLayout>,
    trace_pipeline: Option<ComputePipeline>,
    resolve_pipeline: Option<RenderPipeline>,
    pending: Option<TraceGeometry>,
    scene: Option<Scene>,
    accum: Option<(Buffer, (u32, u32))>,
    counters: Option<Buffer>,
    trace_set: Option<BindingSet>,
    view_set: Option<BindingSet>,
    view_key: Option<ViewKey>,
    samples: u32,
    traced_this_frame: u32,
    report: PathReport,
    passes: Vec<PathPass>,
}

impl PathTracer {
    pub fn new(settings: PathSettings) -> Self {
        PathTracer {
            settings,
            cloud_layer: CloudLayer::none(),
            device: None,
            lighting_layout: None,
            trace_layout: None,
            resolve_layout: None,
            trace_pipeline: None,
            resolve_pipeline: None,
            pending: None,
            scene: None,
            accum: None,
            counters: None,
            trace_set: None,
            view_set: None,
            view_key: None,
            samples: 0,
            traced_this_frame: 0,
            report: PathReport::default(),
            passes: Vec::new(),
        }
    }

    /// The active high-altitude cloud/cirrus shell evaluated in sky radiance.
    pub fn cloud_layer(&self) -> CloudLayer {
        self.cloud_layer
    }

    /// Sets the high-altitude cloud/cirrus shell evaluated in sky radiance. Restarts
    /// accumulation when the parameters change.
    pub fn set_cloud_layer(&mut self, cloud: CloudLayer) {
        if self.cloud_layer != cloud {
            self.cloud_layer = cloud;
            self.restart();
        }
    }

    /// Replaces the traced triangles. Takes effect next frame; a new generation restarts.
    pub fn set_geometry(&mut self, geometry: TraceGeometry) {
        let same = self.scene.as_ref().is_some_and(|s| s.geometry.generation == geometry.generation)
            || self.pending.as_ref().is_some_and(|p| p.generation == geometry.generation);
        if !same {
            self.pending = Some(geometry);
        }
    }

    /// Paths per pixel in the mean, triangles and restarts.
    pub fn report(&self) -> PathReport {
        PathReport { samples: self.samples, ..self.report }
    }

    /// Whether the target sample count is reached.
    pub fn converged(&self) -> bool {
        self.scene.as_ref().is_some_and(|s| s.stage == Stage::Ready) && self.samples >= self.settings.target_samples
    }

    /// Reads back the traced view's mean radiance in nits (not pre-exposed) and the standard error of
    /// each pixel's mean luminance, row-major. Blocks; for captures.
    pub fn read_mean(&self, device: &Device) -> Result<PathImage, FeatureError> {
        let (buffer, (w, h)) = self.accum.as_ref().ok_or("path tracer: no accumulation")?;
        let n = self.samples.max(1) as f32;
        let bytes = device.read_buffer(buffer, 0, buffer.size())?;
        let words: &[f32] = bytemuck::cast_slice(&bytes);
        let pixels = (*w as usize) * (*h as usize);
        let mut mean = Vec::with_capacity(pixels);
        let mut std_error = Vec::with_capacity(pixels);
        for i in 0..pixels {
            let e = &words[8 * i..8 * i + 4];
            let m = [e[0] / n, e[1] / n, e[2] / n];
            let y = 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2];
            let variance = (e[3] / n - y * y).max(0.0) * n / (n - 1.0).max(1.0);
            mean.push(m);
            std_error.push((variance / n).sqrt());
        }
        Ok(PathImage { width: *w, height: *h, samples: self.samples, mean, std_error })
    }

    /// Reads back last frame's coverage comparison. Blocks; for captures.
    pub fn read_coverage(&self, device: &Device) -> Result<Coverage, FeatureError> {
        let counters = self.counters.as_ref().ok_or("path tracer: not registered")?;
        let bytes = device.read_buffer(counters, 0, 16)?;
        let c: &[u32] = bytemuck::cast_slice(&bytes);
        Ok(Coverage { raster: c[0], traced: c[1], disagree: c[2] })
    }

    fn traced_view(&self) -> u32 {
        self.pending.as_ref().or(self.scene.as_ref().map(|s| &s.geometry)).map_or(0, |g| g.view)
    }

    fn restart(&mut self) {
        if self.samples > 0 {
            self.report.restarts += 1;
        }
        self.samples = 0;
    }
}

impl RenderFeature for PathTracer {
    fn name(&self) -> &'static str {
        "path tracer"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        if !ctx.device.caps().features.contains(Features::RAY_QUERY) {
            return Err("path tracer: the device has no hardware ray query".into());
        }
        if ctx.shaders.library().get("trace::hit").is_none() {
            return Err("path tracer: no `trace::hit` module; add the feature that owns the traced geometry first".into());
        }
        lighting::gpu::add_modules(ctx.shaders);
        ctx.shaders.add("trace::geometry", include_str!("geometry.wesl"));
        ctx.shaders.add("trace::path", include_str!("path.wesl"));
        ctx.shaders.add("trace::resolve", include_str!("resolve.wesl"));

        let lighting_layout = ctx.device.create_binding_layout(&BindingLayoutDesc { label: "path tracer lighting", entries: &GROUP2_ENTRIES })?;
        let storage = BindingKind::Storage { read_only: true };
        let trace_layout = ctx.device.create_binding_layout(&BindingLayoutDesc {
            label: "path tracer scene",
            entries: &[BindingKind::AccelerationStructure, storage, storage, storage, storage, BindingKind::Storage { read_only: false }],
        })?;
        let resolve_layout = ctx.device.create_binding_layout(&BindingLayoutDesc {
            label: "path tracer resolve",
            entries: &[storage, BindingKind::Texture { sample: SampleKind::Depth, dimension: TextureDimension::D2 }, BindingKind::Storage { read_only: false }],
        })?;
        let trace_shader = ctx.shaders.shader(ctx.device, "path trace", &Link::new("trace::path"))?;
        let resolve_shader = ctx.shaders.shader(ctx.device, "path trace resolve", &Link::new("trace::resolve"))?;
        let trace_pipeline = ctx.device.create_compute_pipeline(&ComputePipelineDesc {
            label: "path trace",
            shader: &trace_shader,
            entry: "path_trace",
            sets: &[ctx.view_layout, &lighting_layout, &trace_layout],
            immediate_size: size_of::<PathParams>() as u32,
        })?;
        let resolve_pipeline = ctx.device.create_render_pipeline(&RenderPipelineDesc {
            label: "path trace resolve",
            shader: &resolve_shader,
            vertex_entry: "resolve_vs",
            fragment_entry: Some("resolve_fs"),
            vertex_buffers: &[],
            targets: &[ColorTarget { format: ViewTargets::COLOR, blend: Blend::Replace }],
            depth: None,
            primitive: Primitive { cull: Cull::None, ..Primitive::default() },
            sets: &[ctx.view_layout, &resolve_layout],
            immediate_size: size_of::<ResolveParams>() as u32,
        })?;
        self.counters = Some(ctx.device.create_buffer(&BufferDesc {
            label: "path tracer coverage",
            size: 16,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            pool: TRACE_POOL,
        })?);
        self.device = Some(ctx.device.clone());
        self.lighting_layout = Some(lighting_layout);
        self.trace_layout = Some(trace_layout);
        self.resolve_layout = Some(resolve_layout);
        self.trace_pipeline = Some(trace_pipeline);
        self.resolve_pipeline = Some(resolve_pipeline);
        // Objects of a lost device can't be reused.
        self.scene = None;
        self.accum = None;
        self.trace_set = None;
        self.samples = 0;
        ctx.build_in(&[Phase::Resolve]);
        Ok(())
    }

    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), FeatureError> {
        self.cloud_layer
            .validate()
            .map_err(|e| FeatureError::from(format!("path tracer: cloud_layer: {e}")))?;
        self.traced_this_frame = 0;
        if let Some(counters) = &self.counters {
            ctx.device.write_buffer(counters, 0, &[0; 16]);
        }
        let traced = self.traced_view();
        let Some(view) = ctx.views.get(traced as usize) else { return Ok(()) };

        if let Some(geometry) = self.pending.take() {
            let blas = ctx.device.create_blas(&BlasDesc { label: "path tracer scene", geometries: &[triangles(&geometry)], prefer_fast_trace: true })?;
            let mut tlas = ctx.device.create_tlas(&TlasDesc { label: "path tracer scene", max_instances: 1, prefer_fast_build: false })?;
            let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            tlas.set_instances(&[Instance { blas: &blas, transform: identity, custom_index: 0, mask: 0xff }])?;
            self.report.triangles = geometry.triangle_count;
            self.report.generation = geometry.generation;
            self.scene = Some(Scene { geometry, blas, tlas, stage: Stage::Blas });
            self.trace_set = None;
            self.restart();
        }

        if let Some(scene) = &mut self.scene
            && scene.stage == Stage::BlasSubmitted
        {
            // Once per structure: the BLAS must be complete before the TLAS is built over it.
            ctx.device.wait_idle()?;
            scene.stage = Stage::Tlas;
        }

        let size = view.render_size;
        if self.accum.as_ref().is_none_or(|(_, s)| *s != size) {
            let bytes = u64::from(size.0) * u64::from(size.1) * 32;
            let buffer = ctx.device.create_buffer(&BufferDesc { label: "path tracer accumulation", size: bytes.max(32), usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: TRACE_POOL })?;
            self.accum = Some((buffer, size));
            self.trace_set = None;
            self.restart();
        }

        let render_core::Projection::Perspective { .. } = view.camera.projection else {
            return Err("path tracer: only perspective views".into());
        };
        let key = ViewKey {
            camera: view.camera_in_root.to_array(),
            rotation: view.rotation.to_array(),
            projection: view.projection.to_cols_array(),
            size,
        };
        if self.view_key != Some(key) {
            self.view_key = Some(key);
            self.restart();
        }

        if self.trace_set.is_none()
            && let (Some(scene), Some((accum, _)), Some(layout)) = (&self.scene, &self.accum, &self.trace_layout)
        {
            let g = &scene.geometry;
            self.trace_set = Some(ctx.device.create_binding_set(layout, &[
                Binding::AccelerationStructure(&scene.tlas),
                Binding::Buffer(&g.vertices),
                Binding::Buffer(&g.indices),
                Binding::Buffer(&g.attributes),
                Binding::Buffer(&g.constants),
                Binding::Buffer(accum),
            ])?);
        }
        Ok(())
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        self.passes.clear();
        self.view_set = Some(ctx.view_set.clone());
        let (Some(scene), Some((accum, _)), Some(vt)) = (&self.scene, &self.accum, ctx.view_targets.get(self.traced_view() as usize)) else {
            return Ok(());
        };
        let lighting = graph.blackboard().get::<LightingFrame>().ok_or("path tracer: no lighting frame (add Lighting first)")?;
        let accum = graph.import_buffer(accum, Import::READ_WRITE);
        let g = &scene.geometry;
        let inputs = [&g.vertices, &g.indices, &g.attributes, &g.constants].map(|b| graph.import_buffer(b, Import::READ));

        match scene.stage {
            Stage::Blas => {
                let mut pass = graph.transfer_pass("path tracer BLAS build", ctx.owner(self.passes.len() as u32));
                for &b in &inputs[..2] {
                    pass = pass.buffer(b, BufferAccess::StorageRead);
                }
                pass.side_effects().finish()?;
                self.passes.push(PathPass::BuildBlas);
            }
            Stage::Tlas => {
                graph.transfer_pass("path tracer TLAS build", ctx.owner(self.passes.len() as u32)).side_effects().finish()?;
                self.passes.push(PathPass::BuildTlas);
            }
            Stage::BlasSubmitted | Stage::Ready => {}
        }

        let remaining = self.settings.target_samples.saturating_sub(self.samples);
        let samples = if scene.stage.traceable() { remaining.min(self.settings.samples_per_frame.max(1)) } else { 0 };
        if samples > 0 {
            let mut pass = graph.compute_pass("path trace", ctx.owner(self.passes.len() as u32));
            for &b in &inputs {
                pass = pass.buffer(b, BufferAccess::StorageRead);
            }
            lighting.declare(pass.buffer(accum, BufferAccess::StorageWrite)).finish()?;
            self.passes.push(PathPass::Trace { samples, lighting });
            self.traced_this_frame = samples;
        }

        let shown = self.samples + samples;
        if shown > 0 {
            let counters = graph.import_buffer(self.counters.as_ref().ok_or("path tracer: not registered")?, Import::READ_WRITE);
            graph
                .render_pass("path trace resolve", ctx.owner(self.passes.len() as u32))
                .buffer(accum, BufferAccess::StorageRead)
                .buffer(counters, BufferAccess::StorageWrite)
                .sample(vt.depth)
                .color(vt.color, Attach::Keep)
                .finish()?;
            self.passes.push(PathPass::Resolve { accum, depth: vt.depth, counters, samples: shown });
        }
        Ok(())
    }

    fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let p = *self.passes.get(pass as usize).ok_or("path tracer: unknown pass")?;
        match p {
            PathPass::BuildBlas => {
                let scene = self.scene.as_ref().ok_or("path tracer: no scene")?;
                ctx.encoder()?.build_blas(&scene.blas, &[triangles(&scene.geometry)])?;
                Ok(())
            }
            PathPass::BuildTlas => {
                let scene = self.scene.as_ref().ok_or("path tracer: no scene")?;
                ctx.encoder()?.build_tlas(&scene.tlas);
                Ok(())
            }
            PathPass::Trace { samples, lighting } => {
                let lighting_set = ctx.binding_set(self.lighting_layout.as_ref().ok_or("path tracer: not registered")?, lighting.bindings())?;
                let view_set = self.view_set.as_ref().ok_or("path tracer: not built")?;
                let trace_set = self.trace_set.as_ref().ok_or("path tracer: no scene binding")?;
                let pipeline = self.trace_pipeline.as_ref().ok_or("path tracer: not registered")?;
                let (_, (w, h)) = self.accum.as_ref().ok_or("path tracer: no accumulation")?;
                let mut flags = 0;
                if self.settings.no_sky {
                    flags |= FLAG_NO_SKY;
                }
                if self.settings.no_sun {
                    flags |= FLAG_NO_SUN;
                }
                let params = PathParams {
                    view: self.traced_view(),
                    sample_base: self.samples,
                    samples,
                    max_bounces: self.settings.max_bounces,
                    sky_steps: self.settings.sky_steps.max(1),
                    flags,
                    seed: self.settings.seed,
                    _pad: 0,
                    cloud: self.cloud_layer.to_gpu(),
                };
                let cp = ctx.compute()?;
                cp.set_pipeline(pipeline);
                cp.set_binding_set(1, view_set);
                cp.set_binding_set(2, &lighting_set);
                cp.set_binding_set(3, trace_set);
                cp.set_immediates(0, bytemuck::bytes_of(&params));
                cp.dispatch(w.div_ceil(8), h.div_ceil(8), 1);
                Ok(())
            }
            PathPass::Resolve { accum, depth, counters, samples } => {
                let layout = self.resolve_layout.as_ref().ok_or("path tracer: not registered")?;
                let pipeline = self.resolve_pipeline.as_ref().ok_or("path tracer: not registered")?;
                let view_set = self.view_set.as_ref().ok_or("path tracer: not built")?;
                let set = ctx.binding_set(layout, [PassBinding::Buffer(accum), PassBinding::SampledTexture(depth), PassBinding::Buffer(counters)])?;
                let params = ResolveParams { view: self.traced_view(), samples };
                let rp = ctx.render()?;
                rp.set_pipeline(pipeline);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &set);
                rp.set_immediates(0, bytemuck::bytes_of(&params));
                rp.draw(0..3, 0..1);
                Ok(())
            }
        }
    }

    fn submitted(&mut self, _frame: &FrameInfo) {
        if let Some(scene) = &mut self.scene {
            scene.stage = match scene.stage {
                Stage::Blas => Stage::BlasSubmitted,
                Stage::Tlas | Stage::Ready => Stage::Ready,
                waiting => waiting,
            };
        }
        self.samples += self.traced_this_frame;
        self.traced_this_frame = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use render_core::gpu::DeviceDesc;
    use render_core::ShaderLibrary;

    // Guards trace::path + lighting::cloud WESL/WGSL compilation and 80-byte PathParams layout.
    #[test]
    fn path_shader_links_with_cloud_layer() {
        let device = Device::new(&DeviceDesc {
            label: "trace cloud link test".into(),
            ..Default::default()
        })
        .expect("a GPU with bindless support");
        if !device.caps().features.contains(Features::RAY_QUERY) {
            return;
        }
        let mut shaders = ShaderLibrary::new();
        lighting::gpu::add_modules(&mut shaders);
        // Terrain normally registers these through `material::add_modules` before its hit
        // module. Include the real shader sources here so this test compiles the same
        // micro-relief code the production link uses rather than a test stand-in.
        shaders.add("material::noise", include_str!("../../material/src/noise.wesl"));
        shaders.add("material::rock", include_str!("../../material/src/rock.wesl"));
        shaders.add("trace::geometry", include_str!("geometry.wesl"));
        shaders.add(
            "trace::hit",
            r#"
import material::rock::RockMicroRelief;
import shaders::surface::{Dual3, surface_default};
import trace::geometry::TraceSurface;
fn trace_hit_surface(primitive: u32, bary: vec2f, p: Dual3, ng: vec3f, v: vec3f) -> TraceSurface {
    let sample = surface_default(p.v, ng, vec3f(1.0, 0.0, 0.0));
    return TraceSurface(sample, 1.0, RockMicroRelief(0.0, 1.0, 0.5, 0.0, vec3f(0.0, 0.0, 1.0)));
}
fn trace_hit_vertex_normals(primitive: u32) -> mat3x3f {
    return mat3x3f(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 1.0, 0.0));
}
"#,
        );
        shaders.add("trace::path", include_str!("path.wesl"));
        let shader = shaders
            .shader(&device, "path trace", &Link::new("trace::path"))
            .unwrap_or_else(|e| panic!("trace::path failed to compile: {e}"));
        let view_layout = device
            .create_binding_layout(&BindingLayoutDesc {
                label: "views",
                entries: &[BindingKind::Storage { read_only: true }],
            })
            .unwrap();
        let lighting_layout = device
            .create_binding_layout(&BindingLayoutDesc {
                label: "lighting",
                entries: &GROUP2_ENTRIES,
            })
            .unwrap();
        let ro = BindingKind::Storage { read_only: true };
        let trace_layout = device
            .create_binding_layout(&BindingLayoutDesc {
                label: "trace",
                entries: &[
                    BindingKind::AccelerationStructure,
                    ro,
                    ro,
                    ro,
                    ro,
                    BindingKind::Storage { read_only: false },
                ],
            })
            .unwrap();
        device
            .create_compute_pipeline(&ComputePipelineDesc {
                label: "path trace",
                shader: &shader,
                entry: "path_trace",
                sets: &[&view_layout, &lighting_layout, &trace_layout],
                immediate_size: size_of::<PathParams>() as u32,
            })
            .unwrap();
    }

    // Guards PathTracer::set_cloud_layer state update and accumulation restart on change.
    #[test]
    fn set_cloud_layer_restarts_only_on_change() {
        let mut pt = PathTracer::new(PathSettings::default());
        assert_eq!(pt.cloud_layer(), CloudLayer::none());
        pt.samples = 16;
        pt.set_cloud_layer(CloudLayer::none());
        assert_eq!(pt.samples, 16);
        assert_eq!(pt.report().restarts, 0);

        pt.set_cloud_layer(CloudLayer::cirrus_wisps());
        assert_eq!(pt.cloud_layer(), CloudLayer::cirrus_wisps());
        assert_eq!(pt.samples, 0);
        assert_eq!(pt.report().restarts, 1);
    }
}
