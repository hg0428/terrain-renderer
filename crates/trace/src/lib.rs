//! Level 3: the tracing interface's first backend and the reference path tracer (foundations §5,
//! plan step 8).
//!
//! [`PathTracer`] is a render feature. A host hands it the triangles to trace
//! ([`TraceGeometry`]: positions in an anchor frame, one range per bottom-level structure, plus
//! the geometry owner's own per-vertex words); it builds a hardware acceleration structure over
//! them, accumulates paths
//! per pixel over frames, and writes the undenoised mean into every pixel of the view's HDR colour.
//! The explorer adds this feature after the sky feature, and both build in [`Phase::Sky`], so the
//! resolve runs after the sky composite and replaces it. The surface and micro-occlusion state at a hit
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

use lighting::{CloudLayer, CloudLayerGpu, FogLayer, FogLayerGpu, GROUP2_ENTRIES, LightingFrame};

/// Memory pool of the path tracer's accumulation buffer.
pub const TRACE_POOL: MemoryPool = MemoryPool("trace");

/// Which triangle set a geometry is. Match is the camera cut, one instance. World is the cut,
/// a resident skirt, and coarser resident tiles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TraceMode {
    /// The frozen camera cut, one BLAS, bases 0.
    #[default]
    Match,
    /// Near cut, skirt, and far resident tiles, one BLAS per patch.
    World,
}

impl TraceMode {
    /// Capture name: `camera-cut` or `world`.
    pub fn label(self) -> &'static str {
        match self {
            TraceMode::Match => "camera-cut",
            TraceMode::World => "world",
        }
    }
}

/// The camera, in the root, at the moment positions were written. Rays are transformed into
/// this frame; the structures are not rebuilt when the camera later moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TraceAnchor {
    /// Camera position in the root, metres.
    pub camera: [f64; 3],
    /// Root rotation, xyzw. Render axes are this frame's world axes.
    pub root_rotation: [f64; 4],
}

impl Default for TraceAnchor {
    fn default() -> Self {
        TraceAnchor { camera: [0.0; 3], root_rotation: [0.0, 0.0, 0.0, 1.0] }
    }
}

/// One bottom-level structure inside the shared export buffers. Indices are relative to
/// `first_vertex` (world mode) or already global with `first_vertex` 0 (match mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceRange {
    pub first_vertex: u32,
    pub vertex_count: u32,
    pub first_index: u32,
    pub index_count: u32,
}

/// The triangles to trace, in the anchor frame (the export camera at the origin, render axes
/// then), with whatever the geometry owner's `trace::hit` module reads.
///
/// `vertices` holds three `f32` per vertex (12-byte stride) and `indices` three `u32` per
/// triangle; both need `BufferUsage::BLAS_INPUT | BufferUsage::STORAGE`. `attributes` and
/// `constants` need `STORAGE`; their layout is the owner's. One [`TraceRange`] is one BLAS.
/// An empty `ranges` list is one BLAS over the whole buffers. A new `generation` rebuilds the
/// structures and restarts accumulation. A camera move updates the ray transform only.
#[derive(Clone)]
pub struct TraceGeometry {
    pub vertices: Buffer,
    pub indices: Buffer,
    pub attributes: Buffer,
    pub constants: Buffer,
    pub vertex_count: u32,
    pub triangle_count: u32,
    /// The view (index into the frame's views) whose render space the positions were exported
    /// in. That view is the one traced.
    pub view: u32,
    pub generation: u64,
    pub ranges: Vec<TraceRange>,
    pub anchor: TraceAnchor,
    pub mode: TraceMode,
    /// Skirt tiles that were in range and had no resident mesh.
    pub absent_skirt: u32,
    /// Coarser pages beyond the skirt that were not resident.
    pub absent_far: u32,
    /// Bytes of the export buffers (positions, indices, attributes, constants). The report adds
    /// the instance-record buffer.
    pub buffer_bytes: u64,
}

/// `custom_index` and the record kind for terrain. A later mesh evaluator can use another kind.
const KIND_TERRAIN: u32 = 0;

/// How the path tracer samples. The defaults are a converging reference, not a preview.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathSettings {
    /// Paths per pixel added each frame.
    pub samples_per_frame: u32,
    /// Stop adding paths at this many per pixel; the mean keeps being written.
    pub target_samples: u32,
    /// Surface bounces after the first hit. 0 is direct light at the first hit only.
    /// Paths are cut off here; that ceiling is the remaining bias.
    pub max_bounces: u32,
    /// Raymarch samples for air on a finite segment and for a path that leaves the scene.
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
        PathSettings { samples_per_frame: 4, target_samples: 1024, max_bounces: 32, sky_steps: 32, no_sky: false, no_sun: false, seed: 0 }
    }
}

fn triangles<'a>(g: &'a TraceGeometry, range: &TraceRange) -> TriangleGeometry<'a> {
    TriangleGeometry {
        vertices: &g.vertices,
        first_vertex: range.first_vertex,
        vertex_stride: 12,
        vertex_count: range.vertex_count,
        indices: &g.indices,
        first_index: range.first_index,
        index_count: range.index_count,
        opaque: true,
    }
}

fn geometry_ranges(g: &TraceGeometry) -> Result<Vec<TraceRange>, FeatureError> {
    if g.triangle_count == 0 || g.vertex_count == 0 {
        return Err("path tracer: geometry has no triangles".into());
    }
    let indices = g.triangle_count.checked_mul(3).ok_or("path tracer: index count overflow")?;
    if g.vertices.size() < u64::from(g.vertex_count) * 12 || g.indices.size() < u64::from(indices) * 4 {
        return Err("path tracer: exported geometry exceeds buffer capacity".into());
    }
    if g.ranges.is_empty() {
        return Ok(vec![TraceRange { first_vertex: 0, vertex_count: g.vertex_count, first_index: 0, index_count: indices }]);
    }
    for r in &g.ranges {
        if r.vertex_count < 3 || r.index_count == 0 || r.index_count % 3 != 0 || r.first_index % 3 != 0
            || r.first_vertex.checked_add(r.vertex_count).is_none_or(|end| end > g.vertex_count)
            || r.first_index.checked_add(r.index_count).is_none_or(|end| end > indices)
        {
            return Err(format!("path tracer: invalid triangle range {r:?}").into());
        }
    }
    Ok(g.ranges.clone())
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
    /// TLAS instances (one per BLAS).
    pub instances: u32,
    /// Export buffers plus the instance-record buffer, bytes.
    pub buffer_bytes: u64,
    /// Skirt tiles in range with no resident mesh. Counted, not invented.
    pub absent_skirt: u32,
    /// Coarser pages beyond the skirt that were not resident.
    pub absent_far: u32,
    /// `camera-cut` or `world`.
    pub mode: TraceMode,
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
    /// Standard error of each pixel's mean luminance, nits. Undefined (NaN) for a single path.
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
    fog: FogLayerGpu,
}

const _: () = assert!(size_of::<PathParams>() == 116);

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ResolveParams {
    view: u32,
    samples: u32,
}

struct Scene {
    geometry: TraceGeometry,
    blases: Vec<Blas>,
    tlas: Tlas,
    records: Buffer,
    stage: Stage,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AnchorHeader {
    col0: [f32; 4],
    col1: [f32; 4],
    col2: [f32; 4],
    translation: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct InstanceRecord {
    primitive_base: u32,
    vertex_base: u32,
    kind: u32,
    _pad: u32,
}

const _: () = assert!(size_of::<AnchorHeader>() == 64);
const _: () = assert!(size_of::<InstanceRecord>() == 16);

fn anchor_header(anchor: &TraceAnchor, camera: [f64; 3], root_rotation: [f64; 4]) -> AnchorHeader {
    if anchor.camera == camera && anchor.root_rotation == root_rotation {
        return AnchorHeader {
            col0: [1.0, 0.0, 0.0, 0.0],
            col1: [0.0, 1.0, 0.0, 0.0],
            col2: [0.0, 0.0, 1.0, 0.0],
            translation: [0.0; 4],
        };
    }
    let r_anchor = glam::DQuat::from_xyzw(
        anchor.root_rotation[0],
        anchor.root_rotation[1],
        anchor.root_rotation[2],
        anchor.root_rotation[3],
    );
    let r_now = glam::DQuat::from_xyzw(root_rotation[0], root_rotation[1], root_rotation[2], root_rotation[3]);
    let rotation = r_anchor * r_now.inverse();
    let translation = r_anchor
        * (glam::DVec3::new(camera[0], camera[1], camera[2])
            - glam::DVec3::new(anchor.camera[0], anchor.camera[1], anchor.camera[2]));
    let m = glam::DMat3::from_quat(rotation);
    let col = |v: glam::DVec3| [v.x as f32, v.y as f32, v.z as f32, 0.0];
    AnchorHeader { col0: col(m.x_axis), col1: col(m.y_axis), col2: col(m.z_axis), translation: col(translation) }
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
    root_rotation: [f64; 4],
    projection: [f32; 16],
    size: (u32, u32),
}

#[derive(Clone, Copy)]
enum PathPass {
    BuildBlas,
    BuildTlas,
    SkyDistribution { lighting: LightingFrame },
    Trace { samples: u32, lighting: LightingFrame },
    Resolve { accum: BufferRes, depth: TextureRes, counters: BufferRes, samples: u32 },
}

/// The reference path tracer. Add it after the feature whose geometry it traces, and give it
/// that geometry with [`PathTracer::set_geometry`]. Traces the one view the geometry is in.
pub struct PathTracer {
    settings: PathSettings,
    cloud_layer: CloudLayer,
    fog_layer: FogLayer,
    lighting_layout: Option<BindingLayout>,
    trace_layout: Option<BindingLayout>,
    resolve_layout: Option<BindingLayout>,
    trace_pipeline: Option<ComputePipeline>,
    sky_pipeline: Option<ComputePipeline>,
    sky_cdf: Option<Buffer>,
    resolve_pipeline: Option<RenderPipeline>,
    pending: Option<TraceGeometry>,
    scene: Option<Scene>,
    accum: Option<(Buffer, (u32, u32))>,
    counters: Option<Buffer>,
    trace_set: Option<BindingSet>,
    view_set: Option<BindingSet>,
    view_key: Option<ViewKey>,
    radiance_key: Option<u64>,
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
            fog_layer: FogLayer::none(),
            lighting_layout: None,
            trace_layout: None,
            resolve_layout: None,
            trace_pipeline: None,
            sky_pipeline: None,
            sky_cdf: None,
            resolve_pipeline: None,
            pending: None,
            scene: None,
            accum: None,
            counters: None,
            trace_set: None,
            view_set: None,
            view_key: None,
            radiance_key: None,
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

    /// The fog layer scattered along every path.
    pub fn fog_layer(&self) -> FogLayer {
        self.fog_layer
    }

    /// Sets the fog layer: free-flight sampling along every segment, with sun and sky light
    /// gathered at each scattering event. Restarts accumulation when the layer changes.
    pub fn set_fog_layer(&mut self, fog: FogLayer) {
        if self.fog_layer != fog {
            self.fog_layer = fog;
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

    /// Reads back the traced view's undenoised mean radiance in nits (not pre-exposed) and the standard
    /// error of each pixel's mean luminance, row-major. This is the reference. Blocks; for captures.
    pub fn read_mean(&self, device: &Device) -> Result<PathImage, FeatureError> {
        let (buffer, (w, h)) = self.accum.as_ref().ok_or("path tracer: no accumulation")?;
        if self.samples == 0 {
            return Err("path tracer: no samples to read".into());
        }
        let n = self.samples as f32;
        let bytes = device.read_buffer(buffer, 0, buffer.size())?;
        let words: &[f32] = bytemuck::cast_slice(&bytes);
        let pixels = (*w as usize) * (*h as usize);
        let mut mean = Vec::with_capacity(pixels);
        let mut std_error = Vec::with_capacity(pixels);
        for i in 0..pixels {
            let p = &words[16 * i..16 * i + 16];
            if p[13] != 0.0 || p[15] != n || !p.iter().all(|x| x.is_finite()) || p[3] < 0.0 {
                return Err(format!("path tracer: invalid accumulation at pixel {i}, expected {n} paths, got {p:?}").into());
            }
            mean.push([p[0], p[1], p[2]]);
            std_error.push(if n > 1.0 { (p[3] / (n * (n - 1.0))).sqrt() } else { f32::NAN });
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

    /// Discard the accumulated image without rebuilding geometry. The next dispatch starts
    /// at sample zero, including rebuilding the directional proposal for this view.
    pub fn restart(&mut self) {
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
            entries: &[
                BindingKind::AccelerationStructure,
                storage,
                storage,
                storage,
                storage,
                BindingKind::Storage { read_only: false },
                storage,
                BindingKind::Storage { read_only: false },
            ],
        })?;
        let resolve_layout = ctx.device.create_binding_layout(&BindingLayoutDesc {
            label: "path tracer resolve",
            entries: &[storage, BindingKind::Texture { sample: SampleKind::Depth, dimension: TextureDimension::D2 }, BindingKind::Storage { read_only: false }],
        })?;
        let trace_shader = ctx.shaders.shader(ctx.device, "path trace", &Link::new("trace::path"))?;
        self.sky_pipeline = Some(ctx.device.create_compute_pipeline(&ComputePipelineDesc {
            label: "path sky distribution",
            shader: &trace_shader,
            entry: "build_sky_pdf",
            sets: &[ctx.view_layout, &lighting_layout, &trace_layout],
            immediate_size: size_of::<PathParams>() as u32,
        })?);
        self.sky_cdf = Some(ctx.device.create_buffer(&BufferDesc {
            label: "path sky distribution",
            size: (64 * 129 + 65) * 4,
            usage: BufferUsage::STORAGE,
            pool: TRACE_POOL,
        })?);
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
        // One phase: `build` clears `passes`, so the trace and the resolve have to be declared
        // together. Sky, not Resolve — the explorer adds the path tracer after the sky feature,
        // and within Sky that order puts the resolve after the sky composite, replacing it.
        ctx.build_in(&[Phase::Sky]);
        Ok(())
    }

    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), FeatureError> {
        // The per-pixel completed-path counter and Welford denominator are exact f32 integers.
        if !(1..=1 << 24).contains(&self.settings.target_samples) || self.settings.max_bounces == u32::MAX {
            return Err("path tracer: invalid sample or bounce count".into());
        }
        self.cloud_layer
            .validate()
            .map_err(|e| FeatureError::from(format!("path tracer: cloud_layer: {e}")))?;
        self.fog_layer
            .validate()
            .map_err(|e| FeatureError::from(format!("path tracer: fog_layer: {e}")))?;
        self.traced_this_frame = 0;
        if let Some(counters) = &self.counters {
            ctx.device.write_buffer(counters, 0, &[0; 16]);
        }
        let traced = self.traced_view();
        let Some(view) = ctx.views.get(traced as usize) else { return Ok(()) };

        if let Some(mut geometry) = self.pending.take() {
            geometry.ranges = geometry_ranges(&geometry)?;
            let mut blases = Vec::with_capacity(geometry.ranges.len());
            for range in &geometry.ranges {
                blases.push(ctx.device.create_blas(&BlasDesc {
                    label: "path tracer patch",
                    geometries: &[triangles(&geometry, range)],
                    prefer_fast_trace: true,
                })?);
            }
            let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            let instances: Vec<Instance> = blases
                .iter()
                .map(|blas| Instance { blas, transform: identity, custom_index: KIND_TERRAIN, mask: 0xff })
                .collect();
            let mut tlas = ctx.device.create_tlas(&TlasDesc {
                label: "path tracer scene",
                max_instances: u32::try_from(instances.len()).map_err(|_| "path tracer: too many instances")?,
                prefer_fast_build: false,
            })?;
            tlas.set_instances(&instances)?;
            let records = ctx.device.create_buffer(&BufferDesc {
                label: "path tracer instances",
                size: 64 + 16 * instances.len() as u64,
                usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
                pool: TRACE_POOL,
            })?;
            let mut words = Vec::with_capacity(instances.len());
            for range in &geometry.ranges {
                words.push(InstanceRecord {
                    primitive_base: range.first_index / 3,
                    vertex_base: range.first_vertex,
                    kind: KIND_TERRAIN,
                    _pad: 0,
                });
            }
            ctx.device.write_buffer(&records, 64, bytemuck::cast_slice(&words));
            self.report.triangles = geometry.triangle_count;
            self.report.instances = instances.len() as u32;
            self.report.buffer_bytes = geometry.buffer_bytes + records.size();
            self.report.absent_skirt = geometry.absent_skirt;
            self.report.absent_far = geometry.absent_far;
            self.report.mode = geometry.mode;
            self.report.generation = geometry.generation;
            self.scene = Some(Scene { geometry, blases, tlas, records, stage: Stage::Blas });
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
            // Mean and M2, albedo and depth, normal, coverage and sample accounting.
            let bytes = u64::from(size.0) * u64::from(size.1) * 64;
            let buffer = ctx.device.create_buffer(&BufferDesc { label: "path tracer accumulation", size: bytes.max(64), usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: TRACE_POOL })?;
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
            root_rotation: ctx.spaces.rotation_to_root(view.root).unwrap_or(glam::DQuat::IDENTITY).to_array(),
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
                Binding::Buffer(&scene.records),
                Binding::Buffer(self.sky_cdf.as_ref().ok_or("path tracer: missing sky distribution")?),
            ])?);
        }
        if let Some(scene) = &self.scene {
            let header = anchor_header(&scene.geometry.anchor, key.camera, key.root_rotation);
            ctx.device.write_buffer(&scene.records, 0, bytemuck::bytes_of(&header));
        }
        Ok(())
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        self.passes.clear();
        self.view_set = Some(ctx.view_set.clone());
        if self.scene.is_none() {
            return Ok(());
        }
        let lighting = graph.blackboard().get::<LightingFrame>().ok_or("path tracer: no lighting frame (add Lighting first)")?;
        if self.radiance_key != Some(lighting.radiance_key) {
            self.radiance_key = Some(lighting.radiance_key);
            self.restart();
        }
        let (Some(scene), Some((accum, _)), Some(vt)) = (&self.scene, &self.accum, ctx.view_targets.get(self.traced_view() as usize)) else {
            return Ok(());
        };
        let accum = graph.import_buffer(accum, Import::READ_WRITE);
        let g = &scene.geometry;
        let inputs = [&g.vertices, &g.indices, &g.attributes, &g.constants].map(|b| graph.import_buffer(b, Import::READ));
        let records = graph.import_buffer(&scene.records, Import::READ);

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
            let sky = graph.import_buffer(self.sky_cdf.as_ref().ok_or("path tracer: missing sky distribution")?, Import::READ_WRITE);
            if self.samples == 0 && !self.settings.no_sky {
                let pass = graph.compute_pass("path sky distribution", ctx.owner(self.passes.len() as u32));
                lighting.declare(pass.buffer(sky, BufferAccess::StorageWrite)).finish()?;
                self.passes.push(PathPass::SkyDistribution { lighting });
            }
            let mut pass = graph.compute_pass("path trace", ctx.owner(self.passes.len() as u32));
            for &b in &inputs {
                pass = pass.buffer(b, BufferAccess::StorageRead);
            }
            lighting
                .declare(pass.buffer(records, BufferAccess::StorageRead).buffer(sky, BufferAccess::StorageRead).buffer(accum, BufferAccess::StorageWrite))
                .finish()?;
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
                let encoder = ctx.encoder()?;
                for (blas, range) in scene.blases.iter().zip(&scene.geometry.ranges) {
                    encoder.build_blas(blas, &[triangles(&scene.geometry, range)])?;
                }
                Ok(())
            }
            PathPass::BuildTlas => {
                let scene = self.scene.as_ref().ok_or("path tracer: no scene")?;
                ctx.encoder()?.build_tlas(&scene.tlas)?;
                Ok(())
            }
            PathPass::Trace { lighting, .. } | PathPass::SkyDistribution { lighting } => {
                let (pipeline, samples) = match p {
                    PathPass::Trace { samples, .. } => (&self.trace_pipeline, samples),
                    _ => (&self.sky_pipeline, 0),
                };
                let lighting_set = ctx.binding_set(self.lighting_layout.as_ref().ok_or("path tracer: not registered")?, lighting.bindings())?;
                let view_set = self.view_set.as_ref().ok_or("path tracer: not built")?;
                let trace_set = self.trace_set.as_ref().ok_or("path tracer: no scene binding")?;
                let pipeline = pipeline.as_ref().ok_or("path tracer: not registered")?;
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
                    fog: self.fog_layer.to_gpu(),
                };
                let cp = ctx.compute()?;
                cp.set_pipeline(pipeline);
                cp.set_binding_set(1, view_set);
                cp.set_binding_set(2, &lighting_set);
                cp.set_binding_set(3, trace_set);
                cp.set_immediates(0, bytemuck::bytes_of(&params));
                if samples == 0 {
                    cp.dispatch(1, 1, 1);
                } else {
                    cp.dispatch(w.div_ceil(8), h.div_ceil(4), 1);
                }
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

    // Guards trace::path + lighting::cloud + lighting::fog WESL/WGSL compilation and 116-byte PathParams layout.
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
fn trace_hit_surface(primitive: u32, bary: vec2f, p: Dual3, ng: vec3f, v: vec3f, instance: u32) -> TraceSurface {
    let sample = surface_default(p.v, ng, vec3f(1.0, 0.0, 0.0));
    return TraceSurface(sample, 1.0, RockMicroRelief(0.0, 1.0, 0.5, 0.0, vec3f(0.0, 0.0, 1.0)));
}
fn trace_hit_vertex_normals(primitive: u32, instance: u32) -> mat3x3f {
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

    // Guards PathTracer::set_fog_layer: a changed fog restarts accumulation, an identical one does not.
    #[test]
    fn set_fog_layer_restarts_only_on_change() {
        let mut pt = PathTracer::new(PathSettings::default());
        pt.samples = 16;
        pt.set_fog_layer(FogLayer::none());
        assert_eq!(pt.samples, 16);
        let fog = FogLayer::water_droplets(2.4e-4, 1240.0, 95.0);
        pt.set_fog_layer(fog);
        assert_eq!(pt.fog_layer(), fog);
        assert_eq!(pt.samples, 0);
    }
}
