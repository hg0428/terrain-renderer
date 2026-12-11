//! The lighting feature: applies light updates, resolves lights for each view, and publishes
//! this frame's light records and shadow atlas (decision 0009 §2, §3).

use std::sync::Arc;

use glam::{DMat3, DVec3, Vec3};
use render_core::gpu::{
    AddressMode, BindingKind, BindingLayout, BindingLayoutDesc, Buffer, BufferDesc, BufferUsage, ComputePipeline, ComputePipelineDesc, Device, Filter,
    Format, MemoryPool, SampleKind, Sampler, SamplerDesc, StorageAccess, Texture, TextureDesc, TextureDimension, TextureUsage, TextureViewDesc,
};
use render_core::graph::{
    Attach, BufferAccess, BufferRes, FrameGraph, Import, PassBinding, PassContext, TextureAccess, TextureInfo, TextureRes, TextureViewRes,
};
use render_core::shaders::compose::Link;
use render_core::{
    Allocator, BuildContext, FeatureError, Phase, PrepareContext, RegisterContext, RenderFeature, Slots, Spaces, Updates, ViewId, ViewInfo,
};

use crate::atmosphere::{AtmosphereDesc, AtmosphereId, AtmosphereMarker, MAX_ATMOSPHERES, MULTISCATTERING_LUT_SIZE, TRANSMITTANCE_LUT_SIZE};
use crate::cascade::{self, Cascades, MAX_CASCADES};
use crate::environment::{
    AtmosphereAmbient, CAPTURE_SIZE, Environment, EnvironmentDesc, EnvironmentId, MAX_ENVIRONMENTS, MAX_PROBES, PROBE_MIPS, PROBE_SIZE, Radiance, sh_uniform,
};
use crate::gpu::{
    ATMOSPHERE_PARAMS_BYTES, AtlasPacker, AtmosphereViewGpu, ENVIRONMENT_BAKE_OFFSET, ENVIRONMENT_SH_BYTES, LIGHT_TRANSMITTED, NO_ATMOSPHERE, ENVIRONMENT_SH_OFFSET, ENVIRONMENTS_BYTES, EnvironmentSlotGpu, LightRecordGpu, LightingFrame,
    LightingHeaderGpu, NO_ENVIRONMENT, ShadowView, ShadowViews, cascade_records,
};
use crate::light::{DirectionalLight, Illuminance, Light, LightId, Source};
use crate::queue::{LightQueue, LightUpdate};

/// Mips of the capture cube (256 → 1).
const CAPTURE_MIPS: u32 = 9;
/// The capture mip projected to SH (64² per face: 24,576 texels). Coarser mips misplace a
/// bright small source (a sun disc) by up to half a texel, which band 1 and 2 feel.
const SH_MIP: u32 = 2;
/// GGX samples per prefiltered texel at mip 1. Each rougher mip has a quarter of the texels and
/// four times the samples (up to [`PREFILTER_SAMPLES_MAX`]), so every mip costs about the same
/// and broad lobes read finer capture mips (less filtering bias).
const PREFILTER_SAMPLES: u32 = 256;
const PREFILTER_SAMPLES_MAX: u32 = 16_384;

#[derive(Debug)]
struct EnvironmentState {
    desc: EnvironmentDesc,
    slot: u32,
    probe: Option<u32>,
    /// CPU-made SH to upload (uniform and SH sources).
    sh: Option<[[f32; 4]; 9]>,
    /// A cube source waiting to be baked.
    bake: bool,
}

/// One compute pass of a probe or atmosphere bake, as declared in `build` and recorded in
/// `execute`.
#[derive(Clone, Copy, Debug)]
enum BakePass {
    Measure { src: BakeSource, dst: BufferRes, lod: f32, slot: u32 },
    Resample { src: BakeSource, dst: TextureViewRes, env: BufferRes, lod: f32, slot: u32 },
    Downsample { src: TextureViewRes, dst: TextureViewRes },
    Prefilter { src: TextureRes, dst: TextureViewRes, roughness: f32, samples: u32 },
    Project { src: TextureViewRes, dst: BufferRes, slot: u32 },
    /// The transmittance table of atmosphere `slot` (one layer of the LUT array).
    Transmittance { atm_buf: BufferRes, dst: TextureViewRes, slot: u32 },
    /// The multiple-scattering table of atmosphere `slot`, reading the transmittance array.
    Multiscattering { atm_buf: BufferRes, tlut: TextureRes, dst: TextureViewRes, slot: u32 },
}

/// A cube source: sampled as a cube when it can be filtered, else loaded as a 2D array of faces.
#[derive(Clone, Copy, Debug)]
enum BakeSource {
    Filtered(TextureRes),
    Loaded(TextureViewRes),
}

impl BakeSource {
    fn binding(self) -> PassBinding {
        match self {
            BakeSource::Filtered(t) => PassBinding::SampledTexture(t),
            BakeSource::Loaded(v) => PassBinding::SampledView(v),
        }
    }
}

/// The immediates of `probe.wesl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BakeParams {
    sampler: u32,
    lod: f32,
    roughness: f32,
    samples: u32,
    source_size: f32,
    slot: u32,
    pad: [u32; 2],
}

/// The immediates of `atmosphere_bake.wesl` (`BakeParams` there).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AtmBakeParams {
    atmosphere: u32,
    sampler: u32,
    steps: u32,
    dirs: u32,
}

/// The atmosphere LUT bake pipelines (decision 0011 §1): transmittance, then multiscattering.
#[derive(Debug)]
struct AtmBakeGpu {
    transmittance: (BindingLayout, ComputePipeline),
    multiscattering: (BindingLayout, ComputePipeline),
}

#[derive(Debug)]
struct BakeGpu {
    measure: (BindingLayout, ComputePipeline),
    resample: (BindingLayout, ComputePipeline),
    // For sources that can't be filtered (`Rgba32Float`, which an HDRI with the sun needs): the
    // faces as a 2D array, bilinear by textureLoad inside each face.
    measure_load: (BindingLayout, ComputePipeline),
    resample_load: (BindingLayout, ComputePipeline),
    downsample: (BindingLayout, ComputePipeline),
    prefilter: (BindingLayout, ComputePipeline),
    project: (BindingLayout, ComputePipeline),
}

/// One light as one view sees it this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedLight {
    /// Which light.
    pub light: LightId,
    /// Which view (index into this frame's views).
    pub view: u32,
    /// Unit direction toward the light, render axes.
    pub toward: Vec3,
    /// Illuminance at the camera, lux (before the view's pre-exposure).
    pub illuminance: f32,
    /// Linear colour, luminance 1.
    pub color: [f32; 3],
    /// The light's angular radius as seen from the camera, radians (0 for a point-like light).
    pub angular_radius: f32,
    /// Shadow cascades, if the light casts shadows.
    pub cascades: Option<Cascades>,
    /// Whether `illuminance` is above the atmosphere (a body's intensity): lit passes multiply
    /// it by the view's atmosphere's transmittance at each shaded point.
    pub transmitted: bool,
    /// Configured shadow map size (texels per side, a power of two; 0 without shadows).
    pub map_size: u32,
}

/// Lights and their per-view resolution. Add it to the renderer and keep its [`LightQueue`].
#[derive(Debug)]
pub struct Lighting {
    queue: LightQueue,
    lights: Slots<Light, DirectionalLight>,
    applying: Vec<LightUpdate>,
    removed: Vec<LightId>,
    resolved: Vec<ResolvedLight>,
    errors: Vec<String>,
    atlas_size: u32,
    gpu: Option<GpuState>,
    // Per frame, built in `prepare`.
    ranges: Vec<u8>,
    records: Vec<LightRecordGpu>,
    shadow_views: ShadowViews,
    packer: AtlasPacker,
    sizes: Vec<u32>,
    rects: Vec<[u32; 4]>,
    /// How many halvings the last frame's maps needed to fit the atlas (reported on change).
    shrink: u32,
    environments: Slots<Environment, EnvironmentState>,
    env_removed: Vec<EnvironmentId>,
    view_environments: Vec<(ViewId, EnvironmentId)>,
    default_environment: Option<EnvironmentId>,
    // Per frame.
    view_ranges: Vec<[u32; 4]>,
    ambient: AtmosphereAmbient,
    slot_bytes: Vec<u8>,
    sh_uploads: Vec<(u32, [[f32; 4]; 9])>,
    bake_passes: Vec<BakePass>,
    atmospheres: Slots<AtmosphereMarker, AtmosphereState>,
    atm_removed: Vec<AtmosphereId>,
    view_atmospheres: Vec<(ViewId, AtmosphereId)>,
    default_atmosphere: Option<AtmosphereId>,
    atmosphere_bytes: Vec<u8>,
}

#[derive(Debug)]
struct AtmosphereState {
    desc: AtmosphereDesc,
    slot: u32,
    /// Tables to bake this frame.
    bake: bool,
}

#[derive(Debug)]
struct GpuState {
    gather: Sampler,
    filter: Sampler,
    ranges: Buffer,
    records: Buffer,
    environments: Buffer,
    probes: Texture,
    capture: Texture,
    transmittance: Texture,
    multiscattering: Texture,
    atmospheres: Buffer,
    bake: BakeGpu,
    atm_bake: AtmBakeGpu,
}

/// Default atlas size: one view's four 2048² cascades, 64 MiB of `Depth32Float`.
pub const DEFAULT_ATLAS_SIZE: u32 = 4096;

impl Default for Lighting {
    fn default() -> Self {
        Lighting::new()
    }
}

impl Lighting {
    /// No lights, a [`DEFAULT_ATLAS_SIZE`] shadow atlas.
    pub fn new() -> Self {
        Lighting::with_atlas(DEFAULT_ATLAS_SIZE)
    }

    /// No lights; a shadow atlas of `size`² texels (rounded up to a power of two). When a
    /// frame's shadow maps don't fit, every map is halved until they do, and it is reported.
    pub fn with_atlas(size: u32) -> Self {
        Lighting {
            queue: LightQueue {
                ids: Arc::new(Allocator::new()),
                environment_ids: Arc::new(Allocator::new()),
                atmosphere_ids: Arc::new(Allocator::new()),
                updates: Updates::default(),
            },
            lights: Slots::default(),
            applying: Vec::new(),
            removed: Vec::new(),
            resolved: Vec::new(),
            errors: Vec::new(),
            atlas_size: size.max(1).next_power_of_two(),
            gpu: None,
            ranges: Vec::new(),
            records: Vec::new(),
            shadow_views: ShadowViews::default(),
            packer: AtlasPacker::default(),
            sizes: Vec::new(),
            rects: Vec::new(),
            shrink: 0,
            environments: Slots::default(),
            env_removed: Vec::new(),
            view_environments: Vec::new(),
            default_environment: None,
            view_ranges: Vec::new(),
            ambient: AtmosphereAmbient::default(),
            slot_bytes: Vec::new(),
            sh_uploads: Vec::new(),
            bake_passes: Vec::new(),
            atmospheres: Slots::default(),
            atm_removed: Vec::new(),
            view_atmospheres: Vec::new(),
            default_atmosphere: None,
            atmosphere_bytes: Vec::new(),
        }
    }

    /// This frame's shadow maps (also on the blackboard as [`ShadowViews`]).
    pub fn shadow_views(&self) -> &ShadowViews {
        &self.shadow_views
    }

    /// This frame's light records, in `ranges` order (also uploaded for lit passes).
    pub fn records(&self) -> &[LightRecordGpu] {
        &self.records
    }

    /// Where an environment lives on the GPU: its slot in the environments buffer and its probe
    /// cube, if it has one. For debug views and tools.
    pub fn environment_slot(&self, id: EnvironmentId) -> Option<(u32, Option<u32>)> {
        self.environments.get(id).map(|e| (e.slot, e.probe))
    }

    /// The environments buffer (`Environments` in `lights.wesl`) and the probe cube array, for
    /// debug views and tools. `None` before registration.
    pub fn environment_resources(&self) -> Option<(&Buffer, &Texture)> {
        self.gpu.as_ref().map(|g| (&g.environments, &g.probes))
    }

    /// The queue for light changes (clone it to other threads).
    pub fn queue(&self) -> LightQueue {
        self.queue.clone()
    }

    /// Every light resolved for every view this frame, grouped by view in view order.
    pub fn view_lights(&self) -> &[ResolvedLight] {
        &self.resolved
    }

    /// Rejected updates and lights that couldn't be resolved, since the last call (capped).
    pub fn take_errors(&mut self) -> Vec<String> {
        std::mem::take(&mut self.errors)
    }

    fn report(&mut self, message: String) {
        log::warn!("lighting: {message}");
        if self.errors.len() < 1024 {
            self.errors.push(message);
        }
    }

    fn apply_updates(&mut self) {
        let mut applying = std::mem::take(&mut self.applying);
        self.queue.updates.take(&mut applying);
        // New ids become permanent first, so creations in this batch are current.
        self.queue.ids.flush_and_release::<Light>(&[]);
        self.queue.environment_ids.flush_and_release::<Environment>(&[]);
        self.queue.atmosphere_ids.flush_and_release::<AtmosphereMarker>(&[]);
        self.removed.clear();
        self.env_removed.clear();
        self.atm_removed.clear();
        for u in applying.drain(..) {
            match u {
                LightUpdate::Create(id, light) => self.lights.insert(id, light),
                LightUpdate::Set(id, light) => match self.lights.get_mut(id) {
                    Some(l) => *l = light,
                    None => self.report(format!("set: {id:?} does not exist")),
                },
                LightUpdate::Remove(id) => match self.lights.remove(id) {
                    Some(_) => self.removed.push(id),
                    None => self.report(format!("remove: {id:?} does not exist")),
                },
                LightUpdate::CreateEnvironment(id, desc) => {
                    let used: Vec<u32> = self.environments.iter().map(|(_, e)| e.slot).collect();
                    match (0..MAX_ENVIRONMENTS as u32).find(|s| !used.contains(s)) {
                        Some(slot) => {
                            let state = EnvironmentState { desc: desc.clone(), slot, probe: None, sh: None, bake: false };
                            self.environments.insert(id, state);
                            self.set_environment(id, desc);
                        }
                        None => self.report(format!("create environment: all {MAX_ENVIRONMENTS} environments are in use")),
                    }
                }
                LightUpdate::SetEnvironment(id, desc) => {
                    if self.environments.get(id).is_some() {
                        self.set_environment(id, desc);
                    } else {
                        self.report(format!("set environment: {id:?} does not exist"));
                    }
                }
                LightUpdate::RemoveEnvironment(id) => match self.environments.remove(id) {
                    Some(_) => {
                        self.env_removed.push(id);
                        self.view_environments.retain(|(_, e)| *e != id);
                        if self.default_environment == Some(id) {
                            self.default_environment = None;
                        }
                    }
                    None => self.report(format!("remove environment: {id:?} does not exist")),
                },
                LightUpdate::ViewEnvironment(view, env) => {
                    self.view_environments.retain(|(v, _)| *v != view);
                    if let Some(env) = env {
                        self.view_environments.push((view, env));
                    }
                }
                LightUpdate::DefaultEnvironment(env) => self.default_environment = env,
                LightUpdate::CreateAtmosphere(id, desc) => {
                    let used: Vec<u32> = self.atmospheres.iter().map(|(_, a)| a.slot).collect();
                    match (0..MAX_ATMOSPHERES as u32).find(|s| !used.contains(s)) {
                        Some(slot) => self.atmospheres.insert(id, AtmosphereState { desc, slot, bake: true }),
                        None => self.report(format!("create atmosphere: all {MAX_ATMOSPHERES} atmospheres are in use")),
                    }
                }
                LightUpdate::SetAtmosphere(id, desc) => match self.atmospheres.get_mut(id) {
                    Some(a) => {
                        a.desc = desc;
                        a.bake = true;
                    }
                    None => self.report(format!("set atmosphere: {id:?} does not exist")),
                },
                LightUpdate::RemoveAtmosphere(id) => match self.atmospheres.remove(id) {
                    Some(_) => {
                        self.atm_removed.push(id);
                        self.view_atmospheres.retain(|(_, a)| *a != id);
                        if self.default_atmosphere == Some(id) {
                            self.default_atmosphere = None;
                        }
                    }
                    None => self.report(format!("remove atmosphere: {id:?} does not exist")),
                },
                LightUpdate::ViewAtmosphere(view, atm) => {
                    self.view_atmospheres.retain(|(v, _)| *v != view);
                    if let Some(atm) = atm {
                        self.view_atmospheres.push((view, atm));
                    }
                }
                LightUpdate::DefaultAtmosphere(atm) => self.default_atmosphere = atm,
            }
        }
        self.applying = applying;
        self.queue.ids.flush_and_release(&self.removed);
        self.queue.environment_ids.flush_and_release(&self.env_removed);
        self.queue.atmosphere_ids.flush_and_release(&self.atm_removed);
    }

    /// `view`'s place in its atmosphere, or `None` without one.
    fn view_atmosphere(&self, view: &ViewInfo, spaces: &Spaces) -> Result<Option<AtmosphereViewGpu>, String> {
        let atm = self.view_atmospheres.iter().find(|(v, _)| *v == view.id).map(|(_, a)| *a).or(self.default_atmosphere);
        let Some(atm) = atm else { return Ok(None) };
        let Some(state) = self.atmospheres.get(atm) else { return Err(format!("its atmosphere {atm:?} does not exist")) };
        let space = state.desc.space;
        if spaces.root(space) != Some(view.root) {
            return Err(format!("its atmosphere's space {space:?} is not in the view's world"));
        }
        // The camera in the planet's space, in f64: its radius and altitude stay exact at any
        // distance; `up` is in render axes.
        let placement = view.camera.placement;
        let local = spaces.transform_point(placement.space, placement.position, space).map_err(|e| e.to_string())?;
        let r = local.length();
        if !r.is_finite() || r == 0.0 {
            return Err("the camera is at the planet's centre".into());
        }
        let up = spaces.rotation_to_root(space).ok_or("its atmosphere's space does not exist")? * (local / r);
        Ok(Some(AtmosphereViewGpu {
            up: up.as_vec3().into(),
            r: r as f32,
            h: (r - state.desc.medium.bottom_radius as f64) as f32,
            atmosphere: state.slot,
            pad: [0; 2],
        }))
    }

    /// Applies a description to an existing environment: CPU SH now, or a bake next frame (with
    /// a probe if one is free).
    fn set_environment(&mut self, id: EnvironmentId, desc: EnvironmentDesc) {
        let used: Vec<u32> = self.environments.iter().filter(|(e, _)| *e != id).filter_map(|(_, s)| s.probe).collect();
        let mut problem = None;
        if let Some(state) = self.environments.get_mut(id) {
            match &desc.radiance {
                Radiance::Uniform(nits) => {
                    state.sh = Some(sh_uniform(*nits).map(|c| [c[0], c[1], c[2], 0.0]));
                    state.probe = None;
                    state.bake = false;
                }
                Radiance::Sh9(sh) => {
                    state.sh = Some(sh.map(|c| [c[0], c[1], c[2], 0.0]));
                    state.probe = None;
                    state.bake = false;
                }
                Radiance::Cube(t) => {
                    if t.dimension() != TextureDimension::Cube || !t.usage().contains(TextureUsage::SAMPLED) || !matches!(t.format().sample_kind(), SampleKind::Float { .. }) {
                        problem = Some(format!("environment {id:?}: a cube source must be a SAMPLED Cube texture with float texels"));
                        state.sh = Some([[0.0; 4]; 9]);
                        state.probe = None;
                        state.bake = false;
                    } else {
                        state.probe = state.probe.or_else(|| (0..MAX_PROBES).find(|p| !used.contains(p)));
                        if state.probe.is_none() {
                            problem = Some(format!("environment {id:?}: all {MAX_PROBES} probes are in use; reflections will see its SH"));
                        }
                        state.sh = None;
                        state.bake = true;
                    }
                }
                // The sky feature writes this slot. Leaving `sh` empty keeps the upload from
                // replacing those coefficients, and there is no probe to bake.
                Radiance::Atmosphere => {
                    state.sh = None;
                    state.probe = None;
                    state.bake = false;
                }
            }
            state.desc = desc;
        }
        if let Some(p) = problem {
            self.report(p);
        }
    }

    /// The environment slot `view` uses, if any, and whether its space is in the view's world.
    fn view_slot(&self, view: &ViewInfo, spaces: &Spaces) -> Result<u32, String> {
        let env = self.view_environments.iter().find(|(v, _)| *v == view.id).map(|(_, e)| *e).or(self.default_environment);
        let Some(env) = env else { return Ok(NO_ENVIRONMENT) };
        let Some(state) = self.environments.get(env) else { return Err(format!("its environment {env:?} does not exist")) };
        if spaces.root(state.desc.space) != Some(view.root) {
            return Err(format!("its environment's space {:?} is not in the view's world", state.desc.space));
        }
        Ok(state.slot)
    }
}

/// A light as seen from one view: direction toward it, illuminance, angular radius.
fn resolve(light: &DirectionalLight, view: &ViewInfo, spaces: &Spaces) -> Result<(DVec3, f64, f64), String> {
    let placement = view.camera.placement;
    let to_render = |space| spaces.rotation_to_root(space).ok_or_else(|| format!("space {space:?} does not exist"));
    // Intensity is the body's own: it reaches the view through space and then the atmosphere.
    // Lux is as received, already through any atmosphere.
    match (light.source, light.illuminance) {
        (Source::Direction { space, toward }, Illuminance::Lux(lux)) => {
            if spaces.root(space) != Some(view.root) {
                return Err(format!("its space {space:?} is not in the view's world"));
            }
            let t = to_render(space)? * toward;
            if t.length_squared() == 0.0 || !t.is_finite() {
                return Err("its direction is zero or not finite".into());
            }
            Ok((t.normalize(), lux, 0.0))
        }
        (Source::Direction { .. }, illuminance) => Err(format!("{illuminance:?} needs a body source")),
        (Source::Body { space, radius }, illuminance) => {
            // The body's origin relative to the camera, in the camera space's axes, in f64.
            let body = spaces.transform_point(space, DVec3::ZERO, placement.space).map_err(|e| e.to_string())?;
            let rel = to_render(placement.space)? * (body - placement.position);
            let distance = rel.length();
            if distance <= radius || !distance.is_finite() {
                return Err("the camera is inside the light's body".into());
            }
            let lux = match illuminance {
                Illuminance::Lux(lux) => lux,
                Illuminance::Intensity(cd) => cd / (distance * distance),
            };
            Ok((rel / distance, lux, (radius / distance).asin()))
        }
    }
}

impl RenderFeature for Lighting {
    fn name(&self) -> &'static str {
        "lighting"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        ctx.shaders.add("lighting::lights", crate::gpu::LIGHTS_WGSL);
        let gather = ctx.device.create_sampler(&SamplerDesc {
            label: "lighting gather",
            mag: Filter::Nearest,
            min: Filter::Nearest,
            mip: Filter::Nearest,
            ..Default::default()
        })?;
        ctx.shaders.add("lighting::probe", crate::gpu::PROBE_WGSL);
        ctx.shaders.add("lighting::atmosphere", crate::gpu::ATMOSPHERE_WGSL);
        ctx.shaders.add("lighting::atmosphere_bake", crate::gpu::ATMOSPHERE_BAKE_WGSL);
        let filter = ctx.device.create_sampler(&SamplerDesc {
            label: "lighting filter",
            mag: Filter::Linear,
            min: Filter::Linear,
            mip: Filter::Linear,
            address: AddressMode::Clamp,
            ..Default::default()
        })?;
        let ranges = storage(ctx.device, "lighting ranges", 256)?;
        let records = storage(ctx.device, "lighting records", 16 * std::mem::size_of::<LightRecordGpu>() as u64)?;
        let environments = ctx.device.create_buffer(&BufferDesc {
            label: "lighting environments",
            size: ENVIRONMENTS_BYTES,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })?;
        let cube = |label, size, mips, layers| TextureDesc {
            label,
            width: size,
            height: size,
            depth_or_layers: layers,
            mip_levels: mips,
            dimension: if layers == 6 { TextureDimension::Cube } else { TextureDimension::CubeArray },
            format: Format::Rgba16Float,
            // COPY_SRC: debug views and tools read probes back.
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
            pool: MemoryPool::TEXTURES,
        };
        let probes = ctx.device.create_texture(&cube("lighting probes", PROBE_SIZE, PROBE_MIPS, 6 * MAX_PROBES))?;
        let capture = ctx.device.create_texture(&cube("lighting capture", CAPTURE_SIZE, CAPTURE_MIPS, 6))?;
        let table = |label, (width, height): (u32, u32)| TextureDesc {
            label,
            width,
            height,
            depth_or_layers: MAX_ATMOSPHERES as u32,
            mip_levels: 1,
            dimension: TextureDimension::D2Array,
            format: Format::Rgba16Float,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
            pool: MemoryPool::TEXTURES,
        };
        let transmittance = ctx.device.create_texture(&table("lighting transmittance", TRANSMITTANCE_LUT_SIZE))?;
        let multiscattering = ctx.device.create_texture(&table("lighting multiscattering", MULTISCATTERING_LUT_SIZE))?;
        let atmospheres = atmosphere_buffer(ctx.device, ATMOSPHERE_PARAMS_BYTES + 16 * 32)?;
        let bake = bake_pipelines(ctx)?;
        let atm_bake = atm_bake_pipelines(ctx)?;
        self.gpu = Some(GpuState { gather, filter, ranges, records, environments, probes, capture, transmittance, multiscattering, atmospheres, bake, atm_bake });
        for (_, a) in self.atmospheres.iter_mut() {
            a.bake = true;
        }
        // Everything the last device had is gone: bake cube sources again, upload CPU SH again.
        let ids: Vec<EnvironmentId> = self.environments.iter().map(|(id, _)| id).collect();
        for id in ids {
            if let Some(desc) = self.environments.get(id).map(|e| e.desc.clone()) {
                self.set_environment(id, desc);
            }
        }
        ctx.build_in(&[Phase::Upload]);
        Ok(())
    }

    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), FeatureError> {
        self.apply_updates();
        self.resolved.clear();
        for (v, view) in ctx.views.iter().enumerate() {
            let placement = view.camera.placement;
            for (id, light) in self.lights.iter() {
                match resolve(light, view, ctx.spaces) {
                    Ok((toward, lux, angular_radius)) => {
                        // The camera relative to the snap anchor's origin, in render axes.
                        let anchored = |cfg: &cascade::CascadeConfig| -> Option<DVec3> {
                            let anchor = cfg.anchor.unwrap_or(placement.space);
                            let local = ctx.spaces.transform_point(placement.space, placement.position, anchor).ok()?;
                            Some(ctx.spaces.rotation_to_root(anchor)? * local)
                        };
                        let cascades = light.shadows.and_then(|cfg| cascade::build(&cfg, view, toward, anchored(&cfg)?));
                        let map_size = light.shadows.map_or(0, |cfg| cfg.map_size.max(1).next_power_of_two());
                        self.resolved.push(ResolvedLight {
                            light: id,
                            view: v as u32,
                            toward: toward.as_vec3(),
                            illuminance: lux as f32,
                            color: light.color,
                            angular_radius: angular_radius as f32,
                            cascades,
                            map_size,
                            transmitted: matches!(light.illuminance, Illuminance::Intensity(_)),
                        });
                    }
                    Err(why) => {
                        let message = format!("light {id:?} skipped for view {v}: {why}");
                        if self.errors.len() < 1024 {
                            self.errors.push(message);
                        }
                    }
                }
            }
        }
        // Each view's environment.
        self.view_ranges.clear();
        for view in ctx.views.iter() {
            let slot = match self.view_slot(view, ctx.spaces) {
                Ok(slot) => slot,
                Err(why) => {
                    let message = format!("view {} has no environment light: {why}", view.index);
                    if self.errors.len() < 1024 {
                        self.errors.push(message);
                    }
                    NO_ENVIRONMENT
                }
            };
            self.view_ranges.push([0, 0, slot, 0]);
        }
        self.ambient = AtmosphereAmbient { sampler: self.gpu.as_ref().map(|g| g.filter.id().index()).unwrap_or(0), ..AtmosphereAmbient::default() };
        let mut seen = [false; MAX_ENVIRONMENTS];
        for (view, range) in self.view_ranges.iter().enumerate() {
            let slot = range[2];
            if slot == NO_ENVIRONMENT || slot as usize >= MAX_ENVIRONMENTS || seen[slot as usize] {
                continue;
            }
            let atmosphere = self.environments.iter().any(|(_, state)| state.slot == slot && matches!(state.desc.radiance, Radiance::Atmosphere));
            if !atmosphere {
                continue;
            }
            seen[slot as usize] = true;
            let i = self.ambient.count as usize;
            self.ambient.entries[i] = (slot, view as u32);
            self.ambient.count += 1;
        }
        self.write_environments(ctx.spaces);
        self.write_atmospheres(ctx.views, ctx.spaces, ctx.device)?;
        self.write_records(ctx.views.len(), ctx.device)?;
        Ok(())
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        let gpu = self.gpu.as_ref().ok_or("lighting: not registered")?;
        let ranges = graph.import_buffer(&gpu.ranges, Import::READ_WRITE);
        let records = graph.import_buffer(&gpu.records, Import::READ_WRITE);
        let environments = graph.import_buffer(&gpu.environments, Import::READ_WRITE);
        let probes = graph.import_texture(&gpu.probes, Import::READ_WRITE);
        let transmittance = graph.import_texture(&gpu.transmittance, Import::READ_WRITE);
        let multiscattering = graph.import_texture(&gpu.multiscattering, Import::READ_WRITE);
        let atmospheres = graph.import_buffer(&gpu.atmospheres, Import::READ_WRITE);
        graph
            .transfer_pass("lighting upload", ctx.owner(PASS_UPLOAD))
            .buffer(ranges, BufferAccess::CopyDst)
            .buffer(records, BufferAccess::CopyDst)
            .buffer(environments, BufferAccess::CopyDst)
            .buffer(atmospheres, BufferAccess::CopyDst)
            .finish()?;
        self.declare_bakes(graph, ctx, environments, probes, transmittance, multiscattering, atmospheres)?;
        // Reversed-Z: 0 is farthest, so an empty map shadows nothing.
        let atlas = graph.create_texture(TextureInfo::d2("shadow atlas", self.atlas_size, self.atlas_size, Format::Depth32Float));
        graph.render_pass("shadow atlas clear", ctx.owner(PASS_CLEAR)).depth(atlas, Attach::Clear(0.0)).finish()?;
        graph.blackboard().insert(LightingFrame { ranges, records, atlas, atlas_size: self.atlas_size, environments, probes, transmittance, atmospheres, multiscattering });
        graph.blackboard().insert(self.ambient);
        graph.blackboard().insert(self.shadow_views);
        Ok(())
    }

    fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let gpu = self.gpu.as_ref().ok_or("lighting: not registered")?;
        if pass == PASS_UPLOAD {
            let encoder = ctx.encoder()?;
            encoder.upload(&gpu.ranges, 0, &self.ranges)?;
            encoder.upload(&gpu.records, 0, bytemuck::cast_slice(&self.records))?;
            encoder.upload(&gpu.environments, 0, &self.slot_bytes)?;
            encoder.upload(&gpu.atmospheres, 0, &self.atmosphere_bytes)?;
            for (slot, sh) in &self.sh_uploads {
                encoder.upload(&gpu.environments, ENVIRONMENT_SH_OFFSET + *slot as u64 * ENVIRONMENT_SH_BYTES, bytemuck::cast_slice(sh))?;
            }
            // Bakes this frame measure their source from zero.
            for bake in &self.bake_passes {
                if let BakePass::Measure { slot, .. } = bake {
                    encoder.upload(&gpu.environments, ENVIRONMENT_BAKE_OFFSET + *slot as u64 * 16, &[0u8; 16])?;
                }
            }
        } else if pass >= PASS_BAKE {
            let Some(bake) = self.bake_passes.get((pass - PASS_BAKE) as usize) else { return Err("lighting: unknown bake pass".into()) };
            // The atmosphere bakes have their own immediates (`AtmBakeParams`, 16 bytes).
            if matches!(*bake, BakePass::Transmittance { .. } | BakePass::Multiscattering { .. }) {
                let (params, pipeline, set, groups) = match *bake {
                    BakePass::Transmittance { atm_buf, dst, slot } => {
                        let params = AtmBakeParams { atmosphere: slot, sampler: 0, steps: 2048, dirs: 0 };
                        let (layout, pipeline) = &gpu.atm_bake.transmittance;
                        let set = ctx.binding_set(layout, [PassBinding::Buffer(atm_buf), PassBinding::StorageView(dst)])?;
                        (params, pipeline, set, (TRANSMITTANCE_LUT_SIZE.0.div_ceil(8), TRANSMITTANCE_LUT_SIZE.1.div_ceil(8), 1))
                    }
                    BakePass::Multiscattering { atm_buf, tlut, dst, slot } => {
                        let params = AtmBakeParams { atmosphere: slot, sampler: gpu.filter.id().index(), steps: 32, dirs: 256 };
                        let (layout, pipeline) = &gpu.atm_bake.multiscattering;
                        let set = ctx.binding_set(layout, [PassBinding::Buffer(atm_buf), PassBinding::SampledTexture(tlut), PassBinding::StorageView(dst)])?;
                        (params, pipeline, set, (MULTISCATTERING_LUT_SIZE.0.div_ceil(8), MULTISCATTERING_LUT_SIZE.1.div_ceil(8), 1))
                    }
                    _ => unreachable!(),
                };
                let cp = ctx.compute()?;
                cp.set_pipeline(pipeline);
                cp.set_binding_set(1, &set);
                cp.set_immediates(0, bytemuck::bytes_of(&params));
                cp.dispatch(groups.0, groups.1, groups.2);
                return Ok(());
            }
            let mut params = BakeParams { sampler: gpu.filter.id().index(), lod: 0.0, roughness: 0.0, samples: PREFILTER_SAMPLES, source_size: CAPTURE_SIZE as f32, slot: 0, pad: [0; 2] };
            let (pipeline, set, groups) = match *bake {
                BakePass::Measure { src, dst, lod, slot } => {
                    params.lod = lod;
                    params.slot = slot;
                    let (layout, pipeline) = match src {
                        BakeSource::Filtered(_) => &gpu.bake.measure,
                        BakeSource::Loaded(_) => &gpu.bake.measure_load,
                    };
                    let set = ctx.binding_set(layout, [src.binding(), PassBinding::Buffer(dst)])?;
                    (pipeline, set, (CAPTURE_SIZE.div_ceil(8), CAPTURE_SIZE.div_ceil(8), 6))
                }
                BakePass::Resample { src, dst, env, lod, slot } => {
                    params.lod = lod;
                    params.slot = slot;
                    let (layout, pipeline) = match src {
                        BakeSource::Filtered(_) => &gpu.bake.resample,
                        BakeSource::Loaded(_) => &gpu.bake.resample_load,
                    };
                    let set = ctx.binding_set(layout, [src.binding(), PassBinding::StorageView(dst), PassBinding::Buffer(env)])?;
                    (pipeline, set, (CAPTURE_SIZE.div_ceil(8), CAPTURE_SIZE.div_ceil(8), 6))
                }
                BakePass::Downsample { src, dst } => {
                    let size = ctx.view(dst)?.size().0;
                    let set = ctx.binding_set(&gpu.bake.downsample.0, [PassBinding::SampledView(src), PassBinding::StorageView(dst)])?;
                    (&gpu.bake.downsample.1, set, (size.div_ceil(8), size.div_ceil(8), 6))
                }
                BakePass::Prefilter { src, dst, roughness, samples } => {
                    params.roughness = roughness;
                    params.samples = samples;
                    let size = ctx.view(dst)?.size().0;
                    let set = ctx.binding_set(&gpu.bake.prefilter.0, [PassBinding::SampledTexture(src), PassBinding::StorageView(dst)])?;
                    (&gpu.bake.prefilter.1, set, (size.div_ceil(8), size.div_ceil(8), 6))
                }
                BakePass::Transmittance { .. } | BakePass::Multiscattering { .. } => unreachable!("atmosphere bakes are handled above"),
                BakePass::Project { src, dst, slot } => {
                    params.slot = slot;
                    let set = ctx.binding_set(&gpu.bake.project.0, [PassBinding::SampledView(src), PassBinding::Buffer(dst)])?;
                    (&gpu.bake.project.1, set, (1, 1, 1))
                }
            };
            let cp = ctx.compute()?;
            cp.set_pipeline(pipeline);
            cp.set_binding_set(1, &set);
            cp.set_immediates(0, bytemuck::bytes_of(&params));
            cp.dispatch(groups.0, groups.1, groups.2);
        }
        Ok(())
    }
}

const PASS_UPLOAD: u32 = 0;
const PASS_CLEAR: u32 = 1;
const PASS_BAKE: u32 = 2;

fn sample_source<'a, 'g>(b: render_core::graph::PassBuilder<'a, 'g>, src: BakeSource) -> render_core::graph::PassBuilder<'a, 'g> {
    match src {
        BakeSource::Filtered(t) => b.sample(t),
        BakeSource::Loaded(v) => b.sample_view(v),
    }
}

fn bake_pipelines(ctx: &mut RegisterContext) -> Result<BakeGpu, FeatureError> {
    let shader = ctx.shaders.shader(ctx.device, "lighting probe bake", &Link::new("lighting::probe"))?;
    let float = SampleKind::Float { filterable: true };
    let storage = BindingKind::StorageTexture { format: Format::Rgba16Float, access: StorageAccess::WriteOnly, dimension: TextureDimension::D2Array };
    let cube = BindingKind::Texture { sample: float, dimension: TextureDimension::Cube };
    let array = BindingKind::Texture { sample: float, dimension: TextureDimension::D2Array };
    let make = |label: &'static str, entry: &'static str, entries: &[BindingKind]| -> Result<(BindingLayout, ComputePipeline), FeatureError> {
        let layout = ctx.device.create_binding_layout(&BindingLayoutDesc { label, entries })?;
        let pipeline = ctx.device.create_compute_pipeline(&ComputePipelineDesc { label, shader: &shader, entry, sets: &[&layout], immediate_size: std::mem::size_of::<BakeParams>() as u32 })?;
        Ok((layout, pipeline))
    };
    let env_rw = BindingKind::Storage { read_only: false };
    let env_ro = BindingKind::Storage { read_only: true };
    let faces = BindingKind::Texture { sample: SampleKind::Float { filterable: false }, dimension: TextureDimension::D2Array };
    Ok(BakeGpu {
        measure: make("probe measure", "measure", &[cube, env_rw])?,
        resample: make("probe resample", "resample", &[cube, storage, env_ro])?,
        measure_load: make("probe measure (load)", "measure_load", &[faces, env_rw])?,
        resample_load: make("probe resample (load)", "resample_load", &[faces, storage, env_ro])?,
        downsample: make("probe downsample", "downsample", &[array, storage])?,
        prefilter: make("probe prefilter", "prefilter", &[cube, storage])?,
        project: make("probe project", "project", &[array, env_rw])?,
    })
}

fn atm_bake_pipelines(ctx: &mut RegisterContext) -> Result<AtmBakeGpu, FeatureError> {
    let shader = ctx.shaders.shader(ctx.device, "lighting atmosphere bake", &Link::new("lighting::atmosphere_bake"))?;
    let ro = BindingKind::Storage { read_only: true };
    let storage = BindingKind::StorageTexture { format: Format::Rgba16Float, access: StorageAccess::WriteOnly, dimension: TextureDimension::D2Array };
    let sampled = BindingKind::Texture { sample: SampleKind::Float { filterable: true }, dimension: TextureDimension::D2Array };
    let make = |label: &'static str, entry: &'static str, entries: &[BindingKind]| -> Result<(BindingLayout, ComputePipeline), FeatureError> {
        let layout = ctx.device.create_binding_layout(&BindingLayoutDesc { label, entries })?;
        let pipeline = ctx.device.create_compute_pipeline(&ComputePipelineDesc { label, shader: &shader, entry, sets: &[&layout], immediate_size: std::mem::size_of::<AtmBakeParams>() as u32 })?;
        Ok((layout, pipeline))
    };
    Ok(AtmBakeGpu {
        transmittance: make("atmosphere transmittance", "transmittance_lut", &[ro, storage])?,
        multiscattering: make("atmosphere multiscattering", "multiscattering_lut", &[ro, sampled, storage])?,
    })
}

fn atmosphere_buffer(device: &Device, size: u64) -> Result<Buffer, FeatureError> {
    Ok(device.create_buffer(&BufferDesc {
        label: "lighting atmospheres",
        size,
        usage: BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
        pool: MemoryPool::BUFFERS,
    })?)
}

fn storage(device: &Device, label: &'static str, size: u64) -> Result<Buffer, FeatureError> {
    Ok(device.create_buffer(&BufferDesc { label, size, usage: BufferUsage::STORAGE | BufferUsage::COPY_DST, pool: MemoryPool::BUFFERS })?)
}

impl Lighting {
    /// Builds this frame's records, ranges and shadow views from `resolved`, packing every
    /// cascade into the atlas, and grows the buffers to fit.
    fn write_records(&mut self, view_count: usize, device: &Device) -> Result<(), FeatureError> {
        // Shadow map sizes, in record order; halve all until they fit the atlas.
        self.sizes.clear();
        for r in &self.resolved {
            if let Some(c) = &r.cascades {
                self.sizes.extend(std::iter::repeat_n(r.map_size.min(self.atlas_size), c.count as usize));
            }
        }
        let mut shrink = 0;
        while !self.packer.pack(self.atlas_size, &self.sizes, &mut self.rects) {
            shrink += 1;
            self.sizes.iter_mut().for_each(|s| *s = (*s / 2).max(1));
        }
        if shrink != self.shrink {
            self.shrink = shrink;
            if shrink > 0 {
                self.report(format!("shadow maps don't fit the {0}² atlas: each map is 1/{1} its configured size", self.atlas_size, 1u32 << shrink));
            }
        }

        let gpu = self.gpu.as_ref().ok_or("lighting: not registered")?;
        let mut header = LightingHeaderGpu { gather_sampler: gpu.gather.id().index(), atlas_size: self.atlas_size, record_count: 0, view_count: view_count as u32, ..Default::default() };
        self.records.clear();
        self.shadow_views.clear();
        let gpu_filter = gpu.filter.id().index();
        header.filter_sampler = gpu_filter;
        header.probe_mips = PROBE_MIPS;
        let mut ranges = std::mem::take(&mut self.view_ranges);
        ranges.resize(view_count, [0, 0, NO_ENVIRONMENT, 0]);
        let mut next_rect = 0;
        let mut dropped = 0;
        for r in &self.resolved {
            let index = self.records.len() as u32;
            let range = &mut ranges[r.view as usize];
            if range[1] == 0 {
                range[0] = index;
            }
            range[1] += 1;
            let lux = r.illuminance;
            let mut record = LightRecordGpu {
                toward: r.toward.into(),
                angular_radius: r.angular_radius,
                illuminance: [r.color[0] * lux, r.color[1] * lux, r.color[2] * lux],
                cascade_count: 0,
                flags: if r.transmitted { LIGHT_TRANSMITTED } else { 0 },
                pad: [0; 3],
                cascades: Default::default(),
            };
            if let Some(c) = &r.cascades {
                let n = c.count as usize;
                let rects = &self.rects[next_rect..next_rect + n];
                next_rect += n;
                cascade_records(c, rects, self.atlas_size, &mut record.cascades);
                record.cascade_count = c.count;
                for (i, rect) in rects.iter().enumerate() {
                    let cascade = &c.cascades[i];
                    let pushed = self.shadow_views.push(ShadowView {
                        view: r.view,
                        record: index,
                        cascade: i as u32,
                        rect: *rect,
                        clip_from_render: cascade.clip_from_render,
                        texel_size: cascade.texel_size,
                    });
                    if !pushed {
                        // No caster will draw it: the record must not sample it.
                        record.cascade_count = record.cascade_count.min(i as u32);
                        dropped += 1;
                    }
                }
            }
            self.records.push(record);
        }
        if dropped > 0 {
            self.report(format!("{dropped} shadow cascades dropped: more than {} this frame", crate::gpu::MAX_SHADOW_VIEWS));
        }
        header.record_count = self.records.len() as u32;
        self.ranges.clear();
        self.ranges.extend_from_slice(bytemuck::bytes_of(&header));
        self.ranges.extend_from_slice(bytemuck::cast_slice(&ranges));
        self.view_ranges = ranges;

        // Grow the buffers (binding sets naming them are rebuilt by the graph's cache).
        let gpu = self.gpu.as_mut().ok_or("lighting: not registered")?;
        let need_ranges = (self.ranges.len() as u64).max(32);
        if gpu.ranges.size() < need_ranges {
            gpu.ranges = storage(device, "lighting ranges", need_ranges.next_power_of_two())?;
        }
        let need_records = (self.records.len().max(1) * std::mem::size_of::<LightRecordGpu>()) as u64;
        if gpu.records.size() < need_records {
            gpu.records = storage(device, "lighting records", need_records.next_power_of_two())?;
        }
        if self.records.is_empty() {
            self.records.push(LightRecordGpu::default()); // a storage binding can't be empty
        }
        let _ = MAX_CASCADES;
        Ok(())
    }

    /// This frame's atmosphere parameters (every slot) and each view's place in its atmosphere.
    fn write_atmospheres(&mut self, views: &[ViewInfo], spaces: &Spaces, device: &Device) -> Result<(), FeatureError> {
        let mut params = [[0f32; 24]; MAX_ATMOSPHERES];
        for (_, a) in self.atmospheres.iter() {
            params[a.slot as usize] = a.desc.medium.to_gpu().as_f32s();
        }
        self.atmosphere_bytes.clear();
        self.atmosphere_bytes.extend_from_slice(bytemuck::cast_slice(&params));
        for view in views {
            let place = match self.view_atmosphere(view, spaces) {
                Ok(place) => place,
                Err(why) => {
                    let message = format!("view {} has no atmosphere: {why}", view.index);
                    if self.errors.len() < 1024 {
                        self.errors.push(message);
                    }
                    None
                }
            };
            let place = place.unwrap_or(AtmosphereViewGpu { atmosphere: NO_ATMOSPHERE, ..Default::default() });
            self.atmosphere_bytes.extend_from_slice(bytemuck::bytes_of(&place));
        }
        if views.is_empty() {
            self.atmosphere_bytes.extend_from_slice(&[0; 32]); // a storage binding can't be empty
        }
        let gpu = self.gpu.as_mut().ok_or("lighting: not registered")?;
        let need = self.atmosphere_bytes.len() as u64;
        if gpu.atmospheres.size() < need {
            gpu.atmospheres = atmosphere_buffer(device, need.next_power_of_two())?;
        }
        Ok(())
    }

    /// This frame's environment slots (rotation, probe, intensity) and the CPU SH to upload.
    fn write_environments(&mut self, spaces: &Spaces) {
        let mut slots = [EnvironmentSlotGpu { probe: -1, ..Default::default() }; MAX_ENVIRONMENTS];
        self.sh_uploads.clear();
        for (_, state) in self.environments.iter_mut() {
            // Render axes are the root's: env_from_render undoes the space's rotation to it.
            let to_root = spaces.rotation_to_root(state.desc.space).unwrap_or_default();
            let m = DMat3::from_quat(to_root.inverse());
            let row = |i: usize| {
                let r = m.row(i);
                [r.x as f32, r.y as f32, r.z as f32, 0.0]
            };
            slots[state.slot as usize] = EnvironmentSlotGpu {
                env_from_render: [row(0), row(1), row(2)],
                probe: state.probe.map_or(-1, |p| p as i32),
                intensity: state.desc.intensity,
                pad: [0; 2],
            };
            if let Some(sh) = state.sh.take() {
                self.sh_uploads.push((state.slot, sh));
            }
        }
        self.slot_bytes.clear();
        self.slot_bytes.extend_from_slice(bytemuck::cast_slice(&slots));
    }

    /// Declares the probe bakes waiting this frame (resample, mips, prefilter and SH projection)
    /// and the atmosphere table bakes (transmittance, then multiscattering, per atmosphere).
    fn declare_bakes(
        &mut self,
        graph: &mut FrameGraph,
        ctx: &BuildContext,
        environments: BufferRes,
        probes: TextureRes,
        transmittance: TextureRes,
        multiscattering: TextureRes,
        atmospheres: BufferRes,
    ) -> Result<(), FeatureError> {
        self.bake_passes.clear();
        let gpu = self.gpu.as_ref().ok_or("lighting: not registered")?;
        let mut capture = None;
        for (_, state) in self.environments.iter_mut() {
            if !state.bake {
                continue;
            }
            state.bake = false;
            let Radiance::Cube(source) = &state.desc.radiance else { continue };
            let capture = *capture.get_or_insert_with(|| graph.import_texture(&gpu.capture, Import::READ_WRITE));
            let src = graph.import_texture(source, Import::READ);
            let write: Vec<TextureViewRes> = (0..CAPTURE_MIPS).map(|k| graph.view(capture, TextureViewDesc::layers_mip(0, 6, k))).collect();
            let read: Vec<TextureViewRes> = (0..CAPTURE_MIPS).map(|k| graph.view(capture, TextureViewDesc::mips(TextureDimension::D2Array, k, 1))).collect();
            let mut push = |graph: &mut FrameGraph, pass: BakePass, name: &'static str| -> Result<(), FeatureError> {
                let owner = ctx.owner(PASS_BAKE + self.bake_passes.len() as u32);
                let b = graph.compute_pass(name, owner);
                let b = match pass {
                    BakePass::Measure { src, dst, .. } => sample_source(b, src).buffer(dst, BufferAccess::StorageWrite),
                    BakePass::Resample { src, dst, env, .. } => sample_source(b, src).texture_view(dst, TextureAccess::StorageWrite).buffer(env, BufferAccess::StorageRead),
                    BakePass::Downsample { src, dst } => b.sample_view(src).texture_view(dst, TextureAccess::StorageWrite),
                    BakePass::Prefilter { src, dst, .. } => b.sample(src).texture_view(dst, TextureAccess::StorageWrite),
                    BakePass::Project { src, dst, .. } => b.sample_view(src).buffer(dst, BufferAccess::StorageWrite),
                    BakePass::Transmittance { .. } | BakePass::Multiscattering { .. } => unreachable!("atmosphere bakes declare their own passes"),
                };
                b.finish()?;
                self.bake_passes.push(pass);
                Ok(())
            };
            let source_size = source.size().0.max(1) as f32;
            let lod = (source_size / CAPTURE_SIZE as f32).log2().max(0.0).min(source.mip_levels().saturating_sub(1) as f32);
            let slot = state.slot;
            let (src, lod) = if source.format().sample_kind() == (SampleKind::Float { filterable: true }) {
                (BakeSource::Filtered(src), lod)
            } else {
                // Loaded sources read one mip: the one closest to the capture's size.
                (BakeSource::Loaded(graph.view(src, TextureViewDesc::whole(TextureDimension::D2Array))), lod.round())
            };
            push(graph, BakePass::Measure { src, dst: environments, lod, slot }, "probe measure")?;
            push(graph, BakePass::Resample { src, dst: write[0], env: environments, lod, slot }, "probe resample")?;
            for k in 1..CAPTURE_MIPS as usize {
                push(graph, BakePass::Downsample { src: read[k - 1], dst: write[k] }, "probe downsample")?;
            }
            if let Some(p) = state.probe {
                for m in 0..PROBE_MIPS {
                    let dst = graph.view(probes, TextureViewDesc::layers_mip(6 * p, 6, m));
                    let samples = (PREFILTER_SAMPLES << (2 * m.saturating_sub(1))).min(PREFILTER_SAMPLES_MAX);
                    let roughness = m as f32 / (PROBE_MIPS - 1) as f32;
                    push(graph, BakePass::Prefilter { src: capture, dst, roughness, samples }, "probe prefilter")?;
                }
            }
            push(graph, BakePass::Project { src: read[SH_MIP as usize], dst: environments, slot: state.slot }, "probe SH")?;
        }
        for (_, a) in self.atmospheres.iter_mut() {
            if !a.bake {
                continue;
            }
            a.bake = false;
            let slot = a.slot;
            // One layer of each table per atmosphere; the shader writes layer 0 of the view.
            let trans_view = graph.view(transmittance, TextureViewDesc::layers_mip(slot, 1, 0));
            let owner = ctx.owner(PASS_BAKE + self.bake_passes.len() as u32);
            graph.compute_pass("atmosphere transmittance", owner).buffer(atmospheres, BufferAccess::StorageRead).texture_view(trans_view, TextureAccess::StorageWrite).finish()?;
            self.bake_passes.push(BakePass::Transmittance { atm_buf: atmospheres, dst: trans_view, slot });
            let ms_view = graph.view(multiscattering, TextureViewDesc::layers_mip(slot, 1, 0));
            let owner = ctx.owner(PASS_BAKE + self.bake_passes.len() as u32);
            graph
                .compute_pass("atmosphere multiscattering", owner)
                .buffer(atmospheres, BufferAccess::StorageRead)
                .sample(transmittance)
                .texture_view(ms_view, TextureAccess::StorageWrite)
                .finish()?;
            self.bake_passes.push(BakePass::Multiscattering { atm_buf: atmospheres, tlut: transmittance, dst: ms_view, slot });
        }
        Ok(())
    }
}
