//! Lighting's GPU contract (decision 0009 §1–§3): the records in `lights.wesl`, the group-2
//! entries every lit pass builds its layout from, and the per-frame values published on the
//! graph's blackboard.

use bytemuck::{Pod, Zeroable};
use render_core::gpu::{BindingKind, SampleKind, TextureDimension};
use render_core::graph::{BufferRes, PassBinding, TextureRes};

/// Bumped whenever a struct or binding in `lights.wesl` changes. 2: environments, probes and the
/// atmosphere bindings (decision 0010). 3: the environments' irradiance tables. 4: virtual
/// shadow maps (bindings 8 to 10, `LightRecord::vsm`). 5: virtual shadow maps only (the shadow
/// atlas, cascades and the gather sampler gone; bindings renumbered). 6: local lights (96-byte
/// `LightRecord`, `LightRanges::ranges[view].w` counts a view's local records, the GGX
/// linearly-transformed-cosine table at the end of the environments buffer). 7: virtual shadow
/// maps of any number (`VsmParams` holds the header and a runtime array of map descriptors; the
/// levels are binding 10). 8: the local lights' froxel grids in the tail of `LightRanges::ranges`
/// (after the per-view ranges: three `vec4u` of grid header per view, then the GPU's cells,
/// bounding spheres and light lists), `lighting::cluster_grid`.
pub const LAYOUT_VERSION: u32 = 8;

/// The WGSL module `lighting::lights`.
pub const LIGHTS_WGSL: &str = include_str!("lights.wesl");

/// Adds the lighting modules other features link against to a shader library:
/// `lighting::lights` and what it imports (`lighting::atmosphere`, `lighting::cloud`,
/// `lighting::vsm`), and `lighting::vsm_page` for features drawing virtual shadow pages. Any
/// feature that links lighting code calls it in `register` (adding the same text twice changes
/// nothing), so a new import in `lights.wesl` reaches every user at once.
pub fn add_modules(shaders: &mut render_core::ShaderLibrary) {
    shaders.add("lighting::lights", LIGHTS_WGSL);
    shaders.add("lighting::local", LOCAL_WGSL);
    shaders.add("lighting::cluster_grid", crate::cluster::CLUSTER_GRID_WGSL);
    shaders.add("lighting::atmosphere", ATMOSPHERE_WGSL);
    shaders.add("lighting::cloud", crate::cloud::CLOUD_WGSL);
    shaders.add("lighting::fog", crate::fog::FOG_WGSL);
    shaders.add("lighting::vsm", VSM_WGSL);
    shaders.add("lighting::vsm_page", VSM_PAGE_WGSL);
}

/// The WGSL module `lighting::local` (local lights: arriving light, sampling, polygon integrals).
pub const LOCAL_WGSL: &str = include_str!("local.wesl");

/// The WGSL module `lighting::probe` (probe baking compute passes).
pub const PROBE_WGSL: &str = include_str!("probe.wesl");

/// The WGSL module `lighting::atmosphere` (LUT lookups and the sky raymarch).
pub const ATMOSPHERE_WGSL: &str = include_str!("atmosphere.wesl");

/// The WGSL module `lighting::atmosphere_bake` (the transmittance and multiscattering LUT bakes).
pub const ATMOSPHERE_BAKE_WGSL: &str = include_str!("atmosphere_bake.wesl");

/// The WGSL module `lighting::vsm` (virtual shadow map layouts and page arithmetic).
pub const VSM_WGSL: &str = include_str!("vsm.wesl");

/// The WGSL module `lighting::vsm_mark` (page requests from depth).
pub const VSM_MARK_WGSL: &str = include_str!("vsm_mark.wesl");

/// The WGSL module `lighting::vsm_alloc` (page allocation and reset).
pub const VSM_ALLOC_WGSL: &str = include_str!("vsm_alloc.wesl");

/// The WGSL module `lighting::vsm_page` (drawing casters into pages, and clearing them).
pub const VSM_PAGE_WGSL: &str = include_str!("vsm_page.wesl");

/// Group 2 of lit passes: light ranges, light records, environments, probes, the atmospheres
/// (transmittance tables, parameters with each view's place in them, multiple-scattering
/// tables), and the virtual shadow maps (parameters, page tables, pool, levels). Lit features create
/// their own layout from these entries (wgpu deduplicates equal layouts) and fill it with
/// [`LightingFrame::bindings`]; their passes declare the reads with [`LightingFrame::declare`].
pub const GROUP2_ENTRIES: [BindingKind; 11] = [
    BindingKind::Storage { read_only: true },
    BindingKind::Storage { read_only: true },
    BindingKind::Storage { read_only: true },
    BindingKind::Texture { sample: SampleKind::Float { filterable: true }, dimension: TextureDimension::CubeArray },
    BindingKind::Texture { sample: SampleKind::Float { filterable: true }, dimension: TextureDimension::D2Array },
    BindingKind::Storage { read_only: true },
    BindingKind::Texture { sample: SampleKind::Float { filterable: true }, dimension: TextureDimension::D2Array },
    BindingKind::Storage { read_only: true },
    BindingKind::Storage { read_only: true },
    BindingKind::Texture { sample: SampleKind::Depth, dimension: TextureDimension::D2 },
    BindingKind::Storage { read_only: true },
];

/// Group 2 of a pipeline drawing casters into virtual shadow pages (`lighting::vsm_page`): the
/// parameters, the levels and this frame's draw records (`VsmDraw`, one per listed page). Filled
/// with [`VsmFrame::page_bindings`].
pub const VSM_PAGE_ENTRIES: [BindingKind; 3] = [
    BindingKind::Storage { read_only: true },
    BindingKind::Storage { read_only: true },
    BindingKind::Storage { read_only: true },
];

/// `LightRecord` in `lights.wesl` (96 bytes). A view's records are its directional lights, then
/// its local ones (`LightRanges::ranges[view]`: first, directional count, environment, local
/// count). The first three fields mean one thing for a directional record and another for a
/// local one; `kind` says which. Fields after `vsm` are only read for local kinds.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LightRecordGpu {
    /// Directional: unit direction toward the light, render axes. Local: the light's centre
    /// relative to the view's camera, render axes, metres.
    pub toward: [f32; 3],
    /// Directional: angular radius, radians. Local: sphere radius, metres (0 for a point or a rectangle).
    pub angular_radius: f32,
    /// Directional: lux × linear colour. Sphere and spot: candela × colour. Rectangle: cd/m² × colour.
    pub illuminance: [f32; 3],
    /// [`LIGHT_TRANSMITTED`] (directional only).
    pub flags: u32,
    /// Its virtual shadow map clipmap, or [`crate::vsm::NO_CLIPMAP`] (unshadowed; always for local lights).
    pub vsm: u32,
    /// [`LIGHT_DIRECTIONAL`], [`LIGHT_SPHERE`], [`LIGHT_SPOT`] or [`LIGHT_RECT`].
    pub kind: u32,
    /// Local: metres from the centre beyond which the light adds nothing (see `local_window`).
    pub range: f32,
    /// Padding.
    pub pad0: u32,
    /// Spot: unit axis the cone leaves along. Rectangle: unit normal it emits toward. Render axes.
    pub axis: [f32; 3],
    /// Spot: cosine of the outer half-angle.
    pub cos_outer: f32,
    /// Rectangle: unit direction of its width (local +X), render axes.
    pub tangent: [f32; 3],
    /// Spot: cosine of the inner half-angle.
    pub cos_inner: f32,
    /// Rectangle: half its width and half its height, metres.
    pub half_extent: [f32; 2],
    /// Padding.
    pub pad1: [f32; 2],
}

/// `LightRecordGpu::kind`: the sun, a star, a fixed direction.
pub const LIGHT_DIRECTIONAL: u32 = 0;
/// `LightRecordGpu::kind`: a sphere or point.
pub const LIGHT_SPHERE: u32 = 1;
/// `LightRecordGpu::kind`: a sphere with a cone.
pub const LIGHT_SPOT: u32 = 2;
/// `LightRecordGpu::kind`: a one-sided rectangle.
pub const LIGHT_RECT: u32 = 3;

/// `LightRecordGpu::flags`: the illuminance is above the atmosphere; lit passes multiply it by
/// the view's atmosphere's transmittance at each shaded point.
pub const LIGHT_TRANSMITTED: u32 = 1;

/// `AtmosphereView` in `lights.wesl`: a view's place in its atmosphere (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct AtmosphereViewGpu {
    /// Unit vector from the planet's centre to the camera, render axes.
    pub up: [f32; 3],
    /// The camera's distance from the planet's centre, m.
    pub r: f32,
    /// The camera's altitude above `bottom_radius`, m (from f64, so exact near the ground).
    pub h: f32,
    /// Index into the atmosphere parameters and table layers, or [`NO_ATMOSPHERE`].
    pub atmosphere: u32,
    /// Padding.
    pub pad: [u32; 2],
}

/// `AtmosphereViewGpu::atmosphere` for a view without one.
pub const NO_ATMOSPHERE: u32 = u32::MAX;

/// Bytes of the atmosphere parameters at the start of the atmospheres buffer (4 × 96); the
/// views follow.
pub const ATMOSPHERE_PARAMS_BYTES: u64 = crate::atmosphere::MAX_ATMOSPHERES as u64 * 96;

const _: () = assert!(std::mem::size_of::<AtmosphereViewGpu>() == 32);

/// `LightingHeader` in `lights.wesl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct LightingHeaderGpu {
    /// Records this frame.
    pub record_count: u32,
    /// Views this frame (entries of `ranges`).
    pub view_count: u32,
    /// Table sampler for probes and LUTs (trilinear, clamp).
    pub filter_sampler: u32,
    /// Mips of each probe cube.
    pub probe_mips: u32,
    /// [`light_terms`](crate::light_terms) bits left out of surface lighting.
    pub hidden_terms: u32,
    /// Padding.
    pub pad: [u32; 3],
}

/// `EnvironmentSlot` in `lights.wesl` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct EnvironmentSlotGpu {
    /// Rows of the rotation from render axes to the environment's axes.
    pub env_from_render: [[f32; 4]; 3],
    /// Probe cube, or −1.
    pub probe: i32,
    /// Multiplies SH, probe and irradiance table.
    pub intensity: f32,
    /// 1: diffuse light reads the irradiance table (`Atmosphere` sources), not the SH.
    pub irradiance_table: u32,
    /// Padding.
    pub pad: u32,
}

/// Value of a view's environment slot when it has none.
pub const NO_ENVIRONMENT: u32 = u32::MAX;

/// Byte offset of the SH region in the environments buffer (after the slots).
pub const ENVIRONMENT_SH_OFFSET: u64 = (crate::environment::MAX_ENVIRONMENTS * std::mem::size_of::<EnvironmentSlotGpu>()) as u64;

/// Bytes of one environment's SH (9 × vec4f).
pub const ENVIRONMENT_SH_BYTES: u64 = 9 * 16;

/// Byte offset of the bake records (one `vec4u` per environment, written by the probe bake).
pub const ENVIRONMENT_BAKE_OFFSET: u64 = ENVIRONMENT_SH_OFFSET + crate::environment::MAX_ENVIRONMENTS as u64 * ENVIRONMENT_SH_BYTES;

/// vec4f entries of one environment's irradiance table: two axes, then 33 zenith angles by 16
/// azimuths (`IRRADIANCE_STRIDE` in `lighting::atmosphere`).
pub const ENVIRONMENT_IRRADIANCE_ENTRIES: u32 = 2 + 33 * 16;

/// Byte offset of the irradiance tables (after the bake records), written by the `sky` crate.
pub const ENVIRONMENT_IRRADIANCE_OFFSET: u64 = ENVIRONMENT_BAKE_OFFSET + crate::environment::MAX_ENVIRONMENTS as u64 * 16;

/// Bytes of one environment's irradiance table.
pub const ENVIRONMENT_IRRADIANCE_BYTES: u64 = ENVIRONMENT_IRRADIANCE_ENTRIES as u64 * 16;

/// Byte offset of the GGX linearly-transformed-cosine table (after the irradiance tables), uploaded
/// once from `ltc_ggx.bin`: `LTC_SIZE`² vec4f, row = √α, column = √(1 − cos θ_v) (`ltc_inverse` in
/// `lights.wesl`).
pub const ENVIRONMENT_LTC_OFFSET: u64 = ENVIRONMENT_IRRADIANCE_OFFSET + crate::environment::MAX_ENVIRONMENTS as u64 * ENVIRONMENT_IRRADIANCE_BYTES;

/// The LTC table's side. Mirrors `LTC_SIZE` in `lights.wesl`.
pub const LTC_SIZE: usize = 32;

/// The fitted table (written by `lab/ltc-fit`), `LTC_SIZE`² vec4f of little-endian f32.
pub const LTC_GGX_TABLE: &[u8] = include_bytes!("ltc_ggx.bin");

const _: () = assert!(LTC_GGX_TABLE.len() == LTC_SIZE * LTC_SIZE * 16);

/// Size of the environments buffer.
pub const ENVIRONMENTS_BYTES: u64 = ENVIRONMENT_LTC_OFFSET + LTC_GGX_TABLE.len() as u64;

// `IRRADIANCE_BASE` in sky's sky_sh.wesl counts vec4s.
const _: () = assert!(ENVIRONMENT_IRRADIANCE_OFFSET == 16 * (16 * 4 + 16 * 9 + 16));

// `BAKE_RECORDS` in probe.wesl counts u32s.
const _: () = assert!(ENVIRONMENT_BAKE_OFFSET == 4 * (16 * 16 + 16 * 9 * 4));

const _: () = assert!(std::mem::size_of::<EnvironmentSlotGpu>() == 64);
const _: () = assert!(std::mem::size_of::<LightingHeaderGpu>() == 32);
const _: () = assert!(std::mem::size_of::<LightRecordGpu>() == 96);

/// This frame's light data, on the blackboard from the `Upload` phase. Lit passes declare
/// their reads with [`LightingFrame::declare`] (the graph then orders them after every shadow
/// page draw and probe bake) and fill group 2 with [`LightingFrame::bindings`].
#[derive(Clone, Copy, Debug)]
pub struct LightingFrame {
    /// Identity of the resolved illumination (not the shadow cache or frame number).
    /// Histories integrating radiance across frames must restart when this changes.
    pub radiance_key: u64,
    /// `LightRanges`: the header, then per view (first record, directional count, environment slot, local count).
    pub ranges: BufferRes,
    /// `array<LightRecord>`.
    pub records: BufferRes,
    /// `Environments`: slots, then SH.
    pub environments: BufferRes,
    /// The prefiltered probe cubes (`Rgba16Float` cube array).
    pub probes: TextureRes,
    /// Transmittance tables, one layer per atmosphere.
    pub transmittance: TextureRes,
    /// `Atmospheres`: parameters, then each view's place in its atmosphere.
    pub atmospheres: BufferRes,
    /// Multiple-scattering tables, one layer per atmosphere.
    pub multiscattering: TextureRes,
    /// Virtual shadow map parameters (`VsmParams`).
    pub vsm_params: BufferRes,
    /// Virtual shadow map page tables (entries, then their frame stamps).
    pub vsm_table: BufferRes,
    /// The physical page pool (`Depth32Float`, reversed: larger is nearer the light).
    pub vsm_pool: TextureRes,
    /// The levels of every virtual map (`array<VsmLevel>`).
    pub vsm_levels: BufferRes,
}

impl LightingFrame {
    /// Group 2, in [`GROUP2_ENTRIES`] order, for `PassContext::binding_set`.
    pub fn bindings(&self) -> [PassBinding; 11] {
        [
            PassBinding::Buffer(self.ranges),
            PassBinding::Buffer(self.records),
            PassBinding::Buffer(self.environments),
            PassBinding::SampledTexture(self.probes),
            PassBinding::SampledTexture(self.transmittance),
            PassBinding::Buffer(self.atmospheres),
            PassBinding::SampledTexture(self.multiscattering),
            PassBinding::Buffer(self.vsm_params),
            PassBinding::Buffer(self.vsm_table),
            PassBinding::SampledTexture(self.vsm_pool),
            PassBinding::Buffer(self.vsm_levels),
        ]
    }

    /// Declares a lit pass's reads of everything in group 2.
    pub fn declare<'a, 'g>(&self, pass: render_core::graph::PassBuilder<'a, 'g>) -> render_core::graph::PassBuilder<'a, 'g> {
        use render_core::graph::BufferAccess::StorageRead;
        pass.buffer(self.ranges, StorageRead)
            .buffer(self.records, StorageRead)
            .buffer(self.environments, StorageRead)
            .sample(self.probes)
            .sample(self.transmittance)
            .buffer(self.atmospheres, StorageRead)
            .sample(self.multiscattering)
            .buffer(self.vsm_params, StorageRead)
            .buffer(self.vsm_table, StorageRead)
            .sample(self.vsm_pool)
            .buffer(self.vsm_levels, StorageRead)
    }
}

/// This frame's virtual shadow pages to draw, on the blackboard from the `ShadowPages` phase
/// (after lighting's mark, allocate and clear passes). A feature whose geometry casts shadows
/// bins its casters into `list` with `cull::Binner` (`BinFrame::list`, `spaces`, `list_capacity`) and
/// draws the instances into `pool` (depth `Keep`, compare greater, write on) with a pipeline
/// whose group 2 is [`VSM_PAGE_ENTRIES`], placing vertices with `vsm_page_vertex`.
#[derive(Clone, Copy, Debug)]
pub struct VsmFrame {
    /// `VsmParams`.
    pub params: BufferRes,
    /// The levels of every map (`array<VsmLevel>`).
    pub levels: BufferRes,
    /// The pages to draw (`cull::bin` list: header, rectangles).
    pub list: BufferRes,
    /// The spaces the list's rectangles name, one per map (`array<BinSpace>`).
    pub spaces: BufferRes,
    /// Per listed page what drawing needs (`array<VsmDraw>`).
    pub info: BufferRes,
    /// Rectangles the list holds.
    pub list_capacity: u32,
    /// The physical page pool.
    pub pool: TextureRes,
}

impl VsmFrame {
    /// [`VSM_PAGE_ENTRIES`] for `PassContext::binding_set`.
    pub fn page_bindings(&self) -> [PassBinding; 3] {
        [PassBinding::Buffer(self.params), PassBinding::Buffer(self.levels), PassBinding::Buffer(self.info)]
    }

    /// Declares a page-drawing pass's reads and its depth attachment.
    pub fn declare<'a, 'g>(&self, pass: render_core::graph::PassBuilder<'a, 'g>) -> render_core::graph::PassBuilder<'a, 'g> {
        use render_core::graph::BufferAccess::StorageRead;
        pass.buffer(self.params, StorageRead).buffer(self.levels, StorageRead).buffer(self.info, StorageRead).depth(self.pool, render_core::graph::Attach::Keep)
    }
}
