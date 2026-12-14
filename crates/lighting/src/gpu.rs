//! Lighting's GPU contract (decision 0009 §1–§3): the records in `lights.wesl`, the group-2
//! entries every lit pass builds its layout from, and the per-frame values published on the
//! graph's blackboard.

use bytemuck::{Pod, Zeroable};
use render_core::gpu::{BindingKind, SampleKind, TextureDimension};
use render_core::graph::{BufferRes, PassBinding, TextureRes};

use crate::cascade::{Cascades, MAX_CASCADES};

/// Bumped whenever a struct or binding in `lights.wesl` changes. 2: environments, probes and the
/// atmosphere bindings (decision 0010). 3: the environments' irradiance tables. 4: virtual
/// shadow maps (bindings 8 to 10, `LightRecord::vsm`).
pub const LAYOUT_VERSION: u32 = 4;

/// The WGSL module `lighting::lights`.
pub const LIGHTS_WGSL: &str = include_str!("lights.wesl");

/// Adds the lighting modules other features link against to a shader library:
/// `lighting::lights` and what it imports (`lighting::atmosphere`, `lighting::cloud`,
/// `lighting::vsm`), and `lighting::vsm_page` for features drawing virtual shadow pages. Any
/// feature that links lighting code calls it in `register` (adding the same text twice changes
/// nothing), so a new import in `lights.wesl` reaches every user at once.
pub fn add_modules(shaders: &mut render_core::ShaderLibrary) {
    shaders.add("lighting::lights", LIGHTS_WGSL);
    shaders.add("lighting::atmosphere", ATMOSPHERE_WGSL);
    shaders.add("lighting::cloud", crate::cloud::CLOUD_WGSL);
    shaders.add("lighting::vsm", VSM_WGSL);
    shaders.add("lighting::vsm_page", VSM_PAGE_WGSL);
}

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

/// Group 2 of lit passes: light ranges, light records, the shadow atlas, environments, probes,
/// the atmospheres (transmittance tables, parameters with each view's place in them,
/// multiple-scattering tables), and the virtual shadow maps (parameters, page tables, pool). Lit features create their own layout from these entries (wgpu
/// deduplicates equal layouts) and fill it with [`LightingFrame::bindings`]; their passes
/// declare the reads with [`LightingFrame::declare`].
pub const GROUP2_ENTRIES: [BindingKind; 11] = [
    BindingKind::Storage { read_only: true },
    BindingKind::Storage { read_only: true },
    BindingKind::Texture { sample: SampleKind::Depth, dimension: TextureDimension::D2 },
    BindingKind::Storage { read_only: true },
    BindingKind::Texture { sample: SampleKind::Float { filterable: true }, dimension: TextureDimension::CubeArray },
    BindingKind::Texture { sample: SampleKind::Float { filterable: true }, dimension: TextureDimension::D2Array },
    BindingKind::Storage { read_only: true },
    BindingKind::Texture { sample: SampleKind::Float { filterable: true }, dimension: TextureDimension::D2Array },
    BindingKind::Storage { read_only: true },
    BindingKind::Storage { read_only: true },
    BindingKind::Texture { sample: SampleKind::Depth, dimension: TextureDimension::D2 },
];

/// Group 2 of a pipeline drawing casters into virtual shadow pages (`lighting::vsm_page`): the
/// parameters, this frame's page list (`cull::bin` format) and its draw records. Filled with
/// [`VsmFrame::page_bindings`].
pub const VSM_PAGE_ENTRIES: [BindingKind; 3] = [
    BindingKind::Storage { read_only: true },
    BindingKind::Storage { read_only: true },
    BindingKind::Storage { read_only: true },
];

/// The part of group 2 a shadow caster that reads light records needs (ranges and records),
/// filled with [`LightingFrame::shadow_record_bindings`].
pub const SHADOW_RECORD_ENTRIES: [BindingKind; 2] = [BindingKind::Storage { read_only: true }, BindingKind::Storage { read_only: true }];

/// `ShadowCascade` in `lights.wesl` (96 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ShadowCascadeGpu {
    /// Render space → cascade clip space (orthographic, reversed-Z).
    pub clip_from_render: [[f32; 4]; 4],
    /// Atlas uv offset (xy) and scale (zw).
    pub rect: [f32; 4],
    /// Metres per shadow texel.
    pub texel_size: f32,
    /// View distances covered.
    pub near: f32,
    /// See `near`.
    pub far: f32,
    /// Metres spanned by clip z 0..1.
    pub depth_range: f32,
}

/// `LightRecord` in `lights.wesl` (432 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LightRecordGpu {
    /// Unit direction toward the light, render axes.
    pub toward: [f32; 3],
    /// Radians.
    pub angular_radius: f32,
    /// Lux × linear colour.
    pub illuminance: [f32; 3],
    /// Valid cascades (0: no shadows).
    pub cascade_count: u32,
    /// [`LIGHT_TRANSMITTED`].
    pub flags: u32,
    /// Its virtual shadow map clipmap, or [`crate::vsm::NO_CLIPMAP`] (cascades, if any).
    pub vsm: u32,
    /// Padding.
    pub pad: [u32; 2],
    /// The cascades.
    pub cascades: [ShadowCascadeGpu; MAX_CASCADES],
}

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
    /// Table sampler for `depth_gather` (nearest, clamp).
    pub gather_sampler: u32,
    /// Atlas texels per side.
    pub atlas_size: u32,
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
    pub pad: u32,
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

/// Size of the environments buffer.
pub const ENVIRONMENTS_BYTES: u64 = ENVIRONMENT_IRRADIANCE_OFFSET + crate::environment::MAX_ENVIRONMENTS as u64 * ENVIRONMENT_IRRADIANCE_BYTES;

// `IRRADIANCE_BASE` in sky's sky_sh.wesl counts vec4s.
const _: () = assert!(ENVIRONMENT_IRRADIANCE_OFFSET == 16 * (16 * 4 + 16 * 9 + 16));

// `BAKE_RECORDS` in probe.wesl counts u32s.
const _: () = assert!(ENVIRONMENT_BAKE_OFFSET == 4 * (16 * 16 + 16 * 9 * 4));

const _: () = assert!(std::mem::size_of::<EnvironmentSlotGpu>() == 64);
const _: () = assert!(std::mem::size_of::<LightingHeaderGpu>() == 32);
const _: () = assert!(std::mem::size_of::<ShadowCascadeGpu>() == 96);
const _: () = assert!(std::mem::size_of::<LightRecordGpu>() == 432);

/// This frame's light data, on the blackboard from the `Upload` phase. Lit passes declare
/// their reads with [`LightingFrame::declare`] (the graph then orders them after every shadow
/// caster and probe bake) and fill group 2 with [`LightingFrame::bindings`].
#[derive(Clone, Copy, Debug)]
pub struct LightingFrame {
    /// `LightRanges`: the header, then per view (first record, count, environment slot, 0).
    pub ranges: BufferRes,
    /// `array<LightRecord>`.
    pub records: BufferRes,
    /// The `Depth32Float` shadow atlas, cleared to 0 (far, reversed-Z).
    pub atlas: TextureRes,
    /// Atlas texels per side.
    pub atlas_size: u32,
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
}

impl LightingFrame {
    /// Group 2, in [`GROUP2_ENTRIES`] order, for `PassContext::binding_set`.
    pub fn bindings(&self) -> [PassBinding; 11] {
        [
            PassBinding::Buffer(self.ranges),
            PassBinding::Buffer(self.records),
            PassBinding::SampledTexture(self.atlas),
            PassBinding::Buffer(self.environments),
            PassBinding::SampledTexture(self.probes),
            PassBinding::SampledTexture(self.transmittance),
            PassBinding::Buffer(self.atmospheres),
            PassBinding::SampledTexture(self.multiscattering),
            PassBinding::Buffer(self.vsm_params),
            PassBinding::Buffer(self.vsm_table),
            PassBinding::SampledTexture(self.vsm_pool),
        ]
    }

    /// [`SHADOW_RECORD_ENTRIES`]: ranges and records.
    pub fn shadow_record_bindings(&self) -> [PassBinding; 2] {
        [PassBinding::Buffer(self.ranges), PassBinding::Buffer(self.records)]
    }

    /// Declares a lit pass's reads of everything in group 2.
    pub fn declare<'a, 'g>(&self, pass: render_core::graph::PassBuilder<'a, 'g>) -> render_core::graph::PassBuilder<'a, 'g> {
        use render_core::graph::BufferAccess::StorageRead;
        pass.buffer(self.ranges, StorageRead)
            .buffer(self.records, StorageRead)
            .sample(self.atlas)
            .buffer(self.environments, StorageRead)
            .sample(self.probes)
            .sample(self.transmittance)
            .buffer(self.atmospheres, StorageRead)
            .sample(self.multiscattering)
            .buffer(self.vsm_params, StorageRead)
            .buffer(self.vsm_table, StorageRead)
            .sample(self.vsm_pool)
    }
}

/// This frame's virtual shadow pages to draw, on the blackboard from the `ShadowPages` phase
/// (after lighting's mark, allocate and clear passes). A feature whose geometry casts shadows
/// bins its casters into `list` with `cull::Binner` (`BinFrame::list`, `list_capacity`) and
/// draws the instances into `pool` (depth `Keep`, compare greater, write on) with a pipeline
/// whose group 2 is [`VSM_PAGE_ENTRIES`], placing vertices with `vsm_page_vertex`.
#[derive(Clone, Copy, Debug)]
pub struct VsmFrame {
    /// `VsmParams`.
    pub params: BufferRes,
    /// The pages to draw (`cull::bin` list: header, spaces, rectangles).
    pub list: BufferRes,
    /// Per listed page what drawing needs (`vec4u`).
    pub info: BufferRes,
    /// Rectangles the list holds.
    pub list_capacity: u32,
    /// The physical page pool.
    pub pool: TextureRes,
}

impl VsmFrame {
    /// [`VSM_PAGE_ENTRIES`] for `PassContext::binding_set`.
    pub fn page_bindings(&self) -> [PassBinding; 3] {
        [PassBinding::Buffer(self.params), PassBinding::Buffer(self.list), PassBinding::Buffer(self.info)]
    }

    /// Declares a page-drawing pass's reads and its depth attachment.
    pub fn declare<'a, 'g>(&self, pass: render_core::graph::PassBuilder<'a, 'g>) -> render_core::graph::PassBuilder<'a, 'g> {
        use render_core::graph::BufferAccess::StorageRead;
        pass.buffer(self.params, StorageRead).buffer(self.list, StorageRead).buffer(self.info, StorageRead).depth(self.pool, render_core::graph::Attach::Keep)
    }
}

/// One shadow map to draw: a cascade of one light for one view, and where it goes in the atlas.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShadowView {
    /// The view (index into this frame's views).
    pub view: u32,
    /// The light record (index into `LightingFrame::records`).
    pub record: u32,
    /// The cascade within the record.
    pub cascade: u32,
    /// Atlas rectangle in texels: x, y, width, height.
    pub rect: [u32; 4],
    /// Render space → this cascade's clip space; casters draw with it (it is also in the record).
    pub clip_from_render: glam::Mat4,
    /// Metres per shadow texel, for casters that pick a level of detail from it.
    pub texel_size: f32,
    /// Unit direction toward the light in render axes, as in the record.
    pub toward: glam::Vec3,
    /// The light's angular radius in radians, as in the record.
    pub angular_radius: f32,
    /// View depth in metres where this cascade ends.
    pub far_m: f32,
}

/// Capacity of [`ShadowViews`]: 16 views × 4 cascades.
pub const MAX_SHADOW_VIEWS: usize = 64;

/// Every shadow map this frame, on the blackboard from the `Upload` phase. Features whose
/// geometry casts shadows draw each entry's rectangle of `LightingFrame::atlas` in the
/// `Shadows` phase, depth `Keep`.
#[derive(Clone, Copy, Debug)]
pub struct ShadowViews {
    entries: [ShadowView; MAX_SHADOW_VIEWS],
    count: u32,
}

impl Default for ShadowViews {
    fn default() -> Self {
        ShadowViews { entries: [ShadowView::default(); MAX_SHADOW_VIEWS], count: 0 }
    }
}

impl ShadowViews {
    /// The entries.
    pub fn as_slice(&self) -> &[ShadowView] {
        &self.entries[..self.count as usize]
    }
    /// Adds an entry; `false` when full.
    pub(crate) fn push(&mut self, v: ShadowView) -> bool {
        if self.count as usize == MAX_SHADOW_VIEWS {
            return false;
        }
        self.entries[self.count as usize] = v;
        self.count += 1;
        true
    }
    pub(crate) fn clear(&mut self) {
        self.count = 0;
    }
}

/// Packs power-of-two squares into a power-of-two atlas: largest first, each into the first
/// free quadrant-tree cell of its size, scanning in Morton order. Exact for power-of-two sizes:
/// it fails only when the squares' total area exceeds the atlas.
#[derive(Debug, Default)]
pub(crate) struct AtlasPacker {
    order: Vec<usize>,
}

impl AtlasPacker {
    /// `sizes[i]` (powers of two, at most `atlas`) → `Some(rects)` in the input order, or `None`.
    pub(crate) fn pack(&mut self, atlas: u32, sizes: &[u32], out: &mut Vec<[u32; 4]>) -> bool {
        out.clear();
        out.resize(sizes.len(), [0; 4]);
        let area: u64 = sizes.iter().map(|&s| s as u64 * s as u64).sum();
        if area > atlas as u64 * atlas as u64 || sizes.iter().any(|&s| s > atlas || !s.is_power_of_two()) {
            return false;
        }
        self.order.clear();
        self.order.extend(0..sizes.len());
        self.order.sort_by(|&a, &b| sizes[b].cmp(&sizes[a]).then(a.cmp(&b)));
        // Placing in decreasing size along the Morton curve leaves no holes: the next free
        // position is always aligned to the next (smaller or equal) size.
        let mut cursor: u64 = 0; // Morton index in units of the smallest texel cell
        for &i in &self.order {
            let s = sizes[i] as u64;
            let (x, y) = morton_decode(cursor);
            out[i] = [x, y, sizes[i], sizes[i]];
            cursor += s * s;
        }
        true
    }
}

fn morton_decode(m: u64) -> (u32, u32) {
    let compact = |mut v: u64| {
        v &= 0x5555_5555_5555_5555;
        v = (v | (v >> 1)) & 0x3333_3333_3333_3333;
        v = (v | (v >> 2)) & 0x0f0f_0f0f_0f0f_0f0f;
        v = (v | (v >> 4)) & 0x00ff_00ff_00ff_00ff;
        v = (v | (v >> 8)) & 0x0000_ffff_0000_ffff;
        v = (v | (v >> 16)) & 0x0000_0000_ffff_ffff;
        v as u32
    };
    (compact(m), compact(m >> 1))
}

/// Fills a record's cascades from resolved cascades and their atlas rectangles.
pub(crate) fn cascade_records(cascades: &Cascades, rects: &[[u32; 4]], atlas: u32, out: &mut [ShadowCascadeGpu; MAX_CASCADES]) {
    let inv = 1.0 / atlas as f32;
    for (i, c) in cascades.cascades.iter().take(cascades.count as usize).enumerate() {
        let r = rects[i];
        out[i] = ShadowCascadeGpu {
            clip_from_render: c.clip_from_render.to_cols_array_2d(),
            rect: [r[0] as f32 * inv, r[1] as f32 * inv, r[2] as f32 * inv, r[3] as f32 * inv],
            texel_size: c.texel_size,
            near: c.near,
            far: c.far,
            depth_range: c.depth_range,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_is_exact_and_disjoint() {
        let mut p = AtlasPacker::default();
        let mut out = Vec::new();
        let sizes = [1024, 2048, 1024, 512, 512, 2048, 1024, 256, 256, 256, 256];
        assert!(p.pack(4096, &sizes, &mut out));
        for (i, a) in out.iter().enumerate() {
            assert_eq!(a[2], sizes[i]);
            assert!(a[0] + a[2] <= 4096 && a[1] + a[3] <= 4096, "{a:?} inside");
            assert!(a[0] % a[2] == 0 && a[1] % a[3] == 0, "{a:?} aligned");
            for b in &out[i + 1..] {
                let apart = a[0] + a[2] <= b[0] || b[0] + b[2] <= a[0] || a[1] + a[3] <= b[1] || b[1] + b[3] <= a[1];
                assert!(apart, "{a:?} and {b:?} overlap");
            }
        }
        // Exactly full fits; one texel more does not.
        assert!(p.pack(4096, &[2048; 4], &mut out));
        assert!(!p.pack(4096, &[2048, 2048, 2048, 2048, 1], &mut out));
        assert!(!p.pack(4096, &[8192], &mut out));
    }
}
