//! Virtual shadow maps for directional lights: one shadow method at every distance.
//!
//! The method is Unreal Engine 5's (virtual shadow maps, 2021): each shadowed light gets, per
//! camera view, a clipmap of levels whose texels double outward from the camera, each level a
//! virtual 16,384² map split into 128² pages. Only the pages this frame's pixels read are given
//! physical memory (a shared pool) and drawn, so a shadow texel matches a screen pixel at every
//! distance. Drawn pages are cached: the light's axes and the page grid are fixed to an anchor
//! at rest with the receivers, so a page stays valid while the camera moves.
//!
//! Each frame, after the depth prepass ([`Phase::ShadowPages`](render_core::Phase)):
//! - **mark** (`vsm_mark.wesl`): every depth pixel asks for its pages at the level whose texel
//!   matches it and `filter_levels` coarser ones;
//! - **allocate** (`vsm_alloc.wesl`, one workgroup): pages whose window slot moved on are freed,
//!   requested pages get physical pages (coarse levels first), and dirty pages are listed;
//! - **clear** the listed pages, then each drawing feature bins its casters into them with
//!   `cull::Binner` and draws each (caster, page) once, clipped to the page
//!   (`vsm_page.wesl`);
//! - lit passes look shadows up through the page table (`lights.wesl`).
//!
//! What this module adds to the published method: the clipmap's light-space origin is the
//! anchor itself, positions are offsets from the camera, and every quantity a page depends on is
//! formed in f64 and handed to the GPU as a small f32 (the camera's place in each level's window,
//! and the camera's light-space z as an f32 pair), so cached and freshly drawn pages agree.

use bytemuck::{Pod, Zeroable};
use glam::{DMat3, DQuat, DVec3};
use render_core::{Projection, ViewInfo};

/// Texels per page side (`VSM_PAGE`).
pub const PAGE: u32 = 128;
/// Pages per level window side (`VSM_WINDOW`).
pub const WINDOW: u32 = 128;
/// Page-table entries per level.
pub const LEVEL_ENTRIES: u32 = WINDOW * WINDOW;
/// Levels per clipmap at most (`VSM_MAX_LEVELS`).
pub const MAX_LEVELS: usize = 16;
/// Clipmaps (shadowed light × camera view) per frame at most (`VSM_MAX_CLIPMAPS`).
pub const MAX_CLIPMAPS: usize = 4;
/// `LightRecordGpu::vsm` of a light without a clipmap.
pub const NO_CLIPMAP: u32 = u32::MAX;
/// u32 words before the free-page stack (`VSM_STACK`).
pub const COUNTER_WORDS: u32 = 16;
/// Byte offset of the clear pass's `DrawIndirect` in the free-page buffer (`VSM_CLEAR_ARGS`).
pub const CLEAR_ARGS_OFFSET: u64 = 8 * 4;

/// How virtual shadow maps cover a view. One configuration serves every shadowed light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VirtualShadowConfig {
    /// Levels per clipmap, 1 to [`MAX_LEVELS`]. The coarsest texel is
    /// `finest_texel_m × 2^(levels − 1)`; its window is 16,384 of them across.
    pub levels: u32,
    /// Metres per texel at level 0.
    pub finest_texel_m: f64,
    /// Side of the physical page pool in texels (a multiple of [`PAGE`]): `(pool_size / 128)²`
    /// pages of 64 KiB.
    pub pool_size: u32,
    /// Pages drawn per frame at most; more wait for later frames (a coarser level stands in).
    pub max_draws: u32,
    /// Added to the level a pixel picks: positive gives coarser texels.
    pub lod_bias: f32,
    /// Coarser levels each pixel also asks for, for wide penumbrae and to stand in for a level
    /// that isn't resident.
    pub filter_levels: u32,
    /// The coarsest this many levels also keep the pages around the camera, for lookups no
    /// pixel asked for (media between the camera and the surfaces).
    pub coarse_levels: u32,
    /// Pages around the camera's page those levels keep, in each direction.
    pub coarse_radius: u32,
    /// Metres toward the light a caster may be above the receivers and still shadow them.
    pub caster_reach_m: f64,
    /// Keep drawn pages across frames, redrawing a page only when it is new or its casters
    /// changed. Off: every requested page is drawn every frame.
    pub cache: bool,
    /// Frames a page nobody asks for is kept (while the pool has room).
    pub retain_frames: u32,
    /// How far a light may turn, as a fraction of its angular radius, before cached pages are
    /// dropped. Until then pages and lookups keep the direction the pages were drawn with
    /// (direct light uses the true one), so a sun moving with the time of day doesn't redraw
    /// every page every frame. At 0.05 a shadow lags by a twentieth of its penumbra's width.
    pub light_drift: f32,
}

impl Default for VirtualShadowConfig {
    /// 16 levels from 1/256 m (3.9 mm) to 128 m texels, a 4,096² pool (1,024 pages, 64 MiB),
    /// 1,024 page draws per frame, three filter levels, 200 km caster reach.
    fn default() -> Self {
        VirtualShadowConfig {
            levels: 16,
            finest_texel_m: 1.0 / 256.0,
            pool_size: 4096,
            max_draws: 1024,
            lod_bias: 0.0,
            filter_levels: 3,
            coarse_levels: 3,
            coarse_radius: 2,
            caster_reach_m: 200_000.0,
            cache: true,
            retain_frames: 120,
            light_drift: 0.05,
        }
    }
}

impl VirtualShadowConfig {
    /// Physical pages in the pool.
    pub fn pool_pages(&self) -> u32 {
        let row = self.pool_size / PAGE;
        row * row
    }

    /// Checks the configuration.
    pub fn validate(&self) -> Result<(), String> {
        if self.levels == 0 || self.levels as usize > MAX_LEVELS {
            return Err(format!("virtual shadows: {} levels; 1 to {MAX_LEVELS}", self.levels));
        }
        if !(self.finest_texel_m.is_finite() && self.finest_texel_m > 0.0) {
            return Err("virtual shadows: the finest texel must be positive".into());
        }
        if self.pool_size < PAGE || self.pool_size % PAGE != 0 || self.pool_size > 16384 {
            return Err(format!("virtual shadows: pool size {} must be a multiple of {PAGE} up to 16,384", self.pool_size));
        }
        if self.max_draws == 0 {
            return Err("virtual shadows: max_draws must be at least 1".into());
        }
        if !(self.light_drift.is_finite() && self.light_drift >= 0.0) {
            return Err("virtual shadows: light drift must be finite and not negative".into());
        }
        if !(self.caster_reach_m.is_finite() && self.caster_reach_m > 0.0) || !self.lod_bias.is_finite() {
            return Err("virtual shadows: caster reach must be positive and the bias finite".into());
        }
        Ok(())
    }
}

/// `VsmLevel` in `vsm.wesl` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct VsmLevelGpu {
    /// The camera in the window, texels from its first corner.
    pub cam: [f32; 2],
    /// The window's first page, in pages from the anchor.
    pub origin: [i32; 2],
    /// Metres per texel.
    pub texel: f32,
    /// Metres of light-space z spanned by depth 0..1.
    pub depth_range: f32,
    /// The camera's light-space z from the anchor in whole page widths (with `z_in_page`).
    pub z_page: i32,
    /// The rest of the camera's light-space z, metres in [0, one page width).
    pub z_in_page: f32,
}

/// `VsmClipmap` in `vsm.wesl` (608 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct VsmClipmapGpu {
    /// Render axes → light axes (rows; w unused).
    pub rows: [[f32; 4]; 3],
    /// The camera view.
    pub view: u32,
    /// Levels in use.
    pub level_count: u32,
    /// First page-table entry.
    pub entry_base: u32,
    /// `log2(distance × lod_scale)` is a pixel's level.
    pub lod_scale: f32,
    /// Coarser levels each pixel also asks for.
    pub filter_levels: u32,
    /// Levels from here up keep the pages around the camera.
    pub coarse_from: u32,
    /// In pages.
    pub coarse_radius: u32,
    /// The light record it shadows.
    pub record: u32,
    /// Padding.
    pub pad: [u32; 4],
    /// The levels.
    pub levels: [VsmLevelGpu; MAX_LEVELS],
}

/// `VsmHeader` in `vsm.wesl` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct VsmHeaderGpu {
    /// Clipmaps this frame.
    pub clipmap_count: u32,
    /// Physical pages.
    pub pool_pages: u32,
    /// Physical pages per pool row.
    pub pool_row: u32,
    /// Pool side in texels.
    pub pool_texels: u32,
    /// Frame counter (page stamps).
    pub frame: u32,
    /// Frames an unrequested page is kept.
    pub retain: u32,
    /// Pages drawn per frame at most.
    pub max_draws: u32,
    /// `VSM_CACHE`.
    pub flags: u32,
    /// Page-table entries (their stamps follow them).
    pub entries: u32,
    /// Padding.
    pub pad: [u32; 3],
}

/// `VsmParams` in `vsm.wesl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct VsmParamsGpu {
    /// The header.
    pub header: VsmHeaderGpu,
    /// The clipmaps.
    pub clipmaps: [VsmClipmapGpu; MAX_CLIPMAPS],
}

/// `VSM_CACHE`.
pub const FLAG_CACHE: u32 = 1;

const _: () = assert!(std::mem::size_of::<VsmLevelGpu>() == 32);
const _: () = assert!(std::mem::size_of::<VsmClipmapGpu>() == 608);
const _: () = assert!(std::mem::size_of::<VsmHeaderGpu>() == 48);
const _: () = assert!(std::mem::size_of::<VsmParamsGpu>() == 48 + 4 * 608);

/// The page counters of the last frame that read them back (`Lighting::virtual_shadow_stats`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VsmStats {
    /// Physical pages free after allocation.
    pub free: u32,
    /// Requested pages that got no physical page (a coarser level stood in).
    pub overflow: u32,
    /// Pages that needed drawing (listed, plus those past `max_draws`).
    pub dirty: u32,
    /// Pages past `max_draws`, left for later frames.
    pub pending: u32,
    /// Pages holding a physical page after allocation.
    pub resident: u32,
    /// Pages asked for this frame (by pixels and around the camera).
    pub requested: u32,
    /// Requested pages that had no physical page before allocation.
    pub needed: u32,
    /// Most pages drawn in one frame since the last reset.
    pub peak_drawn: u32,
    /// Most pages left for later frames in one frame since the last reset.
    pub peak_pending: u32,
    /// Levels every pixel's shadow is coarsened by because the pool was full (0 when it fits).
    pub level_bias: f32,
    /// Times every cached page was dropped (first use, a resize, a light that turned, caster
    /// changes past what `ShadowCasterChanges` holds), since lighting was registered.
    pub resets: u32,
}

impl VsmStats {
    /// From the free-page buffer's counter words (`VSM_FREE` .. `VSM_NEEDED`).
    pub(crate) fn from_words(w: &[u32]) -> Self {
        VsmStats { free: w[0], overflow: w[2], dirty: w[3], pending: w[4], resident: w[5], requested: w[6], needed: w[7], peak_drawn: w[12], peak_pending: w[13], level_bias: f32::from_bits(w[14]), resets: 0 }
    }
}

/// Spheres per frame [`ShadowCasterChanges`] holds; more invalidate every cached page.
pub const MAX_CASTER_CHANGES: usize = 1024;

/// One changed caster region: a sphere in the render space of view `view` this frame.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShadowCasterSphere {
    /// Centre, render space of `view` (metres from its camera, render axes).
    pub center: [f32; 3],
    /// Radius, metres.
    pub radius: f32,
    /// The view whose render space `center` is in.
    pub view: u32,
}

/// Where shadow casters changed this frame (a mesh appeared, vanished, moved or was rebuilt),
/// so cached shadow pages under them are drawn again. On the blackboard: a feature whose
/// geometry casts shadows adds its changes before the `ShadowPages` phase (`Cull` or
/// `Shadows`): `get` it (or start from `default`), `push`, `insert` it back. A change must be
/// pushed for every view it is seen from, with both the old and the new bounds of a moved
/// caster. Lighting reads it in `ShadowPages`.
#[derive(Clone, Copy, Debug)]
pub struct ShadowCasterChanges {
    count: u32,
    overflow: bool,
    spheres: [ShadowCasterSphere; MAX_CASTER_CHANGES],
}

impl Default for ShadowCasterChanges {
    fn default() -> Self {
        ShadowCasterChanges { count: 0, overflow: false, spheres: [ShadowCasterSphere::default(); MAX_CASTER_CHANGES] }
    }
}

impl ShadowCasterChanges {
    /// Adds a changed sphere. Past [`MAX_CASTER_CHANGES`] (or with a non-finite sphere) every
    /// cached page is dropped instead.
    pub fn push(&mut self, view: u32, center: [f32; 3], radius: f32) {
        if !(center.iter().all(|c| c.is_finite()) && radius.is_finite() && radius >= 0.0) || self.count as usize >= MAX_CASTER_CHANGES {
            self.overflow = true;
            return;
        }
        self.spheres[self.count as usize] = ShadowCasterSphere { center, radius, view };
        self.count += 1;
    }

    /// Marks that something changed which spheres don't describe: every cached page goes.
    pub fn invalidate_all(&mut self) {
        self.overflow = true;
    }

    /// The spheres, and whether everything is invalid.
    pub fn spheres(&self) -> (&[ShadowCasterSphere], bool) {
        (&self.spheres[..self.count as usize], self.overflow)
    }
}

/// Page rectangles one frame's caster changes cover, at most (beyond, every page is redrawn).
pub(crate) const MAX_INVALID_RECTS: usize = 8192;

/// The window pages of each level a sphere's shadow can fall in (its footprint along the
/// light), as `vec4u(clipmap | level << 8, x0 | y0 << 16, x1 | y1 << 16, 0)` with inclusive
/// corners. `false` when they don't fit in `out`.
pub(crate) fn invalid_rects(params: &VsmParamsGpu, sphere: &ShadowCasterSphere, out: &mut Vec<[u32; 4]>) -> bool {
    for (ci, c) in params.clipmaps[..params.header.clipmap_count as usize].iter().enumerate() {
        if c.view != sphere.view {
            continue;
        }
        let p = sphere.center;
        let x = c.rows[0][0] * p[0] + c.rows[0][1] * p[1] + c.rows[0][2] * p[2];
        let y = c.rows[1][0] * p[0] + c.rows[1][1] * p[1] + c.rows[1][2] * p[2];
        // Render-space f32 rounding at the sphere's distance, and a texel for rasterization.
        let r = sphere.radius * (1.0 + 1e-5) + 1e-6 * p.iter().map(|v| v.abs()).fold(0.0, f32::max);
        for (l, lv) in c.levels[..c.level_count as usize].iter().enumerate() {
            let reach = r / lv.texel + 1.0;
            let lo = [((x / lv.texel + lv.cam[0] - reach) / PAGE as f32).floor(), ((y / lv.texel + lv.cam[1] - reach) / PAGE as f32).floor()];
            let hi = [((x / lv.texel + lv.cam[0] + reach) / PAGE as f32).floor(), ((y / lv.texel + lv.cam[1] + reach) / PAGE as f32).floor()];
            let w = (WINDOW - 1) as f32;
            if hi[0] < 0.0 || hi[1] < 0.0 || lo[0] > w || lo[1] > w {
                continue;
            }
            if out.len() >= MAX_INVALID_RECTS {
                return false;
            }
            let (x0, y0) = (lo[0].max(0.0) as u32, lo[1].max(0.0) as u32);
            let (x1, y1) = (hi[0].min(w) as u32, hi[1].min(w) as u32);
            out.push([ci as u32 | (l as u32) << 8, x0 | y0 << 16, x1 | y1 << 16, 0]);
        }
    }
    true
}

/// What a clipmap's cached pages depend on: when any of it changes every page is redrawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ClipmapKey {
    pub(crate) view: render_core::ViewId,
    pub(crate) light: crate::LightId,
    pub(crate) anchor: render_core::SpaceId,
    /// Unit direction toward the light in the anchor's axes.
    pub(crate) toward: DVec3,
}

/// The least drift (radians) a light may have before its pages are dropped, for lights with
/// no angular size.
const MIN_DRIFT_RAD: f64 = 1e-6;

impl ClipmapKey {
    /// Pages drawn under `self` are valid under `other`: `plan` keeps the drawn direction
    /// while the light is within its drift allowance, so the directions are then identical.
    pub(crate) fn same_pages(&self, other: &ClipmapKey) -> bool {
        self.view == other.view && self.light == other.light && self.anchor == other.anchor && self.toward == other.toward
    }

    /// The same view, light and anchor.
    pub(crate) fn same_source(&self, view: render_core::ViewId, light: crate::LightId, anchor: render_core::SpaceId) -> bool {
        self.view == view && self.light == light && self.anchor == anchor
    }
}

/// The light's axes in the anchor's: z toward the light, x and y across it. The up hint is the
/// anchor's +z, or +x near its pole (as [`crate::cascade::light_from_render`]).
fn light_from_anchor(toward: DVec3) -> DQuat {
    crate::cascade::light_from_render(toward)
}

/// One clipmap planned for this frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClipmapPlan {
    pub(crate) key: ClipmapKey,
    pub(crate) gpu: VsmClipmapGpu,
}

/// Plans a clipmap for a view and a light.
///
/// `toward_render` is the unit direction to the light in render axes; `anchor_to_render` the
/// rotation from the anchor's axes to render axes; `camera_in_anchor` the camera's position in
/// the anchor's coordinates (f64). `None` with a reason when the view can't have one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan(
    config: &VirtualShadowConfig,
    view: &ViewInfo,
    view_index: u32,
    record: u32,
    light: crate::LightId,
    anchor: render_core::SpaceId,
    toward_render: DVec3,
    anchor_to_render: DQuat,
    camera_in_anchor: DVec3,
    entry_base: u32,
    angular_radius: f64,
    drawn: Option<DVec3>,
) -> Result<ClipmapPlan, String> {
    let Projection::Perspective { fov_y, .. } = view.camera.projection else {
        return Err("virtual shadows need a perspective view".into());
    };
    // The direction the cached pages were drawn with, while the light stays within its drift
    // allowance (`VirtualShadowConfig::light_drift`); otherwise the light's own.
    let now = (anchor_to_render.inverse() * toward_render).normalize();
    let allowance = (config.light_drift as f64 * angular_radius).max(MIN_DRIFT_RAD);
    let toward = match drawn {
        Some(d) if d.angle_between(now) <= allowance => d,
        _ => now,
    };
    let axes = light_from_anchor(toward);
    // Render axes → light axes.
    let render_to_light = DMat3::from_quat(axes) * DMat3::from_quat(anchor_to_render.inverse());
    let cam = axes * camera_in_anchor;
    let pixel_angle = 2.0 * (fov_y as f64 * 0.5).tan() / view.render_size.1.max(1) as f64;
    let mut gpu = VsmClipmapGpu {
        rows: [0, 1, 2].map(|i| {
            let r = render_to_light.row(i);
            [r.x as f32, r.y as f32, r.z as f32, 0.0]
        }),
        view: view_index,
        level_count: config.levels,
        entry_base,
        lod_scale: (pixel_angle * 2f64.powf(config.lod_bias as f64) / config.finest_texel_m) as f32,
        filter_levels: config.filter_levels,
        coarse_from: config.levels.saturating_sub(config.coarse_levels),
        coarse_radius: config.coarse_radius,
        record,
        pad: [0; 4],
        levels: [VsmLevelGpu::default(); MAX_LEVELS],
    };
    for l in 0..config.levels as usize {
        let texel = config.finest_texel_m * 2f64.powi(l as i32);
        let cam_texel = glam::DVec2::new(cam.x, cam.y) / texel;
        let origin = (cam_texel / PAGE as f64).floor() - (WINDOW / 2) as f64;
        let page_m = texel * PAGE as f64;
        let z_page = (cam.z / page_m).floor();
        if origin.abs().max_element().max(z_page.abs()) > (1u64 << 30) as f64 {
            return Err(format!("the camera is {:.3e} m from the shadow anchor: too far for level {l}'s page grid", camera_in_anchor.length()));
        }
        // `VSM_BASE_DROP` in vsm.wesl: a new page's depth base, in page widths below the camera.
        let base_drop = page_m * (WINDOW / 4) as f64;
        gpu.levels[l] = VsmLevelGpu {
            cam: [(cam_texel.x - origin.x * PAGE as f64) as f32, (cam_texel.y - origin.y * PAGE as f64) as f32],
            origin: [origin.x as i32, origin.y as i32],
            texel: texel as f32,
            // Up to one more page width: the camera's place within its page.
            depth_range: (base_drop + page_m + config.caster_reach_m) as f32,
            z_page: z_page as i32,
            z_in_page: (cam.z - z_page * page_m) as f32,
        };
    }
    Ok(ClipmapPlan { key: ClipmapKey { view: view.id, light, anchor, toward }, gpu })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guards the decision that cached pages stay valid as the camera moves: a point at rest in
    /// the anchor keeps its exact window texel (origin × 128 + texel) whichever frame computes
    /// it, here with the camera 6,371 km from the anchor at the finest level.
    #[test]
    fn a_point_at_rest_keeps_its_texel_as_the_camera_moves() {
        let config = VirtualShadowConfig::default();
        let toward = DVec3::new(0.3, -0.4, 0.86).normalize();
        let light = light_from_anchor(toward);
        let point = DVec3::new(6.371e6, 1234.5, -77.25);
        let mut first = None;
        for step in 0..9 {
            let camera = point + DVec3::new(3.7, -1.13, 0.71) * step as f64 + DVec3::new(0.0, 0.0, 20.0);
            let cam = light * camera;
            let rel = light * (point - camera); // what the GPU forms from render positions
            let texel = config.finest_texel_m;
            let cam_texel = glam::DVec2::new(cam.x, cam.y) / texel;
            let origin = (cam_texel / PAGE as f64).floor() - (WINDOW / 2) as f64;
            let in_window = (glam::DVec2::new(rel.x, rel.y) / texel).as_vec2() + (cam_texel - origin * PAGE as f64).as_vec2();
            let absolute = origin * PAGE as f64 + in_window.as_dvec2();
            match first {
                None => first = Some(absolute),
                Some(f) => assert!((absolute - f).abs().max_element() < 2e-3, "texel moved by {:?}", absolute - f),
            }
        }
    }
}
