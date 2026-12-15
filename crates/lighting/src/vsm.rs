//! Virtual shadow maps: one shadow method for every light at every distance.
//!
//! The method is Unreal Engine 5's (virtual shadow maps, 2021): each shadowed light gets, per
//! camera view, a clipmap of levels whose texels double outward from the camera, each level a
//! virtual 16,384² map split into 128² pages. Only the pages this frame's pixels read are given
//! physical memory (a shared pool) and drawn, so a shadow texel matches a screen pixel at every
//! distance. Drawn pages are cached: the light's axes and the page grid are fixed to an anchor
//! at rest with the receivers, so a page stays valid while the camera moves.
//!
//! Generally, a *virtual map* is a descriptor ([`VsmMapGpu`]: kind, the render → light rows, the
//! view, the light record, filter parameters) and a run of levels ([`VsmLevelGpu`]), each a grid
//! of pages with its own width and its own run of page-table entries. Both live in storage
//! arrays of any length, so the number of maps is limited by the page-table budget
//! ([`VirtualShadowConfig::page_table_entries`]), not by a constant. Two kinds exist:
//! - the **clipmap** (directional lights): levels of 128 × 128 pages whose window slides with
//!   the camera;
//! - the **perspective face** (local lights): a pinhole view from the light's centre along one
//!   axis, levels of (128 >> level)² pages covering the face's tangent range with texels
//!   doubling per level, depth stored as near / z. Fixed to the light's anchor space (the
//!   light's own by default) and independent of the camera. A sphere light has six faces, a
//!   rectangle five, a spot light one (cone half-angle up to 45°) or the cube faces its cone
//!   reaches; a receiver reads the face its dominant axis from the light selects. Each face
//!   reaches past its cube edge by what a filter reads (a guard band), so a lookup near an edge
//!   finds texels in its own face.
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
use render_core::precision::Pose;
use render_core::{Projection, ViewInfo};

/// Texels per page side (`VSM_PAGE`).
pub const PAGE: u32 = 128;
/// Pages per level window side (`VSM_WINDOW`).
pub const WINDOW: u32 = 128;
/// Page-table entries per clipmap level.
pub const CLIPMAP_LEVEL_ENTRIES: u32 = WINDOW * WINDOW;
/// Levels per map at most (`VSM_MAX_LEVELS`).
pub const MAX_LEVELS: usize = 16;
/// `VsmMapGpu::kind` of a clipmap (`VSM_KIND_CLIPMAP`): orthographic levels whose windows slide
/// with the camera.
pub const KIND_CLIPMAP: u32 = 0;
/// `VsmMapGpu::kind` of a perspective face of a local light (`VSM_KIND_FACE`).
pub const KIND_FACE: u32 = 1;
/// Levels a face has at most (`VirtualShadowConfig::face_levels`). Level `l` has texels of
/// `2^l / 16,384` of the face's tangent range; up to level 7 that is a grid of `128 >> l` pages
/// across the face, and from level 7 on a single page that covers `2^(l − 7)` times the face's
/// range (the texel keeps doubling, the page's window widens past the face's edges up to 88° off
/// its axis at level 11). A level's filter reach is five texels, so the widest penumbra a face
/// can soften is five texels of its coarsest level: 9% of the distance along the axis at level
/// 7, 1.4 times it at level 11. A caster is never nearer the light's centre than its emitter's
/// radius, which bounds penumbra / distance by about the light's radius over that, so twelve
/// levels reach every geometry an emitter can have.
pub const MAX_FACE_LEVELS: u32 = 12;
/// The coarsest face level that still covers only the face itself: one page, 128 texels across
/// its tangent range. Beyond it the single page's window widens.
pub const FACE_BOUNDED_LEVEL: u32 = 7;
/// Texels a lookup's filter may read around its centre (`VSM_FILTER_REACH`).
pub const FILTER_REACH: f64 = 6.0;
/// `LightRecordGpu::vsm` of a light without a map.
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
    /// Page-table entries, shared by every map of every shadowed light and view (20 bytes each).
    /// A clipmap uses `levels × 16,384`. A light whose map doesn't fit in what is left is
    /// reported and unshadowed; changing this drops every cached page.
    pub page_table_entries: u32,
    /// Pages drawn per frame at most; more wait for later frames (a coarser level stands in).
    /// At least the pool's pages ([`VirtualShadowConfig::pool_pages`]): then every resident page
    /// can be drawn in one frame, so a light that turned never leaves part of a map drawn along
    /// its old direction while the rest is drawn along the new one.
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
    /// Levels per perspective face of a local light, 1 to [`MAX_FACE_LEVELS`]: level `l` is a
    /// grid of `128 >> l` pages across (one page from level 7 on, its window widening), so a
    /// face uses at most [`face_entries`] page-table entries (a sphere light six times that).
    /// The finest texel is `2 × tan(half-angle) / 16,384` of the distance from the light, and
    /// the coarsest sets the widest penumbra a face can soften (see [`MAX_FACE_LEVELS`]).
    pub face_levels: u32,
    /// The nearest a caster may be drawn to a local light, metres; an emitter's own radius
    /// where it is larger. Depth is near / z in 32-bit floating point, so the near plane costs
    /// no precision where it is.
    pub face_near_m: f64,
    /// Keep drawn pages across frames, redrawing a page only when it is new or its casters
    /// changed. Off: every requested page is drawn every frame.
    pub cache: bool,
    /// Frames a page nobody asks for is kept (while the pool has room).
    pub retain_frames: u32,
}

impl Default for VirtualShadowConfig {
    /// 16 levels from 1/256 m (3.9 mm) to 128 m texels, 12 levels per face, a 5,888² pool (46² = 2,116 pages, 132 MiB: the peak requested on the sandbox with 13 shadowed lamps was 1,378 pages, on the dusk cut 1,312),
    /// a page table of four 16-level clipmaps (1,048,576 entries, 20 MiB), 2,116 page draws per
    /// frame, three filter levels, 200 km caster reach.
    fn default() -> Self {
        VirtualShadowConfig {
            levels: 16,
            finest_texel_m: 1.0 / 256.0,
            pool_size: 5888,
            page_table_entries: 4 * 16 * CLIPMAP_LEVEL_ENTRIES,
            max_draws: 2116,
            lod_bias: 0.0,
            filter_levels: 3,
            coarse_levels: 3,
            coarse_radius: 2,
            caster_reach_m: 200_000.0,
            face_levels: MAX_FACE_LEVELS,
            face_near_m: 0.01,
            cache: true,
            retain_frames: 120,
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
        // Word indices into the table (5 per entry, then the level bias) stay below 2³².
        if self.page_table_entries == 0 || self.page_table_entries > (u32::MAX - 16) / 5 {
            return Err(format!("virtual shadows: {} page-table entries; 1 to {}", self.page_table_entries, (u32::MAX - 16) / 5));
        }
        if self.face_levels == 0 || self.face_levels > MAX_FACE_LEVELS {
            return Err(format!("virtual shadows: {} face levels; 1 to {MAX_FACE_LEVELS}", self.face_levels));
        }
        if !(self.face_near_m.is_finite() && self.face_near_m > 0.0) {
            return Err("virtual shadows: the face near distance must be positive".into());
        }
        if self.max_draws < self.pool_pages() {
            return Err(format!("virtual shadows: max_draws {} is below the pool's {} pages (a turned light redraws every resident page in one frame)", self.max_draws, self.pool_pages()));
        }
        if !(self.caster_reach_m.is_finite() && self.caster_reach_m > 0.0) || !self.lod_bias.is_finite() {
            return Err("virtual shadows: caster reach must be positive and the bias finite".into());
        }
        Ok(())
    }
}

/// Page-table entries a face of `levels` levels uses: `(128 >> l)²` per level, one at least.
pub fn face_entries(levels: u32) -> u32 {
    (0..levels).map(|l| ((WINDOW >> l).max(1)).pow(2)).sum()
}

/// `VsmLevel` in `vsm.wesl` (48 bytes).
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
    /// First page-table entry of this level.
    pub entry_base: u32,
    /// Page-grid width: `pages²` entries from `entry_base`.
    pub pages: u32,
    /// The map this level belongs to.
    pub map: u32,
    /// The map's kind (`KIND_*`). A face's `cam` is its centre texel, `texel` the tangent of
    /// one texel, `depth_range` the near distance.
    pub kind: u32,
}

/// `VsmMap` in `vsm.wesl` (96 bytes): one virtual map's descriptor.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct VsmMapGpu {
    /// Render axes → light axes (rows), and each row's shift w: zero for a clipmap, and for a
    /// face the light's position in the face's axes (a point is `rows · p + w`).
    pub rows: [[f32; 4]; 3],
    /// [`KIND_CLIPMAP`] or [`KIND_FACE`].
    pub kind: u32,
    /// The camera view.
    pub view: u32,
    /// Levels in use.
    pub level_count: u32,
    /// Index of level 0 in the level array.
    pub first_level: u32,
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
    /// Face: metres from the light past which nothing is lit (its range).
    pub reach: f32,
    /// Face: how many consecutive maps, this one first, belong to the light.
    pub faces: u32,
    /// Face: a receiver belongs to it while |x|, |y| ≤ this × its distance along the axis.
    pub dominant: f32,
}

/// `VsmHeader` in `vsm.wesl` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct VsmHeaderGpu {
    /// Maps this frame.
    pub map_count: u32,
    /// Levels of every map; their entry bases rise with the level index.
    pub level_count: u32,
    /// One past the last page-table entry any map uses (runs may leave gaps between them).
    pub used_entries: u32,
    /// Page-table entries the table holds (their stamps follow them).
    pub entries: u32,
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
    /// Padding.
    pub pad: u32,
}

/// What `VsmParams` and the level array hold this frame: the header, then the map descriptors
/// (`VsmParams`, from [`HEADER_BYTES`]), and the levels of every map in order.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct VsmTables {
    pub(crate) header: VsmHeaderGpu,
    pub(crate) maps: Vec<VsmMapGpu>,
    pub(crate) levels: Vec<VsmLevelGpu>,
}

impl VsmTables {
    /// Forgets every map, keeping the rest of the header.
    pub(crate) fn clear(&mut self) {
        self.maps.clear();
        self.levels.clear();
        self.header.map_count = 0;
        self.header.level_count = 0;
        self.header.used_entries = 0;
    }

    /// Appends a map after the maps already here: its levels follow theirs, and its page-table
    /// entries start at `first_entry` (a run from [`EntryRuns`]; runs of different maps may leave
    /// gaps between them). `levels` count their `entry_base` from the map's first entry.
    pub(crate) fn push(&mut self, map: &VsmMapGpu, levels: &[VsmLevelGpu], first_entry: u32) {
        let index = self.maps.len() as u32;
        self.maps.push(VsmMapGpu { first_level: self.levels.len() as u32, ..*map });
        self.levels.extend(levels.iter().map(|l| VsmLevelGpu { entry_base: first_entry + l.entry_base, map: index, ..*l }));
        self.header.map_count += 1;
        self.header.level_count = self.levels.len() as u32;
        self.header.used_entries = self.header.used_entries.max(first_entry + levels.iter().map(|l| l.pages * l.pages).sum::<u32>());
    }

    /// The levels of map `ci`.
    pub(crate) fn map_levels(&self, ci: usize) -> &[VsmLevelGpu] {
        let m = &self.maps[ci];
        &self.levels[m.first_level as usize..(m.first_level + m.level_count) as usize]
    }
}

/// Bytes of `VsmHeader`; the map descriptors follow it in the parameter buffer.
pub const HEADER_BYTES: u64 = 48;
/// Bytes of one `VsmMap`.
pub const MAP_BYTES: u64 = 96;
/// Bytes of one `VsmLevel`.
pub const LEVEL_BYTES: u64 = 48;
/// Bytes of one `VsmDraw`, per listed page.
pub const DRAW_BYTES: u64 = 32;

/// `VSM_CACHE`.
pub const FLAG_CACHE: u32 = 1;

const _: () = assert!(std::mem::size_of::<VsmLevelGpu>() as u64 == LEVEL_BYTES);
const _: () = assert!(std::mem::size_of::<VsmMapGpu>() as u64 == MAP_BYTES);
const _: () = assert!(std::mem::size_of::<VsmHeaderGpu>() as u64 == HEADER_BYTES);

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
    /// Times every cached page was dropped (first use, a resize or new buffers, a change of
    /// configuration, caster changes past what `ShadowCasterChanges` holds, a table too
    /// fragmented for a new map), since lighting was registered. A light that moved or turned,
    /// or one that came or went, touches only its own maps' pages and counts nothing here.
    pub resets: u32,
    /// `resets` by cause, in the order of [`RESET_CAUSES`].
    pub reset_causes: [u32; RESET_CAUSES.len()],
    /// Page-table entries the maps planned for the last frame use (of the configured budget).
    pub entries: u32,
    /// Caster spheres reported changed in the last frame (`ShadowCasterChanges`).
    pub changed_casters: u32,
    /// Page rectangles the last frame's invalidation made: from changed casters, and from
    /// spaces that moved relative to a map's anchor. A rectangle that holds resident, requested
    /// pages makes them redraw.
    pub invalid_rects: [u32; 2],
    /// Page-table ranges released (their pages freed) since lighting was registered: a map that
    /// went away, or a face or clipmap that no longer fits its run.
    pub released: u32,
    /// Maps redrawn in place since lighting was registered: a light that moved or turned.
    pub redrawn: u32,
}

/// Why every cached page was dropped (the indices of [`VsmStats::reset_causes`]).
pub const RESET_CAUSES: [&str; 5] = [
    "first use, new buffers or a new configuration",
    "the maps found no gap in the page table or changed too many at once",
    "the caster change list was full",
    "the changed casters' page rectangles did not fit",
    "casters' spaces overflowed or moved with no bound, or no view was marked",
];
pub(crate) const RESET_FIRST_USE: usize = 0;
pub(crate) const RESET_PLACEMENT: usize = 1;
pub(crate) const RESET_CHANGES_FULL: usize = 2;
pub(crate) const RESET_RECTS_FULL: usize = 3;
pub(crate) const RESET_SPACES: usize = 4;
pub(crate) const RESET_NO_VIEW: usize = 4;

impl VsmStats {
    /// From the free-page buffer's counter words (`VSM_FREE` .. `VSM_NEEDED`).
    pub(crate) fn from_words(w: &[u32]) -> Self {
        VsmStats { free: w[0], overflow: w[2], dirty: w[3], pending: w[4], resident: w[5], requested: w[6], needed: w[7], peak_drawn: w[12], peak_pending: w[13], level_bias: f32::from_bits(w[14]), resets: 0, reset_causes: [0; RESET_CAUSES.len()], entries: 0, changed_casters: 0, invalid_rects: [0; 2], released: 0, redrawn: 0 }
    }
}

/// Spheres per frame [`ShadowCasterChanges`] holds; more are merged into the nearest.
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

impl ShadowCasterSphere {
    /// The smallest sphere holding both (a hair larger for f32 rounding), of this one's view.
    fn merged(&self, other: &ShadowCasterSphere) -> ShadowCasterSphere {
        let d = ((self.center[0] - other.center[0]).powi(2) + (self.center[1] - other.center[1]).powi(2) + (self.center[2] - other.center[2]).powi(2)).sqrt();
        if d + other.radius <= self.radius {
            return *self;
        }
        if d + self.radius <= other.radius {
            return *other;
        }
        let radius = (d + self.radius + other.radius) * 0.5 * (1.0 + 1e-6);
        let t = (radius - self.radius) / d;
        let center = [0, 1, 2].map(|k| self.center[k] + (other.center[k] - self.center[k]) * t);
        ShadowCasterSphere { center, radius, view: self.view }
    }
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
    /// Adds a changed sphere. Past [`MAX_CASTER_CHANGES`] it is merged into the sphere of its
    /// view that grows least (a superset: some pages redraw that needed not, none stays stale);
    /// only a non-finite sphere, or one for a view with no sphere to merge into, drops every
    /// cached page.
    pub fn push(&mut self, view: u32, center: [f32; 3], radius: f32) {
        if !(center.iter().all(|c| c.is_finite()) && radius.is_finite() && radius >= 0.0) {
            self.overflow = true;
            return;
        }
        if self.count as usize >= MAX_CASTER_CHANGES {
            let new = ShadowCasterSphere { center, radius, view };
            let best = self.spheres[..self.count as usize].iter().enumerate().filter(|(_, s)| s.view == view).min_by(|a, b| a.1.merged(&new).radius.total_cmp(&b.1.merged(&new).radius).then((a.1.radius).total_cmp(&b.1.radius)));
            match best {
                Some((i, s)) => self.spheres[i] = s.merged(&new),
                None => self.overflow = true,
            }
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

/// Where whole spaces' casters are, for placing them relative to each clipmap's anchor. On the
/// blackboard like [`ShadowCasterChanges`]: a feature that draws casters adds, every frame
/// (changed or not), each space it casts from with a sphere in that space's own coordinates
/// that covers every caster it draws there (`include` merges spheres of one space, also across
/// features). Lighting keeps last frame's list and, per clipmap, where each space was in the
/// anchor's coordinates; a space that moved relative to the anchor (its own pose or any
/// ancestor's, the anchor's own motion, a driven vehicle, a spinning body) has its old and new
/// placement invalidated. [`ShadowCasterChanges`] still carries edits within a space (a mesh
/// added, removed, moved or rebuilt there); neither covers the other's job. A space with no
/// bound (infinite radius) that moves drops every cached page.
#[derive(Clone, Copy, Debug)]
pub struct ShadowCasterSpaces {
    count: u32,
    overflow: bool,
    entries: [Option<CasterSpace>; MAX_CASTER_SPACES],
}

/// Spaces per frame [`ShadowCasterSpaces`] holds; more drop every cached page.
pub const MAX_CASTER_SPACES: usize = 128;

/// One space's casters: a sphere in the space's own coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CasterSpace {
    pub(crate) space: render_core::SpaceId,
    pub(crate) center: DVec3,
    pub(crate) radius: f64,
}

impl Default for ShadowCasterSpaces {
    fn default() -> Self {
        ShadowCasterSpaces { count: 0, overflow: false, entries: [None; MAX_CASTER_SPACES] }
    }
}

impl ShadowCasterSpaces {
    /// Forgets every entry, keeping nothing from before.
    pub fn clear(&mut self) {
        self.count = 0;
        self.overflow = false;
    }

    /// Adds a sphere (in `space`'s coordinates, metres) that covers casters drawn from `space`;
    /// merged with an earlier one of the same space into the smallest sphere holding both. A
    /// non-finite or negative sphere counts as unbounded.
    pub fn include(&mut self, space: render_core::SpaceId, center: DVec3, radius: f64) {
        let (center, radius) = if center.is_finite() && radius >= 0.0 { (center, radius) } else { (DVec3::ZERO, f64::INFINITY) };
        if let Some(e) = self.entries[..self.count as usize].iter_mut().flatten().find(|e| e.space == space) {
            let d = (center - e.center).length();
            if d + radius <= e.radius {
                return;
            }
            if d + e.radius <= radius {
                e.center = center;
                e.radius = radius;
                return;
            }
            let r = (d + e.radius + radius) * 0.5;
            e.center += (center - e.center) * ((r - e.radius) / d);
            e.radius = r;
            return;
        }
        if self.count as usize >= MAX_CASTER_SPACES {
            self.overflow = true;
            return;
        }
        self.entries[self.count as usize] = Some(CasterSpace { space, center, radius });
        self.count += 1;
    }

    /// The spaces and their spheres.
    pub fn iter(&self) -> impl Iterator<Item = (render_core::SpaceId, DVec3, f64)> + '_ {
        self.entries[..self.count as usize].iter().flatten().map(|e| (e.space, e.center, e.radius))
    }

    pub(crate) fn entries(&self) -> impl Iterator<Item = &CasterSpace> {
        self.entries[..self.count as usize].iter().flatten()
    }

    /// Whether more spaces were added than the table holds.
    pub fn overflowed(&self) -> bool {
        self.overflow
    }
}

/// Where every space of one world is in an anchor's coordinates this frame, by space slot.
#[derive(Debug, Default)]
pub(crate) struct AnchorPoses {
    pub(crate) anchor: Option<render_core::SpaceId>,
    poses: Vec<Option<(u32, Pose)>>,
}

impl AnchorPoses {
    /// Refills with every space's pose in `anchor`'s coordinates (none for one in another world).
    pub(crate) fn fill(&mut self, spaces: &render_core::Spaces, anchor: render_core::SpaceId) {
        self.anchor = Some(anchor);
        self.poses.clear();
        for id in spaces.iter() {
            let slot = id.index() as usize;
            if self.poses.len() <= slot {
                self.poses.resize(slot + 1, None);
            }
            self.poses[slot] = spaces.pose_relative_to(id, anchor).ok().map(|p| (id.generation(), p));
        }
    }

    fn get(&self, space: render_core::SpaceId) -> Option<Pose> {
        self.poses.get(space.index() as usize).copied().flatten().filter(|(g, _)| *g == space.generation()).map(|(_, p)| p)
    }
}

/// Page rectangles one frame's caster changes cover, at most: past it each level's rectangles
/// are merged into one, and only a list that cannot be halved that way redraws every page.
pub(crate) const MAX_INVALID_RECTS: usize = 8192;

/// Merges the rectangles of each level into their bounding rectangle, in place (each level
/// keeps one, the first's place). A superset: pages between the merged rectangles are redrawn
/// too if they are resident and asked for, which costs a redraw and loses nothing.
pub(crate) fn coalesce_rects(out: &mut Vec<[u32; 4]>) {
    out.sort_by_key(|r| r[0]);
    let mut merged: Vec<[u32; 4]> = Vec::with_capacity(out.len() / 2);
    for r in out.iter() {
        match merged.last_mut() {
            Some(m) if m[0] == r[0] => {
                let (lo, hi) = ([m[1] & 0xffff, m[1] >> 16], [m[2] & 0xffff, m[2] >> 16]);
                let (rl, rh) = ([r[1] & 0xffff, r[1] >> 16], [r[2] & 0xffff, r[2] >> 16]);
                m[1] = lo[0].min(rl[0]) | lo[1].min(rl[1]) << 16;
                m[2] = hi[0].max(rh[0]) | hi[1].max(rh[1]) << 16;
            }
            _ => merged.push(*r),
        }
    }
    *out = merged;
}

/// Makes room in a full rectangle list: merges each level's rectangles ([`coalesce_rects`]).
/// `false` when the merged list still fills more than three quarters of it (a list of that many
/// levels would merge again at every rectangle after).
fn make_room(out: &mut Vec<[u32; 4]>) -> bool {
    if out.len() < MAX_INVALID_RECTS {
        return true;
    }
    coalesce_rects(out);
    out.len() <= MAX_INVALID_RECTS * 3 / 4
}

/// The window pages of each level a sphere's shadow can fall in (its footprint along the
/// light), as `vec4u(level, x0 | y0 << 16, x1 | y1 << 16, 0)` with inclusive corners; `level`
/// indexes the level array. `false` when they don't fit in `out`.
pub(crate) fn invalid_rects(params: &VsmTables, sphere: &ShadowCasterSphere, out: &mut Vec<[u32; 4]>) -> bool {
    (0..params.maps.len()).filter(|&ci| params.maps[ci].view == sphere.view).all(|ci| map_rects(params, ci, sphere.center, sphere.radius, out))
}

/// [`invalid_rects`] for one map: a sphere (render space of the map's view).
fn map_rects(params: &VsmTables, ci: usize, p: [f32; 3], radius: f32, out: &mut Vec<[u32; 4]>) -> bool {
    if params.maps[ci].kind == KIND_FACE {
        face_rects(params, ci, p, radius, out)
    } else {
        clipmap_rects(params, ci, p, radius, out)
    }
}

/// [`invalid_rects`] for one face: the pages of each level the sphere's tangent range covers,
/// all of them when the sphere reaches the near plane.
fn face_rects(params: &VsmTables, ci: usize, p: [f32; 3], radius: f32, out: &mut Vec<[u32; 4]>) -> bool {
    let c = &params.maps[ci];
    let lp = [0, 1, 2].map(|i| c.rows[i][0] * p[0] + c.rows[i][1] * p[1] + c.rows[i][2] * p[2] + c.rows[i][3]);
    let along = -lp[2];
    // Render-space f32 rounding at the sphere's distance.
    let r = radius * (1.0 + 1e-5) + 1e-6 * (p.iter().chain(&lp).map(|v| v.abs()).fold(0.0, f32::max));
    let near = params.map_levels(ci)[0].depth_range;
    if along + r < near {
        return true; // wholly behind the light, or nearer than anything is drawn
    }
    for (l, lv) in params.map_levels(ci).iter().enumerate() {
        let w = lv.pages - 1;
        let (lo, hi) = if along - r <= near {
            ([0, 0], [w, w])
        } else {
            // x / d over the box x ± r, d ± r is extremal at its corners.
            let range = |x: f32| {
                let t = [(x - r) / (along - r), (x - r) / (along + r), (x + r) / (along - r), (x + r) / (along + r)];
                (t.iter().cloned().fold(f32::INFINITY, f32::min), t.iter().cloned().fold(f32::NEG_INFINITY, f32::max))
            };
            let (x, y) = (range(lp[0]), range(lp[1]));
            // A texel of margin for rasterization.
            let page = |t: f32, cam: f32, side: f32| ((t / lv.texel + cam + side) / PAGE as f32).floor();
            let (x0, x1) = (page(x.0, lv.cam[0], -1.0), page(x.1, lv.cam[0], 1.0));
            let (y0, y1) = (page(y.0, lv.cam[1], -1.0), page(y.1, lv.cam[1], 1.0));
            if x1 < 0.0 || y1 < 0.0 || x0 > w as f32 || y0 > w as f32 {
                continue;
            }
            ([x0.max(0.0) as u32, y0.max(0.0) as u32], [(x1.min(w as f32)) as u32, (y1.min(w as f32)) as u32])
        };
        if !make_room(out) {
            return false;
        }
        out.push([c.first_level + l as u32, lo[0] | lo[1] << 16, hi[0] | hi[1] << 16, 0]);
    }
    true
}

/// [`invalid_rects`] for one clipmap: a sphere (render space of the clipmap's view).
fn clipmap_rects(params: &VsmTables, ci: usize, p: [f32; 3], radius: f32, out: &mut Vec<[u32; 4]>) -> bool {
    let c = &params.maps[ci];
    let x = c.rows[0][0] * p[0] + c.rows[0][1] * p[1] + c.rows[0][2] * p[2];
    let y = c.rows[1][0] * p[0] + c.rows[1][1] * p[1] + c.rows[1][2] * p[2];
    // Render-space f32 rounding at the sphere's distance, and a texel for rasterization.
    let r = radius * (1.0 + 1e-5) + 1e-6 * p.iter().map(|v| v.abs()).fold(0.0, f32::max);
    for (l, lv) in params.map_levels(ci).iter().enumerate() {
        let reach = r / lv.texel + 1.0;
        let lo = [((x / lv.texel + lv.cam[0] - reach) / PAGE as f32).floor(), ((y / lv.texel + lv.cam[1] - reach) / PAGE as f32).floor()];
        let hi = [((x / lv.texel + lv.cam[0] + reach) / PAGE as f32).floor(), ((y / lv.texel + lv.cam[1] + reach) / PAGE as f32).floor()];
        let w = (WINDOW - 1) as f32;
        if hi[0] < 0.0 || hi[1] < 0.0 || lo[0] > w || lo[1] > w {
            continue;
        }
        if !make_room(out) {
            return false;
        }
        let (x0, y0) = (lo[0].max(0.0) as u32, lo[1].max(0.0) as u32);
        let (x1, y1) = (hi[0].min(w) as u32, hi[1].min(w) as u32);
        out.push([c.first_level + l as u32, x0 | y0 << 16, x1 | y1 << 16, 0]);
    }
    true
}

/// The page rectangles under spaces that moved relative to a clipmap's anchor since the pages
/// were drawn: each space listed last frame whose pose in the anchor (`before` last frame,
/// `now` this) differs bitwise has its old sphere invalidated where it was and this frame's
/// (if it still casts) where it is. A space missing from either pose table, or from this
/// frame's list, gains or loses casters, which `ShadowCasterChanges` reports. `false` when the
/// rectangles don't fit or a moved space has no bound: every cached page must go.
pub(crate) fn moved_space_rects(
    params: &VsmTables,
    ci: usize,
    plan: &MapPlan,
    before: &AnchorPoses,
    now: &AnchorPoses,
    spaces_before: &ShadowCasterSpaces,
    spaces_now: &ShadowCasterSpaces,
    out: &mut Vec<[u32; 4]>,
) -> bool {
    for old in spaces_before.entries() {
        let (Some(was), Some(is)) = (before.get(old.space), now.get(old.space)) else { continue };
        if was == is {
            continue;
        }
        let current = spaces_now.entries().find(|e| e.space == old.space);
        for (sphere, pose) in std::iter::once((old, was)).chain(current.map(|c| (c, is))) {
            if !sphere.radius.is_finite() {
                return false;
            }
            // In the anchor's coordinates, then render space for this frame's camera.
            let render = plan.anchor_to_render * (pose.to_world(sphere.center) - plan.camera);
            if !map_rects(params, ci, render.as_vec3().to_array(), sphere.radius as f32, out) {
                return false;
            }
        }
    }
    true
}

/// What a map's cached pages depend on: when any of it changes, that map's pages are redrawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MapKey {
    pub(crate) view: render_core::ViewId,
    pub(crate) light: crate::LightId,
    pub(crate) anchor: render_core::SpaceId,
    /// Which of the light's faces (0 for a clipmap).
    pub(crate) face: u32,
    /// A clipmap: unit direction toward the light in the anchor's axes. A face: the light's
    /// position in the anchor's.
    pub(crate) toward: DVec3,
    /// A face: its axes in the anchor's (identity for a clipmap).
    pub(crate) frame: DQuat,
    /// A face: tangent of its half-angle, near distance, reach (zeros for a clipmap).
    pub(crate) shape: [f64; 3],
}

/// How far a cache key's light place (relative to its distance from the anchor) and axes may
/// differ from the drawn ones and still count as the same: rounding of a few f64 ulps through
/// the space tree, about 10⁻¹² of the distance (a micrometre at 1,000 km).
const KEY_NOISE: f64 = 1e-12;

impl MapKey {
    /// Pages drawn under `self` are valid under `other`: the same light, anchor and shape, in
    /// the same direction or place.
    ///
    /// The light's place and axes are derived each frame through the root of the space tree, so
    /// they carry rounding noise when their space turns or moves (`q⁻¹ q` is not exactly the
    /// identity): they are compared to [`KEY_NOISE`], relative to the place's distance from the
    /// anchor, which is far below what changes a texel.
    pub(crate) fn same_pages(&self, other: &MapKey) -> bool {
        let scale = KEY_NOISE * self.toward.length().max(other.toward.length()).max(1.0);
        let frame = self.frame.abs_diff_eq(other.frame, KEY_NOISE) || self.frame.abs_diff_eq(-other.frame, KEY_NOISE);
        self.view == other.view
            && self.light == other.light
            && self.anchor == other.anchor
            && self.face == other.face
            && self.toward.abs_diff_eq(other.toward, scale)
            && frame
            && self.shape == other.shape
    }

    /// The same view, light, anchor and face.
    pub(crate) fn same_source(&self, view: render_core::ViewId, light: crate::LightId, anchor: render_core::SpaceId, face: u32) -> bool {
        self.view == view && self.light == light && self.anchor == anchor && self.face == face
    }
}

/// The rotation from the anchor's axes to the light's: the light looks down its −z, toward the
/// scene; +z points at the light. The up hint is the anchor's +z, or +x near its pole, so the
/// basis turns smoothly as the light moves.
fn light_from_anchor(toward: DVec3) -> DQuat {
    let z = toward.normalize();
    let hint = if z.z.abs() < 0.99 { DVec3::Z } else { DVec3::X };
    let x = hint.cross(z).normalize();
    let y = z.cross(x);
    // Columns x, y, z are the light's axes in the anchor's; the inverse maps anchor to light.
    DQuat::from_mat3(&DMat3::from_cols(x, y, z)).inverse()
}

/// Page-table ranges released per frame at most (`vsm_release`); more drops every cached page.
/// The shader's `REDRAWS_AT` is this: the levels to redraw follow the ranges in the same buffer.
pub const MAX_RELEASES: usize = 1024;

/// Maps redrawn in place per frame at most (`vsm_redraw`, one workgroup per map); more drops
/// every cached page.
pub const MAX_REDRAWS: usize = 1024;

/// Maps whose drawn-page count each frame is counted for ([`VsmStats`] readback).
pub const MAX_COUNTED_MAPS: u32 = 256;

/// One map's place in the page table, and the key its pages were drawn under.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EntryRun {
    pub(crate) key: MapKey,
    pub(crate) first: u32,
    pub(crate) entries: u32,
}

/// Which page-table entries each map owns, kept between frames so a map's entries (and the
/// pages they hold) stay where they are while other maps come and go or change.
///
/// A map is its view, light, anchor and face; it keeps its run while its entry count holds.
/// A map whose light moved or turned, or whose shape changed, keeps its run and its pages and
/// is redrawn in place against the new geometry (`vsm_redraw`): a clipmap against the new
/// direction, a face against the light's new place, axes and range. A map that went away
/// releases its run (its pages freed, its entries cleared); a new map takes the first gap that
/// fits. Nothing else is touched.
#[derive(Debug, Default)]
pub(crate) struct EntryRuns {
    runs: Vec<EntryRun>,
}

impl EntryRuns {
    /// The maps of the last frame planned, with the keys their pages were drawn under.
    pub(crate) fn runs(&self) -> &[EntryRun] {
        &self.runs
    }

    /// Forgets every run: for a change of configuration or a global reset, when all entries
    /// are cleared anyway.
    pub(crate) fn clear(&mut self) {
        self.runs.clear();
    }

    /// Places this frame's `plans` within `budget` entries. Appends to `releases` the
    /// `[first, count]` ranges whose entries and pages must be cleared before this frame's
    /// marking, and returns each plan's first entry, in plan order, and the plans (indices)
    /// whose resident pages must be redrawn in place. `None`: everything was placed again from
    /// entry 0 and the caller must reset every page: a map found no gap (the free entries are
    /// too fragmented), more than [`MAX_RELEASES`] ranges would be released, or more than
    /// [`MAX_REDRAWS`] maps would be redrawn in one frame.
    pub(crate) fn assign(&mut self, plans: &[MapPlan], budget: u32, releases: &mut Vec<[u32; 2]>) -> Option<(Vec<u32>, Vec<usize>)> {
        let mut redraw = Vec::new();
        let start = releases.len();
        let mut kept: Vec<Option<EntryRun>> = vec![None; plans.len()];
        let mut taken = vec![false; self.runs.len()];
        for (p, plan) in plans.iter().enumerate() {
            let k = plan.key;
            let entries = plan.entries();
            let found = self.runs.iter().enumerate().find(|(i, r)| !taken[*i] && r.entries == entries && r.key.same_source(k.view, k.light, k.anchor, k.face));
            if let Some((i, r)) = found {
                taken[i] = true;
                if !r.key.same_pages(&k) {
                    redraw.push(p);
                    kept[p] = Some(EntryRun { key: k, ..*r });
                } else {
                    kept[p] = Some(*r);
                }
            }
        }
        for (r, _) in self.runs.iter().zip(&taken).filter(|(_, t)| !**t) {
            releases.push([r.first, r.entries]);
        }
        // The gaps between the runs kept, in order.
        let mut occupied: Vec<[u32; 2]> = kept.iter().flatten().map(|r| [r.first, r.entries]).collect();
        occupied.sort_unstable();
        let mut gaps = Vec::new();
        let mut at = 0;
        for [first, entries] in occupied {
            if first > at {
                gaps.push([at, first - at]);
            }
            at = first + entries;
        }
        if at < budget {
            gaps.push([at, budget - at]);
        }
        let mut placed = true;
        for (p, plan) in plans.iter().enumerate() {
            if kept[p].is_some() {
                continue;
            }
            let entries = plan.entries();
            let Some(gap) = gaps.iter_mut().find(|g| g[1] >= entries) else {
                placed = false;
                break;
            };
            kept[p] = Some(EntryRun { key: plan.key, first: gap[0], entries });
            *gap = [gap[0] + entries, gap[1] - entries];
        }
        if !placed || releases.len() - start > MAX_RELEASES || redraw.len() > MAX_REDRAWS {
            releases.truncate(start);
            let mut next = 0;
            self.runs = plans
                .iter()
                .map(|plan| {
                    let run = EntryRun { key: plan.key, first: next, entries: plan.entries() };
                    next += run.entries;
                    run
                })
                .collect();
            return None;
        }
        self.runs = kept.into_iter().flatten().collect();
        Some((self.runs.iter().map(|r| r.first).collect(), redraw))
    }
}

/// One clipmap planned for this frame. Its levels' `entry_base`s count from the map's own first
/// entry, and `map.first_level` is 0 until [`VsmTables::push`] places it among the others.
#[derive(Clone, Debug)]
pub(crate) struct MapPlan {
    pub(crate) key: MapKey,
    pub(crate) map: VsmMapGpu,
    pub(crate) levels: Vec<VsmLevelGpu>,
    /// The camera in the anchor's coordinates, and the anchor's axes → render axes, this frame.
    pub(crate) camera: DVec3,
    pub(crate) anchor_to_render: DQuat,
}

impl MapPlan {
    /// Page-table entries the plan's levels use.
    pub(crate) fn entries(&self) -> u32 {
        self.levels.iter().map(|l| l.pages * l.pages).sum()
    }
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
) -> Result<MapPlan, String> {
    let Projection::Perspective { fov_y, .. } = view.camera.projection else {
        return Err("virtual shadows need a perspective view".into());
    };
    let toward = (anchor_to_render.inverse() * toward_render).normalize();
    let axes = light_from_anchor(toward);
    // Render axes → light axes.
    let render_to_light = DMat3::from_quat(axes) * DMat3::from_quat(anchor_to_render.inverse());
    let cam = axes * camera_in_anchor;
    let pixel_angle = 2.0 * (fov_y as f64 * 0.5).tan() / view.render_size.1.max(1) as f64;
    let map = VsmMapGpu {
        rows: [0, 1, 2].map(|i| {
            let r = render_to_light.row(i);
            [r.x as f32, r.y as f32, r.z as f32, 0.0]
        }),
        kind: KIND_CLIPMAP,
        view: view_index,
        level_count: config.levels,
        first_level: 0,
        lod_scale: (pixel_angle * 2f64.powf(config.lod_bias as f64) / config.finest_texel_m) as f32,
        filter_levels: config.filter_levels,
        coarse_from: config.levels.saturating_sub(config.coarse_levels),
        coarse_radius: config.coarse_radius,
        record,
        reach: 0.0,
        faces: 0,
        dominant: 0.0,
    };
    let mut levels = Vec::with_capacity(config.levels as usize);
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
        levels.push(VsmLevelGpu {
            cam: [(cam_texel.x - origin.x * PAGE as f64) as f32, (cam_texel.y - origin.y * PAGE as f64) as f32],
            origin: [origin.x as i32, origin.y as i32],
            texel: texel as f32,
            // Up to one more page width: the camera's place within its page.
            depth_range: (base_drop + page_m + config.caster_reach_m) as f32,
            z_page: z_page as i32,
            z_in_page: (cam.z - z_page * page_m) as f32,
            entry_base: l as u32 * CLIPMAP_LEVEL_ENTRIES,
            pages: WINDOW,
            map: 0,
            kind: KIND_CLIPMAP,
        });
    }
    Ok(MapPlan { key: MapKey { view: view.id, light, anchor, face: 0, toward, frame: DQuat::IDENTITY, shape: [0.0; 3] }, map, levels, camera: camera_in_anchor, anchor_to_render })
}

/// How far a local light's shadows reach around it: which cube faces its maps cover.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum FaceShape {
    /// Every direction.
    Sphere,
    /// A cone about the frame's +z, `outer` radians from the axis.
    Spot { outer: f64 },
    /// The half space in front of the frame's xy plane (+z).
    Rect,
}

/// A local light as [`plan_faces`] needs it, in the anchor's coordinates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LocalShadow {
    pub(crate) shape: FaceShape,
    /// The light's centre.
    pub(crate) position: DVec3,
    /// The light's axes in the anchor's: +z is a spot's axis or a rectangle's normal.
    pub(crate) frame: DQuat,
    /// An emitting sphere's radius (nothing is drawn nearer than it), else 0.
    pub(crate) radius: f64,
    /// Metres past which the light contributes nothing.
    pub(crate) range: f64,
}

/// Each cube face's (right, up, forward) in the light's frame; right × up = forward. A face's
/// light-space z points back toward the light (−forward), like a clipmap's.
const CUBE_FACES: [[DVec3; 3]; 6] = [
    [DVec3::X, DVec3::Y, DVec3::Z],
    [DVec3::X, DVec3::NEG_Y, DVec3::NEG_Z],
    [DVec3::Y, DVec3::Z, DVec3::X],
    [DVec3::Z, DVec3::Y, DVec3::NEG_X],
    [DVec3::Z, DVec3::X, DVec3::Y],
    [DVec3::X, DVec3::Z, DVec3::NEG_Y],
];

/// Half the angle a cube face's corner is from its axis (atan √2): a cone reaches a face only
/// if its axis is within the cone's half-angle plus this of the face's own.
const CUBE_FACE_RADIUS: f64 = 0.955_316_618_124_509_3;

/// The widest cone one face covers: its half-angle is 45°.
const SINGLE_FACE_CONE: f64 = std::f64::consts::FRAC_PI_4;

/// The cube faces a light's shadows need, by index into [`CUBE_FACES`]: a sphere's six, a
/// rectangle's five in front of its plane, a spot's one (up to [`SINGLE_FACE_CONE`]) or those
/// its cone can reach. A cone reaches a face if its axis is within the cone's half-angle plus
/// [`CUBE_FACE_RADIUS`] of the face's, which also admits a face the cone only just misses at a
/// corner (a few more pages than needed, never one fewer).
fn faces_of(shape: FaceShape) -> Vec<usize> {
    match shape {
        FaceShape::Sphere => (0..6).collect(),
        FaceShape::Rect => vec![0, 2, 3, 4, 5],
        FaceShape::Spot { outer } if outer <= SINGLE_FACE_CONE => vec![0],
        FaceShape::Spot { outer } => (0..6).filter(|&f| CUBE_FACES[f][2].angle_between(DVec3::Z) <= outer + CUBE_FACE_RADIUS).collect(),
    }
}

/// The rows of face `f`'s `VsmMapGpu::rows`: render space → the face's light space (x right, y up,
/// z back toward the light), given the light's frame in render axes and its centre in render
/// space. A point is `rows · p + w`.
fn face_rows(f: usize, frame: DQuat, light_render: DVec3) -> [[f32; 4]; 3] {
    let [right, up, forward] = CUBE_FACES[f];
    [frame * right, frame * up, frame * -forward].map(|a| [a.x as f32, a.y as f32, a.z as f32, (-a.dot(light_render)) as f32])
}

/// Plans the perspective faces of a local light for a view: one map per face, consecutive,
/// each [`VsmMapGpu::faces`] counting them. Every quantity is formed in f64 and rounded to f32
/// last (the light's position relative to the camera, the face axes in render space). The
/// faces don't depend on the camera at all, so their pages stay while it moves.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_faces(
    config: &VirtualShadowConfig,
    view: &ViewInfo,
    view_index: u32,
    record: u32,
    light: crate::LightId,
    anchor: render_core::SpaceId,
    local: &LocalShadow,
    anchor_to_render: DQuat,
    camera_in_anchor: DVec3,
) -> Result<Vec<MapPlan>, String> {
    let Projection::Perspective { fov_y, .. } = view.camera.projection else {
        return Err("virtual shadows need a perspective view".into());
    };
    if !(local.position.is_finite() && local.range.is_finite() && local.range > 0.0) {
        return Err("the light's place or range is not finite".into());
    }
    let relative = local.position - camera_in_anchor;
    if relative.length() > (1u64 << 40) as f64 {
        return Err(format!("the light is {:.3e} m from the camera: too far to place in render space", relative.length()));
    }
    let faces = faces_of(local.shape);
    let lone_cone = match local.shape {
        FaceShape::Spot { outer } if outer <= SINGLE_FACE_CONE => Some(outer.tan()),
        _ => None,
    };
    let near = local.radius.max(config.face_near_m);
    let count = config.face_levels;
    // A guard band past the face's edge, so a filter near it still finds texels of its own
    // face: the tangent range `FILTER_REACH` texels of the coarsest level that covers only the
    // face span, which is `coarsest` texels across (the levels beyond it reach past the edge
    // on their own). With the unguarded half-width h0, half = h0 + reach × 2 half / coarsest,
    // so half = h0 × guard.
    let coarsest = (PAGE * (WINDOW >> (count - 1).min(FACE_BOUNDED_LEVEL))) as f64;
    let guard = 1.0 / (1.0 - 2.0 * FILTER_REACH / coarsest);
    let half = lone_cone.unwrap_or(1.0) * guard;
    let dominant = lone_cone.map_or(1.0, |t| t * guard);
    let pixel_angle = 2.0 * (fov_y as f64 * 0.5).tan() / view.render_size.1.max(1) as f64;
    let finest = 2.0 * half / (PAGE * WINDOW) as f64;
    let light_render = anchor_to_render * relative;
    let frame = anchor_to_render * local.frame;
    let mut plans = Vec::with_capacity(faces.len());
    for &f in &faces {
        let map = VsmMapGpu {
            rows: face_rows(f, frame, light_render),
            kind: KIND_FACE,
            view: view_index,
            level_count: count,
            first_level: 0,
            lod_scale: (pixel_angle * 2f64.powf(config.lod_bias as f64) / finest) as f32,
            filter_levels: config.filter_levels,
            // Nothing slides, and no level keeps pages around the camera. From here up every
            // pixel in the face asks for its page: a penumbra may need any of them.
            coarse_from: (count - 1).min(FACE_BOUNDED_LEVEL),
            coarse_radius: 0,
            record,
            reach: local.range as f32,
            faces: faces.len() as u32,
            dominant: dominant as f32,
        };
        let mut levels = Vec::with_capacity(count as usize);
        let mut entry_base = 0;
        for l in 0..count {
            // One page from level 7 on, its texel still doubling: the window widens.
            let pages = (WINDOW >> l).max(1);
            levels.push(VsmLevelGpu {
                cam: [(pages * PAGE / 2) as f32; 2],
                origin: [0, 0],
                texel: (finest * 2f64.powi(l as i32)) as f32,
                depth_range: near as f32,
                z_page: 0,
                z_in_page: 0.0,
                entry_base,
                pages,
                map: 0,
                kind: KIND_FACE,
            });
            entry_base += pages * pages;
        }
        let key = MapKey { view: view.id, light, anchor, face: f as u32, toward: local.position, frame: local.frame, shape: [half, near, local.range] };
        plans.push(MapPlan { key, map, levels, camera: camera_in_anchor, anchor_to_render });
    }
    Ok(plans)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guards the cap on the change list: past `MAX_CASTER_CHANGES` spheres each new one merges
    /// into the one of its view that grows least, so every pushed sphere stays inside a stored
    /// one and nothing asks for a reset (a cut change of thousands of patches used to).
    #[test]
    fn changes_past_the_cap_merge_and_stay_covered() {
        let mut changes = ShadowCasterChanges::default();
        let all: Vec<_> = (0..3000u32).map(|i| ([(i % 60) as f32 * 7.0, (i / 60) as f32 * 5.0, (i % 7) as f32], 2.0 + (i % 5) as f32, i % 2)).collect();
        for &(c, r, v) in &all {
            changes.push(v, c, r);
        }
        let (spheres, overflow) = changes.spheres();
        assert!(!overflow && spheres.len() == MAX_CASTER_CHANGES);
        for &(c, r, v) in &all {
            let inside = spheres.iter().any(|s| s.view == v && ((s.center[0] - c[0]).powi(2) + (s.center[1] - c[1]).powi(2) + (s.center[2] - c[2]).powi(2)).sqrt() + r <= s.radius * (1.0 + 1e-4));
            assert!(inside, "sphere {c:?} r {r} view {v} is covered");
        }
    }

    /// Guards the merge that replaces a reset when caster changes outnumber the rectangle list
    /// (a many-light view, 60+ maps x 12 levels per changed sphere): each level keeps one
    /// rectangle holding every rectangle it had, and no other level is touched.
    #[test]
    fn full_rectangle_lists_merge_per_level() {
        let pack = |x0: u32, y0: u32, x1: u32, y1: u32| [x0 | y0 << 16, x1 | y1 << 16];
        let mut out = Vec::new();
        for level in [5u32, 2, 5, 2, 9] {
            let k = out.len() as u32;
            let [a, b] = pack(k, k + 1, k + 3, k + 4);
            out.push([level, a, b, 0]);
        }
        coalesce_rects(&mut out);
        out.sort_by_key(|r| r[0]);
        assert_eq!(out.iter().map(|r| r[0]).collect::<Vec<_>>(), [2, 5, 9]);
        let [a, b] = pack(1, 2, 6, 7);
        assert_eq!(out[0], [2, a, b, 0], "level 2 held rectangles 1 and 3");
        let [a, b] = pack(0, 1, 5, 6);
        assert_eq!(out[1], [5, a, b, 0], "level 5 held rectangles 0 and 2");
    }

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

    /// Guards the face choice: a sphere gets all six, a rectangle the five in front of its plane,
    /// a narrow spot one, and a wide spot every face its cone reaches but only those.
    #[test]
    fn a_light_gets_the_cube_faces_its_shape_reaches() {
        assert_eq!(faces_of(FaceShape::Sphere), [0, 1, 2, 3, 4, 5]);
        assert_eq!(faces_of(FaceShape::Rect), [0, 2, 3, 4, 5]);
        assert_eq!(faces_of(FaceShape::Spot { outer: 0.7 }), [0]);
        // 69° down from straight below: the four sides, never the face straight up.
        assert_eq!(faces_of(FaceShape::Spot { outer: 1.2 }), [0, 2, 3, 4, 5]);
        assert_eq!(faces_of(FaceShape::Spot { outer: 2.5 }), [0, 1, 2, 3, 4, 5]);
    }

    /// Guards the partition a lookup selects its face by: a direction from a sphere light that is
    /// in no face's dominant region would read no shadow (lit).
    #[test]
    fn every_direction_from_a_sphere_light_has_a_face() {
        let frame = DQuat::from_rotation_arc(DVec3::Z, DVec3::new(0.3, -0.5, 0.8).normalize());
        let light = DVec3::new(10.0, -4.0, 2.0);
        let rows: Vec<_> = (0..6).map(|f| face_rows(f, frame, light)).collect();
        let at = |rows: &[[f32; 4]; 3], p: DVec3| [0, 1, 2].map(|i| rows[i][0] as f64 * p.x + rows[i][1] as f64 * p.y + rows[i][2] as f64 * p.z + rows[i][3] as f64);
        for k in 0..2000 {
            // A Fibonacci spiral over the sphere.
            let z = 1.0 - 2.0 * (k as f64 + 0.5) / 2000.0;
            let phi = k as f64 * 2.399963229728653;
            let d = DVec3::new((1.0 - z * z).sqrt() * phi.cos(), (1.0 - z * z).sqrt() * phi.sin(), z);
            let p = light + d * 3.0;
            let owners = rows.iter().filter(|r| {
                let lp = at(r, p);
                -lp[2] > 0.0 && lp[0].abs().max(lp[1].abs()) <= -lp[2] * (1.0 + 1e-6)
            });
            assert!(owners.count() >= 1, "direction {d:?} has no face");
        }
    }

    /// Guards the rows' shift: the light is the origin of every face's space, and a point one
    /// metre along a face's forward axis is one metre in front (z = −1) on its centre line.
    #[test]
    fn a_faces_rows_put_the_light_at_the_origin_and_its_axis_in_front() {
        let frame = DQuat::from_rotation_y(0.7) * DQuat::from_rotation_x(-0.3);
        let light = DVec3::new(1.0e3, 2.0e3, -5.0e2);
        for f in 0..6 {
            let rows = face_rows(f, frame, light);
            let at = |p: DVec3| [0, 1, 2].map(|i| rows[i][0] as f64 * p.x + rows[i][1] as f64 * p.y + rows[i][2] as f64 * p.z + rows[i][3] as f64);
            let forward = frame * CUBE_FACES[f][2];
            let (origin, ahead) = (at(light), at(light + forward));
            assert!(origin.iter().all(|v| v.abs() < 1e-3), "face {f}: the light at {origin:?}");
            assert!(ahead[0].abs() < 1e-3 && ahead[1].abs() < 1e-3 && (ahead[2] + 1.0).abs() < 1e-3, "face {f}: ahead is {ahead:?}");
        }
    }

    /// Guards the level table the allocator and every lookup rely on: maps of different shapes
    /// get disjoint, gap-free runs of page-table entries, and each level names its own map.
    #[test]
    fn maps_of_different_shapes_get_disjoint_entry_runs() {
        let level = |pages: u32, entry_base: u32| VsmLevelGpu { pages, entry_base, ..Default::default() };
        let mut tables = VsmTables::default();
        let clipmap = [level(WINDOW, 0), level(WINDOW, CLIPMAP_LEVEL_ENTRIES)];
        let face = [level(8, 0), level(4, 64), level(2, 80), level(1, 84)];
        let map = |level_count| VsmMapGpu { level_count, ..Default::default() };
        tables.push(&map(2), &clipmap, 0);
        tables.push(&map(4), &face, 2 * CLIPMAP_LEVEL_ENTRIES);
        tables.push(&map(2), &clipmap, 2 * CLIPMAP_LEVEL_ENTRIES + 85);
        assert_eq!(tables.header.map_count, 3);
        assert_eq!(tables.header.level_count, 8);
        assert_eq!(tables.header.used_entries, 4 * CLIPMAP_LEVEL_ENTRIES + 85);
        let mut next = 0;
        for (i, l) in tables.levels.iter().enumerate() {
            assert_eq!(l.entry_base, next, "level {i} starts where the one before it ends");
            next += l.pages * l.pages;
            assert!(tables.maps[l.map as usize].first_level as usize <= i, "level {i} belongs to a map that starts at or before it");
        }
        assert_eq!(tables.map_levels(1).iter().map(|l| l.pages).collect::<Vec<_>>(), [8, 4, 2, 1]);
        assert_eq!([tables.maps[0].first_level, tables.maps[1].first_level, tables.maps[2].first_level], [0, 2, 6]);
    }

    /// Plans of one level each, `side²` entries, for the placement tests: one per light, in
    /// order. `moved` shifts every light's place, so a plan with another `moved` has a changed key.
    fn plans(view: render_core::ViewId, anchor: render_core::SpaceId, lights: &[crate::LightId], sides: &[u32], moved: f64) -> Vec<MapPlan> {
        lights
            .iter()
            .zip(sides)
            .map(|(&light, &side)| MapPlan {
                key: MapKey { view, light, anchor, face: 0, toward: DVec3::new(moved, 0.0, 1.0), frame: DQuat::IDENTITY, shape: [0.0; 3] },
                map: VsmMapGpu { kind: KIND_FACE, level_count: 1, ..Default::default() },
                levels: vec![VsmLevelGpu { pages: side, ..Default::default() }],
                camera: DVec3::ZERO,
                anchor_to_render: DQuat::IDENTITY,
            })
            .collect()
    }

    /// Guards the allocator's fallback for a fragmented table: with four maps filling it and the
    /// first and third gone, the free entries are two runs of 16 and no run holds a new map of
    /// 25, though 32 are free in all; every map is placed again from entry 0, in order, and the
    /// caller is told to drop every page. A map that does fit a gap keeps its run.
    #[test]
    fn a_map_that_fits_no_gap_places_every_map_again() {
        let ids = render_core::Allocator::new();
        let (view, anchor): (render_core::ViewId, render_core::SpaceId) = (ids.reserve(), ids.reserve());
        let lights: Vec<crate::LightId> = (0..5).map(|_| ids.reserve()).collect();
        let mut runs = EntryRuns::default();
        let mut releases = Vec::new();
        let four = plans(view, anchor, &lights[..4], &[4, 4, 4, 4], 0.0);
        let (first, redraw) = runs.assign(&four, 64, &mut releases).expect("four maps of 16 fit 64 entries");
        assert_eq!((first, redraw.len(), releases.len()), (vec![0, 16, 32, 48], 0, 0));
        // B and D stay; A and C go; a new map of 25 entries.
        let after = plans(view, anchor, &[lights[1], lights[3], lights[4]], &[4, 4, 5], 0.0);
        assert!(runs.assign(&after, 64, &mut releases).is_none(), "25 entries fit no gap of 16 though 32 are free");
        assert!(releases.is_empty(), "a global reset releases nothing separately");
        let at: Vec<u32> = runs.runs().iter().map(|r| r.first).collect();
        assert_eq!(at, [0, 16, 32], "every map is placed again from entry 0, in plan order");
        // The fallback left a consistent table: the same maps next frame keep their runs.
        let (again, redraw) = runs.assign(&after, 64, &mut releases).unwrap();
        assert_eq!((again, redraw.len()), (vec![0, 16, 32], 0));
        // A map of 16 does fit the gap A left: the others keep their places.
        let mut runs = EntryRuns::default();
        runs.assign(&four, 64, &mut releases).unwrap();
        let fits = plans(view, anchor, &[lights[1], lights[2], lights[3], lights[4]], &[4, 4, 4, 4], 0.0);
        let (first, _) = runs.assign(&fits, 64, &mut releases).unwrap();
        assert_eq!(first, [16, 32, 48, 0], "the new map takes the gap A left");
        assert_eq!(releases, [[0, 16]], "and A's run is released once");
    }

    /// Guards the cap on ranges released in one frame (the shader's buffer holds
    /// `MAX_RELEASES`): exactly that many are released one by one, one more places every map
    /// again.
    #[test]
    fn more_than_the_most_releases_in_a_frame_places_every_map_again() {
        let ids = render_core::Allocator::new();
        let (view, anchor): (render_core::ViewId, render_core::SpaceId) = (ids.reserve(), ids.reserve());
        let lights: Vec<crate::LightId> = (0..MAX_RELEASES + 1).map(|_| ids.reserve()).collect();
        for gone in [MAX_RELEASES, MAX_RELEASES + 1] {
            let mut runs = EntryRuns::default();
            let mut releases = Vec::new();
            let all = plans(view, anchor, &lights[..gone], &vec![1; gone], 0.0);
            runs.assign(&all, gone as u32 + 8, &mut releases).unwrap();
            let kept = plans(view, anchor, &lights[gone..], &vec![1; lights.len() - gone], 0.0);
            let result = runs.assign(&kept, gone as u32 + 8, &mut releases);
            if gone == MAX_RELEASES {
                assert!(result.is_some() && releases.len() == MAX_RELEASES, "{} releases are within the buffer", releases.len());
            } else {
                assert!(result.is_none() && releases.is_empty(), "{} releases are one too many", gone);
            }
        }
    }

    /// Guards the cap on maps redrawn in place in one frame (`MAX_REDRAWS`, the shader's buffer
    /// of map indices): that many moved maps are all redrawn, one more drops every page.
    #[test]
    fn more_than_the_most_redraws_in_a_frame_places_every_map_again() {
        let ids = render_core::Allocator::new();
        let (view, anchor): (render_core::ViewId, render_core::SpaceId) = (ids.reserve(), ids.reserve());
        let lights: Vec<crate::LightId> = (0..MAX_REDRAWS + 1).map(|_| ids.reserve()).collect();
        for moved_maps in [MAX_REDRAWS, MAX_REDRAWS + 1] {
            let mut runs = EntryRuns::default();
            let mut releases = Vec::new();
            let before = plans(view, anchor, &lights[..moved_maps], &vec![1; moved_maps], 0.0);
            runs.assign(&before, moved_maps as u32, &mut releases).unwrap();
            let after = plans(view, anchor, &lights[..moved_maps], &vec![1; moved_maps], 0.5);
            let result = runs.assign(&after, moved_maps as u32, &mut releases);
            match (moved_maps == MAX_REDRAWS, result) {
                (true, Some((_, redraw))) => assert_eq!((redraw.len(), releases.len()), (MAX_REDRAWS, 0), "every moved map redraws in place, none is released"),
                (false, None) => {}
                (_, r) => panic!("{moved_maps} moved maps: {:?}", r.map(|r| r.1.len())),
            }
        }
    }
}
