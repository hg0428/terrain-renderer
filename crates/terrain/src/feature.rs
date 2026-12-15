use std::sync::Arc;

use bytemuck::bytes_of;
use cull::{
    Batch, CullFrame, CullItem, CullOutput, CullView, Culler, FrameEntry, ITEM_CASTS_SHADOWS,
    PASSES as CULL_PASSES,
};
use glam::DVec3;
use lighting::{GROUP2_ENTRIES, LightingFrame};
use lod::{
    Budget, Edge, Node, PerspectiveView, Quality, Residency, Selector, Source, Sphere, TileKey,
    max_projected_error,
};
use render_core::gpu::{
    BindingKind, BindingLayout, BindingLayoutDesc, BindingSet, Blend, Buffer, BufferDesc,
    BufferUsage, ColorTarget, Compare, Cull, DepthState, Format, IndexFormat, MemoryPool, Primitive, RenderPass,
    RenderPipeline, RenderPipelineDesc, SampleKind,
    Texture, TextureDesc, TextureDimension, TextureUsage,
};
use render_core::graph::{
    Attach, BufferAccess, BufferRes, FrameGraph, Import, PassBinding, PassContext,
    TextureRes,
};
use render_core::precision::{FrameView, GpuPos};
use render_core::shaders::compose::Link;
use render_core::{
    BuildContext, FeatureError, FrameInfo, IndirectOcclusion, Mode, Phase, PrepareContext, Projection,
    RegisterContext, RenderFeature, SpaceId, ViewTargets,
};

use crate::gpu::{DrawParams, Meshes, POOL};
use crate::trace::{ExportJob, ExportPatch, TraceExport};
use crate::trace_world::{WorldTile, select_world, stitch_masks};
use crate::{BalancedCut, EdgeMask, ElevationAsset, StreamBudget, StreamingElevation};

/// Budgets and controls for one planetary terrain feature.
#[derive(Clone, Copy, Debug)]
pub struct TerrainSettings {
    /// Screen-space quality policy, shared across this feature's views.
    pub quality: Quality,
    /// Visible terrain geometry across regular views and refinement work per frame.
    /// Shadow pages have their own budget in `Lighting`.
    pub selection: Budget,
    /// Budget for CPU height data and concurrent reads.
    pub heights: StreamBudget,
    /// Budget for GPU pages, the cut table and shared index patterns.
    pub mesh_bytes: u64,
    /// Maximum new mesh payload uploaded in one frame.
    pub upload_bytes: u64,
    /// Only views intersecting this mask draw this planet.
    pub layers: u32,
}

impl Default for TerrainSettings {
    fn default() -> Self {
        Self {
            quality: Quality {
                target_pixels: 2.0,
                hysteresis: 0.15,
            },
            selection: Budget {
                draw: lod::DrawCost {
                    draws: 768,
                    triangles: 400_000,
                },
                checks: 1536,
                // Queue both stages together. Eight four-sibling reads must
                // fit alongside 32 ready-to-upload patches during a turn.
                requests: 64,
            },
            heights: StreamBudget {
                height_bytes: 8 << 20,
                in_flight: 8,
                retry_frames: 60,
            },
            mesh_bytes: 24 << 20,
            upload_bytes: 512 << 10,
            layers: !0,
        }
    }
}

/// Terrain observations from the most recent prepared frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct TerrainReport {
    /// Patches in the stitched draw set, shared across views.
    pub drawn: usize,
    /// Deepest tile in the drawn set.
    pub deepest: u8,
    /// Deepest resident tile selected before enforcing edge constraints.
    pub selected_deepest: u8,
    /// Number of resident tiles chosen before enforcing edge constraints.
    pub selected: usize,
    /// Selector-accounted draw records for the selected cut, including multi-view scaling.
    pub cost_draws: u64,
    /// Selector-accounted triangles for the selected cut, including multi-view scaling.
    pub cost_triangles: u64,
    /// Maximum projected deviation of the selected patches before edge balancing.
    pub selected_error_pixels: f64,
    /// Splits that would exceed the resident mesh slot budget.
    pub declined_splits: usize,
    /// At least one complete split exceeded the draw record limit.
    pub draw_limited: bool,
    /// At least one complete split exceeded the triangle limit.
    pub triangle_limited: bool,
    /// Maximum projected deviation of the drawn patches, using their conservative bounds.
    pub drawn_error_pixels: f64,
    /// Selected patches represented by a coarser ancestor after edge balancing.
    pub balance_coarsened: usize,
    /// Largest number of quadtree levels lost by one selected patch during balancing.
    pub balance_loss_levels: u8,
    /// Patches with one or more transition edges.
    pub stitched: usize,
    /// Largest neighbor level difference represented by the transition indices.
    pub max_stitch_difference: u8,
    /// Detail representations requested by the selector that frame. These include CPU pages
    /// waiting to load as well as loaded patches still waiting for mesh upload.
    pub requests: usize,
    /// Requested tiles whose CPU height data was already resident but whose mesh was not. The
    /// difference between this and `staged_meshes` is deferred mesh-upload work.
    pub awaiting_mesh_upload: usize,
    /// Tiles encoded into mesh staging that frame.
    pub staged_meshes: usize,
    /// Detail page reads started that frame.
    pub reads: usize,
    /// Reads decoded and made available to the selector this frame.
    pub completed_reads: usize,
    /// Longest successful read from dispatch to CPU residency, in selection frames.
    pub max_read_frames: Option<u64>,
    /// Pages displaced by new reads this frame, excluding expired retries.
    pub page_evictions: usize,
    /// GPU patch slots reclaimed for this upload batch.
    pub mesh_evictions: usize,
    /// Detail page failures observed that frame.
    pub failures: usize,
    /// Decoded detail pages retained by the CPU elevation cache.
    pub ready_pages: usize,
    /// Detail page reads still in progress after that frame's requests.
    pub pending_pages: usize,
    /// Detail pages in retry backoff after a read or validation failure.
    pub failed_pages: usize,
    /// Upload bytes for shared normals, separate from streamed page data.
    pub boundary_upload_bytes: u64,
    /// Bytes staged for geometry this frame.
    pub upload_bytes: u64,
    /// Whether asynchronous I/O, another upload, an unfulfilled request, or a rate limit may
    /// change the next cut.
    pub refining: bool,
    /// GPU pages, boundary table and index buffers allocated for the feature.
    pub mesh_bytes: u64,
    /// Patches with committed geometry in those buffers.
    pub resident: usize,
    /// Deepest tile with committed GPU geometry. Staged uploads do not count until submission.
    pub resident_deepest: u8,
    /// Shared-grid cell table occupancy and lookup probe lengths.
    pub placement: crate::PlacementStats,
}

impl TerrainReport {
    fn observe_stream(&mut self, streaming: crate::StreamReport) {
        self.completed_reads = streaming.completed_reads;
        self.max_read_frames = streaming.max_read_frames;
        self.page_evictions = streaming.page_evictions;
        self.ready_pages = streaming.ready_pages;
        self.pending_pages = streaming.pending_pages;
        self.failed_pages = streaming.failed_pages;
        self.refining = self.requests != 0
            || self.upload_bytes != 0
            || self.pending_pages != 0
            || self.failed_pages != 0;
    }
}

/// Renders cooked elevation using the shared HDR/depth targets and directional lighting.
/// Add [`lighting::Lighting`] before this feature. The host selects cameras as usual. GPU
/// uploads are bounded and the drawable cut stays on its parents until detail is submitted.
pub struct PlanetTerrain {
    space: SpaceId,
    asset: Arc<ElevationAsset>,
    settings: TerrainSettings,
    alpine: Option<(GpuPos, f32, f32)>,
    snow_enabled: bool,
    sky_occlusion: Option<crate::SkyOcclusionMap>,
    sky_occ_pending: Option<Vec<u32>>,
    rock_desc: material::rock_model::RockDescriptorGpu,
    rock_dirty: bool,
    snow_form: material::snow::SnowFormGpu,
    snow_form_dirty: bool,
    stream: Option<StreamingElevation>,
    gpu: Option<Pipelines>,
    meshes: Option<Meshes>,
    selector: Selector<TileKey>,
    balance: BalancedCut,
    view_frames: Vec<Option<FrameView>>,
    previous_frames: Vec<Option<FrameView>>,
    selection_views: Vec<PerspectiveView>,
    draw_set: Vec<DrawMesh>,
    items: Vec<CullItem>,
    batches: Vec<Batch>,
    /// Drawn patches in `batches` order. Held with the cut while frozen. The trace export
    /// reads it; the draw list does not grow from it.
    cut: Vec<CutTile>,
    frames: Vec<FrameEntry>,
    cull_views: Vec<CullView>,
    /// This frame's and last frame's drawn patches, sorted, for shadow cache invalidation.
    casters: Vec<CasterPatch>,
    casters_prev: Vec<CasterPatch>,
    /// Each terrain view's camera in the body and the render (root) → body rotation, this frame.
    view_bodies: Vec<(u32, DVec3, glam::DQuat)>,
    /// Spheres (view, render-space centre, radius) of patches drawn last frame or this one but
    /// not both: cached shadow pages under them are stale.
    caster_changes: Vec<(u32, [f32; 3], f32)>,
    /// The body space with a sphere over this frame's drawn patches, in body coordinates.
    caster_spaces: lighting::ShadowCasterSpaces,
    cull: Option<CullOutput>,
    resources: Option<TerrainRes>,
    view_set: Option<BindingSet>,
    passes: Vec<Pass>,
    report: TerrainReport,
    trace: TraceExport,
    /// Skirt and far tiles still missing while a world export is waiting to be armed.
    /// `u32::MAX` until the first cut is known, so an empty frame cannot look ready.
    world_blocked: u32,
    world_missing: Vec<TileKey>,
    frozen: bool,
    /// Color patches by their LOD level. Uniformly luminous colors make gaps visible against
    /// the background regardless of lighting.
    pub diagnostic_levels: bool,
}

const PASS_UPLOAD: u32 = 0;
const PASS_CULL0: u32 = 1;
const PASS_DRAW0: u32 = PASS_CULL0 + CULL_PASSES;
/// First owner id of the trace export passes, clear of the draw passes.
pub(crate) const PASS_TRACE: u32 = 1 << 20;
/// Patches drawn this frame or last but not both (`now` against `prev`), as spheres in each
/// view's render space; then this frame's patches become last frame's.
fn diff_casters(now: &mut Vec<CasterPatch>, prev: &mut Vec<CasterPatch>, views: &[(u32, DVec3, glam::DQuat)], out: &mut Vec<(u32, [f32; 3], f32)>) {
    now.sort_by_key(CasterPatch::id);
    let changed = |p: &CasterPatch, out: &mut Vec<(u32, [f32; 3], f32)>| {
        for &(view, camera, render_to_body) in views {
            let r = render_to_body.inverse() * (p.center - camera);
            out.push((view, [r.x as f32, r.y as f32, r.z as f32], p.radius as f32));
        }
    };
    let (mut a, mut b) = (0, 0);
    while a < now.len() || b < prev.len() {
        let order = match (now.get(a), prev.get(b)) {
            (Some(x), Some(y)) => x.id().cmp(&y.id()),
            (Some(_), None) => std::cmp::Ordering::Less,
            _ => std::cmp::Ordering::Greater,
        };
        match order {
            std::cmp::Ordering::Equal => {
                if now[a] != prev[b] {
                    changed(&now[a], out);
                    changed(&prev[b], out);
                }
                a += 1;
                b += 1;
            }
            std::cmp::Ordering::Less => {
                changed(&now[a], out);
                a += 1;
            }
            std::cmp::Ordering::Greater => {
                changed(&prev[b], out);
                b += 1;
            }
        }
    }
    std::mem::swap(now, prev);
    now.clear();
}

/// First owner id of the virtual shadow page binning passes (`cull::BIN_PASSES` of them).
const PASS_BIN0: u32 = PASS_TRACE - 16;

/// Drawing the cut into virtual shadow pages.
struct PagePipelines {
    pipeline: RenderPipeline,
    vsm: BindingLayout,
    geometry: BindingLayout,
    binner: cull::Binner,
}

/// (Patch, page) instances one frame keeps: 8 MiB of instance records.
const PAGE_INSTANCES: u32 = 1 << 20;

struct Pipelines {
    depth_prepass: RenderPipeline,
    opaque: RenderPipeline,
    lighting: BindingLayout,
    depth_frames: BindingLayout,
    frames: BindingLayout,
    indirect_occlusion_fallback: Texture,
    culler: Culler,
    items: Buffer,
    sky_occ: Buffer,
    rock: Buffer,
    snow_form: Buffer,
    page: PagePipelines,
}

struct DrawMesh {
    level: u32,
}

/// One patch of the held cut, with the bound the world trace set measures from.
struct CutTile {
    key: TileKey,
    stitches: EdgeMask,
    bounds: Sphere,
}

/// A drawn patch as its shadow sees it: the same patch in the same mesh slot with the same
/// stitched triangles casts the same shadow. The body-space bound locates it.
#[derive(Clone, Copy, PartialEq)]
struct CasterPatch {
    key: TileKey,
    base_vertex: i32,
    indices: (u32, u32),
    center: DVec3,
    radius: f64,
}

impl CasterPatch {
    fn id(&self) -> (TileKey, i32, u32, u32) {
        (self.key, self.base_vertex, self.indices.0, self.indices.1)
    }
}

#[derive(Clone, Copy)]
struct TerrainRes {
    pages: BufferRes,
    boundary: BufferRes,
    indices: BufferRes,
    items: BufferRes,
    sky_occ: BufferRes,
    rock: BufferRes,
    snow_form: BufferRes,
}

#[derive(Clone, Copy)]
enum Pass {
    DepthPrepass {
        view: u32,
        cull_view: u32,
    },
    Opaque {
        view: u32,
        cull_view: u32,
        indirect_occlusion: TextureRes,
    },
    ShadowPages {
        bin: cull::BinOutput,
        vsm: lighting::VsmFrame,
    },
}

impl PlanetTerrain {
    /// Creates a feature for a loaded elevation asset in its body-fixed space.
    pub fn new(space: SpaceId, asset: Arc<ElevationAsset>, settings: TerrainSettings) -> Self {
        let balance = BalancedCut::for_layout(asset.layout());
        Self {
            space,
            asset,
            settings,
            alpine: None,
            snow_enabled: true,
            sky_occlusion: None,
            sky_occ_pending: None,
            rock_desc: material::rock_model::alpine_limestone_default().to_gpu(),
            rock_dirty: false,
            snow_form: material::snow::SnowFormGpu::NONE,
            snow_form_dirty: false,
            stream: None,
            gpu: None,
            meshes: None,
            selector: Selector::default(),
            balance,
            view_frames: Vec::new(),
            previous_frames: Vec::new(),
            selection_views: Vec::new(),
            draw_set: Vec::new(),
            items: Vec::new(),
            batches: Vec::new(),
            cut: Vec::new(),
            frames: Vec::new(),
            cull_views: Vec::new(),
            casters: Vec::new(),
            casters_prev: Vec::new(),
            view_bodies: Vec::new(),
            caster_changes: Vec::new(),
            caster_spaces: lighting::ShadowCasterSpaces::default(),
            cull: None,
            resources: None,
            view_set: None,
            passes: Vec::new(),
            report: TerrainReport::default(),
            trace: TraceExport::new(),
            world_blocked: 0,
            world_missing: Vec::new(),
            frozen: false,
            diagnostic_levels: false,
        }
    }

    /// Holds the drawn cut fixed. While frozen, selection, streaming and slot replacement stop
    /// and every frame draws the same patches from the same resident pages, with the live
    /// cameras. A reference tracer that accumulates over many frames freezes the cut so rays
    /// and raster see the same surface. Freezing before any patch is selected takes effect at
    /// the first frame that has one. Unfreezing resumes selection from the held cut.
    pub fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
    }

    /// Exports the camera cut as one triangle list in the render space of `view` (camera at
    /// the origin), once, in the next frame. Culling does not apply: the export holds every
    /// selected patch, including those outside the frustum. This is the match-against-raster
    /// geometry. Read it with [`PlanetTerrain::trace_geometry`] once that frame is submitted.
    /// Positions are camera relative at the moment of export. Freeze the cut first
    /// ([`PlanetTerrain::set_frozen`]) if the export must match later frames.
    pub fn request_trace_export(&mut self, view: u32) {
        self.trace.request(view, trace::TraceMode::Match);
    }

    /// Starts bringing the world-trace skirt and far pages into mesh slots. Does not freeze
    /// and does not export. [`PlanetTerrain::world_trace_blocked`] counts tiles that still
    /// have no mesh. [`PlanetTerrain::arm_world_trace`] freezes the cut and exports whatever
    /// is resident then; a tile that never arrived is counted absent and not invented.
    pub fn begin_world_trace(&mut self, view: u32) {
        self.world_blocked = u32::MAX;
        self.world_missing.clear();
        self.trace.begin_world(view);
    }

    /// Tiles of a pending world trace that are not resident yet. `u32::MAX` before the first
    /// cut, or when no world trace is pending.
    pub fn world_trace_blocked(&self) -> u32 {
        if self.trace.world_pending() { self.world_blocked } else { u32::MAX }
    }

    /// Freezes the cut and exports the world set on the next frame.
    pub fn arm_world_trace(&mut self) {
        self.frozen = true;
        self.trace.arm_world();
    }

    /// The latest export, for [`trace::PathTracer::set_geometry`]: positions, the raster's
    /// triangles, and the per-vertex attributes and constants that terrain's `trace::hit`
    /// module (registered with the terrain's shaders) reads to shade a hit as `terrain_fs` does.
    pub fn trace_geometry(&self) -> Option<trace::TraceGeometry> {
        self.trace.geometry()
    }

    /// Observes the most recent stitched cut and upload state.
    pub fn report(&self) -> TerrainReport {
        let mut report = self.report;
        if let Some(meshes) = &self.meshes {
            report.resident = meshes.resident_count();
            report.resident_deepest = meshes.resident_deepest();
            report.mesh_bytes = meshes.buffers_bytes();
            report.placement = meshes.placement_stats();
        }
        report
    }

    /// Tabulates a requested trace export. Match uses the draw set. World adds skirt and far
    /// tiles to the export only; `batches` stays the draw set.
    fn prepare_trace(&mut self, ctx: &PrepareContext) -> Result<(), FeatureError> {
        if self.trace.requested_view().is_none() {
            return Ok(());
        }
        let mut alpine = self.alpine.unwrap_or((GpuPos::ORIGIN, 0.0, 0.0));
        if !self.snow_enabled {
            alpine.2 = -1.0;
        }
        let mode = self.trace.mode();
        let (patches, local_indices, absent_skirt, absent_far) = if mode == trace::TraceMode::World {
            let (patches, absent_skirt, absent_far) = self.world_patches(ctx)?;
            (patches, true, absent_skirt, absent_far)
        } else {
            let patches = self
                .batches
                .iter()
                .map(|batch| ExportPatch {
                    base_vertex: batch.base_vertex as u32,
                    first_index: batch.first_index,
                    index_count: batch.index_count,
                })
                .collect();
            (patches, false, 0, 0)
        };
        let view = self.trace.requested_view().unwrap_or(0);
        self.trace.prepare(
            ctx.device,
            ctx.frame.number,
            &self.view_frames,
            alpine,
            !self.snow_enabled,
            self.rock_desc,
            self.snow_form,
            ExportJob {
                patches: &patches,
                local_indices,
                anchor: self.export_anchor(ctx, view),
                mode,
                absent_skirt,
                absent_far,
            },
        )
    }

    fn export_anchor(&self, ctx: &PrepareContext, view: u32) -> trace::TraceAnchor {
        let Some(info) = ctx.views.get(view as usize) else {
            return trace::TraceAnchor::default();
        };
        let rotation = ctx.spaces.rotation_to_root(info.root).unwrap_or(glam::DQuat::IDENTITY);
        trace::TraceAnchor { camera: info.camera_in_root.to_array(), root_rotation: rotation.to_array() }
    }

    /// Skirt and far patches for a world export. Missing meshes are counted by `select_world`
    /// and left absent: a frozen cut does not stream, and there is no single-key request on
    /// the existing stream.
    fn world_patches(&mut self, ctx: &PrepareContext) -> Result<(Vec<ExportPatch>, u32, u32), FeatureError> {
        let max_difference = self.balance.max_difference();
        let drawn: Vec<WorldTile> = self
            .cut
            .iter()
            .map(|tile| WorldTile { key: tile.key, bounds: tile.bounds })
            .collect();
        let resident = {
            let meshes = self.meshes.as_ref().ok_or("terrain vertex buffers missing")?;
            let mut tiles = Vec::new();
            for key in meshes.resident_keys() {
                if let Some(info) = self.asset.info(key) {
                    tiles.push(WorldTile { key, bounds: info.bounds });
                }
            }
            tiles
        };
        let asset = std::sync::Arc::clone(&self.asset);
        let set = select_world(&drawn, &resident, |key| asset.info(key).map(|info| info.bounds));
        let absent_skirt = set.absent_skirt;
        let absent_far = set.absent_far;
        let keys: Vec<TileKey> = set.near.into_iter().chain(set.skirt).chain(set.far).collect();
        let masks = stitch_masks(&keys, max_difference);
        let raster: Vec<EdgeMask> = self.cut.iter().map(|tile| tile.stitches).collect();
        let meshes = self.meshes.as_mut().ok_or("terrain vertex buffers missing")?;
        meshes.prepare_indices(
            ctx.device,
            raster.into_iter().chain(masks.iter().copied()),
            ctx.frame.number,
        )?;
        let mut patches = Vec::with_capacity(keys.len());
        for (key, mask) in keys.iter().zip(&masks) {
            let range = meshes.index_range(*mask);
            let base = u32::try_from(meshes.base_vertex(*key)).map_err(|_| "terrain trace: negative vertex base")?;
            patches.push(ExportPatch {
                base_vertex: base,
                first_index: range.start,
                index_count: range.end - range.start,
            });
        }
        Ok((patches, absent_skirt, absent_far))
    }

    fn push_draw(&mut self, pass: Pass, ctx: &BuildContext) -> render_core::graph::PassOwner {
        let owner = ctx.owner(PASS_DRAW0 + self.passes.len() as u32);
        self.passes.push(pass);
        owner
    }

    /// One indirect draw per patch. A culled patch has an instance count of zero, so it does not
    /// rasterize. Diagnostic colours cannot share one multi-draw: the level is an immediate.
    fn record_meshes(
        &self,
        rp: &mut RenderPass<'_>,
        meshes: &Meshes,
        args: &Buffer,
        params: DrawParams,
        cull_view: u32,
        show_level: bool,
    ) {
        let Some(gpu) = &self.gpu else { return };
        let Some(out) = self.cull else { return };
        if out.batch_count == 0 {
            return;
        }
        rp.set_index_buffer(&meshes.indices, 0, meshes.index_format());
        rp.set_immediates(0, bytes_of(&params));
        if show_level || !gpu.culler.uses_first_instance() {
            for (b, mesh) in self.draw_set.iter().enumerate() {
                if show_level {
                    rp.set_immediates(
                        std::mem::offset_of!(DrawParams, diagnostic_level) as u32,
                        bytes_of(&mesh.level),
                    );
                }
                rp.draw_indexed_indirect(args, out.draw_args(cull_view, b as u32));
            }
        } else {
            rp.multi_draw_indexed_indirect(args, out.view_args(cull_view), out.batch_count);
        }
    }

    /// Assign limestone and snow within a body-fixed region of an authored surface.
    /// The origin defines both the material phase and local up. The outer 20% of
    /// the radius transitions to the regional substrate.
    /// Site-scale pocket depth in metres converts a cell mean into partial
    /// coverage. Use zero for resolved columns with no subgrid storage.
    pub fn set_alpine_region(
        &mut self,
        origin: DVec3,
        radius_m: f32,
        pocket_depth_m: f32,
    ) -> Result<(), FeatureError> {
        if origin.length() < 1.0 || !radius_m.is_finite() || radius_m <= 0.0 {
            return Err("invalid alpine material region".into());
        }
        if !pocket_depth_m.is_finite() || pocket_depth_m < 0.0 {
            return Err("invalid snow pocket depth".into());
        }
        let anchor = GpuPos::from_f64(origin).map_err(|e| e.to_string())?;
        self.alpine = Some((anchor, radius_m, pocket_depth_m));
        Ok(())
    }

    /// Attaches a preintegrated regional sky-visibility and bent-normal occlusion map
    /// centered at the alpine region origin.
    pub fn set_sky_occlusion(&mut self, map: crate::SkyOcclusionMap) {
        self.sky_occ_pending = Some(map.to_gpu_words());
        self.sky_occlusion = Some(map);
    }

    /// Sets the generalized rock descriptor consumed by both raster terrain shading and
    /// path-tracer hit evaluation.
    pub fn set_rock(&mut self, rock: material::rock_model::RockDescriptorGpu) {
        self.rock_desc = rock;
        self.rock_dirty = true;
    }

    /// Sets the snow surface forms used where the terrain's pages carry none, in raster shading
    /// and in path-tracer hits alike.
    pub fn set_snow_form(&mut self, form: material::snow::SnowFormGpu) {
        self.snow_form = form;
        self.snow_form_dirty = true;
    }

    /// Enables or disables cooked/synthetic snow rendering on the terrain surface.
    pub fn set_snow_enabled(&mut self, enabled: bool) {
        self.snow_enabled = enabled;
    }

    fn params(&self, view: u32) -> Result<DrawParams, FeatureError> {
        let frame = self
            .view_frames
            .get(view as usize)
            .copied()
            .flatten()
            .ok_or("terrain frame missing")?;
        let (origin, radius_m, pocket_depth_m) = self.alpine.unwrap_or((GpuPos::ORIGIN, 0.0, 0.0));
        let pocket_depth_m = if self.snow_enabled { pocket_depth_m } else { -1.0 };
        Ok(DrawParams {
            frame,
            view,
            pad: [0; 2],
            diagnostic_level: u32::MAX,
            origin,
            radius_m,
            pocket_depth_m,
        })
    }
}

struct GpuSource<'a> {
    stream: &'a StreamingElevation,
    meshes: &'a Meshes,
    view_count: u64,
}

impl Source<TileKey> for GpuSource<'_> {
    fn replacement_capacity(&self) -> usize {
        self.meshes.replacement_capacity(self.roots().len())
    }

    fn roots(&self) -> &[TileKey] {
        self.stream.roots()
    }
    fn node(&self, key: TileKey) -> Option<Node> {
        let mut node = self.stream.node(key)?;
        node.cost.draws *= self.view_count;
        node.cost.triangles *= self.view_count;
        node.residency = match (self.meshes.contains(key), node.residency) {
            (true, _) => Residency::Ready,
            (false, Residency::Ready) => Residency::Missing,
            (false, state) => state,
        };
        Some(node)
    }
    fn children(&self, key: TileKey) -> impl IntoIterator<Item = TileKey> {
        self.stream.children(key)
    }
}

impl RenderFeature for PlanetTerrain {
    fn name(&self) -> &'static str {
        "planet terrain"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        if ctx.mode == Mode::Deterministic {
            return Err(
                "streamed terrain needs realtime mode until synchronous residency is supported"
                    .into(),
            );
        }
        self.gpu = None;
        self.meshes = None;
        self.view_set = None;
        self.selector.reset_history();
        let device = ctx.device;
        let budget = self
            .settings
            .mesh_bytes
            .min(ctx.host.memory.budget(POOL.0).unwrap_or(u64::MAX));
        let meshes = Meshes::new(device, &self.asset, budget, self.settings.selection)?;
        if self.stream.is_none() {
            self.stream = Some(StreamingElevation::new(
                self.asset.clone(),
                ctx.host.clone(),
                self.settings.heights,
            )?);
        }

        material::add_modules(ctx.shaders);
        lighting::gpu::add_modules(ctx.shaders);
        ctx.shaders
            .add("terrain::surface", include_str!("terrain_surface.wesl"));
        ctx.shaders
            .add("terrain::material", include_str!("terrain_material.wesl"));
        ctx.shaders
            .add("terrain::forward", include_str!("terrain.wesl"));
        // Registers `cull::cull`, which the terrain shader imports for the frame table.
        let culler = Culler::new(device, ctx.shaders, ctx.mode)?;
        let shader = ctx.shaders.shader_checked(
            device,
            "planet terrain",
            &crate::placement::with_words(
                Link::new("terrain::forward")
                    .constant("GRID_QUADS", format!("{}u", self.asset.layout().quads()))
                    .constant("HAS_STATE", self.asset.layout().has_snow_state()),
                meshes.words(),
            ),
            &[
                ("terrain::material", "evaluate_terrain_with_cavity"),
                material::ROCK_SURFACE_PURE,
                material::SNOW_POWDER_PURE,
                material::SNOW_DETAIL_PURE,
            ],
        )?;
        let lighting = device.create_binding_layout(&BindingLayoutDesc {
            label: "terrain lighting",
            entries: &GROUP2_ENTRIES,
        })?;
        let depth_frames = device.create_binding_layout(&BindingLayoutDesc {
            label: "terrain depth frames",
            entries: &[BindingKind::Storage { read_only: true }; 4],
        })?;
        let frames = device.create_binding_layout(&BindingLayoutDesc {
            label: "terrain frames",
            entries: &[
                BindingKind::Storage { read_only: true },
                BindingKind::Storage { read_only: true },
                BindingKind::Storage { read_only: true },
                BindingKind::Storage { read_only: true },
                BindingKind::Uniform,
                BindingKind::Uniform,
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: false },
                    dimension: TextureDimension::D2,
                },
            ],
        })?;
        let depth_write = Some(DepthState {
            format: ViewTargets::DEPTH,
            write: true,
            compare: Compare::Greater,
        });
        let depth_equal = Some(DepthState {
            format: ViewTargets::DEPTH,
            write: false,
            compare: Compare::Equal,
        });
        let depth_prepass = device.create_render_pipeline(&RenderPipelineDesc {
            label: "planet terrain depth prepass",
            shader: &shader,
            vertex_entry: "terrain_depth_vs",
            fragment_entry: None,
            vertex_buffers: &[],
            targets: &[],
            depth: depth_write,
            primitive: Primitive::default(),
            sets: &[ctx.view_layout, &lighting, &depth_frames],
            immediate_size: size_of::<DrawParams>() as u32,
        })?;
        let opaque = device.create_render_pipeline(&RenderPipelineDesc {
            label: "planet terrain opaque",
            shader: &shader,
            vertex_entry: "terrain_vs",
            fragment_entry: Some("terrain_fs"),
            vertex_buffers: &[],
            targets: &[
                ColorTarget {
                    format: ViewTargets::COLOR,
                    blend: Blend::Replace,
                },
                ColorTarget {
                    format: ViewTargets::MOTION,
                    blend: Blend::Replace,
                },
            ],
            depth: depth_equal,
            primitive: Primitive::default(),
            sets: &[ctx.view_layout, &lighting, &frames],
            immediate_size: size_of::<DrawParams>() as u32,
        })?;
        let items = device.create_buffer(&BufferDesc {
            label: "terrain cull items",
            size: (64 * std::mem::size_of::<CullItem>()) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })?;
        let sky_occ_words = self
            .sky_occlusion
            .as_ref()
            .map(crate::SkyOcclusionMap::to_gpu_words)
            .unwrap_or_else(|| crate::SkyOcclusionMap::disabled_gpu_words().to_vec());
        let sky_occ = device.create_buffer(&BufferDesc {
            label: "terrain sky occlusion",
            size: (sky_occ_words.len() * size_of::<u32>()) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })?;
        self.sky_occ_pending = Some(sky_occ_words);
        let rock = device.create_buffer_init(
            &BufferDesc {
                label: "terrain rock descriptor",
                size: size_of::<material::rock_model::RockDescriptorGpu>() as u64,
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                pool: MemoryPool::BUFFERS,
            },
            bytes_of(&self.rock_desc),
        )?;
        self.rock_dirty = false;
        let snow_form = device.create_buffer_init(
            &BufferDesc {
                label: "terrain snow form",
                size: size_of::<material::snow::SnowFormGpu>() as u64,
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                pool: MemoryPool::BUFFERS,
            },
            bytes_of(&self.snow_form),
        )?;
        self.snow_form_dirty = false;
        self.trace.register(
            device,
            ctx.shaders,
            self.asset.layout().quads(),
            meshes.words(),
            self.asset.layout().has_snow_state(),
            matches!(meshes.index_format(), IndexFormat::U32),
        )?;
        // Lighting refuses devices without clip distances and first-instance indirect draws.
        let page = {
            ctx.shaders.add("terrain::page", include_str!("page.wesl"));
            let shader = ctx.shaders.shader(
                device,
                "planet terrain shadow pages",
                &crate::placement::with_words(
                    Link::new("terrain::page")
                        .constant("GRID_QUADS", format!("{}u", self.asset.layout().quads()))
                        .constant("HAS_STATE", self.asset.layout().has_snow_state()),
                    meshes.words(),
                ),
            )?;
            let vsm = device.create_binding_layout(&BindingLayoutDesc { label: "terrain shadow pages vsm", entries: &lighting::VSM_PAGE_ENTRIES })?;
            let storage = BindingKind::Storage { read_only: true };
            let geometry = device.create_binding_layout(&BindingLayoutDesc { label: "terrain shadow pages geometry", entries: &[storage, storage, storage] })?;
            let pipeline = device.create_render_pipeline(&RenderPipelineDesc {
                label: "planet terrain shadow pages",
                shader: &shader,
                vertex_entry: "terrain_page_vs",
                fragment_entry: None,
                vertex_buffers: &[],
                targets: &[],
                // Reversed: the pool clears to 0 (nothing), nearer the light is larger.
                depth: Some(DepthState { format: Format::Depth32Float, write: true, compare: Compare::Greater }),
                primitive: Primitive { cull: Cull::None, ..Primitive::default() },
                sets: &[ctx.view_layout, &vsm, &geometry],
                immediate_size: 0,
            })?;
            let binner = cull::Binner::new(device, ctx.shaders, PAGE_INSTANCES)?;
            PagePipelines { pipeline, vsm, geometry, binner }
        };
        let indirect_occlusion_fallback = device.create_texture(&TextureDesc::d2(
            "terrain indirect occlusion fallback",
            1,
            1,
            Format::R8Unorm,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            MemoryPool::TEXTURES,
        ))?;
        device.write_texture(&indirect_occlusion_fallback, 0, &[255])?;
        self.gpu = Some(Pipelines {
            page,
            depth_prepass,
            opaque,
            lighting,
            depth_frames,
            frames,
            indirect_occlusion_fallback,
            culler,
            items,
            sky_occ,
            rock,
            snow_form,
        });
        self.meshes = Some(meshes);
        ctx.build_in(&[Phase::Upload, Phase::Cull, Phase::Prepass, Phase::ShadowPages, Phase::Opaque]);
        Ok(())
    }

    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), FeatureError> {
        // A frozen cut keeps its items, batches and report; only the cameras move.
        let hold = self.frozen && !self.items.is_empty();
        self.view_frames.clear();
        self.previous_frames.clear();
        self.selection_views.clear();
        self.frames.clear();
        self.cull = None;
        self.view_bodies.clear();
        self.caster_changes.clear();
        self.caster_spaces.clear();
        if !hold {
            self.draw_set.clear();
            self.items.clear();
            self.batches.clear();
            self.cut.clear();
            self.report = TerrainReport::default();
        }
        let stream = self.stream.as_mut().ok_or("terrain stream missing")?;
        let meshes = self
            .meshes
            .as_mut()
            .ok_or("terrain vertex buffers missing")?;
        meshes.abandon_unsubmitted();
        if !hold {
            let failures = stream.begin_frame();
            self.report.failures = failures.len();
            for failure in failures {
                log::warn!(
                    "terrain detail page {:?}: {}",
                    failure.parent,
                    failure.error
                );
            }
        }

        let root = ctx
            .spaces
            .root(self.space)
            .ok_or("terrain body space does not exist")?;
        let to_body = ctx
            .spaces
            .rotation_to_root(self.space)
            .ok_or("terrain body rotation missing")?
            .conjugate();
        for (i, view) in ctx.views.iter().enumerate() {
            if view.root != root || view.layers & self.settings.layers == 0 {
                self.view_frames.push(None);
                self.previous_frames.push(None);
                continue;
            }
            let fv = ctx
                .frame_view(i, self.space)
                .ok_or("terrain camera outside the precision envelope")?;
            let camera = view.camera.placement;
            let position = ctx
                .spaces
                .transform_point(camera.space, camera.position, self.space)?;
            let Projection::Perspective { fov_y, near } = view.camera.projection else {
                return Err("terrain selection requires a perspective view".into());
            };
            let perspective = PerspectiveView::new(
                position,
                to_body * view.rotation,
                f64::from(fov_y),
                view.render_size,
                f64::from(near),
            )?;
            self.selection_views.push(perspective);
            // Render axes are the root's: body → render is the body's rotation to the root.
            self.view_bodies.push((i as u32, position, to_body));
            let previous = ctx.previous_frame_view(i, self.space);
            self.previous_frames.push(Some(previous.unwrap_or(fv)));
            self.view_frames.push(Some(fv));
        }
        if self.selection_views.is_empty() {
            self.report.observe_stream(stream.report());
            return Ok(());
        }
        if hold {
            for (current, previous) in self.view_frames.iter().zip(&self.previous_frames) {
                self.frames.push(FrameEntry::new(*current, *previous));
            }
            return self.prepare_trace(ctx);
        }
        let source = GpuSource {
            stream,
            meshes,
            view_count: self.selection_views.len() as u64,
        };
        let views = &self.selection_views;
        let balance = &mut self.balance;
        let selected = self.selector.select_with_support(
            &source,
            self.settings.quality,
            self.settings.selection,
            |_, node| max_projected_error(views, node.bounds, node.geometric_error),
            |draws, support| balance.inspect(draws, support),
        )?;
        let frame = ctx.frame.number;
        self.report.selected_deepest = selected
            .draws
            .iter()
            .map(|draw| draw.key.level())
            .max()
            .unwrap_or(0);
        self.report.selected = selected.draws.len();
        self.report.cost_draws = selected.cost.draws;
        self.report.cost_triangles = selected.cost.triangles;
        self.report.selected_error_pixels = selected
            .draws
            .iter()
            .map(|draw| draw.error_pixels)
            .fold(0.0, f64::max);
        self.report.requests = selected.requests.len();
        let balanced = balance.finish();
        meshes.prepare_indices(ctx.device, balanced.iter().map(|tile| tile.stitches), frame)?;
        meshes.prepare_cut(balanced)?;
        self.report.boundary_upload_bytes = meshes
            .borders
            .pending()
            .map(|(_, bytes)| bytes.len() as u64)
            .sum();
        for tile in balanced {
            let base = meshes.base_vertex(tile.key);
            let indices = meshes.index_range(tile.stitches);
            let (center, radius) = match stream.asset().info(tile.key) {
                Some(info) => {
                    if let Some(error) = max_projected_error(views, info.bounds, info.error_metres)
                    {
                        self.report.drawn_error_pixels = self.report.drawn_error_pixels.max(error);
                    }
                    (info.bounds.center(), info.bounds.radius())
                }
                // No published bound: keep the patch by giving it a sphere the frustum cannot reject.
                None => (DVec3::ZERO, 1.0e8),
            };
            let Ok(center) = GpuPos::from_f64(center) else {
                log::warn!(
                    "terrain patch {:?} is outside the fixed-point range and was not drawn",
                    tile.key
                );
                continue;
            };
            let radius = (radius * (1.0 + 1e-6)) as f32;
            if !radius.is_finite() {
                log::warn!(
                    "terrain patch {:?} has a non-finite bound and was not drawn",
                    tile.key
                );
                continue;
            }
            // A patch without a published bound gets an infinite one: its change drops every
            // cached shadow page.
            let (c, r) = stream.asset().info(tile.key).map_or((DVec3::ZERO, f64::INFINITY), |info| (info.bounds.center(), info.bounds.radius()));
            self.casters.push(CasterPatch { key: tile.key, base_vertex: base, indices: (indices.start, indices.end), center: c, radius: r });
            let batch = self.items.len() as u32;
            self.items.push(CullItem {
                center,
                radius,
                frame: 0,
                batch,
                payload: 0,
                flags: ITEM_CASTS_SHADOWS,
                slot: 0,
            });
            self.batches.push(Batch {
                index_count: indices.end - indices.start,
                first_index: indices.start,
                base_vertex: base,
                capacity: 1,
                ..Default::default()
            });
            let bounds = match stream.asset().info(tile.key) {
                Some(info) => info.bounds,
                None => Sphere::new(DVec3::ZERO, 1.0e8).expect("fallback terrain bound"),
            };
            self.cut.push(CutTile { key: tile.key, stitches: tile.stitches, bounds });
            self.draw_set.push(DrawMesh {
                level: u32::from(tile.key.level()),
            });
            self.report.deepest = self.report.deepest.max(tile.key.level());
            self.report.stitched += usize::from(tile.stitches != Default::default());
            for edge in Edge::ALL {
                self.report.max_stitch_difference = self
                    .report
                    .max_stitch_difference
                    .max(tile.stitches.difference(edge));
            }
        }
        // A balance pass only replaces selected nodes by ancestors. Equal
        // lengths alone cannot rule out one-for-one coarsening at a frustum edge.
        for (i, draw) in selected.draws.iter().enumerate() {
            if balanced.get(i).is_some_and(|tile| tile.key == draw.key) {
                continue;
            }
            let mut key = draw.key;
            while balanced
                .binary_search_by_key(&key, |tile| tile.key)
                .is_err()
            {
                let Some(parent) = key.parent() else {
                    break;
                };
                key = parent;
            }
            let loss = draw.key.level().saturating_sub(key.level());
            if loss != 0 {
                self.report.balance_coarsened += 1;
                self.report.balance_loss_levels = self.report.balance_loss_levels.max(loss);
            }
        }
        self.report.drawn = self.draw_set.len();
        self.world_missing.clear();
        if self.trace.world_pending() {
            // An empty cut is not "nothing left to load".
            if self.cut.is_empty() {
                self.world_blocked = u32::MAX;
            } else {
                let drawn: Vec<WorldTile> = self
                    .cut
                    .iter()
                    .map(|tile| WorldTile { key: tile.key, bounds: tile.bounds })
                    .collect();
                let resident: Vec<WorldTile> = meshes
                    .resident_keys()
                    .into_iter()
                    .filter_map(|key| {
                        self.asset.info(key).map(|info| WorldTile { key, bounds: info.bounds })
                    })
                    .collect();
                let set = select_world(&drawn, &resident, |key| {
                    self.asset.info(key).map(|info| info.bounds)
                });
                self.world_blocked = set.absent_skirt.saturating_add(set.absent_far);
                for key in set.near.iter().chain(&set.skirt).chain(&set.far) {
                    meshes.touch(*key, frame);
                }
                self.world_missing = set.missing_skirt;
                self.world_missing.extend(set.missing_far);
            }
        }
        // The cut's casters sit in the body space: lighting places that space against each
        // shadow anchor, so the body or the anchor moving invalidates the cut's pages.
        self.caster_spaces.clear();
        for p in &self.casters {
            self.caster_spaces.include(self.space, p.center, p.radius);
        }
        diff_casters(&mut self.casters, &mut self.casters_prev, &self.view_bodies, &mut self.caster_changes);
        for (current, previous) in self.view_frames.iter().zip(&self.previous_frames) {
            self.frames.push(FrameEntry::new(*current, *previous));
        }
        if !self.items.is_empty() {
            let gpu = self.gpu.as_mut().ok_or("terrain pipelines missing")?;
            let need = (self.items.len() * std::mem::size_of::<CullItem>()) as u64;
            if gpu.items.size() < need {
                gpu.items = ctx.device.create_buffer(&BufferDesc {
                    label: "terrain cull items",
                    size: need.next_power_of_two(),
                    usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
                    pool: MemoryPool::BUFFERS,
                })?;
            }
        }
        self.report.declined_splits = selected.declined;
        self.report.draw_limited = selected.draw_limited;
        self.report.triangle_limited = selected.triangle_limited;
        meshes.protect(&selected.replacements, frame);

        self.report.awaiting_mesh_upload = selected
            .requests
            .iter()
            .filter(|request| stream.patch(request.key).is_some())
            .count();
        let tile_bytes = meshes.tile_bytes();
        let world_ready = self
            .world_missing
            .iter()
            .filter(|key| !meshes.contains(**key) && stream.patch(**key).is_some())
            .count();
        let uploads = (self.settings.upload_bytes / tile_bytes)
            .min(self.report.awaiting_mesh_upload as u64 + world_ready as u64) as usize;
        let before_upload = meshes.resident_count();
        meshes.plan_evictions(frame, uploads);
        for request in &selected.requests {
            if self.report.upload_bytes + tile_bytes > self.settings.upload_bytes {
                break;
            }
            if let Some(patch) = stream.patch(request.key) {
                if meshes.stage(patch, frame)? {
                    self.report.staged_meshes += 1;
                    self.report.upload_bytes += tile_bytes;
                }
            }
        }
        // New slots are published at submission, so only evictions change this count.
        self.report.mesh_evictions = before_upload - meshes.resident_count();
        if self.trace.world_pending() {
            for key in self.world_missing.iter().copied() {
                if self.report.upload_bytes + tile_bytes > self.settings.upload_bytes {
                    break;
                }
                if meshes.contains(key) {
                    continue;
                }
                if let Some(patch) = stream.patch(key) {
                    if meshes.stage(patch, frame)? {
                        self.report.staged_meshes += 1;
                        self.report.upload_bytes += tile_bytes;
                    }
                }
            }
            let pages: Vec<TileKey> = self.world_missing.iter().filter_map(|key| key.parent()).collect();
            let reads = stream.request_uploads(selected);
            self.report.reads = reads + stream.request_pages(pages);
        } else {
            self.report.reads = stream.request_uploads(selected);
        }
        self.report.observe_stream(stream.report());
        self.prepare_trace(ctx)
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        if ctx.phase == Phase::Upload {
            self.passes.clear();
            self.resources = None;
            self.cull = None;
            self.view_set = Some(ctx.view_set.clone());
            if self.selection_views.is_empty() {
                return Ok(());
            }
            let meshes = self.meshes.as_ref().ok_or("terrain buffers missing")?;
            let gpu = self.gpu.as_ref().ok_or("terrain pipelines missing")?;
            let pages = graph.import_buffer(&meshes.pages, Import::READ_WRITE);
            let boundary = graph.import_buffer(&meshes.boundary, Import::READ_WRITE);
            let indices = graph.import_buffer(&meshes.indices, Import::READ);
            let items = graph.import_buffer(&gpu.items, Import::READ_WRITE);
            let sky_occ = graph.import_buffer(&gpu.sky_occ, Import::READ_WRITE);
            let rock = graph.import_buffer(&gpu.rock, Import::READ_WRITE);
            let snow_form = graph.import_buffer(&gpu.snow_form, Import::READ_WRITE);
            self.resources = Some(TerrainRes {
                pages,
                boundary,
                indices,
                items,
                sky_occ,
                rock,
                snow_form,
            });
            if self.report.upload_bytes > 0
                || !self.items.is_empty()
                || self.sky_occ_pending.is_some()
                || self.rock_dirty
                || self.snow_form_dirty
            {
                let mut pass = graph.transfer_pass("terrain upload", ctx.owner(PASS_UPLOAD));
                if self.report.upload_bytes > 0 {
                    pass = pass.buffer(pages, BufferAccess::CopyDst);
                }
                if !self.items.is_empty() {
                    pass = pass.buffer(items, BufferAccess::CopyDst);
                    if self.report.boundary_upload_bytes > 0 {
                        pass = pass.buffer(boundary, BufferAccess::CopyDst);
                    }
                }
                if self.sky_occ_pending.is_some() {
                    pass = pass.buffer(sky_occ, BufferAccess::CopyDst);
                }
                if self.rock_dirty {
                    pass = pass.buffer(rock, BufferAccess::CopyDst);
                }
                if self.snow_form_dirty {
                    pass = pass.buffer(snow_form, BufferAccess::CopyDst);
                }
                pass.finish()?;
            }
            self.trace.build(graph, ctx, pages, boundary, indices)?;
            return Ok(());
        }
        let Some(res) = self.resources else {
            return Ok(());
        };
        let light = graph
            .board()
            .get::<LightingFrame>()
            .ok_or("planet terrain requires a Lighting feature")?;
        match ctx.phase {
            Phase::Cull => {
                let mut spaces = graph.board().get::<lighting::ShadowCasterSpaces>().unwrap_or_default();
                for (space, center, radius) in self.caster_spaces.iter() {
                    spaces.include(space, center, radius);
                }
                graph.blackboard().insert(spaces);
                if !self.caster_changes.is_empty() {
                    let mut changes = graph.board().get::<lighting::ShadowCasterChanges>().unwrap_or_default();
                    for &(view, center, radius) in &self.caster_changes {
                        changes.push(view, center, radius);
                    }
                    graph.blackboard().insert(changes);
                }
                if self.items.is_empty() {
                    return Ok(());
                }
                self.cull_views.clear();
                self.cull_views.extend(
                    ctx.views
                        .iter()
                        .enumerate()
                        .map(|(v, info)| CullView::camera(v as u32, info.view_projection)),
                );
                let out = {
                    let gpu = self.gpu.as_mut().ok_or("terrain pipelines missing")?;
                    let frame = CullFrame {
                        items: res.items,
                        item_count: self.items.len() as u32,
                        views: &self.cull_views,
                        frames: &self.frames,
                        frame_count: 1,
                        batches: &self.batches,
                    };
                    gpu.culler
                        .build(graph, |p| ctx.owner(PASS_CULL0 + p), &frame)?
                };
                self.cull = Some(out);
            }
            Phase::Prepass => {
                let Some(out) = self.cull else { return Ok(()) };
                for (i, target) in ctx.view_targets.iter().enumerate() {
                    if self.view_frames.get(i).copied().flatten().is_none() {
                        continue;
                    }
                    let prepass_owner = self.push_draw(
                        Pass::DepthPrepass {
                            view: i as u32,
                            cull_view: i as u32,
                        },
                        ctx,
                    );
                    let prepass = graph
                        .render_pass("terrain depth prepass", prepass_owner)
                        .buffer(res.pages, BufferAccess::StorageRead)
                        .buffer(res.boundary, BufferAccess::StorageRead)
                        .buffer(res.indices, BufferAccess::Index)
                        .buffer(out.args, BufferAccess::Indirect)
                        .depth(target.depth, Attach::Keep)
                        .buffer(out.frames, BufferAccess::StorageRead)
                        .buffer(res.sky_occ, BufferAccess::StorageRead);
                    light.declare(prepass).finish()?;
                }
            }
            Phase::ShadowPages => {
                let Some(out) = self.cull else { return Ok(()) };
                let Some(vsm) = graph.board().get::<lighting::VsmFrame>() else { return Ok(()) };
                let gpu = self.gpu.as_mut().ok_or("terrain pipelines missing")?;
                let bin = gpu.page.binner.build(
                    graph,
                    |p| ctx.owner(PASS_BIN0 + p),
                    &cull::BinFrame {
                        items: res.items,
                        item_count: self.items.len() as u32,
                        frames: out.frames,
                        frame_count: out.frame_count,
                        batches: out.batches,
                        batch_count: out.batch_count,
                        list: vsm.list,
                        spaces: vsm.spaces,
                        list_capacity: vsm.list_capacity,
                    },
                )?;
                let owner = self.push_draw(Pass::ShadowPages { bin, vsm }, ctx);
                let pass = graph
                    .render_pass("terrain shadow pages", owner)
                    .buffer(res.pages, BufferAccess::StorageRead)
                    .buffer(res.indices, BufferAccess::Index)
                    .buffer(bin.args, BufferAccess::Indirect)
                    .buffer(bin.instances, BufferAccess::StorageRead)
                    .buffer(out.frames, BufferAccess::StorageRead);
                vsm.declare(pass).finish()?;
            }
            Phase::Opaque => {
                let Some(out) = self.cull else { return Ok(()) };
                let occlusion = graph.board().get::<IndirectOcclusion>();
                let fallback = {
                    let gpu = self.gpu.as_ref().ok_or("terrain pipelines missing")?;
                    graph.import_texture(&gpu.indirect_occlusion_fallback, Import::READ)
                };
                for (i, target) in ctx.view_targets.iter().enumerate() {
                    if self.view_frames.get(i).copied().flatten().is_none() {
                        continue;
                    }
                    let indirect_occlusion = occlusion
                        .and_then(|o| o.for_view(i as u32))
                        .unwrap_or(fallback);
                    let owner = self.push_draw(
                        Pass::Opaque {
                            view: i as u32,
                            cull_view: i as u32,
                            indirect_occlusion,
                        },
                        ctx,
                    );
                    let pass = graph
                        .render_pass("terrain opaque", owner)
                        .buffer(res.pages, BufferAccess::StorageRead)
                        .buffer(res.boundary, BufferAccess::StorageRead)
                        .buffer(res.indices, BufferAccess::Index)
                        .buffer(out.args, BufferAccess::Indirect)
                        .color(target.color, Attach::Keep)
                        .color(target.motion, Attach::Keep)
                        .depth(target.depth, Attach::Keep)
                        .buffer(out.frames, BufferAccess::StorageRead)
                        .buffer(res.sky_occ, BufferAccess::StorageRead)
                        .buffer(res.rock, BufferAccess::Uniform)
                        .buffer(res.snow_form, BufferAccess::Uniform)
                        .sample(indirect_occlusion);
                    light.declare(pass).finish()?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn execute(&self, id: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let gpu = self.gpu.as_ref().ok_or("terrain pipelines missing")?;
        let meshes = self.meshes.as_ref().ok_or("terrain buffers missing")?;
        if id == PASS_UPLOAD {
            let enc = ctx.encoder()?;
            if self.report.upload_bytes > 0 {
                meshes.upload(enc)?;
            }
            if !self.items.is_empty() {
                enc.upload(&gpu.items, 0, bytemuck::cast_slice(&self.items))?;
                for (offset, bytes) in meshes.borders.pending() {
                    enc.upload(&meshes.boundary, offset, bytes)?;
                }
            }
            if let Some(words) = &self.sky_occ_pending {
                enc.upload(&gpu.sky_occ, 0, bytemuck::cast_slice(words))?;
            }
            if self.rock_dirty {
                enc.upload(&gpu.rock, 0, bytes_of(&self.rock_desc))?;
            }
            if self.snow_form_dirty {
                enc.upload(&gpu.snow_form, 0, bytes_of(&self.snow_form))?;
            }
            return Ok(());
        }
        if id >= PASS_TRACE {
            return self.trace.execute(id - PASS_TRACE, ctx);
        }
        if (PASS_CULL0..PASS_DRAW0).contains(&id) {
            return gpu.culler.execute(id - PASS_CULL0, ctx);
        }
        if (PASS_BIN0..PASS_BIN0 + cull::BIN_PASSES).contains(&id) {
            return gpu.page.binner.execute(id - PASS_BIN0, ctx);
        }
        let view_set = self
            .view_set
            .as_ref()
            .ok_or("terrain view bindings missing")?;
        let pass = *self
            .passes
            .get((id - PASS_DRAW0) as usize)
            .ok_or("unknown terrain pass")?;
        let out = self.cull.ok_or("terrain was not culled this frame")?;
        let light = ctx
            .board()
            .get::<LightingFrame>()
            .ok_or("terrain light buffers missing")?;
        let res = self.resources.ok_or("terrain pages missing")?;
        match pass {
            Pass::ShadowPages { bin, vsm } => {
                let page = &gpu.page;
                let args = ctx.buffer(bin.args)?.clone();
                let vsm_set = ctx.binding_set(&page.vsm, vsm.page_bindings())?;
                let geometry = ctx.binding_set(
                    &page.geometry,
                    [PassBinding::Buffer(res.pages), PassBinding::Buffer(bin.instances), PassBinding::Buffer(out.frames)],
                )?;
                let rp = ctx.render()?;
                rp.set_pipeline(&page.pipeline);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &vsm_set);
                rp.set_binding_set(3, &geometry);
                rp.set_index_buffer(&meshes.indices, 0, meshes.index_format());
                if bin.batch_count > 0 {
                    rp.multi_draw_indexed_indirect(&args, 0, bin.batch_count);
                }
            }
            Pass::DepthPrepass { view, cull_view } => {
                let args = ctx.buffer(out.args)?.clone();
                let lights = ctx.binding_set(&gpu.lighting, light.bindings())?;
                let frames = ctx.binding_set(
                    &gpu.depth_frames,
                    [
                        PassBinding::Buffer(res.pages),
                        PassBinding::Buffer(res.boundary),
                        PassBinding::Buffer(out.frames),
                        PassBinding::Buffer(res.sky_occ),
                    ],
                )?;
                let rp = ctx.render()?;
                rp.set_pipeline(&gpu.depth_prepass);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &lights);
                rp.set_binding_set(3, &frames);
                self.record_meshes(
                    rp,
                    meshes,
                    &args,
                    self.params(view)?,
                    cull_view,
                    false,
                );
            }
            Pass::Opaque {
                view,
                cull_view,
                indirect_occlusion,
            } => {
                let args = ctx.buffer(out.args)?.clone();
                let lights = ctx.binding_set(&gpu.lighting, light.bindings())?;
                let frames = ctx.binding_set(
                    &gpu.frames,
                    [
                        PassBinding::Buffer(res.pages),
                        PassBinding::Buffer(res.boundary),
                        PassBinding::Buffer(out.frames),
                        PassBinding::Buffer(res.sky_occ),
                        PassBinding::Buffer(res.rock),
                        PassBinding::Buffer(res.snow_form),
                        PassBinding::SampledTexture(indirect_occlusion),
                    ],
                )?;
                let rp = ctx.render()?;
                rp.set_pipeline(&gpu.opaque);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &lights);
                rp.set_binding_set(3, &frames);
                self.record_meshes(
                    rp,
                    meshes,
                    &args,
                    self.params(view)?,
                    cull_view,
                    self.diagnostic_levels,
                );
            }
        }
        Ok(())
    }

    fn submitted(&mut self, _: &FrameInfo) {
        if let Some(meshes) = &mut self.meshes {
            meshes.commit();
        }
        self.sky_occ_pending = None;
        self.rock_dirty = false;
        self.snow_form_dirty = false;
    }
}
