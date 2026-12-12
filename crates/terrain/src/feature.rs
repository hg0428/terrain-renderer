use std::sync::Arc;

use bytemuck::bytes_of;
use cull::{Batch, CullFrame, CullItem, CullOutput, CullView, Culler, FrameEntry, ITEM_CASTS_SHADOWS, PASSES as CULL_PASSES};
use glam::DVec3;
use lighting::{GROUP2_ENTRIES, LightingFrame, SHADOW_RECORD_ENTRIES, ShadowView, ShadowViews};
use lod::{
    Budget, Edge, Node, PerspectiveView, Quality, Residency, Selector, Source, TileKey,
    max_projected_error,
};
use render_core::gpu::{
    BindingKind, BindingLayout, BindingLayoutDesc, BindingSet, Blend, Buffer, BufferDesc, BufferUsage, ColorTarget, Compare, DepthState,
    MemoryPool, Primitive, RenderPass, RenderPipeline, RenderPipelineDesc,
};
use render_core::graph::{
    Attach, BufferAccess, BufferRes, FrameGraph, Import, PassBinding, PassContext,
};
use render_core::precision::{FrameView, GpuPos};
use render_core::shaders::compose::Link;
use render_core::{
    BuildContext, FeatureError, FrameInfo, Mode, Phase, PrepareContext, Projection,
    RegisterContext, RenderFeature, SpaceId, ViewTargets,
};

use crate::gpu::{DrawParams, Meshes, POOL};
use crate::{BalancedCut, ElevationAsset, StreamBudget, StreamingElevation};

/// Budgets and controls for one planetary terrain feature.
#[derive(Clone, Copy, Debug)]
pub struct TerrainSettings {
    /// Screen-space quality policy, shared across this feature's views.
    pub quality: Quality,
    /// Visible terrain geometry across regular views and refinement work per frame.
    /// The shadow atlas has its own budget in `Lighting`.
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
}

impl TerrainReport {
    fn observe_stream(&mut self, streaming: crate::StreamReport) {
        self.completed_reads = streaming.completed_reads;
        self.max_read_frames = streaming.max_read_frames;
        self.page_evictions = streaming.page_evictions;
        self.ready_pages = streaming.ready_pages;
        self.pending_pages = streaming.pending_pages;
        self.failed_pages = streaming.failed_pages;
        self.refining = self.requests != 0 || self.upload_bytes != 0
            || self.pending_pages != 0 || self.failed_pages != 0;
    }
}

/// Renders cooked elevation using the shared HDR/depth targets and directional lighting.
/// Add [`lighting::Lighting`] before this feature. The host selects cameras as usual. GPU
/// uploads are bounded and the drawable cut stays on its parents until detail is submitted.
pub struct PlanetTerrain {
    space: SpaceId,
    asset: Arc<ElevationAsset>,
    settings: TerrainSettings,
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
    frames: Vec<FrameEntry>,
    cull_views: Vec<CullView>,
    shadow_views: ShadowViews,
    cull: Option<CullOutput>,
    resources: Option<TerrainRes>,
    view_set: Option<BindingSet>,
    passes: Vec<Pass>,
    report: TerrainReport,
    /// Color patches by their LOD level. Uniformly luminous colors make gaps visible against
    /// the background regardless of lighting.
    pub diagnostic_levels: bool,
}

const PASS_UPLOAD: u32 = 0;
const PASS_CULL0: u32 = 1;
const PASS_DRAW0: u32 = PASS_CULL0 + CULL_PASSES;

struct Pipelines {
    opaque: RenderPipeline,
    shadow: RenderPipeline,
    lighting: BindingLayout,
    shadow_records: BindingLayout,
    frames: BindingLayout,
    geometry: BindingLayout,
    culler: Culler,
    items: Buffer,
}

struct DrawMesh {
    level: u32,
}

#[derive(Clone, Copy)]
struct TerrainRes {
    pages: BufferRes,
    boundary: BufferRes,
    indices: BufferRes,
    items: BufferRes,
}

#[derive(Clone, Copy)]
enum Pass {
    Opaque { view: u32, cull_view: u32 },
    Shadow { shadow: ShadowView, cull_view: u32 },
}

impl PlanetTerrain {
    /// Creates a feature for a loaded elevation asset in its body-fixed space.
    pub fn new(space: SpaceId, asset: Arc<ElevationAsset>, settings: TerrainSettings) -> Self {
        let balance = BalancedCut::for_layout(asset.layout());
        Self {
            space,
            asset,
            settings,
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
            frames: Vec::new(),
            cull_views: Vec::new(),
            shadow_views: ShadowViews::default(),
            cull: None,
            resources: None,
            view_set: None,
            passes: Vec::new(),
            report: TerrainReport::default(),
            diagnostic_levels: false,
        }
    }

    /// Observes the most recent stitched cut and upload state.
    pub fn report(&self) -> TerrainReport {
        let mut report = self.report;
        if let Some(meshes) = &self.meshes {
            report.resident = meshes.resident_count();
            report.resident_deepest = meshes.resident_deepest();
            report.mesh_bytes = meshes.buffers_bytes();
        }
        report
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
                    rp.set_immediates(std::mem::offset_of!(DrawParams, diagnostic_level) as u32, bytes_of(&mesh.level));
                }
                rp.draw_indexed_indirect(args, out.draw_args(cull_view, b as u32));
            }
        } else {
            rp.multi_draw_indexed_indirect(args, out.view_args(cull_view), out.batch_count);
        }
    }

    fn params(&self, view: u32, light: u32, cascade: u32) -> Result<DrawParams, FeatureError> {
        let frame = self.view_frames.get(view as usize).copied().flatten().ok_or("terrain frame missing")?;
        Ok(DrawParams { frame, view, light, cascade, diagnostic_level: u32::MAX })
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
            &Link::new("terrain::forward")
                .constant("GRID_QUADS", format!("{}u", self.asset.layout().quads()))
                .constant("COMPACT", meshes.compact)
                .constant("RADIX", format!("{}u", crate::gpu::RADIX))
                .constant("HAS_STATE", self.asset.layout().has_snow_state()),
            &[("terrain::material", "evaluate_terrain")],
        )?;
        let lighting = device.create_binding_layout(&BindingLayoutDesc {
            label: "terrain lighting",
            entries: &GROUP2_ENTRIES,
        })?;
        let shadow_records = device.create_binding_layout(&BindingLayoutDesc {
            label: "terrain shadow records",
            entries: &SHADOW_RECORD_ENTRIES,
        })?;
        let frames = device.create_binding_layout(&BindingLayoutDesc {
            label: "terrain frames",
            entries: &[BindingKind::Storage { read_only: true }; 3],
        })?;
        let geometry = device.create_binding_layout(&BindingLayoutDesc {
            label: "terrain shadow geometry",
            entries: &[BindingKind::Storage { read_only: true }],
        })?;
        let depth = Some(DepthState {
            format: ViewTargets::DEPTH,
            write: true,
            compare: Compare::Greater,
        });
        let opaque = device.create_render_pipeline(&RenderPipelineDesc {
            label: "planet terrain opaque",
            shader: &shader,
            vertex_entry: "terrain_vs",
            fragment_entry: Some("terrain_fs"),
            vertex_buffers: &[],
            targets: &[
                ColorTarget { format: ViewTargets::COLOR, blend: Blend::Replace },
                ColorTarget { format: ViewTargets::MOTION, blend: Blend::Replace },
            ],
            depth,
            primitive: Primitive::default(),
            sets: &[ctx.view_layout, &lighting, &frames],
            immediate_size: size_of::<DrawParams>() as u32,
        })?;
        let shadow = device.create_render_pipeline(&RenderPipelineDesc {
            label: "planet terrain shadow",
            shader: &shader,
            vertex_entry: "terrain_shadow_vs",
            fragment_entry: None,
            vertex_buffers: &[],
            targets: &[],
            depth,
            primitive: Primitive::default(),
            sets: &[ctx.view_layout, &shadow_records, &geometry],
            immediate_size: size_of::<DrawParams>() as u32,
        })?;
        let items = device.create_buffer(&BufferDesc {
            label: "terrain cull items",
            size: (64 * std::mem::size_of::<CullItem>()) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })?;
        self.gpu = Some(Pipelines { opaque, shadow, lighting, shadow_records, frames, geometry, culler, items });
        self.meshes = Some(meshes);
        ctx.build_in(&[Phase::Upload, Phase::Shadows, Phase::Opaque]);
        Ok(())
    }

    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), FeatureError> {
        self.view_frames.clear();
        self.previous_frames.clear();
        self.selection_views.clear();
        self.draw_set.clear();
        self.items.clear();
        self.batches.clear();
        self.frames.clear();
        self.cull = None;
        self.report = TerrainReport::default();
        let stream = self.stream.as_mut().ok_or("terrain stream missing")?;
        let meshes = self
            .meshes
            .as_mut()
            .ok_or("terrain vertex buffers missing")?;
        meshes.abandon_unsubmitted();
        let failures = stream.begin_frame();
        self.report.failures = failures.len();
        for failure in failures {
            log::warn!(
                "terrain detail page {:?}: {}",
                failure.parent,
                failure.error
            );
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
            let previous = ctx.previous_frame_view(i, self.space);
            self.previous_frames.push(Some(previous.unwrap_or(fv)));
            self.view_frames.push(Some(fv));
        }
        if self.selection_views.is_empty() {
            self.report.observe_stream(stream.report());
            return Ok(());
        }
        let source = GpuSource {
            stream,
            meshes,
            view_count: self.selection_views.len() as u64,
        };
        let views = &self.selection_views;
        let selected = self.selector.select(
            &source,
            self.settings.quality,
            self.settings.selection,
            |_, node| max_projected_error(views, node.bounds, node.geometric_error),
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
        let balanced = self.balance.build(&selected.draws);
        meshes.prepare_indices(ctx.device, balanced.iter().map(|tile| tile.stitches), frame)?;
        meshes.prepare_cut(balanced)?;
        self.report.boundary_upload_bytes = meshes.borders.pending().map(|(_, bytes)| bytes.len() as u64).sum();
        for tile in balanced {
            let base = meshes.base_vertex(tile.key);
            let indices = meshes.index_range(tile.stitches);
            let (center, radius) = match stream.asset().info(tile.key) {
                Some(info) => {
                    if let Some(error) = max_projected_error(views, info.bounds, info.error_metres) {
                        self.report.drawn_error_pixels = self.report.drawn_error_pixels.max(error);
                    }
                    (info.bounds.center(), info.bounds.radius())
                }
                // No published bound: keep the patch by giving it a sphere the frustum cannot reject.
                None => (DVec3::ZERO, 1.0e8),
            };
            let Ok(center) = GpuPos::from_f64(center) else {
                log::warn!("terrain patch {:?} is outside the fixed-point range and was not drawn", tile.key);
                continue;
            };
            let radius = (radius * (1.0 + 1e-6)) as f32;
            if !radius.is_finite() {
                log::warn!("terrain patch {:?} has a non-finite bound and was not drawn", tile.key);
                continue;
            }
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
            self.batches.push(Batch { index_count: indices.end - indices.start, first_index: indices.start, base_vertex: base, capacity: 1, ..Default::default() });
            self.draw_set.push(DrawMesh { level: u32::from(tile.key.level()) });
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
        meshes.protect(&selected.replacements, frame);

        self.report.awaiting_mesh_upload = selected
            .requests
            .iter()
            .filter(|request| stream.patch(request.key).is_some())
            .count();
        let tile_bytes = meshes.tile_bytes();
        let uploads = (self.settings.upload_bytes / tile_bytes)
            .min(self.report.awaiting_mesh_upload as u64) as usize;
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
        self.report.reads = stream.request(selected);
        self.report.observe_stream(stream.report());
        Ok(())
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
            self.resources = Some(TerrainRes { pages, boundary, indices, items });
            if self.report.upload_bytes > 0 || !self.items.is_empty() {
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
                pass.finish()?;
            }
            return Ok(());
        }
        let Some(res) = self.resources else { return Ok(()) };
        let light = graph.board().get::<LightingFrame>().ok_or("planet terrain requires a Lighting feature")?;
        match ctx.phase {
            Phase::Shadows => {
                if self.items.is_empty() {
                    return Ok(());
                }
                self.cull_views.clear();
                self.cull_views.extend(ctx.views.iter().enumerate().map(|(v, info)| CullView::camera(v as u32, info.view_projection)));
                self.shadow_views = graph.board().get::<ShadowViews>().unwrap_or_default();
                self.cull_views.extend(self.shadow_views.as_slice().iter().map(|sv| CullView::shadow(sv.view, sv.clip_from_render)));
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
                    gpu.culler.build(graph, |p| ctx.owner(PASS_CULL0 + p), &frame)?
                };
                self.cull = Some(out);
                let cameras = self.view_frames.len() as u32;
                for k in 0..self.shadow_views.as_slice().len() {
                    let shadow = self.shadow_views.as_slice()[k];
                    if self.view_frames.get(shadow.view as usize).copied().flatten().is_none() {
                        continue;
                    }
                    let owner = self.push_draw(Pass::Shadow { shadow, cull_view: cameras + k as u32 }, ctx);
                    graph
                        .render_pass("terrain shadow cascade", owner)
                        .buffer(res.pages, BufferAccess::StorageRead)
                        .buffer(res.indices, BufferAccess::Index)
                        .buffer(out.args, BufferAccess::Indirect)
                        .buffer(light.ranges, BufferAccess::StorageRead)
                        .buffer(light.records, BufferAccess::StorageRead)
                        .depth(light.atlas, Attach::Keep)
                        .finish()?;
                }
            }
            Phase::Opaque => {
                let Some(out) = self.cull else { return Ok(()) };
                for (i, target) in ctx.view_targets.iter().enumerate() {
                    if self.view_frames.get(i).copied().flatten().is_none() {
                        continue;
                    }
                    let owner = self.push_draw(Pass::Opaque { view: i as u32, cull_view: i as u32 }, ctx);
                    let pass = graph
                        .render_pass("terrain opaque", owner)
                        .buffer(res.pages, BufferAccess::StorageRead)
                        .buffer(res.boundary, BufferAccess::StorageRead)
                        .buffer(res.indices, BufferAccess::Index)
                        .buffer(out.args, BufferAccess::Indirect)
                        .color(target.color, Attach::Keep)
                        .color(target.motion, Attach::Keep)
                        .depth(target.depth, Attach::Keep)
                        .buffer(out.frames, BufferAccess::StorageRead);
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
            return Ok(());
        }
        if (PASS_CULL0..PASS_DRAW0).contains(&id) {
            return gpu.culler.execute(id - PASS_CULL0, ctx);
        }
        let view_set = self.view_set.as_ref().ok_or("terrain view bindings missing")?;
        let pass = *self.passes.get((id - PASS_DRAW0) as usize).ok_or("unknown terrain pass")?;
        let out = self.cull.ok_or("terrain was not culled this frame")?;
        let args = ctx.buffer(out.args)?.clone();
        let light = ctx.board().get::<LightingFrame>().ok_or("terrain light buffers missing")?;
        let res = self.resources.ok_or("terrain pages missing")?;
        match pass {
            Pass::Opaque { view, cull_view } => {
                let lights = ctx.binding_set(&gpu.lighting, light.bindings())?;
                let frames = ctx.binding_set(&gpu.frames, [
                    PassBinding::Buffer(res.pages), PassBinding::Buffer(res.boundary),
                    PassBinding::Buffer(out.frames),
                ])?;
                let rp = ctx.render()?;
                rp.set_pipeline(&gpu.opaque);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &lights);
                rp.set_binding_set(3, &frames);
                self.record_meshes(rp, meshes, &args, self.params(view, 0, 0)?, cull_view, self.diagnostic_levels);
            }
            Pass::Shadow { shadow, cull_view } => {
                let records = ctx.binding_set(&gpu.shadow_records, light.shadow_record_bindings())?;
                let geometry = ctx.binding_set(&gpu.geometry, [PassBinding::Buffer(res.pages)])?;
                let rp = ctx.render()?;
                let [x, y, w, h] = shadow.rect;
                rp.set_viewport(x as f32, y as f32, w as f32, h as f32);
                rp.set_scissor(x, y, w, h);
                rp.set_pipeline(&gpu.shadow);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &records);
                rp.set_binding_set(3, &geometry);
                self.record_meshes(rp, meshes, &args, self.params(shadow.view, shadow.record, shadow.cascade)?, cull_view, false);
            }
        }
        Ok(())
    }

    fn submitted(&mut self, _: &FrameInfo) {
        if let Some(meshes) = &mut self.meshes {
            meshes.commit();
        }
    }
}
