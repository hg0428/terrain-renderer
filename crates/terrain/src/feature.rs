use std::ops::Range;
use std::sync::Arc;

use bytemuck::bytes_of;
use lighting::{GROUP2_ENTRIES, LightingFrame, SHADOW_RECORD_ENTRIES, ShadowView, ShadowViews};
use lod::{
    Budget, Node, PerspectiveView, Quality, Residency, Selector, Source, TileKey,
    max_projected_error,
};
use render_core::gpu::{
    BindingLayout, BindingLayoutDesc, BindingSet, Blend, ColorTarget, Compare, DepthState,
    IndexFormat, Primitive, RenderPass, RenderPipeline, RenderPipelineDesc,
};
use render_core::graph::{
    Attach, BufferAccess, BufferRes, FrameGraph, Import, PassContext,
};
use render_core::precision::FrameView;
use render_core::shaders::compose::Link;
use render_core::{
    BuildContext, FeatureError, FrameInfo, Mode, Phase, PrepareContext, Projection,
    RegisterContext, RenderFeature, SpaceId, ViewTargets,
};

use crate::gpu::{DrawParams, Meshes, POOL, VERTEX_LAYOUT};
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
    /// Budget for the GPU vertex arena and shared index patterns.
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
                requests: 32,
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
    /// Maximum projected deviation of the drawn patches, using their conservative bounds.
    pub drawn_error_pixels: f64,
    /// Patches with one or more transition edges.
    pub stitched: usize,
    /// Detail page reads started that frame.
    pub reads: usize,
    /// Detail page failures observed that frame.
    pub failures: usize,
    /// Bytes staged for geometry this frame.
    pub upload_bytes: u64,
    /// Whether asynchronous I/O, another upload, or a rate limit may change the next cut.
    pub refining: bool,
    /// GPU vertex and index buffers allocated for the feature.
    pub mesh_bytes: u64,
    /// Patches with committed geometry in those buffers.
    pub resident: usize,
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
    selection_views: Vec<PerspectiveView>,
    draw_set: Vec<DrawMesh>,
    resources: Option<(BufferRes, BufferRes)>,
    view_set: Option<BindingSet>,
    passes: Vec<Pass>,
    report: TerrainReport,
    /// Color patches by their LOD level. Uniformly luminous colors make gaps visible against
    /// the background regardless of lighting.
    pub diagnostic_levels: bool,
}

struct Pipelines {
    opaque: RenderPipeline,
    shadow: RenderPipeline,
    lighting: BindingLayout,
    shadow_records: BindingLayout,
}

struct DrawMesh {
    indices: Range<u32>,
    base: i32,
    level: u32,
}

#[derive(Clone, Copy)]
enum Pass {
    Upload,
    Opaque(u32),
    Shadow(ShadowView),
}

impl PlanetTerrain {
    /// Creates a feature for a loaded elevation asset in its body-fixed space.
    pub fn new(space: SpaceId, asset: Arc<ElevationAsset>, settings: TerrainSettings) -> Self {
        Self {
            space,
            asset,
            settings,
            stream: None,
            gpu: None,
            meshes: None,
            selector: Selector::default(),
            balance: BalancedCut::default(),
            view_frames: Vec::new(),
            selection_views: Vec::new(),
            draw_set: Vec::new(),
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
            report.mesh_bytes = meshes.buffers_bytes();
        }
        report
    }

    fn next_pass(&mut self, pass: Pass, ctx: &BuildContext) -> render_core::graph::PassOwner {
        let owner = ctx.owner(self.passes.len() as u32);
        self.passes.push(pass);
        owner
    }

    fn record_meshes(
        &self,
        rp: &mut RenderPass<'_>,
        meshes: &Meshes,
        params: DrawParams,
        show_level: bool,
    ) {
        rp.set_vertex_buffer(0, &meshes.vertices, 0);
        rp.set_index_buffer(&meshes.indices, 0, IndexFormat::U32);
        rp.set_immediates(0, bytes_of(&params));
        for mesh in &self.draw_set {
            if show_level {
                rp.set_immediates(
                    std::mem::offset_of!(DrawParams, diagnostic_level) as u32,
                    bytes_of(&mesh.level),
                );
            }
            rp.draw_indexed(mesh.indices.clone(), mesh.base, 0..1);
        }
    }
}

struct GpuSource<'a> {
    stream: &'a StreamingElevation,
    meshes: &'a Meshes,
    view_count: u64,
}

impl Source<TileKey> for GpuSource<'_> {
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
        let meshes = Meshes::new(device, &self.asset, budget)?;
        if self.stream.is_none() {
            self.stream = Some(StreamingElevation::new(
                self.asset.clone(),
                ctx.host.clone(),
                self.settings.heights,
            )?);
        }

        ctx.shaders
            .add("terrain::material", include_str!("terrain_material.wesl"));
        ctx.shaders
            .add("terrain::forward", include_str!("terrain.wesl"));
        let shader = ctx.shaders.shader_checked(
            device,
            "planet terrain",
            &Link::new("terrain::forward"),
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
            vertex_buffers: &VERTEX_LAYOUT,
            targets: &[ColorTarget {
                format: ViewTargets::COLOR,
                blend: Blend::Replace,
            }],
            depth,
            primitive: Primitive::default(),
            sets: &[ctx.view_layout, &lighting],
            immediate_size: size_of::<DrawParams>() as u32,
        })?;
        let shadow = device.create_render_pipeline(&RenderPipelineDesc {
            label: "planet terrain shadow",
            shader: &shader,
            vertex_entry: "terrain_shadow_vs",
            fragment_entry: None,
            vertex_buffers: &VERTEX_LAYOUT,
            targets: &[],
            depth,
            primitive: Primitive::default(),
            sets: &[ctx.view_layout, &shadow_records],
            immediate_size: size_of::<DrawParams>() as u32,
        })?;
        self.gpu = Some(Pipelines {
            opaque,
            shadow,
            lighting,
            shadow_records,
        });
        self.meshes = Some(meshes);
        ctx.build_in(&[Phase::Upload, Phase::Shadows, Phase::Opaque]);
        Ok(())
    }

    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), FeatureError> {
        self.view_frames.clear();
        self.selection_views.clear();
        self.draw_set.clear();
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
            self.view_frames.push(Some(fv));
        }
        if self.selection_views.is_empty() {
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
        for tile in self.balance.build(&selected.draws) {
            let base = meshes
                .base_vertex(tile.key)
                .ok_or("terrain fallback ancestor was not resident")?;
            self.draw_set.push(DrawMesh {
                indices: meshes.index_range(tile.stitches),
                base,
                level: u32::from(tile.key.level()),
            });
            self.report.deepest = self.report.deepest.max(tile.key.level());
            if let Some(info) = stream.asset().info(tile.key)
                && let Some(error) = max_projected_error(views, info.bounds, info.error_metres)
            {
                self.report.drawn_error_pixels = self.report.drawn_error_pixels.max(error);
            }
            self.report.stitched += usize::from(tile.stitches != Default::default());
        }
        self.report.drawn = self.draw_set.len();
        for draw in &selected.draws {
            // Balance uses these same ancestors and may display one of them.
            meshes.touch_path(draw.key, frame);
        }

        let tile_bytes = meshes.tile_bytes();
        for request in &selected.requests {
            if self.report.upload_bytes + tile_bytes > self.settings.upload_bytes {
                break;
            }
            if let Some(patch) = stream.patch(request.key) {
                // Do not evict the other siblings while admitting the last missing one.
                if let Some(children) = request.parent.children() {
                    for sibling in children {
                        meshes.touch_path(sibling, frame);
                    }
                }
                if meshes.stage(patch, frame)? {
                    self.report.upload_bytes += tile_bytes;
                }
            }
        }
        self.report.reads = stream.request(selected);
        let streaming = stream.report();
        self.report.refining = self.report.upload_bytes > 0
            || streaming.pending_pages > 0
            || streaming.failed_pages > 0;
        Ok(())
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        if ctx.phase == Phase::Upload {
            self.passes.clear();
            self.resources = None;
            self.view_set = Some(ctx.view_set.clone());
            if self.selection_views.is_empty() {
                return Ok(());
            }
            let meshes = self.meshes.as_ref().ok_or("terrain buffers missing")?;
            let vertices = graph.import_buffer(&meshes.vertices, Import::READ_WRITE);
            let indices = graph.import_buffer(&meshes.indices, Import::READ);
            self.resources = Some((vertices, indices));
            if self.report.upload_bytes > 0 {
                let owner = self.next_pass(Pass::Upload, ctx);
                graph
                    .transfer_pass("terrain mesh upload", owner)
                    .buffer(vertices, BufferAccess::CopyDst)
                    .side_effects()
                    .finish()?;
            }
            return Ok(());
        }
        let Some((vertices, indices)) = self.resources else {
            return Ok(());
        };
        let light = graph
            .board()
            .get::<LightingFrame>()
            .ok_or("planet terrain requires a Lighting feature")?;
        match ctx.phase {
            Phase::Shadows => {
                if let Some(shadows) = graph.board().get::<ShadowViews>() {
                    for &shadow in shadows.as_slice() {
                        if self.view_frames[shadow.view as usize].is_some() {
                            let owner = self.next_pass(Pass::Shadow(shadow), ctx);
                            graph
                                .render_pass("terrain shadow cascade", owner)
                                .buffer(vertices, BufferAccess::Vertex)
                                .buffer(indices, BufferAccess::Index)
                                .buffer(light.ranges, BufferAccess::StorageRead)
                                .buffer(light.records, BufferAccess::StorageRead)
                                .depth(light.atlas, Attach::Keep)
                                .finish()?;
                        }
                    }
                }
            }
            Phase::Opaque => {
                for (i, target) in ctx.view_targets.iter().enumerate() {
                    if self.view_frames[i].is_some() {
                        let owner = self.next_pass(Pass::Opaque(i as u32), ctx);
                        let pass = graph
                            .render_pass("terrain opaque", owner)
                            .buffer(vertices, BufferAccess::Vertex)
                            .buffer(indices, BufferAccess::Index)
                            .color(target.color, Attach::Keep)
                            .depth(target.depth, Attach::Keep);
                        light.declare(pass).finish()?;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn execute(&self, id: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let gpu = self.gpu.as_ref().ok_or("terrain pipelines missing")?;
        let meshes = self.meshes.as_ref().ok_or("terrain buffers missing")?;
        let view_set = self
            .view_set
            .as_ref()
            .ok_or("terrain view bindings missing")?;
        let pass = *self.passes.get(id as usize).ok_or("unknown terrain pass")?;
        if matches!(pass, Pass::Upload) {
            return meshes.upload(ctx.encoder()?);
        }
        let light = ctx
            .board()
            .get::<LightingFrame>()
            .ok_or("terrain light buffers missing")?;
        match pass {
            Pass::Opaque(view) => {
                let lights = ctx.binding_set(&gpu.lighting, light.bindings())?;
                let rp = ctx.render()?;
                rp.set_pipeline(&gpu.opaque);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &lights);
                self.record_meshes(
                    rp,
                    meshes,
                    DrawParams {
                        frame: self.view_frames[view as usize].ok_or("terrain frame missing")?,
                        view,
                        light: 0,
                        cascade: 0,
                        diagnostic_level: u32::MAX,
                    },
                    self.diagnostic_levels,
                );
            }
            Pass::Shadow(shadow) => {
                let records = ctx.binding_set(&gpu.shadow_records, light.shadow_record_bindings())?;
                let rp = ctx.render()?;
                let [x, y, w, h] = shadow.rect;
                rp.set_viewport(x as f32, y as f32, w as f32, h as f32);
                rp.set_scissor(x, y, w, h);
                rp.set_pipeline(&gpu.shadow);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &records);
                self.record_meshes(
                    rp,
                    meshes,
                    DrawParams {
                        frame: self.view_frames[shadow.view as usize]
                            .ok_or("terrain shadow frame missing")?,
                        view: shadow.view,
                        light: shadow.record,
                        cascade: shadow.cascade,
                        diagnostic_level: u32::MAX,
                    },
                    false,
                );
            }
            Pass::Upload => unreachable!(),
        }
        Ok(())
    }

    fn submitted(&mut self, _: &FrameInfo) {
        if let Some(meshes) = &mut self.meshes {
            meshes.commit();
        }
    }
}
