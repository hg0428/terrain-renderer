//! The meshes feature: static triangle meshes, instances placed in spaces, drawn forward-lit
//! into every view and into every shadow map (cascades, or virtual shadow pages).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::{Pod, Zeroable};
use cull::{BIN_PASSES, Batch, BinFrame, BinOutput, Binner, CullFrame, CullItem, CullOutput, CullView, Culler, FrameEntry, ITEM_CASTS_SHADOWS, PASSES as CULL_PASSES};
use glam::{DMat3, DQuat, DVec3, Mat4, Vec3};
use lighting::{GROUP2_ENTRIES, LightingFrame, ShadowCasterChanges, ShadowViews, VSM_PAGE_ENTRIES, VsmFrame};
use material::{MaterialFrame, MaterialId, OPENPBR_PURE};
use render_core::gpu::{
    BindingKind, BindingLayout, BindingLayoutDesc, BindingSet, Blend, BufferDesc, BufferUsage, ColorTarget, Compare, Cull, DepthState, IndexFormat,
    MemoryPool, Primitive, RenderPipeline, RenderPipelineDesc,
};
use render_core::graph::{Attach, BufferAccess, BufferRes, FrameGraph, Import, PassBinding, PassContext};
use render_core::shaders::compose::Link;
use render_core::precision::GpuPos;
use render_core::{
    Allocator, BuildContext, FeatureError, GpuTable, Id, Mode, Phase, Placement, PrepareContext, RegisterContext, RenderFeature, Slots, SpaceId, Updates,
    ViewTargets,
};

use crate::data::{MeshData, VertexGpu};

/// Marker for mesh handles.
#[derive(Debug)]
pub enum Mesh {}
/// A mesh's handle.
pub type MeshId = Id<Mesh>;
/// Marker for instance handles.
#[derive(Debug)]
pub enum Instance {}
/// An instance's handle.
pub type InstanceId = Id<Instance>;

/// One placed copy of a mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshInstance {
    /// Which mesh.
    pub mesh: MeshId,
    /// Its material (OpenPBR).
    pub material: MaterialId,
    /// Where: a space, a position in it, an orientation.
    pub placement: Placement,
    /// Scale along the object's axes (non-uniform scale keeps normals correct).
    pub scale: Vec3,
    /// Draw into shadow maps.
    pub cast_shadows: bool,
}

#[derive(Debug)]
enum Update {
    CreateMesh(MeshId, Box<MeshData>),
    RemoveMesh(MeshId),
    CreateInstance(InstanceId, MeshInstance),
    SetInstance(InstanceId, MeshInstance),
    RemoveInstance(InstanceId),
}

/// Sends mesh and instance changes to a [`Meshes`] feature from any thread; applied at the
/// start of the next frame, in order.
#[derive(Clone, Debug)]
pub struct MeshQueue {
    meshes: Arc<Allocator>,
    instances: Arc<Allocator>,
    updates: Updates<Update>,
}

impl MeshQueue {
    /// Uploads a mesh. Invalid data is reported and the handle stays empty.
    pub fn create_mesh(&self, data: MeshData) -> MeshId {
        let id = self.meshes.reserve();
        self.updates.push(Update::CreateMesh(id, Box::new(data)));
        id
    }
    /// Removes a mesh; its instances stop drawing (reported once per frame).
    pub fn remove_mesh(&self, id: MeshId) {
        self.updates.push(Update::RemoveMesh(id));
    }
    /// Places an instance.
    pub fn create_instance(&self, instance: MeshInstance) -> InstanceId {
        let id = self.instances.reserve();
        self.updates.push(Update::CreateInstance(id, instance));
        id
    }
    /// Moves or changes an instance.
    pub fn set_instance(&self, id: InstanceId, instance: MeshInstance) {
        self.updates.push(Update::SetInstance(id, instance));
    }
    /// Removes an instance.
    pub fn remove_instance(&self, id: InstanceId) {
        self.updates.push(Update::RemoveInstance(id));
    }
}

/// `Instance` in `mesh.wesl` (224 bytes): one per instance per frame, in its space. The vertex
/// shader brings it to each view's render space through the frame table (decision 0004), and the
/// previous transform through last frame's entry for motion vectors.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct InstanceGpu {
    origin: GpuPos,
    frame: u32,
    material: u32,
    /// Rows of rotation · scale, in the space's axes (w unused).
    linear: [[f32; 4]; 3],
    /// Rows of its inverse transpose, for normals.
    normal: [[f32; 4]; 3],
    id: u32,
    flags: u32,
    pad: [u32; 2],
    /// The origin as rendered last frame (`origin` without instance history).
    prev_origin: GpuPos,
    /// Alignment padding for the vec4 rows after the 24-byte `GpuPos`.
    prev_pad: [u32; 2],
    /// Rows of last frame's rotation · scale, in the space's axes (w unused).
    prev_linear: [[f32; 4]; 3],
}

const _: () = assert!(std::mem::size_of::<InstanceGpu>() == 224);

/// `InstanceGpu::flags`: the previous transform is bit-identical to the current one. Mirrored in
/// `mesh.wesl`; bit 0 is the instance's shadow-casting flag.
const INSTANCE_PREVIOUS_EQUALS_CURRENT: u32 = 2;

/// The part of an instance's placement and scale that positions vertices, exactly as uploaded
/// in [`InstanceGpu`]. Kept per instance for the next frame's motion vectors.
#[derive(Clone, Copy, Debug, PartialEq)]
struct InstanceTransform {
    origin: GpuPos,
    linear: [[f32; 4]; 3],
}

/// Strict bitwise transform equality. The exact-zero motion path must not treat `-0.0` and
/// `+0.0` as interchangeable inputs even though they compare equal as floats.
fn transform_bits_eq(a: &InstanceTransform, b: &InstanceTransform) -> bool {
    a.origin == b.origin
        && a.linear.iter().zip(&b.linear).all(|(ar, br)| ar.iter().zip(br).all(|(x, y)| x.to_bits() == y.to_bits()))
}

#[derive(Clone, Copy, Debug)]
struct MeshRange {
    first_vertex: u32,
    vertices: u32,
    first_index: u32,
    indices: u32,
    /// Object-space bounding sphere.
    centre: Vec3,
    radius: f32,
}

/// One live instance. Its GPU slot, batch slot and frame-table column stay put across frames so a
/// camera move or an edit to some other instance does not rewrite this record.
#[derive(Debug)]
struct Live {
    desc: MeshInstance,
    /// Index in `order` and in the instance and cull-item tables.
    index: u32,
    batch: u32,
    slot: u32,
    column: u32,
    placed: bool,
    /// `desc.cast_shadows` as of the last time this instance was seated in a batch.
    casts: bool,
    /// `Meshes::touch_epoch` of the prepare that last rewrote this record.
    touch: u32,
}

/// One mesh's draw. Members are dense: slot `i` is `members[i]`, and removals swap with the last
/// so a batch's items occupy slots `0..capacity` exactly once (deterministic compact).
#[derive(Debug)]
struct BatchGroup {
    mesh: MeshId,
    index_count: u32,
    first_index: u32,
    members: Vec<InstanceId>,
}

/// Ranges of a growable arena, first fit with a free list.
#[derive(Debug, Default)]
struct Arena {
    end: u32,
    free: Vec<(u32, u32)>,
}

impl Arena {
    fn alloc(&mut self, len: u32) -> u32 {
        if let Some(i) = self.free.iter().position(|&(_, l)| l >= len) {
            let (start, l) = self.free[i];
            if l == len {
                self.free.remove(i);
            } else {
                self.free[i] = (start + len, l - len);
            }
            return start;
        }
        let start = self.end;
        self.end += len;
        start
    }
    fn release(&mut self, start: u32, len: u32) {
        self.free.push((start, len));
    }
}

const PASS_UPLOAD: u32 = 0;
const PASS_CULL0: u32 = 1;
const PASS_SHADOWS: u32 = PASS_CULL0 + CULL_PASSES;
const PASS_STATISTICS: u32 = PASS_SHADOWS + 1;
const PASS_PAGES: u32 = PASS_STATISTICS + 1;
const PASS_BIN0: u32 = PASS_PAGES + 1;
const PASS_PREPASS0: u32 = PASS_BIN0 + BIN_PASSES;
/// Views a frame can have, at most, for pass numbering: forward passes follow the prepasses.
const MAX_PASS_VIEWS: u32 = 1 << 12;
const PASS_VIEW0: u32 = PASS_PREPASS0 + MAX_PASS_VIEWS;
/// (instance, page) pairs drawn into virtual shadow pages per frame, at most.
const PAGE_INSTANCES: u32 = 1 << 18;

/// Instances drawn per view in one frame, from [`Meshes::read_statistics`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DrawStatistics {
    /// Instances placed this frame (each may be drawn in several views).
    pub instances: u32,
    /// Instances drawn into each camera view, in the frame's view order.
    pub views: Vec<u32>,
    /// Instances drawn into each shadow view, in `lighting::ShadowViews` order.
    pub shadow_views: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
struct StatisticsLayout {
    instances: u32,
    views: u32,
    cull_views: u32,
    batches: u32,
}

/// Static meshes and their instances. Needs the `Materials` and `Lighting` features (it reads
/// their blackboard values). Add it to the renderer and keep its [`MeshQueue`].
#[derive(Debug)]
pub struct Meshes {
    queue: MeshQueue,
    meshes: Slots<Mesh, MeshRange>,
    instances: Slots<Instance, Live>,
    /// Each placed instance's transform as last rendered, keyed with generations like `instances`.
    previous_transforms: Slots<Instance, InstanceTransform>,
    /// Transforms rewritten this prepare, committed to `previous_transforms` at the end so a
    /// second pass over the same instance still sees last frame's pose.
    rendered: Vec<(InstanceId, InstanceTransform)>,
    /// Dense GPU order. `order[i]` is the instance whose record lives at index `i`.
    order: Vec<InstanceId>,
    groups: Vec<BatchGroup>,
    /// Created but not yet seated, or seated instances whose mesh disappeared. Retried next frame.
    pending: Vec<InstanceId>,
    /// Seated instances whose description changed, plus instances displaced by a swap-remove.
    dirty: Vec<InstanceId>,
    /// Seated instances whose previous pose still differs from the current one. The next prepare
    /// rewrites the record so a stopped instance becomes bit-identical to itself, then drops off.
    settling: Vec<InstanceId>,
    /// Bumped at the start of each prepare. A record rewritten this prepare is not rewritten again
    /// by the settling pass.
    touch_epoch: u32,
    /// Placed instances with `cast_shadows`.
    casters: u32,
    vertex_arena: Arena,
    index_arena: Arena,
    gpu: Option<Gpu>,
    applying: Vec<Update>,
    removed_meshes: Vec<MeshId>,
    removed_instances: Vec<InstanceId>,
    errors: Vec<String>,
    frustum_culling: bool,
    first_instance: Option<bool>,
    statistics: bool,
    statistics_buffer: Option<render_core::gpu::Buffer>,
    statistics_need: u64,
    statistics_layout: Option<StatisticsLayout>,
    statistics_res: Option<BufferRes>,
    /// Instance records plus cull items uploaded by the latest execute. Zero when nothing moved.
    last_instance_upload_bytes: AtomicU64,
    // This frame's cull inputs. Batches are rebuilt from `groups`; frames from the stable columns.
    batches: Vec<Batch>,
    batch_of_mesh: HashMap<MeshId, u32>,
    columns: HashMap<SpaceId, u32>,
    column_spaces: Vec<SpaceId>,
    column_counts: Vec<u32>,
    frames: Vec<FrameEntry>,
    cull_views: Vec<CullView>,
    view_count: u32,
    cull: Option<CullOutput>,
    res: Option<FrameRes>,
    shadow_views: ShadowViews,
    lighting: Option<LightingFrame>,
    materials: Option<MaterialFrame>,
    view_set: Option<BindingSet>,
    viewports: Vec<render_core::Viewport>,
    /// Casting instances as of this frame and the last (sorted by instance), to tell virtual
    /// shadow pages which places changed.
    casters_now: Vec<CasterBound>,
    casters_prev: Vec<CasterBound>,
    /// This frame's changed bounds in each view's render space: view, centre, radius.
    caster_changes: Vec<(u32, [f32; 3], f32)>,
    /// This frame's virtual shadow pages and the instances binned into them.
    pages: Option<(VsmFrame, BinOutput)>,
}

/// A casting instance as virtual shadow pages saw it: what it draws and where.
#[derive(Clone, Copy, Debug, PartialEq)]
struct CasterBound {
    id: u64,
    mesh: MeshId,
    transform: InstanceTransform,
    space: SpaceId,
    centre: DVec3,
    radius: f64,
}

/// Drawing casters into virtual shadow pages, where the device can (clip distances and
/// first-instance indirect draws).
#[derive(Debug)]
struct PagePipelines {
    pipeline: RenderPipeline,
    vsm: BindingLayout,
    /// The mesh bindings plus the binned (instance, page) pairs.
    geometry: BindingLayout,
    binner: Binner,
}

#[derive(Debug)]
struct Gpu {
    vertices: GpuTable<VertexGpu>,
    indices: GpuTable<u32>,
    instances: GpuTable<InstanceGpu>,
    items: GpuTable<CullItem>,
    culler: Culler,
    mesh_layout: BindingLayout,
    lighting_layout: BindingLayout,
    empty_set: BindingSet,
    forward: RenderPipeline,
    prepass: RenderPipeline,
    shadow: RenderPipeline,
    page: Option<PagePipelines>,
}

#[derive(Clone, Copy, Debug)]
struct FrameRes {
    vertices: BufferRes,
    indices: BufferRes,
    instances: BufferRes,
    items: BufferRes,
}

impl Default for Meshes {
    fn default() -> Self {
        Meshes::new()
    }
}

impl Meshes {
    /// No meshes.
    pub fn new() -> Self {
        Meshes {
            queue: MeshQueue { meshes: Arc::new(Allocator::new()), instances: Arc::new(Allocator::new()), updates: Updates::default() },
            meshes: Slots::default(),
            instances: Slots::default(),
            previous_transforms: Slots::default(),
            rendered: Vec::new(),
            order: Vec::new(),
            groups: Vec::new(),
            pending: Vec::new(),
            dirty: Vec::new(),
            settling: Vec::new(),
            touch_epoch: 0,
            casters: 0,
            vertex_arena: Arena::default(),
            index_arena: Arena::default(),
            gpu: None,
            applying: Vec::new(),
            removed_meshes: Vec::new(),
            removed_instances: Vec::new(),
            errors: Vec::new(),
            frustum_culling: true,
            first_instance: None,
            statistics: false,
            statistics_buffer: None,
            statistics_need: 0,
            statistics_layout: None,
            statistics_res: None,
            last_instance_upload_bytes: AtomicU64::new(0),
            batches: Vec::new(),
            batch_of_mesh: HashMap::new(),
            columns: HashMap::new(),
            column_spaces: Vec::new(),
            column_counts: Vec::new(),
            frames: Vec::new(),
            cull_views: Vec::new(),
            view_count: 0,
            cull: None,
            res: None,
            shadow_views: ShadowViews::default(),
            lighting: None,
            materials: None,
            view_set: None,
            viewports: Vec::new(),
            casters_now: Vec::new(),
            casters_prev: Vec::new(),
            caster_changes: Vec::new(),
            pages: None,
        }
    }

    /// The queue for changes.
    pub fn queue(&self) -> MeshQueue {
        self.queue.clone()
    }

    /// Turns frustum culling off (every instance is drawn into every view and every shadow
    /// view) or on (the default). For debugging and for proving culling changes no pixels.
    pub fn set_frustum_culling(&mut self, on: bool) {
        self.frustum_culling = on;
    }

    /// Forces the draw path: `Some(true)` draws each view with one multi-draw whose draws carry
    /// `first_instance` (needs `INDIRECT_FIRST_INSTANCE`), `Some(false)` with one indirect
    /// draw per mesh and the list start as an immediate (every device), `None` (the default)
    /// picks the first where the device has it. Applies from the next frame.
    pub fn set_first_instance(&mut self, on: Option<bool>) {
        self.first_instance = on;
    }

    /// Copies each frame's drawn-instance counts where [`Meshes::read_statistics`] can read
    /// them (a small copy per frame while on).
    pub fn set_statistics(&mut self, on: bool) {
        self.statistics = on;
        if !on {
            self.statistics_buffer = None;
            self.statistics_layout = None;
        }
    }

    /// The counts of the latest frame that recorded them: `None` when statistics are off or the
    /// frame's counts didn't fit the buffer sized from the frame before (the first frame, or
    /// after the number of views or meshes grew). Waits for the GPU; for tools and tests.
    pub fn read_statistics(&self, device: &render_core::gpu::Device) -> Result<Option<DrawStatistics>, FeatureError> {
        let (Some(layout), Some(buffer)) = (self.statistics_layout, &self.statistics_buffer) else { return Ok(None) };
        let draws = layout.cull_views as u64 * layout.batches as u64;
        let bytes = device.read_buffer(buffer, 0, (draws * cull::DRAW_ARGS_SIZE).max(4))?;
        let args: &[[u32; 5]] = bytemuck::cast_slice(&bytes[..(draws * cull::DRAW_ARGS_SIZE) as usize]);
        let count = |v: u32| (0..layout.batches).map(|b| args[(v * layout.batches + b) as usize][1]).sum::<u32>();
        Ok(Some(DrawStatistics {
            instances: layout.instances,
            views: (0..layout.views).map(count).collect(),
            shadow_views: (layout.views..layout.cull_views).map(count).collect(),
        }))
    }

    /// Rejected updates and skipped instances since the last call (capped).
    pub fn take_errors(&mut self) -> Vec<String> {
        std::mem::take(&mut self.errors)
    }

    /// Bytes of instance and cull-item records the latest executed upload wrote. A steady frame,
    /// and a frame where only the camera or a space moved, is zero: those motions live in the
    /// frame table, which the culler uploads, not in the instance records.
    pub fn last_instance_upload_bytes(&self) -> u64 {
        self.last_instance_upload_bytes.load(Ordering::Relaxed)
    }

    fn report(&mut self, m: String) {
        log::warn!("meshes: {m}");
        if self.errors.len() < 1024 {
            self.errors.push(m);
        }
    }

    fn apply(&mut self) -> Result<(), FeatureError> {
        let mut applying = std::mem::take(&mut self.applying);
        self.queue.updates.take(&mut applying);
        self.queue.meshes.flush_and_release::<Mesh>(&[]);
        self.queue.instances.flush_and_release::<Instance>(&[]);
        self.removed_meshes.clear();
        self.removed_instances.clear();
        for u in applying.drain(..) {
            match u {
                Update::CreateMesh(id, data) => {
                    if let Err(e) = data.validate() {
                        self.report(format!("mesh {id:?} rejected: {e}"));
                        continue;
                    }
                    let gpu = self.gpu.as_mut().ok_or("meshes: not registered")?;
                    let first_vertex = self.vertex_arena.alloc(data.vertices.len() as u32);
                    let first_index = self.index_arena.alloc(data.indices.len() as u32);
                    for (i, v) in data.vertices.iter().enumerate() {
                        gpu.vertices.set(first_vertex + i as u32, *v);
                    }
                    for (i, &x) in data.indices.iter().enumerate() {
                        gpu.indices.set(first_index + i as u32, first_vertex + x);
                    }
                    let (centre, radius) = data.bounding_sphere();
                    self.meshes.insert(id, MeshRange { first_vertex, vertices: data.vertices.len() as u32, first_index, indices: data.indices.len() as u32, centre, radius });
                }
                Update::RemoveMesh(id) => match self.meshes.remove(id) {
                    Some(r) => {
                        self.vertex_arena.release(r.first_vertex, r.vertices);
                        self.index_arena.release(r.first_index, r.indices);
                        self.removed_meshes.push(id);
                        let mut i = 0;
                        while i < self.order.len() {
                            let inst = self.order[i];
                            if self.instances.get(inst).is_some_and(|live| live.desc.mesh == id) {
                                self.report(format!("instance {inst:?}: mesh {id:?} does not exist"));
                                self.unplace(inst);
                            } else {
                                i += 1;
                            }
                        }
                    }
                    None => self.report(format!("remove: {id:?} does not exist")),
                },
                Update::CreateInstance(id, inst) => {
                    self.instances.insert(id, Live { desc: inst, index: 0, batch: 0, slot: 0, column: 0, placed: false, casts: false, touch: 0 });
                    self.pending.push(id);
                }
                Update::SetInstance(id, inst) => match self.instances.get_mut(id) {
                    Some(live) => {
                        let placed = live.placed;
                        live.desc = inst;
                        if placed {
                            self.dirty.push(id);
                        } else {
                            self.pending.push(id);
                        }
                    }
                    None => self.report(format!("set: {id:?} does not exist")),
                },
                Update::RemoveInstance(id) => {
                    if self.instances.get(id).is_some() {
                        self.unplace(id);
                        self.instances.remove(id);
                        self.previous_transforms.remove(id);
                        self.removed_instances.push(id);
                    } else {
                        self.report(format!("remove: {id:?} does not exist"));
                    }
                },
            }
        }
        self.applying = applying;
        self.queue.meshes.flush_and_release(&self.removed_meshes);
        self.queue.instances.flush_and_release(&self.removed_instances);
        Ok(())
    }

    fn column_for(&mut self, space: SpaceId) -> u32 {
        if let Some(&column) = self.columns.get(&space) {
            return column;
        }
        let column = self.column_spaces.len() as u32;
        self.columns.insert(space, column);
        self.column_spaces.push(space);
        self.column_counts.push(0);
        column
    }

    fn batch_for(&mut self, mesh: MeshId, range: &MeshRange) -> u32 {
        if let Some(&batch) = self.batch_of_mesh.get(&mesh) {
            return batch;
        }
        let batch = self.groups.len() as u32;
        self.groups.push(BatchGroup { mesh, index_count: range.indices, first_index: range.first_index, members: Vec::new() });
        self.batch_of_mesh.insert(mesh, batch);
        batch
    }

    /// Drops `id` from its batch slot and its dense GPU index. The instance that slides into
    /// either hole is queued dirty so its record is rewritten at the new index before the cull.
    fn unplace(&mut self, id: InstanceId) {
        let Some(live) = self.instances.get(id) else { return };
        if !live.placed {
            return;
        }
        let index = live.index;
        let batch = live.batch;
        let slot = live.slot;
        let column = live.column;
        let casts = live.casts;
        self.detach_slot(batch, slot);
        self.order.swap_remove(index as usize);
        if (index as usize) < self.order.len() {
            let moved = self.order[index as usize];
            if let Some(m) = self.instances.get_mut(moved) {
                m.index = index;
                m.touch = 0;
            }
            self.dirty.push(moved);
        }
        self.column_counts[column as usize] = self.column_counts[column as usize].saturating_sub(1);
        if casts {
            self.casters = self.casters.saturating_sub(1);
        }
        if let Some(live) = self.instances.get_mut(id) {
            live.placed = false;
            live.casts = false;
        }
        self.previous_transforms.remove(id);
    }

    fn detach_slot(&mut self, batch: u32, slot: u32) {
        let members = &mut self.groups[batch as usize].members;
        members.swap_remove(slot as usize);
        if (slot as usize) < members.len() {
            let moved = members[slot as usize];
            if let Some(m) = self.instances.get_mut(moved) {
                m.slot = slot;
                m.touch = 0;
            }
            self.dirty.push(moved);
        }
    }

    /// Seats new instances and rewrites the ones that changed. A frame with both lists empty
    /// uploads no instance or cull-item bytes.
    fn sync_instances(&mut self, ctx: &PrepareContext) -> Result<(), FeatureError> {
        self.touch_epoch = self.touch_epoch.wrapping_add(1);
        let epoch = self.touch_epoch;
        let mut pending = std::mem::take(&mut self.pending);
        dedup_ids(&mut pending);
        for id in pending {
            if self.instances.get(id).is_none_or(|live| live.placed) {
                continue;
            }
            if let Err(e) = self.place(id, ctx) {
                self.report(e);
                self.unplace(id);
                self.pending.push(id);
            }
        }
        // Reseating and swap-remove push more ids onto `dirty` while this runs.
        loop {
            let mut dirty = std::mem::take(&mut self.dirty);
            if dirty.is_empty() {
                break;
            }
            dedup_ids(&mut dirty);
            for id in dirty {
                let Some(live) = self.instances.get(id) else { continue };
                if !live.placed || live.touch == epoch {
                    continue;
                }
                if let Err(e) = self.refresh(id, ctx, epoch) {
                    self.report(e);
                    self.unplace(id);
                    self.pending.push(id);
                }
            }
        }
        let mut settling = std::mem::take(&mut self.settling);
        dedup_ids(&mut settling);
        for id in settling {
            let Some(live) = self.instances.get(id) else { continue };
            if !live.placed {
                continue;
            }
            // Rewritten earlier this prepare (it also moved). That rewrite already re-queued it
            // when the pose is still changing; keep the queue entry when this list was the one
            // just filled, so the stopped frame can publish previous = current.
            if live.touch == epoch {
                self.settling.push(id);
                continue;
            }
            if let Err(e) = self.refresh(id, ctx, epoch) {
                self.report(e);
                self.unplace(id);
                self.pending.push(id);
            }
        }
        for (id, transform) in self.rendered.drain(..) {
            self.previous_transforms.insert(id, transform);
        }
        Ok(())
    }

    /// Compares the casting instances with last frame's and records, in every view's render
    /// space, the bounds of those that appeared, vanished, moved or changed shape: the places
    /// whose cached virtual shadow pages must be drawn again.
    fn diff_casters(&mut self, ctx: &PrepareContext) {
        self.caster_changes.clear();
        self.casters_now.clear();
        for &id in &self.order {
            let Some(live) = self.instances.get(id) else { continue };
            if !live.placed || !live.desc.cast_shadows {
                continue;
            }
            let Some(range) = self.meshes.get(live.desc.mesh) else { continue };
            let Ok((_, transform, _, radius)) = instance_record(&live.desc, range) else { continue };
            let linear = DMat3::from_quat(live.desc.placement.rotation) * DMat3::from_diagonal(live.desc.scale.as_dvec3());
            self.casters_now.push(CasterBound {
                id: id.to_bits(),
                mesh: live.desc.mesh,
                transform,
                space: live.desc.placement.space,
                centre: live.desc.placement.position + linear * range.centre.as_dvec3(),
                radius: radius as f64,
            });
        }
        self.casters_now.sort_by_key(|c| c.id);
        // Each view's camera: its space, its place there, and that space's axes → render axes
        // (render space is the camera's place with the root's axes).
        let cameras: Vec<(u32, SpaceId, DVec3, DQuat)> = ctx.views.iter().enumerate().filter_map(|(v, view)| {
            let p = view.camera.placement;
            Some((v as u32, p.space, p.position, ctx.spaces.rotation_to_root(p.space)?))
        }).collect();
        let changes = &mut self.caster_changes;
        let mut changed = |c: &CasterBound| {
            for &(view, space, position, to_root) in &cameras {
                // A bound the views can't place drops every cached page (an infinite radius).
                let (centre, radius) = match ctx.spaces.transform_point(c.space, c.centre, space) {
                    Ok(p) => (to_root * (p - position), c.radius),
                    Err(_) => (DVec3::ZERO, f64::INFINITY),
                };
                changes.push((view, centre.as_vec3().to_array(), radius as f32));
            }
        };
        let (now, prev) = (&self.casters_now, &self.casters_prev);
        let (mut a, mut b) = (0, 0);
        while a < now.len() || b < prev.len() {
            match (now.get(a), prev.get(b)) {
                (Some(x), Some(y)) if x.id == y.id => {
                    if x != y {
                        changed(x);
                        changed(y);
                    }
                    a += 1;
                    b += 1;
                }
                (Some(x), Some(y)) if x.id < y.id => {
                    changed(x);
                    a += 1;
                }
                (Some(x), None) => {
                    changed(x);
                    a += 1;
                }
                (_, Some(y)) => {
                    changed(y);
                    b += 1;
                }
                (None, None) => break,
            }
        }
        std::mem::swap(&mut self.casters_now, &mut self.casters_prev);
    }

    fn place(&mut self, id: InstanceId, ctx: &PrepareContext) -> Result<(), String> {
        let desc = self.instances.get(id).ok_or_else(|| format!("instance {id:?} missing"))?.desc;
        let range = *self.meshes.get(desc.mesh).ok_or_else(|| format!("instance {id:?}: mesh {:?} does not exist", desc.mesh))?;
        instance_record(&desc, &range).map_err(|e| format!("instance {id:?} skipped: {e}"))?;
        let index = self.order.len() as u32;
        self.order.push(id);
        let column = self.column_for(desc.placement.space);
        self.column_counts[column as usize] += 1;
        let batch = self.batch_for(desc.mesh, &range);
        let slot = self.groups[batch as usize].members.len() as u32;
        self.groups[batch as usize].members.push(id);
        if desc.cast_shadows {
            self.casters += 1;
        }
        if let Some(live) = self.instances.get_mut(id) {
            live.index = index;
            live.batch = batch;
            live.slot = slot;
            live.column = column;
            live.placed = true;
            live.casts = desc.cast_shadows;
        }
        self.refresh(id, ctx, self.touch_epoch)
    }

    fn refresh(&mut self, id: InstanceId, ctx: &PrepareContext, epoch: u32) -> Result<(), String> {
        let live = self.instances.get(id).ok_or_else(|| format!("instance {id:?} missing"))?;
        if !live.placed {
            return Ok(());
        }
        let desc = live.desc;
        let index = live.index;
        let mut batch = live.batch;
        let mut slot = live.slot;
        let mut column = live.column;
        let casts = live.casts;
        let range = *self.meshes.get(desc.mesh).ok_or_else(|| format!("instance {id:?}: mesh {:?} does not exist", desc.mesh))?;
        if self.groups.get(batch as usize).map(|g| g.mesh) != Some(desc.mesh) {
            self.detach_slot(batch, slot);
            batch = self.batch_for(desc.mesh, &range);
            slot = self.groups[batch as usize].members.len() as u32;
            self.groups[batch as usize].members.push(id);
        }
        if self.column_spaces.get(column as usize).copied() != Some(desc.placement.space) {
            self.column_counts[column as usize] = self.column_counts[column as usize].saturating_sub(1);
            column = self.column_for(desc.placement.space);
            self.column_counts[column as usize] += 1;
        }
        if casts != desc.cast_shadows {
            if desc.cast_shadows {
                self.casters += 1;
            } else {
                self.casters = self.casters.saturating_sub(1);
            }
        }
        if let Some(live) = self.instances.get_mut(id) {
            live.batch = batch;
            live.slot = slot;
            live.column = column;
            live.casts = desc.cast_shadows;
            live.touch = epoch;
        }
        let (mut record, transform, centre, radius) = instance_record(&desc, &range).map_err(|e| format!("instance {id:?} skipped: {e}"))?;
        let previous = if ctx.frame.mode == Mode::Deterministic { transform } else { self.previous_transforms.get(id).copied().unwrap_or(transform) };
        record.prev_origin = previous.origin;
        record.prev_linear = previous.linear;
        record.frame = column;
        record.id = id.index();
        if transform_bits_eq(&previous, &transform) {
            record.flags |= INSTANCE_PREVIOUS_EQUALS_CURRENT;
        }
        let item = CullItem {
            center: centre,
            radius,
            frame: column,
            batch,
            payload: index,
            flags: if desc.cast_shadows { ITEM_CASTS_SHADOWS } else { 0 },
            slot,
        };
        let gpu = self.gpu.as_mut().ok_or("meshes: not registered")?;
        if !same_record(&gpu.instances, index, &record) {
            gpu.instances.set(index, record);
        }
        if !same_record(&gpu.items, index, &item) {
            gpu.items.set(index, item);
        }
        self.rendered.push((id, transform));
        if !transform_bits_eq(&previous, &transform) {
            self.settling.push(id);
        }
        Ok(())
    }
}

fn dedup_ids(ids: &mut Vec<InstanceId>) {
    ids.sort_by_key(|id| id.to_bits());
    ids.dedup();
}

fn same_record<T: Pod>(table: &GpuTable<T>, index: u32, value: &T) -> bool {
    table.get(index).is_some_and(|old| bytemuck::bytes_of(old) == bytemuck::bytes_of(value))
}

/// An instance in its space: its record, the transform to keep for next frame's motion, and its
/// cull sphere's centre and radius.
fn instance_record(inst: &MeshInstance, range: &MeshRange) -> Result<(InstanceGpu, InstanceTransform, GpuPos, f32), String> {
    let linear = DMat3::from_quat(inst.placement.rotation) * DMat3::from_diagonal(inst.scale.as_dvec3());
    let normal = linear.inverse().transpose();
    if !normal.is_finite() {
        return Err("its scale has a zero axis".into());
    }
    let rows = |m: DMat3| -> [[f32; 4]; 3] {
        let r = m.transpose();
        [r.x_axis, r.y_axis, r.z_axis].map(|row| row.extend(0.0).as_vec4().to_array())
    };
    let origin = GpuPos::from_f64(inst.placement.position).map_err(|e| e.to_string())?;
    let centre = GpuPos::from_f64(inst.placement.position + linear * range.centre.as_dvec3()).map_err(|e| e.to_string())?;
    // A sphere of radius r under a linear map fits in one of r · (largest singular value); the
    // largest |scale| is that for rotation · scale. Rounded outward.
    let s = inst.scale.abs().max_element() as f64;
    let radius = (range.radius as f64 * s * (1.0 + 1e-6)) as f32;
    let (linear, normal) = (rows(linear), rows(normal));
    let transform = InstanceTransform { origin, linear };
    let record = InstanceGpu {
        origin,
        frame: 0,
        material: inst.material.index(),
        linear,
        normal,
        id: 0,
        flags: inst.cast_shadows as u32,
        pad: [0; 2],
        prev_origin: origin,
        prev_pad: [0; 2],
        prev_linear: linear,
    };
    Ok((record, transform, centre, radius))
}

impl RenderFeature for Meshes {
    fn name(&self) -> &'static str {
        "meshes"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        material::add_modules(ctx.shaders);
        lighting::gpu::add_modules(ctx.shaders);
        ctx.shaders.add("mesh::mesh", include_str!("mesh.wesl"));
        let device = ctx.device;
        let culler = Culler::new(device, ctx.shaders, ctx.mode)?;
        let storage = BindingKind::Storage { read_only: true };
        // Vertices, instances, materials, the visible lists, the frame table.
        let mesh_layout = device.create_binding_layout(&BindingLayoutDesc { label: "meshes", entries: &[storage; 5] })?;
        let lighting_layout = device.create_binding_layout(&BindingLayoutDesc { label: "meshes: lighting", entries: &GROUP2_ENTRIES })?;
        let empty = device.create_binding_layout(&BindingLayoutDesc { label: "meshes: empty", entries: &[] })?;
        let empty_set = device.create_binding_set(&empty, &[])?;
        // Material code must not take derivatives itself (decision 0008 §3).
        let shader = ctx.shaders.shader_checked(device, "meshes", &Link::new("mesh::mesh"), &[OPENPBR_PURE])?;
        let depth = |write| Some(DepthState { format: ViewTargets::DEPTH, write, compare: Compare::Greater });
        // Depth first, so lighting can ask for the shadow pages these pixels read before
        // anything is lit; the forward pass then shades only the nearest surface.
        let prepass = device.create_render_pipeline(&RenderPipelineDesc {
            label: "meshes depth prepass",
            shader: &shader,
            vertex_entry: "vs_forward",
            fragment_entry: None,
            vertex_buffers: &[],
            targets: &[],
            depth: depth(true),
            primitive: Primitive::default(),
            sets: &[ctx.view_layout, &empty, &mesh_layout],
            immediate_size: 80,
        })?;
        let forward = device.create_render_pipeline(&RenderPipelineDesc {
            label: "meshes forward",
            shader: &shader,
            vertex_entry: "vs_forward",
            fragment_entry: Some("fs_forward"),
            vertex_buffers: &[],
            targets: &[ColorTarget { format: ViewTargets::COLOR, blend: Blend::Replace }, ColorTarget { format: ViewTargets::MOTION, blend: Blend::Replace }],
            // The prepass wrote this depth with the same `@invariant` position.
            depth: Some(DepthState { format: ViewTargets::DEPTH, write: false, compare: Compare::Equal }),
            primitive: Primitive::default(),
            sets: &[ctx.view_layout, &lighting_layout, &mesh_layout],
            immediate_size: 80,
        })?;
        let shadow = device.create_render_pipeline(&RenderPipelineDesc {
            label: "meshes shadow",
            shader: &shader,
            vertex_entry: "vs_shadow",
            fragment_entry: None,
            vertex_buffers: &[],
            targets: &[],
            depth: depth(true),
            primitive: Primitive { cull: Cull::Back, ..Primitive::default() },
            sets: &[ctx.view_layout, &empty, &mesh_layout],
            immediate_size: 80,
        })?;
        let caps = device.caps().features;
        let page = if caps.contains(render_core::gpu::Features::CLIP_DISTANCES) && caps.contains(render_core::gpu::Features::INDIRECT_FIRST_INSTANCE) {
            ctx.shaders.add("mesh::page", include_str!("page.wesl"));
            let page_shader = ctx.shaders.shader(device, "meshes shadow pages", &Link::new("mesh::page"))?;
            let vsm = device.create_binding_layout(&BindingLayoutDesc { label: "meshes shadow pages vsm", entries: &VSM_PAGE_ENTRIES })?;
            let geometry = device.create_binding_layout(&BindingLayoutDesc { label: "meshes shadow pages geometry", entries: &[storage; 6] })?;
            let pipeline = device.create_render_pipeline(&RenderPipelineDesc {
                label: "meshes shadow pages",
                shader: &page_shader,
                vertex_entry: "mesh_page_vs",
                fragment_entry: None,
                vertex_buffers: &[],
                targets: &[],
                // Reversed: the pool clears to 0 (nothing), nearer the light is larger. Both
                // faces, as terrain: a mesh seen edge-on by the light still casts.
                depth: Some(DepthState { format: render_core::gpu::Format::Depth32Float, write: true, compare: Compare::Greater }),
                primitive: Primitive { cull: Cull::None, ..Primitive::default() },
                sets: &[ctx.view_layout, &vsm, &geometry],
                immediate_size: 80,
            })?;
            Some(PagePipelines { pipeline, vsm, geometry, binner: Binner::new(device, ctx.shaders, PAGE_INSTANCES)? })
        } else {
            None
        };
        // On a new device (recovery), re-upload every mesh from the arenas' CPU copies.
        let (vertices, indices, instances, items) = match self.gpu.take() {
            Some(mut old) => {
                old.vertices.recreate(device)?;
                old.indices.recreate(device)?;
                old.instances.recreate(device)?;
                old.items.recreate(device)?;
                (old.vertices, old.indices, old.instances, old.items)
            }
            None => (
                GpuTable::new(device, "mesh vertices", 4096, BufferUsage::empty())?,
                GpuTable::new(device, "mesh indices", 4096, BufferUsage::INDEX)?,
                GpuTable::new(device, "mesh instances", 64, BufferUsage::empty())?,
                GpuTable::new(device, "mesh cull items", 64, BufferUsage::empty())?,
            ),
        };
        self.gpu = Some(Gpu { vertices, indices, instances, items, culler, mesh_layout, lighting_layout, empty_set, forward, prepass, shadow, page });
        ctx.build_in(&[Phase::Upload, Phase::Shadows, Phase::Prepass, Phase::ShadowPages, Phase::Opaque]);
        Ok(())
    }

    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), FeatureError> {
        {
            let gpu = self.gpu.as_mut().ok_or("meshes: not registered")?;
            gpu.vertices.begin_frame();
            gpu.indices.begin_frame();
            gpu.instances.begin_frame();
            gpu.items.begin_frame();
        }
        self.apply()?;
        // Instance records and cull items stay resident. This rewrites only new, changed, or
        // just-stopped instances; columns and batch slots are stable across frames.
        self.sync_instances(ctx)?;
        self.diff_casters(ctx);
        self.frames.clear();
        self.view_count = ctx.views.len() as u32;
        let mut skipped = Vec::new();
        for view in 0..ctx.views.len() {
            for (c, &space) in self.column_spaces.iter().enumerate() {
                let current = ctx.frame_view(view, space);
                if current.is_none() && self.column_counts[c] > 0 {
                    skipped.push(format!(
                        "view {view}: {} instances in space {space:?} not drawn: the space is not in the view's world, or the camera is out of fixed-point range there",
                        self.column_counts[c]
                    ));
                }
                self.frames.push(FrameEntry::new(current, ctx.previous_frame_view(view, space)));
            }
        }
        for message in skipped {
            self.report(message);
        }
        self.batches.clear();
        for group in &self.groups {
            self.batches.push(Batch { index_count: group.index_count, first_index: group.first_index, base_vertex: 0, capacity: group.members.len() as u32, ..Default::default() });
        }
        let gpu = self.gpu.as_mut().ok_or("meshes: not registered")?;
        if gpu.vertices.is_empty() {
            gpu.vertices.set(0, VertexGpu::default());
        }
        if gpu.indices.is_empty() {
            gpu.indices.set(0, 0);
        }
        gpu.vertices.reserve(ctx.device)?;
        gpu.indices.reserve(ctx.device)?;
        gpu.instances.reserve(ctx.device)?;
        gpu.items.reserve(ctx.device)?;
        if self.statistics && self.statistics_buffer.as_ref().is_none_or(|b| b.size() < self.statistics_need) {
            self.statistics_buffer = Some(ctx.device.create_buffer(&BufferDesc {
                label: "mesh statistics",
                size: self.statistics_need.max(256).next_power_of_two(),
                usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
                pool: MemoryPool::BUFFERS,
            })?);
        }
        gpu.culler.set_frustum_culling(self.frustum_culling);
        if let Some(on) = self.first_instance {
            gpu.culler.set_first_instance(on)?;
        }
        Ok(())
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        match ctx.phase {
            Phase::Upload => {
                let gpu = self.gpu.as_ref().ok_or("meshes: not registered")?;
                let res = FrameRes {
                    vertices: graph.import_buffer(gpu.vertices.buffer(), Import::READ_WRITE),
                    indices: graph.import_buffer(gpu.indices.buffer(), Import::READ_WRITE),
                    instances: graph.import_buffer(gpu.instances.buffer(), Import::READ_WRITE),
                    items: graph.import_buffer(gpu.items.buffer(), Import::READ_WRITE),
                };
                graph
                    .transfer_pass("meshes upload", ctx.owner(PASS_UPLOAD))
                    .buffer(res.vertices, BufferAccess::CopyDst)
                    .buffer(res.indices, BufferAccess::CopyDst)
                    .buffer(res.instances, BufferAccess::CopyDst)
                    .buffer(res.items, BufferAccess::CopyDst)
                    .finish()?;
                self.res = Some(res);
            }
            Phase::Shadows => {
                if !self.caster_changes.is_empty() {
                    let mut changes = graph.blackboard().get::<ShadowCasterChanges>().unwrap_or_default();
                    for &(view, centre, radius) in &self.caster_changes {
                        changes.push(view, centre, radius);
                    }
                    graph.blackboard().insert(changes);
                }
                let res = self.res.ok_or("meshes: no upload this frame")?;
                let lighting = graph.blackboard().get::<LightingFrame>().ok_or("meshes need the Lighting feature")?;
                let materials = graph.blackboard().get::<MaterialFrame>().ok_or("meshes need the Materials feature")?;
                self.shadow_views = graph.blackboard().get::<ShadowViews>().unwrap_or_default();
                self.lighting = Some(lighting);
                self.materials = Some(materials);
                self.view_set = Some(ctx.view_set.clone());
                self.viewports.clear();
                self.viewports.extend(ctx.views.iter().map(|v| v.viewport));
                // Cull views: the cameras first (index = view), then every shadow view.
                self.cull_views.clear();
                self.cull_views.extend(ctx.views.iter().enumerate().map(|(v, info)| CullView::camera(v as u32, info.view_projection)));
                self.cull_views.extend(self.shadow_views.as_slice().iter().map(|sv| CullView::shadow(sv.view, sv.clip_from_render)));
                let gpu = self.gpu.as_mut().ok_or("meshes: not registered")?;
                let frame = CullFrame {
                    items: res.items,
                    item_count: self.order.len() as u32,
                    views: &self.cull_views,
                    frames: &self.frames,
                    frame_count: self.column_spaces.len() as u32,
                    batches: &self.batches,
                };
                let out = gpu.culler.build(graph, |p| ctx.owner(PASS_CULL0 + p), &frame)?;
                self.cull = Some(out);
                // Statistics: copy the draw arguments if the buffer sized last frame holds them.
                let need = out.view_count as u64 * out.batch_count as u64 * cull::DRAW_ARGS_SIZE;
                self.statistics_need = need;
                self.statistics_res = None;
                if let Some(buffer) = self.statistics_buffer.as_ref().filter(|b| self.statistics && need > 0 && b.size() >= need) {
                    let stats = graph.import_buffer(buffer, Import::READ_WRITE);
                    graph
                        .transfer_pass("meshes statistics", ctx.owner(PASS_STATISTICS))
                        .buffer(out.args, BufferAccess::CopySrc)
                        .buffer(stats, BufferAccess::CopyDst)
                        .side_effects()
                        .finish()?;
                    self.statistics_res = Some(stats);
                    self.statistics_layout =
                        Some(StatisticsLayout { instances: self.order.len() as u32, views: self.view_count, cull_views: out.view_count, batches: out.batch_count });
                } else if self.statistics {
                    self.statistics_layout = None;
                }
                if !self.shadow_views.as_slice().is_empty() && !self.order.is_empty() && self.casters > 0 {
                    graph
                        .render_pass("meshes shadows", ctx.owner(PASS_SHADOWS))
                        .depth(lighting.atlas, Attach::Keep)
                        .buffer(res.vertices, BufferAccess::StorageRead)
                        .buffer(res.instances, BufferAccess::StorageRead)
                        .buffer(res.indices, BufferAccess::Index)
                        .buffer(materials.openpbr, BufferAccess::StorageRead)
                        .buffer(out.visible, BufferAccess::StorageRead)
                        .buffer(out.frames, BufferAccess::StorageRead)
                        .buffer(out.args, BufferAccess::Indirect)
                        .finish()?;
                }
            }
            Phase::Prepass => {
                let res = self.res.ok_or("meshes: no upload this frame")?;
                let materials = self.materials.ok_or("meshes need the Materials feature")?;
                let out = self.cull.ok_or("meshes: not culled this frame")?;
                if !self.order.is_empty() {
                    for (v, vt) in ctx.view_targets.iter().enumerate() {
                        graph
                            .render_pass("meshes depth prepass", ctx.owner(PASS_PREPASS0 + v as u32))
                            .depth(vt.depth, Attach::Keep)
                            .buffer(res.vertices, BufferAccess::StorageRead)
                            .buffer(res.instances, BufferAccess::StorageRead)
                            .buffer(res.indices, BufferAccess::Index)
                            .buffer(materials.openpbr, BufferAccess::StorageRead)
                            .buffer(out.visible, BufferAccess::StorageRead)
                            .buffer(out.frames, BufferAccess::StorageRead)
                            .buffer(out.args, BufferAccess::Indirect)
                            .finish()?;
                    }
                }
            }
            Phase::ShadowPages => {
                self.pages = None;
                let Some(vsm) = graph.blackboard().get::<VsmFrame>() else { return Ok(()) };
                if self.order.is_empty() || self.casters == 0 {
                    return Ok(());
                }
                let res = self.res.ok_or("meshes: no upload this frame")?;
                let materials = self.materials.ok_or("meshes need the Materials feature")?;
                let out = self.cull.ok_or("meshes: not culled this frame")?;
                let gpu = self.gpu.as_mut().ok_or("meshes: not registered")?;
                let Some(page) = gpu.page.as_mut() else {
                    return Err("virtual shadows need clip distances and first-instance indirect draws, which this device lacks".into());
                };
                let bin = page.binner.build(
                    graph,
                    |p| ctx.owner(PASS_BIN0 + p),
                    &BinFrame {
                        items: res.items,
                        item_count: self.order.len() as u32,
                        frames: out.frames,
                        frame_count: out.frame_count,
                        batches: out.batches,
                        batch_count: out.batch_count,
                        list: vsm.list,
                        list_capacity: vsm.list_capacity,
                    },
                )?;
                let pass = graph
                    .render_pass("meshes shadow pages", ctx.owner(PASS_PAGES))
                    .buffer(res.vertices, BufferAccess::StorageRead)
                    .buffer(res.instances, BufferAccess::StorageRead)
                    .buffer(res.indices, BufferAccess::Index)
                    .buffer(materials.openpbr, BufferAccess::StorageRead)
                    .buffer(out.visible, BufferAccess::StorageRead)
                    .buffer(out.frames, BufferAccess::StorageRead)
                    .buffer(bin.args, BufferAccess::Indirect)
                    .buffer(bin.instances, BufferAccess::StorageRead);
                vsm.declare(pass).finish()?;
                self.pages = Some((vsm, bin));
            }
            Phase::Opaque => {
                let res = self.res.ok_or("meshes: no upload this frame")?;
                let lighting = self.lighting.ok_or("meshes need the Lighting feature")?;
                let materials = self.materials.ok_or("meshes need the Materials feature")?;
                let out = self.cull.ok_or("meshes: not culled this frame")?;
                if !self.order.is_empty() {
                    for (v, vt) in ctx.view_targets.iter().enumerate() {
                        let pass = graph
                            .render_pass("meshes forward", ctx.owner(PASS_VIEW0 + v as u32))
                            .color(vt.color, Attach::Keep)
                            .color(vt.motion, Attach::Keep)
                            .depth(vt.depth, Attach::Keep)
                            .buffer(res.vertices, BufferAccess::StorageRead)
                            .buffer(res.instances, BufferAccess::StorageRead)
                            .buffer(res.indices, BufferAccess::Index)
                            .buffer(materials.openpbr, BufferAccess::StorageRead)
                            .buffer(out.visible, BufferAccess::StorageRead)
                            .buffer(out.frames, BufferAccess::StorageRead)
                            .buffer(out.args, BufferAccess::Indirect);
                        lighting.declare(pass).finish()?;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let gpu = self.gpu.as_ref().ok_or("meshes: not registered")?;
        let res = self.res.ok_or("meshes: no upload this frame")?;
        if pass == PASS_UPLOAD {
            let enc = ctx.encoder()?;
            gpu.vertices.upload(enc)?;
            gpu.indices.upload(enc)?;
            let bytes = |runs: &[std::ops::Range<usize>], size: usize| runs.iter().map(|r| r.len()).sum::<usize>() * size;
            self.last_instance_upload_bytes.store((bytes(&gpu.instances.dirty_runs(), std::mem::size_of::<InstanceGpu>()) + bytes(&gpu.items.dirty_runs(), std::mem::size_of::<CullItem>())) as u64, Ordering::Relaxed);
            gpu.instances.upload(enc)?;
            gpu.items.upload(enc)?;
            return Ok(());
        }
        if (PASS_CULL0..PASS_CULL0 + CULL_PASSES).contains(&pass) {
            return gpu.culler.execute(pass - PASS_CULL0, ctx);
        }
        if (PASS_BIN0..PASS_BIN0 + BIN_PASSES).contains(&pass) {
            let page = gpu.page.as_ref().ok_or("meshes: shadow pages missing")?;
            return page.binner.execute(pass - PASS_BIN0, ctx);
        }
        let out = self.cull.ok_or("meshes: not culled this frame")?;
        if pass == PASS_STATISTICS {
            let stats = self.statistics_res.ok_or("meshes: no statistics this frame")?;
            let (args, stats) = (ctx.buffer(out.args)?.clone(), ctx.buffer(stats)?.clone());
            let size = out.view_count as u64 * out.batch_count as u64 * cull::DRAW_ARGS_SIZE;
            ctx.encoder()?.copy_buffer(&args, 0, &stats, 0, size);
            return Ok(());
        }
        let materials = self.materials.ok_or("meshes need the Materials feature")?;
        let mesh_set = ctx.binding_set(
            &gpu.mesh_layout,
            [
                PassBinding::Buffer(res.vertices),
                PassBinding::Buffer(res.instances),
                PassBinding::Buffer(materials.openpbr),
                PassBinding::Buffer(out.visible),
                PassBinding::Buffer(out.frames),
            ],
        )?;
        let view_set = self.view_set.as_ref().ok_or("meshes: not built")?;
        if pass == PASS_PAGES {
            let page = gpu.page.as_ref().ok_or("meshes: shadow pages missing")?;
            let (vsm, bin) = self.pages.ok_or("meshes: no shadow pages this frame")?;
            let vsm_set = ctx.binding_set(&page.vsm, vsm.page_bindings())?;
            let geometry = ctx.binding_set(
                &page.geometry,
                [
                    PassBinding::Buffer(res.vertices),
                    PassBinding::Buffer(res.instances),
                    PassBinding::Buffer(materials.openpbr),
                    PassBinding::Buffer(out.visible),
                    PassBinding::Buffer(out.frames),
                    PassBinding::Buffer(bin.instances),
                ],
            )?;
            let bin_args = ctx.buffer(bin.args)?.clone();
            let rp = ctx.render()?;
            rp.set_pipeline(&page.pipeline);
            rp.set_binding_set(1, view_set);
            rp.set_binding_set(2, &vsm_set);
            rp.set_binding_set(3, &geometry);
            rp.set_index_buffer(gpu.indices.buffer(), 0, IndexFormat::U32);
            rp.set_immediates(0, &immediates(Mat4::IDENTITY, 0, 0, out.frame_count));
            if bin.batch_count > 0 {
                rp.multi_draw_indexed_indirect(&bin_args, 0, bin.batch_count);
            }
            return Ok(());
        }
        let args = ctx.buffer(out.args)?.clone();
        let draw = Draws { culler: &gpu.culler, out, args: &args };
        if (PASS_PREPASS0..PASS_PREPASS0 + MAX_PASS_VIEWS).contains(&pass) {
            let v = (pass - PASS_PREPASS0) as usize;
            let vp = self.viewports.get(v).copied().ok_or("meshes: prepass for an unknown view")?;
            let rp = ctx.render()?;
            rp.set_viewport(vp.x as f32, vp.y as f32, vp.width as f32, vp.height as f32);
            rp.set_scissor(vp.x, vp.y, vp.width, vp.height);
            rp.set_pipeline(&gpu.prepass);
            rp.set_binding_set(1, view_set);
            rp.set_binding_set(2, &gpu.empty_set);
            rp.set_binding_set(3, &mesh_set);
            rp.set_index_buffer(gpu.indices.buffer(), 0, IndexFormat::U32);
            draw.record(rp, v as u32, Mat4::IDENTITY, v as u32);
            return Ok(());
        }
        if pass == PASS_SHADOWS {
            let atlas = self.lighting.ok_or("meshes: no lighting")?.atlas_size;
            let rp = ctx.render()?;
            rp.set_pipeline(&gpu.shadow);
            rp.set_binding_set(1, view_set);
            rp.set_binding_set(2, &gpu.empty_set);
            rp.set_binding_set(3, &mesh_set);
            rp.set_index_buffer(gpu.indices.buffer(), 0, IndexFormat::U32);
            for (k, sv) in self.shadow_views.as_slice().iter().enumerate() {
                let [x, y, w, h] = sv.rect;
                if x + w > atlas || y + h > atlas {
                    continue;
                }
                rp.set_viewport(x as f32, y as f32, w as f32, h as f32);
                rp.set_scissor(x, y, w, h);
                draw.record(rp, self.view_count + k as u32, sv.clip_from_render, sv.view);
            }
            return Ok(());
        }
        let v = (pass - PASS_VIEW0) as usize;
        let lighting = self.lighting.ok_or("meshes: no lighting")?;
        let light_set = ctx.binding_set(&gpu.lighting_layout, lighting.bindings())?;
        let vp = self.viewports[v];
        let rp = ctx.render()?;
        rp.set_viewport(vp.x as f32, vp.y as f32, vp.width as f32, vp.height as f32);
        rp.set_scissor(vp.x, vp.y, vp.width, vp.height);
        rp.set_pipeline(&gpu.forward);
        rp.set_binding_set(1, view_set);
        rp.set_binding_set(2, &light_set);
        rp.set_binding_set(3, &mesh_set);
        rp.set_index_buffer(gpu.indices.buffer(), 0, IndexFormat::U32);
        draw.record(rp, v as u32, Mat4::IDENTITY, v as u32);
        Ok(())
    }

    fn submitted(&mut self, _: &render_core::FrameInfo) {
        if let Some(gpu) = &mut self.gpu {
            gpu.vertices.commit();
            gpu.indices.commit();
            gpu.instances.commit();
            gpu.items.commit();
        }
    }
}

/// Records one cull view's draws.
struct Draws<'a> {
    culler: &'a Culler,
    out: CullOutput,
    args: &'a render_core::gpu::Buffer,
}

impl Draws<'_> {
    /// Draws cull view `cull_view` with `clip` (shadow views; unused by forward passes),
    /// placing instances with camera view `view`'s frame-table row.
    fn record(&self, rp: &mut render_core::gpu::RenderPass, cull_view: u32, clip: Mat4, view: u32) {
        let o = &self.out;
        if o.batch_count == 0 {
            return;
        }
        if self.culler.uses_first_instance() {
            rp.set_immediates(0, &immediates(clip, view, 0, o.frame_count));
            rp.multi_draw_indexed_indirect(self.args, o.view_args(cull_view), o.batch_count);
        } else {
            for b in 0..o.batch_count {
                rp.set_immediates(0, &immediates(clip, view, self.culler.list_start(cull_view, b), o.frame_count));
                rp.draw_indexed_indirect(self.args, o.draw_args(cull_view, b));
            }
        }
    }
}

/// The `Draw` immediates (80 bytes): a matrix, the view (frame-table row), the list start
/// added to `instance_index`, and the frame table's row length.
fn immediates(m: Mat4, view: u32, base: u32, frame_count: u32) -> [u8; 80] {
    let mut out = [0u8; 80];
    out[..64].copy_from_slice(bytemuck::cast_slice(&m.to_cols_array()));
    out[64..68].copy_from_slice(&view.to_le_bytes());
    out[68..72].copy_from_slice(&base.to_le_bytes());
    out[72..76].copy_from_slice(&frame_count.to_le_bytes());
    out
}
