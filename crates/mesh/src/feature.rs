//! The meshes feature: static triangle meshes, instances placed in spaces, drawn forward-lit
//! into every view and into every shadow map.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{DMat3, DQuat, DVec3, Mat4, Vec3};
use lighting::{GROUP2_ENTRIES, LightingFrame, ShadowViews};
use material::{MaterialFrame, MaterialId, OPENPBR_PURE};
use render_core::gpu::{
    BindingKind, BindingLayout, BindingLayoutDesc, BindingSet, Blend, BufferDesc, BufferUsage, ColorTarget, Compare, Cull, DepthState, IndexFormat,
    MemoryPool, Primitive, RenderPipeline, RenderPipelineDesc,
};
use render_core::graph::{Attach, BufferAccess, BufferRes, FrameGraph, Import, PassBinding, PassContext};
use render_core::shaders::compose::Link;
use render_core::{
    Allocator, BuildContext, FeatureError, GpuTable, Id, Phase, Placement, PrepareContext, RegisterContext, RenderFeature, Slots, Updates, ViewTargets,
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

/// `Instance` in `mesh.wesl` (112 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct InstanceGpu {
    model: [[f32; 4]; 3],
    normal: [[f32; 4]; 3],
    ids: [u32; 4],
}

#[derive(Clone, Copy, Debug)]
struct MeshRange {
    first_vertex: u32,
    vertices: u32,
    first_index: u32,
    indices: u32,
}

#[derive(Clone, Copy, Debug)]
struct Draw {
    record: u32,
    first_index: u32,
    indices: u32,
    cast_shadows: bool,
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
const PASS_SHADOWS: u32 = 1;
const PASS_VIEW0: u32 = 2;

/// Static meshes and their instances. Needs the `Materials` and `Lighting` features (it reads
/// their blackboard values). Add it to the renderer and keep its [`MeshQueue`].
#[derive(Debug)]
pub struct Meshes {
    queue: MeshQueue,
    meshes: Slots<Mesh, MeshRange>,
    instances: Slots<Instance, MeshInstance>,
    vertex_arena: Arena,
    index_arena: Arena,
    gpu: Option<Gpu>,
    applying: Vec<Update>,
    removed_meshes: Vec<MeshId>,
    removed_instances: Vec<InstanceId>,
    errors: Vec<String>,
    // This frame.
    records: Vec<InstanceGpu>,
    draws: Vec<Draw>,
    view_draws: Vec<(u32, u32)>,
    res: Option<FrameRes>,
    shadow_views: ShadowViews,
    lighting: Option<LightingFrame>,
    materials: Option<MaterialFrame>,
    view_set: Option<BindingSet>,
    viewports: Vec<render_core::Viewport>,
}

#[derive(Debug)]
struct Gpu {
    vertices: GpuTable<VertexGpu>,
    indices: GpuTable<u32>,
    instances: render_core::gpu::Buffer,
    mesh_layout: BindingLayout,
    lighting_layout: BindingLayout,
    empty_set: BindingSet,
    forward: RenderPipeline,
    shadow: RenderPipeline,
}

#[derive(Clone, Copy, Debug)]
struct FrameRes {
    vertices: BufferRes,
    indices: BufferRes,
    instances: BufferRes,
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
            vertex_arena: Arena::default(),
            index_arena: Arena::default(),
            gpu: None,
            applying: Vec::new(),
            removed_meshes: Vec::new(),
            removed_instances: Vec::new(),
            errors: Vec::new(),
            records: Vec::new(),
            draws: Vec::new(),
            view_draws: Vec::new(),
            res: None,
            shadow_views: ShadowViews::default(),
            lighting: None,
            materials: None,
            view_set: None,
            viewports: Vec::new(),
        }
    }

    /// The queue for changes.
    pub fn queue(&self) -> MeshQueue {
        self.queue.clone()
    }

    /// Rejected updates and skipped instances since the last call (capped).
    pub fn take_errors(&mut self) -> Vec<String> {
        std::mem::take(&mut self.errors)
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
                    self.meshes.insert(id, MeshRange { first_vertex, vertices: data.vertices.len() as u32, first_index, indices: data.indices.len() as u32 });
                }
                Update::RemoveMesh(id) => match self.meshes.remove(id) {
                    Some(r) => {
                        self.vertex_arena.release(r.first_vertex, r.vertices);
                        self.index_arena.release(r.first_index, r.indices);
                        self.removed_meshes.push(id);
                    }
                    None => self.report(format!("remove: {id:?} does not exist")),
                },
                Update::CreateInstance(id, inst) => self.instances.insert(id, inst),
                Update::SetInstance(id, inst) => match self.instances.get_mut(id) {
                    Some(slot) => *slot = inst,
                    None => self.report(format!("set: {id:?} does not exist")),
                },
                Update::RemoveInstance(id) => match self.instances.remove(id) {
                    Some(_) => self.removed_instances.push(id),
                    None => self.report(format!("remove: {id:?} does not exist")),
                },
            }
        }
        self.applying = applying;
        self.queue.meshes.flush_and_release(&self.removed_meshes);
        self.queue.instances.flush_and_release(&self.removed_instances);
        Ok(())
    }
}

/// Object → render space (rows of an affine matrix) and its inverse transpose, for one view.
fn instance_record(inst: &MeshInstance, ctx: &PrepareContext, view: usize) -> Result<InstanceGpu, String> {
    let v = &ctx.views[view];
    let cam = v.camera.placement;
    let spaces = ctx.spaces;
    let local = spaces.transform_point(inst.placement.space, inst.placement.position, cam.space).map_err(|e| e.to_string())?;
    let to_render = spaces.rotation_to_root(cam.space).ok_or("the camera's space does not exist")?;
    let origin = to_render * (local - cam.position);
    let rotation: DQuat = spaces.rotation_to_root(inst.placement.space).ok_or("the instance's space does not exist")? * inst.placement.rotation;
    let linear = DMat3::from_quat(rotation) * DMat3::from_diagonal(inst.scale.as_dvec3());
    let normal = linear.inverse().transpose();
    if !normal.is_finite() {
        return Err("its scale has a zero axis".into());
    }
    let rows = |m: DMat3, t: DVec3| -> [[f32; 4]; 3] {
        let r = m.transpose();
        [r.x_axis.extend(t.x), r.y_axis.extend(t.y), r.z_axis.extend(t.z)].map(|row| row.as_vec4().to_array())
    };
    Ok(InstanceGpu { model: rows(linear, origin), normal: rows(normal, DVec3::ZERO), ids: [inst.material.index(), 0, inst.cast_shadows as u32, 0] })
}

impl RenderFeature for Meshes {
    fn name(&self) -> &'static str {
        "meshes"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        material::add_modules(ctx.shaders);
        ctx.shaders.add("lighting::lights", lighting::gpu::LIGHTS_WGSL);
        ctx.shaders.add("mesh::mesh", include_str!("mesh.wesl"));
        let device = ctx.device;
        let storage = BindingKind::Storage { read_only: true };
        let mesh_layout = device.create_binding_layout(&BindingLayoutDesc { label: "meshes", entries: &[storage, storage, storage] })?;
        let lighting_layout = device.create_binding_layout(&BindingLayoutDesc { label: "meshes: lighting", entries: &GROUP2_ENTRIES })?;
        let empty = device.create_binding_layout(&BindingLayoutDesc { label: "meshes: empty", entries: &[] })?;
        let empty_set = device.create_binding_set(&empty, &[])?;
        // Material code must not take derivatives itself (decision 0008 §3).
        let shader = ctx.shaders.shader_checked(device, "meshes", &Link::new("mesh::mesh"), &[OPENPBR_PURE])?;
        let depth = |write| Some(DepthState { format: ViewTargets::DEPTH, write, compare: Compare::Greater });
        let forward = device.create_render_pipeline(&RenderPipelineDesc {
            label: "meshes forward",
            shader: &shader,
            vertex_entry: "vs_forward",
            fragment_entry: Some("fs_forward"),
            vertex_buffers: &[],
            targets: &[ColorTarget { format: ViewTargets::COLOR, blend: Blend::Replace }],
            depth: depth(true),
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
        // On a new device (recovery), re-upload every mesh from the arenas' CPU copies.
        let (vertices, indices) = match self.gpu.take() {
            Some(mut old) => {
                old.vertices.recreate(device)?;
                old.indices.recreate(device)?;
                (old.vertices, old.indices)
            }
            None => (GpuTable::new(device, "mesh vertices", 4096, BufferUsage::empty())?, GpuTable::new(device, "mesh indices", 4096, BufferUsage::INDEX)?),
        };
        let instances = device.create_buffer(&BufferDesc { label: "mesh instances", size: 64 * 112, usage: BufferUsage::STORAGE | BufferUsage::COPY_DST, pool: MemoryPool::BUFFERS })?;
        self.gpu = Some(Gpu { vertices, indices, instances, mesh_layout, lighting_layout, empty_set, forward, shadow });
        ctx.build_in(&[Phase::Upload, Phase::Shadows, Phase::Opaque]);
        Ok(())
    }

    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), FeatureError> {
        {
            let gpu = self.gpu.as_mut().ok_or("meshes: not registered")?;
            gpu.vertices.begin_frame();
            gpu.indices.begin_frame();
        }
        self.apply()?;
        // One record per (view, instance), and the draws per view.
        self.records.clear();
        self.draws.clear();
        self.view_draws.clear();
        let mut skipped = Vec::new();
        for view in 0..ctx.views.len() {
            let start = self.draws.len() as u32;
            for (id, inst) in self.instances.iter() {
                let Some(range) = self.meshes.get(inst.mesh) else {
                    if view == 0 {
                        skipped.push(format!("instance {id:?}: mesh {:?} does not exist", inst.mesh));
                    }
                    continue;
                };
                match instance_record(inst, ctx, view) {
                    Ok(mut r) => {
                        r.ids[1] = id.index();
                        self.draws.push(Draw { record: self.records.len() as u32, first_index: range.first_index, indices: range.indices, cast_shadows: inst.cast_shadows });
                        self.records.push(r);
                    }
                    Err(e) => skipped.push(format!("instance {id:?} skipped for view {view}: {e}")),
                }
            }
            self.view_draws.push((start, self.draws.len() as u32 - start));
        }
        for m in skipped {
            self.report(m);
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
        let need = (self.records.len().max(1) * std::mem::size_of::<InstanceGpu>()) as u64;
        if gpu.instances.size() < need {
            gpu.instances = ctx.device.create_buffer(&BufferDesc {
                label: "mesh instances",
                size: need.next_power_of_two(),
                usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
                pool: MemoryPool::BUFFERS,
            })?;
        }
        if self.records.is_empty() {
            self.records.push(InstanceGpu::default());
        }
        Ok(())
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        let gpu = self.gpu.as_ref().ok_or("meshes: not registered")?;
        match ctx.phase {
            Phase::Upload => {
                let res = FrameRes {
                    vertices: graph.import_buffer(gpu.vertices.buffer(), Import::READ_WRITE),
                    indices: graph.import_buffer(gpu.indices.buffer(), Import::READ_WRITE),
                    instances: graph.import_buffer(&gpu.instances, Import::READ_WRITE),
                };
                graph
                    .transfer_pass("meshes upload", ctx.owner(PASS_UPLOAD))
                    .buffer(res.vertices, BufferAccess::CopyDst)
                    .buffer(res.indices, BufferAccess::CopyDst)
                    .buffer(res.instances, BufferAccess::CopyDst)
                    .finish()?;
                self.res = Some(res);
            }
            Phase::Shadows => {
                let res = self.res.ok_or("meshes: no upload this frame")?;
                let lighting = graph.blackboard().get::<LightingFrame>().ok_or("meshes need the Lighting feature")?;
                let materials = graph.blackboard().get::<MaterialFrame>().ok_or("meshes need the Materials feature")?;
                self.shadow_views = graph.blackboard().get::<ShadowViews>().unwrap_or_default();
                self.lighting = Some(lighting);
                self.materials = Some(materials);
                self.view_set = Some(ctx.view_set.clone());
                if !self.shadow_views.as_slice().is_empty() && self.draws.iter().any(|d| d.cast_shadows) {
                    graph
                        .render_pass("meshes shadows", ctx.owner(PASS_SHADOWS))
                        .depth(lighting.atlas, Attach::Keep)
                        .buffer(res.vertices, BufferAccess::StorageRead)
                        .buffer(res.instances, BufferAccess::StorageRead)
                        .buffer(res.indices, BufferAccess::Index)
                        .buffer(materials.openpbr, BufferAccess::StorageRead)
                        .finish()?;
                }
            }
            Phase::Opaque => {
                let res = self.res.ok_or("meshes: no upload this frame")?;
                let lighting = self.lighting.ok_or("meshes need the Lighting feature")?;
                let materials = self.materials.ok_or("meshes need the Materials feature")?;
                for (v, vt) in ctx.view_targets.iter().enumerate() {
                    if self.view_draws[v].1 == 0 {
                        continue;
                    }
                    let pass = graph
                        .render_pass("meshes forward", ctx.owner(PASS_VIEW0 + v as u32))
                        .color(vt.color, Attach::Keep)
                        .depth(vt.depth, Attach::Keep)
                        .buffer(res.vertices, BufferAccess::StorageRead)
                        .buffer(res.instances, BufferAccess::StorageRead)
                        .buffer(res.indices, BufferAccess::Index)
                        .buffer(materials.openpbr, BufferAccess::StorageRead);
                    lighting.declare(pass).finish()?;
                }
                self.viewports.clear();
                self.viewports.extend(ctx.views.iter().map(|v| v.viewport));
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
            enc.upload(&gpu.instances, 0, bytemuck::cast_slice(&self.records))?;
            return Ok(());
        }
        let materials = self.materials.ok_or("meshes need the Materials feature")?;
        let mesh_set = ctx.binding_set(&gpu.mesh_layout, [PassBinding::Buffer(res.vertices), PassBinding::Buffer(res.instances), PassBinding::Buffer(materials.openpbr)])?;
        let view_set = self.view_set.as_ref().ok_or("meshes: not built")?;
        if pass == PASS_SHADOWS {
            let atlas = self.lighting.ok_or("meshes: no lighting")?.atlas_size;
            let rp = ctx.render()?;
            rp.set_pipeline(&gpu.shadow);
            rp.set_binding_set(1, view_set);
            rp.set_binding_set(2, &gpu.empty_set);
            rp.set_binding_set(3, &mesh_set);
            rp.set_index_buffer(gpu.indices.buffer(), 0, IndexFormat::U32);
            for sv in self.shadow_views.as_slice() {
                let [x, y, w, h] = sv.rect;
                if x + w > atlas || y + h > atlas {
                    continue;
                }
                rp.set_viewport(x as f32, y as f32, w as f32, h as f32);
                rp.set_scissor(x, y, w, h);
                rp.set_immediates(0, &immediates(sv.clip_from_render, sv.view));
                let (start, count) = self.view_draws[sv.view as usize];
                for d in &self.draws[start as usize..(start + count) as usize] {
                    if d.cast_shadows {
                        rp.draw_indexed(d.first_index..d.first_index + d.indices, 0, d.record..d.record + 1);
                    }
                }
            }
            return Ok(());
        }
        let v = (pass - PASS_VIEW0) as usize;
        let lighting = self.lighting.ok_or("meshes: no lighting")?;
        let light_set = ctx.binding_set(
            &gpu.lighting_layout,
lighting.bindings())?;
        let vp = self.viewports[v];
        let rp = ctx.render()?;
        rp.set_viewport(vp.x as f32, vp.y as f32, vp.width as f32, vp.height as f32);
        rp.set_scissor(vp.x, vp.y, vp.width, vp.height);
        rp.set_pipeline(&gpu.forward);
        rp.set_binding_set(1, view_set);
        rp.set_binding_set(2, &light_set);
        rp.set_binding_set(3, &mesh_set);
        rp.set_index_buffer(gpu.indices.buffer(), 0, IndexFormat::U32);
        rp.set_immediates(0, &immediates(Mat4::IDENTITY, v as u32));
        let (start, count) = self.view_draws[v];
        for d in &self.draws[start as usize..(start + count) as usize] {
            rp.draw_indexed(d.first_index..d.first_index + d.indices, 0, d.record..d.record + 1);
        }
        Ok(())
    }

    fn submitted(&mut self, _: &render_core::FrameInfo) {
        if let Some(gpu) = &mut self.gpu {
            gpu.vertices.commit();
            gpu.indices.commit();
        }
    }
}

/// The `Draw` immediates: a matrix and a view index, padded to the struct's 80 bytes.
fn immediates(m: Mat4, view: u32) -> [u8; 80] {
    let mut out = [0u8; 80];
    out[..64].copy_from_slice(bytemuck::cast_slice(&m.to_cols_array()));
    out[64..68].copy_from_slice(&view.to_le_bytes());
    out
}
