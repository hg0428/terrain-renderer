//! The materials feature: handles, updates from any thread, and each model's GPU table.

use std::sync::Arc;

use render_core::gpu::{BufferUsage, Device};
use render_core::graph::{BufferAccess, BufferRes, FrameGraph, Import, PassContext};
use render_core::{Allocator, BuildContext, FeatureError, GpuTable, Id, Phase, PrepareContext, RegisterContext, RenderFeature, ShaderLibrary, Slots, Updates};

use crate::openpbr::{OpenPbr, OpenPbrGpu};

/// Marker for material handles.
#[derive(Debug)]
pub enum Material {}

/// A material's handle. Its slot (`index()`) is what geometry passes to `evaluate_surface`.
pub type MaterialId = Id<Material>;

#[derive(Debug)]
enum MaterialUpdate {
    Create(MaterialId, Box<OpenPbr>),
    Set(MaterialId, Box<OpenPbr>),
    Remove(MaterialId),
}

/// Sends material changes to a [`Materials`] feature from any thread. Changes apply at the start
/// of the next frame, in order.
#[derive(Clone, Debug)]
pub struct MaterialQueue {
    ids: Arc<Allocator>,
    updates: Updates<MaterialUpdate>,
}

impl MaterialQueue {
    /// Creates an OpenPBR material. The handle can be used at once.
    pub fn create(&self, material: OpenPbr) -> MaterialId {
        let id = self.ids.reserve();
        self.updates.push(MaterialUpdate::Create(id, Box::new(material)));
        id
    }
    /// Replaces a material.
    pub fn set(&self, id: MaterialId, material: OpenPbr) {
        self.updates.push(MaterialUpdate::Set(id, Box::new(material)));
    }
    /// Removes a material. Geometry still naming it reads a zeroed record (black, opaque).
    pub fn remove(&self, id: MaterialId) {
        self.updates.push(MaterialUpdate::Remove(id));
    }
}

/// This frame's material data, on the graph's blackboard (decision 0009 §2). Passes that
/// evaluate OpenPBR materials read `openpbr` as storage, bound in their own group 3.
#[derive(Clone, Copy, Debug)]
pub struct MaterialFrame {
    /// The OpenPBR parameter table.
    pub openpbr: BufferRes,
}

/// Adds the material modules to a shader library: `material::texture`, `material::openpbr`,
/// `material::noise`, `material::rock` and `material::snow`. Any feature that links material
/// code calls it in `register` (adding the same text twice changes nothing).
pub fn add_modules(shaders: &mut ShaderLibrary) {
    shaders.add("material::texture", include_str!("texture.wesl"));
    shaders.add("material::openpbr", include_str!("openpbr.wesl"));
    shaders.add("material::noise", include_str!("noise.wesl"));
    shaders.add("material::rock", include_str!("rock.wesl"));
    shaders.add("material::snow", include_str!("snow.wesl"));
}

/// Materials and their GPU tables. Add it to the renderer and keep its [`MaterialQueue`].
#[derive(Debug)]
pub struct Materials {
    queue: MaterialQueue,
    materials: Slots<Material, OpenPbr>,
    table: Option<GpuTable<OpenPbrGpu>>,
    applying: Vec<MaterialUpdate>,
    removed: Vec<MaterialId>,
    errors: Vec<String>,
}

impl Default for Materials {
    fn default() -> Self {
        Materials::new()
    }
}

impl Materials {
    /// No materials.
    pub fn new() -> Self {
        Materials {
            queue: MaterialQueue { ids: Arc::new(Allocator::new()), updates: Updates::default() },
            materials: Slots::default(),
            table: None,
            applying: Vec::new(),
            removed: Vec::new(),
            errors: Vec::new(),
        }
    }

    /// The queue for material changes.
    pub fn queue(&self) -> MaterialQueue {
        self.queue.clone()
    }

    /// A material as last applied.
    pub fn get(&self, id: MaterialId) -> Option<&OpenPbr> {
        self.materials.get(id)
    }

    /// Rejected updates since the last call.
    pub fn take_errors(&mut self) -> Vec<String> {
        std::mem::take(&mut self.errors)
    }

    fn report(&mut self, m: String) {
        log::warn!("materials: {m}");
        if self.errors.len() < 1024 {
            self.errors.push(m);
        }
    }

    fn apply(&mut self) {
        let mut applying = std::mem::take(&mut self.applying);
        self.queue.updates.take(&mut applying);
        self.queue.ids.flush_and_release::<Material>(&[]);
        self.removed.clear();
        for u in applying.drain(..) {
            let Some(table) = self.table.as_mut() else { break };
            match u {
                MaterialUpdate::Create(id, m) => {
                    table.set(id.index(), m.gpu());
                    self.materials.insert(id, *m);
                }
                MaterialUpdate::Set(id, m) => match self.materials.get_mut(id) {
                    Some(slot) => {
                        table.set(id.index(), m.gpu());
                        *slot = *m;
                    }
                    None => self.report(format!("set: {id:?} does not exist")),
                },
                MaterialUpdate::Remove(id) => match self.materials.remove(id) {
                    Some(_) => {
                        table.clear(id.index());
                        self.removed.push(id);
                    }
                    None => self.report(format!("remove: {id:?} does not exist")),
                },
            }
        }
        self.applying = applying;
        self.queue.ids.flush_and_release(&self.removed);
    }

    fn make_table(device: &Device) -> Result<GpuTable<OpenPbrGpu>, FeatureError> {
        Ok(GpuTable::new(device, "openpbr materials", 64, BufferUsage::empty())?)
    }
}

impl RenderFeature for Materials {
    fn name(&self) -> &'static str {
        "materials"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        add_modules(ctx.shaders);
        // On a new device (recovery), rebuild the table from the materials kept on the CPU.
        let mut table = Materials::make_table(ctx.device)?;
        for (id, m) in self.materials.iter() {
            table.set(id.index(), m.gpu());
        }
        self.table = Some(table);
        ctx.build_in(&[Phase::Upload]);
        Ok(())
    }

    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), FeatureError> {
        if let Some(t) = self.table.as_mut() {
            t.begin_frame();
        }
        self.apply();
        let table = self.table.as_mut().ok_or("materials: not registered")?;
        if table.is_empty() {
            table.set(0, OpenPbrGpu::default()); // the buffer always holds one record
        }
        table.reserve(ctx.device)?;
        Ok(())
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        let table = self.table.as_ref().ok_or("materials: not registered")?;
        let openpbr = graph.import_buffer(table.buffer(), Import::READ_WRITE);
        if table.needs_upload() {
            graph.transfer_pass("materials upload", ctx.owner(0)).buffer(openpbr, BufferAccess::CopyDst).finish()?;
        }
        graph.blackboard().insert(MaterialFrame { openpbr });
        Ok(())
    }

    fn execute(&self, _: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let table = self.table.as_ref().ok_or("materials: not registered")?;
        table.upload(ctx.encoder()?)?;
        Ok(())
    }

    fn submitted(&mut self, _: &render_core::FrameInfo) {
        if let Some(table) = &mut self.table {
            table.commit();
        }
    }
}
