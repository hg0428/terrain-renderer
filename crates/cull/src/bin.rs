//! Binning items into a GPU-built list of rectangles (`bin.wesl`): which bounding spheres touch
//! which rectangles, as one indirect draw per batch with one instance per (item, rectangle).
//!
//! The list comes from an earlier GPU pass, so neither its length nor its rectangles are known
//! on the CPU. Virtual shadow maps are the first user: lighting writes the shadow pages that
//! must be drawn this frame, and each drawing feature bins its casters into them and draws every
//! (caster, page) pair once, clipped to its page.

use bytemuck::{Pod, Zeroable};
use render_core::gpu::{
    BindingKind, BindingLayout, BindingLayoutDesc, BufferUsage, ComputePipeline,
    ComputePipelineDesc, Device, Features,
};
use render_core::graph::{
    BufferAccess, BufferInfo, BufferRes, FrameGraph, PassBinding, PassContext, PassOwner,
};
use render_core::shaders::compose::Link;
use render_core::{FeatureError, ShaderLibrary};

use crate::culler::DRAW_ARGS_SIZE;

/// Passes a binner declares per frame, numbered 0.. for the `owner` function and
/// [`Binner::execute`]: reset, count, scan, write.
pub const BIN_PASSES: u32 = 4;

/// Rectangles are read in chunks of this many, one workgroup row each.
const CHUNK: u32 = 256;

const PASS_RESET: u32 = 0;
const PASS_COUNT: u32 = 1;
const PASS_SCAN: u32 = 2;
const PASS_WRITE: u32 = 3;

/// `BinHeader` in `bin.wesl` (16 bytes): the list's first bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct BinHeader {
    /// Rectangles written (the writer may count past `capacity`; only `capacity` are read).
    pub count: u32,
    /// Rectangles the list holds.
    pub capacity: u32,
    /// Spaces in use.
    pub space_count: u32,
    /// Padding.
    pub pad: u32,
}

/// `BinSpace` in `bin.wesl` (64 bytes): a rotation of a camera view's render axes, shifted by
/// each row's w (zero: origin at the camera). A perspective space has its rectangles in tangent
/// units (x / d, y / d with d the distance along −z).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct BinSpace {
    /// Rows of the rotation from render axes (xyz), and the shift added after it (w).
    pub rows: [[f32; 4]; 3],
    /// The camera view (frame-table row).
    pub view: u32,
    /// 1 for a perspective space (pages of a pinhole view from the origin along −z), else 0.
    pub perspective: u32,
    /// Padding.
    pub pad: [u32; 2],
}

/// `BinRect` in `bin.wesl` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct BinRect {
    /// Min x, min y, max x, max y in the space, metres (perspective: of x / d and y / d).
    pub rect: [f32; 4],
    /// Index into the list's spaces.
    pub space: u32,
    /// Items entirely below this z (the space's third axis) don't touch it (perspective: entirely
    /// nearer than this distance along −z).
    pub z_min: f32,
    /// Padding.
    pub pad: [u32; 2],
}

/// Byte offset of the rectangles in a list: after the header.
pub const BIN_RECTS_OFFSET: u64 = 16;

/// Bytes of a list of `capacity` rectangles.
pub fn bin_list_bytes(capacity: u32) -> u64 {
    BIN_RECTS_OFFSET + capacity.max(1) as u64 * 32
}

const _: () = assert!(std::mem::size_of::<BinSpace>() == 64);
const _: () = assert!(std::mem::size_of::<BinRect>() == 32);

/// The immediates of `bin.wesl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct BinParams {
    item_count: u32,
    batch_count: u32,
    frame_count: u32,
    capacity: u32,
    pad: [u32; 4],
}

/// One frame's binning inputs.
#[derive(Clone, Copy, Debug)]
pub struct BinFrame {
    /// The feature's `array<CullItem>`.
    pub items: BufferRes,
    /// Items in it.
    pub item_count: u32,
    /// The frame table as the culler uploaded it ([`crate::CullOutput::frames`]).
    pub frames: BufferRes,
    /// Its columns per row.
    pub frame_count: u32,
    /// The batches as the culler uploaded them ([`crate::CullOutput::batches`]).
    pub batches: BufferRes,
    /// Batches in it.
    pub batch_count: u32,
    /// The rectangle list (`BinList`): a [`BinHeader`], then rectangles.
    pub list: BufferRes,
    /// The spaces the rectangles name (`array<BinSpace>`), as many as the header's
    /// `space_count`: any number.
    pub spaces: BufferRes,
    /// Rectangles the list holds (its header says the same; this sizes the dispatch).
    pub list_capacity: u32,
}

/// Where the draws are: declare `args` as `BufferAccess::Indirect` and `instances` as
/// `BufferAccess::StorageRead`. Draw batch `b` with `args` at `b × DRAW_ARGS_SIZE` (or one
/// `multi_draw_indexed_indirect` over all); a vertex shader reads
/// `instances[instance_index]` = (the item's payload, the rectangle's index).
#[derive(Clone, Copy, Debug)]
pub struct BinOutput {
    /// `DrawIndexedIndirect` per batch.
    pub args: BufferRes,
    /// `array<vec2u>`: payload, rectangle.
    pub instances: BufferRes,
    /// Per batch the count then the cursor, then the instances wanted and the instances kept
    /// (wanted beyond capacity are dropped).
    pub counts: BufferRes,
    /// Batches.
    pub batch_count: u32,
}

#[derive(Clone, Copy, Debug)]
struct Frame {
    input: BinFrame,
    out: BinOutput,
}

/// Bins a feature's items into rectangle lists on the GPU. Create one per drawing feature (it
/// keeps per-frame state); each frame call [`Binner::build`], then [`Binner::execute`] for the
/// declared passes. Needs `INDIRECT_FIRST_INSTANCE`.
#[derive(Debug)]
pub struct Binner {
    layout: BindingLayout,
    reset: ComputePipeline,
    count: ComputePipeline,
    scan: ComputePipeline,
    write: ComputePipeline,
    capacity: u32,
    params: BinParams,
    frame: Option<Frame>,
}

impl Binner {
    /// Adds `cull::cull` and `cull::bin` to `shaders` and creates the pipelines. `capacity` is
    /// the most (item, rectangle) instances one frame keeps; more are counted and dropped.
    pub fn new(device: &Device, shaders: &mut ShaderLibrary, capacity: u32) -> Result<Binner, FeatureError> {
        if !device.caps().features.contains(Features::INDIRECT_FIRST_INSTANCE) {
            return Err("cull: binning needs INDIRECT_FIRST_INSTANCE, which this device lacks".into());
        }
        shaders.add("cull::cull", crate::WGSL);
        shaders.add("cull::bin", crate::BIN_WGSL);
        let shader = shaders.shader(device, "cull bin", &Link::new("cull::bin"))?;
        let storage = |read_only| BindingKind::Storage { read_only };
        let layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "cull bin",
            entries: &[storage(true), storage(true), storage(true), storage(true), storage(false), storage(false), storage(false), storage(true)],
        })?;
        let make = |label: &'static str, entry: &'static str| {
            device.create_compute_pipeline(&ComputePipelineDesc {
                label,
                shader: &shader,
                entry,
                sets: &[&layout],
                immediate_size: std::mem::size_of::<BinParams>() as u32,
            })
        };
        Ok(Binner {
            reset: make("cull bin reset", "bin_reset")?,
            count: make("cull bin count", "bin_count")?,
            scan: make("cull bin scan", "bin_scan")?,
            write: make("cull bin write", "bin_write")?,
            layout,
            capacity: capacity.max(1),
            params: BinParams::default(),
            frame: None,
        })
    }

    /// Declares this frame's passes: reset, count, scan, write.
    pub fn build(&mut self, graph: &mut FrameGraph, owner: impl Fn(u32) -> PassOwner, input: &BinFrame) -> Result<BinOutput, FeatureError> {
        self.params = BinParams {
            item_count: input.item_count,
            batch_count: input.batch_count,
            frame_count: input.frame_count,
            capacity: self.capacity,
            pad: [0; 4],
        };
        let buffer = |graph: &mut FrameGraph, label: &'static str, size: u64| graph.create_buffer(BufferInfo { label, size, usage: BufferUsage::empty() });
        let args = buffer(graph, "cull bin args", input.batch_count.max(1) as u64 * DRAW_ARGS_SIZE);
        let counts = buffer(graph, "cull bin counts", (2 * input.batch_count as u64 + 2) * 4);
        let instances = buffer(graph, "cull bin instances", self.capacity as u64 * 8);
        // Every pass binds the whole group (one layout), so every pass declares all of it.
        for (pass, label) in [(PASS_RESET, "cull bin reset"), (PASS_COUNT, "cull bin count"), (PASS_SCAN, "cull bin scan"), (PASS_WRITE, "cull bin write")] {
            graph
                .compute_pass(label, owner(pass))
                .buffer(input.items, BufferAccess::StorageRead)
                .buffer(input.frames, BufferAccess::StorageRead)
                .buffer(input.list, BufferAccess::StorageRead)
                .buffer(input.spaces, BufferAccess::StorageRead)
                .buffer(input.batches, BufferAccess::StorageRead)
                .buffer(counts, BufferAccess::StorageWrite)
                .buffer(args, BufferAccess::StorageWrite)
                .buffer(instances, BufferAccess::StorageWrite)
                .finish()?;
        }
        let out = BinOutput { args, instances, counts, batch_count: input.batch_count };
        self.frame = Some(Frame { input: *input, out });
        Ok(out)
    }

    /// Records one of the passes [`Binner::build`] declared.
    pub fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let Frame { input, out } = self.frame.ok_or("cull: bin execute before build")?;
        let set = ctx.binding_set(
            &self.layout,
            [
                PassBinding::Buffer(input.items),
                PassBinding::Buffer(input.frames),
                PassBinding::Buffer(input.list),
                PassBinding::Buffer(input.batches),
                PassBinding::Buffer(out.counts),
                PassBinding::Buffer(out.args),
                PassBinding::Buffer(out.instances),
                PassBinding::Buffer(input.spaces),
            ],
        )?;
        let (pipeline, groups) = match pass {
            PASS_RESET => (&self.reset, (input.batch_count.max(1).div_ceil(64), 1)),
            PASS_COUNT => (&self.count, (input.item_count.div_ceil(256), input.list_capacity.div_ceil(CHUNK))),
            PASS_SCAN => (&self.scan, (1, 1)),
            PASS_WRITE => (&self.write, (input.item_count.div_ceil(256), input.list_capacity.div_ceil(CHUNK))),
            _ => return Err(format!("cull: no bin pass {pass}").into()),
        };
        if groups.0 == 0 || groups.1 == 0 {
            return Ok(());
        }
        let cp = ctx.compute()?;
        cp.set_pipeline(pipeline);
        cp.set_binding_set(1, &set);
        cp.set_immediates(0, bytemuck::bytes_of(&self.params));
        cp.dispatch(groups.0, groups.1, 1);
        Ok(())
    }
}
