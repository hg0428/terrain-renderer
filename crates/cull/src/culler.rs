//! The culler: its pipelines, its per-frame data, and the passes it declares and records.

use render_core::gpu::{
    BindingKind, BindingLayout, BindingLayoutDesc, BufferUsage, ComputePipeline,
    ComputePipelineDesc, Device, Features, SampleKind, TextureDimension,
};
use render_core::graph::{
    BufferAccess, BufferInfo, BufferRes, FrameGraph, PassBinding, PassContext, PassOwner,
    PersistentKey, Scope, TextureAccess, TextureRes,
};
use render_core::shaders::compose::Link;
use render_core::{FeatureError, Mode, ShaderLibrary};

use crate::gpu::{Batch, CullView, FrameEntry, VIEW_SHADOW};
use crate::hiz::HiZPyramid;

/// Passes a culler can declare per frame, numbered 0.. for the `owner` functions and
/// [`Culler::execute`]: upload, reset, cull (single-phase, or phase 1 of two-phase occlusion),
/// compact (deterministic mode only), and phase-2 cull. The phase-2 pass is declared by
/// [`Culler::build_phase2`], after the pyramid build it depends on. Deterministic mode never
/// uses two-phase occlusion, so there is no phase-2 compaction pass.
pub const PASSES: u32 = 5;

const PASS_UPLOAD: u32 = 0;
const PASS_RESET: u32 = 1;
const PASS_CULL: u32 = 2;
const PASS_COMPACT: u32 = 3;
const PASS_CULL_PHASE2: u32 = 4;

/// `Params::flags`: the draws' `first_instance` is the list's start (else 0).
const FLAG_FIRST_INSTANCE: u32 = 1;
/// `Params::flags`: every valid item passes the frustum test (debugging, equivalence tests).
const FLAG_NO_FRUSTUM: u32 = 2;
/// `Params::flags`: the dispatch covers only `Params::one_view` (a phase participant).
const FLAG_ONE_VIEW: u32 = 4;
/// `Params::flags`: the visibility bits hold last frame's output. Otherwise phase 1 treats every
/// bit as 1, the safe direction for a new or resized bit buffer; phase 1 still writes every bit,
/// so phase 2 always reads the real word.
const FLAG_BITS_VALID: u32 = 8;

/// The persistent key of one culler's visibility-bit buffer, scoped to the feature's pass-owner
/// index so multiple drawing features do not share it.
pub const VISIBILITY_BITS_KEY: PersistentKey = PersistentKey("cull visibility bits");

/// Bytes of one `DrawIndexedIndirect`.
pub const DRAW_ARGS_SIZE: u64 = 20;

/// One frame's culling inputs.
#[derive(Clone, Copy, Debug)]
pub struct CullFrame<'a> {
    /// The feature's `array<CullItem>`, imported into the graph.
    pub items: BufferRes,
    /// Items in it.
    pub item_count: u32,
    /// The cull views, in the order their draws are wanted.
    pub views: &'a [CullView],
    /// The frame table: for each camera view (row, `CullView::view`), `frame_count` entries.
    pub frames: &'a [FrameEntry],
    /// Frames (columns) per row.
    pub frame_count: u32,
    /// The batches; `base` is filled in by the culler.
    pub batches: &'a [Batch],
}

/// One occlusion-enabled camera view's pyramid.
#[derive(Clone, Copy, Debug)]
pub struct CullPyramid {
    /// The complete reversed-Z MIN pyramid texture. Mip 0 has the camera view's render size.
    pub texture: TextureRes,
    /// Whether the texture contains a pyramid written by an earlier frame. If any participating
    /// pyramid is invalid the frame falls back to single-phase culling, conservatively.
    pub valid: bool,
}

impl From<HiZPyramid> for CullPyramid {
    fn from(pyramid: HiZPyramid) -> Self {
        CullPyramid {
            texture: pyramid.texture,
            valid: pyramid.valid,
        }
    }
}

/// The pyramids for two-phase occlusion. `CullView::hiz` values of the frame's camera views are
/// dense indices into `pyramids` and also select the visibility-bit rows. Every camera view must
/// participate when this input is supplied, with a distinct pyramid texture per view; shadow
/// views always have `hiz == -1` and never occlude.
#[derive(Clone, Copy, Debug)]
pub struct CullOcclusion<'a> {
    /// One pyramid per occlusion-enabled camera view.
    pub pyramids: &'a [CullPyramid],
}

/// Where the draws are, for the drawing passes: declare `args` as `BufferAccess::Indirect`,
/// `visible` and `frames` as `BufferAccess::StorageRead`.
#[derive(Clone, Copy, Debug)]
pub struct CullOutput {
    /// `DrawIndexedIndirect` ([`DRAW_ARGS_SIZE`] bytes) per (output row, batch), row-major.
    /// Rows 0..`view_count` are the phase-1 (or single-phase) cull views. When two-phase
    /// occlusion is active, rows `view_count..view_count + phase2_view_count` are phase-2
    /// output in occlusion participant (`CullView::hiz`) order.
    pub args: BufferRes,
    /// Payloads: per output row, `total` slots, each batch's list at its base. Vertex shaders
    /// read `visible[base + instance_index]`: base 0 when the draws carry `first_instance`
    /// ([`Culler::uses_first_instance`]), else [`Culler::list_start`] or
    /// [`Culler::list_start_phase2`] as an immediate.
    pub visible: BufferRes,
    /// The frame table as uploaded (`array<FrameEntry>`, row-major by camera view), for vertex
    /// shaders that place items with it.
    pub frames: BufferRes,
    /// The batches as uploaded (`array<Batch>` with bases filled in), for passes that build
    /// their own draws from them (`Binner`).
    pub batches: BufferRes,
    /// The persistent visibility-bit buffer while two-phase occlusion is active. It is a
    /// bitset in `(hiz * item_count + item)` order, one bit per item and participant. Exposed
    /// for tests and diagnostics; drawing passes do not need it.
    pub visibility: Option<BufferRes>,
    /// Columns per frame-table row.
    pub frame_count: u32,
    /// Batches per output row.
    pub batch_count: u32,
    /// Cull views: the number of phase-1 (or single-phase) output rows.
    pub view_count: u32,
    /// Phase-2 output rows, one per occlusion participant. Zero in single-phase operation.
    pub phase2_view_count: u32,
    /// Sum of all batch capacities: each output row's share of `visible`.
    pub total: u32,
}

impl CullOutput {
    /// Byte offset of cull view `view`'s first phase-1 draw in `args` (its `batch_count` draws
    /// follow).
    pub fn view_args(&self, view: u32) -> u64 {
        view as u64 * self.batch_count as u64 * DRAW_ARGS_SIZE
    }
    /// Byte offset of one phase-1 draw in `args`.
    pub fn draw_args(&self, view: u32, batch: u32) -> u64 {
        self.view_args(view) + batch as u64 * DRAW_ARGS_SIZE
    }
    /// The output row of occlusion participant `hiz`'s phase-2 draws.
    pub fn phase2_row(&self, hiz: u32) -> u32 {
        self.view_count + hiz
    }
    /// Byte offset of occlusion participant `hiz`'s first phase-2 draw in `args`.
    pub fn view_args_phase2(&self, hiz: u32) -> u64 {
        self.phase2_row(hiz) as u64 * self.batch_count as u64 * DRAW_ARGS_SIZE
    }
    /// Byte offset of one phase-2 draw in `args`.
    pub fn draw_args_phase2(&self, hiz: u32, batch: u32) -> u64 {
        self.view_args_phase2(hiz) + batch as u64 * DRAW_ARGS_SIZE
    }
    /// Whether this frame used the two-phase path. False in deterministic mode and whenever any
    /// pyramid lacks valid previous-frame contents.
    pub fn two_phase(&self) -> bool {
        self.phase2_view_count != 0
    }
}

#[derive(Debug)]
struct OcclusionPipelines {
    layout: BindingLayout,
    phase1: ComputePipeline,
    phase2: ComputePipeline,
}

#[derive(Debug)]
struct Pipelines {
    reset: (BindingLayout, ComputePipeline),
    cull: (BindingLayout, ComputePipeline),
    cull_slots: ComputePipeline,
    occlusion: OcclusionPipelines,
    compact: (BindingLayout, ComputePipeline),
}

/// The immediates of `cull.wesl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    item_count: u32,
    view_count: u32,
    batch_count: u32,
    frame_count: u32,
    total: u32,
    flags: u32,
    occlusion_count: u32,
    one_view: u32,
    pad: [u32; 4],
}

#[derive(Clone, Copy, Debug)]
struct Frame {
    items: BufferRes,
    views: BufferRes,
    frames: BufferRes,
    batches: BufferRes,
    args: BufferRes,
    visible: BufferRes,
    bits: Option<BufferRes>,
}

/// Culls a feature's items for its views on the GPU. Create one per drawing feature in its
/// `register`; each frame call [`Culler::build`] (single-phase) or [`Culler::build_phase1`]
/// followed by [`Culler::build_phase2`] (two-phase occlusion), and [`Culler::execute`] for the
/// declared passes.
#[derive(Debug)]
pub struct Culler {
    pipelines: Pipelines,
    deterministic: bool,
    first_instance_supported: bool,
    first_instance: bool,
    frustum: bool,
    params: Params,
    batches: Vec<Batch>,
    view_bytes: Vec<u8>,
    frame_bytes: Vec<u8>,
    /// `(hiz, cull view, pyramid)` in dense `hiz` order, plus whether every pyramid is valid.
    occlusion_views: Vec<(u32, u32, TextureRes)>,
    occlusion_seen: Vec<bool>,
    two_phase: bool,
    phase2_pending: bool,
    frame: Option<Frame>,
}

fn storage(read_only: bool) -> BindingKind {
    BindingKind::Storage { read_only }
}

/// Storage bindings can't be empty: pad to 16 bytes.
fn non_empty(bytes: &mut Vec<u8>) {
    if bytes.len() < 16 {
        bytes.resize(16, 0);
    }
}

impl Culler {
    /// Adds the `cull::cull` module (its `precision` import is in the standard library) to
    /// `shaders` and creates the pipelines. Deterministic mode packs lists in slot order. Draws
    /// carry `first_instance` when the device has `INDIRECT_FIRST_INSTANCE`.
    pub fn new(
        device: &Device,
        shaders: &mut ShaderLibrary,
        mode: Mode,
    ) -> Result<Culler, FeatureError> {
        shaders.add("cull::cull", crate::WGSL);
        let shader = shaders.shader(device, "cull", &Link::new("cull::cull"))?;
        let immediate_size = std::mem::size_of::<Params>() as u32;
        let make = |label: &'static str, entry: &'static str, layout: &BindingLayout| {
            device.create_compute_pipeline(&ComputePipelineDesc {
                label,
                shader: &shader,
                entry,
                sets: &[layout],
                immediate_size,
            })
        };
        let reset_layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "cull reset",
            entries: &[storage(true), storage(false)],
        })?;
        let cull_layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "cull",
            entries: &[
                storage(true),
                storage(true),
                storage(true),
                storage(false),
                storage(false),
                storage(true),
            ],
        })?;
        let pyramid = BindingKind::Texture {
            sample: SampleKind::Float { filterable: false },
            dimension: TextureDimension::D2,
        };
        let occlusion_layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "cull occlusion",
            entries: &[
                storage(true),
                storage(true),
                storage(true),
                storage(false),
                storage(false),
                storage(true),
                storage(false),
                pyramid,
            ],
        })?;
        let compact_layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "cull compact",
            entries: &[storage(true), storage(false), storage(false)],
        })?;
        let reset = make("cull reset", "reset", &reset_layout)?;
        let cull = make("cull", "cull", &cull_layout)?;
        let cull_slots = make("cull slots", "cull_slots", &cull_layout)?;
        let occlusion = OcclusionPipelines {
            phase1: make("cull occlusion phase 1", "cull_phase1", &occlusion_layout)?,
            phase2: make("cull occlusion phase 2", "cull_phase2", &occlusion_layout)?,
            layout: occlusion_layout,
        };
        let compact = make("cull compact", "compact", &compact_layout)?;
        let supported = device
            .caps()
            .features
            .contains(Features::INDIRECT_FIRST_INSTANCE);
        Ok(Culler {
            pipelines: Pipelines {
                reset: (reset_layout, reset),
                cull: (cull_layout, cull),
                cull_slots,
                occlusion,
                compact: (compact_layout, compact),
            },
            deterministic: mode == Mode::Deterministic,
            first_instance_supported: supported,
            first_instance: supported,
            frustum: true,
            params: Params::default(),
            batches: Vec::new(),
            view_bytes: Vec::new(),
            frame_bytes: Vec::new(),
            occlusion_views: Vec::new(),
            occlusion_seen: Vec::new(),
            two_phase: false,
            phase2_pending: false,
            frame: None,
        })
    }

    /// Whether draws carry their list's start as `first_instance` (else it is 0 and the vertex
    /// shader adds [`Culler::list_start`]).
    pub fn uses_first_instance(&self) -> bool {
        self.first_instance
    }

    /// Chooses the `first_instance` path (when the device supports it) or the fallback, which
    /// every device runs: for testing the fallback on hardware that doesn't need it.
    pub fn set_first_instance(&mut self, on: bool) -> Result<(), FeatureError> {
        if on && !self.first_instance_supported {
            return Err("cull: the device has no INDIRECT_FIRST_INSTANCE".into());
        }
        self.first_instance = on;
        Ok(())
    }

    /// Turns the frustum test off (every valid item is drawn) or back on, from the next
    /// [`Culler::build`]. For debugging and for proving culling doesn't change pixels.
    pub fn set_frustum_culling(&mut self, on: bool) {
        self.frustum = on;
    }

    /// Where draw (`view`, `batch`)'s phase-1 list starts in this frame's `visible`: what a
    /// vertex shader adds to `instance_index` when the draws don't carry `first_instance`.
    pub fn list_start(&self, view: u32, batch: u32) -> u32 {
        view * self.params.total + self.batches[batch as usize].base
    }

    /// Where occlusion participant `hiz`'s phase-2 list starts in this frame's `visible`.
    pub fn list_start_phase2(&self, hiz: u32, batch: u32) -> u32 {
        (self.params.view_count + hiz) * self.params.total + self.batches[batch as usize].base
    }

    /// Declares single-phase culling: upload, reset, cull, and compact (deterministic mode
    /// only). This is also the automatic fallback whenever occlusion input is absent, a pyramid
    /// is invalid, or the renderer is deterministic.
    pub fn build(
        &mut self,
        graph: &mut FrameGraph,
        owner: impl Fn(u32) -> PassOwner,
        frame: &CullFrame,
    ) -> Result<CullOutput, FeatureError> {
        self.build_inner(graph, owner, frame, None)
    }

    /// Declares phase 1 of two-phase occlusion. When every camera view's pyramid has valid
    /// previous-frame contents (and the renderer is not deterministic), rows for the phase-2
    /// retest are allocated and the caller must declare [`Culler::build_phase2`] after building
    /// this frame's partial pyramid. Otherwise the output is exactly [`Culler::build`]'s.
    pub fn build_phase1(
        &mut self,
        graph: &mut FrameGraph,
        owner: impl Fn(u32) -> PassOwner,
        frame: &CullFrame,
        occlusion: &CullOcclusion,
    ) -> Result<CullOutput, FeatureError> {
        self.build_inner(graph, owner, frame, Some(occlusion))
    }

    /// Validates and records the occlusion inputs. Returns the active participant count.
    fn prepare_occlusion(
        &mut self,
        frame: &CullFrame,
        occlusion: Option<&CullOcclusion>,
    ) -> Result<u32, FeatureError> {
        self.occlusion_views.clear();
        self.two_phase = false;
        let Some(occlusion) = occlusion else {
            return Ok(0);
        };
        let count = occlusion.pyramids.len() as u32;
        self.occlusion_seen.clear();
        self.occlusion_seen.resize(occlusion.pyramids.len(), false);
        for (vi, view) in frame.views.iter().enumerate() {
            let shadow = (view.flags & VIEW_SHADOW) != 0;
            if shadow && view.hiz >= 0 {
                return Err(format!(
                    "cull: shadow cull view {vi} names occlusion pyramid {}",
                    view.hiz
                )
                .into());
            }
            if shadow {
                continue;
            }
            if view.hiz < 0 {
                return Err(format!("cull: camera cull view {vi} has no occlusion pyramid; every camera view must participate").into());
            }
            let hiz = view.hiz as u32;
            if hiz as usize >= occlusion.pyramids.len() {
                return Err(format!(
                    "cull: view {vi}'s occlusion index {hiz} is outside {} pyramids",
                    occlusion.pyramids.len()
                )
                .into());
            }
            if self.occlusion_seen[hiz as usize] {
                return Err(
                    format!("cull: occlusion index {hiz} is used by two camera views").into(),
                );
            }
            self.occlusion_seen[hiz as usize] = true;
            let pyramid = occlusion.pyramids[hiz as usize];
            if self
                .occlusion_views
                .iter()
                .any(|(_, _, texture)| *texture == pyramid.texture)
            {
                return Err(
                    "cull: one occlusion pyramid texture is used by two camera views".into(),
                );
            }
            self.occlusion_views.push((hiz, vi as u32, pyramid.texture));
        }
        let used = self.occlusion_seen.iter().filter(|used| **used).count();
        if used != occlusion.pyramids.len() {
            return Err(format!(
                "cull: {} occlusion pyramids but only {used} camera views use them",
                occlusion.pyramids.len()
            )
            .into());
        }
        self.occlusion_views.sort_by_key(|(hiz, _, _)| *hiz);
        let valid = occlusion.pyramids.iter().all(|pyramid| pyramid.valid);
        if count != 0 && valid && !self.deterministic {
            self.two_phase = true;
            return Ok(count);
        }
        self.occlusion_views.clear();
        Ok(0)
    }

    fn build_inner(
        &mut self,
        graph: &mut FrameGraph,
        owner: impl Fn(u32) -> PassOwner,
        frame: &CullFrame,
        occlusion: Option<&CullOcclusion>,
    ) -> Result<CullOutput, FeatureError> {
        if self.phase2_pending {
            return Err("cull: the previous frame's phase-2 pass was never declared".into());
        }
        let view_count = frame.views.len() as u32;
        let rows_in = frame
            .views
            .iter()
            .map(|v| v.view as u64 + 1)
            .max()
            .unwrap_or(0);
        if (frame.frames.len() as u64) < rows_in * frame.frame_count as u64 {
            return Err(format!(
                "cull: the frame table has {} entries; views name {rows_in} rows of {} frames",
                frame.frames.len(),
                frame.frame_count
            )
            .into());
        }
        let occlusion_count = self.prepare_occlusion(frame, occlusion)?;
        let output_rows = view_count + occlusion_count;
        // Batch bases: a prefix sum of capacities.
        self.batches.clear();
        let mut total: u64 = 0;
        for b in frame.batches {
            self.batches.push(Batch {
                base: total as u32,
                ..*b
            });
            total += b.capacity as u64;
        }
        if total * output_rows as u64 > u32::MAX as u64 / 2 {
            return Err(format!(
                "cull: {total} slots × {output_rows} output rows is too many for u32 indices"
            )
            .into());
        }
        if self.two_phase && frame.item_count as u64 * occlusion_count as u64 > u32::MAX as u64 {
            return Err(format!(
                "cull: {} items × {occlusion_count} occlusion views is too many visibility bits",
                frame.item_count
            )
            .into());
        }
        let total = total as u32;
        let mut flags = if self.first_instance {
            FLAG_FIRST_INSTANCE
        } else {
            0
        } | if self.frustum { 0 } else { FLAG_NO_FRUSTUM };

        // Generously rounded capacity: growth within a power-of-two bit count reuses the buffer.
        // `Persistent::valid` is false after a recreation, so stale or zero contents never hide
        // items; the shader treats invalid bits as previously visible.
        let bits = if self.two_phase {
            let bit_count = (frame.item_count as u64 * occlusion_count as u64)
                .max(1)
                .next_power_of_two();
            let size = bit_count.div_ceil(32).max(1) * 4;
            let persistent = graph.persistent_buffer(
                VISIBILITY_BITS_KEY,
                Scope::Shared(owner(PASS_UPLOAD).0),
                BufferInfo {
                    label: "cull visibility bits",
                    size,
                    usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
                },
            );
            if persistent.valid {
                flags |= FLAG_BITS_VALID;
            }
            Some(persistent.res)
        } else {
            None
        };
        self.params = Params {
            item_count: frame.item_count,
            view_count,
            batch_count: self.batches.len() as u32,
            frame_count: frame.frame_count,
            total,
            flags,
            occlusion_count,
            one_view: u32::MAX,
            pad: [0; 4],
        };
        self.view_bytes.clear();
        self.view_bytes
            .extend_from_slice(bytemuck::cast_slice(frame.views));
        self.frame_bytes.clear();
        self.frame_bytes
            .extend_from_slice(bytemuck::cast_slice(frame.frames));
        non_empty(&mut self.view_bytes);
        non_empty(&mut self.frame_bytes);
        let batch_bytes = (self.batches.len().max(1) * std::mem::size_of::<Batch>()) as u64;

        let buffer = |graph: &mut FrameGraph, label: &'static str, size: u64| {
            graph.create_buffer(BufferInfo {
                label,
                size,
                usage: BufferUsage::empty(),
            })
        };
        let views = buffer(graph, "cull views", self.view_bytes.len() as u64);
        let frames = buffer(graph, "cull frames", self.frame_bytes.len() as u64);
        let batches = buffer(graph, "cull batches", batch_bytes);
        let draws = (output_rows as u64 * self.params.batch_count as u64).max(1);
        let args = buffer(graph, "cull args", draws * DRAW_ARGS_SIZE);
        let visible = buffer(
            graph,
            "cull visible",
            (output_rows as u64 * total as u64).max(1) * 4,
        );

        graph
            .transfer_pass("cull upload", owner(PASS_UPLOAD))
            .buffer(views, BufferAccess::CopyDst)
            .buffer(frames, BufferAccess::CopyDst)
            .buffer(batches, BufferAccess::CopyDst)
            .finish()?;
        graph
            .compute_pass("cull reset", owner(PASS_RESET))
            .buffer(batches, BufferAccess::StorageRead)
            .buffer(args, BufferAccess::StorageWrite)
            .finish()?;
        if self.two_phase {
            let bits = bits.expect("two-phase culling has visibility bits");
            let mut pass = graph
                .compute_pass("cull occlusion phase 1", owner(PASS_CULL))
                .buffer(frame.items, BufferAccess::StorageRead)
                .buffer(frames, BufferAccess::StorageRead)
                .buffer(views, BufferAccess::StorageRead)
                .buffer(args, BufferAccess::StorageWrite)
                .buffer(visible, BufferAccess::StorageWrite)
                .buffer(batches, BufferAccess::StorageRead)
                .buffer(bits, BufferAccess::StorageWrite);
            for (_, _, pyramid) in &self.occlusion_views {
                pass = pass.texture(*pyramid, TextureAccess::Sampled);
            }
            pass.finish()?;
            self.phase2_pending = true;
        } else {
            graph
                .compute_pass("cull", owner(PASS_CULL))
                .buffer(frame.items, BufferAccess::StorageRead)
                .buffer(frames, BufferAccess::StorageRead)
                .buffer(views, BufferAccess::StorageRead)
                .buffer(args, BufferAccess::StorageWrite)
                .buffer(visible, BufferAccess::StorageWrite)
                .buffer(batches, BufferAccess::StorageRead)
                .finish()?;
        }
        if self.deterministic {
            graph
                .compute_pass("cull compact", owner(PASS_COMPACT))
                .buffer(batches, BufferAccess::StorageRead)
                .buffer(args, BufferAccess::StorageWrite)
                .buffer(visible, BufferAccess::StorageWrite)
                .finish()?;
        }
        self.frame = Some(Frame {
            items: frame.items,
            views,
            frames,
            batches,
            args,
            visible,
            bits,
        });
        Ok(CullOutput {
            args,
            visible,
            frames,
            batches,
            visibility: bits,
            frame_count: frame.frame_count,
            batch_count: self.params.batch_count,
            view_count,
            phase2_view_count: occlusion_count,
            total,
        })
    }

    /// Declares the phase-2 retest. Call this after the pass that builds this frame's partial
    /// pyramid from phase-1 depth and before the phase-2 draws. It is an error to call it when
    /// [`Culler::build_phase1`] fell back to single-phase operation, or not to call it when it
    /// did not (the phase-2 rows would otherwise never be written).
    pub fn build_phase2(
        &mut self,
        graph: &mut FrameGraph,
        owner: impl Fn(u32) -> PassOwner,
    ) -> Result<(), FeatureError> {
        if !self.phase2_pending {
            return Err("cull: phase 2 declared without an active two-phase phase 1".into());
        }
        let f = self.frame.ok_or("cull: build_phase2 before build_phase1")?;
        let bits = f.bits.expect("two-phase culling has visibility bits");
        let mut pass = graph
            .compute_pass("cull occlusion phase 2", owner(PASS_CULL_PHASE2))
            .buffer(f.items, BufferAccess::StorageRead)
            .buffer(f.frames, BufferAccess::StorageRead)
            .buffer(f.views, BufferAccess::StorageRead)
            .buffer(f.args, BufferAccess::StorageWrite)
            .buffer(f.visible, BufferAccess::StorageWrite)
            .buffer(f.batches, BufferAccess::StorageRead)
            .buffer(bits, BufferAccess::StorageWrite);
        for (_, _, pyramid) in &self.occlusion_views {
            pass = pass.texture(*pyramid, TextureAccess::Sampled);
        }
        pass.finish()?;
        self.phase2_pending = false;
        Ok(())
    }

    /// Records pass `pass` (0..[`PASSES`]) of this frame's culling.
    pub fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let f = self.frame.ok_or("cull: execute before build")?;
        let p = &self.pipelines;
        let params = bytemuck::bytes_of(&self.params);
        match pass {
            PASS_UPLOAD => {
                let (views, frames, batches) = (
                    ctx.buffer(f.views)?.clone(),
                    ctx.buffer(f.frames)?.clone(),
                    ctx.buffer(f.batches)?.clone(),
                );
                let enc = ctx.encoder()?;
                enc.upload(&views, 0, &self.view_bytes)?;
                enc.upload(&frames, 0, &self.frame_bytes)?;
                if self.batches.is_empty() {
                    enc.upload(&batches, 0, bytemuck::bytes_of(&Batch::default()))?;
                } else {
                    enc.upload(&batches, 0, bytemuck::cast_slice(&self.batches))?;
                }
            }
            PASS_RESET => {
                let draws = (self.params.view_count + self.params.occlusion_count)
                    * self.params.batch_count;
                if draws == 0 {
                    return Ok(());
                }
                let set = ctx.binding_set(
                    &p.reset.0,
                    [PassBinding::Buffer(f.batches), PassBinding::Buffer(f.args)],
                )?;
                let cp = ctx.compute()?;
                cp.set_pipeline(&p.reset.1);
                cp.set_binding_set(1, &set);
                cp.set_immediates(0, params);
                cp.dispatch(draws.div_ceil(64), 1, 1);
            }
            PASS_CULL => {
                if self.params.item_count == 0 || self.params.view_count == 0 {
                    return Ok(());
                }
                if !self.two_phase {
                    let set = ctx.binding_set(
                        &p.cull.0,
                        [
                            PassBinding::Buffer(f.items),
                            PassBinding::Buffer(f.frames),
                            PassBinding::Buffer(f.views),
                            PassBinding::Buffer(f.args),
                            PassBinding::Buffer(f.visible),
                            PassBinding::Buffer(f.batches),
                        ],
                    )?;
                    let cp = ctx.compute()?;
                    cp.set_pipeline(if self.deterministic {
                        &p.cull_slots
                    } else {
                        &p.cull.1
                    });
                    cp.set_binding_set(1, &set);
                    cp.set_immediates(0, params);
                    cp.dispatch(
                        self.params.item_count.div_ceil(64),
                        self.params.view_count,
                        1,
                    );
                } else {
                    self.execute_phase(ctx, f, true)?;
                }
            }
            PASS_COMPACT => {
                self.execute_compact(ctx, f)?;
            }
            PASS_CULL_PHASE2 => {
                if !self.two_phase {
                    return Err("cull: phase-2 pass executed in a single-phase frame".into());
                }
                if self.params.item_count != 0 && self.params.occlusion_count != 0 {
                    self.execute_phase(ctx, f, false)?;
                }
            }
            _ => return Err(format!("cull: no pass {pass}").into()),
        }
        Ok(())
    }

    /// Records one realtime/deterministic occlusion phase. Participant camera views are
    /// dispatched one at a time so each binds exactly its own pyramid. Non-participant views
    /// (shadow views) need no occlusion result and are covered by the full phase-1 dispatch.
    fn execute_phase(
        &self,
        ctx: &mut PassContext,
        f: Frame,
        phase1: bool,
    ) -> Result<(), FeatureError> {
        let bits = f.bits.expect("two-phase culling has visibility bits");
        let first_texture = self
            .occlusion_views
            .first()
            .map(|(_, _, texture)| *texture)
            .ok_or("cull: two-phase frame without occlusion views")?;
        let bindings = |texture| {
            [
                PassBinding::Buffer(f.items),
                PassBinding::Buffer(f.frames),
                PassBinding::Buffer(f.views),
                PassBinding::Buffer(f.args),
                PassBinding::Buffer(f.visible),
                PassBinding::Buffer(f.batches),
                PassBinding::Buffer(bits),
                PassBinding::SampledTexture(texture),
            ]
        };
        let pipeline = if phase1 {
            &self.pipelines.occlusion.phase1
        } else {
            &self.pipelines.occlusion.phase2
        };
        {
            let cp = ctx.compute()?;
            cp.set_pipeline(pipeline);
        }
        if phase1 && self.params.view_count > self.params.occlusion_count {
            let set = ctx.binding_set(&self.pipelines.occlusion.layout, bindings(first_texture))?;
            let cp = ctx.compute()?;
            cp.set_binding_set(1, &set);
            cp.set_immediates(0, bytemuck::bytes_of(&self.params));
            cp.dispatch(
                self.params.item_count.div_ceil(64),
                self.params.view_count,
                1,
            );
        }
        for (_, view, texture) in &self.occlusion_views {
            let set = ctx.binding_set(&self.pipelines.occlusion.layout, bindings(*texture))?;
            let mut one = self.params;
            one.flags |= FLAG_ONE_VIEW;
            one.one_view = *view;
            let cp = ctx.compute()?;
            cp.set_binding_set(1, &set);
            cp.set_immediates(0, bytemuck::bytes_of(&one));
            cp.dispatch(self.params.item_count.div_ceil(64), 1, 1);
        }
        Ok(())
    }

    /// Records deterministic compaction over the cull-view rows.
    fn execute_compact(&self, ctx: &mut PassContext, f: Frame) -> Result<(), FeatureError> {
        if self.params.view_count == 0 || self.batches.is_empty() {
            return Ok(());
        }
        let set = ctx.binding_set(
            &self.pipelines.compact.0,
            [
                PassBinding::Buffer(f.batches),
                PassBinding::Buffer(f.args),
                PassBinding::Buffer(f.visible),
            ],
        )?;
        let cp = ctx.compute()?;
        cp.set_pipeline(&self.pipelines.compact.1);
        cp.set_binding_set(1, &set);
        cp.set_immediates(0, bytemuck::bytes_of(&self.params));
        cp.dispatch(self.params.batch_count, self.params.view_count, 1);
        Ok(())
    }
}
