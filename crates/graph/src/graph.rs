//! The graph: building a frame, compiling it, executing it (decision 0006).

use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::time::Instant;

use gpu::{
    Buffer, BufferDesc, BufferUsage, ColorAttachment, DepthAttachment, Device, Encoder, Load, MemoryPool, QueueKind, RenderPassDesc, Submission,
    Texture, TextureDesc, TextureDimension, TextureUsage, TextureView, TextureViewDesc,
};

use crate::blackboard::Blackboard;
use crate::context::{PassContext, PassRunner, PassTarget, PassBindings};
use crate::error::GraphError;
use crate::resource::*;

/// Memory pool for the graph's transient textures and buffers.
pub const TRANSIENT_POOL: MemoryPool = MemoryPool("transient");
/// Memory pool for persistent and history resources.
pub const PERSISTENT_POOL: MemoryPool = MemoryPool("persistent");

/// Most colour attachments a pass may declare.
pub const MAX_COLOR: usize = gpu::MAX_COLOR_ATTACHMENTS;

/// How the graph runs.
#[derive(Clone, Copy, Debug)]
pub struct GraphDesc {
    /// Every pass in its own submission, so per-submission GPU times are per-pass times
    /// (decision 0006 §6). Costs one submit per pass.
    pub profiling: bool,
    /// Pooled transient resources unused for this many frames are released.
    pub transient_release_frames: u32,
    /// Persistent and history resources unused for this many frames are released.
    pub persistent_release_frames: u32,
}

impl Default for GraphDesc {
    fn default() -> Self {
        GraphDesc { profiling: false, transient_release_frames: 3, persistent_release_frames: 120 }
    }
}

/// A pass's GPU time from profiling mode, a few frames after it ran.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassTime {
    /// The graph frame the pass ran in.
    pub frame: u64,
    /// The pass's name.
    pub name: &'static str,
    /// GPU milliseconds (its own submission).
    pub gpu_ms: f64,
}

/// What one frame's execution did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameStats {
    /// The graph's frame number (1 for the first).
    pub frame: u64,
    /// Passes declared.
    pub passes: u32,
    /// Passes culled because nothing needed their output.
    pub culled: u32,
    /// The compiled form was reused from the previous frame (same structure).
    pub cached: bool,
    /// Transient textures and buffers created this frame (0 in steady state).
    pub created: u32,
    /// Submissions made (1, or one per pass when profiling).
    pub submissions: u32,
    /// CPU time spent compiling, in milliseconds.
    pub compile_ms: f64,
    /// CPU time spent recording (runners included) and submitting, in milliseconds.
    pub record_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PassKind {
    Render,
    Compute,
    Transfer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Res {
    Texture(u32),
    Buffer(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum How {
    Texture(TextureAccess),
    Buffer(BufferAccess),
    Color,
    Depth,
}

/// `Access::view` when the access is to the whole texture (or a buffer).
pub(crate) const WHOLE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Access {
    pub(crate) res: Res,
    pub(crate) how: How,
    /// Index into the frame's views, or `WHOLE`.
    pub(crate) view: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Pass {
    pub(crate) name: &'static str,
    pub(crate) owner: PassOwner,
    pub(crate) kind: PassKind,
    pub(crate) accesses: (u32, u32),
    colors: (u32, u32),
    /// Texture, attachment, view (or `WHOLE`).
    depth: Option<(u32, Attach<f32>, u32)>,
    side_effects: bool,
}

#[derive(Clone, Copy, Debug)]
struct Color {
    tex: u32,
    attach: Attach<[f64; 4]>,
    view: u32,
}

#[derive(Clone, Debug)]
struct TexEntry {
    origin: Origin,
    info: Option<TextureInfo>,
    import: Option<Texture>,
    usage: TextureUsage,
}

#[derive(Clone, Debug)]
struct BufEntry {
    origin: Origin,
    info: Option<BufferInfo>,
    import: Option<Buffer>,
    usage: BufferUsage,
}

struct Pooled<T> {
    key: (TextureInfo, TextureUsage),
    resource: T,
    last_frame: u64,
    busy_until: u32,
}

struct PooledBuffer {
    key: (u64, BufferUsage),
    resource: Buffer,
    last_frame: u64,
    busy_until: u32,
}

struct PersistentTex {
    scope: Scope,
    info: TextureInfo,
    textures: [Option<Texture>; 2],
    /// Index of the texture that holds the latest written version ("prev" next frame).
    current: usize,
    valid: bool,
    last_frame: u64,
    // Lifetime is extended by a declaration. Only a successful write advances history.
    last_write: u64,
    history: bool,
    written: bool,
}

struct PersistentBuf {
    scope: Scope,
    info: BufferInfo,
    buffer: Option<Buffer>,
    valid: bool,
    written: bool,
    last_frame: u64,
}

#[derive(Clone, Copy, Debug)]
struct AttOps<T> {
    load: Load<T>,
    store: bool,
}

/// The render graph. Persistent: holds pools, persistent resources and the compiled form of
/// the last frame. Each frame starts with [`Graph::begin`].
pub struct Graph {
    device: Device,
    desc: GraphDesc,
    frame: u64,
    textures: Vec<TexEntry>,
    buffers: Vec<BufEntry>,
    passes: Vec<Pass>,
    accesses: Vec<Access>,
    colors: Vec<Color>,
    views: Vec<ViewEntry>,
    blackboard: Blackboard,
    // Compiled form (reused when the structure repeats).
    hash: u64,
    live: Vec<bool>,
    tex_pool_slot: Vec<Option<u32>>,
    buf_pool_slot: Vec<Option<u32>>,
    color_ops: Vec<AttOps<[f64; 4]>>,
    depth_ops: Vec<Option<AttOps<f32>>>,
    // Resolved for execution.
    tex_resolved: Vec<Option<Texture>>,
    buf_resolved: Vec<Option<Buffer>>,
    view_resolved: Vec<Option<TextureView>>,
    /// Views made so far, by texture uid and range, with the frame each was last used.
    view_cache: HashMap<(u64, TextureViewDesc), (TextureView, u64)>,
    /// This frame's imports by (is buffer, gpu uid) → resource index: one resource per object.
    imported: HashMap<(bool, u64), u32>,
    pass_bindings: PassBindings,
    // Pools and persistent resources.
    tex_pool: Vec<Pooled<Texture>>,
    buf_pool: Vec<PooledBuffer>,
    persistent_tex: Vec<PersistentTex>,
    persistent_buf: Vec<PersistentBuf>,
    persistent_index: HashMap<(PersistentKey, Scope, bool), u32>,
    // Profiling.
    pending: VecDeque<(u64, &'static str, u64)>,
    profiled: Vec<(&'static str, Encoder)>,
    times: VecDeque<PassTime>,
    // Scratch.
    scratch_bool: Vec<bool>,
    scratch_u32: Vec<u32>,
    scratch_u32b: Vec<u32>,
    scratch_tex_usage: Vec<TextureUsage>,
    scratch_buf_usage: Vec<BufferUsage>,
}

impl std::fmt::Debug for Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Graph")
            .field("frame", &self.frame)
            .field("profiling", &self.desc.profiling)
            .field("pooled_textures", &self.tex_pool.len())
            .field("pooled_buffers", &self.buf_pool.len())
            .field("persistent_textures", &self.persistent_tex.len())
            .finish_non_exhaustive()
    }
}

const PROFILE_KEEP: usize = 1024;

impl Graph {
    /// A graph drawing with `device`.
    pub fn new(device: &Device, desc: GraphDesc) -> Self {
        Graph {
            device: device.clone(),
            desc,
            frame: 0,
            textures: Vec::new(),
            buffers: Vec::new(),
            passes: Vec::new(),
            accesses: Vec::new(),
            colors: Vec::new(),
            views: Vec::new(),
            blackboard: Blackboard::default(),
            hash: 0,
            live: Vec::new(),
            tex_pool_slot: Vec::new(),
            buf_pool_slot: Vec::new(),
            color_ops: Vec::new(),
            depth_ops: Vec::new(),
            tex_resolved: Vec::new(),
            buf_resolved: Vec::new(),
            view_resolved: Vec::new(),
            view_cache: HashMap::new(),
            imported: HashMap::new(),
            pass_bindings: PassBindings { frame: 0, entries: Vec::new() },
            tex_pool: Vec::new(),
            buf_pool: Vec::new(),
            persistent_tex: Vec::new(),
            persistent_buf: Vec::new(),
            persistent_index: HashMap::new(),
            pending: VecDeque::new(),
            profiled: Vec::new(),
            times: VecDeque::new(),
            scratch_bool: Vec::new(),
            scratch_u32: Vec::new(),
            scratch_u32b: Vec::new(),
            scratch_tex_usage: Vec::new(),
            scratch_buf_usage: Vec::new(),
        }
    }

    /// Turns profiling mode on or off from the next frame.
    pub fn set_profiling(&mut self, on: bool) {
        self.desc.profiling = on;
    }

    /// The current settings.
    pub fn desc(&self) -> GraphDesc {
        self.desc
    }

    /// Starts a frame. Resources and passes from the previous frame are gone; pooled and
    /// persistent memory is kept.
    pub fn begin(&mut self) -> FrameGraph<'_> {
        self.frame += 1;
        self.textures.clear();
        self.buffers.clear();
        self.imported.clear();
        self.passes.clear();
        self.accesses.clear();
        self.colors.clear();
        self.views.clear();
        self.blackboard.clear();
        for p in &mut self.persistent_tex {
            p.written = false;
        }
        for p in &mut self.persistent_buf {
            p.written = false;
        }
        self.collect_times();
        self.release_unused();
        FrameGraph { g: self }
    }

    /// Moves profiled pass times that have come back into `out` (oldest first).
    pub fn pass_times(&mut self, out: &mut Vec<PassTime>) {
        self.collect_times();
        out.extend(self.times.drain(..));
    }

    /// Marks one persistent or history texture invalid, so the next frame reports it
    /// (`Persistent::valid`, `History::prev_valid`).
    pub fn reset_history(&mut self, key: PersistentKey, scope: Scope) {
        if let Some(&i) = self.persistent_index.get(&(key, scope, true)) {
            self.persistent_tex[i as usize].valid = false;
        }
    }

    /// Marks every persistent and history resource of view slot `view` invalid, keeping the
    /// memory: a camera cut, or a frame that must not depend on earlier ones.
    pub fn invalidate_view(&mut self, view: u32) {
        let scope = Scope::View(view);
        self.persistent_tex.iter_mut().filter(|p| p.scope == scope).for_each(|p| p.valid = false);
        self.persistent_buf.iter_mut().filter(|p| p.scope == scope).for_each(|p| p.valid = false);
    }

    /// Frees every persistent and history resource of view slot `view` (the view was removed).
    /// The GPU keeps them alive until work in flight is done. They are recreated, invalid, if
    /// the slot is used again.
    pub fn release_view(&mut self, view: u32) {
        let scope = Scope::View(view);
        for p in self.persistent_tex.iter_mut().filter(|p| p.scope == scope) {
            p.textures = [None, None];
            p.valid = false;
        }
        for p in self.persistent_buf.iter_mut().filter(|p| p.scope == scope) {
            p.buffer = None;
            p.valid = false;
        }
    }

    /// Drops every pooled and persistent resource (after device loss, or to free memory).
    pub fn clear_resources(&mut self) {
        self.tex_pool.clear();
        self.buf_pool.clear();
        self.persistent_tex.clear();
        self.persistent_buf.clear();
        self.persistent_index.clear();
        self.view_cache.clear();
        self.hash = 0;
        self.pending.clear();
    }

    /// Replaces the device (after device loss): every resource is dropped.
    pub fn set_device(&mut self, device: &Device) {
        self.clear_resources();
        self.device = device.clone();
    }

    /// Bytes held by pooled transient resources and by persistent ones.
    /// Bytes held in [`TRANSIENT_POOL`] and [`PERSISTENT_POOL`] (the device's accounting; also
    /// counts anything else allocated in those pools).
    pub fn memory(&self) -> (u64, u64) {
        let r = self.device.memory_report();
        (r.pool(TRANSIENT_POOL).bytes, r.pool(PERSISTENT_POOL).bytes)
    }

    /// The last executed frame's plan, one line per pass: whether it ran, and each attachment's
    /// load and store actions. For debugging and tests; allocates.
    pub fn plan(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        for (i, p) in self.passes.iter().enumerate() {
            let live = self.live.get(i).copied().unwrap_or(false);
            let _ = write!(out, "{} {}", p.name, if live { "run" } else { "culled" });
            if live {
                for c in p.colors.0..p.colors.1 {
                    if let Some(o) = self.color_ops.get(c as usize) {
                        let _ = write!(out, " color{}:{}/{}", c - p.colors.0, load_name(&o.load), if o.store { "store" } else { "discard" });
                    }
                }
                if let Some(Some(o)) = self.depth_ops.get(i) {
                    let _ = write!(out, " depth:{}/{}", load_name(&o.load), if o.store { "store" } else { "discard" });
                }
            }
            out.push('\n');
        }
        out
    }

    fn collect_times(&mut self) {
        while let Some(&(frame, name, number)) = self.pending.front() {
            match self.device.submission_time(number) {
                Some(t) => {
                    self.pending.pop_front();
                    if self.times.len() == PROFILE_KEEP {
                        self.times.pop_front();
                    }
                    self.times.push_back(PassTime { frame, name, gpu_ms: t.gpu_ms });
                }
                None => {
                    // Not finished yet, or (when the device lost it or never timed it) gone
                    // from the device's history of 1024: give up once far behind.
                    let (_, completed) = self.device.submission_counts();
                    if completed >= number + 1024 {
                        self.pending.pop_front();
                    } else {
                        break;
                    }
                }
            }
        }
    }

    fn release_unused(&mut self) {
        let frame = self.frame;
        let t = self.desc.transient_release_frames as u64;
        let p = self.desc.persistent_release_frames as u64;
        let before = (self.tex_pool.len(), self.buf_pool.len());
        self.tex_pool.retain(|e| frame - e.last_frame <= t);
        self.buf_pool.retain(|e| frame - e.last_frame <= t);
        // A cached view keeps its texture's memory: drop views as soon as their textures could
        // have gone (pool or persistent release), whichever comes first.
        self.view_cache.retain(|_, (_, last)| frame - *last <= t);
        if (self.tex_pool.len(), self.buf_pool.len()) != before {
            self.hash = 0; // pool slots moved: the cached assignment is stale
        }
        let mut removed = false;
        for e in &mut self.persistent_tex {
            if e.textures[0].is_some() && frame - e.last_frame > p {
                e.textures = [None, None];
                e.valid = false;
                removed = true;
            }
        }
        for e in &mut self.persistent_buf {
            if e.buffer.is_some() && frame - e.last_frame > p {
                e.buffer = None;
                e.valid = false;
                removed = true;
            }
        }
        if removed {
            self.hash = 0;
        }
    }
}

/// One frame of the graph: declare resources and passes, then [`FrameGraph::execute`].
/// Dropping it without executing abandons the frame: nothing is recorded or submitted.
pub struct FrameGraph<'g> {
    g: &'g mut Graph,
}

impl std::fmt::Debug for FrameGraph<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrameGraph")
            .field("frame", &self.g.frame)
            .field("passes", &self.g.passes.len())
            .field("textures", &self.g.textures.len())
            .field("buffers", &self.g.buffers.len())
            .finish()
    }
}

/// A persistent resource and whether it holds what an earlier frame wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Persistent<R> {
    /// The resource.
    pub res: R,
    /// Its contents are what a pass wrote in an earlier frame. False on first use, after its
    /// description changed, and after it was released for going unused (its contents are then
    /// zero, as wgpu initializes new resources).
    pub valid: bool,
}

/// History: last frame's version to read, this frame's to write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct History<R> {
    /// Last frame's contents (read only).
    pub prev: R,
    /// This frame's version (write it; it becomes `prev` next frame).
    pub next: R,
    /// `prev` holds real data: false on first use, after a size or format change, after
    /// [`Graph::reset_history`], and in frames where `next` wasn't written last frame.
    pub prev_valid: bool,
}

impl<'g> FrameGraph<'g> {
    /// This frame's number.
    pub fn frame(&self) -> u64 {
        self.g.frame
    }

    /// The frame's blackboard (decision 0006 §8).
    pub fn blackboard(&mut self) -> &mut Blackboard {
        &mut self.g.blackboard
    }

    /// Read-only access to the blackboard.
    pub fn board(&self) -> &Blackboard {
        &self.g.blackboard
    }

    /// A texture that lives for this frame only. Its usages are those its accesses need, plus
    /// `info.usage`.
    pub fn create_texture(&mut self, info: TextureInfo) -> TextureRes {
        self.push_texture(TexEntry { origin: Origin::Transient, info: Some(info), import: None, usage: info.usage })
    }

    /// A view of part of `tex` (a mip, a layer, a cube face), for passes to bind or render into
    /// (`PassBuilder::texture_view`, `color_view`, `depth_view`; `PassBinding::SampledView`,
    /// `StorageView`). The range is checked when the frame executes.
    pub fn view(&mut self, tex: TextureRes, desc: TextureViewDesc) -> TextureViewRes {
        self.g.views.push(ViewEntry { tex: tex.0, desc });
        TextureViewRes((self.g.views.len() - 1) as u32)
    }

    /// A buffer that lives for this frame only.
    pub fn create_buffer(&mut self, info: BufferInfo) -> BufferRes {
        self.push_buffer(BufEntry { origin: Origin::Transient, info: Some(info), import: None, usage: info.usage })
    }

    /// Whether reading `tex` now would see contents: its contents are defined when the frame
    /// starts (an imported or persistent texture), or a pass declared so far writes or renders
    /// into it. Lets a feature that depends on another's output (a view's depth) skip work when
    /// nobody produced it, where reading it would fail validation ("reads a resource before any
    /// pass writes it"). Passes declared later don't count, so ask after the producers' phases.
    pub fn has_writer(&self, tex: TextureRes) -> bool {
        let g = &*self.g;
        if g.textures[tex.0 as usize].origin.defined_at_start() {
            return true;
        }
        g.accesses.iter().any(|a| {
            a.res == Res::Texture(tex.0)
                && match a.how {
                    How::Texture(h) => h.writes(),
                    How::Color | How::Depth => true,
                    How::Buffer(_) => false,
                }
        })
    }

    /// A texture from outside the graph (a surface frame, a host output, an asset).
    ///
    /// Importing the same texture again this frame (from any feature) returns the same
    /// resource, so passes that touch it through either handle are ordered by declaration like
    /// any other: writable if any import is, contents defined if any import says so.
    pub fn import_texture(&mut self, texture: &Texture, import: Import) -> TextureRes {
        if let Some(&i) = self.g.imported.get(&(false, texture.uid())) {
            merge_import(&mut self.g.textures[i as usize].origin, import);
            return TextureRes(i);
        }
        let res = self.push_texture(TexEntry { origin: Origin::Imported(import), info: None, import: Some(texture.clone()), usage: TextureUsage::empty() });
        self.g.imported.insert((false, texture.uid()), res.0);
        res
    }

    /// A buffer from outside the graph (the GPU scene, host data). Importing the same buffer
    /// again this frame returns the same resource, as for [`FrameGraph::import_texture`].
    pub fn import_buffer(&mut self, buffer: &Buffer, import: Import) -> BufferRes {
        if let Some(&i) = self.g.imported.get(&(true, buffer.uid())) {
            merge_import(&mut self.g.buffers[i as usize].origin, import);
            return BufferRes(i);
        }
        let res = self.push_buffer(BufEntry { origin: Origin::Imported(import), info: None, import: Some(buffer.clone()), usage: BufferUsage::empty() });
        self.g.imported.insert((true, buffer.uid()), res.0);
        res
    }

    /// A texture kept across frames under `(key, scope)` (exposure, depth pyramid). Created on
    /// first use with exactly `info.usage`, which must cover every access (an access needing
    /// more is an error: recreating would silently drop the contents). Recreated, contents
    /// lost, when `info` changes.
    pub fn persistent_texture(&mut self, key: PersistentKey, scope: Scope, info: TextureInfo) -> Persistent<TextureRes> {
        let slot = self.g.persistent_tex_slot(key, scope, info, false);
        let e = &self.g.persistent_tex[slot as usize];
        let valid = e.valid && e.textures[e.current].is_some();
        let res = self.push_texture(TexEntry { origin: Origin::Persistent(slot), info: Some(info), import: None, usage: info.usage });
        Persistent { res, valid }
    }

    /// A buffer kept across frames under `(key, scope)`. Usages as for
    /// [`FrameGraph::persistent_texture`]: `info.usage` must cover every access.
    pub fn persistent_buffer(&mut self, key: PersistentKey, scope: Scope, info: BufferInfo) -> Persistent<BufferRes> {
        let g = &mut *self.g;
        let slot = match g.persistent_index.get(&(key, scope, false)) {
            Some(&i) => {
                let e = &mut g.persistent_buf[i as usize];
                if e.info != info {
                    e.buffer = None;
                    e.valid = false;
                    e.info = info;
                }
                i
            }
            None => {
                g.persistent_buf.push(PersistentBuf { scope, info, buffer: None, valid: false, written: false, last_frame: g.frame });
                let i = (g.persistent_buf.len() - 1) as u32;
                g.persistent_index.insert((key, scope, false), i);
                i
            }
        };
        let e = &mut g.persistent_buf[slot as usize];
        e.last_frame = g.frame;
        let valid = e.valid && e.buffer.is_some();
        let res = self.push_buffer(BufEntry { origin: Origin::Persistent(slot), info: Some(info), import: None, usage: info.usage });
        Persistent { res, valid }
    }

    /// A ping-pong pair under `(key, scope)`: read `prev`, write `next` (TAA history, exposure
    /// adaptation). Write `next` every frame you use it, or `prev` is invalid next frame.
    /// `info.usage` must cover every access, as for [`FrameGraph::persistent_texture`].
    pub fn history_texture(&mut self, key: PersistentKey, scope: Scope, info: TextureInfo) -> History<TextureRes> {
        let slot = self.g.persistent_tex_slot(key, scope, info, true);
        let e = &self.g.persistent_tex[slot as usize];
        let valid = e.valid && e.last_write == self.g.frame - 1 && e.textures[e.current].is_some();
        let prev = self.push_texture(TexEntry { origin: Origin::HistoryPrev(slot), info: Some(info), import: None, usage: info.usage });
        let next = self.push_texture(TexEntry { origin: Origin::HistoryNext(slot), info: Some(info), import: None, usage: info.usage });
        History { prev, next, prev_valid: valid }
    }

    /// Declares a render pass. Finish it with [`PassBuilder::finish`].
    pub fn render_pass(&mut self, name: &'static str, owner: PassOwner) -> PassBuilder<'_, 'g> {
        self.pass(name, owner, PassKind::Render)
    }

    /// Declares a compute pass.
    pub fn compute_pass(&mut self, name: &'static str, owner: PassOwner) -> PassBuilder<'_, 'g> {
        self.pass(name, owner, PassKind::Compute)
    }

    /// Declares a pass that records copies and uploads on the encoder.
    pub fn transfer_pass(&mut self, name: &'static str, owner: PassOwner) -> PassBuilder<'_, 'g> {
        self.pass(name, owner, PassKind::Transfer)
    }

    fn pass(&mut self, name: &'static str, owner: PassOwner, kind: PassKind) -> PassBuilder<'_, 'g> {
        let a = self.g.accesses.len() as u32;
        let c = self.g.colors.len() as u32;
        PassBuilder {
            fg: self,
            pass: Pass { name, owner, kind, accesses: (a, a), colors: (c, c), depth: None, side_effects: false },
            error: None,
        }
    }

    fn push_texture(&mut self, e: TexEntry) -> TextureRes {
        self.g.textures.push(e);
        TextureRes((self.g.textures.len() - 1) as u32)
    }

    fn push_buffer(&mut self, e: BufEntry) -> BufferRes {
        self.g.buffers.push(e);
        BufferRes((self.g.buffers.len() - 1) as u32)
    }

    /// Compiles and runs the frame: validates it, culls passes nothing needs, assigns memory,
    /// picks load and store actions, then calls `runner` for every live pass in order and
    /// submits. Returns the last submission (wait on it to reuse per-frame data) and stats.
    ///
    /// On an error nothing is submitted, in profiling mode too; pooled and persistent resources
    /// are kept.
    pub fn execute(self, runner: &dyn PassRunner) -> Result<(Option<Submission>, FrameStats), GraphError> {
        let g = &mut *self.g;
        let start = Instant::now();
        let mut stats = FrameStats { frame: g.frame, passes: g.passes.len() as u32, ..Default::default() };
        let hash = g.structure_hash();
        if hash == g.hash && hash != 0 {
            stats.cached = true;
        } else {
            g.validate()?;
            g.cull();
            g.hash = 0;
        }
        stats.created = g.assign(stats.cached)?;
        g.resolve_views()?;
        if !stats.cached {
            g.choose_ops();
            g.hash = hash;
        }
        g.mark_used();
        stats.culled = g.live.iter().filter(|l| !**l).count() as u32;
        stats.compile_ms = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        g.pass_bindings.frame = g.frame;
        let recorded = g.record(runner);
        g.pass_bindings.entries.retain(|e| e.last_frame == g.frame);
        let (last, submissions) = recorded?;
        stats.submissions = submissions;
        stats.record_ms = start.elapsed().as_secs_f64() * 1e3;
        g.finish_frame();
        Ok((last, stats))
    }
}

/// The frame's references to GPU objects go when it ends (executed, failed or abandoned), so
/// the graph never keeps an imported target (a surface texture) or a released view's history
/// alive into the next frame. Capacity is kept: no allocation next frame.
impl Drop for FrameGraph<'_> {
    fn drop(&mut self) {
        let g = &mut *self.g;
        g.textures.iter_mut().for_each(|t| t.import = None);
        g.buffers.iter_mut().for_each(|b| b.import = None);
        g.tex_resolved.iter_mut().for_each(|t| *t = None);
        g.buf_resolved.iter_mut().for_each(|b| *b = None);
    }
}

/// Declares one pass's accesses. Mistakes (too many attachments) surface from `finish`.
pub struct PassBuilder<'f, 'g> {
    fg: &'f mut FrameGraph<'g>,
    pass: Pass,
    error: Option<String>,
}

impl std::fmt::Debug for PassBuilder<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PassBuilder").field("name", &self.pass.name).finish_non_exhaustive()
    }
}

impl PassBuilder<'_, '_> {
    fn access(self, res: Res, how: How) -> Self {
        self.access_view(res, how, WHOLE)
    }

    fn access_view(mut self, res: Res, how: How, view: u32) -> Self {
        self.fg.g.accesses.push(Access { res, how, view });
        self.pass.accesses.1 += 1;
        self
    }

    fn view_tex(&mut self, v: TextureViewRes) -> Option<u32> {
        let t = self.fg.g.views.get(v.0 as usize).map(|e| e.tex);
        if t.is_none() {
            self.error.get_or_insert_with(|| format!("pass '{}': a view from another frame", self.pass.name));
        }
        t
    }

    /// Uses part of a texture through `view` (sampled, storage, copy). A pass may read one part
    /// of a texture and write another (a mip chain); overlapping parts are an error.
    pub fn texture_view(mut self, view: TextureViewRes, how: TextureAccess) -> Self {
        match self.view_tex(view) {
            Some(t) => self.access_view(Res::Texture(t), How::Texture(how), view.0),
            None => self,
        }
    }

    /// Samples part of a texture (`texture_view(view, TextureAccess::Sampled)`).
    pub fn sample_view(self, view: TextureViewRes) -> Self {
        self.texture_view(view, TextureAccess::Sampled)
    }

    /// Renders into part of a texture (one mip, one face): a colour attachment.
    pub fn color_view(mut self, view: TextureViewRes, attach: Attach<[f64; 4]>) -> Self {
        match self.view_tex(view) {
            Some(t) => self.color_at(t, attach, view.0),
            None => self,
        }
    }

    /// Renders depth into part of a texture (one cascade layer, one face).
    pub fn depth_view(mut self, view: TextureViewRes, attach: Attach<f32>) -> Self {
        match self.view_tex(view) {
            Some(t) => self.depth_at(t, attach, view.0),
            None => self,
        }
    }

    /// Uses `tex` as a texture (sampled, storage, copy).
    pub fn texture(self, tex: TextureRes, how: TextureAccess) -> Self {
        self.access(Res::Texture(tex.0), How::Texture(how))
    }

    /// Samples `tex` (shorthand for `texture(tex, TextureAccess::Sampled)`).
    pub fn sample(self, tex: TextureRes) -> Self {
        self.texture(tex, TextureAccess::Sampled)
    }

    /// Uses `buf`.
    pub fn buffer(self, buf: BufferRes, how: BufferAccess) -> Self {
        self.access(Res::Buffer(buf.0), How::Buffer(how))
    }

    /// Adds a colour attachment (render passes; at most [`MAX_COLOR`]).
    pub fn color(self, tex: TextureRes, attach: Attach<[f64; 4]>) -> Self {
        self.color_at(tex.0, attach, WHOLE)
    }

    fn color_at(mut self, tex: u32, attach: Attach<[f64; 4]>, view: u32) -> Self {
        if self.pass.kind != PassKind::Render {
            self.error.get_or_insert_with(|| format!("pass '{}': colour attachments need a render pass", self.pass.name));
            return self;
        }
        if self.pass.colors.1 - self.pass.colors.0 == MAX_COLOR as u32 {
            self.error.get_or_insert_with(|| format!("pass '{}': more than {MAX_COLOR} colour attachments", self.pass.name));
            return self;
        }
        self.fg.g.colors.push(Color { tex, attach, view });
        self.pass.colors.1 += 1;
        self.access_view(Res::Texture(tex), How::Color, view)
    }

    /// Sets the depth attachment (render passes).
    pub fn depth(self, tex: TextureRes, attach: Attach<f32>) -> Self {
        self.depth_at(tex.0, attach, WHOLE)
    }

    fn depth_at(mut self, tex: u32, attach: Attach<f32>, view: u32) -> Self {
        if self.pass.kind != PassKind::Render || self.pass.depth.is_some() {
            self.error.get_or_insert_with(|| format!("pass '{}': one depth attachment, in a render pass", self.pass.name));
            return self;
        }
        self.pass.depth = Some((tex, attach, view));
        self.access_view(Res::Texture(tex), How::Depth, view)
    }

    /// The pass has effects outside the resources it declares (a readback, a host-visible
    /// write): it is never culled.
    pub fn side_effects(mut self) -> Self {
        self.pass.side_effects = true;
        self
    }

    /// Adds the pass to the frame.
    pub fn finish(self) -> Result<PassId, GraphError> {
        if let Some(e) = self.error {
            // Roll back this pass's records so the frame stays consistent.
            let g = &mut self.fg.g;
            g.accesses.truncate(self.pass.accesses.0 as usize);
            g.colors.truncate(self.pass.colors.0 as usize);
            return Err(GraphError::Invalid(e));
        }
        if self.pass.kind == PassKind::Render && self.pass.colors.0 == self.pass.colors.1 && self.pass.depth.is_none() {
            let g = &mut self.fg.g;
            g.accesses.truncate(self.pass.accesses.0 as usize);
            return Err(GraphError::Invalid(format!("render pass '{}' has no attachments", self.pass.name)));
        }
        self.fg.g.passes.push(self.pass);
        Ok(PassId((self.fg.g.passes.len() - 1) as u32))
    }
}

impl Graph {
    fn persistent_tex_slot(&mut self, key: PersistentKey, scope: Scope, info: TextureInfo, history: bool) -> u32 {
        let slot = match self.persistent_index.get(&(key, scope, true)) {
            Some(&i) => {
                let e = &mut self.persistent_tex[i as usize];
                if e.info != info || e.history != history {
                    e.textures = [None, None];
                    e.info = info;
                    e.valid = false;
                    e.history = history;
                }
                i
            }
            None => {
                self.persistent_tex.push(PersistentTex {
                    scope,
                    info,
                    textures: [None, None],
                    current: 0,
                    valid: false,
                    last_frame: self.frame,
                    last_write: 0,
                    history,
                    written: false,
                });
                let i = (self.persistent_tex.len() - 1) as u32;
                self.persistent_index.insert((key, scope, true), i);
                i
            }
        };
        self.persistent_tex[slot as usize].last_frame = self.frame;
        slot
    }

    fn structure_hash(&self) -> u64 {
        let mut h = std::hash::DefaultHasher::new();
        self.passes.len().hash(&mut h);
        for p in &self.passes {
            (p.name, p.owner, p.kind, p.accesses, p.colors, p.side_effects).hash(&mut h);
            if let Some((t, a, v)) = p.depth {
                (t, v).hash(&mut h);
                matches!(a, Attach::Keep).hash(&mut h);
            }
        }
        for a in &self.accesses {
            (a.res, a.how, a.view).hash(&mut h);
        }
        for c in &self.colors {
            (c.tex, c.view, matches!(c.attach, Attach::Keep)).hash(&mut h);
        }
        self.views.hash(&mut h);
        for t in &self.textures {
            (t.info, t.usage).hash(&mut h);
            match t.origin {
                Origin::Transient => 0u8.hash(&mut h),
                Origin::Imported(i) => (1u8, i.writable, i.contents_defined).hash(&mut h),
                Origin::Persistent(s) => (2u8, s).hash(&mut h),
                Origin::HistoryPrev(s) => (3u8, s).hash(&mut h),
                Origin::HistoryNext(s) => (4u8, s).hash(&mut h),
            }
            if let Some(tex) = &t.import {
                (tex.size(), tex.format()).hash(&mut h);
            }
        }
        for b in &self.buffers {
            (b.info, b.usage).hash(&mut h);
            match b.origin {
                Origin::Transient => 0u8.hash(&mut h),
                Origin::Imported(i) => (1u8, i.writable, i.contents_defined).hash(&mut h),
                Origin::Persistent(s) => (2u8, s).hash(&mut h),
                _ => 3u8.hash(&mut h),
            }
            if let Some(buf) = &b.import {
                buf.size().hash(&mut h);
            }
        }
        // Persistent resources recreated since the last frame change memory, not structure,
        // but the cached assignment resolves them each frame anyway.
        h.finish() | 1
    }

    /// Mip levels and array layers (1 for D3) of texture `t`.
    fn tex_extent(&self, t: u32) -> (u32, u32) {
        let e = &self.textures[t as usize];
        match (&e.import, &e.info) {
            (Some(tex), _) => (tex.mip_levels(), if tex.dimension() == TextureDimension::D3 { 1 } else { tex.depth_or_layers() }),
            (None, Some(i)) => (i.mip_levels, if i.dimension == TextureDimension::D3 { 1 } else { i.depth_or_layers }),
            (None, None) => (1, 1),
        }
    }

    /// The (mips, layers) ranges an access covers.
    fn access_range(&self, t: u32, view: u32) -> (std::ops::Range<u32>, std::ops::Range<u32>) {
        let (mips, layers) = self.tex_extent(t);
        if view == WHOLE {
            return (0..mips, 0..layers);
        }
        let d = self.views[view as usize].desc;
        let m = d.mip_count.unwrap_or(mips.saturating_sub(d.base_mip));
        let l = d.layer_count.unwrap_or(layers.saturating_sub(d.base_layer));
        (d.base_mip..d.base_mip + m, d.base_layer..d.base_layer + l)
    }

    /// Size of what an attachment renders: the view's first mip, or the texture.
    fn attachment_size(&self, t: u32, view: u32) -> (u32, u32) {
        let (w, h) = self.tex_size(t);
        if view == WHOLE {
            return (w, h);
        }
        let m = self.views[view as usize].desc.base_mip;
        ((w >> m).max(1), (h >> m).max(1))
    }

    /// Makes (or finds in the cache) the view behind each of this frame's views whose texture
    /// is resolved. Allocates only for views not seen before.
    fn resolve_views(&mut self) -> Result<(), GraphError> {
        self.view_resolved.clear();
        self.view_resolved.resize(self.views.len(), None);
        for (i, v) in self.views.iter().enumerate() {
            let Some(tex) = &self.tex_resolved[v.tex as usize] else { continue };
            let key = (tex.uid(), v.desc);
            let view = match self.view_cache.get_mut(&key) {
                Some((view, last)) => {
                    *last = self.frame;
                    view.clone()
                }
                None => {
                    let view = tex.create_view(&v.desc).map_err(|e| GraphError::Invalid(format!("view of texture {}: {e}", v.tex)))?;
                    self.view_cache.insert(key, (view.clone(), self.frame));
                    view
                }
            };
            self.view_resolved[i] = Some(view);
        }
        Ok(())
    }

    fn tex_size(&self, t: u32) -> (u32, u32) {
        let e = &self.textures[t as usize];
        match (&e.import, &e.info) {
            (Some(tex), _) => tex.size(),
            (None, Some(i)) => (i.width, i.height),
            (None, None) => (0, 0),
        }
    }

    fn validate(&mut self) -> Result<(), GraphError> {
        let mut written = std::mem::take(&mut self.scratch_bool);
        written.clear();
        written.resize(self.textures.len() + self.buffers.len(), false);
        let nt = self.textures.len();
        for v in &self.views {
            let (mips, layers) = self.tex_extent(v.tex);
            let d = v.desc;
            let m = d.mip_count.unwrap_or(mips.saturating_sub(d.base_mip));
            let l = d.layer_count.unwrap_or(layers.saturating_sub(d.base_layer));
            if m == 0 || l == 0 || d.base_mip + m > mips || d.base_layer + l > layers {
                self.scratch_bool = written;
                return Err(GraphError::Invalid(format!(
                    "a view of texture {} covers mips {}..{} and layers {}..{}, but it has {mips} mips and {layers} layers",
                    v.tex,
                    d.base_mip,
                    d.base_mip + m,
                    d.base_layer,
                    d.base_layer + l
                )));
            }
        }
        for p in &self.passes {
            let accesses = &self.accesses[p.accesses.0 as usize..p.accesses.1 as usize];
            // One pass may read and write the same texture only in parts that don't overlap
            // (a mip chain); wgpu forbids the rest.
            for (i, a) in accesses.iter().enumerate() {
                let Res::Texture(t) = a.res else { continue };
                for b in &accesses[i + 1..] {
                    if b.res != a.res {
                        continue;
                    }
                    let writes = |x: &Access| match x.how {
                        How::Texture(h) => h.writes(),
                        _ => true,
                    };
                    if !writes(a) && !writes(b) {
                        continue;
                    }
                    let (am, al) = self.access_range(t, a.view);
                    let (bm, bl) = self.access_range(t, b.view);
                    let overlap = am.start < bm.end && bm.start < am.end && al.start < bl.end && bl.start < al.end;
                    if overlap {
                        self.scratch_bool = written;
                        return Err(GraphError::Invalid(format!(
                            "pass '{}' uses one part of a texture two ways, one of them a write ({:?} and {:?}); use views of parts that don't overlap",
                            p.name, a.how, b.how
                        )));
                    }
                }
            }
            let mut size: Option<(u32, u32)> = None;
            for a in accesses {
                let (origin, idx, is_write, is_read) = match (a.res, a.how) {
                    (Res::Texture(t), How::Texture(h)) => (self.textures[t as usize].origin, t as usize, h.writes(), !h.writes() || h == TextureAccess::StorageWrite),
                    (Res::Texture(t), How::Color | How::Depth) => {
                        let s = self.attachment_size(t, a.view);
                        if let Some(s0) = size
                            && s0 != s
                        {
                            self.scratch_bool = written;
                            return Err(GraphError::Invalid(format!("pass '{}': attachments differ in size ({s0:?} and {s:?})", p.name)));
                        }
                        size = Some(s);
                        (self.textures[t as usize].origin, t as usize, true, false)
                    }
                    (Res::Buffer(b), How::Buffer(h)) => (self.buffers[b as usize].origin, nt + b as usize, h.writes(), !h.writes() || h == BufferAccess::StorageWrite),
                    _ => {
                        self.scratch_bool = written;
                        return Err(GraphError::Invalid(format!("pass '{}': access kind doesn't match its resource", p.name)));
                    }
                };
                if is_write && !origin.writable() {
                    self.scratch_bool = written;
                    return Err(GraphError::Invalid(format!("pass '{}' writes a read-only resource (an imported READ resource or a history `prev`)", p.name)));
                }
                // Reading contents that don't exist yet: a transient, a history `next` or a
                // target import read before any pass writes it. (StorageWrite may also read, but
                // a write-only use is legitimate, so only pure reads are checked.)
                if is_read && !is_write && !origin.defined_at_start() && !written[idx] {
                    self.scratch_bool = written;
                    return Err(GraphError::Invalid(format!("pass '{}' reads a resource before any pass writes it", p.name)));
                }
                if is_write {
                    written[idx] = true;
                }
            }
        }
        self.scratch_bool = written;
        Ok(())
    }

    fn cull(&mut self) {
        let nt = self.textures.len();
        let needed = &mut self.scratch_bool;
        needed.clear();
        needed.extend(self.textures.iter().map(|t| t.origin.outlives_frame()));
        needed.extend(self.buffers.iter().map(|b| b.origin.outlives_frame()));
        self.live.clear();
        self.live.resize(self.passes.len(), false);
        for (i, p) in self.passes.iter().enumerate().rev() {
            let accesses = &self.accesses[p.accesses.0 as usize..p.accesses.1 as usize];
            let idx = |r: Res| match r {
                Res::Texture(t) => t as usize,
                Res::Buffer(b) => nt + b as usize,
            };
            let writes = |a: &Access| match a.how {
                How::Texture(h) => h.writes(),
                How::Buffer(h) => h.writes(),
                How::Color | How::Depth => true,
            };
            let live = p.side_effects || accesses.iter().any(|a| writes(a) && needed[idx(a.res)]);
            if live {
                self.live[i] = true;
                // Everything a live pass touches is needed earlier: reads for their contents,
                // attachments and read-write storage because earlier contents may be kept.
                for a in accesses {
                    needed[idx(a.res)] = true;
                }
            }
        }
    }

    /// Resolves every resource to a physical one. Returns how many were created.
    fn assign(&mut self, cached: bool) -> Result<u32, GraphError> {
        let nt = self.textures.len();
        let nb = self.buffers.len();
        // First and last live pass using each resource, and the usages live passes need of it:
        // one walk over the accesses (O(passes + accesses), not per resource).
        let first = &mut self.scratch_u32;
        let last = &mut self.scratch_u32b;
        let tex_usage = &mut self.scratch_tex_usage;
        let buf_usage = &mut self.scratch_buf_usage;
        first.clear();
        first.resize(nt + nb, u32::MAX);
        last.clear();
        last.resize(nt + nb, 0);
        tex_usage.clear();
        tex_usage.extend(self.textures.iter().map(|e| e.usage));
        buf_usage.clear();
        buf_usage.extend(self.buffers.iter().map(|e| e.usage));
        for (i, p) in self.passes.iter().enumerate() {
            if !self.live[i] {
                continue;
            }
            for a in &self.accesses[p.accesses.0 as usize..p.accesses.1 as usize] {
                let r = match a.res {
                    Res::Texture(t) => {
                        tex_usage[t as usize] |= match a.how {
                            How::Texture(h) => h.usage(),
                            How::Color | How::Depth => TextureUsage::RENDER_TARGET,
                            How::Buffer(_) => TextureUsage::empty(),
                        };
                        t as usize
                    }
                    Res::Buffer(b) => {
                        if let How::Buffer(h) = a.how {
                            buf_usage[b as usize] |= h.usage();
                        }
                        nt + b as usize
                    }
                };
                first[r] = first[r].min(i as u32);
                last[r] = last[r].max(i as u32);
            }
        }
        let mut created = 0;
        if !cached {
            self.tex_pool_slot.clear();
            self.tex_pool_slot.resize(nt, None);
            self.buf_pool_slot.clear();
            self.buf_pool_slot.resize(nb, None);
        }
        for e in &mut self.tex_pool {
            if e.last_frame != self.frame {
                e.busy_until = 0;
            }
        }
        for e in &mut self.buf_pool {
            if e.last_frame != self.frame {
                e.busy_until = 0;
            }
        }
        self.tex_resolved.clear();
        self.tex_resolved.resize(nt, None);
        self.buf_resolved.clear();
        self.buf_resolved.resize(nb, None);
        // Textures in order of first use, so pooled ones are reused across disjoint lifetimes.
        for t in 0..nt {
            let e = &self.textures[t];
            if first[t] == u32::MAX {
                continue; // unused by any live pass
            }
            let usage = self.scratch_tex_usage[t];
            let resolved = match e.origin {
                Origin::Imported(_) => {
                    let tex = e.import.clone();
                    if let Some(tex) = &tex
                        && !tex.usage().contains(usage)
                    {
                        return Err(GraphError::Invalid(format!("an imported texture lacks usages {:?} its passes need", usage.difference(tex.usage()))));
                    }
                    tex
                }
                Origin::Transient => {
                    let Some(info) = e.info else { return Err(GraphError::Invalid("transient texture without a description".into())) };
                    let key = (TextureInfo { label: "", ..info }, usage);
                    let slot = match (cached, self.tex_pool_slot[t]) {
                        (true, Some(s)) if (s as usize) < self.tex_pool.len() => s,
                        _ => {
                            let found = self.tex_pool.iter().position(|p| p.key == key && (p.last_frame != self.frame || p.busy_until < first[t]));
                            let s = match found {
                                Some(s) => s,
                                None => {
                                    let texture = self.device.create_texture(&TextureDesc {
                                        label: info.label,
                                        width: info.width,
                                        height: info.height,
                                        depth_or_layers: info.depth_or_layers,
                                        mip_levels: info.mip_levels,
                                        dimension: info.dimension,
                                        format: info.format,
                                        usage,
                                        pool: TRANSIENT_POOL,
                                    })?;
                                    created += 1;
                                    self.tex_pool.push(Pooled { key, resource: texture, last_frame: self.frame, busy_until: 0 });
                                    self.tex_pool.len() - 1
                                }
                            };
                            self.tex_pool_slot[t] = Some(s as u32);
                            s as u32
                        }
                    };
                    let p = &mut self.tex_pool[slot as usize];
                    p.last_frame = self.frame;
                    p.busy_until = last[t];
                    Some(p.resource.clone())
                }
                Origin::Persistent(s) | Origin::HistoryPrev(s) | Origin::HistoryNext(s) => {
                    let pe = &mut self.persistent_tex[s as usize];
                    let which = match e.origin {
                        Origin::HistoryNext(_) => 1 - pe.current,
                        _ => pe.current,
                    };
                    if !pe.info.usage.contains(usage) {
                        return Err(GraphError::Invalid(format!(
                            "persistent texture '{}' is used as {:?}, which its TextureInfo::usage doesn't list",
                            pe.info.label,
                            usage.difference(pe.info.usage)
                        )));
                    }
                    if pe.textures[which].is_none() {
                        let info = pe.info;
                        let all_usage = info.usage;
                        let make = |device: &Device| {
                            device.create_texture(&TextureDesc {
                                label: info.label,
                                width: info.width,
                                height: info.height,
                                depth_or_layers: info.depth_or_layers,
                                mip_levels: info.mip_levels,
                                dimension: info.dimension,
                                format: info.format,
                                usage: all_usage,
                                pool: PERSISTENT_POOL,
                            })
                        };
                        // A history pair is created together, so both halves have the same usages.
                        if pe.history {
                            pe.textures = [Some(make(&self.device)?), Some(make(&self.device)?)];
                            created += 2;
                        } else {
                            pe.textures[which] = Some(make(&self.device)?);
                            created += 1;
                        }
                        pe.valid = false;
                    }
                    pe.textures[which].clone()
                }
            };
            self.tex_resolved[t] = resolved;
        }
        for b in 0..nb {
            let r = nt + b;
            if first[r] == u32::MAX {
                continue;
            }
            let e = &self.buffers[b];
            let usage = self.scratch_buf_usage[b];
            let resolved = match e.origin {
                Origin::Imported(_) => {
                    let buf = e.import.clone();
                    if let Some(buf) = &buf
                        && !buf.usage().contains(usage)
                    {
                        return Err(GraphError::Invalid(format!("an imported buffer lacks usages {:?} its passes need", usage.difference(buf.usage()))));
                    }
                    buf
                }
                Origin::Transient => {
                    let Some(info) = e.info else { return Err(GraphError::Invalid("transient buffer without a description".into())) };
                    let key = (info.size, usage);
                    let slot = match (cached, self.buf_pool_slot[b]) {
                        (true, Some(s)) if (s as usize) < self.buf_pool.len() => s,
                        _ => {
                            let found = self.buf_pool.iter().position(|p| p.key == key && (p.last_frame != self.frame || p.busy_until < first[r]));
                            let s = match found {
                                Some(s) => s,
                                None => {
                                    let buffer = self.device.create_buffer(&BufferDesc { label: info.label, size: info.size, usage, pool: TRANSIENT_POOL })?;
                                    created += 1;
                                    self.buf_pool.push(PooledBuffer { key, resource: buffer, last_frame: self.frame, busy_until: 0 });
                                    self.buf_pool.len() - 1
                                }
                            };
                            self.buf_pool_slot[b] = Some(s as u32);
                            s as u32
                        }
                    };
                    let p = &mut self.buf_pool[slot as usize];
                    p.last_frame = self.frame;
                    p.busy_until = last[r];
                    Some(p.resource.clone())
                }
                Origin::Persistent(s) => {
                    let pe = &mut self.persistent_buf[s as usize];
                    if !pe.info.usage.contains(usage) {
                        return Err(GraphError::Invalid(format!(
                            "persistent buffer '{}' is used as {:?}, which its BufferInfo::usage doesn't list",
                            pe.info.label,
                            usage.difference(pe.info.usage)
                        )));
                    }
                    if pe.buffer.is_none() {
                        pe.buffer = Some(self.device.create_buffer(&BufferDesc { label: pe.info.label, size: pe.info.size, usage: pe.info.usage, pool: PERSISTENT_POOL })?);
                        pe.valid = false;
                        created += 1;
                    }
                    pe.buffer.clone()
                }
                Origin::HistoryPrev(_) | Origin::HistoryNext(_) => None,
            };
            self.buf_resolved[b] = resolved;
        }
        Ok(created)
    }

    fn choose_ops(&mut self) {
        let nt = self.textures.len();
        // Last live pass that touches each texture.
        let last = &mut self.scratch_u32b;
        last.clear();
        last.resize(nt, 0);
        for (i, p) in self.passes.iter().enumerate() {
            if !self.live[i] {
                continue;
            }
            for a in &self.accesses[p.accesses.0 as usize..p.accesses.1 as usize] {
                if let Res::Texture(t) = a.res {
                    last[t as usize] = i as u32;
                }
            }
        }
        let has = &mut self.scratch_bool;
        has.clear();
        has.extend(self.textures.iter().map(|t| t.origin.defined_at_start()));
        self.color_ops.clear();
        self.color_ops.resize(self.colors.len(), AttOps { load: Load::Load, store: true });
        self.depth_ops.clear();
        self.depth_ops.resize(self.passes.len(), None);
        for (i, p) in self.passes.iter().enumerate() {
            if !self.live[i] {
                continue;
            }
            for c in p.colors.0..p.colors.1 {
                let col = self.colors[c as usize];
                let t = col.tex as usize;
                let load = match col.attach {
                    Attach::Clear(v) => Load::Clear(v),
                    Attach::Keep if has[t] => Load::Load,
                    Attach::Keep => Load::Clear([0.0; 4]),
                };
                let store = self.textures[t].origin.outlives_frame() || last[t] > i as u32;
                self.color_ops[c as usize] = AttOps { load, store };
                has[t] = true;
            }
            if let Some((t, attach, _)) = p.depth {
                let t = t as usize;
                let load = match attach {
                    Attach::Clear(v) => Load::Clear(v),
                    Attach::Keep if has[t] => Load::Load,
                    Attach::Keep => Load::Clear(0.0),
                };
                let store = self.textures[t].origin.outlives_frame() || last[t] > i as u32;
                self.depth_ops[i] = Some(AttOps { load, store });
                has[t] = true;
            }
            // Storage and copy writes also give a texture contents.
            for a in &self.accesses[p.accesses.0 as usize..p.accesses.1 as usize] {
                if let (Res::Texture(t), How::Texture(h)) = (a.res, a.how)
                    && h.writes()
                {
                    has[t as usize] = true;
                }
            }
        }
    }

    /// Notes which persistent and history resources a live pass writes this frame.
    fn mark_used(&mut self) {
        for (i, p) in self.passes.iter().enumerate() {
            if !self.live[i] {
                continue;
            }
            for a in &self.accesses[p.accesses.0 as usize..p.accesses.1 as usize] {
                let writes = match a.how {
                    How::Texture(h) => h.writes(),
                    How::Buffer(h) => h.writes(),
                    How::Color | How::Depth => true,
                };
                if !writes {
                    continue;
                }
                match a.res {
                    Res::Texture(t) => {
                        if let Origin::HistoryNext(s) | Origin::Persistent(s) = self.textures[t as usize].origin {
                            self.persistent_tex[s as usize].written = true;
                        }
                    }
                    Res::Buffer(b) => {
                        if let Origin::Persistent(s) = self.buffers[b as usize].origin {
                            self.persistent_buf[s as usize].written = true;
                        }
                    }
                }
            }
        }
    }

    /// Records every live pass, then submits; if any pass fails, nothing is submitted (in
    /// profiling mode too: per-pass encoders are held until every pass has recorded).
    fn record(&mut self, runner: &dyn PassRunner) -> Result<(Option<Submission>, u32), GraphError> {
        let profiling = self.desc.profiling;
        let mut encoder: Option<Encoder> = None;
        let mut last: Option<Submission> = None;
        let mut submissions = 0;
        self.profiled.clear();
        for i in 0..self.passes.len() {
            if !self.live[i] {
                continue;
            }
            let p = self.passes[i];
            let enc = encoder.get_or_insert_with(|| self.device.encoder(if profiling { p.name } else { "frame graph" }));
            let accesses = &self.accesses[p.accesses.0 as usize..p.accesses.1 as usize];
            let result = match p.kind {
                PassKind::Render => {
                    let n = (p.colors.1 - p.colors.0) as usize;
                    let colors = &self.colors[p.colors.0 as usize..p.colors.1 as usize];
                    let ops = &self.color_ops[p.colors.0 as usize..p.colors.1 as usize];
                    let view = |t: u32, v: u32| {
                        if v == WHOLE { self.tex_resolved[t as usize].as_ref().map(|x| x.view()) } else { self.view_resolved[v as usize].as_ref() }
                    };
                    let mut views: [Option<&gpu::TextureView>; MAX_COLOR] = [None; MAX_COLOR];
                    for (k, c) in colors.iter().enumerate() {
                        views[k] = view(c.tex, c.view);
                    }
                    let depth = match (p.depth, self.depth_ops[i]) {
                        (Some((t, attach, v)), Some(o)) => Some((view(t, v), AttOps { load: clear_value(o.load, attach, 0.0), store: o.store })),
                        _ => None,
                    };
                    if views[..n].iter().any(Option::is_none) || matches!(depth, Some((None, _))) {
                        return Err(GraphError::Invalid(format!("pass '{}': an attachment has no texture", p.name)));
                    }
                    let depth = depth.and_then(|(v, o)| v.map(|v| DepthAttachment { view: v, load: o.load, store: o.store }));
                    let Some(fill) = views[0].or(depth.as_ref().map(|d| d.view)) else {
                        return Err(GraphError::Invalid(format!("render pass '{}' has no attachments", p.name)));
                    };
                    let mut flat: [&gpu::TextureView; MAX_COLOR] = [fill; MAX_COLOR];
                    for k in 0..n {
                        flat[k] = views[k].unwrap_or(fill);
                    }
                    // The cached plan holds load kinds; clear values come from this frame.
                    let mut frame_ops = [AttOps { load: Load::Load, store: true }; MAX_COLOR];
                    for k in 0..n {
                        frame_ops[k] = AttOps { load: clear_value(ops[k].load, colors[k].attach, [0.0; 4]), store: ops[k].store };
                    }
                    let atts = color_array(&flat[..n], &frame_ops[..n], fill);
                    let mut rp = enc.render_pass(&RenderPassDesc { label: p.name, color: &atts[..n], depth, timed: false });
                    let mut ctx = PassContext::new(p.name, p.owner, PassTarget::Render(&mut rp), accesses, &self.tex_resolved, &self.buf_resolved, &self.view_resolved, &self.views, &self.blackboard, &self.device, &mut self.pass_bindings);
                    runner.run(p.owner, &mut ctx)
                }
                PassKind::Compute => {
                    let mut cp = enc.compute_pass(p.name, false);
                    let mut ctx = PassContext::new(p.name, p.owner, PassTarget::Compute(&mut cp), accesses, &self.tex_resolved, &self.buf_resolved, &self.view_resolved, &self.views, &self.blackboard, &self.device, &mut self.pass_bindings);
                    runner.run(p.owner, &mut ctx)
                }
                PassKind::Transfer => {
                    let mut ctx = PassContext::new(p.name, p.owner, PassTarget::Transfer(enc), accesses, &self.tex_resolved, &self.buf_resolved, &self.view_resolved, &self.views, &self.blackboard, &self.device, &mut self.pass_bindings);
                    runner.run(p.owner, &mut ctx)
                }
            };
            if let Err(e) = result {
                self.profiled.clear();
                return Err(GraphError::Pass { pass: p.name, message: e.to_string() });
            }
            if profiling && let Some(enc) = encoder.take() {
                self.profiled.push((p.name, enc));
            }
        }
        for (name, enc) in self.profiled.drain(..) {
            let sub = self.device.submit(QueueKind::Graphics, enc);
            submissions += 1;
            self.pending.push_back((self.frame, name, sub.number));
            last = Some(sub);
        }
        if let Some(enc) = encoder.take() {
            last = Some(self.device.submit(QueueKind::Graphics, enc));
            submissions += 1;
        }
        Ok((last, submissions))
    }

    fn finish_frame(&mut self) {
        for p in &mut self.persistent_tex {
            if p.last_frame != self.frame {
                continue;
            }
            if p.history {
                // `next` becomes `prev`; if nobody wrote it, `prev` would be two frames old.
                if p.written {
                    p.current = 1 - p.current;
                    p.last_write = self.frame;
                }
                p.valid = p.written;
            } else if p.written {
                p.valid = true;
            }
        }
        for p in &mut self.persistent_buf {
            if p.last_frame == self.frame && p.written {
                p.valid = true;
            }
        }
    }
}

/// The load action for this frame: the cached kind, with this frame's clear value.
fn clear_value<T: Copy>(cached: Load<T>, attach: Attach<T>, zero: T) -> Load<T> {
    match (cached, attach) {
        (Load::Clear(_), Attach::Clear(v)) => Load::Clear(v),
        (Load::Clear(_), Attach::Keep) => Load::Clear(zero),
        (Load::Load, _) => Load::Load,
    }
}

fn load_name<T>(l: &Load<T>) -> &'static str {
    match l {
        Load::Clear(_) => "clear",
        Load::Load => "load",
    }
}

/// Builds the colour attachment list for one pass with no allocation. Unused slots repeat the
/// first view and are cut off by the caller's `[..n]`.
fn color_array<'v>(views: &[&'v gpu::TextureView], ops: &[AttOps<[f64; 4]>], fill: &'v gpu::TextureView) -> [ColorAttachment<'v>; MAX_COLOR] {
    std::array::from_fn(|k| match (views.get(k), ops.get(k)) {
        (Some(v), Some(o)) => ColorAttachment { view: v, load: o.load, store: o.store },
        _ => ColorAttachment { view: fill, load: Load::Load, store: true },
    })
}

/// A second import of the same object: writable if either is, contents defined if either says.
fn merge_import(origin: &mut Origin, import: Import) {
    if let Origin::Imported(i) = origin {
        i.writable |= import.writable;
        i.contents_defined |= import.contents_defined;
    }
}
