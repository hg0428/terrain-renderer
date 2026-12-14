//! The renderer: applies updates, poses spaces, prepares views, runs features through the
//! graph, and reports (decision 0005).

use std::collections::VecDeque;
use std::marker::PhantomData;
use std::time::Instant;

use determinism::{Seed, SimTime};
use glam::{DMat4, DQuat, DVec3, Mat4};
use gpu::{BindingLayout, Device, MemoryReport, Submission};
use graph::{BufferAccess, Graph, GraphDesc, GraphError, Import, PassContext, PassError, PassOwner, PassRunner, PassTime, TextureInfo, TextureRes};
use host::HostServices;
use precision::FrameView;

use crate::gpu_view::ViewBindings;
use crate::shader_lib::ShaderLibrary;
use crate::feature::{BuildContext, FeatureError, FrameInfo, Phase, PrepareContext, RegisterContext, RenderFeature, ViewTargets};
use crate::handle::Slots;
use crate::queue::{Update, UpdateQueue};
use crate::space::{SpaceId, Spaces};
use crate::view::{View, ViewDesc, ViewId, ViewInfo, Viewport};

/// How the renderer trades latency against reproducibility (core-model §10).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// Interactive: temporal techniques read history, residency is asynchronous.
    #[default]
    Realtime,
    /// Same inputs, same pixels: no jitter, no history, synchronous residency (decision
    /// 0007).
    Deterministic,
}

/// How to create a [`Renderer`].
#[derive(Clone, Debug)]
pub struct RendererDesc {
    /// Realtime or deterministic.
    pub mode: Mode,
    /// Frames the CPU may run ahead of the GPU (1–3). Before reusing per-frame resources,
    /// `render` waits for the frame this many frames back.
    pub frames_in_flight: u32,
    /// Render graph settings (profiling mode, release delays).
    pub graph: GraphDesc,
    /// The host's threads, files and budgets.
    pub host: HostServices,
    /// Apply a 16-sample Halton sub-pixel jitter to projections in [`Mode::Realtime`].
    /// Ignored in [`Mode::Deterministic`].
    pub temporal_jitter: bool,
}

impl Default for RendererDesc {
    fn default() -> Self {
        RendererDesc {
            mode: Mode::Realtime,
            frames_in_flight: 2,
            graph: GraphDesc::default(),
            host: HostServices::inline(),
            temporal_jitter: false,
        }
    }
}

/// One frame's inputs: the time, the seed and the views. The update queue is the only other
/// input.
#[derive(Clone, Copy, Debug)]
pub struct FrameDesc<'a> {
    /// Simulation time.
    pub time: SimTime,
    /// The frame's seed (decision 0007 §2).
    pub seed: Seed,
    /// The views to draw, in order.
    pub views: &'a [ViewDesc<'a>],
}

/// CPU time per stage of `render`, in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CpuTimes {
    /// Waiting for the GPU to finish an older frame (frames in flight).
    pub wait: f64,
    /// Applying queued updates and posing spaces.
    pub updates: f64,
    /// Building view information and features' `prepare`.
    pub prepare: f64,
    /// Features' `build`.
    pub build: f64,
    /// Graph compilation.
    pub compile: f64,
    /// Recording (features' `execute`) and submitting.
    pub record: f64,
    /// All of `render`.
    pub total: f64,
}

/// What a frame did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameReport {
    /// This frame's number, from 1.
    pub frame: u64,
    /// Views drawn.
    pub views: u32,
    /// CPU time per stage.
    pub cpu: CpuTimes,
    /// GPU time of the newest frame whose time has come back: (that frame's number, ms).
    /// `None` until one has, or when the device doesn't time submissions.
    pub gpu: Option<(u64, f64)>,
    /// Passes declared this frame.
    pub passes: u32,
    /// Passes culled because nothing used their output.
    pub culled: u32,
    /// Submissions made (one, or one per pass when profiling).
    pub submissions: u32,
    /// Updates rejected this frame (bad handles, removing a space with children); read them
    /// with [`Renderer::take_update_errors`].
    pub update_errors: u32,
    /// GPU validation errors raised this frame; read them with [`Renderer::take_gpu_errors`].
    pub gpu_errors: u32,
}

/// Why a frame could not be rendered.
#[derive(Debug)]
pub enum RenderError {
    /// The device is lost. Create a new one and call [`Renderer::recover`].
    DeviceLost(String),
    /// A feature failed.
    Feature {
        /// The feature's name.
        feature: &'static str,
        /// Its error.
        error: FeatureError,
    },
    /// The frame graph was invalid or a pass failed.
    Graph(GraphError),
    /// A view can't be drawn as described.
    View {
        /// Index in `FrameDesc::views`.
        index: usize,
        /// Why.
        message: String,
    },
    /// The renderer's own GPU objects couldn't be created (over budget, out of memory).
    Gpu(gpu::Error),
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RenderError::DeviceLost(m) => write!(f, "device lost: {m}"),
            RenderError::Feature { feature, error } => write!(f, "feature '{feature}': {error}"),
            RenderError::Graph(e) => write!(f, "{e}"),
            RenderError::View { index, message } => write!(f, "view {index}: {message}"),
            RenderError::Gpu(e) => write!(f, "renderer resources: {e}"),
        }
    }
}

impl std::error::Error for RenderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RenderError::Feature { error, .. } => Some(error.as_ref()),
            RenderError::Graph(e) => Some(e),
            RenderError::Gpu(e) => Some(e),
            _ => None,
        }
    }
}

impl From<GraphError> for RenderError {
    fn from(e: GraphError) -> Self {
        RenderError::Graph(e)
    }
}

/// A feature's handle, for reaching it between frames.
pub struct FeatureId<F> {
    index: u32,
    _kind: PhantomData<fn() -> F>,
}

impl<F> Clone for FeatureId<F> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<F> Copy for FeatureId<F> {}
impl<F> std::fmt::Debug for FeatureId<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FeatureId({})", self.index)
    }
}

/// Per-view state kept between frames.
pub(crate) struct ViewState {
    pub(crate) generation: u32,
    temporal_index: u32,
    last_drawn: u64,
    previous_view_projection: Option<Mat4>,
    previous_pre_exposure: f32,
    previous_jitter: [f32; 2],
    /// Last frame's camera position in the root, and the root's rotation to render axes.
    previous_camera_in_root: DVec3,
    previous_root_rotation: DQuat,
    /// Indexed by space slot: (space generation, frame view).
    pub(crate) frame_views: Vec<Option<(u32, FrameView)>>,
    pub(crate) previous_frame_views: Vec<Option<(u32, FrameView)>>,
}

const MAX_KEPT_ERRORS: usize = 1024;

/// The renderer. Owns the scene mirror, the features and the graph; borrows the device and
/// the host's services. Single-threaded API: call it from one thread; send changes from any
/// thread through [`UpdateQueue`] clones.
pub struct Renderer {
    device: Device,
    host: HostServices,
    mode: Mode,
    temporal_jitter: bool,
    frames_in_flight: usize,
    queue: UpdateQueue,
    spaces: Spaces,
    views: Slots<View, ()>,
    view_states: Vec<Option<ViewState>>,
    features: Vec<Box<dyn RenderFeature>>,
    graph: Graph,
    frame: u64,
    in_flight: VecDeque<Submission>,
    /// (frame, submission number) of recent frames, for GPU times.
    frame_submissions: VecDeque<(u64, u64)>,
    applying: Vec<Update>,
    removed_spaces: Vec<SpaceId>,
    removed_views: Vec<ViewId>,
    view_infos: Vec<ViewInfo>,
    targets: Vec<TextureRes>,
    view_targets: Vec<ViewTargets>,
    view_bindings: ViewBindings,
    shaders: ShaderLibrary,
    /// Per feature: the phases it builds in (bits of `Phase::bit`).
    feature_phases: Vec<u16>,
    update_errors: Vec<String>,
    gpu_errors: Vec<String>,
}

impl std::fmt::Debug for Renderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Renderer")
            .field("mode", &self.mode)
            .field("frame", &self.frame)
            .field("features", &self.features.iter().map(|f| f.name()).collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

/// The owner number of the renderer's own passes (no feature has it).
const OWN_PASSES: u32 = u32::MAX;

struct Runner<'a> {
    features: &'a [Box<dyn RenderFeature>],
    views: &'a ViewBindings,
}

impl PassRunner for Runner<'_> {
    fn run(&self, owner: PassOwner, ctx: &mut PassContext) -> Result<(), PassError> {
        if owner.0 == OWN_PASSES {
            return Ok(self.views.upload(ctx.encoder()?)?);
        }
        let feature = self.features.get(owner.0 as usize).ok_or("a pass owned by no feature")?;
        feature.execute(owner.1, ctx).map_err(|e| format!("feature '{}': {e}", feature.name()).into())
    }
}

impl Renderer {
    /// A renderer drawing with `device`.
    pub fn new(device: &Device, desc: RendererDesc) -> Result<Self, RenderError> {
        Ok(Renderer {
            view_bindings: ViewBindings::new(device).map_err(gpu_error)?,
            shaders: ShaderLibrary::new(),
            device: device.clone(),
            host: desc.host,
            mode: desc.mode,
            temporal_jitter: desc.temporal_jitter,
            frames_in_flight: desc.frames_in_flight.clamp(1, 3) as usize,
            queue: UpdateQueue::new(),
            spaces: Spaces::default(),
            views: Slots::default(),
            view_states: Vec::new(),
            features: Vec::new(),
            graph: Graph::new(device, desc.graph),
            frame: 0,
            in_flight: VecDeque::new(),
            frame_submissions: VecDeque::new(),
            applying: Vec::new(),
            removed_spaces: Vec::new(),
            removed_views: Vec::new(),
            view_infos: Vec::new(),
            targets: Vec::new(),
            view_targets: Vec::new(),
            feature_phases: Vec::new(),
            update_errors: Vec::new(),
            gpu_errors: Vec::new(),
        })
    }

    /// A queue for sending changes, from any thread.
    pub fn queue(&self) -> UpdateQueue {
        self.queue.clone()
    }

    /// The device.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The mode set at creation.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Every space, as of the last frame.
    pub fn spaces(&self) -> &Spaces {
        &self.spaces
    }

    /// The last rendered frame's number (0 before the first).
    pub fn frame(&self) -> u64 {
        self.frame
    }

    /// Adds a feature: registers it now, and runs it every frame after the features added
    /// before it.
    pub fn add_feature<F: RenderFeature>(&mut self, mut feature: F) -> Result<FeatureId<F>, RenderError> {
        let phases = register(&mut feature, &self.device, &self.host, self.mode, &self.view_bindings.layout, &mut self.shaders)?;
        self.features.push(Box::new(feature));
        self.feature_phases.push(phases);
        Ok(FeatureId { index: (self.features.len() - 1) as u32, _kind: PhantomData })
    }

    /// The shader library, to add modules (a game's own materials or shared code) before the
    /// features that import them are added.
    pub fn shaders_mut(&mut self) -> &mut ShaderLibrary {
        &mut self.shaders
    }

    /// A feature, to read its state between frames.
    pub fn feature<F: RenderFeature>(&self, id: FeatureId<F>) -> Option<&F> {
        let f: &dyn std::any::Any = self.features.get(id.index as usize)?.as_ref();
        f.downcast_ref()
    }

    /// A feature, to change its settings between frames.
    pub fn feature_mut<F: RenderFeature>(&mut self, id: FeatureId<F>) -> Option<&mut F> {
        let f: &mut dyn std::any::Any = self.features.get_mut(id.index as usize)?.as_mut();
        f.downcast_mut()
    }

    /// Turns the graph's profiling mode on or off (one submission per pass, for per-pass GPU
    /// times; see [`Renderer::pass_times`]).
    pub fn set_profiling(&mut self, on: bool) {
        self.graph.set_profiling(on);
    }

    /// Per-pass GPU times that have come back from profiling mode (oldest first).
    pub fn pass_times(&mut self, out: &mut Vec<PassTime>) {
        self.graph.pass_times(out);
    }

    /// GPU time of frame `frame` in milliseconds, once it has come back (recent frames only).
    pub fn gpu_time(&self, frame: u64) -> Option<f64> {
        let &(_, number) = self.frame_submissions.iter().find(|(f, _)| *f == frame)?;
        self.device.submission_time(number).map(|t| t.gpu_ms)
    }

    /// The device's memory by pool.
    pub fn memory_report(&self) -> MemoryReport {
        self.device.memory_report()
    }

    /// Updates rejected since the last call, with reasons.
    pub fn take_update_errors(&mut self) -> Vec<String> {
        std::mem::take(&mut self.update_errors)
    }

    /// GPU validation errors since the last call. They are bugs (ours or a feature's).
    pub fn take_gpu_errors(&mut self) -> Vec<String> {
        std::mem::take(&mut self.gpu_errors)
    }

    /// Blocks until the GPU has finished every frame (tests, tools, shutdown).
    pub fn wait_idle(&mut self) -> Result<(), RenderError> {
        self.device.wait_idle().map_err(|e| RenderError::DeviceLost(e.to_string()))?;
        self.in_flight.clear();
        Ok(())
    }

    /// After device loss: moves to `device`, registers every feature again on it, and drops
    /// GPU state (graph pools, history). The CPU scene (spaces, views) is kept, so the next
    /// frame draws the same world.
    pub fn recover(&mut self, device: &Device) -> Result<(), RenderError> {
        self.device = device.clone();
        self.graph.set_device(device);
        self.in_flight.clear();
        self.frame_submissions.clear();
        for s in self.view_states.iter_mut().flatten() {
            s.temporal_index = 0;
            s.previous_view_projection = None;
            s.previous_frame_views.clear();
        }
        self.view_bindings = ViewBindings::new(device).map_err(gpu_error)?;
        self.shaders.clear_cache();
        for (f, phases) in self.features.iter_mut().zip(&mut self.feature_phases) {
            *phases = register(f.as_mut(), &self.device, &self.host, self.mode, &self.view_bindings.layout, &mut self.shaders)?;
        }
        Ok(())
    }

    /// Renders one frame: applies queued updates, poses spaces at `frame.time`, then runs every
    /// feature for every view and submits. The host presents surface targets afterwards.
    ///
    /// On an error nothing is submitted for this frame; the scene changes it applied stay.
    pub fn render(&mut self, frame: &FrameDesc) -> Result<FrameReport, RenderError> {
        let start = Instant::now();
        if let Some(why) = self.device.lost() {
            return Err(RenderError::DeviceLost(why));
        }
        let mut report = FrameReport { frame: self.frame + 1, views: frame.views.len() as u32, ..Default::default() };

        // Frames in flight: wait for the frame whose per-frame resources this one reuses.
        let t = Instant::now();
        while self.in_flight.len() >= self.frames_in_flight {
            if let Some(sub) = self.in_flight.pop_front() {
                self.device.wait(&sub).map_err(|e| RenderError::DeviceLost(e.to_string()))?;
            }
        }
        report.cpu.wait = ms(t);

        let t = Instant::now();
        report.update_errors = self.apply_updates();
        self.spaces.evaluate(frame.time.seconds());
        report.cpu.updates = ms(t);
        self.frame += 1;
        let info = FrameInfo { number: self.frame, time: frame.time, seed: frame.seed, mode: self.mode };

        let t = Instant::now();
        self.prepare_views(frame)?;
        self.view_bindings.fill(&self.device, &info, &self.view_infos).map_err(gpu_error)?;
        for f in &mut self.features {
            let mut ctx = PrepareContext {
                device: &self.device,
                frame: &info,
                views: &self.view_infos,
                spaces: &self.spaces,
                states: &self.view_states,
            };
            f.prepare(&mut ctx).map_err(|error| RenderError::Feature { feature: f.name(), error })?;
        }
        report.cpu.prepare = ms(t);

        let t = Instant::now();
        let mut fg = self.graph.begin();
        // The view and frame constants, before anything that reads them.
        let [views_buffer, frame_buffer] = self.view_bindings.buffers();
        let (views_res, frame_res) = (fg.import_buffer(views_buffer, Import::READ_WRITE), fg.import_buffer(frame_buffer, Import::READ_WRITE));
        fg.transfer_pass("render-core views", PassOwner(OWN_PASSES, 0))
            .buffer(views_res, BufferAccess::CopyDst)
            .buffer(frame_res, BufferAccess::CopyDst)
            .side_effects()
            .finish()?;
        // One import per distinct texture: views sharing a target share its resource.
        self.targets.clear();
        self.view_targets.clear();
        for (i, v) in frame.views.iter().enumerate() {
            let t = self.view_infos[i].target as usize;
            let res = if t < i { self.targets[t] } else { fg.import_texture(v.target.texture(), Import::TARGET) };
            self.targets.push(res);
            let (w, h) = self.view_infos[i].render_size;
            self.view_targets.push(ViewTargets {
                color: fg.create_texture(TextureInfo::d2("view color", w, h, ViewTargets::COLOR)),
                depth: fg.create_texture(TextureInfo::d2("view depth", w, h, ViewTargets::DEPTH)),
                motion: fg.create_texture(TextureInfo::d2("view motion", w, h, ViewTargets::MOTION)),
            });
        }
        for phase in Phase::ALL {
            for (i, f) in self.features.iter_mut().enumerate() {
                if self.feature_phases[i] & phase.bit() == 0 {
                    continue;
                }
                let ctx = BuildContext {
                    phase,
                    frame: &info,
                    views: &self.view_infos,
                    targets: &self.targets,
                    view_targets: &self.view_targets,
                    view_set: &self.view_bindings.set,
                    feature: i as u32,
                };
                f.build(&mut fg, &ctx).map_err(|error| RenderError::Feature { feature: f.name(), error })?;
            }
        }
        report.cpu.build = ms(t);

        let (submission, stats) = fg.execute(&Runner { features: &self.features, views: &self.view_bindings })?;
        report.cpu.compile = stats.compile_ms;
        report.cpu.record = stats.record_ms;
        report.passes = stats.passes;
        report.culled = stats.culled;
        report.submissions = stats.submissions;
        if let Some(sub) = submission {
            // In profiling mode the last submission times just one pass.
            if !self.graph.desc().profiling {
                self.frame_submissions.push_back((self.frame, sub.number));
            }
            if self.frame_submissions.len() > 16 {
                self.frame_submissions.pop_front();
            }
            self.in_flight.push_back(sub);
        }
        if !self.graph.desc().profiling {
            report.gpu = self.frame_submissions.iter().rev().find_map(|&(f, n)| self.device.submission_time(n).map(|t| (f, t.gpu_ms)));
        }

        // History: what this frame drew becomes the previous frame.
        for (i, v) in frame.views.iter().enumerate() {
            if let Some(s) = self.view_states.get_mut(v.view.index() as usize).and_then(Option::as_mut) {
                s.last_drawn = self.frame;
                let info = &self.view_infos[i];
                s.previous_view_projection = Some(info.view_projection);
                s.previous_camera_in_root = info.camera_in_root;
                s.previous_root_rotation = self.spaces.rotation_to_root(info.root).unwrap_or_default();
                s.previous_pre_exposure = self.view_infos[i].pre_exposure;
                s.previous_jitter = self.view_infos[i].jitter;
                if self.mode == Mode::Realtime {
                    s.temporal_index = s.temporal_index.wrapping_add(1);
                }
            }
        }

        let errors = self.device.take_errors();
        report.gpu_errors = errors.len() as u32;
        if errors.is_empty() && report.submissions > 0 {
            for feature in &mut self.features {
                feature.submitted(&info);
            }
        }
        if !errors.is_empty() && self.gpu_errors.len() < MAX_KEPT_ERRORS {
            self.gpu_errors.extend(errors.into_iter().take(MAX_KEPT_ERRORS - self.gpu_errors.len()));
        }
        report.cpu.total = ms(start);
        Ok(report)
    }

    /// Applies every queued update in order. Returns how many were rejected.
    fn apply_updates(&mut self) -> u32 {
        std::mem::swap(&mut *crate::lock(&self.queue.shared.updates), &mut self.applying);
        self.removed_spaces.clear();
        self.removed_views.clear();
        let mut rejected = 0;
        let mut reject = |errors: &mut Vec<String>, m: String| {
            rejected += 1;
            log::warn!("update rejected: {m}");
            if errors.len() < MAX_KEPT_ERRORS {
                errors.push(m);
            }
        };
        for u in self.applying.drain(..) {
            let r = match u {
                Update::CreateSpace(id, desc) => self.spaces.create(id, desc),
                Update::RemoveSpace(id) => self.spaces.remove(id).map(|()| self.removed_spaces.push(id)),
                Update::SetSpacePose(id, pose) => self.spaces.set_pose(id, pose),
                Update::SetSpaceMotion(id, motion) => self.spaces.set_motion(id, motion),
                Update::CreateView(id) => {
                    self.views.insert(id, ());
                    let i = id.index() as usize;
                    if self.view_states.len() <= i {
                        self.view_states.resize_with(i + 1, || None);
                    }
                    self.view_states[i] = Some(ViewState {
                        generation: id.generation(),
                        temporal_index: 0,
                        last_drawn: 0,
                        previous_view_projection: None,
                        previous_pre_exposure: 1.0,
                        previous_jitter: [0.0; 2],
                        previous_camera_in_root: DVec3::ZERO,
                        previous_root_rotation: DQuat::IDENTITY,
                        frame_views: Vec::new(),
                        previous_frame_views: Vec::new(),
                    });
                    Ok(())
                }
                Update::RemoveView(id) => {
                    if self.views.remove(id).is_some() {
                        self.view_states[id.index() as usize] = None;
                        self.graph.release_view(id.index());
                        self.removed_views.push(id);
                    } else {
                        reject(&mut self.update_errors, format!("remove_view: {id:?} does not exist"));
                    }
                    Ok(())
                }
                Update::ResetViewHistory(id) => {
                    match self.view_states.get_mut(id.index() as usize).and_then(Option::as_mut).filter(|s| s.generation == id.generation()) {
                        Some(s) => {
                            self.graph.invalidate_view(id.index());
                            s.temporal_index = 0;
                            s.previous_view_projection = None;
                            s.previous_frame_views.clear();
                        }
                        None => reject(&mut self.update_errors, format!("reset_view_history: {id:?} does not exist")),
                    }
                    Ok(())
                }
            };
            if let Err(e) = r {
                reject(&mut self.update_errors, e.to_string());
            }
        }
        self.queue.shared.spaces.flush_and_release(&self.removed_spaces);
        self.queue.shared.views.flush_and_release(&self.removed_views);
        rejected
    }

    fn prepare_views(&mut self, frame: &FrameDesc) -> Result<(), RenderError> {
        self.view_infos.clear();
        let space_slots = self.spaces.iter().map(|s| s.index() as usize + 1).max().unwrap_or(0);
        for (index, v) in frame.views.iter().enumerate() {
            let err = |message: String| RenderError::View { index, message };
            if frame.views[..index].iter().any(|o| o.view == v.view) {
                return Err(err(format!("{:?} appears twice in one frame", v.view)));
            }
            let state = self
                .view_states
                .get_mut(v.view.index() as usize)
                .and_then(Option::as_mut)
                .filter(|s| s.generation == v.view.generation())
                .ok_or_else(|| err(format!("{:?} does not exist (create it with UpdateQueue::create_view)", v.view)))?;
            let placement = v.camera.placement;
            let root = self.spaces.root(placement.space).ok_or_else(|| err(format!("camera space {:?} does not exist", placement.space)))?;
            let rotation = (self.spaces.rotation_to_root(placement.space).unwrap_or_default() * placement.rotation).normalize();
            let target_size = v.target.texture().size();
            let viewport = v.viewport.unwrap_or(Viewport::full(target_size));
            if viewport.width == 0
                || viewport.height == 0
                || viewport.x as u64 + viewport.width as u64 > target_size.0 as u64
                || viewport.y as u64 + viewport.height as u64 > target_size.1 as u64
            {
                return Err(err(format!("viewport {viewport:?} is empty or outside its {target_size:?} target")));
            }
            let size = (viewport.width, viewport.height);
            // The first earlier view with the same texture, or this one: its target number.
            let target = frame.views[..index].iter().position(|o| o.target.texture().same(v.target.texture())).unwrap_or(index) as u32;
            let view = Mat4::from_quat(rotation.conjugate().as_quat());
            let mut projection = v.camera.projection.matrix(size.0 as f32 / size.1.max(1) as f32);
            let has_history = self.mode == Mode::Realtime && state.last_drawn + 1 == self.frame && state.temporal_index > 0;
            let jitter_index = if has_history { state.temporal_index } else { 0 };
            let jitter = if self.temporal_jitter && self.mode == Mode::Realtime {
                crate::view::halton_jitter(jitter_index)
            } else {
                [0.0; 2]
            };
            if jitter != [0.0; 2] {
                projection.z_axis.x -= 2.0 * jitter[0] / size.0.max(1) as f32;
                projection.z_axis.y += 2.0 * jitter[1] / size.1.max(1) as f32;
            }
            let view_projection = projection * view;
            let camera_in_root = self.spaces.transform_point(placement.space, placement.position, root).map_err(|e| err(e.to_string()))?;
            // The raw previous matrix takes positions already converted into last frame's render
            // space (through the previous frame views) to last frame's clip. The reprojection
            // matrix instead starts in this frame's render space. A point at rest in the root is
            // p = R⁻¹·r + c now, so last frame it was at R'·(p − c') = R'R⁻¹·r + R'·(c − c')
            // in render space. Built in f64.
            let (previous_clip_from_render, reproject_clip_from_render) = match (has_history, state.previous_view_projection) {
                (true, Some(previous)) => {
                    let (r_now, r_prev) = (self.spaces.rotation_to_root(root).unwrap_or_default(), state.previous_root_rotation);
                    let a = r_prev * r_now.inverse();
                    let b = r_prev * (camera_in_root - state.previous_camera_in_root);
                    let render_to_previous = DMat4::from_rotation_translation(a, b).as_mat4();
                    (Some(previous), Some(previous * render_to_previous))
                }
                _ => (None, None),
            };

            // Frame views for every space of this world; last frame's become "previous".
            std::mem::swap(&mut state.frame_views, &mut state.previous_frame_views);
            if !has_history {
                state.previous_frame_views.clear();
            }
            state.frame_views.clear();
            state.frame_views.resize(space_slots, None);
            for space in self.spaces.iter() {
                if self.spaces.root(space) == Some(root)
                    && let Ok(fv) = self.spaces.frame_view(&placement, space)
                {
                    state.frame_views[space.index() as usize] = Some((space.generation(), fv));
                }
            }
            if !has_history {
                // Nothing per view carries over: graph history and persistent state too.
                state.temporal_index = 0;
                self.graph.invalidate_view(v.view.index());
            }
            self.view_infos.push(ViewInfo {
                id: v.view,
                index: index as u32,
                camera: v.camera,
                pre_exposure: v.camera.pre_exposure(),
                previous_pre_exposure: if has_history { state.previous_pre_exposure } else { v.camera.pre_exposure() },
                root,
                rotation,
                view,
                projection,
                view_projection,
                previous_clip_from_render,
                reproject_clip_from_render,
                camera_in_root,
                size,
                render_size: size,
                viewport,
                target_size,
                target,
                format: v.target.texture().format(),
                layers: v.layers,
                temporal_index: state.temporal_index,
                jitter,
                previous_jitter: if has_history { state.previous_jitter } else { jitter },
            });
        }
        Ok(())
    }
}

/// Registers a feature and returns the phases it builds in; a feature declaring none is an
/// error (it would never run).
fn register(
    feature: &mut dyn RenderFeature,
    device: &Device,
    host: &HostServices,
    mode: Mode,
    view_layout: &BindingLayout,
    shaders: &mut ShaderLibrary,
) -> Result<u16, RenderError> {
    let mut ctx = RegisterContext { device, host, mode, view_layout, shaders, phases: 0 };
    feature.register(&mut ctx).map_err(|error| RenderError::Feature { feature: feature.name(), error })?;
    if ctx.phases == 0 {
        return Err(RenderError::Feature { feature: feature.name(), error: "register declared no phases (RegisterContext::build_in)".into() });
    }
    Ok(ctx.phases)
}

/// A `gpu` error in the renderer's own work: device loss, or a failure creating its objects.
fn gpu_error(e: gpu::Error) -> RenderError {
    match e {
        gpu::Error::DeviceLost(why) => RenderError::DeviceLost(why),
        other => RenderError::Gpu(other),
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}
