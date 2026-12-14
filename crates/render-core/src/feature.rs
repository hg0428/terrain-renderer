//! Render features: the one way to add rendering (decision 0005 §5).

use std::any::Any;

use determinism::{Seed, SimTime};
use gpu::{BindingLayout, BindingSet, Device, Format};
use graph::{FrameGraph, PassContext, PassOwner, TextureRes};
use host::HostServices;
use precision::FrameView;

use crate::renderer::{Mode, ViewState};
use crate::space::{SpaceId, Spaces};
use crate::view::ViewInfo;

/// What a feature returns on failure. The renderer adds the feature's name.
pub type FeatureError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// A stage of the frame (decision 0008 §6, system.md §3.2). Features build per phase, phases
/// in this order, features in the order they were added inside a phase. Passes are recorded in
/// the order they were declared, so a feature in a later phase sees what earlier ones wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
#[repr(u8)]
pub enum Phase {
    /// GPU scene updates and generation: dirty ranges, GPU refiners.
    Upload,
    /// Visibility: culling, LOD selection, indirect arguments.
    Cull,
    /// Shadow maps.
    Shadows,
    /// Opaque depth prepass.
    Prepass,
    /// Shadow pages this frame's depth asks for: marking, allocation and drawing of virtual
    /// shadow map pages, after the prepass and before anything samples them.
    ShadowPages,
    /// Depth-only screen-space helpers (GTAO, screen-space shadows) after depth prepass
    /// and before opaque shading (foundations §2 pass #7).
    DepthHelpers,
    /// Opaque geometry: depth, visibility, and (forward path) shading into the view's colour.
    Opaque,
    /// Material resolve from a visibility buffer.
    Resolve,
    /// Deferred or screen-space lighting.
    Lighting,
    /// Subsurface diffusion.
    Subsurface,
    /// Sky, atmosphere, aerial perspective, volumetrics.
    Sky,
    /// Transparent surfaces and particles.
    Transparent,
    /// HDR post-processing on the view's colour (bloom, exposure, TAA).
    Post,
    /// Writes host targets: tonemapping, upscaling, sensor encodings.
    Output,
    /// Drawn over the output: debug views, UI composited by the renderer.
    Overlay,
}

impl Phase {
    /// Every phase, in frame order.
    pub const ALL: [Phase; 15] = [
        Phase::Upload,
        Phase::Cull,
        Phase::Shadows,
        Phase::Prepass,
        Phase::ShadowPages,
        Phase::DepthHelpers,
        Phase::Opaque,
        Phase::Resolve,
        Phase::Lighting,
        Phase::Subsurface,
        Phase::Sky,
        Phase::Transparent,
        Phase::Post,
        Phase::Output,
        Phase::Overlay,
    ];

    pub(crate) fn bit(self) -> u16 {
        1 << self as u8
    }
}

/// Maximum simultaneous views carried by [`IndirectOcclusion`].
pub const MAX_OCCLUSION_VIEWS: usize = 8;

/// Full-resolution screen-space indirect ambient occlusion (`R8Unorm`, 1 = unoccluded)
/// published on the frame-graph blackboard in [`Phase::DepthHelpers`] for opaque passes
/// to attenuate indirect (environment + bounce) light only — never direct sunlight.
#[derive(Clone, Copy, Debug, Default)]
pub struct IndirectOcclusion {
    /// Per-view full-resolution `R8Unorm` indirect occlusion textures, indexed by view order.
    pub views: [Option<TextureRes>; MAX_OCCLUSION_VIEWS],
}

impl IndirectOcclusion {
    /// Returns the indirect occlusion texture for `view`, if one was published this frame.
    pub fn for_view(&self, view: u32) -> Option<TextureRes> {
        self.views.get(view as usize).copied().flatten()
    }
}

/// A piece of rendering: terrain, atmosphere, post, a sensor output, a game's own effect.
///
/// Features prepare in the order they were added, every frame, then build phase by phase
/// ([`Phase`]). Built-in features get no private access: everything here is what any game's
/// feature gets.
pub trait RenderFeature: Any + Send + Sync {
    /// For errors, logs and tools.
    fn name(&self) -> &'static str;

    /// Create pipelines, buffers and state that persists, and declare the phases it builds in
    /// ([`RegisterContext::build_in`]). Called when the feature is added, and again with a new
    /// device after device loss: drop the old device's objects and keep nothing that can't be
    /// rebuilt here. Pipelines are created here only, never per frame.
    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError>;

    /// CPU work for this frame: read the views and spaces, write GPU buffers. Does nothing
    /// by default.
    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), FeatureError> {
        let _ = ctx;
        Ok(())
    }

    /// Declare this phase's resources and passes (`ctx.phase`). Called once per frame for each
    /// phase the feature registered for. Keep the handles you need in `execute`, or put them on
    /// the graph's blackboard for other features.
    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError>;

    /// Record pass `pass` (the number given to [`BuildContext::owner`]).
    fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError>;

    /// Commits CPU bookkeeping for a frame whose commands were submitted without a reported GPU
    /// error. Later frames on the graphics queue can consume its uploads. This does not wait for
    /// completion. There is no callback if a pass failed during preparation, building or recording.
    fn submitted(&mut self, frame: &FrameInfo) {
        let _ = frame;
    }
}

/// What `register` gets.
#[derive(Debug)]
pub struct RegisterContext<'a> {
    /// The device to create objects on.
    pub device: &'a Device,
    /// The host's services.
    pub host: &'a HostServices,
    /// The renderer's mode.
    pub mode: Mode,
    /// The view and frame constants' layout (`gpu_view`): list it first in a pipeline's sets
    /// so it binds as group 1.
    pub view_layout: &'a BindingLayout,
    /// Shader modules and compiled shaders. Add the feature's modules here, then make shaders.
    pub shaders: &'a mut crate::ShaderLibrary,
    pub(crate) phases: u16,
}

impl RegisterContext<'_> {
    /// The phases this feature builds in. At least one is required.
    pub fn build_in(&mut self, phases: &[Phase]) {
        for p in phases {
            self.phases |= p.bit();
        }
    }
}

/// The frame being rendered.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameInfo {
    /// Frame number, from 1.
    pub number: u64,
    /// Simulation time of the frame (decision 0007 §1). Shaders get phases and offsets, never
    /// this absolute time.
    pub time: SimTime,
    /// The frame's seed (decision 0007 §2).
    pub seed: Seed,
    /// The renderer's mode.
    pub mode: Mode,
}

/// What `prepare` gets.
pub struct PrepareContext<'a> {
    /// The device, for buffer writes.
    pub device: &'a Device,
    /// The frame.
    pub frame: &'a FrameInfo,
    /// This frame's views.
    pub views: &'a [ViewInfo],
    /// Every space, posed at the frame's time.
    pub spaces: &'a Spaces,
    pub(crate) states: &'a [Option<ViewState>],
}

impl std::fmt::Debug for PrepareContext<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrepareContext").field("frame", &self.frame).field("views", &self.views.len()).finish_non_exhaustive()
    }
}

impl PrepareContext<'_> {
    /// The [`FrameView`] that brings positions stored in `space` to render space for view
    /// `view` (an index into `views`). `None` if the space isn't in the view's world or a
    /// position is out of the fixed-point range there.
    pub fn frame_view(&self, view: usize, space: SpaceId) -> Option<FrameView> {
        self.state(view)?.frame_views.get(space.index() as usize).copied().flatten().filter(|(g, _)| *g == space.generation()).map(|(_, f)| f)
    }

    /// The same for the previous frame (motion vectors): `None` when there is no previous
    /// frame for this view or the space didn't exist then.
    pub fn previous_frame_view(&self, view: usize, space: SpaceId) -> Option<FrameView> {
        self.state(view)?.previous_frame_views.get(space.index() as usize).copied().flatten().filter(|(g, _)| *g == space.generation()).map(|(_, f)| f)
    }

    fn state(&self, view: usize) -> Option<&ViewState> {
        let id = self.views.get(view)?.id;
        self.states.get(id.index() as usize)?.as_ref().filter(|s| s.generation == id.generation())
    }
}

/// A view's standard graph textures (decision 0008 §5), at its render size. Transient: a
/// target no live pass touches costs nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewTargets {
    /// `Rgba16Float`: linear radiance × the view's pre-exposure.
    pub color: TextureRes,
    /// `Depth32Float`, reversed-Z with an infinite far plane.
    pub depth: TextureRes,
    /// `Rg16Float`: screen motion in pixels toward last frame's position; zero without history.
    pub motion: TextureRes,
}

impl ViewTargets {
    /// The format of [`ViewTargets::color`].
    pub const COLOR: Format = Format::Rgba16Float;
    /// The format of [`ViewTargets::depth`].
    pub const DEPTH: Format = Format::Depth32Float;
    /// The format of [`ViewTargets::motion`].
    pub const MOTION: Format = Format::Rg16Float;
}

/// What `build` gets.
#[derive(Debug)]
pub struct BuildContext<'a> {
    /// The phase being built.
    pub phase: Phase,
    /// The frame.
    pub frame: &'a FrameInfo,
    /// This frame's views.
    pub views: &'a [ViewInfo],
    /// Each view's target, imported into the graph (same order as `views`). Imported once per
    /// texture: views sharing a target have the same resource. A view whose viewport doesn't
    /// cover its target must keep (`Attach::Keep`) and draw inside its viewport; its contents
    /// start undefined (cleared to zero) for the first writer. Per-view persistent and history
    /// resources use `ViewInfo::scope()`.
    pub targets: &'a [TextureRes],
    /// Each view's HDR colour, depth and motion (same order as `views`). Only `Output`-phase
    /// features should write `targets`; everything else draws here.
    pub view_targets: &'a [ViewTargets],
    /// This frame's view and frame constants, for group 1 (`gpu_view`). Keep a clone for
    /// `execute`: it can change between frames.
    pub view_set: &'a BindingSet,
    pub(crate) feature: u32,
}

impl BuildContext<'_> {
    /// The owner for this feature's pass number `pass`: the renderer calls the feature's
    /// `execute(pass, …)` for it.
    pub fn owner(&self, pass: u32) -> PassOwner {
        PassOwner(self.feature, pass)
    }
}
