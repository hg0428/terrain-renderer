//! Views: cameras, projections, targets, and what features see of them (decision 0005 §4).

use glam::{DQuat, DVec3, Mat4, Vec4};
use graph::Scope;
use gpu::{Format, SurfaceFrame, Texture};

use crate::handle::Id;
use crate::space::{Placement, SpaceId};

/// Marker for view handles.
#[derive(Debug)]
pub enum View {}

/// A view's handle. Views persist between frames: history, the temporal index and the previous
/// camera are kept per view.
pub type ViewId = Id<View>;

/// How a camera projects. Clip depth is reversed (1 near, 0 far) and the far plane is at
/// infinity (decision 0004).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Projection {
    /// Perspective.
    Perspective {
        /// Vertical field of view, radians.
        fov_y: f32,
        /// Distance to the near plane, metres. Depth precision is relative to it: keep it as
        /// large as the scene allows.
        near: f32,
    },
}

impl Projection {
    /// The projection matrix for a target with this aspect ratio (width / height).
    pub fn matrix(&self, aspect: f32) -> Mat4 {
        match *self {
            Projection::Perspective { fov_y, near } => reversed_infinite_perspective(fov_y, aspect, near),
        }
    }
}

/// Right-handed perspective with reversed depth and no far plane: depth 1 at `near`, tending
/// to 0 at infinity. Clip depth range is [0, 1]. The camera looks along −z.
pub fn reversed_infinite_perspective(fov_y: f32, aspect: f32, near: f32) -> Mat4 {
    let f = 1.0 / (0.5 * fov_y).tan();
    Mat4::from_cols(Vec4::new(f / aspect, 0.0, 0.0, 0.0), Vec4::new(0.0, f, 0.0, 0.0), Vec4::new(0.0, 0.0, 0.0, -1.0), Vec4::new(0.0, 0.0, near, 0.0))
}

/// A camera: where it is, which way it looks (−z of its placement's rotation), and how it
/// projects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// Position and orientation, in a space.
    pub placement: Placement,
    /// Projection.
    pub projection: Projection,
    /// Exposure value at ISO 100 (decision 0008 §5): about 15 in full sun, 10 overcast, 0 under
    /// a full moon. Auto-exposure, when installed, adjusts relative to this in post.
    pub ev100: f32,
}

impl Camera {
    /// What every pass writing the view's colour multiplies radiance by, so half floats hold
    /// starlight and sunlit snow alike: `1 / (1.2 · 2^EV100)` (saturation-based sensitivity, as
    /// Bevy and Frostbite).
    pub fn pre_exposure(&self) -> f32 {
        1.0 / (1.2 * 2f32.powf(self.ev100))
    }
}

/// Where a view's pixels go. The host owns it and presents surfaces itself.
#[derive(Clone, Copy, Debug)]
pub enum Target<'a> {
    /// A texture the host created (offscreen, a sensor output). Needs `RENDER_TARGET`.
    Texture(&'a Texture),
    /// A swapchain frame the host acquired.
    Surface(&'a SurfaceFrame),
}

impl Target<'_> {
    /// The texture behind the target.
    pub fn texture(&self) -> &Texture {
        match self {
            Target::Texture(t) => t,
            Target::Surface(s) => s.texture(),
        }
    }
}

/// One view of one frame.
#[derive(Clone, Copy, Debug)]
pub struct ViewDesc<'a> {
    /// Which view (persistent state lives here).
    pub view: ViewId,
    /// The camera; its placement's space also says which world is drawn.
    pub camera: Camera,
    /// Where the pixels go.
    pub target: Target<'a>,
    /// The part of the target it covers, in pixels; `None` for all of it. Several views may
    /// share one target (split screen, picture in picture, a sensor atlas).
    pub viewport: Option<Viewport>,
    /// Which layers it shows (a bit mask; features decide what their layers are).
    pub layers: u32,
}

/// A rectangle of a target, in pixels from the top-left corner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Viewport {
    /// Left edge.
    pub x: u32,
    /// Top edge.
    pub y: u32,
    /// Width (at least 1).
    pub width: u32,
    /// Height (at least 1).
    pub height: u32,
}

impl Viewport {
    /// All of a target of `size`.
    pub fn full(size: (u32, u32)) -> Self {
        Viewport { x: 0, y: 0, width: size.0, height: size.1 }
    }

    /// Whether it covers all of a target of `size`.
    pub fn covers(&self, size: (u32, u32)) -> bool {
        *self == Viewport::full(size)
    }
}

/// What features see of a view this frame.
#[derive(Clone, Copy, Debug)]
pub struct ViewInfo {
    /// The view.
    pub id: ViewId,
    /// Its position in this frame's view list.
    pub index: u32,
    /// The camera, as given.
    pub camera: Camera,
    /// `camera.pre_exposure()`.
    pub pre_exposure: f32,
    /// Last frame's pre-exposure, for rescaling histories (equal to `pre_exposure` without
    /// history).
    pub previous_pre_exposure: f32,
    /// The world's root space. Render axes are the world frame its pose is expressed in.
    pub root: SpaceId,
    /// Rotation from the camera's axes to render axes.
    pub rotation: DQuat,
    /// Render space (camera at the origin, world-frame axes) to view space.
    pub view: Mat4,
    /// View space to clip space, for the viewport's aspect ratio.
    pub projection: Mat4,
    /// `projection · view`.
    pub view_projection: Mat4,
    /// Last frame's raw render space → clip matrix (last frame's `view_projection`). Vertex
    /// shaders use it with positions converted through last frame's frame views
    /// (`PrepareContext::previous_frame_view`), which are in last frame's render space, to
    /// produce motion vectors. `None` without history (first frame, cut, skipped frame,
    /// deterministic mode).
    pub previous_clip_from_render: Option<Mat4>,
    /// Maps a point in **this** frame's render space to last frame's clip space, for points at
    /// rest in the world's root: reprojection of static geometry by screen-space passes. It
    /// includes the camera's movement (render space moves with the camera) and the root's own
    /// rotation. `None` under the same conditions as `previous_clip_from_render`.
    pub reproject_clip_from_render: Option<Mat4>,
    /// The camera's position in the root space (f64; for CPU work such as cascade snapping).
    pub camera_in_root: DVec3,
    /// The view's output size in pixels: its viewport's. The projection's aspect comes from it.
    pub size: (u32, u32),
    /// The size it is rendered at: the view targets' size, and what per-view textures (depth,
    /// history) use. Equal to `size` until dynamic resolution; upscaling maps it to `size`.
    pub render_size: (u32, u32),
    /// Where the view lands in its target.
    pub viewport: Viewport,
    /// The whole target's size.
    pub target_size: (u32, u32),
    /// Which texture it draws into, as the index of the first view this frame that draws into
    /// the same one (its own index if none earlier). Views sharing a target get the same
    /// graph resource in `BuildContext::targets`, so a later view's `Attach::Keep` keeps what
    /// an earlier one drew.
    pub target: u32,
    /// Target format.
    pub format: Format,
    /// Layers shown.
    pub layers: u32,
    /// Frames this view has been drawn, counting from 0; restarts after a cut. Zero in
    /// deterministic mode (decision 0007 §2).
    pub temporal_index: u32,
    /// Sub-pixel projection jitter this frame, in pixels (`[-0.5, 0.5)`). Zero when disabled.
    pub jitter: [f32; 2],
    /// Sub-pixel projection jitter last frame, in pixels. Equal to `jitter` without history.
    pub previous_jitter: [f32; 2],
}

/// 16-sample Halton(2, 3) sub-pixel jitter centered in `[-0.5, 0.5)` pixels.
pub fn halton_jitter(temporal_index: u32) -> [f32; 2] {
    fn halton(mut i: u32, base: u32) -> f32 {
        let mut f = 1.0_f32;
        let mut r = 0.0_f32;
        let inv = 1.0 / base as f32;
        while i > 0 {
            f *= inv;
            r += f * (i % base) as f32;
            i /= base;
        }
        r
    }
    let sample = (temporal_index % 16) + 1;
    [halton(sample, 2) - 0.5, halton(sample, 3) - 0.5]
}

impl ViewInfo {
    /// The graph scope for this view's persistent and history resources. Use it for anything
    /// kept per view: the renderer invalidates it on cuts, in deterministic mode and when the
    /// view's slot is reused, and frees it when the view is removed.
    pub fn scope(&self) -> Scope {
        Scope::View(self.id.index())
    }
}
