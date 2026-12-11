//! The GPU formats of `cull.wesl`, and the frustum planes of a clip matrix.

use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec4, Mat4};
use render_core::precision::{FrameView, GpuPos};

/// `CullItem::flags`: the item casts shadows (shadow cull views skip items without it).
pub const ITEM_CASTS_SHADOWS: u32 = 1;

/// `CullView::flags`: a shadow view.
pub const VIEW_SHADOW: u32 = 1;

/// A bounding sphere in a frame, and what to draw if it is visible (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CullItem {
    /// The sphere's centre in its frame.
    pub center: GpuPos,
    /// Its radius, metres.
    pub radius: f32,
    /// Index into the frame table's columns (the feature's frames).
    pub frame: u32,
    /// The batch (draw) it belongs to.
    pub batch: u32,
    /// The feature's own index, written to the visible list (an instance, a patch).
    pub payload: u32,
    /// [`ITEM_CASTS_SHADOWS`].
    pub flags: u32,
    /// Its index within its batch. A batch's items have slots exactly `0..capacity` (each
    /// once): deterministic mode writes every slot and keeps lists in this order.
    pub slot: u32,
}

/// `FrameEntry::flags`: `previous` is bit-identical to `current` (either because nothing that
/// forms the frame view changed, or because there is no history and it is the fallback copy).
/// Motion-vector consumers use this to preserve exact zero motion; culling does not.
pub const FRAME_PREVIOUS_EQUALS_CURRENT: u32 = 1;

/// One (cull view, frame) entry: this frame's and last frame's `FrameView` (176 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FrameEntry {
    /// Brings positions in the frame to the cull view's render space this frame.
    pub current: FrameView,
    /// The same last frame (motion vectors); `current` without history.
    pub previous: FrameView,
    /// 0 when the frame is not in the view's world: its items are culled.
    pub valid: u32,
    /// [`FRAME_PREVIOUS_EQUALS_CURRENT`].
    pub flags: u32,
    /// Padding.
    pub pad: [u32; 2],
}

/// Strict bitwise equality of the fields motion shaders read. Padding is irrelevant; the sign
/// of zero in the axes is not (`-0.0` and `+0.0` are different input bits here).
fn frame_view_bits_eq(a: &FrameView, b: &FrameView) -> bool {
    a.origin_hi == b.origin_hi
        && a.origin_lo == b.origin_lo
        && a.axes
            .iter()
            .zip(&b.axes)
            .all(|(ac, bc)| ac.iter().zip(bc).all(|(x, y)| x.to_bits() == y.to_bits()))
}

impl FrameEntry {
    /// An entry from the renderer's frame views (`None`: the frame isn't in the view's world).
    pub fn new(current: Option<FrameView>, previous: Option<FrameView>) -> Self {
        match current {
            Some(c) => {
                let previous = previous.unwrap_or(c);
                let flags = if frame_view_bits_eq(&c, &previous) {
                    FRAME_PREVIOUS_EQUALS_CURRENT
                } else {
                    0
                };
                FrameEntry {
                    current: c,
                    previous,
                    valid: 1,
                    flags,
                    pad: [0; 2],
                }
            }
            None => FrameEntry::default(),
        }
    }
}

/// A view to cull against (240 bytes): a camera view or one shadow cascade.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CullView {
    /// Render space → clip space (reversed-Z).
    pub clip_from_render: [[f32; 4]; 4],
    /// Last frame's render space → last frame's clip space, for positions converted through
    /// `FrameEntry::previous`. Equal to `clip_from_render` without history or when unused.
    pub previous_clip_from_render: [[f32; 4]; 4],
    /// From [`frustum_planes`].
    pub planes: [[f32; 4]; 6],
    /// The camera view whose render space this is: the frame table's row.
    pub view: u32,
    /// [`VIEW_SHADOW`].
    pub flags: u32,
    /// Occlusion participant index: an index into `CullOcclusion::pyramids`, or −1. Shadow
    /// views always use −1 and never occlude. When occlusion is supplied every camera view of
    /// the frame participates, so the indices are dense and double as the visibility-bit rows.
    pub hiz: i32,
    /// Padding.
    pub pad: u32,
}

impl CullView {
    /// A camera view: culls with `clip_from_render`, converts with view `view`'s frames.
    pub fn camera(view: u32, clip_from_render: Mat4) -> Self {
        CullView {
            clip_from_render: clip_from_render.to_cols_array_2d(),
            previous_clip_from_render: clip_from_render.to_cols_array_2d(),
            planes: frustum_planes(clip_from_render),
            view,
            flags: 0,
            hiz: -1,
            pad: 0,
        }
    }

    /// Marks this camera view as occlusion participant `hiz` and supplies last frame's raw
    /// render → clip matrix. `previous_clip_from_render` must be the matrix used when last
    /// frame's pyramid was rendered; positions are brought into last frame's render space by
    /// `FrameEntry::previous`, so camera and reference-frame motion reproject exactly.
    pub fn with_occlusion(mut self, hiz: u32, previous_clip_from_render: Mat4) -> Self {
        self.hiz = hiz as i32;
        self.previous_clip_from_render = previous_clip_from_render.to_cols_array_2d();
        self
    }

    /// A shadow view (a cascade) of camera view `view`: only shadow casters survive.
    pub fn shadow(view: u32, clip_from_render: Mat4) -> Self {
        CullView {
            flags: VIEW_SHADOW,
            ..CullView::camera(view, clip_from_render)
        }
    }
}

/// One indexed draw and how many items may land in it (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Batch {
    /// Indices per instance.
    pub index_count: u32,
    /// First index in the index buffer.
    pub first_index: u32,
    /// Added to each index.
    pub base_vertex: i32,
    /// Items in the batch: the most that can be visible.
    pub capacity: u32,
    /// Filled by the culler: the sum of earlier batches' capacities.
    pub base: u32,
    /// Padding.
    pub pad: [u32; 3],
}

const _: () = assert!(std::mem::size_of::<CullItem>() == 48);
const _: () = assert!(std::mem::size_of::<FrameEntry>() == 176);
const _: () = assert!(std::mem::size_of::<CullView>() == 240);
const _: () = assert!(std::mem::size_of::<Batch>() == 32);

/// The inside half-spaces of a reversed-Z clip matrix, `dot(n, p) + w ≥ 0` with unit `n`,
/// computed in f64: left, right, bottom, top, near, far. A plane with no direction (the far
/// plane of an infinite projection) comes back as zero and is skipped by the shader.
pub fn frustum_planes(clip_from_render: Mat4) -> [[f32; 4]; 6] {
    let m = DMat4::from_cols_array(&clip_from_render.to_cols_array().map(f64::from));
    let row = |i: usize| DVec4::new(m.x_axis[i], m.y_axis[i], m.z_axis[i], m.w_axis[i]);
    let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
    // Clip: −w ≤ x ≤ w, −w ≤ y ≤ w, 0 ≤ z ≤ w (z = w at the near plane in reversed-Z).
    let raw = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 - r2, r2];
    raw.map(|p| {
        let n = p.truncate().length();
        // A direction-free plane (|n| ≈ 0 against its offset) can't cull anything.
        if n <= 1e-12 * p.w.abs().max(1.0) {
            [0.0; 4]
        } else {
            (p / n).as_vec4().to_array()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Vec3, Vec4};

    /// Reversed-Z orthographic box: x, y in ±half, z from 0 (clip 1) to −depth (clip 0).
    pub(crate) fn ortho(half_x: f32, half_y: f32, depth: f32) -> Mat4 {
        Mat4::from_cols(
            Vec4::new(1.0 / half_x, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0 / half_y, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.0 / depth, 0.0),
            Vec4::new(0.0, 0.0, 1.0, 1.0),
        )
    }

    #[test]
    fn planes_of_an_infinite_reversed_z_perspective() {
        let proj = render_core::reversed_infinite_perspective(1.0, 1.5, 0.1);
        let p = frustum_planes(proj);
        assert_eq!(
            p[5], [0.0; 4],
            "the far plane of an infinite projection is skipped"
        );
        // The near plane: z = −0.1 in view space, inside toward −z.
        let near = Vec3::from_slice(&p[4][..3]);
        assert!(
            (near - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-6 && (p[4][3] + 0.1).abs() < 1e-6,
            "{:?}",
            p[4]
        );
        // A point straight ahead is inside every plane; one behind is outside the near plane.
        let inside = |q: Vec3| {
            p.iter()
                .all(|pl| Vec3::from_slice(&pl[..3]).dot(q) + pl[3] >= 0.0)
        };
        assert!(inside(Vec3::new(0.0, 0.0, -5.0)));
        assert!(!inside(Vec3::new(0.0, 0.0, 5.0)));
        assert!(!inside(Vec3::new(100.0, 0.0, -5.0)));
    }

    #[test]
    fn planes_of_an_orthographic_cascade() {
        let proj = ortho(10.0, 5.0, 100.0);
        let p = frustum_planes(proj);
        assert!(
            p.iter().all(|pl| pl != &[0.0; 4]),
            "an orthographic box has six planes"
        );
        let inside = |q: Vec3| {
            p.iter()
                .all(|pl| Vec3::from_slice(&pl[..3]).dot(q) + pl[3] >= -1e-5)
        };
        assert!(inside(Vec3::new(9.9, 4.9, -50.0)));
        assert!(!inside(Vec3::new(0.0, 0.0, -101.0)));
        assert!(!inside(Vec3::new(0.0, 0.0, 0.5)));
        assert!(!inside(Vec3::new(10.5, 0.0, -50.0)));
    }
}
