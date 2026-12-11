//! Exact positions for the GPU ([decision 0004](../../docs/decisions/0004-precision.md)).
//!
//! The API takes f64 world positions. The GPU stores them as [`GpuPos`], a 64-bit fixed-point
//! number per axis (1.9 µm steps, ±58.8 AU), and turns them into f32 render-space positions
//! (world-aligned axes, camera at the origin) itself, once per vertex or instance, with one
//! [`FrameView`] per (view, reference frame). The difference is exact in integers, and the only
//! rounding is the final conversion to f32, so precision is the best f32 can hold near the
//! camera, at any distance from the world origin, and no shader sees absolute coordinates.
//!
//! - [`GpuPos`]: construction with range checks, and CPU mirrors of every shader function.
//! - [`Pose`] and [`FrameView`]: reference frames (world, or body-fixed and rotating) and the
//!   per-view data that brings positions stored in them to render space.
//! - [`WGSL`]: the shader library. Append it after your own source.
//! - Integer local offsets ([`GpuPos::local_offset`]): vertices at 12 bytes that stay
//!   bit-identical across neighbouring chunks.
//!
//! Level 0: no GPU dependency. The GPU conformance tests live in `tools/conformance`.
//!
//! ```
//! use glam::{DQuat, DVec3};
//! use precision::{FrameView, GpuPos, Pose};
//!
//! // A planet 1 AU from the world origin, spinning once a day.
//! let earth = Pose::spin(DVec3::new(1.496e11, 0.0, 0.0), DQuat::IDENTITY, 7.292e-5, 0.0, 3600.0);
//! // A rock on its surface, stored body-fixed, and a camera 2 m above it.
//! let rock = GpuPos::from_f64(DVec3::new(6.371e6, 0.0, 0.0))?;
//! let camera = earth.to_world(DVec3::new(6.371e6 + 2.0, 0.0, 0.0));
//! let view = FrameView::new(camera, &earth)?;
//! // In render space the rock is 2 m from the camera. The camera went through f64 world
//! // coordinates, whose spacing at 1 AU (30 µm) is the error here, not GpuPos.
//! let r = view.to_render(rock);
//! assert!((r.length() - 2.0).abs() < 1e-4);
//! # Ok::<(), precision::PrecisionError>(())
//! ```

mod frame;
mod pos;

pub use frame::{FrameView, Pose};
pub use pos::{local_unit, shift_for_extent, GpuPos, LIMIT, LIMIT_FIXED, NEAR, RESOLUTION, RESOLUTION_LOG2, UNIT, UNIT_LOG2};

/// The WGSL library: the `GpuPos`, `Fixed3` and `FrameView` structs and the functions
/// `gpu_pos`, `frame_origin`, `fixed3_sub`, `fixed3_add_local`, `fixed3_cell`,
/// `fixed3_periodic`, `frame_dir_to_render` and `frame_to_render`, plus `PRECISION_*`
/// constants.
///
/// Append it after your own source (`format!("{src}\n{}", precision::WGSL)`): WGSL
/// declarations are order-independent, and line numbers in errors from your code stay yours.
/// Mark clip-space position outputs `@invariant` so depth prepasses and later passes agree.
pub const WGSL: &str = include_str!("precision.wgsl");

/// Why a position could not be represented.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PrecisionError {
    /// NaN or infinite input.
    NotFinite { axis: usize, value: f64 },
    /// Beyond ±[`LIMIT`] from the world origin: rebase the world origin.
    OutOfRange { axis: usize, value: f64 },
    /// A local offset does not fit in an i32 at this shift: use a larger shift or a nearer
    /// chunk origin.
    LocalOutOfRange { axis: usize, shift: u32 },
    /// A chunk origin is not on the grid of its local unit ([`GpuPos::align`]).
    Misaligned { shift: u32 },
}

impl std::fmt::Display for PrecisionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const AXES: [char; 3] = ['x', 'y', 'z'];
        match *self {
            PrecisionError::NotFinite { axis, value } => write!(f, "{} is {value}, not a finite number", AXES[axis]),
            PrecisionError::OutOfRange { axis, value } => {
                write!(f, "{} = {value:e} m is beyond ±{LIMIT:e} m from the world origin; rebase the origin", AXES[axis])
            }
            PrecisionError::LocalOutOfRange { axis, shift } => {
                write!(f, "the {} offset does not fit in an i32 at shift {shift} (±{:e} m)", AXES[axis], 2_147_483_648.0 * local_unit(shift))
            }
            PrecisionError::Misaligned { shift } => write!(f, "chunk origin is not aligned to its local unit (shift {shift}); use GpuPos::align"),
        }
    }
}

impl std::error::Error for PrecisionError {}

#[cfg(test)]
mod tests;
