//! Reference frames and the per-view data that brings positions in them to render space.

use std::f64::consts::TAU;

use bytemuck::{Pod, Zeroable};
use glam::{DMat3, DQuat, DVec3, Vec3};

use crate::{GpuPos, PrecisionError};

/// Where a reference frame is, in world space (f64). A point `local` in the frame is at
/// `position + rotation · local` in the world.
///
/// The world frame is [`Pose::WORLD`]. A body-fixed frame (terrain, surface instances) moves
/// and rotates with its body; the host gives its pose at the frame's time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub position: DVec3,
    pub rotation: DQuat,
}

impl Pose {
    pub const WORLD: Pose = Pose { position: DVec3::ZERO, rotation: DQuat::IDENTITY };

    pub fn new(position: DVec3, rotation: DQuat) -> Self {
        Pose { position, rotation }
    }

    /// A body spinning uniformly about its own +z axis at `rate` rad/s, with angle `phase` at
    /// t = 0. `pole` orients the body at angle 0 (its +z is the spin axis, its +x the prime
    /// meridian). The angle is reduced modulo 2π in f64 before the rotation is formed, so
    /// precision does not decay with time.
    pub fn spin(position: DVec3, pole: DQuat, rate: f64, phase: f64, t: f64) -> Self {
        let angle = (phase + rate * t).rem_euclid(TAU);
        Pose { position, rotation: pole * DQuat::from_rotation_z(angle) }
    }

    /// World position of a point given in this frame.
    pub fn to_world(&self, local: DVec3) -> DVec3 {
        self.position + self.rotation * local
    }

    /// This frame's coordinates of a world position.
    pub fn to_local(&self, world: DVec3) -> DVec3 {
        self.rotation.inverse() * (world - self.position)
    }
}

/// One view's origin in one reference frame: what a shader needs to bring positions stored in
/// that frame to render space (world-aligned axes, camera at the origin). Built on the CPU once
/// per (view, frame), never per instance.
///
/// `render = axes · (p − origin)`: the subtraction is exact (fixed point), and the f32 rotation
/// acts on a camera-relative vector, so its error scales with distance from the camera.
/// For motion vectors, the previous frame's data is just another `FrameView`, built from the
/// previous camera and pose.
///
/// 80 bytes, align 16 in WGSL (`FrameView` in [`crate::WGSL`]); valid in uniform and storage
/// buffers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FrameView {
    /// The camera in this frame: the high words of a [`GpuPos`].
    pub origin_hi: [i32; 3],
    pub _pad0: u32,
    /// The camera in this frame: the low words of a [`GpuPos`].
    pub origin_lo: [u32; 3],
    pub _pad1: u32,
    /// Columns: this frame's x, y and z axes in render (world) axes; w is unused (0).
    pub axes: [[f32; 4]; 3],
}

impl FrameView {
    /// The view of a camera at world position `camera` (f64) on the frame at `pose`.
    pub fn new(camera: DVec3, pose: &Pose) -> Result<Self, PrecisionError> {
        Ok(Self::from_origin(GpuPos::from_f64(pose.to_local(camera))?, pose.rotation))
    }

    /// From a camera already expressed in the frame (for hosts that keep it more precisely
    /// than f64) and the frame's rotation into world axes.
    pub fn from_origin(origin: GpuPos, rotation: DQuat) -> Self {
        let m = DMat3::from_quat(rotation);
        let col = |c: DVec3| [c.x as f32, c.y as f32, c.z as f32, 0.0];
        FrameView {
            origin_hi: origin.hi,
            _pad0: 0,
            origin_lo: origin.lo,
            _pad1: 0,
            axes: [col(m.x_axis), col(m.y_axis), col(m.z_axis)],
        }
    }

    /// The camera's position in this frame.
    pub fn origin(&self) -> GpuPos {
        GpuPos { hi: self.origin_hi, lo: self.origin_lo }
    }

    /// Render-space position of `p` (stored in this frame), as `frame_to_render` computes it.
    /// The subtraction matches the GPU bit for bit; the rotation may differ in the last bit,
    /// since the GPU may fuse its multiply-adds.
    pub fn to_render(&self, p: GpuPos) -> Vec3 {
        self.dir_to_render(p.relative_to(self.origin()))
    }

    /// A vector in this frame (a direction or a small offset), in render axes.
    pub fn dir_to_render(&self, d: Vec3) -> Vec3 {
        let [x, y, z] = self.axes.map(|c| Vec3::new(c[0], c[1], c[2]));
        x * d.x + y * d.y + z * d.z
    }
}
