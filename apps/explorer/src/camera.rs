use glam::{DQuat, DVec3, Vec3};
use render_core::{Placement, Projection, SpaceId};

use crate::scene::CameraPreset;

#[derive(Clone, Copy)]
pub struct Camera {
    position: DVec3,
    local_to_world: DQuat,
    yaw: f32,
    pitch: f32,
    vertical_fov: f32,
}

const PITCH_LIMIT: f32 = std::f32::consts::FRAC_PI_2 - 0.001;

impl Camera {
    pub fn from_preset(preset: CameraPreset) -> Self {
        let position = Vec3::from(preset.position).as_dvec3();
        let direction = (Vec3::from(preset.target).as_dvec3() - position)
            .normalize()
            .as_vec3();
        Self {
            position,
            local_to_world: DQuat::IDENTITY,
            yaw: direction.x.atan2(-direction.z),
            pitch: direction.y.asin().clamp(-PITCH_LIMIT, PITCH_LIMIT),
            vertical_fov: preset.vertical_fov_degrees.to_radians(),
        }
    }

    pub fn from_local_frame(
        position: DVec3,
        local_to_world: DQuat,
        yaw: f32,
        pitch: f32,
        vertical_fov: f32,
    ) -> Self {
        Self {
            position,
            local_to_world,
            yaw,
            pitch,
            vertical_fov,
        }
    }

    pub fn position(self) -> DVec3 {
        self.position
    }

    /// Absolute replay offsets are applied to a fresh preset every frame.
    pub fn offset_heading(&mut self, radians: f32) {
        self.yaw += radians;
    }

    pub fn turn(&mut self, dx: f32, dy: f32) {
        const RADIANS_PER_PIXEL: f32 = 0.0025;
        self.yaw = (self.yaw + dx * RADIANS_PER_PIXEL).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch - dy * RADIANS_PER_PIXEL).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }

    /// Move in camera-relative horizontal axes and the scene's vertical axis.
    pub fn translate(&mut self, motion: Vec3, metres: f32) {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let motion = motion.clamp_length_max(1.0);
        let right = Vec3::new(cos_yaw, 0.0, sin_yaw);
        let forward = Vec3::new(sin_yaw, 0.0, -cos_yaw);
        let local = (right * motion.x + Vec3::Y * motion.y + forward * motion.z).as_dvec3();
        self.position += f64::from(metres) * (self.local_to_world * local);
    }

    fn rotation(self) -> DQuat {
        self.local_to_world
            * DQuat::from_rotation_y(-f64::from(self.yaw))
            * DQuat::from_rotation_x(f64::from(self.pitch))
    }

    pub fn engine_camera(self, space: SpaceId, ev100: f32) -> render_core::Camera {
        render_core::Camera {
            placement: Placement {
                space,
                position: self.position,
                rotation: self.rotation(),
            },
            projection: Projection::Perspective {
                fov_y: self.vertical_fov,
                near: 0.05,
            },
            ev100,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_points_at_the_preset_target() {
        let preset = CameraPreset {
            position: [2.0, 3.0, 8.0],
            target: [1.0, 0.5, 1.0],
            vertical_fov_degrees: 44.0,
        };
        let camera = Camera::from_preset(preset);
        let to_target = Vec3::from(preset.target).as_dvec3() - camera.position;
        assert!(
            camera
                .rotation()
                .mul_vec3(-DVec3::Z)
                .abs_diff_eq(to_target.normalize(), 1e-6)
        );
    }

    #[test]
    fn diagonal_motion_and_vertical_look_are_bounded() {
        let mut camera = Camera::from_preset(CameraPreset {
            position: [0.0; 3],
            target: [0.0, 0.0, -1.0],
            vertical_fov_degrees: 45.0,
        });
        camera.turn(0.0, -1e6);
        camera.translate(Vec3::new(1.0, 0.0, 1.0), 2.0);
        assert!((camera.position.length() - 2.0).abs() < 1e-5);
        assert_eq!(camera.position.y, 0.0);
        assert!(camera.rotation().is_finite());
    }
}
