//! Cameras in f64 body-fixed space, and a globe camera controller (orbit → ground).

use glam::{DMat3, DQuat, DVec3};

use crate::heightmap::lat_lon_to_dir;

/// A camera: f64 position and orientation in body-fixed space. Looks along -Z of its frame.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub position: DVec3,
    pub orientation: DQuat,
    /// Vertical field of view, radians.
    pub fov_y: f32,
}

impl Camera {
    pub fn forward(&self) -> DVec3 {
        self.orientation * DVec3::NEG_Z
    }
}

/// Position on the globe plus a look direction relative to the local horizon.
#[derive(Clone, Copy, Debug)]
pub struct GlobeCamera {
    /// Latitude and longitude of the point under the camera, radians.
    pub lat: f64,
    pub lon: f64,
    /// Height above sea level, metres.
    pub altitude: f64,
    /// Heading, radians clockwise from north.
    pub heading: f64,
    /// Tilt, radians: 0 looks straight down, π/2 looks at the horizon.
    pub tilt: f64,
    pub fov_y: f32,
}

impl GlobeCamera {
    pub fn camera(&self, radius: f64) -> Camera {
        let up = lat_lon_to_dir(self.lat, self.lon);
        let east = DVec3::new(-self.lon.sin(), self.lon.cos(), 0.0);
        let north = up.cross(east);
        let ahead = north * self.heading.cos() + east * self.heading.sin();
        let forward = -up * self.tilt.cos() + ahead * self.tilt.sin();
        let cam_up = up * self.tilt.sin() + ahead * self.tilt.cos();
        let right = forward.cross(cam_up).normalize();
        let cam_up = right.cross(forward).normalize();
        let basis = DMat3::from_cols(right, cam_up, -forward);
        Camera {
            position: up * (radius + self.altitude),
            orientation: DQuat::from_mat3(&basis).normalize(),
            fov_y: self.fov_y,
        }
    }

    /// Moves along the ground: `ahead` and `right` in metres at the current altitude scale.
    pub fn travel(&mut self, ahead: f64, right: f64, radius: f64) {
        let ang_ahead = ahead / radius;
        let ang_right = right / radius;
        let (s, c) = self.heading.sin_cos();
        let dn = ang_ahead * c - ang_right * s; // northward angle
        let de = ang_ahead * s + ang_right * c; // eastward angle
        self.lat = (self.lat + dn).clamp(-1.55, 1.55);
        self.lon += de / self.lat.cos().max(0.05);
        self.lon = (self.lon + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn straight_down_camera_looks_at_the_centre() {
        let g = GlobeCamera { lat: 0.4, lon: 1.2, altitude: 1.0e6, heading: 0.3, tilt: 0.0, fov_y: 1.0 };
        let cam = g.camera(6.371e6);
        let to_centre = (-cam.position).normalize();
        assert!(cam.forward().dot(to_centre) > 0.999_999);
    }

    #[test]
    fn horizon_camera_looks_tangentially() {
        let g = GlobeCamera { lat: -0.2, lon: 2.0, altitude: 10.0, heading: 1.0, tilt: std::f64::consts::FRAC_PI_2, fov_y: 1.0 };
        let cam = g.camera(6.371e6);
        assert!(cam.forward().dot(cam.position.normalize()).abs() < 1e-9);
    }
}
