//! Deterministic demo scene and camera definitions.

use glam::Vec3;
use render_core::shaders::atmosphere::Atmosphere;

use crate::medium::{DensityField, Heightfield, LightingField, bake_noise};

/// Shared scene data. The arrays are immutable after construction and are uploaded verbatim to the GPU.
pub struct DemoScene {
    /// Downsampled Rosengarten heightfield.
    pub heightfield: Heightfield,
    /// Quantized tiled noise, indexed x-fastest then y then z.
    pub noise: Vec<f32>,
    /// Baked two-channel world-space fog density.
    pub density: DensityField,
    /// Baked directional/vertical optical depth and terrain-visibility acceleration field.
    pub lighting: LightingField,
    /// Earth atmosphere in SI units.
    pub atmosphere: Atmosphere,
    /// Unit direction toward the sun in the demo's local frame.
    pub sun_direction: Vec3,
    /// Spectrally neutral directional illuminance above the atmosphere in lux.
    pub sun_illuminance: Vec3,
}

impl DemoScene {
    /// Builds the deterministic scene. Noise baking is a few million lattice evaluations and is
    /// intentionally done once per process rather than procedurally diverging on CPU and GPU.
    pub fn new() -> Self {
        let heightfield = Heightfield::rosengarten();
        let noise = bake_noise();
        let density = DensityField::bake(&heightfield, &noise);
        let sun_direction = Vec3::new(-0.55, 0.62, 0.50).normalize();
        let lighting = LightingField::bake(&heightfield, &density, sun_direction);
        Self {
            heightfield,
            noise,
            density,
            lighting,
            atmosphere: Atmosphere::earth(),
            sun_direction,
            sun_illuminance: Vec3::splat(127_500.0),
        }
    }
}

/// Pinhole camera in the same local world frame as the heightfield.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    /// Position in metres.
    pub position: Vec3,
    /// Unit forward direction.
    pub forward: Vec3,
    /// Unit right direction.
    pub right: Vec3,
    /// Unit up direction.
    pub up: Vec3,
    /// Tangent of half the horizontal field of view.
    pub tan_half_x: f32,
    /// Tangent of half the vertical field of view.
    pub tan_half_y: f32,
}

impl Camera {
    /// Creates a look-at camera. `vertical_fov` is radians.
    pub fn look_at(position: Vec3, target: Vec3, vertical_fov: f32, aspect: f32) -> Self {
        let forward = (target - position).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward).normalize();
        let tan_half_y = (vertical_fov * 0.5).tan();
        Self { position, forward, right, up, tan_half_x: tan_half_y * aspect, tan_half_y }
    }

    /// Ray through a pixel centre in a width×height image.
    pub fn ray(&self, x: u32, y: u32, width: u32, height: u32) -> Vec3 {
        let nx = ((x as f32 + 0.5) / width as f32) * 2.0 - 1.0;
        let ny = 1.0 - ((y as f32 + 0.5) / height as f32) * 2.0;
        (self.forward + self.right * (nx * self.tan_half_x) + self.up * (ny * self.tan_half_y)).normalize()
    }
}

/// Named reproducible demonstration viewpoints. Positions are adjusted at runtime to sit a fixed
/// height above the heightfield where appropriate.
pub fn named_camera(scene: &DemoScene, name: &str, width: u32, height: u32) -> Option<Camera> {
    let aspect = width as f32 / height as f32;
    let ground = |x, z| scene.heightfield.height(x, z);
    let (position, target, fov) = match name {
        // The canonical outside view: from the sunlit occluding ridge, across a level white bank
        // with one broken ridge emerging and the adjacent right-hand valley intentionally clear.
        "outside" => {
            let x = -3_500.0;
            let z = 500.0;
            (Vec3::new(x, ground(x, z) + 280.0, z), Vec3::new(-10_500.0, 1_500.0, 1_000.0), 43.0f32.to_radians())
        }
        // Above the inversion, looking down into the bank so its nearly horizontal top and noisy
        // spill structure are visible rather than a camera-convenient vertical gradient.
        "above" => {
            let x = 2_500.0;
            let z = 8_000.0;
            (Vec3::new(x, 3_300.0, z), Vec3::new(-9_000.0, 1_700.0, 0.0), 48.0f32.to_radians())
        }
        // Inside dense fog on the valley floor. This view is about attenuation, blue-grey diffuse
        // light and the loss of distant terrain, not about a pleasing landscape composition.
        "inside" => {
            let x = -10_800.0;
            let z = 500.0;
            (Vec3::new(x, ground(x, z) + 24.0, z), Vec3::new(-11_500.0, 1_450.0, -3_000.0), 50.0f32.to_radians())
        }
        // At the inversion top while descending: the camera is just inside the soft upper surface,
        // so foreground haze, bright forward scattering and the fog top are simultaneously visible.
        "descending" => {
            let x = -7_000.0;
            let z = 4_000.0;
            (Vec3::new(x, 2_115.0, z), Vec3::new(-10_500.0, 1_720.0, -1_000.0), 46.0f32.to_radians())
        }
        // A high oblique overview used for diagnostics and cost measurement.
        "overview" => (Vec3::new(10_000.0, 4_500.0, 15_000.0), Vec3::new(-8_000.0, 1_500.0, -2_000.0), 44.0f32.to_radians()),
        _ => return None,
    };
    Some(Camera::look_at(position, target, fov, aspect))
}

/// Names emitted by the demonstration command.
pub const DEMO_VIEWS: [&str; 4] = ["outside", "above", "inside", "descending"];
