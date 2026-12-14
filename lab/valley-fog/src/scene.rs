//! Deterministic demo scene and camera definitions.

use glam::Vec3;
use render_core::shaders::atmosphere::Atmosphere;

use crate::medium::{DensityField, Heightfield, LightingField, SunShadowMap, bake_noise};

/// Shared scene data. The arrays are immutable after construction and are uploaded verbatim to the GPU.
pub struct DemoScene {
    /// Downsampled Rosengarten heightfield.
    pub heightfield: Heightfield,
    /// Quantized tiled noise, indexed x-fastest then y then z.
    pub noise: Vec<f32>,
    /// Baked two-channel world-space fog density.
    pub density: DensityField,
    /// Baked directional/vertical unit-optical-depth acceleration field.
    pub lighting: LightingField,
    pub sun_shadow: SunShadowMap,
    /// Earth atmosphere in SI units.
    pub atmosphere: Atmosphere,
    /// Unit direction toward the sun in the demo's local frame.
    pub sun_direction: Vec3,
    /// Spectrally neutral directional illuminance above the atmosphere in lux.
    pub sun_illuminance: Vec3,
}

impl Default for DemoScene {
    fn default() -> Self {
        Self::new()
    }
}

impl DemoScene {
    /// Builds the deterministic scene. Noise baking is a few million lattice evaluations and is
    /// intentionally done once per process rather than procedurally diverging on CPU and GPU.
    pub fn new() -> Self {
        Self::new_with_timing(false)
    }

    /// Builds the scene and optionally reports CPU bake cost. Production treats these as offline or
    /// asynchronously updated data; the timing is still required for an honest integration cost.
    pub fn new_with_timing(report_timing: bool) -> Self {
        let t0 = std::time::Instant::now();
        let heightfield = Heightfield::rosengarten();
        let t_heightfield = t0.elapsed();
        let t1 = std::time::Instant::now();
        let noise = bake_noise();
        let t_noise = t1.elapsed();
        let t2 = std::time::Instant::now();
        let density = DensityField::bake(&heightfield, &noise);
        let t_density = t2.elapsed();
        let sun_direction = Vec3::new(-0.55, 0.62, 0.50).normalize();
        let t3 = std::time::Instant::now();
        let lighting = LightingField::bake(&density, sun_direction);
        let t_lighting = t3.elapsed();
        let t4 = std::time::Instant::now();
        let sun_shadow = SunShadowMap::bake(&heightfield, sun_direction, 2048);
        let t_shadow = t4.elapsed();
        if report_timing {
            eprintln!(
                "scene bake seconds: heightfield {:.3}, noise {:.3}, density {:.3}, optical-depth {:.3}, sun shadow {:.3}, total {:.3}",
                t_heightfield.as_secs_f64(),
                t_noise.as_secs_f64(),
                t_density.as_secs_f64(),
                t_lighting.as_secs_f64(),
                t_shadow.as_secs_f64(),
                t0.elapsed().as_secs_f64()
            );
        }
        Self {
            heightfield,
            noise,
            density,
            lighting,
            sun_shadow,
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
        Self {
            position,
            forward,
            right,
            up,
            tan_half_x: tan_half_y * aspect,
            tan_half_y,
        }
    }

    /// Ray through a pixel centre in a width×height image.
    pub fn ray(&self, x: u32, y: u32, width: u32, height: u32) -> Vec3 {
        let nx = ((x as f32 + 0.5) / width as f32) * 2.0 - 1.0;
        let ny = 1.0 - ((y as f32 + 0.5) / height as f32) * 2.0;
        (self.forward + self.right * (nx * self.tan_half_x) + self.up * (ny * self.tan_half_y))
            .normalize()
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
            (
                Vec3::new(x, ground(x, z) + 280.0, z),
                Vec3::new(-10_500.0, 1_500.0, 1_000.0),
                43.0f32.to_radians(),
            )
        }
        // Above the inversion, looking down into the bank so its nearly horizontal top and noisy
        // spill structure are visible rather than a camera-convenient vertical gradient.
        "above" => {
            let x = 2_500.0;
            let z = 8_000.0;
            (
                Vec3::new(x, 3_300.0, z),
                Vec3::new(-9_000.0, 1_700.0, 0.0),
                48.0f32.to_radians(),
            )
        }
        // Inside dense fog on the valley floor. This view is about attenuation, blue-grey diffuse
        // light and the loss of distant terrain, not about a pleasing landscape composition.
        "inside" => {
            let x = -10_800.0;
            let z = 500.0;
            (
                Vec3::new(x, ground(x, z) + 24.0, z),
                Vec3::new(-11_500.0, 1_450.0, -3_000.0),
                50.0f32.to_radians(),
            )
        }
        // At the inversion top while descending: the camera is just inside the soft upper surface,
        // so foreground haze, bright forward scattering and the fog top are simultaneously visible.
        "descending" => {
            let x = -7_000.0;
            let z = 4_000.0;
            (
                Vec3::new(x, 2_115.0, z),
                Vec3::new(-10_500.0, 1_720.0, -1_000.0),
                46.0f32.to_radians(),
            )
        }
        // Oblique view toward the northern second basin while still seeing the main-valley edge.
        // The control renders use it to demonstrate independent valley strength channels.
        "basins" => (
            Vec3::new(-1_000.0, 3_600.0, 3_000.0),
            Vec3::new(-10_500.0, 1_600.0, 14_500.0),
            50.0f32.to_radians(),
        ),
        // A high oblique overview used for diagnostics and cost measurement.
        "overview" => (
            Vec3::new(10_000.0, 4_500.0, 15_000.0),
            Vec3::new(-8_000.0, 1_500.0, -2_000.0),
            44.0f32.to_radians(),
        ),
        _ => return None,
    };
    Some(Camera::look_at(position, target, fov, aspect))
}

/// Names emitted by the demonstration command.
pub const DEMO_VIEWS: [&str; 4] = ["outside", "above", "inside", "descending"];
