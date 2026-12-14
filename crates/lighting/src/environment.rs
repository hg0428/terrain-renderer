//! Environments: distant light around a view, such as the sky, a studio or the stars
//! (decision 0010). Each view uses at most one, given in nits in a space's axes. Lit passes see
//! its diffuse part as band-2 spherical harmonics and its specular part as a prefiltered cube.
//!
//! The CPU functions here mirror `probe.wesl` and `lights.wesl` (cube directions, the SH basis,
//! texel solid angles, SH irradiance). Tests use them, and so can hosts that make SH themselves.

use glam::Vec3;
use render_core::gpu::Texture;
use render_core::{Id, SpaceId};

/// Marker for environment handles.
#[derive(Debug)]
pub enum Environment {}

/// An environment's handle.
pub type EnvironmentId = Id<Environment>;

/// Most environments that can exist at once (slots in the GPU buffer).
pub const MAX_ENVIRONMENTS: usize = 16;

/// Most environments with a prefiltered cube (`Radiance::Cube`) at once.
pub const MAX_PROBES: u32 = 8;

/// Face size of each prefiltered probe cube, texels.
pub const PROBE_SIZE: u32 = 128;

/// Mips of each probe cube: mip m is prefiltered for OpenPBR roughness m / (PROBE_MIPS − 1).
pub const PROBE_MIPS: u32 = 8;

/// Face size of the capture cube that sources are resampled into before prefiltering.
pub const CAPTURE_SIZE: u32 = 256;

/// Where an environment's radiance comes from. All values are nits (cd/m²), linear Rec.709.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Radiance {
    /// The same radiance from every direction (a white furnace, an overcast sky's average).
    Uniform([f32; 3]),
    /// Radiance as real spherical harmonics to band 2, in the order Y00; Y1−1, Y10, Y11; Y2−2,
    /// Y2−1, Y20, Y21, Y22 (`sh_basis`). There is no probe, so specular reflections see the SH.
    Sh9([[f32; 3]; 9]),
    /// A radiance cube: a `Cube` texture with filterable float texels and `SAMPLED` usage.
    /// Lighting resamples it, prefilters it into a probe and projects it to SH. That is done
    /// once, when the environment is created or set. A full mip chain gives a cleaner resample
    /// when it is larger than the capture. Any range of radiance is kept (the probe is stored
    /// at a power-of-two scale; NaN and infinity read as 0), but the cube must not contain the
    /// sun's disc when a [`crate::DirectionalLight`] already stands for the sun: it would be
    /// counted twice.
    Cube(Texture),
    /// The view's atmosphere, integrated by the sky feature each frame into this environment's
    /// band-2 SH (specular) and irradiance table (diffuse). There is no probe. The sun disc is not included: a directional light already
    /// stands for the sun, and putting it in the SH would light every surface twice. Specular
    /// reflections see the SH. Lighting does not upload coefficients for this variant; the sky
    /// feature writes them, so register `Sky` and `Lighting` with lighting first.
    ///
    /// Atmospheric sky is inherently position-dependent, while an environment slot is global.
    /// If several views share one `Atmosphere` environment, the projection is therefore defined
    /// to use the first such view in the frame's view order, and every view sharing the slot uses
    /// those coefficients. Create separate environments when independent view positions matter
    /// (for example a ground camera and an orbital camera in one frame).
    Atmosphere,
}

/// Atmosphere environments whose SH the sky feature refreshes this frame. One entry per slot,
/// the first view that uses it. On the blackboard from the `Upload` phase.
#[derive(Clone, Copy, Debug)]
pub struct AtmosphereAmbient {
    /// `(environment slot, view index)`.
    pub entries: [(u32, u32); MAX_ENVIRONMENTS],
    /// How many `entries` are live.
    pub count: u32,
    /// Bindless sampler for the sky-view table (linear, clamp).
    pub sampler: u32,
}

impl Default for AtmosphereAmbient {
    fn default() -> Self {
        AtmosphereAmbient {
            entries: [(0, 0); MAX_ENVIRONMENTS],
            count: 0,
            sampler: 0,
        }
    }
}

/// An environment's description.
#[derive(Clone, Debug)]
pub struct EnvironmentDesc {
    /// The space whose axes the radiance is given in. It must be in the same world as the views
    /// that use it, and it turns with that space.
    pub space: SpaceId,
    /// The radiance.
    pub radiance: Radiance,
    /// Multiplies the radiance, for exposure-independent dimming such as an eclipse.
    pub intensity: f32,
}

impl EnvironmentDesc {
    /// A uniform environment of `nits` in every direction.
    pub fn uniform(space: SpaceId, nits: [f32; 3]) -> Self {
        EnvironmentDesc {
            space,
            radiance: Radiance::Uniform(nits),
            intensity: 1.0,
        }
    }
}

/// Unit direction through point `uv` (0..1, v down) of cube face `face` (+x −x +y −y +z −z), in
/// the convention of every wgpu backend. Mirrors `cube_direction` in `probe.wesl`.
pub fn cube_direction(face: u32, uv: [f32; 2]) -> Vec3 {
    let s = uv[0] * 2.0 - 1.0;
    let t = uv[1] * 2.0 - 1.0;
    match face {
        0 => Vec3::new(1.0, -t, -s),
        1 => Vec3::new(-1.0, -t, s),
        2 => Vec3::new(s, 1.0, t),
        3 => Vec3::new(s, -1.0, -t),
        4 => Vec3::new(s, -t, 1.0),
        _ => Vec3::new(-s, -t, -1.0),
    }
    .normalize()
}

/// The real SH basis to band 2 at unit direction `d`; mirrors `sh_basis` in the shaders.
pub fn sh_basis(d: Vec3) -> [f32; 9] {
    [
        0.282_094_8,
        0.488_602_5 * d.y,
        0.488_602_5 * d.z,
        0.488_602_5 * d.x,
        1.092_548_4 * d.x * d.y,
        1.092_548_4 * d.y * d.z,
        0.315_391_57 * (3.0 * d.z * d.z - 1.0),
        1.092_548_4 * d.x * d.z,
        0.546_274_2 * (d.x * d.x - d.y * d.y),
    ]
}

/// The SH of a uniform radiance `nits`: only band 0, `nits · √(4π)`.
pub fn sh_uniform(nits: [f32; 3]) -> [[f32; 3]; 9] {
    let k = (4.0 * std::f32::consts::PI).sqrt();
    let mut sh = [[0.0; 3]; 9];
    sh[0] = [nits[0] * k, nits[1] * k, nits[2] * k];
    sh
}

/// Projects `radiance(direction)` onto the SH basis by summing over the texels of a `size`²
/// cube with exact texel solid angles (what the probe bake does on the GPU).
pub fn sh_project(size: u32, radiance: impl Fn(Vec3) -> Vec3) -> [[f32; 3]; 9] {
    let mut acc = [Vec3::ZERO; 9];
    let inv = 1.0 / size as f32;
    for face in 0..6 {
        for y in 0..size {
            for x in 0..size {
                let (x0, y0) = (x as f32 * 2.0 * inv - 1.0, y as f32 * 2.0 * inv - 1.0);
                let (x1, y1) = (x0 + 2.0 * inv, y0 + 2.0 * inv);
                let dw = area_element(x0, y0) - area_element(x0, y1) - area_element(x1, y0)
                    + area_element(x1, y1);
                let d = cube_direction(face, [(x as f32 + 0.5) * inv, (y as f32 + 0.5) * inv]);
                let c = radiance(d) * dw;
                for (k, b) in sh_basis(d).iter().enumerate() {
                    acc[k] += c * *b;
                }
            }
        }
    }
    acc.map(|v| v.to_array())
}

/// Solid angle of the square from the face centre to (x, y), on a cube face at distance 1.
pub fn area_element(x: f32, y: f32) -> f32 {
    (x * y).atan2((x * x + y * y + 1.0).sqrt())
}

/// Cosine-weighted mean radiance around `n` (irradiance / π) from SH; mirrors
/// `environment_irradiance` in `lights.wesl` (before intensity).
pub fn sh_irradiance(sh: &[[f32; 3]; 9], n: Vec3) -> Vec3 {
    const BAND: [f32; 9] = [
        1.0,
        2.0 / 3.0,
        2.0 / 3.0,
        2.0 / 3.0,
        0.25,
        0.25,
        0.25,
        0.25,
        0.25,
    ];
    let y = sh_basis(n);
    let mut sum = Vec3::ZERO;
    for k in 0..9 {
        sum += Vec3::from(sh[k]) * (y[k] * BAND[k]);
    }
    sum.max(Vec3::ZERO)
}

/// Radiance from `d` seen by a lobe of OpenPBR `roughness` when there is no probe; mirrors the SH
/// branch of `environment_radiance` in `lights.wesl` (before intensity).
pub fn sh_radiance(sh: &[[f32; 3]; 9], d: Vec3, roughness: f32) -> Vec3 {
    let blur = (roughness * roughness).clamp(0.0, 1.0);
    let b1 = 1.0 + (2.0 / 3.0 - 1.0) * blur;
    let b2 = 1.0 + (0.25 - 1.0) * blur;
    let band = [1.0, b1, b1, b1, b2, b2, b2, b2, b2];
    let y = sh_basis(d);
    let mut sum = Vec3::ZERO;
    for k in 0..9 {
        sum += Vec3::from(sh[k]) * (y[k] * band[k]);
    }
    sum.max(Vec3::ZERO)
}

/// The power of two probes and the capture are stored at, for an environment whose brightest
/// resampled channel is `max` nits; mirrors `probe_scale` in the shaders. It puts the brightest
/// texel near 16384, inside f16's range, for any sky from starlight to a sun-lit HDRI.
pub fn probe_scale(max: f32) -> f32 {
    if max <= 0.0 || !max.is_finite() {
        return 1.0;
    }
    (16384.0 / max).log2().floor().clamp(-64.0, 64.0).exp2()
}

/// The horizon fade `lights.wesl` applies to a specular lookup direction `dir` against the
/// geometric normal `ng`.
pub fn horizon_fade(dir: Vec3, ng: Vec3) -> f32 {
    let h = (1.0 + 1.1 * dir.dot(ng)).clamp(0.0, 1.0);
    h * h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texel_solid_angles_cover_the_sphere_and_projection_reproduces_linear_light() {
        let mut total = 0.0f64;
        let n = 16;
        let inv = 1.0 / n as f32;
        for _ in 0..6 {
            for y in 0..n {
                for x in 0..n {
                    let (x0, y0) = (x as f32 * 2.0 * inv - 1.0, y as f32 * 2.0 * inv - 1.0);
                    let (x1, y1) = (x0 + 2.0 * inv, y0 + 2.0 * inv);
                    total += (area_element(x0, y0) - area_element(x0, y1) - area_element(x1, y0)
                        + area_element(x1, y1)) as f64;
                }
            }
        }
        assert!((total - 4.0 * std::f64::consts::PI).abs() < 1e-4, "{total}");
        // Uniform: projection equals the closed form, and irradiance/π gives the radiance back.
        let sh = sh_project(32, |_| Vec3::splat(2.0));
        let closed = sh_uniform([2.0; 3]);
        assert!(
            (sh[0][0] - closed[0][0]).abs() < 1e-3,
            "{} vs {}",
            sh[0][0],
            closed[0][0]
        );
        assert!((sh_irradiance(&sh, Vec3::Z).x - 2.0).abs() < 1e-3);
        // L = a + b·d.z: cosine-weighted mean around +z is a + 2b/3, around −z a − 2b/3,
        // sideways a. Band 1 holds it exactly.
        let (a, b) = (3.0, 1.5);
        let sh = sh_project(32, |d| Vec3::splat(a + b * d.z));
        for (n, want) in [
            (Vec3::Z, a + 2.0 * b / 3.0),
            (-Vec3::Z, a - 2.0 * b / 3.0),
            (Vec3::X, a),
        ] {
            let got = sh_irradiance(&sh, n).x;
            assert!((got - want).abs() < 2e-3, "{n}: {got} vs {want}");
        }
        // Face directions: each face's centre is its axis.
        let axes = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z];
        for (f, axis) in axes.iter().enumerate() {
            assert!((cube_direction(f as u32, [0.5, 0.5]) - *axis).length() < 1e-6);
        }
    }
}
