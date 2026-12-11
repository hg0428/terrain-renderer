//! Rust mirror of `wesl/atmosphere.wesl` ([`super::ATMOSPHERE`]): physically based atmosphere math
//! for planets of any size and composition.
//!
//! Same functions, same operation order, same decimal constants as the shader, in `f32`.
//! Bit-exact only where the platform's `exp`/`sqrt`/`acos`/`atan2`/`sin`/`cos` agree with the GPU's.
//! Pure functions: no textures and no passes. The shader header is the reference for both files;
//! it lists the Bevy function each one follows and every deviation (summary below).
//!
//! Ported from Bevy v0.20.1 (commit a0577b5c6a7b208719dd761c5c6a7a539e472a97), MIT OR Apache-2.0
//! (MIT elected), `crates/bevy_pbr/src/atmosphere/` and `crates/bevy_light/src/atmosphere.rs`,
//! with Eric Bruneton's transmittance parameterization (BSD-3-Clause, via Bevy). Algorithms:
//! Hillaire 2020, "A Scalable and Production Ready Sky and Atmosphere Rendering Technique";
//! Bruneton and Neyret 2008, "Precomputed Atmospheric Scattering". This is a modified
//! translation; see `THIRD_PARTY.md`.
//!
//! # Units and conventions
//!
//! SI: radii and distances in **metres**, coefficients in 1/m, angles in radians, linear RGB.
//! `r` is the distance from the planet's centre, `altitude`/`h` is `r - bottom_radius`, `mu` is
//! the cosine of a ray's zenith angle against the local up. `light_dir` / `to_light` point
//! towards the light; a phase function's `cos_theta` is `dot(to_light, ray_dir)` with `ray_dir`
//! pointing away from the viewer (+1 when looking at the sun). The sun's illuminance is 1.
//! Transmittance along a ray that hits the ground is to the ground (Bevy's LUT convention).
//!
//! # Deviations from Bevy (details in the shader header)
//!
//! Analytic three-term medium instead of a density LUT, with physical scale heights (Bevy's
//! `earth` scales its falloffs to 60 km but the atmosphere is 100 km); Hillaire's Mie
//! scattering/absorption (Bevy has them swapped); midpoint-rule integration over the ray's
//! atmosphere segment; sun direction with the cosine `mu` (Bevy's normalize(0, mu, -1) does not);
//! the ground term of multiple scattering carries the Lambert 1/pi; `1 - F_ms` floored;
//! `acos`/`atan2` instead of Bevy's polynomial approximations; `unit_to_sub_uvs` is the exact
//! inverse of `sub_uvs_to_unit`.

// The shader writes these constants as decimals; the digits are kept identical here.
#![allow(clippy::excessive_precision)]

use glam::{Vec2, Vec3};
use std::f32::consts::{FRAC_1_PI, FRAC_PI_2, PI, TAU};

pub const ATM_PI: f32 = PI;
pub const ATM_HALF_PI: f32 = FRAC_PI_2;
pub const ATM_TAU: f32 = TAU;
pub const ATM_FRAC_1_4PI: f32 = 0.07957747154594767;
pub const ATM_FRAC_3_16PI: f32 = 0.05968310365946075;
pub const ATM_FRAC_1_PI: f32 = FRAC_1_PI;
/// Floor of the extinction in `(s - s T) / extinction`.
pub const MIN_EXTINCTION: Vec3 = Vec3::splat(1e-12);
/// Floor of `1 - F_ms` in the multiple-scattering geometric series.
pub const MIN_ONE_MINUS_F_MS: f32 = 1e-4;
/// Fraction of a step at which the integrators sample.
pub const MIDPOINT_RATIO: f32 = 0.5;
/// Bevy's r2 low-discrepancy sequence constants.
pub const PHI_2: Vec2 = Vec2::new(1.3247179572447460, 1.7548776662466928);

/// A planet's atmosphere: three analytic terms and the ground, in SI units (metres, 1/metre).
/// Mirrors the WGSL `Atmosphere`; [`AtmosphereGpu`] is its buffer layout.
///
/// All-zero coefficients (see [`Atmosphere::none`]) are valid: transmittance is 1 and scattering
/// 0 everywhere, with no NaNs. Zero scale heights or widths switch their term off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Atmosphere {
    /// Rayleigh scattering coefficient at the ground, 1/m, per RGB channel.
    pub rayleigh_scattering: Vec3,
    /// Rayleigh density scale height, m (density `exp(-h / H)`).
    pub rayleigh_scale_height: f32,
    /// Mie scattering coefficient at the ground, 1/m.
    pub mie_scattering: Vec3,
    /// Mie density scale height, m.
    pub mie_scale_height: f32,
    /// Mie absorption coefficient at the ground, 1/m.
    pub mie_absorption: Vec3,
    /// Henyey-Greenstein asymmetry of the Mie phase function, -1..1 (> 0 forward scattering).
    pub mie_asymmetry: f32,
    /// Absorption coefficient of the absorbing layer (ozone) at its peak, 1/m.
    pub absorber_absorption: Vec3,
    /// Altitude of the absorbing layer's peak, m.
    pub absorber_center: f32,
    /// Lambert albedo of the ground, linear RGB.
    pub ground_albedo: Vec3,
    /// Full width of the absorbing layer's tent profile, m.
    pub absorber_width: f32,
    /// Planet radius, m.
    pub bottom_radius: f32,
    /// Radius where the atmosphere is considered to end, m (>= `bottom_radius`).
    pub top_radius: f32,
}

/// [`Atmosphere`] in the layout of the WGSL struct: six 16-byte rows, no implicit padding.
/// `bytemuck::Pod`; `as_f32s` gives the same bytes as an array.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AtmosphereGpu {
    pub rayleigh_scattering: [f32; 3],
    pub rayleigh_scale_height: f32,
    pub mie_scattering: [f32; 3],
    pub mie_scale_height: f32,
    pub mie_absorption: [f32; 3],
    pub mie_asymmetry: f32,
    pub absorber_absorption: [f32; 3],
    pub absorber_center: f32,
    pub ground_albedo: [f32; 3],
    pub absorber_width: f32,
    pub bottom_radius: f32,
    pub top_radius: f32,
    pub pad0: f32,
    pub pad1: f32,
}

const _: () = {
    assert!(std::mem::size_of::<AtmosphereGpu>() == 96);
    assert!(std::mem::size_of::<AtmosphereGpu>().is_multiple_of(16));
    assert!(std::mem::offset_of!(AtmosphereGpu, mie_scattering) == 16);
    assert!(std::mem::offset_of!(AtmosphereGpu, mie_absorption) == 32);
    assert!(std::mem::offset_of!(AtmosphereGpu, absorber_absorption) == 48);
    assert!(std::mem::offset_of!(AtmosphereGpu, ground_albedo) == 64);
    assert!(std::mem::offset_of!(AtmosphereGpu, bottom_radius) == 80);
};

impl AtmosphereGpu {
    /// The 24 `f32`s of the struct in memory order.
    pub fn as_f32s(&self) -> [f32; 24] {
        let a = self;
        [
            a.rayleigh_scattering[0],
            a.rayleigh_scattering[1],
            a.rayleigh_scattering[2],
            a.rayleigh_scale_height,
            a.mie_scattering[0],
            a.mie_scattering[1],
            a.mie_scattering[2],
            a.mie_scale_height,
            a.mie_absorption[0],
            a.mie_absorption[1],
            a.mie_absorption[2],
            a.mie_asymmetry,
            a.absorber_absorption[0],
            a.absorber_absorption[1],
            a.absorber_absorption[2],
            a.absorber_center,
            a.ground_albedo[0],
            a.ground_albedo[1],
            a.ground_albedo[2],
            a.absorber_width,
            a.bottom_radius,
            a.top_radius,
            a.pad0,
            a.pad1,
        ]
    }
}

impl From<&Atmosphere> for AtmosphereGpu {
    fn from(a: &Atmosphere) -> Self {
        AtmosphereGpu {
            rayleigh_scattering: a.rayleigh_scattering.to_array(),
            rayleigh_scale_height: a.rayleigh_scale_height,
            mie_scattering: a.mie_scattering.to_array(),
            mie_scale_height: a.mie_scale_height,
            mie_absorption: a.mie_absorption.to_array(),
            mie_asymmetry: a.mie_asymmetry,
            absorber_absorption: a.absorber_absorption.to_array(),
            absorber_center: a.absorber_center,
            ground_albedo: a.ground_albedo.to_array(),
            absorber_width: a.absorber_width,
            bottom_radius: a.bottom_radius,
            top_radius: a.top_radius,
            pad0: 0.0,
            pad1: 0.0,
        }
    }
}

impl Atmosphere {
    /// Earth after Hillaire 2020 (the values of his reference implementation, which Bevy's
    /// `ScatteringMedium::earth` also uses apart from the Mie split and the scale normalisation,
    /// see the module docs): radii 6360 / 6460 km, Rayleigh 8 km scale height, Mie 1.2 km with
    /// g = 0.8, ozone tent centred at 25 km, 30 km wide, ground albedo 0.3.
    pub fn earth() -> Self {
        Atmosphere {
            rayleigh_scattering: Vec3::new(5.802e-6, 13.558e-6, 33.100e-6),
            rayleigh_scale_height: 8_000.0,
            mie_scattering: Vec3::splat(3.996e-6),
            mie_scale_height: 1_200.0,
            mie_absorption: Vec3::splat(0.444e-6),
            mie_asymmetry: 0.8,
            absorber_absorption: Vec3::new(0.650e-6, 1.881e-6, 0.085e-6),
            absorber_center: 25_000.0,
            ground_albedo: Vec3::splat(0.3),
            absorber_width: 30_000.0,
            bottom_radius: 6_360_000.0,
            top_radius: 6_460_000.0,
        }
    }

    /// A thin, dusty Mars-like atmosphere, as an example of the generality (not a calibrated
    /// model). Radius 3389.5 km (Seidelmann et al. 2007), top at +120 km, CO2 Rayleigh
    /// coefficients and dust absorption/scattering from Schneegans et al. 2024 Table 1 (as in
    /// Bevy's `ScatteringMedium::mars`), albedo 0.1. Differences from Bevy's: the dust is one
    /// exponential of scale height 4.77 km, which has the same vertical column as Bevy's
    /// double-exponential profile, and its phase function is Henyey-Greenstein with g = 0.6
    /// (a plausible value, not Bevy's: Bevy uses a wavelength-dependent tabulated phase).
    pub fn mars() -> Self {
        Atmosphere {
            rayleigh_scattering: Vec3::new(9.91e-8, 2.32e-7, 5.65e-7),
            rayleigh_scale_height: 8_000.0,
            mie_scattering: Vec3::new(30.67e-6, 25.39e-6, 20.93e-6),
            mie_scale_height: 4_770.0,
            mie_absorption: Vec3::new(1.26e-6, 5.25e-6, 9.33e-6),
            mie_asymmetry: 0.6,
            absorber_absorption: Vec3::ZERO,
            absorber_center: 0.0,
            ground_albedo: Vec3::splat(0.1),
            absorber_width: 0.0,
            bottom_radius: 3_389_500.0,
            top_radius: 3_509_500.0,
        }
    }

    /// A planet of `radius` metres without an atmosphere: every coefficient zero, the top
    /// sphere coincident with the ground.
    pub fn none(radius: f32) -> Self {
        Atmosphere {
            rayleigh_scattering: Vec3::ZERO,
            rayleigh_scale_height: 0.0,
            mie_scattering: Vec3::ZERO,
            mie_scale_height: 0.0,
            mie_absorption: Vec3::ZERO,
            mie_asymmetry: 0.0,
            absorber_absorption: Vec3::ZERO,
            absorber_center: 0.0,
            ground_albedo: Vec3::splat(0.1),
            absorber_width: 0.0,
            bottom_radius: radius,
            top_radius: radius,
        }
    }

    /// The buffer layout.
    pub fn to_gpu(&self) -> AtmosphereGpu {
        AtmosphereGpu::from(self)
    }
}

// ---- helpers (WGSL builtins) -----------------------------------------------------------------

fn saturate(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

fn mix(x: f32, y: f32, a: f32) -> f32 {
    x * (1.0 - a) + y * a
}

fn fract(x: f32) -> f32 {
    x - x.floor()
}

fn select(f: f32, t: f32, cond: bool) -> f32 {
    if cond { t } else { f }
}

/// WGSL `sign`: 0 for 0 (Rust's `signum` gives 1).
fn sign(x: f32) -> f32 {
    select(select(0.0, -1.0, x < 0.0), 1.0, x > 0.0)
}

// ---- Densities, extinction, scattering --------------------------------------------------------

/// `exp(-h / scale_height)` for h >= 0; 0 for a scale height <= 0.
pub fn exponential_density(h: f32, scale_height: f32) -> f32 {
    if scale_height <= 0.0 {
        return 0.0;
    }
    (-h.max(0.0) / scale_height).exp()
}

/// 1 at `center`, falling linearly to 0 at center +- width / 2; 0 for a width <= 0.
pub fn tent_density(h: f32, center: f32, width: f32) -> f32 {
    if width <= 0.0 {
        return 0.0;
    }
    (1.0 - (h - center).abs() / (0.5 * width)).max(0.0)
}

/// `top_radius - bottom_radius`.
pub fn atmosphere_thickness(atm: &Atmosphere) -> f32 {
    (atm.top_radius - atm.bottom_radius).max(0.0)
}

/// 1 inside the atmosphere's shell, 0 above it.
pub fn shell_mask(atm: &Atmosphere, h: f32) -> f32 {
    select(0.0, 1.0, h <= atmosphere_thickness(atm))
}

pub fn rayleigh_density(atm: &Atmosphere, h: f32) -> f32 {
    exponential_density(h, atm.rayleigh_scale_height) * shell_mask(atm, h)
}

pub fn mie_density(atm: &Atmosphere, h: f32) -> f32 {
    exponential_density(h, atm.mie_scale_height) * shell_mask(atm, h)
}

pub fn absorber_density(atm: &Atmosphere, h: f32) -> f32 {
    tent_density(h, atm.absorber_center, atm.absorber_width) * shell_mask(atm, h)
}

/// Scattering coefficient at altitude `h`, 1/m, without the phase function.
pub fn scattering_at(atm: &Atmosphere, h: f32) -> Vec3 {
    rayleigh_density(atm, h) * atm.rayleigh_scattering + mie_density(atm, h) * atm.mie_scattering
}

/// Absorption coefficient at altitude `h`, 1/m.
pub fn absorption_at(atm: &Atmosphere, h: f32) -> Vec3 {
    mie_density(atm, h) * atm.mie_absorption + absorber_density(atm, h) * atm.absorber_absorption
}

/// Extinction coefficient at altitude `h`, 1/m.
pub fn extinction_at(atm: &Atmosphere, h: f32) -> Vec3 {
    scattering_at(atm, h) + absorption_at(atm, h)
}

// ---- Phase functions --------------------------------------------------------------------------

pub fn isotropic_phase() -> f32 {
    ATM_FRAC_1_4PI
}

/// `3 / (16 pi) (1 + cos^2)`.
pub fn rayleigh_phase(cos_theta: f32) -> f32 {
    ATM_FRAC_3_16PI * (1.0 + cos_theta * cos_theta)
}

/// Henyey-Greenstein, as Bevy uses for Mie (Hillaire's paper used Cornette-Shanks).
pub fn mie_phase(g: f32, cos_theta: f32) -> f32 {
    let denom = 1.0 + g * g - 2.0 * g * cos_theta;
    ATM_FRAC_1_4PI * (1.0 - g * g) / (denom * denom.sqrt())
}

/// Scattering coefficient times phase at altitude `h`, 1/(m sr).
pub fn scattering_phase_at(atm: &Atmosphere, h: f32, cos_theta: f32) -> Vec3 {
    rayleigh_density(atm, h) * atm.rayleigh_scattering * rayleigh_phase(cos_theta) + mie_density(atm, h) * atm.mie_scattering * mie_phase(atm.mie_asymmetry, cos_theta)
}

// ---- Ray and sphere geometry ------------------------------------------------------------------

/// Discriminant of the ray/sphere quadratic, `q^2 + (radius - r)(radius + r)` with `q = r mu`
/// (see deviation 10 in the shader header).
pub fn sphere_discriminant(r: f32, mu: f32, radius: f32) -> f32 {
    let q = r * mu;
    q * q + (radius - r) * (radius + r)
}

/// The roots `(near, far)` of the ray/sphere quadratic for a ray that meets the sphere (the
/// discriminant is clamped to 0 otherwise), the small one from the product of the roots.
pub fn sphere_roots(r: f32, mu: f32, radius: f32) -> Vec2 {
    let q = -r * mu;
    let d = (radius - r) * (radius + r);
    let s = (q * q + d).max(0.0).sqrt();
    if q >= 0.0 {
        let far = q + s;
        return Vec2::new(select(0.0, -d / far, far > 0.0), far);
    }
    let near = q - s;
    Vec2::new(near, -d / near)
}

/// Both intersections `(t0, t1)` of the ray (radius `r`, cosine `mu`) with the sphere of `radius`
/// about the centre; `(-1, -1)` when it misses. `t` may be negative.
pub fn ray_sphere_intersect(r: f32, mu: f32, radius: f32) -> Vec2 {
    if sphere_discriminant(r, mu, radius) < 0.0 {
        return Vec2::splat(-1.0);
    }
    sphere_roots(r, mu, radius)
}

/// Distance from the centre at distance `t` along the ray.
pub fn local_radius(r: f32, mu: f32, t: f32) -> f32 {
    (t * t + 2.0 * r * mu * t + r * r).max(0.0).sqrt()
}

/// Altitude above the ground of the point at distance `t` along the ray, from the exact identity
/// `r_t - R = (r_t^2 - R^2) / (r_t + R)` (deviation 11 in the shader header).
pub fn local_altitude(atm: &Atmosphere, r: f32, mu: f32, t: f32) -> f32 {
    let numerator = (r - atm.bottom_radius) * (r + atm.bottom_radius) + t * (2.0 * r * mu + t);
    numerator / (local_radius(r, mu, t) + atm.bottom_radius)
}

/// Distance to the far intersection with the top sphere, for a ray starting inside it; 0 when none.
pub fn distance_to_top_atmosphere_boundary(atm: &Atmosphere, r: f32, mu: f32) -> f32 {
    sphere_roots(r, mu, atm.top_radius).y.max(0.0)
}

/// Distance to the near intersection with the bottom sphere (meaningful when the ray hits the ground).
pub fn distance_to_bottom_atmosphere_boundary(atm: &Atmosphere, r: f32, mu: f32) -> f32 {
    sphere_roots(r, mu, atm.bottom_radius).x.max(0.0)
}

/// Whether a downward ray (`mu < 0`) meets the ground sphere ahead of it.
pub fn ray_intersects_ground(atm: &Atmosphere, r: f32, mu: f32) -> bool {
    mu < 0.0 && sphere_discriminant(r, mu, atm.bottom_radius) >= 0.0
}

/// Path length within the atmosphere for a viewer inside it: to the top, or to the ground if hit.
pub fn max_atmosphere_distance(atm: &Atmosphere, r: f32, mu: f32) -> f32 {
    let t_top = distance_to_top_atmosphere_boundary(atm, r, mu);
    let t_bottom = distance_to_bottom_atmosphere_boundary(atm, r, mu);
    select(t_top, t_bottom, ray_intersects_ground(atm, r, mu))
}

/// `[start, end]` in metres along the ray.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RaySegment {
    pub start: f32,
    pub end: f32,
}

/// The part of the ray inside the atmosphere and above the ground, for a viewer anywhere (inside
/// the atmosphere, in orbit, or below the ground). Empty `(0, 0)` when the ray misses.
pub fn ray_segment(atm: &Atmosphere, r: f32, mu: f32) -> RaySegment {
    let atmosphere_hits = ray_sphere_intersect(r, mu, atm.top_radius);
    let ground_hits = ray_sphere_intersect(r, mu, atm.bottom_radius);
    let mut segment = RaySegment { start: 0.0, end: 0.0 };
    if r < atm.bottom_radius {
        segment.start = ground_hits.y;
        segment.end = atmosphere_hits.y;
    } else if r < atm.top_radius {
        segment.start = 0.0;
        segment.end = select(atmosphere_hits.y, ground_hits.x, ray_intersects_ground(atm, r, mu));
    } else {
        if mu >= 0.0 || atmosphere_hits.y < 0.0 {
            return segment;
        }
        segment.start = atmosphere_hits.x.max(0.0);
        segment.end = select(atmosphere_hits.y, ground_hits.x, ray_intersects_ground(atm, r, mu));
    }
    if segment.end < segment.start {
        return RaySegment { start: 0.0, end: 0.0 };
    }
    segment
}

// ---- Optical depth and transmittance ----------------------------------------------------------

/// Optical depth (per channel) along the ray through the atmosphere, midpoint rule with `steps`
/// samples over [`ray_segment`]: to the top, or to the ground if the ray hits it.
pub fn ray_optical_depth(atm: &Atmosphere, r: f32, mu: f32, steps: u32) -> Vec3 {
    let segment = ray_segment(atm, r, mu);
    let length_in_atmosphere = segment.end - segment.start;
    let mut optical_depth = Vec3::ZERO;
    if length_in_atmosphere <= 0.0 || steps == 0 {
        return optical_depth;
    }
    let dt = length_in_atmosphere / steps as f32;
    for i in 0..steps {
        let t = segment.start + dt * (i as f32 + MIDPOINT_RATIO);
        let h = local_altitude(atm, r, mu, t);
        optical_depth += extinction_at(atm, h) * dt;
    }
    optical_depth
}

/// Optical depth from `(r, mu)` to the top of the atmosphere along the ray, ignoring the planet
/// (a ray that would hit the ground goes on through it), midpoint rule with `steps` samples. For
/// `r` within `[bottom, top]`. This is what the transmittance LUT stores: every texel of the
/// parameterization is a ray to the top, including those tangent to the ground, where
/// [`ray_optical_depth`] would stop at the tangent point.
pub fn ray_optical_depth_to_top(atm: &Atmosphere, r: f32, mu: f32, steps: u32) -> Vec3 {
    let length_to_top = distance_to_top_atmosphere_boundary(atm, r, mu);
    let mut optical_depth = Vec3::ZERO;
    if length_to_top <= 0.0 || steps == 0 {
        return optical_depth;
    }
    let dt = length_to_top / steps as f32;
    for i in 0..steps {
        let t = dt * (i as f32 + MIDPOINT_RATIO);
        let h = local_altitude(atm, r, mu, t);
        optical_depth += extinction_at(atm, h) * dt;
    }
    optical_depth
}

/// `exp(-optical depth)` along the ray to the top of the atmosphere (to the ground when it hits
/// it): what Bruneton's transmittance LUT stores at `(r, mu)`.
pub fn transmittance_to_top(atm: &Atmosphere, r: f32, mu: f32, steps: u32) -> Vec3 {
    let od = ray_optical_depth(atm, r, mu, steps);
    Vec3::new((-od.x).exp(), (-od.y).exp(), (-od.z).exp())
}

/// Transmittance towards the sun: 0 if the planet blocks it, else to the top.
pub fn sun_transmittance(atm: &Atmosphere, r: f32, mu_sun: f32, steps: u32) -> Vec3 {
    if ray_intersects_ground(atm, r, mu_sun) {
        return Vec3::ZERO;
    }
    transmittance_to_top(atm, r, mu_sun, steps)
}

// ---- Bruneton's transmittance LUT parameterization --------------------------------------------

fn safe_div(a: f32, b: f32) -> f32 {
    select(0.0, a / b, b > 0.0)
}

/// `(r, mu)` to uv in [0, 1]^2 (Bruneton and Neyret 2008, section 4). `r` is clamped to
/// `[bottom, top]`, `mu` to `[-1, 1]`.
pub fn transmittance_lut_uv(atm: &Atmosphere, r: f32, mu: f32) -> Vec2 {
    let bottom = atm.bottom_radius;
    let top = atm.top_radius;
    let big_h = ((top - bottom) * (top + bottom)).max(0.0).sqrt();
    let rc = r.clamp(bottom, top.max(bottom));
    let muc = mu.clamp(-1.0, 1.0);
    let rho = ((rc - bottom) * (rc + bottom)).max(0.0).sqrt();
    let d = distance_to_top_atmosphere_boundary(atm, rc, muc);
    let d_min = top - rc;
    let d_max = rho + big_h;
    Vec2::new(safe_div(d - d_min, d_max - d_min), safe_div(rho, big_h))
}

/// Inverse of [`transmittance_lut_uv`]: `(r, mu)` from uv.
pub fn transmittance_lut_r_mu(atm: &Atmosphere, uv: Vec2) -> Vec2 {
    let bottom = atm.bottom_radius;
    let top = atm.top_radius;
    let big_h = ((top - bottom) * (top + bottom)).max(0.0).sqrt();
    let rho = big_h * saturate(uv.y);
    let r = (rho * rho + bottom * bottom).sqrt();
    let d_min = top - r;
    let d_max = rho + big_h;
    let d = d_min + saturate(uv.x) * (d_max - d_min);
    let mut mu = 1.0;
    if d > 0.0 && r > 0.0 {
        mu = (big_h * big_h - rho * rho - d * d) / (2.0 * r * d);
    }
    Vec2::new(r, mu.clamp(-1.0, 1.0))
}

// ---- LUT texel mapping ------------------------------------------------------------------------

/// Unit coordinate (0 = first texel's centre, 1 = last's) to uv of a texture of `resolution` texels.
pub fn unit_to_sub_uvs(val: Vec2, resolution: Vec2) -> Vec2 {
    (val * (resolution - 1.0) + 0.5) / resolution
}

/// Inverse of [`unit_to_sub_uvs`].
pub fn sub_uvs_to_unit(val: Vec2, resolution: Vec2) -> Vec2 {
    (val - 0.5 / resolution) * (resolution / (resolution - 1.0))
}

// ---- Multiple scattering ----------------------------------------------------------------------

pub fn multiscattering_lut_uv(atm: &Atmosphere, r: f32, mu_sun: f32, resolution: Vec2) -> Vec2 {
    let u = 0.5 + 0.5 * mu_sun;
    let v = saturate(safe_div(r - atm.bottom_radius, atm.top_radius - atm.bottom_radius));
    unit_to_sub_uvs(Vec2::new(u, v), resolution)
}

/// Inverse of [`multiscattering_lut_uv`]: `(r, mu_sun)`.
pub fn multiscattering_lut_r_mu(atm: &Atmosphere, uv: Vec2, resolution: Vec2) -> Vec2 {
    let adj = sub_uvs_to_unit(uv, resolution);
    let r = mix(atm.bottom_radius, atm.top_radius, adj.y);
    let mu = adj.x * 2.0 - 1.0;
    Vec2::new(r, mu)
}

/// Bevy's r2 sequence in [0, 1)^2.
pub fn s2_sequence(n: u32) -> Vec2 {
    let v = 0.5 + n as f32 * PHI_2;
    Vec2::new(fract(v.x), fract(v.y))
}

/// Lambert equal-area mapping of [0, 1]^2 to the unit sphere (polar axis z, as in Bevy).
pub fn uv_to_sphere(uv: Vec2) -> Vec3 {
    let phi = ATM_TAU * uv.y;
    let sin_lambda = 2.0 * uv.x - 1.0;
    let cos_lambda = (1.0 - sin_lambda * sin_lambda).sqrt();
    Vec3::new(cos_lambda * phi.cos(), cos_lambda * phi.sin(), sin_lambda)
}

/// One view direction's contribution to the multiple-scattering integrals: `l_2` the radiance of
/// single-scattered (isotropic phase) plus ground-reflected sun light, `f_ms` the transfer factor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiscatteringSample {
    pub l_2: Vec3,
    pub f_ms: Vec3,
}

/// Contribution of the view direction `ray_dir` at the point `(0, r, 0)` for a sun along
/// `light_dir`, with `steps` samples along the view ray and `transmittance_steps` per sun ray
/// (reference path: the LUT version reads a texture instead of integrating).
pub fn multiscattering_dir(atm: &Atmosphere, r: f32, light_dir: Vec3, ray_dir: Vec3, steps: u32, transmittance_steps: u32) -> MultiscatteringSample {
    let mu_view = ray_dir.y;
    let t_max = max_atmosphere_distance(atm, r, mu_view);
    let dt = t_max / steps.max(1) as f32;
    let mut optical_depth = Vec3::ZERO;
    let mut l_2 = Vec3::ZERO;
    let mut f_ms = Vec3::ZERO;
    let mut throughput = Vec3::ONE;
    for i in 0..steps {
        let t = dt * (i as f32 + 0.5);
        let h = local_altitude(atm, r, mu_view, t);
        let local_r = atm.bottom_radius + h;
        let local_up = (Vec3::new(0.0, r, 0.0) + t * ray_dir).normalize();
        let scattering = scattering_at(atm, h);
        let extinction = scattering + absorption_at(atm, h);
        let sample_optical_depth = extinction * dt;
        let sample_transmittance = Vec3::new((-sample_optical_depth.x).exp(), (-sample_optical_depth.y).exp(), (-sample_optical_depth.z).exp());
        optical_depth += sample_optical_depth;
        let ms_int = (scattering - scattering * sample_transmittance) / extinction.max(MIN_EXTINCTION);
        f_ms += throughput * ms_int;
        let mu_light = light_dir.dot(local_up);
        let s = scattering * sun_transmittance(atm, local_r, mu_light, transmittance_steps) * ATM_FRAC_1_4PI;
        let s_int = (s - s * sample_transmittance) / extinction.max(MIN_EXTINCTION);
        l_2 += throughput * s_int;
        throughput *= sample_transmittance;
        if throughput.cmplt(Vec3::splat(0.001)).all() {
            break;
        }
    }
    if ray_intersects_ground(atm, r, mu_view) {
        let ground_up = (Vec3::new(0.0, r, 0.0) + t_max * ray_dir).normalize();
        let mu_light = light_dir.dot(ground_up);
        let to_light = sun_transmittance(atm, atm.bottom_radius, mu_light, transmittance_steps);
        let t_ground = Vec3::new((-optical_depth.x).exp(), (-optical_depth.y).exp(), (-optical_depth.z).exp());
        l_2 += to_light * t_ground * mu_light.max(0.0) * atm.ground_albedo * ATM_FRAC_1_PI;
    }
    MultiscatteringSample { l_2, f_ms }
}

/// `psi_ms` of Hillaire's equation 10 at `(r, mu_sun)`: `L_2 / (1 - F_ms)` averaged over `dirs`
/// directions (Bevy uses 64) of [`s2_sequence`] through [`uv_to_sphere`]. Multiply by the local
/// scattering coefficient and the sun's illuminance for the multiple-scattering radiance.
pub fn multiscattering_psi(atm: &Atmosphere, r: f32, mu_sun: f32, dirs: u32, steps: u32, transmittance_steps: u32) -> Vec3 {
    let light_dir = Vec3::new(0.0, mu_sun, -(1.0 - mu_sun * mu_sun).max(0.0).sqrt());
    let mut l_2 = Vec3::ZERO;
    let mut f_ms = Vec3::ZERO;
    for n in 0..dirs {
        let ray_dir = uv_to_sphere(s2_sequence(n));
        let ms = multiscattering_dir(atm, r, light_dir, ray_dir, steps, transmittance_steps);
        l_2 += ms.l_2;
        f_ms += ms.f_ms;
    }
    let weight = 1.0 / dirs.max(1) as f32;
    l_2 *= weight;
    f_ms *= weight;
    l_2 / (Vec3::ONE - f_ms).max(Vec3::splat(MIN_ONE_MINUS_F_MS))
}

// ---- Sky-view LUT parameterization ------------------------------------------------------------

/// Zenith angle of the horizon seen from radius `r`, radians in `[pi/2, pi]`.
pub fn horizon_zenith(atm: &Atmosphere, r: f32) -> f32 {
    let rc = r.max(atm.bottom_radius);
    let v_horizon = ((rc - atm.bottom_radius) * (rc + atm.bottom_radius)).max(0.0).sqrt();
    let cos_beta = safe_div(v_horizon, rc);
    ATM_PI - cos_beta.clamp(-1.0, 1.0).acos()
}

/// `(view zenith, azimuth in [-pi, pi])` to uv, with Hillaire's non-linear latitude mapping.
pub fn sky_view_lut_uv(atm: &Atmosphere, r: f32, view_zenith: f32, azimuth: f32, resolution: Vec2) -> Vec2 {
    let u = azimuth / ATM_TAU + 0.5;
    let l = view_zenith - horizon_zenith(atm, r);
    let sgn = sign(l);
    let v = 0.5 + 0.5 * sgn * (l.abs() / ATM_HALF_PI).sqrt();
    unit_to_sub_uvs(Vec2::new(u, v), resolution)
}

/// Inverse of [`sky_view_lut_uv`]: `(view zenith, azimuth)`. The v axis is flipped against the
/// texture rows, as in Bevy.
pub fn sky_view_lut_zenith_azimuth(atm: &Atmosphere, r: f32, uv: Vec2, resolution: Vec2) -> Vec2 {
    let adj = sub_uvs_to_unit(Vec2::new(uv.x, 1.0 - uv.y), resolution);
    let azimuth = (adj.x - 0.5) * ATM_TAU;
    let t = (2.0 * (adj.y - 0.5)).abs();
    let c = adj.y - 0.5;
    let sgn = sign(c);
    let l = sgn * ATM_HALF_PI * t * t;
    Vec2::new(horizon_zenith(atm, r) - l, azimuth)
}

/// Unit direction, up +y: `(sin(az) sin(zenith), cos(zenith), -cos(az) sin(zenith))`.
pub fn zenith_azimuth_to_dir(zenith: f32, azimuth: f32) -> Vec3 {
    let sin_zenith = zenith.sin();
    Vec3::new(azimuth.sin() * sin_zenith, zenith.cos(), -azimuth.cos() * sin_zenith)
}

/// Inverse of [`zenith_azimuth_to_dir`] for a unit direction: `(zenith, azimuth)`.
pub fn dir_to_zenith_azimuth(dir: Vec3) -> Vec2 {
    Vec2::new(dir.y.clamp(-1.0, 1.0).acos(), dir.x.atan2(-dir.z))
}

// ---- Raymarch (reference for `lighting::atmosphere::atmosphere_raymarch`) ---------------------

/// In-scattered luminance and transmittance along a marched segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtmosphereRaymarch {
    /// Luminance scattered towards the viewer, in the units of the sun's illuminance per steradian
    /// (lux in, nits out).
    pub luminance: Vec3,
    /// Transmittance of the whole marched segment (1 if nothing was marched).
    pub transmittance: Vec3,
}

/// Hillaire-style single-sun raymarch: the reference of the WGSL `atmosphere_raymarch`, with the
/// two LUT reads replaced by closures so a test can pass exact integrals.
///
/// `pos` is the viewer relative to the planet's centre (metres), `ray_dir` and `sun_dir` unit
/// vectors (`sun_dir` towards the sun), `t_max` the furthest distance to march (use `f32::MAX`
/// for the whole ray), `sun_illuminance` lux times colour, `steps` midpoint samples over the part
/// of the ray in the atmosphere. With `include_ground`, a ray that reaches the ground (within
/// `t_max`) adds the sun light the Lambert ground reflects towards the viewer. `transmittance(r,
/// mu)` is the transmittance to the top (0 when the planet blocks the ray), `multiscattering(r,
/// mu_sun)` is psi_ms.
///
/// Per sample: `L += T * (S - S e^{-ext dt}) / ext` with `S = E (phase scattering T_sun + psi
/// scattering)`, which is Hillaire's energy-conserving integral (eq. 6) with his multiple
/// scattering term (eq. 10). Samples are at the middle of each step (Bevy samples at 0.3).
#[allow(clippy::too_many_arguments)]
pub fn atmosphere_raymarch_with(
    atm: &Atmosphere,
    pos: Vec3,
    ray_dir: Vec3,
    t_max: f32,
    sun_dir: Vec3,
    sun_illuminance: Vec3,
    steps: u32,
    include_ground: bool,
    transmittance: &dyn Fn(f32, f32) -> Vec3,
    multiscattering: &dyn Fn(f32, f32) -> Vec3,
) -> AtmosphereRaymarch {
    let r0 = pos.length();
    let up0 = pos / r0;
    let mu = ray_dir.dot(up0);
    let segment = ray_segment(atm, r0, mu);
    let t_start = segment.start;
    let t_end = segment.end.min(t_max);
    let mut luminance = Vec3::ZERO;
    let mut throughput = Vec3::ONE;
    if t_end <= t_start || steps == 0 {
        return AtmosphereRaymarch { luminance, transmittance: throughput };
    }
    let dt = (t_end - t_start) / steps as f32;
    let cos_theta = sun_dir.dot(ray_dir);
    for i in 0..steps {
        let t = t_start + dt * (i as f32 + MIDPOINT_RATIO);
        let h = local_altitude(atm, r0, mu, t);
        let r = atm.bottom_radius + h;
        let up = (pos + ray_dir * t).normalize();
        let mu_light = sun_dir.dot(up);
        let scattering = scattering_at(atm, h);
        let extinction = scattering + absorption_at(atm, h);
        let sample_transmittance = Vec3::new((-extinction.x * dt).exp(), (-extinction.y * dt).exp(), (-extinction.z * dt).exp());
        let to_sun = transmittance(r, mu_light);
        let psi = multiscattering(r, mu_light);
        let source = sun_illuminance * (scattering_phase_at(atm, h, cos_theta) * to_sun + psi * scattering);
        let integral = (source - source * sample_transmittance) / extinction.max(MIN_EXTINCTION);
        luminance += throughput * integral;
        throughput *= sample_transmittance;
    }
    if include_ground && ray_intersects_ground(atm, r0, mu) && segment.end <= t_max {
        let ground_up = (pos + ray_dir * segment.end).normalize();
        let mu_light = sun_dir.dot(ground_up);
        let to_sun = transmittance(atm.bottom_radius, mu_light);
        luminance += throughput * to_sun * mu_light.max(0.0) * atm.ground_albedo * ATM_FRAC_1_PI * sun_illuminance;
    }
    AtmosphereRaymarch { luminance, transmittance: throughput }
}
