// Physically based atmosphere math for planets of any size and composition: medium densities,
// phase functions, ray/sphere geometry, Bruneton's transmittance-LUT parameterization, Hillaire's
// multiple-scattering term and sky-view-LUT parameterization. Level 0 shader library.
//
// PURE FUNCTIONS ONLY: no bindings, no textures, no entry points, no imports, no conditional
// compilation. The renderer wires LUT textures and passes elsewhere. The Rust mirror is
// `shaders::atmosphere` (same functions, same operation order, same decimal constants); the GPU
// conformance test (tools/conformance/tests/atmosphere.rs) compares the two. Names are unprefixed
// (as in brdf.wesl); import what you use (`import shaders::atmosphere::{Atmosphere, ...};`).
//
// UNITS: SI. Lengths and radii in METRES, coefficients in 1/metre, albedo and densities
// dimensionless, angles in radians, spectral quantities as linear RGB. Radii are measured from
// the planet's centre ("r"); "altitude" (`h`) is r - bottom_radius. `mu` is the cosine of the
// zenith angle of a ray against the local up (the planet normal at the ray's current position).
// Nothing here assumes Earth: every radius, scale height and coefficient is a field of
// `Atmosphere`, and a planet without an atmosphere (all coefficients zero) is a valid input.
//
// SOURCE AND LICENCE
//   Bevy v0.20.1 (tag), commit a0577b5c6a7b208719dd761c5c6a7a539e472a97,
//   https://github.com/bevyengine/bevy, MIT OR Apache-2.0 (MIT elected; third_party/bevy/LICENSE-MIT),
//   crates/bevy_pbr/src/atmosphere/ and crates/bevy_light/src/atmosphere.rs.
//   The transmittance-LUT parameterization (`transmittance_lut_uv`, `transmittance_lut_r_mu`,
//   `distance_to_top_atmosphere_boundary`, `distance_to_bottom_atmosphere_boundary`,
//   `ray_intersects_ground`) is Eric Bruneton's code (BSD-3-Clause, Copyright (c) 2008 INRIA,
//   (c) 2017 Eric Bruneton) as carried in Bevy's bruneton_functions.wesl; its notice is
//   reproduced below.
//   THIS FILE IS A MODIFIED TRANSLATION (Bevy's WESL against ECS-bound uniforms, textures and a
//   density-LUT medium, to pure functions over a parameter struct with analytic densities).
//   Algorithms: Hillaire 2020, "A Scalable and Production Ready Sky and Atmosphere Rendering
//   Technique" (EGSR); Bruneton and Neyret 2008, "Precomputed Atmospheric Scattering".
//
//   Bevy name (file)                                   -> name here
//   Atmosphere (types.wesl; inner_radius, outer_radius, ground_albedo, medium asset)
//                                                      -> Atmosphere (+ the medium's terms, see below)
//   ScatteringMedium::earth (bevy_light atmosphere.rs) -> Atmosphere::earth() (Rust), the three terms
//                                                         as analytic densities
//   Falloff::Exponential, Falloff::Tent                -> exponential_density, tent_density
//   PhaseFunction::{Rayleigh, Mie, Isotropic}::sample  -> rayleigh_phase, mie_phase, isotropic_phase
//   ray_sphere_intersect (bevy_render maths.wesl)      -> ray_sphere_intersect
//   get_local_r (functions)                            -> local_radius
//   bruneton: distance_to_top_atmosphere_boundary, distance_to_bottom_atmosphere_boundary,
//   ray_intersects_ground                              -> same names (take the Atmosphere)
//   max_atmosphere_distance (functions)                -> max_atmosphere_distance
//   get_raymarch_segment (functions)                   -> ray_segment
//   bruneton: transmittance_lut_r_mu_to_uv             -> transmittance_lut_uv
//   bruneton: transmittance_lut_uv_to_r_mu             -> transmittance_lut_r_mu
//   transmittance_lut.wesl ray_optical_depth           -> ray_optical_depth
//   (the LUT read at the end of sample_transmittance_lut)
//                                                      -> transmittance_to_top (integrates instead)
//   multiscattering_lut_r_mu_to_uv / _uv_to_r_mu       -> multiscattering_lut_uv / multiscattering_lut_r_mu
//   unit_to_sub_uvs / sub_uvs_to_unit                  -> same names
//   multiscattering_lut.wesl s2_sequence, uv_to_sphere -> same names
//   multiscattering_lut.wesl sample_multiscattering_dir-> multiscattering_dir
//   multiscattering_lut.wesl main (reduction, eq. 10)  -> multiscattering_psi
//   sky_view_lut_r_mu_azimuth_to_uv                    -> sky_view_lut_uv
//   sky_view_lut_uv_to_zenith_azimuth                  -> sky_view_lut_zenith_azimuth
//   zenith_azimuth_to_ray_dir                          -> zenith_azimuth_to_dir
//   (the atan2/acos at the top of sample_sky_view_lut) -> dir_to_zenith_azimuth
//
// DEVIATIONS FROM BEVY (each changes results or the contract; none is cosmetic)
//   1. Generalised medium. Bevy samples a baked density LUT of an asset; here the medium is three
//      analytic terms: Rayleigh (exponential, no absorption, Rayleigh phase), Mie (exponential,
//      scattering + absorption, Henyey-Greenstein phase), and one absorber (tent profile, no
//      scattering: ozone-like). All lengths are physical metres. Bevy's `ScatteringMedium::earth`
//      normalises its falloffs to an assumed 60 km atmosphere while `Atmosphere::earth` is 100 km
//      high, so its effective scale heights are 13.3 km and 2 km; here the scale heights are the
//      physical 8 km and 1.2 km of Hillaire's paper. The ozone tent is centred at 25 km, 30 km
//      wide (Hillaire).
//   2. Earth Mie: Hillaire's coefficients are scattering 3.996e-6, absorption 0.444e-6 per metre
//      (extinction 4.44e-6, single-scattering albedo 0.9). Bevy's `earth` has them the other way
//      round (scattering 0.444e-6, absorption 3.996e-6), which is a typo-like swap; Hillaire's are
//      used (see `Atmosphere::earth` in the mirror).
//   3. Densities are exactly zero above the top radius and use altitude clamped at 0 below the
//      ground; a zero scale height or width gives zero density (no division by zero), so a
//      parameter set with all coefficients zero (no atmosphere) is finite everywhere.
//   4. Optical depth is integrated with the plain midpoint rule over the ray's atmosphere
//      segment (`ray_segment`). Bevy's LUT shaders sample at 0.3 of each step and weight each
//      sample by the gap to the previous one (first step 0.3 long), a first-order scheme that is
//      off by a few percent at 40 steps; this is the reference path, so it is the accurate rule.
//      Bevy's integration range starts at the ray origin even when it is outside the atmosphere;
//      here it starts at the entry point, so orbital viewers cost no wasted samples.
//   5. `ray_segment` returns an empty segment, not uninitialised memory, for a ray that misses. A
//      viewer at or above the top sphere gets an empty segment unless the ray looks down at it; Bevy
//      tests the sign of the entry distance, which flips on rounding noise for a viewer exactly at
//      the top and turns a ray that enters at t = 0 into a miss.
//   6. Multiple scattering: (a) Bevy builds the sun direction as normalize(0, mu, -1), whose
//      cosine against up is mu / sqrt(1 + mu^2), not mu; here it is (0, mu, -sqrt(1 - mu^2)).
//      (b) Bevy's ground term is albedo * E_perp * max(mu_light, 0) without the Lambert 1/pi that
//      its single-scattering ground term has; the radiance is albedo / pi * E, and so it is here.
//      (c) 1 - F_ms is floored at 1e-4 (a purely scattering, optically thick medium would give
//      F_ms = 1 and a division by zero). (d) The transmittance towards the sun is integrated
//      (`sun_transmittance`) instead of read from a LUT, and is skipped when the planet blocks
//      the sun, which Bevy multiplies to 0 afterwards.
//   7. Sky-view: Bevy's fast_acos_4 / fast_atan2 polynomials (7e-5 rad error) are replaced by acos
//      and atan2. The mapping's derivative is infinite at the horizon, so an approximation of
//      that size shows up as a visible band and breaks the uv round trip.
//   8. `unit_to_sub_uvs` is the exact inverse of `sub_uvs_to_unit` (texel i of n at unit i/(n-1)):
//      uv = (unit * (n - 1) + 0.5) / n. Bevy (and Unreal) use (unit + 0.5/n) * n/(n+1), which is
//      not the inverse of the function they pair it with and puts the edges off by up to 1/(2n^2).
//   9. `transmittance_lut_uv` clamps r to [bottom, top] and mu to [-1, 1] (Bevy ignores r outside).
//      Like Bevy it returns raw [0, 1] uv, without a half-texel remap.
//  10. Differences of squares are evaluated as products of differences: the ray/sphere discriminant
//      q^2 + (radius - r)(radius + r) instead of r^2 (mu^2 - 1) + radius^2, the roots by the
//      stable quadratic formula (the small root from the product of the roots), the horizon
//      distance sqrt((r - R)(r + R)) and the LUT's H. Same algebra; in f32 with planetary radii
//      (r^2 ~ 4e13, ulp 4e6) the originals lose most digits for rays near the surface, the top
//      boundary or the horizon, which is where the LUT needs them. The inverse LUT's mu keeps
//      Bevy's H^2 - rho^2 - d^2 form, whose inputs are exact where r = sqrt(rho^2 + R^2) is not.
//  11. Altitudes along a ray come from `local_altitude`, not from r_t - R (see there). In the
//      multiple-scattering integrand the radius handed to the sun ray is bottom + that altitude.
//
// BRUNETON LICENCE NOTICE (verbatim from bruneton_functions.wesl of the Bevy commit above; it
// covers the transmittance-LUT parameterization functions named in SOURCE AND LICENCE, and must
// ship with binaries that embed this text):
//   | Copyright (c) 2017 Eric Bruneton
//   | All rights reserved.
//   |
//   | Redistribution and use in source and binary forms, with or without
//   | modification, are permitted provided that the following conditions
//   | are met:
//   | 1. Redistributions of source code must retain the above copyright
//   |    notice, this list of conditions and the following disclaimer.
//   | 2. Redistributions in binary form must reproduce the above copyright
//   |    notice, this list of conditions and the following disclaimer in the
//   |    documentation and/or other materials provided with the distribution.
//   | 3. Neither the name of the copyright holders nor the names of its
//   |    contributors may be used to endorse or promote products derived from
//   |    this software without specific prior written permission.
//   |
//   | THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
//   | AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
//   | IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
//   | ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
//   | LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
//   | CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
//   | SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
//   | INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
//   | CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
//   | ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
//   | THE POSSIBILITY OF SUCH DAMAGE.
//   |
//   | Precomputed Atmospheric Scattering
//   | Copyright (c) 2008 INRIA
//   | All rights reserved.
//   |
//   | Redistribution and use in source and binary forms, with or without
//   | modification, are permitted provided that the following conditions
//   | are met:
//   | 1. Redistributions of source code must retain the above copyright
//   |    notice, this list of conditions and the following disclaimer.
//   | 2. Redistributions in binary form must reproduce the above copyright
//   |    notice, this list of conditions and the following disclaimer in the
//   |    documentation and/or other materials provided with the distribution.
//   | 3. Neither the name of the copyright holders nor the names of its
//   |    contributors may be used to endorse or promote products derived from
//   |    this software without specific prior written permission.
//   |
//   | THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
//   | AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
//   | IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
//   | ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
//   | LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
//   | CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
//   | SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
//   | INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
//   | CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
//   | ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
//   | THE POSSIBILITY OF SUCH DAMAGE.
//
// CONVENTIONS
//   Light: `light_dir` and `to_light` point TOWARDS the light. A phase function's `cos_theta` is
//   dot(to_light, ray_dir) where `ray_dir` points away from the viewer (Bevy's neg_LdotV): +1
//   when looking at the sun. Radiometry: the sun's illuminance is 1 (callers multiply by it).
//   Transmittance along a ray that hits the ground is to the ground (the Bevy LUT convention), not
//   zero; callers shadow with `ray_intersects_ground`.

// ---- Constants -------------------------------------------------------------------------------

const ATM_PI: f32 = 3.1415926535897932;
const ATM_HALF_PI: f32 = 1.5707963267948966;
const ATM_TAU: f32 = 6.2831853071795865;
const ATM_FRAC_1_4PI: f32 = 0.07957747154594767;
const ATM_FRAC_3_16PI: f32 = 0.05968310365946075;
const ATM_FRAC_1_PI: f32 = 0.3183098861837907;
// Floor of the extinction in `(s - s T) / extinction` (Bevy MIN_EXTINCTION): the quotient is 0
// where the medium is empty.
const MIN_EXTINCTION: vec3f = vec3f(1e-12);
// Floor of 1 - F_ms in the multiple-scattering geometric series (deviation 6c).
const MIN_ONE_MINUS_F_MS: f32 = 1e-4;
// Fraction of a step at which the integrators sample (midpoint rule, deviation 4).
const MIDPOINT_RATIO: f32 = 0.5;
// Bevy's r2 low-discrepancy sequence constants (multiscattering_lut.wesl PHI_2).
const PHI_2: vec2f = vec2f(1.3247179572447460, 1.7548776662466928);

// ---- The planet's atmosphere -----------------------------------------------------------------

// 96 bytes, six 16-byte rows, no implicit padding (the Rust mirror `AtmosphereGpu` has the same
// layout). Valid for uniform and storage buffers. Coefficients are 1/m at density 1 (sea level of
// each term); a coefficient set of all zeros is the airless planet.
struct Atmosphere {
    // Rayleigh: molecules, exponential density, no absorption, Rayleigh phase.
    rayleigh_scattering: vec3f,
    rayleigh_scale_height: f32,
    // Mie: aerosols/dust, exponential density, Henyey-Greenstein phase with asymmetry g.
    mie_scattering: vec3f,
    mie_scale_height: f32,
    mie_absorption: vec3f,
    mie_asymmetry: f32,
    // One pure absorber (ozone): tent density of the given altitude centre and full width, peak 1.
    absorber_absorption: vec3f,
    absorber_center: f32,
    // Lambert albedo of the ground, linear RGB.
    ground_albedo: vec3f,
    absorber_width: f32,
    // Radii from the planet's centre, metres. top_radius >= bottom_radius.
    bottom_radius: f32,
    top_radius: f32,
    _pad0: f32,
    _pad1: f32,
}

// ---- Densities, extinction, scattering -------------------------------------------------------

// exp(-h / scale_height) for h >= 0; 0 for a scale height <= 0 (a medium that is not there).
fn exponential_density(h: f32, scale_height: f32) -> f32 {
    if scale_height <= 0.0 {
        return 0.0;
    }
    return exp(-max(h, 0.0) / scale_height);
}

// 1 at `center`, falling linearly to 0 at center +- width / 2; 0 for a width <= 0.
fn tent_density(h: f32, center: f32, width: f32) -> f32 {
    if width <= 0.0 {
        return 0.0;
    }
    return max(1.0 - abs(h - center) / (0.5 * width), 0.0);
}

// Height of the atmosphere, top_radius - bottom_radius.
fn atmosphere_thickness(atm: Atmosphere) -> f32 {
    return max(atm.top_radius - atm.bottom_radius, 0.0);
}

// 1 inside the atmosphere's shell, 0 above it (deviation 3).
fn shell_mask(atm: Atmosphere, h: f32) -> f32 {
    return select(0.0, 1.0, h <= atmosphere_thickness(atm));
}

fn rayleigh_density(atm: Atmosphere, h: f32) -> f32 {
    return exponential_density(h, atm.rayleigh_scale_height) * shell_mask(atm, h);
}

fn mie_density(atm: Atmosphere, h: f32) -> f32 {
    return exponential_density(h, atm.mie_scale_height) * shell_mask(atm, h);
}

fn absorber_density(atm: Atmosphere, h: f32) -> f32 {
    return tent_density(h, atm.absorber_center, atm.absorber_width) * shell_mask(atm, h);
}

// Scattering coefficient at altitude h, 1/m, without the phase function.
fn scattering_at(atm: Atmosphere, h: f32) -> vec3f {
    return rayleigh_density(atm, h) * atm.rayleigh_scattering + mie_density(atm, h) * atm.mie_scattering;
}

// Absorption coefficient at altitude h, 1/m.
fn absorption_at(atm: Atmosphere, h: f32) -> vec3f {
    return mie_density(atm, h) * atm.mie_absorption + absorber_density(atm, h) * atm.absorber_absorption;
}

// Extinction coefficient (scattering + absorption) at altitude h, 1/m.
fn extinction_at(atm: Atmosphere, h: f32) -> vec3f {
    return scattering_at(atm, h) + absorption_at(atm, h);
}

// ---- Phase functions (per steradian; each integrates to 1 over the sphere) -------------------

fn isotropic_phase() -> f32 {
    return ATM_FRAC_1_4PI;
}

// 3 / (16 pi) (1 + cos^2).
fn rayleigh_phase(cos_theta: f32) -> f32 {
    return ATM_FRAC_3_16PI * (1.0 + cos_theta * cos_theta);
}

// Henyey-Greenstein, which Bevy uses for Mie (Hillaire's paper used Cornette-Shanks):
// (1 - g^2) / (4 pi (1 + g^2 - 2 g cos)^1.5). g > 0 scatters forwards.
fn mie_phase(g: f32, cos_theta: f32) -> f32 {
    let denom = 1.0 + g * g - 2.0 * g * cos_theta;
    return ATM_FRAC_1_4PI * (1.0 - g * g) / (denom * sqrt(denom));
}

// Scattering coefficient times phase at altitude h, 1/(m sr): what a sky-view or aerial-view
// raymarch multiplies the sun's illuminance and transmittance by.
fn scattering_phase_at(atm: Atmosphere, h: f32, cos_theta: f32) -> vec3f {
    return rayleigh_density(atm, h) * atm.rayleigh_scattering * rayleigh_phase(cos_theta) + mie_density(atm, h) * atm.mie_scattering * mie_phase(atm.mie_asymmetry, cos_theta);
}

// ---- Ray and sphere geometry -----------------------------------------------------------------
// A ray starts at radius r with cosine mu to the local up; its distance to the planet's centre at
// distance t is local_radius(r, mu, t).

// Discriminant of the ray/sphere quadratic, q^2 + (radius - r)(radius + r) with q = -r mu: radius^2
// - r^2 (1 - mu^2) without forming r^2 ~ 4e13 (deviation 10).
fn sphere_discriminant(r: f32, mu: f32, radius: f32) -> f32 {
    let q = r * mu;
    return q * q + (radius - r) * (radius + r);
}

// The two roots (near, far) of the ray/sphere quadratic t^2 + 2 r mu t + r^2 - radius^2, for a ray
// that meets the sphere (the discriminant is clamped to 0 otherwise). The root that would be a
// difference of nearly equal numbers is computed from the product of the roots, -(radius - r)
// (radius + r), so a ray starting on the sphere has an exact 0 root and short distances near the
// surface or the top are accurate (deviation 10).
fn sphere_roots(r: f32, mu: f32, radius: f32) -> vec2f {
    let q = -r * mu;
    let d = (radius - r) * (radius + r);
    let s = sqrt(max(q * q + d, 0.0));
    if q >= 0.0 {
        let far = q + s;
        return vec2f(select(0.0, -d / far, far > 0.0), far);
    }
    let near = q - s;
    return vec2f(near, -d / near);
}

// Both intersections (t0, t1), t0 <= t1, of the ray with the sphere of `radius` about the centre;
// (-1, -1) when it misses. t may be negative (sphere behind the ray).
fn ray_sphere_intersect(r: f32, mu: f32, radius: f32) -> vec2f {
    if sphere_discriminant(r, mu, radius) < 0.0 {
        return vec2f(-1.0);
    }
    return sphere_roots(r, mu, radius);
}

// Distance from the centre at distance t along the ray.
fn local_radius(r: f32, mu: f32, t: f32) -> f32 {
    return sqrt(max(t * t + 2.0 * r * mu * t + r * r, 0.0));
}

// Altitude above the ground of the point at distance t along the ray (deviation 11): the exact
// identity r_t - R = (r_t^2 - R^2) / (r_t + R) with r_t^2 - R^2 = (r - R)(r + R) + t (2 r mu + t).
// Computing r_t - R directly subtracts two numbers near 6.4e6 that f32 holds to 0.5 m, which is a
// 4e-4 error in a 1.2 km scale-height density and differs between CPU and GPU; this has 1e-7.
fn local_altitude(atm: Atmosphere, r: f32, mu: f32, t: f32) -> f32 {
    let numerator = (r - atm.bottom_radius) * (r + atm.bottom_radius) + t * (2.0 * r * mu + t);
    return numerator / (local_radius(r, mu, t) + atm.bottom_radius);
}

// Distance along the ray to the far intersection with the top sphere, for a ray starting inside it;
// 0 when there is none ahead (Bruneton).
fn distance_to_top_atmosphere_boundary(atm: Atmosphere, r: f32, mu: f32) -> f32 {
    return max(sphere_roots(r, mu, atm.top_radius).y, 0.0);
}

// Distance along the ray to the near intersection with the bottom sphere (meaningful when the ray
// hits the ground, see `ray_intersects_ground`); 0 otherwise.
fn distance_to_bottom_atmosphere_boundary(atm: Atmosphere, r: f32, mu: f32) -> f32 {
    return max(sphere_roots(r, mu, atm.bottom_radius).x, 0.0);
}

// Whether a ray going downwards (mu < 0) meets the ground sphere ahead of it.
fn ray_intersects_ground(atm: Atmosphere, r: f32, mu: f32) -> bool {
    return mu < 0.0 && sphere_discriminant(r, mu, atm.bottom_radius) >= 0.0;
}

// Length of the ray's path within the atmosphere for a viewer inside it: to the top, or to the
// ground if the ray hits it (Bevy's LUT convention).
fn max_atmosphere_distance(atm: Atmosphere, r: f32, mu: f32) -> f32 {
    let t_top = distance_to_top_atmosphere_boundary(atm, r, mu);
    let t_bottom = distance_to_bottom_atmosphere_boundary(atm, r, mu);
    return select(t_top, t_bottom, ray_intersects_ground(atm, r, mu));
}

struct RaySegment {
    start: f32,
    end: f32,
}

// The part of the ray inside the atmosphere and above the ground, [start, end] in metres along the
// ray, for a viewer anywhere: inside the atmosphere (start 0), in orbit (start at the entry
// point), or below the ground (start at the ground's far side). Empty (0, 0) when the ray misses.
fn ray_segment(atm: Atmosphere, r: f32, mu: f32) -> RaySegment {
    let atmosphere_hits = ray_sphere_intersect(r, mu, atm.top_radius);
    let ground_hits = ray_sphere_intersect(r, mu, atm.bottom_radius);
    var segment = RaySegment(0.0, 0.0);
    if r < atm.bottom_radius {
        segment.start = ground_hits.y;
        segment.end = atmosphere_hits.y;
    } else if r < atm.top_radius {
        segment.start = 0.0;
        segment.end = select(atmosphere_hits.y, ground_hits.x, ray_intersects_ground(atm, r, mu));
    } else {
        // A viewer at or above the top sees the atmosphere only when looking down at it. (Tested
        // on mu, not on the sign of the entry distance, which is rounding noise for a viewer at
        // the top: Bevy's `atmosphere_intersections.x < 0` turns a ray that enters at t = 0 into
        // a miss.)
        if mu >= 0.0 || atmosphere_hits.y < 0.0 {
            return segment;
        }
        segment.start = max(atmosphere_hits.x, 0.0);
        segment.end = select(atmosphere_hits.y, ground_hits.x, ray_intersects_ground(atm, r, mu));
    }
    if segment.end < segment.start {
        return RaySegment(0.0, 0.0);
    }
    return segment;
}

// ---- Optical depth and transmittance ---------------------------------------------------------

// Optical depth (per channel) along the ray from (r, mu) through the atmosphere, midpoint rule
// with `steps` samples over `ray_segment`: to the top of the atmosphere, or to the ground if the
// ray hits it. 0 for a ray that misses the atmosphere.
fn ray_optical_depth(atm: Atmosphere, r: f32, mu: f32, steps: u32) -> vec3f {
    let segment = ray_segment(atm, r, mu);
    let length_in_atmosphere = segment.end - segment.start;
    var optical_depth = vec3f(0.0);
    if length_in_atmosphere <= 0.0 || steps == 0u {
        return optical_depth;
    }
    let dt = length_in_atmosphere / f32(steps);
    for (var i = 0u; i < steps; i++) {
        let t = segment.start + dt * (f32(i) + MIDPOINT_RATIO);
        let h = local_altitude(atm, r, mu, t);
        optical_depth += extinction_at(atm, h) * dt;
    }
    return optical_depth;
}

// Optical depth from (r, mu) to the top of the atmosphere along the ray, ignoring the planet (a ray
// that would hit the ground goes on through it), midpoint rule with `steps` samples. For r within
// [bottom, top]. This is what the transmittance LUT stores: every texel of the parameterization is
// a ray to the top, including those tangent to the ground, where `ray_optical_depth` would stop at
// the tangent point.
fn ray_optical_depth_to_top(atm: Atmosphere, r: f32, mu: f32, steps: u32) -> vec3f {
    let length_to_top = distance_to_top_atmosphere_boundary(atm, r, mu);
    var optical_depth = vec3f(0.0);
    if length_to_top <= 0.0 || steps == 0u {
        return optical_depth;
    }
    let dt = length_to_top / f32(steps);
    for (var i = 0u; i < steps; i++) {
        let t = dt * (f32(i) + MIDPOINT_RATIO);
        let h = local_altitude(atm, r, mu, t);
        optical_depth += extinction_at(atm, h) * dt;
    }
    return optical_depth;
}

// exp(-optical depth) along the ray to the top of the atmosphere (to the ground when it hits it):
// what Bruneton's transmittance LUT stores at (r, mu). 1 for a ray that misses the atmosphere.
fn transmittance_to_top(atm: Atmosphere, r: f32, mu: f32, steps: u32) -> vec3f {
    return exp(-ray_optical_depth(atm, r, mu, steps));
}

// Transmittance from (r, mu) towards the sun: 0 if the planet blocks it, else to the top.
fn sun_transmittance(atm: Atmosphere, r: f32, mu_sun: f32, steps: u32) -> vec3f {
    if ray_intersects_ground(atm, r, mu_sun) {
        return vec3f(0.0);
    }
    return transmittance_to_top(atm, r, mu_sun, steps);
}

// ---- Bruneton's transmittance LUT parameterization (Bruneton and Neyret 2008, section 4) ------
// u from the distance to the top boundary (0 straight up, 1 grazing the horizon), v from the
// distance rho to the horizon (0 at the ground, 1 at the top). Concentrates texels near the
// horizon and avoids the discontinuity there. r is clamped to [bottom, top].

fn safe_div(a: f32, b: f32) -> f32 {
    return select(0.0, a / b, b > 0.0);
}

fn transmittance_lut_uv(atm: Atmosphere, r: f32, mu: f32) -> vec2f {
    let bottom = atm.bottom_radius;
    let top = atm.top_radius;
    // Distance along a horizontal ray from the ground to the top boundary.
    let big_h = sqrt(max((top - bottom) * (top + bottom), 0.0));
    let rc = clamp(r, bottom, max(top, bottom));
    let muc = clamp(mu, -1.0, 1.0);
    // Distance from the point to the horizon.
    let rho = sqrt(max((rc - bottom) * (rc + bottom), 0.0));
    let d = distance_to_top_atmosphere_boundary(atm, rc, muc);
    let d_min = top - rc;
    let d_max = rho + big_h;
    return vec2f(safe_div(d - d_min, d_max - d_min), safe_div(rho, big_h));
}

// Inverse of `transmittance_lut_uv`: (r, mu) from uv in [0, 1]^2.
fn transmittance_lut_r_mu(atm: Atmosphere, uv: vec2f) -> vec2f {
    let bottom = atm.bottom_radius;
    let top = atm.top_radius;
    let big_h = sqrt(max((top - bottom) * (top + bottom), 0.0));
    let rho = big_h * saturate(uv.y);
    let r = sqrt(rho * rho + bottom * bottom);
    let d_min = top - r;
    let d_max = rho + big_h;
    let d = d_min + saturate(uv.x) * (d_max - d_min);
    var mu = 1.0;
    if d > 0.0 && r > 0.0 {
        // Bevy's form: H and rho are the exact quantities here, r = sqrt(rho^2 + R^2) is rounded.
        mu = (big_h * big_h - rho * rho - d * d) / (2.0 * r * d);
    }
    return vec2f(r, clamp(mu, -1.0, 1.0));
}

// ---- LUT texel mapping -----------------------------------------------------------------------

// Unit coordinate in [0, 1] (0 = first texel's centre, 1 = last's) to uv of a texture of
// `resolution` texels, so bilinear sampling hits texel centres at the ends (deviation 8).
fn unit_to_sub_uvs(val: vec2f, resolution: vec2f) -> vec2f {
    return (val * (resolution - 1.0) + 0.5) / resolution;
}

// Inverse of `unit_to_sub_uvs`. `uv = (texel + 0.5) / resolution` gives unit texel / (resolution - 1).
fn sub_uvs_to_unit(val: vec2f, resolution: vec2f) -> vec2f {
    return (val - 0.5 / resolution) * (resolution / (resolution - 1.0));
}

// ---- Multiple scattering (Hillaire 2020, section 5.1) ----------------------------------------
// LUT parameterization: u = 0.5 + 0.5 mu_sun (cosine of the sun's zenith angle at the sample), v =
// altitude over the atmosphere's height.

fn multiscattering_lut_uv(atm: Atmosphere, r: f32, mu_sun: f32, resolution: vec2f) -> vec2f {
    let u = 0.5 + 0.5 * mu_sun;
    let v = saturate(safe_div(r - atm.bottom_radius, atm.top_radius - atm.bottom_radius));
    return unit_to_sub_uvs(vec2f(u, v), resolution);
}

// Inverse of `multiscattering_lut_uv`: (r, mu_sun).
fn multiscattering_lut_r_mu(atm: Atmosphere, uv: vec2f, resolution: vec2f) -> vec2f {
    let adj = sub_uvs_to_unit(uv, resolution);
    let r = mix(atm.bottom_radius, atm.top_radius, adj.y);
    let mu = adj.x * 2.0 - 1.0;
    return vec2f(r, mu);
}

// Bevy's r2 sequence in [0, 1)^2.
fn s2_sequence(n: u32) -> vec2f {
    return fract(0.5 + f32(n) * PHI_2);
}

// Lambert equal-area mapping of [0, 1]^2 to the unit sphere (Bevy's: the polar axis is z, the
// area is uniform, so the vertical cosine `ray_dir.y` used by the integrand is equidistributed).
fn uv_to_sphere(uv: vec2f) -> vec3f {
    let phi = ATM_TAU * uv.y;
    let sin_lambda = 2.0 * uv.x - 1.0;
    let cos_lambda = sqrt(1.0 - sin_lambda * sin_lambda);
    return vec3f(cos_lambda * cos(phi), cos_lambda * sin(phi), sin_lambda);
}

// What one view direction contributes to the multiple-scattering integrals at the point
// (0, r, 0) (up is +y), for a sun along `light_dir`:
//   l_2:  radiance of single-scattered sun light (isotropic phase) plus sun light reflected by the
//         ground, arriving along the direction (second-order source),
//   f_ms: the fraction of that direction's light that is scattered again (transfer factor).
struct MultiscatteringSample {
    l_2: vec3f,
    f_ms: vec3f,
}

// `steps` samples along the view ray, `transmittance_steps` per sun ray (the reference path:
// the LUT version replaces `sun_transmittance` by a texture read). The view ray runs to the top of
// the atmosphere or to the ground. r in [bottom, top], ray_dir and light_dir unit vectors.
fn multiscattering_dir(atm: Atmosphere, r: f32, light_dir: vec3f, ray_dir: vec3f, steps: u32, transmittance_steps: u32) -> MultiscatteringSample {
    let mu_view = ray_dir.y;
    let t_max = max_atmosphere_distance(atm, r, mu_view);
    let dt = t_max / f32(max(steps, 1u));
    var optical_depth = vec3f(0.0);
    var l_2 = vec3f(0.0);
    var f_ms = vec3f(0.0);
    var throughput = vec3f(1.0);
    for (var i = 0u; i < steps; i++) {
        let t = dt * (f32(i) + 0.5);
        let h = local_altitude(atm, r, mu_view, t);
        let local_r = atm.bottom_radius + h;
        let local_up = normalize(vec3f(0.0, r, 0.0) + t * ray_dir);
        let scattering = scattering_at(atm, h);
        let extinction = scattering + absorption_at(atm, h);
        let sample_optical_depth = extinction * dt;
        let sample_transmittance = exp(-sample_optical_depth);
        optical_depth += sample_optical_depth;
        // Energy-conserving integral of the source over the step (Hillaire 2020, eq. 6).
        let ms_int = (scattering - scattering * sample_transmittance) / max(extinction, MIN_EXTINCTION);
        f_ms += throughput * ms_int;
        let mu_light = dot(light_dir, local_up);
        let s = scattering * sun_transmittance(atm, local_r, mu_light, transmittance_steps) * ATM_FRAC_1_4PI;
        let s_int = (s - s * sample_transmittance) / max(extinction, MIN_EXTINCTION);
        l_2 += throughput * s_int;
        throughput *= sample_transmittance;
        if all(throughput < vec3f(0.001)) {
            break;
        }
    }
    // Sun light reflected by the ground (Lambert: albedo / pi times the illuminance on the ground).
    if ray_intersects_ground(atm, r, mu_view) {
        let ground_up = normalize(vec3f(0.0, r, 0.0) + t_max * ray_dir);
        let mu_light = dot(light_dir, ground_up);
        let to_light = sun_transmittance(atm, atm.bottom_radius, mu_light, transmittance_steps);
        l_2 += to_light * exp(-optical_depth) * max(mu_light, 0.0) * atm.ground_albedo * ATM_FRAC_1_PI;
    }
    return MultiscatteringSample(l_2, f_ms);
}

// psi_ms of Hillaire's equation 10 at (r, mu_sun): L_2 / (1 - F_ms) with L_2 and F_ms averaged
// over `dirs` view directions (Bevy uses 64, drawn from `s2_sequence` through `uv_to_sphere`) under
// an isotropic phase. Multiply by the local scattering coefficient and the sun's illuminance to
// get the multiple-scattering radiance at a sample point. Per-texel integrand of the LUT.
fn multiscattering_psi(atm: Atmosphere, r: f32, mu_sun: f32, dirs: u32, steps: u32, transmittance_steps: u32) -> vec3f {
    let light_dir = vec3f(0.0, mu_sun, -sqrt(max(1.0 - mu_sun * mu_sun, 0.0)));
    var l_2 = vec3f(0.0);
    var f_ms = vec3f(0.0);
    for (var n = 0u; n < dirs; n++) {
        let ray_dir = uv_to_sphere(s2_sequence(n));
        let ms = multiscattering_dir(atm, r, light_dir, ray_dir, steps, transmittance_steps);
        l_2 += ms.l_2;
        f_ms += ms.f_ms;
    }
    // Sum * (4 pi / dirs) for the sphere's solid angle, * 1 / (4 pi) for the isotropic phase.
    let weight = 1.0 / f32(max(dirs, 1u));
    l_2 *= weight;
    f_ms *= weight;
    return l_2 / max(vec3f(1.0) - f_ms, vec3f(MIN_ONE_MINUS_F_MS));
}

// ---- Sky-view LUT parameterization (Hillaire 2020, section 5.3) ------------------------------
// u is the azimuth in [-pi, pi]; v is a non-linear function of the view zenith angle that spends
// half its range on a band around the horizon: l = zenith - horizon_zenith, v = 0.5 + 0.5
// sign(l) sqrt(|l| / (pi / 2)). The horizon is below the geometric one (zenith > pi / 2) for a
// viewer above the ground and depends on r, so the mapping works for the ground and for orbit.
// The azimuth is measured about the vertical from whatever reference direction the caller uses
// (the sun's, so the LUT is symmetric about it); `dir_to_zenith_azimuth` measures from -z.

// Zenith angle of the horizon seen from radius r, radians in [pi / 2, pi]; pi / 2 on the ground.
fn horizon_zenith(atm: Atmosphere, r: f32) -> f32 {
    let rc = max(r, atm.bottom_radius);
    let v_horizon = sqrt(max((rc - atm.bottom_radius) * (rc + atm.bottom_radius), 0.0));
    let cos_beta = safe_div(v_horizon, rc);
    return ATM_PI - acos(clamp(cos_beta, -1.0, 1.0));
}

fn sky_view_lut_uv(atm: Atmosphere, r: f32, view_zenith: f32, azimuth: f32, resolution: vec2f) -> vec2f {
    let u = azimuth / ATM_TAU + 0.5;
    let l = view_zenith - horizon_zenith(atm, r);
    let sgn = select(select(0.0, -1.0, l < 0.0), 1.0, l > 0.0);
    let v = 0.5 + 0.5 * sgn * sqrt(abs(l) / ATM_HALF_PI);
    return unit_to_sub_uvs(vec2f(u, v), resolution);
}

// Inverse of `sky_view_lut_uv`: (view_zenith, azimuth). The v axis is flipped against the texture
// rows as in Bevy (row 0 is the sky above the horizon).
fn sky_view_lut_zenith_azimuth(atm: Atmosphere, r: f32, uv: vec2f, resolution: vec2f) -> vec2f {
    let adj = sub_uvs_to_unit(vec2f(uv.x, 1.0 - uv.y), resolution);
    let azimuth = (adj.x - 0.5) * ATM_TAU;
    let t = abs(2.0 * (adj.y - 0.5));
    let c = adj.y - 0.5;
    let sgn = select(select(0.0, -1.0, c < 0.0), 1.0, c > 0.0);
    let l = sgn * ATM_HALF_PI * t * t;
    return vec2f(horizon_zenith(atm, r) - l, azimuth);
}

// Unit direction with up +y: (sin(az) sin(zenith), cos(zenith), -cos(az) sin(zenith)).
fn zenith_azimuth_to_dir(zenith: f32, azimuth: f32) -> vec3f {
    let sin_zenith = sin(zenith);
    return vec3f(sin(azimuth) * sin_zenith, cos(zenith), -cos(azimuth) * sin_zenith);
}

// Inverse of `zenith_azimuth_to_dir` for a unit direction: (zenith, azimuth).
fn dir_to_zenith_azimuth(dir: vec3f) -> vec2f {
    return vec2f(acos(clamp(dir.y, -1.0, 1.0)), atan2(dir.x, -dir.z));
}
