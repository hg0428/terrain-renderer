// Fog layer medium (`lighting::fog`): one function of position, shared by the sky composite and
// the reference path tracer.
//
// PURE FUNCTIONS ONLY: no `@group` declarations, so `sky` and `trace` import the same medium
// without binding collisions.
//
// The medium at a point is: extinction `fog_extinction(layer, altitude)` (m^-1), single-scattering
// albedo `layer.albedo`, and phase `fog_phase(layer, cos)`. Its declared class is "height only":
// extinction depends on the altitude above the planet's bottom radius and on nothing else, so the
// optical depth along a vertical (or, with a straight-ray altitude, any) path has the closed form
// below and the real-time consumer needs no volume for it. A consumer that is not height-only
// (spatial variation from world data) would add a field here and lose the closed forms, not
// change this contract.
//
// Profile: a logistic step in altitude, truncated above `fog_ceiling_m`:
//   sigma(h) = extinction / (1 + exp((h - top) / s)),   s = falloff / FOG_SHARPNESS,
// zero for h >= ceiling. `falloff_m` is the distance from the top over which density runs from
// 3 % of the peak (above) to 97 % (below): FOG_SHARPNESS = ln(0.97 / 0.03) = 3.4.

import shaders::atmosphere::mie_phase;

// 36 bytes (nine scalars), matching `lighting::FogLayerGpu` in Rust byte-for-byte.
struct FogLayerGpu {
    extinction: f32,       // peak extinction, m^-1; <= 0 disables the layer
    top_altitude_m: f32,   // altitude of the logistic's midpoint above bottom_radius
    falloff_m: f32,
    forward_weight: f32,   // weight of the forward lobe; the back lobe has 1 - this
    g_forward: f32,
    g_back: f32,
    albedo_r: f32,
    albedo_g: f32,
    albedo_b: f32,
}

const FOG_SHARPNESS: f32 = 3.4;
// The profile is cut off at this many falloffs above the top, where it is 2e-4 of its peak.
const FOG_CEILING_FALLOFFS: f32 = 2.5;

fn fog_enabled(layer: FogLayerGpu) -> bool {
    return layer.extinction > 0.0;
}

fn fog_albedo(layer: FogLayerGpu) -> vec3f {
    return vec3f(layer.albedo_r, layer.albedo_g, layer.albedo_b);
}

fn fog_scale_m(layer: FogLayerGpu) -> f32 {
    return layer.falloff_m / FOG_SHARPNESS;
}

// Altitude above bottom_radius at and above which there is no fog.
fn fog_ceiling_m(layer: FogLayerGpu) -> f32 {
    return layer.top_altitude_m + FOG_CEILING_FALLOFFS * layer.falloff_m;
}

// ln(1 + e^x) without overflow.
fn fog_softplus(x: f32) -> f32 {
    return max(x, 0.0) + log(1.0 + exp(-abs(x)));
}

// Extinction (m^-1) at altitude `h` above bottom_radius.
fn fog_extinction(layer: FogLayerGpu, h: f32) -> f32 {
    if layer.extinction <= 0.0 || h >= fog_ceiling_m(layer) {
        return 0.0;
    }
    let u = (h - layer.top_altitude_m) / fog_scale_m(layer);
    return layer.extinction / (1.0 + exp(clamp(u, -60.0, 60.0)));
}

// Integral of the extinction over altitude from `h0` to `h1` (h0 <= h1), in m^-1 * m: the optical
// depth of a vertical path, exact for the truncated profile.
fn fog_column_between(layer: FogLayerGpu, h0: f32, h1: f32) -> f32 {
    if layer.extinction <= 0.0 {
        return 0.0;
    }
    let ceiling = fog_ceiling_m(layer);
    let s = fog_scale_m(layer);
    let u0 = (min(h0, ceiling) - layer.top_altitude_m) / s;
    let u1 = (min(h1, ceiling) - layer.top_altitude_m) / s;
    return layer.extinction * s * (fog_softplus(-u0) - fog_softplus(-u1));
}

// Vertical optical depth from altitude `h` to space.
fn fog_column_above(layer: FogLayerGpu, h: f32) -> f32 {
    return fog_column_between(layer, h, fog_ceiling_m(layer));
}

// Optical depth of a straight segment of length `len` whose altitude goes linearly from `h0` to
// `h1`: the vertical column between the two times len / |h1 - h0|. Exact on a flat planet; on a
// round one the altitude is not linear in distance, and the error is len^2 (1 - mu^2) / (2 r) in
// altitude (8 m after 10 km of horizontal path), against a 28 m logistic scale.
fn fog_optical_depth(layer: FogLayerGpu, h0: f32, h1: f32, len: f32) -> f32 {
    let dh = abs(h1 - h0);
    if dh < 1.0e-2 * fog_scale_m(layer) {
        return fog_extinction(layer, 0.5 * (h0 + h1)) * len;
    }
    return fog_column_between(layer, min(h0, h1), max(h0, h1)) * (len / dh);
}

// Transmittance of the fog along a straight path from altitude `h` toward a direction whose
// cosine against the local vertical is `mu`, out to space. A direction at or below the horizontal
// reaches no space through a layer that fills the planet's bottom, so it is 0 there.
fn fog_transmittance_to_space(layer: FogLayerGpu, h: f32, mu: f32) -> f32 {
    if layer.extinction <= 0.0 {
        return 1.0;
    }
    if mu <= 0.0 {
        return 0.0;
    }
    return exp(-fog_column_above(layer, h) / mu);
}

// Altitude of the render-space point `p` for a camera at distance `r_c` from the planet centre and
// altitude `h_c`, planet up `up`: h_c + (|p_c|^2 - r_c^2) / (|p_c| + r_c) with p_c the point from
// the centre, without subtracting two numbers near 6.4e6.
fn fog_altitude(r_c: f32, h_c: f32, up: vec3f, p: vec3f) -> f32 {
    let r_p = length(up * r_c + p);
    return h_c + (2.0 * r_c * dot(up, p) + dot(p, p)) / max(r_p + r_c, 1.0e-6);
}

// Phase function (1 / sr): a forward and a back Henyey-Greenstein lobe. `cos_theta` is the cosine
// between the direction the light travels before and after the scatter (1: straight on).
fn fog_phase(layer: FogLayerGpu, cos_theta: f32) -> f32 {
    return layer.forward_weight * mie_phase(layer.g_forward, cos_theta)
        + (1.0 - layer.forward_weight) * mie_phase(layer.g_back, cos_theta);
}

// Legendre moment `order` of the phase function normalised so order 0 is 1: for Henyey-Greenstein
// it is g^order, so a mixture's is the weighted sum.
fn fog_phase_moment(layer: FogLayerGpu, order: u32) -> f32 {
    var forward = 1.0;
    var back = 1.0;
    for (var i = 0u; i < order; i++) {
        forward *= layer.g_forward;
        back *= layer.g_back;
    }
    return layer.forward_weight * forward + (1.0 - layer.forward_weight) * back;
}

// The angular distribution of light scattered `order` times, as seen along a direction at angle
// theta to the light's original travel direction, ignoring where in the medium the scatters
// happen. Legendre moments of convolved phase functions multiply, so the first moment of the
// `order`-fold convolution is the mean cosine to the power `order`: this is the Henyey-Greenstein
// lobe with that asymmetry (exact in its first moment and for a single Henyey-Greenstein phase),
// which tends to isotropic as the order grows. Integrates to 1 over the sphere.
fn fog_phase_order(layer: FogLayerGpu, order: u32, cos_theta: f32) -> f32 {
    let mean_cosine = fog_phase_moment(layer, 1u);
    var g = 1.0;
    for (var i = 0u; i < order; i++) {
        g *= mean_cosine;
    }
    return mie_phase(g, cos_theta);
}

// A direction drawn from the phase function about `dir`, the direction the light travels before
// the scatter; its density is `fog_phase` at the cosine against `dir`, so the weight of a draw
// is 1. `u.x` picks the lobe (forward below `forward_weight`), `u.y` the polar angle, `u.z` the
// azimuth, all in [0, 1).
fn fog_sample_phase(layer: FogLayerGpu, dir: vec3f, u: vec3f) -> vec3f {
    let forward = u.x < layer.forward_weight;
    let g = select(layer.g_back, layer.g_forward, forward);
    var cos_theta = 1.0 - 2.0 * u.y;
    if abs(g) > 1.0e-3 {
        let q = (1.0 - g * g) / (1.0 - g + 2.0 * g * u.y);
        cos_theta = (1.0 + g * g - q * q) / (2.0 * g);
    }
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let phi = 6.283185307 * u.z;
    // Orthonormal frame about `dir` (Duff et al., "Building an Orthonormal Basis, Revisited").
    let sign = select(-1.0, 1.0, dir.z >= 0.0);
    let a = -1.0 / (sign + dir.z);
    let b = dir.x * dir.y * a;
    let e1 = vec3f(1.0 + sign * dir.x * dir.x * a, sign * b, -sign * dir.x);
    let e2 = vec3f(b, sign + dir.y * dir.y * a, -dir.y);
    return normalize(e1 * (sin_theta * cos(phi)) + e2 * (sin_theta * sin(phi)) + dir * cos_theta);
}
