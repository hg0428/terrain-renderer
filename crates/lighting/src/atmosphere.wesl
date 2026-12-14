// Atmosphere lookups and the sky raymarch for lit passes (decision 0010 §4), on top of
// `shaders::atmosphere` and the two LUTs `atmosphere_bake.wesl` fills.
//
// FUNCTIONS ONLY: no `@group` declarations, so any pass can import this module without colliding
// with its own bindings. The LUTs and the sampler come in as arguments:
//   lut      the transmittance or multiscattering `texture_2d_array<f32>` (Rgba16Float), one layer
//            per atmosphere, which `layer` selects;
//   smp      a bindless-table sampler id (`gpu::Sampler::id().index()`): linear, clamp to edge;
//   atm      the atmosphere's parameters (`shaders::atmosphere::Atmosphere`; `params[layer]` of the
//            lighting atmosphere buffer).
// Units are those of `shaders::atmosphere`: metres, radii from the planet's centre, `mu` the
// cosine of a direction against the local up, linear RGB.
//
// The LUT texel mapping: texel i of n holds unit coordinate i / (n - 1) of the parameterization
// (`unit_to_sub_uvs` / `sub_uvs_to_unit`), so the first and last rows and columns are the
// parameterization's edges (zenith, ground, top, horizon) exactly, with no half-texel
// extrapolation. Rows and columns are bilinearly interpolated.
//
// Deviations from Bevy and Hillaire (see also the header of `shaders::atmosphere`):
//   - Bevy's transmittance LUT is sampled at raw [0, 1] uv, so its first and last texels sit half a
//     texel inside the edges; here the edges are texel centres.
//   - Bevy's `sample_transmittance_lut_segment` divides two LUT reads to get a sub-segment; that is
//     not needed here and not provided.
//   - The raymarch samples at the middle of each step (Bevy and Hillaire: 0.3) and has no early
//     exit on small throughput, so it costs the same for every ray.
//   - One sun per call; callers loop over suns. The sun disk is not drawn.
import gpu::pass_tex2d_array_sample_level;
import shaders::atmosphere::{
    Atmosphere, ATM_FRAC_1_PI, MIDPOINT_RATIO, MIN_EXTINCTION, absorption_at, local_altitude,
    multiscattering_lut_uv, ray_intersects_ground, ray_segment, ray_sphere_intersect,
    scattering_at, scattering_phase_at, transmittance_lut_uv, unit_to_sub_uvs,
};

// Transmittance from radius `r` along direction cosine `mu` to the top of the atmosphere: one LUT
// tap. 0 when the ray hits the ground (the caller softens the sun disc at the horizon); 1 when `r`
// is above the top and the ray misses the atmosphere or points away from it. From above the top,
// a ray that enters the atmosphere is read at its entry point (the far side of the chord).
fn atmosphere_transmittance(lut: texture_2d_array<f32>, smp: u32, layer: u32, atm: Atmosphere, r: f32, mu: f32) -> vec3f {
    if ray_intersects_ground(atm, r, mu) {
        return vec3f(0.0);
    }
    var r_lut = r;
    var mu_lut = mu;
    if r > atm.top_radius {
        if mu >= 0.0 {
            return vec3f(1.0);
        }
        let hits = ray_sphere_intersect(r, mu, atm.top_radius);
        if hits.y < 0.0 {
            return vec3f(1.0);
        }
        let t = max(hits.x, 0.0);
        r_lut = atm.top_radius;
        mu_lut = clamp((r * mu + t) / atm.top_radius, -1.0, 1.0);
    }
    let resolution = vec2f(textureDimensions(lut).xy);
    let uv = unit_to_sub_uvs(transmittance_lut_uv(atm, r_lut, mu_lut), resolution);
    return pass_tex2d_array_sample_level(lut, smp, uv, layer, 0.0).rgb;
}

// psi_ms (Hillaire 2020, eq. 10) at radius `r` for a sun with zenith cosine `mu_sun`: multiply by
// the local scattering coefficient and the sun's illuminance for the multiple-scattering radiance.
fn atmosphere_multiscattering(lut: texture_2d_array<f32>, smp: u32, layer: u32, atm: Atmosphere, r: f32, mu_sun: f32) -> vec3f {
    let resolution = vec2f(textureDimensions(lut).xy);
    let uv = multiscattering_lut_uv(atm, r, mu_sun, resolution);
    return pass_tex2d_array_sample_level(lut, smp, uv, layer, 0.0).rgb;
}

// What `atmosphere_raymarch` returns.
struct AtmosphereRaymarch {
    // Luminance scattered towards the viewer, in the sun's illuminance units per steradian (lux in,
    // nits out).
    luminance: vec3f,
    // Transmittance of the marched segment (1 if nothing was marched).
    transmittance: vec3f,
}

// Hillaire-style raymarch of one sun along a ray. The mirror in Rust is
// `shaders::atmosphere::atmosphere_raymarch_with` (same operation order).
//   tlut, mlut        transmittance and multiscattering LUT arrays; smp the sampler id; layer the
//                     atmosphere's layer in both
//   pos               viewer relative to the planet's centre, metres (any radius, in orbit too)
//   ray_dir, sun_dir  unit vectors; sun_dir points TOWARDS the sun
//   t_max             furthest distance to march in metres (1e30 for the whole ray; the aerial
//                     perspective distance of a surface point)
//   sun_illuminance   lux times colour
//   steps             midpoint samples over the part of the ray inside the atmosphere (16 for
//                     sky-view texels, 8..32 for aerial perspective slices)
//   include_ground    if the ray reaches the planet within t_max, add the sun light its Lambert
//                     ground (the atmosphere's `ground_albedo`) reflects towards the viewer, with
//                     the sun shadowed by the planet and attenuated by the atmosphere. Turn it off
//                     when the surface is shaded by the caller (aerial perspective of a terrain
//                     pixel, where `t_max` is the pixel's distance).
// Per sample: L += T (S - S e^(-ext dt)) / ext with S = E (phase scattering T_sun + psi scattering):
// the energy-conserving integral (Hillaire 2020 eq. 6) with Rayleigh and Mie phase and the
// multiple-scattering term (eq. 10). T_sun is the planet's shadow and the atmosphere's attenuation
// in one LUT tap, so a sample behind the planet's limb gets no direct light.
fn atmosphere_raymarch(
    tlut: texture_2d_array<f32>,
    mlut: texture_2d_array<f32>,
    smp: u32,
    layer: u32,
    atm: Atmosphere,
    pos: vec3f,
    ray_dir: vec3f,
    t_max: f32,
    sun_dir: vec3f,
    sun_illuminance: vec3f,
    steps: u32,
    include_ground: bool,
) -> AtmosphereRaymarch {
    let r0 = length(pos);
    let up0 = pos / r0;
    let mu = dot(ray_dir, up0);
    let segment = ray_segment(atm, r0, mu);
    let t_start = segment.start;
    let t_end = min(segment.end, t_max);
    var luminance = vec3f(0.0);
    var throughput = vec3f(1.0);
    if t_end <= t_start || steps == 0u {
        return AtmosphereRaymarch(luminance, throughput);
    }
    let dt = (t_end - t_start) / f32(steps);
    let cos_theta = dot(sun_dir, ray_dir);
    for (var i = 0u; i < steps; i++) {
        let t = t_start + dt * (f32(i) + MIDPOINT_RATIO);
        let h = local_altitude(atm, r0, mu, t);
        let r = atm.bottom_radius + h;
        let up = normalize(pos + ray_dir * t);
        let mu_light = dot(sun_dir, up);
        let scattering = scattering_at(atm, h);
        let extinction = scattering + absorption_at(atm, h);
        let sample_transmittance = exp(-extinction * dt);
        let to_sun = atmosphere_transmittance(tlut, smp, layer, atm, r, mu_light);
        let psi = atmosphere_multiscattering(mlut, smp, layer, atm, r, mu_light);
        let source = sun_illuminance * (scattering_phase_at(atm, h, cos_theta) * to_sun + psi * scattering);
        let integral = (source - source * sample_transmittance) / max(extinction, MIN_EXTINCTION);
        luminance += throughput * integral;
        throughput *= sample_transmittance;
    }
    if include_ground && ray_intersects_ground(atm, r0, mu) && segment.end <= t_max {
        let ground_up = normalize(pos + ray_dir * segment.end);
        let mu_light = dot(sun_dir, ground_up);
        let to_sun = atmosphere_transmittance(tlut, smp, layer, atm, atm.bottom_radius, mu_light);
        luminance += throughput * to_sun * max(mu_light, 0.0) * atm.ground_albedo * ATM_FRAC_1_PI * sun_illuminance;
    }
    return AtmosphereRaymarch(luminance, throughput);
}

// The irradiance table of an `Atmosphere` environment (`Environments::irradiance` in
// `lights.wesl`, written by the `sky` crate). Its pole is the view's up, where most ground faces:
// rows are zenith angles 0..π with both ends included, columns azimuths, all in render axes. Each
// table starts with two vec4s, the up axis and the azimuth-zero axis.
const IRRADIANCE_ROWS: u32 = 33u;
const IRRADIANCE_COLUMNS: u32 = 16u;
const IRRADIANCE_STRIDE: u32 = 2u + IRRADIANCE_ROWS * IRRADIANCE_COLUMNS; // vec4s per table
const IRRADIANCE_PI: f32 = 3.14159265358979;

// The normal of the entry at (`row`, `column`).
fn irradiance_normal(up: vec3f, x_axis: vec3f, row: u32, column: u32) -> vec3f {
    let theta = IRRADIANCE_PI * f32(row) / f32(IRRADIANCE_ROWS - 1u);
    let phi = 2.0 * IRRADIANCE_PI * f32(column) / f32(IRRADIANCE_COLUMNS);
    return up * cos(theta) + (x_axis * cos(phi) + cross(x_axis, up) * sin(phi)) * sin(theta);
}

// The entries around a normal, and the weights of the second row and column.
struct IrradianceTap {
    rows: vec2u,
    columns: vec2u,
    weights: vec2f,
}

// Rows are blended linearly in cos θ, not θ: irradiance under a bright ground and a darker sky
// is close to linear in cos θ, so this keeps the curve between rows.
fn irradiance_tap(up: vec3f, x_axis: vec3f, n: vec3f) -> IrradianceTap {
    let c = clamp(dot(n, up), -1.0, 1.0);
    let step = IRRADIANCE_PI / f32(IRRADIANCE_ROWS - 1u);
    let row = min(u32(acos(c) / step), IRRADIANCE_ROWS - 2u);
    let c0 = cos(step * f32(row));
    let c1 = cos(step * f32(row + 1u));
    let flat = vec2f(dot(n, x_axis), dot(n, cross(x_axis, up)));
    var turn = 0.0;
    if dot(flat, flat) > 1e-12 { // every column is the same at the poles
        turn = fract(atan2(flat.y, flat.x) / (2.0 * IRRADIANCE_PI));
    }
    let across = turn * f32(IRRADIANCE_COLUMNS);
    let column = u32(across) % IRRADIANCE_COLUMNS;
    return IrradianceTap(vec2u(row, row + 1u), vec2u(column, (column + 1u) % IRRADIANCE_COLUMNS),
        vec2f(saturate((c0 - c) / (c0 - c1)), fract(across)));
}
