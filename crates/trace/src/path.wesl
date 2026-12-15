// Reference path tracer. One compute thread per pixel, `params.samples` paths per dispatch, integrated
// into `accum`. Hardware ray query against the TLAS; there is no software heightfield march.
//
// A path is the scene's light transport. Air is marched on every finite segment. A miss evaluates
// the same march to infinity (once). The sun, the sky, and `layered_sample` are three strategies;
// a direction they can all produce is weighted by the Veach power heuristic with exponent 2.
// The camera ray is not one of those strategies: on a miss it evaluates the sky and the sun disc
// directly. `continue_from_hit` is the only continuation, called by that camera ray.
//
// `enable wgpu_ray_query` comes with trace::geometry (WESL wants imports first).

import render_core::view::views;
import lighting::lights::{
    light_range, light_records, light_ranges, atmospheres, transmittance_luts, multiscattering_luts,
    environment_radiance, multi_bounce_ao, NO_ATMOSPHERE, NO_ENVIRONMENT, MAX_ENVIRONMENTS, LIGHT_TRANSMITTED, local_light,
};
import lighting::local::{basis, cone_direction, LightSample, light_sample_none, local_sample, local_selection_weight, local_hit};
import lighting::atmosphere::{atmosphere_raymarch, atmosphere_transmittance};
import lighting::cloud::{CloudEval, CloudLayerGpu, cloud_composite_sky, cloud_layer_eval};
import lighting::fog::{FogLayerGpu, fog_albedo, fog_altitude, fog_ceiling_m, fog_enabled, fog_extinction, fog_phase, fog_sample_phase};
import shaders::atmosphere::ray_sphere_intersect;
import material::rock::rock_directional_micro_visibility;
import shaders::surface::{Dual3, dual3};
import shaders::pbr::layered::{layered_reflection, layered_emission, layered_sample, layered_pdf};
import trace::geometry::{
    TraceSurface, trace_scene, trace_vertex, trace_triangle,
    to_anchor_point, to_anchor_dir, from_anchor_point, primitive_base, vertex_base,
};
import trace::hit::{trace_hit_surface, trace_hit_vertex_normals};

struct PathParams {
    view: u32,
    sample_base: u32,     // paths already in `accum`; 0 overwrites it
    samples: u32,         // paths per pixel in this dispatch
    max_bounces: u32,     // 0: direct light at the first hit only. The ceiling is the remaining bias.
    sky_steps: u32,       // raymarch samples on a finite segment and on a ray that leaves the scene
    flags: u32,           // PATH_*
    seed: u32,
    _pad: u32,
    cloud: CloudLayerGpu,
    fog: FogLayerGpu,
}
var<immediate> params: PathParams;

const PATH_NO_SKY: u32 = 1u;      // no sky strategy and no sky radiance from misses (air in front of hits still scatters the sun)
const PATH_NO_SUN: u32 = 2u;      // no sun strategy and no sun disc

// Four vec4s per pixel.
//   +0  mean radiance (rgb, nits), Welford M2 of luminance
//   +1  albedo sum (rgb, primary-hit base colour), primary-hit depth sum (metres; 0 on a miss)
//   +2  shading-normal sum (xyz), unused
//   +3  centre-ray hit, invalid sample count, mean luminance, completed sample count
const PIXEL_VECS: u32 = 4u;
@group(3) @binding(5) var<storage, read_write> accum: array<vec4f>;

const PI: f32 = 3.14159265358979;

// Conditional sky distribution: elevation bands about the planet up, azimuth inside each band.
// Equal steps in cos θ and in azimuth, so every bin has the same solid angle. The mass in a bin
// is the march's luminance at the bin centre times that solid angle; the table is only the pdf.
// The radiance of a sample is a fresh march, not the stored mass.
const SKY_EL: u32 = 64u;
const SKY_AZ: u32 = 128u;
// One workgroup builds this on accumulation restart. Each row has a leading zero.
// The camera's distribution proposes directions only, even at secondary vertices.
struct SkyCdf {
    row: array<array<f32, 129>, 64>,
    marginal: array<f32, 65>,
}
@group(3) @binding(7) var<storage, read_write> sky_cdf: SkyCdf;

// ---- Random numbers -------------------------------------------------------------------------

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn rnd(state: ptr<function, u32>) -> f32 {
    *state = pcg(*state);
    return f32(*state >> 8u) * (1.0 / 16777216.0);
}

// Offset of one sample from the pixel centre. Gaussian with σ = 0.5 px, rejected outside ±2 px,
// so the draw is from the truncated filter and the reconstruction weight is 1.
fn gaussian_offset(state: ptr<function, u32>) -> vec2f {
    for (var n = 0u; n < 8u; n++) {
        let u1 = max(rnd(state), 1e-7);
        let u2 = rnd(state);
        let radius = sqrt(-2.0 * log(u1));
        let phi = 2.0 * PI * u2;
        let o = vec2f(cos(phi), sin(phi)) * (0.5 * radius);
        if abs(o.x) <= 2.0 && abs(o.y) <= 2.0 {
            return o;
        }
    }
    return vec2f(0.0);
}

fn luminance(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// ---- Rays -----------------------------------------------------------------------------------

struct Hit {
    found: bool,
    t: f32,
    primitive: u32, // local to the BLAS; add primitive_base(instance) for the shared index buffer
    bary: vec2f,
    instance: u32,
    custom: u32, // instance kind. 0 is terrain. Not branched on yet.
}

fn closest(origin: vec3f, dir: vec3f) -> Hit {
    let o = to_anchor_point(origin);
    let d = to_anchor_dir(dir);
    var rq: ray_query;
    rayQueryInitialize(&rq, trace_scene, RayDesc(0u, 0xFFu, 0.0, 1.0e9, o, d));
    loop {
        if !rayQueryProceed(&rq) { break; }
    }
    let h = rayQueryGetCommittedIntersection(&rq);
    if h.kind == RAY_QUERY_INTERSECTION_NONE {
        return Hit(false, 0.0, 0u, vec2f(0.0), 0u, 0u);
    }
    return Hit(true, h.t, h.primitive_index, h.barycentrics, h.instance_index, h.instance_custom_data);
}

// Whether anything lies between `origin` and the point `distance` along `dir`: a shadow ray to a
// point on a local light (the light itself is not geometry, so the ray stops short of it).
fn occluded_to(origin: vec3f, dir: vec3f, distance: f32) -> bool {
    let o = to_anchor_point(origin);
    let d = to_anchor_dir(dir);
    var rq: ray_query;
    rayQueryInitialize(&rq, trace_scene, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, 0.0, distance, o, d));
    loop {
        if !rayQueryProceed(&rq) { break; }
    }
    return rayQueryGetCommittedIntersection(&rq).kind != RAY_QUERY_INTERSECTION_NONE;
}

// Offset along the true normal that clears f32 rounding of positions this far from the camera
// (render space keeps the camera at the origin, so error grows with distance).
fn ray_offset(p: vec3f) -> f32 {
    return 2.0e-3 + 4.0e-7 * length(p);
}

// ---- Air ------------------------------------------------------------------------------------

struct AirSegment {
    luminance: vec3f,
    transmittance: vec3f,
    cloud_t: f32,
}

// One march of the air from `p` along `dir` out to `t_max`. `include_ground` stays false: the
// traced cut is the ground. Luminance is inscatter (and the cloud shell); transmittance is the
// air along the segment times the shell. A miss calls this with `t_max` at infinity through
// `sky_segment` and does not march again.
fn air_along_ray(view: u32, p: vec3f, dir: vec3f, t_max: f32) -> AirSegment {
    let av = atmospheres.views[view];
    if av.atmosphere == NO_ATMOSPHERE || av.atmosphere >= 4u {
        return AirSegment(vec3f(0.0), vec3f(1.0), 1.0);
    }
    let atm = atmospheres.params[av.atmosphere];
    let pos = av.up * av.r + p;
    let range = light_range(view);
    var luminance = vec3f(0.0);
    var transmittance = vec3f(1.0);
    var cloud_lum = vec3f(0.0);
    var cloud_t = 1.0;
    var marched = false;
    var cloud_evaled = false;
    let has_cloud = params.cloud.optical_depth > 0.0 && params.cloud.coverage > 0.0;
    for (var i = range.x; i < range.x + range.y; i++) {
        let record = light_records[i];
        if (record.flags & LIGHT_TRANSMITTED) == 0u { continue; }
        let march = atmosphere_raymarch(transmittance_luts, multiscattering_luts, light_ranges.header.filter_sampler,
            av.atmosphere, atm, pos, dir, t_max, record.toward, record.illuminance, params.sky_steps, false);
        luminance += march.luminance;
        if !marched {
            transmittance = march.transmittance;
            marched = true;
        }
        if has_cloud {
            let c = cloud_layer_eval(
                transmittance_luts, multiscattering_luts, light_ranges.header.filter_sampler,
                av.atmosphere, atm, params.cloud, pos, dir, t_max, record.toward, record.illuminance,
            );
            cloud_lum += c.luminance;
            if !cloud_evaled {
                cloud_t = c.transmittance;
                cloud_evaled = true;
            }
        }
    }
    if !marched {
        let march = atmosphere_raymarch(transmittance_luts, multiscattering_luts, light_ranges.header.filter_sampler,
            av.atmosphere, atm, pos, dir, t_max, vec3f(0.0, 1.0, 0.0), vec3f(0.0), params.sky_steps, false);
        transmittance = march.transmittance;
    }
    if cloud_evaled && cloud_t < 1.0 {
        let above_shell = length(pos) >= atm.bottom_radius + params.cloud.altitude_m;
        luminance = cloud_composite_sky(luminance, CloudEval(cloud_lum, cloud_t), above_shell);
        transmittance *= cloud_t;
    }
    return AirSegment(luminance, transmittance, cloud_t);
}

// Whether the view's body has an atmosphere that scatters. Without one the sky is the view's
// environment, as it is for lit surfaces (an airless body still has a planet, which fog measures
// its altitude from).
fn has_air(view: u32) -> bool {
    let av = atmospheres.views[view];
    if av.atmosphere == NO_ATMOSPHERE || av.atmosphere >= 4u { return false; }
    let atm = atmospheres.params[av.atmosphere];
    return atm.top_radius > atm.bottom_radius;
}

// Radiance arriving along `dir` from outside the scene at render-space point `p`, sun disc
// excluded (the disc is its own strategy). The march is `air_along_ray` to infinity.
fn sky_segment(view: u32, p: vec3f, dir: vec3f) -> AirSegment {
    let enabled = (params.flags & PATH_NO_SKY) == 0u;
    var sky = AirSegment(vec3f(0.0), vec3f(1.0), 1.0);
    let range = light_range(view);
    if !has_air(view) {
        if enabled && range.z != NO_ENVIRONMENT && range.z < MAX_ENVIRONMENTS {
            sky.luminance = environment_radiance(range.z, dir, 0.0);
        }
    } else if enabled || params.cloud.optical_depth > 0.0 {
        sky = air_along_ray(view, p, dir, 1.0e30);
        if !enabled { sky.luminance = vec3f(0.0); }
    }
    return sky;
}

// Transmittance toward `dir` from render-space point `p`, for a light given above the
// atmosphere. The altitude is formed as in `lighting::lights::sun_transmittance`, without
// cancellation. 0 when the planet blocks that direction.
fn light_transmittance(view: u32, p: vec3f, dir: vec3f) -> vec3f {
    let av = atmospheres.views[view];
    if av.atmosphere == NO_ATMOSPHERE || av.atmosphere >= 4u { return vec3f(1.0); }
    let atm = atmospheres.params[av.atmosphere];
    let from_center = av.up * av.r + p;
    let r_p = length(from_center);
    let dr = (2.0 * av.r * dot(av.up, p) + dot(p, p)) / max(r_p + av.r, 1e-6);
    let r_eval = atm.bottom_radius + max(av.h + dr, 0.0);
    let mu = dot(dir, from_center / max(r_p, 1e-6));
    return atmosphere_transmittance(transmittance_luts, light_ranges.header.filter_sampler, av.atmosphere, atm, r_eval, mu);
}

fn illuminance_along(view: u32, p: vec3f, index: u32, dir: vec3f) -> vec3f {
    let record = light_records[index];
    var e = record.illuminance;
    if (record.flags & LIGHT_TRANSMITTED) != 0u {
        e *= light_transmittance(view, p, dir);
    }
    return e;
}

fn disc_omega(angular_radius: f32) -> f32 {
    let h = sin(0.5 * angular_radius);
    return 4.0 * PI * h * h;
}

// E is normal illuminance, not the integral of radiance without a cosine. The proposal
// is uniform per steradian but radiance divides by the projected solid angle (as in sky).
fn disc_radiance(view: u32, p: vec3f, index: u32, dir: vec3f) -> vec3f {
    let s = sin(light_records[index].angular_radius);
    return illuminance_along(view, p, index, dir) / (PI * s * s);
}

// Solid-angle pdf of one finite disc at `dir`. Zero for a zero-radius light: that strategy is a
// single direction, which a continuous sample does not produce.
fn disc_pdf(angular_radius: f32, toward: vec3f, dir: vec3f) -> f32 {
    if angular_radius <= 0.0 { return 0.0; }
    let omega = disc_omega(angular_radius);
    if dot(dir - toward, dir - toward) * PI > omega || !(omega > 0.0) { return 0.0; }
    return 1.0 / omega;
}

// Radiance (nits) of every finite sun disc that contains `dir`.
fn sun_disc_radiance(view: u32, p: vec3f, dir: vec3f) -> vec3f {
    if (params.flags & PATH_NO_SUN) != 0u { return vec3f(0.0); }
    let range = light_range(view);
    var rad = vec3f(0.0);
    for (var i = range.x; i < range.x + range.y; i++) {
        let record = light_records[i];
        let pdf = disc_pdf(record.angular_radius, record.toward, dir);
        if !(pdf > 0.0) { continue; }
        rad += disc_radiance(view, p, i, dir);
    }
    return rad;
}

// Power heuristic, exponent 2. `other_sq` is the sum of the squares of the other strategies'
// pdfs. A zero pdf does not enter. Huge pdfs are compared as a ratio so the squares cannot
// overflow to a NaN weight.
fn mis_power2(pdf: f32, other_sq: f32) -> f32 {
    if !(pdf > 0.0) { return 0.0; }
    if !(other_sq > 0.0) { return 1.0; }
    let ratio = other_sq / (pdf * pdf);
    if !(ratio > 0.0) { return 1.0; }
    return 1.0 / (1.0 + ratio);
}

// Sum of squared pdfs of the strategies that are not the caller. `skip` is a sun sample's own
// light (its pdf is the strategy pdf). Sky and material pass `do_skip` false.
fn mis_other_sq(view: u32, dir: vec3f, pdf_sky: f32, pdf_bsdf: f32, skip: u32, do_skip: bool) -> f32 {
    var sum = pdf_sky * pdf_sky + pdf_bsdf * pdf_bsdf;
    if (params.flags & PATH_NO_SUN) != 0u { return sum; }
    let range = light_range(view);
    for (var i = range.x; i < range.x + range.y; i++) {
        if do_skip && i == skip { continue; }
        let record = light_records[i];
        let p = disc_pdf(record.angular_radius, record.toward, dir);
        sum += p * p;
    }
    return sum;
}

// ---- Sky distribution -----------------------------------------------------------------------

struct SkyPdf {
    up: vec3f,
    enabled: bool,
}

fn sky_available(view: u32) -> bool {
    if (params.flags & PATH_NO_SKY) != 0u { return false; }
    if has_air(view) { return true; }
    let range = light_range(view);
    return range.z != NO_ENVIRONMENT && range.z < MAX_ENVIRONMENTS;
}

fn planet_up(view: u32) -> vec3f {
    let up = atmospheres.views[view].up;
    let len = length(up);
    if len < 1e-4 { return vec3f(0.0, 1.0, 0.0); }
    return up / len;
}

fn sky_direction(up: vec3f, el: u32, az: u32, u_el: f32, u_az: f32) -> vec3f {
    let cos_hi = 1.0 - 2.0 * f32(el) / f32(SKY_EL);
    let cos_lo = 1.0 - 2.0 * f32(el + 1u) / f32(SKY_EL);
    let cos_t = mix(cos_hi, cos_lo, u_el);
    let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    let phi = 2.0 * PI * (f32(az) + u_az) / f32(SKY_AZ);
    return normalize(basis(up) * vec3f(sin_t * cos(phi), sin_t * sin(phi), cos_t));
}

fn sky_elevation(up: vec3f, dir: vec3f) -> u32 {
    let mu = clamp(dot(dir, up), -1.0, 1.0);
    return min(u32((1.0 - mu) * 0.5 * f32(SKY_EL)), SKY_EL - 1u);
}

fn sky_azimuth(up: vec3f, dir: vec3f) -> u32 {
    let frame = basis(up);
    var u = atan2(dot(dir, frame[1]), dot(dir, frame[0])) / (2.0 * PI);
    if u < 0.0 { u = u + 1.0; }
    return min(u32(u * f32(SKY_AZ)), SKY_AZ - 1u);
}

@compute @workgroup_size(64)
fn build_sky_pdf(@builtin(local_invocation_index) el: u32) {
    let view = params.view;
    let up = planet_up(view);
    var band = 0.0;
    sky_cdf.row[el][0] = 0.0;
    if sky_available(view) {
        for (var az = 0u; az < SKY_AZ; az++) {
            let dir = sky_direction(up, el, az, 0.5, 0.5);
            band += max(luminance(sky_segment(view, vec3f(0.0), dir).luminance), 0.0);
            sky_cdf.row[el][az + 1u] = band;
        }
    }
    sky_cdf.marginal[el + 1u] = band;
    storageBarrier();
    if el == 0u {
        var total = 0.0;
        sky_cdf.marginal[0] = 0.0;
        for (var i = 1u; i <= SKY_EL; i++) {
            total += sky_cdf.marginal[i];
            sky_cdf.marginal[i] = total;
        }
    }
}

// Include uniform support: a direction dark at the camera may be bright on a ridge.
const UNIFORM_SHARE = 0.03125;

fn sky_pdf_at(sky: SkyPdf, dir: vec3f) -> f32 {
    if !sky.enabled { return 0.0; }
    let total = sky_cdf.marginal[SKY_EL];
    if !(total > 0.0) { return 1.0 / (4.0 * PI); }
    let el = sky_elevation(sky.up, dir);
    let az = sky_azimuth(sky.up, dir);
    let band = sky_cdf.marginal[el + 1u] - sky_cdf.marginal[el];
    let row = sky_cdf.row[el][SKY_AZ];
    let mass = sky_cdf.row[el][az + 1u] - sky_cdf.row[el][az];
    let omega = 4.0 * PI / f32(SKY_EL * SKY_AZ);
    var density = 0.0;
    if row > 0.0 { density = (band / total) * (mass / row) / omega; }
    return mix(density, 1.0 / (4.0 * PI), UNIFORM_SHARE);
}

// Inverse CDF: elevation from the marginal, then azimuth conditional on that elevation.
// The fractional position inside the chosen bin is uniform in solid angle.
fn sample_sky(sky: SkyPdf, u: vec2f) -> vec3f {
    let total = sky_cdf.marginal[SKY_EL];
    if !(total > 0.0) { return cone_direction(sky.up, -1.0, u); }
    if u.x < UNIFORM_SHARE {
        return cone_direction(sky.up, -1.0, vec2f(u.x / UNIFORM_SHARE, u.y));
    }
    let mark = min((u.x - UNIFORM_SHARE) / (1.0 - UNIFORM_SHARE), 0.99999994) * total;
    var el = 0u;
    for (var step = SKY_EL >> 1u; step > 0u; step >>= 1u) {
        if sky_cdf.marginal[el + step] <= mark { el += step; }
    }
    let el_lo = sky_cdf.marginal[el];
    let u_el = (mark - el_lo) / (sky_cdf.marginal[el + 1u] - el_lo);
    let mark_az = u.y * sky_cdf.row[el][SKY_AZ];
    var az = 0u;
    for (var step = SKY_AZ >> 1u; step > 0u; step >>= 1u) {
        if sky_cdf.row[el][az + step] <= mark_az { az += step; }
    }
    let az_lo = sky_cdf.row[el][az];
    let u_az = (mark_az - az_lo) / (sky_cdf.row[el][az + 1u] - az_lo);
    return sky_direction(sky.up, el, az, u_el, u_az);
}

// ---- Light ----------------------------------------------------------------------------------

struct Cavity {
    diffuse: vec3f,
    specular: f32,
}

fn cavity_of(surface: TraceSurface) -> Cavity {
    let cavity = saturate(surface.micro_cavity);
    let diffuse = multi_bounce_ao(cavity, surface.sample.base.color);
    let specular = select(0.0, saturate(pow(cavity, 1.35)), cavity > 0.0);
    return Cavity(diffuse, specular);
}

// `weight` is (diffuse + specular) / pdf. Scale each channel by the indirect factor: multi-bounce
// AO on the diffuse part, cavity^1.35 on the specular part. Direct sun is not passed through here.
fn cavity_scale(diffuse: vec3f, specular: vec3f, cavity: Cavity) -> vec3f {
    let sum = diffuse + specular;
    let scaled = diffuse * cavity.diffuse + specular * cavity.specular;
    let denom = select(vec3f(1.0), sum, abs(sum) > vec3f(1e-8));
    return select(vec3f(0.0), scaled / denom, abs(sum) > vec3f(1e-8));
}

struct Shading {
    surface: TraceSurface,
    p: vec3f,
    ng: vec3f,     // true triangle normal, toward the incoming ray
    origin: vec3f, // where rays leaving this point start (see `terminator_origin`)
}

// Where rays leaving a hit start: the point on the smooth surface the vertex normals describe,
// not the flat triangle under it (Hanika's terminator lift as published, each corner's term
// clamped to outward; raster surfaces approximate it with `terminator_lifted`), then the
// usual rounding offset.
fn terminator_origin(p: vec3f, a: vec3f, b: vec3f, c: vec3f, w: vec3f, normals: mat3x3f, ng: vec3f) -> vec3f {
    var lifted = p;
    let corners = array<vec3f, 3>(a, b, c);
    for (var i = 0u; i < 3u; i++) {
        var n = normals[i];
        if dot(n, ng) < 0.0 { n = -n; }
        lifted -= w[i] * min(0.0, dot(p - corners[i], n)) * n;
    }
    return lifted + ng * ray_offset(p);
}

// Position from the triangle (not origin + t·dir, which loses precision far away), the true
// normal, and the position's change per pixel: `dpdx`/`dpdy` are offsets of the hit for rays one
// pixel apart (primary) or a cone's width (later bounces), projected on the triangle's plane.
fn shade(hit: Hit, dir: vec3f, ddx: vec3f, ddy: vec3f, cone_width: f32) -> Shading {
    let primitive = primitive_base(hit.instance) + hit.primitive;
    let base = vertex_base(hit.instance);
    let tri = trace_triangle(primitive);
    let a = from_anchor_point(trace_vertex(tri.x + base));
    let b = from_anchor_point(trace_vertex(tri.y + base));
    let c = from_anchor_point(trace_vertex(tri.z + base));
    let w = vec3f(1.0 - hit.bary.x - hit.bary.y, hit.bary.x, hit.bary.y);
    let p = a * w.x + b * w.y + c * w.z;
    var ng = normalize(cross(b - a, c - a));
    if dot(ng, dir) > 0.0 { ng = -ng; }
    var dpdx = vec3f(0.0);
    var dpdy = vec3f(0.0);
    if cone_width > 0.0 {
        let frame = basis(ng);
        dpdx = frame[0] * cone_width;
        dpdy = frame[1] * cone_width;
    } else {
        let plane = dot(p, ng);
        dpdx = ddx * (plane / min(dot(ddx, ng), -1e-4)) - p;
        dpdy = ddy * (plane / min(dot(ddy, ng), -1e-4)) - p;
    }
    let v = -dir;
    let surface = trace_hit_surface(hit.primitive, hit.bary, dual3(p, dpdx, dpdy), ng, v, hit.instance);
    let origin = terminator_origin(p, a, b, c, w, trace_hit_vertex_normals(hit.primitive, hit.instance), ng);
    return Shading(surface, p, ng, origin);
}

// Local lights. Two strategies find them and the power heuristic weights the two. Next-event
// estimation: one light of the view is chosen with probability proportional to
// `local_selection_weight` (the illuminance it could deliver here; every local light of the view is
// a candidate, there is no clustering), a point on it is drawn by the light's own sampler (solid
// angle for a sphere and, since Ureña et al. 2013, for a rectangle), and the estimate is the
// exact layered response times `LightSample::weight` over the pick probability; the shadow ray
// stops at the sampled point. The material's bounce ray: `bounce_emitters` finds the light along
// the ray (`local_hit`) before the nearest surface and weights it against the same pick-and-sample
// density. A light is still invisible to camera rays (the raster has no emitter geometry, and a
// visible emitter is a glowing mesh); it does not occlude either. Neither the rock's
// micro-visibility (a directional-light relief term) nor cavity applies, as in the raster.
fn pick_local(view: u32, p: vec3f, state: ptr<function, u32>) -> LightSample {
    let range = light_range(view);
    let first = range.x + range.y;
    var total = 0.0;
    for (var j = first; j < first + range.w; j++) {
        total += local_selection_weight(local_light(light_records[j]), p);
    }
    if !(total > 0.0) { return light_sample_none(); }
    let mark = rnd(state) * total;
    var acc = 0.0;
    var chosen = first;
    var picked = 0.0;
    for (var j = first; j < first + range.w; j++) {
        let w = local_selection_weight(local_light(light_records[j]), p);
        if !(w > 0.0) { continue; }
        // A rounding shortfall at the end of the sum leaves the last light with weight.
        chosen = j;
        picked = w;
        acc += w;
        if mark < acc { break; }
    }
    var sample = local_sample(local_light(light_records[chosen]), p, vec2f(rnd(state), rnd(state)));
    sample.weight *= total / picked;
    sample.pdf *= picked / total;
    return sample;
}

// What a bounce ray picks up of the local lights between `p` and `t_surface` (the nearest surface
// along it, or a huge distance), times the material strategy's weight in the power heuristic with
// the light's pick-and-sample density. `bounced` is path throughput times `layered_sample`'s
// weight (already divided by `pdf_bsdf`). Air between `p` and the light dims the radiance as it
// does for the connection.
fn bounce_emitters(view: u32, p: vec3f, dir: vec3f, t_surface: f32, pdf_bsdf: f32, bounced: vec3f) -> vec3f {
    let range = light_range(view);
    let first = range.x + range.y;
    var total = 0.0;
    for (var j = first; j < first + range.w; j++) {
        total += local_selection_weight(local_light(light_records[j]), p);
    }
    if !(total > 0.0) { return vec3f(0.0); }
    var found = vec3f(0.0);
    for (var j = first; j < first + range.w; j++) {
        let light = local_light(light_records[j]);
        let hit = local_hit(light, p, dir);
        if !hit.valid || !(hit.t < t_surface) || !(hit.pdf > 0.0) { continue; }
        let pdf_light = hit.pdf * local_selection_weight(light, p) / total;
        let w = mis_power2(pdf_bsdf, pdf_light * pdf_light);
        found += hit.radiance * (w * air_along_ray(view, p, dir, hit.t).transmittance);
    }
    return bounced * found;
}

// One connection loop, one shadow query and one layered response for every proposal.
// Keeping these together also bounds the number of copies of the material in the GPU kernel.
fn direct_lighting(view: u32, sh: Shading, v: vec3f, sky: SkyPdf, can_bounce: bool, state: ptr<function, u32>) -> vec3f {
    let range = light_range(view);
    let suns = select(range.y, 0u, (params.flags & PATH_NO_SUN) != 0u);
    let s = sh.surface.sample;
    let cavity = cavity_of(sh.surface);
    var total = vec3f(0.0);
    for (var k = 0u; k < suns + 2u; k++) {
        let sun = k < suns;
        let local = k == suns;
        let i = range.x + k;
        var l = vec3f(0.0);
        var local_light_sample = light_sample_none();
        var pdf = 0.0;
        if sun {
            let record = light_records[i];
            l = record.toward;
            if record.angular_radius > 0.0 {
                let omega = disc_omega(record.angular_radius);
                let h = rnd(state) * omega / (2.0 * PI);
                let radial = sqrt(h * (2.0 - h));
                let phi = 2.0 * PI * rnd(state);
                l = normalize(basis(l) * vec3f(radial * cos(phi), radial * sin(phi), 1.0 - h));
                pdf = 1.0 / omega;
            }
        } else if local {
            if range.w == 0u { continue; }
            local_light_sample = pick_local(view, sh.p, state);
            if !local_light_sample.valid { continue; }
            l = local_light_sample.dir;
        } else {
            if !sky.enabled { continue; }
            l = sample_sky(sky, vec2f(rnd(state), rnd(state)));
            pdf = sky_pdf_at(sky, l);
        }
        if dot(sh.ng, l) <= 0.0 { continue; }
        var shadow_dir = l;
        var distance = 1.0e9;
        if local {
            let to_light = l * local_light_sample.distance + (sh.p - sh.origin);
            distance = length(to_light);
            if !(distance > 0.0) { continue; }
            shadow_dir = to_light / distance;
        }
        if occluded_to(sh.origin, shadow_dir, distance) { continue; }
        let fog_t = fog_transmittance(view, sh.origin, shadow_dir, distance, state);
        let r = layered_reflection(s, l, v);
        let direct = (r.diffuse + r.specular) * fog_t;
        // The material strategy's density for this direction, one call site for every light kind
        // (a second inlined copy of the material makes the kernel too large). A point light and a
        // delta sun are single directions the material cannot draw.
        var pdf_b = 0.0;
        if can_bounce && (pdf > 0.0 || local_light_sample.pdf > 0.0) { pdf_b = layered_pdf(s, v, l); }
        if local {
            let air = air_along_ray(view, sh.p, l, local_light_sample.distance);
            // A point light is one direction no bounce ray finds: no strategy to weigh.
            var w = 1.0;
            if pdf_b > 0.0 { w = mis_power2(local_light_sample.pdf, pdf_b * pdf_b); }
            total += direct * local_light_sample.weight * (w * air.transmittance);
            continue;
        }
        let micro = rock_directional_micro_visibility(sh.surface.micro, l, sh.ng);
        let delta = sun && pdf == 0.0;
        var segment = AirSegment(vec3f(0.0), vec3f(1.0), 1.0);
        if !delta || params.cloud.optical_depth > 0.0 {
            segment = sky_segment(view, sh.p, l);
        }
        if delta {
            total += direct * micro * illuminance_along(view, sh.p, i, l) * segment.cloud_t;
            continue;
        }
        let other_sky = select(0.0, sky_pdf_at(sky, l), sun);
        let w = mis_power2(pdf, mis_other_sq(view, l, other_sky, pdf_b, i, sun)) / pdf;
        // Evaluate the drawn disc analytically, including its rim despite f32 angular error.
        var disc = vec3f(0.0);
        for (var j = range.x; j < range.x + suns; j++) {
            let rec = light_records[j];
            let density = select(disc_pdf(rec.angular_radius, rec.toward, l), pdf, sun && i == j);
            if density > 0.0 { disc += disc_radiance(view, sh.p, j, l); }
        }
        total += direct * micro * disc * (segment.cloud_t * w);
        if sky.enabled {
            let indirect = (r.diffuse * cavity.diffuse + r.specular * cavity.specular) * fog_t;
            total += indirect * segment.luminance * w;
        }
    }
    return total;
}

// Material strategy's view of a direction that left the scene. `bounced` is path throughput times
// `layered_sample`'s weight (already divided by the mixture pdf) after Russian roulette. The weight
// is the full response, so the indirect factor scales its diffuse and specular parts separately.
// The sun disc, if the direction lies in one, uses this strategy's weight and is not cavity-scaled.
// Micro-visibility still multiplies the sun.
fn material_environment(view: u32, sh: Shading, sky: SkyPdf, dir: vec3f, pdf_bsdf: f32, bounced: vec3f, indirect: vec3f) -> vec3f {
    let pdf_s = sky_pdf_at(sky, dir);
    let w = mis_power2(pdf_bsdf, mis_other_sq(view, dir, pdf_s, 0.0, 0u, false));
    if !(w > 0.0) { return vec3f(0.0); }
    let segment = sky_segment(view, sh.p, dir);
    var total = indirect * segment.luminance * w;
    let micro = rock_directional_micro_visibility(sh.surface.micro, dir, sh.ng);
    if micro > 0.0 {
        total += bounced * micro * sun_disc_radiance(view, sh.p, dir) * (w * segment.cloud_t);
    }
    return total;
}

// ---- Fog ------------------------------------------------------------------------------------
// The fog layer (`lighting::fog`) is scattered stochastically: a free-flight distance is drawn
// along every segment by delta tracking against the medium function, and a real collision is a
// path vertex of its own. The air (`air_along_ray`) is not part of the draw: it is marched over
// the part of the segment before the collision, which is unbiased because the segment's air
// is wanted weighted by the fog transmittance, exactly the probability that the draw passes it.
// What is shared with the raster is the extinction function and the phase; the sun and sky
// transmittance through the layer is ratio tracked here, so the raster's closed form is checked
// by this and not copied from it.

const FOG_NONE: f32 = 1.0e30;
// Tentative collisions per draw. Reaching it ends the draw as "no collision" (a bias below the
// transmittance of that many mean free paths of the majorant).
const FOG_MAX_STEPS: u32 = 4096u;
// Rounding allowance on the majorant: the altitude is an f32 near 6.4e6 and the extinction changes
// by 4 % over a metre at the steepest.
const FOG_MAJORANT_MARGIN: f32 = 1.05;

// The part of the segment [0, t_max] from `p` along `dir` inside the layer's shell, and the
// extinction no point of it exceeds (the profile falls with altitude, so its value at the
// segment's lowest point): (t_in, t_out, majorant). Empty when t_out <= t_in.
fn fog_span(view: u32, p: vec3f, dir: vec3f, t_max: f32) -> vec3f {
    let av = atmospheres.views[view];
    if !fog_enabled(params.fog) || av.atmosphere == NO_ATMOSPHERE || av.atmosphere >= 4u { return vec3f(0.0); }
    let atm = atmospheres.params[av.atmosphere];
    let pos = av.up * av.r + p;
    let r0 = length(pos);
    let mu = dot(dir, pos) / r0;
    let hits = ray_sphere_intersect(r0, mu, atm.bottom_radius + fog_ceiling_m(params.fog));
    if hits.y <= 0.0 { return vec3f(0.0); }
    let t_in = max(hits.x, 0.0);
    let t_out = min(hits.y, t_max);
    // Closest approach to the planet's centre, clamped into the span.
    let t_low = clamp(-dot(pos, dir), t_in, max(t_out, t_in));
    let h_low = fog_altitude(av.r, av.h, av.up, p + dir * t_low);
    return vec3f(t_in, t_out, FOG_MAJORANT_MARGIN * fog_extinction(params.fog, h_low));
}

// The distance of the first real collision along the segment [0, t_max] from `p` along `dir`, or
// FOG_NONE. Delta tracking: tentative collisions at the majorant, each real with the probability
// extinction / majorant.
fn fog_free_flight(view: u32, p: vec3f, dir: vec3f, t_max: f32, state: ptr<function, u32>) -> f32 {
    let span = fog_span(view, p, dir, t_max);
    if !(span.y > span.x) || !(span.z > 0.0) { return FOG_NONE; }
    let av = atmospheres.views[view];
    var t = span.x;
    for (var i = 0u; i < FOG_MAX_STEPS; i++) {
        t += -log(max(rnd(state), 1.0e-7)) / span.z;
        if t >= span.y { return FOG_NONE; }
        let h = fog_altitude(av.r, av.h, av.up, p + dir * t);
        if rnd(state) * span.z < fog_extinction(params.fog, h) { return t; }
    }
    return FOG_NONE;
}

// Transmittance of the fog along [0, t_max] from `p` along `dir`: ratio tracking, an unbiased
// estimate (each tentative collision multiplies by the probability it is null).
fn fog_transmittance(view: u32, p: vec3f, dir: vec3f, t_max: f32, state: ptr<function, u32>) -> f32 {
    let span = fog_span(view, p, dir, t_max);
    if !(span.y > span.x) || !(span.z > 0.0) { return 1.0; }
    let av = atmospheres.views[view];
    var t = span.x;
    var transmittance = 1.0;
    for (var i = 0u; i < FOG_MAX_STEPS; i++) {
        t += -log(max(rnd(state), 1.0e-7)) / span.z;
        if t >= span.y { break; }
        let h = fog_altitude(av.r, av.h, av.up, p + dir * t);
        transmittance *= 1.0 - saturate(fog_extinction(params.fog, h) / span.z);
    }
    return transmittance;
}

// Light scattered toward the camera at collision `x`, for light that arrived travelling along
// `dir`: the sun and the sky sampled and weighted against the phase strategy by the power
// heuristic, as `direct_lighting` does for a surface. Not multiplied by the albedo or the
// throughput. Local lights do not light the fog (the raster has no medium for them either).
fn fog_direct(view: u32, x: vec3f, dir: vec3f, sky: SkyPdf, can_scatter: bool, state: ptr<function, u32>) -> vec3f {
    let range = light_range(view);
    let suns = select(range.y, 0u, (params.flags & PATH_NO_SUN) != 0u);
    var total = vec3f(0.0);
    for (var k = 0u; k <= suns; k++) {
        let sun = k < suns;
        let i = range.x + k;
        var l = vec3f(0.0);
        var pdf = 0.0;
        if sun {
            let record = light_records[i];
            l = record.toward;
            if record.angular_radius > 0.0 {
                let omega = disc_omega(record.angular_radius);
                let h = rnd(state) * omega / (2.0 * PI);
                let radial = sqrt(h * (2.0 - h));
                let phi = 2.0 * PI * rnd(state);
                l = normalize(basis(l) * vec3f(radial * cos(phi), radial * sin(phi), 1.0 - h));
                pdf = 1.0 / omega;
            }
        } else {
            if !sky.enabled { continue; }
            l = sample_sky(sky, vec2f(rnd(state), rnd(state)));
            pdf = sky_pdf_at(sky, l);
        }
        if occluded_to(x, l, 1.0e9) { continue; }
        let phase = fog_phase(params.fog, dot(l, dir));
        let t_fog = fog_transmittance(view, x, l, 1.0e9, state);
        var segment = AirSegment(vec3f(0.0), vec3f(1.0), 1.0);
        let delta = sun && pdf == 0.0;
        if !delta || params.cloud.optical_depth > 0.0 {
            segment = sky_segment(view, x, l);
        }
        if delta {
            total += phase * illuminance_along(view, x, i, l) * (segment.cloud_t * t_fog);
            continue;
        }
        let pdf_phase = select(0.0, phase, can_scatter);
        let other_sky = select(0.0, sky_pdf_at(sky, l), sun);
        let w = mis_power2(pdf, mis_other_sq(view, l, other_sky, pdf_phase, i, sun)) / pdf;
        var disc = vec3f(0.0);
        for (var j = range.x; j < range.x + suns; j++) {
            let rec = light_records[j];
            let density = select(disc_pdf(rec.angular_radius, rec.toward, l), pdf, sun && i == j);
            if density > 0.0 { disc += disc_radiance(view, x, j, l); }
        }
        total += phase * t_fog * (disc * (segment.cloud_t * w));
        if sky.enabled {
            total += phase * t_fog * (segment.luminance * w);
        }
    }
    return total;
}

// What the phase strategy picks up where its ray left the scene: the sky and the sun disc,
// weighted against the connections `fog_direct` makes. `scattered` is the path throughput
// after the albedo.
fn fog_environment(view: u32, x: vec3f, sky: SkyPdf, dir: vec3f, pdf_phase: f32, scattered: vec3f) -> vec3f {
    let w = mis_power2(pdf_phase, mis_other_sq(view, dir, sky_pdf_at(sky, dir), 0.0, 0u, false));
    if !(w > 0.0) { return vec3f(0.0); }
    let segment = sky_segment(view, x, dir);
    return scattered * (segment.luminance * w + sun_disc_radiance(view, x, dir) * (w * segment.cloud_t));
}

// ---- Paths ----------------------------------------------------------------------------------

struct PathSample {
    radiance: vec3f,
    albedo: vec3f,
    normal: vec3f,
    depth: f32,
}

fn primary_direction(view: u32, pixel: vec2f) -> vec3f {
    let size = views[view].render_size.xy;
    let ndc = vec2f(pixel.x / size.x * 2.0 - 1.0, 1.0 - pixel.y / size.y * 2.0);
    // Reversed Z: depth 1 is the near plane. Render space has the camera at the origin.
    let q = views[view].render_from_clip * vec4f(ndc, 1.0, 1.0);
    return normalize(q.xyz / q.w);
}

// Camera miss: the pixel asked for this direction, so there is no strategy weight. The march
// is the sky; add the finite disc attenuated by the same cloud crossing.
fn incoming_radiance(view: u32, p: vec3f, dir: vec3f) -> vec3f {
    let segment = sky_segment(view, p, dir);
    return segment.luminance + segment.cloud_t * sun_disc_radiance(view, p, dir);
}

// From a hit already in hand. The camera ray calls this; bounces stay in the loop. Segment air
// is applied before shading. Direct sun is not cavity-attenuated. The bounce throughput is the
// returned weight, then the indirect cavity factor. Russian roulette starts after the third bounce.
fn continue_from_hit(view: u32, first: Hit, event_in: f32, origin_in: vec3f, dir_in: vec3f, ddx: vec3f, ddy: vec3f, state: ptr<function, u32>) -> PathSample {
    var radiance = vec3f(0.0);
    var throughput = vec3f(1.0);
    var origin = origin_in;
    var dir = dir_in;
    var hit = first;
    var cone = 0.0;
    var spread = 0.0;
    var albedo = vec3f(0.0);
    var normal = vec3f(0.0);
    var depth = select(0.0, first.t, first.found);
    // The distance of the fog collision along the segment being walked (FOG_NONE if none), and
    // whether the path is still the camera ray's own (no scatter yet).
    var event = event_in;
    var primary = true;
    let sky = SkyPdf(planet_up(view), sky_available(view));

    for (var bounce = 0u; bounce <= params.max_bounces; bounce++) {
        if event < select(FOG_NONE, hit.t, hit.found) {
            // A collision in the fog. The air before it is marched as for a surface hit.
            let air = air_along_ray(view, origin, dir, event);
            radiance += throughput * air.luminance;
            throughput *= air.transmittance * fog_albedo(params.fog);
            let x = origin + dir * event;
            let can_scatter = bounce < params.max_bounces;
            radiance += throughput * fog_direct(view, x, dir, sky, can_scatter, state);
            if !can_scatter { break; }
            if primary {
                spread = max(length(ddx - dir_in), length(ddy - dir_in));
                cone = event * spread;
                primary = false;
            } else {
                cone += spread * event;
            }
            let scattered = fog_sample_phase(params.fog, dir, vec3f(rnd(state), rnd(state), rnd(state)));
            let pdf_phase = fog_phase(params.fog, dot(dir, scattered));
            if bounce >= 2u {
                let q = min(max(throughput.x, max(throughput.y, throughput.z)), 0.95);
                if q <= 0.0 || rnd(state) > q { break; }
                throughput /= q;
            }
            origin = x;
            dir = scattered;
            hit = closest(origin, dir);
            event = fog_free_flight(view, origin, dir, select(FOG_NONE, hit.t, hit.found), state);
            if !hit.found && event >= FOG_NONE {
                radiance += fog_environment(view, x, sky, dir, pdf_phase, throughput);
                break;
            }
            continue;
        }
        let air = air_along_ray(view, origin, dir, hit.t);
        // The medium scatters the sun whether or not the sky is a light: no-sky removes the dome
        // and the background, as the raster's hidden sky terms do, not the air in front of a hit.
        radiance += throughput * air.luminance;
        throughput *= air.transmittance;

        cone += spread * hit.t;
        let sh = shade(hit, dir, ddx, ddy, cone);
        let v = -dir;
        if primary {
            albedo = sh.surface.sample.base.color;
            normal = sh.surface.sample.geom.normal;
        }
        radiance += throughput * layered_emission(sh.surface.sample, v);

        // The final vertex has no material draw. Only strategies actually sampled share MIS.
        let can_bounce = bounce < params.max_bounces;
        radiance += throughput * direct_lighting(view, sh, v, sky, can_bounce, state);
        if !can_bounce { break; }

        let scatter = layered_sample(sh.surface.sample, v, vec3f(rnd(state), rnd(state), rnd(state)));
        if !(scatter.pdf > 0.0) || dot(sh.ng, scatter.dir) <= 0.0 || all(scatter.weight == vec3f(0.0)) { break; }

        var bounced = throughput * scatter.weight;
        if bounce >= 2u {
            let q = min(max(bounced.x, max(bounced.y, bounced.z)), 0.95);
            if q <= 0.0 || rnd(state) > q { break; }
            bounced /= q;
        }

        let response = layered_reflection(sh.surface.sample, scatter.dir, v);
        throughput = bounced * cavity_scale(response.diffuse, response.specular, cavity_of(sh.surface));
        let next = closest(sh.origin, scatter.dir);
        radiance += bounce_emitters(view, sh.p, scatter.dir, select(1.0e30, next.t, next.found), scatter.pdf, bounced);
        let next_event = fog_free_flight(view, sh.origin, scatter.dir, select(FOG_NONE, next.t, next.found), state);
        if !next.found && next_event >= FOG_NONE {
            radiance += material_environment(view, sh, sky, scatter.dir, scatter.pdf, bounced, throughput);
            break;
        }
        if all(throughput == vec3f(0.0)) { break; }
        origin = sh.origin;
        dir = scatter.dir;
        hit = next;
        event = next_event;
        if primary {
            spread = max(length(ddx - dir_in), length(ddy - dir_in));
            cone = first.t * spread;
            primary = false;
        }
    }
    return PathSample(radiance, albedo, normal, depth);
}

fn trace_path(view: u32, pixel: vec2f, state: ptr<function, u32>) -> PathSample {
    let dir = primary_direction(view, pixel);
    let ddx = primary_direction(view, pixel + vec2f(1.0, 0.0));
    let ddy = primary_direction(view, pixel + vec2f(0.0, 1.0));
    let hit = closest(vec3f(0.0), dir);
    let event = fog_free_flight(view, vec3f(0.0), dir, select(FOG_NONE, hit.t, hit.found), state);
    if !hit.found && event >= FOG_NONE {
        return PathSample(incoming_radiance(view, vec3f(0.0), dir), vec3f(0.0), vec3f(0.0), 0.0);
    }
    return continue_from_hit(view, hit, event, vec3f(0.0), dir, ddx, ddy, state);
}

@compute @workgroup_size(8, 4, 1)
fn path_trace(@builtin(global_invocation_id) id: vec3u) {
    let view = params.view;
    let size = vec2u(views[view].render_size.xy);
    if id.x >= size.x || id.y >= size.y { return; }
    let index = id.y * size.x + id.x;
    let base = PIXEL_VECS * index;
    var moments = vec4f(0.0);
    var status = vec4f(0.0);
    var sum_a = vec4f(0.0);
    var sum_n = vec4f(0.0);
    if params.sample_base == 0u {
        let centre = closest(vec3f(0.0), primary_direction(view, vec2f(id.xy) + 0.5));
        status.x = select(0.0, 1.0, centre.found);
    } else {
        moments = accum[base];
        sum_a = accum[base + 1u];
        sum_n = accum[base + 2u];
        status = accum[base + 3u];
    }
    for (var k = 0u; k < params.samples; k++) {
        var state = pcg(index ^ pcg(params.sample_base + k + pcg(params.seed)));
        let pixel = vec2f(id.xy) + 0.5 + gaussian_offset(&state);
        let sample = trace_path(view, pixel, &state);
        // Preserve evidence of invalid transport across dispatches: readback rejects this pixel.
        if any((bitcast<vec3u>(sample.radiance) & vec3u(0x7f800000u)) == vec3u(0x7f800000u)) {
            status.y += 1.0;
            continue;
        }
        status.w += 1.0;
        let y = luminance(sample.radiance);
        let delta = y - status.z;
        status.z += delta / status.w;
        moments = vec4f(moments.xyz + (sample.radiance - moments.xyz) / status.w, moments.w + delta * (y - status.z));
        sum_a += vec4f(sample.albedo, sample.depth);
        sum_n += vec4f(sample.normal, 0.0);
    }
    accum[base] = moments;
    accum[base + 1u] = sum_a;
    accum[base + 2u] = sum_n;
    accum[base + 3u] = status;
}
