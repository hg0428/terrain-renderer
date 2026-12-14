// Progressive reference path tracer (foundations §5, plan step 8): one compute thread per pixel,
// `params.samples` paths per dispatch, summed into `accum`.
//
// Shared with the real-time frame: the traced triangles are the raster's frozen cut, the surface
// at a hit comes from the geometry owner's `trace::hit` module (which calls the same material
// evaluation as its fragment shader), the response is `layered_reflection`, the sun's
// transmittance and the sky are the lighting library's atmosphere functions.
//
// Its own (so mistakes in the real-time light loop show up as differences):
//   - Sun and other directional lights: next-event estimation, a direction drawn uniformly over the
//     light's disc and a shadow ray. Transmittance is read for that direction, so the planet's limb
//     cuts the disc exactly. No roughness floor, no terminator softening, no shadow filtering.
//   - Sky: the atmosphere raymarch from the hit, along the ray (the function the sky-view table is
//     baked with), for every path that leaves the scene. No spherical harmonics, no probe.
//   - Bounce: cosine-weighted directions about the true triangle normal, evaluated with the full
//     layered response. Unbiased, but glossy lobes converge slowly (no lobe sampling yet).
//   - Russian roulette after the third bounce.
// Not modelled: air between surfaces (the sky-and-air pass still adds aerial perspective to the
// camera segment), local lights, transmission through surfaces, the terrain's stand-in terms for
// snow bounce, wrap, rim and glints (those are what this is meant to replace).
// `enable wgpu_ray_query` comes with trace::geometry (WESL wants imports first).

import render_core::view::views;
import lighting::lights::{
    light_range, light_records, light_ranges, atmospheres, transmittance_luts, multiscattering_luts,
    environment_radiance, multi_bounce_ao, NO_ATMOSPHERE, NO_ENVIRONMENT, MAX_ENVIRONMENTS, LIGHT_TRANSMITTED,
};
import lighting::atmosphere::{atmosphere_raymarch, atmosphere_transmittance};
import lighting::cloud::{CloudEval, CloudLayerGpu, cloud_composite_sky, cloud_layer_eval};
import material::rock::rock_directional_micro_visibility;
import shaders::surface::{Dual3, dual3};
import shaders::pbr::layered::{layered_reflection, layered_emission};
import trace::geometry::{TraceSurface, trace_scene, trace_vertex, trace_triangle};
import trace::hit::{trace_hit_surface, trace_hit_vertex_normals};

struct PathParams {
    view: u32,
    sample_base: u32,     // paths already in `accum`; 0 overwrites it
    samples: u32,         // paths per pixel in this dispatch
    max_bounces: u32,     // 0: direct light at the first hit only
    sky_steps: u32,       // raymarch samples for a path that leaves the scene
    flags: u32,           // PATH_*
    seed: u32,
    _pad: u32,
    cloud: CloudLayerGpu,
}
var<immediate> params: PathParams;

const PATH_NO_SKY: u32 = 1u;      // light paths only from directional lights
const PATH_NO_SUN: u32 = 2u;      // skip next-event estimation of directional lights

// Two entries per pixel. [2i]: rgb = sum of radiance (nits, not pre-exposed), a = sum of squared
// luminance. [2i + 1]: x = 1 if a ray through the pixel centre hit the scene in the latest
// dispatch, for the resolve pass to compare with the raster's coverage.
@group(3) @binding(5) var<storage, read_write> accum: array<vec4f>;

const PI: f32 = 3.14159265358979;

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

fn basis(n: vec3f) -> mat3x3f {
    // Duff et al. 2017, branchless orthonormal basis.
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n);
}

fn cosine_direction(n: vec3f, u: vec2f) -> vec3f {
    let r = sqrt(u.x);
    let phi = 2.0 * PI * u.y;
    let z = sqrt(max(1.0 - u.x, 0.0));
    return normalize(basis(n) * vec3f(r * cos(phi), r * sin(phi), z));
}

fn cone_direction(axis: vec3f, cos_max: f32, u: vec2f) -> vec3f {
    let c = 1.0 - u.x * (1.0 - cos_max);
    let s = sqrt(max(1.0 - c * c, 0.0));
    let phi = 2.0 * PI * u.y;
    return normalize(basis(axis) * vec3f(s * cos(phi), s * sin(phi), c));
}

// ---- Rays -----------------------------------------------------------------------------------

struct Hit {
    found: bool,
    t: f32,
    primitive: u32,
    bary: vec2f,
}

fn closest(origin: vec3f, dir: vec3f) -> Hit {
    var rq: ray_query;
    rayQueryInitialize(&rq, trace_scene, RayDesc(0u, 0xFFu, 0.0, 1.0e9, origin, dir));
    loop {
        if !rayQueryProceed(&rq) { break; }
    }
    let h = rayQueryGetCommittedIntersection(&rq);
    if h.kind == RAY_QUERY_INTERSECTION_NONE {
        return Hit(false, 0.0, 0u, vec2f(0.0));
    }
    return Hit(true, h.t, h.primitive_index, h.barycentrics);
}

fn occluded(origin: vec3f, dir: vec3f) -> bool {
    var rq: ray_query;
    rayQueryInitialize(&rq, trace_scene, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, 0.0, 1.0e9, origin, dir));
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

// ---- Light ----------------------------------------------------------------------------------

// Radiance arriving along `dir` from outside the scene at render-space point `p`, sun disc
// excluded (directional lights are sampled explicitly).
fn sky_radiance(view: u32, p: vec3f, dir: vec3f) -> vec3f {
    if (params.flags & PATH_NO_SKY) != 0u { return vec3f(0.0); }
    let range = light_range(view);
    let av = atmospheres.views[view];
    if av.atmosphere == NO_ATMOSPHERE || av.atmosphere >= 4u {
        if range.z != NO_ENVIRONMENT && range.z < MAX_ENVIRONMENTS {
            return environment_radiance(range.z, dir, 0.0);
        }
        return vec3f(0.0);
    }
    let atm = atmospheres.params[av.atmosphere];
    let pos = av.up * av.r + p;
    var sky = vec3f(0.0);
    var cloud_lum = vec3f(0.0);
    var cloud_t = 1.0;
    var cloud_evaled = false;
    let has_cloud = params.cloud.optical_depth > 0.0 && params.cloud.coverage > 0.0;
    for (var i = range.x; i < range.x + range.y; i++) {
        let record = light_records[i];
        if (record.flags & LIGHT_TRANSMITTED) == 0u { continue; }
        let march = atmosphere_raymarch(transmittance_luts, multiscattering_luts, light_ranges.header.filter_sampler,
            av.atmosphere, atm, pos, dir, 1.0e30, record.toward, record.illuminance, params.sky_steps, false);
        sky += march.luminance;
        if has_cloud {
            let c = cloud_layer_eval(
                transmittance_luts, multiscattering_luts, light_ranges.header.filter_sampler,
                av.atmosphere, atm, params.cloud, pos, dir, 1.0e30, record.toward, record.illuminance,
            );
            cloud_lum += c.luminance;
            if !cloud_evaled {
                cloud_t = c.transmittance;
                cloud_evaled = true;
            }
        }
    }
    if cloud_evaled && cloud_t < 1.0 {
        let above_shell = length(pos) >= atm.bottom_radius + params.cloud.altitude_m;
        sky = cloud_composite_sky(sky, CloudEval(cloud_lum, cloud_t), above_shell);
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

// Next-event estimation of every directional light of the view at a shaded point. Uniform over
// the disc: radiance E / Ω times pdf 1 / Ω leaves E times the response (which includes n·l).
// `origin` is where shadow rays leave (`Shading::origin`); the front test uses the surface's own
// geometric normal, as the raster's light loop does, not the facet's.
fn direct_light(view: u32, surface: TraceSurface, p: vec3f, origin: vec3f, v: vec3f, state: ptr<function, u32>) -> vec3f {
    if (params.flags & PATH_NO_SUN) != 0u { return vec3f(0.0); }
    let s = surface.sample;
    let range = light_range(view);
    var total = vec3f(0.0);
    for (var i = range.x; i < range.x + range.y; i++) {
        let record = light_records[i];
        let u = vec2f(rnd(state), rnd(state));
        var l = record.toward;
        if record.angular_radius > 0.0 {
            l = cone_direction(record.toward, cos(record.angular_radius), u);
        }
        if dot(s.geom.geometric_normal, l) <= 0.0 { continue; }
        var e = record.illuminance;
        if (record.flags & LIGHT_TRANSMITTED) != 0u {
            e *= light_transmittance(view, p, l);
        }
        if all(e <= vec3f(0.0)) { continue; }
        // The same stepped-bed/crevice visibility the raster applies to direct light. It is
        // independent of the macro shadow ray and never attenuates indirect transport.
        let micro_vis = rock_directional_micro_visibility(surface.micro, l, s.geom.geometric_normal);
        if micro_vis <= 0.0 || occluded(origin, l) { continue; }
        let r = layered_reflection(s, l, v);
        total += (r.diffuse + r.specular) * (e * micro_vis);
    }
    return total;
}

// ---- Surfaces -------------------------------------------------------------------------------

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
    // Each corner's tangent plane lifts p by how far p lies below it; blend by barycentrics.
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
    let tri = trace_triangle(hit.primitive);
    let a = trace_vertex(tri.x);
    let b = trace_vertex(tri.y);
    let c = trace_vertex(tri.z);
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
        // Primary rays start at the camera (the origin): intersect the neighbours' rays with
        // the plane through p.
        let plane = dot(p, ng);
        dpdx = ddx * (plane / min(dot(ddx, ng), -1e-4)) - p;
        dpdy = ddy * (plane / min(dot(ddy, ng), -1e-4)) - p;
    }
    let v = -dir;
    let surface = trace_hit_surface(hit.primitive, hit.bary, dual3(p, dpdx, dpdy), ng, v);
    let origin = terminator_origin(p, a, b, c, w, trace_hit_vertex_normals(hit.primitive), ng);
    return Shading(surface, p, ng, origin);
}

fn luminance(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn primary_direction(view: u32, pixel: vec2f) -> vec3f {
    let size = views[view].render_size.xy;
    let ndc = vec2f(pixel.x / size.x * 2.0 - 1.0, 1.0 - pixel.y / size.y * 2.0);
    // Reversed Z: depth 1 is the near plane. Render space has the camera at the origin.
    let q = views[view].render_from_clip * vec4f(ndc, 1.0, 1.0);
    return normalize(q.xyz / q.w);
}

fn trace_path(view: u32, pixel: vec2f, state: ptr<function, u32>) -> vec3f {
    var dir = primary_direction(view, pixel);
    let ddx = primary_direction(view, pixel + vec2f(1.0, 0.0));
    let ddy = primary_direction(view, pixel + vec2f(0.0, 1.0));
    var origin = vec3f(0.0);
    var throughput = vec3f(1.0);
    var radiance = vec3f(0.0);
    var cone = 0.0;
    var spread = 0.0;
    for (var bounce = 0u; bounce <= params.max_bounces; bounce++) {
        let hit = closest(origin, dir);
        if !hit.found {
            radiance += throughput * sky_radiance(view, origin, dir);
            break;
        }
        cone += spread * hit.t;
        let sh = shade(hit, dir, ddx, ddy, cone);
        let v = -dir;
        radiance += throughput * layered_emission(sh.surface.sample, v);
        radiance += throughput * direct_light(view, sh.surface, sh.p, sh.origin, v, state);
        if bounce == params.max_bounces { break; }

        let l = cosine_direction(sh.ng, vec2f(rnd(state), rnd(state)));
        let cos_l = dot(sh.ng, l);
        if cos_l <= 1e-6 { break; }
        let r = layered_reflection(sh.surface.sample, l, v);
        // Everything after this edge is indirect irradiance at `sh`: sky on a miss, or direct
        // light gathered at later surfaces. Occlude it once here with the material cavity's
        // multi-bounce chromatic diffuse factor and the raster's matching specular power.
        // Direct light at `sh` was added above and is never multiplied by cavity; macro
        // geometric occlusion is already integrated by the traced ray itself.
        let cavity = saturate(sh.surface.micro_cavity);
        let ao_diff = multi_bounce_ao(cavity, sh.surface.sample.base.color);
        let ao_spec = select(0.0, saturate(pow(cavity, 1.35)), cavity > 0.0);
        throughput *= (r.diffuse * ao_diff + r.specular * ao_spec) * (PI / cos_l);
        if bounce >= 2u {
            let q = min(max(throughput.x, max(throughput.y, throughput.z)), 0.95);
            if q <= 0.0 || rnd(state) > q { break; }
            throughput /= q;
        }
        origin = sh.origin;
        dir = l;
        // A diffuse bounce spreads the footprint widely; texture detail at later hits is filtered.
        if cone <= 0.0 { cone = length(sh.p) * 1.0e-3; }
        spread = 0.1;
    }
    return radiance;
}

@compute @workgroup_size(8, 8, 1)
fn path_trace(@builtin(global_invocation_id) id: vec3u) {
    let view = params.view;
    let size = vec2u(views[view].render_size.xy);
    if id.x >= size.x || id.y >= size.y { return; }
    let index = id.y * size.x + id.x;
    var sum = vec4f(0.0);
    for (var k = 0u; k < params.samples; k++) {
        var state = pcg(index ^ pcg(params.sample_base + k + pcg(params.seed)));
        let jitter = vec2f(rnd(&state), rnd(&state));
        var l = trace_path(view, vec2f(id.xy) + jitter, &state);
        // A non-finite sample is dropped as black rather than poisoning the pixel.
        if any(l != l) || any(abs(l) > vec3f(3.0e38)) { l = vec3f(0.0); }
        let y = luminance(l);
        sum += vec4f(l, y * y);
    }
    if params.sample_base == 0u {
        accum[2u * index] = sum;
    } else {
        accum[2u * index] += sum;
    }
    // Every dispatch, so the coverage check sees the structure as it is now.
    let centre = closest(vec3f(0.0), primary_direction(view, vec2f(id.xy) + 0.5));
    accum[2u * index + 1u] = vec4f(select(0.0, 1.0, centre.found), 0.0, 0.0, 0.0);
}
