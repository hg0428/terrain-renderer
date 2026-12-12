// Valley-fog experiment root shader. This file deliberately mirrors `reference.rs`: same world
// coordinates, heightfield texels, noise texels, density shaping, phase functions, light sources
// and energy-conserving midpoint integration. The CPU reference differs only in step counts.
//
// Binding contract (group 1) is documented in gpu_render.rs. The atmosphere LUT sampler is the
// bindless-table sampler id carried in params.sample_counts.w.

import gpu::pass_tex2d_array_sample_level;
import shaders::atmosphere::{
    Atmosphere, MIN_EXTINCTION, distance_to_bottom_atmosphere_boundary,
    distance_to_top_atmosphere_boundary, extinction_at, max_atmosphere_distance, mie_phase,
    ray_intersects_ground, scattering_at, scattering_phase_at,
};
import lighting::atmosphere::{atmosphere_multiscattering, atmosphere_transmittance};
import constants::{
    WORLD_MIN_X, WORLD_MIN_Z, WORLD_SIZE_X, WORLD_SIZE_Z, HEIGHT_X, HEIGHT_Z,
    NOISE_TILE, INVERSION_TOP, FOG_EXTINCTION, FOG_SCATTERING_ALBEDO,
    AEROSOL_EXTINCTION, AEROSOL_SCATTERING_ALBEDO, AEROSOL_SCALE_HEIGHT,
    FOG_FORWARD_G, FOG_BACKWARD_G, FOG_FORWARD_WEIGHT, FOG_MULTIPLE_SCATTERING, FOG_MS_VERTICAL_ATTENUATION,
    FOG_MIN_X, FOG_MIN_Y, FOG_MIN_Z, FOG_MAX_X, FOG_MAX_Y, FOG_MAX_Z,
};

struct RenderParams {
    camera_pos_exposure: vec4f,
    camera_right_tanx: vec4f,
    camera_up_tany: vec4f,
    camera_forward_unused: vec4f,
    sun_dir_unused: vec4f,
    sun_illuminance_unused: vec4f,
    step_lengths: vec4f,
    valley_strengths: vec4f,
    size_counts: vec4u,
    sample_counts: vec4u,
}

@group(1) @binding(0) var<storage, read> atmospheres: array<Atmosphere>;
@group(1) @binding(1) var transmittance_luts: texture_2d_array<f32>;
@group(1) @binding(2) var multiscattering_luts: texture_2d_array<f32>;
@group(1) @binding(3) var noise_tex: texture_3d<f32>;
@group(1) @binding(4) var noise_sampler: sampler;
@group(1) @binding(5) var<storage, read> heights: array<f32>;
@group(1) @binding(6) var<storage, read> params: RenderParams;
@group(1) @binding(7) var<storage, read_write> output: array<vec4f>;
@group(1) @binding(8) var density_tex: texture_3d<f32>;
@group(1) @binding(9) var density_sampler: sampler;

fn ss(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn height_index(x: u32, z: u32) -> u32 {
    return z * HEIGHT_X + x;
}

fn height_at(x: f32, z: f32) -> f32 {
    let gx = (x - WORLD_MIN_X) / WORLD_SIZE_X * f32(HEIGHT_X - 1u);
    let gz = (z - WORLD_MIN_Z) / WORLD_SIZE_Z * f32(HEIGHT_Z - 1u);
    if gx < 0.0 || gz < 0.0 || gx > f32(HEIGHT_X - 1u) || gz > f32(HEIGHT_Z - 1u) {
        return 900.0;
    }
    let x0 = min(u32(floor(gx)), HEIGHT_X - 2u);
    let z0 = min(u32(floor(gz)), HEIGHT_Z - 2u);
    let fx = gx - f32(x0);
    let fz = gz - f32(z0);
    let h00 = heights[height_index(x0, z0)];
    let h10 = heights[height_index(x0 + 1u, z0)];
    let h01 = heights[height_index(x0, z0 + 1u)];
    let h11 = heights[height_index(x0 + 1u, z0 + 1u)];
    return mix(mix(h00, h10, fx), mix(h01, h11, fx), fz);
}

fn height_normal(x: f32, z: f32) -> vec3f {
    let e = 90.0;
    let dx = height_at(x + e, z) - height_at(x - e, z);
    let dz = height_at(x, z + e) - height_at(x, z - e);
    return normalize(vec3f(-dx / (2.0 * e), 1.0, -dz / (2.0 * e)));
}

struct TerrainHit {
    hit: bool,
    t: f32,
}

fn terrain_f(origin: vec3f, dir: vec3f, t: f32) -> f32 {
    let p = origin + dir * t;
    return p.y - height_at(p.x, p.z);
}

fn intersect_terrain(origin: vec3f, dir: vec3f, max_distance: f32) -> TerrainHit {
    var t0 = 0.0;
    var t1 = max_distance;
    // x slab
    if abs(dir.x) < 1e-8 {
        if origin.x < WORLD_MIN_X || origin.x > WORLD_MIN_X + WORLD_SIZE_X {
            return TerrainHit(false, 0.0);
        }
    } else {
        var a = (WORLD_MIN_X - origin.x) / dir.x;
        var b = (WORLD_MIN_X + WORLD_SIZE_X - origin.x) / dir.x;
        if a > b { let q = a; a = b; b = q; }
        t0 = max(t0, a);
        t1 = min(t1, b);
    }
    // z slab
    if abs(dir.z) < 1e-8 {
        if origin.z < WORLD_MIN_Z || origin.z > WORLD_MIN_Z + WORLD_SIZE_Z {
            return TerrainHit(false, 0.0);
        }
    } else {
        var a = (WORLD_MIN_Z - origin.z) / dir.z;
        var b = (WORLD_MIN_Z + WORLD_SIZE_Z - origin.z) / dir.z;
        if a > b { let q = a; a = b; b = q; }
        t0 = max(t0, a);
        t1 = min(t1, b);
    }
    if t1 <= t0 {
        return TerrainHit(false, 0.0);
    }

    var previous_t = t0;
    if terrain_f(origin, dir, t0) <= 0.0 {
        return TerrainHit(true, t0);
    }
    let step = 100.0;
    var t = t0 + step;
    for (var iter = 0u; iter < 850u; iter++) {
        let tc = min(t, t1);
        let fc = terrain_f(origin, dir, tc);
        if fc <= 0.0 {
            var lo = previous_t;
            var hi = tc;
            for (var j = 0u; j < 22u; j++) {
                let mid = 0.5 * (lo + hi);
                if terrain_f(origin, dir, mid) <= 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return TerrainHit(true, hi);
        }
        if tc >= t1 {
            break;
        }
        previous_t = tc;
        t += step;
    }
    return TerrainHit(false, 0.0);
}

fn terrain_sun_visibility(origin: vec3f, dir: vec3f, max_distance: f32, steps: u32) -> f32 {
    if dir.y <= 0.0 {
        return 0.0;
    }
    if origin.y < height_at(origin.x, origin.z) - 0.25 {
        return 0.0;
    }
    for (var i = 1u; i <= steps; i++) {
        let t = max_distance * pow(f32(i) / f32(steps), 1.35);
        let p = origin + dir * t;
        if p.x < WORLD_MIN_X || p.x > WORLD_MIN_X + WORLD_SIZE_X || p.z < WORLD_MIN_Z || p.z > WORLD_MIN_Z + WORLD_SIZE_Z {
            break;
        }
        if p.y < height_at(p.x, p.z) - 0.2 {
            return 0.0;
        }
        if p.y > 5200.0 {
            break;
        }
    }
    return 1.0;
}

fn sample_noise(p: vec3f, scale: vec3f, offset: vec3f) -> f32 {
    let q = fract((p * scale) / vec3f(NOISE_TILE) + offset);
    return textureSampleLevel(noise_tex, noise_sampler, q, 0.0).r;
}

fn sample_density(p: vec3f) -> vec2f {
    let q = (p - fog_min()) / (fog_max() - fog_min());
    return textureSampleLevel(density_tex, density_sampler, q, 0.0).rg;
}

fn capsule_distance(x: f32, z: f32, ax: f32, az: f32, bx: f32, bz: f32) -> vec2f {
    let px = x - ax;
    let pz = z - az;
    let vx = bx - ax;
    let vz = bz - az;
    let t = clamp((px * vx + pz * vz) / (vx * vx + vz * vz), 0.0, 1.0);
    let dx = px - vx * t;
    let dz = pz - vz * t;
    return vec2f(sqrt(dx * dx + dz * dz), t);
}

fn capsule_mask(x: f32, z: f32, ax: f32, az: f32, bx: f32, bz: f32, width: f32, soft: f32) -> f32 {
    let d = capsule_distance(x, z, ax, az, bx, bz).x;
    return ss(width, width - soft, d);
}

fn valley_masks(x: f32, z: f32) -> vec3f {
    let basin1 = capsule_mask(x, z, -12000.0, 10000.0, -10000.0, -8000.0, 5200.0, 2000.0);
    let basin2 = capsule_mask(x, z, -14000.0, 12000.0, -7000.0, 18000.0, 4500.0, 1700.0);
    let spill_dt = capsule_distance(x, z, -9000.0, 2000.0, -4000.0, 3000.0);
    let spill = ss(2200.0, 700.0, spill_dt.x) * (1.0 - 0.55 * spill_dt.y);
    return vec3f(basin1, basin2, spill);
}

struct MediumDensity {
    fog: f32,
    aerosol: f32,
}

fn medium_density_at(p: vec3f, valley_strengths: vec2f) -> MediumDensity {
    let masks = valley_masks(p.x, p.z);
    var horizontal = valley_strengths.x * masks.x + valley_strengths.y * masks.y + 0.42 * valley_strengths.x * masks.z;
    horizontal = clamp(horizontal, 0.0, 1.35);
    let aerosol_height = max(p.y - 1250.0, 0.0);
    let aerosol = AEROSOL_EXTINCTION * exp(-aerosol_height / AEROSOL_SCALE_HEIGHT) * (0.35 + 0.65 * min(horizontal, 1.0));
    let unit = sample_density(p);
    let fog = FOG_EXTINCTION * (unit.x * valley_strengths.x + unit.y * valley_strengths.y);
    return MediumDensity(fog, aerosol);
}

fn hg_phase(g: f32, cos_theta: f32) -> f32 {
    let denom = 1.0 + g * g - 2.0 * g * cos_theta;
    return 0.07957747154594767 * (1.0 - g * g) / (denom * sqrt(denom));
}

fn fog_phase(cos_theta: f32) -> f32 {
    return FOG_FORWARD_WEIGHT * hg_phase(FOG_FORWARD_G, cos_theta) + (1.0 - FOG_FORWARD_WEIGHT) * hg_phase(FOG_BACKWARD_G, cos_theta);
}

struct BoxInterval {
    hit: bool,
    t0: f32,
    t1: f32,
}

fn ray_box(origin: vec3f, dir: vec3f, mn: vec3f, mx: vec3f) -> BoxInterval {
    var t0 = 0.0;
    var t1 = 1e30;
    for (var axis = 0; axis < 3; axis++) {
        let o = origin[axis];
        let d = dir[axis];
        if abs(d) < 1e-9 {
            if o < mn[axis] || o > mx[axis] {
                return BoxInterval(false, 0.0, 0.0);
            }
        } else {
            var a = (mn[axis] - o) / d;
            var b = (mx[axis] - o) / d;
            if a > b { let q = a; a = b; b = q; }
            t0 = max(t0, a);
            t1 = min(t1, b);
        }
    }
    return BoxInterval(t1 > t0, t0, t1);
}

fn fog_min() -> vec3f { return vec3f(FOG_MIN_X, FOG_MIN_Y, FOG_MIN_Z); }
fn fog_max() -> vec3f { return vec3f(FOG_MAX_X, FOG_MAX_Y, FOG_MAX_Z); }

fn medium_shadow_optical_depth(p: vec3f, sun_dir: vec3f, valley_strengths: vec2f, steps: u32) -> f32 {
    let interval = ray_box(p, sun_dir, fog_min(), fog_max());
    if !interval.hit {
        return 0.0;
    }
    let start = max(interval.t0, 0.0);
    let end = min(interval.t1, 24000.0);
    if end <= start {
        return 0.0;
    }
    let len = end - start;
    let dt = len / f32(max(steps, 1u));
    var tau = 0.0;
    for (var i = 0u; i < steps; i++) {
        let q = p + sun_dir * (start + dt * (f32(i) + 0.5));
        let d = medium_density_at(q, valley_strengths);
        tau += (d.fog + d.aerosol) * dt;
    }
    return tau;
}

fn medium_vertical_optical_depth(p: vec3f, valley_strengths: vec2f, steps: u32) -> f32 {
    let top = min(max(FOG_MAX_Y - p.y, 0.0), 2500.0);
    if top <= 0.0 {
        return 0.0;
    }
    let dt = top / f32(max(steps, 1u));
    var tau = 0.0;
    for (var i = 0u; i < steps; i++) {
        let q = p + vec3f(0.0, 1.0, 0.0) * (dt * (f32(i) + 0.5));
        let d = medium_density_at(q, valley_strengths);
        tau += (d.fog + d.aerosol) * dt;
    }
    return tau;
}

fn atmosphere_position(atm: Atmosphere, p: vec3f) -> vec3f {
    return vec3f(p.x, p.y + atm.bottom_radius, p.z);
}

fn safe_ratio(numerator: vec3f, denominator: vec3f) -> vec3f {
    return vec3f(
        select(0.0, numerator.x / denominator.x, denominator.x > 1e-7),
        select(0.0, numerator.y / denominator.y, denominator.y > 1e-7),
        select(0.0, numerator.z / denominator.z, denominator.z > 1e-7),
    );
}

struct SegmentResult {
    luminance: vec3f,
    transmittance: vec3f,
}

fn integrate_uniform_segment(
    origin: vec3f,
    dir: vec3f,
    start: f32,
    end: f32,
    in_fog_box: bool,
    throughput_in: vec3f,
) -> SegmentResult {
    if end <= start {
        return SegmentResult(vec3f(0.0), throughput_in);
    }
    let atm = atmospheres[0];
    let len = end - start;
    let step_len = select(params.step_lengths.y, params.step_lengths.x, in_fog_box);
    let max_steps = select(params.size_counts.w, params.size_counts.z, in_fog_box);
    let steps = clamp(u32(ceil(len / step_len)), 1u, max(max_steps, 1u));
    let dt = len / f32(steps);
    let sun_dir = params.sun_dir_unused.xyz;
    let sun_e = params.sun_illuminance_unused.xyz;
    let mu_view_sun = dot(dir, sun_dir);
    let mie_ph = mie_phase(atm.mie_asymmetry, mu_view_sun);
    let fog_ph = fog_phase(mu_view_sun);
    var throughput = throughput_in;
    var luminance = vec3f(0.0);
    let valley_strengths = params.valley_strengths.xy;
    let lut_sampler = params.sample_counts.w;

    for (var i = 0u; i < steps; i++) {
        let t = start + dt * (f32(i) + 0.5);
        let p = origin + dir * t;
        let ap = atmosphere_position(atm, p);
        let r = length(ap);
        let altitude = max(r - atm.bottom_radius, 0.0);
        let air_scattering = scattering_at(atm, altitude);
        let air_extinction = extinction_at(atm, altitude);
        let air_phase_scattering = scattering_phase_at(atm, altitude, mu_view_sun);
        var local = MediumDensity(0.0, 0.0);
        if in_fog_box {
            local = medium_density_at(p, valley_strengths);
        }
        let fog_extinction = local.fog + local.aerosol;
        let fog_scattering = local.fog * FOG_SCATTERING_ALBEDO + local.aerosol * AEROSOL_SCATTERING_ALBEDO;
        let extinction = air_extinction + vec3f(fog_extinction);

        let sun_atmosphere = atmosphere_transmittance(transmittance_luts, lut_sampler, 0u, atm, r, dot(normalize(ap), sun_dir));
        let fog_active = local.fog > 1e-7;
        var terrain_vis = 1.0;
        if fog_active {
            terrain_vis = terrain_sun_visibility(p + vec3f(0.0, 0.35, 0.0), sun_dir, params.step_lengths.z, params.sample_counts.z);
        }
        var tau_shadow = 0.0;
        if in_fog_box && fog_active {
            tau_shadow = medium_shadow_optical_depth(p, sun_dir, valley_strengths, params.sample_counts.x);
        }
        let direct_transmittance = sun_atmosphere * terrain_vis * exp(-tau_shadow);
        let direct_air = sun_e * direct_transmittance * air_phase_scattering;
        let fog_direct_scattering = local.fog * FOG_SCATTERING_ALBEDO * fog_ph + local.aerosol * AEROSOL_SCATTERING_ALBEDO * mie_ph;
        let direct_fog = sun_e * direct_transmittance * vec3f(fog_direct_scattering);
        var tau_up = 0.0;
        if in_fog_box && fog_active {
            tau_up = medium_vertical_optical_depth(p, valley_strengths, params.sample_counts.y);
        }
        let ms_transmittance = sun_atmosphere * terrain_vis * exp(-tau_up * FOG_MS_VERTICAL_ATTENUATION);
        let multiple_fog = sun_e * ms_transmittance * vec3f(local.fog * FOG_SCATTERING_ALBEDO * FOG_MULTIPLE_SCATTERING);

        let mu_sun = dot(normalize(ap), sun_dir);
        let psi = atmosphere_multiscattering(multiscattering_luts, lut_sampler, 0u, atm, r, mu_sun);
        let fog_ambient_visibility = exp(-tau_up * 1.35);
        let ambient = sun_e * psi * (air_scattering + vec3f(fog_scattering * fog_ambient_visibility));

        let source = direct_air + direct_fog + multiple_fog + ambient;
        let tau = extinction * dt;
        let transmittance_step = exp(-tau);
        let integral = safe_ratio(source * (vec3f(1.0) - transmittance_step), extinction);
        luminance += throughput * integral;
        throughput *= transmittance_step;
        if max(throughput.x, max(throughput.y, throughput.z)) < 1e-5 {
            break;
        }
    }
    return SegmentResult(luminance, throughput);
}

struct MediumResult {
    luminance: vec3f,
    transmittance: vec3f,
}

fn integrate_medium_ray(origin: vec3f, dir: vec3f, max_distance: f32) -> MediumResult {
    let atm = atmospheres[0];
    let ap = atmosphere_position(atm, origin);
    let r = length(ap);
    if r >= atm.top_radius {
        return MediumResult(vec3f(0.0), vec3f(1.0));
    }
    let mu = dot(ap, dir) / r;
    let atmosphere_end = max_atmosphere_distance(atm, r, mu);
    let end = min(atmosphere_end, max_distance);
    if end <= 0.0 {
        return MediumResult(vec3f(0.0), vec3f(1.0));
    }

    let boxi = ray_box(origin, dir, fog_min(), fog_max());
    var throughput = vec3f(1.0);
    var luminance = vec3f(0.0);
    if boxi.hit && min(boxi.t1, end) > max(boxi.t0, 0.0) {
        let f0 = min(max(boxi.t0, 0.0), end);
        let f1 = min(boxi.t1, end);
        var part = integrate_uniform_segment(origin, dir, 0.0, f0, false, throughput);
        luminance += part.luminance;
        throughput = part.transmittance;
        part = integrate_uniform_segment(origin, dir, f0, f1, true, throughput);
        luminance += part.luminance;
        throughput = part.transmittance;
        part = integrate_uniform_segment(origin, dir, f1, end, false, throughput);
        luminance += part.luminance;
        throughput = part.transmittance;
    } else {
        let part = integrate_uniform_segment(origin, dir, 0.0, end, false, throughput);
        luminance += part.luminance;
        throughput = part.transmittance;
    }
    return MediumResult(luminance, throughput);
}

fn surface_albedo(p: vec3f) -> vec3f {
    let n = height_normal(p.x, p.z);
    let slope = 1.0 - n.y;
    let clump = sample_noise(vec3f(p.x, 0.0, p.z), vec3f(3.1, 0.0, 3.1), vec3f(0.11, 0.83, 0.29));
    let variation = sample_noise(vec3f(p.x, 0.0, p.z), vec3f(7.0, 0.0, 7.0), vec3f(0.59, 0.07, 0.61));
    let tree_line = 2050.0 + (clump - 0.5) * 260.0;
    let low_enough = 1.0 - ss(tree_line, tree_line + 160.0, p.y);
    let flat_enough = 1.0 - ss(0.10, 0.28, slope);
    let forest = clamp(low_enough * flat_enough * ss(0.30, 0.68, clump), 0.0, 0.92);
    let rock = clamp(ss(0.13, 0.30, slope) * (0.55 + 0.45 * variation), 0.0, 0.88);
    let snow_bright = 0.70 + 0.24 * variation;
    let snow = vec3f(0.82, 0.86, 0.90) * snow_bright;
    let tree = vec3f(0.018, 0.058, 0.027) * (0.75 + 0.5 * variation);
    let stone = vec3f(0.16, 0.115, 0.085) * (0.75 + 0.5 * clump);
    return mix(mix(snow, tree, forest), stone, rock);
}

fn shade_surface(p: vec3f) -> vec3f {
    let atm = atmospheres[0];
    let n = height_normal(p.x, p.z);
    let albedo = surface_albedo(p);
    let ap = atmosphere_position(atm, p);
    let r = length(ap);
    let sun_dir = params.sun_dir_unused.xyz;
    let sun_e = params.sun_illuminance_unused.xyz;
    let ndotl = max(dot(n, sun_dir), 0.0);
    var terrain_vis = 0.0;
    if ndotl > 0.0 {
        terrain_vis = terrain_sun_visibility(p + n * 0.6, sun_dir, params.step_lengths.z, params.sample_counts.z);
    }
    let valley_strengths = params.valley_strengths.xy;
    let tau_shadow = medium_shadow_optical_depth(p + n * 0.6, sun_dir, valley_strengths, params.sample_counts.x);
    let sun_t = atmosphere_transmittance(transmittance_luts, params.sample_counts.w, 0u, atm, r, dot(normalize(ap), sun_dir)) * terrain_vis * exp(-tau_shadow);
    let direct = sun_e * sun_t * (ndotl / 3.1415926535897932);
    let psi = atmosphere_multiscattering(multiscattering_luts, params.sample_counts.w, 0u, atm, r, dot(normalize(ap), sun_dir));
    let tau_up = medium_vertical_optical_depth(p, valley_strengths, params.sample_counts.y);
    let fog_vis = exp(-tau_up * 1.2);
    let hemisphere = 0.5 + 0.5 * n.y;
    let ambient = sun_e * psi * hemisphere * fog_vis;
    return (direct + ambient) * albedo;
}

fn camera_ray(x: u32, y: u32) -> vec3f {
    let width = f32(params.size_counts.x);
    let height = f32(params.size_counts.y);
    let nx = ((f32(x) + 0.5) / width) * 2.0 - 1.0;
    let ny = 1.0 - ((f32(y) + 0.5) / height) * 2.0;
    return normalize(
        params.camera_forward_unused.xyz +
        params.camera_right_tanx.xyz * (nx * params.camera_right_tanx.w) +
        params.camera_up_tany.xyz * (ny * params.camera_up_tany.w)
    );
}

@compute @workgroup_size(8, 8, 1)
fn render(@builtin(global_invocation_id) id: vec3u) {
    let width = params.size_counts.x;
    let height = params.size_counts.y;
    if id.x >= width || id.y >= height {
        return;
    }
    let origin = params.camera_pos_exposure.xyz;
    let dir = camera_ray(id.x, id.y);
    let hit = intersect_terrain(origin, dir, 80000.0);
    var max_distance = 150000.0;
    if hit.hit {
        max_distance = hit.t;
    }
    let medium = integrate_medium_ray(origin, dir, max_distance);
    var color = medium.luminance;
    if hit.hit {
        let p = origin + dir * hit.t;
        color += medium.transmittance * shade_surface(p);
    }
    output[id.y * width + id.x] = vec4f(color, 1.0);
}
