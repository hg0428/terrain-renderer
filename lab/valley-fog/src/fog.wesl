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
    NOISE_TILE, INVERSION_TOP, FOG_EXTINCTION, FOG_VERTICAL_STEP, FOG_SCATTERING_ALBEDO,
    AEROSOL_EXTINCTION, AEROSOL_SCATTERING_ALBEDO, AEROSOL_SCALE_HEIGHT,
    FOG_FORWARD_G, FOG_BACKWARD_G, FOG_FORWARD_WEIGHT, FOG_MULTIPLE_SCATTERING, FOG_MS_VERTICAL_ATTENUATION,
    FOG_MIN_X, FOG_MIN_Y, FOG_MIN_Z, FOG_MAX_X, FOG_MAX_Y, FOG_MAX_Z,
    TERRAIN_BLOCK_CELLS, TERRAIN_BLOCK_X, TERRAIN_BLOCK_Z,
};

struct RenderParams {
    camera_pos_exposure: vec4f,
    camera_right_tanx: vec4f,
    camera_up_tany: vec4f,
    camera_forward_heightmax: vec4f,
    sun_dir: vec4f,
    sun_illuminance: vec4f,
    step_lengths: vec4f,
    valley_strengths: vec4f,
    size_counts: vec4u,
    sample_counts: vec4u,
    surface_counts: vec4u,
    spatial_counts: vec4u,
    numerical_controls: vec4f,
    shadow_right_minu: vec4f,
    shadow_up_minv: vec4f,
    shadow_forward_mindepth: vec4f,
    shadow_misc: vec4f,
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
@group(1) @binding(10) var lighting_tex: texture_3d<f32>;
@group(1) @binding(11) var<storage, read> terrain_blocks: array<vec2f>;
@group(1) @binding(12) var<storage, read_write> medium_inscatter: array<vec2u>;
@group(1) @binding(13) var<storage, read_write> medium_transdepth: array<vec2u>;
@group(1) @binding(14) var<storage, read_write> surface_depth: array<vec4f>;
@group(1) @binding(15) var<storage, read> sun_shadow_depth: array<f32>;
@group(1) @binding(16) var<storage, read_write> surface_color: array<vec4f>;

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

fn cell_index_rect(p: f32, cell_size: f32, dir: f32, cells: u32) -> u32 {
    var q = i32(floor(p / cell_size));
    let frac = p / cell_size - f32(q);
    if dir < 0.0 && abs(frac) < 1e-6 {
        q -= 1;
    }
    return u32(clamp(q, 0, i32(cells) - 1));
}

fn horizontal_cell_exit_rect(x: f32, z: f32, cx: u32, cz: u32, sx: f32, sz: f32, hx: f32, hz: f32) -> f32 {
    var out = 1e30;
    if hx > 0.0 {
        out = min(out, ((f32(cx) + 1.0) * sx - x) / hx);
    } else if hx < 0.0 {
        out = min(out, (f32(cx) * sx - x) / hx);
    }
    if hz > 0.0 {
        out = min(out, ((f32(cz) + 1.0) * sz - z) / hz);
    } else if hz < 0.0 {
        out = min(out, (f32(cz) * sz - z) / hz);
    }
    return max(out, min(sx, sz) * 1e-6);
}

// Exact ray/bilinear-patch solve for one rectangular heightfield cell. The quadratic is solved
// in local horizontal distance from the cell entry to avoid large-coordinate cancellation.
// Returns the first global horizontal hit in [t0,t1], or -1.
fn solve_leaf_hit(
    ox: f32,
    oz: f32,
    oy: f32,
    hx: f32,
    hz: f32,
    slope: f32,
    sx: f32,
    sz: f32,
    cx: u32,
    cz: u32,
    t0: f32,
    t1: f32,
) -> f32 {
    if cx >= HEIGHT_X - 1u || cz >= HEIGHT_Z - 1u || t1 <= t0 {
        return -1.0;
    }
    let x0 = f32(cx) * sx;
    let z0 = f32(cz) * sz;
    let h00 = heights[height_index(cx, cz)];
    let h10 = heights[height_index(cx + 1u, cz)];
    let h01 = heights[height_index(cx, cz + 1u)];
    let h11 = heights[height_index(cx + 1u, cz + 1u)];
    let c0 = h00;
    let cu = h10 - h00;
    let cv = h01 - h00;
    let cuv = h11 - h10 - h01 + h00;
    let au = hx / sx;
    let bu = (ox - x0) / sx;
    let av = hz / sz;
    let bv = (oz - z0) / sz;
    let h2 = cuv * au * av;
    let h1 = cu * au + cv * av + cuv * (au * bv + av * bu);
    let h0 = c0 + cu * bu + cv * bv + cuv * bu * bv;

    // f(t) = ray vertical - surface vertical = a t^2 + b t + c.
    let a = -h2;
    let b = slope - h1;
    let c = oy - h0;
    let tolerance = min(sx, sz) * 1e-6;
    let lo = -tolerance;
    let hi = t1 - t0 + tolerance;
    var best = 1e30;
    if abs(a) < 1e-12 {
        if abs(b) > 1e-12 {
            let root = -c / b;
            if root >= lo && root <= hi {
                best = root;
            }
        }
    } else {
        let disc0 = b * b - 4.0 * a * c;
        if disc0 >= -1e-5 {
            let disc = sqrt(max(disc0, 0.0));
            let q = -0.5 * (b + select(-disc, disc, b >= 0.0));
            var r0 = 1e30;
            var r1 = 1e30;
            if abs(q) > 1e-12 {
                r0 = q / a;
                r1 = c / q;
            } else {
                r0 = (-b - disc) / (2.0 * a);
                r1 = (-b + disc) / (2.0 * a);
            }
            if r0 >= lo && r0 <= hi {
                best = min(best, r0);
            }
            if r1 >= lo && r1 <= hi {
                best = min(best, r1);
            }
        }
    }
    if best < 1e29 {
        return t0 + max(best, 0.0);
    }
    // Conservative roundoff handling on shared edges. Evaluate the surface at the cell entry;
    // h0 is the quadratic extrapolated back to horizontal t=0 and must not be used here.
    if oy < h0 - tolerance {
        return t0;
    }
    return -1.0;
}

// Exact closest-hit traversal of the rectangular bilinear heightfield. This is the validation
// harness's terrain visibility/depth oracle. It is deliberately analytic rather than a fixed
// step march: every crossed cell is visited and its quadratic patch is solved. Production may
// replace the oracle with terrain-page/hierarchical tracing or rendered opaque depth, but must
// preserve this conservative no-missed-ridge contract.
fn trace_terrain_exact(origin: vec3f, direction: vec3f, min_distance: f32, max_distance: f32) -> f32 {
    if max_distance <= min_distance || min_distance < 0.0 {
        return -1.0;
    }
    let d = normalize(direction);
    let horizontal_len = length(d.xz);
    if horizontal_len < 1e-7 {
        let h = height_at(origin.x, origin.z);
        if origin.y <= h {
            return min_distance;
        }
        if d.y >= 0.0 {
            return -1.0;
        }
        let hit = (origin.y - h) / (-d.y);
        if hit >= min_distance && hit <= max_distance {
            return hit;
        }
        return -1.0;
    }

    let hx = d.x / horizontal_len;
    let hz = d.z / horizontal_len;
    let slope = d.y / horizontal_len;
    let ox = origin.x - WORLD_MIN_X;
    let oz = origin.z - WORLD_MIN_Z;
    let sx = WORLD_SIZE_X / f32(HEIGHT_X - 1u);
    let sz = WORLD_SIZE_Z / f32(HEIGHT_Z - 1u);

    var enter = 0.0;
    var exit = 1e30;
    if abs(hx) < 1e-8 {
        if ox < 0.0 || ox > WORLD_SIZE_X {
            return -1.0;
        }
    } else {
        var ax = (0.0 - ox) / hx;
        var bx = (WORLD_SIZE_X - ox) / hx;
        if ax > bx { let q = ax; ax = bx; bx = q; }
        enter = max(enter, ax);
        exit = min(exit, bx);
    }
    if abs(hz) < 1e-8 {
        if oz < 0.0 || oz > WORLD_SIZE_Z {
            return -1.0;
        }
    } else {
        var az = (0.0 - oz) / hz;
        var bz = (WORLD_SIZE_Z - oz) / hz;
        if az > bz { let q = az; az = bz; bz = q; }
        enter = max(enter, az);
        exit = min(exit, bz);
    }
    enter = max(enter, min_distance * horizontal_len);
    exit = min(exit, max_distance * horizontal_len);
    if enter >= exit {
        return -1.0;
    }

    let x_enter = ox + hx * enter;
    let z_enter = oz + hz * enter;
    if origin.y + slope * enter < height_at(x_enter + WORLD_MIN_X, z_enter + WORLD_MIN_Z) - 0.002 {
        return enter / horizontal_len;
    }

    let epsilon = min(sx, sz) * 1e-7;
    let block_sx = sx * f32(TERRAIN_BLOCK_CELLS);
    let block_sz = sz * f32(TERRAIN_BLOCK_CELLS);
    var cursor = enter;
    var completed_without_hit = false;
    let max_height = params.camera_forward_heightmax.w;
    for (var outer_guard = 0u; outer_guard < TERRAIN_BLOCK_X + TERRAIN_BLOCK_Z + 8u; outer_guard++) {
        if cursor >= exit {
            completed_without_hit = true;
            break;
        }
        let x = ox + hx * cursor;
        let z = oz + hz * cursor;
        let bx = cell_index_rect(x, block_sx, hx, TERRAIN_BLOCK_X);
        let bz = cell_index_rect(z, block_sz, hz, TERRAIN_BLOCK_Z);
        let raw_block_exit = cursor + horizontal_cell_exit_rect(x, z, bx, bz, block_sx, block_sz, hx, hz);
        let block_exit = min(raw_block_exit, exit);
        let y0 = origin.y + slope * cursor;
        let y1 = origin.y + slope * block_exit;
        let bounds = terrain_blocks[bz * TERRAIN_BLOCK_X + bx];

        // Conservative block skip. Ray height is linear in horizontal distance and bilinear
        // terrain is bounded by vertex min/max, so an entirely-above interval cannot intersect.
        if min(y0, y1) > bounds.y + 0.002 {
            cursor = raw_block_exit + max(epsilon, raw_block_exit * 1e-6);
            continue;
        }
        if slope > 0.0 && y1 > max_height + 0.01 {
            return -1.0;
        }

        // Potentially occupied block: scan its leaf cells in order and solve each bilinear patch.
        var leaf_cursor = cursor;
        for (var leaf_guard = 0u; leaf_guard < TERRAIN_BLOCK_CELLS * 4u; leaf_guard++) {
            if leaf_cursor >= block_exit {
                break;
            }
            let lx = ox + hx * leaf_cursor;
            let lz = oz + hz * leaf_cursor;
            let cx = cell_index_rect(lx, sx, hx, HEIGHT_X - 1u);
            let cz = cell_index_rect(lz, sz, hz, HEIGHT_Z - 1u);
            let raw_cell_exit = leaf_cursor + horizontal_cell_exit_rect(lx, lz, cx, cz, sx, sz, hx, hz);
            let cell_exit = min(raw_cell_exit, block_exit);
            let hit_horizontal = solve_leaf_hit(lx, lz, origin.y + slope * leaf_cursor, hx, hz, slope, sx, sz, cx, cz, leaf_cursor, cell_exit);
            if hit_horizontal >= 0.0 {
                return hit_horizontal / horizontal_len;
            }
            leaf_cursor = raw_cell_exit + max(epsilon, raw_cell_exit * 1e-6);
        }
        // A diagonal crossing of an 8x8 block needs at most sixteen leaf steps. If the larger
        // guard did not finish the block, treat the position as a conservative hit rather than
        // risking a missed ridge.
        if leaf_cursor < block_exit {
            return leaf_cursor / horizontal_len;
        }
        cursor = raw_block_exit + max(epsilon, raw_block_exit * 1e-6);
    }
    if completed_without_hit {
        return -1.0;
    }
    // The monotone DDA should never exhaust this guard for finite inputs. Treat exhaustion as a
    // conservative hit at the cursor rather than risking a missed occluder.
    return cursor / horizontal_len;
}

fn intersect_terrain(origin: vec3f, dir: vec3f, max_distance: f32) -> TerrainHit {
    let t = trace_terrain_exact(origin, dir, 0.0, max_distance);
    return TerrainHit(t >= 0.0, t);
}

fn terrain_sun_visibility_exact(origin: vec3f, dir: vec3f, max_distance: f32) -> f32 {
    if dir.y <= 0.0 {
        return 0.0;
    }
    if trace_terrain_exact(origin, dir, 0.0, max_distance) >= 0.0 {
        return 0.0;
    }
    return 1.0;
}

fn sample_noise(p: vec3f, scale: vec3f, offset: vec3f) -> f32 {
    let q = fract((p * scale) / vec3f(NOISE_TILE) + offset);
    return textureSampleLevel(noise_tex, noise_sampler, q, 0.0).r;
}

fn fog_min() -> vec3f {
    return vec3f(FOG_MIN_X, FOG_MIN_Y, FOG_MIN_Z);
}

fn fog_max() -> vec3f {
    return vec3f(FOG_MAX_X, FOG_MAX_Y, FOG_MAX_Z);
}

fn inside_fog_box(p: vec3f) -> bool {
    let mn = fog_min();
    let mx = fog_max();
    return p.x >= mn.x && p.x <= mx.x && p.y >= mn.y && p.y <= mx.y && p.z >= mn.z && p.z <= mx.z;
}

fn sample_density(p: vec3f) -> vec2f {
    if !inside_fog_box(p) {
        return vec2f(0.0);
    }
    let q = (p - fog_min()) / (fog_max() - fog_min());
    return textureSampleLevel(density_tex, density_sampler, q, 0.0).rg;
}

fn sample_lighting(p: vec3f) -> vec4f {
    let q = (p - fog_min()) / (fog_max() - fog_min());
    return textureSampleLevel(lighting_tex, density_sampler, q, 0.0);
}



struct MediumDensity {
    fog: f32,
    aerosol: f32,
}

fn aerosol_extinction_at(y: f32) -> f32 {
    let aerosol_height = max(y - 1250.0, 0.0);
    return AEROSOL_EXTINCTION * exp(-aerosol_height / AEROSOL_SCALE_HEIGHT);
}

// Exact optical depth of the exponential aerosol along a straight segment. This mirrors
// aerosol_optical_depth in medium.rs; dense water fog is quadrature/bake data, aerosol is analytic.
fn aerosol_optical_depth(y: f32, dir_y: f32, length: f32) -> f32 {
    if length <= 0.0 {
        return 0.0;
    }
    let density0 = aerosol_extinction_at(y);
    if abs(dir_y) < 1e-6 {
        return density0 * length;
    }
    return density0 * (AEROSOL_SCALE_HEIGHT / dir_y) * (1.0 - exp(-dir_y * length / AEROSOL_SCALE_HEIGHT));
}

fn medium_density_at(p: vec3f, valley_strengths: vec2f) -> MediumDensity {
    let unit = sample_density(p);
    let fog = FOG_EXTINCTION * (unit.x * valley_strengths.x + unit.y * valley_strengths.y);
    return MediumDensity(fog, aerosol_extinction_at(p.y));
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

fn medium_shadow_optical_depth(p: vec3f, sun_dir: vec3f, valley_strengths: vec2f, steps: u32) -> f32 {
    var tau = aerosol_optical_depth(p.y, sun_dir.y, 24000.0);
    let interval = ray_box(p, sun_dir, fog_min(), fog_max());
    let start = max(interval.t0, 0.0);
    let end = min(interval.t1, 24000.0);
    if interval.hit && end > start {
        let len = end - start;
        let dt = len / f32(max(steps, 1u));
        for (var i = 0u; i < max(steps, 1u); i++) {
            let q = p + sun_dir * (start + dt * (f32(i) + 0.5));
            let unit = sample_density(q);
            tau += FOG_EXTINCTION * (unit.x * valley_strengths.x + unit.y * valley_strengths.y) * dt;
        }
    }
    return tau;
}

fn medium_vertical_optical_depth(p: vec3f, valley_strengths: vec2f, steps: u32) -> f32 {
    let top = min(max(FOG_MAX_Y - p.y, 0.0), 2500.0);
    var tau = aerosol_optical_depth(p.y, 1.0, 2500.0);
    if top > 0.0 {
        let dt = top / f32(max(steps, 1u));
        for (var i = 0u; i < max(steps, 1u); i++) {
            let q = p + vec3f(0.0, 1.0, 0.0) * (dt * (f32(i) + 0.5));
            let unit = sample_density(q);
            tau += FOG_EXTINCTION * (unit.x * valley_strengths.x + unit.y * valley_strengths.y) * dt;
        }
    }
    return tau;
}


fn terrain_shadow_texel_visibility(x: i32, y: i32, receiver_depth: f32) -> f32 {
    let resolution = i32(params.shadow_misc.w);
    let cx = clamp(x, 0, resolution - 1);
    let cy = clamp(y, 0, resolution - 1);
    let terrain_depth = sun_shadow_depth[u32(cy) * u32(resolution) + u32(cx)];
    if terrain_depth < 1e29 && terrain_depth < receiver_depth - params.shadow_misc.z {
        return 0.0;
    }
    return 1.0;
}

fn terrain_sun_visibility_shadow(p: vec3f) -> f32 {
    let u = (dot(p, params.shadow_right_minu.xyz) - params.shadow_right_minu.w) / params.shadow_misc.x;
    let v = (dot(p, params.shadow_up_minv.xyz) - params.shadow_up_minv.w) / params.shadow_misc.y;
    if u < 0.0 || v < 0.0 || u > 1.0 || v > 1.0 {
        return 1.0;
    }
    let receiver_depth = dot(p, params.shadow_forward_mindepth.xyz);
    let x = u * params.shadow_misc.w - 0.5;
    let y = v * params.shadow_misc.w - 0.5;
    let x0 = i32(floor(x));
    let y0 = i32(floor(y));
    let fx = clamp(x - f32(x0), 0.0, 1.0);
    let fy = clamp(y - f32(y0), 0.0, 1.0);
    let v00 = terrain_shadow_texel_visibility(x0, y0, receiver_depth);
    let v10 = terrain_shadow_texel_visibility(x0 + 1, y0, receiver_depth);
    let v01 = terrain_shadow_texel_visibility(x0, y0 + 1, receiver_depth);
    let v11 = terrain_shadow_texel_visibility(x0 + 1, y0 + 1, receiver_depth);
    let a = v00 * (1.0 - fx) + v10 * fx;
    let b = v01 * (1.0 - fx) + v11 * fx;
    return a * (1.0 - fy) + b * fy;
}

struct MediumLighting {
    tau_shadow: f32,
    tau_up: f32,
}

fn in_lighting_grid(p: vec3f) -> bool {
    return inside_fog_box(p);
}

// Real-time lighting lookup. The baked texture stores unit optical depth per independent basin;
// because extinction is linear in the basin strengths, multiplying after trilinear reconstruction
// preserves independent control exactly. Outside the grid (notably terrain surfaces below the
// inversion volume) both CPU and GPU fall back to the direct march rather than clamping a wrong
// edge value.
fn medium_lighting_at(p: vec3f, sun_dir: vec3f, valley_strengths: vec2f) -> MediumLighting {
    let use_baked = params.valley_strengths.z > 0.5;
    if use_baked && in_lighting_grid(p) {
        let light = sample_lighting(p);
        let fog_shadow = light.x * valley_strengths.x + light.y * valley_strengths.y;
        let fog_up = light.z * valley_strengths.x + light.w * valley_strengths.y;
        return MediumLighting(
            fog_shadow + aerosol_optical_depth(p.y, sun_dir.y, 24000.0),
            fog_up + aerosol_optical_depth(p.y, 1.0, 2500.0),
        );
    }
    return MediumLighting(
        medium_shadow_optical_depth(p, sun_dir, valley_strengths, params.sample_counts.x),
        medium_vertical_optical_depth(p, valley_strengths, params.sample_counts.y),
    );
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
    let uniform_dt = len / f32(steps);
    let sun_dir = params.sun_dir.xyz;
    let sun_e = params.sun_illuminance.xyz;
    let mu_view_sun = dot(dir, sun_dir);
    let mie_ph = mie_phase(atm.mie_asymmetry, mu_view_sun);
    let fog_ph = fog_phase(mu_view_sun);
    var throughput = throughput_in;
    var luminance = vec3f(0.0);
    let valley_strengths = params.valley_strengths.xy;
    let lut_sampler = params.sample_counts.w;

    var cursor = start;
    for (var guard = 0u; guard < steps + 512u; guard++) {
        if cursor >= end {
            break;
        }
        var dt = min(uniform_dt, end - cursor);
        if in_fog_box && abs(dir.y) > 1e-6 {
            // Resolve predominantly vertical inversion/noise variation on steep rays without
            // paying the cost on shallow rays. This is quadrature refinement, not a density change.
            dt = min(dt, FOG_VERTICAL_STEP / abs(dir.y));
        }
        if dt <= 1e-6 {
            break;
        }
        let t = cursor + dt * 0.5;
        let p = origin + dir * t;
        let ap = atmosphere_position(atm, p);
        let r = length(ap);
        let altitude = max(r - atm.bottom_radius, 0.0);
        let air_scattering = scattering_at(atm, altitude);
        let air_extinction = extinction_at(atm, altitude);
        let air_phase_scattering = scattering_phase_at(atm, altitude, mu_view_sun);
        // Aerosol is global height-dependent haze. Dense fog channels are explicitly zero outside
        // their world-space box, so the medium has no hard horizontal boundary leak.
        let local = medium_density_at(p, valley_strengths);
        let fog_extinction = local.fog + local.aerosol;
        let fog_scattering = local.fog * FOG_SCATTERING_ALBEDO + local.aerosol * AEROSOL_SCATTERING_ALBEDO;
        let extinction = air_extinction + vec3f(fog_extinction);

        let sun_atmosphere = atmosphere_transmittance(transmittance_luts, lut_sampler, 0u, atm, r, dot(normalize(ap), sun_dir));
        let fog_active = local.fog > 1e-7;
        var terrain_vis = 1.0;
        var tau_shadow = 0.0;
        var tau_up = 0.0;
        if fog_active {
            let lighting = medium_lighting_at(p, sun_dir, valley_strengths);
            // Production-shaped interface: filtered terrain shadow-map depth comparison. The exact
            // oracle remains a validation override rather than a per-sample production ray cast.
            terrain_vis = terrain_sun_visibility_shadow(p + vec3f(0.0, 0.35, 0.0));
            if params.valley_strengths.w > 0.5 {
                terrain_vis = terrain_sun_visibility_exact(p + vec3f(0.0, 0.35, 0.0), sun_dir, params.step_lengths.z);
            }
            tau_shadow = lighting.tau_shadow;
            tau_up = lighting.tau_up;
        }
        let direct_transmittance = sun_atmosphere * terrain_vis * exp(-tau_shadow);
        let direct_air = sun_e * direct_transmittance * air_phase_scattering;
        let fog_direct_scattering = local.fog * FOG_SCATTERING_ALBEDO * fog_ph + local.aerosol * AEROSOL_SCATTERING_ALBEDO * mie_ph;
        let direct_fog = sun_e * direct_transmittance * vec3f(fog_direct_scattering);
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
        cursor += dt;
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
    let sun_dir = params.sun_dir.xyz;
    let sun_e = params.sun_illuminance.xyz;
    let ndotl = max(dot(n, sun_dir), 0.0);
    let valley_strengths = params.valley_strengths.xy;
    let surface_lighting_p = p + n * 0.6;
    // Same contract as the CPU mirror: surface optical depth uses the sparse direct quadrature
    // allocated for once-per-pixel opaque shading, while terrain visibility uses the exact
    // validation oracle. Production opaque radiance is an input to the fog pass; it must already
    // be fog-aware to this standard or use an equivalent terrain-shading interface. The coarser
    // baked optical-depth field is reserved for the much denser in-volume sampling problem.
    let tau_shadow = medium_shadow_optical_depth(surface_lighting_p, sun_dir, valley_strengths, params.surface_counts.x);
    let tau_up = medium_vertical_optical_depth(surface_lighting_p, valley_strengths, params.surface_counts.y);
    var terrain_vis = 0.0;
    if ndotl > 0.0 {
        // Opaque surfaces use the exact validation oracle here. In production this lighting is
        // supplied by the terrain renderer/shadow atlas rather than being a marginal fog cost.
        terrain_vis = terrain_sun_visibility_exact(p + n * 0.6 + vec3f(0.0, 0.35, 0.0), sun_dir, params.step_lengths.z);
    }
    let sun_t = atmosphere_transmittance(transmittance_luts, params.sample_counts.w, 0u, atm, r, dot(normalize(ap), sun_dir)) * terrain_vis * exp(-tau_shadow);
    let direct = sun_e * sun_t * (ndotl / 3.1415926535897932);
    let psi = atmosphere_multiscattering(multiscattering_luts, params.sample_counts.w, 0u, atm, r, dot(normalize(ap), sun_dir));
    let fog_vis = exp(-tau_up * 1.2);
    let hemisphere = 0.5 + 0.5 * n.y;
    let ambient = sun_e * psi * hemisphere * fog_vis;
    return (direct + ambient) * albedo;
}

fn camera_ray_sized(x: u32, y: u32, width: u32, height: u32) -> vec3f {
    let nx = ((f32(x) + 0.5) / f32(width)) * 2.0 - 1.0;
    let ny = 1.0 - ((f32(y) + 0.5) / f32(height)) * 2.0;
    return normalize(
        params.camera_forward_heightmax.xyz +
        params.camera_right_tanx.xyz * (nx * params.camera_right_tanx.w) +
        params.camera_up_tany.xyz * (ny * params.camera_up_tany.w)
    );
}

fn termination_distance(origin: vec3f, dir: vec3f) -> f32 {
    let hit = intersect_terrain(origin, dir, 80000.0);
    if hit.hit {
        return hit.t;
    }
    return 150000.0;
}

fn depth_weight(low_depth: f32, depth: f32) -> f32 {
    // Log-depth bilateral weighting: a near ridge and a far ridge must not share volume samples,
    // while small low/high-resolution ray differences on the same surface remain interpolateable.
    let ratio = abs(log((max(low_depth, 1.0) + 1.0) / (max(depth, 1.0) + 1.0)));
    let q = ratio / 0.08;
    return exp(-q * q);
}

fn optical_depth_from_transmittance(t: vec3f) -> vec3f {
    return -log(max(t, vec3f(1e-6)));
}

fn transmittance_from_optical_depth(tau: vec3f) -> vec3f {
    return exp(-max(tau, vec3f(0.0)));
}

fn decode_lowres_inscatter(packed: vec2u) -> vec3f {
    let xy = unpack2x16float(packed.x);
    let za = unpack2x16float(packed.y);
    return vec3f(xy, za.x) * 64.0;
}

fn decode_lowres_transdepth(packed: vec2u) -> vec4f {
    let xy = unpack2x16float(packed.x);
    let zd = unpack2x16float(packed.y);
    return vec4f(xy, zd.x, zd.y * 150000.0);
}

fn lowres_inscatter_index(index: u32) -> vec3f {
    return decode_lowres_inscatter(medium_inscatter[index]);
}

fn lowres_transdepth_index(index: u32) -> vec4f {
    return decode_lowres_transdepth(medium_transdepth[index]);
}

fn lowres_tau_at(ix: i32, iy: i32, low_w: u32, low_h: u32) -> vec3f {
    let sx = clamp(ix, 0, i32(low_w) - 1);
    let sy = clamp(iy, 0, i32(low_h) - 1);
    return lowres_transdepth_index(u32(sy) * low_w + u32(sx)).xyz;
}

fn lowres_luminance_at(ix: i32, iy: i32, low_w: u32, low_h: u32) -> vec3f {
    let sx = clamp(ix, 0, i32(low_w) - 1);
    let sy = clamp(iy, 0, i32(low_h) - 1);
    return lowres_inscatter_index(u32(sy) * low_w + u32(sx));
}

fn lowres_neighborhood_edge_parts(x: u32, y: u32, depth: f32) -> vec2f {
    let full_w = params.size_counts.x;
    let full_h = params.size_counts.y;
    let low_w = params.spatial_counts.x;
    let low_h = params.spatial_counts.y;
    let ux = (f32(x) + 0.5) * f32(low_w) / f32(full_w) - 0.5;
    let uy = (f32(y) + 0.5) * f32(low_h) / f32(full_h) - 0.5;
    if ux < 0.0 || uy < 0.0 || ux > f32(low_w - 1u) || uy > f32(low_h - 1u) {
        return vec2f(1.0, 1.0);
    }
    let bx = i32(floor(ux));
    let by = i32(floor(uy));
    let fx = ux - f32(bx);
    let fy = uy - f32(by);
    // First-order optical-depth variation is representable exactly by log-space bilinear
    // reconstruction. Refine only curvature/discontinuities rather than every extinction gradient.
    var curvature = 0.0;
    var lum_curvature = 0.0;
    var depth_risk = 0.0;
    for (var i = 0; i < 4; i++) {
        let dx = i % 2;
        let dy = i / 2;
        let cx0 = bx + dx;
        let cy0 = by + dy;
        let c = lowres_tau_at(cx0, cy0, low_w, low_h);
        let curve_x = lowres_tau_at(cx0 - 1, cy0, low_w, low_h) + lowres_tau_at(cx0 + 1, cy0, low_w, low_h) - c * 2.0;
        let curve_y = lowres_tau_at(cx0, cy0 - 1, low_w, low_h) + lowres_tau_at(cx0, cy0 + 1, low_w, low_h) - c * 2.0;
        let curve = max(abs(curve_x), abs(curve_y));
        curvature = max(curvature, max(curve.x, max(curve.y, curve.z)));
        let lc = lowres_luminance_at(cx0, cy0, low_w, low_h);
        let lx = lowres_luminance_at(cx0 - 1, cy0, low_w, low_h) + lowres_luminance_at(cx0 + 1, cy0, low_w, low_h) - lc * 2.0;
        let ly = lowres_luminance_at(cx0, cy0 - 1, low_w, low_h) + lowres_luminance_at(cx0, cy0 + 1, low_w, low_h) - lc * 2.0;
        let lscale = max(lc.x, max(lc.y, lc.z)) + 2000.0;
        lum_curvature = max(lum_curvature, max(max(abs(lx.x), abs(lx.y)), max(abs(lx.z), max(abs(ly.x), max(abs(ly.y), abs(ly.z))))) / lscale);
        let sx = clamp(cx0, 0, i32(low_w) - 1);
        let sy = clamp(cy0, 0, i32(low_h) - 1);
        let index = u32(sy) * low_w + u32(sx);
        var spatial = 1.0;
        if dx == 0 { spatial *= 1.0 - fx; } else { spatial *= fx; }
        if dy == 0 { spatial *= 1.0 - fy; } else { spatial *= fy; }
        let sample_depth = lowres_transdepth_index(index).w;
        let ratio = abs(log((max(sample_depth, 1.0) + 1.0) / (max(depth, 1.0) + 1.0)));
        if ratio > 0.12 {
            depth_risk = max(depth_risk, spatial);
        }
    }
    let curvature_q = floor(curvature * 100.0) / 100.0;
    return vec2f(select(0.0, 1.0, curvature_q > params.numerical_controls.x || lum_curvature > params.numerical_controls.y), select(0.0, 1.0, depth_risk > 0.03));
}

fn lowres_neighborhood_edge(x: u32, y: u32, depth: f32) -> bool {
    let parts = lowres_neighborhood_edge_parts(x, y, depth);
    return parts.x > 0.5 || parts.y > 0.5;
}

fn upsample_medium(x: u32, y: u32, depth: f32) -> MediumResult {
    let full_w = params.size_counts.x;
    let full_h = params.size_counts.y;
    let low_w = params.spatial_counts.x;
    let low_h = params.spatial_counts.y;
    let ux = (f32(x) + 0.5) * f32(low_w) / f32(full_w) - 0.5;
    let uy = (f32(y) + 0.5) * f32(low_h) / f32(full_h) - 0.5;
    let bx = floor(ux);
    let by = floor(uy);
    let fx = ux - bx;
    let fy = uy - by;
    var luminance = vec3f(0.0);
    var optical_depth = vec3f(0.0);
    var weight_sum = 0.0;
    var nearest_index = 0u;
    var nearest_distance = 1e30;

    for (var i = 0; i < 4; i++) {
        let dx = i % 2;
        let dy = i / 2;
        let sx = clamp(i32(bx) + dx, 0, i32(low_w) - 1);
        let sy = clamp(i32(by) + dy, 0, i32(low_h) - 1);
        let index = u32(sy) * low_w + u32(sx);
        var spatial = 1.0;
        if dx == 0 {
            spatial *= 1.0 - fx;
        } else {
            spatial *= fx;
        }
        if dy == 0 {
            spatial *= 1.0 - fy;
        } else {
            spatial *= fy;
        }
        let sample_t = lowres_transdepth_index(index);
        let w = spatial * depth_weight(sample_t.w, depth);
        luminance += lowres_inscatter_index(index) * w;
        optical_depth += sample_t.xyz * w;
        weight_sum += w;
        let du = f32(sx) - ux;
        let dv = f32(sy) - uy;
        let dist2 = du * du + dv * dv;
        if dist2 < nearest_distance {
            nearest_distance = dist2;
            nearest_index = index;
        }
    }
    if weight_sum < 1e-5 {
        return MediumResult(lowres_inscatter_index(nearest_index), transmittance_from_optical_depth(lowres_transdepth_index(nearest_index).xyz));
    }
    return MediumResult(luminance / weight_sum, transmittance_from_optical_depth(optical_depth / weight_sum));
}

// Validation-harness stand-in for the production opaque depth pass. In production this input is
// the already-existing terrain/geometry depth buffer; keeping it separate here prevents the fog
// composite from hiding opaque-geometry traversal cost inside the fog measurement.
@compute @workgroup_size(8, 8, 1)
fn depth_prepass(@builtin(global_invocation_id) id: vec3u) {
    let width = params.size_counts.x;
    let height = params.size_counts.y;
    if id.x >= width || id.y >= height {
        return;
    }
    let origin = params.camera_pos_exposure.xyz;
    let dir = camera_ray_sized(id.x, id.y, width, height);
    let hit = intersect_terrain(origin, dir, 80000.0);
    var depth = 150000.0;
    var hit_flag = 0.0;
    if hit.hit {
        depth = hit.t;
        hit_flag = 1.0;
    }
    surface_depth[id.y * width + id.x] = vec4f(depth, hit_flag, 0.0, 0.0);
    var radiance = vec3f(0.0);
    if hit.hit {
        radiance = shade_surface(origin + dir * hit.t);
    }
    surface_color[id.y * width + id.x] = vec4f(radiance, 1.0);
}

// Half/quarter-resolution participating-media pass. It writes in-scattered radiance, spectral
// transmittance, and the ray termination distance used by the full-resolution bilateral composite.
@compute @workgroup_size(8, 8, 1)
fn volume(@builtin(global_invocation_id) id: vec3u) {
    let width = params.spatial_counts.x;
    let height = params.spatial_counts.y;
    if id.x >= width || id.y >= height {
        return;
    }
    let origin = params.camera_pos_exposure.xyz;
    let dir = camera_ray_sized(id.x, id.y, width, height);
    // Opaque depth at the low-resolution ray centre. This is the production depth input rather
    // than a private heightfield ray cast. Depth discontinuities in the low-res neighbourhood are
    // detected by the composite and refined at full resolution.
    let full_w = params.size_counts.x;
    let full_h = params.size_counts.y;
    let cx = min(u32(floor((f32(id.x) + 0.5) * f32(full_w) / f32(width))), full_w - 1u);
    let cy = min(u32(floor((f32(id.y) + 0.5) * f32(full_h) / f32(height))), full_h - 1u);
    let max_distance = surface_depth[cy * full_w + cx].x;
    let medium = integrate_medium_ray(origin, dir, max_distance);
    let index = id.y * width + id.x;
    let lum_scaled = medium.luminance / 64.0;
    let tau = optical_depth_from_transmittance(medium.transmittance);
    medium_inscatter[index] = vec2u(pack2x16float(lum_scaled.xy), pack2x16float(vec2f(lum_scaled.z, 0.0)));
    medium_transdepth[index] = vec2u(pack2x16float(tau.xy), pack2x16float(vec2f(tau.z, max_distance / 150000.0)));
}

// Full-resolution opaque-surface and composition pass. The volumetric result is spatially low
// frequency, but depth discontinuities at occluding ridges are protected by bilateral weights.
// Expensive refined rays are compacted inside the 8×8 workgroup. Unlike whole-tile expansion,
// only actual edge pixels are integrated; unlike naive per-pixel branching, those rays occupy
// contiguous SIMD lanes instead of leaving every lane on a divergent long path.
var<workgroup> refine_count: atomic<u32>;
var<workgroup> refine_local_indices: array<u32, 64>;
var<workgroup> refine_inscatter: array<vec4f, 64>;
var<workgroup> refine_transdepth: array<vec4f, 64>;

@compute @workgroup_size(8, 8, 1)
fn composite(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local_index: u32, @builtin(workgroup_id) workgroup: vec3u) {
    let width = params.size_counts.x;
    let height = params.size_counts.y;
    let in_bounds = id.x < width && id.y < height;
    let origin = params.camera_pos_exposure.xyz;
    let cx = min(id.x, width - 1u);
    let cy = min(id.y, height - 1u);
    let dir = camera_ray_sized(cx, cy, width, height);
    let depth_info = surface_depth[cy * width + cx];
    let hit_surface = depth_info.y > 0.5;
    let max_distance = depth_info.x;
    // Edge lanes in a partial workgroup still participate in every barrier. First compact edge
    // pixels into workgroup-local slots, then process those slots contiguously. No non-edge pixel
    // is refined merely because it shares a tile with an edge.
    if local_index == 0u {
        atomicStore(&refine_count, 0u);
    }
    workgroupBarrier();
    let edge_parts = lowres_neighborhood_edge_parts(cx, cy, max_distance);
    let pixel_edge = in_bounds && (edge_parts.x > 0.5 || edge_parts.y > 0.5);
    var edge_slot = 64u;
    if pixel_edge {
        edge_slot = atomicAdd(&refine_count, 1u);
        refine_local_indices[edge_slot] = local_index;
    }
    workgroupBarrier();
    let count = atomicLoad(&refine_count);
    if local_index < count {
        let refined_local = refine_local_indices[local_index];
        let rx = workgroup.x * 8u + refined_local % 8u;
        let ry = workgroup.y * 8u + refined_local / 8u;
        let rdir = camera_ray_sized(rx, ry, width, height);
        let rdepth_info = surface_depth[ry * width + rx];
        let refined = integrate_medium_ray(origin, rdir, rdepth_info.x);
        refine_inscatter[local_index] = vec4f(refined.luminance, 0.0);
        refine_transdepth[local_index] = vec4f(refined.transmittance, 0.0);
    }
    workgroupBarrier();
    if !in_bounds {
        return;
    }

    var medium = upsample_medium(cx, cy, max_distance);
    if pixel_edge {
        medium = MediumResult(refine_inscatter[edge_slot].xyz, refine_transdepth[edge_slot].xyz);
    }
    var color = medium.luminance;
    if hit_surface {
        color += medium.transmittance * surface_color[cy * width + cx].xyz;
    }
    output[cy * width + cx] = vec4f(color, edge_parts.x + edge_parts.y * 2.0);
}

// Reference-quality full-resolution path retained as an explicit ablation/control. Production
// uses volume+composite; this entry is still useful to separate upsampling error from quadrature.
@compute @workgroup_size(8, 8, 1)
fn render(@builtin(global_invocation_id) id: vec3u) {
    let width = params.size_counts.x;
    let height = params.size_counts.y;
    if id.x >= width || id.y >= height {
        return;
    }
    let origin = params.camera_pos_exposure.xyz;
    let dir = camera_ray_sized(id.x, id.y, width, height);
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
