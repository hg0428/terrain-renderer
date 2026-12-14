// Full-resolution epipolar horizon-angle screen-space sun shadows against the depth prepass.
// Computes the exact signed elevation slope of every on-screen occluder rising above the
// local tangent plane along the sun ray and integrates against the sun's physical angular
// radius for pixel-exact, zero-shrink, spike-free shadows from 5 cm snow lips to 14 km ridges.
// Outputs RG8Unorm: R = visibility [0..1], G = log2(1 + clear_ray_distance_m) / 14.0.
import render_core::view::views;
import lighting::lights::{light_range, light_records};

@group(3) @binding(0) var depth_tex: texture_depth_2d;

struct ScreenShadowDraw {
    view: u32,
    // Camera distances where the terrain's sun horizon map alone shades the sun; empty when off.
    skip_from_m: f32,
    skip_to_m: f32,
    _pad: u32,
}
var<immediate> draw: ScreenShadowDraw;

@vertex fn screen_shadow_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0);
    return vec4f(p, 0.0, 1.0);
}

fn view_pos_from_depth(uv: vec2f, depth: f32, p: mat4x4f) -> vec3f {
    let z = -p[3][2] / max(depth, 1e-7);
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let x = (ndc.x + p[2][0]) * (-z) / p[0][0];
    let y = (ndc.y + p[2][1]) * (-z) / p[1][1];
    return vec3f(x, y, z);
}

fn load_depth_clamped(texel: vec2i, max_coord: vec2i) -> f32 {
    return textureLoad(depth_tex, clamp(texel, vec2i(0), max_coord), 0);
}

fn reconstruct_normal(texel: vec2i, max_coord: vec2i, inv_size: vec2f, p: mat4x4f, center_pos: vec3f) -> vec3f {
    let dl = load_depth_clamped(texel + vec2i(-1, 0), max_coord);
    let dr = load_depth_clamped(texel + vec2i(1, 0), max_coord);
    let du = load_depth_clamped(texel + vec2i(0, -1), max_coord);
    let dd = load_depth_clamped(texel + vec2i(0, 1), max_coord);

    let pl = view_pos_from_depth((vec2f(texel + vec2i(-1, 0)) + 0.5) * inv_size, dl, p);
    let pr = view_pos_from_depth((vec2f(texel + vec2i(1, 0)) + 0.5) * inv_size, dr, p);
    let pu = view_pos_from_depth((vec2f(texel + vec2i(0, -1)) + 0.5) * inv_size, du, p);
    let pd = view_pos_from_depth((vec2f(texel + vec2i(0, 1)) + 0.5) * inv_size, dd, p);

    let dxl = center_pos - pl;
    let dxr = pr - center_pos;
    let dx_disc = abs(dxl.z - dxr.z) > max(0.08, -center_pos.z * 0.012);
    let dx = select((dxl + dxr) * 0.5, select(dxr, dxl, abs(dxl.z) < abs(dxr.z)), dx_disc);

    let dyu = center_pos - pu;
    let dyd = pd - center_pos;
    let dy_disc = abs(dyu.z - dyd.z) > max(0.08, -center_pos.z * 0.012);
    let dy = select((dyu + dyd) * 0.5, select(dyd, dyu, abs(dyu.z) < abs(dyd.z)), dy_disc);

    let n = cross(dy, dx);
    let len2 = dot(n, n);
    return select(vec3f(0.0, 0.0, 1.0), n * inverseSqrt(len2), len2 > 1e-12);
}

struct ProbeResult {
    // 0 = out of bounds / behind near plane, 1 = clear/occluder valid, 2 = foreground wall jump,
    // 3 = inconclusive (inside the terrain, below the tangent-plane guard)
    status: u32,
    slope: f32,
    weight: f32,
}

fn probe_sun_ray(
    pos_v: vec3f,
    dist: f32,
    n_view: vec3f,
    l_view: vec3f,
    u_epipolar: vec3f,
    t: f32,
    t_start: f32,
    texel: vec2i,
    size: vec2f,
    inv_size: vec2f,
    max_coord: vec2i,
    proj: mat4x4f,
) -> ProbeResult {
    let p_v = pos_v + l_view * t;
    if p_v.z >= -0.05 {
        return ProbeResult(0u, -1.0, 0.0);
    }
    let clip = proj * vec4f(p_v, 1.0);
    let ndc = clip.xy / clip.w;
    let suv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if any(suv <= vec2f(0.0)) || any(suv >= vec2f(1.0)) {
        return ProbeResult(0u, -1.0, 0.0);
    }
    let edge = min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y));
    let edge_fade = smoothstep(0.0, 0.035, edge);

    let stex = clamp(vec2i(floor(suv * size)), vec2i(0), max_coord);
    let px_delta = vec2f(stex - texel);
    if dot(px_delta, px_delta) < 1.5 {
        return ProbeResult(1u, -1.0, edge_fade);
    }
    let sdepth = textureLoad(depth_tex, stex, 0);
    if sdepth <= 0.0 {
        return ProbeResult(1u, -1.0, edge_fade);
    }

    let s_uv_center = (vec2f(stex) + 0.5) * inv_size;
    let s_v = view_pos_from_depth(s_uv_center, sdepth, proj);
    let ray_dist = -p_v.z;
    let scene_dist = -s_v.z;
    let delta = ray_dist - scene_dist;

    // A separate foreground ridge much closer to the camera than the ray hides what lies
    // behind it; mark a foreground wall so CSM handles any occluded casters beyond this t.
    let thickness = max(1.2, t * 0.45 + dist * 0.04);
    if delta > thickness {
        return ProbeResult(2u, -1.0, edge_fade);
    }

    let d_v = s_v - pos_v;
    let t_along = dot(d_v, l_view);
    if t_along <= max(0.04, t_start * 0.5) {
        return ProbeResult(1u, -1.0, edge_fade);
    }

    // Require the occluder to rise above the local tangent plane. Samples on the same flat
    // triangle or a convex slope curving away from the sun have plane_h <= 0. Taper the guard
    // from ~4 deg on adjacent mesh facets down to 0.7 deg for distant ridges so flat mesh
    // dihedral bends never notch cast shadows while real casters stay zero-shrink crisp.
    let plane_h = dot(d_v, n_view);
    let near_facet = 1.0 - smoothstep(1.5, 9.0, t_along);
    let plane_slope = mix(0.012, 0.068, near_facet);
    let plane_guard = max(0.03, dist * 0.0006 + t_along * plane_slope);
    if plane_h <= plane_guard * 0.25 {
        // Below the guard the sample is no occluder, but a ray point behind the visible surface
        // is inside the terrain, so neither is it evidence of a clear ray. Counting it as clear
        // stretched the clear distance past a real cascade blocker and discarded that shadow
        // (the Säntis closeup mound notch).
        return ProbeResult(select(1u, 3u, delta > 0.0), -1.0, edge_fade);
    }
    let above_plane = smoothstep(plane_guard * 0.25, plane_guard * 1.4, plane_h);

    let h_perp = dot(d_v, u_epipolar);
    let slope = h_perp / t_along;
    return ProbeResult(1u, slope, edge_fade * above_plane);
}

@fragment fn screen_shadow_fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let v = views[draw.view];
    let range = light_range(draw.view);
    if range.y == 0u {
        return vec4f(1.0, 0.0, 0.0, 1.0);
    }
    let rec = light_records[range.x];
    // Respect shadowless lights (--no-shadows / fixtures without cascades).
    if rec.cascade_count == 0u {
        return vec4f(1.0, 0.0, 0.0, 1.0);
    }

    let size = v.render_size.xy;
    let inv_size = v.render_size.zw;
    let max_coord = vec2i(size) - vec2i(1);
    let texel = clamp(vec2i(frag.xy), vec2i(0), max_coord);
    let depth = textureLoad(depth_tex, texel, 0);
    if depth <= 0.0 {
        return vec4f(1.0, 0.0, 0.0, 1.0);
    }

    let proj = v.clip_from_view;
    let uv = (vec2f(texel) + 0.5) * inv_size;
    let pos_v = view_pos_from_depth(uv, depth, proj);
    let dist = -pos_v.z;
    let range_m = length(pos_v);
    if range_m > draw.skip_from_m && range_m < draw.skip_to_m {
        return vec4f(1.0, 1.0, 0.0, 1.0);
    }

    let l_view = normalize((v.view_from_render * vec4f(rec.toward, 0.0)).xyz);
    let n_view = reconstruct_normal(texel, max_coord, inv_size, proj, pos_v);
    let ndl_flat = dot(n_view, l_view);
    // Deeply back-facing slopes (> 26 deg past the terminator) receive no direct sunlight
    // even under smooth vertex normals.
    if ndl_flat < -0.45 {
        return vec4f(1.0, 0.0, 0.0, 1.0);
    }

    let view_dir = normalize(-pos_v);
    let u_raw = view_dir - l_view * dot(view_dir, l_view);
    let u_len2 = dot(u_raw, u_raw);
    if u_len2 < 1e-5 {
        return vec4f(1.0, 0.0, 0.0, 1.0);
    }
    let u_epipolar = u_raw * inverseSqrt(u_len2);

    // Subtle sub-step IGN offset when TAA is active; deterministic midpoint otherwise.
    var jitter = 0.5;
    if (v.ids.y & 1u) != 0u && dot(v.jitter, v.jitter) > 0.0 {
        let p_ign = frag.xy + 5.588238 * f32(v.ids.x & 63u);
        jitter = 0.25 + 0.5 * fract(52.9829189 * fract(dot(p_ign, vec2f(0.06711056, 0.00583715))));
    }

    // Exponentially spaced steps cover 6 cm snow lips up to 14 km alpine ridges using
    // multiplicative stepping (1 pow total instead of 24 per pixel).
    let max_march = clamp(dist * 1.35, 25.0, 14000.0);
    let t_start = max(0.06, dist * 0.0018);
    let ratio = max_march / t_start;
    let tan_alpha = max(tan(rec.angular_radius), 0.00465);
    let eps_slope = 0.0014;

    const STEPS: u32 = 24u;
    let inv_steps = 1.0 / f32(STEPS);
    let step_mul = pow(ratio, inv_steps);
    var t = t_start * pow(ratio, jitter * inv_steps);

    var best_occ = 0.0;
    var best_slope = -1.0;
    var best_t = t_start;
    var clear_dist = 0.0;
    var blocked_by_fg = false;

    for (var s = 0u; s < STEPS; s++) {
        let frac = (f32(s) + jitter) * inv_steps;
        let res = probe_sun_ray(
            pos_v, dist, n_view, l_view, u_epipolar, t, t_start,
            texel, size, inv_size, max_coord, proj,
        );
        if res.status == 0u {
            break;
        }
        // A foreground wall or a step inside the terrain ends the confirmed clear distance:
        // the cascades must decide anything beyond it.
        if res.status == 2u || res.status == 3u {
            blocked_by_fg = true;
            t *= step_mul;
            continue;
        }
        let dist_fade = 1.0 - smoothstep(0.82, 1.0, frac);
        if !blocked_by_fg {
            clear_dist = max(clear_dist, t * dist_fade);
        }
        if res.slope > best_slope {
            best_slope = res.slope;
            best_t = t;
        }
        let occ = smoothstep(-tan_alpha, tan_alpha, res.slope - eps_slope) * res.weight * dist_fade;
        if occ > best_occ {
            best_occ = occ;
            if best_occ >= 0.995 {
                break;
            }
        }
        t *= step_mul;
    }

    // 4-step crest refinement only along silhouette penumbras (~5% of pixels).
    if best_slope > -tan_alpha * 6.0 && best_occ < 0.995 {
        let lo_t = max(t_start, best_t / step_mul);
        let hi_t = min(max_march, best_t * step_mul);
        for (var r = 1u; r <= 4u; r++) {
            let rt = mix(lo_t, hi_t, f32(r) / 5.0);
            let res = probe_sun_ray(
                pos_v, dist, n_view, l_view, u_epipolar, rt, t_start,
                texel, size, inv_size, max_coord, proj,
            );
            if res.status == 1u {
                let occ = smoothstep(-tan_alpha, tan_alpha, res.slope - eps_slope) * res.weight;
                best_occ = max(best_occ, occ);
            }
        }
    }

    let vis = 1.0 - saturate(best_occ);
    let clear_enc = saturate(log2(1.0 + clear_dist) / 14.0);
    return vec4f(vis, clear_enc, 0.0, 1.0);
}
