// Ground-Truth Ambient Occlusion (GTAO) at half resolution + bilateral full-res upsample.
// Runs in Phase::DepthHelpers after the opaque depth prepass and publishes full-res indirect
// visibility (R8Unorm, 1 = unoccluded) for opaque passes to attenuate indirect light only.
import render_core::view::views;

@group(2) @binding(0) var depth_tex: texture_depth_2d;
@if(upsample) @group(2) @binding(1) var ao_tex: texture_2d<f32>;

struct Draw {
    view: u32,
    strength: f32,
}
var<immediate> draw: Draw;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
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
    let dx = select(dxr, dxl, abs(dxl.z) < abs(dxr.z));

    let dyu = center_pos - pu;
    let dyd = pd - center_pos;
    let dy = select(dyd, dyu, abs(dyu.z) < abs(dyd.z));

    // Screen y increases downwards. A front-facing plane has +Z in view space.
    let n = cross(dy, dx);
    let len2 = dot(n, n);
    return select(vec3f(0.0, 0.0, 1.0), n * inverseSqrt(len2), len2 > 1e-12);
}

fn ign(pixel: vec2f, frame: u32) -> f32 {
    let p = pixel + 5.588238 * f32(frame & 63u);
    return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715))));
}

@if(trace) @fragment fn fs_trace(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let v = views[draw.view];
    let full_size = v.render_size.xy;
    let inv_full = v.render_size.zw;
    let max_coord = vec2i(full_size) - vec2i(1);
    // The bilateral reconstruction must use the same full-resolution sample.
    let full_texel = vec2i(frag.xy) * 2;

    let depth = textureLoad(depth_tex, full_texel, 0);
    if depth <= 0.0 {
        return vec4f(1.0, 0.0, 0.0, 1.0);
    }

    let proj = v.clip_from_view;
    let uv = (vec2f(full_texel) + 0.5) * inv_full;
    let pos = view_pos_from_depth(uv, depth, proj);
    let dist = -pos.z;
    // Fade AO out cleanly past 25 km where macro sky visibility dominates.
    let dist_fade = 1.0 - smoothstep(15000.0, 28000.0, dist);
    if dist_fade <= 0.0 {
        return vec4f(1.0, 0.0, 0.0, 1.0);
    }

    let normal = reconstruct_normal(full_texel, max_coord, inv_full, proj, pos);
    let view_dir = normalize(-pos);

    // Adaptive world-space radius so both near snow lips and mid-distance gullies occlude cleanly.
    let world_radius = clamp(dist * 0.032, 1.5, 45.0);
    let px_radius = clamp(world_radius * proj[1][1] * 0.5 * full_size.y / max(dist, 1e-3), 4.0, 44.0);
    let inv_radius = 1.0 / world_radius;

    let noise = ign(frag.xy, v.ids.x);
    let jitter = fract(noise * 7.319);

    const SLICES: u32 = 3u;
    const STEPS: u32 = 3u;
    const PI: f32 = 3.14159265;
    var occlusion = 0.0;

    for (var s = 0u; s < SLICES; s++) {
        let phi = (f32(s) + noise) * (PI / f32(SLICES));
        let dir2 = vec2f(cos(phi), sin(phi));
        let slice_dir = vec3f(dir2.x, -dir2.y, 0.0);
        let ortho_dir = slice_dir - dot(slice_dir, view_dir) * view_dir;
        let axis = normalize(cross(slice_dir, view_dir));
        let proj_n = normal - axis * dot(normal, axis);
        let proj_n_len = length(proj_n);
        if proj_n_len < 1e-4 {
            continue;
        }
        let cos_n = clamp(dot(proj_n, view_dir) / proj_n_len, 0.0, 1.0);
        let sin_n = dot(normalize(ortho_dir), proj_n) / proj_n_len;
        let n_angle = atan2(sin_n, cos_n);

        var max_cos = vec2f(-1.0, -1.0);
        for (var side = 0u; side < 2u; side++) {
            let sgn = select(-1.0, 1.0, side == 1u);
            var best = -1.0;
            for (var step = 1u; step <= STEPS; step++) {
                let frac = (f32(step) - 0.5 + jitter * 0.5) / f32(STEPS);
                let offset_px = dir2 * (sgn * frac * px_radius);
                let sample_texel = full_texel + vec2i(round(offset_px));
                if sample_texel.x < 0 || sample_texel.y < 0 || sample_texel.x > max_coord.x || sample_texel.y > max_coord.y {
                    continue;
                }
                let sd = textureLoad(depth_tex, sample_texel, 0);
                if sd <= 0.0 {
                    continue;
                }
                let suv = (vec2f(sample_texel) + 0.5) * inv_full;
                let spos = view_pos_from_depth(suv, sd, proj);
                let delta = spos - pos;
                let dlen = length(delta);
                // A snapped sample can lie to either side of the nominal slice.
                // Reject the actual tangent plane before projecting the horizon.
                if dlen < 1e-3 || dot(normal, delta) <= 0.0 {
                    continue;
                }
                let horizon_cos = dot(delta, view_dir) / dlen;
                let falloff = saturate(1.0 - (dlen * inv_radius) * (dlen * inv_radius));
                best = max(best, mix(-1.0, horizon_cos, falloff));
            }
            if side == 0u {
                max_cos.x = best;
            } else {
                max_cos.y = best;
            }
        }

        // Integrate only the missing arcs relative to this slice's own
        // unoccluded hemisphere. Its projected cosine integral is generally
        // not one. Clamping visibility per slice imprinted the sampling
        // rotation on even a perfectly exposed, tilted snowfield.
        let limits = n_angle + vec2f(-0.5 * PI, 0.5 * PI);
        let horizon = vec2f(-1.0, 1.0) * acos(clamp(max_cos, vec2f(-1.0), vec2f(1.0)));
        let h = vec2f(max(horizon.x, limits.x), min(horizon.y, limits.y));
        let missing = cos(2.0 * h - n_angle) + cos_n + 2.0 * (limits - h) * sin_n;
        occlusion += 0.25 * proj_n_len * (missing.x + missing.y);
    }

    let ao = 1.0 - saturate(occlusion / f32(SLICES)) * dist_fade;
    return vec4f(ao, 0.0, 0.0, 1.0);
}

@if(upsample) @fragment fn fs_upsample(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let v = views[draw.view];
    let full_size = v.render_size.xy;
    let max_full = vec2i(full_size) - vec2i(1);
    let texel = clamp(vec2i(frag.xy), vec2i(0), max_full);
    let center_d = textureLoad(depth_tex, texel, 0);
    if center_d <= 0.0 {
        return vec4f(1.0, 0.0, 0.0, 1.0);
    }

    let half_size = vec2i(textureDimensions(ao_tex));
    let max_half = half_size - vec2i(1);
    let center_half = clamp(texel / 2, vec2i(0), max_half);
    let log_center = log2(max(center_d, 1e-7));

    var sum_ao = 0.0;
    var sum_w = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let hp = clamp(center_half + vec2i(dx, dy), vec2i(0), max_half);
            let fp = clamp(hp * 2, vec2i(0), max_full);
            let sd = textureLoad(depth_tex, fp, 0);
            if sd <= 0.0 {
                continue;
            }
            let diff = abs(log2(max(sd, 1e-7)) - log_center);
            let w_depth = exp(-diff * diff * 18.0);
            let delta = abs(vec2f(fp - texel));
            let kernel = max(vec2f(3.0) - delta, vec2f(0.0));
            let w_spatial = kernel.x * kernel.y;
            let w = w_depth * w_spatial;
            sum_ao += textureLoad(ao_tex, hp, 0).r * w;
            sum_w += w;
        }
    }
    let ao = select(1.0, sum_ao / max(sum_w, 1e-5), sum_w > 1e-5);
    let darken = saturate((1.0 - ao) * draw.strength);
    let vis = 1.0 - darken;
    return vec4f(vis, 0.0, 0.0, 1.0);
}
