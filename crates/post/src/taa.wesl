// Temporal anti-aliasing resolve: reprojects history via closest-depth dilated motion,
// rescales for exposure changes, clips in tone-weighted YCoCg variance bounds, and blends.
import render_core::view::{views, VIEW_HISTORY_VALID};

@group(2) @binding(0) var cur_color: texture_2d<f32>;
@group(2) @binding(1) var cur_depth: texture_depth_2d;
@group(2) @binding(2) var cur_motion: texture_2d<f32>;
@group(2) @binding(3) var hist_color: texture_2d<f32>;
@group(3) @binding(0) var linear_sampler: sampler;

struct Draw {
    view: u32,
    hist_valid: u32,
}
var<immediate> draw: Draw;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0);
    return vec4f(p, 0.0, 1.0);
}

fn luma(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn tonemap_weight(c: vec3f) -> vec3f {
    return c / (1.0 + max(luma(c), 0.0));
}

fn untonemap_weight(c: vec3f) -> vec3f {
    return c / max(1.0 - max(luma(c), 0.0), 1e-4);
}

fn rgb_to_ycocg(c: vec3f) -> vec3f {
    let co = c.r - c.b;
    let t = c.b + 0.5 * co;
    let cg = c.g - t;
    let y = t + 0.5 * cg;
    return vec3f(y, co, cg);
}

fn ycocg_to_rgb(c: vec3f) -> vec3f {
    let t = c.x - 0.5 * c.z;
    let g = c.z + t;
    let b = t - 0.5 * c.y;
    let r = b + c.y;
    return vec3f(r, g, b);
}

// 5-tap Catmull-Rom filter (Jimenez / Karis) to preserve sharpness on reprojected snow & ridges.
fn sample_history_catmull_rom(uv: vec2f, size: vec2f, inv_size: vec2f) -> vec3f {
    let pos = uv * size;
    let center = floor(pos - 0.5) + 0.5;
    let f = pos - center;
    let f2 = f * f;
    let f3 = f2 * f;

    let w0 = f2 - 0.5 * (f3 + f);
    let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    let w3 = 0.5 * (f3 - f2);
    let w2 = 1.0 - w0 - w1 - w3;

    let w12 = w1 + w2;
    let tc0 = (center - 1.0) * inv_size;
    let tc12 = (center + w2 / max(w12, vec2f(1e-5))) * inv_size;
    let tc3 = (center + 2.0) * inv_size;

    let s0 = max(textureSampleLevel(hist_color, linear_sampler, vec2f(tc12.x, tc0.y), 0.0).rgb, vec3f(0.0));
    let s1 = max(textureSampleLevel(hist_color, linear_sampler, vec2f(tc0.x, tc12.y), 0.0).rgb, vec3f(0.0));
    let s2 = max(textureSampleLevel(hist_color, linear_sampler, vec2f(tc12.x, tc12.y), 0.0).rgb, vec3f(0.0));
    let s3 = max(textureSampleLevel(hist_color, linear_sampler, vec2f(tc3.x, tc12.y), 0.0).rgb, vec3f(0.0));
    let s4 = max(textureSampleLevel(hist_color, linear_sampler, vec2f(tc12.x, tc3.y), 0.0).rgb, vec3f(0.0));

    let cw0 = w12.x * w0.y;
    let cw1 = w0.x * w12.y;
    let cw2 = w12.x * w12.y;
    let cw3 = w3.x * w12.y;
    let cw4 = w12.x * w3.y;
    let sum = max(cw0 + cw1 + cw2 + cw3 + cw4, 1e-5);
    return max((s0 * cw0 + s1 * cw1 + s2 * cw2 + s3 * cw3 + s4 * cw4) / sum, vec3f(0.0));
}

@fragment fn fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let v = views[draw.view];
    let size = v.render_size.xy;
    let inv_size = v.render_size.zw;
    let max_coord = vec2i(size) - vec2i(1);
    let texel = clamp(vec2i(frag.xy), vec2i(0), max_coord);
    let current = max(textureLoad(cur_color, texel, 0).rgb, vec3f(0.0));

    if draw.hist_valid == 0u || (v.ids.y & VIEW_HISTORY_VALID) == 0u {
        return vec4f(current, 1.0);
    }

    // Closest-depth 3x3 dilation (reversed-Z: larger depth is closer) + YCoCg moments.
    var best_depth = -1.0;
    var best_texel = texel;
    var m1 = vec3f(0.0);
    var m2 = vec3f(0.0);

    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let p = clamp(texel + vec2i(dx, dy), vec2i(0), max_coord);
            let d = textureLoad(cur_depth, p, 0);
            if d > best_depth {
                best_depth = d;
                best_texel = p;
            }
            let c = rgb_to_ycocg(tonemap_weight(max(textureLoad(cur_color, p, 0).rgb, vec3f(0.0))));
            m1 += c;
            m2 += c * c;
        }
    }
    m1 /= 9.0;
    m2 /= 9.0;
    let sigma = sqrt(max(m2 - m1 * m1, vec3f(0.0)));

    var motion_px = vec2f(0.0);
    if best_depth > 0.0 {
        let raw_motion = textureLoad(cur_motion, best_texel, 0).xy;
        motion_px = raw_motion - (v.jitter.zw - v.jitter.xy);
    } else {
        // Sky pixel at infinity: reproject direction through last frame's view.
        let uv = frag.xy * inv_size;
        let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        let world_p = v.render_from_clip * vec4f(ndc, 0.5, 1.0);
        let dir = world_p.xyz / max(abs(world_p.w), 1e-6);
        let prev_clip = v.reproject_clip_from_render * vec4f(dir, 0.0);
        if prev_clip.w > 1e-6 {
            let prev_ndc = prev_clip.xy / prev_clip.w;
            let prev_px = vec2f(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5) * size;
            motion_px = (prev_px - frag.xy) - (v.jitter.zw - v.jitter.xy);
        }
    }

    let prev_uv = (frag.xy + motion_px) * inv_size;
    if prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0 {
        return vec4f(current, 1.0);
    }

    var history = sample_history_catmull_rom(prev_uv, size, inv_size);
    let exp_ratio = v.exposure.x / max(v.exposure.y, 1e-12);
    history *= exp_ratio;

    let hist_ycocg = rgb_to_ycocg(tonemap_weight(history));
    let gamma = 1.15;
    let box_min = m1 - gamma * sigma;
    let box_max = m1 + gamma * sigma;
    let clipped_ycocg = clamp(hist_ycocg, box_min, box_max);
    let cur_ycocg = rgb_to_ycocg(tonemap_weight(current));

    let speed = length(motion_px);
    let alpha = clamp(mix(0.08, 0.18, saturate(speed / 12.0)), 0.08, 0.25);
    let resolved = untonemap_weight(ycocg_to_rgb(mix(clipped_ycocg, cur_ycocg, alpha)));
    return vec4f(max(resolved, vec3f(0.0)), 1.0);
}
