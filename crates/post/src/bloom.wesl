// Physically motivated dual-filter bloom (Jimenez 2014):
// - Prefilter/Downsample: 13-tap filter with Karis firefly suppression and soft-knee threshold on mip 0.
// - Upsample: 9-tap tent filter blended additively up the pyramid and into ViewTargets::color.

@group(2) @binding(0) var src_tex: texture_2d<f32>;
@group(3) @binding(0) var linear_sampler: sampler;

struct Params {
    texel_x: f32,
    texel_y: f32,
    param0: f32, // prefilter: threshold; upsample: filter_radius; composite: intensity
    param1: f32, // prefilter: knee
}
var<immediate> params: Params;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0);
    return vec4f(p, 0.0, 1.0);
}

fn luma(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn soft_threshold(c: vec3f, threshold: f32, knee: f32) -> vec3f {
    let br = max(c.r, max(c.g, c.b));
    let k = max(knee, 1e-4);
    let rq = clamp(br - threshold + k, 0.0, 2.0 * k);
    let soft = (rq * rq) / (4.0 * k);
    let contrib = max(soft, br - threshold) / max(br, 1e-5);
    return c * max(contrib, 0.0);
}

fn sample_src(uv: vec2f) -> vec3f {
    return max(textureSampleLevel(src_tex, linear_sampler, uv, 0.0).rgb, vec3f(0.0));
}

fn karis_weight(c: vec3f) -> f32 {
    return 1.0 / (1.0 + luma(c));
}

@if(prefilter) @fragment fn fs_prefilter(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let texel = vec2f(params.texel_x, params.texel_y);
    let uv = frag.xy * texel * 2.0;
    let dx = texel.x;
    let dy = texel.y;

    let a = sample_src(uv + vec2f(-2.0 * dx, -2.0 * dy));
    let b = sample_src(uv + vec2f(0.0, -2.0 * dy));
    let c = sample_src(uv + vec2f(2.0 * dx, -2.0 * dy));
    let d = sample_src(uv + vec2f(-2.0 * dx, 0.0));
    let e = sample_src(uv);
    let f = sample_src(uv + vec2f(2.0 * dx, 0.0));
    let g = sample_src(uv + vec2f(-2.0 * dx, 2.0 * dy));
    let h = sample_src(uv + vec2f(0.0, 2.0 * dy));
    let i = sample_src(uv + vec2f(2.0 * dx, 2.0 * dy));

    let j = sample_src(uv + vec2f(-dx, -dy));
    let k = sample_src(uv + vec2f(dx, -dy));
    let l = sample_src(uv + vec2f(-dx, dy));
    let m = sample_src(uv + vec2f(dx, dy));

    // Karis average over 5 overlapping 4-tap groups suppresses sub-pixel snow glints.
    let g0 = (a + b + d + e) * 0.25;
    let g1 = (b + c + e + f) * 0.25;
    let g2 = (d + e + g + h) * 0.25;
    let g3 = (e + f + h + i) * 0.25;
    let g4 = (j + k + l + m) * 0.25;

    let w0 = karis_weight(g0) * 0.125;
    let w1 = karis_weight(g1) * 0.125;
    let w2 = karis_weight(g2) * 0.125;
    let w3 = karis_weight(g3) * 0.125;
    let w4 = karis_weight(g4) * 0.5;
    let avg = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-5);
    return vec4f(soft_threshold(avg, params.param0, params.param1), 1.0);
}

@if(downsample) @fragment fn fs_downsample(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let texel = vec2f(params.texel_x, params.texel_y);
    let uv = frag.xy * texel * 2.0;
    let dx = texel.x;
    let dy = texel.y;

    let a = sample_src(uv + vec2f(-2.0 * dx, -2.0 * dy));
    let b = sample_src(uv + vec2f(0.0, -2.0 * dy));
    let c = sample_src(uv + vec2f(2.0 * dx, -2.0 * dy));
    let d = sample_src(uv + vec2f(-2.0 * dx, 0.0));
    let e = sample_src(uv);
    let f = sample_src(uv + vec2f(2.0 * dx, 0.0));
    let g = sample_src(uv + vec2f(-2.0 * dx, 2.0 * dy));
    let h = sample_src(uv + vec2f(0.0, 2.0 * dy));
    let i = sample_src(uv + vec2f(2.0 * dx, 2.0 * dy));

    let j = sample_src(uv + vec2f(-dx, -dy));
    let k = sample_src(uv + vec2f(dx, -dy));
    let l = sample_src(uv + vec2f(-dx, dy));
    let m = sample_src(uv + vec2f(dx, dy));

    var out = e * 0.125;
    out += (a + c + g + i) * 0.03125;
    out += (b + d + f + h) * 0.0625;
    out += (j + k + l + m) * 0.125;
    return vec4f(out, 1.0);
}

@if(upsample) @fragment fn fs_upsample(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let texel = vec2f(params.texel_x, params.texel_y);
    let uv = frag.xy * texel * 0.5;
    let r = params.param0;
    let dx = texel.x * r;
    let dy = texel.y * r;

    let a = sample_src(uv + vec2f(-dx, -dy));
    let b = sample_src(uv + vec2f(0.0, -dy));
    let c = sample_src(uv + vec2f(dx, -dy));
    let d = sample_src(uv + vec2f(-dx, 0.0));
    let e = sample_src(uv);
    let f = sample_src(uv + vec2f(dx, 0.0));
    let g = sample_src(uv + vec2f(-dx, dy));
    let h = sample_src(uv + vec2f(0.0, dy));
    let i = sample_src(uv + vec2f(dx, dy));

    var out = e * 4.0;
    out += (b + d + f + h) * 2.0;
    out += (a + c + g + i);
    out *= (1.0 / 16.0) * params.param1;
    return vec4f(out, 1.0);
}
