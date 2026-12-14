// Output stage: a view's pre-exposed HDR colour → display-referred values in its target.
// Selected at link time: one operator flag (or none: linear), and `encode` for targets that
// store sRGB-encoded values in a non-sRGB format.
import render_core::view::views;
@if(reinhard) import shaders::color::tonemap::tonemap_reinhard_luminance;
@if(aces) import shaders::color::tonemap::tonemap_aces_fitted;
@if(neutral) import shaders::color::tonemap::tonemap_khronos_pbr_neutral;
@if(boring) import shaders::color::tonemap::tonemap_somewhat_boring_display_transform;
@if(agx) import shaders::color::tonemap::tonemap_agx;
@if(exponential) import shaders::color::tonemap::tonemap_exponential;
@if(encode) import shaders::color::tonemap::srgb_encode;

@group(2) @binding(0) var color: texture_2d<f32>;

struct Draw {
    view: u32,
    sharpen: f32,
    contrast: f32,
    saturation: f32,
}
var<immediate> draw: Draw;

// One triangle covering the viewport.
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0);
    return vec4f(p, 0.0, 1.0);
}

fn apply_tonemap(raw: vec3f) -> vec3f {
    var c = max(raw, vec3f(0.0));
    @if(reinhard) { c = tonemap_reinhard_luminance(c); }
    @if(aces) { c = tonemap_aces_fitted(c); }
    @if(neutral) { c = tonemap_khronos_pbr_neutral(c); }
    @if(boring) { c = tonemap_somewhat_boring_display_transform(c); }
    @if(agx) { c = tonemap_agx(c); }
    @if(exponential) { c = tonemap_exponential(c); }
    return c;
}

@fragment fn fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let v = views[draw.view];
    // Target pixel → the texel of the render-size colour under it (nearest; upscaling is a
    // separate output feature).
    let uv = (frag.xy - v.viewport.xy) / v.viewport.zw;
    let max_coord = vec2i(v.render_size.xy) - vec2i(1);
    let texel = clamp(vec2i(floor(uv * v.render_size.xy)), vec2i(0), max_coord);
    var c = apply_tonemap(textureLoad(color, texel, 0).rgb);

    // Optional Contrast Adaptive Sharpening (CAS) in display-linear space.
    if draw.sharpen > 0.0 {
        let n = apply_tonemap(textureLoad(color, clamp(texel + vec2i(0, -1), vec2i(0), max_coord), 0).rgb);
        let s = apply_tonemap(textureLoad(color, clamp(texel + vec2i(0, 1), vec2i(0), max_coord), 0).rgb);
        let w = apply_tonemap(textureLoad(color, clamp(texel + vec2i(-1, 0), vec2i(0), max_coord), 0).rgb);
        let e = apply_tonemap(textureLoad(color, clamp(texel + vec2i(1, 0), vec2i(0), max_coord), 0).rgb);

        let mn = min(c, min(min(n, s), min(w, e)));
        let mx = max(c, max(max(n, s), max(w, e)));
        let amp = clamp(min(mn, 1.0 - mx) / max(mx, vec3f(1e-4)), vec3f(0.0), vec3f(1.0));
        let weight = -sqrt(amp) * (0.125 * draw.sharpen);
        let num = c + (n + s + w + e) * weight;
        let den = 1.0 + 4.0 * weight;
        c = clamp(num / max(den, vec3f(1e-4)), vec3f(0.0), vec3f(1.0));
    }

    // Optional filmic contrast and saturation grading.
    if draw.contrast != 1.0 {
        c = clamp(pow(max(c, vec3f(0.0)), vec3f(draw.contrast)), vec3f(0.0), vec3f(1.0));
    }
    if draw.saturation != 1.0 {
        let l = dot(c, vec3f(0.2126, 0.7152, 0.0722));
        c = clamp(mix(vec3f(l), c, draw.saturation), vec3f(0.0), vec3f(1.0));
    }

    @if(encode) { c = srgb_encode(clamp(c, vec3f(0.0), vec3f(1.0))); }
    return vec4f(c, 1.0);
}
