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

struct Draw { view: u32 }
var<immediate> draw: Draw;

// One triangle covering the viewport.
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0);
    return vec4f(p, 0.0, 1.0);
}

@fragment fn fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let v = views[draw.view];
    // Target pixel → the texel of the render-size colour under it (nearest; upscaling is a
    // separate output feature).
    let uv = (frag.xy - v.viewport.xy) / v.viewport.zw;
    let texel = vec2i(clamp(floor(uv * v.render_size.xy), vec2f(0.0), v.render_size.xy - 1.0));
    var c = max(textureLoad(color, texel, 0).rgb, vec3f(0.0));
    @if(reinhard) { c = tonemap_reinhard_luminance(c); }
    @if(aces) { c = tonemap_aces_fitted(c); }
    @if(neutral) { c = tonemap_khronos_pbr_neutral(c); }
    @if(boring) { c = tonemap_somewhat_boring_display_transform(c); }
    @if(agx) { c = tonemap_agx(c); }
    @if(exponential) { c = tonemap_exponential(c); }
    @if(encode) { c = srgb_encode(clamp(c, vec3f(0.0), vec3f(1.0))); }
    return vec4f(c, 1.0);
}
