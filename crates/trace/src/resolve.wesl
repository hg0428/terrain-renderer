// Writes the path tracer's running mean into the view's HDR colour (radiance × pre-exposure),
// where the raster drew geometry. Sky pixels are left to the sky-and-air pass, which also adds
// aerial perspective to the camera segment of every traced pixel, as it does for raster shading.
//
// It also counts, per frame, raster geometry pixels, traced centre-ray hits and pixels where the
// two disagree (`counters`), so a capture can reject a structure that silently misses (foundations
// §5) and confirm that rays see the triangles the raster drew.
import render_core::view::views;

struct ResolveParams {
    view: u32,
    samples: u32,
}
var<immediate> params: ResolveParams;

@group(2) @binding(0) var<storage, read> accum: array<vec4f>;
@group(2) @binding(1) var depth: texture_depth_2d;
@group(2) @binding(2) var<storage, read_write> counters: array<atomic<u32>, 4>;

@vertex fn resolve_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0);
    return vec4f(p, 0.0, 1.0);
}

@fragment fn resolve_fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let texel = vec2i(floor(frag.xy));
    let width = u32(views[params.view].render_size.x);
    let index = u32(texel.y) * width + u32(texel.x);
    let raster = textureLoad(depth, texel, 0) > 0.0;
    let traced = accum[2u * index + 1u].x > 0.5;
    atomicAdd(&counters[0], select(0u, 1u, raster));
    atomicAdd(&counters[1], select(0u, 1u, traced));
    atomicAdd(&counters[2], select(0u, 1u, raster != traced));
    if !raster { discard; }
    let sum = accum[2u * index];
    let mean = sum.rgb / f32(max(params.samples, 1u));
    return vec4f(mean * views[params.view].exposure.x, 1.0);
}
