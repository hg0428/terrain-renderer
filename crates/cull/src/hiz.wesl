// The Hi-Z depth pyramid builder (decision 0012 §5). Depth is reversed-Z: 1 is near, 0 is
// far. Every mip texel is the MIN of the finer texels it covers, so it holds the farthest
// occluder depth of its footprint. An item may be culled only when even its nearest possible
// depth is farther (smaller) than that minimum; a missing input texel would leave a mip too
// near and could cull visible geometry, so odd input dimensions extend the edge footprint to
// cover the final input row or column. Overcovering is only less efficient; undercovering is
// incorrect.

// ---- mip 0: copy the view's depth, one texel for one texel ----
@group(1) @binding(0) var fill_depth: texture_depth_2d;
@group(1) @binding(1) var fill_dst: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn fill(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(fill_dst);
    if id.x >= size.x || id.y >= size.y { return; }
    let z = textureLoad(fill_depth, vec2i(id.xy), 0);
    textureStore(fill_dst, vec2i(id.xy), vec4f(z, 0.0, 0.0, 0.0));
}

// ---- reduction: mip N → mip N+1, MIN over a 2×2 footprint extended at odd edges ----
@group(1) @binding(0) var reduce_src: texture_2d<f32>;
@group(1) @binding(1) var reduce_dst: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn reduce(@builtin(global_invocation_id) id: vec3u) {
    let dst_size = vec2i(textureDimensions(reduce_dst));
    let p = vec2i(id.xy);
    if p.x >= dst_size.x || p.y >= dst_size.y { return; }
    let src_size = vec2i(textureDimensions(reduce_src, 0));
    let base = p * 2;
    // Ordinary texels reduce 2×2. The texture's mip size rounds down, so when the input width
    // or height is odd the last output texel must also cover the extra input column or row:
    // 127 input columns make 63 output columns, and output 62 covers input columns 124, 125
    // and 126. Dropping that edge is the fatal undercoverage direction.
    var end = min(base + 2, src_size);
    if p.x == dst_size.x - 1 { end.x = src_size.x; }
    if p.y == dst_size.y - 1 { end.y = src_size.y; }
    var farthest = 3.4028234663852886e38;
    var y = base.y;
    while y < end.y {
        var x = base.x;
        while x < end.x {
            farthest = min(farthest, textureLoad(reduce_src, vec2i(x, y), 0).x);
            x += 1;
        }
        y += 1;
    }
    textureStore(reduce_dst, p, vec4f(farthest, 0.0, 0.0, 0.0));
}
