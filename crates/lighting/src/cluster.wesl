// Local-light froxel lists (foundations §6, "Lists"). Per view two dispatches over the view's
// local lights and its froxel grid (layout: `lighting::cluster_grid`):
//   cluster_spheres: one thread per light writes its view-space bounding sphere. A sphere or a
//     rectangle reaches `range` from its centre (`local_window`); a spot reaches only inside its
//     cone, bounded by the sphere through the apex and the rim of the cone's cap.
//   cluster_cells: one thread per froxel tests every sphere against the froxel's view-space AABB,
//     counts the hits, reserves that many words of list with one atomic add and writes the indices
//     in ascending order. The lit shader sums the same lights in the same order as the full loop.
//     Without room, the froxel is marked `CLUSTER_ALL`.
// A froxel is the tile's pixel rectangle (one pixel wider on every side, for the point's rounding
// and the jitter) between two slice depths, seen through `clip_from_render`: the same matrix the
// lit shader finds its tile with.
import render_core::view::views;
import lighting::cluster_grid::{CLUSTER_HEADER_WORDS, CLUSTER_ALL, cluster_slice_depth};
import lighting::local::KIND_SPOT;
import lighting::lights::LightRecord;

struct ClusterParams {
    view: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

var<immediate> cluster: ClusterParams;

@group(2) @binding(0) var<storage, read_write> cluster_words: array<atomic<u32>>;
@group(2) @binding(1) var<storage, read> cluster_records: array<LightRecord>;

fn word(i: u32) -> u32 {
    return atomicLoad(&cluster_words[CLUSTER_HEADER_WORDS + i]);
}

fn store(i: u32, value: u32) {
    atomicStore(&cluster_words[CLUSTER_HEADER_WORDS + i], value);
}

struct Grid {
    tiles: vec2u,
    slices: u32,
    tile: u32,
    cell_base: u32,
    spheres: u32,
    lists: u32,
    capacity: u32,
    counter: u32,
    scale: f32,
    bias: f32,
}

fn grid() -> Grid {
    // `LightingHeader::view_count` is word 1 of the buffer, in front of `ranges`.
    let at = 4u * (atomicLoad(&cluster_words[1u]) + 3u * cluster.view);
    let tiles = vec2u(word(at), word(at + 1u));
    return Grid(tiles, word(at + 2u), word(at + 3u), word(at + 4u), word(at + 5u), word(at + 6u), word(at + 7u), at + 10u, bitcast<f32>(word(at + 8u)), bitcast<f32>(word(at + 9u)));
}

// This view's local light records: the first, and how many.
fn local_lights() -> vec2u {
    let at = 4u * cluster.view;
    return vec2u(word(at) + word(at + 1u), word(at + 3u));
}

@compute @workgroup_size(64)
fn cluster_spheres(@builtin(global_invocation_id) id: vec3u) {
    let lights = local_lights();
    if id.x >= lights.y { return; }
    let g = grid();
    let record = cluster_records[lights.x + id.x];
    let view = views[cluster.view].view_from_render;
    let apex = (view * vec4f(record.toward, 1.0)).xyz;
    var centre = apex;
    var radius = record.range;
    if record.kind == KIND_SPOT && record.cos_outer > 0.5 {
        // The sector of radius `range` and half-angle θ lies in the sphere through its apex and
        // the rim of its cap: centre `range / (2 cos θ)` along the axis, and that radius.
        let t = record.range / (2.0 * record.cos_outer);
        centre = apex + normalize((view * vec4f(record.axis, 0.0)).xyz) * t;
        radius = t;
    }
    let at = g.spheres + 4u * id.x;
    store(at, bitcast<u32>(centre.x));
    store(at + 1u, bitcast<u32>(centre.y));
    store(at + 2u, bitcast<u32>(centre.z));
    store(at + 3u, bitcast<u32>(radius * 1.0001));
}

// Where the line through the eye and pixel (x, y) is at view-space depth `d`.
fn view_ray_at(pixel: vec2f, size: vec2f, d: f32) -> vec3f {
    let ndc = vec2f(pixel.x / size.x * 2.0 - 1.0, 1.0 - pixel.y / size.y * 2.0);
    let v = views[cluster.view];
    // Two points of the ray, whatever the projection's depth convention (reversed, infinite far).
    let h0 = v.render_from_clip * vec4f(ndc, 1.0, 1.0);
    let h1 = v.render_from_clip * vec4f(ndc, 0.5, 1.0);
    let a = (v.view_from_render * vec4f(h0.xyz / h0.w, 1.0)).xyz;
    let b = (v.view_from_render * vec4f(h1.xyz / h1.w, 1.0)).xyz;
    let span = a.z - b.z;
    if abs(span) < 1e-12 { return a; }
    return a + (b - a) * ((d + a.z) / span);
}

@compute @workgroup_size(64)
fn cluster_cells(@builtin(global_invocation_id) id: vec3u) {
    let g = grid();
    if id.x >= g.tiles.x * g.tiles.y * g.slices { return; }
    let lights = local_lights();
    let tx = id.x % g.tiles.x;
    let ty = (id.x / g.tiles.x) % g.tiles.y;
    let slice = id.x / (g.tiles.x * g.tiles.y);
    let size = views[cluster.view].render_size.xy;
    let d0 = cluster_slice_depth(slice, g.scale, g.bias);
    let d1 = cluster_slice_depth(slice + 1u, g.scale, g.bias);
    let lo_px = vec2f(f32(tx * g.tile), f32(ty * g.tile)) - 1.0;
    let hi_px = vec2f(f32((tx + 1u) * g.tile), f32((ty + 1u) * g.tile)) + 1.0;
    var lo = vec3f(3.4e38);
    var hi = vec3f(-3.4e38);
    for (var c = 0u; c < 4u; c++) {
        let px = vec2f(select(lo_px.x, hi_px.x, (c & 1u) != 0u), select(lo_px.y, hi_px.y, (c & 2u) != 0u));
        let near = view_ray_at(px, size, d0);
        let far = view_ray_at(px, size, d1);
        lo = min(lo, min(near, far));
        hi = max(hi, max(near, far));
    }
    // Pass one counts the lights reaching the froxel, pass two writes them.
    var count = 0u;
    for (var j = 0u; j < lights.y; j++) {
        let at = g.spheres + 4u * j;
        let s = vec4f(bitcast<f32>(word(at)), bitcast<f32>(word(at + 1u)), bitcast<f32>(word(at + 2u)), bitcast<f32>(word(at + 3u)));
        let d = s.xyz - clamp(s.xyz, lo, hi);
        if dot(d, d) <= s.w * s.w { count++; }
    }
    let cell = g.cell_base + 2u * id.x;
    var offset = 0u;
    if count > 0u {
        offset = atomicAdd(&cluster_words[CLUSTER_HEADER_WORDS + g.counter], count);
    }
    if offset + count > g.capacity {
        store(cell, 0u);
        store(cell + 1u, CLUSTER_ALL);
        return;
    }
    store(cell, offset);
    store(cell + 1u, count);
    var next = g.lists + offset;
    for (var j = 0u; j < lights.y && count > 0u; j++) {
        let at = g.spheres + 4u * j;
        let s = vec4f(bitcast<f32>(word(at)), bitcast<f32>(word(at + 1u)), bitcast<f32>(word(at + 2u)), bitcast<f32>(word(at + 3u)));
        let d = s.xyz - clamp(s.xyz, lo, hi);
        if dot(d, d) <= s.w * s.w {
            store(next, j);
            next++;
        }
    }
}
