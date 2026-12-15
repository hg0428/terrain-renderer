// Virtual shadow maps: every depth pixel of a view asks for the pages its shadow lookup will
// read, at the level whose texel matches the pixel and `filter_levels` coarser ones; and the
// cached pages under casters that changed this frame are marked for drawing again.
import render_core::view::views;
import lighting::vsm::{VsmParams, VsmMap, VsmLevel, VSM_DIRTY, VSM_RENDERED, VSM_KIND_FACE, vsm_light, vsm_map_level_f, vsm_map_texel, vsm_entry, vsm_bias_word, VSM_PAGE, VSM_REQUESTED, VSM_FILTER_REACH};

struct MarkParams {
    view: u32,
    first_map: u32,        // the view's maps are consecutive: this one and the next `map_count`
    map_count: u32,
    _pad0: u32,
}

var<immediate> mark: MarkParams;

@group(2) @binding(0) var<storage, read> vsm_params: VsmParams;
@group(2) @binding(1) var<storage, read_write> vsm_table: array<atomic<u32>>;
@group(2) @binding(2) var vsm_depth_buffer: texture_depth_2d;
// Page rectangles under changed casters: vec4u(level, x0 | y0 << 16, x1 | y1 << 16, 0), the
// level an index into `vsm_levels`, inclusive window pages (`vsm::invalid_rects`).
@group(2) @binding(3) var<storage, read> vsm_changes: array<vec4u>;
@group(2) @binding(4) var<storage, read> vsm_levels: array<VsmLevel>;

fn request(lv: VsmLevel, page: vec2i) {
    if any(page < vec2i(0)) || any(page >= vec2i(i32(lv.pages))) { return; }
    let world = lv.origin + page;
    let state = &vsm_table[4u * vsm_entry(lv, world) + 2u];
    // Most pixels ask for a page already asked for: read before the atomic.
    if (atomicLoad(state) & VSM_REQUESTED) == 0u {
        atomicOr(state, VSM_REQUESTED);
    }
}

@compute @workgroup_size(8, 8, 1)
fn vsm_mark(@builtin(global_invocation_id) id: vec3u) {
    let v = views[mark.view];
    let size = vec2u(v.render_size.xy);
    if any(id.xy >= size) { return; }
    let depth = textureLoad(vsm_depth_buffer, vec2i(id.xy), 0);
    if depth <= 0.0 { return; } // sky (reversed-Z, infinite far plane)
    let ndc = vec2f((vec2f(id.xy) + 0.5) * v.render_size.zw * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0));
    let h = v.render_from_clip * vec4f(ndc, depth, 1.0);
    let p = h.xyz / h.w;
    let distance = length(p);
    let bias = bitcast<f32>(atomicLoad(&vsm_table[vsm_bias_word(vsm_params.header)]));
    for (var ci = mark.first_map; ci < mark.first_map + mark.map_count; ci++) {
        let c = vsm_params.maps[ci];
        if c.level_count == 0u { continue; }
        let lp = vsm_light(c, p);
        if c.kind == VSM_KIND_FACE {
            // A face serves the receivers in front of it within its dominant axis (the same test
            // the lookup picks its face by) and within the light's reach.
            let along = -lp.z;
            if along <= 0.0 || max(abs(lp.x), abs(lp.y)) > c.dominant * along || dot(lp, lp) > c.reach * c.reach { continue; }
        }
        let first = u32(clamp(floor(vsm_map_level_f(c, distance, lp) + bias), 0.0, f32(c.level_count - 1u)));
        let last = min(first + c.filter_levels, c.level_count - 1u);
        for (var l = first; l <= last; l++) {
            request_around(c, l, lp);
        }
        // A face's penumbra may need any of its coarsest levels (they are a page each): every
        // pixel in the face asks for its page of each, whatever its own level.
        if c.kind == VSM_KIND_FACE {
            for (var l = max(last + 1u, c.coarse_from); l < c.level_count; l++) {
                request_around(c, l, lp);
            }
        }
    }
}

// Asks for the pages the lookup's filter may read around light-space `lp` at level `l` of map
// `c`: the pages under the corners of the square of VSM_FILTER_REACH texels, so a footprint
// across a page edge is complete.
fn request_around(c: VsmMap, l: u32, lp: vec3f) {
    let lv = vsm_levels[c.first_level + l];
    let t = vsm_map_texel(lv, lp);
    // The corners usually share a page: ask once per distinct page.
    let lo = vec2i(floor((t - VSM_FILTER_REACH) / f32(VSM_PAGE)));
    let hi = vec2i(floor((t + VSM_FILTER_REACH) / f32(VSM_PAGE)));
    request(lv, lo);
    if hi.x != lo.x { request(lv, vec2i(hi.x, lo.y)); }
    if hi.y != lo.y {
        request(lv, vec2i(lo.x, hi.y));
        if hi.x != lo.x { request(lv, hi); }
    }
}

// One workgroup per rectangle. A page in the rectangle is drawn again when next requested, and
// until then lookups pass over it to coarser levels.
@compute @workgroup_size(64, 1, 1)
fn vsm_invalidate(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lid: u32) {
    let r = vsm_changes[group.x];
    let lv = vsm_levels[r.x];
    let lo = vec2i(vec2u(r.y & 0xffffu, r.y >> 16u));
    let hi = vec2i(vec2u(r.z & 0xffffu, r.z >> 16u));
    let w = hi.x - lo.x + 1;
    let n = u32(w * (hi.y - lo.y + 1));
    for (var k = lid; k < n; k += 64u) {
        let page = lo + vec2i(i32(k) % w, i32(k) / w);
        let state = &vsm_table[4u * vsm_entry(lv, lv.origin + page) + 2u];
        atomicAnd(state, ~VSM_RENDERED);
        atomicOr(state, VSM_DIRTY);
    }
}
