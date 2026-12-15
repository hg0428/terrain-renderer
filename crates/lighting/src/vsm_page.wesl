// Virtual shadow maps: drawing into pages. A drawing feature's page pipeline bins its casters
// with `cull::Binner` into the pages lighting listed this frame and, per (caster, page)
// instance, places each vertex with `vsm_page_vertex`: into the page's place in the physical
// pool, clipped to the page by four clip distances. Group 2 of a page pipeline is
// `lighting::VSM_PAGE_ENTRIES`, filled by `VsmFrame::page_bindings`.
import lighting::vsm::{VsmParams, VsmLevel, VsmDraw, VSM_PAGE, VSM_KIND_FACE, vsm_light, vsm_texel, vsm_physical_origin, vsm_depth};

@group(2) @binding(0) var<storage, read> vsm_params: VsmParams;
@group(2) @binding(1) var<storage, read> vsm_levels: array<VsmLevel>;
@group(2) @binding(2) var<storage, read> vsm_info: array<VsmDraw>;

struct VsmPageVertex {
    position: vec4f,       // clip space of the physical pool
    clip: array<f32, 4>,   // ≥ 0 inside the page
}

// The camera view whose render space listed page `index` is drawn from.
fn vsm_page_view(index: u32) -> u32 {
    return vsm_params.maps[vsm_levels[vsm_info[index].level].map].view;
}

// Listed page `index` (the rectangle a binned instance names) and a caster vertex at render
// position `p` of the map's view. Homogeneous: a clipmap's w is 1; a face's is the distance
// along its axis, with clip-space depth the near distance (reversed projective depth near / w,
// so casters nearer than the near plane are clipped, and so is everything behind the light),
// and its clip distances are scaled by w like the position.
fn vsm_page_vertex(index: u32, p: vec3f) -> VsmPageVertex {
    let draw = vsm_info[index];
    let lv = vsm_levels[draw.level];
    let c = vsm_params.maps[lv.map];
    let lp = vsm_light(c, p);
    if lv.kind == VSM_KIND_FACE {
        // Texels within the page are a + b / w; each term is homogeneous in (lp.xy, w).
        let w = -lp.z;
        let pool = f32(vsm_params.header.pool_texels);
        let a = lv.cam - vec2f(draw.page) * f32(VSM_PAGE);
        let b = lp.xy / lv.texel;
        let o = (vec2f(vsm_physical_origin(vsm_params.header, draw.physical)) + a) / pool * 2.0;
        let edge = f32(VSM_PAGE);
        return VsmPageVertex(
            vec4f((o.x - 1.0) * w + b.x * (2.0 / pool), (1.0 - o.y) * w - b.y * (2.0 / pool), lv.depth_range, w),
            array<f32, 4>(a.x * w + b.x, (edge - a.x) * w - b.x, a.y * w + b.y, (edge - a.y) * w - b.y),
        );
    }
    // Texels within the page, by the same arithmetic as lookups (window texel minus the
    // page's first texel), so drawn and sampled texels agree exactly.
    let u = vsm_texel(lv, lp.xy) - vec2f(draw.page - lv.origin) * f32(VSM_PAGE);
    let pool = f32(vsm_params.header.pool_texels);
    let t = vec2f(vsm_physical_origin(vsm_params.header, draw.physical)) + u;
    let depth = vsm_depth(lv, lp.z, draw.base);
    let edge = f32(VSM_PAGE);
    return VsmPageVertex(
        vec4f(t.x / pool * 2.0 - 1.0, 1.0 - t.y / pool * 2.0, depth, 1.0),
        array<f32, 4>(u.x, edge - u.x, u.y, edge - u.y),
    );
}

// ---- clearing the listed pages to depth 0 (nothing nearer the light), before drawing ----
@vertex fn vsm_clear_vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> @builtin(position) vec4f {
    let corner = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0))[vertex];
    let pool = f32(vsm_params.header.pool_texels);
    let t = vec2f(vsm_physical_origin(vsm_params.header, vsm_info[instance].physical)) + corner * f32(VSM_PAGE);
    return vec4f(t.x / pool * 2.0 - 1.0, 1.0 - t.y / pool * 2.0, 0.0, 1.0);
}

@fragment fn vsm_clear_fs() {}
