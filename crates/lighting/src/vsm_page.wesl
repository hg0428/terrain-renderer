// Virtual shadow maps: drawing into pages. A drawing feature's page pipeline bins its casters
// with `cull::Binner` into the pages lighting listed this frame and, per (caster, page)
// instance, places each vertex with `vsm_page_vertex`: into the page's place in the physical
// pool, clipped to the page by four clip distances. Group 2 of a page pipeline is
// `lighting::VSM_PAGE_ENTRIES`, filled by `VsmFrame::page_bindings`.
import lighting::vsm::{VsmParams, VsmLevel, VSM_PAGE, vsm_light, vsm_texel, vsm_physical_origin, vsm_depth};
import cull::bin::BinList;

@group(2) @binding(0) var<storage, read> vsm_params: VsmParams;
@group(2) @binding(1) var<storage, read> vsm_list: BinList;
@group(2) @binding(2) var<storage, read> vsm_info: array<vec4u>;

struct VsmPageVertex {
    position: vec4f,       // clip space of the physical pool
    clip: array<f32, 4>,   // ≥ 0 inside the page
}

// The camera view whose render space listed page `index` is drawn from.
fn vsm_page_view(index: u32) -> u32 {
    return vsm_params.clipmaps[vsm_info[index].x >> 28u].clip.view;
}

// Listed page `index` (the rectangle a binned instance names) and a caster vertex at render
// position `p` of the clipmap's view.
fn vsm_page_vertex(index: u32, p: vec3f) -> VsmPageVertex {
    let info = vsm_info[index];
    let physical = info.x & 0x00ffffffu;
    let level = (info.x >> 24u) & 15u;
    let c = vsm_params.clipmaps[info.x >> 28u].clip;
    let lv = vsm_params.clipmaps[info.x >> 28u].levels[level];
    let page = vec2i(bitcast<i32>(info.y), bitcast<i32>(info.z));
    let lp = vsm_light(c, p);
    // Texels within the page, by the same arithmetic as lookups (window texel minus the
    // page's first texel), so drawn and sampled texels agree exactly.
    let u = vsm_texel(lv, lp.xy) - vec2f(page - lv.origin) * f32(VSM_PAGE);
    let pool = f32(vsm_params.header.pool_texels);
    let t = vec2f(vsm_physical_origin(vsm_params.header, physical)) + u;
    let depth = vsm_depth(lv, lp.z, bitcast<i32>(info.w));
    let edge = f32(VSM_PAGE);
    return VsmPageVertex(
        vec4f(t.x / pool * 2.0 - 1.0, 1.0 - t.y / pool * 2.0, depth, 1.0),
        array<f32, 4>(u.x, edge - u.x, u.y, edge - u.y),
    );
}

// ---- clearing the listed pages to depth 0 (nothing nearer the light), before drawing ----
@vertex fn vsm_clear_vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> @builtin(position) vec4f {
    let corner = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0))[vertex];
    let physical = vsm_info[instance].x & 0x00ffffffu;
    let pool = f32(vsm_params.header.pool_texels);
    let t = vec2f(vsm_physical_origin(vsm_params.header, physical)) + corner * f32(VSM_PAGE);
    return vec4f(t.x / pool * 2.0 - 1.0, 1.0 - t.y / pool * 2.0, 0.0, 1.0);
}

@fragment fn vsm_clear_fs() {}
