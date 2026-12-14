// Draws the terrain cut into virtual shadow pages: one instance per (patch, page) pair that
// `cull::Binner` found, each vertex placed by lighting's `vsm_page_vertex` and clipped to its
// page.
import precision::frame_to_render;
import terrain::forward::{address, grid_position, terrain_frames};
import lighting::vsm_page::{vsm_page_vertex, vsm_page_view};
enable clip_distances;

@group(3) @binding(1) var<storage, read> page_instances: array<vec2u>; // payload, listed page

struct PageOut {
    @builtin(position) @invariant position: vec4f,
    @builtin(clip_distances) clip: array<f32, 4>,
}

@vertex fn terrain_page_vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> PageOut {
    let listed = page_instances[instance].y;
    let a = address(vertex);
    let position = frame_to_render(terrain_frames[vsm_page_view(listed)].current, grid_position(a.page, a.local));
    let v = vsm_page_vertex(listed, position);
    return PageOut(v.position, v.clip);
}
