// Draws mesh casters into virtual shadow pages: one instance per (instance, page) pair that
// `cull::Binner` found, each vertex placed as the forward pass places it and then by lighting's
// `vsm_page_vertex`, clipped to its page.
import mesh::mesh::{instances, vertices, frames, draw, place_parts};
import lighting::vsm_page::{vsm_page_vertex, vsm_page_view};
enable clip_distances;

@group(3) @binding(5) var<storage, read> page_instances: array<vec2u>; // instance, listed page

struct PageOut {
    @builtin(position) @invariant position: vec4f,
    @builtin(clip_distances) clip: array<f32, 4>,
}

@vertex fn mesh_page_vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> PageOut {
    let pair = page_instances[instance];
    let inst = instances[pair.x];
    let entry = frames[vsm_page_view(pair.y) * draw.frame_count + inst.frame];
    let v = vsm_page_vertex(pair.y, place_parts(entry, inst, vertices[vertex]).position);
    return PageOut(v.position, v.clip);
}
