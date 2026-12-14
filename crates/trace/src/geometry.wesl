// The traced scene of a path-trace pass (foundations §5), group 3 bindings 0 to 4.
//
// One flat triangle list in the render space of the view it was exported for (camera at the
// origin): f32 positions, three per vertex, and u32 indices, three per triangle. The same two
// buffers fed the acceleration structure, so a committed hit's primitive index and barycentrics
// address them directly.
//
// `trace_attributes` and `trace_constants` belong to whoever supplied the geometry. Its
// `trace::hit` module reads them to rebuild the surface the raster pass shades at that point;
// this module gives it word access and carries the surface result back to the tracer.
import material::rock::RockMicroRelief;
import shaders::surface::SurfaceSample;

enable wgpu_ray_query;

@group(3) @binding(0) var trace_scene: acceleration_structure;
@group(3) @binding(1) var<storage, read> trace_positions: array<f32>;
@group(3) @binding(2) var<storage, read> trace_indices: array<u32>;
@group(3) @binding(3) var<storage, read> trace_attributes: array<u32>;
@group(3) @binding(4) var<storage, read> trace_constants: array<u32>;

// The surface at a hit and the material's light-independent micro-occlusion state.
// `micro_cavity` attenuates indirect irradiance only; `micro` is evaluated against each
// direct-light direction with `rock_directional_micro_visibility` and never affects indirect
// transport. Materials without micro-relief return cavity 1 and zeroed relief.
struct TraceSurface {
    sample: SurfaceSample,
    micro_cavity: f32,
    micro: RockMicroRelief,
}

fn trace_vertex(i: u32) -> vec3f {
    return vec3f(trace_positions[3u * i], trace_positions[3u * i + 1u], trace_positions[3u * i + 2u]);
}

fn trace_triangle(primitive: u32) -> vec3u {
    return vec3u(trace_indices[3u * primitive], trace_indices[3u * primitive + 1u], trace_indices[3u * primitive + 2u]);
}

fn trace_attribute(word: u32) -> u32 {
    return trace_attributes[word];
}

fn trace_constant(word: u32) -> u32 {
    return trace_constants[word];
}
