// The traced scene of a path-trace pass (foundations §5), group 3 bindings 0 to 4 and 6.
//
// One triangle list in the anchor frame (the camera at export, render axes then): f32 positions,
// three per vertex, and u32 indices, three per triangle. Match mode is one BLAS over the whole
// list. World mode is one BLAS per patch; a hit's primitive index is local to that BLAS, and
// `trace_records` supplies the primitive and vertex bases. Binding 5 is the accumulation buffer
// in `path.wesl`.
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
// Words 0..3: anchor rotation columns and translation (f32 bits in u32 lanes). Word 4+i: one
// TLAS slot — primitive base, vertex base, kind (0 is terrain), unused.
@group(3) @binding(6) var<storage, read> trace_records: array<vec4u>;

fn anchor_col(i: u32) -> vec3f {
    let v = trace_records[i];
    return vec3f(bitcast<f32>(v.x), bitcast<f32>(v.y), bitcast<f32>(v.z));
}

fn anchor_translation() -> vec3f {
    let v = trace_records[3u];
    return vec3f(bitcast<f32>(v.x), bitcast<f32>(v.y), bitcast<f32>(v.z));
}

// Current render space to the export anchor. A frozen camera stores the identity.
fn to_anchor_point(p: vec3f) -> vec3f {
    return anchor_col(0u) * p.x + anchor_col(1u) * p.y + anchor_col(2u) * p.z + anchor_translation();
}

fn to_anchor_dir(d: vec3f) -> vec3f {
    return anchor_col(0u) * d.x + anchor_col(1u) * d.y + anchor_col(2u) * d.z;
}

fn from_anchor_point(p: vec3f) -> vec3f {
    let q = p - anchor_translation();
    return vec3f(dot(anchor_col(0u), q), dot(anchor_col(1u), q), dot(anchor_col(2u), q));
}

fn from_anchor_dir(d: vec3f) -> vec3f {
    return vec3f(dot(anchor_col(0u), d), dot(anchor_col(1u), d), dot(anchor_col(2u), d));
}

fn primitive_base(instance: u32) -> u32 {
    return trace_records[4u + instance].x;
}

fn vertex_base(instance: u32) -> u32 {
    return trace_records[4u + instance].y;
}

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
