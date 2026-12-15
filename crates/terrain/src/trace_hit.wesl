// The terrain surface at a traced hit: the `trace::hit` module the path tracer (crates/trace)
// links. It interpolates what the export wrote per vertex (`TraceVertex` in trace_export.wesl)
// with the hit's barycentrics and calls the same `evaluate_terrain` and `face_viewer` as
// terrain_fs. Sky occlusion, the screen-space shadow and `alpine_extra_radiance` are raster
// stand-ins for light the tracer computes, so they are not used here.
//
// Constants (`HitConstants` in trace.rs), in words: 0..11 body axes in render axes (three vec4,
// `draw.frame.axis_x/y/z`), 12..14 the alpine anchor, 15 the alpine radius, 16 whether vertices
// carry authored snow state (`HAS_STATE`).
import shaders::surface::{Dual3, dual3, SurfaceInput, dual2_const, dual3_footprint};
import material::rock::RockDescriptorGpu;
import material::snow::SnowForm;
import terrain::surface::recover_surface;
import terrain::material::{evaluate_terrain_with_cavity, face_viewer};
import trace::geometry::{
    TraceSurface, trace_attribute, trace_constant, trace_triangle, trace_vertex,
    primitive_base, vertex_base, from_anchor_point, from_anchor_dir,
};

struct HitVertex {
    radial: vec3f,
    height: f32,
    weighted_snow: vec4f,
    shape: vec3f,
    region: vec4f,
}

fn attribute_f32(word: u32) -> f32 {
    return bitcast<f32>(trace_attribute(word));
}

fn attribute_vec3(word: u32) -> vec3f {
    return vec3f(attribute_f32(word), attribute_f32(word + 1u), attribute_f32(word + 2u));
}

fn attribute_vec4(word: u32) -> vec4f {
    return vec4f(attribute_vec3(word), attribute_f32(word + 3u));
}

// 16 words per vertex: radial, height, weighted_snow, shape, (pad), region.
fn hit_vertex(vertex: u32) -> HitVertex {
    let b = 16u * vertex;
    return HitVertex(attribute_vec3(b), attribute_f32(b + 3u), attribute_vec4(b + 4u), attribute_vec3(b + 8u), attribute_vec4(b + 12u));
}

fn constant_f32(word: u32) -> f32 {
    return bitcast<f32>(trace_constant(word));
}

fn constant_vec3(word: u32) -> vec3f {
    return vec3f(constant_f32(word), constant_f32(word + 1u), constant_f32(word + 2u));
}

// Decodes the 208-byte `RockDescriptorGpu` packed at word `base` of `HitConstants`.
fn trace_rock_descriptor(base: u32) -> RockDescriptorGpu {
    return RockDescriptorGpu(
        constant_vec3(base + 0u),
        constant_f32(base + 3u),
        constant_vec3(base + 4u),
        constant_f32(base + 7u),
        constant_vec3(base + 8u),
        constant_f32(base + 11u),
        constant_vec3(base + 12u),
        constant_f32(base + 15u),
        constant_vec3(base + 16u),
        constant_f32(base + 19u),
        constant_f32(base + 20u),
        constant_f32(base + 21u),
        constant_f32(base + 22u),
        constant_f32(base + 23u),
        constant_f32(base + 24u),
        constant_f32(base + 25u),
        constant_f32(base + 26u),
        constant_f32(base + 27u),
        constant_f32(base + 28u),
        constant_f32(base + 29u),
        constant_f32(base + 30u),
        constant_f32(base + 31u),
        constant_f32(base + 32u),
        constant_f32(base + 33u),
        constant_f32(base + 34u),
        constant_f32(base + 35u),
        constant_f32(base + 36u),
        constant_f32(base + 37u),
        constant_f32(base + 38u),
        trace_constant(base + 39u),
        trace_constant(base + 40u),
        trace_constant(base + 41u),
        constant_f32(base + 42u),
        constant_f32(base + 43u),
        constant_vec3(base + 44u),
        constant_f32(base + 47u),
        constant_vec3(base + 48u),
        constant_f32(base + 51u),
    );
}

// Decodes the 48-byte `SnowFormGpu` packed at word `base` of `HitConstants`.
fn trace_snow_form(base: u32) -> SnowForm {
    return SnowForm(
        constant_vec3(base),
        constant_f32(base + 3u),
        constant_f32(base + 4u),
        constant_f32(base + 5u),
        constant_f32(base + 6u),
        constant_f32(base + 7u),
        constant_f32(base + 8u),
        constant_f32(base + 9u),
        trace_constant(base + 10u),
        0u,
    );
}

fn trace_hit_surface(primitive: u32, bary: vec2f, p: Dual3, geometric_normal: vec3f, v: vec3f, instance: u32) -> TraceSurface {
    let tri = trace_triangle(primitive_base(instance) + primitive);
    let base = vertex_base(instance);
    let a = hit_vertex(tri.x + base);
    let b = hit_vertex(tri.y + base);
    let c = hit_vertex(tri.z + base);
    let w = vec3f(1.0 - bary.x - bary.y, bary.x, bary.y);

    // The barycentric change for a step d on the triangle's plane, to carry the position's
    // footprint over to the region offset, which the material filters by. Positions are stored
    // in the export anchor; the footprint arrives in the current view.
    let e1 = from_anchor_point(trace_vertex(tri.y + base)) - from_anchor_point(trace_vertex(tri.x + base));
    let e2 = from_anchor_point(trace_vertex(tri.z + base)) - from_anchor_point(trace_vertex(tri.x + base));
    let n = cross(e1, e2);
    let nn = max(dot(n, n), 1e-30);
    let bx = vec2f(dot(cross(p.dx, e2), n), dot(cross(e1, p.dx), n)) / nn;
    let by = vec2f(dot(cross(p.dy, e2), n), dot(cross(e1, p.dy), n)) / nn;
    let region = a.region * w.x + b.region * w.y + c.region * w.z;
    let r1 = b.region.xyz - a.region.xyz;
    let r2 = c.region.xyz - a.region.xyz;
    let offset = dual3(region.xyz, r1 * bx.x + r2 * bx.y, r1 * by.x + r2 * by.y);

    let radial = normalize(from_anchor_dir(a.radial) * w.x + from_anchor_dir(b.radial) * w.y + from_anchor_dir(c.radial) * w.z);
    let normal = normalize(from_anchor_dir(a.shape) * w.x + from_anchor_dir(b.shape) * w.y + from_anchor_dir(c.shape) * w.z);
    let axis = select(vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0), abs(normal.z) > 0.92);
    let tangent = vec4f(normalize(cross(axis, normal)), 1.0);
    let uv = dual2_const(vec2f(0.0));
    let surface = SurfaceInput(p, normal, tangent, uv, uv, vec4f(1.0), true, dual3_footprint(p), v, 0u, 0u, 0u);
    let height = a.height * w.x + b.height * w.y + c.height * w.z;
    let weighted_snow = a.weighted_snow * w.x + b.weighted_snow * w.y + c.weighted_snow * w.z;
    var terrain = recover_surface(height, weighted_snow);
    let axes = mat3x3f(from_anchor_dir(constant_vec3(0u)), from_anchor_dir(constant_vec3(4u)), from_anchor_dir(constant_vec3(8u)));
    var authored = trace_constant(16u) != 0u;
    var covered = region.w;
    if trace_constant(17u) != 0u {
        terrain.snow.depth_m = 0.0;
        covered = 0.0;
        authored = true;
    }
    // The raster passes its temporal jitter as `sample_offset_px` so TAA does not average a
    // snow-crystal glint back into the smooth lobe. The reference samples the actual random
    // subpixel position instead, so zero is the material point it shaded.
    // The regional origin is body-fixed, not a position relative to the export camera.
    let eval = evaluate_terrain_with_cavity(surface, radial, terrain, authored, offset, covered, axes, constant_vec3(12u), constant_f32(15u), trace_rock_descriptor(32u), trace_snow_form(20u), vec2f(0.0));
    var sample = face_viewer(eval.sample, v);
    sample.geom.geometric_normal = geometric_normal;
    // Match the raster light response: even optically thin snow softens the bed/crack shadowing
    // of the rock beneath it. The cavity value already carries the material's own snow fade.
    let e = sample.env0;
    let snow_opacity = e.coverage * (1.0 - 1.0 / (1.0 + e.scattering * e.thickness));
    var micro = eval.micro;
    micro.bed_h *= 1.0 - snow_opacity;
    micro.crevice *= 1.0 - snow_opacity;
    return TraceSurface(sample, eval.rock_cavity, micro);
}

// The smooth surface's normals at the triangle's corners (the raster's shape normals), for the
// tracer's terminator offset.
fn trace_hit_vertex_normals(primitive: u32, instance: u32) -> mat3x3f {
    let tri = trace_triangle(primitive_base(instance) + primitive);
    let base = vertex_base(instance);
    return mat3x3f(
        normalize(from_anchor_dir(attribute_vec3(16u * (tri.x + base) + 8u))),
        normalize(from_anchor_dir(attribute_vec3(16u * (tri.y + base) + 8u))),
        normalize(from_anchor_dir(attribute_vec3(16u * (tri.z + base) + 8u))),
    );
}
