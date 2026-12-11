import precision::{FrameView, Fixed3, frame_to_render, frame_dir_to_render};
import render_core::view::views;
import lighting::lights::{light_records, light_surface};
import shaders::surface::{SurfaceInput, dual2_const, dual3, dual3_footprint, lit_total};
import terrain::material::evaluate_terrain;

struct DrawParams {
    frame: FrameView,
    view: u32,
    light: u32,
    cascade: u32,
    diagnostic_level: u32,
}
var<immediate> draw: DrawParams;

struct Vertex {
    @location(0) hi: vec3i,
    @location(1) lo: vec3u,
    @location(2) radial: vec3f,
    @location(3) height: f32,
}

struct Varying {
    @builtin(position) @invariant clip: vec4f,
    @location(0) position: vec3f,
    @location(1) radial: vec3f,
    @location(2) height: f32,
}

@vertex fn terrain_vs(input: Vertex) -> Varying {
    let position = frame_to_render(draw.frame, Fixed3(input.hi, input.lo));
    return Varying(
        views[draw.view].clip_from_render * vec4f(position, 1.0),
        position, frame_dir_to_render(draw.frame, input.radial), input.height,
    );
}

@vertex fn terrain_shadow_vs(input: Vertex) -> @builtin(position) @invariant vec4f {
    let position = frame_to_render(draw.frame, Fixed3(input.hi, input.lo));
    return light_records[draw.light].cascades[draw.cascade].clip_from_render * vec4f(position, 1.0);
}

@fragment fn terrain_fs(input: Varying) -> @location(0) vec4f {
    let p = dual3(input.position, dpdx(input.position), dpdy(input.position));
    let edge_normal = cross(p.dy, p.dx);
    if draw.diagnostic_level != 0xffffffffu {
        let t = f32(draw.diagnostic_level) * 2.4;
        return vec4f(0.45 + 0.24 * cos(t + vec3f(0.0, 2.09, 4.19)), 1.0);
    }
    let radial = normalize(input.radial);
    let geometric = edge_normal * inverseSqrt(max(dot(edge_normal, edge_normal), 1e-20));
    let facing = select(-geometric, geometric, dot(geometric, radial) >= 0.0);
    let normal = select(radial, facing, dot(facing, facing) > 0.1);
    let axis = select(vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0), abs(normal.z) > 0.92);
    let tangent = vec4f(normalize(cross(axis, normal)), 1.0);
    let v = normalize(-p.v);
    let uv = dual2_const(vec2f(0.0));
    let surface = SurfaceInput(p, normal, tangent, uv, uv, vec4f(1.0), true, dual3_footprint(p), v, 0u, 0u, 0u);
    let sample = evaluate_terrain(surface, radial, input.height);
    let lit = light_surface(sample, draw.view, v);
    return vec4f(lit_total(lit) * views[draw.view].exposure.x, 1.0);
}
