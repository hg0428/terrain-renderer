// Static meshes, forward-shaded with OpenPBR (decisions 0008, 0009). Vertices are pulled from
// storage by index; one draw per (view, instance), the instance record chosen by
// `instance_index`.
import render_core::view::views;
import shaders::surface::{SurfaceInput, Dual2, Dual3, dual3_footprint, lit_total};
import material::openpbr::{OpenPbrParams, openpbr_evaluate};
import lighting::lights::light_surface;

struct Vertex {
    position: vec3f,
    u: f32,
    normal: vec3f,
    v: f32,
    tangent: vec4f,
}

// Per (view, instance): object → render space as three rows of an affine matrix, and the
// inverse-transpose rows for normals.
struct Instance {
    model: array<vec4f, 3>,
    normal: array<vec4f, 3>,
    ids: vec4u, // material slot, instance id, flags, 0
}

@group(3) @binding(0) var<storage, read> vertices: array<Vertex>;
@group(3) @binding(1) var<storage, read> instances: array<Instance>;
@group(3) @binding(2) var<storage, read> materials: array<OpenPbrParams>;

struct Draw {
    clip_from_render: mat4x4f, // shadow passes: the cascade's; forward passes: unused
    view: u32,
}
var<immediate> draw: Draw;

fn to_render(m: array<vec4f, 3>, p: vec3f, w: f32) -> vec3f {
    let h = vec4f(p, w);
    return vec3f(dot(m[0], h), dot(m[1], h), dot(m[2], h));
}

struct VsOut {
    @builtin(position) clip: vec4f,
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) tangent: vec4f,
    @location(3) uv: vec2f,
    @location(4) @interpolate(flat) ids: vec2u,
}

@vertex
fn vs_forward(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let vert = vertices[vi];
    let inst = instances[ii];
    let p = to_render(inst.model, vert.position, 1.0);
    var out: VsOut;
    out.clip = views[draw.view].clip_from_render * vec4f(p, 1.0);
    out.position = p;
    out.normal = to_render(inst.normal, vert.normal, 0.0);
    out.tangent = vec4f(to_render(inst.model, vert.tangent.xyz, 0.0), vert.tangent.w);
    out.uv = vec2f(vert.u, vert.v);
    out.ids = inst.ids.xy;
    return out;
}

@fragment
fn fs_forward(in: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    // The forward root takes screen derivatives; material code receives them explicitly.
    var input: SurfaceInput;
    input.position = Dual3(in.position, dpdx(in.position), dpdy(in.position));
    input.normal = normalize(in.normal);
    input.tangent = in.tangent;
    input.uv0 = Dual2(in.uv, dpdx(in.uv), dpdy(in.uv));
    input.uv1 = input.uv0;
    input.color = vec4f(1.0);
    input.front_facing = front;
    input.footprint = dual3_footprint(input.position);
    input.view_dir = normalize(-in.position);
    input.material = in.ids.x;
    input.instance = in.ids.y;
    let s = openpbr_evaluate(input, materials[input.material]);
    let lit = light_surface(s, draw.view, input.view_dir);
    return vec4f(lit_total(lit) * views[draw.view].exposure.x, 1.0);
}

@vertex
fn vs_shadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
    let p = to_render(instances[ii].model, vertices[vi].position, 1.0);
    return draw.clip_from_render * vec4f(p, 1.0);
}
