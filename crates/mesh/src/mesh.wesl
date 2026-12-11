// Static meshes, forward-shaded with OpenPBR (decisions 0008, 0009). Vertices are pulled from
// storage by index. The culler (decision 0012) fills one draw per mesh per view with the visible
// instances' record indices; `instance_index` (plus `draw.base` without first_instance) picks
// one. Instances are stored in their space and placed through the frame table (decision 0004).
import render_core::view::{views, VIEW_HISTORY_VALID, VIEW_PREVIOUS_EQUALS_CURRENT};
import precision::{GpuPos, gpu_pos, frame_to_render, frame_dir_to_render};
import cull::cull::{FrameEntry, FRAME_PREVIOUS_EQUALS_CURRENT};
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

// Per instance, in its space: the origin, rows of rotation · scale in the space's axes, and the
// inverse-transpose rows for normals; then the same placement transform as rendered last frame
// (itself without instance history), for motion vectors. 224 bytes, mirrored by InstanceGpu.
struct Instance {
    origin: GpuPos,
    frame: u32,    // frame-table column
    material: u32,
    linear: array<vec4f, 3>,
    normal: array<vec4f, 3>,
    id: u32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
    prev_origin: GpuPos,
    _pad2: u32,
    _pad3: u32,
    prev_linear: array<vec4f, 3>,
}

// `InstanceGpu::flags` in feature.rs: the previous transform is bit-identical to the current
// one. The view and frame equality bits are imported with the structures they interpret.
const INSTANCE_PREVIOUS_EQUALS_CURRENT: u32 = 2u;

@group(3) @binding(0) var<storage, read> vertices: array<Vertex>;
@group(3) @binding(1) var<storage, read> instances: array<Instance>;
@group(3) @binding(2) var<storage, read> materials: array<OpenPbrParams>;
@group(3) @binding(3) var<storage, read> visible: array<u32>;
@group(3) @binding(4) var<storage, read> frames: array<FrameEntry>;

struct Draw {
    clip_from_render: mat4x4f, // shadow passes: the cascade's; forward passes: unused
    view: u32,                 // the camera view: the frame-table row
    base: u32,                 // added to instance_index (0 when draws carry first_instance)
    frame_count: u32,          // frame-table row length
}
var<immediate> draw: Draw;

fn apply(m: array<vec4f, 3>, v: vec3f) -> vec3f {
    let h = vec4f(v, 0.0);
    return vec3f(dot(m[0], h), dot(m[1], h), dot(m[2], h));
}

struct Placed {
    position: vec3f,
    normal: vec3f,
    tangent: vec4f,
    ids: vec2u,
}

// Vertex `vert` of `inst`, in this frame's render space.
fn place_parts(entry: FrameEntry, inst: Instance, vert: Vertex) -> Placed {
    let f = entry.current;
    var out: Placed;
    out.position = frame_to_render(f, gpu_pos(inst.origin)) + frame_dir_to_render(f, apply(inst.linear, vert.position));
    out.normal = frame_dir_to_render(f, apply(inst.normal, vert.normal));
    out.tangent = vec4f(frame_dir_to_render(f, apply(inst.linear, vert.tangent.xyz)), vert.tangent.w);
    out.ids = vec2u(inst.material, inst.id);
    return out;
}

// Vertex `vi` of the instance at visible slot `ii`, in render space.
fn place(vi: u32, ii: u32) -> Placed {
    let inst = instances[visible[draw.base + ii]];
    let entry = frames[draw.view * draw.frame_count + inst.frame];
    return place_parts(entry, inst, vertices[vi]);
}

// The same vertex as rendered last frame, in last frame's render space: the instance's previous
// placement converted through the previous frame view. This is what makes motion correct for
// instances moving inside their space as well as for spaces and cameras in motion.
fn previous_position(entry: FrameEntry, inst: Instance, vert: Vertex) -> vec3f {
    let fprev = entry.previous;
    return frame_to_render(fprev, gpu_pos(inst.prev_origin)) + frame_dir_to_render(fprev, apply(inst.prev_linear, vert.position));
}

struct VsOut {
    // `@invariant`: a later depth prepass must produce the same clip position (decision 0004 §6).
    @builtin(position) @invariant clip: vec4f,
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) tangent: vec4f,
    @location(3) uv: vec2f,
    @location(4) @interpolate(flat) ids: vec2u,
    // The clip positions before rasterization, interpolated projectively. `clip` itself may not
    // be read back in the fragment stage: there @builtin(position) is the framebuffer position.
    @location(5) cur_clip: vec4f,
    @location(6) prev_clip: vec4f,
    @location(7) @interpolate(flat) view: u32,
    // 1 when every input bit of the previous and current positions is identical (or the view has
    // no history). The fragment stage writes exact +0 rather than subtracting two independently
    // interpolated copies of the same vertex values: interpolation is deterministic in value but
    // is not specified to be bit-identical across separate varying slots.
    @location(8) @interpolate(flat) zero_motion: u32,
}

@vertex
fn vs_forward(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let inst = instances[visible[draw.base + ii]];
    let vert = vertices[vi];
    let entry = frames[draw.view * draw.frame_count + inst.frame];
    let p = place_parts(entry, inst, vert);
    var out: VsOut;
    out.clip = views[draw.view].clip_from_render * vec4f(p.position, 1.0);
    out.cur_clip = out.clip;
    let no_history = (views[draw.view].ids.y & VIEW_HISTORY_VALID) == 0u;
    let unchanged = (inst.flags & INSTANCE_PREVIOUS_EQUALS_CURRENT) != 0u
        && (entry.flags & FRAME_PREVIOUS_EQUALS_CURRENT) != 0u
        && (views[draw.view].ids.y & VIEW_PREVIOUS_EQUALS_CURRENT) != 0u;
    out.zero_motion = select(0u, 1u, no_history || unchanged);
    if out.zero_motion != 0u {
        // Without history this is required even though instance records are shared between views:
        // a new view reports zero even when another view has already seen this instance move.
        out.prev_clip = out.cur_clip;
    } else {
        out.prev_clip = views[draw.view].previous_clip_from_render * vec4f(previous_position(entry, inst, vert), 1.0);
    }
    out.position = p.position;
    out.normal = p.normal;
    out.tangent = p.tangent;
    out.uv = vec2f(vert.u, vert.v);
    out.ids = p.ids;
    out.view = draw.view;
    return out;
}

struct FsOut {
    @location(0) color: vec4f,
    @location(1) motion: vec2f,
}

// The pixel position of a clip-space position. The division is per-pixel in the fragment stage:
// interpolating already-divided positions would not be projectively correct.
fn pixel_position(clip: vec4f, render_size: vec2f) -> vec2f {
    let ndc = clip.xy / clip.w;
    return vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * render_size;
}

@fragment
fn fs_forward(in: VsOut, @builtin(front_facing) front: bool) -> FsOut {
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
    let lit = light_surface(s, in.view, input.view_dir);
    let render_size = views[in.view].render_size.xy;
    let cur_px = pixel_position(in.cur_clip, render_size);
    let prev_px = pixel_position(in.prev_clip, render_size);
    var out: FsOut;
    out.color = vec4f(lit_total(lit) * views[in.view].exposure.x, 1.0);
    // Pixels to last frame's position (decision 0008 §5): previous minus current. Flipping this
    // sign moves every motion vector the wrong way. The exact-zero path is not a threshold: it is
    // taken only when every input bit is identical (or no history exists), where zero is exact.
    out.motion = vec2f(0.0);
    if in.zero_motion == 0u {
        out.motion = prev_px - cur_px;
    }
    return out;
}

@vertex
fn vs_shadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) @invariant vec4f {
    return draw.clip_from_render * vec4f(place(vi, ii).position, 1.0);
}
