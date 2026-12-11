import precision::{FrameView, Fixed3, frame_to_render, frame_dir_to_render};
import render_core::view::views;
import lighting::lights::{light_records, light_surface};
import shaders::surface::{SurfaceInput, dual2_const, dual3, dual3_footprint, lit_total};
import terrain::material::evaluate_terrain;
import cull::cull::FrameEntry;

// Same bits as `GpuView::ids.y` and `FrameEntry::flags`.
const VIEW_HISTORY_VALID: u32 = 1u;
const VIEW_PREVIOUS_EQUALS_CURRENT: u32 = 2u;
const FRAME_PREVIOUS_EQUALS_CURRENT: u32 = 1u;

struct DrawParams {
    frame: FrameView,
    view: u32,
    light: u32,
    cascade: u32,
    diagnostic_level: u32,
}
var<immediate> draw: DrawParams;

// One column: the body frame. Row `draw.view` is this camera. The culler uploaded it.
@group(3) @binding(0) var<storage, read> terrain_frames: array<FrameEntry>;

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
    @location(3) cur_clip: vec4f,
    @location(4) prev_clip: vec4f,
    @location(5) @interpolate(flat) zero_motion: u32,
}

@vertex fn terrain_vs(input: Vertex) -> Varying {
    let fixed = Fixed3(input.hi, input.lo);
    let entry = terrain_frames[draw.view];
    let position = frame_to_render(entry.current, fixed);
    let clip = views[draw.view].clip_from_render * vec4f(position, 1.0);
    // Terrain does not deform, so motion is only the camera and the body. Exact zero when there
    // is no history, or every input bit of the view and the body frame matches last frame.
    let no_history = (views[draw.view].ids.y & VIEW_HISTORY_VALID) == 0u;
    let unchanged = (entry.flags & FRAME_PREVIOUS_EQUALS_CURRENT) != 0u
        && (views[draw.view].ids.y & VIEW_PREVIOUS_EQUALS_CURRENT) != 0u;
    let zero = select(0u, 1u, no_history || unchanged);
    var prev_clip = clip;
    if zero == 0u {
        let previous = frame_to_render(entry.previous, fixed);
        prev_clip = views[draw.view].previous_clip_from_render * vec4f(previous, 1.0);
    }
    return Varying(
        clip, position, frame_dir_to_render(entry.current, input.radial), input.height,
        clip, prev_clip, zero,
    );
}

@vertex fn terrain_shadow_vs(input: Vertex) -> @builtin(position) @invariant vec4f {
    let position = frame_to_render(draw.frame, Fixed3(input.hi, input.lo));
    return light_records[draw.light].cascades[draw.cascade].clip_from_render * vec4f(position, 1.0);
}

struct FsOut {
    @location(0) color: vec4f,
    @location(1) motion: vec2f,
}

fn pixel_position(clip: vec4f, render_size: vec2f) -> vec2f {
    let ndc = clip.xy / clip.w;
    return vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * render_size;
}

@fragment fn terrain_fs(input: Varying) -> FsOut {
    var out: FsOut;
    out.motion = vec2f(0.0);
    if input.zero_motion == 0u {
        let size = views[draw.view].render_size.xy;
        out.motion = pixel_position(input.prev_clip, size) - pixel_position(input.cur_clip, size);
    }
    let p = dual3(input.position, dpdx(input.position), dpdy(input.position));
    let edge_normal = cross(p.dy, p.dx);
    if draw.diagnostic_level != 0xffffffffu {
        let t = f32(draw.diagnostic_level) * 2.4;
        out.color = vec4f(0.45 + 0.24 * cos(t + vec3f(0.0, 2.09, 4.19)), 1.0);
        return out;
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
    out.color = vec4f(lit_total(lit) * views[draw.view].exposure.x, 1.0);
    return out;
}
