import constants::{GRID_QUADS, HAS_STATE, COMPACT, RADIX};
import precision::{FrameView, Fixed3, fixed3_sub, frame_to_render, frame_dir_to_render};
import render_core::view::views;
import lighting::lights::{light_records, light_surface_with_receiver};
import shaders::surface::{SurfaceInput, dual2_const, dual3, dual3_footprint, lit_total};
import terrain::surface::{weight_snow, recover_surface};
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

// Hardware indices address the resident grid. The base vertex directs both
// passes to the same immutable surface page, even as other slots stream in.
@group(3) @binding(0) var<storage, read> pages: array<u32>;
@group(3) @binding(1) var<storage, read> borders: array<u32>;
@group(3) @binding(2) var<storage, read> terrain_frames: array<FrameEntry>;

const SIDE = GRID_QUADS + 1u;
const POINTS = SIDE * SIDE;
const RECORD = 4u * GRID_QUADS;
const POS_WORDS = select(6u, 4u, COMPACT);
const WORDS = POINTS * (POS_WORDS + select(1u, 5u, HAS_STATE));

struct GridPoint {
    record: u32,
    page: u32,
    local: u32,
}

fn address(vertex: u32) -> GridPoint {
    let slot = vertex / POINTS;
    return GridPoint(slot * RECORD, slot * WORDS, vertex % POINTS);
}

fn grid_position(page: u32, local: u32) -> Fixed3 {
    let i = page + local * POS_WORDS;
    if COMPACT {
        let high = pages[i];
        let yz = high / RADIX;
        let hi = vec3i(vec3u(high % RADIX, yz % RADIX, yz / RADIX)) - vec3i(i32(RADIX / 2u));
        return Fixed3(hi, vec3u(pages[i+1u], pages[i+2u], pages[i+3u]));
    }
    return Fixed3(bitcast<vec3i>(vec3u(pages[i], pages[i+1u], pages[i+2u])),
        vec3u(pages[i+3u], pages[i+4u], pages[i+5u]));
}

fn shape_normal(a: GridPoint, radial: vec3f) -> vec3f {
    let x = a.local % SIDE;
    let y = a.local / SIDE;
    if min(x,y) == 0u || max(x,y) == GRID_QUADS {
        // Same clockwise walk as borders::perimeter, with the origin first.
        var edge = x;
        if y != 0u {
            if x == GRID_QUADS { edge = GRID_QUADS + y; }
            else if y == GRID_QUADS { edge = 3u * GRID_QUADS - x; }
            else { edge = 4u * GRID_QUADS - y; }
        }
        let oct = unpack2x16snorm(borders[a.record + edge]);
        let z = 1.0 - abs(oct.x) - abs(oct.y);
        let t = max(-z, 0.0);
        return normalize(vec3f(oct + select(vec2f(t), vec2f(-t), oct >= vec2f(0.0)), z));
    }
    let u = fixed3_sub(grid_position(a.page, a.local+1u), grid_position(a.page, a.local-1u));
    let v = fixed3_sub(grid_position(a.page, a.local+SIDE), grid_position(a.page, a.local-SIDE));
    let n = cross(u, v);
    if dot(n,n) < 1e-20 { return radial; }
    return normalize(select(-n, n, dot(n, radial) >= 0.0));
}

struct Varying {
    @builtin(position) @invariant clip: vec4f,
    @location(0) position: vec3f,
    @location(1) radial: vec3f,
    @location(2) height: f32,
    @location(3) cur_clip: vec4f,
    @location(4) prev_clip: vec4f,
    @location(5) @interpolate(flat) zero_motion: u32,
    @location(6) weighted_snow: vec4f,
    @location(7) shape: vec3f,
}

@vertex fn terrain_vs(@builtin(vertex_index) vertex: u32) -> Varying {
    let a = address(vertex);
    let fixed = grid_position(a.page, a.local);
    let radial = normalize(fixed3_sub(fixed, Fixed3(vec3i(0), vec3u(0u))));
    let shape = shape_normal(a, radial);
    let height = bitcast<f32>(pages[a.page + POS_WORDS * POINTS + a.local]);
    var weighted_snow = vec4f(0.0);
    if HAS_STATE {
        let i = a.page + (POS_WORDS + 1u) * POINTS + 4u * a.local;
        weighted_snow = weight_snow(bitcast<vec4f>(vec4u(pages[i], pages[i+1u], pages[i+2u], pages[i+3u])));
    }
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
        clip, position, frame_dir_to_render(entry.current, radial), height,
        clip, prev_clip, zero, weighted_snow, frame_dir_to_render(entry.current, shape),
    );
}

@vertex fn terrain_shadow_vs(@builtin(vertex_index) vertex: u32) -> @builtin(position) @invariant vec4f {
    let a = address(vertex);
    let position = frame_to_render(draw.frame, grid_position(a.page, a.local));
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
    if draw.diagnostic_level != 0xffffffffu {
        let t = f32(draw.diagnostic_level) * 2.4;
        out.color = vec4f(0.45 + 0.24 * cos(t + vec3f(0.0, 2.09, 4.19)), 1.0);
        return out;
    }
    let radial = normalize(input.radial);
    let normal = normalize(input.shape);
    let axis = select(vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0), abs(normal.z) > 0.92);
    let tangent = vec4f(normalize(cross(axis, normal)), 1.0);
    let v = normalize(-p.v);
    let uv = dual2_const(vec2f(0.0));
    let surface = SurfaceInput(p, normal, tangent, uv, uv, vec4f(1.0), true, dual3_footprint(p), v, 0u, 0u, 0u);
    let terrain = recover_surface(input.height, input.weighted_snow);
    var sample = evaluate_terrain(surface, radial, terrain, HAS_STATE);
    let plane = cross(p.dy, p.dx);
    var receiver = normal;
    if dot(plane, plane) > 1e-20 {
        receiver = normalize(select(-plane, plane, dot(plane, v) >= 0.0));
    }
    // At a silhouette the smooth normal can turn away before the actual
    // triangle does. Keep the one-sided BRDF in the visible hemisphere
    // without changing slope-based coverage or flipping the lighting.
    let n = sample.geom.normal;
    let facing = dot(n, v);
    if facing < 1e-4 {
        let corrected = normalize(n + v * (1e-4 - facing));
        let t = sample.geom.tangent;
        sample.geom.normal = corrected;
        // Rotate the tangent with the normal. At the antipode the rotation
        // axis is ambiguous, but projecting the old tangent remains stable.
        let denom = 1.0 + dot(n, corrected);
        if denom < 1e-4 {
            sample.geom.tangent = normalize(t - corrected * dot(t, corrected));
        } else {
            sample.geom.tangent = normalize(t - (n + corrected) * (dot(t, corrected) / denom));
        }
    }
    let lit = light_surface_with_receiver(sample, draw.view, v, receiver);
    out.color = vec4f(lit_total(lit) * views[draw.view].exposure.x, 1.0);
    return out;
}
