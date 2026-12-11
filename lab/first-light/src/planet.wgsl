// First light: planet surface. Lab shader, no quality bar.
//
// Render space: world-aligned axes with the camera at the origin. Positions arrive exact
// (decision 0004): each chunk origin is a GpuPos and each vertex an i32 offset from it, and the
// vertex shader converts them to render space with the view's FrameView. No shader sees an
// absolute coordinate as a float.
//
// Compiled through `gpu`, which prepends its prelude (group 0: bindless tables, unused here),
// with the `precision` WGSL library appended (GpuPos, FrameView, fixed3_*, frame_*).

struct View {
    view_proj: mat4x4<f32>,
    // xyz: direction to the sun (render-space axes = body-fixed axes); w: exposure scale.
    sun: vec4<f32>,
    // x: vertical exaggeration, y: radius (m), z: sun illuminance scale, w: ambient.
    params: vec4<f32>,
    // x: view index.
    index: vec4<u32>,
    // The camera in the planet's frame (the world frame: the lab planet doesn't rotate).
    frame: FrameView,
};

struct Chunk {
    origin: GpuPos,
    // Vertex offsets are in local units of 2^shift fixed-point steps.
    shift: u32,
    pad: u32,
};

// One entry per view in the frame; the draw's immediate says which.
@group(1) @binding(0) var<storage, read> views: array<View>;
@group(1) @binding(1) var<storage, read> chunks: array<Chunk>;

struct Draw { view: u32 };
var<immediate> draw: Draw;

struct VertexIn {
    // Exact sea-level position: offset from the chunk origin in local units.
    @location(0) local: vec3<i32>,
    @location(1) height: f32,
    @location(2) dir: vec3<f32>,
    @location(3) chunk: u32,
    @location(4) grad: vec3<f32>,
    // Metres to drop this vertex: > 0 only for skirt vertices under chunk edges.
    @location(5) skirt: f32,
};

struct VertexOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) dir: vec3<f32>,
    @location(1) height: f32,
    @location(2) grad: vec3<f32>,
    @location(3) pos_rs: vec3<f32>,
};

// Exact: the chunk origin plus the integer offset, converted to render space once.
@vertex
fn vs_main(v: VertexIn) -> VertexOut {
    let view = views[draw.view];
    let chunk = chunks[v.chunk];
    let sea = frame_to_render(view.frame, fixed3_add_local(gpu_pos(chunk.origin), v.local, chunk.shift));
    return finish(view, v, sea);
}

// Pre-F2, for comparison (`first-light cracks`): the chunk origin in render space plus an f32
// offset. Each chunk rounds its own sum, so shared edges can disagree.
// Its f32 offsets are a separate vertex stream (slot 1), bound only by this pipeline.
@vertex
fn vs_legacy(v: VertexIn, @location(6) local_f32: vec3<f32>) -> VertexOut {
    let view = views[draw.view];
    let chunk = chunks[v.chunk];
    let origin = fixed3_sub(gpu_pos(chunk.origin), frame_origin(view.frame));
    let sea = frame_dir_to_render(view.frame, origin + local_f32);
    return finish(view, v, sea);
}

fn finish(view: View, v: VertexIn, sea: vec3<f32>) -> VertexOut {
    let exag = view.params.x;
    // Ocean vertices sit at sea level; land is lifted by its (exaggerated) height.
    let lift = max(v.height, 0.0) * exag;
    let pos = sea + frame_dir_to_render(view.frame, v.dir) * (lift - v.skirt);
    var out: VertexOut;
    out.clip = view.view_proj * vec4<f32>(pos, 1.0);
    out.dir = v.dir;
    out.height = v.height;
    out.grad = v.grad;
    out.pos_rs = pos;
    return out;
}

// Placeholder land colours by elevation, latitude and slope. Real materials come later
// (docs/design/materials.md); this only makes the simulator's elevation readable. Albedos are
// roughly Earth-like (vegetation ~0.05-0.1, dry ground ~0.2-0.3, fresh snow ~0.8).
fn land_albedo(h: f32, lat_sin: f32, slope: f32) -> vec3<f32> {
    let lowland = vec3<f32>(0.05, 0.09, 0.03);
    let plateau = vec3<f32>(0.11, 0.12, 0.06);
    let upland = vec3<f32>(0.20, 0.16, 0.10);
    let rock = vec3<f32>(0.24, 0.22, 0.20);
    let snow = vec3<f32>(0.80, 0.82, 0.86);
    var c = mix(lowland, plateau, smoothstep(200.0, 1000.0, h));
    c = mix(c, upland, smoothstep(1600.0, 2800.0, h));
    c = mix(c, rock, smoothstep(2800.0, 4500.0, h));
    c = mix(c, rock, smoothstep(0.25, 0.6, slope));
    let snow_line = 5200.0 - 4500.0 * smoothstep(0.55, 0.95, abs(lat_sin));
    c = mix(c, snow, smoothstep(snow_line - 300.0, snow_line + 300.0, h) * (1.0 - smoothstep(0.6, 0.9, slope)));
    return c;
}

fn ocean_albedo(depth: f32) -> vec3<f32> {
    let shallow = vec3<f32>(0.03, 0.10, 0.13);
    let deep = vec3<f32>(0.004, 0.018, 0.055);
    return mix(shallow, deep, smoothstep(0.0, 3000.0, depth));
}

// ACES fitted curve (Narkowicz 2015), lab only.
fn tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(i: VertexOut) -> @location(0) vec4<f32> {
    let view = views[draw.view];
    let exag = view.params.x;
    let up = normalize(i.dir);
    let l = normalize(view.sun.xyz);
    let v = normalize(-i.pos_rs);

    var n: vec3<f32>;
    var albedo: vec3<f32>;
    var specular = vec3<f32>(0.0);
    let ocean = i.height < 0.0;
    if (ocean) {
        n = up;
        albedo = ocean_albedo(-i.height);
    } else {
        n = normalize(up - i.grad * exag);
        let slope = 1.0 - dot(n, up);
        albedo = land_albedo(i.height, up.z, slope * 4.0);
    }

    // Soft terminator from the planet's own curvature (no atmosphere yet).
    let daylight = smoothstep(-0.03, 0.08, dot(up, l));
    let ndl = max(dot(n, l), 0.0);
    if (ocean) {
        let h = normalize(l + v);
        let fresnel = 0.02 + 0.98 * pow(1.0 - max(dot(n, v), 0.0), 5.0);
        specular = vec3<f32>(pow(max(dot(n, h), 0.0), 400.0) * fresnel * 40.0);
    }
    let sun = view.params.z * daylight;
    let lit = albedo * (ndl * sun + view.params.w) + specular * sun * ndl;
    return vec4<f32>(tonemap(lit * view.sun.w), 1.0);
}
