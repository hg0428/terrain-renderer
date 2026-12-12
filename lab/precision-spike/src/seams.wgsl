// A comparison packet, not a proposed vertex layout. Each candidate receives
// independently encoded inputs from its own patch, including its own origin.
struct Address { cell: u32, u: f32, v: f32, height: f32 }
struct Cell {
    center: GpuPos,
    pad: vec2u,
    radial: vec4f,
    du: vec4f,
    dv: vec4f,
    duu: vec4f,
    duv: vec4f,
    dvv: vec4f,
    band_steps: vec4i,
}
@group(1) @binding(1) var<storage, read> cells: array<Cell>;

fn grid_position(a: Address, split: bool) -> Fixed3 {
    let c = cells[a.cell];
    let delta = a.u * (c.du.xyz + a.u * c.duu.xyz + a.v * c.duv.xyz)
              + a.v * (c.dv.xyz + a.v * c.dvv.xyz);
    if split {
        // Remove the large part of the radial displacement before doing the
        // addition in f32. Keep the change of direction over the entire rise.
        let bands = round(a.height / 1024.0);
        let remainder = a.height - 1024.0 * bands;
        let small = delta + (remainder * c.radial.xyz + (a.height / 6371000.0) * delta);
        let local = i32(bands) * c.band_steps.xyz + vec3i(round(small / (4.0 * PRECISION_RESOLUTION)));
        return fixed3_add_local(gpu_pos(c.center), local, 2u);
    }
    let rise = a.height * (c.radial.xyz + delta / 6371000.0);
    // Two extra low bits of range cover offsets up to 16 km in this lab.
    let steps = vec3i(round((delta + rise) / (4.0 * PRECISION_RESOLUTION)));
    return fixed3_add_local(gpu_pos(c.center), steps, 2u);
}

struct Sample {
    reference: GpuPos,
    origin: GpuPos,
    camera: GpuPos,
    page_height: GpuPos,
    mm_height: GpuPos,
    pad: vec2u,
    local: vec4i,
    offset: vec4f,
    address: Address,
}
@group(1) @binding(0) var<storage, read> samples: array<Sample>;

fn relative(s: Sample, mode: u32) -> vec3f {
    let camera = gpu_pos(s.camera);
    let anchor = gpu_pos(s.origin);
    switch mode {
        case 1u: { return fixed3_sub(anchor, camera) + s.offset.xyz; }
        case 2u: {
            return fixed3_sub(fixed3_add_local(anchor, s.local.xyz, u32(s.local.w)), camera);
        }
        case 3u: {
            if s.local.w == 0 {
                return fixed3_sub(fixed3_add_local(anchor, s.local.xyz, 0u), camera);
            }
        }
        case 4u: { return fixed3_sub(gpu_pos(s.page_height), camera); }
        case 5u: { return fixed3_sub(gpu_pos(s.mm_height), camera); }
        case 6u, 7u: { return fixed3_sub(grid_position(s.address, mode == 7u), camera); }
        default: {}
    }
    return fixed3_sub(gpu_pos(s.reference), camera);
}

@group(1) @binding(2) var<storage, read_write> positions: array<vec4f>;
@compute @workgroup_size(64)
fn compare(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&samples) { return; }
    for (var i = 0u; i < 8u; i++) {
        positions[id.x * 8u + i] = vec4f(relative(samples[id.x], i), 1.0);
    }
}

struct Params { mode: u32, pan: f32, width: f32, height: f32 }
var<immediate> params: Params;
struct Raster {
    @builtin(position) @invariant clip: vec4f,
    @location(0) p: vec3f,
}
@vertex fn snow_vs(@builtin(vertex_index) i: u32) -> Raster {
    let p = relative(samples[i], params.mode);
    // Orthographic view of the +X face. +Y runs across the seam and +Z along it.
    return Raster(vec4f((p.y - params.pan) / params.width, p.z / params.height, 0.5, 1.0), p);
}
@fragment fn snow_fs(v: Raster) -> @location(0) vec4f {
    // A grazing directional light exaggerates any error in the reconstructed slope.
    let n = normalize(cross(dpdy(v.p), dpdx(v.p)));
    let light = normalize(vec3f(0.05241, -0.96, 0.28));
    let l = clamp(0.17 + 6.0 * dot(n, light), 0.0, 1.0);
    return vec4f(vec3f(0.10, 0.17, 0.27) + vec3f(0.9, 0.82, 0.73) * l, 1.0);
}
