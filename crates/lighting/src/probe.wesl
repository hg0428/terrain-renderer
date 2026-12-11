// Environment probe baking (decision 0010 §3): a source radiance cube is resampled into
// lighting's capture cube, its mip chain is built, then it is prefiltered into one cube of the
// probe array (mip m for OpenPBR roughness m / (mips − 1)) and projected to band-2 spherical
// harmonics. Compute only; each entry point has its own pass set at group 1. Mirrored in Rust by
// `lighting::environment` (directions, SH basis, solid angles) for the tests.
import gpu::{pass_cube_sample_level};

const PI: f32 = 3.14159265358979;

struct Params {
    sampler: u32,   // bindless table sampler (trilinear, clamp)
    lod: f32,       // measure, resample: source lod
    roughness: f32, // prefilter: OpenPBR roughness of the target mip
    samples: u32,   // prefilter: GGX samples
    source_size: f32, // measure, prefilter: capture mip-0 size (texels)
    slot: u32,      // measure, resample, project: environment slot
    _pad0: u32,
    _pad1: u32,
}

var<immediate> params: Params;

// Unit direction through texel centre `uv` (0..1, v down) of cube face `face` (+x −x +y −y +z −z),
// the convention of every wgpu backend.
fn cube_direction(face: u32, uv: vec2f) -> vec3f {
    let s = uv.x * 2.0 - 1.0;
    let t = uv.y * 2.0 - 1.0;
    var d: vec3f;
    switch face {
        case 0u: { d = vec3f(1.0, -t, -s); }
        case 1u: { d = vec3f(-1.0, -t, s); }
        case 2u: { d = vec3f(s, 1.0, t); }
        case 3u: { d = vec3f(s, -1.0, -t); }
        case 4u: { d = vec3f(s, -t, 1.0); }
        default: { d = vec3f(-s, -t, -1.0); }
    }
    return normalize(d);
}

// Where an environment's bake record lives in lighting's environments buffer, in u32s: after 16
// slots of 16 u32 and 16 × 9 SH vec4s. Its x is the brightest resampled channel's f32 bits.
const BAKE_RECORDS: u32 = 16u * 16u + 16u * 9u * 4u;

// Probes and the capture hold radiance × probe_scale(max): a power of two (exact) that puts the
// brightest texel near 16384, inside f16's range (max 65504; normal down to 6e-5) whether the
// sky is a sunlit HDRI or starlight. Mirrored in `lights.wesl` and `lighting::environment`.
fn probe_scale(max_bits: u32) -> f32 {
    let m = bitcast<f32>(max_bits);
    if max_bits == 0u || (max_bits & 0x7f800000u) == 0x7f800000u { return 1.0; }
    return exp2(clamp(floor(log2(16384.0 / m)), -64.0, 64.0));
}

// Non-negative and finite (NaN and inf become 0), by bits: fast-math may fold `x != x` away.
fn finite_radiance(c: vec3f) -> vec3f {
    var out = vec3f(0.0);
    for (var i = 0; i < 3; i++) {
        let bits = bitcast<u32>(c[i]);
        if (bits & 0x7f800000u) != 0x7f800000u { out[i] = max(c[i], 0.0); }
    }
    return out;
}

fn resample_value(src: texture_cube<f32>, face: u32, xy: vec2u, size: vec2u) -> vec3f {
    let dir = cube_direction(face, (vec2f(xy) + 0.5) / vec2f(size));
    return finite_radiance(pass_cube_sample_level(src, params.sampler, dir, params.lod).rgb);
}

// ---- measure: the brightest channel the resample will store ----
@group(1) @binding(0) var measure_src: texture_cube<f32>;
@group(1) @binding(1) var<storage, read_write> measure_out: array<atomic<u32>>; // environments

@compute @workgroup_size(8, 8, 1)
fn measure(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2u(u32(params.source_size));
    if id.x >= size.x || id.y >= size.y { return; }
    let c = resample_value(measure_src, id.z, id.xy, size);
    // Non-negative f32 bits order like the values.
    atomicMax(&measure_out[BAKE_RECORDS + params.slot * 4u], bitcast<u32>(max(c.r, max(c.g, c.b))));
}

// Sources that can't be filtered (`Rgba32Float`: an HDRI holding the sun) are read as a 2D array
// of faces with textureLoad: bilinear inside the face, clamped at its edges, from mip `lod`.
fn load_bilinear(src: texture_2d_array<f32>, face: u32, uv: vec2f, lod: u32) -> vec3f {
    let size = vec2i(textureDimensions(src, lod));
    let p = uv * vec2f(size) - 0.5;
    let i = vec2i(floor(p));
    let f = p - floor(p);
    let hi = size - 1;
    let t00 = finite_radiance(textureLoad(src, clamp(i, vec2i(0), hi), face, lod).rgb);
    let t10 = finite_radiance(textureLoad(src, clamp(i + vec2i(1, 0), vec2i(0), hi), face, lod).rgb);
    let t01 = finite_radiance(textureLoad(src, clamp(i + vec2i(0, 1), vec2i(0), hi), face, lod).rgb);
    let t11 = finite_radiance(textureLoad(src, clamp(i + vec2i(1, 1), vec2i(0), hi), face, lod).rgb);
    return mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y);
}

@group(1) @binding(0) var measure_load_src: texture_2d_array<f32>;

@compute @workgroup_size(8, 8, 1)
fn measure_load(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2u(u32(params.source_size));
    if id.x >= size.x || id.y >= size.y { return; }
    let c = load_bilinear(measure_load_src, id.z, (vec2f(id.xy) + 0.5) / vec2f(size), u32(params.lod));
    atomicMax(&measure_out[BAKE_RECORDS + params.slot * 4u], bitcast<u32>(max(c.r, max(c.g, c.b))));
}

@group(1) @binding(0) var resample_load_src: texture_2d_array<f32>;

@compute @workgroup_size(8, 8, 1)
fn resample_load(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(resample_dst);
    if id.x >= size.x || id.y >= size.y { return; }
    let scale = probe_scale(resample_env[BAKE_RECORDS + params.slot * 4u]);
    let c = load_bilinear(resample_load_src, id.z, (vec2f(id.xy) + 0.5) / vec2f(size), u32(params.lod)) * scale;
    textureStore(resample_dst, id.xy, id.z, vec4f(min(c, vec3f(65504.0)), 1.0));
}

// ---- resample: source cube → capture mip 0, scaled ----
@group(1) @binding(0) var resample_src: texture_cube<f32>;
@group(1) @binding(1) var resample_dst: texture_storage_2d_array<rgba16float, write>;
@group(1) @binding(2) var<storage, read> resample_env: array<u32>; // environments

@compute @workgroup_size(8, 8, 1)
fn resample(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(resample_dst);
    if id.x >= size.x || id.y >= size.y { return; }
    let scale = probe_scale(resample_env[BAKE_RECORDS + params.slot * 4u]);
    let c = resample_value(resample_src, id.z, id.xy, size) * scale;
    textureStore(resample_dst, id.xy, id.z, vec4f(min(c, vec3f(65504.0)), 1.0));
}

// ---- downsample: capture mip k−1 → mip k, a 2×2 box per face ----
@group(1) @binding(0) var down_src: texture_2d_array<f32>;
@group(1) @binding(1) var down_dst: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn downsample(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(down_dst);
    if id.x >= size.x || id.y >= size.y { return; }
    let p = vec2i(id.xy) * 2;
    let f = i32(id.z);
    let c = textureLoad(down_src, p, f, 0) + textureLoad(down_src, p + vec2i(1, 0), f, 0)
          + textureLoad(down_src, p + vec2i(0, 1), f, 0) + textureLoad(down_src, p + vec2i(1, 1), f, 0);
    textureStore(down_dst, id.xy, id.z, c * 0.25);
}

// ---- prefilter: capture → one mip of one probe cube ----
@group(1) @binding(0) var pre_src: texture_cube<f32>;
@group(1) @binding(1) var pre_dst: texture_storage_2d_array<rgba16float, write>;

fn radical_inverse(i: u32) -> f32 {
    return f32(reverseBits(i)) * 2.3283064365386963e-10;
}

// GGX prefiltered radiance with n = v = r (the split-sum assumption), by filtered importance
// sampling (Křivánek and Colbert 2008): each sample reads the mip whose texels cover the solid
// angle the sample stands for, so few samples give a smooth result.
@compute @workgroup_size(8, 8, 1)
fn prefilter(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(pre_dst);
    if id.x >= size.x || id.y >= size.y { return; }
    let n = cube_direction(id.z, (vec2f(id.xy) + 0.5) / vec2f(size));
    let r = params.roughness;
    if r <= 0.0 {
        // Mirror: the capture at this mip's footprint.
        let lod = log2(params.source_size / f32(size.x));
        textureStore(pre_dst, id.xy, id.z, vec4f(pass_cube_sample_level(pre_src, params.sampler, n, lod).rgb, 1.0));
        return;
    }
    let alpha = r * r;
    let a2 = alpha * alpha;
    let up = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(n.z) > 0.999);
    let tx = normalize(cross(up, n));
    let ty = cross(n, tx);
    let texel_solid_angle = 4.0 * PI / (6.0 * params.source_size * params.source_size);
    var sum = vec3f(0.0);
    var weight = 0.0;
    for (var i = 0u; i < params.samples; i++) {
        let xi = vec2f((f32(i) + 0.5) / f32(params.samples), radical_inverse(i));
        let phi = 2.0 * PI * xi.y;
        let cos_t = sqrt((1.0 - xi.x) / (1.0 + (a2 - 1.0) * xi.x));
        let sin_t = sqrt(1.0 - cos_t * cos_t);
        let h = tx * (sin_t * cos(phi)) + ty * (sin_t * sin(phi)) + n * cos_t;
        let l = 2.0 * dot(n, h) * h - n;
        let n_dot_l = dot(n, l);
        if n_dot_l <= 0.0 { continue; }
        let d_denom = cos_t * cos_t * (a2 - 1.0) + 1.0;
        let d = a2 / (PI * d_denom * d_denom);
        let pdf = d * 0.25; // D·(n·h) / (4 v·h) with v = n
        let sample_solid_angle = 1.0 / (f32(params.samples) * pdf);
        let lod = max(0.5 * log2(sample_solid_angle / texel_solid_angle) + 1.0, 0.0);
        sum += pass_cube_sample_level(pre_src, params.sampler, l, lod).rgb * n_dot_l;
        weight += n_dot_l;
    }
    textureStore(pre_dst, id.xy, id.z, vec4f(sum / max(weight, 1e-6), 1.0));
}

// ---- project: one capture mip → band-2 SH of the environment slot ----
@group(1) @binding(0) var sh_src: texture_2d_array<f32>;
@group(1) @binding(1) var<storage, read_write> sh_out: array<vec4f>; // lighting's environments buffer

const SH_THREADS: u32 = 64u;
var<workgroup> partial: array<array<vec3f, 9>, 64>;

fn sh_basis(d: vec3f) -> array<f32, 9> {
    return array<f32, 9>(
        0.282094792,
        0.488602512 * d.y, 0.488602512 * d.z, 0.488602512 * d.x,
        1.092548431 * d.x * d.y, 1.092548431 * d.y * d.z, 0.315391565 * (3.0 * d.z * d.z - 1.0),
        1.092548431 * d.x * d.z, 0.546274215 * (d.x * d.x - d.y * d.y));
}

// Solid angle of the cube-face square from the origin to (x, y) on a face at distance 1.
fn area_element(x: f32, y: f32) -> f32 {
    return atan2(x * y, sqrt(x * x + y * y + 1.0));
}

@compute @workgroup_size(64, 1, 1)
fn project(@builtin(local_invocation_index) t: u32) {
    let size = textureDimensions(sh_src).x;
    let count = size * size * 6u;
    var acc: array<vec3f, 9>;
    for (var k = 0u; k < 9u; k++) { acc[k] = vec3f(0.0); }
    for (var i = t; i < count; i += SH_THREADS) {
        let face = i / (size * size);
        let p = i % (size * size);
        let xy = vec2u(p % size, p / size);
        let uv = (vec2f(xy) + 0.5) / f32(size);
        let inv = 1.0 / f32(size);
        let x0 = f32(xy.x) * 2.0 * inv - 1.0;
        let y0 = f32(xy.y) * 2.0 * inv - 1.0;
        let x1 = x0 + 2.0 * inv;
        let y1 = y0 + 2.0 * inv;
        let dw = area_element(x0, y0) - area_element(x0, y1) - area_element(x1, y0) + area_element(x1, y1);
        let c = textureLoad(sh_src, vec2i(xy), i32(face), 0).rgb * dw;
        let y = sh_basis(cube_direction(face, uv));
        for (var k = 0u; k < 9u; k++) { acc[k] += c * y[k]; }
    }
    partial[t] = acc;
    workgroupBarrier();
    var stride = SH_THREADS / 2u;
    loop {
        if stride == 0u { break; }
        if t < stride {
            for (var k = 0u; k < 9u; k++) { partial[t][k] += partial[t + stride][k]; }
        }
        workgroupBarrier();
        stride /= 2u;
    }
    if t < 9u {
        // The SH region follows 16 slots of 4 vec4f each; the capture is scaled (probe_scale),
        // the SH is absolute.
        let scale = probe_scale(bitcast<u32>(sh_out[BAKE_RECORDS / 4u + params.slot].x));
        sh_out[16u * 4u + params.slot * 9u + t] = vec4f(partial[0][t] / scale, 0.0);
    }
}
