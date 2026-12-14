// Height refinement below the source data. Run by `refine.rs`, one entry point per pass.
//
// A source raster sampled at spacing s lacks the relief between s and the output spacing, and
// its interpolation also misses part of the relief at 1-4 s. The refiner adds statistical
// detail whose local amplitude is predicted from the source itself:
//
//   D = P[ C * rho * P[ N_H * exp(sigma * g) ] / rms ]
//
// - rho: local rms of the source's finest resolved octave (a high-pass of the source samples).
// - N_H: gradient noise octaves at power-of-two wavelengths from 4 s down to twice the output
//   spacing, amplitude proportional to wavelength^H.
// - g: unit-variance noise near the source spacing. exp(sigma g) concentrates the detail in
//   patches, as real relief is concentrated in outcrops and breaks.
// - P: removes what the source already holds, by subtracting the Catmull-Rom interpolation of
//   the field's own block means over each source cell. The block mean of D is then about zero,
//   so the refined surface averages back to the source.
//
// Noise is evaluated at body-fixed positions on the reference sphere, on integer lattices.
// The measurements behind C, H and sigma are in this lab's README.

import material::noise::{material_hash3i};

// Field order matches `Params` in refine.rs. 96 bytes.
struct Params {
    // Body-fixed origin of the raster as an integer multiple of LATTICE_M, plus a remainder.
    origin_cell: vec4i,
    // xyz: remainder in metres. w: sphere radius in metres.
    origin_frac: vec4f,
    // sin and cos of the origin latitude, then of the origin longitude.
    frame: vec4f,
    // Offsets of output pixel (0, 0)'s outer corner from the origin, west and north, in
    // radians; then the output pixel size in longitude and latitude, in radians.
    offsets: vec4f,
    // Source width and height, output pixels per source pixel, seed.
    dims: vec4u,
    // C, H, sigma, and the rms used by the current pass (see each entry point).
    shape: vec4f,
    // Shortest and longest noise wavelength exponents (metres = 2^j), intermittency exponent.
    octaves: vec4i,
}
var<immediate> params: Params;

@group(1) @binding(0) var<storage, read> a: array<f32>;
@group(1) @binding(1) var<storage, read> b: array<f32>;
@group(1) @binding(2) var<storage, read_write> dst: array<f32>;

// Noise lattices are anchored to multiples of this many metres. 2^12; octaves up to 4096 m.
const LATTICE_LOG2: i32 = 12;

fn src_w() -> u32 { return params.dims.x; }
fn src_h() -> u32 { return params.dims.y; }
fn factor() -> u32 { return params.dims.z; }
fn out_w() -> u32 { return params.dims.x * params.dims.z; }
fn out_h() -> u32 { return params.dims.y * params.dims.z; }

// ---- Noise ----

// Dot product of d with one of the 12 cube edge directions (16 cases, four repeated), as in
// Perlin's improved noise. The top hash bits choose it.
fn corner(c: vec3i, o: vec3i, f: vec3f, seed: u32) -> f32 {
    let q = c + o;
    let k = material_hash3i(q.x, q.y, q.z, seed) >> 28u;
    let d = f - vec3f(o);
    let u = select(d.y, d.x, k < 8u);
    let v = select(select(d.z, d.x, k == 12u || k == 14u), d.y, k < 4u);
    return select(u, -u, (k & 1u) != 0u) + select(v, -v, (k & 2u) != 0u);
}

// Gradient noise with a quintic fade, so heights built from it are twice differentiable.
// Zero at lattice points, roughly in [-1, 1].
fn gradient_noise(c: vec3i, f: vec3f, seed: u32) -> f32 {
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let x00 = mix(corner(c, vec3i(0, 0, 0), f, seed), corner(c, vec3i(1, 0, 0), f, seed), u.x);
    let x10 = mix(corner(c, vec3i(0, 1, 0), f, seed), corner(c, vec3i(1, 1, 0), f, seed), u.x);
    let x01 = mix(corner(c, vec3i(0, 0, 1), f, seed), corner(c, vec3i(1, 0, 1), f, seed), u.x);
    let x11 = mix(corner(c, vec3i(0, 1, 1), f, seed), corner(c, vec3i(1, 1, 1), f, seed), u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

// One octave of wavelength 2^j metres at body-fixed offset `o` from the lattice-aligned
// origin cell. Each octave is shifted by a fraction of its own lattice so the octaves' zeros
// do not line up on the multiples of the longest wavelength.
fn octave(cell: vec3i, o: vec3f, j: i32, seed: u32) -> f32 {
    let wavelength = exp2(f32(j));
    let h = material_hash3i(j, 7, 13, seed);
    let shift = vec3f(f32(h & 1023u), f32((h >> 10u) & 1023u), f32((h >> 20u) & 1023u)) / 1024.0;
    let q = o / wavelength + shift;
    let base = floor(q);
    let lattice = cell * (1 << u32(LATTICE_LOG2 - j)) + vec3i(base);
    return gradient_noise(lattice, q - base, seed ^ u32(j * 0x9e37));
}

// ---- Positions ----

// Body-fixed offset in metres of output pixel (i, j) from the raster origin, on the sphere.
// Differences of sines and cosines are formed without cancellation, so the offset keeps its
// relative precision however large the body is.
fn body_offset(i: u32, j: u32) -> vec3f {
    let dl = params.offsets.x + (f32(i) + 0.5) * params.offsets.z;
    let dp = params.offsets.y - (f32(j) + 0.5) * params.offsets.w;
    let sp0 = params.frame.x;
    let cp0 = params.frame.y;
    let sl0 = params.frame.z;
    let cl0 = params.frame.w;
    let h_p = sin(0.5 * dp);
    let h_l = sin(0.5 * dl);
    // cos(p) - cos(p0), sin(p) - sin(p0), and the same for longitude.
    let dcp = -2.0 * cp0 * h_p * h_p - sp0 * sin(dp);
    let dsp = -2.0 * sp0 * h_p * h_p + cp0 * sin(dp);
    let dcl = -2.0 * cl0 * h_l * h_l - sl0 * sin(dl);
    let dsl = -2.0 * sl0 * h_l * h_l + cl0 * sin(dl);
    let delta = vec3f(dcp * (cl0 + dcl) + cp0 * dcl, dcp * (sl0 + dsl) + cp0 * dsl, dsp);
    return params.origin_frac.w * delta + params.origin_frac.xyz;
}

// Sum of octaves j0..=j1, each weighted by (wavelength / longest)^h.
fn fractal(i: u32, j: u32, j0: i32, j1: i32, h: f32, seed: u32) -> f32 {
    let o = body_offset(i, j);
    let cell = params.origin_cell.xyz;
    var sum = 0.0;
    for (var k = j0; k <= j1; k++) {
        sum += exp2(h * f32(k - j1)) * octave(cell, o, k, seed);
    }
    return sum;
}

// ---- Source-grid helpers ----

fn src_at(buf_is_a: bool, x: i32, y: i32) -> f32 {
    let cx = u32(clamp(x, 0, i32(src_w()) - 1));
    let cy = u32(clamp(y, 0, i32(src_h()) - 1));
    if buf_is_a { return a[cy * src_w() + cx]; }
    return b[cy * src_w() + cx];
}

fn catmull_rom(t: f32) -> vec4f {
    return vec4f(
        ((-t + 2.0) * t - 1.0) * t * 0.5,
        ((3.0 * t - 5.0) * t * t + 2.0) * 0.5,
        ((-3.0 * t + 4.0) * t + 1.0) * t * 0.5,
        (t - 1.0) * t * t * 0.5,
    );
}

// Catmull-Rom interpolation of a source-grid field in `b` at output pixel (i, j). Source
// samples sit at the centres of their n x n output blocks; edge stencils are clamped.
fn interpolate_b(i: u32, j: u32) -> f32 {
    let n = f32(factor());
    let u = (f32(i) + 0.5) / n - 0.5;
    let v = (f32(j) + 0.5) / n - 0.5;
    let x0 = i32(floor(u));
    let y0 = i32(floor(v));
    let wx = catmull_rom(u - f32(x0));
    let wy = catmull_rom(v - f32(y0));
    var sum = 0.0;
    for (var r = 0; r < 4; r++) {
        let row = wx.x * src_at(false, x0 - 1, y0 - 1 + r) + wx.y * src_at(false, x0, y0 - 1 + r)
            + wx.z * src_at(false, x0 + 1, y0 - 1 + r) + wx.w * src_at(false, x0 + 2, y0 - 1 + r);
        sum += wy[r] * row;
    }
    return sum;
}

fn gaussian(d2: f32, sigma: f32) -> f32 {
    return exp(-0.5 * d2 / (sigma * sigma));
}

// ---- Passes on the source grid ----

// a = source heights. dst = the source minus its Gaussian blur of one sample: the finest
// octave the source resolves.
@compute @workgroup_size(16, 16)
fn rough_highpass(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= src_w() || id.y >= src_h() { return; }
    var sum = 0.0;
    var weight = 0.0;
    for (var y = -3; y <= 3; y++) {
        for (var x = -3; x <= 3; x++) {
            let w = gaussian(f32(x * x + y * y), 1.0);
            sum += w * src_at(true, i32(id.x) + x, i32(id.y) + y);
            weight += w;
        }
    }
    dst[id.y * src_w() + id.x] = src_at(true, i32(id.x), i32(id.y)) - sum / weight;
}

// a = high-pass. dst = rho, its rms in a Gaussian window of four samples.
@compute @workgroup_size(16, 16)
fn rough_window(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= src_w() || id.y >= src_h() { return; }
    var sum = 0.0;
    var weight = 0.0;
    for (var y = -12; y <= 12; y++) {
        for (var x = -12; x <= 12; x++) {
            let w = gaussian(f32(x * x + y * y), 4.0);
            let v = src_at(true, i32(id.x) + x, i32(id.y) + y);
            sum += w * v * v;
            weight += w;
        }
    }
    dst[id.y * src_w() + id.x] = sqrt(sum / weight);
}

// a = an output-grid field. dst = its mean over each source cell's n x n block.
@compute @workgroup_size(16, 16)
fn block_mean(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= src_w() || id.y >= src_h() { return; }
    let n = factor();
    var sum = 0.0;
    for (var y = 0u; y < n; y++) {
        for (var x = 0u; x < n; x++) {
            sum += a[(id.y * n + y) * out_w() + id.x * n + x];
        }
    }
    dst[id.y * src_w() + id.x] = sum / f32(n * n);
}

// ---- Passes on the output grid ----

// dst = g before normalisation: two octaves at the longest wavelength and half of it.
@compute @workgroup_size(16, 16)
fn noise_patches(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= out_w() || id.y >= out_h() { return; }
    let j1 = params.octaves.y;
    dst[id.y * out_w() + id.x] = fractal(id.x, id.y, j1 - 1, j1, 0.0, params.dims.w ^ 0x51ed27u);
}

// a = g before normalisation, shape.w = its rms. dst = N_H * exp(sigma * g).
@compute @workgroup_size(16, 16)
fn noise_detail(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= out_w() || id.y >= out_h() { return; }
    let k = id.y * out_w() + id.x;
    let n = fractal(id.x, id.y, params.octaves.x, params.octaves.y, params.shape.y, params.dims.w);
    dst[k] = n * exp(params.shape.z * a[k] / params.shape.w);
}

// a = a field, b = its block means. dst = the field minus their interpolation.
@compute @workgroup_size(16, 16)
fn remove_resolved(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= out_w() || id.y >= out_h() { return; }
    let k = id.y * out_w() + id.x;
    dst[k] = a[k] - interpolate_b(id.x, id.y);
}

// a = projected detail, b = rho, shape.w = the projected detail's rms. dst = C rho a / rms.
@compute @workgroup_size(16, 16)
fn scale_detail(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= out_w() || id.y >= out_h() { return; }
    let k = id.y * out_w() + id.x;
    dst[k] = params.shape.x * interpolate_b(id.x, id.y) * a[k] / params.shape.w;
}

// a = final detail (or zeros), b = source heights. dst = interpolated source plus detail.
@compute @workgroup_size(16, 16)
fn compose(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= out_w() || id.y >= out_h() { return; }
    let k = id.y * out_w() + id.x;
    dst[k] = interpolate_b(id.x, id.y) + a[k];
}

// b = source heights. dst = their interpolation alone, for comparison.
@compute @workgroup_size(16, 16)
fn interpolate(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= out_w() || id.y >= out_h() { return; }
    dst[id.y * out_w() + id.x] = interpolate_b(id.x, id.y);
}
