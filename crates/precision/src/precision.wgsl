// precision: exact positions on the GPU (decision 0004).
//
// Append this library after your own source: WGSL declarations are order-independent, and the
// line numbers of errors in your code stay yours. Rust mirrors of every function live in the
// `precision` crate; `tools/conformance` tests that they agree.
//
// A position is a 64-bit two's-complement fixed-point number per axis, in steps of
// PRECISION_RESOLUTION metres, split into an i32 high word (whole units of PRECISION_UNIT) and a
// u32 low word. All wrapping arithmetic is done in u32, where it is defined on every backend.

// Keep in step with UNIT_LOG2 in crates/precision/src/pos.rs (a unit test checks).
const PRECISION_UNIT_LOG2: i32 = 13;
const PRECISION_FRACTION_BITS: i32 = 19;                // -RESOLUTION_LOG2
const PRECISION_UNIT: f32 = 8192.0;                     // metres per high-word step
const PRECISION_RESOLUTION: f32 = 1.9073486328125e-6;   // metres per step (2^-19)

// Storage layout of one position: 24 bytes, align 4, same as the Rust `GpuPos`.
struct GpuPos {
    hx: i32, hy: i32, hz: i32,
    lx: u32, ly: u32, lz: u32,
}

// Working form of a position.
struct Fixed3 {
    hi: vec3<i32>,
    lo: vec3<u32>,
}

// One view's origin in one reference frame, same layout as the Rust `FrameView` (80 bytes).
struct FrameView {
    origin_hi: vec3<i32>,
    origin_lo: vec3<u32>,
    axis_x: vec4<f32>,   // the frame's axes in render (world) axes
    axis_y: vec4<f32>,
    axis_z: vec4<f32>,
}

fn gpu_pos(p: GpuPos) -> Fixed3 {
    return Fixed3(vec3<i32>(p.hx, p.hy, p.hz), vec3<u32>(p.lx, p.ly, p.lz));
}

fn frame_origin(f: FrameView) -> Fixed3 {
    return Fixed3(f.origin_hi, f.origin_lo);
}

// a − b in metres: an exact 64-bit difference, converted to f32 once. Under 4096 m on an axis
// the error is at most half an f32 spacing of the result; beyond, within about two spacings.
fn fixed3_sub(a: Fixed3, b: Fixed3) -> vec3<f32> {
    let lo = a.lo - b.lo;
    let borrow = select(vec3<u32>(0u), vec3<u32>(1u), a.lo < b.lo);
    let hi = bitcast<vec3<i32>>(bitcast<vec3<u32>>(a.hi) - bitcast<vec3<u32>>(b.hi) - borrow);
    let near = bitcast<vec3<i32>>(lo);
    let fits = hi == (near >> vec3<u32>(31u));
    let far = vec3<f32>(hi) * PRECISION_UNIT + vec3<f32>(lo) * PRECISION_RESOLUTION;
    return select(far, vec3<f32>(near) * PRECISION_RESOLUTION, fits);
}

// p + local · 2^shift steps, exactly. `local` is an integer offset from a chunk origin in local
// units of 2^shift steps (shift < 32); see GpuPos::local_offset.
fn fixed3_add_local(p: Fixed3, local: vec3<i32>, shift: u32) -> Fixed3 {
    let lo_add = bitcast<vec3<u32>>(local) << vec3<u32>(shift);
    // The high word of the sign-extended product. A shift of 32 would wrap to 0, so shift 0 is
    // handled by its own branch.
    let hi_add = select(local >> vec3<u32>(32u - shift), local >> vec3<u32>(31u), shift == 0u);
    let lo = p.lo + lo_add;
    let carry = select(vec3<u32>(0u), vec3<u32>(1u), lo < lo_add);
    let hi = bitcast<vec3<i32>>(bitcast<vec3<u32>>(p.hi) + bitcast<vec3<u32>>(hi_add) + carry);
    return Fixed3(hi, lo);
}

// The cell of size 2^log2_size metres containing p, per axis, modulo 2^32. Depends on the
// position alone, so it is stable as cameras move. log2_size in [-19, 44].
fn fixed3_cell(p: Fixed3, log2_size: i32) -> vec3<i32> {
    let k = u32(log2_size + PRECISION_FRACTION_BITS);
    if (k >= 32u) {
        return p.hi >> vec3<u32>(k - 32u);
    }
    if (k == 0u) {
        return bitcast<vec3<i32>>(p.lo);
    }
    return bitcast<vec3<i32>>((bitcast<vec3<u32>>(p.hi) << vec3<u32>(32u - k)) | (p.lo >> vec3<u32>(k)));
}

// p modulo 2^log2_period metres, in [0, period] (the top end only by f32 rounding). Stable as
// cameras move: use it for noise, texture coordinates, placement and wind phase. f32 spacing
// grows with the period, so keep periods no larger than the detail needs. log2_period in
// [-19, 44].
fn fixed3_periodic(p: Fixed3, log2_period: i32) -> vec3<f32> {
    let k = u32(log2_period + PRECISION_FRACTION_BITS);
    if (k <= 32u) {
        let mask = select((1u << k) - 1u, 0xffffffffu, k == 32u);
        return vec3<f32>(p.lo & vec3<u32>(mask)) * PRECISION_RESOLUTION;
    }
    let hmask = (1u << (k - 32u)) - 1u;
    return vec3<f32>(bitcast<vec3<u32>>(p.hi) & vec3<u32>(hmask)) * PRECISION_UNIT
        + vec3<f32>(p.lo) * PRECISION_RESOLUTION;
}

// A vector in the frame (direction or small offset) in render axes.
fn frame_dir_to_render(f: FrameView, d: vec3<f32>) -> vec3<f32> {
    return f.axis_x.xyz * d.x + f.axis_y.xyz * d.y + f.axis_z.xyz * d.z;
}

// Render-space position (world-aligned axes, camera at the origin) of p, stored in frame f.
fn frame_to_render(f: FrameView, p: Fixed3) -> vec3<f32> {
    return frame_dir_to_render(f, fixed3_sub(p, frame_origin(f)));
}
