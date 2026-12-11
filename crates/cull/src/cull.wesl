// One GPU culling path (decision 0012): every (item, cull view) pair is tested, and visible
// items land in fixed-capacity per-(output row, batch) lists read by indirect draws. Rows
// 0..view_count are phase-1 (or single-phase) output for the cull views in order; when
// two-phase occlusion is active, rows view_count..+occlusion_count are phase-2 output, one per
// occlusion-enabled camera view. Mirrored in Rust by `cull::gpu` (layouts).
import precision::{GpuPos, FrameView, gpu_pos, frame_to_render};

struct CullItem {
    center: GpuPos,        // in its frame
    radius: f32,           // metres
    frame: u32,            // index into the frame table
    batch: u32,            // which draw
    payload: u32,          // the feature's own index, written to the visible list
    flags: u32,            // ITEM_CASTS_SHADOWS
    slot: u32,             // index within its batch (deterministic compaction keeps this order)
}

const ITEM_CASTS_SHADOWS: u32 = 1u;

// Per (cull view, frame): this frame's and last frame's FrameView, and whether the frame is in
// the view's world at all. The flag says the two FrameViews are bit-identical; motion consumers
// use it for exact zero motion when every other input is unchanged too.
struct FrameEntry {
    current: FrameView,
    previous: FrameView,
    valid: u32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
}

const FRAME_PREVIOUS_EQUALS_CURRENT: u32 = 1u;

struct CullView {
    clip_from_render: mat4x4f,
    previous_clip_from_render: mat4x4f, // raw last-frame matrix, used with FrameEntry.previous
    planes: array<vec4f, 6>, // xyz unit normal (inside positive), w offset; zero normal = skip
    view: u32,             // the camera view whose render space this is (frame table row)
    flags: u32,            // VIEW_SHADOW
    hiz: i32,              // occlusion participant index, or −1
    _pad: u32,
}

const VIEW_SHADOW: u32 = 1u;

// A batch's draw, and where its lists start.
struct Batch {
    index_count: u32,
    first_index: u32,
    base_vertex: i32,
    capacity: u32,         // items in the batch
    base: u32,             // sum of the capacities of earlier batches
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct Params {
    item_count: u32,
    view_count: u32,
    batch_count: u32,
    frame_count: u32,
    total: u32,            // sum of all capacities: each output row's share of the visible list
    flags: u32,            // FLAG_*
    occlusion_count: u32,  // phase-2 rows appended after the cull-view rows (0 when single-phase)
    one_view: u32,         // the cull view when FLAG_ONE_VIEW is set
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
}

const FLAG_FIRST_INSTANCE: u32 = 1u; // draws carry their list's start as first_instance
const FLAG_NO_FRUSTUM: u32 = 2u;     // every valid item passes the frustum test (debugging)
const FLAG_ONE_VIEW: u32 = 4u;       // dispatch covers one occlusion view, named by one_view
const FLAG_BITS_VALID: u32 = 8u;     // visibility bits hold last frame's output (else phase 1 treats all as set)

var<immediate> params: Params;

// ---- reset: every (output row, batch)'s arguments from its template ----
@group(1) @binding(0) var<storage, read> reset_batches: array<Batch>;
@group(1) @binding(1) var<storage, read_write> reset_args: array<u32>; // DrawIndexedIndirect × rows × batches

@compute @workgroup_size(64, 1, 1)
fn reset(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= (params.view_count + params.occlusion_count) * params.batch_count { return; }
    let row = i / params.batch_count;
    let b = reset_batches[i % params.batch_count];
    let o = i * 5u;
    reset_args[o + 0u] = b.index_count;
    reset_args[o + 1u] = 0u;                          // instance_count, counted by the cull
    reset_args[o + 2u] = b.first_index;
    reset_args[o + 3u] = bitcast<u32>(b.base_vertex);
    // first_instance: the list's start, or 0 where the device ignores it (the vertex shader
    // then adds the start itself).
    reset_args[o + 4u] = select(0u, row * params.total + b.base, (params.flags & FLAG_FIRST_INSTANCE) != 0u);
}

// ---- cull: one thread per (item, cull view) ----
@group(1) @binding(0) var<storage, read> items: array<CullItem>;
@group(1) @binding(1) var<storage, read> frames: array<FrameEntry>;   // cull views × frames
@group(1) @binding(2) var<storage, read> views: array<CullView>;
@group(1) @binding(3) var<storage, read_write> args: array<atomic<u32>>;
@group(1) @binding(4) var<storage, read_write> visible: array<u32>;   // realtime: payloads; deterministic: payload or NONE per slot
@group(1) @binding(5) var<storage, read> batches: array<Batch>;

const NONE: u32 = 0xffffffffu;
// Four f32 ULPs (2⁻²³ each) of the larger of |c| and the plane offset: rounding in the test can
// only keep an item, never drop it (decision 0012 §3). The same magnitude is the depth margin
// of the occlusion comparison.
const INFLATE: f32 = 4.76837158203125e-7;

fn sphere_visible(v: CullView, c: vec3f, r: f32) -> bool {
    let rc = r + INFLATE * length(c);
    for (var k = 0u; k < 6u; k++) {
        let p = v.planes[k];
        if p.x == 0.0 && p.y == 0.0 && p.z == 0.0 { continue; }
        if dot(p.xyz, c) + p.w < -(rc + INFLATE * abs(p.w)) { return false; }
    }
    return true;
}

fn participant(v: CullView) -> bool {
    return v.hiz >= 0 && (v.flags & VIEW_SHADOW) == 0u;
}

fn item_may_be_visible(item: CullItem, v: CullView, f: FrameEntry) -> bool {
    if (v.flags & VIEW_SHADOW) != 0u && (item.flags & ITEM_CASTS_SHADOWS) == 0u { return false; }
    return f.valid != 0u;
}

fn frustum_passes(item: CullItem, v: CullView, f: FrameEntry) -> bool {
    if (params.flags & FLAG_NO_FRUSTUM) != 0u { return true; }
    let c = frame_to_render(f.current, gpu_pos(item.center));
    return sphere_visible(v, c, item.radius);
}

fn write_payload(row: u32, item: CullItem) {
    let a = (row * params.batch_count + item.batch) * 5u + 1u;
    let n = atomicAdd(&args[a], 1u);
    visible[row * params.total + batches[item.batch].base + n] = item.payload;
}

fn write_slot(row: u32, item: CullItem, passes: bool) {
    let at = row * params.total + batches[item.batch].base + item.slot;
    visible[at] = select(NONE, item.payload, passes);
}

// Whether item i survives cull view vi without occlusion (the complete single-phase test, and
// the test used for shadow views in two-phase operation).
fn test_item(i: u32, vi: u32) -> bool {
    let item = items[i];
    let v = views[vi];
    let f = frames[v.view * params.frame_count + item.frame];
    if !item_may_be_visible(item, v, f) { return false; }
    return frustum_passes(item, v, f);
}

// Realtime single phase: a visible item takes the next slot of its (cull view, batch) list. The
// order varies from frame to frame (decision 0012 §6).
@compute @workgroup_size(64, 1, 1)
fn cull(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let vi = id.y;
    if i >= params.item_count || vi >= params.view_count { return; }
    if test_item(i, vi) {
        write_payload(vi, items[i]);
    }
}

// Deterministic single phase: each item writes its own slot (payload or NONE); `compact` then
// packs each list in slot order.
@compute @workgroup_size(64, 1, 1)
fn cull_slots(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let vi = id.y;
    if i >= params.item_count || vi >= params.view_count { return; }
    write_slot(vi, items[i], test_item(i, vi));
}

// ---- visibility bits and the occlusion test ----
// One bit per (item, occlusion-enabled camera view), bit index hiz × item_count + item. A bit
// is written with atomicOr when it becomes 1 and atomicAnd when it becomes 0. Atomic operations
// are required even though a bit has only one writer in a pass: neighbouring bits of the word
// have different writers. Phase passes are separated by the graph, so the ordered second write
// of a phase-1 rejection retested in phase 2 cannot race either. No clear pass or ping-pong is
// needed: every participant bit reaches a definitive final value in phase 1 or phase 2.
@group(1) @binding(6) var<storage, read_write> bits: array<atomic<u32>>;
@group(1) @binding(7) var hiz_pyramid: texture_2d<f32>;

fn bit_index(item: u32, hiz: i32) -> u32 {
    return u32(hiz) * params.item_count + item;
}

fn read_bit_raw(item: u32, hiz: i32) -> u32 {
    let bit = bit_index(item, hiz);
    return (atomicLoad(&bits[bit >> 5u]) >> (bit & 31u)) & 1u;
}

fn read_old_bit(item: u32, hiz: i32) -> u32 {
    // A new or resized buffer has no last-frame bits. Phase 1 treats every item as previously
    // visible (the safe direction) and therefore writes every bit before phase 2 reads it.
    if (params.flags & FLAG_BITS_VALID) == 0u { return 1u; }
    return read_bit_raw(item, hiz);
}

fn write_bit(item: u32, hiz: i32, value: bool) {
    let bit = bit_index(item, hiz);
    let mask = 1u << (bit & 31u);
    if value {
        atomicOr(&bits[bit >> 5u], mask);
    } else {
        atomicAnd(&bits[bit >> 5u], ~mask);
    }
}

fn mat_row0(m: mat4x4f) -> vec4f { return vec4f(m[0][0], m[1][0], m[2][0], m[3][0]); }
fn mat_row1(m: mat4x4f) -> vec4f { return vec4f(m[0][1], m[1][1], m[2][1], m[3][1]); }
fn mat_row2(m: mat4x4f) -> vec4f { return vec4f(m[0][2], m[1][2], m[2][2], m[3][2]); }
fn mat_row3(m: mat4x4f) -> vec4f { return vec4f(m[0][3], m[1][3], m[2][3], m[3][3]); }

// The exact maximum or minimum of a projective ratio R(p) = (a·p + aw) / (d·p + dw) over a
// sphere. When the denominator is positive over the whole sphere, R's gradient is the constant
// direction a·D − d·A, merely rescaled by the positive squared denominator. The extremum over
// the ball is therefore the centre plus/minus the radius along that direction. This is exact
// projective sphere projection, not a point-sample or axis-aligned approximation.
fn ratio_extreme(c: vec3f, radius: f32, numerator: vec4f, denominator: vec4f, maximum: bool) -> f32 {
    let a = dot(numerator.xyz, c) + numerator.w;
    let d = dot(denominator.xyz, c) + denominator.w;
    let gradient = numerator.xyz * d - denominator.xyz * a;
    let g2 = dot(gradient, gradient);
    if g2 <= 1e-30 { return a / d; }
    var offset = gradient * (radius * inverseSqrt(g2));
    if !maximum { offset = -offset; }
    return (a + dot(numerator.xyz, offset)) / (d + dot(denominator.xyz, offset));
}

fn crosses_near_plane(m: mat4x4f, c: vec3f, radius: f32) -> bool {
    // Reversed-Z clip near plane, row3 − row2 as in frustum_planes. Its scale cancels in the
    // division, so the matrix need not have normalized planes.
    let near = mat_row3(m) - mat_row2(m);
    let nl = length(near.xyz);
    if nl <= 1e-20 { return false; }
    let distance = (dot(near.xyz, c) + near.w) / nl;
    return distance <= radius + INFLATE * (length(c) + abs(near.w) / nl);
}

// Conservative occlusion test against one mip chain. `m` and `c` are a matched pair: phase 1
// uses last frame's clip matrix with the position converted by FrameEntry.previous, so camera
// and reference-frame motion reproject exactly (only motion of the content inside its frame is
// approximate, and phase 2 corrects false rejections against this frame's pyramid). Phase 2
// uses the current pair. True means "not occlusion-culled"; every doubt returns true.
fn occlusion_visible(v: CullView, m: mat4x4f, center: vec3f, radius_in: f32) -> bool {
    let radius = radius_in + INFLATE * length(center);
    let den = mat_row3(m);
    let dc = dot(den.xyz, center) + den.w;
    let denominator_margin = radius * length(den.xyz);
    // If the sphere crosses the projective denominator plane, its projection is not a finite
    // image-space convex region. It is untestable, not occluded.
    if dc - denominator_margin <= INFLATE * (abs(dc) + denominator_margin + 1.0) { return true; }
    if crosses_near_plane(m, center, radius) { return true; }

    let nx = mat_row0(m);
    let ny = mat_row1(m);
    let nz = mat_row2(m);
    let x_min = ratio_extreme(center, radius, nx, den, false);
    let x_max = ratio_extreme(center, radius, nx, den, true);
    let y_min = ratio_extreme(center, radius, ny, den, false);
    let y_max = ratio_extreme(center, radius, ny, den, true);
    let mip0_size_u = textureDimensions(hiz_pyramid, 0u);
    let mip0_size = vec2f(mip0_size_u);
    // NDC → pixel edges. +y in NDC is upward in the renderer's matrices, so pixel y is flipped
    // (the same transform as the motion-vector shaders).
    let px0 = (x_min * 0.5 + 0.5) * mip0_size.x;
    let px1 = (x_max * 0.5 + 0.5) * mip0_size.x;
    let py0 = (0.5 - y_max * 0.5) * mip0_size.y;
    let py1 = (0.5 - y_min * 0.5) * mip0_size.y;
    // A projection entirely outside the pyramid cannot be occlusion-tested. This happens in
    // phase 1 when camera motion brings an object into view that was outside last frame's view.
    if px1 <= 0.0 || px0 >= mip0_size.x || py1 <= 0.0 || py0 >= mip0_size.y { return true; }

    // Pick the first mip whose footprint spans at most about two texels. Exact mip choice is not
    // a correctness input (coverage below is expanded); it only bounds the sampling loop.
    var mip = 0u;
    var span = max(px1 - px0, py1 - py0);
    let levels = textureNumLevels(hiz_pyramid);
    while mip + 1u < levels && span > 2.0 {
        span *= 0.5;
        mip += 1u;
    }

    // Scale the continuous mip-0 rect into the chosen mip by the true dimension ratio. This
    // remains conservative across odd mip sizes, where edge texels have wider source footprints.
    // floor/ceil plus one full texel on every side generously covers quantization and f32
    // rounding. Overcovering only tests a smaller MIN (less culling); missing a texel would be
    // the fatal direction.
    let mip_size_i = vec2i(textureDimensions(hiz_pyramid, mip));
    let scale = vec2f(vec2u(mip_size_i)) / mip0_size;
    var lo = vec2i(floor(vec2f(px0, py0) * scale)) - vec2i(1);
    var hi = vec2i(ceil(vec2f(px1, py1) * scale));
    lo = clamp(lo, vec2i(0), mip_size_i - vec2i(1));
    hi = clamp(hi, vec2i(0), mip_size_i - vec2i(1));

    var farthest = 3.4028234663852886e38;
    var sampled = false;
    var y = lo.y;
    while y <= hi.y {
        var x = lo.x;
        while x <= hi.x {
            farthest = min(farthest, textureLoad(hiz_pyramid, vec2i(x, y), mip).x);
            sampled = true;
            x += 1;
        }
        y += 1;
    }
    if !sampled { return true; }

    // The sphere's nearest depth is the MAXIMUM reversed-Z depth over it (exactly, by the same
    // projective-ratio argument). Add the rounding margin in the close direction. Cull only when
    // even that nearest point is strictly farther (smaller) than the farthest occluder depth of
    // the covered footprint; equality and every uncertainty stay visible.
    let nearest = ratio_extreme(center, radius, nz, den, true) + INFLATE;
    return nearest >= farthest;
}

fn test_item_occlusion(i: u32, vi: u32, phase1: bool) -> bool {
    let item = items[i];
    let v = views[vi];
    let f = frames[v.view * params.frame_count + item.frame];
    if !item_may_be_visible(item, v, f) { return false; }
    if !frustum_passes(item, v, f) { return false; }
    if phase1 {
        let c = frame_to_render(f.previous, gpu_pos(item.center));
        return occlusion_visible(v, v.previous_clip_from_render, c, item.radius);
    }
    let c = frame_to_render(f.current, gpu_pos(item.center));
    return occlusion_visible(v, v.clip_from_render, c, item.radius);
}

fn dispatch_view(fallback_y: u32) -> u32 {
    return select(fallback_y, params.one_view, (params.flags & FLAG_ONE_VIEW) != 0u);
}

// The broad dispatch (FLAG_ONE_VIEW clear) covers only non-participant views; participant
// views are dispatched one at a time with their own pyramid bound. Without this gate they would
// be culled twice in one pass, racing the visibility bits and output atomics.
fn participant_dispatch() -> bool {
    return (params.flags & FLAG_ONE_VIEW) != 0u;
}

// Phase 1, realtime. Shadow views (and any camera view not participating in occlusion) receive
// a full frustum cull. Participant camera views test only items whose old bit is set. Passers
// write phase-1 output and bit 1; failures write bit 0 and may be retested in phase 2.
@compute @workgroup_size(64, 1, 1)
fn cull_phase1(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let vi = dispatch_view(id.y);
    if i >= params.item_count || vi >= params.view_count { return; }
    let v = views[vi];
    if participant(v) != participant_dispatch() { return; }
    if participant(v) {
        if read_old_bit(i, v.hiz) == 0u { return; }
        let passes = test_item_occlusion(i, vi, true);
        write_bit(i, v.hiz, passes);
        if passes { write_payload(vi, items[i]); }
    } else if test_item(i, vi) {
        write_payload(vi, items[i]);
    }
}

// Phase 2, realtime. Every participant item still at bit 0 is tested against the fresh pyramid:
// both previously invisible items and phase-1 rejections (the second write is ordered by the
// pass boundary). Passers write the appended phase-2 rows. Non-participant views finished in
// phase 1 and have no phase-2 output.
@compute @workgroup_size(64, 1, 1)
fn cull_phase2(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let vi = dispatch_view(id.y);
    if i >= params.item_count || vi >= params.view_count { return; }
    let v = views[vi];
    if participant(v) != participant_dispatch() { return; }
    if !participant(v) || read_bit_raw(i, v.hiz) != 0u { return; }
    let passes = test_item_occlusion(i, vi, false);
    write_bit(i, v.hiz, passes);
    if passes { write_payload(params.view_count + u32(v.hiz), items[i]); }
}

// ---- compact (deterministic): one workgroup per (batch, output row), in place, in order ----
@group(1) @binding(0) var<storage, read> compact_batches: array<Batch>;
@group(1) @binding(1) var<storage, read_write> compact_args: array<u32>;
@group(1) @binding(2) var<storage, read_write> compact_visible: array<u32>;

const CHUNK: u32 = 256u;
var<workgroup> scan: array<u32, 256>;
var<workgroup> cursor: u32;

@compute @workgroup_size(256, 1, 1)
fn compact(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
    let b = compact_batches[wg.x];
    let row = wg.y;
    let start = row * params.total + b.base;
    if t == 0u { cursor = 0u; }
    workgroupBarrier();
    for (var chunk = 0u; chunk < b.capacity; chunk += CHUNK) {
        let k = chunk + t;
        var value = NONE;
        if k < b.capacity { value = compact_visible[start + k]; }
        let keep = u32(value != NONE);
        scan[t] = keep;
        workgroupBarrier();
        // Inclusive Hillis–Steele scan.
        for (var offset = 1u; offset < CHUNK; offset *= 2u) {
            var add = 0u;
            if t >= offset { add = scan[t - offset]; }
            workgroupBarrier();
            scan[t] += add;
            workgroupBarrier();
        }
        let base = cursor;
        let total = scan[CHUNK - 1u];
        workgroupBarrier();
        // Every value of this chunk is in a register now: writes land at or before the chunk's
        // start, never in a later chunk still to be read.
        if keep == 1u { compact_visible[start + base + scan[t] - 1u] = value; }
        workgroupBarrier();
        if t == 0u { cursor = base + total; }
        workgroupBarrier();
    }
    if t == 0u { compact_args[(row * params.batch_count + wg.x) * 5u + 1u] = cursor; }
}
