// One GPU culling path (decision 0012): every (item, cull view) pair is tested, and visible
// items land in fixed-capacity per-(cull view, batch) lists read by indirect draws. Mirrored in
// Rust by `cull::gpu` (layouts) and `cull::cpu` (the test, for the reference).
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
// the view's world at all.
struct FrameEntry {
    current: FrameView,
    previous: FrameView,
    valid: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct CullView {
    clip_from_render: mat4x4f,
    planes: array<vec4f, 6>, // xyz unit normal (inside positive), w offset; zero normal = skip
    view: u32,             // the camera view whose render space this is (frame table row)
    flags: u32,            // VIEW_SHADOW
    hiz: i32,              // depth pyramid layer, or −1 (occlusion: decision 0012 §5)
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
    total: u32,            // sum of all capacities: each cull view's share of the visible list
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

var<immediate> params: Params;

// ---- reset: every (cull view, batch)'s arguments from its template ----
@group(1) @binding(0) var<storage, read> reset_batches: array<Batch>;
@group(1) @binding(1) var<storage, read_write> reset_args: array<u32>; // DrawIndexedIndirect × views × batches

@compute @workgroup_size(64, 1, 1)
fn reset(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= params.view_count * params.batch_count { return; }
    let view = i / params.batch_count;
    let b = reset_batches[i % params.batch_count];
    let o = i * 5u;
    reset_args[o + 0u] = b.index_count;
    reset_args[o + 1u] = 0u;                          // instance_count, counted by the cull
    reset_args[o + 2u] = b.first_index;
    reset_args[o + 3u] = bitcast<u32>(b.base_vertex);
    reset_args[o + 4u] = view * params.total + b.base;  // first_instance: the list's base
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
// only keep an item, never drop it (decision 0012 §3).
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

// Whether item i survives cull view vi.
fn test_item(i: u32, vi: u32) -> bool {
    let item = items[i];
    let v = views[vi];
    if (v.flags & VIEW_SHADOW) != 0u && (item.flags & ITEM_CASTS_SHADOWS) == 0u { return false; }
    let f = frames[v.view * params.frame_count + item.frame];
    if f.valid == 0u { return false; }
    let c = frame_to_render(f.current, gpu_pos(item.center));
    return sphere_visible(v, c, item.radius);
}

// Realtime: a visible item takes the next slot of its (cull view, batch) list. The order varies
// from frame to frame (decision 0012 §6).
@compute @workgroup_size(64, 1, 1)
fn cull(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let vi = id.y;
    if i >= params.item_count || vi >= params.view_count { return; }
    if test_item(i, vi) {
        let item = items[i];
        let a = (vi * params.batch_count + item.batch) * 5u + 1u;
        let n = atomicAdd(&args[a], 1u);
        visible[vi * params.total + batches[item.batch].base + n] = item.payload;
    }
}

// Deterministic: each item writes its own slot (payload or NONE); `compact` then packs each list
// in slot order.
@compute @workgroup_size(64, 1, 1)
fn cull_slots(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let vi = id.y;
    if i >= params.item_count || vi >= params.view_count { return; }
    let item = items[i];
    let at = vi * params.total + batches[item.batch].base + item.slot;
    visible[at] = select(NONE, item.payload, test_item(i, vi));
}

// ---- compact (deterministic): one workgroup per (batch, cull view), in place, in order ----
@group(1) @binding(0) var<storage, read> compact_batches: array<Batch>;
@group(1) @binding(1) var<storage, read_write> compact_args: array<u32>;
@group(1) @binding(2) var<storage, read_write> compact_visible: array<u32>;

const CHUNK: u32 = 256u;
var<workgroup> scan: array<u32, 256>;
var<workgroup> cursor: u32;

@compute @workgroup_size(256, 1, 1)
fn compact(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
    let b = compact_batches[wg.x];
    let vi = wg.y;
    let start = vi * params.total + b.base;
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
    if t == 0u { compact_args[(vi * params.batch_count + wg.x) * 5u + 1u] = cursor; }
}
