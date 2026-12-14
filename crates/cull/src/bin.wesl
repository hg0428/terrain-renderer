// Binning: which items touch which rectangles of a GPU-built list, as indirect draws with one
// instance per (item, rectangle). A rectangle lies in the xy plane of a rotated space whose
// origin is a camera view's render origin; items are bounding spheres placed through the frame
// table, as in `cull::cull`. The list is written on the GPU earlier in the frame (virtual
// shadow pages are its first user), so nothing about it is known on the CPU. Mirrored in Rust by
// `cull::bin`.
import precision::{GpuPos, FrameView, gpu_pos, frame_to_render};
import cull::cull::{CullItem, FrameEntry, Batch, ITEM_CASTS_SHADOWS};

const BIN_MAX_SPACES: u32 = 8u;

struct BinHeader {
    count: u32,            // rectangles in the list (may exceed capacity: only capacity are read)
    capacity: u32,         // rectangles the list holds
    space_count: u32,
    _pad: u32,
}

// A rotated space: rows of the rotation from a camera view's render axes, origin at its camera.
struct BinSpace {
    rows: array<vec4f, 3>,
    view: u32,             // frame-table row
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct BinRect {
    rect: vec4f,           // min x, min y, max x, max y in the space, metres
    space: u32,
    z_min: f32,            // items entirely below this z (the space's third axis) are skipped
    _pad0: u32,
    _pad1: u32,
}

struct BinList {
    header: BinHeader,
    spaces: array<BinSpace, 8>,
    rects: array<BinRect>,
}

struct BinParams {
    item_count: u32,
    batch_count: u32,
    frame_count: u32,
    capacity: u32,         // instances the output holds
    _pad3: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

const BIN_CHUNK: u32 = 256u;

var<immediate> bin: BinParams;

// Draws carry their list's start as first_instance (the binner needs INDIRECT_FIRST_INSTANCE),
// so a vertex shader reads `bin_instances[instance_index]`.
// counts: per batch the instance count (count pass) then the cursor (write pass); after them
// the total wanted and the total kept.
@group(1) @binding(0) var<storage, read> bin_items: array<CullItem>;
@group(1) @binding(1) var<storage, read> bin_frames: array<FrameEntry>;
@group(1) @binding(2) var<storage, read> bin_list: BinList;
@group(1) @binding(3) var<storage, read> bin_batches: array<Batch>;
@group(1) @binding(4) var<storage, read_write> bin_counts: array<atomic<u32>>;
@group(1) @binding(5) var<storage, read_write> bin_args: array<u32>;      // DrawIndexedIndirect per batch
@group(1) @binding(6) var<storage, read_write> bin_instances: array<vec2u>; // (payload, rectangle)

var<workgroup> chunk: array<BinRect, 256>;

// Whether the sphere (centre c in the space, radius r) touches the rectangle.
fn touches(r: BinRect, c: vec3f, radius: f32) -> bool {
    // Rounding margin: four f32 ULPs of the centre's distance, as the frustum test.
    let rr = radius + 4.76837158203125e-7 * length(c);
    let q = clamp(c.xy, r.rect.xy, r.rect.zw);
    return dot(c.xy - q, c.xy - q) <= rr * rr && c.z + rr >= r.z_min;
}

// The item's centre in a space, and whether it casts shadows into that space's view.
fn item_center(item: CullItem, space: BinSpace, ok: ptr<function, bool>) -> vec3f {
    let f = bin_frames[space.view * bin.frame_count + item.frame];
    *ok = f.valid != 0u && (item.flags & ITEM_CASTS_SHADOWS) != 0u;
    let p = frame_to_render(f.current, gpu_pos(item.center));
    return vec3f(dot(space.rows[0].xyz, p), dot(space.rows[1].xyz, p), dot(space.rows[2].xyz, p));
}

fn rect_count() -> u32 {
    return min(bin_list.header.count, bin_list.header.capacity);
}

// Loads chunk `k` of the rectangle list into workgroup memory; returns how many it holds.
fn load_chunk(k: u32, lid: u32) -> u32 {
    let start = k * BIN_CHUNK;
    let n = min(rect_count() - min(rect_count(), start), BIN_CHUNK);
    if lid < n { chunk[lid] = bin_list.rects[start + lid]; }
    workgroupBarrier();
    return n;
}

// ---- reset: each batch's arguments and counters ----
@compute @workgroup_size(64, 1, 1)
fn bin_reset(@builtin(global_invocation_id) id: vec3u) {
    let b = id.x;
    if b == 0u {
        atomicStore(&bin_counts[2u * bin.batch_count], 0u);
        atomicStore(&bin_counts[2u * bin.batch_count + 1u], 0u);
    }
    if b >= bin.batch_count { return; }
    atomicStore(&bin_counts[b], 0u);
    atomicStore(&bin_counts[bin.batch_count + b], 0u);
    let batch = bin_batches[b];
    let o = b * 5u;
    bin_args[o + 0u] = batch.index_count;
    bin_args[o + 1u] = 0u;
    bin_args[o + 2u] = batch.first_index;
    bin_args[o + 3u] = bitcast<u32>(batch.base_vertex);
    bin_args[o + 4u] = 0u;
}

// ---- count and write: one thread per item, the rectangles in chunks of 256 (one workgroup
// row per chunk, so a large list spreads over the GPU) ----
fn bin_pass(i: u32, lid: u32, k: u32, write: bool) {
    let n = load_chunk(k, lid);
    if i >= bin.item_count || n == 0u { return; }
    let item = bin_items[i];
    var centers: array<vec3f, 8>;
    var valid: array<bool, 8>;
    for (var s = 0u; s < min(bin_list.header.space_count, BIN_MAX_SPACES); s++) {
        var ok = false;
        centers[s] = item_center(item, bin_list.spaces[s], &ok);
        valid[s] = ok;
    }
    var hits = 0u;
    for (var j = 0u; j < n; j++) {
        let r = chunk[j];
        if r.space >= BIN_MAX_SPACES || !valid[r.space] { continue; }
        if !touches(r, centers[r.space], item.radius) { continue; }
        if write {
            let at = atomicAdd(&bin_counts[bin.batch_count + item.batch], 1u);
            // The scan clamped each batch to what fits; its cursor starts at its offset.
            if at < bin_args[item.batch * 5u + 4u] + bin_args[item.batch * 5u + 1u] {
                bin_instances[at] = vec2u(item.payload, k * BIN_CHUNK + j);
            }
        } else {
            hits += 1u;
        }
    }
    if !write && hits > 0u {
        atomicAdd(&bin_counts[item.batch], hits);
    }
}

@compute @workgroup_size(256, 1, 1)
fn bin_count(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3u) {
    bin_pass(id.x, lid, wg.y, false);
}

@compute @workgroup_size(256, 1, 1)
fn bin_write(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3u) {
    bin_pass(id.x, lid, wg.y, true);
}

// ---- scan: an exclusive prefix sum of the batch counts, in one workgroup ----
var<workgroup> scan: array<u32, 256>;
var<workgroup> carry: u32;

@compute @workgroup_size(256, 1, 1)
fn bin_scan(@builtin(local_invocation_index) lid: u32) {
    if lid == 0u { carry = 0u; }
    workgroupBarrier();
    let tiles = (bin.batch_count + 255u) / 256u;
    for (var t = 0u; t < tiles; t++) {
        let b = t * 256u + lid;
        var v = 0u;
        if b < bin.batch_count { v = atomicLoad(&bin_counts[b]); }
        scan[lid] = v;
        workgroupBarrier();
        // Hillis–Steele inclusive scan.
        for (var o = 1u; o < 256u; o = o << 1u) {
            var add = 0u;
            if lid >= o { add = scan[lid - o]; }
            workgroupBarrier();
            scan[lid] += add;
            workgroupBarrier();
        }
        let base = carry;
        if b < bin.batch_count {
            let start = base + scan[lid] - v;
            let kept = min(v, bin.capacity - min(bin.capacity, start));
            bin_args[b * 5u + 1u] = kept;
            bin_args[b * 5u + 4u] = start;
            atomicStore(&bin_counts[bin.batch_count + b], start);
        }
        workgroupBarrier();
        if lid == 255u { carry = base + scan[255]; }
        workgroupBarrier();
    }
    if lid == 0u {
        atomicStore(&bin_counts[2u * bin.batch_count], carry);
        atomicStore(&bin_counts[2u * bin.batch_count + 1u], min(carry, bin.capacity));
    }
}
