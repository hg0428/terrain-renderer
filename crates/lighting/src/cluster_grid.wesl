// The local-light froxel grid's layout and depth slicing (foundations §6, "Lists"), shared by the
// compute pass that fills it (`lighting::cluster`) and the lit shader that reads it
// (`lighting::lights`). The grid lives in the tail of `LightRanges::ranges` (group 2 binding 0): no
// binding of its own. Everything below counts u32 words from the start of `ranges`.
//
// After the per-view ranges (`header.view_count` vec4u) come three vec4u per view, written by the
// CPU every frame (`lighting::gpu::ClusterGridGpu`):
//   g0 = (tiles x, tiles y, slices, tile size in pixels); zero tiles: the view has no grid.
//   g1 = (first cell word, first sphere word, first list word, list capacity in words).
//   g2 = (slice scale f32 bits, slice bias f32 bits, list words used (the allocation counter), 0).
// The GPU tail holds, per view: one (list offset, count) per froxel, cell = (slice × tiles y +
// tile y) × tiles x + tile x; one view-space bounding sphere per local light (centre, radius);
// and the light lists (indices into the view's local lights, ascending within a froxel).

// `LightingHeader` is 8 words, in front of `ranges`.
const CLUSTER_HEADER_WORDS: u32 = 8u;

// A froxel's count when the lists ran out of room: the lit shader evaluates every local light.
const CLUSTER_ALL: u32 = 0xffffffffu;

// Exponential depth slices: slice = floor(log2(depth) × scale + bias), over [near, far] of the
// view's lights (`far` = the furthest depth any light reaches), so the slice's own depth range is
// exp2((slice − bias) / scale) to exp2((slice + 1 − bias) / scale).
fn cluster_slice(depth: f32, scale: f32, bias: f32) -> i32 {
    return i32(floor(log2(depth) * scale + bias));
}

fn cluster_slice_depth(slice: u32, scale: f32, bias: f32) -> f32 {
    return exp2((f32(slice) - bias) / scale);
}
