import constants::{WIDE_INDICES, PATCH_ROWS};
import precision::{FrameView, GpuPos};
import terrain::forward::{terrain_vertex, POINTS};

// Immediates. Same field order as `ExportParams` in trace.rs.
struct ExportParams {
    frame: FrameView,
    origin: GpuPos,
    radius_m: f32,
    pocket_depth_m: f32,
    patch_count: u32,
    local_indices: u32,
}
var<immediate> params: ExportParams;

// Per exported row: base vertex into the resident pages, first index into the raster
// index buffer, index count, and first output index.
@group(1) @binding(0) var<storage, read> trace_patches: array<vec4u>;
@group(1) @binding(1) var<storage, read> raster_indices: array<u32>;
// Three tightly packed f32 per vertex: valid as BLAS vertex input with a 12 byte stride.
@group(1) @binding(2) var<storage, read_write> trace_positions: array<f32>;
@group(1) @binding(3) var<storage, read_write> trace_attributes: array<TraceVertex>;
@group(1) @binding(4) var<storage, read_write> trace_indices: array<u32>;

// What the fragment shader interpolates besides the position, all in render space.
// 64 bytes. `region` is the body-fixed offset from the alpine anchor and the covered fraction.
struct TraceVertex {
    radial: vec3f,
    height: f32,
    weighted_snow: vec4f,
    shape: vec3f,
    region: vec4f,
}

// The pair of 16-bit indices the raster reads, or the 32-bit index of a wide grid.
fn raster_index(i: u32) -> u32 {
    if WIDE_INDICES { return raster_indices[i]; }
    let pair = raster_indices[i >> 1u];
    return select(pair & 0xffffu, pair >> 16u, (i & 1u) != 0u);
}

fn patch_of(id: vec3u) -> u32 {
    return id.y + id.z * PATCH_ROWS;
}

// x: vertex of the row, y/z: row. Patch p owns vertices p * POINTS ..< (p + 1) * POINTS.
@compute @workgroup_size(64)
fn export_vertices(@builtin(global_invocation_id) id: vec3u) {
    let row_id = patch_of(id);
    if id.x >= POINTS || row_id >= params.patch_count { return; }
    let row = trace_patches[row_id];
    let v = terrain_vertex(row.x + id.x, params.frame, params.origin, params.radius_m, params.pocket_depth_m);
    let out = row_id * POINTS + id.x;
    trace_positions[3u * out] = v.position.x;
    trace_positions[3u * out + 1u] = v.position.y;
    trace_positions[3u * out + 2u] = v.position.z;
    trace_attributes[out] = TraceVertex(v.radial, v.height, v.weighted_snow, v.shape, v.region);
}

// x: index of the row's draw, y/z: row. Match mode writes indices already based at the patch.
// World mode writes indices local to the patch; the BLAS first_vertex is the export base.
@compute @workgroup_size(64)
fn export_indices(@builtin(global_invocation_id) id: vec3u) {
    let row_id = patch_of(id);
    if row_id >= params.patch_count { return; }
    let row = trace_patches[row_id];
    if id.x >= row.z { return; }
    let local = raster_index(row.y + id.x);
    trace_indices[row.w + id.x] = select(row_id * POINTS + local, local, params.local_indices != 0u);
}
