// Draws the terrain cut from above into one sun horizon level: depth is frame height.
import precision::{FrameView, frame_to_render};
import terrain::forward::{address, grid_position};
import terrain::horizon::Horizon;

@group(2) @binding(0) var<uniform> horizon: Horizon;

// The terrain's `DrawParams` (128 bytes); only the camera's frame is read.
struct RasterParams {
    frame: FrameView,
    rest0: vec4u,
    rest1: vec4u,
    rest2: vec4u,
}
var<immediate> raster: RasterParams;

@vertex fn horizon_raster_vs(@builtin(vertex_index) vertex: u32) -> @builtin(position) @invariant vec4f {
    let a = address(vertex);
    let position = frame_to_render(raster.frame, grid_position(a.page, a.local));
    return horizon.raster_clip_from_render * vec4f(position, 1.0);
}
