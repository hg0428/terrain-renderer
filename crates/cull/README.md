# cull

GPU culling for drawable things. A drawing feature gives it bounding spheres, the views to cull against (cameras and shadow cascades) and its draws. The GPU fills, per view, indirect draw arguments and a list of what is visible. Level 3, used by `mesh` and `terrain`. Each feature keeps its own items and runs its own culler; `cull` supplies the formats, passes and shaders.

Plan: culling moves onto one GPU scene with a hierarchy ([foundations §3](../../docs/foundations.md#3-the-scene-on-the-gpu)). This file describes today's code, not a commitment.

## How it works now

- **Cull item** (`CullItem`, 48 bytes): a bounding sphere (`center` as a fixed-point `GpuPos`, `radius`), `frame` (a column of the frame table), `batch` (which draw), `payload` (the feature's own index, such as an instance), `flags` (`ITEM_CASTS_SHADOWS`) and `slot` (its index within its batch). Items sit in a persistent GPU buffer owned by the feature.
- **Frame table** (`FrameEntry`, 176 bytes): per (camera view, frame) the current and previous `FrameView`, a valid flag, and a flag for "previous is bit-identical to current" (used for exact zero motion). A frame outside a view's world is invalid and its items are rejected. CPU cost is views x frames in use.
- **Cull view** (`CullView`, 240 bytes): a clip matrix, last frame's clip matrix, six frustum planes, the camera view whose render space it lives in, a shadow flag and an occlusion index. The drawing feature builds the list from its camera views and lighting's `ShadowViews`, so `cull` does not depend on `lighting`. Shadow views skip items without `ITEM_CASTS_SHADOWS`.
- **Dispatch:** one thread per (item, view), 64 items per workgroup. Single-phase culling uses one workgroup row per view; two-phase occlusion culls non-participant shadow views in one dispatch and each occlusion-enabled camera view in its own dispatch, so each participant binds its own pyramid.
- **Frustum test:** sphere against planes derived in f64 from the clip matrix. A degenerate plane (the far plane of an infinite projection) is skipped. The radius is inflated by four f32 ULPs of the camera-relative distance (and of the plane offset), so rounding can only keep an item. The GPU set contains the exact f64 set. Extra items are only those within the inflation of a plane.
- **Batches and lists** (`Batch`): a batch is one indexed draw sharing pipeline, mesh and bindings. Each (view, batch) owns a slice of the visible list as large as the batch's item count, laid out by a prefix sum, so overflow cannot happen. A visible item takes a slot by atomic add on the draw's instance count and writes its payload. Memory is 4 bytes x item count x output rows (100,000 items x 64 single-phase rows = 25.6 MiB); two-phase occlusion appends one phase-2 row per occlusion-enabled camera view.
- **Drawing:** with `INDIRECT_FIRST_INSTANCE` the feature records one `multi_draw_indexed_indirect` per view, and each draw's `first_instance` is its list start. Without it, one `draw_indexed_indirect` per (view, batch) with the list start as an immediate. The shader reads `visible[base + instance_index]` in both cases. A small reset pass copies per-batch argument templates into every view's arguments each frame.
- **Order:** realtime lists are ordered by atomics and change from frame to frame. Key per-instance randomness and identity by `payload`, never `instance_index`. `Mode::Deterministic` writes a flag per slot and compacts in item order, so equal inputs give equal lists and pixels.
- **Binning into rectangles** (`Binner`, `bin.wesl`): items against a list of light-space rectangles (`BinList`: up to 8 spaces, each 3 rows from render axes plus a camera view, and rectangles with a lower z bound), for virtual shadow pages. Four passes: reset, count (one thread per item, rectangles in chunks of 256 per workgroup row), a single-workgroup scan, write. Output: per-batch indirect arguments with `first_instance`, and (payload, rectangle) instances, at most a fixed capacity. Needs `INDIRECT_FIRST_INSTANCE`. The sphere test inflates by f32 ULPs like the frustum test.
- **Hi-Z occlusion** (`HiZ`, and `Culler::build_phase1` / `build_phase2`):
  - The pyramid builder is reversed-Z min reduction down to 1x1, odd sizes handled conservatively, bit-exact against a CPU reference (`tests/hiz.rs`). A platform probe proves depth textures can be read in compute on Metal (`tests/depth_compute.rs`). A depth input whose first mip is not the pyramid's mip-0 size is a recording error.
  - Phase 1 tests items whose persistent visibility bit is set against last frame's pyramid, reprojecting with `FrameEntry::previous` and last frame's clip matrix. Phase 2 retests every bit-0 item against a pyramid rebuilt from phase-1 depth and writes newly visible items to appended per-camera rows. A second rebuild after the phase-2 draws produces the complete pyramid carried into the next frame. The sphere test uses the exact extrema of the projective x, y and depth ratios over the sphere (not a radius-over-distance approximation), expands the covered texels outward, and returns visible for near-plane intersections, outside-pyramid projections or any other doubt.
  - The occlusion tests drive the real graph in exactly that pass order (`tests/occlusion.rs`): bit persistence, newly visible items, camera/frame-motion reprojection, content-motion false rejections, near-plane spheres, projections outside the pyramid, per-view pyramid binding, batch boundaries, shadow views, malformed input validation (including shared pyramid textures), odd-size randomized equivalence against a CPU mirror, invalid-pyramid fallback, deterministic fallback and bit-capacity growth.
  - Pyramids are graph-persistent per render-core view slot at the view's render size. `CullView::hiz` is only the dense index into the frame's pyramid slice (and visibility-bit row); it is not necessarily that slot. Each camera needs a distinct pyramid texture.
  - No drawing feature uses it yet; integrating `mesh` is the other half of the phase. Two-phase falls back to single-phase in deterministic mode or when any pyramid is not valid (first frame, resize). Shadow views never occlude.

## Measured

Metal, M3 Max, `tests/extreme.rs` (100,000 items in 50 frames, 16 camera views, 4 cascades each, 200 batches; 102,000 items x 80 views = 8.2 M tests). Recorded before the 2026-12-11 renderer-plan reset; not re-run for this file.
- 227,096 draws. Exactly visible items missing: 0. Extras: 469, all from a test band placed within 1e-9 to 1e-4 of a side plane. Worst extra 5.1e-7 outside, within the inflation.
- Deterministic lists identical across runs and the same counts as realtime.
- Execute plus wait, warm: 3.7 to 5.0 ms. This is wall-clock including uploads, not a GPU timestamp.
- `crates/mesh/tests/culling.rs`: images are bit-identical with culling on and off. The camera view draws 82 of 443 instances. A caster outside the view still shadows it.
- Recording draws, 203 meshes and 1,443 instances, 4 views, debug build: 0.66 ms multi-draw against 1.48 ms one draw per mesh.

## Not built / known limits

- Every item is tested against every view. There is no hierarchy, so cost is items x views.
- Bounding spheres only. They are loose for long meshes (a 40 m column gets a 35 m sphere).
- Fixed-capacity lists scale with items x views and do not scale to millions of clusters. A compacting layout is not built.
- Hi-Z occlusion has no drawing feature behind it yet; the mesh integration must declare the phase-1 draws, pyramid build, phase-2 cull, phase-2 draws and final pyramid build in that order.
- No level-of-detail selection. TAA jitter is zero. When it lands, the side planes must widen by half a pixel.
- GPU timings are wall-clock; no timestamps.
