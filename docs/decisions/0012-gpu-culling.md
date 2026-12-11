# 0012: One GPU culling path: cull items, cull views, fixed-capacity draw lists, two-phase occlusion

- **Status:** accepted, 2026-12-11, after review. Implements plan F6. Builds on 0004 (precision: `GpuPos`, `FrameView`), 0005 (core API), 0006 (graph and views), 0009 (lighting's shadow views).
- **Scope:** how every drawable (mesh instances, terrain patches, later clusters) decides on the GPU, per view and per shadow view, what to draw, and how the draws are issued. It does not cover LOD selection (F7), which runs before culling and hands it items, or how virtual-geometry clusters are formatted (F9).

## Context

- **Mesh** builds one record per instance per view on the CPU every frame: a camera-relative transform, from f64. At 100k instances × 16 views that is 1.6M records per frame, and every instance draws whether it is visible or not. Shadow casters draw everything in every cascade.
- **Terrain** draws the cut that the CPU selected.
- **Device (measured on the M3, wgpu 31):** `INDIRECT_FIRST_INSTANCE` is present; `MULTI_DRAW_INDIRECT_COUNT` is missing. `multi_draw_indexed_indirect` with a CPU count needs no feature, only `INDIRECT_EXECUTION`.
- **Precision (0004 §3):** positions are `GpuPos` in a frame (a space), and each (view, frame) gets one `FrameView`. The GPU converts once per item, exactly, so the CPU does no per-instance work.

## Decision

### 1. A level-3 library crate `cull`, not a central scene feature

Each drawing feature keeps its own items: its instance table, its patches. `cull` provides the format, the passes and the shaders, and each feature runs them on its own items in its own passes. One code path then, with no feature owning another's objects (0005 §5). A feature with no culling need doesn't pay for it.

### 2. A cull item is a bounding sphere in a frame

```text
CullItem (48 bytes): center: GpuPos (24), radius: f32, frame: u32 (index into the feature's frame table),
                     batch: u32 (which draw it belongs to), payload: u32 (the feature's own index: instance id, patch id),
                     flags: u32 (casts shadows, ...), _pad: u32
```

- Items live in a persistent GPU buffer, updated by dirty ranges, as `mesh`'s instance table is today.
- **Frame table:** the feature uploads one per frame: for each (view, frame it uses), the current and the previous `FrameView` (for motion vectors and TAA, so the layout doesn't change when they arrive), and a valid flag. A frame in another world than the view has no `FrameView`. Its entry is invalid, and the cull rejects its items instead of converting garbage. The CPU cost is O(views × frames used).

### 3. A cull view is a clip matrix plus the view whose render space it lives in

```text
CullView: clip_from_render: mat4 (the camera view's, or a shadow cascade's), view: u32 (whose FrameViews convert positions),
          kind: camera | shadow, first_draw: u32 (where its draw arguments start), hiz: i32 (pyramid layer or −1)
```

- **Built by the drawing feature, not by `cull`:** `cull` takes a generic slice of views. The feature maps its camera views (from `BuildContext`) and the shadow views it casts into (lighting's `ShadowViews`, from the blackboard) into that slice, so `cull` depends on neither `lighting` nor any drawing feature.
- **Each item is tested against every cull view in one dispatch:** (item × cull view) threads.
  - **Frustum:** a sphere against the planes derived from the clip matrix.
    - With reversed-Z and an infinite far plane, the far plane is degenerate (zero normal). It is skipped by test, never normalized into NaN.
    - Shadow pipelines clip depth (no unclipped depth), and lighting already extends each cascade's near plane toward the light by `caster_reach`, so culling against the near plane matches what rasterization keeps.
  - **Conservative by construction:** the radius is inflated by 4 · 2⁻²³ · |c| (four f32 ULPs of the camera-relative distance), so float rounding in the plane test can only keep items, never drop them. The promise is that the GPU visible set contains the f64-exact set, and only items within that inflation of a plane are extra.
  - **Shadow views:** items flagged as not casting shadows are skipped.
  - **Occlusion:** see §5.

### 4. Fixed-capacity draw lists; one indirect draw per (cull view, batch)

- **Batch:** a draw that shares pipeline, mesh and bindings, so all its visible items can be drawn instanced: `DrawIndexedIndirect { index_count, instance_count, first_index, base_vertex, first_instance }`.
- **Capacity:** each (cull view, batch) owns a range of the visible-list buffer as large as the batch's item count, laid out by a prefix sum on the CPU when batches change. A visible item takes a slot by atomic add on `instance_count` and writes its `payload`. Overflow is impossible by construction.
- **Drawing:**
  - With `INDIRECT_FIRST_INSTANCE` (the M3 has it), the feature records one `multi_draw_indexed_indirect` per cull view, count = batches. Each draw's `first_instance` is its list's base, and the vertex shader reads `payload = visible[instance_index]`. Empty draws cost the GPU almost nothing and the CPU nothing.
  - Without it, `first_instance` must be 0. The feature records one `draw_indexed_indirect` per (cull view, batch) with the list base as an immediate, and the shader adds it. One WGSL form covers both: `visible[base + instance_index]`, with base 0 in the first case.
- **Per-frame reset:** a small GPU pass copies per-batch argument templates (index count, first index, base vertex, first instance, `instance_count` 0) into every cull view's arguments. Nothing is re-uploaded per (cull view, batch) from the CPU.
- **Memory:** item count × cull views × 4 bytes. 100k items × 64 cull views is 25.6 MiB. Accepted: a compacting variant (a global atomic cursor, then a sort or scan per batch) can replace it behind the same interface when memory matters.

### 5. Occlusion: two-phase Hi-Z, decided now, built second

- **Interface fixed now:** each camera cull view may name a depth pyramid layer (`hiz`). The graph's subresource views make the pyramid a normal graph resource, a max-reduction mip chain (tested in `graph/tests/views.rs`).
- **Phase 1:** items visible last frame (a bit per item per camera view, persistent) are tested against last frame's pyramid, reprojected. Survivors draw.
- **Phase 2:** the pyramid is rebuilt from this frame's depth. Items that phase 1 rejected are tested again, and newly visible ones draw. The visibility bits update.
- **Shadow views:** no occlusion at first. Per-cascade occlusion from the shadow map pyramid is the same machinery later.
- Frustum culling ships first. The two-phase passes come once a drawing feature has a depth prepass or a visibility buffer, which F10 decides. The item and view formats above don't change for it.

### 6. Order: atomic in realtime, sorted in deterministic mode

- Atomic slot allocation orders a batch's visible list differently from frame to frame. Exact depth ties then resolve differently, and anything keyed by `instance_index` flickers.
- **Rule:** per-instance randomness and identity are keyed by `payload`, never by `instance_index`.
- **Deterministic mode** (`Mode::Deterministic`, core-model §10: "sorted rather than atomic compaction"): the cull writes a visibility flag per (cull view, item) slot. An exclusive scan per (cull view, batch) then compacts in item order. The same inputs give the same lists and the same pixels.

### 7. The proof is an extreme test, written first

- **Scale:** 100k items in 50 frames (spaces), 16 camera views plus 4 cascades × 16 shadow views = 80 cull views.
- **Correctness:**
  - The GPU visible set must contain the CPU-exact set (sphere against frustum in f64) for every cull view. Extra items are allowed only within the stated inflation of a plane.
  - A band of items lies within ±10⁻⁴ relative of each plane, because random placement almost never tests the bound.
  - Instance counts and payloads are checked exactly.
  - Deterministic mode gives identical lists across runs.
- **Timing:** both the GPU dispatch and the CPU time to record the draws, with a realistic batch count (200), are measured and reported.

## Open

- **Batches in `mesh`:** one batch per mesh. Materials are already indexed per instance from the OpenPBR table.
- **LOD (F7) hand-off:** selection writes the items that culling reads, so their order is LOD → cull → draw. GPU-driven LOD selection is still open.
- **Clusters (F9):** a cluster is a cull item, and there are millions per view. The per-batch fixed capacity does not scale to that. Clusters will use the compacting variant.
