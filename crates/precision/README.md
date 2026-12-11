# precision (level 0, foundation F2)

Exact positions for the GPU, per [decision 0004](../../docs/decisions/0004-precision.md).

The API takes f64 positions. The GPU stores them as `GpuPos`: per axis, a 64-bit fixed-point
number (an i32 high word in 8192 m units and a u32 low word), giving 1.9 µm steps out to
±58.8 AU. Shaders turn them into f32 render-space positions themselves (world-aligned axes,
camera at the origin), once per vertex or instance. The difference is exact in integers and
rounded to f32 once, so near the camera precision is the best f32 can hold, at any distance from
the world origin. CPU work is one `FrameView` per (view, reference frame), never per instance.

## What's here

| Item | What it does |
|---|---|
| `GpuPos` | `from_f64` (range-checked: non-finite or beyond ±58.8 AU is an error), `from_fixed`, `offset` (anchor + small f64, full precision far out), `to_f64`, `to_fixed` |
| CPU mirrors | `relative_to`, `add_local`, `cell`, `periodic`: the same results as the shader functions (bit for bit on Metal, tested) |
| Local offsets | `align`, `local_offset`, `local_unit`, `shift_for_extent`: i32 vertex offsets from a chunk origin, seam-tight between chunks |
| `Pose` | A reference frame in the world: world, or body-fixed. `spin` reduces ωt modulo 2π in f64 |
| `FrameView` | One view's origin in one frame, plus the frame's axes in render axes. 80 bytes, valid in uniform and storage buffers |
| `WGSL` | The shader library: `GpuPos`, `Fixed3` and `FrameView` structs; `fixed3_sub`, `fixed3_add_local`, `fixed3_cell`, `fixed3_periodic`, `frame_to_render`, `frame_dir_to_render` |

Using it in a shader:

```rust
let source = format!("{my_wgsl}\n{}", precision::WGSL); // append, so your line numbers stay
```

```wgsl
@group(1) @binding(0) var<storage, read> frames: array<FrameView>;   // per (view, frame)
@group(1) @binding(1) var<storage, read> instances: array<GpuPos>;

@vertex fn vs(@location(0) local: vec3<f32>, @builtin(instance_index) i: u32)
    -> @builtin(position) @invariant vec4<f32> {
    let f = frames[view_frame_index];
    let r = frame_to_render(f, gpu_pos(instances[i])) + frame_dir_to_render(f, local);
    return view_proj * vec4<f32>(r, 1.0);
}
```

For terrain and other large meshes, store vertices as `vec3<i32>` offsets from an aligned chunk
origin (`Sint32x3`), and use `frame_to_render(f, fixed3_add_local(chunk, local, shift))`. Shared
edges then meet bit for bit.

## Status: built, not promoted

| Promotion checklist (philosophy §2) | State |
|---|---|
| Unit and image tests | 17 CPU unit tests and 1 doctest. 7 GPU tests in `tools/conformance` (layouts, mirror, shift invariance, frames, seams, invariance, shader line numbers). No image tests: nothing here draws on its own; first-light's goldens and `first-light cracks` cover it in use |
| Cost on every public backend | Metal only (M3 Max). See 0004 "Verified" |
| Quality against the reference | n/a (no images); accuracy against f64 truth instead |
| No per-frame allocations; budget | No allocations in any function. Memory is the caller's |
| Host services and dependency policy | glam and bytemuck only; no GPU dependency |
| API docs and an example | All public items documented; `cargo run -p precision --example solar` |
| Decision record | [0004](../../docs/decisions/0004-precision.md) |
| Used by `apps/explorer` | Not yet. Used by `lab/first-light` |

Run:

```sh
cargo test -p precision
cargo test -p conformance          # GPU tests
cargo bench -p precision           # CPU costs
cargo bench -p conformance --bench precision
cargo run -p precision --example solar
```

## Known limits

- **f64 world positions** are coarser than `GpuPos` beyond about 0.06 AU from the origin (30 µm at 1 AU, 1 mm at 30 AU). Cameras and objects far out keep µm precision only if given relative to a frame (`FrameView::from_origin`, `GpuPos::offset`). The renderer's camera API must offer that (0004, Consequences).
- **Range** is ±58.8 AU per world origin. Beyond that, the host rebases.
- **Bit-identical with the CPU on Metal only.** Other backends promise the error bound. The f32 rotation in `frame_to_render` may differ from the mirror in the last bit on any backend.
- **Not decided here:** the chunk shift policy and stitching across LOD levels (F7), and the renderer's camera and instance API (core-model §5).
