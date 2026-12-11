# 0004 — Precision: fixed-point `GpuPos`, per-frame view origins, conversion on the GPU

- **Status:** accepted (2026-12-10).
- **Supersedes:** the `GpuPos` proposal in [core-model §2](../design/core-model.md#2-coordinate-spaces-and-precision): an i32 sector plus an f32 offset, S = 4096 m. Answers open decision 5 in [system.md](../design/system.md) and details plan D4.
- **Evidence:** [`lab/precision-spike`](../../lab/precision-spike/README.md), measured on the M3 Max (Metal) with wgpu 31.0.1.

## Context

Core-model rule 5 is "double precision in, camera-relative out". The API takes f64 world
positions. The GPU must turn them into f32 positions relative to each view's camera, with no
per-instance, per-view CPU work. The proposal was an i32 sector with an f32 offset, converted as
`(sector − cam.sector)·S + (offset − cam.offset)`. The lab compared it with f32, hi/lo pairs,
a reordered sector formula, and a 64-bit fixed-point form, all mirrored bit for bit on the CPU.

- **The sector-plus-float formula depends on the compiler.** wgpu compiles MSL with Metal's
  default fast math, which may reassociate float arithmetic. In 13–20 of 1120 cases, the
  proposed formula's GPU result broke the error bound of the expression as written. The
  reordered form happened to survive, which is luck, not a guarantee.
- **Float offsets swim.** The camera's own offset is rounded to f32 spacing at up to S/2, so
  static points move by up to 0.1 mm (S = 4096 m) as the camera moves.
- **Fixed point is exact until the last step.** Its GPU results matched the CPU in every case,
  never broke the bound, and reached the f32 output floor (about 5 µm for points up to 100 m away)
  with no swimming. Its ALU cost is about twice an f32 subtraction, a negligible amount.
- hi/lo pairs are as good near Earth but lose precision with distance from the origin (0.11 mm
  at 1 AU, 15 mm at 53 AU), and fast math changed 316 of 1120 results.

## Decision

### 1. `GpuPos` is a 64-bit fixed-point position per axis

```rust
#[repr(C)] // 24 bytes, align 4; the WGSL struct of the same name has six scalar fields
pub struct GpuPos {
    pub hi: [i32; 3], // ⌊x / UNIT⌋
    pub lo: [u32; 3], // the fraction of UNIT, in 2^-32 steps
}
```

- **Value:** x = hi·UNIT + lo·RESOLUTION, a two's-complement 64-bit integer in units of RESOLUTION.
- **UNIT = 8192 m** (2¹³), so **RESOLUTION = 2⁻¹⁹ m ≈ 1.9 µm**. The `precision` crate defines both as one constant, and a test keeps the WGSL literals in step. Changing the unit is a one-line change plus that test.
- **Envelope:** a position is accepted only if every axis satisfies |x| ≤ 2³⁰·UNIT ≈ 8.8·10¹² m (58.8 AU) from the world origin. Within the envelope, any two positions are less than 2³¹·UNIT apart on every axis, which is exactly what the i32 high part can subtract. Outside it, the GPU's i32 arithmetic wraps silently: an out-of-range object would land at a wrong position, possibly near the camera. So construction rejects such positions, and rejects non-finite values. Hosts that need more space rebase their world origin, as travel between systems already does.
- **Where precision really comes from:**
  - Past about 0.06 AU from the origin, f64 spacing exceeds RESOLUTION, so the f64 API, not `GpuPos`, limits precision.
  - Hosts that keep positions more precisely can build a `GpuPos` from a 64-bit integer (`from_fixed`), or from an anchor `GpuPos` plus a small f64 offset.
- **`GpuPos` is a GPU format, never a file format.** Persist f64, or i64 with an explicit resolution.

### 2. Conversion happens on the GPU, once per vertex or instance

`fixed3_sub(p, origin)` subtracts two fixed-point values exactly, using u32 arithmetic with a borrow, so wrapping is defined on every backend. It converts to f32 once:

- **Under 4096 m on an axis:** the difference fits in an i32, so one conversion. The error is at most half an f32 spacing of the result: the best any f32 render space can do.
- **Farther:** `hi·UNIT + lo·RESOLUTION`, within about two f32 spacings of the result.
- **On Metal** the GPU result is bit-identical to the CPU mirror (`GpuPos::relative_to`), tested. On other backends we promise the error bound, not bits, because integer-to-float rounding is the one step a backend could do differently. No backend other than Metal has been measured.

### 3. Each view gets one origin per reference frame

Render space has world-aligned axes with the camera at the origin (core-model §2). Positions live in a **frame**:

- the world frame (inertial);
- a body-fixed frame (terrain and surface instances), which rotates with its body.

For each (view, frame) pair, the CPU computes one `FrameView`:

```rust
#[repr(C)] // 80 bytes, align 16
pub struct FrameView {
    pub origin: GpuPos,       // the camera, expressed in this frame
    pub _pad: [u32; 2],
    pub axes: [[f32; 4]; 3],  // columns: this frame's axes in render (world) axes
}
```

- **Shaders compute** `render = axes · fixed3_sub(p, origin)`. The subtraction is exact. The f32 rotation is applied to a camera-relative vector, so its error scales with distance from the camera, not with the size of the world.
- **Poses** come from the host as f64 (`Pose { position, rotation }`). `Pose::spin` builds a uniformly rotating frame and reduces ωt modulo 2π in f64 before forming the rotation.
- **CPU work** is O(views × frames), never per instance.
- **Previous-frame data** (for motion vectors) is the same struct, built from the previous camera and pose. No special case.

### 4. Geometry stores integer local offsets

- **Format:** a vertex may store its position as an i32 offset per axis, in units of 2^(shift−19) m, from its chunk's `GpuPos`. `fixed3_add_local(p, local, shift)` adds it exactly, with carry.
- **Extent:** at shift 0, a chunk extends ±4096 m at 1.9 µm resolution. Each step of shift doubles both.
- **Alignment:** a chunk's origin must be a multiple of its local unit (`GpuPos::align`). Then rounding a point to the local grid gives the same absolute position whichever chunk encodes it. `GpuPos::local_offset` refuses a misaligned origin.
- **Seams:** neighbouring chunks that encode a shared edge from the same f64 value, at the same shift, get the same integers and therefore bit-identical render positions. The lab's f32 offsets cracked because each chunk rounded its own sum.
- **Cost:** 12 bytes per vertex, the same as f32.
- **Left to F7:** which shift a chunk uses, and how neighbours at different shifts or resolutions stitch.

Meshes with an ordinary transform keep f32 local vertices: an instance `GpuPos`, plus f32 rotation and scale.

### 5. Procedural coordinates come from the position, not the camera

Noise, texture mapping, placement and wind phase must not swim as the camera moves, or as views with different origins render the same frame. Two WGSL helpers derive coordinates from the fixed-point position alone:

- `fixed3_cell(p, log2_size)`: the integer cell, for hashing and placement;
- `fixed3_periodic(p, log2_period)`: the position modulo a power-of-two period, as f32 metres in [0, period).

Both work in whichever frame the position is in, so body-fixed terrain gets body-fixed noise.

### 6. Vertex positions are `@invariant`

The integer part is deterministic. The projection after it might compile differently in different pipelines, for example a depth prepass and the main pass. Clip-space position outputs are marked `@invariant`. wgpu enables Metal's `preserveInvariance`, and naga emits `[[position, invariant]]`. A conformance test checks a depth prepass followed by an equal-depth pass.

## Consequences

- **Bytes:** 24 per stored `GpuPos`, against 12 for an f32 position. Instances pay this. Vertices don't (§4).
- **Range:** ±58.8 AU per world origin. Beyond that, rebase.
- **Layout:** the WGSL struct must match the Rust layout. Uniform arrays need 16-byte strides, so any struct holding a `GpuPos` pads explicitly, as `FrameView` does. GPU round-trip tests cover this.
- **Where the code lives:** the `precision` crate (level 0) holds the Rust types, the CPU mirror and the WGSL library. Its GPU tests live in `tools/conformance`, because level-0 crates may not depend on `gpu`, not even through dev-dependencies.
- **f64 world coordinates limit cameras far from the origin.** `GpuPos` keeps 1.9 µm anywhere, but anything that passes through an f64 world position is only as precise as f64 there: 30 µm at 1 AU and 1 mm at 30 AU. Measured in `cargo run -p precision --example solar`, with a camera 1.7 m above a pebble on a planet at 30 AU:
  - camera given in world f64: the pebble lands 0.2–0.4 mm off, and a moving camera steps in ~1 mm increments;
  - camera given in the planet's frame (`FrameView::from_origin`): 0.75 µm.

  So the camera and instance APIs must let the host place things relative to a frame, typically the body they are near, as well as in world f64. This changes core-model §5's `Camera { position: DVec3 }`.

## Verified (M3 Max, Metal, 2026-12-10)

All in `tools/conformance` (`cargo test -p conformance`, `cargo bench -p conformance`):

- **Layouts:** `GpuPos` and `FrameView` round-trip through storage arrays, and `FrameView` through a uniform array.
- **CPU mirror:** `fixed3_sub` and `fixed3_periodic` match it bit for bit, and `fixed3_add_local` and `fixed3_cell` exactly, over 25,600 adversarial cases: every scale up to the envelope, pairs straddling unit boundaries, every shift, cell size and period.
- **Shift invariance:** a scene and camera shifted together by a fixed-point amount (whole units, or any value) give bit-identical render-space positions: 0 of 4,096 pairs differ, through `frame_to_render`.
- **Frames:** two views and three frames (world, and bodies spinning at 1 AU) share one dispatch. The worst relative error against f64 truth is 1.2·10⁻⁷. The f32 rotation differs from the CPU mirror in the last bit in 45% of cases, from fused multiply-adds, which is why §2 promises bits only for the subtraction.
- **Seams:** 6,400 shared edge points, encoded by two neighbouring chunks and seen from cameras including some on unit boundaries. Integer local offsets differ in 0. The f32-offset scheme first-light used differs in 5,961.
- **Invariance:** a depth prepass and an equal-depth pass with different vertex code miss 0 pixels on a 256² terrain view, both with and without `@invariant`. Metal didn't need the attribute in this case. It stays, because it costs nothing and other compilers may differ.
- **Cost:** reading and converting 4M positions takes 0.80 ms for f32 positions already camera-relative (16 B), 0.96 ms for one `GpuPos` each (24 B), and 0.82–0.87 ms for a chunk `GpuPos` plus i32 locals (16 B). The conversion is bandwidth-bound: the extra bytes matter, the arithmetic doesn't.
- **CPU:** `GpuPos::from_f64` takes 3 ns and `FrameView::new` 8 ns, so about 1 µs for 16 views × 8 frames.
- **In first-light** (`lab/first-light/README.md`):
  - with skirts off, 64 grazing views at chunk corners show 0 crack pixels with exact positions, against 2,663 with f32 offsets (a mode emulating pre-F2; 11 even with skirts);
  - with 16 views, the CPU `render` call takes a third to a half less than the pre-F2 build (load not controlled), because the per-chunk, per-view offsets are gone;
  - **GPU cost in a real vertex shader** (measured later the same day, once `gpu` had trustworthy Metal timing, `lab/timing-spike`): the pre-F2 and F2 builds with the same timer, alternating, three pairs each. 1 view: 0.98–1.01 → 1.05–1.07 ms; 16 views: 10.8–11.1 → 11.7–11.8 ms. So exact positions cost **6–9% of GPU frame time** on first-light, whose frame is almost all vertex work (2.2M vertices per view, a trivial fragment shader). In a real frame the share will be smaller;
  - golden images: F2 moves 3 of 172,800 pixels by 1/255.

## Rejected

- **i32 sector + f32 offset** (the earlier proposal): its correctness depends on the compiler, it swims, and its static error is 0.1–0.3 mm at the same range.
- **hi/lo f32 pairs:** they degrade with distance from the origin, and fast math changes their results.
- **64-bit integers in shaders** (`SHADER_INT64`): an optional feature, absent from WebGPU and not guaranteed on our targets. Emulating them with two 32-bit words costs little.
- **UNIT = 4096 m:** its all-pairs envelope is ±29 AU, short of Neptune's orbit. Resolution doesn't decide between the two, since 4k and 8k both reach the f32 floor.
- **UNIT = 65536 m:** 15 µm resolution swims by 8.5 µm unless each view also subtracts the camera's residual. It also gives moving objects near the camera about 0.4 px of jitter at 4K.

## Open

- Measure on Vulkan and DX12 once we have those machines.
- Reduce the vertex cost if it matters once frames have real shading: only vertices on chunk edges must take the exact path (they are the only ones two chunks share). Interior vertices could use the chunk's exact render-space origin plus an f32 offset, computed once per chunk per view, for example by F6's culling pass.
- The camera and instance API (core-model §5): world f64 plus a frame-relative form.
- F7: the chunk shift policy and stitching across levels.
