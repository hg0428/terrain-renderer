# precision-spike (lab, F2)

How precisely, deterministically and cheaply does the GPU turn an exact position into a
camera-relative f32 position? This experiment compares the candidate representations for
`GpuPos` and settles open decision 5 (the unit, or "sector size"). The result is recorded in
[decision 0004](../../docs/decisions/0004-precision.md).

```sh
cargo run -p precision-spike --release
```

Measured on an Apple M3 Max (Metal, macOS 27.2) on 2026-12-10. wgpu compiles MSL with Metal's
default settings, which include fast math, and enables `preserveInvariance`
(`wgpu-hal-31.0.1/src/metal/device.rs`). No other backend has been measured.

## Variants

Each runs on the GPU and is mirrored on the CPU with the same f32 and integer operations in the
same order. A bitwise mismatch therefore means the GPU compiler changed the arithmetic.

| Name | Stored per position | Shader conversion |
|---|---|---|
| `f32` | f32 ×3 | `p − c` |
| `hilo` | f32 hi + f32 lo | `(p_hi − c_hi) + (p_lo − c_lo)` (a pair, as in Unreal's LWC) |
| `hilo-2diff` | same | hi difference plus its exact error term (two-diff), then lo |
| `float S A` | i32 sector + f32 offset, \|offset\| ≤ S/2 | `(p_sec − c_sec)·S + (p_off − c_off)`: the core-model §2 proposal |
| `float S B` | same | `(p_off + (p_sec − c_sec)·S) − c_off`: sector shift first |
| `float S B+res` | same | B, minus the camera's f64 rounding residual |
| `fixed S` | i32 hi = ⌊x/S⌋ + u32 lo = fraction·2³² (a 64-bit fixed-point number) | 64-bit subtraction with borrow in u32, converted to f32 once |
| `fixed S+res` | same | the same, minus the camera's residual |

## Results

Accuracy: |GPU render-space position − f64 truth|. Columns give the camera's distance from the
origin. Cells give the worst absolute error over 16 directions × 6 distances (1 mm to 100 m).
`far rel` is the worst relative error for points 1 km to 1000 km away (cameras out to 19 AU).
`mismatch` counts cases where the GPU differs bitwise from the CPU mirror, and `over bnd` counts
cases above the analytic error bound, of 1120 cases per variant.

| | origin | Earth | GEO | Moon | 1 AU | 19 AU | 53 AU | far rel | mismatch | over bnd |
|---|---|---|---|---|---|---|---|---|---|---|
| f32 | 0.030 mm | 502 mm | 3 m | 22 m | 100 m | 100 m | 100 m | 1.2e1 | 0 | – |
| hilo | 7.5 µm | 5.9 µm | 7.1 µm | 6.5 µm | 0.113 mm | 5.0 mm | 14.9 mm | 4.0e-6 | 316 | – |
| hilo-2diff | 7.5 µm | 5.9 µm | 7.1 µm | 6.5 µm | 0.113 mm | 5.0 mm | 14.9 mm | 4.0e-6 | 349 | – |
| float 1k A | 0.030 mm | 0.038 mm | 0.042 mm | 0.048 mm | 0.031 mm | 0* | 0* | 9.4e-8 | 208 | 20 |
| float 1k B | 0.030 mm | 0.038 mm | 0.042 mm | 0.048 mm | 0.031 mm | 0* | 0* | 9.4e-8 | 0 | 0 |
| float 4k A | 0.030 mm | 0.129 mm | 0.117 mm | 0.057 mm | 0.113 mm | 0* | 0* | 1.7e-7 | 180 | 14 |
| float 4k B | 0.030 mm | 0.129 mm | 0.117 mm | 0.057 mm | 0.113 mm | 0* | 0* | 1.7e-7 | 0 | 0 |
| float 4k B+res | 0.017 mm | 0.081 mm | 0.070 mm | 0.040 mm | 0.075 mm | 0* | 0* | 1.5e-7 | 0 | 0 |
| float 8k A | 0.030 mm | 0.268 mm | 0.297 mm | 0.234 mm | 0.226 mm | 0* | 0* | 4.7e-7 | 171 | 13 |
| float 8k B | 0.030 mm | 0.268 mm | 0.297 mm | 0.234 mm | 0.226 mm | 0* | 0* | 4.7e-7 | 0 | 0 |
| float 64k B | 0.030 mm | 0.974 mm | 1.98 mm | 1.94 mm | 2.19 mm | 1.09 mm | 2.44 mm | 2.0e-6 | 0 | 0 |
| **fixed 4k** | 4.2 µm | 4.8 µm | 3.8 µm | 4.8 µm | 0* | 0* | 0* | 6.1e-8 | **0** | **0** |
| **fixed 8k** | 5.3 µm | 6.5 µm | 4.0 µm | 5.8 µm | 0* | 0* | 0* | 7.2e-8 | **0** | **0** |
| fixed 64k | 0.021 mm | 0.019 mm | 0.017 mm | 0.020 mm | 0.011 mm | 0* | 0* | 6.0e-8 | 0 | 0 |

\* Not accuracy. Far from the origin the f64 inputs are coarser than these formats: f64 spacing
is 30 µm at 1 AU and 2 mm at 53 AU. Test points then land exactly on representable values. Past
about 0.06 AU from the origin, the f64 API, not `GpuPos`, limits precision.

For fixed 4k and 8k, the near errors equal the rounding of the f32 result itself (half an f32
spacing at 100 m is 3.8 µm per component). No f32 render space can do better.

Swimming: the camera moves in 0.1 mm steps for 10 cm across a unit boundary near Earth radius,
and the points stay still. The table gives the worst step-to-step change of a point's error, for
points 0.6 m, 6 m and 60 m away, as "elsewhere / at the crossing step".

| | swimming |
|---|---|
| hilo, hilo-2diff | 3.0 µm / 0.8 µm |
| float 1k A, B | 22 µm / 8 µm |
| float 4k A, B | 100 µm / 22 µm |
| float 8k A, B | 144 µm / 100 µm |
| float 64k A, B | 1.85 mm / 0.1 mm |
| float any B+res | 3.0 µm / 0.8 µm |
| **fixed 4k, 8k** | **3.0 µm / 0.8 µm** |
| fixed 64k | 8.5 µm / 6.8 µm (3.0 / 0.8 with +res) |

3.0 µm is the f32 output floor at 60 m. The f32 row is left out: the 10 cm path never crosses its
0.5 m spacing at Earth radius, so it understates the problem.

Range: camera at +R, point at −R. Every variant with an i32 high part fails, with relative
error ~1, once the two are 2³¹ units apart (4k: R > 29 AU; 8k: R > 59 AU; 64k: R > 472 AU). The
i32 wrap is silent: an out-of-range point lands at a wrong position, which may be near the
camera.

Cost: each thread converts 256 positions held in registers, timed as the median wall time of
one dispatch. The loop also builds its own inputs, so these are rough upper bounds, not a
ranking.

| | per conversion (one vec3) |
|---|---|
| f32 | 6.5 ps |
| float B | 8.5 ps |
| fixed | 13.7 ps |

At one conversion per instance or vertex, a million conversions cost at most ~15 µs per view.
The real cost is bytes: 24 per `GpuPos` against 12 per f32 position. Integer local offsets
(decision 0004) avoid that for vertices.

## Findings

1. **The float-offset sector proposal depends on the compiler.** Form A is the formula in
   core-model §2. In 13–20 of 1120 cases, Metal compiled it into something that breaks the
   bound of the written expression, and in ~170 cases the result differs from the CPU. Form B
   happened to survive bitwise here. Nothing guarantees that on another driver or compiler
   version.
2. **Float offsets also swim.** The camera's offset is rounded to f32 spacing at |offset| ≈ S/2,
   so static points move by up to 0.1 mm per camera step at 4k. Subtracting the camera's residual
   fixes the swimming, but not the point's own static encoding error (0.08 mm at 4k).
3. **Fixed point is exact until the last step.** The difference of two fixed-point positions is
   computed exactly in integers. The only rounding is the final conversion to f32. Its GPU
   results matched the CPU bitwise in every case. Its accuracy is the f32 floor, with no
   swimming, at about twice the ALU of a plain subtraction (negligible).
4. **hilo pairs** are as accurate near Earth but degrade with distance from the origin
   (0.11 mm at 1 AU, 15 mm at 53 AU). Fast math changes their results (316 mismatches).
   Two-diff error terms add nothing here.
5. **Unit choice** for fixed point trades resolution (S·2⁻³²) against range (pairs < 2³¹·S
   apart). 4k: 0.95 µm and 59 AU apart; 8k: 1.9 µm and 118 AU; 64k: 15 µm and 945 AU, but it
   swims 8.5 µm unless the camera's residual is subtracted. Decision 0004 takes 8k.

## Not measured

- Backends other than Metal. Integer arithmetic is portable. naga already emits signed
  add, subtract and multiply through unsigned types in MSL, so wrapping is defined. Integer to
  float conversion rounding is the one step that could differ.
- Cost inside a real vertex shader, where bandwidth dominates.

## Terrain placement and shared edges

Can two patches compute their shared positions independently without opening a crack? Can the GPU generate the positions from a grid and a height instead of a vertex array?

```sh
cargo run --release -p precision-spike -- --terrain-seams
```

**Decision, 2026-12-12.** Use one address for a shared sample. Keep the full fixed-point path as the reference and fallback. The grid with split elevation is the candidate for the first GPU page experiment. A float displacement added to each patch's separately rounded camera-relative origin failed. So did rounding a shared sample to a grid chosen independently by each patch.

Apple M3 Max, Metal. The compute test uses the renderer's cube addresses, fixed-point library and 16-quad layout. It checks all six faces and all four edge directions, coarse levels 0, 6, 10, 11, 12, 13, 16 and 20, and ratios 1, 2, 4, 8 and 16. Each shared endpoint is tested near 0.3 m, 100 m and 32 km. The 119,880 paired observations include repeated corners and distances. A mismatch is a bit difference in at least one camera-relative component.

The separate raster test uses the production stitch indices and a synthetic snow drift with directional light about 3° above the tangent plane. It draws 80 orthographic crops per method on the +X face, with four subpixel phases, then 80 more at 0.5 m across. Each crop is 960×540. The ordinary crops had zero uncovered pixels for every method. The macro crops exposed a real gap. See `target/precision-seams/edge-comparison.png` for the exact, float and split-grid crops, left to right. The magenta clear colour marks uncovered pixels. The sheet magnifies the same 160×90 region three times by nearest neighbour.

| Method | Mismatched pairs | Largest gap, m | Macro holes, pixels | Ordinary RGB8 RMS difference | Max channel difference |
|---|---:|---:|---:|---:|---:|
| Full fixed position | 0 | 0 | 0 | 0 | 0 |
| Float local offset | 97,648 | 0.625 | 4,967 | 0.048496 | 53 |
| Local integer, shift per patch | 22,994 | 0.005546 | 0 | 0.003219 | 1 |
| Local integer at shift zero, full position otherwise | 0 | 0 | 0 | 0 | 0 |
| Height rounded to 16 bits between each patch's own extrema | 65,373 | 0.002013 | 0 | 0.058088 | 1 |
| Height on shared millimetre grid | 0 | 0 | 0 | 0.328744 | 26 |
| Shared cell grid | 0 | 0 | 0 | 0.080189 | 27 |
| Shared cell grid with split elevation | 0 | 0 | 0 | 0.048380 | 27 |

RMS compares the three encoded output channels with the full fixed-position result across ordinary crops. The score includes subpixel raster changes. A small mean can hide an obvious line. Independent 16-bit ranges are unsafe for final decoded border samples. An integer format on disk remains possible when the decoder produces identical border values.

**How the candidate works.** A dyadic sample belongs to one level-13 cell regardless of which draw asks for it. On a face edge or corner the lowest incident face ID wins. The host builds a fixed-point centre and quadratic coefficients from nine points on the existing tangent warp. The GPU computes the displacement from the centre and adds height in the local radial direction. The split version moves the nearest multiple of 1,024 metres in integer steps before adding the small residual. This keeps f32 operations near zero. One lab cell record is 144 bytes.

| Distance from the full fixed reference over 18,432 additional samples | Median | p99 | Worst |
|---|---:|---:|---:|
| Shared grid | 0.245 mm | 0.843 mm | 1.207 mm |
| Split elevation | 0.040 mm | 0.107 mm | 0.173 mm |

The second sweep samples levels 8 through 30 on six faces, heights from −11 to +9 km and a camera 2 m above the sample. The 2 mm and 0.25 mm regression thresholds guard this sample set. They are empirical. The height range and Earth radius keep the shader's local offsets inside ±16,384 m per axis. Other scales need a range check and fallback.

**Still open.** The lab supplies addresses and coefficients from the CPU. Its comparison packets carry several encodings for one point and cannot measure production bandwidth. Before adopting this path, derive addresses from a grid vertex ID, measure actual cell reuse and GPU cost, and exercise real page fallback and moving morph boundaries. Mixing two position methods on opposite sides of an edge is unverified. Adjacent draws must agree on the owner, decoded height, morph and position evaluation. Repeat on the actual colour and shadow pipelines.

## Cube-to-sphere mapping

Does a more uniform projection justify changing the cooker and all existing tile addresses?

```sh
cargo run --release -p precision-spike -- --cube-mapping
```

**Decision, 2026-12-12.** Keep the tangent warp for the first terrain pages. The comparison uses the documented [COBE spherical cube equations, §5.6.2](https://arxiv.org/pdf/astro-ph/0207413#page=23), cross-checked against [WCSLIB's coefficients](https://github.com/astropy/astropy/blob/main/cextern/wcslib/C/prj.c#L6864-L6875). The original research note calls a mapping “relaxed” without giving its formula. COBE CSC is the specific approximate equal-area candidate measured here. [PROJ distinguishes it from QSC](https://proj.org/en/stable/operations/projections/qsc.html). The lab solves equation 172 numerically in f64 to avoid error from a second polynomial fit.

Apple M3 Max, release CPU, 512×512 cells on the +X face. Each area sums the solid angles of the two triangles. The two singular values of the averaged edge vectors quantify directional stretch, including shear. Shape is their ratio. Peak stretch divides the largest singular value by the square root of mean solid angle. CPU costs are median times per point over seven full passes, excluding face selection, I/O and height sampling.

| Projection | Max/min area | Shape p99 / worst | Peak stretch | UV to direction | Direction to UV |
|---|---:|---:|---:|---:|---:|
| Normalized cube | 5.176 | 1.652 / 1.730 | 1.382 | 1.14 ns | 0.86 ns |
| Current tangent | 1.412 | 1.617 / 1.729 | 1.252 | 12.03 ns | 6.22 ns |
| COBE CSC | 1.214 | 1.565 / 1.726 | 1.415 | 65.26 ns | 2.51 ns |

COBE improved area uniformity and the direction-to-UV lookup. Its largest directional spacing was 13% higher for this grid. The inverse solve took at most four Newton updates on the sampled points. No cell folded, face areas summed to 2π/3, and round trips differed by under 12 nm at Earth radius. No whole-cook or GPU timing is implied. The earlier 1.4× figure describes area variation in the tangent projection. It is not the maximum cell aspect ratio.

## Indexed geometry and packed shading frames

Can we cut vertex storage without losing highlight stability? Does manually unpacking 128 triangles per instance pay for itself?

Run `cargo run --release -p precision-spike -- --geometry` from the renderer root. `--geometry-check` runs the same image checks without timing. The outputs in `target/geometry/` are `reference.png`, `compact.png` and absolute RGB error amplified 64× in `error-x64.png`.

### Geometry result, 2026-12-12

Keep hardware indexing as the baseline. For regular terrain use a shared index template and derive the sample address. On this grid that needs **768 bytes total** for topology, against 6,524,928 bytes for local triangles plus remaps or 14,155,776 bytes for global u32 indices at the larger size. Those are logical stream sizes. The experiment keeps all alternatives resident together. The 12-byte position stream is useful for separating access by pass, but showed no speedup here.

M3 Max, Metal, release, 1920×1080. Two process runs. Each entry gives the two GPU submission times in ms, nearest-rank percentiles. No uploads or readbacks inside the timing loop.

| Vertex path | 294,912 triangles p50 | 1,179,648 triangles p50 | 1,179,648 triangles p95 |
|---|---:|---:|---:|
| Hardware u32, 48 B stride, position only | .1104 / .1119 | .3506 / .3532 | .9670 / .9180 |
| Hardware u32, 12 B stride | .1114 / .1188 | .3652 / .3600 | .8678 / .8595 |
| Shader reads global u32 | .2028 / .2100 | .5796 / .5836 | 1.3085 / 1.2564 |
| Shader reads local u8 then u32 remap | .1996 / .2143 | .5731 / .5232 | 1.3288 / 1.3128 |
| Hardware shared u16 then u32 remap | .1128 / .1156 | .3642 / .3641 | 1.0405 / .9982 |
| Hardware shared u16 then grid arithmetic | .1093 / .1137 | .3697 / .3570 | .9921 / .9450 |

One draw per submission. 64×36 or 128×72 pieces of 8×8 quads cover the screen once. Each has 81 vertex references and 384 triangle corners. The last five paths fetch float3 positions from storage. All draw the same triangles in the same order with reverse Z, D32 and a flat provoking-vertex tag in RGBA8. Every pixel must match the baseline tag and coverage. A second pass packs fragment depth bits into RGBA8 and checks those too. The tag does not identify a unique primitive. Each round submits all six paths, alternating direction and rotating the starting slot, then drains every submission. Discard 10 rounds and retain 120 per path. Tail variance is large. Don't rank close indexed variants by these medians.

Both unindexed paths were slower, even with unpacking removed. The test isolates the cost of drawing corners this way without attributing it to a particular hardware cache. Irregular meshes still need a comparison of hardware indexing, mesh shaders and manual pulling on the same visible pieces. Include culling, partial pieces, primitive IDs and actual material work. The grid trial reads precomputed positions and says nothing about height page sampling cost.

Explorer already shares index ranges by edge mask in `crates/terrain/src/gpu.rs`. Its 16×16-quad patches use up to 3,072 bytes of u16 indices per pattern. The 768-byte figure above applies to the unstitched 8×8 lab grid only. Preserve the transition cache when switching from a base vertex in the CPU-built arena to a page address. Replay every active edge mask and compare coverage across face and level boundaries before measuring the page path.

### Shading result

On a sphere the 24-byte layout kept the maximum error to one RGB8 code per channel in both runs. Position stays float3. The second 12 bytes contain octahedral snorm16×2 normal, 15-bit tangent angle, handedness, one basis selector and unorm16×2 UV. Saving the selector prevents a rounded normal changing the tangent basis. The UV box here spans one tile. A 2048-wide texture has about 0.031 texel between codes.

Compare against the original 48-byte vertices across both hemispheres with opposite tangent signs, 24 light directions each. Red measures a narrow anisotropic highlight plus normal response, green the signed bitangent response, blue a UV sinusoid. Over 38,023,872 covered samples RMS was 0.02886, 0.03282, 0.28491 codes. Maximum changes in signed error between successive angles were 1, 1, 0. The regression check requires matching coverage, peaks ≤2, successive differences ≤3 and RMS ≤0.1, 0.1, 0.4 respectively. These limits guard this synthetic signal only. Before selecting a production format, compare the material reference set in HDR, including grazing coated lobes, mirrored seams, mip transitions, tiled UV fallback and camera motion.
