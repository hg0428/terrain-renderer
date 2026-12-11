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
