# Heightfield tracing coordination

Status: **coordination draft from the slice-1 lab, not production integration**. The measurements and artifacts are in [lab/heightfield-tracing](../../lab/heightfield-tracing/README.md). This document defines what the terrain, tracing and lighting owners need to agree before `crates/terrain` or `crates/lighting` are changed.

## Decision summary

The lab supports the existing cached design and rejects per-frame full-screen direct tracing:

- The persistent hierarchical tracer matched the exact leaf-by-leaf reference on 2,000 deterministic real-terrain rays with zero boolean mismatches and zero closest-hit distance error. CPU cost fell from roughly 102–106 µs/ray to 1.4–1.7 µs/ray across repeated release runs.
- The GPU version is correct on the validation sample but costs **7.99 ms median** for exact closest-hit tracing and **8.28 ms median** for boolean tracing at 1920×1080 over a worst-case full-screen receiver set. Direct tracing cannot be the routine per-pixel path.
- Raw horizon taps can be cheap when the working set is view-local and tiled: a packed-u8 3D-texture sun lookup is within noise of the input/output-stream baseline in the coherent camera-view measurement. Large whole-crop horizon textures are not free, and raw 24-direction sky integration is not viable at 1.2–1.7 ms.
- The new positive result is the preintegrated sky term. A 20 m RGBA8 cosine-visibility/bent-normal cache reached cosine MAE about 0.0035 at 128–256 directional samples, rendered combined p95 error about 0.0026 in the static lab view, and cost only about **0.021 ms marginal** over the conservative stream baseline. Broad sky visibility should be a two-dimensional preintegrated surface product, not repeated horizon integration.
- Sun shadows remain the blocking problem. A 32-azimuth/20 m horizon page is much more accurate than 80 m, and storing the horizon-forming feature distance enables a promising near/far ownership experiment. However, even in the best idealised camera-view case the pre-compacted sparse direct dispatch costs about **0.62 ms median** at 1920×1080 before the horizon tap, classification/compaction or production cascade interaction. A trivial same-shape dispatch control already measures about **0.17 ms** in isolation. Sparse refinement is therefore still over the strict 0.3 ms budget.
- The idealised near/far experiment is not a production claim: current cascades are view-distance based, end around 1 km, have finite resolution/bias, and do not provide an exact per-receiver near-occlusion oracle. The ownership contract must be designed explicitly.

Therefore: continue with cached heightfield products and a shared tracing backend, but do **not** declare the sun-shadow architecture production-ready. Preintegrated sky visibility is ready to move toward a production-interface experiment; marginal sun refinement needs algorithmic/scheduling work or a larger explicitly approved budget.

## Budget inconsistency to resolve now

Resolved 2026-12-12: the plan and the lighting sketch both say 0.3 ms. The gap between that and the measured sun refinement is now an owner decision ([plan §10](../plan.md#10-decisions-that-are-the-owners), item 8).

The documents currently disagree or are stale:

- `docs/plan.md` line 323 budgets **0.3 ms** for “Far shadows and sky visibility taps”.
- `docs/design/lighting-and-media.md` line 50 says 0.3 ms while parenthetically claiming plan §8 gives 0.5 ms, and line 125 says “Plan §8 wins: 0.5 ms heightfield tracing”.

Until the plan owner edits the budget, use **0.3 ms p95 at 1920×1080 for runtime taps** as the stricter contract. Treat horizon-page baking and streaming updates as a separate amortised cost that needs its own line in the streaming/update budget; do not hide it inside the 0.3 ms tap number. If the intended budget is actually 0.5 ms, update `docs/plan.md` and this document together.

## Ownership and crate layering

Add a planned `trace` crate at **level 3** beside `lighting`, `render-core`, `material` and `cull` in `tools/check-layers` and the architecture documentation. The dependency direction must be:

```text
trace (level 3)        owns the ray/query interface and backend composition
lighting (level 3)     consumes trace through that interface
terrain (level 4)      implements/registers the terrain heightfield backend
```

`trace` must not depend on `terrain`: level 3 cannot depend on level 4, and doing so would make the generic interface know one particular backend. Instead `terrain` depends on `trace` and registers a backend implementation. This preserves the rule that a crate depends only on its own level or below. Only `gpu` reaches wgpu; compute shader source can live beside the backend or in `shaders`, but device/pipeline access goes through `gpu`.

### Interface shape

Follow foundations §5 exactly: one ray interface, four questions, backends combined rather than chained. The terrain backend should implement at least:

```text
closest_hit(ray, footprint) -> Hit | Miss | DegradedHit | Unknown
is_clear(ray, footprint) -> Clear | Blocked | Degraded answer | Unknown
transmittance(ray, footprint) -> colour/confidence; opaque terrain is 0 or 1
returned_radiance(ray, footprint) -> not terrain's job alone; use the shared surface function
```

Do not implement four unrelated shader paths. A hit needs enough identity to enter the shared terrain surface function: tile key, cell/triangle or patch coordinates, position, normal/height revision, and the finest pyramid level actually used. A degraded answer must say so. If the required detail page is absent, the backend may answer from a resident ancestor only when that answer is conservative for visibility; otherwise it returns unknown/degraded rather than manufacturing light.

Rays carry footprint. The implementation may initially use footprint only to select pyramid level, but the interface must not omit it: GI, reflections and the path tracer need it for texture filtering and level-of-detail decisions.

## Height-pyramid data required from terrain

The terrain owner remains the source of truth for height semantics. The tracing backend must not resample bare elevation independently.

### Height value

The traced height is the same snow-inclusive height used by geometry, shadows and queries:

- `TerrainSurface::height_m()` is `ground_m + snow.depth_m` (`crates/terrain/src/surface.rs` lines 51–54).
- `Patch::position` places that height radially (`crates/terrain/src/asset.rs` lines 128–131).

Any snow transport, melt, compaction or asset replacement that changes `snow.depth_m` or `ground_m` increments a height revision. The min/max pyramid and dependent horizon pages are invalid until rebuilt for the affected tiles. Bare-ground-only tracing is a correctness bug whenever snow depth displaces the rendered surface.

### Per-tile pyramid

Current cooked tiles have 16 quads per edge and 17×17 shared grid samples. For each resident tile the tracing product needs:

1. the snow-inclusive vertex heights, or a reference to the already resident surface page rather than a copy;
2. exact conservative min/max over cell blocks of size 1, 2, 4, 8 and 16 cells;
3. the tile's own height min/max and the subtree max/min needed for conservative degradation;
4. a revision and residency generation.

For one 16×16 tile, the within-tile min/max levels contain 256+64+16+4+1 = 341 nodes. At two uncompressed f32 values per node this is about 2.7 KiB per tile before packing, excluding the vertex heights. Compression is a later measurement. If angles/heights are quantized, quantization must be outward (minimum down, maximum up) so it cannot create false light.

The existing `TileInfo::bounds` sphere is useful broad culling metadata but is not a substitute for height min/max: it conflates horizontal extent and vertical range and would force excessive refinement. The cook should emit explicit snow-inclusive subtree height bounds.

### Cross-tile/global pyramid

A search inside one tile loses exactly the long cross-tile shadows this system exists for. The backend needs a coarse always-resident global pyramid derived from the tile tree, plus a way to descend into resident detail pages. Minimum contract:

- root/coarse height pages and subtree maxima are permanently resident;
- detail min/max pages stream with the terrain pages they describe;
- eviction of detail never evicts the conservative ancestor bound;
- the tracer reports the finest level used, so validation can distinguish real detail from coarse fallback.

Residency cannot be only the camera frustum. Distant ridges and off-camera casters throw shadows into the view. The streaming requester needs a shadow/horizon footprint: coarse tiles along the sun azimuth and skyline directions, prioritised by their possible horizon angle. The first implementation may conservatively keep a broad ring/coarse pyramid resident, but it must measure memory rather than assume the visible cut is enough.

## Geometry contract still to be settled by the terrain owner

The lab traces exact bilinear cells in a planar orthographic crop. Production terrain is not that surface:

- positions are radial on the cube sphere;
- raster geometry is triangulated grid geometry, while the lab solves bilinear patches;
- Earth curvature is material at 50–100 km;
- page boundaries and cube-face seams must use the shared bit-identical sample positions.

Before production implementation, terrain and tracing owners must choose and validate one of these contracts:

1. trace the same triangle pair the rasteriser draws inside each cell;
2. trace bilinear patches everywhere and change/justify geometry evaluation to match;
3. trace a conservatively padded bilinear or triangular surface with a measured maximum geometric deviation.

Do not mix them silently. Shadow detachment, silhouette holes and self-intersection acne are otherwise inevitable. The lab's exactness numbers do not answer this production geometry question.

The planar lab also does not solve radial/cube-sphere traversal. The production design needs either a body-local 3D DDA over heightfield prism cells or a tiled local-frame formulation with a proven curvature/error bound. A 50 km horizontal distance already has order-100 m Earth-curvature sagitta, so ignoring curvature is not a defensible long-range approximation.

Precision is part of the same geometry contract. In the planar lab, absolute f32 coordinates around 40 km made a micron-scale traversal epsilon round away; marginal grazing rays iterated pathologically until the epsilon was raised to 2 cm. After the fix, GPU and CPU mean node tests agree and validation overflow is zero. Production rays must therefore be represented in origin-relative/tile-local coordinates, and validation must include long grazing rays and report worst node counts/overflows—not just boolean mismatches.

## Horizon pages and lighting integration

The lab supports the existing direction in `docs/design/lighting-and-media.md`: horizon-angle maps are cached products of the heightfield backend, not a separate hand-written provider heuristic.

### Horizon page format

Start from the measured format, but treat texel density and memory as unresolved design variables rather than fixed constants:

- 32 azimuths by default for sun-critical pages, with 16 only as a measured memory-saving fallback;
- 8-bit outward-quantized signed elevation angle per azimuth. The lab encoding uses levels 0–254 over ±90° so zero is representable and reserves byte 255 for a future no-data marker;
- one conservative upper-bound distance code per angle is the current **experimental** metadata. It records the horizon-forming feature distance and is useful evidence about ownership, but it is not a sufficient conservative ownership proof because a lower far horizon can hide behind the nearer maximum under interpolation. A production candidate may instead need a separate far-only horizon layer or explicit uncertainty/occluder-range metadata;
- texel size chosen by terrain detail/LOD. The 80 m cache still leaves visible terminator regions in the lab view; 20 m is the first measured configuration that reduces most residual error to thin ridge/terminator features. This does not mean 20 m is affordable everywhere;
- revision keyed to the snow-inclusive height pyramid revision;
- maximum trace distance recorded in page metadata.

Memory is a first-order constraint. At 32 azimuths a 128×128 tile needs 512 KiB for packed angles alone; adding one distance byte per angle makes roughly 1 MiB/tile before compression/metadata. A 20 m packed crop-scale page pair is about 268.7 MB for the 40.96 km lab crop. Production therefore needs a LOD/ring hierarchy, compression, narrower distance encoding, or a different ownership representation. Do not approve the format only because the lab crop fits on disk.

The GPU tap measurements sharpen the locality requirement. A whole-crop 20 m packed angle texture is 134.2 MB even before distance metadata. With receivers spread uniformly over that crop, the u8 sun tap cost 0.986 ms versus a 0.586 ms synthetic stream baseline. With compacted primary-hit receivers from the lab camera, it cost 0.410 ms versus a 0.415 ms baseline. Production pages must therefore be small, local and resident; the tap can be cheap in a coherent view, but a large uncompressed working set is not free. The whole-crop lab texture also required edge cropping because its vertex-inclusive width is 2049 and Metal's texture dimension limit is 2048; production tile pages are far below that limit.

The 8-bit angle depth itself is supported. Conservative upward quantization at 80 m reduced false-lit rays from 0.716% to 0.521% while increasing false shadows from 1.009% to 1.481%; cosine MAE moved only from 0.00682 to 0.00764. Increasing azimuths from 16 to 32 reduced false-lit errors with occluders beyond 500 m. Reducing texel size from 80 m to 20 m at 32 u8 azimuths reduced binary error from 1.66% to 0.911%, false light from 0.277% to 0.146%, cosine MAE from 0.00686 to 0.00494, and mean bent-normal error from 0.559° to 0.390°.

### Derived sky terms

Do not perform 24 manual horizon lookups per pixel in the routine lighting path. The lab measured 1.468 ms median for manual f32 lookups and 1.185–1.682 ms with packed texture filtering depending on azimuth count. Instead, bake/update a two-dimensional preintegrated sky product with the heightfield page. This is possible because the surface normal of a single-valued heightfield is itself a function of horizontal position.

The measured candidate texel is RGBA8:

1. cosine-weighted broad sky visibility in one byte;
2. octahedral-encoded bent normal in two bytes;
3. one reserved byte for page quality, revision packing or a future confidence/scale term.

A 128×128 tile is about 64 KiB before metadata. The production texel density should follow the terrain/LOD normal field rather than the raw horizon-page density. In the lab's 10 m source crop, 20 m texels are the current quality/performance candidate:

- 256-sample bake versus 256-sample direct truth: cosine MAE 0.00347, p95 0.0121, bent mean error 0.55°;
- 256-sample bake versus 512-sample truth: cosine MAE 0.00355, so this is close to the measured spatial-interpolation floor;
- static-view combined display error versus a 128-sample direct-sky reference: mean 0.000644, p95 0.00261, max about 0.0353;
- GPU texture tap: 0.615 ms versus a 0.594 ms synthetic input/output-stream baseline, or about 0.021 ms marginal median, with GPU/packed-CPU mean visibility difference 5.6e-5.

These are not acceptance numbers: they are one static crop/view, the maximum error still occurs at high-frequency creases, and production paging/bias/temporal stability are unproven. They are strong enough that the sky interface should be designed around a preintegrated surface term. Fine surface-normal/contact occlusion remains the job of screen-space AO and the temporal core; exactly how those terms multiply is a lighting-owner decision validated against the path tracer.

The receiver bias must be explicit. The lab bake and shading path both use a surface-normal offset in the preintegrated experiment. In this 10 m crop, varying the truth offset from 3 cm to 12 cm changed cosine MAE by only about 1.5e-5, but that does not license an implicit or inconsistent bias at production snow/terrain detail scale.

### Sun shadows and marginal rays

The baseline sun algorithm remains:

1. interpolate horizon angle at receiver position and sun azimuth;
2. accept the cached binary answer outside a measured angular error margin;
3. directly trace marginal rays through the height pyramid;
4. record refinement count, node/leaf work, false-lit/false-shadowed rates and GPU cost separately.

Refinement is required, not optional. Even the improved 20 m/32-azimuth conservative-u8 cache has nonzero error. In the fixed-sun stress sample (2,048 uniform surface rays, elevations 5–30°):

| cache/margin | refined | residual false-lit | residual false-shadowed |
|---|---:|---:|---:|
| 80 m, 2° | 10.5% | 5, all within 500 m | 10 |
| 20 m, 1° | 4.98% | 3, all within 2 km | 6 |
| 20 m, 2° | 10.25% | 1, within 500 m | 2 |
| 20 m, 4° | 20.1% | 0 observed | 0 observed |

The rendered static view shows the same quality frontier. Against exact sun visibility, the 80 m/2° hybrid produced 2,919 false-lit and 18,039 false-shadowed pixels; 20 m/2° reduced that to 706 and 770 pixels. This is a major improvement but still not strict correctness.

The new distance-aware experiment stores the horizon-forming feature distance and models an ideal near cascade as an exact oracle. If the near cascade is blocked, the receiver is already shadowed. If it is clear and every interpolated horizon endpoint was formed inside the horizontal cascade range, the experiment skips the far decision/refinement entirely. This is deliberately an optimistic ownership heuristic, not a conservative proof: the stored distance belongs to each endpoint's maximum horizon, and a lower far horizon can still become visible through spatial/azimuth interpolation error. A correct production variant needs a separate far-only horizon layer, a range/uncertainty representation that bounds lower far horizons, or explicit refinement in that case. Under that **idealised and non-conservative** architecture at a 1° margin:

| ideal near range | uniform stress refined rays | residual false-lit | mean node tests/refined ray |
|---:|---:|---:|---:|
| 500 m | 3.66% | 1 in the 500 m–2 km bin | 55.1 |
| 1 km | 3.08% | 0 observed | 50.4 |
| 2 km | 2.49% | 0 observed | 44.1 |

In the rendered lab view, ideal 1 km ownership reduced refined hit pixels to 0.264% and left only 13 false-lit plus 580 false-shadowed pixels out of 1,430,223 terrain-hit pixels. This is the best measured quality result, but it is neither a production claim nor a conservative correctness result. Current cascades are camera/view-distance based, end around 1 km, are finite-resolution/biased maps rather than exact ray oracles, and do not cover every receiver/occluder pair implied by the experiment; additionally the distance-code skip is heuristic for the reason above.

Cost is still blocking. In the camera-view sparse benchmark at 24° sun and 1° margin, the ideal-1 km case selected only 3,902 rays (0.273% of valid terrain receivers), yet the isolated pre-compacted dispatch cost 0.619–0.625 ms median and about 1.0–1.2 ms p95. A trivial same-shape write dispatch cost 0.168 ms median, exposing the small-dispatch floor in the measurement. Even treating that floor as measurement overhead, the marginal traversal cost is roughly 0.45 ms before the horizon tap, classification/compaction, indirect dispatch, residency and real frame integration. Without cascade ownership the same camera-view experiment selected 3.92% of valid receivers and cost 1.18–1.41 ms median.

The design therefore needs one or more real cost reductions before implementation:

- temporal or spatial amortisation of marginal rays so small batches do not dominate latency;
- error-aware margins or reconstruction rather than a uniform angular margin;
- multi-scale near/far ownership that matches the actual cascade design instead of an oracle, likely using a far-only horizon layer or conservative occluder-range/uncertainty metadata rather than the lab's argmax-distance skip;
- a lower-memory/faster traversal representation, or integration into a larger pass where independent work hides traversal latency;
- possibly an explicitly larger budget approved by the plan owner.

Near shadows still come from shadow maps. The heightfield term should be combined as a minimum/anding visibility term, with a measured handoff rather than a hard cascade-edge replacement. `light_surface_with_receiver` currently multiplies lights by cascade visibility (`crates/lighting/src/lights.wesl` lines 301–321), and `shadow_visibility` returns unshadowed beyond the last cascade (lines 185–202). That is the integration seam, but the seam does not yet define the occluder-distance ownership required by the lab's best experiment.

## Indirect snow illumination

The lab's one-bounce measurement found that snow bounce is real but not a constant ambient term:

- shadowed-snow mean bounce luminance 286 nits, p95 985 nits;
- mean bounce/skylight ratio in shadowed snow 4.17%, p95 13.8%;
- the crude horizon-weighted constant bounce approximation error on that subset averaged 309 nits, about the whole mean signal.

Therefore do not wire the lab's cheap bounce approximation into production as “GI”. The correct integration is:

- horizon/sky visibility modulates incoming sky;
- terrain-coloured bounce comes from the probe/GI system;
- the heightfield backend supplies visibility and hit identity to those probe rays;
- the path tracer validates indirect colour and luminance on shadowed snow.

This is proportional to the measured effect: nonzero and visible in shaded snow, but small enough that a full GI solution should be judged against simpler approximations rather than assumed.

## Validation gates before production integration

Production implementation should not start until these are explicitly accepted by the terrain and lighting owners:

1. **Geometry contract:** triangle vs bilinear vs padded surface chosen, with a measured raster/tracer silhouette agreement test.
2. **Spherical contract:** cube-sphere/radial traversal or bounded local-frame approximation chosen; curvature test at 50 km and 100 km.
3. **Streaming contract:** coarse pyramid always resident, conservative degradation defined, off-camera caster residency cost measured.
4. **Budget line:** 0.3 vs 0.5 ms inconsistency resolved in `docs/plan.md` and `docs/design/lighting-and-media.md`.
5. **Cache ownership:** exact per-tile horizon/sky page layouts, texel-density/LOD hierarchy, distance-metadata representation, revision rule, receiver-bias convention, GPU/host bake owner, compression target and amortised update budget written down. Horizon-cache receiver bias remains intentionally mismatched in part of the lab and must not be copied silently; the preintegrated sky bake/shading experiment uses a consistent surface-normal offset.
6. **Near/far ownership:** a real conservative contract for how cascade shadow maps, local heightfield occlusion and far heightfield occlusion partition occluder distance and receiver coverage. The lab's exact near-cascade oracle plus argmax-distance skip is an optimistic upper-bound experiment, not the current cascade behaviour and not a conservative algorithm.
7. **Snow revision:** snow-inclusive height verified by toggling snow depth; lip silhouette, cast shadow and traced hit move together.

Minimum acceptance evidence after implementation:

- direct hierarchical visibility agrees with the reference on deterministic randomized rays and adversarial thin-wall/saddle cases;
- cache false-lit and false-shadow rates are reported separately, not averaged away;
- preintegrated sky cosine visibility and bent-normal error are reported at texel centres and worst interpolation positions, including steep-surface subsets;
- ridge shadows remain stable while the sun moves across a narrow saddle (R10);
- cascade-to-heightfield handoff has no straight boundary in the reference and holdout views;
- 1920×1080 p95 runtime tap **plus measured classification/compaction and sparse-refinement** cost is within the resolved budget on M3 Max using Metal submission timing; a trivial dispatch control is reported beside the sparse pass, and refinement fraction/node/leaf work are reported by sun elevation and camera path position;
- memory is reported separately for heights, min/max pyramid, horizon pages, derived sky terms and streaming working set;
- direct sun, sky visibility, bent normal, indirect diffuse and combined HDR debug views are saved as snow-panorama step 4/7 requires.

## What the lab does not yet prove

- It does not prove production runtime cost inside the real frame. Tap benchmarks use synthetic input/output streams, while sparse tracing is pre-compacted and isolated. Production input reuse may reduce tap cost, but missing classification/compaction/integration work increases sun cost.
- It does not prove horizon/sky-cache generation cost in the production streaming system. The whole-crop parallel CPU bake numbers are encouraging, not a per-frame GPU or host-job result.
- It does not prove visual correctness at 100 km. The Rosengarten crop is 40.96 km wide and the current Dolomites production data ends around 20 km from the camera.
- It does not include vegetation, buildings, canopy transmission, overhangs or local mesh occluders. Forest height is a separate later input; transparent canopy cannot be represented as opaque terrain.
- It does not implement the shared production surface function or path tracer. The images are controlled lighting-component demonstrations, not slice acceptance captures.
