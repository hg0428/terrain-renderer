# trace

The tracing interface ([foundations §5](../../docs/foundations.md#5-one-way-to-ask-what-does-this-ray-hit)) and the reference path tracer (plan step 8). Level 3. Today it has one backend, hardware ray query through `gpu`, and one user, the explorer's path-trace capture.

This describes today's code. Nothing here is settled.

## How it works now

**Geometry.** A host gives `PathTracer::set_geometry` a `TraceGeometry`. It holds one flat triangle list in the render space of view 0 at export time (f32 positions, u32 indices), plus two buffers whose layout belongs to the geometry's owner (`attributes`, `constants`). The owner also registers a WESL module `trace::hit` with

```wgsl
fn trace_hit_surface(primitive: u32, bary: vec2f, p: Dual3, geometric_normal: vec3f, v: vec3f) -> TraceSurface
fn trace_hit_vertex_normals(primitive: u32) -> mat3x3f  // the smooth surface's normals at the corners
```

`TraceSurface` carries the `SurfaceSample` plus the material's light-independent micro-occlusion state: cavity for indirect light and the stepped-bed/fracture relief profile evaluated against each direct-light direction. Materials without micro-relief return cavity 1 and zeroed relief. The owner reads its words through `trace::geometry` (`trace_attribute`, `trace_constant`) and calls the same material evaluation as its fragment shader. Terrain is the only owner. A second owner would make this a registry (foundations §16).

**Structure.** One BLAS over the whole list, one TLAS instance with the identity transform. Both are built in a transfer pass the frame after the geometry arrives. A new geometry generation rebuilds them. Built with `prefer_fast_trace`, no compaction.

**Paths.** `path.wesl` runs one compute thread per pixel of view 0. Each frame it adds `samples_per_frame` paths, up to `target_samples`.
- Primary rays start at the camera with a uniform random position inside the pixel. Run with temporal jitter off, or the box moves with the jitter.
- At each hit the position comes from the triangle's vertices, not `origin + t·dir`. New rays (shadow and bounce) start from the point the corner normals describe on the smooth surface (Hanika 2021, outward only), plus 2 mm and 4e-7 × distance from the camera along the triangle normal. Without that the facets of the cut shadow each other along the terminator: on the Säntis mound the shadow edge followed triangle edges.
- Footprint for texture filtering: exact ray differentials on the primary hit. Later hits use a cone, width 1e-3 × distance at the first bounce, growing 0.1 per metre travelled.
- **Directional lights:** next-event estimation. A direction is drawn uniformly over the light's disc. It is used if it is in front of the surface's geometric normal (as in the raster light loop), multiplied by the material's shared directional micro-relief visibility, then tested with a shadow ray. Transmittance is read for that direction, so the planet's limb cuts the disc exactly. The estimator is `E × micro_visibility × layered_reflection(l)`, since the response includes n·l. There is no roughness floor, no shadow filtering and no terminator softening.
- **Sky:** a path that leaves the scene adds `atmosphere_raymarch` from its last point along its direction, for every light given above the atmosphere. This is the function the sky-view table is baked with (32 steps by default), with no sun disc. Without an atmosphere it reads the view's environment.
- **Bounce:** cosine-weighted directions about the true normal, weighted by the full layered response over its pdf. The material micro-cavity attenuates this indirect transport with the same multi-bounce chromatic diffuse factor and specular power as the raster's environment lighting; direct light is never cavity-attenuated. Russian roulette starts after the third bounce.
- Non-finite samples are counted as black.
- The accumulation buffer holds the sum of radiance in nits and the sum of squared luminance per pixel, for a noise estimate.

**Output.** The resolve pass writes mean × pre-exposure into the view's HDR colour wherever the raster depth has geometry, in the `Resolve` phase. Sky, aerial perspective, TAA, bloom and tonemapping then run as for raster shading. The two images differ only in surface light.

## Not modelled, known limits

- No air between surfaces. Aerial perspective is applied to the camera segment by the sky pass, as for raster. Bounce light from distant slopes is unattenuated.
- A path that leaves the scene below the horizon sees air but no ground (`include_ground` is off; the traced cut is the ground). The raster's sky tables do include a sea-level ground. It matters only on slopes with nothing traced below them: on unoccluded 35° snow with visibility ignored it is a fifth of the irradiance.
- No glossy lobe sampling. Glossy and specular reflections are unbiased but converge slowly. There are no local lights and no transmission.
- The terrain's stand-in terms (`alpine_extra_radiance`: snow bounce, wrap, rim, glints) and its sky-visibility and screen-space occlusion are not used. Those are what this measures.
- It traces exactly the exported cut. Coarse patches far away or behind the camera cast coarse shadows. Terrain outside the selected cut is absent.
- View 0 only. Any change to the camera, render size or settings restarts accumulation.
- Primary hits are traced, not read from the raster's depth. Silhouette pixels mix traced sky with the raster's depth mask. Foundations wants first hits from the visibility buffer, which does not exist yet.
- Ray query on Metal has failed silently with every ray missing (lab spike, 1M triangles × 1,000 instances). The explorer checks the traced primary hits against the raster depth before saving a capture.

## Measured

See the slice capture log.

**Rock micro-relief, 2026-12-13** (M3 Max, `rock-sunset-cliff`, no snow, 960×540, 256 paths/pixel, paired captures against a control hit module returning cavity 1 and zeroed relief). At sun elevation 11°, the direct-light result was bit-for-bit unchanged on 94.5% of lit pixels; 2,119 of 398,212 lit pixels darkened by more than 2%, 319 by more than 10%, and the strongest seam darkened to 0.174×. On pixels lit at both test elevations, more-than-2% darkening fell from 0.457% of pixels at 11° to 0.288% at 45°, and more-than-10% darkening fell from 0.052% to 0.025%; the shadowed seam population moves with light direction rather than being static albedo. With directional lights disabled, cavity attenuation put the lower rock half's mean indirect luminance at 0.976× the control; 17.8% of geometry pixels darkened by more than 2%, 7.53% by more than 10%, and the deepest seams sat near 0.150×. Tracing wall time in these single interleaved shared-machine runs was 4.634 s control / 4.968 s active for direct at 11°, 3.782 / 3.989 s at 45°, and 7.055 / 7.161 s for the no-sun indirect run.

**Sky term, 2026-12-13** (M3 Max, Säntis closeup, 1920×1080, sun 22°, linear nits, a fixed box of open foreground snow). The tracer's sky is right. Its cosine-weighted `atmosphere_raymarch` over an upward plane is 1,883.7 ±0.1 nits. Band-2 SH of the same sky gives 2,054 (+9%; red +13%, blue +5%), because a bright horizon needs bands above 2 (through band 4 it is still +4%, through band 6 +2%). The raster read that SH for diffuse light. It now reads an irradiance table (1,882.6 before the explorer's ×1.35, −0.06% against the tracer). On 35° slopes, table and tracer (with the raymarch's ground) agree to 0.2%.

What still separates a sky-only trace from the raster on that box, in the order applied to the tracer's 1,701:
- Occlusion by the terrain: 1,972 with visibility ignored (×1.16). The raster's version of this is its sky-visibility cache, which this comparison forced to 1.
- The raster's split-sum response: 1,994, 1.1% above the direct BRDF integral.
- The explorer's ×1.35 on the sky environment of alpine scenes. Five more bounces add 4.7% to the tracer, so bounce light does not account for it. It was removed the same day. With sun and bounces on, the raster's mound shadow is now darker than the trace (display-referred comparison only; capture log).

**Using it for comparisons.** Runs share one seed, so two runs' per-pixel noise is correlated. Don't choose pixels by one run's noisy value and then average another's: a mask on sampled visibility biased this comparison by 2%. Use a fixed region, or a mask from deterministic quantities.
