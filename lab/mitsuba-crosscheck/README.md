# Mitsuba cross-check

**Question.** Do our raster and our reference path tracer agree with an independent, published renderer on scenes whose geometry, camera, lights and units we can state exactly?

**Answer (2026-12-14, M3 Max, Mitsuba 3.9.1 `scalar_rgb` with drjit 1.5.0, 2,048 paths per pixel in two halves, Gaussian pixel filter σ 0.5 px, 128 × 128).** Yes where the materials are the same thing, no where they are defined differently:

| Scene | Compared | Raster against Mitsuba | Tracer against Mitsuba |
|---|---|---|---|
| white Lambert, 1,000 cd sphere light (radius 0.2 m, 2 m up) | exact | 8 × 8 block mean error 0.06 %, max 0.12 %; sum ratio −0.04 % | 0.01 %, max 0.06 %; sum ratio 0.00 % |
| white Lambert under a unit sky (furnace) | exact | 0.16 %, max 0.48 %; sum −0.16 % | 0.75 %, max 3.1 % (tracer noise at 256 paths); sum −0.05 % |
| specular lobe only, roughness 0.5, IOR 1.5, sphere light | exact | 0.06 %, max 0.14 %; sum −0.04 % | 0.90 %, max 0.97 %; sum **+0.91 %** |
| specular lobe only, roughness 0.2, IOR 1.5, 2 × 1 m rectangle (2,000 nits) | exact | sum **+6.1 %** (352 pixels, pixel max 21 %) | sum +0.19 % (pixel max 19 %) |
| base 0.5, roughness 0.2, rectangle (lit pixels are the highlight) | defined differently | sum +0.04 % | sum −0.38 % |
| base 0.5, roughness 0.5, sphere light | defined differently | sum +33 % | sum +33 % |
| metal 0.9, roughness 0.5, sun disc of 1.15° radius, 35° up | defined differently | sum +5.7 % | sum +5.7 % |

"Sum ratio" is Σ ours / Σ Mitsuba − 1 over the lit pixels (those where our raster is above 5 % of its peak, minus pixels where Mitsuba's camera sees an emitter). Mitsuba's own noise is 0.03–1.5 % per pixel. Raster against tracer on the same frames agree to 0.05 % mean (0.3 % max) on the Lambert and metal scenes, 0.96 % sum on spec-sphere (the tracer high, by the multiple-scatter compensation), and to 0.4 % sum on the smooth rectangle.

What it found:
- **The tracer's specular lobe is 0.9 % above both Mitsuba and the raster** under a sphere light on a rough plane. Explained: OpenPBR's multiple-scatter compensation, 1 + F_ss(1 − E_ss)/E_ss = 1.0079 at n.v 1, alpha 0.25, index 1.5 (quadrature), is not in Mitsuba's single-scatter `roughplastic`; the residual is 0.12 %. The raster reads 0.04 % below Mitsuba here, so it is about 0.9 % low against its own BSDF in this case (not diagnosed separately).
- **The raster's GGX rectangle highlight was 6.1 % above Mitsuba at roughness 0.2 and is now 1.2 %** (pixel mean 6.9 % to 5.7 %, max 20 %; the tracer matches to 0.05 % in the sum). It was not the LTC table: `ltc-fit --check` integrates the lobe over this scene's rectangle exactly and through the table and finds the sum 0.54 % high, worst pixel 1.3 % above 5 % mass. The cause was the dielectric directional-albedo fit (Schlick form against the exact Fresnel, 5.5 % high at n.v 1, alpha 0.04); see `crates/shaders/README.md`. What is left per pixel is Mitsuba and tracer noise plus the LTC's shape error at the highlight's edges.
- **The metal is 5.7 % above a single-scatter GGX conductor** (Fresnel 1 times 0.9; ours is also 0.9 at this half angle). Quadrature of the GGX albedo at n.v 1, α 0.25 gives OpenPBR's compensation 1 + F_ss(1 − E_ss)/E_ss = 1.083, so 2.4 % is left over in the other direction (height-correlated against separable Smith G, and the MaterialX albedo fit, are the candidates; not separated).
- **Diffuse over a dielectric differs by definition.** Mitsuba's `roughplastic` scales the diffuse base by 1/η² and by its internal reflection, 0.5/η²/(1 − 0.5 F̄_int) × (1 − F_in)(1 − F_out) ≈ 0.29 at IOR 1.5, where OpenPBR's base is 0.5 × (1 − specular albedo) ≈ 0.48. That alone is the 33 % (computed, not isolated in a separate render). So only specular-only and Lambert scenes are compared as exact.
- Things that had to be matched by construction: our lights are invisible to the camera and block nothing, so Mitsuba's emitter pixels are masked (sphere) or made transparent (rectangle: a fully transparent `mask` BSDF, which costs one path vertex, so those scenes use `max_depth` 3). Units: our nits are used as Mitsuba radiance with no conversion (a sphere light of intensity I and radius r has luminance I/(π r²); the sun is a sphere of radius 20 m at 1,000 m with luminance E/(π sin²α)). The sun scene is a plane, not the sphere the cross-check was asked to include: our test rig has only a plane mesh, and a sphere needs analytic normals in its `trace::hit` module.

**Run.**
```sh
LOCAL_LIGHTS_DUMP=DIR cargo test --release -p mesh --test local_lights -- --ignored dump_the_mitsuba_scenes
python3 -m venv VENV && VENV/bin/pip install mitsuba   # 52 MB mitsuba wheel + 4 MB drjit, 180 MB installed
VENV/bin/python crosscheck.py DIR 2048                  # needs numpy importable; LLVM is absent on this Mac, so scalar_rgb
```
`crosscheck.py` takes the image orientation (which way Mitsuba's image axes point) from the raster, since our frames' layout is fixed by the tests.
