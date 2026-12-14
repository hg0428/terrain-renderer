`rosengarten-512x384.f32` is a bilinearly resampled heightfield derived from
`target/regional-elevation/rosengarten.f32` in this workspace.

Source data: Tarquini et al. (2023), TINITALY 1.1, INGV,
https://doi.org/10.13127/tinitaly/1.1 (CC BY 4.0). The regional preparation recipe and attribution
are documented in `crates/terrain/README.md` under “Regional elevation”. The source crop is
EPSG:4326 longitude 11.42..11.92, latitude 46.27..46.64, 6000×4440 samples, metres of elevation.

The lab asset is a validation input, not the production terrain-page format. It is stored as
row-major little-endian f32, x fastest, 512 columns × 384 rows, with no header. Row 0 is the
southern edge. In the lab world frame x increases east and z increases north; the file is mapped to
38,400 × 40,900 m, matching the approximate metre scale of the geographic crop near latitude
46.4° rather than introducing a second map projection. Vertical units are metres above the source
DEM datum. The bilinear resampling is intentional: CPU validation and GPU rendering interpolate
exactly the same finite input surface, so terrain-error measurements are not contaminated by a
different hidden terrain representation.
