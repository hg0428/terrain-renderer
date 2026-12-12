// Elevation and slope are the first procedural material inputs for the terrain.
import terrain::surface::TerrainSurface;
import shaders::surface::{SurfaceInput, SurfaceSample, surface_default};

fn evaluate_terrain(input: SurfaceInput, radial: vec3f, terrain: TerrainSurface, authored: bool) -> SurfaceSample {
    let height = terrain.ground_m;
    let slope = 1.0 - clamp(dot(input.normal, radial), 0.0, 1.0);
    let high_rock = max(smoothstep(1500.0, 3200.0, height), smoothstep(0.04, 0.27, slope));
    let legacy_snow = smoothstep(2800.0, 4100.0, height) * (1.0 - smoothstep(0.10, 0.32, slope));
    // Only elevation-only assets infer snow from slope. Authored zero is bare.
    let snow = select(legacy_snow, smoothstep(0.0, 0.03, terrain.snow.depth_m), authored);
    let grass = vec3f(0.078, 0.115, 0.048);
    let rock = vec3f(0.16, 0.14, 0.115);
    let land = mix(mix(grass, rock, high_rock), vec3f(0.78, 0.83, 0.89), snow);
    let ocean_basin = mix(vec3f(0.009, 0.019, 0.045), vec3f(0.025, 0.055, 0.074), smoothstep(-5000.0, 0.0, height));
    var surface = surface_default(input.position.v, input.normal, input.tangent.xyz);
    surface.base.color = mix(ocean_basin, land, smoothstep(-5.0, 5.0, height));
    surface.base.diffuse_roughness = 0.65;
    surface.base.specular_roughness = 0.75;
    return surface;
}
