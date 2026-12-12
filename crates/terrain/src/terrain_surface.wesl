// Physical state in body-local metres. Keep interpolation policy independent of
// the material and the storage layout used by the current mesh cache.
struct SnowState {
    depth_m: f32,
    density_kg_m3: f32,
    grain_radius_m: f32,
    crust: f32,
}

struct TerrainSurface {
    ground_m: f32,
    snow: SnowState,
}

fn weight_snow(column: vec4f) -> vec4f {
    return vec4f(column.x, column.yzw * column.x);
}

fn recover_surface(ground_m: f32, weighted: vec4f) -> TerrainSurface {
    var optics = vec3f(0.0);
    if weighted.x > 0.0 {
        optics = weighted.yzw / weighted.x;
    }
    return TerrainSurface(ground_m, SnowState(weighted.x, optics.x, optics.y, optics.z));
}
