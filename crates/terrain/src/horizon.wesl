// Sun horizon map (horizon.rs): per level, the lowest height a receiver must reach to see the
// sun's lower and upper limb past the drawn terrain, in a tangent frame aligned with the sun.
// Same layout as `HorizonGpu` in horizon.rs.

const HORIZON_MAX_LEVELS: u32 = 8u;
const HORIZON_NO_LEVEL: u32 = 0xffffffffu;

struct HorizonLevel {
    // Rows of this frame's affine map from render space to the level's frame: x toward the
    // sun's azimuth, y across it, z up; w is the offset.
    rows: array<vec4f, 3>,
    // Frame position of the map's centre, metres.
    center: vec2f,
    // Metres per texel.
    texel: f32,
    // 1 once the level holds a sweep.
    valid: u32,
}

struct Horizon {
    // Render space to the clip space of the level being rastered this frame.
    raster_clip_from_render: mat4x4f,
    // The rastered level's frame to the coarser level's frame that seeds its sweep.
    seed_rows: array<vec4f, 3>,
    // Sun limb slopes in the rastered level's frame: tan(elevation - radius), tan(+ radius).
    tan_lo: f32,
    tan_hi: f32,
    // Frame heights that map to raster depth 0 and 1.
    z_min: f32,
    z_max: f32,
    // Below `handoff_m - blend_m` from the camera the cascades shade; above `+ blend_m`, this.
    handoff_m: f32,
    blend_m: f32,
    // Occluders closer to a receiver than this many mesh quads are its own facets.
    reach_quads: f32,
    // Texels per side.
    size: u32,
    level_count: u32,
    raster_level: u32,
    seed_level: u32,
    // The view whose camera the level rows are relative to; HORIZON_NO_LEVEL when off.
    view: u32,
    levels: array<HorizonLevel, HORIZON_MAX_LEVELS>,
}

// Fraction of the sun disc above a horizon that crosses it at `t` of the way from the upper
// limb (0, none visible) to the lower limb (1, all visible).
fn horizon_disc_fraction(t: f32) -> f32 {
    let y = 1.0 - 2.0 * saturate(t);
    return (acos(y) - y * sqrt(max(1.0 - y * y, 0.0))) / 3.14159265;
}
