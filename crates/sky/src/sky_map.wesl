// Shared sky-table mapping (decision 0011). The bake and the composite must use the same
// functions: a direction's sky-view uv, and the aerial slice a distance falls in.
//
// Sky-view azimuth is measured in a frame whose up is the planet's, not the sun's. The table
// stores the sum of every transmitted light, so one layer serves any number of suns. Azimuth 0
// is this frame's +x; the choice is arbitrary and cancels between bake and sample.
//
// Aerial slices follow `aerial_range`: slice 0 is the camera (transmittance 1, no in-scatter)
// and the last slice is that range's far distance. A farther surface reuses the last slice.
// `aerial_slice_coord` is the inverse, in slice units, so a sample can lerp the two slices
// around a pixel's distance.

import shaders::atmosphere::{Atmosphere, ATM_PI, ATM_TAU, dir_to_zenith_azimuth, ray_intersects_ground, ray_segment, unit_to_sub_uvs, sub_uvs_to_unit, zenith_azimuth_to_dir};
import render_core::view::views;

// Horizontal axes of a planet-up frame: [0] is +x, [1] is +z, and `up` is +y.
fn horizontal_axes(up: vec3f) -> array<vec3f, 2> {
    let helper = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(up.z) > 0.9);
    let x = normalize(cross(helper, up));
    return array<vec3f, 2>(x, cross(x, up));
}

// World direction of a sky-view (zenith, azimuth) sample, with `up` as +y of the LUT frame.
fn lut_direction(up: vec3f, zenith: f32, azimuth: f32) -> vec3f {
    let axes = horizontal_axes(up);
    let local = zenith_azimuth_to_dir(zenith, azimuth);
    return axes[0] * local.x + up * local.y + axes[1] * local.z;
}

fn safe_div(a: f32, b: f32) -> f32 {
    return select(a / b, 0.0, b == 0.0);
}

// Zenith angle of the horizon of the atmospheric shell edge that matters to the camera. Inside
// the shell that is the ground, as in Hillaire. Above it, it is the tangent to the top sphere:
// the optical edge of the limb. Hillaire's fixed ground horizon puts that edge away from the
// high-resolution part of the table for an orbital camera.
fn shell_horizon_zenith(atm: Atmosphere, r: f32) -> f32 {
    let radius = select(atm.bottom_radius, atm.top_radius, r > atm.top_radius);
    let rc = max(r, radius);
    let v_horizon = sqrt(max((rc - radius) * (rc + radius), 0.0));
    let cos_beta = safe_div(v_horizon, rc);
    return ATM_PI - acos(clamp(cos_beta, -1.0, 1.0));
}

// Piecewise square-root zenith mapping. It is centred on the shell horizon and normalised by the
// actual angular range on each side, so zenith 0 maps to row 0 and zenith pi to the last row even
// above the atmosphere (where the horizon is more than 90 degrees from zenith). The derivative is
// highest at the optical edge, where the limb changes fastest.
fn shell_lut_uv(atm: Atmosphere, r: f32, view_zenith: f32, azimuth: f32, resolution: vec2f) -> vec2f {
    let horizon = shell_horizon_zenith(atm, r);
    let l = view_zenith - horizon;
    var v: f32;
    if l < 0.0 {
        v = 0.5 - 0.5 * sqrt(clamp(-l / max(horizon, 1e-6), 0.0, 1.0));
    } else {
        v = 0.5 + 0.5 * sqrt(clamp(l / max(ATM_PI - horizon, 1e-6), 0.0, 1.0));
    }
    let u = azimuth / ATM_TAU + 0.5;
    return unit_to_sub_uvs(vec2f(u, v), resolution);
}

// Inverse of `shell_lut_uv` at texel coordinates.
fn shell_lut_zenith_azimuth(atm: Atmosphere, r: f32, uv: vec2f, resolution: vec2f) -> vec2f {
    let unit = sub_uvs_to_unit(uv, resolution);
    let azimuth = (unit.x - 0.5) * ATM_TAU;
    let horizon = shell_horizon_zenith(atm, r);
    var zenith: f32;
    if unit.y < 0.5 {
        let t = 1.0 - 2.0 * unit.y;
        zenith = horizon - horizon * t * t;
    } else {
        let t = 2.0 * unit.y - 1.0;
        zenith = horizon + (ATM_PI - horizon) * t * t;
    }
    return vec2f(zenith, azimuth);
}

// Sky-view uv of a world direction. `resolution` is the table size in texels.
fn direction_to_lut_uv(atm: Atmosphere, r: f32, up: vec3f, dir: vec3f, resolution: vec2f) -> vec2f {
    let axes = horizontal_axes(up);
    let local = vec3f(dot(dir, axes[0]), dot(dir, up), dot(dir, axes[1]));
    let za = dir_to_zenith_azimuth(local);
    return shell_lut_uv(atm, r, za.x, za.y, resolution);
}

// Direction parameters of a sky-view texel, inverse of `direction_to_lut_uv`.
fn lut_zenith_azimuth(atm: Atmosphere, r: f32, uv: vec2f, resolution: vec2f) -> vec2f {
    return shell_lut_zenith_azimuth(atm, r, uv, resolution);
}

// Sky luminance spans orders of magnitude around the limb and horizon. Filtering a fourth-root
// encoding is much closer to its near-exponential angular variation than filtering nits, while
// exact zero remains exactly zero after decoding. The transmittance table stays linear: it is
// already bounded and its low-frequency error is small at the production resolution.
fn encode_sky_light(luminance: vec3f) -> vec3f {
    return pow(vec3f(1.0) + max(luminance, vec3f(0.0)), vec3f(0.25));
}

fn decode_sky_light(encoded: vec3f) -> vec3f {
    return pow(max(encoded, vec3f(0.0)), vec3f(4.0)) - vec3f(1.0);
}

struct AerialRange {
    max_distance: f32,
    scale: f32,
}

// Inside the atmosphere the optically active paths are the first few thicknesses. Above it, the
// shell is near the planet, so the slices reach twice the camera's height above the ground. The
// scale is 0.3% of the shell thickness (300 m for Earth). It controls a smooth expm1 distribution:
// nearly linear near the camera, where ground clamping makes the cumulative integral change
// quickly, and nearly geometric far away, where accumulation is multiplicative.
fn aerial_range(r: f32, bottom: f32, top: f32) -> AerialRange {
    let thickness = max(top - bottom, 1000.0);
    let first = max(thickness * 0.003, 0.1);
    if r <= top + 1.0 {
        return AerialRange(thickness * 4.0, first);
    }
    return AerialRange(max(r - bottom, thickness) * 2.0, first);
}

const AERIAL_HORIZON_WIDTH: f32 = 0.05;
const AERIAL_HORIZON_BOOST: f32 = 6.0;

// Piecewise-linear vertical warp of the screen-space aerial volume. Texture rows are uniform in
// the warped coordinate; inside a band of half-width `width` around the horizon they cover
// `boost` times less screen angle than rows outside it. The total warped length is normalised to
// [0, 1], so rows outside are correspondingly coarser rather than lost.
fn warp_volume_y(v: f32, horizon: f32, width: f32, boost: f32) -> f32 {
    if width <= 0.0 || boost <= 1.0 || horizon < width || horizon > 1.0 - width {
        return v;
    }
    let a = horizon - width;
    let b = horizon + width;
    let outer = (1.0 - 2.0 * width * boost) / (1.0 - 2.0 * width);
    if v < a {
        return outer * v;
    }
    if v < b {
        return outer * a + boost * (v - a);
    }
    return outer * a + 2.0 * width * boost + outer * (v - b);
}

fn unwarp_volume_y(t: f32, horizon: f32, width: f32, boost: f32) -> f32 {
    if width <= 0.0 || boost <= 1.0 || horizon < width || horizon > 1.0 - width {
        return t;
    }
    let a = horizon - width;
    let b = horizon + width;
    let outer = (1.0 - 2.0 * width * boost) / (1.0 - 2.0 * width);
    let ta = outer * a;
    let tb = ta + 2.0 * width * boost;
    if t < ta {
        return t / outer;
    }
    if t < tb {
        return a + (t - ta) / boost;
    }
    return b + (t - tb) / outer;
}

// Vertical screen coordinate of the nearest point on the analytic ground horizon. The horizon
// direction is placed at infinity in the forward/up plane; roll and off-centre horizons still
// produce a valid warp centre, and if the horizon is outside the useful band the warp disables
// itself through the endpoint tests above.
fn horizon_screen_y(view: u32, r: f32, up: vec3f, bottom: f32) -> f32 {
    let centre_ray = views[view].render_from_clip * vec4f(0.0, 0.0, 1.0, 1.0);
    let forward = normalize(centre_ray.xyz);
    let fu = dot(forward, up);
    let horizontal = forward - up * fu;
    if dot(horizontal, horizontal) < 1e-8 {
        return 0.5;
    }
    let side = normalize(horizontal);
    let ratio = min(bottom / max(r, bottom), 1.0);
    let mu = -sqrt(max(1.0 - ratio * ratio, 0.0));
    let horizon_dir = up * mu + side * sqrt(max(1.0 - mu * mu, 0.0));
    let clip = views[view].clip_from_render * vec4f(horizon_dir, 0.0);
    if abs(clip.w) < 1e-6 {
        return 0.5;
    }
    return 0.5 - 0.5 * clip.y / clip.w;
}

// Per-ray far distance for the aerial slices. Ground-hit rays use their ground distance, which
// aligns the dense-surface endpoint in neighbouring rows. Just above the horizon that distance
// would jump back to the global range, so blend over a small mu band. The inverse mapping uses
// the exact pixel direction, so this is not a physical approximation inside one ray; it only
// makes adjacent volume texels represent comparable path lengths and therefore filterable.
fn aerial_path_max(atm: Atmosphere, r: f32, mu: f32, global_max: f32) -> f32 {
    let whole = ray_segment(atm, r, mu);
    let hit_end = select(global_max, whole.end, ray_intersects_ground(atm, r, mu));
    let ratio = min(atm.bottom_radius / max(r, atm.bottom_radius), 1.0);
    let horizon_mu = -sqrt(max(1.0 - ratio * ratio, 0.0));
    let width = 0.01;
    let blend = smoothstep(horizon_mu - width, horizon_mu + width, mu);
    return mix(hit_end, global_max, blend);
}

// Distance, in metres, that aerial slice `slice` was marched to. Slice 0 is exactly the camera;
// and slice `slices - 1` exactly `max_distance`.
fn aerial_distance(slice: u32, slices: u32, range: AerialRange) -> f32 {
    let count = max(slices, 2u);
    let scale = max(range.scale, 1e-6);
    let growth = log(1.0 + range.max_distance / scale);
    let s = f32(min(slice, count - 1u)) / f32(count - 1u);
    return scale * (exp(growth * s) - 1.0);
}

// Fractional slice index of `distance` (0 = the camera, `slices - 1` = the far slice). The
// `expm1/log1p` distribution is linear enough near the camera to resolve ground clamping and
// geometric far away, where accumulation is multiplicative.
fn aerial_slice_coord(distance: f32, slices: u32, range: AerialRange) -> f32 {
    let count = max(slices, 2u);
    let scale = max(range.scale, 1e-6);
    let growth = log(1.0 + range.max_distance / scale);
    let s = log(1.0 + max(distance, 0.0) / scale) / growth;
    return min(s * f32(count - 1u), f32(count - 1u));
}
