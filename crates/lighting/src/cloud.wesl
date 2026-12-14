// General parameterized high-altitude spherical cloud/cirrus shell (`lighting::cloud`).
//
// PURE FUNCTIONS ONLY: no `@group` declarations, so both `sky` and `trace` import and call the
// exact same transport without binding collisions.
//
// Units match `shaders::atmosphere`: metres, radii from the planet's centre, `mu` the cosine of a
// direction against the local up, sun illuminance in lux (times colour), returned luminance in
// nits (cd/m²). When `cloud.optical_depth <= 0.0` or `cloud.coverage <= 0.0`, evaluation returns
// `CloudEval(vec3f(0.0), 1.0)` immediately (exact no-op).

import shaders::atmosphere::{
    Atmosphere, mie_phase, ray_intersects_ground, ray_sphere_intersect,
};
import lighting::atmosphere::{atmosphere_multiscattering, atmosphere_transmittance};

// 48 bytes (three 16-byte rows), matching `lighting::CloudLayerGpu` in Rust byte-for-byte.
struct CloudLayerGpu {
    altitude_m: f32,
    thickness_m: f32,
    optical_depth: f32,
    coverage: f32,
    scale_m: f32,
    wind_shear_x: f32,
    wind_shear_y: f32,
    asymmetry: f32,
    albedo_r: f32,
    albedo_g: f32,
    albedo_b: f32,
    seed: u32,
}

// Output of `cloud_layer_eval`: scattered cloud luminance reaching the viewer (already attenuated
// by atmospheric transmittance along the viewer-to-cloud path) and scalar cloud transmittance.
struct CloudEval {
    luminance: vec3f,
    transmittance: f32,
}

fn cloud_hash3(cell: vec3i, seed: u32) -> f32 {
    var h = bitcast<u32>(cell.x) * 374761393u
          + bitcast<u32>(cell.y) * 668265263u
          + bitcast<u32>(cell.z) * 2147483647u
          + seed * 1597334677u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

// Smooth C2 quintic 3D value noise in [0, 1).
fn cloud_value_noise(p: vec3f, seed: u32) -> f32 {
    let base = floor(p);
    let cell = vec3i(base);
    let f = p - base;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    let n000 = cloud_hash3(cell + vec3i(0, 0, 0), seed);
    let n100 = cloud_hash3(cell + vec3i(1, 0, 0), seed);
    let n010 = cloud_hash3(cell + vec3i(0, 1, 0), seed);
    let n110 = cloud_hash3(cell + vec3i(1, 1, 0), seed);
    let n001 = cloud_hash3(cell + vec3i(0, 0, 1), seed);
    let n101 = cloud_hash3(cell + vec3i(1, 0, 1), seed);
    let n011 = cloud_hash3(cell + vec3i(0, 1, 1), seed);
    let n111 = cloud_hash3(cell + vec3i(1, 1, 1), seed);

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

// Calibrate trilinear 3D value noise (whose natural spread is ~[0.18, 0.82]) onto [0, 1].
fn cloud_noise_cal(p: vec3f, seed: u32) -> f32 {
    return saturate((cloud_value_noise(p, seed) - 0.18) * (1.0 / 0.64));
}

// Evaluates a single spherical cloud shell along `pos + ray_dir * t` for one sun light.
//   tlut, mlut       transmittance and multiscattering LUT arrays; smp the filter sampler id
//   layer            atmosphere layer index in both LUTs
//   atm              planet atmosphere parameters
//   cloud            cloud layer parameters (optical_depth <= 0.0 is an exact no-op)
//   pos              ray origin relative to the planet's centre, metres
//   ray_dir, sun_dir unit vectors; sun_dir points TOWARDS the sun
//   t_max            maximum hit distance in metres (1e30 for sky; surface distance for depth > 0)
//   sun_illuminance  sun illuminance above the atmosphere, lux times colour
fn cloud_layer_eval(
    tlut: texture_2d_array<f32>,
    mlut: texture_2d_array<f32>,
    smp: u32,
    layer: u32,
    atm: Atmosphere,
    cloud: CloudLayerGpu,
    pos: vec3f,
    ray_dir: vec3f,
    t_max: f32,
    sun_dir: vec3f,
    sun_illuminance: vec3f,
) -> CloudEval {
    if cloud.optical_depth <= 0.0 || cloud.coverage <= 0.0 {
        return CloudEval(vec3f(0.0), 1.0);
    }

    let r0 = length(pos);
    if r0 <= 0.0 {
        return CloudEval(vec3f(0.0), 1.0);
    }
    let up0 = pos / r0;
    let mu = dot(ray_dir, up0);
    let r_cloud = atm.bottom_radius + cloud.altitude_m;

    let hits = ray_sphere_intersect(r0, mu, r_cloud);
    if hits.y <= 0.0 {
        return CloudEval(vec3f(0.0), 1.0);
    }
    // Near hit when viewer is outside the shell looking inward; far hit when inside looking out.
    let t_cloud = select(hits.y, hits.x, hits.x > 0.0);
    if t_cloud <= 0.0 || t_cloud >= t_max {
        return CloudEval(vec3f(0.0), 1.0);
    }

    // Ignore cloud hits occluded by the planet body.
    if ray_intersects_ground(atm, r0, mu) {
        let ground_hits = ray_sphere_intersect(r0, mu, atm.bottom_radius);
        if ground_hits.x > 0.0 && ground_hits.x <= t_cloud {
            return CloudEval(vec3f(0.0), 1.0);
        }
    }

    let hit_pos = pos + ray_dir * t_cloud;
    let hit_up = normalize(hit_pos);
    let mu_hit = dot(ray_dir, hit_up);
    let cos_view = abs(mu_hit);

    // Soft horizon fade prevents grazing aliasing and over-brightening near the limb.
    let horizon_fade = smoothstep(0.02, 0.16, cos_view);
    if horizon_fade <= 0.0 {
        return CloudEval(vec3f(0.0), 1.0);
    }

    // Planet-fixed wind-sheared anisotropic 3D coordinates for fibrous mare's-tail filaments.
    let scale = max(cloud.scale_m, 1.0);
    let wind_vec = vec3f(cloud.wind_shear_x, 0.0, cloud.wind_shear_y);
    let shear_mag = length(wind_vec);
    var w_hat = vec3f(1.0, 0.0, 0.0);
    if shear_mag > 1e-5 {
        w_hat = wind_vec / shear_mag;
    }
    let w_orth = vec3f(-w_hat.z, 0.0, w_hat.x);
    let clamped_shear = clamp(shear_mag, 0.0, 4.0);
    let stretch = 1.0 + clamped_shear * 2.6;
    let cross_scale = 1.0 + clamped_shear * 0.9;

    let p = hit_pos / scale;
    let p_par = w_hat * dot(p, w_hat);
    let p_perp = p - p_par;
    let q = p_par / stretch + p_perp * cross_scale;

    // Macro band envelope + gentle shear warp so filaments curve like jet-stream streaks.
    let n_macro = cloud_noise_cal(q * 0.55, cloud.seed);
    let n_warp = cloud_noise_cal(q * 0.90 + vec3f(7.3, -4.1, 11.7), cloud.seed ^ 0x9e3779b9u);
    let q_fib = q + w_hat * ((n_warp - 0.5) * 1.4) + w_orth * ((n_macro - 0.5) * 0.65);

    // Three wind-sheared octaves with fibrous ridge modulation.
    let f0 = cloud_noise_cal(q_fib, cloud.seed ^ 0x243f6a88u);
    let f1 = cloud_noise_cal(q_fib * 2.15 + vec3f(19.1, 3.7, -8.3), cloud.seed ^ 0x85a308d3u);
    let f2 = cloud_noise_cal(q_fib * 4.60 + vec3f(-13.4, 21.2, 5.9), cloud.seed ^ 0x13198a2eu);

    let r0_ridge = 1.0 - abs(2.0 * f0 - 1.0);
    let r1_ridge = 1.0 - abs(2.0 * f1 - 1.0);
    let r2_ridge = 1.0 - abs(2.0 * f2 - 1.0);
    let filaments = 0.52 * r0_ridge + 0.32 * r1_ridge + 0.16 * r2_ridge;

    let raw_density = saturate(0.55 * n_macro + 0.45 * filaments);
    let threshold = 1.0 - clamp(cloud.coverage, 0.0, 1.0);
    if threshold >= 1.0 {
        return CloudEval(vec3f(0.0), 1.0);
    }
    let feather = min(threshold + 0.32, 1.0);
    let wisp_mask = smoothstep(threshold, feather, raw_density);
    let shape = wisp_mask * (0.55 + 0.45 * r1_ridge) * horizon_fade;
    if shape <= 1e-5 {
        return CloudEval(vec3f(0.0), 1.0);
    }

    // Slant optical depth and Beer-Lambert cloud transmittance.
    let shell_max_airmass = min(5.0, 2.0 * sqrt(2.0 * r_cloud / max(cloud.thickness_m, 1.0)));
    let airmass = min(1.0 / max(cos_view, 0.08), shell_max_airmass);
    let tau = cloud.optical_depth * shape * airmass;
    let cloud_t = exp(-tau);
    let scatter_weight = 1.0 - cloud_t;

    // Physically based single + multiple scattering at the cloud shell altitude.
    let mu_sun = dot(sun_dir, hit_up);
    let cos_theta = dot(sun_dir, ray_dir);
    let to_sun = atmosphere_transmittance(tlut, smp, layer, atm, r_cloud, mu_sun);
    let psi = atmosphere_multiscattering(mlut, smp, layer, atm, r_cloud, mu_sun);

    // Dual-lobe Henyey-Greenstein: strong warm forward scatter near the sun plus soft back scatter.
    let g = clamp(cloud.asymmetry, -0.95, 0.95);
    let phase = 0.72 * mie_phase(g, cos_theta) + 0.28 * mie_phase(-0.25, cos_theta);

    let albedo = vec3f(cloud.albedo_r, cloud.albedo_g, cloud.albedo_b);
    let cloud_radiance = sun_illuminance * albedo * (phase * to_sun + psi) * scatter_weight;

    // Atmospheric transmittance along the viewer-to-cloud segment via two L1-cached LUT taps.
    var t_path = vec3f(1.0);
    if r0 < r_cloud {
        let t_viewer = atmosphere_transmittance(tlut, smp, layer, atm, r0, mu);
        let t_from_cloud = atmosphere_transmittance(tlut, smp, layer, atm, r_cloud, mu_hit);
        t_path = clamp(t_viewer / max(t_from_cloud, vec3f(1e-4)), vec3f(0.0), vec3f(1.0));
    } else {
        let t_from_cloud = atmosphere_transmittance(tlut, smp, layer, atm, r_cloud, -mu_hit);
        let t_viewer = atmosphere_transmittance(tlut, smp, layer, atm, r0, -mu);
        t_path = clamp(t_from_cloud / max(t_viewer, vec3f(1e-4)), vec3f(0.0), vec3f(1.0));
    }

    return CloudEval(cloud_radiance * t_path, cloud_t);
}

// Composites a cloud shell evaluation onto an already-marched sky radiance.
// Air in front of the shell stays unattenuated; air behind the shell is attenuated by
// `cloud.transmittance` (~35% of sky in-scattering lies above a high-altitude shell when viewed
// from below; 100% when viewed downward from above). Exact no-op when `cloud == (0, 1)`.
fn cloud_composite_sky(sky_luminance: vec3f, cloud: CloudEval, viewer_above_shell: bool) -> vec3f {
    let behind_fraction = select(0.35, 1.0, viewer_above_shell);
    let sky_t = mix(1.0, cloud.transmittance, behind_fraction);
    return sky_luminance * sky_t + cloud.luminance;
}
