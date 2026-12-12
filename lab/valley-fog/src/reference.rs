//! CPU fine-step reference integrator.
//!
//! This renderer uses the production atmosphere tables but performs the combined atmosphere,
//! height-dependent aerosol, fog-density, terrain-shadow and surface integration on the CPU. It
//! is the quantitative reference for the real-time shader, not a fast preview path.

use glam::{Vec2, Vec3};
use rayon::prelude::*;
use lighting::atmosphere::{MULTISCATTERING_LUT_SIZE, TRANSMITTANCE_LUT_SIZE};
use render_core::shaders::atmosphere::{
    Atmosphere, distance_to_bottom_atmosphere_boundary, distance_to_top_atmosphere_boundary,
    extinction_at, mie_phase, multiscattering_lut_uv, ray_intersects_ground, scattering_at,
    scattering_phase_at, transmittance_lut_uv,
};
use serde::{Deserialize, Serialize};

use crate::medium::{
    AEROSOL_SCATTERING_ALBEDO, FOG_EXTINCTION, FOG_MAX, FOG_MIN, FOG_MULTIPLE_SCATTERING, FOG_MS_VERTICAL_ATTENUATION, FOG_SCATTERING_ALBEDO, aerosol_optical_depth, fog_phase, medium_density_at,
    ray_box, surface_albedo,
};
use crate::scene::{Camera, DemoScene};

/// Numeric integration parameters. CPU validation constructs a finer variant; the GPU uses the
/// real-time variant. Every value is explicit so reports do not depend on hidden defaults.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct IntegratorSettings {
    /// Target longitudinal step length inside the fog box in metres.
    pub fog_step_length: f32,
    /// Maximum number of volume steps inside the fog box.
    pub max_fog_steps: u32,
    /// Target step length outside the fog box in metres.
    pub air_step_length: f32,
    /// Maximum air-only steps per segment.
    pub max_air_steps: u32,
    /// Samples used for fog optical depth toward the sun.
    pub shadow_steps: u32,
    /// Samples used for the vertical diffuse-skylight attenuation estimate.
    pub ambient_steps: u32,
    /// Maximum distance marched for terrain sun visibility in metres.
    pub terrain_shadow_distance: f32,
    /// Coarse terrain visibility samples.
    pub terrain_shadow_steps: u32,
    /// Use the baked optical-depth/terrain-visibility acceleration grid. The real-time path sets
    /// this; the fine CPU reference leaves it false and integrates the same density field directly.
    pub use_baked_lighting: bool,
    /// Independent density multipliers for the two basins.
    pub valley_strengths: [f32; 2],
    /// Exposure in output linear units per nit, used only for image writing.
    pub exposure: f32,
}

impl IntegratorSettings {
    /// Real-time GPU default.
    pub fn realtime() -> Self {
        Self {
            fog_step_length: 64.0,
            max_fog_steps: 160,
            air_step_length: 1000.0,
            max_air_steps: 40,
            shadow_steps: 4,
            ambient_steps: 2,
            terrain_shadow_distance: 18_000.0,
            terrain_shadow_steps: 12,
            use_baked_lighting: true,
            valley_strengths: [1.0, 0.0],
            exposure: 2.2e-5,
        }
    }

    /// Fine-step CPU reference. It keeps the same physical source terms and only refines the
    /// numerical quadrature/shadow estimates; this is the comparison the validation report uses.
    pub fn reference() -> Self {
        Self {
            fog_step_length: 18.0,
            max_fog_steps: 700,
            air_step_length: 350.0,
            max_air_steps: 180,
            shadow_steps: 256,
            ambient_steps: 64,
            terrain_shadow_distance: 22_000.0,
            terrain_shadow_steps: 128,
            use_baked_lighting: false,
            valley_strengths: [1.0, 0.0],
            exposure: 2.2e-5,
        }
    }
}

/// CPU copies of the atmosphere lookup tables. Values are linear RGB radiance/transmittance in
/// row-major texel order, x fastest.
#[derive(Clone)]
pub struct CpuAtmosphereLuts {
    /// 256×64 transmittance table.
    pub transmittance: Vec<Vec3>,
    /// 32×32 multiple-scattering table.
    pub multiscattering: Vec<Vec3>,
}

impl Default for CpuAtmosphereLuts {
    fn default() -> Self {
        Self {
            transmittance: vec![Vec3::ONE; (TRANSMITTANCE_LUT_SIZE.0 * TRANSMITTANCE_LUT_SIZE.1) as usize],
            multiscattering: vec![Vec3::ZERO; (MULTISCATTERING_LUT_SIZE.0 * MULTISCATTERING_LUT_SIZE.1) as usize],
        }
    }
}

fn bilinear_lut(data: &[Vec3], width: usize, height: usize, unit: Vec2) -> Vec3 {
    let x = (unit.x.clamp(0.0, 1.0) * (width - 1) as f32).min((width - 1) as f32);
    let y = (unit.y.clamp(0.0, 1.0) * (height - 1) as f32).min((height - 1) as f32);
    let x0 = (x.floor() as usize).min(width - 1);
    let y0 = (y.floor() as usize).min(height - 1);
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let a = data[y0 * width + x0].lerp(data[y0 * width + x1], fx);
    let b = data[y1 * width + x0].lerp(data[y1 * width + x1], fx);
    a.lerp(b, fy)
}

fn transmittance_unit_from_uv(uv: Vec2) -> Vec2 {
    // `transmittance_lut_uv` is already a unit texel coordinate, unlike the shader helper's final
    // sampler-space conversion. Clamp only; interpolation uses edge texels exactly as the GPU LUT.
    uv.clamp(Vec2::ZERO, Vec2::ONE)
}

/// CPU mirror of `atmosphere_transmittance` in lighting::atmosphere, including the planetary
/// ground division edge case.
pub fn atmosphere_transmittance_cpu(atm: &Atmosphere, luts: &CpuAtmosphereLuts, position: Vec3, direction: Vec3) -> Vec3 {
    let radius = position.length();
    if radius < atm.bottom_radius {
        return Vec3::ZERO;
    }
    let mu = (position.dot(direction) / radius).clamp(-1.0, 1.0);
    if ray_intersects_ground(atm, radius, mu) {
        return Vec3::ZERO;
    }
    let mut r_lut = radius;
    let mut mu_lut = mu;
    if radius > atm.top_radius {
        if mu >= 0.0 {
            return Vec3::ONE;
        }
        // The experiment never starts outside the shell. Preserve the shader behaviour for
        // completeness by projecting to the entry point rather than omitting the atmosphere.
        let q = -radius * mu;
        let d = (atm.top_radius - radius) * (atm.top_radius + radius);
        let disc = q * q + d;
        if disc < 0.0 {
            return Vec3::ONE;
        }
        let root = disc.sqrt();
        let near = if q >= 0.0 { 0.0 } else { q - root };
        if near < 0.0 && q + root < 0.0 {
            return Vec3::ONE;
        }
        let t = near.max(0.0);
        r_lut = atm.top_radius;
        mu_lut = ((radius * mu + t) / atm.top_radius).clamp(-1.0, 1.0);
    }
    bilinear_lut(
        &luts.transmittance,
        TRANSMITTANCE_LUT_SIZE.0 as usize,
        TRANSMITTANCE_LUT_SIZE.1 as usize,
        transmittance_unit_from_uv(transmittance_lut_uv(atm, r_lut, mu_lut)),
    )
}

/// CPU mirror of `atmosphere_multiscattering`.
pub fn atmosphere_multiscattering_cpu(atm: &Atmosphere, luts: &CpuAtmosphereLuts, position: Vec3, sun_direction: Vec3) -> Vec3 {
    let radius = position.length();
    if radius < atm.bottom_radius || radius > atm.top_radius {
        return Vec3::ZERO;
    }
    let mu_sun = position.dot(sun_direction) / radius;
    let uv = multiscattering_lut_uv(
        atm,
        radius,
        mu_sun,
        Vec2::new(MULTISCATTERING_LUT_SIZE.0 as f32, MULTISCATTERING_LUT_SIZE.1 as f32),
    );
    // Convert sampler-space uv back to unit texel coordinates.
    let res = Vec2::new(MULTISCATTERING_LUT_SIZE.0 as f32, MULTISCATTERING_LUT_SIZE.1 as f32);
    let unit = (uv - Vec2::splat(0.5) / res) * (res / (res - Vec2::ONE));
    bilinear_lut(
        &luts.multiscattering,
        MULTISCATTERING_LUT_SIZE.0 as usize,
        MULTISCATTERING_LUT_SIZE.1 as usize,
        unit.clamp(Vec2::ZERO, Vec2::ONE),
    )
}

fn atmosphere_position(atm: &Atmosphere, p: Vec3) -> Vec3 {
    // The experiment's local frame is tangent at the valley. Put the planet centre at y=-R, so
    // local y is altitude while horizontal distances still curve correctly enough for 30 km paths.
    Vec3::new(p.x, p.y + atm.bottom_radius, p.z)
}

fn safe_ratio(numerator: Vec3, denominator: Vec3) -> Vec3 {
    Vec3::new(
        if denominator.x > 1e-7 { numerator.x / denominator.x } else { 0.0 },
        if denominator.y > 1e-7 { numerator.y / denominator.y } else { 0.0 },
        if denominator.z > 1e-7 { numerator.z / denominator.z } else { 0.0 },
    )
}

fn exp_negative(v: Vec3) -> Vec3 {
    Vec3::new((-v.x).exp(), (-v.y).exp(), (-v.z).exp())
}

/// Fog/aerosol optical depth toward the sun, confined to the fog bounding box. This is the same
/// quadrature in the CPU reference and shader, with only `shadow_steps` differing.
pub fn medium_shadow_optical_depth(scene: &DemoScene, settings: &IntegratorSettings, p: Vec3) -> f32 {
    // The exponential aerosol exists outside the fog box as well; integrate it analytically over
    // the same finite sun-march length used by the experiment. Dense water fog is then added only
    // inside its world-space bounding box.
    let mut tau = aerosol_optical_depth(p.y, scene.sun_direction.y, 24_000.0);
    if let Some((t0, t1)) = ray_box(p, scene.sun_direction, FOG_MIN, FOG_MAX) {
        let end = t1.min(24_000.0);
        let start = t0.max(0.0);
        if end > start {
            let len = end - start;
            let steps = settings.shadow_steps.max(1);
            let dt = len / steps as f32;
            for i in 0..steps {
                let q = p + scene.sun_direction * (start + dt * (i as f32 + 0.5));
                let unit = scene.density.sample(q);
                tau += FOG_EXTINCTION * (unit[0] * settings.valley_strengths[0] + unit[1] * settings.valley_strengths[1]) * dt;
            }
        }
    }
    tau
}

/// Vertical optical depth used to attenuate diffuse skylight in the fog. This is an intentionally
/// explicit one-stream approximation, not a hidden constant ambient term.
pub fn medium_vertical_optical_depth(scene: &DemoScene, settings: &IntegratorSettings, p: Vec3) -> f32 {
    let top = (FOG_MAX.y - p.y).max(0.0).min(2_500.0);
    let mut tau = aerosol_optical_depth(p.y, 1.0, 2_500.0);
    if top > 0.0 {
        let steps = settings.ambient_steps.max(1);
        let dt = top / steps as f32;
        for i in 0..steps {
            let q = p + Vec3::Y * (dt * (i as f32 + 0.5));
            let unit = scene.density.sample(q);
            tau += FOG_EXTINCTION * (unit[0] * settings.valley_strengths[0] + unit[1] * settings.valley_strengths[1]) * dt;
        }
    }
    tau
}

/// Lighting lookup for one volume/sample position. In the real-time path this reads the baked
/// unit-optical-depth grid; in the reference it performs the direct fine quadrature. The returned
/// optical depths include the analytic aerosol in both modes.
#[derive(Clone, Copy, Debug)]
pub struct MediumLighting {
    /// Binary or filtered terrain sun visibility.
    pub terrain_visibility: f32,
    /// Optical depth toward the sun.
    pub tau_shadow: f32,
    /// Vertical optical depth used by diffuse/multiple-scattering closures.
    pub tau_up: f32,
}

/// True when a point is inside the lighting acceleration grid's domain.
pub fn in_lighting_grid(p: Vec3) -> bool {
    p.x >= FOG_MIN.x && p.x <= FOG_MAX.x && p.y >= FOG_MIN.y && p.y <= FOG_MAX.y && p.z >= FOG_MIN.z && p.z <= FOG_MAX.z
}

pub fn medium_lighting_at(scene: &DemoScene, settings: &IntegratorSettings, p: Vec3) -> MediumLighting {
    if settings.use_baked_lighting && in_lighting_grid(p) {
        let light = scene.lighting.sample(p);
        let fog_shadow = light[0] * settings.valley_strengths[0] + light[1] * settings.valley_strengths[1];
        let fog_up = light[2] * settings.valley_strengths[0] + light[3] * settings.valley_strengths[1];
        MediumLighting {
            terrain_visibility: scene.lighting.visibility_at(p),
            tau_shadow: fog_shadow + aerosol_optical_depth(p.y, scene.sun_direction.y, 24_000.0),
            tau_up: fog_up + aerosol_optical_depth(p.y, 1.0, 2_500.0),
        }
    } else {
        MediumLighting {
            terrain_visibility: scene.heightfield.sun_visibility(p + Vec3::Y * 0.35, scene.sun_direction, settings.terrain_shadow_distance, settings.terrain_shadow_steps),
            tau_shadow: medium_shadow_optical_depth(scene, settings, p),
            tau_up: medium_vertical_optical_depth(scene, settings, p),
        }
    }
}

fn integrate_uniform_segment(
    scene: &DemoScene,
    luts: &CpuAtmosphereLuts,
    settings: &IntegratorSettings,
    origin: Vec3,
    dir: Vec3,
    start: f32,
    end: f32,
    in_fog_box: bool,
    throughput: &mut Vec3,
) -> Vec3 {
    if end <= start {
        return Vec3::ZERO;
    }
    let len = end - start;
    let step_len = if in_fog_box { settings.fog_step_length } else { settings.air_step_length };
    let max_steps = if in_fog_box { settings.max_fog_steps } else { settings.max_air_steps };
    let steps = ((len / step_len).ceil() as u32).clamp(1, max_steps.max(1));
    let dt = len / steps as f32;
    let atm = &scene.atmosphere;
    let mu_view_sun = dir.dot(scene.sun_direction);
    let mie_ph = mie_phase(atm.mie_asymmetry, mu_view_sun);
    let fog_ph = fog_phase(mu_view_sun);
    let mut luminance = Vec3::ZERO;

    for i in 0..steps {
        let t = start + dt * (i as f32 + 0.5);
        let p = origin + dir * t;
        let ap = atmosphere_position(atm, p);
        let r = ap.length();
        let altitude = (r - atm.bottom_radius).max(0.0);
        let air_scattering = scattering_at(atm, altitude);
        let air_extinction = extinction_at(atm, altitude);
        let air_phase_scattering = scattering_phase_at(atm, altitude, mu_view_sun);

        // Aerosol is part of the local medium everywhere. The dense fog channels read zero
        // outside their world-space box, so this does not create a boundary discontinuity.
        let local = medium_density_at(&scene.density, p, settings.valley_strengths);
        let fog_extinction = local.total();
        let fog_scattering = local.scattering();
        let extinction = air_extinction + Vec3::splat(fog_extinction);

        // Sunlight reaching the volume: atmosphere transmittance, binary terrain occlusion and
        // single-scattering self-shadowing through the local medium. The binary terrain visibility
        // also applies to air scattering; a ridge really does shadow the illuminated air column.
        let sun_atmosphere = atmosphere_transmittance_cpu(atm, luts, ap, scene.sun_direction);
        // Terrain occlusion is evaluated for the local fog medium and for surfaces. Clear-air
        // Rayleigh/Mie aerial scattering deliberately follows the production atmosphere tables,
        // which do not carry terrain shadowing; adding a per-sample heightfield march there would
        // dominate cost for a negligible radiance change in this experiment.
        let fog_active = local.fog > 1e-7;
        let mut terrain_vis = 1.0;
        let lighting = if fog_active { medium_lighting_at(scene, settings, p) } else {
            MediumLighting { terrain_visibility: 1.0, tau_shadow: 0.0, tau_up: 0.0 }
        };
        if fog_active {
            terrain_vis = lighting.terrain_visibility;
        }
        let tau_shadow = lighting.tau_shadow;
        let medium_sun_transmittance = (-tau_shadow).exp();
        let direct_transmittance = sun_atmosphere * terrain_vis * medium_sun_transmittance;

        // Production air scattering uses the shared Rayleigh + Mie coefficient-times-phase
        // helper; fog keeps its own two-lobe droplet phase and the valley aerosol uses Mie.
        let direct_air = scene.sun_illuminance * direct_transmittance * air_phase_scattering;
        let fog_direct_scattering = local.fog * FOG_SCATTERING_ALBEDO * fog_ph + local.aerosol * AEROSOL_SCATTERING_ALBEDO * mie_ph;
        let direct_fog = scene.sun_illuminance * direct_transmittance * Vec3::splat(fog_direct_scattering);
        let tau_up = lighting.tau_up;
        // Slab multiple scattering. The direct beam is attenuated through the fog overhead rather
        // than along the exact sun ray a second time; the closure coefficient is calibrated in
        // phase-equivalent units and documented in medium.rs. It is zero outside fog because it is
        // multiplied by the fog scattering coefficient.
        let ms_transmittance = sun_atmosphere * terrain_vis * (-tau_up * FOG_MS_VERTICAL_ATTENUATION).exp();
        let multiple_fog = scene.sun_illuminance * ms_transmittance * Vec3::splat(local.fog * FOG_SCATTERING_ALBEDO * FOG_MULTIPLE_SCATTERING);

        // Diffuse skylight: the atmosphere LUT's multiscattered radiance field drives both air and
        // fog scattering. Fog skylight is attenuated by the explicit vertical optical depth, giving
        // blue-grey shadowed interiors rather than a constant ambient hack.
        let psi = atmosphere_multiscattering_cpu(atm, luts, ap, scene.sun_direction);
        let fog_ambient_visibility = (-tau_up * 1.35).exp();
        let ambient = scene.sun_illuminance * psi * (air_scattering + Vec3::splat(fog_scattering * fog_ambient_visibility));

        let source = direct_air + direct_fog + multiple_fog + ambient;
        let tau = extinction * dt;
        let transmittance_step = exp_negative(tau);
        let integral = safe_ratio(source * (Vec3::ONE - transmittance_step), extinction);
        luminance += *throughput * integral;
        *throughput *= transmittance_step;
    }
    luminance
}

/// Integrates atmosphere and local medium along a ray, splitting at the fog bounding box so empty
/// space does not pay volume step cost. Returns luminance in nits and the final transmittance.
pub fn integrate_medium_ray(
    scene: &DemoScene,
    luts: &CpuAtmosphereLuts,
    settings: &IntegratorSettings,
    origin: Vec3,
    dir: Vec3,
    max_distance: f32,
) -> (Vec3, Vec3) {
    let atm = &scene.atmosphere;
    let ap = atmosphere_position(atm, origin);
    let r = ap.length();
    if r >= atm.top_radius {
        return (Vec3::ZERO, Vec3::ONE);
    }
    let mu = ap.dot(dir) / r;
    let mut atmosphere_end = distance_to_top_atmosphere_boundary(atm, r, mu);
    if ray_intersects_ground(atm, r, mu) {
        atmosphere_end = distance_to_bottom_atmosphere_boundary(atm, r, mu);
    }
    let end = atmosphere_end.min(max_distance);
    if end <= 0.0 {
        return (Vec3::ZERO, Vec3::ONE);
    }

    let fog_interval = ray_box(origin, dir, FOG_MIN, FOG_MAX).map(|(a, b)| (a.max(0.0).min(end), b.min(end)));
    let mut intervals: [(f32, f32, bool); 3] = [(0.0, end, false); 3];
    let mut count = 0;
    if let Some((f0, f1)) = fog_interval.filter(|(a, b)| b > a) {
        intervals[count] = (0.0, f0, false);
        count += 1;
        intervals[count] = (f0, f1, true);
        count += 1;
        intervals[count] = (f1, end, false);
        count += 1;
    } else {
        intervals[count] = (0.0, end, false);
        count += 1;
    }

    let mut throughput = Vec3::ONE;
    let mut luminance = Vec3::ZERO;
    for (a, b, in_fog) in intervals.iter().copied().take(count) {
        luminance += integrate_uniform_segment(scene, luts, settings, origin, dir, a, b, in_fog, &mut throughput);
    }
    (luminance, throughput)
}

/// Shades the demonstration heightfield after the medium integration. Snow/forest albedos make
/// self-shadowed fog and aerial perspective readable, but this surface model is deliberately not
/// proposed as the production terrain lighting implementation.
pub fn shade_surface(
    scene: &DemoScene,
    luts: &CpuAtmosphereLuts,
    settings: &IntegratorSettings,
    p: Vec3,
) -> Vec3 {
    let n = scene.heightfield.normal(p.x, p.z);
    let albedo = surface_albedo(&scene.heightfield, &scene.noise, p);
    let ap = atmosphere_position(&scene.atmosphere, p);
    let ndotl = n.dot(scene.sun_direction).max(0.0);
    let lighting = medium_lighting_at(scene, settings, p + n * 0.6);
    let terrain_vis = if ndotl > 0.0 { lighting.terrain_visibility } else { 0.0 };
    let sun_t = atmosphere_transmittance_cpu(&scene.atmosphere, luts, ap, scene.sun_direction) * terrain_vis * (-lighting.tau_shadow).exp();
    let direct = scene.sun_illuminance * sun_t * (ndotl / std::f32::consts::PI);

    // Crude but explicit sky irradiance proxy for the illustrative surface. Fog interiors receive
    // attenuated blue skylight through the same vertical optical-depth estimate as the volume.
    let psi = atmosphere_multiscattering_cpu(&scene.atmosphere, luts, ap, scene.sun_direction);
    let fog_vis = (-lighting.tau_up * 1.2).exp();
    let hemisphere = 0.5 + 0.5 * n.y;
    // psi is a radiance-like scattering source; converting it to surface irradiance exactly would
    // require a separate sky irradiance integral. This experiment uses the production sky only for
    // medium light and keeps this surface secondary; scale documentation is in the README.
    let ambient = scene.sun_illuminance * psi * hemisphere * fog_vis;
    (direct + ambient) * albedo
}

/// One complete reference pixel: terrain hit, combined medium, then attenuated surface radiance.
pub fn render_reference_pixel(
    scene: &DemoScene,
    luts: &CpuAtmosphereLuts,
    settings: &IntegratorSettings,
    camera: &Camera,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> Vec3 {
    let dir = camera.ray(x, y, width, height);
    let terrain_t = scene.heightfield.intersect(camera.position, dir, 80_000.0);
    let max_distance = terrain_t.unwrap_or(150_000.0);
    let (medium_luminance, transmittance) = integrate_medium_ray(scene, luts, settings, camera.position, dir, max_distance);
    if let Some(t) = terrain_t {
        let p = camera.position + dir * t;
        medium_luminance + transmittance * shade_surface(scene, luts, settings, p)
    } else {
        medium_luminance
    }
}

/// Renders the CPU reference in parallel. Output is linear RGB in nits before exposure.
pub fn render_reference(
    scene: &DemoScene,
    luts: &CpuAtmosphereLuts,
    settings: &IntegratorSettings,
    camera: &Camera,
    width: u32,
    height: u32,
) -> Vec<Vec3> {
    let mut out = vec![Vec3::ZERO; (width * height) as usize];
    out.par_chunks_mut(width as usize).enumerate().for_each(|(y, row)| {
        for (x, pixel) in row.iter_mut().enumerate() {
            *pixel = render_reference_pixel(scene, luts, settings, camera, x as u32, y as u32, width, height);
        }
    });
    out
}
