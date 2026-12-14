//! CPU fine-step reference integrator.
//!
//! This renderer uses the production atmosphere tables but performs the combined atmosphere,
//! height-dependent aerosol, fog-density, terrain-shadow and surface integration on the CPU. It
//! is the quantitative reference for the real-time shader, not a fast preview path.

use glam::{Vec2, Vec3};
use lighting::atmosphere::{MULTISCATTERING_LUT_SIZE, TRANSMITTANCE_LUT_SIZE};
use rayon::prelude::*;
use render_core::shaders::atmosphere::{
    Atmosphere, distance_to_bottom_atmosphere_boundary, distance_to_top_atmosphere_boundary,
    extinction_at, mie_phase, multiscattering_lut_uv, ray_intersects_ground, scattering_at,
    scattering_phase_at, transmittance_lut_uv,
};
use serde::{Deserialize, Serialize};

use crate::medium::{
    AEROSOL_SCATTERING_ALBEDO, FOG_EXTINCTION, FOG_MAX, FOG_MIN, FOG_MS_VERTICAL_ATTENUATION,
    FOG_MULTIPLE_SCATTERING, FOG_SCATTERING_ALBEDO, FOG_VERTICAL_STEP, LOWRES_EDGE_OPTICAL_DEPTH,
    aerosol_optical_depth, fog_phase, medium_density_at, ray_box, surface_albedo,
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
    /// Direct medium optical-depth samples used once per opaque surface hit. Volume samples use
    /// the acceleration bake, but surface pixels are sparse enough to afford accurate shading rays.
    pub surface_shadow_steps: u32,
    /// Vertical medium optical-depth samples used once per opaque surface hit.
    pub surface_ambient_steps: u32,
    /// Use the baked unit-optical-depth acceleration grid for in-volume lighting. Terrain
    /// visibility is a separate sun-shadow-map input. The real-time path sets this; the fine CPU
    /// reference leaves it false and integrates the same density field directly.
    pub use_baked_lighting: bool,
    /// Validation diagnostic: use the exact terrain visibility oracle for in-volume lighting even
    /// when optical depth comes from the acceleration bake. Production keeps this false; it exists
    /// to separate visibility-representation error from optical-depth error.
    pub exact_volume_terrain_visibility: bool,
    /// Independent density multipliers for the two basins.
    pub valley_strengths: [f32; 2],
    /// Spatial resolution divisor for the real-time participating-media pass. Four is the frozen
    /// production candidate; two is a quality/cost ablation and one is the full-resolution control.
    /// The fine reference ignores upsampling and remains a direct full-resolution integration.
    pub volume_resolution_divisor: u32,
    /// Weighted transmittance-optical-depth variation that triggers full-resolution refinement.
    /// This is a numerical reconstruction control, not a change to the medium model.
    pub lowres_edge_optical_depth: f32,
    /// Relative inscattered-luminance curvature that triggers full-resolution refinement.
    pub lowres_edge_luminance: f32,
    /// Exposure in output linear units per nit, used only for image writing.
    pub exposure: f32,
}

impl IntegratorSettings {
    /// Real-time GPU default.
    pub fn realtime() -> Self {
        Self {
            fog_step_length: 128.0,
            max_fog_steps: 320,
            air_step_length: 1000.0,
            max_air_steps: 40,
            shadow_steps: 4,
            ambient_steps: 2,
            terrain_shadow_distance: 18_000.0,
            surface_shadow_steps: 64,
            surface_ambient_steps: 16,
            use_baked_lighting: true,
            exact_volume_terrain_visibility: false,
            valley_strengths: [1.0, 0.0],
            volume_resolution_divisor: 4,
            lowres_edge_optical_depth: LOWRES_EDGE_OPTICAL_DEPTH,
            lowres_edge_luminance: 0.015,
            exposure: 2.2e-5,
        }
    }

    /// Fine-step CPU reference. It keeps the same physical source terms and only refines the
    /// numerical quadrature/shadow estimates; this is the comparison the validation report uses.
    pub fn reference() -> Self {
        Self {
            fog_step_length: 9.0,
            max_fog_steps: 5000,
            air_step_length: 350.0,
            max_air_steps: 180,
            shadow_steps: 1024,
            ambient_steps: 256,
            terrain_shadow_distance: 22_000.0,
            surface_shadow_steps: 1024,
            surface_ambient_steps: 256,
            use_baked_lighting: false,
            exact_volume_terrain_visibility: false,
            valley_strengths: [1.0, 0.0],
            volume_resolution_divisor: 1,
            lowres_edge_optical_depth: LOWRES_EDGE_OPTICAL_DEPTH,
            lowres_edge_luminance: 0.015,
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
            transmittance: vec![
                Vec3::ONE;
                (TRANSMITTANCE_LUT_SIZE.0 * TRANSMITTANCE_LUT_SIZE.1) as usize
            ],
            multiscattering: vec![
                Vec3::ZERO;
                (MULTISCATTERING_LUT_SIZE.0 * MULTISCATTERING_LUT_SIZE.1) as usize
            ],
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
pub fn atmosphere_transmittance_cpu(
    atm: &Atmosphere,
    luts: &CpuAtmosphereLuts,
    position: Vec3,
    direction: Vec3,
) -> Vec3 {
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
pub fn atmosphere_multiscattering_cpu(
    atm: &Atmosphere,
    luts: &CpuAtmosphereLuts,
    position: Vec3,
    sun_direction: Vec3,
) -> Vec3 {
    let radius = position.length();
    if radius < atm.bottom_radius || radius > atm.top_radius {
        return Vec3::ZERO;
    }
    let mu_sun = position.dot(sun_direction) / radius;
    let uv = multiscattering_lut_uv(
        atm,
        radius,
        mu_sun,
        Vec2::new(
            MULTISCATTERING_LUT_SIZE.0 as f32,
            MULTISCATTERING_LUT_SIZE.1 as f32,
        ),
    );
    // Convert sampler-space uv back to unit texel coordinates.
    let res = Vec2::new(
        MULTISCATTERING_LUT_SIZE.0 as f32,
        MULTISCATTERING_LUT_SIZE.1 as f32,
    );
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
        if denominator.x > 1e-7 {
            numerator.x / denominator.x
        } else {
            0.0
        },
        if denominator.y > 1e-7 {
            numerator.y / denominator.y
        } else {
            0.0
        },
        if denominator.z > 1e-7 {
            numerator.z / denominator.z
        } else {
            0.0
        },
    )
}

fn exp_negative(v: Vec3) -> Vec3 {
    Vec3::new((-v.x).exp(), (-v.y).exp(), (-v.z).exp())
}

/// Fog/aerosol optical depth toward the sun, confined to the fog bounding box. This is the same
/// quadrature in the CPU reference and shader, with only `shadow_steps` differing.
pub fn medium_shadow_optical_depth(
    scene: &DemoScene,
    settings: &IntegratorSettings,
    p: Vec3,
) -> f32 {
    medium_shadow_optical_depth_count(scene, p, settings.shadow_steps, settings.valley_strengths)
}

/// Direct numerical medium optical depth toward the sun with an explicit quadrature count.
pub fn medium_shadow_optical_depth_count(
    scene: &DemoScene,
    p: Vec3,
    steps: u32,
    valley_strengths: [f32; 2],
) -> f32 {
    // The exponential aerosol exists outside the fog box as well; integrate it analytically over
    // the same finite sun-march length used by the experiment. Dense water fog is then added only
    // inside its world-space bounding box.
    let mut tau = aerosol_optical_depth(p.y, scene.sun_direction.y, 24_000.0);
    if let Some((t0, t1)) = ray_box(p, scene.sun_direction, FOG_MIN, FOG_MAX) {
        let end = t1.min(24_000.0);
        let start = t0.max(0.0);
        if end > start {
            let len = end - start;
            let steps = steps.max(1);
            let dt = len / steps as f32;
            for i in 0..steps {
                let q = p + scene.sun_direction * (start + dt * (i as f32 + 0.5));
                let unit = scene.density.sample(q);
                tau += FOG_EXTINCTION
                    * (unit[0] * valley_strengths[0] + unit[1] * valley_strengths[1])
                    * dt;
            }
        }
    }
    tau
}

/// Vertical optical depth used to attenuate diffuse skylight in the fog. This is an intentionally
/// explicit one-stream approximation, not a hidden constant ambient term.
pub fn medium_vertical_optical_depth(
    scene: &DemoScene,
    settings: &IntegratorSettings,
    p: Vec3,
) -> f32 {
    medium_vertical_optical_depth_count(scene, p, settings.ambient_steps, settings.valley_strengths)
}

/// Direct numerical vertical medium optical depth with an explicit quadrature count.
pub fn medium_vertical_optical_depth_count(
    scene: &DemoScene,
    p: Vec3,
    steps: u32,
    valley_strengths: [f32; 2],
) -> f32 {
    let top = (FOG_MAX.y - p.y).clamp(0.0, 2_500.0);
    let mut tau = aerosol_optical_depth(p.y, 1.0, 2_500.0);
    if top > 0.0 {
        let steps = steps.max(1);
        let dt = top / steps as f32;
        for i in 0..steps {
            let q = p + Vec3::Y * (dt * (i as f32 + 0.5));
            let unit = scene.density.sample(q);
            tau += FOG_EXTINCTION
                * (unit[0] * valley_strengths[0] + unit[1] * valley_strengths[1])
                * dt;
        }
    }
    tau
}

/// Lighting lookup for one volume/sample position. In the real-time path this reads the baked
/// unit-optical-depth grid; in the reference it performs the direct fine quadrature. The returned
/// optical depths include the analytic aerosol in both modes.
#[derive(Clone, Copy, Debug)]
pub struct MediumLighting {
    /// Optical depth toward the sun.
    pub tau_shadow: f32,
    /// Vertical optical depth used by diffuse/multiple-scattering closures.
    pub tau_up: f32,
}

/// True when a point is inside the lighting acceleration grid's domain.
pub fn in_lighting_grid(p: Vec3) -> bool {
    p.x >= FOG_MIN.x
        && p.x <= FOG_MAX.x
        && p.y >= FOG_MIN.y
        && p.y <= FOG_MAX.y
        && p.z >= FOG_MIN.z
        && p.z <= FOG_MAX.z
}

pub fn medium_lighting_at(
    scene: &DemoScene,
    settings: &IntegratorSettings,
    p: Vec3,
) -> MediumLighting {
    if settings.use_baked_lighting && in_lighting_grid(p) {
        let light = scene.lighting.sample(p);
        let fog_shadow =
            light[0] * settings.valley_strengths[0] + light[1] * settings.valley_strengths[1];
        let fog_up =
            light[2] * settings.valley_strengths[0] + light[3] * settings.valley_strengths[1];
        MediumLighting {
            tau_shadow: fog_shadow + aerosol_optical_depth(p.y, scene.sun_direction.y, 24_000.0),
            tau_up: fog_up + aerosol_optical_depth(p.y, 1.0, 2_500.0),
        }
    } else {
        MediumLighting {
            tau_shadow: medium_shadow_optical_depth(scene, settings, p),
            tau_up: medium_vertical_optical_depth(scene, settings, p),
        }
    }
}

#[allow(clippy::too_many_arguments)]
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
    let step_len = if in_fog_box {
        settings.fog_step_length
    } else {
        settings.air_step_length
    };
    let max_steps = if in_fog_box {
        settings.max_fog_steps
    } else {
        settings.max_air_steps
    };
    let steps = ((len / step_len).ceil() as u32).clamp(1, max_steps.max(1));
    let uniform_dt = len / steps as f32;
    let atm = &scene.atmosphere;
    let mu_view_sun = dir.dot(scene.sun_direction);
    let mie_ph = mie_phase(atm.mie_asymmetry, mu_view_sun);
    let fog_ph = fog_phase(mu_view_sun);
    let mut luminance = Vec3::ZERO;

    let mut cursor = start;
    let mut guard = 0u32;
    while cursor < end && guard < steps + 512 {
        guard += 1;
        let mut dt = uniform_dt.min(end - cursor);
        if in_fog_box && dir.y.abs() > 1e-6 {
            // The inversion/noise structure is predominantly vertical. A fixed horizontal-ray
            // length that is adequate outside the inversion can still move tens of metres across
            // steep transition/shadow structure on descent rays; cap vertical traversal per sample.
            dt = dt.min(FOG_VERTICAL_STEP / dir.y.abs());
        }
        dt = dt.max(0.0);
        if dt <= 1e-6 {
            break;
        }
        let t = cursor + dt * 0.5;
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
        let lighting = if fog_active {
            medium_lighting_at(scene, settings, p)
        } else {
            MediumLighting {
                tau_shadow: 0.0,
                tau_up: 0.0,
            }
        };
        if fog_active {
            // Production-shaped visibility interface: depth comparison/reconstruction in the
            // terrain shadow map. The exact heightfield oracle remains a validation diagnostic.
            terrain_vis = scene.sun_shadow.visibility_at(p + Vec3::Y * 0.35);
            if settings.exact_volume_terrain_visibility {
                terrain_vis = if scene.heightfield.occluded_exact(
                    p + Vec3::Y * 0.35,
                    scene.sun_direction,
                    0.0,
                    settings.terrain_shadow_distance,
                ) {
                    0.0
                } else {
                    1.0
                };
            }
        }
        let tau_shadow = lighting.tau_shadow;
        let medium_sun_transmittance = (-tau_shadow).exp();
        let direct_transmittance = sun_atmosphere * terrain_vis * medium_sun_transmittance;

        // Production air scattering uses the shared Rayleigh + Mie coefficient-times-phase
        // helper; fog keeps its own two-lobe droplet phase and the valley aerosol uses Mie.
        let direct_air = scene.sun_illuminance * direct_transmittance * air_phase_scattering;
        let fog_direct_scattering = local.fog * FOG_SCATTERING_ALBEDO * fog_ph
            + local.aerosol * AEROSOL_SCATTERING_ALBEDO * mie_ph;
        let direct_fog =
            scene.sun_illuminance * direct_transmittance * Vec3::splat(fog_direct_scattering);
        let tau_up = lighting.tau_up;
        // Slab multiple scattering. The direct beam is attenuated through the fog overhead rather
        // than along the exact sun ray a second time; the closure coefficient is calibrated in
        // phase-equivalent units and documented in medium.rs. It is zero outside fog because it is
        // multiplied by the fog scattering coefficient.
        let ms_transmittance =
            sun_atmosphere * terrain_vis * (-tau_up * FOG_MS_VERTICAL_ATTENUATION).exp();
        let multiple_fog = scene.sun_illuminance
            * ms_transmittance
            * Vec3::splat(local.fog * FOG_SCATTERING_ALBEDO * FOG_MULTIPLE_SCATTERING);

        // Diffuse skylight: the atmosphere LUT's multiscattered radiance field drives both air and
        // fog scattering. Fog skylight is attenuated by the explicit vertical optical depth, giving
        // blue-grey shadowed interiors rather than a constant ambient approximation.
        let psi = atmosphere_multiscattering_cpu(atm, luts, ap, scene.sun_direction);
        let fog_ambient_visibility = (-tau_up * 1.35).exp();
        let ambient = scene.sun_illuminance
            * psi
            * (air_scattering + Vec3::splat(fog_scattering * fog_ambient_visibility));

        let source = direct_air + direct_fog + multiple_fog + ambient;
        let tau = extinction * dt;
        let transmittance_step = exp_negative(tau);
        let integral = safe_ratio(source * (Vec3::ONE - transmittance_step), extinction);
        luminance += *throughput * integral;
        *throughput *= transmittance_step;
        cursor += dt;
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

    let fog_interval =
        ray_box(origin, dir, FOG_MIN, FOG_MAX).map(|(a, b)| (a.max(0.0).min(end), b.min(end)));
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
        luminance += integrate_uniform_segment(
            scene,
            luts,
            settings,
            origin,
            dir,
            a,
            b,
            in_fog,
            &mut throughput,
        );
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
    let surface_lighting_p = p + n * 0.6;
    // Surface optical depth deliberately uses the sparse direct quadrature rather than the coarse
    // volume lighting bake. Opaque radiance is an input to production fog composition and must be
    // fog-aware; one 64/16-sample lighting ray per surface pixel is affordable at that rate, while
    // using it at every volume step is not. The bake remains responsible for dense in-volume
    // lighting and is audited separately by lightscan.
    let (tau_shadow, tau_up) = (
        medium_shadow_optical_depth_count(
            scene,
            surface_lighting_p,
            settings.surface_shadow_steps,
            settings.valley_strengths,
        ),
        medium_vertical_optical_depth_count(
            scene,
            surface_lighting_p,
            settings.surface_ambient_steps,
            settings.valley_strengths,
        ),
    );
    // Opaque-surface sun visibility is a terrain-interface input, not a coarse volume-filtered
    // value: trilinearly filtered binary occlusion is appropriate only as a soft in-volume
    // acceleration approximation. The bake still supplies medium optical depth here.
    let terrain_vis = if ndotl > 0.0 {
        if scene.heightfield.occluded_exact(
            p + n * 0.6 + Vec3::Y * 0.35,
            scene.sun_direction,
            0.0,
            settings.terrain_shadow_distance,
        ) {
            0.0
        } else {
            1.0
        }
    } else {
        0.0
    };
    let sun_t = atmosphere_transmittance_cpu(&scene.atmosphere, luts, ap, scene.sun_direction)
        * terrain_vis
        * (-tau_shadow).exp();
    let direct = scene.sun_illuminance * sun_t * (ndotl / std::f32::consts::PI);

    // Crude but explicit sky irradiance proxy for the illustrative surface. Fog interiors receive
    // attenuated blue skylight through the same vertical optical-depth estimate as the volume.
    let psi = atmosphere_multiscattering_cpu(&scene.atmosphere, luts, ap, scene.sun_direction);
    let fog_vis = (-tau_up * 1.2).exp();
    let hemisphere = 0.5 + 0.5 * n.y;
    // psi is a radiance-like scattering source; converting it to surface irradiance exactly would
    // require a separate sky irradiance integral. This experiment uses the production sky only for
    // medium light and keeps this surface secondary; scale documentation is in the README.
    let ambient = scene.sun_illuminance * psi * hemisphere * fog_vis;
    (direct + ambient) * albedo
}

/// One complete reference pixel: terrain hit, combined medium, then attenuated surface radiance.
#[allow(clippy::too_many_arguments)]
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
    let (medium_luminance, transmittance) =
        integrate_medium_ray(scene, luts, settings, camera.position, dir, max_distance);
    if let Some(t) = terrain_t {
        let p = camera.position + dir * t;
        medium_luminance + transmittance * shade_surface(scene, luts, settings, p)
    } else {
        medium_luminance
    }
}

#[derive(Clone, Copy)]
struct CpuMediumSample {
    luminance: Vec3,
    /// Spectral optical depth (not transmittance), matching the GPU low-resolution storage.
    optical_depth: Vec3,
    depth: f32,
}

fn quantize_f16(v: f32) -> f32 {
    half::f16::from_f32(v).to_f32()
}

fn quantize_lowres_medium(luminance: Vec3, optical_depth: Vec3, depth: f32) -> (Vec3, Vec3, f32) {
    let lum_scaled = luminance / 64.0;
    let lum_q = Vec3::new(
        quantize_f16(lum_scaled.x),
        quantize_f16(lum_scaled.y),
        quantize_f16(lum_scaled.z),
    ) * 64.0;
    let tau_q = Vec3::new(
        quantize_f16(optical_depth.x),
        quantize_f16(optical_depth.y),
        quantize_f16(optical_depth.z),
    );
    let depth_q = quantize_f16(depth / 150_000.0) * 150_000.0;
    (lum_q, tau_q, depth_q)
}

#[allow(clippy::too_many_arguments)]
fn cpu_lowres_center_depth(
    scene: &DemoScene,
    camera: &Camera,
    x: u32,
    y: u32,
    low_width: u32,
    low_height: u32,
    full_width: u32,
    full_height: u32,
    opaque_depth: Option<&[f32]>,
) -> f32 {
    let cx = (((x as f32 + 0.5) * full_width as f32 / low_width as f32).floor() as u32)
        .min(full_width - 1);
    let cy = (((y as f32 + 0.5) * full_height as f32 / low_height as f32).floor() as u32)
        .min(full_height - 1);
    if let Some(depth) = opaque_depth {
        return depth[(cy * full_width + cx) as usize];
    }
    let dir = camera.ray(cx, cy, full_width, full_height);
    scene
        .heightfield
        .intersect(camera.position, dir, 80_000.0)
        .unwrap_or(150_000.0)
}

#[allow(clippy::too_many_arguments)]
fn cpu_medium_sample(
    scene: &DemoScene,
    luts: &CpuAtmosphereLuts,
    settings: &IntegratorSettings,
    camera: &Camera,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    full_width: u32,
    full_height: u32,
    opaque_depth: Option<&[f32]>,
) -> CpuMediumSample {
    let dir = camera.ray(x, y, width, height);
    let depth = cpu_lowres_center_depth(
        scene,
        camera,
        x,
        y,
        width,
        height,
        full_width,
        full_height,
        opaque_depth,
    );
    let (luminance, transmittance) =
        integrate_medium_ray(scene, luts, settings, camera.position, dir, depth);
    let optical_depth = Vec3::new(
        (-transmittance.x.max(1e-6).ln()).max(0.0),
        (-transmittance.y.max(1e-6).ln()).max(0.0),
        (-transmittance.z.max(1e-6).ln()).max(0.0),
    );
    let (luminance, optical_depth, depth) = quantize_lowres_medium(luminance, optical_depth, depth);
    CpuMediumSample {
        luminance,
        optical_depth,
        depth,
    }
}

fn cpu_depth_weight(low_depth: f32, depth: f32) -> f32 {
    let ratio = ((low_depth.max(1.0) + 1.0) / (depth.max(1.0) + 1.0))
        .abs()
        .ln()
        .abs();
    let q = ratio / 0.08;
    (-q * q).exp()
}

#[allow(clippy::too_many_arguments)]
fn cpu_lowres_edge_metric_values(
    samples: &[CpuMediumSample],
    low_width: u32,
    low_height: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    depth: f32,
) -> (f32, f32, f32) {
    let ux = (x as f32 + 0.5) * low_width as f32 / width as f32 - 0.5;
    let uy = (y as f32 + 0.5) * low_height as f32 / height as f32 - 0.5;
    if ux < 0.0 || uy < 0.0 || ux > (low_width - 1) as f32 || uy > (low_height - 1) as f32 {
        return (f32::INFINITY, f32::INFINITY, f32::INFINITY);
    }
    let bx = ux.floor() as i32;
    let by = uy.floor() as i32;
    let tau_at = |ix: i32, iy: i32| {
        let sx = ix.clamp(0, low_width as i32 - 1) as u32;
        let sy = iy.clamp(0, low_height as i32 - 1) as u32;
        samples[(sy * low_width + sx) as usize].optical_depth
    };
    let lum_at = |ix: i32, iy: i32| {
        let sx = ix.clamp(0, low_width as i32 - 1) as u32;
        let sy = iy.clamp(0, low_height as i32 - 1) as u32;
        samples[(sy * low_width + sx) as usize].luminance
    };
    // First-order optical-depth variation is exactly representable by the bilinear/log-space
    // reconstruction. The numerical risk is curvature or a discontinuity, so estimate the largest
    // second difference in the 3×3 neighborhoods of the four bilinear corners instead of refining
    // merely because the extinction magnitude changes across the cell.
    let mut curvature = 0.0f32;
    let mut lum_curvature = 0.0f32;
    let mut depth_risk = 0.0f32;
    let fx = ux - bx as f32;
    let fy = uy - by as f32;
    for dy in 0..2i32 {
        for dx in 0..2i32 {
            let cx0 = bx + dx;
            let cy0 = by + dy;
            let c = tau_at(cx0, cy0);
            let cx = tau_at(cx0 - 1, cy0) + tau_at(cx0 + 1, cy0) - c * 2.0;
            let cy = tau_at(cx0, cy0 - 1) + tau_at(cx0, cy0 + 1) - c * 2.0;
            curvature = curvature.max(cx.abs().max(cy.abs()).max_element());
            let lc = lum_at(cx0, cy0);
            let lx = lum_at(cx0 - 1, cy0) + lum_at(cx0 + 1, cy0) - lc * 2.0;
            let ly = lum_at(cx0, cy0 - 1) + lum_at(cx0, cy0 + 1) - lc * 2.0;
            let lscale = lc.abs().max_element() + 2_000.0;
            lum_curvature = lum_curvature.max(lx.abs().max(ly.abs()).max_element() / lscale);
            let sx = cx0.clamp(0, low_width as i32 - 1) as u32;
            let sy = cy0.clamp(0, low_height as i32 - 1) as u32;
            let sample = samples[(sy * low_width + sx) as usize];
            let spatial_x = if dx == 0 { 1.0 - fx } else { fx };
            let spatial_y = if dy == 0 { 1.0 - fy } else { fy };
            let spatial = spatial_x * spatial_y;
            let ratio = ((sample.depth.max(1.0) + 1.0) / (depth.max(1.0) + 1.0))
                .ln()
                .abs();
            if ratio > 0.12 {
                depth_risk = depth_risk.max(spatial);
            }
        }
    }
    (curvature, lum_curvature, depth_risk)
}

#[allow(clippy::too_many_arguments)]
fn cpu_lowres_edge_parts(
    samples: &[CpuMediumSample],
    low_width: u32,
    low_height: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    depth: f32,
    edge_optical_depth: f32,
    edge_luminance: f32,
) -> (bool, bool, bool) {
    let (curvature, lum_curvature, depth_risk) =
        cpu_lowres_edge_metric_values(samples, low_width, low_height, x, y, width, height, depth);
    let curvature_q = (curvature * 100.0).floor() / 100.0;
    (
        curvature_q > edge_optical_depth,
        lum_curvature > edge_luminance,
        depth_risk > 0.03,
    )
}

#[allow(clippy::too_many_arguments)]
fn cpu_lowres_neighborhood_edge(
    samples: &[CpuMediumSample],
    low_width: u32,
    low_height: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    depth: f32,
    edge_optical_depth: f32,
    edge_luminance: f32,
) -> bool {
    let (tau, lum, depth_edge) = cpu_lowres_edge_parts(
        samples,
        low_width,
        low_height,
        x,
        y,
        width,
        height,
        depth,
        edge_optical_depth,
        edge_luminance,
    );
    tau || lum || depth_edge
}

#[allow(clippy::too_many_arguments)]
fn cpu_upsample_medium(
    samples: &[CpuMediumSample],
    low_width: u32,
    low_height: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    depth: f32,
) -> (Vec3, Vec3) {
    let ux = (x as f32 + 0.5) * low_width as f32 / width as f32 - 0.5;
    let uy = (y as f32 + 0.5) * low_height as f32 / height as f32 - 0.5;
    let bx = ux.floor() as i32;
    let by = uy.floor() as i32;
    let fx = ux - bx as f32;
    let fy = uy - by as f32;
    let mut luminance = Vec3::ZERO;
    let mut optical_depth = Vec3::ZERO;
    let mut weight_sum = 0.0f32;
    let mut nearest_index = 0usize;
    let mut nearest_distance = f32::INFINITY;
    for dy in 0..2i32 {
        for dx in 0..2i32 {
            let sx = (bx + dx).clamp(0, low_width as i32 - 1) as u32;
            let sy = (by + dy).clamp(0, low_height as i32 - 1) as u32;
            let index = (sy * low_width + sx) as usize;
            let spatial_x = if dx == 0 { 1.0 - fx } else { fx };
            let spatial_y = if dy == 0 { 1.0 - fy } else { fy };
            let sample = samples[index];
            let weight = spatial_x * spatial_y * cpu_depth_weight(sample.depth, depth);
            luminance += sample.luminance * weight;
            optical_depth += sample.optical_depth * weight;
            weight_sum += weight;
            let du = sx as f32 - ux;
            let dv = sy as f32 - uy;
            let dist2 = du * du + dv * dv;
            if dist2 < nearest_distance {
                nearest_distance = dist2;
                nearest_index = index;
            }
        }
    }
    if weight_sum < 1e-5 {
        let sample = samples[nearest_index];
        return (sample.luminance, exp_negative(sample.optical_depth));
    }
    (
        luminance / weight_sum,
        exp_negative((optical_depth / weight_sum).max(Vec3::ZERO)),
    )
}

/// Detailed validation diagnostic for one full-resolution reconstruction edge decision.
#[derive(Clone, Copy, Debug)]
pub struct LowresEdgeReport {
    /// Maximum spectral optical-depth second difference before the mirror's centi-quantization.
    pub optical_depth_curvature: f32,
    /// Maximum relative inscatter second difference.
    pub luminance_curvature: f32,
    /// Largest bilinear weight touching a risky termination-depth discontinuity.
    pub depth_risk: f32,
    pub optical_depth_triggered: bool,
    pub luminance_triggered: bool,
    pub depth_triggered: bool,
}

/// Evaluates the CPU mirror's low-resolution fields and edge predicate at one full-resolution
/// pixel. This is validation tooling used to distinguish reconstruction error from integration
/// error; production reads the same predicate in the composite shader.
#[allow(clippy::too_many_arguments)]
pub fn lowres_edge_report(
    scene: &DemoScene,
    luts: &CpuAtmosphereLuts,
    settings: &IntegratorSettings,
    camera: &Camera,
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    opaque_depth: Option<&[f32]>,
) -> LowresEdgeReport {
    let divisor = settings.volume_resolution_divisor.max(1);
    let low_width = width.div_ceil(divisor).max(1);
    let low_height = height.div_ceil(divisor).max(1);
    let mut low = vec![
        CpuMediumSample {
            luminance: Vec3::ZERO,
            optical_depth: Vec3::ZERO,
            depth: 150_000.0
        };
        (low_width * low_height) as usize
    ];
    low.par_chunks_mut(low_width as usize)
        .enumerate()
        .for_each(|(ly, row)| {
            for (lx, sample) in row.iter_mut().enumerate() {
                *sample = cpu_medium_sample(
                    scene,
                    luts,
                    settings,
                    camera,
                    lx as u32,
                    ly as u32,
                    low_width,
                    low_height,
                    width,
                    height,
                    opaque_depth,
                );
            }
        });
    let depth = if let Some(input) = opaque_depth {
        input[(y * width + x) as usize]
    } else {
        let dir = camera.ray(x, y, width, height);
        scene
            .heightfield
            .intersect(camera.position, dir, 80_000.0)
            .unwrap_or(150_000.0)
    };
    let (curvature, lum_curvature, depth_risk) =
        cpu_lowres_edge_metric_values(&low, low_width, low_height, x, y, width, height, depth);
    let curvature_q = (curvature * 100.0).floor() / 100.0;
    LowresEdgeReport {
        optical_depth_curvature: curvature,
        luminance_curvature: lum_curvature,
        depth_risk,
        optical_depth_triggered: curvature_q > settings.lowres_edge_optical_depth,
        luminance_triggered: lum_curvature > settings.lowres_edge_luminance,
        depth_triggered: depth_risk > 0.03,
    }
}

/// Diagnostic distribution of optical-depth curvature in the low-resolution ray-space field.
/// Returns `(p50, p95, max, fractions above 0.02/0.05/0.1/0.2)`. This guides the adaptive
/// refinement predicate; it is not used in shading.
pub fn lowres_tau_curvature_stats(
    scene: &DemoScene,
    luts: &CpuAtmosphereLuts,
    settings: &IntegratorSettings,
    camera: &Camera,
    width: u32,
    height: u32,
) -> (f32, f32, f32, [f64; 4]) {
    let divisor = settings.volume_resolution_divisor.max(1);
    let low_width = width.div_ceil(divisor).max(1);
    let low_height = height.div_ceil(divisor).max(1);
    let mut low = vec![
        CpuMediumSample {
            luminance: Vec3::ZERO,
            optical_depth: Vec3::ZERO,
            depth: 150_000.0
        };
        (low_width * low_height) as usize
    ];
    low.par_chunks_mut(low_width as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, sample) in row.iter_mut().enumerate() {
                *sample = cpu_medium_sample(
                    scene, luts, settings, camera, x as u32, y as u32, low_width, low_height,
                    width, height, None,
                );
            }
        });
    let at = |x: i32, y: i32| {
        let xx = x.clamp(0, low_width as i32 - 1) as u32;
        let yy = y.clamp(0, low_height as i32 - 1) as u32;
        low[(yy * low_width + xx) as usize].optical_depth
    };
    let mut values = Vec::new();
    for y in 0..low_height as i32 {
        for x in 0..low_width as i32 {
            let c = at(x, y);
            let cx = at(x - 1, y) + at(x + 1, y) - c * 2.0;
            let cy = at(x, y - 1) + at(x, y + 1) - c * 2.0;
            values.push((cx.abs().max(cy.abs())).max_element());
        }
    }
    values.sort_by(f32::total_cmp);
    if values.is_empty() {
        return (0.0, 0.0, 0.0, [0.0; 4]);
    }
    let mut fractions = [0.0; 4];
    for (i, threshold) in [0.02, 0.05, 0.1, 0.2].iter().enumerate() {
        fractions[i] =
            values.iter().filter(|&&v| v > *threshold).count() as f64 / values.len() as f64;
    }
    (
        values[values.len() / 2],
        values[values.len() * 95 / 100],
        *values.last().unwrap(),
        fractions,
    )
}

/// Counts adaptive-refinement triggers for diagnostics. Returns `(tau_triggered,
/// luminance_triggered, depth_triggered, either_triggered, total_pixels)`; categories overlap.
pub fn lowres_refinement_counts(
    scene: &DemoScene,
    luts: &CpuAtmosphereLuts,
    settings: &IntegratorSettings,
    camera: &Camera,
    width: u32,
    height: u32,
) -> (usize, usize, usize, usize, usize) {
    let divisor = settings.volume_resolution_divisor.max(1);
    if divisor == 1 {
        return (0, 0, 0, 0, (width * height) as usize);
    }
    let low_width = width.div_ceil(divisor).max(1);
    let low_height = height.div_ceil(divisor).max(1);
    let mut low = vec![
        CpuMediumSample {
            luminance: Vec3::ZERO,
            optical_depth: Vec3::ZERO,
            depth: 150_000.0
        };
        (low_width * low_height) as usize
    ];
    low.par_chunks_mut(low_width as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, sample) in row.iter_mut().enumerate() {
                *sample = cpu_medium_sample(
                    scene, luts, settings, camera, x as u32, y as u32, low_width, low_height,
                    width, height, None,
                );
            }
        });
    let mut tau_count = 0usize;
    let mut lum_count = 0usize;
    let mut depth_count = 0usize;
    let mut either = 0usize;
    for y in 0..height {
        for x in 0..width {
            let dir = camera.ray(x, y, width, height);
            let depth = scene
                .heightfield
                .intersect(camera.position, dir, 80_000.0)
                .unwrap_or(150_000.0);
            let (tau, lum, dep) = cpu_lowres_edge_parts(
                &low,
                low_width,
                low_height,
                x,
                y,
                width,
                height,
                depth,
                settings.lowres_edge_optical_depth,
                settings.lowres_edge_luminance,
            );
            tau_count += usize::from(tau);
            lum_count += usize::from(lum);
            depth_count += usize::from(dep);
            either += usize::from(tau || lum || dep);
        }
    }
    (
        tau_count,
        lum_count,
        depth_count,
        either,
        (width * height) as usize,
    )
}

/// Diagnostic distribution of relative inscattered-luminance curvature in the low-resolution
/// ray-space field. The normalization uses local luminance plus a small absolute floor so black sky
/// does not produce infinite relative curvature.
pub fn lowres_luminance_curvature_stats(
    scene: &DemoScene,
    luts: &CpuAtmosphereLuts,
    settings: &IntegratorSettings,
    camera: &Camera,
    width: u32,
    height: u32,
) -> (f32, f32, f32, [f32; 4]) {
    let divisor = settings.volume_resolution_divisor.max(1);
    let low_width = width.div_ceil(divisor).max(1);
    let low_height = height.div_ceil(divisor).max(1);
    let mut low = vec![
        CpuMediumSample {
            luminance: Vec3::ZERO,
            optical_depth: Vec3::ZERO,
            depth: 150_000.0
        };
        (low_width * low_height) as usize
    ];
    low.par_chunks_mut(low_width as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, sample) in row.iter_mut().enumerate() {
                *sample = cpu_medium_sample(
                    scene, luts, settings, camera, x as u32, y as u32, low_width, low_height,
                    width, height, None,
                );
            }
        });
    let lum_at = |x: i32, y: i32| {
        let xx = x.clamp(0, low_width as i32 - 1) as u32;
        let yy = y.clamp(0, low_height as i32 - 1) as u32;
        low[(yy * low_width + xx) as usize].luminance
    };
    let mut values = Vec::new();
    for y in 0..low_height as i32 {
        for x in 0..low_width as i32 {
            let c = lum_at(x, y);
            let curve_x = (lum_at(x - 1, y) + lum_at(x + 1, y) - c * 2.0).abs();
            let curve_y = (lum_at(x, y - 1) + lum_at(x, y + 1) - c * 2.0).abs();
            let scale = c.abs().max_element() + 2_000.0;
            values.push(curve_x.max(curve_y).max_element() / scale);
        }
    }
    values.sort_by(f32::total_cmp);
    let p50 = values[values.len() / 2];
    let p95 = values[values.len() * 95 / 100];
    let max = *values.last().unwrap_or(&0.0);
    let mut frac = [0.0f32; 4];
    for (i, threshold) in [0.01f32, 0.02, 0.05, 0.1].iter().enumerate() {
        frac[i] =
            values.iter().filter(|&&v| v > *threshold).count() as f32 / values.len().max(1) as f32;
    }
    (p50, p95, max, frac)
}

/// CPU sparse-refinement decisions for mirror diagnostics. This duplicates the geometry/edge
/// classification phase of [`render_realtime_cpu`] deliberately; it is validation-only.
pub fn lowres_edge_mask(
    scene: &DemoScene,
    luts: &CpuAtmosphereLuts,
    settings: &IntegratorSettings,
    camera: &Camera,
    width: u32,
    height: u32,
    opaque_depth: Option<&[f32]>,
) -> Vec<bool> {
    let divisor = settings.volume_resolution_divisor.max(1);
    if divisor == 1 {
        return vec![true; (width * height) as usize];
    }
    let low_width = width.div_ceil(divisor).max(1);
    let low_height = height.div_ceil(divisor).max(1);
    let mut low = vec![
        CpuMediumSample {
            luminance: Vec3::ZERO,
            optical_depth: Vec3::ZERO,
            depth: 150_000.0
        };
        (low_width * low_height) as usize
    ];
    low.par_chunks_mut(low_width as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, sample) in row.iter_mut().enumerate() {
                *sample = cpu_medium_sample(
                    scene,
                    luts,
                    settings,
                    camera,
                    x as u32,
                    y as u32,
                    low_width,
                    low_height,
                    width,
                    height,
                    opaque_depth,
                );
            }
        });
    let mut mask = vec![false; (width * height) as usize];
    mask.par_chunks_mut(width as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, item) in row.iter_mut().enumerate() {
                let depth = if let Some(input) = opaque_depth {
                    input[(y as u32 * width + x as u32) as usize]
                } else {
                    let dir = camera.ray(x as u32, y as u32, width, height);
                    scene
                        .heightfield
                        .intersect(camera.position, dir, 80_000.0)
                        .unwrap_or(150_000.0)
                };
                *item = cpu_lowres_neighborhood_edge(
                    &low,
                    low_width,
                    low_height,
                    x as u32,
                    y as u32,
                    width,
                    height,
                    depth,
                    settings.lowres_edge_optical_depth,
                    settings.lowres_edge_luminance,
                );
            }
        });
    mask
}

/// CPU mirror of the production-style real-time renderer: low-resolution medium integration plus
/// full-resolution surface shading and bilateral composition. This is intentionally separate from
/// [`render_reference`], which remains the direct fine-step full-resolution truth path.
pub fn render_realtime_cpu(
    scene: &DemoScene,
    luts: &CpuAtmosphereLuts,
    settings: &IntegratorSettings,
    camera: &Camera,
    width: u32,
    height: u32,
    opaque_depth: Option<&[f32]>,
) -> Vec<Vec3> {
    let divisor = settings.volume_resolution_divisor.max(1);
    if divisor == 1 {
        return render_reference(scene, luts, settings, camera, width, height);
    }
    let low_width = width.div_ceil(divisor).max(1);
    let low_height = height.div_ceil(divisor).max(1);
    let mut low = vec![
        CpuMediumSample {
            luminance: Vec3::ZERO,
            optical_depth: Vec3::ZERO,
            depth: 150_000.0
        };
        (low_width * low_height) as usize
    ];
    low.par_chunks_mut(low_width as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, sample) in row.iter_mut().enumerate() {
                *sample = cpu_medium_sample(
                    scene,
                    luts,
                    settings,
                    camera,
                    x as u32,
                    y as u32,
                    low_width,
                    low_height,
                    width,
                    height,
                    opaque_depth,
                );
            }
        });

    // Full-resolution geometry and edge classification mirror the GPU composite. Refinement is
    // sparse per pixel in both paths.
    let mut geometry = vec![(Vec3::ZERO, None, 150_000.0f32); (width * height) as usize];
    geometry
        .par_chunks_mut(width as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, item) in row.iter_mut().enumerate() {
                let dir = camera.ray(x as u32, y as u32, width, height);
                let (terrain_t, depth) = if let Some(input) = opaque_depth {
                    let d = input[(y as u32 * width + x as u32) as usize];
                    ((d < 149_999.0).then_some(d), d)
                } else {
                    let terrain_t = scene.heightfield.intersect(camera.position, dir, 80_000.0);
                    (terrain_t, terrain_t.unwrap_or(150_000.0))
                };
                *item = (dir, terrain_t, depth);
            }
        });

    let mut out = vec![Vec3::ZERO; (width * height) as usize];
    out.par_chunks_mut(width as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, pixel) in row.iter_mut().enumerate() {
                let x = x as u32;
                let y = y as u32;
                let (dir, terrain_t, depth) = geometry[(y * width + x) as usize];
                let (mut medium_luminance, mut transmittance) =
                    cpu_upsample_medium(&low, low_width, low_height, x, y, width, height, depth);
                let refine = cpu_lowres_neighborhood_edge(
                    &low,
                    low_width,
                    low_height,
                    x,
                    y,
                    width,
                    height,
                    depth,
                    settings.lowres_edge_optical_depth,
                    settings.lowres_edge_luminance,
                );
                if refine {
                    (medium_luminance, transmittance) =
                        integrate_medium_ray(scene, luts, settings, camera.position, dir, depth);
                }
                *pixel = if let Some(t) = terrain_t {
                    let p = camera.position + dir * t;
                    medium_luminance + transmittance * shade_surface(scene, luts, settings, p)
                } else {
                    medium_luminance
                };
            }
        });
    out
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
    out.par_chunks_mut(width as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, pixel) in row.iter_mut().enumerate() {
                *pixel = render_reference_pixel(
                    scene, luts, settings, camera, x as u32, y as u32, width, height,
                );
            }
        });
    out
}
