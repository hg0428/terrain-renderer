//! Offline reference renderer and lighting-component measurements for the heightfield lab.
//!
//! This is deliberately a lab renderer, not a second production material system. It uses simple
//! diffuse snow/rock/forest albedos so visibility errors are visible without pretending that the
//! snow BRDF work in slice step 9 already exists.

use std::f64::consts;
use std::fs;
use std::path::Path;
use std::thread;

use glam::DVec3;
use image::{ImageBuffer, Rgb};

use crate::heightfield::HeightGrid;
use crate::sky::{
    HorizonMap, SkyMap, direct_bent_visibility, hemisphere_samples, integrate_cached_visibility,
    orient_to_normal,
};

const LUMINANCE: [f64; 3] = [0.2126, 0.7152, 0.0722];

/// Local camera in grid coordinates. Heading is clockwise degrees from north; positive pitch is
/// upward, matching the explorer scene files after conversion into x-east/y-north/z-up.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub position: DVec3,
    pub heading_degrees: f64,
    pub pitch_degrees: f64,
    pub vertical_fov_degrees: f64,
}

impl Camera {
    pub fn basis(&self) -> (DVec3, DVec3, DVec3) {
        let heading = self.heading_degrees.to_radians();
        let pitch = self.pitch_degrees.to_radians();
        let forward = DVec3::new(
            heading.sin() * pitch.cos(),
            heading.cos() * pitch.cos(),
            pitch.sin(),
        )
        .normalize();
        let right = DVec3::new(heading.cos(), -heading.sin(), 0.0);
        let up = right.cross(forward).normalize();
        (forward, right, up)
    }

    pub fn ray(&self, x: usize, y: usize, width: usize, height: usize) -> DVec3 {
        let (forward, right, up) = self.basis();
        let aspect = width as f64 / height as f64;
        let tan_v = (self.vertical_fov_degrees.to_radians() * 0.5).tan();
        let sx = ((x as f64 + 0.5) / width as f64 * 2.0 - 1.0) * tan_v * aspect;
        let sy = (1.0 - (y as f64 + 0.5) / height as f64 * 2.0) * tan_v;
        (forward + right * sx + up * sy).normalize()
    }
}

/// Converts a spherical latitude/longitude/altitude into the local orthographic grid frame used
/// by `CookedTerrain::bake_local_grid`.
pub fn latlon_to_grid(
    center_lat: f64,
    center_lon: f64,
    radius: f64,
    latitude: f64,
    longitude: f64,
    altitude_m: f64,
) -> DVec3 {
    let (slat0, clat0) = center_lat.to_radians().sin_cos();
    let (slon0, clon0) = center_lon.to_radians().sin_cos();
    let up = DVec3::new(clat0 * clon0, clat0 * slon0, slat0);
    let east = DVec3::new(-slon0, clon0, 0.0);
    let north = up.cross(east).normalize();
    let (slat, clat) = latitude.to_radians().sin_cos();
    let (slon, clon) = longitude.to_radians().sin_cos();
    let radial = DVec3::new(clat * clon, clat * slon, slat);
    DVec3::new(
        radius * radial.dot(east),
        radius * radial.dot(north),
        (radius + altitude_m) * radial.dot(up) - radius,
    )
}

/// Sun/light inputs for the simple diffuse lab model. Values are physical units in the harness,
/// but they are not proposed production sky constants: atmospheric transmittance and measured sky
/// radiance belong to the sky/lighting crates during integration.
#[derive(Clone, Copy, Debug)]
pub struct LabLighting {
    pub sun_direction: DVec3,
    pub sun_illuminance_lux: f64,
    /// Uniform clear-sky radiance in nits, one RGB triple.
    pub sky_radiance_nits: [f64; 3],
    /// Mean sunlit terrain radiance used only by the cheap one-tap bounce approximation.
    pub mean_bounce_radiance_nits: [f64; 3],
}

impl LabLighting {
    pub fn summit_like() -> Self {
        Self {
            sun_direction: sun_direction(200.0, 24.0),
            sun_illuminance_lux: 70_000.0,
            sky_radiance_nits: [9_000.0, 10_500.0, 13_500.0],
            mean_bounce_radiance_nits: [2_800.0, 2_900.0, 3_100.0],
        }
    }
}

/// Direction toward the sun in x-east/y-north/z-up coordinates. Azimuth is clockwise from north.
pub fn sun_direction(azimuth_degrees: f64, elevation_degrees: f64) -> DVec3 {
    let (saz, caz) = azimuth_degrees.to_radians().sin_cos();
    let (sel, cel) = elevation_degrees.to_radians().sin_cos();
    DVec3::new(saz * cel, caz * cel, sel).normalize()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Material {
    Snow,
    Rock,
    Forest,
}

impl Material {
    pub fn albedo(self) -> [f64; 3] {
        match self {
            // Linear diffuse reflectance approximations for visibility experiments only.
            Self::Snow => [0.86, 0.88, 0.91],
            Self::Rock => [0.25, 0.22, 0.18],
            Self::Forest => [0.055, 0.085, 0.045],
        }
    }
}

/// Deliberately simple winter surface classifier. It exists to separate bright snow from dark
/// rock/forest in the light-transport experiment; it is not the snow-history material model.
pub fn classify_material(position: DVec3, normal: DVec3) -> Material {
    if normal.z < 0.58 {
        Material::Rock
    } else if position.z < 2_150.0 && normal.z > 0.72 {
        Material::Forest
    } else {
        Material::Snow
    }
}

/// How sky visibility is evaluated in the offline image.
#[derive(Clone, Copy, Debug)]
pub enum SkyMode<'a> {
    Direct { samples: usize },
    HorizonCache(&'a HorizonMap),
    PreintegratedCache(&'a SkyMap),
}

/// How binary sun visibility is evaluated. Cache mode accepts the horizon outside an angular
/// margin and exactly traces only marginal rays, matching the production refinement contract.
#[derive(Clone, Copy, Debug)]
pub enum SunMode<'a> {
    Direct,
    HorizonCacheRefined {
        cache: &'a HorizonMap,
        margin_degrees: f64,
        cascade_distance_m: f64,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct RenderOptions<'a> {
    pub width: usize,
    pub height: usize,
    pub camera: Camera,
    pub lighting: LabLighting,
    pub sky: SkyMode<'a>,
    pub sun: SunMode<'a>,
    pub surface_offset_m: f64,
    pub include_cheap_indirect: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Pixel {
    pub hit: bool,
    pub depth_m: f32,
    pub material: u8,
    pub sun_visibility: f32,
    /// First exact heightfield hit along the sun direction. Negative when fully visible.
    pub sun_hit_distance_m: f32,
    /// One when the sun cache was close enough to the horizon edge to require direct tracing.
    pub sun_refined: u8,
    /// Diagnostics for the idealised near-cascade ownership experiment.
    pub sun_near_shadowed: u8,
    pub sun_near_owned_clear: u8,
    pub sky_cosine_visibility: f32,
    pub bent_normal: [f32; 3],
    pub direct: [f32; 3],
    pub sky: [f32; 3],
    pub indirect: [f32; 3],
    pub combined: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct RenderedImage {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<Pixel>,
}

/// Renders the heightfield by exact primary ray intersection. Direct sun uses the hierarchical exact tracer. Sky visibility uses the hierarchical exact
/// tracer unless one of the cache modes is explicitly selected.
pub fn render_reference_image(grid: &HeightGrid, options: RenderOptions<'_>) -> RenderedImage {
    let width = options.width;
    let height = options.height;
    let mut pixels = vec![Pixel::default(); width * height];
    let threads = thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(height);
    let row_block = height.div_ceil(threads.max(1));
    let mut chunks: Vec<(usize, &mut [Pixel])> =
        pixels.chunks_mut(row_block * width).enumerate().collect();
    let canonical_samples = match options.sky {
        SkyMode::Direct { samples } => hemisphere_samples(samples),
        SkyMode::HorizonCache(_) => hemisphere_samples(24),
        SkyMode::PreintegratedCache(_) => Vec::new(),
    };
    thread::scope(|scope| {
        for (block, chunk) in chunks.drain(..) {
            let canonical_samples = &canonical_samples;
            scope.spawn(move || {
                let first_row = block * row_block;
                let last_row = (first_row + row_block).min(height);
                for y in first_row..last_row {
                    let local_row = y - first_row;
                    for x in 0..width {
                        let mut out = Pixel::default();
                        let ray = options.camera.ray(x, y, width, height);
                        if let Some(hit) = grid.trace_hierarchical_persistent(
                            options.camera.position,
                            ray,
                            0.0,
                            f64::INFINITY,
                        ) {
                            let p = hit.position;
                            let n = grid.normal(p.x, p.y);
                            let material = classify_material(p, n);
                            let albedo = material.albedo();
                            let shadow_origin = p + n * options.surface_offset_m;
                            let n_dot_l = n.dot(options.lighting.sun_direction).max(0.0);
                            let mut sun_visibility = 0.0;
                            let mut sun_hit_distance = -1.0;
                            let mut sun_refined = 0u8;
                            let mut sun_near_shadowed = 0u8;
                            let mut sun_near_owned_clear = 0u8;
                            if n_dot_l > 0.0 {
                                let mut trace_exactly = matches!(options.sun, SunMode::Direct);
                                let mut trace_min_distance = 0.0;
                                let mut cache_visibility = None;
                                if let SunMode::HorizonCacheRefined {
                                    cache,
                                    margin_degrees,
                                    cascade_distance_m,
                                } = options.sun
                                {
                                    let horizontal = options
                                        .lighting
                                        .sun_direction
                                        .x
                                        .hypot(options.lighting.sun_direction.y);
                                    let elevation =
                                        options.lighting.sun_direction.z.atan2(horizontal);
                                    let azimuth = options
                                        .lighting
                                        .sun_direction
                                        .y
                                        .atan2(options.lighting.sun_direction.x);
                                    let horizon = cache.horizon_angle(
                                        shadow_origin.x,
                                        shadow_origin.y,
                                        azimuth,
                                    );
                                    let mut far_cache_owns_ray = true;
                                    if cascade_distance_m > 0.0 {
                                        if grid.occluded_hierarchical_persistent(
                                            shadow_origin,
                                            options.lighting.sun_direction,
                                            0.0,
                                            cascade_distance_m,
                                        ) {
                                            // Idealised stand-in for the existing cascade shadow map. This
                                            // oracle measures the architecture, not cascade texel artifacts.
                                            sun_near_shadowed = 1;
                                            far_cache_owns_ray = false;
                                            cache_visibility = Some(0.0);
                                        } else {
                                            let horizon_distance = cache
                                                .conservative_horizon_distance(
                                                    shadow_origin.x,
                                                    shadow_origin.y,
                                                    azimuth,
                                                );
                                            let cascade_horizontal_m =
                                                cascade_distance_m * horizontal;
                                            if horizon_distance.is_some_and(|distance| {
                                                f64::from(distance) < cascade_horizontal_m
                                            }) {
                                                // Optimistic ownership experiment, not a conservative proof:
                                                // endpoint-maximum distances do not bound lower far horizons
                                                // under interpolation. The skip measures the potential value
                                                // of correct near/far ownership.
                                                sun_near_owned_clear = 1;
                                                far_cache_owns_ray = false;
                                                cache_visibility = Some(1.0);
                                            }
                                        }
                                        trace_min_distance = cascade_distance_m;
                                    }
                                    if far_cache_owns_ray {
                                        if (elevation - horizon).abs()
                                            <= margin_degrees.to_radians()
                                        {
                                            trace_exactly = true;
                                        } else {
                                            cache_visibility = Some(f64::from(cache.visible(
                                                shadow_origin,
                                                options.lighting.sun_direction,
                                            )));
                                        }
                                    }
                                }
                                if trace_exactly {
                                    sun_refined = u8::from(matches!(
                                        options.sun,
                                        SunMode::HorizonCacheRefined { .. }
                                    ));
                                    if let Some(sun_hit) = grid.trace_hierarchical_persistent(
                                        shadow_origin,
                                        options.lighting.sun_direction,
                                        trace_min_distance,
                                        f64::INFINITY,
                                    ) {
                                        sun_hit_distance = sun_hit.distance as f32;
                                    } else {
                                        sun_visibility = 1.0;
                                    }
                                } else if let Some(visibility) = cache_visibility {
                                    sun_visibility = visibility;
                                }
                            }

                            let (sky_cosine_visibility, bent_normal) = match options.sky {
                                SkyMode::Direct { .. } => {
                                    let visibility = direct_bent_visibility(
                                        grid,
                                        p,
                                        n,
                                        canonical_samples,
                                        options.surface_offset_m,
                                        false,
                                    );
                                    (visibility.cosine_fraction, visibility.bent_normal)
                                }
                                SkyMode::HorizonCache(cache) => {
                                    let origin = shadow_origin;
                                    let visibility = integrate_cached_visibility(
                                        n,
                                        canonical_samples,
                                        |direction| cache.visible(origin, direction),
                                    );
                                    (visibility.cosine_fraction, visibility.bent_normal)
                                }
                                SkyMode::PreintegratedCache(cache) => {
                                    let visibility = cache.sample(p.x, p.y);
                                    (visibility.cosine_fraction, visibility.bent_normal)
                                }
                            };

                            let mut direct = [0.0; 3];
                            let mut sky = [0.0; 3];
                            let mut indirect = [0.0; 3];
                            for channel in 0..3 {
                                direct[channel] = albedo[channel] / consts::PI
                                    * options.lighting.sun_illuminance_lux
                                    * n_dot_l
                                    * sun_visibility;
                                // The oriented tangent hemisphere integrates to π when open. The
                                // stored fraction is normalised, so multiply it back by π.
                                sky[channel] = albedo[channel] / consts::PI
                                    * options.lighting.sky_radiance_nits[channel]
                                    * consts::PI
                                    * sky_cosine_visibility;
                                if options.include_cheap_indirect {
                                    let blocked_cosine = consts::PI * (1.0 - sky_cosine_visibility);
                                    indirect[channel] = albedo[channel] / consts::PI
                                        * options.lighting.mean_bounce_radiance_nits[channel]
                                        * blocked_cosine;
                                }
                            }
                            out = Pixel {
                                hit: true,
                                depth_m: hit.distance as f32,
                                material: match material {
                                    Material::Snow => 0,
                                    Material::Rock => 1,
                                    Material::Forest => 2,
                                },
                                sun_visibility: sun_visibility as f32,
                                sun_hit_distance_m: sun_hit_distance,
                                sun_refined,
                                sun_near_shadowed,
                                sun_near_owned_clear,
                                sky_cosine_visibility: sky_cosine_visibility as f32,
                                bent_normal: [
                                    bent_normal.x as f32,
                                    bent_normal.y as f32,
                                    bent_normal.z as f32,
                                ],
                                direct: direct.map(|v| v as f32),
                                sky: sky.map(|v| v as f32),
                                indirect: indirect.map(|v| v as f32),
                                combined: direct
                                    .iter()
                                    .zip(sky)
                                    .zip(indirect)
                                    .map(|((d, s), i)| (d + s + i) as f32)
                                    .collect::<Vec<_>>()
                                    .try_into()
                                    .expect("three channels"),
                            };
                        }
                        chunk[local_row * width + x] = out;
                    }
                }
            });
        }
    });
    RenderedImage {
        width,
        height,
        pixels,
    }
}

/// Writes combined and separated debug views. The PNGs are display encodings of linear HDR data;
/// JSON metrics remain the authority for numerical comparisons.
pub fn write_debug_views(
    image: &RenderedImage,
    directory: impl AsRef<Path>,
    stem: &str,
    exposure: f64,
) -> std::io::Result<()> {
    let directory = directory.as_ref();
    fs::create_dir_all(directory)?;
    write_channel_png(
        image,
        directory.join(format!("{stem}-direct.png")),
        exposure,
        |p| p.direct,
    )?;
    write_channel_png(
        image,
        directory.join(format!("{stem}-sky.png")),
        exposure,
        |p| p.sky,
    )?;
    write_channel_png(
        image,
        directory.join(format!("{stem}-indirect.png")),
        exposure,
        |p| p.indirect,
    )?;
    write_channel_png(
        image,
        directory.join(format!("{stem}-combined.png")),
        exposure,
        |p| p.combined,
    )?;
    write_scalar_png(
        image,
        directory.join(format!("{stem}-sun-visibility.png")),
        |p| f64::from(p.sun_visibility),
    )?;
    write_scalar_png(
        image,
        directory.join(format!("{stem}-sun-refined.png")),
        |p| f64::from(p.sun_refined),
    )?;
    write_scalar_png(
        image,
        directory.join(format!("{stem}-sky-visibility.png")),
        |p| f64::from(p.sky_cosine_visibility),
    )?;
    write_bent_png(image, directory.join(format!("{stem}-bent-normal.png")))?;
    write_material_png(image, directory.join(format!("{stem}-material.png")))?;
    write_scalar_png(
        image,
        directory.join(format!("{stem}-sun-hit-distance.png")),
        |p| {
            if p.sun_hit_distance_m >= 0.0 {
                (f64::from(p.sun_hit_distance_m) / 20_000.0).min(1.0)
            } else {
                0.0
            }
        },
    )?;
    Ok(())
}

fn write_channel_png(
    image: &RenderedImage,
    path: impl AsRef<Path>,
    exposure: f64,
    channel: impl Fn(&Pixel) -> [f32; 3],
) -> std::io::Result<()> {
    let mut out = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(image.width as u32, image.height as u32);
    for (x, y, pixel) in out.enumerate_pixels_mut() {
        let p = &image.pixels[y as usize * image.width + x as usize];
        let rgb = if p.hit {
            channel(p).map(|v| display_encode(f64::from(v) * exposure))
        } else {
            // Missed terrain is open sky in this lab composition.
            [22, 46, 92]
        };
        *pixel = Rgb(rgb);
    }
    out.save(path).map_err(std::io::Error::other)
}

fn write_scalar_png(
    image: &RenderedImage,
    path: impl AsRef<Path>,
    value: impl Fn(&Pixel) -> f64,
) -> std::io::Result<()> {
    let mut out = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(image.width as u32, image.height as u32);
    for (x, y, pixel) in out.enumerate_pixels_mut() {
        let p = &image.pixels[y as usize * image.width + x as usize];
        let v = (value(p).clamp(0.0, 1.0) * 255.0).round() as u8;
        *pixel = Rgb([v, v, v]);
    }
    out.save(path).map_err(std::io::Error::other)
}

fn write_bent_png(image: &RenderedImage, path: impl AsRef<Path>) -> std::io::Result<()> {
    let mut out = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(image.width as u32, image.height as u32);
    for (x, y, pixel) in out.enumerate_pixels_mut() {
        let p = &image.pixels[y as usize * image.width + x as usize];
        let rgb = if p.hit {
            p.bent_normal
                .map(|v| ((f64::from(v) * 0.5 + 0.5) * 255.0).round() as u8)
        } else {
            [0, 0, 0]
        };
        *pixel = Rgb(rgb);
    }
    out.save(path).map_err(std::io::Error::other)
}

fn write_material_png(image: &RenderedImage, path: impl AsRef<Path>) -> std::io::Result<()> {
    let mut out = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(image.width as u32, image.height as u32);
    for (x, y, pixel) in out.enumerate_pixels_mut() {
        let p = &image.pixels[y as usize * image.width + x as usize];
        let rgb = match p.material {
            0 => [235, 238, 245],
            1 => [120, 82, 48],
            2 => [12, 58, 24],
            _ => [0, 0, 0],
        };
        *pixel = Rgb(if p.hit { rgb } else { [0, 0, 0] });
    }
    out.save(path).map_err(std::io::Error::other)
}

fn display_encode(linear: f64) -> u8 {
    let compressed = linear / (1.0 + linear);
    (compressed.max(0.0).powf(1.0 / 2.2) * 255.0)
        .round()
        .min(255.0) as u8
}

fn luminance(rgb: [f64; 3]) -> f64 {
    rgb[0] * LUMINANCE[0] + rgb[1] * LUMINANCE[1] + rgb[2] * LUMINANCE[2]
}

/// Distribution summary for the one-bounce snow/rock experiment.
#[derive(Clone, Debug, serde::Serialize)]
pub struct IndirectSignificance {
    pub points: usize,
    pub hemisphere_directions: usize,
    pub bounce_distance_m: f64,
    pub reference_mean_luminance_nits: f64,
    pub reference_p50_luminance_nits: f64,
    pub reference_p95_luminance_nits: f64,
    pub reference_max_luminance_nits: f64,
    pub mean_ratio_to_direct_plus_sky: f64,
    pub p95_ratio_to_direct_plus_sky: f64,
    pub mean_absolute_approximation_error_nits: f64,
    pub rmse_approximation_error_nits: f64,
    pub mean_relative_approximation_error: f64,
    pub mean_bounce_estimate_nits: f64,
    /// Number of samples classified as sun-shadowed snow. This is the visually important subset
    /// for the snow-panorama shadow colour question.
    pub shadowed_snow_points: usize,
    pub shadowed_snow_reference_mean_luminance_nits: f64,
    pub shadowed_snow_reference_p95_luminance_nits: f64,
    pub shadowed_snow_mean_ratio_to_sky: f64,
    pub shadowed_snow_p95_ratio_to_sky: f64,
    pub shadowed_snow_mean_absolute_approximation_error_nits: f64,
}

/// Measures whether one-bounce light from sunlit terrain is large enough to justify an indirect
/// term. The reference is a deterministic hemispherical gather through the exact heightfield
/// tracer; the candidate is a single horizon-weighted mean-albedo bounce tap with no irradiance cache.
pub fn measure_indirect_significance(
    grid: &HeightGrid,
    lighting: LabLighting,
    points: usize,
    directions: usize,
    bounce_distance_m: f64,
) -> IndirectSignificance {
    let samples = hemisphere_samples(directions);
    let bounce_estimate = mean_sunlit_terrain_radiance(grid, lighting, 384);
    let mut reference_values = Vec::with_capacity(points);
    let mut ratios = Vec::with_capacity(points);
    let mut approximation_errors = Vec::with_capacity(points);
    let mut relative_errors = Vec::with_capacity(points);
    let mut shadowed_snow_reference = Vec::new();
    let mut shadowed_snow_ratios = Vec::new();
    let mut shadowed_snow_approximation_errors = Vec::new();
    for i in 0..points {
        let x = grid.spacing() * (12.0 + lattice(i, 0.7548776662) * (grid.cells() - 24) as f64);
        let y = grid.spacing() * (12.0 + lattice(i, 0.5698402909) * (grid.cells() - 24) as f64);
        let p = DVec3::new(x, y, grid.sample(x, y));
        let n = grid.normal(x, y);
        let material = classify_material(p, n);
        let albedo = material.albedo();
        let offset_origin = p + n * 0.08;
        let mut indirect = [0.0; 3];
        for sample in &samples {
            let direction = orient_to_normal(sample.direction, n);
            let cosine = sample.direction.z;
            let Some(hit) = grid.trace_hierarchical_persistent(
                offset_origin,
                direction,
                0.0,
                bounce_distance_m,
            ) else {
                continue;
            };
            let hp = hit.position;
            let hn = grid.normal(hp.x, hp.y);
            let hit_albedo = classify_material(hp, hn).albedo();
            let hit_n_dot_l = hn.dot(lighting.sun_direction).max(0.0);
            if hit_n_dot_l <= 0.0 {
                continue;
            }
            let hit_origin = hp + hn * 0.08;
            let sunlit = !grid.occluded_hierarchical_persistent(
                hit_origin,
                lighting.sun_direction,
                0.0,
                f64::INFINITY,
            );
            if !sunlit {
                continue;
            }
            for channel in 0..3 {
                let emitter_radiance =
                    hit_albedo[channel] / consts::PI * lighting.sun_illuminance_lux * hit_n_dot_l;
                indirect[channel] +=
                    albedo[channel] / consts::PI * emitter_radiance * cosine * sample.solid_angle;
            }
        }

        let n_dot_l = n.dot(lighting.sun_direction).max(0.0);
        let sunlit = n_dot_l > 0.0
            && !grid.occluded_hierarchical_persistent(
                offset_origin,
                lighting.sun_direction,
                0.0,
                f64::INFINITY,
            );
        let sky_visibility =
            direct_bent_visibility(grid, p, n, &hemisphere_samples(16), 0.08, false)
                .cosine_fraction;
        let mut base = [0.0; 3];
        let mut approx = [0.0; 3];
        for channel in 0..3 {
            let direct = albedo[channel] / consts::PI
                * lighting.sun_illuminance_lux
                * n_dot_l
                * f64::from(u8::from(sunlit));
            let sky = albedo[channel] / consts::PI
                * lighting.sky_radiance_nits[channel]
                * consts::PI
                * sky_visibility;
            base[channel] = direct + sky;
            approx[channel] = albedo[channel] / consts::PI
                * bounce_estimate[channel]
                * consts::PI
                * (1.0 - sky_visibility);
        }
        let reference_lum = luminance(indirect);
        let base_lum = luminance(base);
        let approx_lum = luminance(approx);
        reference_values.push(reference_lum);
        ratios.push(if base_lum > 1e-9 {
            reference_lum / base_lum
        } else {
            0.0
        });
        approximation_errors.push(approx_lum - reference_lum);
        relative_errors.push((approx_lum - reference_lum).abs() / reference_lum.max(1.0));
        if material == Material::Snow && !sunlit {
            let sky_lum = luminance([
                albedo[0] / consts::PI
                    * lighting.sky_radiance_nits[0]
                    * consts::PI
                    * sky_visibility,
                albedo[1] / consts::PI
                    * lighting.sky_radiance_nits[1]
                    * consts::PI
                    * sky_visibility,
                albedo[2] / consts::PI
                    * lighting.sky_radiance_nits[2]
                    * consts::PI
                    * sky_visibility,
            ]);
            shadowed_snow_reference.push(reference_lum);
            shadowed_snow_ratios.push(if sky_lum > 1e-9 {
                reference_lum / sky_lum
            } else {
                0.0
            });
            shadowed_snow_approximation_errors.push((approx_lum - reference_lum).abs());
        }
    }
    reference_values.sort_by(f64::total_cmp);
    ratios.sort_by(f64::total_cmp);
    shadowed_snow_reference.sort_by(f64::total_cmp);
    shadowed_snow_ratios.sort_by(f64::total_cmp);
    let mean_reference =
        reference_values.iter().sum::<f64>() / reference_values.len().max(1) as f64;
    IndirectSignificance {
        points,
        hemisphere_directions: directions,
        bounce_distance_m,
        reference_mean_luminance_nits: mean_reference,
        reference_p50_luminance_nits: quantile_sorted(&reference_values, 0.5),
        reference_p95_luminance_nits: quantile_sorted(&reference_values, 0.95),
        reference_max_luminance_nits: reference_values.last().copied().unwrap_or(0.0),
        mean_ratio_to_direct_plus_sky: ratios.iter().sum::<f64>() / ratios.len().max(1) as f64,
        p95_ratio_to_direct_plus_sky: quantile_sorted(&ratios, 0.95),
        mean_absolute_approximation_error_nits: approximation_errors
            .iter()
            .map(|e| e.abs())
            .sum::<f64>()
            / approximation_errors.len().max(1) as f64,
        rmse_approximation_error_nits: (approximation_errors.iter().map(|e| e * e).sum::<f64>()
            / approximation_errors.len().max(1) as f64)
            .sqrt(),
        mean_relative_approximation_error: relative_errors.iter().sum::<f64>()
            / relative_errors.len().max(1) as f64,
        mean_bounce_estimate_nits: luminance(bounce_estimate),
        shadowed_snow_points: shadowed_snow_reference.len(),
        shadowed_snow_reference_mean_luminance_nits: shadowed_snow_reference.iter().sum::<f64>()
            / shadowed_snow_reference.len().max(1) as f64,
        shadowed_snow_reference_p95_luminance_nits: quantile_sorted(&shadowed_snow_reference, 0.95),
        shadowed_snow_mean_ratio_to_sky: shadowed_snow_ratios.iter().sum::<f64>()
            / shadowed_snow_ratios.len().max(1) as f64,
        shadowed_snow_p95_ratio_to_sky: quantile_sorted(&shadowed_snow_ratios, 0.95),
        shadowed_snow_mean_absolute_approximation_error_nits: shadowed_snow_approximation_errors
            .iter()
            .sum::<f64>()
            / shadowed_snow_approximation_errors.len().max(1) as f64,
    }
}

/// Independent mean sunlit terrain radiance estimate used by the one-tap bounce candidate.
fn mean_sunlit_terrain_radiance(
    grid: &HeightGrid,
    lighting: LabLighting,
    points: usize,
) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for i in 0..points {
        let x = grid.spacing()
            * (8.0 + lattice(i, std::f64::consts::FRAC_1_PI) * (grid.cells() - 16) as f64);
        let y = grid.spacing() * (8.0 + lattice(i, 0.6823278038) * (grid.cells() - 16) as f64);
        let p = DVec3::new(x, y, grid.sample(x, y));
        let n = grid.normal(x, y);
        let cosine = n.dot(lighting.sun_direction).max(0.0);
        if cosine <= 0.0 {
            continue;
        }
        if grid.occluded_hierarchical_persistent(
            p + n * 0.08,
            lighting.sun_direction,
            0.0,
            f64::INFINITY,
        ) {
            continue;
        }
        let albedo = classify_material(p, n).albedo();
        for channel in 0..3 {
            sum[channel] += albedo[channel] / consts::PI * lighting.sun_illuminance_lux * cosine;
        }
    }
    sum.map(|v| v / points.max(1) as f64)
}

fn lattice(index: usize, alpha: f64) -> f64 {
    (index as f64 * alpha).fract()
}

fn quantile_sorted(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let index = ((values.len() - 1) as f64 * q).round() as usize;
    values[index]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn north_heading_camera_looks_north() {
        let camera = Camera {
            position: DVec3::ZERO,
            heading_degrees: 0.0,
            pitch_degrees: 0.0,
            vertical_fov_degrees: 50.0,
        };
        let ray = camera.ray(50, 50, 101, 101);
        assert!(ray.y > 0.99 && ray.x.abs() < 1e-12, "{ray:?}");
    }

    #[test]
    fn material_classifier_separates_steep_rock() {
        assert_eq!(
            classify_material(DVec3::new(0.0, 0.0, 2500.0), DVec3::Z),
            Material::Snow
        );
        assert_eq!(
            classify_material(DVec3::new(0.0, 0.0, 2500.0), DVec3::X.normalize()),
            Material::Rock
        );
    }
}
