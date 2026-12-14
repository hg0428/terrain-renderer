//! Snow-specific heightfield extraction and matte validation rendering.
//!
//! This is deliberately a laboratory instrument. It is not a second production renderer and it
//! does not evaluate the final snow BRDF. Its role is narrower and stricter: intersection,
//! displacement, exposed-rock coverage, direct shadow and sky occlusion all derive from one
//! physically interpolated snow-depth field, with texture/detail shading disabled.

use std::f64::consts;
use std::thread;

use glam::DVec3;
use heightfield_tracing::heightfield::HeightGrid;
use heightfield_tracing::sky::{direct_bent_visibility, hemisphere_samples};
use image::{ImageBuffer, Rgb};
use serde::{Deserialize, Serialize};
use snow::state::SnowGrid;

/// A square power-of-two heightfield extracted from a connected snow grid. Vertex arrays align
/// exactly with `HeightGrid`'s row-major vertex order.
#[derive(Debug, Clone)]
pub struct SnowHeightfield {
    /// Surface heightfield. Its vertices are bare ground plus snow depth in metres.
    pub grid: HeightGrid,
    /// Interpolated snow depth at the same vertices, metres.
    pub depth_m: Vec<f32>,
    /// Bare ground before displacement at the same vertices, metres. Keeping this as f64 preserves
    /// an exactly shared camera datum across snow states instead of subtracting two rounded f32
    /// surface fields and introducing sub-millimetre camera drift.
    pub bare_ground_m: Vec<f64>,
    /// Crust at the same vertices. Currently diagnostic only; matte validation does not use it
    /// as a texture or colour cheat.
    pub crust: Vec<f32>,
    /// Western edge of the extracted square in source-grid metric coordinates.
    pub origin_x_m: f64,
    /// Southern edge of the extracted square in source-grid metric coordinates.
    pub origin_y_m: f64,
    /// Extraction spacing in metres.
    pub spacing_m: f64,
}

/// Extracts a square validation heightfield. `cells` must be a power of two because the exact
/// hierarchical tracer uses a power-of-two pyramid. The extraction is constrained to positions
/// at least half a source cell inside the connected simulation boundary, so bilinear snow mass
/// interpolation never sees an artificial half-weight edge.
pub fn extract_square_heightfield(
    snow: &SnowGrid,
    cells: usize,
    spacing_m: f64,
    centre: Option<(f64, f64)>,
    include_snow: bool,
) -> Result<SnowHeightfield, String> {
    if cells < 2 || !cells.is_power_of_two() {
        return Err(format!(
            "validation heightfield cells must be a power of two >= 2, got {cells}"
        ));
    }
    if !spacing_m.is_finite() || spacing_m <= 0.0 {
        return Err("validation heightfield spacing must be positive and finite".into());
    }
    let terrain = snow.terrain();
    let span = cells as f64 * spacing_m;
    let (centre_x, centre_y) = centre.unwrap_or_else(|| {
        (
            0.5 * (terrain.x0() + terrain.x1()),
            0.5 * (terrain.y0() + terrain.y1()),
        )
    });
    let origin_x = centre_x - 0.5 * span;
    let origin_y = centre_y - 0.5 * span;
    let margin_x = terrain.dx() * 0.5;
    let margin_y = terrain.dy() * 0.5;
    if origin_x < terrain.x0() + margin_x - 1e-9
        || origin_x + span > terrain.x1() - margin_x + 1e-9
        || origin_y < terrain.y0() + margin_y - 1e-9
        || origin_y + span > terrain.y1() - margin_y + 1e-9
    {
        return Err(format!(
            "{}x{} cells at {} m (span {} m) do not fit inside the snow grid at centre ({:.3}, {:.3})",
            cells, cells, spacing_m, span, centre_x, centre_y
        ));
    }
    let width = cells + 1;
    let mut heights = Vec::with_capacity(width * width);
    let mut depth = Vec::with_capacity(width * width);
    let mut bare_ground = Vec::with_capacity(width * width);
    let mut crust = Vec::with_capacity(width * width);
    for y in 0..width {
        for x in 0..width {
            let px = origin_x + x as f64 * spacing_m;
            let py = origin_y + y as f64 * spacing_m;
            let ground = terrain
                .sample_height(px, py)
                .ok_or_else(|| format!("no ground sample at validation vertex ({px}, {py})"))?;
            let state = if include_snow {
                snow.sample(px, py)
            } else {
                terrain::SnowState::BARE
            };
            let snow_depth = f64::from(state.depth_m);
            heights.push((ground + snow_depth) as f32);
            depth.push(state.depth_m);
            bare_ground.push(ground);
            crust.push(state.crust);
        }
    }
    let grid = HeightGrid::new(width, spacing_m, heights)?;
    Ok(SnowHeightfield {
        grid,
        depth_m: depth,
        bare_ground_m: bare_ground,
        crust,
        origin_x_m: origin_x,
        origin_y_m: origin_y,
        spacing_m,
    })
}

/// Samples a vertex-aligned scalar field with the same clamped bilinear convention as
/// `HeightGrid::sample`.
pub fn sample_vertex_field(field: &[f32], width: usize, x: f64, y: f64, spacing: f64) -> f64 {
    let cells = width - 1;
    let sx = (x / spacing).clamp(0.0, (cells - 1) as f64);
    let sy = (y / spacing).clamp(0.0, (cells - 1) as f64);
    let cx = sx.floor() as usize;
    let cy = sy.floor() as usize;
    let u = sx - cx as f64;
    let v = sy - cy as f64;
    let at = |x, y| f64::from(field[y * width + x]);
    at(cx, cy) * (1.0 - u) * (1.0 - v)
        + at(cx + 1, cy) * u * (1.0 - v)
        + at(cx, cy + 1) * (1.0 - u) * v
        + at(cx + 1, cy + 1) * u * v
}

/// Samples a vertex-aligned f64 scalar field with the same clamped bilinear convention.
pub fn sample_vertex_field_f64(field: &[f64], width: usize, x: f64, y: f64, spacing: f64) -> f64 {
    let cells = width - 1;
    let sx = (x / spacing).clamp(0.0, (cells - 1) as f64);
    let sy = (y / spacing).clamp(0.0, (cells - 1) as f64);
    let cx = sx.floor() as usize;
    let cy = sy.floor() as usize;
    let u = sx - cx as f64;
    let v = sy - cy as f64;
    let at = |x, y| field[y * width + x];
    at(cx, cy) * (1.0 - u) * (1.0 - v)
        + at(cx + 1, cy) * u * (1.0 - v)
        + at(cx, cy + 1) * (1.0 - u) * v
        + at(cx + 1, cy + 1) * u * v
}

/// Exact analytic normal of the bilinear patch at horizontal grid coordinates. The generic lab
/// helper uses a two-cell central difference, which would unnecessarily erase metre-scale tracks;
/// this derivative is the actual surface being ray-traced.
pub fn bilinear_normal(grid: &HeightGrid, x: f64, y: f64) -> DVec3 {
    let spacing = grid.spacing();
    let cells = grid.cells();
    let sx = (x / spacing).clamp(0.0, (cells - 1) as f64);
    let sy = (y / spacing).clamp(0.0, (cells - 1) as f64);
    let cx = sx.floor() as usize;
    let cy = sy.floor() as usize;
    let u = sx - cx as f64;
    let v = sy - cy as f64;
    let h00 = f64::from(grid.vertex(cx, cy));
    let h10 = f64::from(grid.vertex(cx + 1, cy));
    let h01 = f64::from(grid.vertex(cx, cy + 1));
    let h11 = f64::from(grid.vertex(cx + 1, cy + 1));
    let dzdx = ((h10 - h00) * (1.0 - v) + (h11 - h01) * v) / spacing;
    let dzdy = ((h01 - h00) * (1.0 - u) + (h11 - h10) * u) / spacing;
    DVec3::new(-dzdx, -dzdy, 1.0).normalize()
}

/// x-east/y-north/z-up validation camera.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Camera {
    /// Position in extracted-grid horizontal coordinates plus metres above the vertical datum.
    pub position: [f64; 3],
    /// Target point used only to document the construction; rays use heading/pitch below.
    pub target: [f64; 3],
    /// Heading clockwise from north, degrees.
    pub heading_degrees: f64,
    /// Positive upward pitch, degrees.
    pub pitch_degrees: f64,
    /// Vertical field of view, degrees.
    pub vertical_fov_degrees: f64,
}

impl Camera {
    /// Builds a camera looking at a target in grid coordinates.
    pub fn look_at(
        position: DVec3,
        target: DVec3,
        vertical_fov_degrees: f64,
    ) -> Result<Self, String> {
        let delta = target - position;
        if delta.length_squared() <= 1e-12 || !vertical_fov_degrees.is_finite() {
            return Err("invalid validation camera position/target".into());
        }
        let forward = delta.normalize();
        Ok(Self {
            position: position.to_array(),
            target: target.to_array(),
            heading_degrees: forward.x.atan2(forward.y).to_degrees(),
            pitch_degrees: forward.z.asin().to_degrees(),
            vertical_fov_degrees,
        })
    }

    /// Unit ray through a pixel centre.
    pub fn ray(&self, x: usize, y: usize, width: usize, height: usize) -> DVec3 {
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
        let aspect = width as f64 / height as f64;
        let tan_v = (self.vertical_fov_degrees.to_radians() * 0.5).tan();
        let sx = ((x as f64 + 0.5) / width as f64 * 2.0 - 1.0) * tan_v * aspect;
        let sy = (1.0 - (y as f64 + 0.5) / height as f64 * 2.0) * tan_v;
        (forward + right * sx + up * sy).normalize()
    }

    /// Position as a vector.
    pub fn position(&self) -> DVec3 {
        DVec3::from_array(self.position)
    }
}

/// Normalized camera preset. Horizontal coordinates are fractions of the extracted square side
/// and must remain inside `[0, 1]`; height is a fraction of that side above the target surface.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewSpec {
    /// Output filename stem.
    pub name: String,
    /// Camera horizontal position fraction.
    pub position_fraction: [f64; 2],
    /// Target horizontal position fraction.
    pub target_fraction: [f64; 2],
    /// Camera height above target surface as a fraction of grid side length.
    pub height_fraction_of_side: f64,
    /// Vertical field of view in degrees.
    pub vertical_fov_degrees: f64,
}

/// Sun preset in x-east/y-north/z-up coordinates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SunSpec {
    /// Output filename stem.
    pub name: String,
    /// Azimuth clockwise from north.
    pub azimuth_degrees: f64,
    /// Solar elevation above horizon.
    pub elevation_degrees: f64,
}

/// Default close/mid/wide validation views. All three share one target so the same ledge can be
/// inspected across scales. They are still starting points for a terrain crop, not a claim that
/// one normalized camera fits every mountain; effective positions are written into the render
/// report and may be overridden in a JSON config.
pub fn default_views() -> Vec<ViewSpec> {
    vec![
        ViewSpec {
            name: "ledge-close".into(),
            position_fraction: [0.42, 0.36],
            target_fraction: [0.50, 0.50],
            height_fraction_of_side: 0.012,
            vertical_fov_degrees: 36.0,
        },
        ViewSpec {
            name: "mid-distance".into(),
            position_fraction: [0.10, 0.06],
            target_fraction: [0.50, 0.50],
            height_fraction_of_side: 0.060,
            vertical_fov_degrees: 42.0,
        },
        ViewSpec {
            name: "summit-wide".into(),
            position_fraction: [0.015, 0.015],
            target_fraction: [0.50, 0.50],
            height_fraction_of_side: 0.24,
            vertical_fov_degrees: 46.0,
        },
    ]
}

/// The two gate sun angles: a low cross-light and a higher opposing-light control.
pub fn default_suns() -> Vec<SunSpec> {
    vec![
        SunSpec {
            name: "low-south".into(),
            azimuth_degrees: 165.0,
            elevation_degrees: 18.0,
        },
        SunSpec {
            name: "high-west".into(),
            azimuth_degrees: 285.0,
            elevation_degrees: 43.0,
        },
    ]
}

/// Builds a concrete camera for a normalized view.
pub fn camera_for_view(field: &SnowHeightfield, view: &ViewSpec) -> Result<Camera, String> {
    let side = field.grid.side();
    let px = view.position_fraction[0] * side;
    let py = view.position_fraction[1] * side;
    let tx = view.target_fraction[0] * side;
    let ty = view.target_fraction[1] * side;
    if !(0.0..=side).contains(&px)
        || !(0.0..=side).contains(&py)
        || !(0.0..=side).contains(&tx)
        || !(0.0..=side).contains(&ty)
    {
        return Err(format!(
            "validation camera/target for {} leaves the extracted heightfield; use a larger extraction rather than sampling edge clamps",
            view.name
        ));
    }
    // Use the bare-ground datum, not the snow surface. Fresh, wind-loaded, aged and bare-toggle
    // captures therefore share exactly the same camera even though their displaced surfaces differ.
    let target_z = sample_vertex_field_f64(
        &field.bare_ground_m,
        field.grid.width(),
        tx,
        ty,
        field.grid.spacing(),
    );
    let intended_height = side * view.height_fraction_of_side;
    let camera_ground_z = sample_vertex_field_f64(
        &field.bare_ground_m,
        field.grid.width(),
        px,
        py,
        field.grid.spacing(),
    );
    // `height_fraction_of_side` is a minimum clearance above both the target datum and the bare
    // ground below the camera. Without the second test a normalized camera in rising terrain can
    // start inside the heightfield and produce an all-black validation capture.
    let position_z = (target_z + intended_height).max(camera_ground_z + intended_height);
    let position = DVec3::new(px, py, position_z);
    Camera::look_at(
        position,
        DVec3::new(tx, ty, target_z),
        view.vertical_fov_degrees,
    )
}

/// Direction towards the sun.
pub fn sun_direction(azimuth_degrees: f64, elevation_degrees: f64) -> DVec3 {
    let (saz, caz) = azimuth_degrees.to_radians().sin_cos();
    let (sel, cel) = elevation_degrees.to_radians().sin_cos();
    DVec3::new(saz * cel, caz * cel, sel).normalize()
}

/// Lighting constants for the matte gate. They are intentionally fixed across views and snow
/// states; this is not a production sky model.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MatteLighting {
    /// Direction towards the sun.
    pub sun_direction: [f64; 3],
    /// Solar illuminance in lux.
    pub sun_illuminance_lux: f64,
    /// Uniform sky radiance in nits. Its blue bias is what makes shadowed snow hollows blue.
    pub sky_radiance_nits: [f64; 3],
    /// Tone-mapping exposure multiplier.
    pub exposure: f64,
}

impl MatteLighting {
    /// Deterministic reference lighting for a sun preset.
    pub fn for_sun(sun: SunSpec) -> Self {
        Self {
            sun_direction: sun_direction(sun.azimuth_degrees, sun.elevation_degrees).to_array(),
            sun_illuminance_lux: 72_000.0,
            sky_radiance_nits: [7_000.0, 9_500.0, 14_000.0],
            exposure: 0.000_085,
        }
    }

    /// Sun direction vector.
    pub fn sun(&self) -> DVec3 {
        DVec3::from_array(self.sun_direction)
    }
}

/// Linear-radiance validation pixel plus material/coverage diagnostics.
#[derive(Debug, Clone, Copy, Default)]
pub struct ValidationPixel {
    /// Whether the primary ray hit the heightfield.
    pub hit: bool,
    /// Linear RGB radiance.
    pub radiance: [f32; 3],
    /// Interpolated snow depth at the hit.
    pub snow_depth_m: f32,
    /// Binary sun visibility.
    pub sun_visibility: f32,
    /// Cosine-weighted sky visibility.
    pub sky_visibility: f32,
    /// Primary hit distance.
    pub distance_m: f32,
}

/// Rendered matte image in linear space.
#[derive(Debug, Clone)]
pub struct ValidationImage {
    /// Pixels, row-major.
    pub pixels: Vec<ValidationPixel>,
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
}

/// Renders the heightfield with plain matte snow/rock albedos. Snow coverage is a direct function
/// of the same interpolated depth that displaces the surface; no texture or detail mask is used.
pub fn render_matte(
    field: &SnowHeightfield,
    camera: Camera,
    lighting: MatteLighting,
    width: usize,
    height: usize,
    sky_sample_count: usize,
) -> Result<ValidationImage, String> {
    if width == 0 || height == 0 || sky_sample_count == 0 {
        return Err("matte render needs positive dimensions and sky sample count".into());
    }
    let vertex_width = field.grid.width();
    let spacing = field.grid.spacing();
    let surface_offset = (spacing * 0.035).clamp(0.025, 0.30);
    let canonical = hemisphere_samples(sky_sample_count);
    let sun = lighting.sun();
    let mut pixels = vec![ValidationPixel::default(); width * height];
    let threads = thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(height)
        .max(1);
    let row_block = height.div_ceil(threads);
    let mut chunks: Vec<(usize, &mut [ValidationPixel])> =
        pixels.chunks_mut(row_block * width).enumerate().collect();
    thread::scope(|scope| {
        for (block, chunk) in chunks.drain(..) {
            let canonical = &canonical;
            scope.spawn(move || {
                let first_row = block * row_block;
                let last_row = (first_row + row_block).min(height);
                for py in first_row..last_row {
                    let local_row = py - first_row;
                    for px in 0..width {
                        let ray = camera.ray(px, py, width, height);
                        let mut out = ValidationPixel::default();
                        if let Some(hit) = field.grid.trace_hierarchical_persistent(
                            camera.position(),
                            ray,
                            0.0,
                            f64::INFINITY,
                        ) {
                            let position = hit.position;
                            let normal = bilinear_normal(&field.grid, position.x, position.y);
                            let depth = sample_vertex_field(
                                &field.depth_m,
                                vertex_width,
                                position.x,
                                position.y,
                                spacing,
                            );
                            // Coverage is derived from the physical depth. A narrow interpolation
                            // ramp avoids an aliased binary edge without introducing a separate
                            // material mask or texture.
                            let coverage = ((depth - 0.012) / 0.055).clamp(0.0, 1.0);
                            let coverage = coverage * coverage * (3.0 - 2.0 * coverage);
                            let snow_albedo = [0.86, 0.885, 0.92];
                            let rock_albedo = [0.30, 0.265, 0.22];
                            let mut albedo = [0.0; 3];
                            for channel in 0..3 {
                                albedo[channel] = rock_albedo[channel]
                                    + (snow_albedo[channel] - rock_albedo[channel]) * coverage;
                            }
                            let shadow_origin = position + normal * surface_offset;
                            let ndotl = normal.dot(sun).max(0.0);
                            let sun_visibility = if ndotl > 0.0
                                && field
                                    .grid
                                    .trace_hierarchical_persistent(
                                        shadow_origin,
                                        sun,
                                        0.0,
                                        f64::INFINITY,
                                    )
                                    .is_none()
                            {
                                1.0
                            } else {
                                0.0
                            };
                            let bent = direct_bent_visibility(
                                &field.grid,
                                position,
                                normal,
                                canonical,
                                surface_offset,
                                false,
                            );
                            let mut radiance = [0.0; 3];
                            for channel in 0..3 {
                                let direct = albedo[channel] / consts::PI
                                    * lighting.sun_illuminance_lux
                                    * ndotl
                                    * sun_visibility;
                                // Uniform sky radiance integrated over visible tangent-hemisphere
                                // directions. The cosine fraction is normalised to one for open sky.
                                let sky = albedo[channel]
                                    * lighting.sky_radiance_nits[channel]
                                    * bent.cosine_fraction;
                                radiance[channel] = direct + sky;
                            }
                            out = ValidationPixel {
                                hit: true,
                                radiance: radiance.map(|v| v as f32),
                                snow_depth_m: depth as f32,
                                sun_visibility: sun_visibility as f32,
                                sky_visibility: bent.cosine_fraction as f32,
                                distance_m: hit.distance as f32,
                            };
                        }
                        chunk[local_row * width + px] = out;
                    }
                }
            });
        }
    });
    Ok(ValidationImage {
        pixels,
        width,
        height,
    })
}

/// Converts linear radiance to an sRGB PNG using exposure + Reinhard. Missed rays use a fixed
/// plain horizon-sky colour so terrain shape is not obscured by a textured background.
pub fn write_matte_png(
    image: &ValidationImage,
    path: impl AsRef<std::path::Path>,
    exposure: f64,
) -> std::io::Result<()> {
    let mut out = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(image.width as u32, image.height as u32);
    for (x, y, pixel) in out.enumerate_pixels_mut() {
        let input = image.pixels[y as usize * image.width + x as usize];
        let rgb = if input.hit {
            input.radiance.map(|v| {
                let mapped = 1.0 - (-f64::from(v) * exposure).exp();
                (mapped.max(0.0).powf(1.0 / 2.2) * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8
            })
        } else {
            [174, 198, 220]
        };
        *pixel = Rgb(rgb);
    }
    if let Some(parent) = path.as_ref().parent() {
        std::fs::create_dir_all(parent)?;
    }
    out.save(path).map_err(std::io::Error::other)
}

/// Writes a diagnostic grayscale depth image. This is analysis output, not part of the matte
/// acceptance image itself.
pub fn write_depth_png(
    image: &ValidationImage,
    path: impl AsRef<std::path::Path>,
    maximum_depth_m: f64,
) -> std::io::Result<()> {
    let mut out = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(image.width as u32, image.height as u32);
    for (x, y, pixel) in out.enumerate_pixels_mut() {
        let input = image.pixels[y as usize * image.width + x as usize];
        let v = if input.hit {
            ((f64::from(input.snow_depth_m) / maximum_depth_m.max(1e-6)).clamp(0.0, 1.0) * 255.0)
                .round() as u8
        } else {
            0
        };
        *pixel = Rgb([v, v, v]);
    }
    if let Some(parent) = path.as_ref().parent() {
        std::fs::create_dir_all(parent)?;
    }
    out.save(path).map_err(std::io::Error::other)
}

/// Detailed image/surface consistency metrics for a snow render against the same camera and
/// lighting with snow depth forced to zero. All fractions are over pixels that hit in at least
/// one of the pair; radiance units are linear nits before tone mapping.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BareComparisonMetrics {
    /// Mean absolute linear-radiance difference per channel.
    pub mean_abs_radiance_difference: f64,
    /// Fraction of pixels whose mean channel difference exceeds the configured threshold.
    pub changed_pixel_fraction: f64,
    /// Fraction of pixels whose primary hit/miss state changed.
    pub hit_mismatch_fraction: f64,
    /// Mean absolute primary-hit distance difference where both rays hit, metres.
    pub mean_abs_hit_distance_difference_m: f64,
    /// Fraction of pixels whose binary sun visibility changed.
    pub sun_visibility_changed_fraction: f64,
    /// Mean absolute cosine-weighted sky visibility difference.
    pub mean_abs_sky_visibility_difference: f64,
    /// Fraction of snow-render hit pixels with interpolated depth at least 5 cm.
    pub snow_covered_pixel_fraction: f64,
    /// Among snow-covered hit pixels, fraction whose sun visibility differs from bare ground.
    pub sun_changed_within_snow_fraction: f64,
}

/// Compares two same-sized validation images. Returns `None` metrics as NaN if dimensions differ.
pub fn compare_images_detailed(
    a: &ValidationImage,
    b: &ValidationImage,
    threshold: f64,
) -> BareComparisonMetrics {
    if a.width != b.width || a.height != b.height {
        return BareComparisonMetrics {
            mean_abs_radiance_difference: f64::NAN,
            changed_pixel_fraction: f64::NAN,
            hit_mismatch_fraction: f64::NAN,
            mean_abs_hit_distance_difference_m: f64::NAN,
            sun_visibility_changed_fraction: f64::NAN,
            mean_abs_sky_visibility_difference: f64::NAN,
            snow_covered_pixel_fraction: f64::NAN,
            sun_changed_within_snow_fraction: f64::NAN,
        };
    }
    let mut radiance_sum = 0.0;
    let mut changed = 0usize;
    let mut hit_mismatch = 0usize;
    let mut distance_sum = 0.0;
    let mut distance_count = 0usize;
    let mut sun_changed = 0usize;
    let mut sky_sum = 0.0;
    let mut snow_hits = 0usize;
    let mut snow_covered = 0usize;
    let mut snow_covered_sun_changed = 0usize;
    let mut count = 0usize;
    for (pa, pb) in a.pixels.iter().zip(&b.pixels) {
        if !pa.hit && !pb.hit {
            continue;
        }
        count += 1;
        hit_mismatch += usize::from(pa.hit != pb.hit);
        let mut diff = 0.0f64;
        for channel in 0..3 {
            diff += (f64::from(pa.radiance[channel]) - f64::from(pb.radiance[channel])).abs();
        }
        diff /= 3.0;
        radiance_sum += diff;
        changed += usize::from(diff > threshold || pa.hit != pb.hit);
        if pa.hit && pb.hit {
            distance_sum += (f64::from(pa.distance_m) - f64::from(pb.distance_m)).abs();
            distance_count += 1;
        }
        let sun_differs = (pa.sun_visibility - pb.sun_visibility).abs() > 0.5;
        sun_changed += usize::from(sun_differs);
        sky_sum += (f64::from(pa.sky_visibility) - f64::from(pb.sky_visibility)).abs();
        if pa.hit {
            snow_hits += 1;
            if pa.snow_depth_m >= 0.05 {
                snow_covered += 1;
                snow_covered_sun_changed += usize::from(sun_differs);
            }
        }
    }
    let denom = count.max(1) as f64;
    BareComparisonMetrics {
        mean_abs_radiance_difference: radiance_sum / denom,
        changed_pixel_fraction: changed as f64 / denom,
        hit_mismatch_fraction: hit_mismatch as f64 / denom,
        mean_abs_hit_distance_difference_m: if distance_count > 0 {
            distance_sum / distance_count as f64
        } else {
            0.0
        },
        sun_visibility_changed_fraction: sun_changed as f64 / denom,
        mean_abs_sky_visibility_difference: sky_sum / denom,
        snow_covered_pixel_fraction: if snow_hits > 0 {
            snow_covered as f64 / snow_hits as f64
        } else {
            0.0
        },
        sun_changed_within_snow_fraction: if snow_covered > 0 {
            snow_covered_sun_changed as f64 / snow_covered as f64
        } else {
            0.0
        },
    }
}

/// Mean absolute linear-radiance difference and fraction of pixels differing beyond a threshold.
pub fn compare_images(a: &ValidationImage, b: &ValidationImage, threshold: f64) -> (f64, f64) {
    if a.width != b.width || a.height != b.height {
        return (f64::NAN, f64::NAN);
    }
    let mut sum = 0.0;
    let mut changed = 0usize;
    let mut count = 0usize;
    for (pa, pb) in a.pixels.iter().zip(&b.pixels) {
        if !pa.hit && !pb.hit {
            continue;
        }
        let mut diff = 0.0f64;
        for channel in 0..3 {
            diff += (f64::from(pa.radiance[channel]) - f64::from(pb.radiance[channel])).abs();
        }
        diff /= 3.0;
        sum += diff;
        changed += usize::from(diff > threshold || pa.hit != pb.hit);
        count += 1;
    }
    if count == 0 {
        (0.0, 0.0)
    } else {
        (sum / count as f64, changed as f64 / count as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use snow::grid::TerrainGrid;
    use snow::state::{SnowColumns, SnowGrid};
    use std::sync::Arc;

    fn test_snow() -> SnowGrid {
        let terrain = Arc::new(
            TerrainGrid::new(
                32,
                32,
                1.0,
                1.0,
                -16.0,
                -16.0,
                (0..32 * 32)
                    .map(|i| 100.0 + (i % 32) as f32 * 0.1)
                    .collect(),
                None,
            )
            .unwrap(),
        );
        let mut columns = SnowColumns::empty(terrain.len());
        for index in 0..terrain.len() {
            columns.add_mass(index, 80.0, 160.0, 0.0002, 0.1);
        }
        SnowGrid::from_columns(terrain, &columns).unwrap()
    }

    #[test]
    fn threaded_matte_render_is_bit_deterministic() {
        let snow = test_snow();
        let field = extract_square_heightfield(&snow, 16, 1.0, Some((0.0, 0.0)), true).unwrap();
        let target = DVec3::new(8.0, 8.0, field.grid.sample(8.0, 8.0));
        let camera = Camera::look_at(DVec3::new(3.0, 2.0, target.z + 22.0), target, 40.0).unwrap();
        let lighting = MatteLighting::for_sun(SunSpec {
            name: "test".into(),
            azimuth_degrees: 160.0,
            elevation_degrees: 20.0,
        });
        let a = render_matte(&field, camera, lighting, 24, 16, 2).unwrap();
        let b = render_matte(&field, camera, lighting, 24, 16, 2).unwrap();
        for (pa, pb) in a.pixels.iter().zip(&b.pixels) {
            assert_eq!(pa.hit, pb.hit);
            assert_eq!(pa.radiance.map(f32::to_bits), pb.radiance.map(f32::to_bits));
            assert_eq!(pa.sun_visibility.to_bits(), pb.sun_visibility.to_bits());
            assert_eq!(pa.sky_visibility.to_bits(), pb.sky_visibility.to_bits());
        }
    }

    #[test]
    fn extraction_adds_exactly_interpolated_snow_depth() {
        let snow = test_snow();
        let snowy = extract_square_heightfield(&snow, 16, 1.0, Some((0.0, 0.0)), true).unwrap();
        let bare = extract_square_heightfield(&snow, 16, 1.0, Some((0.0, 0.0)), false).unwrap();
        let width = snowy.grid.width();
        for index in 0..snowy.depth_m.len() {
            let x = index % width;
            let y = index / width;
            let diff = snowy.grid.vertex(x, y) - bare.grid.vertex(x, y);
            assert!(
                (diff - snowy.depth_m[index]).abs() < 2e-5,
                "diff {diff}, depth {}",
                snowy.depth_m[index]
            );
        }

        // Snow state changes must not move the validation camera. The datum is bare ground, so
        // fresh/aged/bare toggles are pixel-aligned rather than merely approximately aligned.
        let view = ViewSpec {
            name: "camera-lock".into(),
            position_fraction: [0.20, 0.15],
            target_fraction: [0.55, 0.60],
            height_fraction_of_side: 0.05,
            vertical_fov_degrees: 35.0,
        };
        let snowy_camera = camera_for_view(&snowy, &view).unwrap();
        let bare_camera = camera_for_view(&bare, &view).unwrap();
        assert_eq!(snowy_camera.position, bare_camera.position);
        assert_eq!(snowy_camera.target, bare_camera.target);
        assert_eq!(snowy_camera.heading_degrees, bare_camera.heading_degrees);
        assert_eq!(snowy_camera.pitch_degrees, bare_camera.pitch_degrees);
    }

    #[test]
    fn camera_stays_above_bare_ground_in_rising_terrain() {
        let terrain = Arc::new(
            TerrainGrid::new(
                32,
                32,
                1.0,
                1.0,
                -16.0,
                -16.0,
                (0..32 * 32)
                    .map(|i| 100.0 + (i % 32) as f32 * 4.0)
                    .collect(),
                None,
            )
            .unwrap(),
        );
        let mut columns = SnowColumns::empty(terrain.len());
        for index in 0..terrain.len() {
            columns.add_mass(index, 80.0, 160.0, 0.0002, 0.1);
        }
        let snow = SnowGrid::from_columns(terrain, &columns).unwrap();
        let field = extract_square_heightfield(&snow, 16, 1.0, Some((0.0, 0.0)), true).unwrap();
        let view = ViewSpec {
            name: "rising-camera".into(),
            position_fraction: [0.80, 0.50],
            target_fraction: [0.20, 0.50],
            height_fraction_of_side: 0.03,
            vertical_fov_degrees: 35.0,
        };
        let camera = camera_for_view(&field, &view).unwrap();
        let side = field.grid.side();
        let px = view.position_fraction[0] * side;
        let py = view.position_fraction[1] * side;
        let ground = sample_vertex_field_f64(
            &field.bare_ground_m,
            field.grid.width(),
            px,
            py,
            field.grid.spacing(),
        );
        assert!(
            camera.position[2] >= ground + side * view.height_fraction_of_side - 1e-9,
            "camera {:?}, ground {ground}",
            camera.position
        );
    }
}
