//! Directional sky visibility, horizon caches and bent-normal measurements.
//!
//! The direct result is computed only from binary visibility rays. Horizon maps are treated as
//! an acceleration/cache candidate and are numerically compared with that direct result rather
//! than assumed correct.

use std::thread;

use glam::DVec3;

use crate::heightfield::HeightGrid;

/// One deterministic cosine-free sample direction on the upward hemisphere and its solid angle.
#[derive(Clone, Copy, Debug)]
pub struct HemisphereSample {
    pub direction: DVec3,
    pub solid_angle: f64,
}

/// Uniform-density Fibonacci directions over the upward hemisphere. The weights sum to 2π.
pub fn hemisphere_samples(count: usize) -> Vec<HemisphereSample> {
    let count = count.max(1);
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let weight = 2.0 * std::f64::consts::PI / count as f64;
    (0..count)
        .map(|i| {
            // Off-centre index avoids a singular exact-zenith sample and deterministic azimuthal
            // alignment with the sixteen-azimuth cache under test.
            let z = 1.0 - (i as f64 + 0.5) / count as f64;
            let az = i as f64 * golden;
            let r = (1.0 - z * z).max(0.0).sqrt();
            HemisphereSample {
                direction: DVec3::new(r * az.cos(), r * az.sin(), z),
                solid_angle: weight,
            }
        })
        .collect()
}

/// Transforms a canonical upward-hemisphere direction into the tangent hemisphere of `normal`.
/// The canonical z component remains the cosine against the surface normal.
pub fn orient_to_normal(direction: DVec3, normal: DVec3) -> DVec3 {
    let n = normal.normalize();
    let axis = if n.z.abs() < 0.92 { DVec3::Z } else { DVec3::X };
    let tangent = axis.cross(n).normalize();
    let bitangent = n.cross(tangent);
    (tangent * direction.x + bitangent * direction.y + n * direction.z).normalize()
}

/// Direct hemispherical visibility and the equivalent directional representation.
#[derive(Clone, Copy, Debug)]
pub struct BentVisibility {
    /// Cosine-weighted visible fraction: 1 is an open hemisphere under a uniform sky.
    pub cosine_fraction: f64,
    /// Unweighted fraction of sample directions visible. This is a diagnostic, not radiance.
    pub directional_fraction: f64,
    /// Cosine-weighted mean visible direction, normalised. This is the bent-normal form used by
    /// the comparison; engines may store the unnormalised vector instead.
    pub bent_normal: DVec3,
    pub sample_count: usize,
}

/// Directly integrates visibility over `samples` using the exact cell reference when
/// `reference` is true, otherwise the conservative hierarchical tracer.
pub fn direct_bent_visibility(
    grid: &HeightGrid,
    position: DVec3,
    normal: DVec3,
    samples: &[HemisphereSample],
    surface_offset: f64,
    reference: bool,
) -> BentVisibility {
    let origin = position + normal * surface_offset;
    let mut visible_cosine = 0.0;
    let mut total_cosine = 0.0;
    let mut visible_directions = 0usize;
    let mut bent = DVec3::ZERO;
    let mut used = 0usize;
    for sample in samples {
        let cosine = sample.direction.z.max(0.0);
        if cosine <= 0.0 {
            continue;
        }
        let direction = orient_to_normal(sample.direction, normal);
        used += 1;
        total_cosine += cosine * sample.solid_angle;
        let occluded = if reference {
            grid.trace_reference(origin, direction, 0.0, f64::INFINITY)
                .is_some()
        } else {
            grid.occluded_hierarchical_persistent(origin, direction, 0.0, f64::INFINITY)
        };
        if !occluded {
            visible_directions += 1;
            visible_cosine += cosine * sample.solid_angle;
            bent += direction * (cosine * sample.solid_angle);
        }
    }
    BentVisibility {
        cosine_fraction: if total_cosine > 0.0 {
            visible_cosine / total_cosine
        } else {
            0.0
        },
        directional_fraction: if used > 0 {
            visible_directions as f64 / used as f64
        } else {
            0.0
        },
        bent_normal: if bent.length_squared() > 1e-18 {
            bent.normalize()
        } else {
            normal.normalize()
        },
        sample_count: used,
    }
}

/// Low-resolution azimuth horizon-angle cache. Angles are radians above the local horizontal,
/// stored per cache texel and azimuth. Texels sit every `stride_cells` source vertices.
#[derive(Clone, Debug)]
pub struct HorizonMap {
    pub width: usize,
    pub stride_cells: usize,
    pub azimuths: usize,
    pub spacing_m: f64,
    pub bake_step_m: f64,
    pub max_distance_m: f64,
    /// row-major texels, azimuth-fast inside each texel.
    pub angles: Vec<f32>,
    /// Optional conservative upper-bound distance of the horizon-maximising surface point, in
    /// the same texel/azimuth order as `angles`. Byte zero means unknown/no valid horizon. This
    /// metadata lets a far-heightfield cascade defer near occluders to the existing shadow maps.
    pub distance_codes: Option<Vec<u8>>,
}

impl HorizonMap {
    /// Bakes horizon angles by dense horizontal sampling. This is retained as a measured
    /// rejected approximation: its 5 m samples can miss narrow ridges, and the end-to-end error
    /// is reported by `benchmark_horizon_cache`. Prefer `bake_hierarchical` for new artifacts.
    pub fn bake(
        grid: &HeightGrid,
        stride_cells: usize,
        azimuths: usize,
        max_distance_m: f64,
    ) -> Self {
        Self::bake_impl(grid, stride_cells, azimuths, max_distance_m, false)
    }

    /// Bakes horizon angles with the exact branch-and-bound heightfield horizon tracer. Each
    /// texel direction maximises the analytic bilinear surface ratio and uses the pyramid only
    /// for conservative bound pruning. This is the cache-bake path aligned with the production
    /// tracing backend; remaining error is spatial/azimuth representation, not fixed-step marching.
    pub fn bake_hierarchical(
        grid: &HeightGrid,
        stride_cells: usize,
        azimuths: usize,
        max_distance_m: f64,
    ) -> Self {
        Self::bake_impl(grid, stride_cells, azimuths, max_distance_m, true)
    }

    fn bake_impl(
        grid: &HeightGrid,
        stride_cells: usize,
        azimuths: usize,
        max_distance_m: f64,
        exact: bool,
    ) -> Self {
        assert!(stride_cells > 0 && grid.cells().is_multiple_of(stride_cells));
        assert!(azimuths >= 4);
        let width = grid.cells() / stride_cells + 1;
        let spacing = grid.spacing() * stride_cells as f64;
        let step = grid.spacing() * 0.5;
        let mut angles = vec![0.0f32; width * width * azimuths];
        let mut distance_codes = vec![0u8; width * width * azimuths];
        let threads = thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(width);
        let row_block = width.div_ceil(threads.max(1));
        let texels_per_block = row_block * width * azimuths;
        type BakeChunk<'a> = (usize, (&'a mut [f32], &'a mut [u8]));
        let mut chunks: Vec<BakeChunk<'_>> = angles
            .chunks_mut(texels_per_block)
            .zip(distance_codes.chunks_mut(texels_per_block))
            .enumerate()
            .collect();
        thread::scope(|scope| {
            for (block, (angle_chunk, distance_chunk)) in chunks.drain(..) {
                scope.spawn(move || {
                    let first_row = block * row_block;
                    let last_row = (first_row + row_block).min(width);
                    for y in first_row..last_row {
                        let local_row = y - first_row;
                        for x in 0..width {
                            let px = x as f64 * spacing;
                            let py = y as f64 * spacing;
                            let z0 = grid.sample(px, py) + 0.05;
                            let origin = DVec3::new(px, py, z0);
                            for az in 0..azimuths {
                                let angle =
                                    (az as f64 + 0.5) * std::f64::consts::TAU / azimuths as f64;
                                let index = (local_row * width + x) * azimuths + az;
                                let (horizon, horizon_distance) = if exact {
                                    let measurement = grid.horizon_measurement_hierarchical(
                                        origin,
                                        angle,
                                        max_distance_m,
                                    );
                                    (measurement.slope.atan(), measurement.horizontal_distance_m)
                                } else {
                                    let dx = angle.cos();
                                    let dy = angle.sin();
                                    let mut horizon = -std::f64::consts::FRAC_PI_2;
                                    let mut horizon_distance = None;
                                    let mut distance = step;
                                    while distance <= max_distance_m {
                                        let sx = px + dx * distance;
                                        let sy = py + dy * distance;
                                        if sx < 0.0
                                            || sy < 0.0
                                            || sx > grid.side()
                                            || sy > grid.side()
                                        {
                                            break;
                                        }
                                        let rise = grid.sample(sx, sy) - z0;
                                        let candidate = rise.atan2(distance);
                                        if candidate > horizon {
                                            horizon = candidate;
                                            horizon_distance = Some(distance);
                                        }
                                        distance += step;
                                    }
                                    (horizon, horizon_distance)
                                };
                                angle_chunk[index] = horizon as f32;
                                distance_chunk[index] = horizon_distance.map_or(0, |distance| {
                                    Self::encode_distance8(distance, max_distance_m)
                                });
                            }
                        }
                    }
                });
            }
        });
        Self {
            width,
            stride_cells,
            azimuths,
            spacing_m: spacing,
            bake_step_m: if exact { 0.0 } else { step },
            max_distance_m,
            angles,
            distance_codes: Some(distance_codes),
        }
    }

    fn raw(&self, x: usize, y: usize, azimuth: usize) -> f64 {
        f64::from(self.angles[(y * self.width + x) * self.azimuths + azimuth])
    }

    /// Bilinear spatial and linear circular-azimuth horizon angle at a position and azimuth in
    /// radians. This is the cache lookup whose end-to-end error is measured.
    pub fn horizon_angle(&self, x_m: f64, y_m: f64, azimuth: f64) -> f64 {
        let gx = (x_m / self.spacing_m).clamp(0.0, (self.width - 2) as f64);
        let gy = (y_m / self.spacing_m).clamp(0.0, (self.width - 2) as f64);
        let x0 = gx.floor() as usize;
        let y0 = gy.floor() as usize;
        let fx = gx - x0 as f64;
        let fy = gy - y0 as f64;
        let az_scaled = (azimuth.rem_euclid(std::f64::consts::TAU)) * self.azimuths as f64
            / std::f64::consts::TAU
            - 0.5;
        let az_wrapped = az_scaled.rem_euclid(self.azimuths as f64);
        let a0 = az_wrapped.floor() as usize % self.azimuths;
        let a1 = (a0 + 1) % self.azimuths;
        let fa = az_wrapped - a0 as f64;
        let at = |x, y| {
            let h0 = self.raw(x, y, a0);
            let h1 = self.raw(x, y, a1);
            // Angles are not phase angles, so ordinary interpolation is correct: there is no
            // circular discontinuity in elevation even though the azimuth index wraps.
            h0 * (1.0 - fa) + h1 * fa
        };
        let h00 = at(x0, y0);
        let h10 = at(x0 + 1, y0);
        let h01 = at(x0, y0 + 1);
        let h11 = at(x0 + 1, y0 + 1);
        h00 * (1.0 - fx) * (1.0 - fy)
            + h10 * fx * (1.0 - fy)
            + h01 * (1.0 - fx) * fy
            + h11 * fx * fy
    }

    /// Conservative upper-bound distance (horizontal metres) of any horizon-forming point that can
    /// contribute to this interpolated lookup. If every endpoint's horizon came from inside the
    /// shadow-map cascade distance, the far heightfield cache does not own the binary decision.
    /// Because this is an upper bound, quantization can only reduce near/far gating efficiency,
    /// not incorrectly assign a distant occluder to the near cascade.
    pub fn conservative_horizon_distance(&self, x_m: f64, y_m: f64, azimuth: f64) -> Option<f32> {
        let distances = self.distance_codes.as_ref()?;
        let gx = (x_m / self.spacing_m).clamp(0.0, (self.width - 2) as f64);
        let gy = (y_m / self.spacing_m).clamp(0.0, (self.width - 2) as f64);
        let x0 = gx.floor() as usize;
        let y0 = gy.floor() as usize;
        let az_scaled = (azimuth.rem_euclid(std::f64::consts::TAU)) * self.azimuths as f64
            / std::f64::consts::TAU
            - 0.5;
        let az_wrapped = az_scaled.rem_euclid(self.azimuths as f64);
        let a0 = az_wrapped.floor() as usize % self.azimuths;
        let a1 = (a0 + 1) % self.azimuths;
        let mut upper = 0.0f32;
        let mut any = false;
        for (x, y) in [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)] {
            for az in [a0, a1] {
                let index = (y * self.width + x) * self.azimuths + az;
                if let Some(distance) =
                    Self::decode_distance8(distances[index], self.max_distance_m)
                {
                    upper = upper.max(distance);
                    any = true;
                }
            }
        }
        any.then_some(upper)
    }

    /// Encodes a positive horizontal distance as an upper-bound quantum over `[0, max_distance]`.
    /// Zero is reserved for unknown; 255 is reserved for future metadata.
    pub fn encode_distance8(distance_m: f64, max_distance_m: f64) -> u8 {
        if !distance_m.is_finite() || distance_m <= 0.0 || max_distance_m <= 0.0 {
            return 0;
        }
        let scaled = (distance_m / max_distance_m).clamp(0.0, 1.0) * 254.0;
        scaled.ceil().clamp(1.0, 254.0) as u8
    }

    /// Decodes the upper end of the distance quantum. The result is never lower than the encoded
    /// distance except for floating-point roundoff at the final representable boundary.
    pub fn decode_distance8(encoded: u8, max_distance_m: f64) -> Option<f32> {
        if encoded == 0 || encoded == 255 || max_distance_m <= 0.0 {
            return None;
        }
        Some(((f64::from(encoded) / 254.0) * max_distance_m).min(max_distance_m) as f32)
    }

    /// Cached binary visibility of a direction, with no margin. Rays close to the horizon are
    /// exactly the cases the design reserves for direct hierarchical refinement.
    pub fn visible(&self, position: DVec3, direction: DVec3) -> bool {
        let horizontal = direction.x.hypot(direction.y);
        if horizontal <= 1e-12 {
            return direction.z > 0.0;
        }
        let elevation = direction.z.atan2(horizontal);
        let azimuth = direction.y.atan2(direction.x);
        elevation > self.horizon_angle(position.x, position.y, azimuth)
    }

    pub fn bytes(&self) -> usize {
        self.angles.len() * size_of::<f32>() + self.distance_codes.as_ref().map_or(0, Vec::len)
    }

    /// Encodes one horizon angle in the production-draft signed 8-bit format. The code uses
    /// 255 representable levels (0 through 254) so exactly zero degrees is representable; byte
    /// value 255 is reserved for a future invalid/no-data marker. Encoding is conservative
    /// upward: the decoded horizon is never lower than the input horizon, so quantization cannot
    /// by itself create additional false light. It can create false shadow.
    pub fn quantize_angle8(angle: f32) -> u8 {
        const LEVELS: f32 = 254.0;
        let unit =
            ((angle + std::f32::consts::FRAC_PI_2) / std::f32::consts::PI).clamp(0.0, 1.0) * LEVELS;
        unit.ceil().clamp(0.0, LEVELS) as u8
    }

    /// Decodes the signed 8-bit horizon-angle format.
    pub fn decode_angle8(encoded: u8) -> f32 {
        const LEVELS: f32 = 254.0;
        (f32::from(encoded.min(254)) / LEVELS) * std::f32::consts::PI - std::f32::consts::FRAC_PI_2
    }

    /// Returns a copy with the production-draft 8-bit angle depth applied. The artifact itself
    /// remains f32 so the same lookup path is measured; the error attribution is quantization.
    pub fn quantized8(&self) -> Self {
        let mut out = self.clone();
        for angle in &mut out.angles {
            *angle = Self::decode_angle8(Self::quantize_angle8(*angle));
        }
        out
    }

    /// Packed signed-angle bytes in GPU texture order: azimuth-major layers, each row-major in x/y.
    /// The CPU cache order is texel-major with azimuth fastest.
    pub fn quantized8_layer_major_bytes(&self) -> Vec<u8> {
        self.quantized8_layer_major_bytes_cropped(self.width)
    }

    /// Packed signed-angle bytes for the square `texture_width × texture_width` corner of the
    /// cache. Cropping is needed only by lab-scale artifacts that exceed a hardware texture
    /// dimension; production pages are expected to be small enough that no cropping occurs.
    pub fn quantized8_layer_major_bytes_cropped(&self, texture_width: usize) -> Vec<u8> {
        assert!(texture_width > 0 && texture_width <= self.width);
        let mut out = vec![0u8; texture_width * texture_width * self.azimuths];
        for az in 0..self.azimuths {
            for y in 0..texture_width {
                for x in 0..texture_width {
                    let src = (y * self.width + x) * self.azimuths + az;
                    let dst = (az * texture_width + y) * texture_width + x;
                    out[dst] = Self::quantize_angle8(self.angles[src]);
                }
            }
        }
        out
    }
}

/// One preintegrated sky texel. The visibility scalar is cosine-weighted and normalised so open
/// sky is one. The bent normal is a unit direction in the same x/y/up frame as the heightfield.
#[derive(Clone, Copy, Debug, Default)]
pub struct SkyTexel {
    pub cosine_visibility: f32,
    pub bent_normal: [f32; 3],
}

/// Result of sampling a preintegrated sky cache. Unlike `BentVisibility`, this does not pretend
/// to contain an unweighted directional fraction that the cache does not store.
#[derive(Clone, Copy, Debug)]
pub struct SkySample {
    pub cosine_fraction: f64,
    pub bent_normal: DVec3,
}

/// Two-dimensional preintegrated sky-visibility cache. Unlike the raw horizon map, this exploits
/// the fact that a heightfield surface normal is itself a function of horizontal position: broad
/// diffuse sky terms can be baked once per surface location instead of integrating many azimuthal
/// horizon taps per pixel.
#[derive(Clone, Debug)]
pub struct SkyMap {
    pub width: usize,
    pub stride_cells: usize,
    pub spacing_m: f64,
    pub sample_count: usize,
    pub surface_offset_m: f64,
    pub texels: Vec<SkyTexel>,
}

impl SkyMap {
    /// Bakes exact hierarchical sky visibility at cache texel centres. `sample_count` is part of
    /// the artifact metadata because the directional quadrature is a source of error that must be
    /// measured rather than hidden.
    pub fn bake(
        grid: &HeightGrid,
        stride_cells: usize,
        sample_count: usize,
        surface_offset_m: f64,
    ) -> Self {
        assert!(stride_cells > 0 && grid.cells().is_multiple_of(stride_cells));
        assert!(
            sample_count >= 8,
            "sky cache needs enough hemisphere samples to be meaningful"
        );
        assert!(surface_offset_m.is_finite() && surface_offset_m >= 0.0);
        let width = grid.cells() / stride_cells + 1;
        let spacing = grid.spacing() * stride_cells as f64;
        let samples = hemisphere_samples(sample_count);
        let mut texels = vec![SkyTexel::default(); width * width];
        let threads = thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(width);
        let row_block = width.div_ceil(threads.max(1));
        let mut chunks: Vec<(usize, &mut [SkyTexel])> =
            texels.chunks_mut(row_block * width).enumerate().collect();
        thread::scope(|scope| {
            for (block, chunk) in chunks.drain(..) {
                let samples = &samples;
                scope.spawn(move || {
                    let first_row = block * row_block;
                    let last_row = (first_row + row_block).min(width);
                    for y in first_row..last_row {
                        let local_row = y - first_row;
                        for x in 0..width {
                            let px = x as f64 * spacing;
                            let py = y as f64 * spacing;
                            let position = DVec3::new(px, py, grid.sample(px, py));
                            let normal = grid.normal(px, py);
                            let visibility = direct_bent_visibility(
                                grid,
                                position,
                                normal,
                                samples,
                                surface_offset_m,
                                false,
                            );
                            chunk[local_row * width + x] = SkyTexel {
                                cosine_visibility: visibility.cosine_fraction as f32,
                                bent_normal: [
                                    visibility.bent_normal.x as f32,
                                    visibility.bent_normal.y as f32,
                                    visibility.bent_normal.z as f32,
                                ],
                            };
                        }
                    }
                });
            }
        });
        Self {
            width,
            stride_cells,
            spacing_m: spacing,
            sample_count,
            surface_offset_m,
            texels,
        }
    }

    pub fn bytes_f32(&self) -> usize {
        self.texels.len() * size_of::<SkyTexel>()
    }

    /// Production packing target: one u8 visibility value plus two octahedral normal bytes and one
    /// spare/page-quality byte. This is an interface size, not the lab's in-memory representation.
    pub fn bytes_packed_rgba8(&self) -> usize {
        self.texels.len() * 4
    }

    fn texel(&self, x: usize, y: usize) -> SkyTexel {
        self.texels[y * self.width + x]
    }

    /// Bilinearly samples visibility and bent direction at an arbitrary horizontal position. Bent
    /// directions are interpolated as vectors and renormalised; zero vectors conservatively fall
    /// back to up rather than producing NaNs.
    pub fn sample(&self, x: f64, y: f64) -> SkySample {
        let max_coord = (self.width - 1) as f64;
        let sx = (x / self.spacing_m).clamp(0.0, max_coord);
        let sy = (y / self.spacing_m).clamp(0.0, max_coord);
        let x0 = sx.floor() as usize;
        let y0 = sy.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.width - 1);
        let tx = sx - x0 as f64;
        let ty = sy - y0 as f64;
        let mut visibility = 0.0;
        let mut bent = DVec3::ZERO;
        for (yy, wy) in [(y0, 1.0 - ty), (y1, ty)] {
            for (xx, wx) in [(x0, 1.0 - tx), (x1, tx)] {
                let weight = wx * wy;
                let texel = self.texel(xx, yy);
                visibility += weight * f64::from(texel.cosine_visibility);
                bent += DVec3::new(
                    f64::from(texel.bent_normal[0]),
                    f64::from(texel.bent_normal[1]),
                    f64::from(texel.bent_normal[2]),
                ) * weight;
            }
        }
        SkySample {
            cosine_fraction: visibility,
            bent_normal: if bent.length_squared() > 1e-12 {
                bent.normalize()
            } else {
                DVec3::Z
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SkyMapError {
    pub positions: usize,
    pub cosine_visibility_bias: f64,
    pub cosine_visibility_mae: f64,
    pub cosine_visibility_rmse: f64,
    pub cosine_visibility_p95_error: f64,
    pub cosine_visibility_max_error: f64,
    pub bent_normal_mean_angle_degrees: f64,
    pub bent_normal_p95_angle_degrees: f64,
    pub bent_normal_max_angle_degrees: f64,
    pub steep_positions: usize,
    pub steep_cosine_visibility_mae: f64,
    pub steep_cosine_visibility_p95_error: f64,
    pub steep_bent_normal_mean_angle_degrees: f64,
}

/// Compares preintegrated sky taps with direct hemisphere tracing at deterministic positions
/// away from texel centres. The truth uses the caller-selected sample count, so convergence of
/// directional quadrature can be measured separately from spatial interpolation.
pub fn measure_sky_map(
    grid: &HeightGrid,
    cache: &SkyMap,
    positions: usize,
    direct_sample_count: usize,
) -> SkyMapError {
    measure_sky_map_with_truth_offset(
        grid,
        cache,
        positions,
        direct_sample_count,
        cache.surface_offset_m,
    )
}

/// Measures cache reconstruction against direct rays using an independently chosen receiver bias.
/// Production needs this distinction: cache-bake bias and shading-time bias are part of the
/// interface contract, not an implementation detail that can silently drift apart.
pub fn measure_sky_map_with_truth_offset(
    grid: &HeightGrid,
    cache: &SkyMap,
    positions: usize,
    direct_sample_count: usize,
    truth_surface_offset_m: f64,
) -> SkyMapError {
    let samples = hemisphere_samples(direct_sample_count);
    let mut signed_errors = Vec::with_capacity(positions);
    let mut absolute_errors = Vec::with_capacity(positions);
    let mut bent_angles = Vec::with_capacity(positions);
    let mut steep_indices = Vec::new();
    for i in 0..positions {
        let rx = lattice(i, 0.7548776662);
        let ry = lattice(i, 0.5698402909);
        let x = grid.spacing() * (8.0 + rx * (grid.cells() - 16) as f64);
        let y = grid.spacing() * (8.0 + ry * (grid.cells() - 16) as f64);
        let position = DVec3::new(x, y, grid.sample(x, y));
        let normal = grid.normal(x, y);
        let direct = direct_bent_visibility(
            grid,
            position,
            normal,
            &samples,
            truth_surface_offset_m,
            false,
        );
        let cached = cache.sample(x, y);
        let error = cached.cosine_fraction - direct.cosine_fraction;
        signed_errors.push(error);
        absolute_errors.push(error.abs());
        bent_angles.push(
            direct
                .bent_normal
                .angle_between(cached.bent_normal)
                .to_degrees(),
        );
        if normal.z < 0.8 {
            steep_indices.push(i);
        }
    }
    let mean_signed = signed_errors.iter().sum::<f64>() / signed_errors.len().max(1) as f64;
    let mae = absolute_errors.iter().sum::<f64>() / absolute_errors.len().max(1) as f64;
    let rmse = (absolute_errors.iter().map(|e| e * e).sum::<f64>()
        / absolute_errors.len().max(1) as f64)
        .sqrt();
    let mut sorted_absolute_errors = absolute_errors.clone();
    sorted_absolute_errors.sort_by(f64::total_cmp);
    let mut sorted_bent_angles = bent_angles.clone();
    sorted_bent_angles.sort_by(f64::total_cmp);
    let percentile = |sorted: &[f64], q: f64| {
        if sorted.is_empty() {
            0.0
        } else {
            sorted[((sorted.len() - 1) as f64 * q).round() as usize]
        }
    };
    let steep_errors = steep_indices
        .iter()
        .map(|&i| absolute_errors[i])
        .collect::<Vec<_>>();
    let mut sorted_steep_errors = steep_errors.clone();
    sorted_steep_errors.sort_by(f64::total_cmp);
    let steep_angles = steep_indices
        .iter()
        .map(|&i| bent_angles[i])
        .collect::<Vec<_>>();
    SkyMapError {
        positions,
        cosine_visibility_bias: mean_signed,
        cosine_visibility_mae: mae,
        cosine_visibility_rmse: rmse,
        cosine_visibility_p95_error: percentile(&sorted_absolute_errors, 0.95),
        cosine_visibility_max_error: sorted_absolute_errors.last().copied().unwrap_or(0.0),
        bent_normal_mean_angle_degrees: bent_angles.iter().sum::<f64>()
            / bent_angles.len().max(1) as f64,
        bent_normal_p95_angle_degrees: percentile(&sorted_bent_angles, 0.95),
        bent_normal_max_angle_degrees: sorted_bent_angles.last().copied().unwrap_or(0.0),
        steep_positions: steep_indices.len(),
        steep_cosine_visibility_mae: steep_errors.iter().sum::<f64>()
            / steep_errors.len().max(1) as f64,
        steep_cosine_visibility_p95_error: percentile(&sorted_steep_errors, 0.95),
        steep_bent_normal_mean_angle_degrees: steep_angles.iter().sum::<f64>()
            / steep_angles.len().max(1) as f64,
    }
}

/// Cosine-visibility and bent-normal integration using any binary visibility oracle.
pub fn integrate_cached_visibility(
    normal: DVec3,
    samples: &[HemisphereSample],
    mut visible: impl FnMut(DVec3) -> bool,
) -> BentVisibility {
    let mut visible_cosine = 0.0;
    let mut total_cosine = 0.0;
    let mut visible_directions = 0usize;
    let mut bent = DVec3::ZERO;
    let mut used = 0usize;
    for sample in samples {
        let cosine = sample.direction.z.max(0.0);
        if cosine <= 0.0 {
            continue;
        }
        let direction = orient_to_normal(sample.direction, normal);
        used += 1;
        total_cosine += cosine * sample.solid_angle;
        if visible(direction) {
            visible_directions += 1;
            visible_cosine += cosine * sample.solid_angle;
            bent += direction * (cosine * sample.solid_angle);
        }
    }
    BentVisibility {
        cosine_fraction: if total_cosine > 0.0 {
            visible_cosine / total_cosine
        } else {
            0.0
        },
        directional_fraction: if used > 0 {
            visible_directions as f64 / used as f64
        } else {
            0.0
        },
        bent_normal: if bent.length_squared() > 1e-18 {
            bent.normalize()
        } else {
            normal.normalize()
        },
        sample_count: used,
    }
}

/// Numeric agreement of a horizon cache with direct binary visibility.
#[derive(Clone, Copy, Debug, Default)]
pub struct HorizonError {
    pub rays: usize,
    pub false_lit: usize,
    pub false_shadowed: usize,
    pub exact: usize,
    pub visibility_mae: f64,
    /// False-lit errors whose true occluder is closer than 500 m. These are primarily a
    /// local-detail/screen-space-occlusion concern rather than a distant-horizon concern.
    pub false_lit_within_500m: usize,
    /// False-lit errors whose true occluder is at least 500 m but closer than 2 km away.
    pub false_lit_500m_to_2km: usize,
    /// False-lit errors whose true occluder is at least 2 km away. These are the errors the
    /// distant horizon cache itself must control or refine.
    pub false_lit_at_or_beyond_2km: usize,
    pub cosine_fraction_mae: f64,
    pub cosine_fraction_rmse: f64,
    pub bent_normal_mean_angle_degrees: f64,
    pub bent_normal_max_angle_degrees: f64,
}

impl HorizonError {
    pub fn false_lit_rate(self) -> f64 {
        self.false_lit as f64 / self.rays.max(1) as f64
    }

    pub fn false_shadow_rate(self) -> f64 {
        self.false_shadowed as f64 / self.rays.max(1) as f64
    }
}

/// Compares direct rays and hemispherical integrals at deterministic positions. The continuous
/// positions almost never land on cache texel centres, so spatial interpolation is part of the
/// measured end-to-end error. Direct rays use the same surface-normal receiver offset as the
/// shading path; consequently this is an end-to-end shading-error benchmark, not a decomposition
/// of cache texel error independent of receiver bias.
pub fn benchmark_horizon_cache(
    grid: &HeightGrid,
    cache: &HorizonMap,
    positions: usize,
    directions_per_position: usize,
) -> HorizonError {
    let samples = hemisphere_samples(directions_per_position);
    let mut out = HorizonError::default();
    let mut cosine_errors = Vec::with_capacity(positions);
    let mut bent_angles = Vec::with_capacity(positions);

    for i in 0..positions {
        // Low-discrepancy deterministic positions, offset from grid vertices.
        let rx = lattice(i, 0.7548776662);
        let ry = lattice(i, 0.5698402909);
        let x = grid.spacing() * (8.0 + rx * (grid.cells() - 16) as f64);
        let y = grid.spacing() * (8.0 + ry * (grid.cells() - 16) as f64);
        let z = grid.sample(x, y);
        let p = DVec3::new(x, y, z);
        let n = grid.normal(x, y);
        let direct = direct_bent_visibility(grid, p, n, &samples, 0.05, false);
        let origin = p + n * 0.05;
        let cached =
            integrate_cached_visibility(n, &samples, |direction| cache.visible(origin, direction));
        cosine_errors.push(direct.cosine_fraction - cached.cosine_fraction);
        bent_angles.push(
            direct
                .bent_normal
                .angle_between(cached.bent_normal)
                .to_degrees(),
        );
        for sample in &samples {
            if sample.direction.z <= 0.0 {
                continue;
            }
            let direction = orient_to_normal(sample.direction, n);
            let truth_hit =
                grid.trace_hierarchical_persistent(origin, direction, 0.0, f64::INFINITY);
            let truth = truth_hit.is_none();
            let predicted = cache.visible(origin, direction);
            out.rays += 1;
            match (truth, predicted) {
                (true, true) | (false, false) => out.exact += 1,
                (false, true) => {
                    out.false_lit += 1;
                    let distance = truth_hit.map(|hit| hit.distance).unwrap_or(0.0);
                    if distance < 500.0 {
                        out.false_lit_within_500m += 1;
                    } else if distance < 2_000.0 {
                        out.false_lit_500m_to_2km += 1;
                    } else {
                        out.false_lit_at_or_beyond_2km += 1;
                    }
                }
                (true, false) => out.false_shadowed += 1,
            }
            out.visibility_mae += if truth == predicted { 0.0 } else { 1.0 };
        }
    }
    out.visibility_mae /= out.rays.max(1) as f64;
    out.cosine_fraction_mae =
        cosine_errors.iter().map(|e| e.abs()).sum::<f64>() / cosine_errors.len().max(1) as f64;
    out.cosine_fraction_rmse = (cosine_errors.iter().map(|e| e * e).sum::<f64>()
        / cosine_errors.len().max(1) as f64)
        .sqrt();
    out.bent_normal_mean_angle_degrees =
        bent_angles.iter().sum::<f64>() / bent_angles.len().max(1) as f64;
    out.bent_normal_max_angle_degrees = bent_angles.iter().copied().fold(0.0, f64::max);
    out
}

fn lattice(index: usize, alpha: f64) -> f64 {
    (index as f64 * alpha).fract()
}

const HORIZON_MAGIC_V1: &[u8; 8] = b"HFTZ001\0";
const HORIZON_MAGIC_V2: &[u8; 8] = b"HFTZ002\0";

/// Writes a horizon-cache artifact. This is experiment data, not a production page format.
pub fn save_horizon_cache(
    path: impl AsRef<std::path::Path>,
    cache: &HorizonMap,
) -> std::io::Result<()> {
    let distance_bytes = match &cache.distance_codes {
        Some(codes) if codes.len() == cache.angles.len() => Some(codes.as_slice()),
        Some(_) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "horizon distance metadata length does not match angle count",
            ));
        }
        None => None,
    };
    let version2 = distance_bytes.is_some();
    let payload_len = cache.angles.len() * if version2 { 5 } else { 4 };
    let mut bytes = Vec::with_capacity(8 + 6 * 8 + payload_len);
    bytes.extend_from_slice(if version2 {
        HORIZON_MAGIC_V2
    } else {
        HORIZON_MAGIC_V1
    });
    for value in [
        cache.width as u64,
        cache.stride_cells as u64,
        cache.azimuths as u64,
        cache.spacing_m.to_bits(),
        cache.bake_step_m.to_bits(),
        cache.max_distance_m.to_bits(),
    ] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for angle in &cache.angles {
        bytes.extend_from_slice(&angle.to_le_bytes());
    }
    if let Some(codes) = distance_bytes {
        bytes.extend_from_slice(codes);
    }
    if let Some(parent) = path.as_ref().parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, bytes)
}

/// Loads and validates a horizon-cache artifact.
pub fn load_horizon_cache(path: impl AsRef<std::path::Path>) -> std::io::Result<HorizonMap> {
    let invalid = |message: String| std::io::Error::new(std::io::ErrorKind::InvalidData, message);
    let bytes = std::fs::read(path.as_ref())?;
    let header = 8 + 6 * 8;
    if bytes.len() < header {
        return Err(invalid(format!(
            "{}: not a horizon cache",
            path.as_ref().display()
        )));
    }
    let version2 = if &bytes[..8] == HORIZON_MAGIC_V1 {
        false
    } else if &bytes[..8] == HORIZON_MAGIC_V2 {
        true
    } else {
        return Err(invalid(format!(
            "{}: not a horizon cache",
            path.as_ref().display()
        )));
    };
    let number = |index: usize| -> u64 {
        let start = 8 + index * 8;
        u64::from_le_bytes(
            bytes[start..start + 8]
                .try_into()
                .expect("checked horizon header width"),
        )
    };
    let width = usize::try_from(number(0)).map_err(|_| invalid("horizon width overflow".into()))?;
    let stride_cells =
        usize::try_from(number(1)).map_err(|_| invalid("horizon stride overflow".into()))?;
    let azimuths =
        usize::try_from(number(2)).map_err(|_| invalid("horizon azimuth overflow".into()))?;
    let spacing_m = f64::from_bits(number(3));
    let bake_step_m = f64::from_bits(number(4));
    let max_distance_m = f64::from_bits(number(5));
    let count = width
        .checked_mul(width)
        .and_then(|v| v.checked_mul(azimuths))
        .ok_or_else(|| invalid("horizon texel count overflow".into()))?;
    let angle_bytes = count
        .checked_mul(4)
        .ok_or_else(|| invalid("horizon byte count overflow".into()))?;
    let expected = header + angle_bytes + if version2 { count } else { 0 };
    if bytes.len() != expected {
        return Err(invalid(format!(
            "horizon cache has {} bytes, expected {}",
            bytes.len(),
            expected
        )));
    }
    let mut angles = Vec::with_capacity(count);
    for word in bytes[header..header + angle_bytes].as_chunks::<4>().0 {
        let angle = f32::from_le_bytes(*word);
        if !angle.is_finite()
            || angle < -std::f32::consts::FRAC_PI_2
            || angle > std::f32::consts::FRAC_PI_2
        {
            return Err(invalid("horizon cache contains an impossible angle".into()));
        }
        angles.push(angle);
    }
    let distance_codes = version2.then(|| bytes[header + angle_bytes..].to_vec());
    Ok(HorizonMap {
        width,
        stride_cells,
        azimuths,
        spacing_m,
        bake_step_m,
        max_distance_m,
        angles,
        distance_codes,
    })
}

const SKY_MAGIC: &[u8; 8] = b"HFSK001\0";

/// Writes a preintegrated sky-cache artifact. This is experiment data, not a production page format.
pub fn save_sky_cache(path: impl AsRef<std::path::Path>, cache: &SkyMap) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(8 + 5 * 8 + cache.texels.len() * 16);
    bytes.extend_from_slice(SKY_MAGIC);
    for value in [
        cache.width as u64,
        cache.stride_cells as u64,
        cache.sample_count as u64,
        cache.spacing_m.to_bits(),
        cache.surface_offset_m.to_bits(),
    ] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for texel in &cache.texels {
        bytes.extend_from_slice(&texel.cosine_visibility.to_le_bytes());
        for component in texel.bent_normal {
            bytes.extend_from_slice(&component.to_le_bytes());
        }
    }
    if let Some(parent) = path.as_ref().parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, bytes)
}

/// Loads and validates a preintegrated sky-cache artifact.
pub fn load_sky_cache(path: impl AsRef<std::path::Path>) -> std::io::Result<SkyMap> {
    let invalid = |message: String| std::io::Error::new(std::io::ErrorKind::InvalidData, message);
    let bytes = std::fs::read(path.as_ref())?;
    let header = 8 + 5 * 8;
    if bytes.len() < header || &bytes[..8] != SKY_MAGIC {
        return Err(invalid(format!(
            "{}: not a preintegrated sky cache",
            path.as_ref().display()
        )));
    }
    let number = |index: usize| -> u64 {
        let start = 8 + index * 8;
        u64::from_le_bytes(
            bytes[start..start + 8]
                .try_into()
                .expect("checked sky header width"),
        )
    };
    let width = usize::try_from(number(0)).map_err(|_| invalid("sky width overflow".into()))?;
    let stride_cells =
        usize::try_from(number(1)).map_err(|_| invalid("sky stride overflow".into()))?;
    let sample_count =
        usize::try_from(number(2)).map_err(|_| invalid("sky sample count overflow".into()))?;
    let spacing_m = f64::from_bits(number(3));
    let surface_offset_m = f64::from_bits(number(4));
    let count = width
        .checked_mul(width)
        .ok_or_else(|| invalid("sky texel count overflow".into()))?;
    if bytes.len() != header + count * 16 {
        return Err(invalid(format!(
            "sky cache has {} bytes, expected {}",
            bytes.len(),
            header + count * 16
        )));
    }
    if width < 2
        || stride_cells == 0
        || sample_count < 8
        || !spacing_m.is_finite()
        || spacing_m <= 0.0
        || !surface_offset_m.is_finite()
        || surface_offset_m < 0.0
    {
        return Err(invalid("sky cache metadata is invalid".into()));
    }
    let mut texels = Vec::with_capacity(count);
    for word in bytes[header..].as_chunks::<16>().0 {
        let cosine_visibility =
            f32::from_le_bytes(word[0..4].try_into().expect("checked sky visibility width"));
        let bent_normal = [
            f32::from_le_bytes(word[4..8].try_into().expect("checked sky bent width")),
            f32::from_le_bytes(word[8..12].try_into().expect("checked sky bent width")),
            f32::from_le_bytes(word[12..16].try_into().expect("checked sky bent width")),
        ];
        let length_sq = bent_normal
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>();
        if !cosine_visibility.is_finite()
            || !(0.0..=1.0).contains(&cosine_visibility)
            || !bent_normal.iter().all(|v| v.is_finite())
            || !(0.5..=1.5).contains(&length_sq)
        {
            return Err(invalid(
                "sky cache contains invalid visibility or bent-normal data".into(),
            ));
        }
        texels.push(SkyTexel {
            cosine_visibility,
            bent_normal,
        });
    }
    Ok(SkyMap {
        width,
        stride_cells,
        spacing_m,
        sample_count,
        surface_offset_m,
        texels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heightfield::HeightGrid;

    #[test]
    fn hemisphere_weights_cover_the_hemisphere() {
        let samples = hemisphere_samples(64);
        let sum: f64 = samples.iter().map(|s| s.solid_angle).sum();
        assert!((sum - std::f64::consts::TAU).abs() < 1e-12);
        assert!(
            samples
                .iter()
                .all(|s| s.direction.z > 0.0 && (s.direction.length() - 1.0).abs() < 1e-12)
        );
    }

    #[test]
    fn flat_ground_has_open_sky() {
        let grid = HeightGrid::new(9, 1.0, vec![0.0; 81]).unwrap();
        let samples = hemisphere_samples(32);
        let p = DVec3::new(4.0, 4.0, 0.0);
        let visibility = direct_bent_visibility(&grid, p, DVec3::Z, &samples, 0.05, false);
        assert!(visibility.cosine_fraction > 0.99, "{visibility:?}");
        assert!(visibility.bent_normal.z > 0.99, "{visibility:?}");
    }

    #[test]
    fn horizon_lookup_wraps_azimuth_and_quantization_is_stable() {
        let width = 3;
        let azimuths = 4;
        let mut angles = vec![0.0f32; width * width * azimuths];
        for i in 0..(width * width) {
            for az in 0..azimuths {
                angles[i * azimuths + az] = az as f32 * 0.1;
            }
        }
        let cache = HorizonMap {
            width,
            stride_cells: 1,
            azimuths,
            spacing_m: 10.0,
            bake_step_m: 0.0,
            max_distance_m: 100.0,
            angles,
            distance_codes: None,
        };
        for azimuth in [-7.3, -0.2, 0.4, 3.9, 12.1] {
            let a = cache.horizon_angle(11.0, 12.0, azimuth);
            let b = cache.horizon_angle(11.0, 12.0, azimuth + std::f64::consts::TAU);
            assert!((a - b).abs() < 1e-9, "azimuth {azimuth}: {a} versus {b}");
        }
        let quantized = cache.quantized8();
        assert!(quantized.angles.iter().all(|angle| angle.is_finite()));
        for angle in cache.angles.iter().zip(&quantized.angles) {
            assert!(
                *angle.1 >= *angle.0 - 1e-7,
                "quantization must not lower the horizon"
            );
            assert!(
                (f64::from(*angle.1) - f64::from(*angle.0)).abs()
                    <= std::f64::consts::PI / 254.0 + 1e-7
            );
        }
        assert_eq!(
            HorizonMap::decode_angle8(HorizonMap::quantize_angle8(0.0)),
            0.0
        );
    }

    #[test]
    fn distance_quantization_is_an_upper_bound() {
        for distance in [0.1, 1.0, 10.0, 100.0, 500.0, 2_000.0, 24_999.0, 25_000.0] {
            let code = HorizonMap::encode_distance8(distance, 25_000.0);
            let decoded =
                HorizonMap::decode_distance8(code, 25_000.0).expect("valid distance code");
            assert!(
                f64::from(decoded) + 1e-6 >= distance,
                "distance {distance}: code {code}, decoded {decoded}"
            );
            assert!(
                f64::from(decoded) - distance <= 25_000.0 / 254.0 + 1e-6,
                "distance {distance}: decoded {decoded}"
            );
        }
        assert_eq!(HorizonMap::encode_distance8(0.0, 25_000.0), 0);
        assert_eq!(HorizonMap::decode_distance8(0, 25_000.0), None);
        assert_eq!(HorizonMap::decode_distance8(255, 25_000.0), None);
    }

    #[test]
    fn preintegrated_flat_sky_cache_is_open_and_interpolates() {
        let grid = HeightGrid::new(9, 1.0, vec![0.0; 81]).unwrap();
        let cache = SkyMap::bake(&grid, 2, 16, 0.05);
        assert_eq!(cache.width, 5);
        let centre = cache.sample(2.7, 3.1);
        assert!(centre.cosine_fraction > 0.99, "{centre:?}");
        assert!(centre.bent_normal.z > 0.99, "{centre:?}");
    }
}
