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
            grid.trace_reference(origin, direction, 0.0, f64::INFINITY).is_some()
        } else {
            grid.occluded_hierarchical(origin, direction, 0.0, f64::INFINITY)
        };
        if !occluded {
            visible_directions += 1;
            visible_cosine += cosine * sample.solid_angle;
            bent += direction * (cosine * sample.solid_angle);
        }
    }
    BentVisibility {
        cosine_fraction: if total_cosine > 0.0 { visible_cosine / total_cosine } else { 0.0 },
        directional_fraction: if used > 0 { visible_directions as f64 / used as f64 } else { 0.0 },
        bent_normal: if bent.length_squared() > 1e-18 { bent.normalize() } else { normal.normalize() },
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
}

impl HorizonMap {
    /// Bakes horizon angles by dense horizontal sampling. This is deliberately described as a
    /// cache bake, not as the conservative tracer: angular/spatial errors are measured in
    /// `benchmark_horizon_cache`. Sun rays remain direct traces in the recommended integration.
    pub fn bake(grid: &HeightGrid, stride_cells: usize, azimuths: usize, max_distance_m: f64) -> Self {
        assert!(stride_cells > 0 && grid.cells() % stride_cells == 0);
        assert!(azimuths >= 4);
        let width = grid.cells() / stride_cells + 1;
        let spacing = grid.spacing() * stride_cells as f64;
        let step = grid.spacing() * 0.5;
        let mut angles = vec![0.0f32; width * width * azimuths];
        let threads = thread::available_parallelism().map(usize::from).unwrap_or(1).min(width);
        let row_block = width.div_ceil(threads.max(1));
        let texels_per_block = row_block * width * azimuths;
        let mut chunks: Vec<(usize, &mut [f32])> = angles
            .chunks_mut(texels_per_block)
            .enumerate()
            .collect();
        thread::scope(|scope| {
            for (block, chunk) in chunks.drain(..) {
                let grid = grid;
                scope.spawn(move || {
                    let first_row = block * row_block;
                    let last_row = (first_row + row_block).min(width);
                    for y in first_row..last_row {
                        let local_row = y - first_row;
                        for x in 0..width {
                            let px = x as f64 * spacing;
                            let py = y as f64 * spacing;
                            let z0 = grid.sample(px, py) + 0.05;
                            for az in 0..azimuths {
                                let angle = (az as f64 + 0.5) * std::f64::consts::TAU / azimuths as f64;
                                let dx = angle.cos();
                                let dy = angle.sin();
                                let mut horizon = -std::f64::consts::FRAC_PI_2;
                                let mut distance = step;
                                while distance <= max_distance_m {
                                    let sx = px + dx * distance;
                                    let sy = py + dy * distance;
                                    if sx < 0.0 || sy < 0.0 || sx > grid.side() || sy > grid.side() {
                                        break;
                                    }
                                    let rise = grid.sample(sx, sy) - z0;
                                    horizon = horizon.max(rise.atan2(distance));
                                    distance += step;
                                }
                                chunk[(local_row * width + x) * azimuths + az] = horizon as f32;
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
            bake_step_m: step,
            max_distance_m,
            angles,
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
        let az_scaled = (azimuth.rem_euclid(std::f64::consts::TAU)) * self.azimuths as f64 / std::f64::consts::TAU - 0.5;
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
        h00 * (1.0 - fx) * (1.0 - fy) + h10 * fx * (1.0 - fy) + h01 * (1.0 - fx) * fy + h11 * fx * fy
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
        self.angles.len() * size_of::<f32>()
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
        cosine_fraction: if total_cosine > 0.0 { visible_cosine / total_cosine } else { 0.0 },
        directional_fraction: if used > 0 { visible_directions as f64 / used as f64 } else { 0.0 },
        bent_normal: if bent.length_squared() > 1e-18 { bent.normalize() } else { normal.normalize() },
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

/// Compares direct rays and hemispherical integrals at deterministic positions. The positions
/// deliberately avoid cache texel centres so spatial interpolation is part of the measured
/// end-to-end error.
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
        // Low-discrepancy deterministic positions, offset from cache texels and grid vertices.
        let rx = lattice(i, 0.7548776662);
        let ry = lattice(i, 0.5698402909);
        let x = grid.spacing() * (8.0 + rx * (grid.cells() - 16) as f64);
        let y = grid.spacing() * (8.0 + ry * (grid.cells() - 16) as f64);
        let z = grid.sample(x, y);
        let p = DVec3::new(x, y, z);
        let n = grid.normal(x, y);
        let direct = direct_bent_visibility(grid, p, n, &samples, 0.05, false);
        let origin = p + n * 0.05;
        let cached = integrate_cached_visibility(n, &samples, |direction| cache.visible(origin, direction));
        cosine_errors.push(direct.cosine_fraction - cached.cosine_fraction);
        bent_angles.push(direct.bent_normal.angle_between(cached.bent_normal).to_degrees());
        for sample in &samples {
            if sample.direction.z <= 0.0 {
                continue;
            }
            let direction = orient_to_normal(sample.direction, n);
            let truth = !grid.occluded_hierarchical(origin, direction, 0.0, f64::INFINITY);
            let predicted = cache.visible(origin, direction);
            out.rays += 1;
            match (truth, predicted) {
                (true, true) | (false, false) => out.exact += 1,
                (false, true) => out.false_lit += 1,
                (true, false) => out.false_shadowed += 1,
            }
            out.visibility_mae += if truth == predicted { 0.0 } else { 1.0 };
        }
    }
    out.visibility_mae /= out.rays.max(1) as f64;
    out.cosine_fraction_mae = cosine_errors.iter().map(|e| e.abs()).sum::<f64>() / cosine_errors.len().max(1) as f64;
    out.cosine_fraction_rmse = (cosine_errors.iter().map(|e| e * e).sum::<f64>() / cosine_errors.len().max(1) as f64).sqrt();
    out.bent_normal_mean_angle_degrees = bent_angles.iter().sum::<f64>() / bent_angles.len().max(1) as f64;
    out.bent_normal_max_angle_degrees = bent_angles.iter().copied().fold(0.0, f64::max);
    out
}

fn lattice(index: usize, alpha: f64) -> f64 {
    (index as f64 * alpha).fract()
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
        assert!(samples.iter().all(|s| s.direction.z > 0.0 && (s.direction.length() - 1.0).abs() < 1e-12));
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
}

const HORIZON_MAGIC: &[u8; 8] = b"HFTZ001\0";

/// Writes a horizon-cache artifact. This is experiment data, not a production page format.
pub fn save_horizon_cache(path: impl AsRef<std::path::Path>, cache: &HorizonMap) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(8 + 6 * 8 + cache.angles.len() * 4);
    bytes.extend_from_slice(HORIZON_MAGIC);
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
    if bytes.len() < header || &bytes[..8] != HORIZON_MAGIC {
        return Err(invalid(format!("{}: not a horizon cache", path.as_ref().display())));
    }
    let number = |index: usize| -> u64 {
        let start = 8 + index * 8;
        u64::from_le_bytes(bytes[start..start + 8].try_into().expect("checked horizon header width"))
    };
    let width = usize::try_from(number(0)).map_err(|_| invalid("horizon width overflow".into()))?;
    let stride_cells = usize::try_from(number(1)).map_err(|_| invalid("horizon stride overflow".into()))?;
    let azimuths = usize::try_from(number(2)).map_err(|_| invalid("horizon azimuth overflow".into()))?;
    let spacing_m = f64::from_bits(number(3));
    let bake_step_m = f64::from_bits(number(4));
    let max_distance_m = f64::from_bits(number(5));
    let count = width.checked_mul(width).and_then(|v| v.checked_mul(azimuths)).ok_or_else(|| invalid("horizon texel count overflow".into()))?;
    if bytes.len() != header + count * 4 {
        return Err(invalid(format!("horizon cache has {} bytes, expected {}", bytes.len(), header + count * 4)));
    }
    let mut angles = Vec::with_capacity(count);
    for word in bytes[header..].chunks_exact(4) {
        let angle = f32::from_le_bytes(word.try_into().expect("checked horizon word width"));
        if !angle.is_finite() || angle < -std::f32::consts::FRAC_PI_2 || angle > std::f32::consts::FRAC_PI_2 {
            return Err(invalid("horizon cache contains an impossible angle".into()));
        }
        angles.push(angle);
    }
    Ok(HorizonMap { width, stride_cells, azimuths, spacing_m, bake_step_m, max_distance_m, angles })
}
