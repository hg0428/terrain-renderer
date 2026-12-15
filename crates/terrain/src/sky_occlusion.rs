//! Preintegrated regional sky visibility and bent-normal occlusion for terrain.
//!
//! Computes cosine-weighted hemisphere sky visibility and the octahedral-encoded
//! bent normal (centroid of unoccluded sky in local ENU) by marching 16 azimuths
//! across a regional elevation raster with Earth-curvature correction. Packed into
//! RGBA8 texels for a ~0.02 ms/frame GPU tap in `terrain_fs`.

use std::f64::consts::{FRAC_PI_2, TAU};
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;

#[cfg(feature = "heightmap")]
use crate::regional::RegionalHeightmap;

// Bump the version when bake semantics change: v03 starts the march near the surface
// (posting-scaled) rather than at a 40 m floor, so caches baked before canyon-scale
// occlusion existed must not be reused.
const MAGIC: [u8; 8] = *b"SKYOCC03";
const AZIMUTHS: usize = 16;

/// Preintegrated regional sky visibility and bent-normal map centered on an alpine anchor.
///
/// Each texel packs `(oct_bent_x, oct_bent_y, sky_visibility, enclosure)` as RGBA8 (`u32` LE),
/// where `(oct_bent_x, oct_bent_y)` is the octahedral-encoded unit bent normal in local ENU
/// `(east, north, up)`, `sky_visibility` is the cosine-weighted unoccluded sky fraction in
/// `[0, 1]`, and `enclosure = 1 - sky_visibility`.
#[derive(Clone, Debug)]
pub struct SkyOcclusionMap {
    width: u32,
    height: u32,
    half_extent_m: f32,
    texels: Vec<u32>,
}

impl SkyOcclusionMap {
    /// Width of the map in texels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height of the map in texels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Metric half-extent in east and north from the alpine region origin.
    pub fn half_extent_m(&self) -> f32 {
        self.half_extent_m
    }

    /// Packs the header and texels into GPU storage buffer words:
    /// `[width, height, half_extent_m.to_bits(), 0, texels...]`.
    pub fn to_gpu_words(&self) -> Vec<u32> {
        let mut words = Vec::with_capacity(4 + self.texels.len());
        words.push(self.width);
        words.push(self.height);
        words.push(self.half_extent_m.to_bits());
        words.push(0);
        words.extend_from_slice(&self.texels);
        words
    }

    /// Neutral 1×1 fallback buffer words (disables sky occlusion in the shader).
    pub(crate) fn disabled_gpu_words() -> [u32; 4] {
        [1, 1, 0.0f32.to_bits(), 0]
    }

    /// Saves the preintegrated map to a compact binary cache file.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = fs::File::create(path)?;
        file.write_all(&MAGIC)?;
        file.write_all(&self.width.to_le_bytes())?;
        file.write_all(&self.height.to_le_bytes())?;
        file.write_all(&self.half_extent_m.to_le_bytes())?;
        file.write_all(bytemuck::cast_slice(&self.texels))?;
        Ok(())
    }

    /// Loads a previously cached map from disk.
    pub fn load(path: &Path) -> io::Result<Self> {
        let mut file = fs::File::open(path)?;
        let mut header = [0u8; 20];
        file.read_exact(&mut header)?;
        if header[0..8] != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid sky occlusion cache header",
            ));
        }
        let width = u32::from_le_bytes(header[8..12].try_into().unwrap());
        let height = u32::from_le_bytes(header[12..16].try_into().unwrap());
        let half_extent_m = f32::from_le_bytes(header[16..20].try_into().unwrap());
        if width < 2 || height < 2 || !half_extent_m.is_finite() || half_extent_m <= 0.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid sky occlusion dimensions",
            ));
        }
        let count = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "dimension overflow"))?;
        let mut texels = vec![0u32; count];
        file.read_exact(bytemuck::cast_slice_mut(&mut texels))?;
        Ok(Self {
            width,
            height,
            half_extent_m,
            texels,
        })
    }

    /// Computes sky visibility and bent normals from any metric height function `height_at(east_m, north_m)`.
    pub fn bake_from_fn<F>(
        resolution: u32,
        half_extent_m: f32,
        radius_m: f64,
        max_distance_m: f64,
        min_start_m: f64,
        height_at: F,
    ) -> Self
    where
        F: Fn(f64, f64) -> f64 + Sync,
    {
        let res = resolution.max(2) as usize;
        let half = f64::from(half_extent_m);
        let step_m = (2.0 * half) / (res - 1) as f64;

        // Precompute azimuth unit directions and exponential march distances.
        let dirs: [(f64, f64); AZIMUTHS] = std::array::from_fn(|k| {
            let phi = (k as f64) * TAU / (AZIMUTHS as f64);
            (phi.cos(), phi.sin())
        });
        let mut dists = Vec::new();
        // The first sample sits just beyond one texel so the texel's own surface slope is not
        // double-counted, and never closer than the source DEM can honestly resolve
        // (`min_start_m`, typically twice the DEM posting). Canyon-scale enclosure a few metres
        // from the surface is exactly what fine-posting bakes exist to capture.
        let mut d = (step_m * 1.1).max(min_start_m);
        while d <= max_distance_m {
            dists.push(d);
            d *= 1.18;
        }

        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(res);
        let rows_per_chunk = res.div_ceil(threads);
        let mut texels = vec![0u32; res * res];

        std::thread::scope(|s| {
            for (chunk_idx, chunk) in texels.chunks_mut(rows_per_chunk * res).enumerate() {
                let y_start = chunk_idx * rows_per_chunk;
                let height_ref = &height_at;
                let dists_ref = &dists;
                s.spawn(move || {
                    for (local_y, row) in chunk.chunks_mut(res).enumerate() {
                        let iy = y_start + local_y;
                        let north_m = -half + (iy as f64) * step_m;
                        for (ix, out) in row.iter_mut().enumerate() {
                            let east_m = -half + (ix as f64) * step_m;
                            let h0 = height_ref(east_m, north_m);
                            let dh_e = (height_ref(east_m + step_m, north_m)
                                - height_ref(east_m - step_m, north_m))
                                / (2.0 * step_m);
                            let dh_n = (height_ref(east_m, north_m + step_m)
                                - height_ref(east_m, north_m - step_m))
                                / (2.0 * step_m);
                            *out = integrate_texel(
                                east_m, north_m, h0, dh_e, dh_n, radius_m, &dirs, dists_ref, height_ref,
                            );
                        }
                    }
                });
            }
        });

        Self {
            width: res as u32,
            height: res as u32,
            half_extent_m,
            texels,
        }
    }

    /// Bakes a sky-occlusion map from a loaded [`RegionalHeightmap`] centered at `(origin_lat_deg, origin_lon_deg)`.
    #[cfg(feature = "heightmap")]
    pub fn bake_from_regional(
        dem: &RegionalHeightmap,
        origin_lat_deg: f64,
        origin_lon_deg: f64,
        radius_m: f64,
        half_extent_m: f32,
        resolution: u32,
    ) -> Self {
        let lat0 = origin_lat_deg.to_radians();
        let lon0 = origin_lon_deg.to_radians();
        let cos_lat0 = lat0.cos().max(1e-4);
        let inv_r = 1.0 / radius_m;
        // Samples closer than about two DEM postings alias the raster rather than the terrain;
        // beyond four half-extents the source carries no data in crop-scale bakes, and in
        // regional bakes the remaining horizon contribution is negligible.
        let posting_m = metric_posting_m(dem, radius_m);
        let min_start_m = (posting_m * 2.0).max(1.0);
        let max_distance_m = 18_000.0_f64.min(f64::from(half_extent_m) * 4.0).max(2_000.0);
        Self::bake_from_fn(
            resolution,
            half_extent_m,
            radius_m,
            max_distance_m,
            min_start_m,
            |east_m, north_m| {
                let lat = (lat0 + north_m * inv_r).clamp(-FRAC_PI_2 + 1e-6, FRAC_PI_2 - 1e-6);
                let lon = lon0 + east_m * inv_r / cos_lat0;
                let (slat, clat) = lat.sin_cos();
                let (slon, clon) = lon.sin_cos();
                let dir = glam::DVec3::new(clat * clon, clat * slon, slat);
                dem.composite(dir, 500.0, radius_m, 0.0)
            },
        )
    }

    /// Loads a cached map if present and matching `(resolution, half_extent_m)`, otherwise
    /// bakes from `dem_path` and caches it. `None` parameters derive from the DEM itself:
    /// the extent covers the raster with a small margin and the texel size is 2.5 postings,
    /// so the bake always samples at the data's information content — canyon-scale occlusion
    /// appears exactly when the source raster resolves it, and coarse regional rasters keep
    /// their coarse efficient bakes.
    #[cfg(feature = "heightmap")]
    pub fn load_or_bake_from_f32(
        dem_path: &Path,
        cache_path: &Path,
        origin_lat_deg: f64,
        origin_lon_deg: f64,
        radius_m: f64,
        half_extent_m: Option<f32>,
        resolution: Option<u32>,
    ) -> io::Result<Self> {
        let dem = RegionalHeightmap::load(dem_path)?;
        let (derived_extent, derived_resolution) = derive_bake_params(&dem, radius_m);
        let half_extent_m = half_extent_m.unwrap_or(derived_extent);
        let resolution = resolution.unwrap_or(derived_resolution);
        if let Ok(cached) = Self::load(cache_path)
            && cached.width == resolution
            && cached.height == resolution
            && (cached.half_extent_m - half_extent_m).abs() < 1e-3
        {
            return Ok(cached);
        }
        let map = Self::bake_from_regional(
            &dem,
            origin_lat_deg,
            origin_lon_deg,
            radius_m,
            half_extent_m,
            resolution,
        );
        let _ = map.save(cache_path);
        Ok(map)
    }
}

/// Mean metric DEM posting in metres: longitude degrees scale with cos(latitude), latitude
/// degrees do not. The max of the two axes is the honesty floor for march sampling.
#[cfg(feature = "heightmap")]
fn metric_posting_m(dem: &RegionalHeightmap, radius_m: f64) -> f64 {
    let [west, south, east, north] = dem.bounds_degrees();
    let (width, height, _) = dem.grid();
    let mid_lat = ((south + north) * 0.5).to_radians();
    let lon_m = ((east - west) / width as f64).abs().to_radians() * radius_m * mid_lat.cos().max(1e-4);
    let lat_m = ((north - south) / height as f64).abs().to_radians() * radius_m;
    lon_m.max(lat_m)
}

/// Derives bake extent and resolution from the DEM coverage and posting: the map covers the
/// raster with a 10% margin, and texels span 2.5 postings so every texel carries information
/// the source actually resolves. Resolution is clamped to `[256, 1024]` texels.
#[cfg(feature = "heightmap")]
fn derive_bake_params(dem: &RegionalHeightmap, radius_m: f64) -> (f32, u32) {
    let [west, south, east, north] = dem.bounds_degrees();
    let mid_lat = ((south + north) * 0.5).to_radians();
    let east_m = (east - west).to_radians() * radius_m * mid_lat.cos().max(1e-4);
    let north_m = (north - south).to_radians() * radius_m;
    let half_extent = (east_m.max(north_m) * 0.5 * 1.1) as f32;
    let posting_m = metric_posting_m(dem, radius_m);
    let texel_m = posting_m * 2.5;
    let resolution = ((2.0 * f64::from(half_extent)) / texel_m).ceil() as u32;
    (half_extent.max(500.0), resolution.clamp(256, 1024))
}

fn integrate_texel<F: Fn(f64, f64) -> f64>(
    east_m: f64,
    north_m: f64,
    h0: f64,
    dh_e: f64,
    dh_n: f64,
    radius_m: f64,
    dirs: &[(f64, f64); AZIMUTHS],
    dists: &[f64],
    height_at: &F,
) -> u32 {
    let inv_2r = 0.5 / radius_m;
    // Local terrain unit surface normal in ENU: slopes facing into a tall opposite ridge weight
    // that azimuth more strongly than slopes facing away, without double-counting self-occlusion.
    let dh_e_c = dh_e.clamp(-1.2, 1.2);
    let dh_n_c = dh_n.clamp(-1.2, 1.2);
    let n_len = (dh_e_c * dh_e_c + dh_n_c * dh_n_c + 1.0).sqrt();
    let nx_s = -dh_e_c / n_len;
    let ny_s = -dh_n_c / n_len;
    let nz_s = 1.0 / n_len;

    let mut sky_vis_sum = 0.0;
    let mut weight_sum = 0.0;
    let mut bx = 0.0;
    let mut by = 0.0;
    let mut bz = 0.0;

    for &(dx, dy) in dirs {
        let mut max_slope = 0.0_f64;
        for &d in dists {
            let h = height_at(east_m + dx * d, north_m + dy * d);
            // Account for planetary curvature drop along the tangent ray.
            let dh = (h - h0) - (d * d) * inv_2r;
            let slope = dh / d;
            if slope > max_slope {
                max_slope = slope;
            }
        }
        let alpha = max_slope.atan().clamp(0.0, FRAC_PI_2);
        let cos_a = alpha.cos();
        let sin_a = alpha.sin();
        // Azimuthal weight from the local surface normal's upper hemisphere.
        let az_w = (nz_s * 0.65 + (dx * nx_s + dy * ny_s) * 0.55).max(0.08);
        sky_vis_sum += cos_a * cos_a * az_w;
        weight_sum += az_w;
        // Exact hemisphere centroid integral along azimuth phi with horizon angle alpha.
        let horiz_w = 0.5 * (FRAC_PI_2 - alpha) - 0.5 * sin_a * cos_a;
        bx += dx * horiz_w;
        by += dy * horiz_w;
        bz += (1.0 - sin_a * sin_a * sin_a) / 3.0;
    }

    let sky_vis = (sky_vis_sum / weight_sum.max(1e-9)).clamp(0.0, 1.0);
    let len = (bx * bx + by * by + bz * bz).sqrt().max(1e-9);
    let nx = (bx / len) as f32;
    let ny = (by / len) as f32;
    let nz = (bz / len) as f32;
    let (ox, oy) = encode_octahedral(nx, ny, nz);
    pack_rgba8(
        (ox * 0.5 + 0.5).clamp(0.0, 1.0),
        (oy * 0.5 + 0.5).clamp(0.0, 1.0),
        sky_vis as f32,
        (1.0 - sky_vis) as f32,
    )
}

fn encode_octahedral(x: f32, y: f32, z: f32) -> (f32, f32) {
    let inv_l1 = 1.0 / (x.abs() + y.abs() + z.abs()).max(1e-9);
    let mut ox = x * inv_l1;
    let mut oy = y * inv_l1;
    if z < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let tx = (1.0 - oy.abs()) * sx;
        let ty = (1.0 - ox.abs()) * sy;
        ox = tx;
        oy = ty;
    }
    (ox, oy)
}

fn pack_rgba8(r: f32, g: f32, b: f32, a: f32) -> u32 {
    let rb = (r * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
    let gb = (g * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
    let bb = (b * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
    let ab = (a * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
    rb | (gb << 8) | (bb << 16) | (ab << 24)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Verifies a flat plane yields full sky visibility and an upward bent normal.
    #[test]
    fn flat_terrain_has_full_sky_visibility_and_vertical_bent_normal() {
        let map = SkyOcclusionMap::bake_from_fn(8, 1000.0, 6_371_000.0, 2000.0, 1.0, |_, _| 1000.0);
        let center = map.texels[4 * 8 + 4];
        let ox = ((center & 0xff) as f32 / 255.0) * 2.0 - 1.0;
        let oy = (((center >> 8) & 0xff) as f32 / 255.0) * 2.0 - 1.0;
        let vis = ((center >> 16) & 0xff) as f32 / 255.0;
        assert!(vis > 0.99, "expected ~1.0 sky vis on flat plane, got {vis}");
        assert!(ox.abs() < 0.02 && oy.abs() < 0.02, "expected vertical bent normal, got ({ox}, {oy})");
    }

    // Verifies a tall eastern mountain wall reduces sky visibility and bends the normal westward.
    #[test]
    fn eastern_wall_reduces_sky_visibility_and_bends_normal_west() {
        let map = SkyOcclusionMap::bake_from_fn(8, 1000.0, 6_371_000.0, 4000.0, 1.0, |east, _| {
            if east > 450.0 { 3000.0 } else { 1000.0 }
        });
        let center = map.texels[4 * 8 + 4];
        let ox = ((center & 0xff) as f32 / 255.0) * 2.0 - 1.0;
        let vis = ((center >> 16) & 0xff) as f32 / 255.0;
        assert!(vis < 0.85, "expected occluded sky vis near tall wall, got {vis}");
        assert!(ox < -0.1, "expected bent normal to tilt west (ox < 0), got {ox}");
    }
}
