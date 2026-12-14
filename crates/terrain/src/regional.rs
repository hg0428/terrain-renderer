//! Georeferenced height overlays for the offline elevation cooker.

use std::f64::consts::{FRAC_PI_2, PI, SQRT_2};
use std::fs;
use std::io::{self, Read};
use std::path::Path;

use glam::DVec3;
use lod::TileKey;
use serde::Deserialize;

use crate::asset::invalid;

#[derive(Deserialize)]
struct Metadata {
    version: u32,
    coordinate_system: String,
    units: String,
    width: usize,
    height: usize,
    bounds: [f64; 4],
    source: String,
}

/// A north-up geographic raster with metres of elevation at each pixel center.
pub struct RegionalHeightmap {
    width: usize,
    height: usize,
    bounds: [f64; 4],
    samples: Vec<f32>,
    source: String,
}

impl RegionalHeightmap {
    /// Reads a little-endian float32 raster and its JSON sidecar. NaNs mark missing data.
    pub fn load(path: &Path) -> io::Result<Self> {
        let sidecar = fs::File::open(path.with_extension("json"))?;
        let metadata: Metadata =
            serde_json::from_reader(io::BufReader::new(sidecar)).map_err(io::Error::other)?;
        let [west, south, east, north] = metadata.bounds;
        if metadata.version != 1
            || metadata.coordinate_system != "EPSG:4326"
            || metadata.units != "m"
            || metadata.width < 2
            || metadata.height < 2
            || !(-180.0..east).contains(&west)
            || east > 180.0
            || !(-90.0..north).contains(&south)
            || north > 90.0
            || metadata.source.trim().is_empty()
        {
            return Err(invalid("invalid regional raster metadata"));
        }
        let count = metadata
            .width
            .checked_mul(metadata.height)
            .and_then(|count| count.checked_mul(4).map(|bytes| (count, bytes)))
            .ok_or_else(|| invalid("regional raster dimensions overflow"))?;
        let mut file = fs::File::open(path)?;
        if file.metadata()?.len() != count.1 as u64 {
            return Err(invalid(
                "regional raster length differs from its dimensions",
            ));
        }
        let mut samples: Vec<f32> = Vec::new();
        samples
            .try_reserve_exact(count.0)
            .map_err(io::Error::other)?;
        samples.resize(count.0, 0.0);
        file.read_exact(bytemuck::cast_slice_mut(&mut samples))?;
        #[cfg(target_endian = "big")]
        for sample in &mut samples {
            *sample = f32::from_bits(sample.to_bits().swap_bytes());
        }
        if samples.iter().any(|sample| sample.is_infinite())
            || !samples.iter().any(|sample| sample.is_finite())
        {
            return Err(invalid(
                "regional raster must contain elevations and may use NaN for gaps",
            ));
        }
        Ok(Self {
            width: metadata.width,
            height: metadata.height,
            bounds: metadata.bounds.map(f64::to_radians),
            samples,
            source: metadata.source,
        })
    }

    /// A raster held in memory: `width * height` row-major samples, north row first, with
    /// outer bounds `[west, south, east, north]` in degrees. Used to refine and validate
    /// rasters that are derived rather than read.
    pub fn from_samples(width: usize, height: usize, bounds_degrees: [f64; 4], samples: Vec<f32>, source: String) -> io::Result<Self> {
        let [west, south, east, north] = bounds_degrees;
        if width < 2 || height < 2 || samples.len() != width * height || !(west < east && south < north) {
            return Err(invalid("invalid in-memory regional raster"));
        }
        Ok(Self { width, height, bounds: bounds_degrees.map(f64::to_radians), samples, source })
    }

    /// Width, height and the row-major samples, north row first.
    pub fn grid(&self) -> (usize, usize, &[f32]) {
        (self.width, self.height, &self.samples)
    }

    /// The input raster's attribution and provenance.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Pixel spacing `[longitude, latitude]` in degrees.
    pub fn pixel_degrees(&self) -> [f64; 2] {
        let [west, south, east, north] = self.bounds_degrees();
        [(east - west) / self.width as f64, (north - south) / self.height as f64]
    }

    /// Outer EPSG:4326 bounds as `[west, south, east, north]` in degrees.
    pub fn bounds_degrees(&self) -> [f64; 4] {
        self.bounds.map(f64::to_degrees)
    }

    /// Composites this raster over `base` at a unit direction. Missing sample weight
    /// goes to the base. Inside the border, the overlay fades in over `feather_metres`
    /// measured on a sphere of the given radius.
    pub fn composite(&self, direction: DVec3, base: f64, radius: f64, feather_metres: f64) -> f64 {
        let [west, south, east, north] = self.bounds;
        // The sign of Z yields a cheap rejection before either inverse trigonometric
        // function. Latitudes and elevations are sampled on the same sphere as the mesh.
        if direction.z < south.sin() || direction.z > north.sin() {
            return base;
        }
        let (lon, lat) = lon_lat(direction);
        if !(west..=east).contains(&lon) {
            return base;
        }
        let delta = match self.bicubic_height(lon, lat) {
            Some(height) => height - base,
            None => self
                .taps(lon, lat)
                .iter()
                .filter_map(|&(x, y, weight)| {
                    let height = f64::from(self.samples[y * self.width + x]);
                    height.is_finite().then_some((height - base) * weight)
                })
                .sum::<f64>(),
        };
        let horizontal = (lon - west).min(east - lon) * lat.cos();
        let vertical = (lat - south).min(north - lat);
        let t = (horizontal.min(vertical) * radius / feather_metres).clamp(0.0, 1.0);
        base + delta * t * t * (3.0 - 2.0 * t)
    }

    // The simulation source must have full survey coverage. Compositing over
    // a fallback here would turn gaps or off-map samples into artificial cliffs.
    /// C1 Catmull-Rom bicubic height in metres, or None outside the raster or over missing
    /// data. Border stencils are clamped; small rasters or NaN stencils fall back to bilinear.
    /// Supply a unit direction in body axes.
    pub fn survey_height(&self, direction: DVec3) -> Option<f64> {
        let (lon, lat) = lon_lat(direction);
        self.survey_height_radians(lon, lat)
    }

    /// Survey height at EPSG:4326 longitude/latitude in degrees. This is the same continuous
    /// reconstruction used by [`Self::composite`], shared so simulators cannot drift from the
    /// cooked terrain datum.
    pub fn survey_height_lon_lat(&self, lon_degrees: f64, lat_degrees: f64) -> Option<f64> {
        self.survey_height_radians(lon_degrees.to_radians(), lat_degrees.to_radians())
    }

    fn survey_height_radians(&self, lon: f64, lat: f64) -> Option<f64> {
        let [w, s, e, n] = self.bounds;
        if !(w..=e).contains(&lon) || !(s..=n).contains(&lat) {
            return None;
        }
        if let Some(z) = self.bicubic_height(lon, lat) {
            return Some(z);
        }
        let mut z = 0.;
        for (x, y, weight) in self.taps(lon, lat) {
            if weight > 0. {
                z += f64::from(self.samples[y * self.width + x]) * weight;
            }
        }
        z.is_finite().then_some(z)
    }

    fn bicubic_height(&self, lon: f64, lat: f64) -> Option<f64> {
        if self.width < 4 || self.height < 4 {
            return None;
        }
        let [west, south, east, north] = self.bounds;
        let x = (((lon - west) / (east - west)) * self.width as f64 - 0.5)
            .clamp(0.0, (self.width - 1) as f64);
        let y = (((north - lat) / (north - south)) * self.height as f64 - 0.5)
            .clamp(0.0, (self.height - 1) as f64);
        let i = x.floor() as isize;
        let j = y.floor() as isize;
        let fx = x - i as f64;
        let fy = y - j as f64;

        let catmull = |t: f64| -> [f64; 4] {
            let t2 = t * t;
            let t3 = t2 * t;
            [
                -0.5 * t + t2 - 0.5 * t3,
                1.0 - 2.5 * t2 + 1.5 * t3,
                0.5 * t + 2.0 * t2 - 1.5 * t3,
                -0.5 * t2 + 0.5 * t3,
            ]
        };
        let wx = catmull(fx);
        let wy = catmull(fy);
        let max_x = (self.width - 1) as isize;
        let max_y = (self.height - 1) as isize;

        let mut sum = 0.0;
        for (ky, &wy_k) in wy.iter().enumerate() {
            let sy = (j + ky as isize - 1).clamp(0, max_y) as usize;
            let row = sy * self.width;
            let mut row_sum = 0.0;
            for (kx, &wx_k) in wx.iter().enumerate() {
                let sx = (i + kx as isize - 1).clamp(0, max_x) as usize;
                let h = f64::from(self.samples[row + sx]);
                if !h.is_finite() {
                    return None;
                }
                row_sum += h * wx_k;
            }
            sum += row_sum * wy_k;
        }
        sum.is_finite().then_some(sum)
    }

    fn taps(&self, lon: f64, lat: f64) -> [(usize, usize, f64); 4] {
        let [west, south, east, north] = self.bounds;
        let x = (((lon - west) / (east - west)) * self.width as f64 - 0.5)
            .clamp(0.0, (self.width - 1) as f64);
        let y = (((north - lat) / (north - south)) * self.height as f64 - 0.5)
            .clamp(0.0, (self.height - 1) as f64);
        let i = x as usize;
        let j = y as usize;
        let dx = x - i as f64;
        let dy = y - j as f64;
        let next_i = (i + 1).min(self.width - 1);
        let next_j = (j + 1).min(self.height - 1);
        [
            (i, j, (1.0 - dx) * (1.0 - dy)),
            (next_i, j, dx * (1.0 - dy)),
            (i, next_j, (1.0 - dx) * dy),
            (next_i, next_j, dx * dy),
        ]
    }

    /// Conservative overlap used to refine the cube-sphere hierarchy near this raster.
    pub fn intersects(&self, key: TileKey) -> bool {
        let [west, south, east, north] = self.bounds;
        let center = key
            .sample(1, 1, 2)
            .expect("tile center fits the sample grid");
        let (lon, lat) = lon_lat(center);
        // Each warped axis has derivative <= pi/2. Normalizing the face plane
        // cannot stretch the path since its distance from the origin is >= 1.
        let angle = (FRAC_PI_2 * SQRT_2 / f64::from(1u32 << key.level())).min(PI);
        let azimuth = if (west..=east).contains(&lon) {
            1.0
        } else {
            (lon - west).cos().max((lon - east).cos())
        };
        let (a, cos_lat) = lat.sin_cos();
        let b = cos_lat * azimuth;
        let dot = |phi: f64| a * phi.sin() + b * phi.cos();
        let best = dot(south)
            .max(dot(north))
            .max(dot(a.atan2(b).clamp(south, north)));
        best + 8.0 * f64::EPSILON >= angle.cos()
    }
}

fn lon_lat(direction: DVec3) -> (f64, f64) {
    (
        direction.y.atan2(direction.x),
        direction.z.atan2(direction.x.hypot(direction.y)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use lod::CubeFace;

    fn sample_region() -> RegionalHeightmap {
        RegionalHeightmap {
            width: 2,
            height: 2,
            bounds: [-1.0_f64, -1.0, 1.0, 1.0].map(f64::to_radians),
            samples: vec![100.0, 200.0, 300.0, f32::NAN],
            source: "test raster".into(),
        }
    }

    #[test]
    fn raster_centers_orientation_and_missing_weight() {
        let map = sample_region();
        let direction = |lon: f64, lat: f64| {
            let (s, c) = lat.to_radians().sin_cos();
            let (u, v) = lon.to_radians().sin_cos();
            DVec3::new(c * v, c * u, s)
        };
        let sample = |lon, lat| map.composite(direction(lon, lat), 50.0, 6_371_000.0, 1000.0);
        assert!((sample(-0.5, 0.5) - 100.0).abs() < 1e-10);
        assert!((sample(0.5, 0.5) - 200.0).abs() < 1e-10);
        assert!((sample(-0.5, -0.5) - 300.0).abs() < 1e-10);
        assert!((sample(0.5, -0.5) - 50.0).abs() < 1e-10);
        assert_eq!(sample(0.0, 0.0), 162.5);
        assert!((sample(-1.0, 0.0) - 50.0).abs() < 1e-10);
        assert_eq!(sample(-2.0, 0.0), 50.0);
    }

    #[test]
    fn bicubic_interpolation_is_exact_on_samples_and_interior_planes() {
        let width = 6;
        let height = 6;
        let samples: Vec<f32> = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x + 2 * y) as f32))
            .collect();
        let map = RegionalHeightmap {
            width,
            height,
            bounds: [-1.0_f64, -1.0, 1.0, 1.0].map(f64::to_radians),
            samples,
            source: "bicubic test raster".into(),
        };
        let at_continuous = |x: f64, y: f64| {
            let lon = (-1.0 + (x + 0.5) / width as f64 * 2.0).to_radians();
            let lat = (1.0 - (y + 0.5) / height as f64 * 2.0).to_radians();
            map.bicubic_height(lon, lat).unwrap()
        };
        for y in 0..height {
            for x in 0..width {
                let expected = (x + 2 * y) as f64;
                assert!(
                    (at_continuous(x as f64, y as f64) - expected).abs() < 1e-10,
                    "sample {x},{y}"
                );
            }
        }
        for (x, y) in [(2.4, 3.7), (1.25, 2.75), (3.9, 1.1)] {
            assert!(
                (at_continuous(x, y) - (x + 2.0 * y)).abs() < 1e-10,
                "interior plane {x},{y}"
            );
        }
    }

    #[test]
    fn overlap_preserves_crop_on_tile_boundaries() {
        let map = sample_region();
        let mut keys = vec![TileKey::root(CubeFace::PosX)];
        for _ in 0..7 {
            keys = keys
                .into_iter()
                .flat_map(|key| key.children().unwrap())
                .filter(|&key| map.intersects(key))
                .collect();
        }
        let mut interior_samples = 0;
        for key in keys {
            for y in 0..=4 {
                for x in 0..=4 {
                    let (lon, lat) = lon_lat(key.sample(x, y, 4).unwrap());
                    if lon.abs() < 0.01 && lat.abs() < 0.01 {
                        interior_samples += 1;
                    }
                }
            }
        }
        assert!(interior_samples >= 16);
        assert!(!map.intersects(TileKey::root(CubeFace::NegX)));
    }
}
