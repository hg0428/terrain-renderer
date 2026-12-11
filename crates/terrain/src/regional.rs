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

    /// The input raster's attribution and provenance.
    pub fn source(&self) -> &str {
        &self.source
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
        let taps = [
            (i, j, (1.0 - dx) * (1.0 - dy)),
            (next_i, j, dx * (1.0 - dy)),
            (i, next_j, (1.0 - dx) * dy),
            (next_i, next_j, dx * dy),
        ];
        let delta = taps
            .iter()
            .filter_map(|&(x, y, weight)| {
                let height = f64::from(self.samples[y * self.width + x]);
                height.is_finite().then_some((height - base) * weight)
            })
            .sum::<f64>();
        let horizontal = (lon - west).min(east - lon) * lat.cos();
        let vertical = (lat - south).min(north - lat);
        let t = (horizontal.min(vertical) * radius / feather_metres).clamp(0.0, 1.0);
        base + delta * t * t * (3.0 - 2.0 * t)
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
