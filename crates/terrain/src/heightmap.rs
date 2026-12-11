//! Equirectangular elevation maps: the simulator's `planet export --gray16` output, or a
//! synthetic one for tests.
//!
//! Convention (from the simulator's exporter): longitude -180..180 left to right, latitude
//! 90..-90 top to bottom, sampled at pixel centres. Body-fixed frame: +z north, +x through
//! longitude 0, +y through longitude 90° E.

use std::path::Path;

use glam::DVec3;

/// Elevation in metres relative to sea level, on an equirectangular grid.
pub struct Heightmap {
    /// Number of longitude samples, across a full turn.
    pub width: u32,
    /// Number of latitude samples, from north to south.
    pub height: u32,
    data: Vec<f32>,
    /// Lower bound of the source elevation range, in metres.
    pub min: f32,
    /// Upper bound of the source elevation range, in metres.
    pub max: f32,
    /// Where the data came from, for labelling outputs.
    pub source: String,
}

#[derive(serde::Deserialize)]
struct Sidecar {
    min: f64,
    max: f64,
    projection: String,
    unit: String,
}

impl Heightmap {
    /// Loads a 16-bit grayscale PNG and its `.json` sidecar (same stem), as written by
    /// `planet export --gray16`.
    pub fn load(png: &Path) -> Result<Self, String> {
        let sidecar_path = png.with_extension("json");
        let sidecar: Sidecar = serde_json::from_str(
            &std::fs::read_to_string(&sidecar_path)
                .map_err(|e| format!("reading {}: {e}", sidecar_path.display()))?,
        )
        .map_err(|e| format!("parsing {}: {e}", sidecar_path.display()))?;
        if sidecar.projection != "equirectangular" || sidecar.unit != "m" {
            return Err(format!(
                "{}: expected an equirectangular map in metres, got {} in {}",
                sidecar_path.display(),
                sidecar.projection,
                sidecar.unit
            ));
        }
        let img = image::open(png)
            .map_err(|e| format!("reading {}: {e}", png.display()))?
            .into_luma16();
        let (width, height) = img.dimensions();
        if height == 0 || height.checked_mul(2) != Some(width) {
            return Err(format!(
                "{}: expected a 2:1 map, got {width}x{height}",
                png.display()
            ));
        }
        let span = sidecar.max - sidecar.min;
        if !span.is_finite()
            || span < 0.0
            || !(sidecar.min as f32).is_finite()
            || !(sidecar.max as f32).is_finite()
        {
            return Err(format!(
                "{}: invalid elevation range",
                sidecar_path.display()
            ));
        }
        let data: Vec<f32> = img
            .into_raw()
            .into_iter()
            .map(|p| (sidecar.min + (p as f64 / 65535.0) * span) as f32)
            .collect();
        Ok(Self {
            width,
            height,
            data,
            min: sidecar.min as f32,
            max: sidecar.max as f32,
            source: png.display().to_string(),
        })
    }

    /// A deterministic synthetic planet (continents, ridges, ocean basins) for tests and
    /// for running without simulator data. Pure function of the grid size.
    pub fn synthetic(width: u32) -> Self {
        let height = width / 2;
        let mut data = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                let dir = pixel_direction(x, y, width, height);
                data.push(synthetic_elevation(dir) as f32);
            }
        }
        let (min, max) = data
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        Self {
            width,
            height,
            data,
            min,
            max,
            source: format!("synthetic {width}x{height}"),
        }
    }

    /// Bilinear elevation (metres) in the direction `dir` (need not be normalized).
    pub fn sample(&self, dir: DVec3) -> f64 {
        let d = dir.normalize();
        let lat = d.z.clamp(-1.0, 1.0).asin();
        let lon = d.y.atan2(d.x);
        let (w, h) = (self.width as f64, self.height as f64);
        let fx = (lon + std::f64::consts::PI) / std::f64::consts::TAU * w - 0.5;
        let fy = (std::f64::consts::FRAC_PI_2 - lat) / std::f64::consts::PI * h - 0.5;
        let x0 = fx.floor();
        let y0 = fy.floor();
        let tx = fx - x0;
        let ty = fy - y0;
        let px = |x: f64| ((x as i64).rem_euclid(self.width as i64)) as u32;
        let py = |y: f64| (y.max(0.0) as u32).min(self.height - 1);
        let at = |x: u32, y: u32| self.data[y as usize * self.width as usize + x as usize] as f64;
        let (xa, xb) = (px(x0), px(x0 + 1.0));
        let (ya, yb) = (py(y0), py(y0 + 1.0));
        let top = at(xa, ya) * (1.0 - tx) + at(xb, ya) * tx;
        let bottom = at(xa, yb) * (1.0 - tx) + at(xb, yb) * tx;
        top * (1.0 - ty) + bottom * ty
    }
}

/// Unit direction of a pixel centre.
pub fn pixel_direction(x: u32, y: u32, width: u32, height: u32) -> DVec3 {
    let lon = -std::f64::consts::PI + (x as f64 + 0.5) * std::f64::consts::TAU / width as f64;
    let lat = std::f64::consts::FRAC_PI_2 - (y as f64 + 0.5) * std::f64::consts::PI / height as f64;
    lat_lon_to_dir(lat, lon)
}

/// Unit vector for latitude/longitude in radians.
pub fn lat_lon_to_dir(lat: f64, lon: f64) -> DVec3 {
    DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin())
}

/// Smooth, deterministic test terrain: a few continents plus ridges. Metres.
fn synthetic_elevation(d: DVec3) -> f64 {
    let lobes = [
        (DVec3::new(0.8, 0.3, 0.5), 0.55, 3200.0),
        (DVec3::new(-0.6, 0.7, -0.2), 0.45, 2800.0),
        (DVec3::new(0.1, -0.9, 0.3), 0.40, 2500.0),
        (DVec3::new(-0.3, -0.2, -0.9), 0.35, 2000.0),
    ];
    let mut e = -3800.0;
    for (c, width, amp) in lobes {
        let t = (d.dot(c.normalize()) - (1.0 - width)) / width;
        e += amp * 2.0 * t.clamp(0.0, 1.0).powf(0.7);
    }
    let ridge =
        (1.0 - ((d.x * 7.0 + d.y * 3.0).sin() * (d.z * 5.0 - d.x * 2.0).cos()).abs()).powi(4);
    e + ridge * 1500.0 + (d.x * 23.0).sin() * (d.y * 19.0).cos() * (d.z * 17.0).sin() * 400.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_centres_round_trip_through_sample() {
        let hm = Heightmap::synthetic(64);
        for (x, y) in [(0, 0), (10, 5), (63, 31), (32, 16)] {
            let v = hm.sample(pixel_direction(x, y, 64, 32));
            let stored = hm.data[(y * 64 + x) as usize] as f64;
            assert!((v - stored).abs() < 1e-3, "({x},{y}): {v} vs {stored}");
        }
    }

    #[test]
    fn longitude_wraps_without_a_seam() {
        let hm = Heightmap::synthetic(128);
        let west = hm.sample(lat_lon_to_dir(0.3, std::f64::consts::PI - 1e-9));
        let east = hm.sample(lat_lon_to_dir(0.3, -std::f64::consts::PI + 1e-9));
        assert!((west - east).abs() < 1e-3);
    }
}
