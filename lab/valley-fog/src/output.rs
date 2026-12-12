//! Image output and comparison metrics for the experiment.

use std::path::Path;

use glam::Vec3;
use shaders::color::tonemap::{Operator, srgb_encode};

/// Writes linear RGB radiance (nits) as a tone-mapped PNG. Exposure multiplies radiance before
/// the AgX display transform, matching the renderer's colour contract.
pub fn write_png(path: &Path, pixels: &[Vec3], width: u32, height: u32, exposure: f32) -> std::io::Result<()> {
    if pixels.len() != (width * height) as usize {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "pixel count does not match dimensions"));
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut bytes = Vec::with_capacity((width * height * 3) as usize);
    for &p in pixels {
        let mapped = srgb_encode(Operator::Agx.apply(p * exposure));
        bytes.push((mapped.x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        bytes.push((mapped.y.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        bytes.push((mapped.z.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
    }
    image::save_buffer(path, &bytes, width, height, image::ColorType::Rgb8).map_err(std::io::Error::other)
}

/// Error statistics in exposure-scaled linear units. The relative denominator has an absolute
/// floor so optically black sky/shadow pixels do not turn one machine-ulp difference into a huge
/// relative error. This is the same honest absolute+relative hybrid style used by the sky tests.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct ErrorStats {
    /// Mean per-pixel worst-channel relative error.
    pub mean: f64,
    /// 95th-percentile per-pixel worst-channel relative error.
    pub p95: f64,
    /// Maximum per-pixel worst-channel relative error.
    pub max: f64,
    /// Mean absolute exposure-scaled channel error.
    pub mean_absolute: f64,
    /// Number of compared pixels.
    pub pixels: usize,
}

/// Compares two equal-sized linear-radiance images.
pub fn compare_images(reference: &[Vec3], test: &[Vec3], exposure: f32) -> ErrorStats {
    assert_eq!(reference.len(), test.len());
    let mut errors = Vec::with_capacity(reference.len());
    let mut abs_sum = 0.0;
    for (&r, &t) in reference.iter().zip(test) {
        let dr = (t.x - r.x).abs() * exposure;
        let dg = (t.y - r.y).abs() * exposure;
        let db = (t.z - r.z).abs() * exposure;
        let d = dr.max(dg).max(db);
        let scale = (r.x.abs().max(r.y.abs()).max(r.z.abs()) * exposure).max(2e-4);
        errors.push((d / scale) as f64);
        abs_sum += d as f64;
    }
    errors.sort_by(f64::total_cmp);
    let mean = errors.iter().sum::<f64>() / errors.len().max(1) as f64;
    let p95 = if errors.is_empty() { 0.0 } else { errors[((errors.len() - 1) * 95) / 100] };
    let max = errors.last().copied().unwrap_or(0.0);
    ErrorStats { mean, p95, max, mean_absolute: abs_sum / errors.len().max(1) as f64, pixels: errors.len() }
}
