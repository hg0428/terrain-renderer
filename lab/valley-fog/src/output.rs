//! Image output and comparison metrics for the experiment.

use std::path::Path;

use glam::Vec3;
use shaders::color::tonemap::{Operator, srgb_encode};

/// Writes linear RGB radiance (nits) as a tone-mapped PNG. Exposure multiplies radiance before
/// the AgX display transform, matching the renderer's colour contract.
pub fn write_png(
    path: &Path,
    pixels: &[Vec3],
    width: u32,
    height: u32,
    exposure: f32,
) -> std::io::Result<()> {
    if pixels.len() != (width * height) as usize {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "pixel count does not match dimensions",
        ));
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
    image::save_buffer(path, &bytes, width, height, image::ColorType::Rgb8)
        .map_err(std::io::Error::other)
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
    let errors = image_errors(reference, test, exposure);
    error_stats(errors, reference, test, exposure)
}

/// One high-error pixel diagnostic. Radiance values are linear nits before exposure.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct PixelError {
    /// x coordinate.
    pub x: u32,
    /// y coordinate.
    pub y: u32,
    /// Hybrid relative error used for the aggregate statistics.
    pub error: f64,
    /// Reference linear RGB.
    pub reference: [f32; 3],
    /// Test linear RGB.
    pub test: [f32; 3],
}

/// Per-pixel hybrid relative errors, in row-major order.
pub fn image_errors(reference: &[Vec3], test: &[Vec3], exposure: f32) -> Vec<f64> {
    assert_eq!(reference.len(), test.len());
    reference
        .iter()
        .zip(test)
        .map(|(&r, &t)| {
            let dr = (t.x - r.x).abs() * exposure;
            let dg = (t.y - r.y).abs() * exposure;
            let db = (t.z - r.z).abs() * exposure;
            let d = dr.max(dg).max(db);
            let scale = (r.x.abs().max(r.y.abs()).max(r.z.abs()) * exposure).max(2e-4);
            (d / scale) as f64
        })
        .collect()
}

/// Aggregate statistics for an error field.
pub fn error_stats(
    mut errors: Vec<f64>,
    reference: &[Vec3],
    test: &[Vec3],
    exposure: f32,
) -> ErrorStats {
    errors.sort_by(f64::total_cmp);
    let mean = errors.iter().sum::<f64>() / errors.len().max(1) as f64;
    let p95 = if errors.is_empty() {
        0.0
    } else {
        errors[((errors.len() - 1) * 95) / 100]
    };
    let max = errors.last().copied().unwrap_or(0.0);
    let abs_sum: f64 = reference
        .iter()
        .zip(test)
        .map(|(&r, &t)| {
            ((t.x - r.x)
                .abs()
                .max((t.y - r.y).abs())
                .max((t.z - r.z).abs())
                * exposure) as f64
        })
        .sum();
    ErrorStats {
        mean,
        p95,
        max,
        mean_absolute: abs_sum / errors.len().max(1) as f64,
        pixels: errors.len(),
    }
}

/// The highest-error pixels, useful because a single aggregate hides silhouette versus volume errors.
pub fn worst_pixels(
    reference: &[Vec3],
    test: &[Vec3],
    errors: &[f64],
    width: u32,
    count: usize,
) -> Vec<PixelError> {
    let mut order: Vec<usize> = (0..errors.len()).collect();
    order.sort_by(|&a, &b| errors[b].total_cmp(&errors[a]));
    order
        .into_iter()
        .take(count)
        .map(|i| PixelError {
            x: i as u32 % width,
            y: i as u32 / width,
            error: errors[i],
            reference: reference[i].to_array(),
            test: test[i].to_array(),
        })
        .collect()
}

/// Writes a reproducible relative-error heat map. Black is zero, blue/cyan/yellow/white span
/// 0..1 on a fourth-root scale so both small integration error and rare silhouette failures are visible.
pub fn write_error_png(
    path: &Path,
    errors: &[f64],
    width: u32,
    height: u32,
) -> std::io::Result<()> {
    if errors.len() != (width * height) as usize {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "error count does not match dimensions",
        ));
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut bytes = Vec::with_capacity((width * height * 3) as usize);
    for &e in errors {
        let t = (e.clamp(0.0, 1.0) as f32).sqrt().sqrt();
        let blue = (t * 2.0).min(1.0);
        let green = ((t - 0.25) * 2.0).clamp(0.0, 1.0);
        let red = ((t - 0.55) * 2.2).clamp(0.0, 1.0);
        // White-hot only near the top of the scale.
        let white = ((t - 0.82) * 5.5).clamp(0.0, 1.0);
        let r = red + white * (1.0 - red);
        let g = green * (1.0 - white * 0.25) + white * 0.25;
        let b = blue * (1.0 - red) + white * red;
        bytes.push((r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        bytes.push((g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        bytes.push((b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
    }
    image::save_buffer(path, &bytes, width, height, image::ColorType::Rgb8)
        .map_err(std::io::Error::other)
}

/// Error statistics over a selected subset. `keep` is indexed by pixel and typically separates
/// rays terminated by opaque terrain from rays that leave the demo heightfield.
pub fn error_stats_subset(
    errors: &[f64],
    reference: &[Vec3],
    test: &[Vec3],
    exposure: f32,
    keep: impl Fn(usize) -> bool,
) -> ErrorStats {
    let mut selected = Vec::new();
    let mut abs_sum = 0.0;
    let mut count = 0usize;
    for (i, &e) in errors.iter().enumerate() {
        if !keep(i) {
            continue;
        }
        selected.push(e);
        count += 1;
        let r = reference[i];
        let t = test[i];
        abs_sum += ((t.x - r.x)
            .abs()
            .max((t.y - r.y).abs())
            .max((t.z - r.z).abs())
            * exposure) as f64;
    }
    selected.sort_by(f64::total_cmp);
    let mean = selected.iter().sum::<f64>() / selected.len().max(1) as f64;
    let p95 = if selected.is_empty() {
        0.0
    } else {
        selected[((selected.len() - 1) * 95) / 100]
    };
    let max = selected.last().copied().unwrap_or(0.0);
    ErrorStats {
        mean,
        p95,
        max,
        mean_absolute: abs_sum / count.max(1) as f64,
        pixels: count,
    }
}
