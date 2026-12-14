//! Synthetic connected terrain used when a gate must isolate snow physics from DEM quality.

use crate::grid::{DEFAULT_RADIUS_M, GeoCrop, GeoFrame, GeoProjection, TerrainGrid};
use crate::noise::{fbm2, ridged2};

/// Builds an alpine validation terrain with a curved ridge, a rounded shoulder, a sheltered
/// hollow, steep limestone-like steps and broad undulations. It is deterministic and metric.
///
/// The terrain is intentionally not noise-only: the explicit landforms make wind reversal, lee
/// lips, sloughed steep faces and track softening interpretable rather than statistically vague.
pub fn alpine_validation_grid(
    width: usize,
    height: usize,
    spacing_m: f64,
    seed: u64,
) -> Result<TerrainGrid, String> {
    if width < 8 || height < 8 || !spacing_m.is_finite() || spacing_m <= 0.0 {
        return Err("synthetic alpine grid needs dimensions >= 8 and positive spacing".into());
    }
    let x0 = -0.5 * width as f64 * spacing_m;
    let y0 = -0.5 * height as f64 * spacing_m;
    let domain_w = width as f64 * spacing_m;
    let domain_h = height as f64 * spacing_m;
    let scale = domain_w.max(domain_h);
    let mut heights = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let px = x0 + (x as f64 + 0.5) * spacing_m;
            let py = y0 + (y as f64 + 0.5) * spacing_m;
            let u = px / scale;
            let v = py / scale;
            let crest_y = 0.10 * scale * (px / scale).sin() + 0.12 * px;
            let cross = py - crest_y;
            // Amplitudes scale up from small test domains but saturate at alpine values. This
            // avoids turning a 300 m microrelief validation tile into a physically meaningless
            // scale model while keeping a 4 km tile genuinely mountainous.
            let ridge_width = (0.19 * scale).clamp(120.0, 900.0);
            let crest_width = (0.040 * scale).clamp(36.0, 180.0);
            let ridge_amp = (0.16 * scale).clamp(80.0, 520.0);
            let crest_amp = (0.035 * scale).clamp(24.0, 140.0);
            let shoulder_amp = (0.075 * scale).clamp(38.0, 260.0);
            let hollow_amp = (0.060 * scale).clamp(30.0, 180.0);
            let ridge = ridge_amp * (-((cross / ridge_width).powi(2))).exp();
            let crest = crest_amp * (-((cross / crest_width).powi(2))).exp();
            let shoulder = shoulder_amp
                * (-(((px + 0.22 * scale) / (0.34 * scale).max(140.0)).powi(2)
                    + ((py + 0.18 * scale) / (0.29 * scale).max(120.0)).powi(2)))
                .exp();
            let hollow = -hollow_amp
                * (-(((cross - 0.25 * scale) / (0.14 * scale).clamp(80.0, 500.0)).powi(2))).exp()
                * (-((px / (0.48 * scale)).powi(2))).exp();
            // Two sharp height breaks form heightfield cliff bands. They are smooth over several
            // cells but steep enough at validation resolutions to shed snow.
            let wall_width_a = (0.012 * scale).clamp(4.0, 32.0);
            let wall_width_b = (0.016 * scale).clamp(6.0, 42.0);
            let wall_a = (0.025 * scale).clamp(14.0, 130.0)
                / (1.0 + (-(cross + 0.035 * scale) / wall_width_a).exp());
            let wall_b = -(0.018 * scale).clamp(10.0, 90.0)
                / (1.0 + (-(cross - 0.055 * scale) / wall_width_b).exp());
            let broad = fbm2(seed, u * 3.1 + 7.0, v * 3.1 - 2.0, 4, 2.02, 0.52) - 0.5;
            let detail = ridged2(seed ^ 0x71, u * 12.0, v * 12.0, 3, 2.1, 0.48) - 0.58;
            let wave = (cross / (0.028 * scale).max(28.0)).sin()
                * (0.002 * scale).clamp(0.35, 3.0)
                * (-((cross / (0.12 * scale).clamp(60.0, 480.0)).powi(2))).exp();
            heights.push(
                (1_850.0
                    + ridge
                    + crest
                    + shoulder
                    + hollow
                    + wall_a
                    + wall_b
                    + broad * (0.025 * scale).clamp(8.0, 80.0)
                    + detail * (0.008 * scale).clamp(2.0, 24.0)
                    + wave) as f32,
            );
        }
    }
    let projection =
        GeoProjection::new(DEFAULT_RADIUS_M, 11.655, 46.455).map_err(|err| err.to_string())?;
    let corners = [
        projection.inverse(x0, y0),
        projection.inverse(x0 + domain_w, y0),
        projection.inverse(x0, y0 + domain_h),
        projection.inverse(x0 + domain_w, y0 + domain_h),
    ];
    let west = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
    let east = corners
        .iter()
        .map(|c| c.0)
        .fold(f64::NEG_INFINITY, f64::max);
    let south = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
    let north = corners
        .iter()
        .map(|c| c.1)
        .fold(f64::NEG_INFINITY, f64::max);
    let crop = GeoCrop {
        west,
        south,
        east,
        north,
    }
    .validate()
    .map_err(|err| err.to_string())?;
    TerrainGrid::new(
        width,
        height,
        spacing_m,
        spacing_m,
        x0,
        y0,
        heights,
        Some(GeoFrame { projection, crop }),
    )
    .map_err(|err| err.to_string())
}

/// Builds a moderate, continuous piste slope for high-resolution track validation. The slope is
/// deliberately simpler than the alpine ridge terrain: track shape, burial and softening can be
/// inspected without being confounded by cliffs or avalanche convergences.
pub fn piste_validation_grid(
    width: usize,
    height: usize,
    spacing_m: f64,
    seed: u64,
) -> Result<TerrainGrid, String> {
    if width < 8 || height < 8 || !spacing_m.is_finite() || spacing_m <= 0.0 {
        return Err("piste grid needs dimensions >= 8 and positive spacing".into());
    }
    let x0 = -0.5 * width as f64 * spacing_m;
    let y0 = -0.5 * height as f64 * spacing_m;
    let mut heights = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let px = x0 + (x as f64 + 0.5) * spacing_m;
            let py = y0 + (y as f64 + 0.5) * spacing_m;
            let u = px / (width as f64 * spacing_m);
            let v = py / (height as f64 * spacing_m);
            // Mean downhill direction is eastward (positive x height gradient), with convex and
            // concave undulations strong enough to make tracks wander naturally.
            let rolling = fbm2(seed, u * 4.0 + 3.0, v * 4.0 - 8.0, 4, 2.0, 0.5) - 0.5;
            let side_undulation = (py / 170.0 + 0.35 * (px / 420.0).sin()).sin();
            heights.push((2_050.0 + 0.20 * px + 18.0 * rolling + 8.0 * side_undulation) as f32);
        }
    }
    let projection =
        GeoProjection::new(DEFAULT_RADIUS_M, 11.65, 46.45).map_err(|e| e.to_string())?;
    let domain_w = width as f64 * spacing_m;
    let domain_h = height as f64 * spacing_m;
    let corners = [
        projection.inverse(x0, y0),
        projection.inverse(x0 + domain_w, y0),
        projection.inverse(x0, y0 + domain_h),
        projection.inverse(x0 + domain_w, y0 + domain_h),
    ];
    let west = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
    let east = corners
        .iter()
        .map(|c| c.0)
        .fold(f64::NEG_INFINITY, f64::max);
    let south = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
    let north = corners
        .iter()
        .map(|c| c.1)
        .fold(f64::NEG_INFINITY, f64::max);
    TerrainGrid::new(
        width,
        height,
        spacing_m,
        spacing_m,
        x0,
        y0,
        heights,
        Some(GeoFrame {
            projection,
            crop: GeoCrop {
                west,
                south,
                east,
                north,
            }
            .validate()
            .map_err(|e| e.to_string())?,
        }),
    )
    .map_err(|e| e.to_string())
}

/// Builds a single straight east/west ridge for focused wind-reversal tests. The windward side is
/// smooth and the lee side contains a broad deposition hollow.
pub fn ridge_test_grid(width: usize, height: usize, spacing_m: f64) -> Result<TerrainGrid, String> {
    if width < 8 || height < 8 || spacing_m <= 0.0 {
        return Err("ridge test grid needs dimensions >= 8 and positive spacing".into());
    }
    let x0 = -0.5 * width as f64 * spacing_m;
    let y0 = -0.5 * height as f64 * spacing_m;
    let mut heights = Vec::with_capacity(width * height);
    for _y in 0..height {
        for x in 0..width {
            let px = x0 + (x as f64 + 0.5) * spacing_m;
            let ridge = 180.0 * (-((px / (0.16 * width as f64 * spacing_m)).powi(2))).exp();
            let crest = 45.0 * (-((px / (0.035 * width as f64 * spacing_m)).powi(2))).exp();
            heights.push((1_800.0 + ridge + crest) as f32);
        }
    }
    let projection =
        GeoProjection::new(DEFAULT_RADIUS_M, 11.65, 46.45).map_err(|e| e.to_string())?;
    let domain_w = width as f64 * spacing_m;
    let domain_h = height as f64 * spacing_m;
    let (west, south) = projection.inverse(x0, y0);
    let (east, north) = projection.inverse(x0 + domain_w, y0 + domain_h);
    TerrainGrid::new(
        width,
        height,
        spacing_m,
        spacing_m,
        x0,
        y0,
        heights,
        Some(GeoFrame {
            projection,
            crop: GeoCrop {
                west,
                south,
                east,
                north,
            }
            .validate()
            .map_err(|e| e.to_string())?,
        }),
    )
    .map_err(|e| e.to_string())
}
