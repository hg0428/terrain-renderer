//! Terrain drivers for the coarse cook, built once per domain.
//!
//! Cells are exact `block x block` aggregates of a source EPSG:4326 raster, so a coarse cell is the
//! area mean of what lies inside it and never a re-sample of coarser terrain. Every driver is
//! computed from heights alone, so the same code runs on surveyed and procedural terrain.

use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::parallel_rows;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// A float32 EPSG:4326 raster with the regional JSON sidecar (row 0 north, pixel-is-area).
pub struct Raster {
    /// Columns.
    pub width: usize,
    /// Rows.
    pub height: usize,
    /// `[west, south, east, north]` in degrees.
    pub bounds: [f64; 4],
    /// Row-major samples, row 0 at the north edge. NaN marks missing data.
    pub samples: Vec<f32>,
    /// Attribution string from the sidecar.
    pub source: String,
}

#[derive(Deserialize)]
struct Sidecar {
    width: usize,
    height: usize,
    bounds: [f64; 4],
    #[serde(default)]
    source: String,
}

impl Raster {
    /// Reads `<name>.f32` and its `<name>.json` sidecar.
    pub fn load(path: &Path) -> io::Result<Self> {
        let meta: Sidecar = serde_json::from_slice(&std::fs::read(path.with_extension("json"))?)
            .map_err(io::Error::other)?;
        let bytes = std::fs::read(path)?;
        if bytes.len() != meta.width * meta.height * 4 {
            return Err(invalid("raster length differs from its sidecar dimensions"));
        }
        let samples = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        Ok(Self {
            width: meta.width,
            height: meta.height,
            bounds: meta.bounds,
            samples,
            source: meta.source,
        })
    }

    fn pixel_deg(&self) -> (f64, f64) {
        let [w, s, e, n] = self.bounds;
        ((e - w) / self.width as f64, (n - s) / self.height as f64)
    }
}

/// The lon/lat cell grid of a cook domain. Rows run south to north.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CellGrid {
    /// Western edge, degrees.
    pub west: f64,
    /// Southern edge, degrees.
    pub south: f64,
    /// Cell width, degrees of longitude.
    pub step_lon: f64,
    /// Cell height, degrees of latitude.
    pub step_lat: f64,
    /// Cells along longitude.
    pub width: usize,
    /// Cells along latitude.
    pub height: usize,
    /// Body radius the metric sizes use, metres.
    pub radius_m: f64,
}

impl CellGrid {
    /// Number of cells.
    pub fn len(&self) -> usize {
        self.width * self.height
    }

    /// Whether the grid is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Centre longitude and latitude of a cell, degrees.
    pub fn centre(&self, x: usize, y: usize) -> (f64, f64) {
        (
            self.west + (x as f64 + 0.5) * self.step_lon,
            self.south + (y as f64 + 0.5) * self.step_lat,
        )
    }

    /// Metric cell size at row `y`: (east-west, north-south) metres.
    pub fn cell_m(&self, y: usize) -> (f64, f64) {
        let lat = self.centre(0, y).1.to_radians();
        (
            self.radius_m * lat.cos() * self.step_lon.to_radians(),
            self.radius_m * self.step_lat.to_radians(),
        )
    }
}

/// Sub-grid slope calibration against a finer raster over their overlap.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceCalibration {
    /// Reference attribution.
    pub source: String,
    /// Reference pixel size, metres (geometric mean of the two axes).
    pub pixel_m: f64,
    /// Hurst exponent of the reference from its one- and two-pixel gradient variance.
    pub hurst: f64,
    /// Cells fully covered by the reference.
    pub cells: usize,
    /// Sum of within-cell gradient variance from the reference over that from the source.
    pub variance_ratio: f64,
    /// Measured area fraction of reference pixels steeper than the holding angle in those cells.
    pub measured_steep_fraction: f64,
    /// The same fraction predicted from source statistics scaled by `variance_ratio` only, i.e.
    /// at the reference pixel scale. The check on the Gaussian sub-grid model.
    pub predicted_steep_fraction: f64,
}

/// Settings for terrain preparation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerrainOptions {
    /// Source pixels per cell along each axis.
    pub block: usize,
    /// Requested `[west, south, east, north]`; snapped outward to the source pixel grid and
    /// clipped to the raster.
    pub crop: [f64; 4],
    /// Body radius, metres.
    pub radius_m: f64,
    /// Horizontal scale at which snow holding is judged, metres. The fine simulator's cells are
    /// 2 m and its stability angle is set at that scale, so the sub-grid slope spread is carried
    /// down to this length.
    pub holding_scale_m: f64,
    /// Snow-holding angle at the holding scale, degrees.
    pub holding_angle_deg: f64,
    /// Farthest horizon search, metres.
    pub horizon_reach_m: f64,
    /// Upwind search length for the shelter index, metres (Winstral et al. 2002).
    pub shelter_reach_m: f64,
}

/// Azimuth sectors for horizons and the shelter index.
pub const SECTORS: usize = 16;

/// Terrain drivers per cell.
pub struct Terrain {
    /// Cell grid.
    pub grid: CellGrid,
    /// Area-mean elevation, metres. NaN where the source has no data.
    pub height_m: Vec<f32>,
    /// Mean surface gradient (east, north), dimensionless.
    pub gradient: Vec<[f32; 2]>,
    /// Sub-grid gradient variance about the mean at the holding scale (sum of both components).
    pub gradient_variance: Vec<f32>,
    /// Area fraction steeper than the holding angle at the holding scale.
    pub steep_fraction: Vec<f32>,
    /// Horizon elevation angle per sector (sector 0 = north, clockwise), radians, >= 0.
    pub horizon: Vec<[f32; SECTORS]>,
    /// Isotropic sky view factor of the tilted cell surface.
    pub sky_view: Vec<f32>,
    /// Winstral upwind shelter index per *from* sector, radians; positive is sheltered.
    pub shelter: Vec<[f32; SECTORS]>,
    /// Cell index of the steepest-descent neighbour, or the cell itself at a pit or edge.
    pub receiver: Vec<u32>,
    /// Cells ordered from highest to lowest.
    pub descending: Vec<u32>,
    /// Measurements made while building, for the report.
    pub report: TerrainReport,
}

/// What preparation measured.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerrainReport {
    /// Source attribution.
    pub source: String,
    /// Source pixel size at the domain centre, metres (east-west, north-south).
    pub source_pixel_m: [f64; 2],
    /// Hurst exponent of the source raster from gradient variance at one and two pixels. Resampled
    /// survey products are smoothed at their finest lags, so this is reported, not trusted.
    pub source_hurst: f64,
    /// Factor applied to the measured within-cell gradient variance to carry it to the holding
    /// scale. With a reference raster: `reference_ratio * (reference_pixel / holding)^(2 - 2H_ref)`.
    /// Without one: `(source_pixel / holding)^(2 - 2H_source)`.
    pub variance_scale: f64,
    /// Calibration against a finer reference raster, when one was given.
    pub reference: Option<ReferenceCalibration>,
    /// Cells without source data.
    pub missing_cells: usize,
    /// Wall-clock milliseconds per stage.
    pub milliseconds: std::collections::BTreeMap<String, f64>,
}

impl Terrain {
    /// Builds the drivers from a raster, optionally calibrating the sub-grid slope spread against
    /// a finer reference raster that overlaps part of the domain.
    pub fn build(
        raster: &Raster,
        reference: Option<&Raster>,
        options: &TerrainOptions,
    ) -> io::Result<Self> {
        let mut ms = std::collections::BTreeMap::new();
        let started = std::time::Instant::now();
        let (px_lon, px_lat) = raster.pixel_deg();
        let [rw, rs, re, rn] = raster.bounds;
        let [cw, cs, ce, cn] = options.crop;
        let b = options.block.max(1);
        // Snap the crop outward to whole source pixels, then to whole cells, inside the raster.
        let col0 = (((cw.max(rw) - rw) / px_lon).floor() as usize).min(raster.width);
        let col1 = (((ce.min(re) - rw) / px_lon).ceil() as usize).min(raster.width);
        let row0 = (((rn - cn.min(rn)) / px_lat).floor() as usize).min(raster.height); // north
        let row1 = (((rn - cs.max(rs)) / px_lat).ceil() as usize).min(raster.height); // south
        let width = (col1.saturating_sub(col0)) / b;
        let height = (row1.saturating_sub(row0)) / b;
        if width < 3 || height < 3 {
            return Err(invalid("cook domain is smaller than three cells"));
        }
        let grid = CellGrid {
            west: rw + col0 as f64 * px_lon,
            south: rn - (row0 + height * b) as f64 * px_lat,
            step_lon: px_lon * b as f64,
            step_lat: px_lat * b as f64,
            width,
            height,
            radius_m: options.radius_m,
        };
        let n = grid.len();
        let src = |col: usize, row: usize| raster.samples[row * raster.width + col];
        // Source row for cell row y (south-to-north) and sub-row r (south-to-north).
        let src_row = |y: usize, r: usize| row0 + (height - 1 - y) * b + (b - 1 - r);
        let lat_c = (grid.south + grid.height as f64 * grid.step_lat * 0.5).to_radians();
        let px_m = [
            options.radius_m * lat_c.cos() * px_lon.to_radians(),
            options.radius_m * px_lat.to_radians(),
        ];

        // Area-mean heights and the within-cell spread of one-pixel gradients.
        let mut height_m = vec![f32::NAN; n];
        let mut raw_variance = vec![0f32; n];
        parallel_rows(
            grid.height,
            &mut [&mut height_m[..], &mut raw_variance[..]],
            |y, rows| {
                let lat = grid.centre(0, y).1.to_radians();
                let pdx = options.radius_m * lat.cos() * px_lon.to_radians();
                let pdy = options.radius_m * px_lat.to_radians();
                for x in 0..grid.width {
                    let (mut sum, mut count) = (0.0f64, 0usize);
                    let (mut gx, mut gy, mut gxx, mut gyy, mut gc) = (0.0, 0.0, 0.0, 0.0, 0usize);
                    for r in 0..b {
                        let row = src_row(y, r);
                        for c in 0..b {
                            let col = col0 + x * b + c;
                            let z = src(col, row);
                            if z.is_finite() {
                                sum += f64::from(z);
                                count += 1;
                            }
                            if col == 0 || col + 1 >= raster.width || row == 0 || row + 1 >= raster.height {
                                continue;
                            }
                            let (e, w) = (src(col + 1, row), src(col - 1, row));
                            let (nn, s) = (src(col, row - 1), src(col, row + 1));
                            if e.is_finite() && w.is_finite() && nn.is_finite() && s.is_finite() {
                                let ax = f64::from(e - w) / (2.0 * pdx);
                                let ay = f64::from(nn - s) / (2.0 * pdy);
                                gx += ax;
                                gy += ay;
                                gxx += ax * ax;
                                gyy += ay * ay;
                                gc += 1;
                            }
                        }
                    }
                    if count > 0 {
                        rows[0][x] = (sum / count as f64) as f32;
                    }
                    if gc > 1 {
                        let k = gc as f64;
                        let var = (gxx / k - (gx / k).powi(2)) + (gyy / k - (gy / k).powi(2));
                        rows[1][x] = var.max(0.0) as f32;
                    }
                }
            },
        );
        let missing_cells = height_m.iter().filter(|z| !z.is_finite()).count();
        ms.insert("heights".into(), started.elapsed().as_secs_f64() * 1e3);

        // Carry the within-cell spread down to the holding scale.
        let t = std::time::Instant::now();
        let source_hurst = fit_hurst(raster, col0, col1, row0, row1);
        let tan_hold = options.holding_angle_deg.to_radians().tan();
        let calibration = reference.and_then(|r| {
            calibrate_reference(r, &grid, &height_m, &raw_variance, tan_hold)
        });
        let variance_scale = match &calibration {
            Some(c) => {
                c.variance_ratio
                    * (c.pixel_m / options.holding_scale_m)
                        .max(1.0)
                        .powf(2.0 - 2.0 * c.hurst)
            }
            None => ((px_m[0] * px_m[1]).sqrt() / options.holding_scale_m)
                .max(1.0)
                .powf(2.0 - 2.0 * source_hurst),
        };
        ms.insert("subgrid_calibration".into(), t.elapsed().as_secs_f64() * 1e3);

        // Mean gradient from neighbouring cell means; variance carried to the holding scale.
        let t = std::time::Instant::now();
        let at = |x: isize, y: isize| -> f32 {
            let xc = x.clamp(0, grid.width as isize - 1) as usize;
            let yc = y.clamp(0, grid.height as isize - 1) as usize;
            height_m[yc * grid.width + xc]
        };
        let mut gradient = vec![[0f32; 2]; n];
        let mut gradient_variance = vec![0f32; n];
        let mut steep_fraction = vec![0f32; n];
        parallel_rows(
            grid.height,
            &mut [
                bytemuck_flat(&mut gradient),
                &mut gradient_variance[..],
                &mut steep_fraction[..],
            ],
            |y, rows| {
                let (cdx, cdy) = grid.cell_m(y);
                for x in 0..grid.width {
                    let (xi, yi) = (x as isize, y as isize);
                    let z0 = at(xi, yi);
                    let pick = |a: f32| if a.is_finite() { a } else { z0 };
                    let gx = (pick(at(xi + 1, yi)) - pick(at(xi - 1, yi))) as f64
                        / (cdx * if x == 0 || x + 1 == grid.width { 1.0 } else { 2.0 });
                    let gy = (pick(at(xi, yi + 1)) - pick(at(xi, yi - 1))) as f64
                        / (cdy * if y == 0 || y + 1 == grid.height { 1.0 } else { 2.0 });
                    let i = y * grid.width + x;
                    let var = f64::from(raw_variance[i]) * variance_scale;
                    write_pair(rows[0], x, [gx as f32, gy as f32]);
                    rows[1][x] = var as f32;
                    rows[2][x] = if z0.is_finite() {
                        steep_fraction_gaussian((gx * gx + gy * gy).sqrt(), var, tan_hold) as f32
                    } else {
                        0.0
                    };
                }
            },
        );
        ms.insert("slope_moments".into(), t.elapsed().as_secs_f64() * 1e3);

        let t = std::time::Instant::now();
        let horizon = horizons(&grid, &height_m, options.horizon_reach_m);
        ms.insert("horizons".into(), t.elapsed().as_secs_f64() * 1e3);
        let t = std::time::Instant::now();
        let sky_view = (0..n)
            .map(|i| sky_view_factor(gradient[i], &horizon[i]) as f32)
            .collect();
        let shelter = shelter_index(&grid, &height_m, options.shelter_reach_m);
        ms.insert("sky_view_and_shelter".into(), t.elapsed().as_secs_f64() * 1e3);

        let t = std::time::Instant::now();
        let (receiver, descending) = drainage(&grid, &height_m);
        ms.insert("drainage".into(), t.elapsed().as_secs_f64() * 1e3);

        Ok(Self {
            grid,
            height_m,
            gradient,
            gradient_variance,
            steep_fraction,
            horizon,
            sky_view,
            shelter,
            receiver,
            descending,
            report: TerrainReport {
                source: raster.source.clone(),
                source_pixel_m: px_m,
                source_hurst,
                variance_scale,
                reference: calibration,
                missing_cells,
                milliseconds: ms,
            },
        })
    }
}

/// `parallel_rows` hands out flat f32 rows; gradient pairs are stored in a `[f32; 2]` vector
/// viewed through its own row. This writes one pair.
fn write_pair(row: &mut [f32], x: usize, value: [f32; 2]) {
    row[2 * x] = value[0];
    row[2 * x + 1] = value[1];
}

/// Within-cell gradient variance and steep fraction from a finer raster for every cell it fully
/// covers, against the source's within-cell variance in the same cells.
fn calibrate_reference(
    reference: &Raster,
    grid: &CellGrid,
    height_m: &[f32],
    source_variance: &[f32],
    tan_hold: f64,
) -> Option<ReferenceCalibration> {
    let (rpx_lon, rpx_lat) = reference.pixel_deg();
    let [rw, _rs, _re, rn] = reference.bounds;
    let at = |col: usize, row: usize| reference.samples[row * reference.width + col];
    let (mut ref_sum, mut src_sum, mut cells) = (0.0f64, 0.0f64, 0usize);
    let (mut steep, mut pixels) = (0usize, 0usize);
    let mut pixel_m = 0.0;
    for y in 0..grid.height {
        let (lon0, lat0) = (grid.west, grid.south + y as f64 * grid.step_lat);
        let lat1 = lat0 + grid.step_lat;
        let r0 = ((rn - lat1) / rpx_lat).ceil();
        let r1 = ((rn - lat0) / rpx_lat).floor();
        if r0 < 1.0 || r1 > (reference.height - 1) as f64 || r1 - r0 < 2.0 {
            continue;
        }
        let lat = (lat0 + 0.5 * grid.step_lat).to_radians();
        let pdx = grid.radius_m * lat.cos() * rpx_lon.to_radians();
        let pdy = grid.radius_m * rpx_lat.to_radians();
        pixel_m = (pdx * pdy).sqrt();
        for x in 0..grid.width {
            let i = y * grid.width + x;
            let a = lon0 + x as f64 * grid.step_lon;
            let c0 = ((a - rw) / rpx_lon).ceil();
            let c1 = ((a + grid.step_lon - rw) / rpx_lon).floor();
            if c0 < 1.0 || c1 > (reference.width - 1) as f64 || c1 - c0 < 2.0 || !height_m[i].is_finite() {
                continue;
            }
            let (mut gx, mut gy, mut gxx, mut gyy, mut k, mut st) = (0.0, 0.0, 0.0, 0.0, 0usize, 0usize);
            let mut complete = true;
            'cell: for row in r0 as usize..r1 as usize {
                for col in c0 as usize..c1 as usize {
                    let (e, w, nn, s) = (at(col + 1, row), at(col - 1, row), at(col, row - 1), at(col, row + 1));
                    if !(e.is_finite() && w.is_finite() && nn.is_finite() && s.is_finite()) {
                        complete = false;
                        break 'cell;
                    }
                    let ax = f64::from(e - w) / (2.0 * pdx);
                    let ay = f64::from(nn - s) / (2.0 * pdy);
                    gx += ax;
                    gy += ay;
                    gxx += ax * ax;
                    gyy += ay * ay;
                    st += usize::from(ax * ax + ay * ay > tan_hold * tan_hold);
                    k += 1;
                }
            }
            if !complete || k < 4 {
                continue;
            }
            let kf = k as f64;
            let (mx, my) = (gx / kf, gy / kf);
            ref_sum += (gxx / kf - mx * mx) + (gyy / kf - my * my);
            src_sum += f64::from(source_variance[i]);
            steep += st;
            pixels += k;
            cells += 1;
        }
    }
    if cells < 16 || src_sum <= 0.0 {
        return None;
    }
    let ratio = ref_sum / src_sum;
    // Second pass: predict each covered cell's steep fraction from its source statistics at the
    // reference scale, using its own neighbour-difference mean gradient as the cook does.
    let (mut predicted, mut weight) = (0.0f64, 0.0f64);
    for y in 1..grid.height - 1 {
        let (lat0, lat1) = (grid.south + y as f64 * grid.step_lat, grid.south + (y + 1) as f64 * grid.step_lat);
        let (r0, r1) = (((rn - lat1) / rpx_lat).ceil(), ((rn - lat0) / rpx_lat).floor());
        if r0 < 1.0 || r1 > (reference.height - 1) as f64 || r1 - r0 < 2.0 {
            continue;
        }
        let (cdx, cdy) = grid.cell_m(y);
        for x in 1..grid.width - 1 {
            let a = grid.west + x as f64 * grid.step_lon;
            let (c0, c1) = (((a - rw) / rpx_lon).ceil(), ((a + grid.step_lon - rw) / rpx_lon).floor());
            if c0 < 1.0 || c1 > (reference.width - 1) as f64 || c1 - c0 < 2.0 {
                continue;
            }
            let h = |xx: usize, yy: usize| f64::from(height_m[yy * grid.width + xx]);
            let gx = (h(x + 1, y) - h(x - 1, y)) / (2.0 * cdx);
            let gy = (h(x, y + 1) - h(x, y - 1)) / (2.0 * cdy);
            if !(gx.is_finite() && gy.is_finite()) {
                continue;
            }
            let var = f64::from(source_variance[y * grid.width + x]) * ratio;
            predicted += steep_fraction_gaussian((gx * gx + gy * gy).sqrt(), var, tan_hold);
            weight += 1.0;
        }
    }
    Some(ReferenceCalibration {
        source: reference.source.clone(),
        pixel_m,
        hurst: fit_hurst(reference, 0, reference.width, 0, reference.height),
        cells,
        variance_ratio: ratio,
        measured_steep_fraction: steep as f64 / pixels.max(1) as f64,
        predicted_steep_fraction: predicted / weight.max(1.0),
    })
}

/// Hurst exponent from the ratio of mean squared first differences at lags of one and two pixels:
/// for fractional Brownian relief the gradient variance scales as `lag^(2H-2)`.
fn fit_hurst(raster: &Raster, col0: usize, col1: usize, row0: usize, row1: usize) -> f64 {
    let (mut s1, mut s2, mut n) = (0.0f64, 0.0f64, 0usize);
    let stride = ((row1 - row0) / 400).max(1);
    for row in (row0..row1).step_by(stride) {
        for col in col0..col1.saturating_sub(2) {
            let z = |c: usize| raster.samples[row * raster.width + c];
            let (a, b, c) = (z(col), z(col + 1), z(col + 2));
            if a.is_finite() && b.is_finite() && c.is_finite() {
                s1 += f64::from(b - a).powi(2);
                s2 += (f64::from(c - a) / 2.0).powi(2);
                n += 1;
            }
        }
    }
    if n == 0 || s1 <= 0.0 || s2 <= 0.0 {
        return 0.75;
    }
    // s2/s1 = 2^(2H-2)
    (1.0 + 0.5 * (s2 / s1).log2()).clamp(0.3, 0.99)
}

/// Area fraction whose gradient magnitude exceeds `tan_hold`, for gradients `G + n` with `n` an
/// isotropic Gaussian of total variance `variance`. Integrates the Rice distribution with 64
/// equal-probability radii and the exact angular fraction at each radius.
pub fn steep_fraction_gaussian(mean_gradient: f64, variance: f64, tan_hold: f64) -> f64 {
    let sigma = (variance * 0.5).max(0.0).sqrt();
    if sigma < 1e-6 {
        return f64::from(u8::from(mean_gradient > tan_hold));
    }
    const N: usize = 64;
    let mut total = 0.0;
    for i in 0..N {
        let p = (i as f64 + 0.5) / N as f64;
        let r = sigma * (-2.0 * (1.0 - p).ln()).sqrt();
        let frac = if mean_gradient < 1e-9 {
            f64::from(u8::from(r > tan_hold))
        } else {
            let c = (tan_hold * tan_hold - mean_gradient * mean_gradient - r * r)
                / (2.0 * mean_gradient * r.max(1e-12));
            c.clamp(-1.0, 1.0).acos() / std::f64::consts::PI
        };
        total += frac;
    }
    total / N as f64
}

/// Bilinear height in cell units; NaN outside.
fn sample(grid: &CellGrid, heights: &[f32], fx: f64, fy: f64) -> f32 {
    if fx < 0.0 || fy < 0.0 || fx > (grid.width - 1) as f64 || fy > (grid.height - 1) as f64 {
        return f32::NAN;
    }
    let (i, j) = (
        (fx as usize).min(grid.width - 2),
        (fy as usize).min(grid.height - 2),
    );
    let (dx, dy) = ((fx - i as f64) as f32, (fy - j as f64) as f32);
    let h = |x: usize, y: usize| heights[y * grid.width + x];
    h(i, j) * (1.0 - dx) * (1.0 - dy)
        + h(i + 1, j) * dx * (1.0 - dy)
        + h(i, j + 1) * (1.0 - dx) * dy
        + h(i + 1, j + 1) * dx * dy
}

/// Unit (east, north) of sector `k` (0 = north, clockwise).
fn sector_dir(k: usize) -> (f64, f64) {
    let a = (k as f64 * 360.0 / SECTORS as f64).to_radians();
    (a.sin(), a.cos())
}

/// Horizon elevation per sector, marching outward with geometrically growing steps and
/// including body curvature.
fn horizons(grid: &CellGrid, heights: &[f32], reach_m: f64) -> Vec<[f32; SECTORS]> {
    let mut out = vec![[0f32; SECTORS]; grid.len()];
    let flat: &mut [f32] = bytemuck_flat(&mut out);
    parallel_rows(grid.height, &mut [flat], |y, rows| {
        let (cdx, cdy) = grid.cell_m(y);
        let step0 = cdx.min(cdy);
        for x in 0..grid.width {
            let z0 = heights[y * grid.width + x];
            if !z0.is_finite() {
                continue;
            }
            for k in 0..SECTORS {
                let (ex, ny) = sector_dir(k);
                let mut best = 0.0f64;
                let mut d = step0;
                while d <= reach_m {
                    let fx = x as f64 + ex * d / cdx;
                    let fy = y as f64 + ny * d / cdy;
                    let z = sample(grid, heights, fx, fy);
                    if !z.is_finite() {
                        break;
                    }
                    let drop = d * d / (2.0 * grid.radius_m);
                    best = best.max(((f64::from(z - z0) - drop) / d).atan());
                    d += step0.max(d * 0.08);
                }
                rows[0][x * SECTORS + k] = best as f32;
            }
        }
    });
    out
}

/// Views a vector of fixed arrays as one flat f32 slice.
fn bytemuck_flat<const K: usize>(v: &mut [[f32; K]]) -> &mut [f32] {
    // SAFETY: `[f32; K]` has the size and alignment of K consecutive f32 with no padding, so a
    // slice of `len` arrays is exactly `len * K` contiguous, initialised f32 values. The returned
    // slice borrows `v` mutably for its whole lifetime, so no alias exists.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<f32>(), v.len() * K) }
}

/// Sky view factor of a tilted surface under horizon angles (Dozier and Marks 1990, eq. 7b form).
fn sky_view_factor(gradient: [f32; 2], horizon: &[f32; SECTORS]) -> f64 {
    let (gx, gy) = (f64::from(gradient[0]), f64::from(gradient[1]));
    let slope = (gx * gx + gy * gy).sqrt().atan();
    // Downslope azimuth (direction the surface faces), clockwise from north.
    let aspect = (-gx).atan2(-gy);
    let mut sum = 0.0;
    for (k, h) in horizon.iter().enumerate() {
        let zen = std::f64::consts::FRAC_PI_2 - f64::from(*h); // horizon zenith angle
        let az = (k as f64 * 360.0 / SECTORS as f64).to_radians();
        sum += slope.cos() * zen.sin().powi(2)
            + slope.sin() * (az - aspect).cos() * (zen - zen.sin() * zen.cos());
    }
    (sum / SECTORS as f64).clamp(0.0, 1.0)
}

/// Winstral et al. (2002) maximum upwind slope: for wind *from* sector k, the largest angle to
/// terrain upwind within `reach_m`. Positive means the cell sits below upwind terrain.
fn shelter_index(grid: &CellGrid, heights: &[f32], reach_m: f64) -> Vec<[f32; SECTORS]> {
    let mut out = vec![[0f32; SECTORS]; grid.len()];
    let flat = bytemuck_flat(&mut out);
    parallel_rows(grid.height, &mut [flat], |y, rows| {
        let (cdx, cdy) = grid.cell_m(y);
        let step = cdx.min(cdy);
        for x in 0..grid.width {
            let z0 = heights[y * grid.width + x];
            if !z0.is_finite() {
                continue;
            }
            for k in 0..SECTORS {
                let (ex, ny) = sector_dir(k); // toward the upwind side
                let mut best = f64::NEG_INFINITY;
                let mut d = step;
                while d <= reach_m {
                    let z = sample(grid, heights, x as f64 + ex * d / cdx, y as f64 + ny * d / cdy);
                    if !z.is_finite() {
                        break;
                    }
                    best = best.max((f64::from(z - z0) / d).atan());
                    d += step;
                }
                rows[0][x * SECTORS + k] = if best.is_finite() { best as f32 } else { 0.0 };
            }
        }
    });
    out
}

/// Steepest-descent receivers and a highest-first ordering.
fn drainage(grid: &CellGrid, heights: &[f32]) -> (Vec<u32>, Vec<u32>) {
    let n = grid.len();
    let mut receiver: Vec<u32> = (0..n as u32).collect();
    for y in 0..grid.height {
        let (cdx, cdy) = grid.cell_m(y);
        for x in 0..grid.width {
            let i = y * grid.width + x;
            let z0 = heights[i];
            if !z0.is_finite() {
                continue;
            }
            let mut best = 0.0f64;
            for (ox, oy) in [(-1i32, -1i32), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                let (nx, ny) = (x as i32 + ox, y as i32 + oy);
                if nx < 0 || ny < 0 || nx >= grid.width as i32 || ny >= grid.height as i32 {
                    continue;
                }
                let j = ny as usize * grid.width + nx as usize;
                let z = heights[j];
                if !z.is_finite() {
                    continue;
                }
                let dist = ((ox as f64 * cdx).powi(2) + (oy as f64 * cdy).powi(2)).sqrt();
                let drop = f64::from(z0 - z) / dist;
                if drop > best {
                    best = drop;
                    receiver[i] = j as u32;
                }
            }
        }
    }
    let mut descending: Vec<u32> = (0..n as u32).collect();
    descending.sort_by(|&a, &b| {
        let (za, zb) = (heights[a as usize], heights[b as usize]);
        zb.total_cmp(&za).then(a.cmp(&b))
    });
    (receiver, descending)
}
