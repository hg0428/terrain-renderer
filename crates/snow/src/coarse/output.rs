//! Coarse cook output: per-cell snow statistics and a direction sampler for the asset bake.
//!
//! Files: `coarse-snow.json` (grid, field list, reports) and `coarse-snow.bin` (little-endian
//! f32 fields in the listed order, rows south to north).
//!
//! The terrain page format still stores one point `SnowState` per vertex, and the shader reads any
//! depth above its pocket depth (8 cm) as full cover. Scaling depth by a probability therefore
//! renders as white. Until the statistics pyramid (snow sequence D) carries covered fraction to
//! the shader, the bake decides presence per vertex with a quantile edge
//! ([`CoarseSnow::sample_at`]), a minimal form of snow sequence E: a covered vertex gets the
//! conditional depth, an uncovered one is bare, and the covered share matches the cell's in
//! expectation.

use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};
use terrain::SnowState;

use super::cook::{CellState, cell_covered_fraction};
use super::terrain::{CellGrid, Terrain, steep_fraction_gaussian};

/// Field names in file order.
pub const FIELDS: [&str; 11] = [
    "elevation_m",
    "swe_kg_m2",
    "covered_fraction",
    "depth_conditional_m",
    "depth_mean_m",
    "density_kg_m3",
    "grain_radius_m",
    "crust",
    "steep_fraction",
    "subgrid_gradient_variance",
    "holding_threshold",
];

/// How the bake regenerates a vertex below the cell resolution.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Regeneration {
    /// Smallest horizontal scale at which the bake measures a vertex slope, metres. Where the
    /// ground comes from a coarser raster, its pixel size is used instead.
    pub slope_scale_m: f64,
    /// Hurst exponent used to split sub-grid variance across scales.
    pub hurst: f64,
    /// Scale at which snow holding is judged, metres.
    pub holding_scale_m: f64,
    /// Geometric-mean cell size at the domain centre, metres.
    pub cell_m: f64,
    /// Seed of the body-fixed noise fields.
    pub seed: u64,
}

impl Regeneration {
    /// Share of a cell's sub-grid gradient variance (at the holding scale) that lies below scale
    /// `l`, from the fractal scaling `l^(2H-2)` between the holding scale, `l` and the cell size.
    pub fn variance_below(&self, l: f64) -> f64 {
        let e = 2.0 * self.hurst - 2.0;
        let below = |x: f64| self.holding_scale_m.powf(e) - x.max(self.holding_scale_m).powf(e);
        let total = below(self.cell_m);
        if total > 0.0 { (below(l) / total).clamp(0.0, 1.0) } else { 0.0 }
    }
}

/// Smooth Gaussian noise with unit variance everywhere, on a body-fixed lattice of spacing
/// `cell_m`: trilinear interpolation of hashed normal values, divided by the weights' norm.
pub fn body_noise(seed: u64, position_m: glam::DVec3, cell_m: f64) -> f64 {
    let p = position_m / cell_m;
    let base = p.floor();
    let f = p - base;
    let (bx, by, bz) = (base.x as i64, base.y as i64, base.z as i64);
    let (mut sum, mut norm) = (0.0, 0.0);
    for corner in 0..8 {
        let (ox, oy, oz) = ((corner & 1) as i64, ((corner >> 1) & 1) as i64, ((corner >> 2) & 1) as i64);
        let w = (if ox == 1 { f.x } else { 1.0 - f.x })
            * (if oy == 1 { f.y } else { 1.0 - f.y })
            * (if oz == 1 { f.z } else { 1.0 - f.z });
        let mut h = crate::noise::splitmix64(seed ^ (bx + ox) as u64);
        h = crate::noise::splitmix64(h ^ (by + oy) as u64);
        h = crate::noise::splitmix64(h ^ (bz + oz) as u64);
        let u1 = ((h >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let u2 = ((crate::noise::splitmix64(h) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        sum += w * z;
        norm += w * w;
    }
    sum / norm.sqrt().max(1e-12)
}

/// Gradient threshold below which a share `covered` of a Rice slope distribution (mean gradient
/// magnitude `mean`, total variance `variance`) lies. Infinite when everything is covered.
fn holding_threshold(mean: f64, variance: f64, covered: f64) -> f64 {
    if covered >= 1.0 - 1e-6 {
        return f64::INFINITY;
    }
    if covered <= 1e-6 {
        return 0.0;
    }
    let (mut lo, mut hi) = (0.0, mean + 8.0 * variance.max(1e-12).sqrt() + 1.0);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if 1.0 - steep_fraction_gaussian(mean, variance, mid) < covered {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[derive(Serialize, Deserialize)]
struct Header {
    version: u32,
    grid: CellGrid,
    regeneration: Regeneration,
    fields: Vec<String>,
    report: serde_json::Value,
}

/// Loaded coarse output.
pub struct CoarseSnow {
    /// Cell grid.
    pub grid: CellGrid,
    /// Fields in [`FIELDS`] order, each `grid.len()` long.
    pub fields: Vec<Vec<f32>>,
    /// Sub-cell regeneration settings for the bake.
    pub regeneration: Regeneration,
    /// Reports stored with the output.
    pub report: serde_json::Value,
}

impl CoarseSnow {
    /// Index of a named field.
    pub fn field(&self, name: &str) -> &[f32] {
        let k = FIELDS.iter().position(|f| *f == name).expect("known field");
        &self.fields[k]
    }

    /// Statistics from a finished cook. `slope_scale_m` is the scale at which the bake will
    /// measure vertex slopes.
    pub fn from_cook(
        terrain: &Terrain,
        state: &[CellState],
        cv: f64,
        holding_scale_m: f64,
        slope_scale_m: f64,
        seed: u64,
        report: serde_json::Value,
    ) -> Self {
        let n = terrain.grid.len();
        let mut fields = vec![vec![0f32; n]; FIELDS.len()];
        for i in 0..n {
            let c = &state[i];
            let swe = c.solid_kg_m2 + f64::from(c.liquid_kg_m2);
            let covered = cell_covered_fraction(c, terrain.steep_fraction[i], cv);
            let density = f64::from(c.density_kg_m3);
            fields[0][i] = terrain.height_m[i];
            fields[8][i] = terrain.steep_fraction[i];
            fields[9][i] = terrain.gradient_variance[i];
            let [gx, gy] = terrain.gradient[i];
            let mean = f64::from(gx).hypot(f64::from(gy));
            fields[10][i] =
                holding_threshold(mean, f64::from(terrain.gradient_variance[i]), covered).min(1e3) as f32;
            if swe <= 0.0 || density <= 0.0 {
                continue;
            }
            fields[1][i] = swe as f32;
            fields[2][i] = covered as f32;
            fields[3][i] = if covered > 1e-6 { (swe / covered / density) as f32 } else { 0.0 };
            fields[4][i] = (swe / density) as f32;
            fields[5][i] = c.density_kg_m3;
            fields[6][i] = c.grain_surface_m;
            fields[7][i] = c.crust;
        }
        let hurst = terrain
            .report
            .reference
            .as_ref()
            .map_or(terrain.report.source_hurst, |r| r.hurst);
        let mid = terrain.grid.height / 2;
        let (cdx, cdy) = terrain.grid.cell_m(mid);
        let regeneration = Regeneration {
            slope_scale_m,
            hurst,
            holding_scale_m,
            cell_m: (cdx * cdy).sqrt(),
            seed,
        };
        Self {
            grid: terrain.grid,
            fields,
            regeneration,
            report,
        }
    }

    /// Writes the two files into `dir`.
    pub fn write(&self, dir: &Path) -> io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let header = Header {
            version: 3,
            grid: self.grid,
            regeneration: self.regeneration,
            fields: FIELDS.iter().map(|s| s.to_string()).collect(),
            report: self.report.clone(),
        };
        std::fs::write(
            dir.join("coarse-snow.json"),
            serde_json::to_vec_pretty(&header).map_err(io::Error::other)?,
        )?;
        let mut bytes = Vec::with_capacity(self.fields.len() * self.grid.len() * 4);
        for field in &self.fields {
            for v in field {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(dir.join("coarse-snow.bin"), bytes)
    }

    /// Reads the two files from `dir`.
    pub fn load(dir: &Path) -> io::Result<Self> {
        let header: Header = serde_json::from_slice(&std::fs::read(dir.join("coarse-snow.json"))?)
            .map_err(io::Error::other)?;
        if header.version != 3 || header.fields != FIELDS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "coarse snow header version or field list differs from this reader",
            ));
        }
        let bytes = std::fs::read(dir.join("coarse-snow.bin"))?;
        let n = header.grid.len();
        if bytes.len() != n * FIELDS.len() * 4 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "coarse snow payload length"));
        }
        let fields = bytes
            .chunks_exact(n * 4)
            .map(|f| {
                f.chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect()
            })
            .collect();
        Ok(Self {
            grid: header.grid,
            fields,
            regeneration: header.regeneration,
            report: header.report,
        })
    }

    /// Whether a longitude/latitude lies inside the cooked cells.
    pub fn contains(&self, lon_deg: f64, lat_deg: f64) -> bool {
        let g = &self.grid;
        lon_deg >= g.west
            && lat_deg >= g.south
            && lon_deg <= g.west + g.width as f64 * g.step_lon
            && lat_deg <= g.south + g.height as f64 * g.step_lat
    }

    /// Snow at one vertex: covered or bare, never a fraction (see the module note).
    ///
    /// `gradient` is the vertex's ground gradient (east, north) measured at `slope_scale_m`, and
    /// `position_m` its body-fixed position. The unresolved part of the slope, the share of the
    /// cell's sub-grid variance below `slope_scale_m`, is a smooth body-fixed Gaussian noise
    /// vector. The vertex is covered when that slope lies under the bilinearly interpolated
    /// holding threshold, so the covered share of vertices follows each cell's covered fraction.
    /// A covered vertex takes the conditional depth of the snowy cells around it.
    pub fn sample_at(
        &self,
        lon_deg: f64,
        lat_deg: f64,
        gradient: [f64; 2],
        slope_scale_m: f64,
        position_m: glam::DVec3,
    ) -> SnowState {
        if !self.contains(lon_deg, lat_deg) {
            return SnowState::BARE;
        }
        let g = &self.grid;
        let r = &self.regeneration;
        let fx = ((lon_deg - g.west) / g.step_lon - 0.5).clamp(0.0, (g.width - 1) as f64);
        let fy = ((lat_deg - g.south) / g.step_lat - 0.5).clamp(0.0, (g.height - 1) as f64);
        let (i, j) = ((fx as usize).min(g.width - 2), (fy as usize).min(g.height - 2));
        let (dx, dy) = (fx - i as f64, fy - j as f64);
        let (cond, variance, threshold) = (&self.fields[3], &self.fields[9], &self.fields[10]);
        let (density, grain, crust) = (&self.fields[5], &self.fields[6], &self.fields[7]);
        let (mut t, mut var, mut wsum) = (0.0, 0.0, 0.0);
        let (mut d, mut rho, mut rad, mut c, mut wsnow) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (x, y, w) in [
            (i, j, (1.0 - dx) * (1.0 - dy)),
            (i + 1, j, dx * (1.0 - dy)),
            (i, j + 1, (1.0 - dx) * dy),
            (i + 1, j + 1, dx * dy),
        ] {
            let k = y * g.width + x;
            t += w * f64::from(threshold[k]);
            var += w * f64::from(variance[k]);
            wsum += w;
            let depth = f64::from(cond[k]);
            if depth > 0.0 && w > 0.0 {
                d += w * depth;
                rho += w * f64::from(density[k]);
                rad += w * f64::from(grain[k]);
                c += w * f64::from(crust[k]);
                wsnow += w;
            }
        }
        if wsnow <= 0.0 || wsum <= 0.0 {
            return SnowState::BARE;
        }
        let sigma = (0.5 * var / wsum * r.variance_below(slope_scale_m)).sqrt();
        let noise_cell = slope_scale_m.max(r.holding_scale_m);
        let nx = body_noise(r.seed ^ 0x51, position_m, noise_cell) * sigma;
        let ny = body_noise(r.seed ^ 0x52, position_m, noise_cell) * sigma;
        let slope = (gradient[0] + nx).hypot(gradient[1] + ny);
        if slope >= t / wsum {
            return SnowState::BARE;
        }
        let state = SnowState {
            depth_m: (d / wsnow) as f32,
            density_kg_m3: (rho / wsnow) as f32,
            grain_radius_m: (rad / wsnow) as f32,
            crust: ((c / wsnow) as f32).clamp(0.0, 1.0),
        };
        if state.is_valid() { state } else { SnowState::BARE }
    }

    /// Covered fraction of the cell containing a point, for the bake's rendered-cover check.
    pub fn covered_at(&self, lon_deg: f64, lat_deg: f64) -> f64 {
        if !self.contains(lon_deg, lat_deg) {
            return 0.0;
        }
        let g = &self.grid;
        let x = (((lon_deg - g.west) / g.step_lon) as usize).min(g.width - 1);
        let y = (((lat_deg - g.south) / g.step_lat) as usize).min(g.height - 1);
        f64::from(self.fields[2][y * g.width + x])
    }
}

impl CoarseSnow {
    /// Area-weighted coverage by elevation band, and by slope and aspect class above
    /// `aspect_min_elevation_m`. Aspect is the direction the cell faces. This is the table the
    /// satellite snow-fraction map is compared against.
    pub fn coverage_table(&self, band_m: f64, aspect_min_elevation_m: f64) -> serde_json::Value {
        let g = &self.grid;
        let (z, swe, cov, depth) = (
            self.field("elevation_m"),
            self.field("swe_kg_m2"),
            self.field("covered_fraction"),
            self.field("depth_conditional_m"),
        );
        let mut bands: std::collections::BTreeMap<i64, [f64; 5]> = Default::default();
        let mut classes: std::collections::BTreeMap<String, [f64; 5]> = Default::default();
        for y in 0..g.height {
            let (dx, dy) = g.cell_m(y);
            let area = dx * dy;
            for x in 0..g.width {
                let i = y * g.width + x;
                if !z[i].is_finite() {
                    continue;
                }
                let add = |acc: &mut [f64; 5]| {
                    acc[0] += area;
                    acc[1] += area * f64::from(cov[i]);
                    acc[2] += area * f64::from(swe[i]);
                    acc[3] += area * f64::from(cov[i]) * f64::from(depth[i]);
                    acc[4] += 1.0;
                };
                add(bands.entry((f64::from(z[i]) / band_m).floor() as i64).or_default());
                if f64::from(z[i]) >= aspect_min_elevation_m {
                    let at = |xx: usize, yy: usize| f64::from(z[yy * g.width + xx]);
                    let (xl, xr) = (x.saturating_sub(1), (x + 1).min(g.width - 1));
                    let (yl, yr) = (y.saturating_sub(1), (y + 1).min(g.height - 1));
                    let gx = (at(xr, y) - at(xl, y)) / (dx * (xr - xl).max(1) as f64);
                    let gy = (at(x, yr) - at(x, yl)) / (dy * (yr - yl).max(1) as f64);
                    if !(gx.is_finite() && gy.is_finite()) {
                        continue;
                    }
                    let slope = (gx * gx + gy * gy).sqrt().atan().to_degrees();
                    let facing = (-gx).atan2(-gy).to_degrees().rem_euclid(360.0);
                    let aspect = ["N", "E", "S", "W"][(((facing + 45.0) % 360.0) / 90.0) as usize];
                    let slope_class = match slope {
                        s if s < 10.0 => "0-10",
                        s if s < 20.0 => "10-20",
                        s if s < 30.0 => "20-30",
                        s if s < 40.0 => "30-40",
                        _ => "40+",
                    };
                    add(classes.entry(format!("{aspect} {slope_class}")).or_default());
                }
            }
        }
        let row = |acc: &[f64; 5]| {
            serde_json::json!({
                "cells": acc[4] as u64,
                "area_km2": acc[0] / 1e6,
                "covered_fraction": acc[1] / acc[0].max(1.0),
                "swe_kg_m2": acc[2] / acc[0].max(1.0),
                "depth_where_covered_m": if acc[1] > 0.0 { acc[3] / acc[1] } else { 0.0 },
            })
        };
        serde_json::json!({
            "band_m": band_m,
            "by_elevation": bands
                .iter()
                .map(|(k, v)| (format!("{}", (*k as f64 * band_m) as i64), row(v)))
                .collect::<serde_json::Map<_, _>>(),
            "aspect_min_elevation_m": aspect_min_elevation_m,
            "by_aspect_and_slope_deg": classes
                .iter()
                .map(|(k, v)| (k.clone(), row(v)))
                .collect::<serde_json::Map<_, _>>(),
        })
    }

    /// All statistics at the cell containing a point.
    pub fn point(&self, lon_deg: f64, lat_deg: f64) -> Option<serde_json::Value> {
        if !self.contains(lon_deg, lat_deg) {
            return None;
        }
        let g = &self.grid;
        let x = (((lon_deg - g.west) / g.step_lon) as usize).min(g.width - 1);
        let y = (((lat_deg - g.south) / g.step_lat) as usize).min(g.height - 1);
        let i = y * g.width + x;
        Some(
            FIELDS
                .iter()
                .zip(&self.fields)
                .map(|(name, f)| (name.to_string(), serde_json::json!(f[i])))
                .collect::<serde_json::Map<_, _>>()
                .into(),
        )
    }
}
