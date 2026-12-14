//! Quantitative surface-feature measurements for validation reports.

use serde::{Deserialize, Serialize};

use crate::analysis::{SurfaceAnalysis, box_filtered};
use crate::state::SnowGrid;

/// RMS depth variation in one scale band.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScaleBandReport {
    /// Lower characteristic scale in metres.
    pub lower_m: f64,
    /// Upper characteristic scale in metres.
    pub upper_m: f64,
    /// Root-mean-square depth variation in the band, metres.
    pub rms_m: f64,
    /// Maximum absolute depth variation in the band, metres.
    pub max_abs_m: f64,
}

/// Count and fraction of cells above one depth threshold.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DepthThresholdReport {
    /// Depth threshold in metres.
    pub threshold_m: f64,
    /// Number of cells at or above the threshold.
    pub cell_count: usize,
    /// Fraction of all connected-grid cells at or above the threshold.
    pub fraction_of_cells: f64,
}

/// Snow retention statistics for one bare-ground slope bin.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlopeBinReport {
    /// Lower slope angle in degrees, inclusive.
    pub lower_deg: f64,
    /// Upper slope angle in degrees, exclusive except for the finite upper endpoint.
    pub upper_deg: f64,
    /// Number of connected-grid cells in the bin.
    pub cell_count: usize,
    /// Mean snow depth in metres.
    pub mean_depth_m: f64,
    /// Median snow depth in metres.
    pub median_depth_m: f64,
    /// Fraction of bin cells with less than 5 cm of snow.
    pub under_5cm_fraction: f64,
    /// Fraction of bin cells with less than 10 cm of snow.
    pub under_10cm_fraction: f64,
}

/// Aggregate physical and morphological measurements of a snow grid.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnowFeatureReport {
    /// Number of connected-grid cells.
    pub cell_count: usize,
    /// Fraction of cells with any positive snow depth. This is exact state coverage, not a visual
    /// coverage estimate; trace snow can make it much larger than the rendered snow fraction.
    pub snow_covered_fraction: f64,
    /// Fraction of cells with at least 5 cm of snow, matching the validation renderer's rock/snow
    /// visibility threshold.
    pub visually_snow_covered_fraction: f64,
    /// Area-mean depth over all cells, metres.
    pub mean_depth_m: f64,
    /// Mean depth conditional on snow presence, metres.
    pub mean_covered_depth_m: f64,
    /// Maximum depth, metres.
    pub max_depth_m: f64,
    /// Mass-weighted mean bulk density over snow-covered cells, kg/m³.
    pub mean_density_kg_m3: f64,
    /// Mass-weighted mean effective grain radius, metres.
    pub mean_grain_radius_m: f64,
    /// Mass-weighted mean crust coverage.
    pub mean_crust: f64,
    /// Fraction of cells steeper than 50 degrees with less than 5 cm of snow.
    pub steep_bare_fraction_of_steep_cells: f64,
    /// Fraction of cells steeper than 50 degrees with less than 10 cm of snow.
    pub steep_under_10cm_fraction_of_steep_cells: f64,
    /// Mean snow depth over cells steeper than 50 degrees, metres.
    pub steep_mean_depth_m: f64,
    /// Median snow depth over cells steeper than 50 degrees, metres.
    pub steep_median_depth_m: f64,
    /// Fraction of all cells steeper than 50 degrees.
    pub steep_cell_fraction: f64,
    /// Fixed depth-exceedance histogram useful for judging drift extremes.
    pub depth_thresholds: Vec<DepthThresholdReport>,
    /// Maximum bare-ground slope magnitude as rise/run. This is a terrain context measurement.
    pub bare_max_slope_tan: f64,
    /// Maximum snow-surface slope magnitude as rise/run. Large increases over the bare maximum are
    /// numerical tower/freeze warnings rather than evidence of a physically smooth snowpack.
    pub snow_surface_max_slope_tan: f64,
    /// Maximum cell-by-cell excess of snow-surface slope over bare slope as rise/run. Unlike the
    /// two global maxima, this detects snow-created towers even when another cliff in the scene is
    /// naturally steeper.
    pub snow_surface_max_slope_excess_tan: f64,
    /// Slope-conditioned retention. This distinguishes plastered moderately steep snow from the
    /// reference requirement that genuinely steep limestone faces be mostly bare.
    pub slope_bins: Vec<SlopeBinReport>,
    /// Multi-scale depth-band measurements.
    pub scale_bands: Vec<ScaleBandReport>,
}

/// Computes deterministic feature statistics. `scales_m` is a strictly increasing list of box-filter
/// length scales in metres; bands report differences between successive smoothings.
pub fn analyze_snow_grid(grid: &SnowGrid, scales_m: &[f64]) -> Result<SnowFeatureReport, String> {
    if scales_m.len() < 2 || scales_m.windows(2).any(|w| w[0] <= 0.0 || w[1] <= w[0]) {
        return Err("feature scales must contain at least two increasing positive values".into());
    }
    let terrain = grid.terrain();
    let depth = grid.depths().into_iter().map(f64::from).collect::<Vec<_>>();
    let mut covered = 0usize;
    let mut depth_sum = 0.0;
    let mut max_depth = 0.0f64;
    let mut mass_sum = 0.0;
    let mut density_weighted = 0.0;
    let mut grain_weighted = 0.0;
    let mut crust_weighted = 0.0;
    for index in 0..terrain.len() {
        let d = depth[index];
        depth_sum += d;
        max_depth = max_depth.max(d);
        if d > 0.0 {
            covered += 1;
            let mass = f64::from(grid.mass_kg_m2()[index]);
            mass_sum += mass;
            density_weighted += mass * f64::from(grid.density_kg_m3()[index]);
            grain_weighted += mass * f64::from(grid.grain_radius_m()[index]);
            crust_weighted += mass * f64::from(grid.crust()[index]);
        }
    }

    let bare = SurfaceAnalysis::bare(terrain);
    let mut steep = 0usize;
    let mut steep_bare = 0usize;
    let mut steep_under_10cm = 0usize;
    let mut steep_depth_sum = 0.0;
    let mut steep_depths = Vec::new();
    let steep_tan = 50.0f64.to_radians().tan();
    for index in 0..terrain.len() {
        if bare.slope_tan(index) >= steep_tan {
            steep += 1;
            steep_depth_sum += depth[index];
            steep_depths.push(depth[index]);
            if depth[index] < 0.05 {
                steep_bare += 1;
            }
            if depth[index] < 0.10 {
                steep_under_10cm += 1;
            }
        }
    }
    steep_depths.sort_by(f64::total_cmp);
    let steep_median = if steep_depths.is_empty() {
        0.0
    } else if steep_depths.len() % 2 == 1 {
        steep_depths[steep_depths.len() / 2]
    } else {
        0.5 * (steep_depths[steep_depths.len() / 2 - 1] + steep_depths[steep_depths.len() / 2])
    };
    let threshold_values = [0.05, 0.10, 0.50, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0];
    let depth_thresholds = threshold_values
        .iter()
        .map(|&threshold| {
            let count = depth.iter().filter(|&&d| d >= threshold).count();
            DepthThresholdReport {
                threshold_m: threshold,
                cell_count: count,
                fraction_of_cells: count as f64 / terrain.len() as f64,
            }
        })
        .collect::<Vec<_>>();

    let slope_edges: [f64; 8] = [0.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 90.0];
    let mut slope_bins = Vec::new();
    for bin in 0..slope_edges.len() - 1 {
        let lower_tan = slope_edges[bin].to_radians().tan();
        let upper_tan = slope_edges[bin + 1].to_radians().tan();
        let mut values = Vec::new();
        for index in 0..terrain.len() {
            let slope = bare.slope_tan(index);
            let in_bin = if bin + 2 == slope_edges.len() {
                slope >= lower_tan && slope <= upper_tan
            } else {
                slope >= lower_tan && slope < upper_tan
            };
            if in_bin {
                values.push(depth[index]);
            }
        }
        values.sort_by(f64::total_cmp);
        let count = values.len();
        let mean = if count > 0 {
            values.iter().sum::<f64>() / count as f64
        } else {
            0.0
        };
        let median = if count == 0 {
            0.0
        } else if count % 2 == 1 {
            values[count / 2]
        } else {
            0.5 * (values[count / 2 - 1] + values[count / 2])
        };
        let under5 = values.iter().filter(|&&d| d < 0.05).count();
        let under10 = values.iter().filter(|&&d| d < 0.10).count();
        slope_bins.push(SlopeBinReport {
            lower_deg: slope_edges[bin],
            upper_deg: slope_edges[bin + 1],
            cell_count: count,
            mean_depth_m: mean,
            median_depth_m: median,
            under_5cm_fraction: if count > 0 {
                under5 as f64 / count as f64
            } else {
                0.0
            },
            under_10cm_fraction: if count > 0 {
                under10 as f64 / count as f64
            } else {
                0.0
            },
        });
    }
    let visual_count = depth.iter().filter(|&&d| d >= 0.05).count();

    let spacing = terrain.dx().min(terrain.dy());
    let mut filtered = Vec::with_capacity(scales_m.len());
    for &scale in scales_m {
        let radius = ((scale * 0.5) / spacing).round().max(0.0) as usize;
        filtered.push(box_filtered(terrain, &depth, radius));
    }
    let mut bands = Vec::new();
    for band in 0..scales_m.len() - 1 {
        let mut sumsq = 0.0;
        let mut maximum = 0.0f64;
        for index in 0..terrain.len() {
            let value = filtered[band][index] - filtered[band + 1][index];
            sumsq += value * value;
            maximum = maximum.max(value.abs());
        }
        bands.push(ScaleBandReport {
            lower_m: scales_m[band],
            upper_m: scales_m[band + 1],
            rms_m: (sumsq / terrain.len() as f64).sqrt(),
            max_abs_m: maximum,
        });
    }

    let snow_heights = (0..terrain.len())
        .map(|index| f64::from(terrain.height_at_index(index)) + depth[index])
        .collect::<Vec<_>>();
    let snow_surface = SurfaceAnalysis::new(terrain, snow_heights);
    let mut bare_max_slope = 0.0f64;
    let mut snow_max_slope = 0.0f64;
    let mut max_slope_excess = 0.0f64;
    for index in 0..terrain.len() {
        let bare_slope = bare.slope_tan(index);
        let snow_slope = snow_surface.slope_tan(index);
        bare_max_slope = bare_max_slope.max(bare_slope);
        snow_max_slope = snow_max_slope.max(snow_slope);
        max_slope_excess = max_slope_excess.max(snow_slope - bare_slope);
    }

    Ok(SnowFeatureReport {
        cell_count: terrain.len(),
        snow_covered_fraction: covered as f64 / terrain.len() as f64,
        visually_snow_covered_fraction: visual_count as f64 / terrain.len() as f64,
        mean_depth_m: depth_sum / terrain.len() as f64,
        mean_covered_depth_m: if covered > 0 {
            depth_sum / covered as f64
        } else {
            0.0
        },
        max_depth_m: max_depth,
        mean_density_kg_m3: if mass_sum > 0.0 {
            density_weighted / mass_sum
        } else {
            0.0
        },
        mean_grain_radius_m: if mass_sum > 0.0 {
            grain_weighted / mass_sum
        } else {
            0.0
        },
        mean_crust: if mass_sum > 0.0 {
            crust_weighted / mass_sum
        } else {
            0.0
        },
        steep_bare_fraction_of_steep_cells: if steep > 0 {
            steep_bare as f64 / steep as f64
        } else {
            0.0
        },
        steep_under_10cm_fraction_of_steep_cells: if steep > 0 {
            steep_under_10cm as f64 / steep as f64
        } else {
            0.0
        },
        steep_mean_depth_m: if steep > 0 {
            steep_depth_sum / steep as f64
        } else {
            0.0
        },
        steep_median_depth_m: steep_median,
        steep_cell_fraction: steep as f64 / terrain.len() as f64,
        depth_thresholds,
        bare_max_slope_tan: bare_max_slope,
        snow_surface_max_slope_tan: snow_max_slope,
        snow_surface_max_slope_excess_tan: max_slope_excess,
        slope_bins,
        scale_bands: bands,
    })
}
