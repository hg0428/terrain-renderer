//! Deterministic terrain/snow-surface morphology used by formation processes.

use crate::grid::TerrainGrid;
use crate::state::SnowColumns;

/// Finite-difference morphology of a single-valued surface on the connected grid.
#[derive(Debug, Clone)]
pub struct SurfaceAnalysis {
    /// Surface heights in metres, row-major.
    pub height: Vec<f64>,
    /// Eastward height gradient, dimensionless metres/metre.
    pub grad_x: Vec<f64>,
    /// Northward height gradient, dimensionless metres/metre.
    pub grad_y: Vec<f64>,
    /// Laplacian in 1/m. Negative values are locally convex crests in a height field; `relief_m`
    /// is usually the more intuitive crest measure.
    pub laplacian: Vec<f64>,
    /// Height minus the mean of its axis neighbours, in metres. Positive is a crest/ridge.
    pub relief_m: Vec<f64>,
}

impl SurfaceAnalysis {
    /// Analyses bare terrain.
    pub fn bare(grid: &TerrainGrid) -> Self {
        let height = grid
            .heights()
            .iter()
            .map(|&z| f64::from(z))
            .collect::<Vec<_>>();
        Self::new(grid, height)
    }

    /// Analyses ground plus snow depth.
    pub fn snow_surface(grid: &TerrainGrid, columns: &SnowColumns) -> Self {
        let height = (0..grid.len())
            .map(|index| f64::from(grid.height_at_index(index)) + columns.depth(index))
            .collect::<Vec<_>>();
        Self::new(grid, height)
    }

    /// Analyses an already assembled row-major height field.
    pub fn new(grid: &TerrainGrid, height: Vec<f64>) -> Self {
        let width = grid.width();
        let height_count = grid.height();
        let dx = grid.dx();
        let dy = grid.dy();
        let mut grad_x = vec![0.0; height.len()];
        let mut grad_y = vec![0.0; height.len()];
        let mut laplacian = vec![0.0; height.len()];
        let mut relief_m = vec![0.0; height.len()];
        for y in 0..height_count {
            for x in 0..width {
                let index = y * width + x;
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(width - 1);
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(height_count - 1);
                let im = y * width + xm;
                let ip = y * width + xp;
                let jm = ym * width + x;
                let jp = yp * width + x;
                let span_x = (xp - xm) as f64 * dx;
                let span_y = (yp - ym) as f64 * dy;
                grad_x[index] = if span_x > 0.0 {
                    (height[ip] - height[im]) / span_x
                } else {
                    0.0
                };
                grad_y[index] = if span_y > 0.0 {
                    (height[jp] - height[jm]) / span_y
                } else {
                    0.0
                };
                let d2x = if x > 0 && x + 1 < width {
                    (height[ip] - 2.0 * height[index] + height[im]) / (dx * dx)
                } else {
                    0.0
                };
                let d2y = if y > 0 && y + 1 < height_count {
                    (height[jp] - 2.0 * height[index] + height[jm]) / (dy * dy)
                } else {
                    0.0
                };
                laplacian[index] = d2x + d2y;
                let mut neighbour_sum = 0.0;
                let mut neighbour_count = 0.0;
                if x > 0 {
                    neighbour_sum += height[im];
                    neighbour_count += 1.0;
                }
                if x + 1 < width {
                    neighbour_sum += height[ip];
                    neighbour_count += 1.0;
                }
                if y > 0 {
                    neighbour_sum += height[jm];
                    neighbour_count += 1.0;
                }
                if y + 1 < height_count {
                    neighbour_sum += height[jp];
                    neighbour_count += 1.0;
                }
                relief_m[index] = if neighbour_count > 0.0 {
                    height[index] - neighbour_sum / neighbour_count
                } else {
                    0.0
                };
            }
        }
        Self {
            height,
            grad_x,
            grad_y,
            laplacian,
            relief_m,
        }
    }

    /// Slope gradient magnitude (rise over horizontal run).
    pub fn slope_tan(&self, index: usize) -> f64 {
        self.grad_x[index].hypot(self.grad_y[index])
    }

    /// Up slope direction projected along a unit wind vector `(east, north)`. Positive means the
    /// wind travels up the surface, so the face is windward.
    pub fn windward_gradient(&self, index: usize, wind_x: f64, wind_y: f64) -> f64 {
        self.grad_x[index] * wind_x + self.grad_y[index] * wind_y
    }
}

/// Bilinear sample of a row-major height field. Weights outside the domain are omitted and the
/// result is renormalised; callers that move mass use the unnormalised weight split separately.
pub fn sample_height(grid: &TerrainGrid, height: &[f64], x: f64, y: f64) -> Option<f64> {
    grid.sample_field(height, x, y)
}

/// Smooth a scalar field with a fixed-radius axis-aligned box filter. The implementation uses an
/// integral image and a fixed row/column order. It is used for broad morphology, never as a hidden
/// mass-transport step.
pub fn box_filtered(grid: &TerrainGrid, input: &[f64], radius_cells: usize) -> Vec<f64> {
    let width = grid.width();
    let height = grid.height();
    let stride = width + 1;
    let mut integral = vec![0.0; (width + 1) * (height + 1)];
    for y in 0..height {
        let mut row = 0.0;
        for x in 0..width {
            row += input[y * width + x];
            integral[(y + 1) * stride + x + 1] = integral[y * stride + x + 1] + row;
        }
    }
    let mut out = vec![0.0; input.len()];
    for y in 0..height {
        let y0 = y.saturating_sub(radius_cells);
        let y1 = (y + radius_cells + 1).min(height);
        for x in 0..width {
            let x0 = x.saturating_sub(radius_cells);
            let x1 = (x + radius_cells + 1).min(width);
            let sum = integral[y1 * stride + x1]
                - integral[y0 * stride + x1]
                - integral[y1 * stride + x0]
                + integral[y0 * stride + x0];
            out[y * width + x] = sum / ((x1 - x0) * (y1 - y0)) as f64;
        }
    }
    out
}
