//! Connected metric terrain grids and their geographic projection.
//!
//! Snow transport is simulated on one connected row-major grid. Rows run south to north and
//! columns west to east. Cell centres are the physical sample points; this matches the input
//! elevation rasters while avoiding the fiction that transport happens independently inside
//! cooked terrain pages.

use std::io;
use std::path::Path;

use glam::DVec3;
use serde::{Deserialize, Serialize};
use terrain::regional::RegionalHeightmap;

/// Earth-reference radius used by the existing terrain recipes, in metres.
pub const DEFAULT_RADIUS_M: f64 = 6_371_000.0;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// Geographic longitude/latitude crop in degrees. The bounds are inclusive outer edges.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GeoCrop {
    /// Western longitude edge, degrees east.
    pub west: f64,
    /// Southern latitude edge, degrees north.
    pub south: f64,
    /// Eastern longitude edge, degrees east.
    pub east: f64,
    /// Northern latitude edge, degrees north.
    pub north: f64,
}

impl GeoCrop {
    /// Validates finite non-empty bounds.
    pub fn validate(self) -> io::Result<Self> {
        if !self.west.is_finite()
            || !self.south.is_finite()
            || !self.east.is_finite()
            || !self.north.is_finite()
            || self.west >= self.east
            || self.south >= self.north
            || self.west < -180.0
            || self.east > 180.0
            || self.south < -90.0
            || self.north > 90.0
        {
            return Err(invalid("invalid geographic crop bounds"));
        }
        Ok(self)
    }

    /// Crop centre as `(longitude, latitude)` in degrees.
    pub fn centre(self) -> (f64, f64) {
        (
            0.5 * (self.west + self.east),
            0.5 * (self.south + self.north),
        )
    }

    /// Expands the crop by the same absolute angle in every direction.
    pub fn expanded(self, degrees: f64) -> Self {
        Self {
            west: self.west - degrees,
            south: self.south - degrees,
            east: self.east + degrees,
            north: self.north + degrees,
        }
    }
}

/// Spherical transverse-Mercator frame used to give the connected simulation grid metric axes.
///
/// The frame is conformal on the sphere. Around a tens-of-kilometres alpine crop its scale error
/// is orders of magnitude below the input DEM spacing, while still using exact inverse/forward
/// spherical formulae rather than a degree-to-metres constant.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeoProjection {
    /// Spherical body radius in metres.
    pub radius_m: f64,
    /// Projection central longitude in degrees.
    pub origin_lon_deg: f64,
    /// Projection origin latitude in degrees. `(x, y) = (0, 0)` is this longitude/latitude.
    pub origin_lat_deg: f64,
}

impl GeoProjection {
    /// Constructs a frame after validating finite geographic inputs.
    pub fn new(radius_m: f64, origin_lon_deg: f64, origin_lat_deg: f64) -> io::Result<Self> {
        if !radius_m.is_finite()
            || radius_m <= 0.0
            || !origin_lon_deg.is_finite()
            || !origin_lat_deg.is_finite()
            || !(-180.0..=180.0).contains(&origin_lon_deg)
            || !(-90.0..=90.0).contains(&origin_lat_deg)
        {
            return Err(invalid("invalid geographic projection frame"));
        }
        Ok(Self {
            radius_m,
            origin_lon_deg,
            origin_lat_deg,
        })
    }

    /// Projects longitude/latitude in degrees to local east/north metres.
    pub fn forward(&self, lon_deg: f64, lat_deg: f64) -> (f64, f64) {
        let lat = lat_deg.to_radians();
        let dlon = (lon_deg - self.origin_lon_deg).to_radians();
        let lat0 = self.origin_lat_deg.to_radians();
        let (sin_lat, cos_lat) = lat.sin_cos();
        let (sin_dlon, cos_dlon) = dlon.sin_cos();
        let b = cos_lat * sin_dlon;
        // atanh(b): the spherical transverse Mercator easting, before the radius scale.
        let x = self.radius_m * 0.5 * ((1.0 + b) / (1.0 - b)).ln();
        let y = self.radius_m * ((sin_lat / cos_lat) / cos_dlon).atan() - self.radius_m * lat0;
        (x, y)
    }

    /// Inverse of [`GeoProjection::forward`], returning `(longitude, latitude)` in degrees.
    pub fn inverse(&self, x: f64, y: f64) -> (f64, f64) {
        let xi = x / self.radius_m;
        let d = y / self.radius_m + self.origin_lat_deg.to_radians();
        let cosh_xi = xi.cosh();
        let lat = (d.sin() / cosh_xi).clamp(-1.0, 1.0).asin();
        let dlon = xi.sinh().atan2(d.cos());
        (self.origin_lon_deg + dlon.to_degrees(), lat.to_degrees())
    }

    /// Direction on the renderer's cube-sphere body for longitude/latitude in degrees.
    pub fn direction(lon_deg: f64, lat_deg: f64) -> DVec3 {
        let (sin_lat, cos_lat) = lat_deg.to_radians().sin_cos();
        let (sin_lon, cos_lon) = lon_deg.to_radians().sin_cos();
        DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat)
    }

    /// Inverse longitude/latitude in degrees for a body-local unit direction.
    pub fn lon_lat(direction: DVec3) -> (f64, f64) {
        (
            direction.y.atan2(direction.x).to_degrees(),
            direction
                .z
                .atan2(direction.x.hypot(direction.y))
                .to_degrees(),
        )
    }
}

/// Geographic provenance attached to a metric grid.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GeoFrame {
    /// Projection for grid coordinates.
    pub projection: GeoProjection,
    /// Requested longitude/latitude crop represented by the grid.
    pub crop: GeoCrop,
}

/// A connected rectangular terrain grid in metric coordinates.
#[derive(Debug, Clone)]
pub struct TerrainGrid {
    width: usize,
    height: usize,
    dx: f64,
    dy: f64,
    x0: f64,
    y0: f64,
    heights: Vec<f32>,
    geo: Option<GeoFrame>,
}

impl TerrainGrid {
    /// Builds a grid from south-to-north row-major cell-centre elevations.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        width: usize,
        height: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
        heights: Vec<f32>,
        geo: Option<GeoFrame>,
    ) -> io::Result<Self> {
        if width == 0
            || height == 0
            || !dx.is_finite()
            || !dy.is_finite()
            || dx <= 0.0
            || dy <= 0.0
            || !x0.is_finite()
            || !y0.is_finite()
        {
            return Err(invalid("invalid terrain grid dimensions or spacing"));
        }
        let expected = width
            .checked_mul(height)
            .ok_or_else(|| invalid("terrain grid dimensions overflow"))?;
        if heights.len() != expected {
            return Err(invalid(format!(
                "terrain grid expected {expected} elevations, got {}",
                heights.len()
            )));
        }
        if heights.iter().any(|z| !z.is_finite()) {
            return Err(invalid("terrain grid contains non-finite elevation"));
        }
        Ok(Self {
            width,
            height,
            dx,
            dy,
            x0,
            y0,
            heights,
            geo,
        })
    }

    /// Cells along x (east).
    pub fn width(&self) -> usize {
        self.width
    }

    /// Cells along y (north).
    pub fn height(&self) -> usize {
        self.height
    }

    /// Cell spacing east/west in metres.
    pub fn dx(&self) -> f64 {
        self.dx
    }

    /// Cell spacing north/south in metres.
    pub fn dy(&self) -> f64 {
        self.dy
    }

    /// Western outer edge in local projection metres.
    pub fn x0(&self) -> f64 {
        self.x0
    }

    /// Southern outer edge in local projection metres.
    pub fn y0(&self) -> f64 {
        self.y0
    }

    /// Eastern outer edge in local projection metres.
    pub fn x1(&self) -> f64 {
        self.x0 + self.width as f64 * self.dx
    }

    /// Northern outer edge in local projection metres.
    pub fn y1(&self) -> f64 {
        self.y0 + self.height as f64 * self.dy
    }

    /// Cell area in square metres. The transverse-Mercator scale variation over the intended
    /// alpine crops is small enough that the offline budget uses this fixed cell area; the
    /// measured conservation error is reported rather than hidden.
    pub fn cell_area(&self) -> f64 {
        self.dx * self.dy
    }

    /// Number of cells.
    pub fn len(&self) -> usize {
        self.heights.len()
    }

    /// Whether the grid has no cells. Always false after validation, but provided for `clippy`.
    pub fn is_empty(&self) -> bool {
        self.heights.is_empty()
    }

    /// Geographic frame, when this is georeferenced terrain.
    pub fn geo(&self) -> Option<GeoFrame> {
        self.geo
    }

    /// South-to-north row-major cell-centre bare elevations in metres.
    pub fn heights(&self) -> &[f32] {
        &self.heights
    }

    /// Flat row-major index for cell `(x, y)`.
    pub fn index(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    /// Cell-centre position in local metres.
    pub fn cell_position(&self, x: usize, y: usize) -> (f64, f64) {
        (
            self.x0 + (x as f64 + 0.5) * self.dx,
            self.y0 + (y as f64 + 0.5) * self.dy,
        )
    }

    /// Continuous fractional cell coordinates. Integer parts index cell centres offset by half
    /// a cell. A position exactly at a cell centre has a fractional part of zero.
    pub fn continuous_cell_coordinates(&self, x: f64, y: f64) -> (f64, f64) {
        ((x - self.x0) / self.dx - 0.5, (y - self.y0) / self.dy - 0.5)
    }

    /// Whether a metric position lies inside the outer grid boundary.
    pub fn contains(&self, x: f64, y: f64) -> bool {
        x >= self.x0 && x < self.x1() && y >= self.y0 && y < self.y1()
    }

    /// Elevation at a cell index.
    pub fn height_at_index(&self, index: usize) -> f32 {
        self.heights[index]
    }

    /// Bilinear bare-ground height at a metric position, or `None` when all contributing
    /// samples lie outside the grid. Positions near the border use the in-domain weights only;
    /// transport code accounts for any mass whose interpolation weight leaves the domain.
    pub fn sample_height(&self, x: f64, y: f64) -> Option<f64> {
        sample_scalar(self, &self.heights, x, y)
    }

    /// Bilinear sample of an arbitrary cell-centred scalar field. See [`TerrainGrid::sample_height`].
    pub fn sample_field(&self, field: &[f64], x: f64, y: f64) -> Option<f64> {
        sample_scalar_f64(self, field, x, y)
    }

    /// Metric position for longitude/latitude in degrees, if georeferenced.
    pub fn project_lon_lat(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        self.geo.and_then(|geo| {
            let xy = geo.projection.forward(lon_deg, lat_deg);
            (xy.0.is_finite() && xy.1.is_finite()).then_some(xy)
        })
    }

    /// Longitude/latitude in degrees for a metric position, if georeferenced.
    pub fn inverse_lon_lat(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        self.geo.map(|geo| geo.projection.inverse(x, y))
    }

    /// Direction on the planet for a metric position, if georeferenced.
    pub fn direction_at(&self, x: f64, y: f64) -> Option<DVec3> {
        self.inverse_lon_lat(x, y)
            .map(|(lon, lat)| GeoProjection::direction(lon, lat))
    }

    /// Metric position for a planet direction, if georeferenced.
    pub fn project_direction(&self, direction: DVec3) -> Option<(f64, f64)> {
        let (lon, lat) = GeoProjection::lon_lat(direction);
        self.project_lon_lat(lon, lat)
    }

    /// Loads a regional little-endian-f32 raster and resamples it into the metric simulation grid.
    ///
    /// The raster sidecar format is the one consumed by `terrain::regional`: EPSG:4326 outer
    /// bounds, north-up pixel centres, metres of elevation and NaN for missing data. Heights use
    /// the same continuous Catmull-Rom reconstruction as terrain cooking rather than a second
    /// interpolation implementation. The metric grid is sampled in transverse-Mercator
    /// coordinates. Missing input is an error: silently filling holes would hide a mass/terrain
    /// boundary condition in the snow budget.
    pub fn load_regional(
        raster_path: &Path,
        crop: GeoCrop,
        spacing_m: f64,
        radius_m: f64,
    ) -> io::Result<Self> {
        crop.validate()?;
        if !spacing_m.is_finite() || spacing_m <= 0.0 {
            return Err(invalid(
                "simulation grid spacing must be positive and finite",
            ));
        }
        let raster = RegionalHeightmap::load(raster_path)?;
        let [raster_west, raster_south, raster_east, raster_north] = raster.bounds_degrees();
        let expanded = crop.expanded(0.000_001);
        if expanded.west < raster_west
            || expanded.east > raster_east
            || expanded.south < raster_south
            || expanded.north > raster_north
        {
            return Err(invalid(format!(
                "snow crop ({}, {}, {}, {}) is outside raster bounds ({}, {}, {}, {})",
                crop.west,
                crop.south,
                crop.east,
                crop.north,
                raster_west,
                raster_south,
                raster_east,
                raster_north
            )));
        }
        let (clon, clat) = crop.centre();
        let projection = GeoProjection::new(radius_m, clon, clat)?;
        // Project corners and edge centres. Meridian curvature is small over an alpine crop but
        // the extra points keep the rectangular metric domain conservative.
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for (lon, lat) in [
            (crop.west, crop.south),
            (crop.west, crop.north),
            (crop.east, crop.south),
            (crop.east, crop.north),
            (clon, crop.south),
            (clon, crop.north),
            (crop.west, clat),
            (crop.east, clat),
            (clon, clat),
        ] {
            let (x, y) = projection.forward(lon, lat);
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let width = ((max_x - min_x) / spacing_m).ceil().max(1.0) as usize;
        let height = ((max_y - min_y) / spacing_m).ceil().max(1.0) as usize;
        let mut heights = Vec::with_capacity(width * height);
        for y in 0..height {
            let py = min_y + (y as f64 + 0.5) * spacing_m;
            for x in 0..width {
                let px = min_x + (x as f64 + 0.5) * spacing_m;
                let (lon, lat) = projection.inverse(px, py);
                let z = raster.survey_height_lon_lat(lon, lat).ok_or_else(|| {
                    invalid(format!(
                        "regional raster has a missing elevation at lon {lon:.8}, lat {lat:.8}"
                    ))
                })?;
                heights.push(z as f32);
            }
        }
        Self::new(
            width,
            height,
            spacing_m,
            spacing_m,
            min_x,
            min_y,
            heights,
            Some(GeoFrame { projection, crop }),
        )
    }
}

fn sample_scalar(grid: &TerrainGrid, field: &[f32], x: f64, y: f64) -> Option<f64> {
    let (cx, cy) = grid.continuous_cell_coordinates(x, y);
    let ix = cx.floor() as isize;
    let iy = cy.floor() as isize;
    let fx = cx - ix as f64;
    let fy = cy - iy as f64;
    let taps = [
        (ix, iy, (1.0 - fx) * (1.0 - fy)),
        (ix.saturating_add(1), iy, fx * (1.0 - fy)),
        (ix, iy.saturating_add(1), (1.0 - fx) * fy),
        (ix.saturating_add(1), iy.saturating_add(1), fx * fy),
    ];
    let mut value = 0.0;
    let mut weight_sum = 0.0;
    for (tx, ty, weight) in taps {
        if weight == 0.0 {
            continue;
        }
        if tx >= 0 && ty >= 0 && (tx as usize) < grid.width && (ty as usize) < grid.height {
            value += f64::from(field[ty as usize * grid.width + tx as usize]) * weight;
            weight_sum += weight;
        }
    }
    (weight_sum > 0.0).then_some(value / weight_sum)
}

fn sample_scalar_f64(grid: &TerrainGrid, field: &[f64], x: f64, y: f64) -> Option<f64> {
    let (cx, cy) = grid.continuous_cell_coordinates(x, y);
    let ix = cx.floor() as isize;
    let iy = cy.floor() as isize;
    let fx = cx - ix as f64;
    let fy = cy - iy as f64;
    let taps = [
        (ix, iy, (1.0 - fx) * (1.0 - fy)),
        (ix.saturating_add(1), iy, fx * (1.0 - fy)),
        (ix, iy.saturating_add(1), (1.0 - fx) * fy),
        (ix.saturating_add(1), iy.saturating_add(1), fx * fy),
    ];
    let mut value = 0.0;
    let mut weight_sum = 0.0;
    for (tx, ty, weight) in taps {
        if weight == 0.0 {
            continue;
        }
        if tx >= 0 && ty >= 0 && (tx as usize) < grid.width && (ty as usize) < grid.height {
            value += field[ty as usize * grid.width + tx as usize] * weight;
            weight_sum += weight;
        }
    }
    (weight_sum > 0.0).then_some(value / weight_sum)
}

/// Bilinear interpolation weights for a metric position. Out-of-range signed indices are
/// preserved so mass-transfer callers can split interior portions from boundary exports.
/// Saturating index arithmetic also makes astronomically far projection positions harmless.
pub fn bilinear_cell_weights(grid: &TerrainGrid, x: f64, y: f64) -> [(isize, isize, f64); 4] {
    let (cx, cy) = grid.continuous_cell_coordinates(x, y);
    let ix = cx.floor() as isize;
    let iy = cy.floor() as isize;
    let fx = cx - ix as f64;
    let fy = cy - iy as f64;
    [
        (ix, iy, (1.0 - fx) * (1.0 - fy)),
        (ix.saturating_add(1), iy, fx * (1.0 - fy)),
        (ix, iy.saturating_add(1), (1.0 - fx) * fy),
        (ix.saturating_add(1), iy.saturating_add(1), fx * fy),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transverse_mercator_round_trips_in_alpine_range() {
        let projection = GeoProjection::new(DEFAULT_RADIUS_M, 11.65, 46.45).unwrap();
        for (lon, lat) in [
            (11.65, 46.45),
            (11.60, 46.40),
            (11.72, 46.52),
            (11.55, 46.55),
        ] {
            let (x, y) = projection.forward(lon, lat);
            let (out_lon, out_lat) = projection.inverse(x, y);
            assert!((out_lon - lon).abs() < 1e-9, "lon {out_lon} != {lon}");
            assert!((out_lat - lat).abs() < 1e-9, "lat {out_lat} != {lat}");
        }
    }
}
