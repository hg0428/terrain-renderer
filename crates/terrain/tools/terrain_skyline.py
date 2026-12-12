#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5"]
# ///
"""Terrain visibility and skyline geometry on the renderer's spherical planet.

Shared offline engine for the horizon coverage proof and the camera-fit
analysis. Everything is computed on the same sphere the renderer cooks into
(radius 6,371,000 m exactly, cook-elevation default), with heights in metres
above that sphere — which is how the cooked data is interpreted at runtime.
The geodetic truth (orthometric heights above the geoid, ellipsoidal figure)
differs from that model; the differences are quantified in the datum report
rather than hidden inside this engine.

Physics:
  - exact spherical elevation angles, no flat-earth approximation:
    tan(alpha) = ((R+h1)cos(theta) - (R+h0)) / ((R+h1)sin(theta)) with theta the
    central angle between observer and terrain point;
  - terrestrial refraction by the effective-radius method: replace R by
    R/(1-k) when bending the earth away beneath the ray. k = 0.13 is the
    standard visible-light coefficient; k = 0 is geometric only. The analysis
    treats k as an uncertainty parameter, never as a fitted constant.
  - direct geodesics on the sphere for marching rays.

The elevation grid reader consumes exactly the .f32/.json raster pairs written
by prepare_region.py (little-endian float32, EPSG:4326, cell-edge bounds), so
analysis runs on the same bytes the cooker consumes.
"""

import json
import math
from pathlib import Path

import numpy as np

EARTH_RADIUS_M = 6_371_000.0

# WGS84 ellipsoid constants, for the datum quantification only.
WGS84_A = 6_378_137.0
WGS84_F = 1.0 / 298.257223563


class ElevationGrid:
    """A bounded EPSG:4326 float32 raster in the prepare_region.py format.
    Rows run north-to-south; nodata is NaN and samples as NaN (never as zero)."""

    def __init__(self, f32_path: str | Path):
        f32_path = Path(f32_path)
        sidecar = json.loads(f32_path.with_suffix(".json").read_text())
        self.width = sidecar["width"]
        self.height = sidecar["height"]
        self.west, self.south, self.east, self.north = sidecar["bounds"]
        if sidecar.get("units") != "m" or sidecar.get("coordinate_system") != "EPSG:4326":
            raise ValueError(f"{f32_path}: unexpected sidecar contract")
        data = np.fromfile(f32_path, dtype="<f4")
        if data.size != self.width * self.height:
            raise ValueError(f"{f32_path}: size mismatch with sidecar")
        self.data = data.reshape(self.height, self.width)
        self.dx = (self.east - self.west) / self.width
        self.dy = (self.north - self.south) / self.height
        self.source = sidecar.get("source", "")

    @classmethod
    def from_array(cls, data: np.ndarray, west: float, south: float, east: float,
                   north: float, source: str = "array") -> "ElevationGrid":
        """Build a grid from an in-memory north-up array (row 0 = north edge),
        pixel-centre registration with cell edges at the bounds — the same
        contract as the on-disk raster pairs."""
        grid = cls.__new__(cls)
        grid.height, grid.width = data.shape
        grid.west, grid.south, grid.east, grid.north = west, south, east, north
        grid.data = np.ascontiguousarray(data, dtype=np.float32)
        grid.dx = (east - west) / grid.width
        grid.dy = (north - south) / grid.height
        grid.source = source
        return grid

    @classmethod
    def load_global_npy(cls, npy_path: str | Path) -> "ElevationGrid":
        """The prepare_base.py global cache: float32 rows in netCDF source order
        (south-to-north), which the PNG conversion flips north-up — mirror that
        here. Registration is the heightmap contract: pixel centres spanning
        lon -180..180 left-to-right, lat 90..-90 top-to-bottom."""
        raw = np.load(npy_path)
        north_up = raw[::-1]
        return cls.from_array(north_up, -180.0, -90.0, 180.0, 90.0,
                              source=f"global base cache {npy_path}")

    def contains(self, lat, lon) -> np.ndarray:
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        return (lat >= self.south) & (lat <= self.north) & (lon >= self.west) & (lon <= self.east)

    def sample(self, lat, lon) -> np.ndarray:
        """Bilinear elevation at lat/lon degrees with clamp-to-edge extrapolation.

        Pixel centres sit half a cell in from the edges. Inside the convex hull
        of the centres the value is true bilinear interpolation; in the outer
        half-cell ring (still inside the declared bounds) the interpolation
        coordinates clamp to the nearest centre line, i.e. the edge pixels
        extend constant outward — the same semantics as GPU clamp-to-edge
        texture addressing, so analysis agrees with runtime rendering at
        raster boundaries. Samples outside the bounds entirely, or whose
        corners touch NaN, return NaN."""
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        inside = (lat >= self.south) & (lat <= self.north) & (lon >= self.west) & (lon <= self.east)
        fx = (lon - self.west) / self.dx - 0.5
        fy = (self.north - lat) / self.dy - 0.5
        fx = np.clip(fx, 0.0, self.width - 1.0)
        fy = np.clip(fy, 0.0, self.height - 1.0)
        x0 = np.clip(np.floor(fx).astype(np.int64), 0, max(self.width - 2, 0))
        y0 = np.clip(np.floor(fy).astype(np.int64), 0, max(self.height - 2, 0))
        tx = fx - x0
        ty = fy - y0

        def corner(dx, dy):
            return self.data[y0 + dy, x0 + dx]

        c00, c10 = corner(0, 0), corner(1, 0)
        c01, c11 = corner(0, 1), corner(1, 1)
        finite = np.isfinite(c00) & np.isfinite(c10) & np.isfinite(c01) & np.isfinite(c11)
        top = c00 * (1.0 - tx) + c10 * tx
        bottom = c01 * (1.0 - tx) + c11 * tx
        value = top * (1.0 - ty) + bottom * ty
        return np.where(inside & finite, value, np.nan)

    def fill_nan(self, fill: float = 0.0) -> None:
        """Replace NaN samples in place. Coverage analysis uses fill=0 (sea
        level) so missing ocean tiles read as flat sea rather than holes."""
        np.nan_to_num(self.data, nan=fill, copy=False)


class CompositeGrid:
    """A priority-ordered stack of elevation grids, highest detail first —
    the offline mirror of how the cooker composites zones. Each sample reads
    the first layer that returns a finite value; layers beneath fill the gaps.
    The interface matches ElevationGrid so the skyline engine is agnostic."""

    def __init__(self, layers: list):
        if not layers:
            raise ValueError("CompositeGrid needs at least one layer")
        self.layers = list(layers)

    def sample(self, lat, lon) -> np.ndarray:
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        shape = np.broadcast(lat, lon).shape
        if self._layers_solid():
            return self._sample_priority(lat, lon, shape)
        out = np.full(shape, np.nan)
        remaining = np.ones(shape, dtype=bool)
        for layer in self.layers:
            if not remaining.any():
                break
            value = layer.sample(lat, lon)
            take = remaining & np.isfinite(value)
            out[take] = value[take]
            remaining &= ~np.isfinite(value)
        return out

    def _layers_solid(self) -> bool:
        """True when every layer is finite everywhere inside its own bounds —
        verified once per grid. Under that condition the priority winner is
        exactly the highest-priority layer whose bounds contain the point, so
        sampling needs one bilinear pass instead of one per layer. Verified
        data property of the validation rasters (all report 100% valid), not
        an assumption baked into the format."""
        if not hasattr(self, "_solid_cache"):
            solid = True
            for layer in self.layers:
                data = getattr(layer, "data", None)
                if data is None or not np.isfinite(data).all():
                    solid = False
                    break
            self._solid_cache = solid
        return self._solid_cache

    def _sample_priority(self, lat, lon, shape) -> np.ndarray:
        out = np.full(shape, np.nan)
        # Winner determination: the highest-priority layer whose bounds contain
        # each point. Containment masks are cheap boolean passes; each point is
        # then bilinearly interpolated exactly once, in its winning layer only.
        winner = np.full(shape, -1, dtype=np.int64)
        unassigned = np.ones(shape, dtype=bool)
        for index, layer in enumerate(self.layers):
            if not unassigned.any():
                break
            inside = layer.contains(lat, lon)
            take = inside & unassigned
            winner[take] = index
            unassigned &= ~inside
        for index, layer in enumerate(self.layers):
            sel = winner == index
            if not sel.any():
                continue
            value = layer.sample(lat[sel] if lat.shape == sel.shape else lat,
                                 lon[sel] if lon.shape == sel.shape else lon)
            out[sel] = value
        return out

    def sample_layer(self, lat, lon) -> np.ndarray:
        """Which layer (0 = highest priority) provides each sample; -1 where
        no layer covers. Used to attribute skyline points to resolution tiers."""
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        shape = np.broadcast(lat, lon).shape
        out = np.full(shape, -1, dtype=np.int64)
        remaining = np.ones(shape, dtype=bool)
        for index, layer in enumerate(self.layers):
            if not remaining.any():
                break
            value = layer.sample(lat, lon)
            take = remaining & np.isfinite(value)
            out[take] = index
            remaining &= ~np.isfinite(value)
        return out

    def contains(self, lat, lon) -> np.ndarray:
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        inside = np.zeros(np.broadcast(lat, lon).shape, dtype=bool)
        for layer in self.layers:
            inside |= layer.contains(lat, lon)
        return inside


def destination(lat_deg, lon_deg, azimuth_deg, angular_distance_rad):
    """Spherical direct geodesic. Vectorized in angular_distance and azimuth.
    Returns (lat, lon) in degrees."""
    lat1 = np.radians(lat_deg)
    az = np.radians(azimuth_deg)
    d = np.asarray(angular_distance_rad, dtype=np.float64)
    sin_lat2 = np.sin(lat1) * np.cos(d) + np.cos(lat1) * np.sin(d) * np.cos(az)
    lat2 = np.arcsin(np.clip(sin_lat2, -1.0, 1.0))
    lon2 = np.radians(lon_deg) + np.arctan2(
        np.sin(az) * np.sin(d) * np.cos(lat1), np.cos(d) - np.sin(lat1) * np.sin(lat2)
    )
    return np.degrees(lat2), np.degrees(lon2)


def elevation_angle(observer_height_m: float, terrain_height_m, central_angle_rad,
                    radius: float = EARTH_RADIUS_M):
    """Exact elevation angle (radians) of a terrain point above the observer's
    local horizontal plane. Positive is above horizontal. Vectorized."""
    r0 = radius + observer_height_m
    r1 = radius + np.asarray(terrain_height_m, dtype=np.float64)
    theta = np.asarray(central_angle_rad, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.arctan2(r1 * np.cos(theta) - r0, r1 * np.sin(theta))


def skyline(grid: ElevationGrid, lat: float, lon: float, observer_height_m: float,
            azimuths_deg: np.ndarray, max_range_m: float, step_m: float,
            refraction_k: float = 0.13, fill_nan_with_sea: bool = True):
    """The terrain skyline: for each azimuth, the maximum elevation angle of
    terrain out to max_range. Returns a dict of vectorized arrays:
      angle_rad    best (maximum) elevation angle per azimuth
      range_m      slant-range-projected distance to the skyline point
      height_m     terrain height at the skyline point
      lat/lon      skyline point coordinates
      horizon_angle_rad  elevation angle of the smooth-planet horizon per azimuth
      ray_exit     per azimuth: whether the marching ray left the grid before
                   reaching max_range (coverage diagnostic)
      angles_by_range    full 2D (range step x azimuth) angle field, for layer analysis

    Refraction uses effective radius R/(1-k) for the curvature geometry while
    heights stay orthometric-style offsets — the standard approximation.
    """
    radius = EARTH_RADIUS_M / (1.0 - refraction_k)
    azimuths_deg = np.asarray(azimuths_deg, dtype=np.float64)
    steps = np.arange(step_m, max_range_m + step_m, step_m)
    theta = steps / radius  # central angle per range step (small-angle exact on the sphere)
    n_az = azimuths_deg.size
    best_angle = np.full(n_az, -np.inf)
    best_step = np.zeros(n_az, dtype=np.int64)
    angles = np.full((steps.size, n_az), -np.inf)
    exit_step = np.full(n_az, -1, dtype=np.int64)
    ground = grid.sample(lat, lon)
    if not np.isfinite(ground):
        ground = 0.0 if fill_nan_with_sea else np.nan
    observer_ground = float(ground)

    for i, th in enumerate(theta):
        dist = steps[i]
        lats, lons = destination(lat, lon, azimuths_deg, th)
        h = grid.sample(lats, lons)
        inside = grid.contains(lats, lons)
        missing = ~np.isfinite(h) | ~inside
        if fill_nan_with_sea:
            h = np.where(np.isfinite(h), h, 0.0)
        newly_exited = missing & (exit_step < 0)
        exit_step[newly_exited] = i
        # Heights above the sphere use the same radius geometry as the renderer.
        angle = elevation_angle(observer_height_m, h, th, radius)
        angle = np.where(missing, -np.inf, angle)
        angles[i] = angle
        better = angle > best_angle
        best_angle = np.where(better, angle, best_angle)
        best_step = np.where(better, i, best_step)

    # Smooth-planet horizon dip at the observer's height: the tangent angle.
    horizon_angle = -math.acos(radius / (radius + observer_height_m))
    rows = best_step
    out_lat = np.full(n_az, np.nan)
    out_lon = np.full(n_az, np.nan)
    out_height = np.full(n_az, np.nan)
    finite_best = np.isfinite(best_angle)
    if finite_best.any():
        th_best = theta[rows[finite_best]]
        la, lo = destination(lat, lon, azimuths_deg[finite_best], th_best)
        out_lat[finite_best] = la
        out_lon[finite_best] = lo
        out_height[finite_best] = grid.sample(la, lo)
    return {
        "angle_rad": best_angle,
        "range_m": steps[rows],
        "height_m": out_height,
        "lat": out_lat,
        "lon": out_lon,
        "horizon_angle_rad": np.full(n_az, horizon_angle),
        "ray_exit_step": exit_step,
        "angles_by_range": angles,
        "steps_m": steps,
        "observer_ground_m": observer_ground,
    }


def visible_horizon_range(observer_height_m: float, terrain_height_m: float,
                          refraction_k: float = 0.13) -> float:
    """Maximum range (m) at which terrain of the given height is geometrically
    visible from the observer height, over a smooth effective-radius sphere:
    the sum of the two tangent distances."""
    radius = EARTH_RADIUS_M / (1.0 - refraction_k)

    def tangent(h):
        return math.sqrt((radius + h) ** 2 - radius ** 2)

    return tangent(max(observer_height_m, 0.0)) + tangent(max(terrain_height_m, 0.0))
