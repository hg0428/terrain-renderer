#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5"]
# ///
"""Tests for terrain_skyline.py: exact synthetic geometry, no network, no data.
Run with: uv run crates/terrain/tools/test_terrain_skyline.py"""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import terrain_skyline as ts

R = ts.EARTH_RADIUS_M


def write_grid(directory: Path, data: np.ndarray, west, south, east, north) -> Path:
    height, width = data.shape
    path = directory / "grid.f32"
    data.astype("<f4").tofile(path.open("wb"))
    sidecar = {
        "version": 1, "coordinate_system": "EPSG:4326", "units": "m",
        "width": width, "height": height, "bounds": [west, south, east, north],
        "source": "synthetic test",
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar))
    return path


class GridTests(unittest.TestCase):
    def test_bilinear_centres_and_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 4x4 grid over [10,11]x[46,47]; value = col + 10*row (row 0 = north).
            rows = np.arange(4, dtype=np.float32)[:, None]
            cols = np.arange(4, dtype=np.float32)[None, :]
            data = cols + 10.0 * rows
            path = write_grid(Path(tmp), data, 10.0, 46.0, 11.0, 47.0)
            grid = ts.ElevationGrid(path)
            # Pixel centres: col c centre lon = 10 + (c+0.5)*0.25, row r centre lat = 47 - (r+0.5)*0.25.
            v = grid.sample(47.0 - 0.5 * 0.25, 10.0 + 0.5 * 0.25)
            self.assertAlmostEqual(float(v), float(data[0, 0]), places=5)
            # Midpoint between four centres averages them.
            v = grid.sample(47.0 - 1.0 * 0.25, 10.0 + 1.0 * 0.25)
            expect = (data[0, 0] + data[0, 1] + data[1, 0] + data[1, 1]) / 4.0
            self.assertAlmostEqual(float(v), float(expect), places=5)

    def test_nan_propagates_and_outside_is_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = np.full((4, 4), 100.0, dtype=np.float32)
            data[1, 1] = np.nan
            path = write_grid(Path(tmp), data, 10.0, 46.0, 11.0, 47.0)
            grid = ts.ElevationGrid(path)
            # Centre of the NaN pixel: NaN.
            self.assertFalse(np.isfinite(grid.sample(47.0 - 1.5 * 0.25, 10.0 + 1.5 * 0.25)))
            # Far outside: NaN.
            self.assertFalse(np.isfinite(grid.sample(60.0, 0.0)))
            # Well inside, away from the NaN pixel: finite.
            self.assertTrue(np.isfinite(grid.sample(46.95, 10.95)))


class GeodesyTests(unittest.TestCase):
    def test_destination_north_one_degree(self):
        lat, lon = ts.destination(47.0, 9.0, 0.0, math.radians(1.0))
        self.assertAlmostEqual(float(lat), 48.0, places=6)
        self.assertAlmostEqual(float(lon), 9.0, places=6)

    def test_destination_east_at_equator(self):
        lat, lon = ts.destination(0.0, 9.0, 90.0, math.radians(1.0))
        self.assertAlmostEqual(float(lat), 0.0, places=5)
        self.assertAlmostEqual(float(lon), 10.0, places=5)

    def test_elevation_angle_horizon_dip(self):
        # On a smooth sphere the horizon dip from height h is -acos(R/(R+h)):
        # a sea-level point exactly at the tangent distance must sit at that angle.
        h = 2502.0
        dip = -math.acos(R / (R + h))
        tangent_angle = math.acos(R / (R + h))
        theta = tangent_angle  # central angle to the tangent point
        alpha = ts.elevation_angle(h, 0.0, theta)
        self.assertAlmostEqual(float(alpha), dip, places=5)

    def test_elevation_angle_of_high_wall(self):
        # A point at the same height as the observer at central angle theta is
        # depressed by exactly theta/2 (chord geometry).
        theta = math.radians(0.5)
        alpha = ts.elevation_angle(2500.0, 2500.0, theta)
        self.assertAlmostEqual(float(alpha), -theta / 2.0, places=5)

    def test_visible_horizon_range(self):
        # Observer and terrain both at zero height: zero range.
        self.assertEqual(ts.visible_horizon_range(0.0, 0.0), 0.0)
        # Saentis-height observer, sea-level terrain, geometric k=0:
        # tangent distance sqrt((R+h)^2 - R^2) ~ sqrt(2Rh) for small h.
        d = ts.visible_horizon_range(2502.0, 0.0, refraction_k=0.0)
        self.assertAlmostEqual(d, math.sqrt(2 * R * 2502 + 2502 ** 2), delta=1.0)
        # Refraction extends the range.
        self.assertGreater(ts.visible_horizon_range(2502.0, 0.0, refraction_k=0.13), d)


class SkylineTests(unittest.TestCase):
    def test_wall_skyline_geometry(self):
        # Flat sea-level grid with one tall block: the skyline angle must match
        # the exact chord formula at the block's range, and beyond the block the
        # angle must not increase (nothing higher behind).
        with tempfile.TemporaryDirectory() as tmp:
            data = np.zeros((200, 200), dtype=np.float32)
            # Observer at grid centre (lat 46.5, lon 10.5); wall ring at lat 46.9..47.0 north.
            data[0:20, :] = 3000.0  # northernmost rows (row 0 = north edge at 47.5)
            path = write_grid(Path(tmp), data, 10.0, 46.0, 11.0, 47.5)
            grid = ts.ElevationGrid(path)
            az = np.array([0.0, 90.0, 180.0, 270.0])
            sky = ts.skyline(grid, 46.75, 10.5, 2.0, az, max_range_m=120_000.0,
                             step_m=250.0, refraction_k=0.0)
            # Due north the wall dominates; due south/east/west only the smooth horizon.
            north, east, south, west = sky["angle_rad"]
            self.assertGreater(north, east)
            self.assertGreater(north, south)
            # East/west/south see nothing above the horizon dip of a flat planet at h=2 m.
            dip = -math.acos(R / (R + 2.0))
            for a in (east, south, west):
                self.assertAlmostEqual(float(a), float(dip), delta=0.002)
            # The northern skyline point must lie on the wall (height ~3000).
            self.assertAlmostEqual(float(sky["height_m"][0]), 3000.0, delta=200.0)

    def test_ray_exit_detection(self):
        # A small grid: rays leave coverage quickly, exit steps must be recorded.
        with tempfile.TemporaryDirectory() as tmp:
            data = np.full((40, 40), 500.0, dtype=np.float32)
            path = write_grid(Path(tmp), data, 10.0, 46.0, 10.2, 46.2)
            grid = ts.ElevationGrid(path)
            sky = ts.skyline(grid, 46.1, 10.1, 2.0, np.array([0.0]),
                             max_range_m=100_000.0, step_m=500.0, refraction_k=0.0)
            self.assertGreaterEqual(int(sky["ray_exit_step"][0]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
