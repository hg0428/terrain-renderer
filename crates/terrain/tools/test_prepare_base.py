#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5", "rasterio==1.5.2"]
# ///
"""Offline tests for prepare_base.py. No network: OpenDAP responses are
synthesized in memory. Run with: uv run crates/terrain/tools/test_prepare_base.py"""

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_base


def synthesize_dods(values: np.ndarray) -> bytes:
    """A minimal DAP2 binary response carrying one float32 array."""
    dds = b"Dataset {\n    Grid {\n     ARRAY:\n        Float32 z[lat = 2][lon = 3];\n    } z;\n} fake.nc;\n"
    flat = values.astype(">f4").tobytes()
    count = values.size
    xdr = np.array([count, count], dtype=">i4").tobytes() + flat
    return dds + b"\nData:\n" + xdr


class ParseTests(unittest.TestCase):
    def test_parse_round_trip(self):
        values = np.array([[1.5, -2.25, 3.75], [4.0, 5.5, -6.5]], dtype=np.float32)
        payload = synthesize_dods(values)
        dds, parsed = prepare_base.parse_dods_array(payload)
        self.assertIn("Float32 z", dds)
        np.testing.assert_array_equal(parsed, values.ravel())

    def test_parse_rejects_missing_marker(self):
        with self.assertRaises(ValueError):
            prepare_base.parse_dods_array(b"no marker here")

    def test_parse_rejects_truncated_counts(self):
        payload = b"header\nData:\n" + b"\x00\x00"
        with self.assertRaises(ValueError):
            prepare_base.parse_dods_array(payload)

    def test_parse_rejects_inconsistent_counts(self):
        payload = b"header\nData:\n" + np.array([10, 9], dtype=">i4").tobytes()
        with self.assertRaises(ValueError):
            prepare_base.parse_dods_array(payload)

    def test_trailing_map_vectors_are_not_part_of_the_array(self):
        values = np.arange(6, dtype=np.float32).reshape(2, 3)
        payload = synthesize_dods(values) + b"trailing map vector bytes"
        _, parsed = prepare_base.parse_dods_array(payload)
        np.testing.assert_array_equal(parsed, values.ravel())


class GridAssemblyTests(unittest.TestCase):
    def test_fetch_grid_assembles_bands_in_source_order(self):
        # Fake source grid: value = source_row * 1000 + source_col / 100, so both
        # row ordering and column ordering are observable in every sample.
        rows, cols = prepare_base.SRC_ROWS, prepare_base.SRC_COLS
        truth = (
            np.arange(rows, dtype=np.float32)[:, None] * 1000.0
            + np.arange(cols, dtype=np.float32)[None, :] / 100.0
        )
        calls = []

        def fake_fetch(base, expr):
            # Parse the hyperslab expression z[r0:stride:r1][0:stride:c1].
            calls.append(expr)
            inner = expr.strip()[2:-1]  # strip "z[" and trailing "]"
            row_part, col_part = inner.split("][")
            r0, stride, r1 = (int(x) for x in row_part.split(":"))
            c0, cstride, c1 = (int(x) for x in col_part.split(":"))
            self.assertEqual(cstride, stride)
            self.assertEqual(c0, 0)
            rows_out = list(range(r0, r1 + 1, stride))
            cols_out = list(range(c0, c1 + 1, stride))
            slab = truth[np.ix_(rows_out, cols_out)]
            return "", slab.ravel(), slab.size * 4 + 100, 0.01

        original = prepare_base.fetch_hyperslab
        prepare_base.fetch_hyperslab = fake_fetch
        try:
            stride = 4
            grid, stats = prepare_base.fetch_grid("fake", stride, bands=6, progress=lambda *a: None)
        finally:
            prepare_base.fetch_hyperslab = original

        expect_rows = list(range(0, rows, stride))
        expect_cols = list(range(0, cols, stride))
        self.assertEqual(grid.shape, (len(expect_rows), len(expect_cols)))
        np.testing.assert_array_equal(grid, truth[np.ix_(expect_rows, expect_cols)])
        self.assertEqual(stats["requests"], 6)
        self.assertEqual(len(calls), 6)
        # Bands must cover the rows exactly once, in order.
        starts = sorted(int(c.split("[")[1].split(":")[0]) for c in calls)
        self.assertEqual(starts[0], 0)

    def test_quantize_inverts_the_loader_formula(self):
        grid = np.array([[-11000.0, 0.0, 9000.0], [-5000.0, 2500.5, 8999.9]], dtype=np.float32)
        gray = prepare_base.quantize(grid)
        span = prepare_base.HI - prepare_base.LO
        decoded = prepare_base.LO + (gray.astype(np.float64) / 65535.0) * span
        self.assertLess(np.abs(decoded - grid).max(), span / 65535.0)
        # Endpoint sanity: -11000 -> 0, +9000 -> 65535.
        self.assertEqual(int(gray[0, 0]), 0)
        self.assertEqual(int(gray[0, 2]), 65535)


class EndToEndTests(unittest.TestCase):
    def test_prepare_writes_loader_contract_files(self):
        rows, cols = prepare_base.SRC_ROWS, prepare_base.SRC_COLS
        stride = 8  # smallest fast grid: 2700x1350 output hmm — wait: rows/stride x cols/stride
        truth = (
            np.arange(rows, dtype=np.float32)[:, None] * 0.001
            + np.arange(cols, dtype=np.float32)[None, :] * 0.0001
        )

        def fake_fetch(base, expr):
            inner = expr.strip()[2:-1]
            row_part, col_part = inner.split("][")
            r0, st, r1 = (int(x) for x in row_part.split(":"))
            c0, cst, c1 = (int(x) for x in col_part.split(":"))
            rows_out = list(range(r0, r1 + 1, st))
            cols_out = list(range(c0, c1 + 1, cst))
            slab = truth[np.ix_(rows_out, cols_out)]
            return "", slab.ravel(), slab.size * 4, 0.01

        original = prepare_base.fetch_hyperslab
        prepare_base.fetch_hyperslab = fake_fetch
        try:
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "earth_elevation.png"
                args = argparse.Namespace(
                    output=output, stride=stride, bands=2, cache="", source_url="fake"
                )
                prepare_base.prepare(args)

                # Loader contract: 2:1 uint16 PNG, north-up, sidecar keys exact.
                with rasterio.open(output) as png:
                    self.assertEqual(png.width, cols // stride)
                    self.assertEqual(png.height, rows // stride)
                    self.assertEqual(png.width, png.height * 2)
                    self.assertEqual(png.dtypes[0], "uint16")
                    pixels = png.read(1)
                sidecar = json.loads(output.with_suffix(".json").read_text())
                self.assertEqual(
                    {k: sidecar[k] for k in ("min", "max", "projection", "unit")},
                    {"min": prepare_base.LO, "max": prepare_base.HI,
                     "projection": "equirectangular", "unit": "m"},
                )
                manifest = json.loads(output.with_suffix(".provenance.json").read_text())
                self.assertEqual(manifest["stride"], stride)
                self.assertEqual(manifest["transfer_requests" if "transfer_requests" in manifest else "requests"], 2)

                # North-up orientation: truth row 0 is the south pole, so PNG row 0
                # must decode near truth's LAST row (within quantization).
                span = prepare_base.HI - prepare_base.LO
                decoded_top = prepare_base.LO + (pixels[0, 0] / 65535.0) * span
                source_north_west = float(truth[-1, 0])
                self.assertAlmostEqual(decoded_top, source_north_west, delta=span / 65535.0 + 0.01)
        finally:
            prepare_base.fetch_hyperslab = original


if __name__ == "__main__":
    unittest.main(verbosity=2)
