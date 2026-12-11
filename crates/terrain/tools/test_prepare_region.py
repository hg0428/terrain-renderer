#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5", "rasterio==1.5.2"]
# ///
"""Tests for prepare_region.py, including the provenance manifest.

Run with: uv run crates/terrain/tools/test_prepare_region.py
Exit status 0 means every test passed. Uses only synthetic rasters written
into a temporary directory; no network access and no repository state.

The output grid uses a span of 1/32 degree at 7.03125 arc-seconds per sample so
the dimension math is exact in binary floating point: 16 x 16 pixels, centres on
multiples of 1/512 degree. Inputs are constant-value fields, so bilinear
resampling reads the constant exactly at every interior sample."""

import argparse
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import rasterio
from rasterio.transform import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_region

# W S E N output window: exactly 16 x 16 samples of 1/512 degree each.
BOUNDS = (10.0, 46.0, 10.03125, 46.03125)
ARC_SECONDS = 7.03125
STEP = 0.03125 / 16  # 1/512 degree


def write_geotiff(path: Path, west: float, south: float, east: float, north: float,
                  pixels: int, value: float) -> None:
    """A constant-value EPSG:4326 float32 GeoTIFF covering the given degree bounds."""
    write_geotiff_data(path, west, south, east, north,
                       np.full((pixels, pixels), value, dtype=np.float32))


def write_geotiff_data(path: Path, west: float, south: float, east: float, north: float,
                       data: np.ndarray) -> None:
    """An EPSG:4326 float32 GeoTIFF covering the given degree bounds, exact contents."""
    height, width = data.shape
    with rasterio.open(
        path, "w", driver="GTiff", width=width, height=height, count=1,
        crs="EPSG:4326", transform=from_bounds(west, south, east, north, width, height),
        dtype="float32",
    ) as dataset:
        dataset.write(data.astype(np.float32), 1)


def run_prepare(output: Path, inputs: list, bounds=BOUNDS, arc_seconds=ARC_SECONDS,
                resampling="bilinear") -> dict:
    args = argparse.Namespace(
        output=output, bounds=list(bounds), arc_seconds=arc_seconds,
        threads=1, source="test provenance", inputs=inputs, resampling=resampling,
    )
    prepare_region.prepare(args)
    with output.with_suffix(".json").open(encoding="utf-8") as file:
        return json.load(file)


class InputRoutingTests(unittest.TestCase):
    def test_virtual_and_remote_identifiers_pass_through_verbatim(self):
        for identifier in (
            "/vsicurl/https://example.invalid/cog.tif",
            "/vsis3/bucket/key.tif",
            "https://data.example.invalid/tile.tif",
        ):
            routed = prepare_region.as_input(identifier)
            self.assertIsInstance(routed, str)
            self.assertEqual(routed, identifier)
            self.assertEqual(prepare_region.dataset_path(routed), identifier)

    def test_local_paths_become_path_objects(self):
        routed = prepare_region.as_input("some/dir/tile.tif")
        self.assertIsInstance(routed, Path)
        self.assertEqual(routed, Path("some/dir/tile.tif"))

    def test_remote_inputs_are_never_downloaded_for_the_manifest(self):
        for identifier in (
            "/vsicurl/https://example.invalid/cog.tif",
            "https://data.example.invalid/tile.tif",
        ):
            record = prepare_region.input_record(prepare_region.as_input(identifier))
            self.assertEqual(record["name"], identifier)
            self.assertIsNone(record["bytes"])
            self.assertIsNone(record["sha256"])

    def test_local_file_is_hashed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tile.tif"
            payload = b"synthetic geotiff bytes" * 1000
            path.write_bytes(payload)
            record = prepare_region.input_record(prepare_region.as_input(str(path)))
            self.assertEqual(record["name"], str(path))
            self.assertEqual(record["bytes"], len(payload))
            self.assertEqual(record["sha256"], hashlib.sha256(payload).hexdigest())


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        # Two overlapping constant rasters: A west with 100 m, B east with 200 m.
        # The overlap is lon 10.008..10.016, lat 46.005..46.016.
        self.low = self.dir / "a-west.tif"
        self.high = self.dir / "b-east.tif"
        write_geotiff(self.low, 9.99, 45.99, 10.016, 46.016, 26, 100.0)
        write_geotiff(self.high, 10.008, 46.005, 10.03, 46.03, 22, 200.0)

    def output_pixels(self, output: Path, shape=(16, 16)) -> np.ndarray:
        return np.fromfile(output, dtype="<f4").reshape(shape)

    def test_grid_dimensions_and_sidecar_contract(self):
        output = self.dir / "region.f32"
        sidecar = run_prepare(output, [self.low, self.high])
        # 1/32 degree at 7.03125 arc-seconds is exactly 16 samples per axis.
        self.assertEqual((sidecar["width"], sidecar["height"]), (16, 16))
        self.assertEqual(sidecar["version"], 1)
        self.assertEqual(sidecar["coordinate_system"], "EPSG:4326")
        self.assertEqual(sidecar["units"], "m")
        self.assertEqual(sidecar["bounds"], list(BOUNDS))
        self.assertEqual(sidecar["source"], "test provenance")

    def test_priority_ordering(self):
        output = self.dir / "region.f32"
        run_prepare(output, [self.low, self.high])
        pixels = self.output_pixels(output)
        # Highest priority last: inside the overlap the 200 m raster wins.
        # col 2 lon 10.0049 (A only), col 7 lon 10.0146 (overlap),
        # col 14 lon 10.0283 (B only); row 10 lat 46.0107 inside all lat ranges.
        self.assertAlmostEqual(float(pixels[10, 2]), 100.0, places=4)
        self.assertAlmostEqual(float(pixels[10, 7]), 200.0, places=4)
        self.assertAlmostEqual(float(pixels[10, 14]), 200.0, places=4)
        # row 2 lat 46.0264, col 2: north of A's edge and west of B's edge.
        self.assertTrue(np.isnan(pixels[2, 2]))

    def test_provenance_records_inputs_in_priority_order(self):
        output = self.dir / "region.f32"
        sidecar = run_prepare(output, [self.low, self.high])
        inputs = sidecar["provenance"]["inputs"]
        self.assertEqual([entry["name"] for entry in inputs], [str(self.low), str(self.high)])
        for entry, path in zip(inputs, (self.low, self.high)):
            payload = path.read_bytes()
            self.assertEqual(entry["bytes"], len(payload))
            self.assertEqual(entry["sha256"], hashlib.sha256(payload).hexdigest())

    def test_reordered_inputs_change_both_raster_and_manifest(self):
        first = self.dir / "forward.f32"
        second = self.dir / "reversed.f32"
        run_prepare(first, [self.low, self.high])
        run_prepare(second, [self.high, self.low])
        # With the 100 m raster last it wins the overlap instead.
        self.assertAlmostEqual(float(self.output_pixels(first)[10, 7]), 200.0, places=4)
        self.assertAlmostEqual(float(self.output_pixels(second)[10, 7]), 100.0, places=4)
        with second.with_suffix(".json").open(encoding="utf-8") as file:
            inputs = json.load(file)["provenance"]["inputs"]
        self.assertEqual([entry["name"] for entry in inputs], [str(self.high), str(self.low)])

    def test_zip_input_hashes_the_archive_itself(self):
        archive = self.dir / "download.zip"
        with ZipFile(archive, "w") as zip_file:
            zip_file.write(self.low, arcname="inner-tile.tif")
        output = self.dir / "zipped.f32"
        sidecar = run_prepare(output, [archive, self.high])
        inputs = sidecar["provenance"]["inputs"]
        payload = archive.read_bytes()
        self.assertEqual(inputs[0]["name"], str(archive))
        self.assertEqual(inputs[0]["bytes"], len(payload))
        self.assertEqual(inputs[0]["sha256"], hashlib.sha256(payload).hexdigest())
        # The archive still feeds the raster: the A-only area reads 100 m.
        pixels = self.output_pixels(output)
        self.assertAlmostEqual(float(pixels[10, 2]), 100.0, places=4)

    def test_missing_inputs_leave_nan_gaps(self):
        output = self.dir / "gaps.f32"
        run_prepare(output, [self.high])  # covers only the eastern part
        pixels = self.output_pixels(output)
        self.assertTrue(np.isnan(pixels[10, 2]))  # outside every input
        self.assertAlmostEqual(float(pixels[10, 14]), 200.0, places=4)


class ResamplingTests(unittest.TestCase):
    """The regridding contract: average anti-aliases continuous downsampling,
    nearest never invents values, bilinear interpolates (default)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def output_pixels(self, output: Path, shape=(16, 16)) -> np.ndarray:
        return np.fromfile(output, dtype="<f4").reshape(shape)

    def test_average_block_averages_on_exact_integer_downsample(self):
        # Input is exactly 4x finer than the output grid over identical bounds,
        # with values equal to the source row index: output row r must read the
        # mean of source rows 4r..4r+3, i.e. 4r+1.5, in every column.
        rows = np.repeat(np.arange(64, dtype=np.float32)[:, None], 64, axis=1)
        source = self.dir / "ramp.tif"
        write_geotiff_data(source, *BOUNDS, rows)
        output = self.dir / "averaged.f32"
        run_prepare(output, [source], resampling="average")
        pixels = self.output_pixels(output)
        for row in range(16):
            for col in range(16):
                self.assertAlmostEqual(
                    float(pixels[row, col]), 4.0 * row + 1.5, places=3,
                    msg=f"row {row} col {col}",
                )

    def test_step_pattern_pins_average_and_bilinear_semantics(self):
        # Step at source row 33 of 64 (input 4x finer than output). Output row 8
        # covers rows 32..35 = [100, 300, 300, 300]:
        #  - average is the exact box mean: (100 + 300*3) / 4 = 250.
        #  - bilinear is GDAL's ratio-scaled tent, half-width 4 in source units
        #    around centre y=34.0: row weights 0.125/0.375/0.625/0.875/0.875/0.625/
        #    0.375/0.125 over rows 30..37, giving (1.125*100 + 2.875*300) / 4 = 243.75.
        # The two modes genuinely differ; both values are pinned so a GDAL behaviour
        # change or a wiring regression fails loudly instead of silently shifting data.
        step = np.full((64, 64), 100.0, dtype=np.float32)
        step[33:, :] = 300.0
        source = self.dir / "step.tif"
        write_geotiff_data(source, *BOUNDS, step)

        averaged = self.dir / "averaged.f32"
        run_prepare(averaged, [source], resampling="average")
        pixels = self.output_pixels(averaged)
        self.assertAlmostEqual(float(pixels[0, 8]), 100.0, places=3)   # rows 0..3 pure
        self.assertAlmostEqual(float(pixels[8, 8]), 250.0, places=3)   # exact box mean
        self.assertAlmostEqual(float(pixels[15, 8]), 300.0, places=3)  # rows 60..63 pure

        bilinear = self.dir / "bilinear.f32"
        run_prepare(bilinear, [source], resampling="bilinear")
        pixels = self.output_pixels(bilinear)
        self.assertAlmostEqual(float(pixels[8, 8]), 243.75, places=3)  # tent-filtered

    def test_nearest_never_invents_values(self):
        # Two-class input at 27x27 over the output window: incommensurate, so output
        # centres land at varied positions across the class boundary. Nearest must
        # only ever yield true input values.
        classes = np.full((27, 27), 10.0, dtype=np.float32)
        classes[:, 13:] = 20.0
        source = self.dir / "classes.tif"
        write_geotiff_data(source, *BOUNDS, classes)
        output = self.dir / "nearest.f32"
        run_prepare(output, [source], resampling="nearest")
        pixels = self.output_pixels(output)
        present = set(np.unique(pixels[np.isfinite(pixels)]).tolist())
        self.assertTrue(present.issubset({10.0, 20.0}), f"invented values: {present}")
        self.assertEqual(present, {10.0, 20.0})

    def test_bilinear_blends_the_same_class_boundary(self):
        # Companion control proving the nearest test is meaningful. Output col 7
        # centres land at source x = 12.65625 with downsample ratio 27/16 = 1.6875,
        # so GDAL's scaled tent weights the nearby columns 11/12/13 at
        # 0.31481/0.90741/0.5 (col 14 falls outside the half-width) — class-20
        # fraction 0.5/1.72222 = 0.29032, a blend of exactly 12.9032, not a class.
        classes = np.full((27, 27), 10.0, dtype=np.float32)
        classes[:, 13:] = 20.0
        source = self.dir / "classes.tif"
        write_geotiff_data(source, *BOUNDS, classes)
        output = self.dir / "blended.f32"
        run_prepare(output, [source], resampling="bilinear")
        pixels = self.output_pixels(output)
        finite = pixels[np.isfinite(pixels)]
        intermediates = [v for v in finite.tolist() if v not in (10.0, 20.0)]
        self.assertTrue(intermediates, "bilinear unexpectedly produced pure classes")
        self.assertAlmostEqual(float(pixels[8, 7]), 12.9032, delta=0.001)


if __name__ == "__main__":
    unittest.main(verbosity=2)
