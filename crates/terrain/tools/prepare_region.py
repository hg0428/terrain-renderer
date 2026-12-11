#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5", "rasterio==1.5.2"]
# ///
"""Reproject a bounded regional DEM into the terrain cooker's float32 raster.

The JSON sidecar records a provenance manifest for licence auditing: every input
in priority order with its byte size and SHA-256 content hash. Hashes are computed
only for regular local files. URLs and GDAL virtual paths are recorded verbatim
with a null hash, since hashing them would mean downloading them whole.

Resampling modes, verified against rasterio/GDAL warp behaviour: bilinear (the
default) interpolates with a tent kernel whose width scales with the downsample
ratio, so it partially anti-aliases but over-weights the footprint centre and
under-weights its edges; average is the exact box mean over each output sample's
source footprint and is the correct aggregation when downsampling continuous data
(elevation, coverage fractions) well beyond 1:1; nearest never invents values and
is required for categorical rasters, where blended class ids are nonsense."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject


def as_input(value: str | Path) -> str | Path:
    """Keep GDAL virtual paths and URLs as verbatim strings; everything else is a
    local file path. pathlib normalizes the slashes in `/vsicurl/https://…`, so
    virtual identifiers must never round-trip through Path."""
    text = str(value)
    if text.startswith("/vsi") or "://" in text:
        return text
    return Path(text)


def dataset_path(path: str | Path) -> str:
    """Use single-raster ZIP downloads without unpacking a second copy."""
    if isinstance(path, str):
        return path
    if path.suffix.lower() != ".zip":
        return str(path)
    with ZipFile(path) as archive:
        members = [
            name for name in archive.namelist()
            if Path(name).suffix.lower() in (".tif", ".tiff")
        ]
    if len(members) != 1:
        raise ValueError(f"{path}: expected one GeoTIFF in the ZIP")
    return f"zip://{path.resolve()}!{members[0]}"


def input_record(path: str | Path) -> dict:
    """Provenance for one input. Local files are content-hashed; anything else is
    recorded by its identifier alone so that remote or virtual rasters are never
    pulled in whole just for the manifest."""
    record = {"name": str(path), "bytes": None, "sha256": None}
    if isinstance(path, Path) and os.path.isfile(path):
        digest = hashlib.sha256()
        with open(path, "rb") as file:
            for chunk in iter(lambda: file.read(1 << 20), b""):
                digest.update(chunk)
        record["bytes"] = os.path.getsize(path)
        record["sha256"] = digest.hexdigest()
    return record


def prepare(args: argparse.Namespace) -> None:
    west, south, east, north = args.bounds
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("expected nonwrapping W S E N bounds in degrees")
    if not math.isfinite(args.arc_seconds) or args.arc_seconds <= 0:
        raise ValueError("--arc-seconds must be positive")
    if args.output.suffix != ".f32":
        raise ValueError("output must have a .f32 extension")

    sidecar = args.output.with_suffix(".json")
    if args.output.exists() or sidecar.exists():
        raise ValueError(f"{args.output} or its sidecar already exists")

    inputs = [as_input(value) for value in args.inputs]
    width = max(2, math.ceil((east - west) * 3600 / args.arc_seconds))
    height = max(2, math.ceil((north - south) * 3600 / args.arc_seconds))
    transform = from_bounds(west, south, east, north, width, height)
    heights = np.full((height, width), np.nan, dtype=np.float32)
    for path in inputs:
        with rasterio.open(dataset_path(path)) as dataset:
            if dataset.crs is None:
                raise ValueError(f"{path}: GeoTIFF must declare its coordinate system")
            layer = np.full(heights.shape, np.nan, dtype=np.float32)
            reproject(
                rasterio.band(dataset, 1),
                layer,
                dst_transform=transform,
                dst_crs="EPSG:4326",
                dst_nodata=np.nan,
                resampling=Resampling[args.resampling],
                num_threads=args.threads,
            )
            np.copyto(heights, layer, where=np.isfinite(layer))

    valid = np.isfinite(heights)
    if not valid.any():
        raise ValueError("no valid elevation samples in the selected bounds")
    metadata = {
        "version": 1,
        "coordinate_system": "EPSG:4326",
        "units": "m",
        "width": width,
        "height": height,
        "bounds": [west, south, east, north],
        "source": args.source,
        "provenance": {"inputs": [input_record(path) for path in inputs]},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        heights.astype("<f4", copy=False).tofile(file)
    # The cooker only recognizes the raster after the sidecar is present.
    with sidecar.open("x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")
    print(
        f"{width} × {height} height samples, {valid.mean():.1%} valid, "
        f"{np.nanmin(heights):.1f} to {np.nanmax(heights):.1f} m"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bounds", nargs=4, type=float, metavar=("W", "S", "E", "N"), required=True)
    parser.add_argument("--arc-seconds", type=float, default=0.3)
    parser.add_argument(
        "--resampling",
        choices=["bilinear", "average", "nearest"],
        default="bilinear",
        help="bilinear interpolates with a ratio-scaled tent kernel (near-1:1 "
        "regridding); average is the exact footprint box mean (correct when "
        "downsampling continuous data); nearest preserves class ids (required "
        "for categorical rasters)",
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--source", required=True, help="Attribution and provenance for the source data")
    parser.add_argument(
        "inputs",
        nargs="+",
        help="GeoTIFFs or ZIPs, lowest priority first; /vsicurl/ and URL inputs pass through verbatim",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    try:
        prepare(args)
    except (ValueError, OSError, rasterio.errors.RasterioError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
