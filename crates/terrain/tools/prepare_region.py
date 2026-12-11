#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5", "rasterio==1.5.2"]
# ///
"""Reproject a bounded regional DEM into the terrain cooker's float32 raster."""

import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject


def dataset_path(path: Path) -> str:
    """Use single-raster ZIP downloads without unpacking a second copy."""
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

    width = max(2, math.ceil((east - west) * 3600 / args.arc_seconds))
    height = max(2, math.ceil((north - south) * 3600 / args.arc_seconds))
    transform = from_bounds(west, south, east, north, width, height)
    heights = np.full((height, width), np.nan, dtype=np.float32)
    for path in args.inputs:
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
                resampling=Resampling.bilinear,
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
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--source", required=True, help="Attribution and provenance for the source data")
    parser.add_argument("inputs", type=Path, nargs="+", help="GeoTIFFs or ZIPs, lowest priority first")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    try:
        prepare(args)
    except (ValueError, OSError, rasterio.errors.RasterioError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
