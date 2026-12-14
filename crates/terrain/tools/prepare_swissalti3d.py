#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5", "rasterio==1.5.2"]
# ///
"""Build a regional raster for the terrain cooker from swissALTI3D 2 m over a large area.

prepare_region.py reprojects every input into a full-size output, which is fine for a
hundred tiles and too slow for thousands. This tool:

1. lists the 2 m GeoTIFF of every 1 km LV95 tile intersecting the bounds through the
   swisstopo STAC API, keeping the newest survey year of each tile;
2. downloads them in parallel into --cache (existing files are kept);
3. box-averages each tile by --block on its own LV95 grid and mosaics the result;
4. reprojects that mosaic once to EPSG:4326 at --arc-seconds (bilinear, near 1:1).

Tiles outside Switzerland do not exist; those samples are NaN, and the cooker falls back to
the next raster there. Licence: free including commercial use, redistribution allowed,
attribution "Source: Federal Office of Topography swisstopo" mandatory.
"""

import argparse
import concurrent.futures as futures
import json
import math
import os
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import Resampling, reproject

STAC = "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissalti3d/items"
TILE_M = 1000
TILE_PX = 500


def list_tiles(bounds):
    """(tile key 'EEEE-NNNN', year, href) for the newest 2 m GeoTIFF of each tile."""
    url = f"{STAC}?bbox={','.join(str(v) for v in bounds)}&limit=100"
    newest = {}
    while url:
        with urllib.request.urlopen(url, timeout=120) as response:
            page = json.load(response)
        for feature in page.get("features", []):
            _, year, key = feature["id"].split("_")
            for name, asset in feature.get("assets", {}).items():
                if name.endswith("_2_2056_5728.tif") and (key not in newest or year > newest[key][0]):
                    newest[key] = (year, asset["href"])
        url = next((link["href"] for link in page.get("links", []) if link.get("rel") == "next"), None)
    return sorted((key, year, href) for key, (year, href) in newest.items())


def download(href, cache):
    path = cache / href.rsplit("/", 1)[1]
    if not path.exists():
        part = path.with_suffix(".part")
        with urllib.request.urlopen(href, timeout=300) as response, open(part, "wb") as file:
            while chunk := response.read(1 << 20):
                file.write(chunk)
        part.rename(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bounds", nargs=4, type=float, metavar=("W", "S", "E", "N"), required=True)
    parser.add_argument("--arc-seconds", type=float, default=0.3)
    parser.add_argument("--block", type=int, default=4, help="2 m samples averaged per output side on the LV95 grid")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()
    sidecar = args.output.with_suffix(".json")
    if args.output.suffix != ".f32" or args.output.exists() or sidecar.exists():
        parser.error("choose an unused .f32 output and sidecar")
    if TILE_PX % args.block:
        parser.error("--block must divide 500")

    tiles = list_tiles(args.bounds)
    print(f"{len(tiles)} tiles", flush=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    with futures.ThreadPoolExecutor(args.jobs) as pool:
        paths = list(pool.map(lambda t: download(t[2], args.cache), tiles))
    total = sum(p.stat().st_size for p in paths)
    print(f"downloaded {total / 1e9:.2f} GB", flush=True)

    keys = [tuple(int(v) for v in key.split("-")) for key, _, _ in tiles]
    e0, e1 = min(k[0] for k in keys), max(k[0] for k in keys) + 1
    n0, n1 = min(k[1] for k in keys), max(k[1] for k in keys) + 1
    per = TILE_PX // args.block
    mosaic = np.full(((n1 - n0) * per, (e1 - e0) * per), np.nan, dtype=np.float32)
    for (e, n), path in zip(keys, paths):
        with rasterio.open(path) as dataset:
            if dataset.width != TILE_PX or dataset.height != TILE_PX or dataset.res != (2.0, 2.0):
                raise ValueError(f"{path}: expected a 500 x 500 tile at 2 m")
            heights = dataset.read(1, masked=True).filled(np.nan).astype(np.float32)
        block = heights.reshape(per, args.block, per, args.block).mean(axis=(1, 3))
        y, x = (n1 - 1 - n) * per, (e - e0) * per
        mosaic[y:y + per, x:x + per] = block
    print(f"mosaic {mosaic.shape[1]} x {mosaic.shape[0]} at {2 * args.block} m", flush=True)

    west, south, east, north = args.bounds
    width = math.ceil((east - west) * 3600 / args.arc_seconds)
    height = math.ceil((north - south) * 3600 / args.arc_seconds)
    out = np.full((height, width), np.nan, dtype=np.float32)
    reproject(
        mosaic, out,
        src_transform=from_origin(e0 * TILE_M, n1 * TILE_M, 2.0 * args.block, 2.0 * args.block),
        src_crs="EPSG:2056", src_nodata=np.nan,
        dst_transform=from_bounds(west, south, east, north, width, height),
        dst_crs="EPSG:4326", dst_nodata=np.nan,
        resampling=Resampling.bilinear, num_threads=os.cpu_count() or 4,
    )
    valid = np.isfinite(out)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        out.astype("<f4", copy=False).tofile(file)
    metadata = {
        "version": 1, "coordinate_system": "EPSG:4326", "units": "m",
        "width": width, "height": height, "bounds": [west, south, east, north],
        "source": f"Source: Federal Office of Topography swisstopo (swissALTI3D), modified: "
                  f"{2 * args.block} m box mean on LV95, then bilinear to {args.arc_seconds} arcsec",
        "provenance": {"inputs": [{"name": href, "bytes": p.stat().st_size, "year": year}
                                  for (_, year, href), p in zip(tiles, paths)]},
    }
    with sidecar.open("x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=1)
        file.write("\n")
    print(f"{width} x {height} samples, {valid.mean():.1%} valid, "
          f"{np.nanmin(out):.1f} to {np.nanmax(out):.1f} m")


if __name__ == "__main__":
    main()
