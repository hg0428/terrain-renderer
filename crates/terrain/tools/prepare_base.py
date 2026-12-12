#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5", "rasterio==1.5.2"]
# ///
"""Fetch ETOPO 2022 global relief through the NOAA THREDDS OpenDAP service and
write the terrain cooker's equirectangular 16-bit base PNG + JSON sidecar.

The cooker's Heightmap loader (crates/terrain/src/heightmap.rs) requires:
  - a grayscale 16-bit PNG with width exactly twice height, north-up;
  - pixels treated as sample centres: lon -180+(x+0.5)*360/W, lat 90-(y+0.5)*180/H;
  - a sidecar with min/max in metres, projection "equirectangular", unit "m".

ETOPO 2022 60 arcsec is a cell-centred grid (centres at half-cell offset), so a
stride-N hyperslab of it lands EXACTLY on the loader's pixel-centre convention
for a PNG of 21600/N x 10800/N pixels: no resampling, no half-pixel shift, just
a row flip (the netCDF lat array runs south-to-north, PNG rows north-to-south).

--stride 1 is the production recipe (21600x10800 PNG, ~933 MB transfer, the
full-resolution grid). Larger strides are validation-grade subsamples: every
output pixel is a true source sample, not an average, which is documented and
accepted for validation only. Transfer bytes and wall time are measured and
printed, and the raw grid is cached so re-runs never re-fetch.

License: ETOPO 2022 unrestricted release — free for all uses per the NOAA NCEI
user guide; acknowledgement requested. Cite doi:10.25921/fd45-gt74.
"""

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import rasterio

SURFACE_NC = (
    "https://www.ngdc.noaa.gov/thredds/dodsC/global/ETOPO2022/60s/"
    "60s_surface_elev_netcdf/ETOPO_2022_v1_60s_N90W180_surface.nc"
)
GEOID_NC = (
    "https://www.ngdc.noaa.gov/thredds/dodsC/global/ETOPO2022/60s/"
    "60s_geoid_netcdf/ETOPO_2022_v1_60s_N90W180_geoid.nc"
)
# Source grid: lat[10800] lon[21600], centres lat=-90+(j+0.5)/60 deg, lon=-180+(i+0.5)/60 deg.
SRC_ROWS, SRC_COLS = 10800, 21600

# Quantization range for the PNG. Spans Challenger Deep to Everest with margin;
# 20000 m / 65535 = 0.305 m per LSB, negligible against base-level vertex spacing.
LO, HI = -11000.0, 9000.0


def parse_dods_array(payload: bytes) -> tuple[str, np.ndarray]:
    """Split a DAP2 binary response into its DDS header text and the first grid
    array's values (XDR: big-endian int32 count twice, then count big-endian
    float32 values, row-major). Map coordinate vectors may follow; they are not
    part of the array."""
    marker = payload.find(b"\nData:\n")
    if marker < 0:
        raise ValueError("not a DAP2 binary response: no Data: marker")
    dds = payload[:marker].decode("latin1")
    raw = payload[marker + len(b"\nData:\n"):]
    if len(raw) < 8:
        raise ValueError("truncated DAP2 data section")
    count1, count2 = np.frombuffer(raw[:8], dtype=">i4")
    if count1 != count2 or count1 <= 0 or 8 + 4 * count1 > len(raw):
        raise ValueError(f"inconsistent XDR array counts {count1}/{count2} in {len(raw)} bytes")
    values = np.frombuffer(raw[8:8 + 4 * count1], dtype=">f4")
    return dds, values


def fetch_hyperslab(base: str, expr: str) -> tuple[str, np.ndarray, int, float]:
    """One OpenDAP binary request; returns (dds, values, transfer bytes, seconds).
    Retries interrupted transfers: the request is stateless, so a retry simply
    refetches the whole hyperslab. Measured bytes count complete payloads only;
    a flaky network's partial transfers are uncounted overhead on top."""
    url = f"{base}.dods?" + urllib.request.quote(expr, safe="")
    start = time.time()
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                payload = response.read()
            dds, values = parse_dods_array(payload)
            elapsed = time.time() - start
            return dds, values, len(payload), elapsed
        except Exception as error:  # noqa: BLE001 — retried deliberately, then raised
            last_error = error
            time.sleep(2.0 * (attempt + 1))
    raise ValueError(f"hyperslab failed after 4 attempts: {last_error}")


def fetch_grid(base: str, stride: int, bands: int, progress) -> tuple[np.ndarray, dict]:
    """Fetch the whole z grid at the given stride in a few latitude bands.
    Returns the grid in source order (south-to-north rows) plus transfer stats."""
    rows = len(range(0, SRC_ROWS, stride))
    cols = len(range(0, SRC_COLS, stride))
    grid = np.empty((rows, cols), dtype=np.float32)
    stats = {"bytes": 0, "seconds": 0.0, "requests": 0}
    edges = [round(b * rows / bands) for b in range(bands + 1)]
    for band in range(bands):
        row0, row1 = edges[band], edges[band + 1]
        # Convert output row indices back to source indices.
        src0, src1 = row0 * stride, row1 * stride - 1
        expr = f"z[{src0}:{stride}:{src1}][0:{stride}:{SRC_COLS - 1}]"
        _, values, nbytes, elapsed = fetch_hyperslab(base, expr)
        expect = (row1 - row0) * cols
        if values.size != expect:
            raise ValueError(f"band {band}: expected {expect} values, got {values.size}")
        grid[row0:row1] = values.reshape(row1 - row0, cols)
        stats["bytes"] += nbytes
        stats["seconds"] += elapsed
        stats["requests"] += 1
        progress(band + 1, bands, stats)
    return grid, stats


def quantize(grid_north_up: np.ndarray) -> np.ndarray:
    scaled = np.clip((grid_north_up - LO) / (HI - LO), 0.0, 1.0)
    return np.round(scaled * 65535.0).astype(np.uint16)


def write_png(png_path: Path, gray16: np.ndarray) -> None:
    height, width = gray16.shape
    if height * 2 != width:
        raise ValueError(f"grid {width}x{height} is not 2:1")
    with rasterio.open(
        png_path, "w", driver="PNG", width=width, height=height, count=1, dtype="uint16",
    ) as dst:
        dst.write(gray16, 1)


def prepare(args: argparse.Namespace) -> dict:
    rows = len(range(0, SRC_ROWS, args.stride))
    cols = len(range(0, SRC_COLS, args.stride))
    cache = Path(args.cache) if args.cache else None

    if cache is not None and cache.exists():
        grid = np.load(cache)
        if grid.shape != (rows, cols):
            raise ValueError(f"cache shape {grid.shape} does not match stride {args.stride}")
        stats = {"bytes": 0, "seconds": 0.0, "requests": 0, "cached": True}
        print(f"using cached grid {cache} ({cache.stat().st_size / 1e6:.1f} MB)")
    else:
        def progress(done, total, st):
            print(f"band {done}/{total}: {st['bytes'] / 1e6:.1f} MB in {st['seconds']:.0f}s", flush=True)

        print(f"fetching ETOPO 2022 at stride {args.stride} ({cols}x{rows} samples)")
        grid, stats = fetch_grid(args.source_url, args.stride, args.bands, progress)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, grid)
            print(f"cached raw grid at {cache}")

    # Source rows run south-to-north; the PNG needs north-to-south. Missing data
    # is not expected in ETOPO (global land+bathymetry); any fill values map to 0 m.
    grid = np.nan_to_num(grid, nan=0.0)
    north_up = grid[::-1].copy()
    gray16 = quantize(north_up)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_png(args.output, gray16)
    sidecar = {
        "min": LO,
        "max": HI,
        "projection": "equirectangular",
        "unit": "m",
    }
    sidecar_path = args.output.with_suffix(".json")
    with sidecar_path.open("w", encoding="utf-8") as file:
        json.dump(sidecar, file, indent=2)
        file.write("\n")

    manifest = {
        "product": "ETOPO 2022 v1 60s surface (ice surface), unrestricted release",
        "source_url": args.source_url,
        "stride": args.stride,
        "grid_sha256": hashlib.sha256(grid.tobytes()).hexdigest(),
        "transfer_bytes": stats["bytes"],
        "transfer_seconds": round(stats["seconds"], 1),
        "requests": stats["requests"],
        "cached": bool(stats.get("cached")),
        "registration": "cell-centred source; centres coincide exactly with PNG pixel centres",
        "vertical_datum": "EGM2008 (orthometric); heights are metres above the geoid",
        "license": "free for all uses per NOAA NCEI ETOPO 2022 user guide; cite doi:10.25921/fd45-gt74",
        "quantization": f"{LO}..{HI} m over 65535 levels ({(HI - LO) / 65535:.3f} m/LSB)",
        "note": "stride > 1 is a validation subsample (true samples, not averages); production uses stride 1",
    }
    manifest_path = args.output.with_suffix(".provenance.json")
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")

    h, w = north_up.shape
    print(
        f"{args.output}: {w}x{h} PNG, transfer {stats['bytes'] / 1e6:.1f} MB in "
        f"{stats['seconds']:.0f}s, grid sha256 {manifest['grid_sha256'][:16]}…"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="output PNG path (2:1 is enforced)")
    parser.add_argument("--stride", type=int, default=1, help="source subsample stride; 1 = production full resolution")
    parser.add_argument("--bands", type=int, default=8, help="number of latitude bands fetched in sequence")
    parser.add_argument("--cache", type=str, default="", help="raw grid cache .npy; reuses it if present")
    parser.add_argument("--source-url", default=SURFACE_NC)
    args = parser.parse_args()
    if args.stride < 1 or SRC_ROWS % args.stride or SRC_COLS % args.stride:
        parser.error("--stride must be positive and divide 10800 and 21600 exactly")
    if args.bands < 1:
        parser.error("--bands must be positive")
    if not args.cache:
        args.cache = str(args.output.with_suffix(f".stride{args.stride}.npy"))
    prepare(args)


if __name__ == "__main__":
    main()
