#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Build the validation-scale elevation rasters around the Säntis through
windowed /vsicurl/ reads — no tile mirroring, exact transfer bytes measured.

This is the validation-grade driver. It prepares two regional rasters with
prepare_region.py as a subprocess (CPL_CURL_VERBOSE=YES) and parses the curl
range requests to measure transferred bytes exactly:

  wide:  Copernicus DEM GLO-90 at native 3 arcsec over the alpine visibility
         envelope — represents the production zone-B layer (which uses GLO-30
         at 1 arcsec; see docs/research/alpine-snow-datasets.md). GLO-90 shares
         the GLO-30 licence and EGM2008 vertical datum.
  near:  swissALTI3D 2 m block-averaged to 0.3 arcsec over a small crop centred
         on the summit — validates the national-DTM ingest path (EPSG:2056
         reprojection, LN02 datum, explicit nodata) exactly as production
         zone C will use it, at validation scale.

Licenses (rechecked 2026-12-12 against the dataset plan's citations):
  GLO-90/GLO-30: free licence, reproduction/distribution/adaptation granted;
  notice "© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018
  provided under COPERNICUS by the European Union and ESA; all rights reserved".
  swissALTI3D: free incl. commercial, redistribution allowed, attribution
  "Source: Federal Office of Topography swisstopo" mandatory.

Outputs go to target/regional-elevation/ and a build report json records the
measured bytes, seconds, tile counts and commands.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

RENDERER = Path(__file__).resolve().parents[3]
TOOLS = Path(__file__).resolve().parent
OUT_DIR = RENDERER / "target" / "regional-elevation"
REPORT = OUT_DIR / "saentis-validation-build.json"

GLO90_URL = (
    "https://copernicus-dem-90m.s3.eu-central-1.amazonaws.com/"
    "Copernicus_DSM_COG_30_N{lat:02d}_00_E{lon:03d}_00_DEM/"
    "Copernicus_DSM_COG_30_N{lat:02d}_00_E{lon:03d}_00_DEM.tif"
)
GLO30_URL = (
    "https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com/"
    "Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM/"
    "Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM.tif"
)
GLO90_NOTICE = (
    "produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and © Airbus Defence and "
    "Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; "
    "all rights reserved"
)
SWISS_NOTICE = (
    "Source: Federal Office of Topography swisstopo (swissALTI3D), "
    "modified: block-averaged to 0.3 arcsec"
)

# Validation envelope: the full alpine visibility envelope from the dataset plan.
WIDE_BOUNDS = (5.5, 44.5, 13.5, 48.6)
WIDE_ARCSEC = 3.0
# Validation mid belt: GLO-30 at native 1 arcsec around the summit — the actual
# production zone-B resolution, over a reduced area so the byte cost stays at
# validation scale. Serves the boundary-continuity measurement against both
# the wide GLO-90 mosaic and the swissALTI3D crop, and the mid-field detail
# of the camera fit.
MID_BOUNDS = (8.5, 46.9, 10.2, 47.6)
MID_ARCSEC = 1.0
# Validation near crop: summit-centred, deliberately small for byte budget.
NEAR_BOUNDS = (9.30, 47.21, 9.39, 47.29)
NEAR_ARCSEC = 0.3
SAENTIS = (47.2494, 9.3433)  # lat, lon

RANGE_RE = re.compile(r"Range: bytes=(\d+)-(\d+)")


def glo_tile_urls(template: str, west: float, south: float, east: float, north: float) -> list[str]:
    """Copernicus DEM tile URLs covering the envelope. A tile is needed whenever
    its 1 degree square intersects the bounds; edges exactly on integer degrees
    do not pull in the next tile."""
    import math
    lat0, lat1 = math.floor(south), math.ceil(north) - 1
    lon0, lon1 = math.floor(west), math.ceil(east) - 1
    urls = []
    for lat in range(lat0, lat1 + 1):
        for lon in range(lon0, lon1 + 1):
            urls.append("/vsicurl/" + template.format(lat=lat, lon=lon))
    return urls


def swissalti3d_urls(west: float, south: float, east: float, north: float) -> list[str]:
    """Resolve swissALTI3D 2 m COG asset URLs intersecting the bbox through the
    swisstopo STAC API. Tiles are 1 km2 in LV95; several survey years tile the
    crop and the STAC bbox query returns each intersecting item once."""
    items_url = (
        "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissalti3d/"
        f"items?bbox={west},{south},{east},{north}&limit=200"
    )
    urls = []
    with urllib.request.urlopen(items_url, timeout=60) as response:
        payload = json.load(response)
    for feature in payload.get("features", []):
        for key, asset in feature.get("assets", {}).items():
            if key.endswith("_2_2056_5728.tif"):
                urls.append("/vsicurl/" + asset["href"])
    return sorted(set(urls))


def run_prepare(name: str, output: Path, bounds, arcsec: float, resampling: str | None,
                source_notice: str, inputs: list[str]) -> dict:
    command = [
        "uv", "run", str(TOOLS / "prepare_region.py"),
        "--output", str(output),
        "--bounds", *(str(v) for v in bounds),
        "--arc-seconds", str(arcsec),
        "--source", source_notice,
    ]
    if resampling:
        command += ["--resampling", resampling]
    command += inputs
    env = dict(os.environ, CPL_CURL_VERBOSE="YES")
    started = time.time()
    with open(output.parent / f"{name}.curl.log", "w") as log:
        proc = subprocess.run(
            command, cwd=RENDERER, env=env, stdout=subprocess.PIPE, stderr=log,
            text=True, timeout=7200,
        )
    elapsed = time.time() - started
    log_text = (output.parent / f"{name}.curl.log").read_text(errors="replace")
    bytes_total = sum(int(b) - int(a) + 1 for a, b in RANGE_RE.findall(log_text))
    requests = len(RANGE_RE.findall(log_text))
    record = {
        "name": name,
        "command": " ".join(command[:20]) + (" …" if len(command) > 20 else ""),
        "inputs": len(inputs),
        "exit_code": proc.returncode,
        "stdout": proc.stdout.strip(),
        "seconds": round(elapsed, 1),
        "transfer_bytes": bytes_total,
        "transfer_mb": round(bytes_total / 1e6, 1),
        "range_requests": requests,
    }
    if proc.returncode != 0:
        record["stderr_tail"] = log_text[-2000:]
    elif output.exists():
        record["output_bytes"] = output.stat().st_size
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide", action="store_true", help="build the wide GLO-90 raster")
    parser.add_argument("--mid", action="store_true", help="build the mid GLO-30 belt raster")
    parser.add_argument("--near", action="store_true", help="build the near swissALTI3D raster")
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    if not (args.wide or args.mid or args.near):
        parser.error("choose --wide, --mid and/or --near")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    report = {}
    if args.report.exists():
        report = json.loads(args.report.read_text())

    if args.wide:
        inputs = glo_tile_urls(GLO90_URL, *WIDE_BOUNDS)
        print(f"wide: {len(inputs)} GLO-90 tiles over {WIDE_BOUNDS}", flush=True)
        rec = run_prepare(
            "saentis-wide", OUT_DIR / "saentis-wide.f32", WIDE_BOUNDS, WIDE_ARCSEC,
            None, GLO90_NOTICE, inputs,
        )
        print(json.dumps({k: v for k, v in rec.items() if k != "stderr_tail"}, indent=1), flush=True)
        report["wide"] = rec

    if args.mid:
        inputs = glo_tile_urls(GLO30_URL, *MID_BOUNDS)
        print(f"mid: {len(inputs)} GLO-30 tiles over {MID_BOUNDS}", flush=True)
        rec = run_prepare(
            "saentis-mid", OUT_DIR / "saentis-mid.f32", MID_BOUNDS, MID_ARCSEC,
            None, GLO90_NOTICE.replace("WorldDEM-90", "WorldDEM-30"), inputs,
        )
        print(json.dumps({k: v for k, v in rec.items() if k != "stderr_tail"}, indent=1), flush=True)
        report["mid"] = rec

    if args.near:
        inputs = swissalti3d_urls(*NEAR_BOUNDS)
        print(f"near: {len(inputs)} swissALTI3D tiles over {NEAR_BOUNDS}", flush=True)
        rec = run_prepare(
            "saentis-near", OUT_DIR / "saentis-near.f32", NEAR_BOUNDS, NEAR_ARCSEC,
            "average", SWISS_NOTICE, inputs,
        )
        print(json.dumps({k: v for k, v in rec.items() if k != "stderr_tail"}, indent=1), flush=True)
        report["near"] = rec

    args.report.write_text(json.dumps(report, indent=1) + "\n")
    print(f"report written to {args.report}")
    failures = [k for k, v in report.items() if isinstance(v, dict) and v.get("exit_code")]
    if failures:
        sys.exit(f"failed steps: {failures}")


if __name__ == "__main__":
    main()
