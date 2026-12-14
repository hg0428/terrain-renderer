#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["numpy==2.5.5", "scipy==1.17.1"]
# ///
"""Measure residual steps at dataset overlap boundaries — the numbers that size
the cooker's blend widths.

Three overlaps exist in the validation rasters, each mirroring a production
zone handoff:

  base/wide   ETOPO 2022 (stride-4 validation subsample) vs GLO-90 — zone A to B
  wide/mid    GLO-90 vs GLO-30 — same sensor family and datum, different
              resolution: isolates representativity error
  mid/near    GLO-30 vs swissALTI3D — zone B to C: different sensors, epochs
              and vertical datums (EGM2008 vs LN02). The critical one.

What the cooker needs is not the raw pointwise difference (dominated by
resolution) but the SYSTEMATIC step that survives blending: the difference of
the two fields after both are smoothed to the same spatial scale. This tool
reports, per overlap and per smoothing scale (250/500/1000 m):
  raw       pointwise difference stats at lattice samples;
  smoothed  difference of matched-scale smoothed fields — mean (the systematic
            step) and spread (what blend widths must absorb);
plus the slope dependence of the raw difference, since steep terrain is where
resolution differences live.

Example:
  uv run crates/terrain/tools/measure_boundary.py \
    --near target/regional-elevation/saentis-near.f32 \
    --mid target/regional-elevation/saentis-mid.f32 \
    --wide target/regional-elevation/saentis-wide.f32 \
    --base target/elevation-src/earth_elevation.stride4.npy
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import terrain_skyline as ts

OUT_DIR = Path(__file__).resolve().parents[3] / "target" / "boundary"


def smooth_grid(grid: ts.ElevationGrid, sigma_m: float) -> np.ndarray:
    """Box-smooth the grid data at a metric scale, NaN-aware: voids neither
    propagate nor count, they are simply absent from the mean. Cells with too
    little valid neighbourhood stay NaN. Rows run north-to-south; the two axes
    convert degrees to metres at the grid's mean latitude."""
    mean_lat = math.radians((grid.north + grid.south) / 2.0)
    dy_m = grid.dy * 111320.0
    dx_m = grid.dx * 111320.0 * math.cos(mean_lat)
    fy = max(int(round(sigma_m / dy_m)), 1)
    fx = max(int(round(sigma_m / dx_m)), 1)
    valid = np.isfinite(grid.data)
    data0 = np.where(valid, grid.data, 0.0)
    weight = uniform_filter(valid.astype(np.float64), size=(fy, fx), mode="nearest")
    summed = uniform_filter(data0, size=(fy, fx), mode="nearest")
    out = np.full(grid.data.shape, np.nan)
    enough = weight > 0.25
    out[enough] = summed[enough] / weight[enough]
    return out


def compare(a: ts.ElevationGrid, b: ts.ElevationGrid, label: str) -> dict:
    """All pairwise stats for two overlapping grids. Sampling lattice: the
    overlap interior at the coarser grid's resolution."""
    west = max(a.west, b.west) + 0.01
    east = min(a.east, b.east) - 0.01
    south = max(a.south, b.south) + 0.01
    north = min(a.north, b.north) - 0.01
    if east <= west or north <= south:
        return {"error": "no overlap interior"}
    coarse = a if a.dx >= b.dx else b
    step = max(coarse.dx, coarse.dy) * 2.0
    lats = np.arange(south, north, step)
    lons = np.arange(west, east, step)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    ha = a.sample(la, lo)
    hb = b.sample(la, lo)
    valid = np.isfinite(ha) & np.isfinite(hb)
    diff = ha[valid] - hb[valid]
    out = {
        "overlap_bounds": [west, south, east, north],
        "samples": int(valid.sum()),
        "raw": {
            "mean_m": round(float(diff.mean()), 2),
            "median_m": round(float(np.median(diff)), 2),
            "std_m": round(float(diff.std()), 2),
            "p05_m": round(float(np.percentile(diff, 5)), 2),
            "p95_m": round(float(np.percentile(diff, 95)), 2),
        },
    }
    # Smoothed-at-matched-scale comparisons.
    for scale in (250.0, 500.0, 1000.0):
        sa = smooth_grid(a, scale)
        sb = smooth_grid(b, scale)
        ga = ts.ElevationGrid.from_array(sa, a.west, a.south, a.east, a.north)
        gb = ts.ElevationGrid.from_array(sb, b.west, b.south, b.east, b.north)
        fa = ga.sample(la, lo)
        fb = gb.sample(la, lo)
        v = np.isfinite(fa) & np.isfinite(fb)
        d = fa[v] - fb[v]
        out[f"smoothed_{scale:.0f}m"] = {
            "systematic_step_m": round(float(d.mean()), 2),
            "spread_std_m": round(float(d.std()), 2),
            "spread_p95_abs_m": round(float(np.percentile(np.abs(d), 95)), 2),
        }
    # Slope dependence of the raw difference (ruggedness from the finer grid).
    finer = b if a.dx >= b.dx else a
    gy, gx = np.gradient(finer.data)
    slope = np.sqrt(gx ** 2 + gy ** 2)
    iy = np.clip(((finer.north - la[valid]) / finer.dy).astype(int), 0, finer.height - 1)
    ix = np.clip(((lo[valid] - finer.west) / finer.dx).astype(int), 0, finer.width - 1)
    s = slope[iy, ix]
    bins = {}
    for lo_s, hi_s, name in ((0.0, 0.05, "gentle"), (0.05, 0.2, "moderate"), (0.2, 1e9, "steep")):
        sel = (s >= lo_s) & (s < hi_s)
        if sel.sum() > 30:
            bins[name] = {"samples": int(sel.sum()), "mean_m": round(float(diff[sel].mean()), 2),
                          "std_m": round(float(diff[sel].std()), 2)}
    out["raw_by_ruggedness"] = bins
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--near", type=Path, required=True)
    parser.add_argument("--mid", type=Path, required=True)
    parser.add_argument("--wide", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    near = ts.ElevationGrid(args.near)
    mid = ts.ElevationGrid(args.mid)
    wide = ts.ElevationGrid(args.wide)
    base = ts.ElevationGrid.load_global_npy(args.base)

    report = {
        "method": "systematic step = mean of matched-scale smoothed difference; "
                  "spread = what the cooker blend width must absorb",
        "pairs": {},
    }
    for label, a, b in (
        ("mid_minus_near (GLO-30 - swissALTI3D)", mid, near),
        ("mid_minus_wide (GLO-30 - GLO-90)", mid, wide),
        ("wide_minus_base (GLO-90 - ETOPO stride4)", wide, base),
    ):
        print(f"measuring {label}…", flush=True)
        res = compare(a, b, label)
        report["pairs"][label] = res
        if "raw" in res:
            print(f"  raw mean {res['raw']['mean_m']} m std {res['raw']['std_m']}, "
                  f"smoothed-500m step {res['smoothed_500m']['systematic_step_m']} m "
                  f"spread {res['smoothed_500m']['spread_std_m']} m", flush=True)
            for scale in ("250", "500", "1000"):
                row = res[f"smoothed_{scale}m"]
                print(f"    {scale}m: step {row['systematic_step_m']} m, "
                      f"std {row['spread_std_m']} m, p95abs {row['spread_p95_abs_m']} m", flush=True)
            for name, row in res.get("raw_by_ruggedness", {}).items():
                print(f"    {name}: mean {row['mean_m']} std {row['std_m']} ({row['samples']})", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / "boundary-report.json"
    out_json.write_text(json.dumps(report, indent=1) + "\n")
    print(f"report written to {out_json}", flush=True)


if __name__ == "__main__":
    main()
