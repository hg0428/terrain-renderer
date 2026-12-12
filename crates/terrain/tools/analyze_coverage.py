#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5"]
# ///
"""Horizon coverage proof for a regional elevation raster.

The question this answers, per observer position and per azimuth: does the
raster's coverage extend far enough that no terrain beyond its edge could
still become visible above the skyline already established inside it?

Method: march rays outward on the renderer's sphere (terrain_skyline engine),
tracking the running maximum elevation angle. Where a ray exits the raster,
solve for the terrain height H_needed that a peak just beyond the exit range
would need in order to raise the skyline. If H_needed exceeds the maximum
terrain height that exists in the region (default 4900 m — Mont Blanc plus
margin, the highest ground anywhere near the alpine envelope), coverage is
strictly complete along that azimuth: nothing beyond the edge can appear.

Refraction is an uncertainty, not a constant: the proof runs at k = 0.0
(geometric worst case — straight rays see farthest past edges... note that
higher k EXTENDS visibility, so the strict worst case for coverage is the
LARGEST plausible k; the report therefore evaluates the full band) and reports
the whole band k in {0.0, 0.13, 0.20}.

Outputs a JSON report plus an SVG polar diagram per observer: coverage edge
range by azimuth against the maximum-visible-range circle.

Example:
  uv run crates/terrain/tools/analyze_coverage.py \
    --grid target/regional-elevation/saentis-wide.f32 \
    --observer 47.2494 9.3433 2504 --name saentis-summit
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import terrain_skyline as ts

OUT_DIR = Path(__file__).resolve().parents[3] / "target" / "coverage"
REFRACTION_BAND = (0.0, 0.13, 0.20)


def coverage_analysis(grid: ts.ElevationGrid, lat: float, lon: float, height_m: float,
                      azimuth_step_deg: float, max_range_m: float, step_m: float,
                      refraction_k: float) -> dict:
    azimuths = np.arange(0.0, 360.0, azimuth_step_deg)
    sky = ts.skyline(grid, lat, lon, height_m, azimuths, max_range_m, step_m,
                     refraction_k=refraction_k, fill_nan_with_sea=True)
    radius = ts.EARTH_RADIUS_M / (1.0 - refraction_k)
    best_angle = sky["angle_rad"]
    exit_step = sky["ray_exit_step"]
    steps = sky["steps_m"]
    n = azimuths.size
    exit_range = np.where(exit_step >= 0, steps[np.clip(exit_step, 0, steps.size - 1)], np.inf)
    # Height needed at the exit range to reach the established skyline angle:
    # invert tan(alpha) = ((R+H)cos(th) - (R+h0)) / ((R+H)sin(th)) for H.
    r0 = radius + height_m
    needed = np.full(n, np.nan)
    finite_exit = np.isfinite(exit_range) & np.isfinite(best_angle)
    th = exit_range[finite_exit] / radius
    tan_a = np.tan(best_angle[finite_exit])
    # tan(a) (R+H) sin(th) = (R+H) cos(th) - r0
    # => (R+H) (cos(th) - tan(a) sin(th)) = r0
    denom = np.cos(th) - tan_a * np.sin(th)
    with np.errstate(divide="ignore", invalid="ignore"):
        h_needed = r0 / denom - radius
    needed[finite_exit] = h_needed
    return {
        "azimuths_deg": azimuths,
        "best_angle_rad": best_angle,
        "exit_range_m": exit_range,
        "height_needed_m": needed,
        "never_exits": exit_step < 0,
        "skyline": sky,
    }


def summarise(result: dict, max_terrain_height_m: float) -> dict:
    needed = result["height_needed_m"]
    never = result["never_exits"]
    finite = np.isfinite(needed)
    strict = never | (finite & (needed > max_terrain_height_m))
    out = {
        "azimuths": int(needed.size),
        "never_exits": int(never.sum()),
        "strictly_complete": int(strict.sum()),
        "strictly_complete_fraction": round(float(strict.mean()), 4),
    }
    incomplete = ~strict
    if incomplete.any():
        idx = np.argsort(np.where(incomplete, needed, np.inf))[:8]
        out["worst_azimuths"] = [
            {
                "azimuth_deg": round(float(result["azimuths_deg"][i]), 2),
                "exit_range_km": round(float(result["exit_range_m"][i]) / 1000.0, 1),
                "height_needed_m": round(float(needed[i]), 0) if np.isfinite(needed[i]) else None,
            }
            for i in idx if incomplete[i]
        ]
        out["min_height_needed_m"] = round(float(np.nanmin(np.where(incomplete, needed, np.nan))), 0)
    return out


def write_svg(path: Path, result: dict, name: str, max_range_m: float) -> None:
    """Polar diagram: azimuth around the circle, radius = range. The coverage
    exit ranges (red where the required height is plausible, green where
    impossible) against the max-range ring."""
    size = 640
    centre = size / 2
    scale = (centre - 30.0) / max_range_m
    az = np.radians(result["azimuths_deg"])
    rng = np.clip(result["exit_range_m"], 0.0, max_range_m)
    needed = result["height_needed_m"]
    never = result["never_exits"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">',
        '<rect width="100%" height="100%" fill="#101418"/>',
    ]
    for frac, label in ((1.0, f"{max_range_m/1000:.0f} km"), (0.5, f"{max_range_m/2000:.0f} km")):
        parts.append(f'<circle cx="{centre}" cy="{centre}" r="{centre*frac - 30*frac:.1f}" fill="none" stroke="#2c3440" stroke-width="1"/>')
    parts.append(f'<text x="{centre+6}" y="40" fill="#8a94a0" font-size="12" font-family="monospace">N up — {label} rings</text>')
    pts = []
    for a, r, ne, nv in zip(az, rng, needed, never):
        x = centre + r * scale * math.sin(a)
        y = centre - r * scale * math.cos(a)
        colour = "#3fd28c" if (nv or not np.isfinite(ne) or ne > 4900.0) else "#e05555"
        pts.append((x, y, colour))
    # Draw the exit-range envelope as coloured dots plus a connecting polyline.
    polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
    parts.append(f'<polyline points="{polyline}" fill="none" stroke="#5a6672" stroke-width="1" opacity="0.6"/>')
    for x, y, colour in pts:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2" fill="{colour}"/>')
    parts.append(f'<text x="16" y="{size-16}" fill="#c8d0d8" font-size="14" font-family="monospace">{name}: green = coverage complete, red = check</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True,
                        help="highest-detail regional raster (.f32)")
    parser.add_argument("--base", type=Path, default=None,
                        help="global base cache (.npy from prepare_base.py); with this the "
                             "composite never exits coverage, mirroring production, and the "
                             "report shifts to layer attribution")
    parser.add_argument("--observer", type=float, nargs=3, metavar=("LAT", "LON", "HEIGHT_M"),
                        default=(47.2494, 9.3433, 2504.0))
    parser.add_argument("--name", default="observer")
    parser.add_argument("--azimuth-step", type=float, default=0.5)
    parser.add_argument("--max-range", type=float, default=460_000.0)
    parser.add_argument("--step", type=float, default=200.0)
    parser.add_argument("--max-terrain-height", type=float, default=4900.0,
                        help="highest ground that exists anywhere near the envelope, metres")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    regional = ts.ElevationGrid(args.grid)
    if args.base is not None:
        base = ts.ElevationGrid.load_global_npy(args.base)
        grid = ts.CompositeGrid([regional, base])
    else:
        grid = regional
    lat, lon, height = args.observer
    args.out.mkdir(parents=True, exist_ok=True)
    if args.base is not None:
        print(f"composite: regional {regional.width}x{regional.height} over "
              f"global base {base.width}x{base.height}", flush=True)
    else:
        print(f"grid {grid.width}x{grid.height} over {(grid.west, grid.south, grid.east, grid.north)}", flush=True)
    print(f"observer {lat},{lon} at {height} m; marching to {args.max_range/1000:.0f} km "
          f"in {args.step:.0f} m steps at {args.azimuth_step} deg azimuth step", flush=True)

    report = {"observer": {"lat": lat, "lon": lon, "height_m": height},
              "grid": str(args.grid), "refraction_band": {}}
    for k in REFRACTION_BAND:
        result = coverage_analysis(grid, lat, lon, height, args.azimuth_step,
                                   args.max_range, args.step, k)
        summary = summarise(result, args.max_terrain_height)
        report["refraction_band"][f"k={k}"] = summary
        print(f"k={k}: strictly complete {summary['strictly_complete']}/{summary['azimuths']} "
              f"azimuths ({summary['strictly_complete_fraction']*100:.1f}%), "
              f"never exiting {summary['never_exits']}", flush=True)
        if "worst_azimuths" in summary:
            for row in summary["worst_azimuths"][:4]:
                print(f"   worst az {row['azimuth_deg']:6.1f} deg: exit at {row['exit_range_km']} km, "
                      f"height needed {row['height_needed_m']} m", flush=True)
        if abs(k - 0.13) < 1e-9 and args.base is not None:
            # Layer attribution: which tier establishes each azimuth's skyline.
            sky = result["skyline"]
            finite = np.isfinite(sky["angle_rad"])
            layers = grid.sample_layer(sky["lat"][finite], sky["lon"][finite])
            attribution = {"regional_controlled": int((layers == 0).sum()),
                           "base_controlled": int((layers == 1).sum()),
                           "uncovered": int((layers < 0).sum()),
                           "of": int(finite.sum())}
            report["refraction_band"][f"k={k}"]["layer_attribution"] = attribution
            print(f"   skyline control: regional {attribution['regional_controlled']}, "
                  f"base {attribution['base_controlled']}, uncovered {attribution['uncovered']} "
                  f"of {attribution['of']}", flush=True)
            # Near-field hole check: any skyline point inside 150 km served by the base
            # layer means a hole in the regional mosaic where detail matters.
            near = finite & (sky["range_m"] < 150_000.0)
            if near.any():
                near_layers = grid.sample_layer(sky["lat"][near], sky["lon"][near])
                holes = int((near_layers > 0).sum())
                report["refraction_band"][f"k={k}"]["near_field_base_fallback_inside_150km"] = holes
                if holes:
                    print(f"   WARNING: {holes} skyline points inside 150 km fall back to base layer", flush=True)

        if abs(k - 0.13) < 1e-9:
            write_svg(args.out / f"{args.name}-coverage.svg", result, args.name, args.max_range)
            # Persist the per-azimuth detail of the nominal case for downstream fitting.
            detail = {
                "azimuths_deg": [round(float(a), 3) for a in result["azimuths_deg"]],
                "exit_range_m": [None if not np.isfinite(r) else round(float(r), 0) for r in result["exit_range_m"]],
                "height_needed_m": [None if not np.isfinite(h) else round(float(h), 0) for h in result["height_needed_m"]],
                "best_angle_mdeg": [None if not np.isfinite(a) else round(float(math.degrees(a)) * 1000, 2) for a in result["best_angle_rad"]],
            }
            (args.out / f"{args.name}-azimuth-detail.json").write_text(json.dumps(detail, indent=1))

    out_json = args.out / f"{args.name}-coverage.json"
    out_json.write_text(json.dumps(report, indent=1) + "\n")
    print(f"report written to {out_json}")


if __name__ == "__main__":
    main()
