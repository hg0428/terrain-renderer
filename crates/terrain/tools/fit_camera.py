#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["numpy==2.5.5", "scipy==1.17.1"]
# ///
"""Camera fit: reproduce the reference photograph's skyline from real terrain.

The validation logic: if the photo's measured sky/terrain silhouette can be
reproduced from the cooked-source elevation data alone — at some physically
plausible camera — then the terrain data, the visibility geometry and the
viewpoint choice are mutually consistent, and the rendered planet can be
trusted to recreate this class of view. If no camera reproduces it, the
residual structure says why.

Model
-----
The photo is a smartphone panorama (2048x1010, cropped), so the projection is
cylindrical or equirectangular, never rectilinear. Both are fitted and the
better is reported — model choice by residual, not assumption. Parameters per
candidate position: yaw of image centre, elevation angle of image centre row,
focal scale (px per radian), linear horizon tilt, all fitted by robust
least-squares against the confidence-weighted sky-boundary trace. Refraction
is NOT fitted (it degenerates into pitch); the band k in {0.0, 0.13} is
evaluated and reported.

Position is handled as a scan over candidate summits generated from the
terrain data itself (local maxima above a prominence-style threshold), because
a-priori fixing the camera at the recommended viewpoint would beg the
validation question. Every fifth trace column is held out of the fit and its
residuals are reported separately — the unbiased generalization check.

Outputs: ranked candidate table, best-fit parameters with residuals in px,
SVG silhouette comparison and a QA composite PNG of the fitted silhouette over
the photograph.

Example:
  uv run crates/terrain/tools/fit_camera.py \
    --traces target/photo-traces/snow-covered-alpine-ridge-panorama.traces.json \
    --near target/regional-elevation/saentis-near.f32 \
    --mid target/regional-elevation/saentis-mid.f32 \
    --wide target/regional-elevation/saentis-wide.f32 \
    --base target/elevation-src/earth_elevation.stride4.npy
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import terrain_skyline as ts

RENDERER = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RENDERER / "tools" / "reference-study"))
from refstudy import pngio  # noqa: E402

OUT_DIR = RENDERER / "target" / "camera-fit"
IMAGE_PATH = RENDERER / "reference-images" / "snow-covered-alpine-ridge-panorama.png"


def chain_wide_peaks(grid, lat_range: tuple, lon_range: tuple, min_height: float,
                     cell: float = 0.008, suppress_m: float = 4000.0, top: int = 160) -> list:
    """Alpine-chain-wide summit candidates: local maxima of the composite grid
    on a subsampled lattice, scipy maximum-filter for the dominance test.
    Height-ordered with distance suppression — prominence approximated by the
    combination, adequate for silhouette geometry which high summits dominate."""
    from scipy.ndimage import maximum_filter
    lats = np.arange(lat_range[0], lat_range[1], cell)
    lons = np.arange(lon_range[0], lon_range[1], cell)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    h = grid.sample(la, lo)
    h = np.where(np.isfinite(h), h, -np.inf)
    mean_lat = math.radians(np.mean(lat_range))
    # dominance radius ~1.5 km in lattice cells
    dy = max(int(round(1500.0 / (cell * 111320.0))), 1)
    dx = max(int(round(1500.0 / (cell * 111320.0 * math.cos(mean_lat)))), 1)
    local_max = maximum_filter(h, size=(2 * dy + 1, 2 * dx + 1), mode="nearest")
    peaks = []
    idx = np.argwhere((h == local_max) & (h > min_height))
    for iy, ix in idx:
        peaks.append((float(h[iy, ix]), float(la[iy, ix]), float(lo[iy, ix])))
    peaks.sort(reverse=True)
    accepted = []
    for height, la_, lo_ in peaks:
        too_close = False
        for h2, la2, lo2 in accepted:
            ddy = (la_ - la2) * 111320.0
            ddx = (lo_ - lo2) * 111320.0 * math.cos(mean_lat)
            if ddx ** 2 + ddy ** 2 < suppress_m ** 2:
                too_close = True
                break
        if not too_close:
            accepted.append((height, la_, lo_))
        if len(accepted) >= top:
            break
    return accepted


def candidate_peaks(grid: ts.CompositeGrid, lat0: float, lon0: float, radius_m: float,
                    min_height: float, cell: float = 0.01, top: int = 40) -> list:
    """Summit candidates generated from the terrain itself: local maxima of the
    highest-resolution layer covering the area, sampled on a lat/lon lattice,
    keeping points that dominate their 2 km neighbourhood."""
    # Lattice over the bounding box of the search circle.
    dlat = radius_m / 111320.0
    dlon = radius_m / (111320.0 * math.cos(math.radians(lat0)))
    lats = np.arange(lat0 - dlat, lat0 + dlat, cell)
    lons = np.arange(lon0 - dlon, lon0 + dlon, cell)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    h = grid.sample(la, lo)
    valid = np.isfinite(h) & (h > min_height)
    # Metre-space distance mask for the search circle.
    dy = (la - lat0) * 111320.0
    dx = (lo - lon0) * 111320.0 * math.cos(math.radians(lat0))
    valid &= (dx ** 2 + dy ** 2) < radius_m ** 2
    if not valid.any():
        return []
    # Local dominance: a point qualifies if nothing higher exists within
    # ~2 km. Lattice spacing 0.01 deg ~ 1.1 km lat — use a 2-cell radius box
    # scan on the lattice, which is exact for the lattice itself.
    peaks = []
    radius_cells = 2
    hwork = np.where(valid, h, -np.inf)
    for iy in range(hwork.shape[0]):
        for ix in range(hwork.shape[1]):
            if not valid[iy, ix]:
                continue
            y0, y1 = max(iy - radius_cells, 0), min(iy + radius_cells + 1, hwork.shape[0])
            x0, x1 = max(ix - radius_cells, 0), min(ix + radius_cells + 1, hwork.shape[1])
            window = hwork[y0:y1, x0:x1]
            if hwork[iy, ix] >= window.max() - 1e-6:
                peaks.append((float(h[iy, ix]), float(la[iy, ix]), float(lo[iy, ix])))
    peaks.sort(reverse=True)
    # Suppress duplicates: later peaks within 2.5 km of an accepted higher one drop.
    accepted = []
    for height, la_, lo_ in peaks:
        too_close = False
        for h2, la2, lo2 in accepted:
            ddy = (la_ - la2) * 111320.0
            ddx = (lo_ - lo2) * 111320.0 * math.cos(math.radians(lat0))
            if ddx ** 2 + ddy ** 2 < 2500.0 ** 2:
                too_close = True
                break
        if not too_close:
            accepted.append((height, la_, lo_))
        if len(accepted) >= top:
            break
    return accepted


def dense_skyline(grid, lat: float, lon: float, height_m: float, step_deg: float,
                  max_range_m: float, step_m: float, refraction_k: float) -> tuple:
    """Full-circle dense skyline table for interpolation inside the optimizer."""
    azimuths = np.arange(0.0, 360.0, step_deg)
    sky = ts.skyline(grid, lat, lon, height_m, azimuths, max_range_m, step_m,
                     refraction_k=refraction_k, fill_nan_with_sea=True)
    return azimuths, sky["angle_rad"], sky


def interp_skyline(azimuths: np.ndarray, angles: np.ndarray, query_deg: np.ndarray) -> np.ndarray:
    q = np.mod(query_deg, 360.0)
    step = azimuths[1] - azimuths[0]
    pos = q / step
    i0 = np.floor(pos).astype(int) % azimuths.size
    i1 = (i0 + 1) % azimuths.size
    t = pos - np.floor(pos)
    a0 = angles[i0]
    a1 = angles[i1]
    return a0 * (1.0 - t) + a1 * t


def make_projection(model: str):
    """Direction <-> image row mappings. x = cx + f*(az - yaw) in both models;
    rows differ. Returns (elev_of_row, row_of_elev) in radians/px."""
    if model == "cylindrical":
        def elev_of_row(y, cy, f, el0, tilt, x, cx):
            return np.arctan(np.tan(el0) + (cy - y) / f + tilt * (x - cx) / f)

        def row_of_elev(el, cy, f, el0, tilt, x, cx):
            return cy - f * (np.tan(el) - np.tan(el0) - tilt * (x - cx) / f)
    else:  # equirectangular
        def elev_of_row(y, cy, f, el0, tilt, x, cx):
            return el0 + (cy - y) / f + tilt * (x - cx) / f

        def row_of_elev(el, cy, f, el0, tilt, x, cx):
            return cy - f * (el - el0 - tilt * (x - cx) / f)
    return elev_of_row, row_of_elev


def fit_one(azimuths, angles, columns, width, height, model: str):
    """Fit yaw, centre-row elevation, focal scale and tilt for one candidate's
    skyline table. columns: x, y, confidence, holdout flag."""
    cx = width / 2.0
    cy = height / 2.0
    x = np.array([c["x"] for c in columns], dtype=np.float64)
    y = np.array([c["y"] for c in columns], dtype=np.float64)
    # Crest anchors dominate: confidence enters squared, so weak-onset veil
    # columns (~0.2) carry a twentieth of a decisive crest column's weight
    # instead of a third. The geometric truth lives in the sharp edges.
    w = np.array([max(c["confidence"], 0.02) ** 2 for c in columns], dtype=np.float64)
    holdout = np.array([c.get("holdout", False) for c in columns], dtype=bool)
    fit_mask = ~holdout
    elev_of_row, row_of_elev = make_projection(model)

    xf, yf, wf = x[fit_mask], y[fit_mask], w[fit_mask]

    def residual(params):
        yaw_deg, el0, logf, tilt = params
        f = math.exp(logf)
        # horizontal mapping is x = cx + f * azimuth_offset in radians for both models
        az = yaw_deg + np.degrees((xf - cx) / f)
        sky_el = interp_skyline(azimuths, angles, az)
        # predicted image row of the terrain silhouette
        y_pred = row_of_elev(sky_el, cy, f, el0, tilt, xf, cx)
        err = y_pred - yf
        # One-sided physics: the silhouette is the geometrically highest line.
        # A measured point ABOVE the synthetic silhouette is physically
        # impossible: image y runs downward, so that violation is err positive
        # (measured row smaller than predicted) and must dominate. A measured
        # point below the silhouette is explained by atmospheric veiling and
        # constrains weakly. Weight ratio 6:1.
        side = np.where(err > 0.0, 6.0, 1.0)
        return err * np.sqrt(wf) * side

    # Initial: image centre azimuth 180 (south), pitch 0, f so that width spans ~100 deg.
    best = None
    for yaw0 in (0.0, 90.0, 180.0, 270.0):
        p0 = [yaw0, 0.0, math.log(width / math.radians(100.0)), 0.0]
        bounds = ([-360.0, math.radians(-30.0), math.log(width / math.radians(170.0)), -0.4],
                  [720.0, math.radians(30.0), math.log(width / math.radians(25.0)), 0.4])
        sol = least_squares(residual, p0, bounds=bounds, loss="soft_l1", f_scale=3.0,
                            method="trf", x_scale="jac")
        if best is None or sol.cost < best.cost:
            best = sol
    yaw_deg, el0, logf, tilt = best.x
    f = math.exp(logf)
    # Holdout generalization residuals.
    xh, yh = x[holdout], y[holdout]
    az_h = yaw_deg + np.degrees((xh - cx) / f)
    sky_el_h = interp_skyline(azimuths, angles, az_h)
    y_pred_h = row_of_elev(sky_el_h, cy, f, el0, tilt, xh, cx)
    holdout_err = y_pred_h - yh
    az_all = yaw_deg + np.degrees((x - cx) / f)
    sky_el_all = interp_skyline(azimuths, angles, az_all)
    y_pred_all = row_of_elev(sky_el_all, cy, f, el0, tilt, x, cx)
    err_all = y_pred_all - y
    return {
        "yaw_deg": yaw_deg, "centre_elev_rad": el0, "focal_px_per_rad": f, "tilt": tilt,
        "cost": best.cost, "optimality": best.optimality, "nfev": best.nfev,
        "wrmse_fit_px": float(np.sqrt(np.average(err_all[fit_mask] ** 2, weights=wf))),
        "rmse_holdout_px": float(np.sqrt(np.mean(holdout_err ** 2))) if holdout_err.size else None,
        "mae_holdout_px": float(np.mean(np.abs(holdout_err))) if holdout_err.size else None,
        "max_abs_holdout_px": float(np.max(np.abs(holdout_err))) if holdout_err.size else None,
        "columns": columns, "y_pred_all": y_pred_all.tolist(), "err_all": err_all.tolist(),
    }


def write_comparison_svg(path: Path, width: int, height: int, columns, y_pred, title: str):
    """Trace vs fitted silhouette in image space, cropped to the skyline band."""
    ys = [c["y"] for c in columns] + list(y_pred)
    y_lo = max(min(ys) - 30, 0)
    y_hi = min(max(ys) + 30, height)
    scale = 700.0 / (y_hi - y_lo)
    w_out = int(width * scale / 2)
    h_out = int((y_hi - y_lo) * scale / 2)
    sx = w_out / width
    sy = h_out / (y_hi - y_lo)

    def tx(x):
        return x * sx

    def ty(y):
        return (y - y_lo) * sy

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_out}" height="{h_out + 30}" viewBox="0 0 {w_out} {h_out + 30}">',
        '<rect width="100%" height="100%" fill="#0d1116"/>',
    ]
    measured = " ".join(f"{tx(c['x']):.1f},{ty(c['y']):.1f}" for c in columns)
    fitted = " ".join(f"{tx(c['x']):.1f},{ty(yp):.1f}" for c, yp in zip(columns, y_pred))
    parts.append(f'<polyline points="{measured}" fill="none" stroke="#ffd34d" stroke-width="2"/>')
    parts.append(f'<polyline points="{fitted}" fill="none" stroke="#4dc8ff" stroke-width="1.5"/>')
    for c, yp in zip(columns, y_pred):
        parts.append(f'<line x1="{tx(c["x"]):.1f}" y1="{ty(c["y"]):.1f}" x2="{tx(c["x"]):.1f}" y2="{ty(yp):.1f}" stroke="#ff5c5c" stroke-width="0.7" opacity="0.5"/>')
    parts.append(f'<text x="10" y="{h_out + 20}" fill="#dfe6ee" font-size="13" font-family="monospace">{title} — yellow measured, cyan fitted, red residual</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def write_fit_qa_png(path: Path, image_path: Path, columns, y_pred) -> None:
    arr, _meta = pngio.decode(str(image_path))
    if arr.shape[2] != 3:
        arr = np.repeat(arr[:, :, :1], 3, axis=2)
    out = arr.copy()
    h, w = out.shape[:2]

    def draw(x, y, colour, alpha):
        yy, xx = int(round(y)), int(round(x))
        if 0 <= yy < h and 0 <= xx < w:
            out[yy, xx] = (out[yy, xx].astype(np.float64) * (1.0 - alpha)
                           + np.array(colour) * alpha).astype(np.uint8)

    for c, yp in zip(columns, y_pred):
        for dy in (-1, 0, 1):
            draw(c["x"], c["y"] + dy, (255, 211, 77), 0.9)
            draw(c["x"], yp + dy, (77, 200, 255), 0.9)
    pngio.encode(str(path), out)


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--near", type=Path, default=None)
    parser.add_argument("--mid", type=Path, default=None)
    parser.add_argument("--wide", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=None)
    parser.add_argument("--centre", type=float, nargs=2, default=(47.2494, 9.3433),
                        metavar=("LAT", "LON"), help="scan centre, default Saentis summit")
    parser.add_argument("--scan-radius", type=float, default=30_000.0)
    parser.add_argument("--min-peak-height", type=float, default=2100.0)
    parser.add_argument("--max-candidates", type=int, default=24)
    parser.add_argument("--skyline-step-deg", type=float, default=0.02)
    parser.add_argument("--skyline-max-range", type=float, default=300_000.0)
    parser.add_argument("--skyline-step-m", type=float, default=150.0)
    parser.add_argument("--scan-region", action="store_true",
                        help="scan the whole alpine chain inside the wide raster instead of a radius")
    parser.add_argument("--scan-lat", type=float, nargs=2, default=(45.6, 47.6))
    parser.add_argument("--scan-lon", type=float, nargs=2, default=(5.8, 13.2))
    parser.add_argument("--fixed-position", type=float, nargs=3, default=None,
                        metavar=("LAT", "LON", "HEIGHT_M"),
                        help="skip the candidate scan; fit exactly this observer and dump full detail")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    layers = []
    layer_names = []
    for label, p in (("near", args.near), ("mid", args.mid), ("wide", args.wide)):
        if p is not None:
            layers.append(ts.ElevationGrid(p))
            layer_names.append(label)
    if args.base is not None:
        layers.append(ts.ElevationGrid.load_global_npy(args.base))
        layer_names.append("base")
    grid = ts.CompositeGrid(layers) if len(layers) > 1 else layers[0]

    traces = json.loads(args.traces.read_text())
    width, height = traces["width"], traces["height"]
    sky_columns = traces["traces"]["sky_boundary"]["columns"]
    # Holdout split: every fifth column is validation-only.
    for i, c in enumerate(sky_columns):
        c["holdout"] = (i % 5 == 4)
    print(f"trace: {len(sky_columns)} columns, {sum(c['holdout'] for c in sky_columns)} held out", flush=True)

    lat0, lon0 = args.centre
    if args.fixed_position is not None:
        la, lo, observer_h = args.fixed_position
        sky_columns_fixed = sky_columns
        azimuths, angles, sky = dense_skyline(grid, la, lo, observer_h, args.skyline_step_deg,
                                              args.skyline_max_range, args.skyline_step_m, 0.13)
        best_fit = None
        for model in ("cylindrical", "equirectangular"):
            fit = fit_one(azimuths, angles, sky_columns_fixed, width, height, model)
            if best_fit is None or fit["wrmse_fit_px"] < best_fit["wrmse_fit_px"]:
                best_fit = fit
                best_fit["model"] = model
        # per-column detail with terrain range: the decisive depth-structure evidence
        cx, cy = width / 2.0, height / 2.0
        f = best_fit["focal_px_per_rad"]
        detail = []
        sky_ranges = sky["range_m"]
        sky_heights = sky["height_m"]
        azimuths_arr = np.arange(0.0, 360.0, args.skyline_step_deg)
        for c, yp, err in zip(best_fit["columns"], best_fit["y_pred_all"], best_fit["err_all"]):
            az = best_fit["yaw_deg"] + math.degrees((c["x"] - cx) / f)
            pos = int(round((az % 360.0) / args.skyline_step_deg)) % azimuths_arr.size
            detail.append({
                "x": c["x"], "y_measured": c["y"], "y_pred": round(yp, 2),
                "residual_px": round(err, 2), "confidence": c["confidence"],
                "holdout": c.get("holdout", False), "azimuth_deg": round(az % 360.0, 2),
                "silhouette_range_km": round(float(sky_ranges[pos]) / 1000.0, 1),
                "silhouette_height_m": round(float(sky_heights[pos]), 0),
            })
        best_fit["detail"] = detail
        best_fit["lat"], best_fit["lon"], best_fit["observer_height_m"] = la, lo, observer_h
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "fixed-position-fit.json").write_text(json.dumps(best_fit, indent=1) + "\n")
        write_comparison_svg(args.out / "fixed-position-comparison.svg", width, height,
                             best_fit["columns"], best_fit["y_pred_all"],
                             f"fixed fit at {la},{lo}")
        if IMAGE_PATH.exists():
            write_fit_qa_png(args.out / "fixed-position-qa.png", IMAGE_PATH,
                             best_fit["columns"], best_fit["y_pred_all"])
        print(f"fixed fit: wrmse {best_fit['wrmse_fit_px']:.2f}px holdout-mae "
              f"{best_fit['mae_holdout_px']:.2f}px model={best_fit['model']} "
              f"yaw={best_fit['yaw_deg']:.2f} focal={best_fit['focal_px_per_rad']:.0f}", flush=True)
        print(f"detail written to {args.out / 'fixed-position-fit.json'}", flush=True)
        return
    print("generating summit candidates from terrain…", flush=True)
    started = time.time()
    if args.scan_region:
        candidates = chain_wide_peaks(grid, tuple(args.scan_lat), tuple(args.scan_lon),
                                      args.min_peak_height, top=args.max_candidates)
    else:
        candidates = candidate_peaks(grid, lat0, lon0, args.scan_radius, args.min_peak_height,
                                     top=args.max_candidates)
    print(f"{len(candidates)} candidates in {time.time()-started:.1f}s", flush=True)
    # Always include the exact scan centre at its sampled height: the recommended
    # viewpoint must appear in the ranking even if it is not a lattice maximum.
    if not args.scan_region:
        centre_h = float(grid.sample(np.array(lat0), np.array(lon0)))
        candidates.insert(0, (centre_h, lat0, lon0))

    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for index, (peak_h, la, lo) in enumerate(candidates):
        observer_h = peak_h + 2.0
        tag = f"cand{index:02d}"
        t0 = time.time()
        best_overall = None
        for k in (0.13,):  # scan pass: nominal refraction; the winner gets the full band below
            azimuths, angles, _sky = dense_skyline(grid, la, lo, observer_h, args.skyline_step_deg,
                                                   args.skyline_max_range, args.skyline_step_m, k)
            for model in ("cylindrical", "equirectangular"):
                fit = fit_one(azimuths, angles, sky_columns, width, height, model)
                fit["refraction_k"] = k
                fit["model"] = model
                if best_overall is None or fit["wrmse_fit_px"] < best_overall["wrmse_fit_px"]:
                    best_overall = fit
        elapsed = time.time() - t0
        best_overall["lat"] = la
        best_overall["lon"] = lo
        best_overall["terrain_height_m"] = peak_h
        best_overall["observer_height_m"] = observer_h
        best_overall["index"] = index
        results.append(best_overall)
        print(f"{tag} ({la:.4f},{lo:.4f} h={peak_h:.0f}m): wrmse {best_overall['wrmse_fit_px']:.1f}px "
              f"holdout-mae {best_overall['mae_holdout_px']:.1f}px model={best_overall['model']} "
              f"k={best_overall['refraction_k']} yaw={best_overall['yaw_deg']:.1f} "
              f"[{elapsed:.1f}s]", flush=True)

    results.sort(key=lambda r: r["wrmse_fit_px"])
    best = results[0]

    # Refraction band for the winner: refit at k = 0.0 (geometric) so the
    # report brackets the physics rather than trusting one coefficient.
    azimuths, angles, _sky = dense_skyline(grid, best["lat"], best["lon"], best["observer_height_m"],
                                           args.skyline_step_deg, args.skyline_max_range,
                                           args.skyline_step_m, 0.0)
    alt = fit_one(azimuths, angles, sky_columns, width, height, best["model"])
    band = {"k=0.13": {"wrmse_fit_px": best["wrmse_fit_px"], "mae_holdout_px": best["mae_holdout_px"]},
            "k=0.0": {"wrmse_fit_px": alt["wrmse_fit_px"], "mae_holdout_px": alt["mae_holdout_px"]}}
    print(f"refraction band for winner: k=0.13 wrmse {best['wrmse_fit_px']:.2f}px, "
          f"k=0.0 wrmse {alt['wrmse_fit_px']:.2f}px", flush=True)
    best["refraction_band"] = band

    print("\nbest candidate:", flush=True)
    print(f"  position {best['lat']:.5f},{best['lon']:.5f} terrain {best['terrain_height_m']:.0f} m", flush=True)
    print(f"  wrmse {best['wrmse_fit_px']:.2f}px, holdout mae {best['mae_holdout_px']:.2f}px "
          f"max {best['max_abs_holdout_px']:.1f}px", flush=True)
    print(f"  yaw {best['yaw_deg']:.2f} deg, centre elev {math.degrees(best['centre_elev_rad']):.3f} deg, "
          f"focal {best['focal_px_per_rad']:.0f}px/rad, tilt {best['tilt']:.4f}", flush=True)
    print(f"  model {best['model']}, refraction k={best['refraction_k']}", flush=True)
    hfov = math.degrees(width / best["focal_px_per_rad"])
    print(f"  horizontal field of view {hfov:.1f} deg", flush=True)

    # Persist: full ranking without the bulky per-column arrays, detail for the best.
    ranking = []
    for r in results:
        row = {k: v for k, v in r.items() if k not in ("columns", "y_pred_all", "err_all")}
        ranking.append(row)
    (args.out / "ranking.json").write_text(json.dumps({
        "candidates": ranking,
        "winner_refraction_band": best.get("refraction_band"),
        "layers": layer_names,
        "scan": {"centre": [lat0, lon0], "radius_m": args.scan_radius,
                 "min_peak_height": args.min_peak_height},
    }, indent=1) + "\n")
    write_comparison_svg(args.out / "best-fit-comparison.svg", width, height,
                         best["columns"], best["y_pred_all"],
                         f"best fit at {best['lat']:.4f},{best['lon']:.4f}")
    if IMAGE_PATH.exists():
        write_fit_qa_png(args.out / "best-fit-qa.png", IMAGE_PATH, best["columns"], best["y_pred_all"])
    print(f"artifacts written to {args.out}", flush=True)


if __name__ == "__main__":
    run()
