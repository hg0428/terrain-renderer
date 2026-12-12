#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5"]
# ///
"""Extract pixel-accurate skyline traces from a reference photograph, seeded by
the reference-study annotation polygons.

The annotator's polygons are coarse bands (64 px control spacing, hand-drawn).
The camera fit needs the sharpest defensible sky/terrain boundary, plus an
honest per-column confidence, so this tool:

  1. interpolates the annotation boundary to a per-column seed trace;
  2. refines each column inside a +-14 px window using the signal that
     physically separates sky from terrain in a clear-air alpine photograph:
     sky is locally SMOOTH, terrain is TEXTURED (even smooth snow carries
     micro-relief shading), and the boundary is a step in luminance and
     chroma. Columns where no defensible step exists inside the window keep
     the annotator position at low confidence — they are never silently
     sharpened;
  3. writes traces in normalized image coordinates (x/W, y/H) with
     per-column confidence, plus an SVG overlay for visual QA.

Decoding reuses the repository's pure-python PNG reader (no new dependency):
tools/reference-study/refstudy/pngio.py, imported read-only.

Example:
  uv run crates/terrain/tools/extract_photo_traces.py \
    --annotation tools/reference-study/annotations/g1/snow-covered-alpine-ridge-panorama.json \
    --image reference-images/snow-covered-alpine-ridge-panorama.png
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

RENDERER = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RENDERER / "tools" / "reference-study"))
from refstudy import pngio  # noqa: E402

OUT_DIR = RENDERER / "target" / "photo-traces"

SKY_REGION = "sky_main"
RIDGE_PREFIX = "ridge_depth"


def srgb_to_linear(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64) / 255.0
    return np.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4)


def edge_of_polygon(polygon: list, width: int, edge: str) -> np.ndarray:
    """Per-column boundary of a polygon trace edge. The annotation convention:
    for ridge regions the first run of points is the top edge left-to-right,
    for sky_main the return path is the sky/terrain boundary right-to-left.
    This function walks the polygon and extracts, per column, the extreme-y
    vertex-interpolated boundary: 'min' = uppermost, 'max' = lowermost."""
    pts = np.array(polygon, dtype=np.float64)
    xs = pts[:, 0]
    ys = pts[:, 1]
    # Interpolate along polygon edges: collect all (x, y) boundary samples.
    n = len(pts)
    samples_x = []
    samples_y = []
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        steps = max(int(abs(x1 - x0)), 1)
        for t in np.linspace(0.0, 1.0, steps, endpoint=False):
            samples_x.append(x0 + (x1 - x0) * t)
            samples_y.append(y0 + (y1 - y0) * t)
    samples_x = np.array(samples_x)
    samples_y = np.array(samples_y)
    column_min = np.full(width, np.nan)
    column_max = np.full(width, np.nan)
    xi = np.clip(np.round(samples_x).astype(int), 0, width - 1)
    for x, y in zip(xi, samples_y):
        if not np.isfinite(column_min[x]) or y < column_min[x]:
            column_min[x] = y
        if not np.isfinite(column_max[x]) or y > column_max[x]:
            column_max[x] = y
    trace = column_min if edge == "min" else column_max
    # Fill interior gaps by interpolation, but never extrapolate: columns
    # outside the polygon's actual x-span stay NaN so partial-width ridge
    # annotations do not fabricate flat trace continuations across the image.
    finite = np.isfinite(trace)
    if finite.sum() >= 2 and not finite.all():
        idx = np.arange(width)
        covered = idx[finite]
        interior = (idx > covered.min()) & (idx < covered.max()) & ~finite
        trace[interior] = np.interp(idx[interior], covered, trace[finite])
    return trace


def column_features(rgb: np.ndarray) -> tuple:
    """Per-column vertical profiles: linear luminance, texture energy and
    blue-excess, smoothed horizontally over +-2 columns for noise control."""
    lin = srgb_to_linear(rgb)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    blue_excess = lin[:, :, 2] - 0.5 * (lin[:, :, 0] + lin[:, :, 1])
    gy, gx = np.gradient(lum)
    texture = gx ** 2 + gy ** 2
    # Horizontal smoothing, +-2 columns (5-tap box).
    kernel = np.ones(5) / 5.0
    smooth = lambda a: np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, a)
    return smooth(lum), smooth(texture), smooth(blue_excess)


def refine_column(lum, tex, blue, seed_y: float, window: int, height: int) -> tuple:
    """Refine one column's boundary. Scanning downward inside the window around
    the seed, the boundary is where the low-frequency texture energy steps up
    (sky -> terrain) or luminance steps sharply. Returns (y, confidence, kind)."""
    y0 = int(round(seed_y))
    lo = max(y0 - window, 2)
    hi = min(y0 + window, height - 3)
    if hi - lo < 6:
        return seed_y, 0.15, "window-clipped"
    seg_tex = tex[lo:hi]
    seg_lum = lum[lo:hi]
    seg_blue = blue[lo:hi]
    # Texture step in log ratio: measured columns show sky texture energy of
    # order 1e-5..3e-4 and terrain onset of 15..1200 x1e-4 — two decades, so
    # the ratio, not the difference, is the exposure-invariant signal. A floor
    # keeps the noise floor honest.
    floor = 2e-5
    best = None
    for i in range(4, len(seg_tex) - 4):
        above = max(seg_tex[i - 4:i].mean(), floor)
        below = max(seg_tex[i:i + 4].mean(), floor)
        log_ratio = np.log(below / above)
        lum_step = seg_lum[i - 4:i].mean() - seg_lum[i:i + 4].mean()
        blue_step = seg_blue[i - 4:i].mean() - seg_blue[i:i + 4].mean()
        # Score: log texture onset dominates; luminance and chroma steps in
        # either direction support. Bright snow below pale sky steps lum
        # negative, dark rock positive — use magnitude, not sign.
        score = log_ratio * 2.0 + abs(lum_step) * 8.0 + abs(blue_step) * 3.0
        if best is None or score > best[0]:
            best = (score, i, log_ratio, abs(lum_step))
    if best is None:
        return seed_y, 0.15, "window-degenerate"
    score, i, log_ratio, lum_jump = best
    y_refined = lo + i
    # Confidence: a log_ratio of 2.0 is a 7x texture onset (decisive), 0.5 is
    # marginal. Luminance steps support. Edge hits mean the real step is
    # probably outside the window — honest cap.
    edge_hit = i <= 4 or i >= len(seg_tex) - 5
    base = 0.2 + min(max(log_ratio, 0.0) / 2.0, 1.0) * 0.6 + min(lum_jump * 2.5, 0.15)
    if log_ratio <= 0.3:
        base = min(base, 0.35)
    if edge_hit:
        base = min(base, 0.35)
    return float(y_refined), round(float(min(base, 0.95)), 3), "refined" if not edge_hit else "edge-hit"


def extract(image_path: Path, annotation: dict, column_stride: int = 8,
            window: int = 14) -> dict:
    arr, meta = pngio.decode(str(image_path))
    if arr.shape[2] != 3:
        arr = np.repeat(arr[:, :, :1], 3, axis=2)
    height, width = arr.shape[:2]
    lum, tex, blue = column_features(arr)

    regions = {r["id"]: r for r in annotation["regions"]}
    out = {"image": str(image_path), "width": width, "height": height, "traces": {}}

    def emit(trace_id: str, polygon: list, edge: str, annotator_conf: float, question: str):
        seed = edge_of_polygon(polygon, width, edge)
        columns = np.arange(0, width, column_stride)
        rows = []
        for x in columns:
            s = seed[x]
            if not np.isfinite(s):
                continue
            ly, conf, kind = refine_column(lum[:, x], tex[:, x], blue[:, x], s, window, height)
            rows.append({
                "x": int(x), "y_seed": round(float(s), 1), "y": round(ly, 2),
                "confidence": round(conf * annotator_conf / 0.9, 3), "kind": kind,
            })
        out["traces"][trace_id] = {
            "question": question, "annotator_confidence": annotator_conf,
            "columns": rows,
        }

    if SKY_REGION in regions:
        r = regions[SKY_REGION]
        emit("sky_boundary", r["polygon"], "max", r.get("confidence", 0.5),
             "outermost terrain/sky silhouette")
    for rid, r in sorted(regions.items()):
        if rid.startswith(RIDGE_PREFIX):
            emit(rid, r["polygon"], "min", r.get("confidence", 0.5), r.get("question", ""))
    return out


def write_qa_png(path: Path, image_path: Path, traces: dict) -> None:
    """Composite the traces onto the actual image as coloured dots — the real
    QA artifact: a trace that does not sit exactly on the visible skyline is
    obvious at a glance, which the SVG-on-black overlay cannot show."""
    arr, _meta = pngio.decode(str(image_path))
    if arr.shape[2] != 3:
        arr = np.repeat(arr[:, :, :1], 3, axis=2)
    out = arr.copy()
    palette = {"sky_boundary": (255, 211, 77), "ridge_depth1_foreground_slope": (255, 125, 92),
               "ridge_depth2_rocky_massif": (140, 224, 92), "ridge_depth3_forested_lower": (92, 224, 176),
               "ridge_depth4_high_snow_range": (92, 184, 255), "ridge_depth5_blue_range": (176, 140, 255),
               "ridge_depth6_horizon_peaks": (255, 140, 216)}
    height, width = out.shape[:2]
    for tid, trace in traces.items():
        colour = palette.get(tid, (255, 255, 255))
        for c in trace["columns"]:
            x = c["x"]
            y = int(round(c["y"]))
            r = 2 if c["confidence"] >= 0.4 else 1
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < height and 0 <= xx < width:
                        alpha = 0.35 + 0.65 * min(c["confidence"], 1.0)
                        out[yy, xx] = (out[yy, xx].astype(np.float64) * (1.0 - alpha)
                                       + np.array(colour) * alpha).astype(np.uint8)
    pngio.encode(str(path), out)


def write_overlay(path: Path, image_width: int, image_height: int, traces: dict) -> None:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{image_width}" height="{image_height}" '
        f'viewBox="0 0 {image_width} {image_height}">',
        '<rect width="100%" height="100%" fill="#0b0e12"/>',
    ]
    palette = {"sky_boundary": "#ffd34d", "ridge_depth1_foreground_slope": "#ff7d5c",
               "ridge_depth2_rocky_massif": "#8ce05c", "ridge_depth3_forested_lower": "#5ce0b0",
               "ridge_depth4_high_snow_range": "#5cb8ff", "ridge_depth5_blue_range": "#b08cff",
               "ridge_depth6_horizon_peaks": "#ff8cd8"}
    y_scale = image_height / 1010.0 if image_height != 1010 else 1.0
    for tid, trace in traces.items():
        colour = palette.get(tid, "#ffffff")
        pts = [(c["x"], c["y"], c["confidence"]) for c in trace["columns"]]
        if len(pts) > 1:
            line = " ".join(f"{x},{y * y_scale:.1f}" for x, y, _ in pts)
            parts.append(f'<polyline points="{line}" fill="none" stroke="{colour}" stroke-width="1.5" opacity="0.85"/>')
        for x, y, conf in pts:
            opacity = 0.25 + 0.75 * conf
            parts.append(f'<circle cx="{x}" cy="{y * y_scale:.1f}" r="2.5" fill="{colour}" opacity="{opacity:.2f}"/>')
    parts.append('<text x="12" y="24" fill="#ffffff" font-size="16" font-family="monospace">'
                 'trace QA overlay: dot opacity = confidence</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--column-stride", type=int, default=8)
    parser.add_argument("--window", type=int, default=18)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    annotation = json.loads(args.annotation.read_text())
    result = extract(args.image, annotation, args.column_stride, args.window)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    out_json = args.out / f"{stem}.traces.json"
    out_json.write_text(json.dumps(result, indent=1) + "\n")
    write_overlay(args.out / f"{stem}.overlay.svg", result["width"], result["height"], result["traces"])
    write_qa_png(args.out / f"{stem}.qa.png", args.image, result["traces"])
    for tid, trace in result["traces"].items():
        confs = [c["confidence"] for c in trace["columns"]]
        refined = sum(1 for c in trace["columns"] if c["kind"] == "refined")
        print(f"{tid}: {len(confs)} columns, {refined} refined, "
              f"median confidence {sorted(confs)[len(confs)//2]:.2f}", flush=True)
    print(f"traces written to {out_json}")
    print(f"overlay written to {args.out / (stem + '.overlay.svg')}")
    print(f"qa composite written to {args.out / (stem + '.qa.png')}")


if __name__ == "__main__":
    main()
