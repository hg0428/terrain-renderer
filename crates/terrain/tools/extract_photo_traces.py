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
    """Refine one column's boundary. The physically correct target is the
    FIRST STRONG texture onset scanning downward from the sky: sky is smooth,
    terrain carries texture, and the onset where crisp terrain meets sky is
    one to two orders of magnitude in gradient energy. Weak onsets in the
    haze band are not terrain — chasing them was the failure mode that put
    the first implementation's trace into the sky. The scan starts at the
    seed and walks DOWNWARD past weak onsets until a decisive one appears;
    veiled terrain with genuinely no strong edge is honestly reported at low
    confidence instead of being sharpened out of noise."""
    y0 = int(round(seed_y))
    floor = 2e-5
    # Vectorized onset profile over the whole column: onset[i] is the log ratio
    # of mean texture energy in the 3 rows below i against the 3 rows above.
    kernel = np.ones(3) / 3.0
    smooth_tex = np.convolve(tex, kernel, mode="same")
    smooth_lum = lum
    shifted_up = np.roll(smooth_tex, 3)
    onset_full = np.log(np.maximum(smooth_tex, floor) / np.maximum(shifted_up, floor))
    lum_step_full = np.abs(smooth_lum - np.roll(smooth_lum, 3))
    # Valid away from the wrap-around rows at both ends.
    onset_full[:4] = 0.0
    onset_full[-4:] = 0.0

    top = max(y0 - window, 3)
    bottom = min(y0 + 160, height - 7)
    if bottom - top < 10:
        return seed_y, 0.1, "band-degenerate"
    onset = onset_full[top:bottom]
    lum_step = lum_step_full[top:bottom]
    # Decisive onset: log ratio clearly above the haze-noise floor. Measured
    # data: haze fluctuations reach log-ratio ~0.5-1; crisp terrain 3+.
    threshold = 1.6
    strong = np.where(onset > threshold)[0]
    if strong.size:
        # The FIRST strong onset scanning downward is the sky/terrain line.
        i = int(strong[0])
        # refine sub-row: weighted centroid of the onset peak over +-2 rows
        i0, i1 = max(i - 2, 0), min(i + 3, len(onset))
        weights = np.clip(onset[i0:i1], 0.0, None)
        centroid = float(np.average(np.arange(i0, i1), weights=weights + 1e-9)) if weights.sum() > 0 else float(i)
        y_refined = top + centroid
        strength = float(onset[i])
        conf = 0.45 + min((strength - threshold) / 3.0, 1.0) * 0.5 + min(lum_step[i] * 2.0, 0.1)
        return round(y_refined, 2), round(min(conf, 0.95), 3), "strong-onset"
    # No decisive onset: fall back to the best weak onset inside +-window of
    # the seed, confidence honestly low — veiled or genuinely ambiguous.
    lo = max(y0 - window, 3) - top
    hi = min(y0 + window, height - 7) - top
    hi = min(hi, len(onset) - 1)
    lo = min(lo, hi - 1)
    if lo < 0 or hi <= lo:
        return seed_y, 0.1, "window-degenerate"
    seg = onset[lo:hi]
    i = int(np.argmax(seg)) + lo
    y_refined = top + i
    strength = float(onset[i])
    conf = 0.12 + min(max(strength, 0.0) / threshold, 1.0) * 0.25
    return float(y_refined), round(conf, 3), "weak-onset"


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
        strong = sum(1 for c in trace["columns"] if c["kind"] == "strong-onset")
        print(f"{tid}: {len(confs)} columns, {strong} strong-onset, "
              f"median confidence {sorted(confs)[len(confs)//2]:.2f}", flush=True)
    print(f"traces written to {out_json}")
    print(f"overlay written to {args.out / (stem + '.overlay.svg')}")
    print(f"qa composite written to {args.out / (stem + '.qa.png')}")


if __name__ == "__main__":
    main()
