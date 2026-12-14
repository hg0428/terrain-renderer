#!/usr/bin/env python3
"""Texture metrics for matched pixel footprints: our renders against reference photos.

    uv run --offline --no-project --with numpy python tools/reference-study/texture.py \
        --config tools/reference-study/texture.example.json [--out target/reference-study/texture]

(`--offline` only because nothing may be downloaded here; with a populated uv cache or the
local `.venv` that has numpy, plain `python3` also works.) Needs numpy only: Pillow, SciPy and
matplotlib are not available offline, so JPEGs and PNGs are decoded by macOS `sips` (to BMP)
and the figure is drawn with the reference study's own 5x7 font and PNG writer.

Config (JSON): {"regions": [{"label", "image", "box": [x0, y0, x1, y1], "footprint_mm",
"footprint_is_estimate" (optional), "size": [w, h] (optional, .f32 only)}], "band_cpp": [lo, hi]
(optional)}. Relative paths resolve against the current directory, then the renderer root.

An image is either
  * a raw linear radiance file (`*.radiance.f32` or `*.pathtrace.f32` from `explorer --shot`):
    width x height, row-major from the top, 4 little-endian f32 per pixel, RGB in nits; the
    size comes from `size` or from the `.capture.json` sitting beside it; or
  * any image `sips` reads (JPEG, PNG), linearised with the inverse sRGB curve.
A photo or an 8-bit PNG is only approximately linear: the camera (or our tonemap) applied a
tone curve, grading and highlight roll-off that the inverse sRGB curve does not undo. Compare
spectrum shapes and slopes across kinds; compare absolute CoV, glint fractions and means only
within a kind. Photo luminance is relative display luminance (1.0 = encoded white), not nits.

`box` is in source pixels, x1/y1 exclusive. `footprint_mm` is the size of one source pixel on
the surface in millimetres at the box (the sample spacing in the spectrum).

Per region: mean luminance; coefficient of variation of luminance after removing a broad
gradient (Gaussian high-pass, sigma 8 px); the radially averaged power spectrum of the
mean-normalised luminance (Hann window; per cycles/pixel and per cycles/metre); the log-log
slope over the resolved band; the fraction of pixels above 2x, 5x and 10x the local mean
(Gaussian, sigma 8 px); and the chromaticity r, g, b / (r + g + b) of the region mean.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
RENDERER = os.path.abspath(os.path.join(ROOT, "..", ".."))
sys.path.insert(0, ROOT)

if os.environ.get("REFSTUDY_BOOTSTRAPPED") != "1":
    try:
        import numpy  # noqa: F401
    except ImportError:
        venv_py = os.path.join(ROOT, ".venv", "bin", "python")
        if os.path.exists(venv_py):
            os.environ["REFSTUDY_BOOTSTRAPPED"] = "1"
            os.execv(venv_py, [venv_py, os.path.abspath(__file__)] + sys.argv[1:])
        raise SystemExit("numpy missing: use `uv run --offline --no-project --with numpy python ...`")

import numpy as np  # noqa: E402

from refstudy import pngio  # noqa: E402
from refstudy.color import LUMINANCE_WEIGHTS, linearize_srgb  # noqa: E402
from refstudy.font5x7 import draw_text  # noqa: E402
from refstudy.overlay import PALETTE, _draw_line  # noqa: E402

SIGMA_PX = 8.0
SPECK_FACTORS = (2.0, 5.0, 10.0)
DEFAULT_BAND_CPP = (0.02, 0.25)  # cycles/pixel: above the box scale, below the optics/JPEG roll-off
BINS = 24
CLIP_LINEAR = 0.99  # linear value of 8-bit 254.5: a channel at or above it is clipped
PHOTO_NOTE = (
    "Photos and 8-bit PNGs are only approximately linear: they are inverse-sRGB linearised, "
    "but the camera's (or our) tone curve, grading and highlight roll-off are not undone. "
    "Luminance of those is relative display luminance (1.0 = white), not nits. Compare spectrum "
    "shapes and slopes across kinds; compare CoV, speck fractions and means within a kind."
)


def resolve(path):
    for base in (os.getcwd(), RENDERER):
        candidate = os.path.join(base, path)
        if os.path.exists(candidate):
            return candidate
    raise SystemExit(f"missing file: {path} (looked in {os.getcwd()} and {RENDERER})")


def read_bmp(path):
    """24- or 32-bit uncompressed BMP (what `sips -s format bmp` writes) -> uint8 (h, w, 3) RGB."""
    data = open(path, "rb").read()
    offset = int.from_bytes(data[10:14], "little")
    width = int.from_bytes(data[18:22], "little", signed=True)
    height = int.from_bytes(data[22:26], "little", signed=True)
    bits = int.from_bytes(data[28:30], "little")
    compression = int.from_bytes(data[30:34], "little")
    if bits not in (24, 32) or compression not in (0, 3):
        raise SystemExit(f"{path}: unsupported BMP ({bits} bit, compression {compression})")
    top_down = height < 0
    height = abs(height)
    texel = bits // 8
    stride = (width * texel + 3) // 4 * 4
    rows = np.frombuffer(data, np.uint8, count=stride * height, offset=offset).reshape(height, stride)
    pixels = rows[:, : width * texel].reshape(height, width, texel)[..., [2, 1, 0]]
    return np.ascontiguousarray(pixels if top_down else pixels[::-1])


def load_srgb_image(path):
    with tempfile.TemporaryDirectory() as tmp:
        bmp = os.path.join(tmp, "image.bmp")
        done = subprocess.run(["sips", "-s", "format", "bmp", path, "--out", bmp], capture_output=True, text=True)
        if done.returncode != 0 or not os.path.exists(bmp):
            raise SystemExit(f"sips could not decode {path}: {done.stderr.strip() or done.stdout.strip()}")
        return read_bmp(bmp)


def f32_size(path, region):
    if "size" in region:
        return tuple(region["size"])
    name = os.path.basename(path)
    for suffix in (".radiance.f32", ".pathtrace.f32"):
        if name.endswith(suffix):
            sidecar = os.path.join(os.path.dirname(path), name[: -len(suffix)] + ".capture.json")
            if os.path.exists(sidecar):
                image = json.load(open(sidecar))["image"]
                return (image["width"], image["height"])
    raise SystemExit(f"{path}: give \"size\": [w, h], or keep the .capture.json beside the .f32 file")


def load_region_rgb(region):
    """Linear RGB float64 (h, w, 3) of the region's box, and the kind of image it came from."""
    path = resolve(region["image"])
    x0, y0, x1, y1 = region["box"]
    if path.endswith(".f32"):
        width, height = f32_size(path, region)
        raw = np.fromfile(path, "<f4")
        if raw.size != width * height * 4:
            raise SystemExit(f"{path}: {raw.size} floats, expected {width}x{height}x4")
        rgb = raw.reshape(height, width, 4)[..., :3]
        kind = "linear radiance (nits)"
    else:
        rgb8 = load_srgb_image(path)
        height, width = rgb8.shape[:2]
        rgb = None
        kind = "sRGB image, inverse-sRGB linearised (approximately linear)"
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise SystemExit(f"{region['label']}: box {region['box']} is outside the {width}x{height} image")
    if rgb is None:
        rgb = linearize_srgb(rgb8[y0:y1, x0:x1])
        return rgb, kind
    return rgb[y0:y1, x0:x1].astype(np.float64), kind


def gaussian_blur(image, sigma):
    """Separable Gaussian with reflected edges."""
    radius = int(np.ceil(4 * sigma))
    taps = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    taps /= taps.sum()
    out = image
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (radius, radius)
        padded = np.pad(out, pad, mode="reflect")
        size = out.shape[axis]
        acc = np.zeros_like(out)
        for i, tap in enumerate(taps):
            acc += tap * np.take(padded, np.arange(i, i + size), axis=axis)
        out = acc
    return out


def radial_spectrum(y, edges):
    """Radially averaged power spectrum of mean-normalised `y`, in relative variance * px^2 per
    (cycle/px)^2 (a Hann-windowed periodogram; its mean over the whole plane is the variance)."""
    x = y / y.mean() - 1.0
    h, w = x.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.fft2(x * window)) ** 2 / np.sum(window**2)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    radius = np.hypot(fx, fy)
    index = np.digitize(radius.ravel(), edges) - 1
    valid = (index >= 0) & (index < len(edges) - 1)
    counts = np.bincount(index[valid], minlength=len(edges) - 1)
    sums = np.bincount(index[valid], weights=power.ravel()[valid], minlength=len(edges) - 1)
    freq_sums = np.bincount(index[valid], weights=radius.ravel()[valid], minlength=len(edges) - 1)
    keep = counts > 0
    return freq_sums[keep] / counts[keep], sums[keep] / counts[keep], counts[keep]


def loglog_slope(freq, power, lo, hi):
    pick = (freq >= lo) & (freq <= hi) & (power > 0)
    if pick.sum() < 3:
        return None
    slope, intercept = np.polyfit(np.log10(freq[pick]), np.log10(power[pick]), 1)
    return {"slope": float(slope), "bins": int(pick.sum())}


def analyse(region, band_cpp):
    rgb, kind = load_region_rgb(region)
    if not np.isfinite(rgb).all():
        raise SystemExit(f"{region['label']}: non-finite values in the box")
    y = rgb @ LUMINANCE_WEIGHTS
    h, w = y.shape
    mean = float(y.mean())
    if mean <= 0:
        raise SystemExit(f"{region['label']}: mean luminance is 0 (no geometry in the box?)")
    zero_fraction = float((y == 0).mean())
    broad = gaussian_blur(y, SIGMA_PX)
    metres_per_px = region["footprint_mm"] * 1e-3

    # Highest frequency with a full ring of samples is Nyquist (0.5); the lowest is one cycle per box.
    lowest = 1.0 / max(h, w)
    edges = np.geomspace(lowest, 0.5, BINS + 1)
    f_cpp, power, counts = radial_spectrum(y, edges)
    f_cpm = f_cpp / metres_per_px
    power_per_cpm2 = power * metres_per_px**2  # same variance integral: df_px^2 = df_m^2 * m_per_px^2
    band = loglog_slope(f_cpp, power, *band_cpp)

    chroma = rgb.reshape(-1, 3).mean(axis=0)
    return {
        "label": region["label"],
        "image": region["image"],
        "image_kind": kind,
        "box": region["box"],
        "size_px": [w, h],
        "footprint_mm_per_px": region["footprint_mm"],
        "footprint_is_estimate": bool(region.get("footprint_is_estimate", False)),
        "mean_luminance": mean,
        "luminance_units": "nits" if kind.startswith("linear radiance") else "relative display luminance (1 = white)",
        "zero_pixel_fraction": zero_fraction,
        # Clipped 8-bit pixels hide glints and flatten CoV; absent for float radiance.
        "clipped_fraction": None if kind.startswith("linear radiance") else float((rgb.max(axis=2) >= CLIP_LINEAR).mean()),
        "cov_highpass": float((y - broad).std() / mean),
        "cov_raw": float(y.std() / mean),
        "speck_fraction_above_local_mean": {f"{int(k)}x": float((y > k * broad).mean()) for k in SPECK_FACTORS},
        "chromaticity_rgb": [float(c) for c in chroma / chroma.sum()],
        "spectrum": {
            "units_cycles_per_pixel": "relative variance * px^2 per (cycle/px)^2",
            "units_cycles_per_metre": "relative variance * m^2 per (cycle/m)^2",
            "cycles_per_pixel": f_cpp.tolist(),
            "cycles_per_metre": f_cpm.tolist(),
            "power_per_cpp2": power.tolist(),
            "power_per_cpm2": power_per_cpm2.tolist(),
            "samples_per_bin": counts.tolist(),
        },
        "slope_resolved_band": None
        if band is None
        else {**band, "band_cycles_per_pixel": list(band_cpp), "band_cycles_per_metre": [band_cpp[0] / metres_per_px, band_cpp[1] / metres_per_px]},
    }


def add_common_band_slopes(results):
    """Slope of each spectrum over the cycles/metre range every region resolves, when there is one."""
    lo = max(r["slope_resolved_band"]["band_cycles_per_metre"][0] for r in results if r["slope_resolved_band"])
    hi = min(r["slope_resolved_band"]["band_cycles_per_metre"][1] for r in results if r["slope_resolved_band"])
    common = {"band_cycles_per_metre": [lo, hi], "overlap_decades": float(np.log10(hi / lo)) if hi > lo else 0.0}
    for r in results:
        s = r["spectrum"]
        fit = loglog_slope(np.array(s["cycles_per_metre"]), np.array(s["power_per_cpm2"]), lo, hi) if hi > lo else None
        r["slope_common_band"] = fit
    return common


def draw_figure(results, path):
    width, height = 1180, 760
    left, right, top, bottom = 110, 30, 40, 120
    img = np.full((height, width, 3), 255, np.uint8)
    fx = [np.array(r["spectrum"]["cycles_per_metre"]) for r in results]
    py = [np.array(r["spectrum"]["power_per_cpm2"]) for r in results]
    x_lo = np.floor(np.log10(min(f.min() for f in fx)))
    x_hi = np.ceil(np.log10(max(f.max() for f in fx)))
    positive = np.concatenate([p[p > 0] for p in py])
    y_lo = np.floor(np.log10(positive.min()))
    y_hi = np.ceil(np.log10(positive.max()))
    plot_w, plot_h = width - left - right, height - top - bottom

    def sx(v):
        return left + (np.log10(v) - x_lo) / (x_hi - x_lo) * plot_w

    def sy(v):
        return top + (y_hi - np.log10(v)) / (y_hi - y_lo) * plot_h

    grid, axis = (225, 225, 225), (40, 40, 40)
    for e in range(int(x_lo), int(x_hi) + 1):
        for m in range(1, 10):
            v = m * 10.0**e
            if x_lo <= np.log10(v) <= x_hi:
                x = int(round(sx(v)))
                _draw_line(img, x, top, x, top + plot_h, grid if m > 1 else (190, 190, 190), 1)
        draw_text(img, int(round(sx(10.0**e))) - 12, top + plot_h + 8, f"1E{e}", axis, 2)
    for e in range(int(y_lo), int(y_hi) + 1):
        y = int(round(sy(10.0**e)))
        _draw_line(img, left, y, left + plot_w, y, (190, 190, 190), 1)
        draw_text(img, 8, y - 7, f"1E{e}", axis, 2)
    _draw_line(img, left, top, left, top + plot_h, axis, 2)
    _draw_line(img, left, top + plot_h, left + plot_w, top + plot_h, axis, 2)
    draw_text(img, left + plot_w // 2 - 90, top + plot_h + 34, "CYCLES/M (SURFACE)", axis, 2)
    draw_text(img, 8, 10, "POWER OF LUMINANCE/MEAN (M2 PER (CYCLE/M)2), HANN WINDOW, RADIAL MEAN", axis, 2)

    for i, (f, p) in enumerate(zip(fx, py)):
        color = PALETTE[i % len(PALETTE)]
        pts = [(sx(a), sy(b)) for a, b in zip(f, p) if b > 0]
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            _draw_line(img, xa, ya, xb, yb, color, 2)
        for x, y in pts:
            img[max(0, int(y) - 2) : int(y) + 3, max(0, int(x) - 2) : int(x) + 3] = color
        ly = top + plot_h + 62 + 22 * (i % 3)
        lx = left + (i // 3) * 360
        img[ly : ly + 14, lx : lx + 26] = color
        draw_text(img, lx + 34, ly, results[i]["label"][:34], axis, 2)
    pngio.encode(path, img)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default=os.path.join(RENDERER, "target", "reference-study", "texture"), help="output prefix: writes <out>.json and <out>.png")
    args = parser.parse_args()
    config = json.load(open(resolve(args.config)))
    band = tuple(config.get("band_cpp", DEFAULT_BAND_CPP))
    results = [analyse(r, band) for r in config["regions"]]
    common = add_common_band_slopes(results)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    figure = args.out + ".png"
    draw_figure(results, figure)
    report = {
        "note": PHOTO_NOTE,
        "method": {
            "highpass_sigma_px": SIGMA_PX,
            "local_mean": f"Gaussian, sigma {SIGMA_PX} px",
            "spectrum": "Hann window, 2D FFT, radial average in log-spaced bins from 1/max(w,h) to Nyquist",
            "slope_band_cycles_per_pixel": list(band),
        },
        "common_band": common,
        "regions": results,
        "figure": figure,
    }
    with open(args.out + ".json", "w") as f:
        json.dump(report, f, indent=1)
        f.write("\n")
    print(PHOTO_NOTE)
    for r in results:
        s = r["speck_fraction_above_local_mean"]
        band_fit = r["slope_resolved_band"]
        common_fit = r["slope_common_band"]
        print(
            f"{r['label']}: mean {r['mean_luminance']:.4g} ({r['luminance_units']}), CoV high-pass {r['cov_highpass']:.4f} "
            f"(raw {r['cov_raw']:.4f}), slope {band_fit['slope']:.2f} over {band[0]}-{band[1]} c/px"
            if band_fit
            else f"{r['label']}: too few bins for a slope",
        )
        print(
            f"    specks >2x {s['2x']:.2e} >5x {s['5x']:.2e} >10x {s['10x']:.2e}; rgb/sum "
            + " ".join(f"{c:.3f}" for c in r["chromaticity_rgb"])
            + (f"; clipped {r['clipped_fraction']:.3f}" if r["clipped_fraction"] is not None else "")
            + f"; {r['footprint_mm_per_px']} mm/px{' (ESTIMATE)' if r['footprint_is_estimate'] else ''}"
            + (f"; slope in common band {common_fit['slope']:.2f}" if common_fit else "")
        )
    print(f"common cycles/m band {common['band_cycles_per_metre'][0]:.3g}-{common['band_cycles_per_metre'][1]:.3g} ({common['overlap_decades']:.2f} decades)")
    print(f"wrote {args.out}.json and {figure}")


if __name__ == "__main__":
    main()
