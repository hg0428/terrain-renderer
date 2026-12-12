"""Shared measurement primitives.

Every primitive is exact about three things: what space the input is in, what
units the output carries, and how many samples fed it. Analysis modules compose
these; they do not reimplement masking, linearization or percentiles.

Conventions:
- images are uint8 (h, w, 3) straight from the PNG
- linearization is the exact sRGB EOTF (see color.py)
- "relative luminance" means linear-light display luminance, 1.0 = encoded
  white; dimensionless, and never a physical light level
- sample counts are pixel counts after masking
"""

import numpy as np

from .color import linearize_srgb, luminance

PCTS = (5, 25, 50, 75, 95)


def linear_luminance(img_u8):
    """Full-image relative display luminance, float64 (h, w)."""
    return luminance(linearize_srgb(img_u8[:, :, :3]))


def region_pixels(arr, mask):
    """Values of array `arr` inside `mask`, flattened. Counts are len()."""
    return arr[mask]


def luminance_summary(lum, mask):
    """Percentile/mean summary of relative luminance inside a mask.

    Units: relative display luminance (dimensionless, 1.0 = encoded white).
    """
    vals = lum[mask]
    n = int(vals.size)
    if n == 0:
        raise ValueError("empty sample")
    out = {
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "min": float(vals.min()),
        "max": float(vals.max()),
        "sample_count": n,
    }
    for p in PCTS:
        out[f"p{p}"] = float(np.percentile(vals, p))
    out["std"] = float(vals.std())
    return out


def channel_means(img_u8, mask):
    """Mean linearized R, G, B inside a mask. Units: linear channel value in [0, 1]."""
    lin = linearize_srgb(img_u8[:, :, :3])
    out = {}
    n = int(mask.sum())
    if n == 0:
        raise ValueError("empty sample")
    for i, c in enumerate("rgb"):
        out[c] = float(lin[:, :, i][mask].mean())
    out["sample_count"] = n
    return out


def luminance_ratio(high_summary, low_summary):
    """Ratio of two means with units attached. Dimensionless.

    Use for shadowed-vs-sunlit style comparisons. Direction is explicit in the
    caller's question text; nothing here decides which side is 'up'.
    """
    return high_summary["mean"] / max(low_summary["mean"], 1e-12)


def _boxmean(arr, s):
    """Uniform s-by-s box mean anchored at each top-left position.

    Returns an array of the input shape; entries within s-1 of the right or
    bottom edge are zero and must be excluded by the caller's support logic.
    Exact cumulative-sum integral imaging, no approximation.
    """
    h, w = arr.shape
    pad = np.zeros((h + 1, w + 1), dtype=np.float64)
    pad[1:, 1:] = np.cumsum(np.cumsum(arr.astype(np.float64), axis=0), axis=1)
    out = np.zeros_like(arr, dtype=np.float64)
    hs, ws = h - s + 1, w - s + 1
    if hs <= 0 or ws <= 0:
        return out
    yy, xx = np.meshgrid(np.arange(hs), np.arange(ws), indexing="ij")
    out[:hs, :ws] = (pad[yy + s, xx + s] - pad[yy, xx + s] - pad[yy + s, xx] + pad[yy, xx]) / (s * s)
    return out


def detail_at_scales(lum, mask, scales=(2, 4, 8, 16, 32)):
    """Octave-band detail energy: how much structure lives at each scale.

    Method: for octave s, the detail image is boxmean_s(x) - boxmean_2s(x) — a
    difference-of-boxes band pass isolating structure finer than 2s but coarser
    than s. The measure is the RMS of the detail image over anchors whose 2s
    window lies entirely inside the region, so no sample ever leaves the
    annotated surface. A flat region scores 0 at every octave; a checkerboard
    peaks at the octave of its period and falls away on both sides. Units of
    `rms_by_scale`: relative luminance (dimensionless). `variance_by_scale` is
    the same quantity squared.
    """
    valid = mask.astype(np.float64)
    x = lum.astype(np.float64) * valid
    # each needed box size is convolved once and shared across octaves: the 2s
    # mean of octave s is the s mean of octave 2s. Numerically identical to
    # recomputing per octave — this is memoization, not approximation.
    sizes = sorted({s for s in scales} | {2 * s for s in scales})
    xmeans, vmeans = {}, {}
    for sz in sizes:
        vmeans[sz] = _boxmean(valid, sz)
        xmeans[sz] = _boxmean(x, sz) / np.maximum(vmeans[sz], 1e-12)
    out_var, out_rms, counts = {}, {}, {}
    for s in scales:
        s2 = s * 2
        mean_s = xmeans[s]
        mean_2s = xmeans[s2]
        support = vmeans[s2]
        full = support >= 0.999
        diff = mean_s - mean_2s
        n = int(full.sum())
        counts[s] = n
        if n:
            v = float((diff[full] ** 2).mean())
        else:
            v = float("nan")
        out_var[s] = v
        out_rms[s] = float(np.sqrt(v)) if n else float("nan")
    return {
        "rms_by_scale": {str(s): out_rms[s] for s in scales},
        "variance_by_scale": {str(s): out_var[s] for s in scales},
        "sample_count_by_scale": {str(s): counts[s] for s in scales},
    }


def vertical_gradient(lum, mask):
    """Row-wise median luminance through a region, fit against normalized row position.

    Method: median luminance of each image row inside the mask, robust linear
    fit (least squares on rows with at least 8 samples) against the row's
    normalized position in the image (0 top, 1 bottom). Returns endpoints and
    slope. Units: relative luminance per full image height. Sign is in image
    rows, so a sky that brightens toward the horizon has a positive slope when
    the horizon is below the zenith in frame.
    """
    h = lum.shape[0]
    rows = []
    for y in range(h):
        vals = lum[y][mask[y]]
        if vals.size >= 8:
            rows.append((y, float(np.median(vals)), int(vals.size)))
    if len(rows) < 4:
        raise ValueError(f"only {len(rows)} rows with enough samples for a gradient")
    ys = np.array([r[0] for r in rows], dtype=np.float64) / max(h - 1, 1)
    ms = np.array([r[1] for r in rows], dtype=np.float64)
    a = np.vstack([ys, np.ones_like(ys)]).T
    slope, intercept = np.linalg.lstsq(a, ms, rcond=None)[0]
    return {
        "slope_per_image_height": float(slope),
        "top_intercept": float(intercept),
        "row_count": len(rows),
        "sample_count": int(sum(r[2] for r in rows)),
    }


def chroma_ratio(img_u8, mask):
    """Mean chromatic direction inside a region, as channel ratios over luminance.

    Units: dimensionless. For questions like 'is shadowed snow blue' — the
    blue-to-red ratio in linear light answers it without touching absolutes.
    """
    lin = linearize_srgb(img_u8[:, :, :3])
    n = int(mask.sum())
    if n == 0:
        raise ValueError("empty sample")
    r = float(lin[:, :, 0][mask].mean())
    g = float(lin[:, :, 1][mask].mean())
    b = float(lin[:, :, 2][mask].mean())
    return {
        "mean_rgb": [r, g, b],
        "blue_over_red": b / max(r, 1e-12),
        "green_over_red": g / max(r, 1e-12),
        "sample_count": n,
    }
