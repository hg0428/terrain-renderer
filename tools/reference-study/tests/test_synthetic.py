#!/usr/bin/env python3
"""Synthetic-input tests for the reference-study calculation core.

Every calculation the agents build on is exercised here on inputs whose correct
answer is known exactly or to tight tolerance. Run directly or through
`python3 tools/reference-study/run.py --selftest`. These are the study's own
guard rails: a measurement pipeline that cannot reproduce known answers on
synthetic inputs has no business measuring photographs.
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from refstudy import pngio, validate
from refstudy.color import linearize_srgb, luminance
from refstudy.regions import polygon_mask, polygon_area, bounds_check, self_intersects
from refstudy.stats import (
    luminance_summary,
    detail_at_scales,
    vertical_gradient,
    chroma_ratio,
    linear_luminance,
)

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILURES.append(name)


def test_png_roundtrip():
    """Encode then decode returns the exact pixels — the codec pair is lossless."""
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(37, 53, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "rt.png")
        pngio.encode(p, img)
        arr, meta = pngio.decode(p)
    check("png roundtrip exact", np.array_equal(arr[:, :, :3], img))
    check("png roundtrip meta", meta["width"] == 53 and meta["height"] == 37)


def test_linearization():
    """sRGB EOTF: endpoints exact, mid grey matches the published 0.2140."""
    x = linearize_srgb(np.array([[[0, 0, 0], [255, 255, 255], [128, 128, 128]]], dtype=np.uint8))
    check("srgb black exact", x[0, 0, 0] == 0.0)
    check("srgb white exact", x[0, 1, 0] == 1.0)
    mid = x[0, 2, 0]
    check("srgb 128 ~ 0.2158", abs(mid - 0.2158) < 5e-4, f"got {mid}")
    # linear segment boundary: value 10/255 is below 0.04045*255=10.31 -> linear branch
    v10 = linearize_srgb(np.array([[[10, 10, 10]]], dtype=np.uint8))[0, 0, 0]
    check("srgb linear branch", abs(v10 - (10 / 255) / 12.92) < 1e-9)


def test_polygon_mask_area():
    """Rasterized masks of known shapes carry the right pixels."""
    # axis-aligned square on exact pixel boundaries: area in px == mask count exactly
    shape = (20, 20)
    sq = [[2.0, 2.0], [8.0, 2.0], [8.0, 8.0], [2.0, 8.0]]
    m = polygon_mask(shape, sq)
    check("square mask count", int(m.sum()) == 36, f"got {int(m.sum())}")
    check("square mask inside", bool(m[2, 2]) and bool(m[7, 7]))
    check("square mask outside", not m[1, 1] and not m[8, 8])
    # triangle half of a 10x10 square on boundaries -> about half, exact count known:
    # pixels whose centres (x+0.5,y+0.5) satisfy x+y < 10 within [0,10)^2
    tri = [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]]
    mt = polygon_mask(shape, tri)
    expected = sum(1 for yy in range(10) for xx in range(10) if (xx + 0.5) + (yy + 0.5) < 10.0)
    check("triangle mask count", int(mt.sum()) == expected, f"got {int(mt.sum())} want {expected}")
    # shoelace area of the unit square
    check("shoelace unit square", abs(polygon_area([[0, 0], [1, 0], [1, 1], [0, 1]])) == 1.0)
    # bounds and self-intersection
    check("bounds ok", bounds_check(shape, sq))
    check("bounds rejects", not bounds_check(shape, [[-1, 0], [5, 0], [5, 5]]))
    bowtie = [[0, 0], [4, 4], [4, 0], [0, 4]]
    check("self-intersect detected", self_intersects(bowtie))
    check("simple not flagged", not self_intersects(sq))


def test_luminance_summary():
    """Statistics on a constant and a two-level image recover known values."""
    lum = np.full((10, 10), 0.25)
    mask = np.ones((10, 10), dtype=bool)
    s = luminance_summary(lum, mask)
    check("constant mean", abs(s["mean"] - 0.25) < 1e-12)
    check("constant std zero", s["std"] < 1e-12)
    check("constant count", s["sample_count"] == 100)
    lum2 = np.zeros((10, 10))
    lum2[:, 5:] = 1.0
    s2 = luminance_summary(lum2, mask)
    check("two-level mean", abs(s2["mean"] - 0.5) < 1e-12)
    check("two-level p5/p95", abs(s2["p5"] - 0.0) < 1e-9 and abs(s2["p95"] - 1.0) < 1e-9)


def test_detail_at_scales():
    """Octave-band detail: exact brute-force agreement plus correct scale behaviour."""
    # 1. exact agreement with a brute-force reference on random input
    rng = np.random.default_rng(3)
    n = 24
    lum = rng.random((n, n))
    mask = np.ones((n, n), dtype=bool)
    mask[3:9, 5:11] = False  # a hole so support logic is exercised
    d = detail_at_scales(lum, mask, scales=(2,))
    s = 2
    diffs = []
    for y in range(0, n - 2 * s + 1):
        for x in range(0, n - 2 * s + 1):
            win2 = mask[y : y + 2 * s, x : x + 2 * s]
            if not win2.all():
                continue
            ms = lum[y : y + s, x : x + s].mean()
            m2s = lum[y : y + 2 * s, x : x + 2 * s].mean()
            diffs.append((ms - m2s) ** 2)
    brute_var = float(np.mean(diffs))
    got_var = d["variance_by_scale"]["2"]
    check("detail brute-force exact", abs(got_var - brute_var) < 1e-9, f"got {got_var} want {brute_var}")
    check("detail count exact", d["sample_count_by_scale"]["2"] == len(diffs), f"got {d['sample_count_by_scale']['2']} want {len(diffs)}")

    # 2. flat input is zero at every octave
    flat = np.full((32, 32), 0.3)
    fullmask = np.ones((32, 32), dtype=bool)
    df = detail_at_scales(flat, fullmask, scales=(2, 4, 8))
    check("flat detail zero", all(abs(df["variance_by_scale"][str(k)]) < 1e-12 for k in (2, 4, 8)))

    # 3. a period-4 checkerboard peaks at fine octaves and dies at coarse ones
    nn = 64
    yy, xx = np.meshgrid(np.arange(nn), np.arange(nn), indexing="ij")
    board = (((xx // 2) + (yy // 2)) % 2).astype(np.float64)
    bm = np.ones((nn, nn), dtype=bool)
    db = detail_at_scales(board, bm, scales=(2, 8))
    check(
        "checker band ordering",
        db["rms_by_scale"]["2"] > 4.0 * db["rms_by_scale"]["8"],
        f"rms2={db['rms_by_scale']['2']:.4f} rms8={db['rms_by_scale']['8']:.4f}",
    )
    # 4. a period-32 sinusoid carries more energy at octave 8 than octave 2
    sinus = 0.5 + 0.5 * np.sin(2 * np.pi * xx / 32.0)
    ds = detail_at_scales(sinus, bm, scales=(2, 8))
    check(
        "sinusoid band ordering",
        ds["rms_by_scale"]["8"] > ds["rms_by_scale"]["2"],
        f"rms2={ds['rms_by_scale']['2']:.5f} rms8={ds['rms_by_scale']['8']:.5f}",
    )


def test_vertical_gradient():
    """A synthetic linear ramp returns its exact slope."""
    h, w = 100, 20
    rows = np.linspace(0.1, 0.9, h)  # luminance increasing downward
    lum = np.repeat(rows[:, None], w, axis=1)
    mask = np.ones((h, w), dtype=bool)
    g = vertical_gradient(lum, mask)
    expected_slope = (0.9 - 0.1) * (h / (h - 1)) / 1.0  # per normalized row position
    # normalized position is y/(h-1), so slope is total rise 0.8 exactly
    check("gradient slope exact", abs(g["slope_per_image_height"] - 0.8) < 1e-6, f"got {g['slope_per_image_height']}")
    check("gradient intercept", abs(g["top_intercept"] - 0.1) < 2e-3, f"got {g['top_intercept']}")
    _ = expected_slope


def test_chroma_ratio():
    """Known pure colours return their exact channel ratios."""
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    img[:, :] = [64, 32, 128]
    mask = np.ones((8, 8), dtype=bool)
    c = chroma_ratio(img, mask)
    lin = linearize_srgb(img)
    lr, lg, lb = lin[0, 0]
    check("chroma blue/red exact", abs(c["blue_over_red"] - lb / lr) < 1e-9)
    check("chroma count", c["sample_count"] == 64)


def test_validation_rejects():
    """The validator rejects out-of-bounds, empty, self-intersecting and unitless input."""
    ann = {
        "schema": validate.ANNOTATION_SCHEMA,
        "image": {"file": "x.png", "width": 100, "height": 100},
        "colour_space": {
            "assumed_display_encoding": "sRGB",
            "transfer_function": "x",
            "luminance": "x",
        },
        "annotator": "test",
        "regions": [
            {
                "id": "bad",
                "label": "x",
                "question": "this is a long enough question",
                "polygon": [[-5, 0], [50, 0], [50, 50]],
                "confidence": 0.5,
            }
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "ann.json")
        with open(p, "w") as fh:
            json.dump(ann, fh)
        errs, _ = validate.validate_annotation(p, image_wh=(100, 100))
    check("oob polygon rejected", any("outside image bounds" in e for e in errs), str(errs))

    ann2 = json.loads(json.dumps(ann))
    ann2["regions"][0]["polygon"] = [[10, 10], [12, 10], [10, 12]]  # ~2px area: too small
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "ann.json")
        with open(p, "w") as fh:
            json.dump(ann2, fh)
        errs2, _ = validate.validate_annotation(p, image_wh=(100, 100))
    check("tiny sample rejected", any("empty or near-empty" in e or "area" in e for e in errs2), str(errs2))

    res = {
        "schema": validate.MEASUREMENTS_SCHEMA,
        "image": {"file": "x.png", "width": 100, "height": 100},
        "generator": "test",
        "measurements": [
            {
                "id": "m1",
                "question": "a sufficiently long question",
                "kind": "x",
                "regions": [],
                "method": "m",
                "value": 1.0,
                "sample_count": 10,
                "confidence": 0.5,
                # no units!
            }
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "res.json")
        with open(p, "w") as fh:
            json.dump(res, fh)
        errs3, _ = validate.validate_measurements(p)
    check("missing units rejected", any("units missing" in e for e in errs3), str(errs3))
    res["measurements"][0]["units"] = "dimensionless"
    res["measurements"][0]["value"] = float("nan")
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "res.json")
        with open(p, "w") as fh:
            json.dump(res, fh)
        errs4, _ = validate.validate_measurements(p)
    check("nan value rejected", any("NaN" in e for e in errs4), str(errs4))


def test_linear_luminance_pipeline():
    """End to end: a known sRGB triple produces the exact weighted luminance."""
    img = np.array([[[200, 100, 50]]], dtype=np.uint8)
    lum = linear_luminance(img)
    lin = linearize_srgb(img)
    expected = luminance(lin)[0, 0]
    check("linear luminance exact", abs(lum[0, 0] - expected) < 1e-12)
    check("luminance in range", 0.0 < lum[0, 0] < 1.0)


def main():
    test_png_roundtrip()
    test_linearization()
    test_polygon_mask_area()
    test_luminance_summary()
    test_detail_at_scales()
    test_vertical_gradient()
    test_chroma_ratio()
    test_validation_rejects()
    test_linear_luminance_pipeline()
    if FAILURES:
        print(f"\n{len(FAILURES)} synthetic test(s) FAILED")
        sys.exit(1)
    print("\nall synthetic tests pass")


if __name__ == "__main__":
    main()
