#!/usr/bin/env python3
"""Crop utility: dump a full-resolution window of a reference image as a PNG.

Agents use this to inspect candidate regions at 1:1 before drawing polygons:

    python3 tools/reference-study/crop.py <stem> <x0> <y0> <x1> <y1> [out.png]

Output defaults to target/reference-study/crops/<stem>.<x0>x<y0>-<x1>x<y1>.png.
Uses the same decode cache as run.py, so repeat crops of one image are fast.
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# numpy provisioning is shared with run.py
import runpy  # noqa: F401

if os.environ.get("REFSTUDY_BOOTSTRAPPED") != "1":
    try:
        import numpy  # noqa: F401
    except ImportError:
        venv_py = os.path.join(ROOT, ".venv", "bin", "python")
        if os.path.exists(venv_py) and os.path.abspath(venv_py) != os.path.abspath(sys.executable):
            os.environ["REFSTUDY_BOOTSTRAPPED"] = "1"
            os.execv(venv_py, [venv_py, os.path.abspath(__file__)] + sys.argv[1:])
        raise SystemExit("numpy missing: run tools/reference-study/run.py once first to provision the offline venv")

import numpy as np  # noqa: E402

from refstudy import pngio  # noqa: E402
from refstudy.cache import decode_cached  # noqa: E402


def main():
    if len(sys.argv) < 6:
        raise SystemExit(__doc__)
    stem, x0, y0, x1, y1 = sys.argv[1], *map(int, sys.argv[2:6])
    renderer = os.path.abspath(os.path.join(ROOT, "..", ".."))
    png = os.path.join(renderer, "reference-images", f"{stem}.png")
    if not os.path.exists(png):
        raise SystemExit(f"missing reference: {png}")
    # reuse the runner's cache logic without importing argparse side effects
    arr, meta = decode_cached(png, stem, os.path.join(renderer, "target", "reference-study"))
    h, w = arr.shape[:2]
    x0c, x1c = max(0, x0), min(w, x1)
    y0c, y1c = max(0, y0), min(h, y1)
    if x1c <= x0c or y1c <= y0c:
        raise SystemExit(f"empty crop: requested {x0},{y0}-{x1},{y1} in {w}x{h}")
    crop = arr[y0c:y1c, x0c:x1c, :3]
    out = sys.argv[6] if len(sys.argv) > 6 else os.path.join(
        renderer, "target", "reference-study", "crops", f"{stem}.{x0}x{y0}-{x1}x{y1}.png"
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pngio.encode(out, crop)
    print(out)


if __name__ == "__main__":
    main()
