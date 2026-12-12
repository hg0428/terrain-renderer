#!/usr/bin/env python3
"""reference-study — the one command that reruns everything.

Usage:
    python3 tools/reference-study/run.py                 # full run: all five groups + integration
    python3 tools/reference-study/run.py --group g2      # one agent group only
    python3 tools/reference-study/run.py --only snow-covered-alpine-ridge-panorama
    python3 tools/reference-study/run.py --check         # validate only, no measurement

Inputs:   reference-images/*.png (the 15 named references; the unnamed pasted
          image is excluded), tools/reference-study/annotations/g<N>/<stem>.json
Outputs:  target/reference-study/overlays/<stem>.overlay.png
          target/reference-study/results/<stem>.measurements.json
          target/reference-study/report.json          (full runs only)
Cache:    target/reference-study/decoded/<stem>.npy   (pure-python PNG decode is
          slow once, cached afterwards; delete the cache to force re-decode)

numpy comes from a local venv at tools/reference-study/.venv provisioned with
uv strictly offline (uv pip install --offline). Nothing is downloaded.
"""

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
RENDERER = os.path.abspath(os.path.join(ROOT, "..", ".."))
TARGET = os.path.join(RENDERER, "target", "reference-study")
VENV_PY = os.path.join(ROOT, ".venv", "bin", "python")

GROUPS = {
    "g1": {
        "module": "refstudy.agents.g1_ridges_snow",
        "images": [
            "snow-covered-alpine-ridge-panorama",
            "autumn-forest-ridges-at-sunset",
            "misty-autumn-ridges-under-orange-sky",
        ],
    },
    "g2": {
        "module": "refstudy.agents.g2_valley_meadow",
        "images": [
            "sunbeams-over-green-mountain-valley",
            "gravel-trail-through-ridgeline-meadow",
            "alpine-wildflower-meadow-and-snowy-peak",
            "sunlit-alpine-cliffs-and-wildflowers",
        ],
    },
    "g3": {
        "module": "refstudy.agents.g3_lakes",
        "images": [
            "clear-mountain-lake-with-rocky-shallows",
            "reflective-alpine-pool-beneath-cloudy-peaks",
        ],
    },
    "g4": {
        "module": "refstudy.agents.g4_water_fog",
        "images": [
            "alpine-waterfall-and-wildflower-stream",
            "forested-coastal-cliffs-and-village",
            "dynamic-fog-rising-over-rocky-water",
        ],
    },
    "g5": {
        "module": "refstudy.agents.g5_forest_night",
        "images": [
            "forest-floor-mushrooms-and-moss",
            "forest-sunbeams-and-fern-understory",
            "wet-stone-alley-at-night",
        ],
    },
}

ALL_STEMS = [s for g in GROUPS.values() for s in g["images"]]


def ensure_numpy():
    """Re-exec under the offline venv python when numpy is missing. No downloads."""
    try:
        import numpy  # noqa: F401

        return
    except ImportError:
        pass
    if sys.executable == os.path.abspath(VENV_PY) or sys.executable == VENV_PY:
        sys.exit("numpy missing even inside the study venv — the venv is broken; delete tools/reference-study/.venv and rerun")
    if not os.path.exists(VENV_PY):
        uv = None
        for cand in (os.path.expanduser("~/.local/bin/uv"), "uv"):
            if os.path.exists(cand) or cand == "uv":
                uv = cand
                break
        if uv is None:
            sys.exit("numpy unavailable and uv not found; cannot provision tools/reference-study/.venv offline")
        print("provisioning tools/reference-study/.venv offline (uv cache only, no downloads)")
        subprocess.run([uv, "venv", os.path.join(ROOT, ".venv"), "--quiet"], check=True)
        subprocess.run(
            [uv, "pip", "install", "--python", VENV_PY, "--offline", "numpy"],
            check=True,
        )
    os.execv(VENV_PY, [VENV_PY, os.path.abspath(__file__)] + sys.argv[1:])


ensure_numpy()

import numpy as np  # noqa: E402

sys.path.insert(0, ROOT)

from refstudy import pngio, validate  # noqa: E402
from refstudy.cache import decode_cached  # noqa: E402
from refstudy.overlay import render_overlay  # noqa: E402


def annotation_path(group, stem):
    return os.path.join(ROOT, "annotations", group, f"{stem}.json")


def results_path(stem):
    return os.path.join(TARGET, "results", f"{stem}.measurements.json")


def overlay_path(stem):
    return os.path.join(TARGET, "overlays", f"{stem}.overlay.png")


def run_image(group, stem, check_only=False):
    """Validate, overlay and measure one image. Returns (problems, results_or_none)."""
    problems = []
    png = os.path.join(RENDERER, "reference-images", f"{stem}.png")
    if not os.path.exists(png):
        return [f"{stem}: reference file missing: {png}"], None
    ann_path = annotation_path(group, stem)
    if not os.path.exists(ann_path):
        return [f"{stem}: annotation missing: {ann_path}"], None

    arr, meta = decode_cached(png, stem, TARGET)
    errs, ann = validate.validate_annotation(ann_path, image_wh=(meta["width"], meta["height"]))
    problems.extend(errs)
    if errs:
        return problems, None

    os.makedirs(os.path.join(TARGET, "overlays"), exist_ok=True)
    render_overlay(arr[:, :, :3] if arr.ndim == 3 else np.repeat(arr, 3, axis=2), ann, overlay_path(stem), pngio.encode)

    if check_only:
        return problems, None

    module = importlib.import_module(GROUPS[group]["module"])
    importlib.reload(module)
    lum_img = arr[:, :, :3] if arr.ndim == 3 else np.repeat(arr, 3, axis=2)
    measurements = module.analyze(lum_img, ann, meta)
    out = {
        "schema": validate.MEASUREMENTS_SCHEMA,
        "image": {"file": f"reference-images/{stem}.png", "width": meta["width"], "height": meta["height"]},
        "generator": GROUPS[group]["module"],
        "measurements": measurements["measurements"],
        "realness_elements": measurements.get("realness_elements", []),
    }
    os.makedirs(os.path.join(TARGET, "results"), exist_ok=True)
    with open(results_path(stem), "w") as fh:
        json.dump(out, fh, indent=1)
    rerrs, _ = validate.validate_measurements(results_path(stem), ann_path=ann_path)
    problems.extend(rerrs)
    return problems, out


def integrate(full_report_path):
    """Assemble the cross-image integrated report from all results files."""
    report = {"schema": "reference-study/report@1", "images": {}, "missing": []}
    for group, spec in GROUPS.items():
        for stem in spec["images"]:
            rp = results_path(stem)
            if not os.path.exists(rp):
                report["missing"].append(stem)
                continue
            with open(rp) as fh:
                res = json.load(fh)
            report["images"][stem] = {
                "group": group,
                "measurement_count": len(res.get("measurements", [])),
                "unavailable": [m["id"] for m in res.get("measurements", []) if m.get("status") == "unavailable"],
                "measurements": res.get("measurements", []),
                "realness_elements": res.get("realness_elements", []),
            }
    with open(full_report_path, "w") as fh:
        json.dump(report, fh, indent=1)
    return report


def main():
    ap = argparse.ArgumentParser(description="reference-study runner")
    ap.add_argument("--group", choices=sorted(GROUPS), help="run one agent group only")
    ap.add_argument("--only", help="run one image stem only")
    ap.add_argument("--check", action="store_true", help="validate annotations and write overlays only")
    ap.add_argument("--selftest", action="store_true", help="run the synthetic-input test suite and exit")
    args = ap.parse_args()

    if args.selftest:
        here = os.path.dirname(os.path.abspath(__file__))
        sys.exit(subprocess.call([sys.executable, os.path.join(here, "tests", "test_synthetic.py")]))

    selected = {}
    for group, spec in GROUPS.items():
        for stem in spec["images"]:
            if args.group and group != args.group:
                continue
            if args.only and stem != args.only:
                continue
            selected.setdefault(group, []).append(stem)
    if not selected:
        sys.exit("nothing selected")

    all_problems = []
    missing_files = []
    ran = 0
    for group, stems in sorted(selected.items()):
        for stem in stems:
            problems, _res = run_image(group, stem, check_only=args.check)
            ran += 1
            for p in problems:
                print(f"  PROBLEM {p}")
                if "reference file missing" in p:
                    missing_files.append(stem)
            all_problems.extend(problems)
            if not problems:
                print(f"  ok {stem}")

    print(f"\n{ran} image(s) processed, {len(all_problems)} problem(s)")
    if missing_files:
        print("missing reference files: " + ", ".join(sorted(missing_files)))

    full = not args.group and not args.only and not args.check
    if full:
        report = integrate(os.path.join(TARGET, "report.json"))
        print(f"integration report: {os.path.join(TARGET, 'report.json')} "
              f"({len(report['images'])} images, {len(report['missing'])} missing)")
    if all_problems:
        sys.exit(1)
    print("reference-study run clean")


if __name__ == "__main__":
    main()
