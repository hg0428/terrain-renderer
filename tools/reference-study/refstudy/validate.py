"""The one annotation format and the validation every file must pass.

ANNOTATION FORMAT — one JSON file per image, at
tools/reference-study/annotations/g<N>/<image-stem>.json:

{
  "schema": "reference-study/annotation@1",
  "image":   {"file": "reference-images/<name>.png", "width": W, "height": H},
  "colour_space": {
    "assumed_display_encoding": "sRGB",
    "png_tag": "srgb" | "icc" | "untagged",
    "transfer_function": "IEC 61966-2-1 sRGB piecewise",
    "luminance": "0.2126R+0.7152G+0.0722B linear-light, 1.0 = encoded white",
    "caveats": ["display-referred 8-bit; not scene luminance; no physical units inferable"]
  },
  "annotator": "g<N>",
  "regions": [
    {
      "id": "unique-within-file snake_case",
      "label": "what this is, snake_case (e.g. snow_sunlit_slope)",
      "question": "the visual question this region exists to answer",
      "polygon": [[x, y], ...],            // continuous px coords, see regions.py
      "exclusions": [{"polygon": [[x,y],...], "reason": "why excluded"}],
      "confidence": 0.0-1.0,               // annotator confidence the region is what its label claims
      "depth_order": 1,                    // optional; ordinal only, 1 = nearest. Never a distance.
      "attributes": {"surface": "...", "lighting": "...", ...}   // free-form, documented per module
    }
  ]
}

MEASUREMENT RESULT FORMAT — one JSON per image, written to
target/reference-study/results/<image-stem>.measurements.json:

{
  "schema": "reference-study/measurements@1",
  "image": {"file": ..., "width": W, "height": H},
  "generator": "refstudy.agents.g<N>_<name>",
  "measurements": [
    {
      "id": "unique snake_case",
      "question": "the visual question",
      "kind": "luminance_ratio" | "contrast_slope" | "detail_spectrum" | ... (free-form snake_case),
      "regions": ["region ids the measurement reads"],
      "method": "one or two sentences, exact enough to reimplement",
      "units": "dimensionless ratio of relative luminance" | "relative luminance" | "...",
      "value": number | list | object,
      "sample_count": total pixels that fed the value,
      "confidence": 0.0-1.0,
      "status": "ok" | "unavailable",
      "unavailable_reason": "required when status is unavailable",
      "assumptions": [...], "limitations": [...]
    }
  ],
  "realness_elements": ["observed properties that make the photograph read as real"]
}

Hard rules enforced here: polygons in bounds, no self-intersection, masks at
least MIN_REGION_PIXELS after exclusions, ids unique, every measurement either
carries units+sample_count or is unavailable with a reason, depth strictly
ordinal. Nothing here infers physical distances, light levels or material
constants — that is a review rule, not something software can enforce.
"""

import json
import os

import numpy as np

from . import regions as regions_mod

MIN_REGION_PIXELS = 64
ANNOTATION_SCHEMA = "reference-study/annotation@1"
MEASUREMENTS_SCHEMA = "reference-study/measurements@1"


class ValidationError(Exception):
    pass


def _err(errs, where, msg):
    errs.append(f"{where}: {msg}")


def validate_annotation(path, image_wh=None):
    """Validate one annotation file. Returns (problems, annotation_dict).

    `image_wh` is the true (width, height) of the PNG when the caller has it;
    the image block is checked against it. Problems are strings; an empty list
    means the file is good.
    """
    errs = []
    try:
        with open(path) as fh:
            ann = json.load(fh)
    except Exception as e:  # noqa: BLE001 - report any parse failure as a validation problem
        return [f"{path}: unreadable JSON: {e}"], None

    if ann.get("schema") != ANNOTATION_SCHEMA:
        _err(errs, path, f"schema must be {ANNOTATION_SCHEMA!r}")
    img = ann.get("image", {})
    w, h = img.get("width"), img.get("height")
    if not isinstance(w, int) or not isinstance(h, int) or w <= 0 or h <= 0:
        _err(errs, path, "image.width/height must be positive integers")
        return errs, ann
    if image_wh and (w, h) != tuple(image_wh):
        _err(errs, path, f"image dimensions {w}x{h} do not match the PNG's {image_wh[0]}x{image_wh[1]}")
    cs = ann.get("colour_space", {})
    for key in ("assumed_display_encoding", "transfer_function", "luminance"):
        if key not in cs:
            _err(errs, path, f"colour_space.{key} missing — colour-space assumptions are mandatory")

    seen = set()
    regs = ann.get("regions")
    if not isinstance(regs, list) or not regs:
        _err(errs, path, "regions must be a non-empty list")
        return errs, ann
    for ri, reg in enumerate(regs):
        where = f"{path} region[{ri}] {reg.get('id', '<no id>')!r}"
        rid = reg.get("id")
        if not rid or not isinstance(rid, str):
            _err(errs, where, "id missing")
        elif rid in seen:
            _err(errs, where, "duplicate id")
        else:
            seen.add(rid)
        if not reg.get("label"):
            _err(errs, where, "label missing")
        q = reg.get("question", "")
        if len(q) < 12:
            _err(errs, where, "question missing or too short — every region exists to answer a visual question")
        conf = reg.get("confidence")
        if not isinstance(conf, (int, float)) or not (0.0 <= conf <= 1.0):
            _err(errs, where, "confidence must be a number in [0, 1]")
        do = reg.get("depth_order")
        if do is not None and (not isinstance(do, int) or do < 1):
            _err(errs, where, "depth_order must be a positive integer (ordinal, 1 = nearest)")
        poly = reg.get("polygon")
        try:
            if not regions_mod.bounds_check((h, w), poly):
                _err(errs, where, "polygon outside image bounds")
            if regions_mod.self_intersects(poly):
                _err(errs, where, "polygon self-intersects; fill would be ambiguous")
            if abs(regions_mod.polygon_area(poly)) < 1.0:
                _err(errs, where, "polygon area under 1 px^2")
        except Exception as e:  # noqa: BLE001
            _err(errs, where, f"polygon malformed: {e}")
            continue
        for ei, ex in enumerate(reg.get("exclusions", [])):
            ep = ex.get("polygon")
            try:
                if not regions_mod.bounds_check((h, w), ep):
                    _err(errs, where, f"exclusion[{ei}] outside image bounds")
            except Exception as e:  # noqa: BLE001
                _err(errs, where, f"exclusion[{ei}] malformed: {e}")
            if not ex.get("reason"):
                _err(errs, where, f"exclusion[{ei}] has no reason")
        # rasterization cost is real on big images but validation must catch empty samples
        try:
            m = regions_mod.region_mask((h, w), reg)
            count = int(m.sum())
            if count < MIN_REGION_PIXELS:
                _err(errs, where, f"region samples only {count} px after exclusions (minimum {MIN_REGION_PIXELS}) — empty or near-empty samples are rejected")
        except Exception as e:  # noqa: BLE001
            _err(errs, where, f"mask failed: {e}")
    return errs, ann


def validate_measurements(path, ann_path=None):
    """Validate one measurement-results file. Returns (problems, results_dict)."""
    errs = []
    try:
        with open(path) as fh:
            res = json.load(fh)
    except Exception as e:  # noqa: BLE001
        return [f"{path}: unreadable JSON: {e}"], None
    if res.get("schema") != MEASUREMENTS_SCHEMA:
        _err(errs, path, f"schema must be {MEASUREMENTS_SCHEMA!r}")
    known_regions = None
    if ann_path and os.path.exists(ann_path):
        with open(ann_path) as fh:
            known_regions = {r["id"] for r in json.load(fh).get("regions", [])}
    ms = res.get("measurements")
    if not isinstance(ms, list) or not ms:
        _err(errs, path, "measurements must be a non-empty list")
        return errs, res
    seen = set()
    for mi, m in enumerate(ms):
        where = f"{path} measurement[{mi}] {m.get('id', '<no id>')!r}"
        if m.get("id") in seen:
            _err(errs, where, "duplicate id")
        seen.add(m.get("id"))
        status = m.get("status", "ok")
        if status == "unavailable":
            if not m.get("unavailable_reason"):
                _err(errs, where, "unavailable but no reason given")
            continue
        if status != "ok":
            _err(errs, where, f"status must be ok|unavailable, got {status!r}")
        if not m.get("units"):
            _err(errs, where, "units missing — every metric has units")
        sc = m.get("sample_count")
        if not isinstance(sc, int) or sc <= 0:
            _err(errs, where, "sample_count must be a positive integer — every metric says how many samples fed it")
        if not m.get("method"):
            _err(errs, where, "method missing")
        if len(m.get("question", "")) < 12:
            _err(errs, where, "question missing or too short")
        if "value" not in m:
            _err(errs, where, "value missing")
        else:
            _check_numbers(where, m["value"], errs)
        conf = m.get("confidence")
        if not isinstance(conf, (int, float)) or not (0.0 <= conf <= 1.0):
            _err(errs, where, "confidence must be in [0, 1]")
        if known_regions is not None:
            for rid in m.get("regions", []):
                if rid not in known_regions:
                    _err(errs, where, f"references unknown region {rid!r}")
    return errs, res


def _check_numbers(where, v, errs):
    """Reject NaN/inf anywhere in a measurement value."""
    if isinstance(v, float) and not np.isfinite(v):
        _err(errs, where, "value contains NaN or infinity")
    elif isinstance(v, dict):
        for k, x in v.items():
            _check_numbers(f"{where}.{k}", x, errs)
    elif isinstance(v, (list, tuple)):
        for i, x in enumerate(v):
            _check_numbers(f"{where}[{i}]", x, errs)
