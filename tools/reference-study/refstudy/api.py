"""The analysis-module API every agent builds on.

CONTRACT for refstudy/agents/g<N>_*.py — exactly one public function:

    def analyze(img_u8, annotation, meta) -> dict

- img_u8: uint8 array (h, w, 3), the decoded photograph at full resolution
- annotation: the validated annotation dict for this image (schema in validate.py)
- meta: decoder metadata (width, height, tags, ...)
- returns {"measurements": [...], "realness_elements": [...]}

The runner handles decode, validation, overlays and result files. Modules only
measure. Use `prepare()` below for the standard context and `measurement()` /
`unavailable()` so every result carries units, sample counts and confidence in
the validated shape. Never infer physical distances, light levels or material
constants; depth is ordinal; unsupported measures are marked unavailable with
the reason.
"""

import numpy as np

from .color import SRGB_NOTE  # noqa: F401  (re-exported: the canonical colour-space note)
from .regions import region_mask
from .stats import linear_luminance


def prepare(img_u8, annotation):
    """Standard per-image context: luminance plane plus one mask per region.

    Returns a dict with:
      lum      — float64 (h, w) relative display luminance (exact sRGB EOTF)
      masks    — region id -> boolean mask (h, w), exclusions already applied
      counts   — region id -> pixel count
      shape    — (h, w)
    """
    lum = linear_luminance(img_u8)
    masks, counts = {}, {}
    for reg in annotation["regions"]:
        m = region_mask(lum.shape, reg)
        masks[reg["id"]] = m
        counts[reg["id"]] = int(m.sum())
    return {"lum": lum, "masks": masks, "counts": counts, "shape": lum.shape}


def measurement(
    mid,
    question,
    kind,
    regions,
    method,
    units,
    value,
    sample_count,
    confidence,
    assumptions=None,
    limitations=None,
):
    """A measurement dict in the validated shape. All fields mandatory on purpose."""
    return {
        "id": mid,
        "question": question,
        "kind": kind,
        "regions": list(regions),
        "method": method,
        "units": units,
        "value": value,
        "sample_count": int(sample_count),
        "confidence": float(confidence),
        "status": "ok",
        "assumptions": assumptions or [],
        "limitations": limitations or [],
    }


def unavailable(mid, question, reason, regions=None, kind=None):
    """A measurement that cannot be supported, with the reason. This is a result,
    not a failure — an honest 'we cannot measure that from one processed photo'
    is worth more than a number without support."""
    return {
        "id": mid,
        "question": question,
        "kind": kind or "unavailable",
        "regions": list(regions or []),
        "method": "not measured",
        "units": "none",
        "value": None,
        "sample_count": 0,
        "confidence": 0.0,
        "status": "unavailable",
        "unavailable_reason": reason,
        "assumptions": [],
        "limitations": [],
    }
