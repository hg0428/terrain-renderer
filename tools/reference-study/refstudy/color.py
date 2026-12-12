"""Colour-space handling for the reference study.

Assumption recorded everywhere it matters: the references are 8-bit
display-referred sRGB images (14 of 15 tagged sRGB in the PNG header; the
coastal-cliffs image carries an ICC profile and is treated as sRGB
display-referred as well, with the tag recorded). We linearize with the exact
IEC 61966-2-1 piecewise transfer function and compute luminance with the
sRGB/Rec.709 primaries' weights.

Units discipline: "relative display luminance" is linear-light luminance where
1.0 is encoded white. It is NOT scene luminance and NOT cd/m^2 — a processed
photograph carries no physical light levels, and nothing here may infer them.
"""

import numpy as np

# Rec.709/sRGB luminance weights.
LUMINANCE_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)

SRGB_NOTE = (
    "8-bit display-referred sRGB; linearized with the exact IEC 61966-2-1 piecewise "
    "transfer function; luminance = 0.2126R+0.7152G+0.0722B in linear light, "
    "1.0 = encoded white. Not scene luminance; no physical light levels are inferable "
    "from a processed photograph."
)


def linearize_srgb(u8):
    """Exact sRGB EOTF piecewise linearization. uint8 [0,255] -> float64 [0,1]."""
    x = u8.astype(np.float64) / 255.0
    low = x / 12.92
    high = ((x + 0.055) / 1.055) ** 2.4
    return np.where(x <= 0.04045, low, high)


def luminance(rgb_lin):
    """Relative display luminance from linearized rgb (..., 3). Returns (...)."""
    return rgb_lin[..., 0] * LUMINANCE_WEIGHTS[0] + rgb_lin[..., 1] * LUMINANCE_WEIGHTS[1] + rgb_lin[..., 2] * LUMINANCE_WEIGHTS[2]


def encode_srgb(lin):
    """Inverse of linearize_srgb for arrays in [0,1]; returns uint8. Used by tests only."""
    x = np.clip(lin, 0.0, 1.0)
    low = x * 12.92
    high = 1.055 * (x ** (1.0 / 2.4)) - 0.055
    srgb = np.where(x <= 0.0031308, low, high)
    return np.round(srgb * 255.0).astype(np.uint8)
