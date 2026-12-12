"""Overlay rendering: the photograph with every annotated region drawn on it.

One overlay per image, full resolution, at
target/reference-study/overlays/<stem>.overlay.png. Region polygons get
distinct bright outlines with the region id at the polygon centroid (and its
depth order where the annotation carries one); exclusions are drawn in red.
A legend strip along the bottom maps colours to ids and labels, so the overlay
is self-describing without any sidecar. Everything is original pixel
coordinates — the overlay is a checked visual proof of what was measured.
"""

import numpy as np

from .font5x7 import draw_text, text_size

# distinct, bright, colourblind-aware-ish qualitative palette (RGB)
PALETTE = [
    (255, 213, 0),    # yellow
    (0, 191, 255),    # deep sky
    (255, 64, 160),   # pink
    (0, 220, 120),    # green
    (255, 128, 0),    # orange
    (170, 120, 255),  # violet
    (0, 220, 220),    # cyan
    (255, 90, 60),    # coral
    (150, 220, 0),    # lime
    (255, 0, 90),     # magenta-red
    (90, 140, 255),   # periwinkle
    (220, 190, 120),  # tan
    (0, 160, 90),     # emerald
    (255, 160, 200),  # light pink
]
EXCLUSION_COLOR = (255, 32, 32)
DIM_FACTOR = 0.55  # the photo is dimmed so outlines and labels read clearly


def _draw_line(img, x0, y0, x1, y1, color, thickness=2):
    """Bresenham line into a uint8 (h,w,3), in place, clipped to the image."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    half = thickness // 2
    while True:
        for oy in range(-half, half + 1):
            for ox in range(-half, half + 1):
                px, py = x + ox, y + oy
                if 0 <= px < w and 0 <= py < h:
                    img[py, px] = color
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy


def draw_polygon_outline(img, polygon, color, thickness=2):
    n = len(polygon)
    for i in range(n):
        x0, y0 = polygon[i]
        x1, y1 = polygon[(i + 1) % n]
        _draw_line(img, x0, y0, x1, y1, color, thickness)


def _centroid(polygon):
    pts = np.asarray(polygon, dtype=np.float64)
    return pts[:, 0].mean(), pts[:, 1].mean()


def render_overlay(img_u8, annotation, out_path, encode):
    """Render and write the overlay PNG. `encode` is pngio.encode (injected for testing)."""
    img = (img_u8.astype(np.float64) * DIM_FACTOR + 255.0 * (1.0 - DIM_FACTOR) * 0.25).astype(np.uint8)
    h, w = img.shape[:2]
    legend = []
    for ri, reg in enumerate(annotation["regions"]):
        color = PALETTE[ri % len(PALETTE)]
        draw_polygon_outline(img, reg["polygon"], color, thickness=2)
        for ex in reg.get("exclusions", []):
            draw_polygon_outline(img, ex["polygon"], EXCLUSION_COLOR, thickness=1)
        cx, cy = _centroid(reg["polygon"])
        tag = reg["id"]
        if reg.get("depth_order") is not None:
            tag = f"{tag}#D{reg['depth_order']}"
        scale = 2 if max(h, w) < 3000 else 3
        tw, th = text_size(tag, scale)
        lx = int(min(max(cx - tw / 2, 2), w - tw - 2))
        ly = int(min(max(cy - th / 2, 2), h - th - 2))
        draw_text(img, lx, ly, tag, color, scale=scale, bg=(20, 20, 20))
        legend.append((color, f"{tag}:{reg['label']}"))
    _draw_legend(img, legend)
    encode(out_path, img)


def _draw_legend(img, legend):
    """Bottom-left legend: colour chip + id:label per region, wrapped across columns."""
    h, w = img.shape[:2]
    if not legend:
        return
    scale = 2 if max(h, w) < 3000 else 3
    line_h = 9 * scale + 2
    max_per_col = max(1, (h - 20) // line_h)
    col_w = w // 2
    x0 = 8
    for i, (color, text) in enumerate(legend):
        col = i // max_per_col
        row = i % max_per_col
        x = x0 + col * col_w
        y = h - 8 - (min(len(legend), max_per_col) - row) * line_h
        if x + col_w > w or y < 0:
            continue
        img[max(0, y) : min(h, y + 5 * scale), max(0, x) : min(w, x + 5 * scale)] = color
        draw_text(img, x + 6 * scale, y, text[:48], (255, 255, 255), scale=scale, bg=(20, 20, 20))
