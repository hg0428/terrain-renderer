"""Polygon regions in original image pixel coordinates.

Coordinate convention (stated once, used everywhere): image pixels are unit
squares; pixel (x, y) covers [x, x+1) x [y, y+1) with the origin at the
top-left corner of the image, x pointing right and y pointing down. A polygon
vertex is a point in that continuous coordinate system, so integer vertex
coordinates sit on pixel boundaries and (x+0.5, y+0.5) is the centre of pixel
(x, y). A pixel counts as inside a polygon when its centre is inside, using
even-odd scanline pairing. Validation rejects self-intersecting annotations
upstream, so even-odd and non-zero winding coincide. Holes are expressed
through the region's exclusion list.
"""

import numpy as np


def polygon_mask(shape, polygon):
    """Rasterize one polygon to a boolean mask of `shape` (h, w).

    Scanline fill: for each row, collect the x positions where polygon edges
    cross the horizontal line through the row's pixel centres, sort them, and
    fill pixel centres between crossing pairs. Edges use the half-open vertical
    interval [min(y0,y1), max(y0,y1)) so vertices shared by two edges are not
    double-counted; horizontal edges cross nothing.
    """
    h, w = shape
    pts = np.asarray(polygon, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        raise ValueError("polygon must be a list of at least 3 [x, y] points")
    ys = 0.5 + np.arange(h)
    crossings = [[] for _ in range(h)]
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        if y0 == y1:
            continue
        lo, hi = (y0, y1) if y0 < y1 else (y1, y0)
        r0 = int(np.clip(np.searchsorted(ys, lo, side="left"), 0, h))
        r1 = int(np.clip(np.searchsorted(ys, hi, side="left"), 0, h))
        if r1 <= r0:
            continue
        t = (ys[r0:r1] - y0) / (y1 - y0)
        xs = x0 + t * (x1 - x0)
        for row, cross in zip(range(r0, r1), xs):
            crossings[row].append(float(cross))
    mask = np.zeros((h, w), dtype=bool)
    xc = 0.5 + np.arange(w)
    for row in range(h):
        xs = sorted(crossings[row])
        rowmask = np.zeros(w, dtype=bool)
        for a, b in zip(xs[0::2], xs[1::2]):
            rowmask |= (xc >= a) & (xc < b)
        mask[row] = rowmask
    return mask


def region_mask(shape, region):
    """Mask for a region dict: its polygon minus each exclusion polygon."""
    base = polygon_mask(shape, region["polygon"])
    for ex in region.get("exclusions", []):
        base &= ~polygon_mask(shape, ex["polygon"])
    return base


def polygon_area(polygon):
    """Signed area via the shoelace formula, in pixel units."""
    pts = np.asarray(polygon, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def bounds_check(shape, polygon):
    """True when every vertex lies within the image's continuous bounds [0,w]x[0,h]."""
    h, w = shape
    pts = np.asarray(polygon, dtype=np.float64)
    return bool(
        (pts[:, 0] >= 0).all()
        and (pts[:, 0] <= w).all()
        and (pts[:, 1] >= 0).all()
        and (pts[:, 1] <= h).all()
    )


def self_intersects(polygon):
    """True when any two non-adjacent edges of the polygon properly cross.

    Validation uses this to reject annotations whose fill would be ambiguous;
    adjacent edges sharing a vertex never count.
    """
    pts = np.asarray(polygon, dtype=np.float64)
    n = len(pts)

    def seg_intersect(a, b, c, d):
        def cross(o, p, q):
            return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

        d1 = cross(c, d, a)
        d2 = cross(c, d, b)
        d3 = cross(a, b, c)
        d4 = cross(a, b, d)
        return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and d1 != 0 and d2 != 0 and d3 != 0 and d4 != 0

    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue  # adjacent edges share a vertex
            c, d = pts[j], pts[(j + 1) % n]
            if seg_intersect(a, b, c, d):
                return True
    return False
