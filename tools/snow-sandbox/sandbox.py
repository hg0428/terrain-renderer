"""Procedural snow sandbox: one height function sampled into the regional rasters the snow cook
and terrain bake read (little-endian f32, north-up, EPSG:4326 outer bounds, JSON sidecar).

The landforms are placed on purpose so every snow question has a place to be asked:

    core, 18 km square around the origin (km east, km north)
      horn       ( 4.5,  4.0)  steep carved peak to about 3,450 m with arêtes, gullies and a north-east cirque
      dome       (-5.0,  3.5)  broad smooth summit dome, glacier-like
      arete      ( 1.6, -2.2) -> (7.5, -5.5)  long sharp ridge, steep lee side to the north-east
      mesa       ( 6.5,  0.5)  flat-topped plateau ringed by a cliff band
      basin      (-1.0,  6.5)  closed flat basin (frozen-lake flat)
      hills      (-5.5, -5.0)  rolling tundra hills
      plain      ( 0.0,  0.0)  flat open snowfield with metre-scale hummocks
    near zone, 3.2 km square centred on (0.0, -1.6): flat plain, a knoll (-0.4, -1.9), a hill with a
      steep sunlit south-east face (0.7, -2.5), swells to the south and the foot of the arete.
      The 2 m snow cook runs here, so macro and walking views go here.
    outside the core: foothills, then lowlands falling to sea level at the 60 km raster edge, so
      far views have a horizon.

Usage: uv run --no-project --with numpy python -I tools/snow-sandbox/sandbox.py OUT_DIR
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

LAT0 = 46.85
LON0 = 8.10
RADIUS_M = 6_371_000.0
SEED = 20261213
FLOOR_M = 1_600.0

# (name, half size m, pixel m, centre km east/north)
RASTERS = [
    ("wide", 30_000.0, 25.0, (0.0, 0.0)),
    ("mid", 9_000.0, 5.0, (0.0, 0.0)),
    ("near", 1_600.0, 2.0, (0.0, -1.6)),
]


def hash2(ix, iy, seed):
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + seed * 2246822519) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / float(0xFFFFFF)


def value_noise(x, y, seed):
    """Smooth value noise in [0, 1] with unit lattice spacing."""
    ix = np.floor(x)
    iy = np.floor(y)
    fx = x - ix
    fy = y - iy
    ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    ix = ix.astype(np.int64)
    iy = iy.astype(np.int64)
    a = hash2(ix, iy, seed)
    b = hash2(ix + 1, iy, seed)
    c = hash2(ix, iy + 1, seed)
    d = hash2(ix + 1, iy + 1, seed)
    return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy


def fbm(x, y, wavelength, octaves, seed, gain=0.5):
    """Centred fractional noise, unit-ish amplitude, largest wavelength `wavelength` metres."""
    total = np.zeros_like(x)
    amp = 1.0
    norm = 0.0
    f = 1.0 / wavelength
    for i in range(octaves):
        # Rotate each octave so lattice axes do not line up.
        a = 0.61 * i
        xr = x * math.cos(a) - y * math.sin(a)
        yr = x * math.sin(a) + y * math.cos(a)
        total += amp * (value_noise(xr * f, yr * f, seed + 101 * i) * 2.0 - 1.0)
        norm += amp
        amp *= gain
        f *= 2.0
    return total / norm


def ridged(x, y, wavelength, octaves, seed):
    """Ridged multifractal in [0, 1]: sharp crests, rounded valleys, detail on the heights."""
    total = np.zeros_like(x)
    weight = np.ones_like(x)
    amp = 1.0
    norm = 0.0
    f = 1.0 / wavelength
    for i in range(octaves):
        a = 0.83 * i + 0.3
        xr = x * math.cos(a) - y * math.sin(a)
        yr = x * math.sin(a) + y * math.cos(a)
        n = 1.0 - np.abs(value_noise(xr * f, yr * f, seed + 211 * i) * 2.0 - 1.0)
        n = n * n * weight
        weight = np.clip(n * 1.6, 0.0, 1.0)
        total += amp * n
        norm += amp
        amp *= 0.5
        f *= 2.0
    return total / norm


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def segment_distance(x, y, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    t = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
    px, py = ax + t * dx, ay + t * dy
    # Signed by side: positive to the left of a->b (north-east for the arete).
    side = np.sign(dx * (y - ay) - dy * (x - ax))
    return np.hypot(x - px, y - py), side, t


def height(x, y):
    """Elevation in metres at local metres east (x) and north (y) of the origin."""
    km = 1000.0
    # Domain warp shared by the big forms, so nothing reads as a perfect primitive.
    wx = x + 450.0 * fbm(x, y, 3_000.0, 3, SEED + 1)
    wy = y + 450.0 * fbm(x, y, 3_000.0, 3, SEED + 2)
    r_core = np.maximum(np.abs(x), np.abs(y))

    # The floor sits at 1,600 m so the climate cook keeps it fully snow-covered in winter.
    h = np.full_like(x, FLOOR_M)
    # Broad undulation of the whole floor.
    h += 60.0 * fbm(wx, wy, 6_000.0, 3, SEED + 3)

    # A connected massif under the eastern forms, so peaks rise from shared shoulders.
    massif = 320.0 * np.exp(-(((wx - 5.0 * km) / 4_200.0) ** 2 + ((wy + 0.5 * km) / 5_200.0) ** 2))
    h += massif * (0.75 + 0.5 * fbm(wx, wy, 2_500.0, 4, SEED + 14))

    # Horn: a steep cone whose flanks ridged noise carves into arêtes and gullies, with a
    # cirque bitten out of the north-east side.
    hx, hy = wx - 4.5 * km, wy - 4.0 * km
    r = np.hypot(hx, hy)
    reach = np.clip(1.0 - r / 3_300.0, 0.0, 1.0)
    carve = ridged(wx, wy, 1_600.0, 7, SEED + 4)
    horn = 2_700.0 * reach ** 1.6 * (0.62 + 0.55 * carve * (0.3 + 0.7 * reach))
    cirque = 380.0 * np.exp(-(((hx - 650.0) / 700.0) ** 2 + ((hy - 1_400.0) / 560.0) ** 2))
    h += np.maximum(horn - cirque * smoothstep(0.05, 0.45, reach), 0.0)

    # Dome: smooth broad summit, little relief on top.
    dx_, dy_ = wx + 5.0 * km, wy - 3.5 * km
    dome = 1_050.0 * np.exp(-((dx_ / 2_600.0) ** 2 + (dy_ / 2_200.0) ** 2) ** 1.15)
    h += dome * (1.0 + 0.04 * fbm(wx, wy, 900.0, 3, SEED + 5))

    # Arete: sharp crest, gentle south-west side, steep north-east lee.
    dist, side, t = segment_distance(wx, wy, (1.6 * km, -2.2 * km), (7.5 * km, -5.5 * km))
    width = np.where(side > 0, 420.0, 900.0)
    crest = (650.0 + 520.0 * np.sin(np.pi * t) + 140.0 * fbm(wx, wy, 1_500.0, 3, SEED + 6))
    end_fade = smoothstep(0.0, 0.08, t) * smoothstep(1.0, 0.85, t)
    arete = crest * np.exp(-dist / width) * end_fade
    h += arete * (0.85 + 0.3 * ridged(wx, wy, 700.0, 5, SEED + 7))

    # Mesa: flat top ringed by a cliff band about 90 m wide.
    mr = np.hypot((wx - 6.5 * km) / 1.25, wy - 0.5 * km)
    mesa = 380.0 * smoothstep(1_380.0, 1_290.0, mr + 35.0 * fbm(wx, wy, 600.0, 3, SEED + 8))
    talus = 110.0 * smoothstep(1_750.0, 1_300.0, mr)
    h += np.maximum(mesa, talus)

    # Basin: a closed flat floor (frozen lake).
    br = np.hypot(x + 1.0 * km, (y - 6.5 * km) / 0.7)
    floor = FLOOR_M - 18.0
    h = np.where(br < 2_000.0, floor + (h - floor) * smoothstep(800.0, 2_000.0, br) ** 2, h)

    # Rolling hills.
    hill_mask = np.exp(-((x + 5.5 * km) ** 2 + (y + 5.0 * km) ** 2) / (3.0 * km) ** 2)
    h += hill_mask * 140.0 * (fbm(wx, wy, 1_100.0, 4, SEED + 9) + 0.35)

    # Near zone furniture: a knoll for macro shots and gentle swells; the plain stays flat.
    knoll = 18.0 * np.exp(-(((x + 400.0) / 70.0) ** 2 + ((y + 1_900.0) / 55.0) ** 2))
    swells = 22.0 * smoothstep(-1_300.0, -2_400.0, y) * (fbm(x, y, 300.0, 3, SEED + 10) + 0.5)
    # An elongated hill with a gentle back and a steep (35-40 degree) south-east face, lit by
    # the low winter sun.
    c, s_ = math.cos(-2.36), math.sin(-2.36)
    du, dv = (x - 700.0) * c + (y + 2_500.0) * s_, -(x - 700.0) * s_ + (y + 2_500.0) * c
    lee = np.where(dv > 0.0, 110.0, 260.0)
    drumlin = 62.0 * np.exp(-(du / 520.0) ** 2) * np.exp(-np.abs(dv) / lee)
    h += knoll + swells + drumlin

    # Metre-scale ground relief everywhere (hummocks, boulders under snow), weaker on the plain.
    plain = np.exp(-(x ** 2 + (y + 600.0) ** 2) / 1_100.0 ** 2)
    h += (1.0 - 0.7 * plain) * 1.2 * fbm(x, y, 24.0, 4, SEED + 11)
    h += 2.5 * fbm(x, y, 140.0, 3, SEED + 12) * (1.0 - 0.8 * plain)

    # Outside the core: foothills that fall to sea level at the raster edge.
    outer = smoothstep(9_000.0, 13_000.0, r_core)
    foothills = FLOOR_M - 300.0 + 450.0 * (ridged(wx, wy, 5_000.0, 5, SEED + 13) - 0.3)
    h = h * (1.0 - outer) + foothills * outer
    # Lowlands falling to sea level over the last 14 km of the raster.
    h *= smoothstep(30_000.0, 16_000.0, r_core) ** 0.7
    return h.astype(np.float32)


def write_raster(out, name, half, pixel, centre):
    cx, cy = centre[0] * 1000.0, centre[1] * 1000.0
    n = int(round(2 * half / pixel))
    m_per_deg_lat = math.pi * RADIUS_M / 180.0
    m_per_deg_lon = m_per_deg_lat * math.cos(math.radians(LAT0))
    west = LON0 + (cx - half) / m_per_deg_lon
    east = LON0 + (cx + half) / m_per_deg_lon
    south = LAT0 + (cy - half) / m_per_deg_lat
    north = LAT0 + (cy + half) / m_per_deg_lat
    data = np.empty((n, n), dtype=np.float32)
    lon_c = west + (np.arange(n) + 0.5) * (east - west) / n
    for r0 in range(0, n, 256):
        rows = np.arange(r0, min(n, r0 + 256))
        lat_c = north - (rows + 0.5) * (north - south) / n
        lon, lat = np.meshgrid(lon_c, lat_c)
        x = (lon - LON0) * m_per_deg_lon
        y = (lat - LAT0) * m_per_deg_lat
        data[rows] = height(x, y)
    data.astype("<f4").tofile(out / f"{name}.f32")
    meta = {
        "version": 1,
        "coordinate_system": "EPSG:4326",
        "units": "m",
        "width": n,
        "height": n,
        "bounds": [west, south, east, north],
        "source": f"procedural snow sandbox (tools/snow-sandbox/sandbox.py, seed {SEED})",
    }
    (out / f"{name}.json").write_text(json.dumps(meta, indent=2))
    print(f"{name}: {n}x{n} at {pixel} m, bounds {west:.5f} {south:.5f} {east:.5f} {north:.5f}, "
          f"height {float(np.nanmin(data)):.0f}..{float(np.nanmax(data)):.0f} m")


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, half, pixel, centre in RASTERS:
        write_raster(out, name, half, pixel, centre)


if __name__ == "__main__":
    main()
