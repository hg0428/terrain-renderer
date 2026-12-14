"""Author the 09 and 12 relief controls. Run from renderer with numpy and Pillow.

The mounds are bare elevation under the same snowfall. They isolate framing and
surface response from the separate question of reconstructing drift history.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

LAT, LON, ELEVATION = 46.85, 8.1, 2100.0
DEG = math.degrees(1 / 6_371_000)


def bounds(half):
    dy = half * DEG
    dx = dy / math.cos(math.radians(LAT))
    return [LON - dx, LAT - dy, LON + dx, LAT + dy]


def mound(x, y, east, north, width, length, tilt=0):
    return np.exp(-(((x - east) / width)**2 + ((y - north - tilt * (x - east)) / length)**2))


def pillows(x, y):
    # Metres east and north. Offset the front shoulder so it partly hides the hollow.
    return (0.135 * mound(x, y, -0.36, -0.22, 0.245, 0.29, -0.17)
            + 0.117 * mound(x, y, 0.065, -0.17, 0.255, 0.295, 0.03)
            + 0.177 * mound(x, y, 0.35, -0.78, 0.31, 0.26, 0.36)
            + 0.059 * mound(x, y, -0.59, -0.93, 0.41, 0.4, -0.45)
            + 0.097 * mound(x, y, 0.29, 1.63, 1.28, 0.67, -0.45))


def scoop(x, y):
    return (1.53 * mound(x, y, 0.65, 0, 3.80, 1.98, 0.44)
            - 0.34 * mound(x, y, -1.0, -2.45, 2.5, 1.45, 0.35)
            + 1.7 * mound(x, y, -9, 4.5, 7, 4, -0.2)
            + 2.65 * mound(x, y, 11, 7, 6.5, 4.1)
            + 1.32 * mound(x, y, 4.65, 1.58, 2.5, 2.4, -0.08)
            + 2.85 * mound(x, y, 2, 22, 16, 6, 0.12)
            + 5.6 * mound(x, y, -16, 19, 14, 7, -0.23))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def cook(name, dest, binary):
    shape, half, spacing, level = {
        '09': (pillows, 4, 0.005, 26),
        '12': (scoop, 40, 0.05, 23),
    }[name]
    dest.mkdir(parents=True, exist_ok=False)
    n = round(2 * half / spacing)
    east = (np.arange(n) + 0.5) * spacing - half
    north = -east[:, None]
    raster = dest / 'relief.f32'
    (ELEVATION + shape(east, north)).astype('<f4').tofile(raster)
    write_json(raster.with_suffix('.json'), dict(version=1, coordinate_system='EPSG:4326',
               units='m', width=n, height=n, bounds=bounds(half), source=f'Powder control {name}'))
    # Constant planetary datum avoids a cliff at the high-resolution raster boundary.
    base = dest / 'datum.png'
    Image.new('I;16', (16, 8)).save(base)
    write_json(base.with_suffix('.json'), dict(min=ELEVATION, max=ELEVATION,
                                               projection='equirectangular', unit='m'))
    scenario = dest / 'weather.json'
    write_json(scenario, dict(version=1, seed=42, events=[
        dict(type='snowfall', water_equivalent_kg_m2=30, fresh_density_kg_m3=150,
             fresh_grain_radius_m=0.00018, wind_direction_deg=0, orographic_strength=0,
             spatial_noise=0, slope_stickiness=0)]))
    weather = dest / 'weather'
    subprocess.run([binary, 'simulate', '--terrain', raster, '--crop',
                    *map(str, bounds(half * 0.92)), '--spacing-m', str(spacing),
                    '--scenario', scenario, '--out', weather], check=True)
    subprocess.run([binary, 'bake', '--snow', weather / 'final.snowgrid', '--out', dest / 'asset',
                    '--heightmap', base, '--region', raster, '--region-level', str(level),
                    '--detail-level', str(level), '--base-level', '3', '--detail-margin-deg', '0',
                    '--blend-width-m', str(half * 0.06),
                    '--snow-edge-blend-width-m', str(half * 0.1)], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', choices=['09', '12'])
    parser.add_argument('out', type=Path, help='new directory')
    parser.add_argument('--binary', type=Path, default=Path('target/release/snow-cook'))
    args = parser.parse_args()
    cook(args.scene, args.out, args.binary)
