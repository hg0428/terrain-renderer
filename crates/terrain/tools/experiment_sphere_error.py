#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5", "rasterio==1.5.2"]
# ///
"""Exact quantification of the renderer's spherical-planet approximation error
for terrain visibility angles.

The pipeline carries geodetic (GPS-style) latitudes and orthometric heights,
and the renderer places them on a sphere of radius 6,371,000 m treating the
latitude as spherical and the height as radial. Physically the positions live
on the WGS84 ellipsoid with the geoid between. This experiment computes the
elevation angle of real terrain around the validation viewpoint both ways —
true ECEF geometry with the local ellipsoid-normal vertical, and the renderer
sphere model — and reports the error field honestly:

  raw           signed angle error per azimuth and range;
  mean-removed  what remains after the constant pitch offset the camera fit
                absorbs anyway;
  harmonic-     what additionally remains after removing the first azimuthal
  removed       harmonic, which a camera-level vertical-reference tilt also
                absorbs. THIS is the uncorrectable distortion the spherical
                model forces into every rendered view.

The geoid undulation enters through the EGM2008 grid fetched live from the
NOAA THREDDS ETOPO 2022 geoid product (same path as quantify_datum.py).

Example:
  uv run crates/terrain/tools/experiment_sphere_error.py \
    --wide target/regional-elevation/saentis-wide.f32 \
    --base target/elevation-src/earth_elevation.stride4.npy
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import terrain_skyline as ts
from prepare_base import fetch_hyperslab
from quantify_datum import fetch_geoid_window, ENVELOPE

OUT_DIR = Path(__file__).resolve().parents[3] / "target" / "datum"
SAENTIS = (47.2494, 9.3433)

WGS84_A = 6_378_137.0
WGS84_E2 = (1.0 / 298.257223563) * (2.0 - 1.0 / 298.257223563)


def geodetic_to_ecef(lat_deg, lon_deg, h_ellipsoid):
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_lat ** 2)
    x = (n + h_ellipsoid) * cos_lat * np.cos(lon)
    y = (n + h_ellipsoid) * cos_lat * np.sin(lon)
    z = (n * (1.0 - WGS84_E2) + h_ellipsoid) * sin_lat
    return np.stack([x, y, z], axis=-1)


def sphere_position(lat_deg, lon_deg, height, radius):
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    r = radius + height
    return np.stack([r * np.cos(lat) * np.cos(lon),
                     r * np.cos(lat) * np.sin(lon),
                     r * np.sin(lat)], axis=-1)


def elevation_angle_ecef(observer, up, points):
    v = points - observer
    vertical = v @ up
    horizontal = np.sqrt(np.maximum((v * v).sum(axis=-1) - vertical ** 2, 1e-9))
    return np.arctan2(vertical, horizontal)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=None)
    parser.add_argument("--observer", type=float, nargs=3, default=(47.2494, 9.3433, 2504.0))
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    layers = [ts.ElevationGrid(args.wide)]
    if args.base is not None:
        layers.append(ts.ElevationGrid.load_global_npy(args.base))
    grid = ts.CompositeGrid(layers) if len(layers) > 1 else layers[0]

    print("fetching geoid window…", flush=True)
    # The experiment's rays reach 300 km — the geoid window must cover the
    # samples, not just the validation envelope.
    glats, glons, geoid, _meta = fetch_geoid_window(4.5, 44.0, 14.0, 50.5)
    geoid_grid = ts.ElevationGrid.from_array(
        geoid[::-1], float(glons[0]) - 1 / 120, float(glats[0]) - 1 / 120,
        float(glons[-1]) + 1 / 120, float(glats[-1]) + 1 / 120,
        source="EGM2008 via ETOPO 2022 geoid")  # rows flip south-to-north -> north-up

    olat, olon, oh = args.observer
    azimuths = np.arange(0.0, 360.0, 5.0)
    ranges_km = np.array([20.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0])
    results = {}
    worst_rows = []
    for rng in ranges_km:
        theta = rng * 1000.0 / ts.EARTH_RADIUS_M
        lats, lons = ts.destination(olat, olon, azimuths, theta)
        heights = grid.sample(lats, lons)
        ok = np.isfinite(heights) & (geoid_grid.sample(lats, lons) == geoid_grid.sample(lats, lons))
        # ECEF truth: positions on ellipsoid + geoid + orthometric height.
        n_obs = float(geoid_grid.sample(np.array(olat), np.array(olon)))
        n_pts = geoid_grid.sample(lats[ok], lons[ok])
        n_pts = np.where(np.isfinite(n_pts), n_pts, 48.0)
        obs_ecef = geodetic_to_ecef(olat, olon, n_obs + oh)
        pts_ecef = geodetic_to_ecef(lats[ok], lons[ok], n_pts + heights[ok])
        flat = math.radians(olat)
        up = np.array([math.cos(flat) * math.cos(math.radians(olon)),
                       math.cos(flat) * math.sin(math.radians(olon)),
                       math.sin(flat)])
        truth = elevation_angle_ecef(obs_ecef, up, pts_ecef)
        # Sphere model: the renderer's positions, spherical latitude = geodetic.
        obs_sph = sphere_position(olat, olon, oh, ts.EARTH_RADIUS_M)
        pts_sph = sphere_position(lats[ok], lons[ok], heights[ok], ts.EARTH_RADIUS_M)
        up_sph = obs_sph / np.linalg.norm(obs_sph)
        model = elevation_angle_ecef(obs_sph, up_sph, pts_sph)
        err = np.degrees(model - truth)
        az = azimuths[ok]
        mean_err = err.mean()
        centred = err - mean_err
        # First azimuthal harmonic: a*cos(az) + b*sin(az)
        design = np.column_stack([np.cos(np.radians(az)), np.sin(np.radians(az))])
        coef, *_ = np.linalg.lstsq(design, centred, rcond=None)
        harmonic_free = centred - design @ coef
        rows = {
            "raw_min_mdeg": round(float(err.min()) * 1000, 1),
            "raw_max_mdeg": round(float(err.max()) * 1000, 1),
            "raw_mean_mdeg": round(float(mean_err) * 1000, 1),
            "centred_std_mdeg": round(float(centred.std()) * 1000, 1),
            "centred_max_abs_mdeg": round(float(np.abs(centred).max()) * 1000, 1),
            "harmonic_amplitude_mdeg": round(float(np.hypot(*coef)) * 1000, 1),
            "harmonic_free_std_mdeg": round(float(harmonic_free.std()) * 1000, 1),
            "harmonic_free_max_abs_mdeg": round(float(np.abs(harmonic_free).max()) * 1000, 1),
        }
        results[f"{rng:.0f} km"] = rows
        print(f"{rng:5.0f} km: raw {rows['raw_min_mdeg']}..{rows['raw_max_mdeg']} mdeg, "
              f"mean {rows['raw_mean_mdeg']}, centred max {rows['centred_max_abs_mdeg']}, "
              f"harmonic-free max {rows['harmonic_free_max_abs_mdeg']}", flush=True)
        worst_rows.append((rows["centred_max_abs_mdeg"], rng))

    report = {
        "observer": {"lat": olat, "lon": olon, "height_m": oh},
        "method": "ECEF truth on WGS84+EGM2008 vs renderer sphere R=6371km; "
                  "5 deg azimuth step, terrain heights from the composite validation grids",
        "by_range": results,
        "interpretation": {
            "raw_mean": "absorbed by camera height/pitch in any fit",
            "centred": "elevation-angle error varying across the sky after pitch absorption",
            "harmonic_free": "uncorrectable distortion: no camera-level adjustment can remove it",
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / "sphere-error-report.json"
    out_json.write_text(json.dumps(report, indent=1) + "\n")
    print(f"report written to {out_json}", flush=True)


if __name__ == "__main__":
    main()
