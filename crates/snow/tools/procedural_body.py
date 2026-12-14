#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["numpy==2.5.5"]
# ///
"""Write a procedural test body for the coarse snow cook: a heightfield raster and a forcing.

Nothing here comes from survey data. The body differs from Earth in radius, axial tilt, year
length and solar constant and sits in its southern hemisphere, so a cook that hides an Earth,
hemisphere or Säntis assumption fails on it (snow sequence C exit, docs/plans/snow-panorama.md).
It stands in for planet-core output until planet-core produces climate fields.

Terrain: spectral fractional-Brownian relief (Hurst `--hurst`) with a ridge transform, scaled to
`--relief-m`, with a coastline where it drops below zero. Climate: monthly sea-level temperature
follows lagged top-of-atmosphere insolation; precipitation has a base and an elevation gradient;
shortwave is a fixed share of insolation; daily statistics and snowfall wind are parameters.

Usage:
  procedural_body.py --out-dir target/climate/procedural-body
"""

import argparse
import json
import math
import os

import numpy as np

MONTHS = 12


def heightfield(width, height, hurst, relief_m, seed):
    rng = np.random.default_rng(seed)
    ky = np.fft.fftfreq(height)[:, None]
    kx = np.fft.rfftfreq(width)[None, :]
    k = np.sqrt(kx * kx + ky * ky)
    k[0, 0] = 1.0
    amp = k ** (-(hurst + 1.0))
    amp[0, 0] = 0.0
    phase = rng.uniform(0, 2 * np.pi, amp.shape)
    spectrum = amp * (rng.standard_normal(amp.shape) + 0j) * np.exp(1j * phase)
    f = np.fft.irfft2(spectrum, s=(height, width))
    f = (f - f.mean()) / f.std()
    # Ridges: fold the large-scale relief so crests are sharp and valleys broad.
    ridged = 1.0 - np.abs(np.tanh(0.8 * f))
    z = (ridged - np.percentile(ridged, 30)) / (ridged.max() - np.percentile(ridged, 30))
    return (np.clip(z, -0.15, 1.0) * relief_m).astype("<f4")


def insolation(lat_rad, day, body):
    season = 2 * math.pi * (day - body["vernal_equinox_day"]) / body["days_per_year"]
    dec = math.asin(math.sin(math.radians(body["obliquity_deg"])) * math.sin(season))
    anomaly = 2 * math.pi * (day - body["perihelion_day"]) / body["days_per_year"]
    dist = (1.0 / (1.0 - body["eccentricity"] * math.cos(anomaly))) ** 2
    ws = math.acos(max(-1.0, min(1.0, -math.tan(lat_rad) * math.tan(dec))))
    return body["solar_constant_w_m2"] * dist / math.pi * (
        ws * math.sin(lat_rad) * math.sin(dec) + math.cos(lat_rad) * math.cos(dec) * math.sin(ws))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bounds", nargs=4, type=float, default=[30.0, -46.0, 31.5, -45.0])
    ap.add_argument("--pixel-arcsec", type=float, default=3.0)
    ap.add_argument("--hurst", type=float, default=0.85)
    ap.add_argument("--relief-m", type=float, default=3200.0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    west, south, east, north = args.bounds
    px = args.pixel_arcsec / 3600.0
    width, height = round((east - west) / px), round((north - south) / px)
    z = heightfield(width, height, args.hurst, args.relief_m, args.seed)
    z.tofile(os.path.join(args.out_dir, "terrain.f32"))
    json.dump({
        "version": 1, "coordinate_system": "body lon/lat", "units": "m",
        "width": width, "height": height, "bounds": args.bounds,
        "source": f"procedural fBm ridges, H={args.hurst}, seed={args.seed}",
    }, open(os.path.join(args.out_dir, "terrain.json"), "w"))

    body = {
        "radius_m": 5.2e6,
        "solar_constant_w_m2": 1180.0,
        "obliquity_deg": 31.0,
        "days_per_year": 412.0,
        "vernal_equinox_day": 103.0,
        "eccentricity": 0.03,
        "perihelion_day": 40.0,
        "source": "procedural test body",
    }
    step = 0.05
    lons = np.arange(west + step / 2, east, step)
    lats = np.arange(south + step / 2, north, step)
    year = body["days_per_year"]
    month_days = [(m + 0.5) * year / MONTHS for m in range(MONTHS)]
    lag = year / MONTHS  # one month thermal lag
    t0 = np.zeros((MONTHS, lats.size, lons.size))
    sw = np.zeros_like(t0)
    for j, lat in enumerate(lats):
        lr = math.radians(lat)
        q = np.array([insolation(lr, d, body) for d in month_days])
        q_lag = np.array([insolation(lr, d - lag, body) for d in month_days])
        q_mean = np.mean([insolation(lr, d, body) for d in np.linspace(0, year, 64, endpoint=False)])
        for m in range(MONTHS):
            t0[m, j, :] = 16.0 - 34.0 * math.sin(lr) ** 2 + 0.05 * (q_lag[m] - q_mean)
            sw[m, j, :] = 0.48 * q[m]
    lapse = np.full_like(t0, -6.8e-3)
    log_base = np.full_like(t0, math.log(95.0))
    # Wetter toward the western (windward) edge.
    log_base += (-0.25 * (lons - west) / (east - west))[None, None, :]
    log_grad = np.full_like(t0, 4.5e-4)
    shares = np.full(16, 0.01)
    shares[12], shares[11], shares[13], shares[10], shares[14] = 0.42, 0.18, 0.18, 0.04, 0.04
    shares /= shares.sum()
    flat = lambda a: np.round(a, 5).reshape(MONTHS, -1).tolist()
    forcing = {
        "version": 1,
        "name": "procedural-test-body",
        "kind": "procedural",
        "notice": "procedural, no survey data",
        "body": body,
        "atmosphere": {
            "clear_sky_transmissivity": [0.70, 2.5e-5],
            "air_density_sea_level_kg_m3": 1.10,
            "density_scale_height_m": 9100.0,
            "air_heat_capacity_j_kg_k": 1004.0,
        },
        "grid": {"west": west, "south": south, "step_deg": step,
                 "width": int(lons.size), "height": int(lats.size), "row_order": "south to north"},
        "temperature": {"sea_level_c": flat(t0), "lapse_c_per_m": flat(lapse)},
        "precipitation": {"log_base_mm": flat(log_base), "log_gradient_per_m": flat(log_grad)},
        "shortwave_w_m2": flat(sw),
        "extrapolated": [0] * int(lons.size * lats.size),
        "daily": {
            "temperature_anomaly_std_c": [3.6] * MONTHS,
            "temperature_anomaly_lag1": [0.7] * MONTHS,
            "wet_threshold_mm": 1.0,
            "wet_after_dry": [0.3] * MONTHS,
            "wet_after_wet": [0.66] * MONTHS,
            "wet_amount_gamma_shape": [0.8] * MONTHS,
        },
        "snowfall_wind": {
            "convention": "direction the wind blows from, degrees clockwise from north",
            "sectors": 16,
            "from_share": shares.tolist(),
            "speed_m_s_quantiles": {"0.1": 2.5, "0.25": 4.5, "0.5": 7.0, "0.75": 10.5, "0.9": 14.0, "0.99": 22.0},
        },
    }
    json.dump(forcing, open(os.path.join(args.out_dir, "forcing.json"), "w"))
    winter = body["vernal_equinox_day"] + year / 4  # southern-hemisphere winter solstice
    print(json.dumps({"raster": [width, height], "relief_m": float(z.max()),
                      "southern_winter_solstice_day": winter,
                      "sea_level_t0_c_by_month_at_centre": [round(float(v), 1) for v in t0[:, lats.size // 2, 0]]}))


if __name__ == "__main__":
    main()
