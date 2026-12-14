#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["numpy==2.5.5", "scipy==1.17.1", "netCDF4==1.7.5.1.post1", "pyproj==3.8.0"]
# ///
"""Build a snow-cook climate forcing file from MeteoSwiss open data.

The forcing file holds climate statistics, never a recorded weather sequence. It has
exactly the fields a procedural climate (planet-core, later) must also produce, so the
cook cannot depend on anything only a survey can supply:

  * monthly air temperature as a sea-level-equivalent field plus a lapse-rate field, so
    the cook evaluates temperature at its own fine elevation;
  * monthly precipitation as a log base field plus a log elevation-gradient field;
  * monthly all-sky shortwave irradiance on a horizontal surface;
  * daily variability: temperature anomaly spread and persistence, wet-day Markov
    chain, gamma shape of wet-day amounts;
  * the wind direction and speed distribution during snowfall.

Inputs (from `target/climate/saentis/`, see docs/research/alpine-snow-datasets.md §4.1):
1 km LV95 normals 1991-2020, the solar-irradiance average 2004-2020 and the Säntis
summit station records. Elevation for the lapse and gradient regressions comes from a
regional EPSG:4326 float32 raster with a JSON sidecar (row 0 north, pixel-is-area).

Lapse rate and precipitation gradient are local: a Gaussian-weighted regression of the
1 km normals against the 1 km mean elevation (sigma `--gwr-km`). One domain-wide fit
explains almost none of the precipitation variance across Switzerland (wet south, dry
inner Alps), so a single gradient would mis-downscale every sub-kilometre slope.

Outside Swiss coverage the survey fields are not known. There each field takes the
nearest covered value, faded into the domain-wide regression with distance from
the coverage edge (e-folding `--fade-km`), so the border carries no step; such cells are
marked in `extrapolated`.

Usage:
  forcing_from_meteoswiss.py --climate target/climate/saentis \
      --dem target/regional-elevation/saentis-wide.f32 \
      --bounds 8.5 46.9 10.2 47.6 --step-deg 0.01 --out target/climate/saentis-forcing.json
"""

import argparse
import csv
import glob
import hashlib
import json
import math
import os
from collections import defaultdict

import netCDF4
import numpy as np
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt, gaussian_filter

MONTHS = 12
SECTORS = 16


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dem(path):
    meta = json.load(open(os.path.splitext(path)[0] + ".json"))
    data = np.fromfile(path, dtype="<f4").reshape(meta["height"], meta["width"])
    return data, meta["bounds"]


def dem_sample(dem, bounds, lon, lat):
    """Bilinear sample matching terrain::regional taps (row 0 north, centres at +0.5)."""
    west, south, east, north = bounds
    h, w = dem.shape
    x = np.clip((lon - west) / (east - west) * w - 0.5, 0, w - 1)
    y = np.clip((north - lat) / (north - south) * h - 0.5, 0, h - 1)
    i = np.floor(x).astype(int)
    j = np.floor(y).astype(int)
    i1 = np.minimum(i + 1, w - 1)
    j1 = np.minimum(j + 1, h - 1)
    dx = x - i
    dy = y - j
    return (dem[j, i] * (1 - dx) * (1 - dy) + dem[j, i1] * dx * (1 - dy)
            + dem[j1, i] * (1 - dx) * dy + dem[j1, i1] * dx * dy)


def read_lv95(path, var):
    ds = netCDF4.Dataset(path)
    e = np.asarray(ds.variables["E"][:], dtype=float)
    n = np.asarray(ds.variables["N"][:], dtype=float)
    v = np.ma.filled(ds.variables[var][:].astype(float), np.nan)  # (12, N, E)
    ds.close()
    return e, n, v


def bilinear_regular(axis_x, axis_y, field, x, y):
    """Bilinear lookup on a regular grid with ascending or descending axes; NaN outside."""
    def frac(axis, v):
        step = axis[1] - axis[0]
        f = (v - axis[0]) / step
        return f
    fx = frac(axis_x, x)
    fy = frac(axis_y, y)
    ny, nx = field.shape[-2:]
    inside = (fx >= 0) & (fx <= nx - 1) & (fy >= 0) & (fy <= ny - 1)
    fx = np.clip(fx, 0, nx - 1.000001)
    fy = np.clip(fy, 0, ny - 1.000001)
    i = np.floor(fx).astype(int)
    j = np.floor(fy).astype(int)
    dx = fx - i
    dy = fy - j
    out = (field[..., j, i] * (1 - dx) * (1 - dy) + field[..., j, i + 1] * dx * (1 - dy)
           + field[..., j + 1, i] * (1 - dx) * dy + field[..., j + 1, i + 1] * dx * dy)
    return np.where(inside, out, np.nan)


def station_rows(path, first_year, last_year):
    with open(path, encoding="latin-1") as f:
        for row in csv.DictReader(f, delimiter=";"):
            stamp = row["reference_timestamp"]
            day, month, year = int(stamp[0:2]), int(stamp[3:5]), int(stamp[6:10])
            if first_year <= year <= last_year:
                yield year, month, day, stamp, row


def num(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def daily_statistics(path, first_year, last_year, wet_mm):
    temps = []
    precip = []
    for year, month, day, _, row in station_rows(path, first_year, last_year):
        temps.append((year, month, day, num(row["tre200d0"])))
        precip.append((month, num(row["rre150d0"])))
    clim = defaultdict(list)
    for _, m, _, t in temps:
        if t is not None:
            clim[m].append(t)
    mean = {m: float(np.mean(v)) for m, v in clim.items()}
    anomaly_std, lag1 = [], []
    for m in range(1, MONTHS + 1):
        series = [(t - mean[m]) if t is not None else None for _, mm, _, t in temps if mm == m]
        a = np.array([s for s in series if s is not None])
        anomaly_std.append(float(a.std()))
        pairs = [(series[k], series[k + 1]) for k in range(len(series) - 1)
                 if series[k] is not None and series[k + 1] is not None]
        x = np.array(pairs)
        lag1.append(float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]))
    p01, p11, shape, wet_mean = [], [], [], []
    for m in range(1, MONTHS + 1):
        seq = [p for mm, p in precip if mm == m]
        wet = [None if p is None else p >= wet_mm for p in seq]
        dw = ww = dd_count = w_count = 0
        for k in range(len(wet) - 1):
            if wet[k] is None or wet[k + 1] is None:
                continue
            if wet[k]:
                w_count += 1
                ww += wet[k + 1]
            else:
                dd_count += 1
                dw += wet[k + 1]
        p01.append(dw / dd_count)
        p11.append(ww / w_count)
        amounts = np.array([p for p in seq if p is not None and p >= wet_mm])
        mu, var = float(amounts.mean()), float(amounts.var())
        wet_mean.append(mu)
        shape.append(mu * mu / var)
    return {
        "station_monthly_mean_c": [mean[m] for m in range(1, MONTHS + 1)],
        "temperature_anomaly_std_c": anomaly_std,
        "temperature_anomaly_lag1": lag1,
        "wet_threshold_mm": wet_mm,
        "wet_after_dry": p01,
        "wet_after_wet": p11,
        "wet_amount_gamma_shape": shape,
        "station_wet_day_mean_mm": wet_mean,
    }


def snowfall_wind(paths, first_year, last_year, min_precip_mm, max_temp_c):
    counts = [0] * SECTORS
    speeds = []
    total = 0
    for path in paths:
        for _, _, _, _, row in station_rows(path, first_year, last_year):
            d = num(row["dkl010h0"])
            s = num(row["fkl010h0"])
            t = num(row["tre200h0"])
            p = num(row["rre150h0"])
            if None in (d, s, t, p):
                continue
            total += 1
            if p > min_precip_mm and t < max_temp_c:
                counts[int(((d + 360 / SECTORS / 2) % 360) // (360 / SECTORS))] += 1
                speeds.append(s)
    n = sum(counts)
    speeds = np.array(speeds)
    return {
        "convention": "direction the wind blows from, degrees clockwise from north",
        "sectors": SECTORS,
        "from_share": [c / n for c in counts],
        "speed_m_s_quantiles": {
            q: float(np.percentile(speeds, float(q) * 100)) for q in ["0.1", "0.25", "0.5", "0.75", "0.9", "0.99"]
        },
        "snowfall_hours": n,
        "valid_hours": total,
        "selection": f"hourly precipitation > {min_precip_mm} mm and air temperature < {max_temp_c} C",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--climate", required=True)
    ap.add_argument("--dem", required=True)
    ap.add_argument("--bounds", nargs=4, type=float, required=True, metavar=("W", "S", "E", "N"))
    ap.add_argument("--step-deg", type=float, default=0.01)
    ap.add_argument("--first-year", type=int, default=1991)
    ap.add_argument("--last-year", type=int, default=2020)
    ap.add_argument("--gwr-km", type=float, default=25.0)
    ap.add_argument("--fade-km", type=float, default=25.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    west, south, east, north = args.bounds

    grid_dir = os.path.join(args.climate, "grid")
    station_dir = os.path.join(args.climate, "station")
    tpath = glob.glob(os.path.join(grid_dir, "*tnormm9120*.nc"))[0]
    rpath = glob.glob(os.path.join(grid_dir, "*rnormm9120*.nc"))[0]
    spath = glob.glob(os.path.join(grid_dir, "*sisaveragem0420*.nc"))[0]
    e, n, tgrid = read_lv95(tpath, "TnormM9120")
    _, _, rgrid = read_lv95(rpath, "RnormM9120")

    dem, dem_bounds = load_dem(args.dem)
    to_wgs = Transformer.from_crs("EPSG:2056", "EPSG:4326", always_xy=True)
    to_lv95 = Transformer.from_crs("EPSG:4326", "EPSG:2056", always_xy=True)

    # Mean elevation of each 1 km LV95 cell inside the domain (5 x 5 sub-samples).
    corners_e, corners_n = to_lv95.transform([west, east, west, east], [south, south, north, north])
    sel_e = (e >= min(corners_e) - 2000) & (e <= max(corners_e) + 2000)
    sel_n = (n >= min(corners_n) - 2000) & (n <= max(corners_n) + 2000)
    ee, nn = np.meshgrid(e[sel_e], n[sel_n])
    offsets = (np.arange(5) - 2) * 200.0
    zsum = np.zeros_like(ee)
    for ox in offsets:
        for oy in offsets:
            lon, lat = to_wgs.transform(ee + ox, nn + oy)
            zsum += dem_sample(dem, dem_bounds, lon, lat)
    zcell = zsum / 25.0
    tsub = tgrid[:, sel_n][:, :, sel_e]
    rsub = rgrid[:, sel_n][:, :, sel_e]
    lon_c, lat_c = to_wgs.transform(ee, nn)
    in_domain = (lon_c >= west) & (lon_c <= east) & (lat_c >= south) & (lat_c <= north)

    # Domain-wide fits: reported, and used where no Swiss cell lies within the kernel.
    lapse, t_intercept, t_r2, pgrad, p_intercept, p_r2 = [], [], [], [], [], []
    lons = np.arange(west + args.step_deg / 2, east, args.step_deg)
    lats = np.arange(south + args.step_deg / 2, north, args.step_deg)
    glon, glat = np.meshgrid(lons, lats)
    ge, gn = to_lv95.transform(glon, glat)
    sigma = args.gwr_km  # 1 km cells
    t0 = np.empty((MONTHS,) + glon.shape)
    lapse_f = np.empty_like(t0)
    lp0 = np.empty_like(t0)
    pgrad_f = np.empty_like(t0)
    summit_fields = []
    se, sn = to_lv95.transform(9.3433, 47.2494)

    def local_fit(x, y, ok):
        """Gaussian-weighted least squares y = a + b x on the LV95 grid; returns a, b, weight."""
        w = ok.astype(float)
        xs = np.where(ok, x, 0.0)
        ys = np.where(ok, y, 0.0)
        g = lambda f: gaussian_filter(f, sigma, mode="constant")
        sw, sx, sy = g(w), g(w * xs), g(w * ys)
        sxx, sxy = g(w * xs * xs), g(w * xs * ys)
        den = sw * sxx - sx * sx
        b = np.where(den > 1e-9 * np.maximum(sw, 1e-12) ** 2, (sw * sxy - sx * sy) / np.where(den == 0, 1, den), np.nan)
        a = (sy - b * sx) / np.where(sw == 0, 1, sw)
        return a, b, sw

    # Distance-faded extension of survey fields beyond their coverage, on the output grid.
    cell_km = np.array([args.step_deg * 111.2, args.step_deg * 111.2 * math.cos(math.radians((south + north) / 2))])

    def fade(field, known, regional):
        """Nearest covered value, faded into `regional` with distance from the coverage edge."""
        if known.all():
            return field
        dist_km, (iy, ix) = distance_transform_edt(~known, sampling=cell_km.tolist(), return_indices=True)
        ext = field[iy, ix]
        w = np.exp(-dist_km / args.fade_km)
        return np.where(known, field, w * ext + (1.0 - w) * regional)

    for m in range(MONTHS):
        ok = np.isfinite(tsub[m]) & np.isfinite(zcell)
        okd = ok & in_domain
        b, a = np.polyfit(zcell[okd], tsub[m][okd], 1)
        pred = a + b * zcell[okd]
        t_r2.append(float(1 - np.var(tsub[m][okd] - pred) / np.var(tsub[m][okd])))
        lapse.append(float(b))
        t_intercept.append(float(a))
        _, bl, sw = local_fit(zcell, tsub[m], ok)
        # Too few cells or too little relief under the kernel: use the domain-wide lapse.
        bl = np.where((sw > 0.05) & np.isfinite(bl), bl, b)
        t0_lv95 = np.where(ok, tsub[m] - bl * zcell, np.nan)
        okp = ok & np.isfinite(rsub[m]) & (rsub[m] > 0)
        okpd = okp & in_domain
        lr = np.log(np.where(rsub[m] > 0, rsub[m], np.nan))
        g_, c_ = np.polyfit(zcell[okpd], lr[okpd], 1)
        predp = c_ + g_ * zcell[okpd]
        p_r2.append(float(1 - np.var(lr[okpd] - predp) / np.var(lr[okpd])))
        pgrad.append(float(g_))
        p_intercept.append(float(c_))
        _, gl, swp = local_fit(zcell, lr, okp)
        gl = np.where((swp > 0.05) & np.isfinite(gl), gl, g_)
        lp0_lv95 = np.where(okp, lr - gl * zcell, np.nan)
        t0[m] = bilinear_regular(e[sel_e], n[sel_n], t0_lv95, ge, gn)
        lp0[m] = bilinear_regular(e[sel_e], n[sel_n], lp0_lv95, ge, gn)
        lapse_f[m] = bilinear_regular(e[sel_e], n[sel_n], np.where(ok, bl, np.nan), ge, gn)
        pgrad_f[m] = bilinear_regular(e[sel_e], n[sel_n], np.where(okp, gl, np.nan), ge, gn)
        known = np.isfinite(t0[m]) & np.isfinite(lapse_f[m])
        knownp = np.isfinite(lp0[m]) & np.isfinite(pgrad_f[m])
        t0[m] = fade(t0[m], known, t_intercept[m])
        lapse_f[m] = fade(lapse_f[m], known, b)
        lp0[m] = fade(lp0[m], knownp, p_intercept[m])
        pgrad_f[m] = fade(pgrad_f[m], knownp, g_)
        if m == 0:
            extrapolated = ~known
        bl_s = bilinear_regular(e[sel_e], n[sel_n], bl, np.array([se]), np.array([sn]))[0]
        t0_s = bilinear_regular(e[sel_e], n[sel_n], t0_lv95, np.array([se]), np.array([sn]))[0]
        summit_fields.append((float(t0_s), float(bl_s)))

    ds = netCDF4.Dataset(spath)
    slon = np.asarray(ds.variables["lon"][:], dtype=float)
    slat = np.asarray(ds.variables["lat"][:], dtype=float)
    sis = np.ma.filled(ds.variables["SISaverageM0420"][:].astype(float), np.nan)
    ds.close()
    sis_g = bilinear_regular(slon, slat, sis, glon, glat)
    sis_mean = [float(np.nanmean(sis_g[m])) for m in range(MONTHS)]
    for m in range(MONTHS):
        sis_g[m] = np.where(np.isfinite(sis_g[m]), sis_g[m], sis_mean[m])

    daily = daily_statistics(os.path.join(station_dir, "ogd-smn_sae_d_historical.csv"),
                             args.first_year, args.last_year, 1.0)
    hourly = sorted(glob.glob(os.path.join(station_dir, "ogd-smn_sae_h_historical_*.csv")))
    wind = snowfall_wind(hourly, args.first_year, args.last_year, 0.2, 0.5)

    # Closure check: the gridded field carried to the summit elevation versus the station.
    summit = {
        "elevation_m": 2502.0,
        "grid_at_summit_elevation_c": [t + b * 2502.0 for t, b in summit_fields],
        "local_lapse_c_per_km": [b * 1000.0 for _, b in summit_fields],
        "station_c": daily["station_monthly_mean_c"],
    }

    inputs = sorted(glob.glob(os.path.join(grid_dir, "*.nc"))) + [os.path.join(station_dir, "ogd-smn_sae_d_historical.csv")] + hourly + [args.dem]
    out = {
        "version": 1,
        "name": "saentis-meteoswiss-1991-2020",
        "kind": "survey",
        "notice": "Source: MeteoSwiss (CC BY)",
        "period": [args.first_year, args.last_year],
        "fade_km": args.fade_km,
        "notes": [
            "Station precipitation and the gridded normals undercatch snowfall in wind; treat mountain precipitation as a lower bound.",
            "Cells marked extrapolated lie outside Swiss coverage: survey fields fade into the domain-wide regression with distance (e-folding fade_km).",
            "Shortwave is the 2004-2020 all-sky horizontal surface average, not clear sky.",
        ],
        "body": {
            "radius_m": 6371000.0,
            "solar_constant_w_m2": 1361.0,
            "obliquity_deg": 23.44,
            "days_per_year": 365.2422,
            "vernal_equinox_day": 78.5,
            "eccentricity": 0.0167,
            "perihelion_day": 2.5,
            "source": "Earth orbital and size constants; day numbers count from 1 January 00:00 as day 0",
        },
        "atmosphere": {
            "clear_sky_transmissivity": [0.75, 2.0e-5],
            "clear_sky_transmissivity_note": "a + b * elevation_m, FAO-56 (Allen et al. 1998) eq. 37",
            "air_density_sea_level_kg_m3": 1.225,
            "density_scale_height_m": 8400.0,
            "air_heat_capacity_j_kg_k": 1004.0,
        },
        "grid": {
            "west": west, "south": south, "step_deg": args.step_deg,
            "width": int(lons.size), "height": int(lats.size),
            "row_order": "south to north",
        },
        "temperature": {
            "c_at_elevation_note": "T(z) = sea_level_c + lapse_c_per_m * z",
            "domain_lapse_c_per_m": lapse,
            "domain_regression_r2": t_r2,
            "local_regression_sigma_km": args.gwr_km,
            "lapse_c_per_m": np.round(lapse_f, 7).reshape(MONTHS, -1).tolist(),
            "sea_level_c": np.round(t0, 3).reshape(MONTHS, -1).tolist(),
        },
        "precipitation": {
            "monthly_total_note": "mm per month at elevation z is exp(log_base + gradient * z)",
            "domain_log_gradient_per_m": pgrad,
            "domain_regression_r2": p_r2,
            "log_gradient_per_m": np.round(pgrad_f, 7).reshape(MONTHS, -1).tolist(),
            "log_base_mm": np.round(lp0, 4).reshape(MONTHS, -1).tolist(),
        },
        "shortwave_w_m2": np.round(sis_g, 2).reshape(MONTHS, -1).tolist(),
        "extrapolated": extrapolated.astype(int).reshape(-1).tolist(),
        "daily": daily,
        "snowfall_wind": wind,
        "closure": {"summit": summit},
        "inputs": [{"name": os.path.basename(p), "bytes": os.path.getsize(p), "sha256": sha256(p)} for p in inputs],
    }
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(json.dumps({k: out[k] for k in ("grid",)}))
    print("domain lapse C/km by month:", [round(b * 1000, 2) for b in lapse])
    print("domain temperature r2:", [round(v, 3) for v in t_r2])
    print("domain precip gradient %/100 m:", [round(100 * (math.exp(g * 100) - 1), 1) for g in pgrad])
    print("domain precip r2:", [round(v, 3) for v in p_r2])
    print("summit grid->2502 m:", [round(v, 1) for v in summit["grid_at_summit_elevation_c"]])
    print("summit station     :", [round(v, 1) for v in summit["station_c"]])
    print("summit local lapse C/km:", [round(v, 2) for v in summit["local_lapse_c_per_km"]])
    print("local precip gradient %/100 m (Swiss cells, p10/p50/p90, Jan):",
          [round(100 * (math.exp(v * 100) - 1), 1) for v in np.percentile(pgrad_f[0][~extrapolated], [10, 50, 90])])
    print("extrapolated cells:", int(extrapolated.sum()), "of", extrapolated.size)
    print("wind from-share (16):", [round(v, 3) for v in wind["from_share"]])
    print("daily:", {k: [round(x, 3) for x in v] if isinstance(v, list) else v for k, v in daily.items()})


if __name__ == "__main__":
    main()
