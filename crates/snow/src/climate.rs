//! Climate forcing for the coarse snow cook.
//!
//! Stand-in for the climate queries planet-core will own (docs/plans/snow-panorama.md, "Who
//! owns what"). A forcing file holds climate *statistics*, never a recorded weather sequence, and
//! only fields a procedural climate can also produce: monthly temperature as a sea-level field and
//! a lapse-rate field, monthly precipitation as a log base and a log elevation gradient, monthly
//! all-sky shortwave, daily-variability statistics, the snowfall wind distribution, and the
//! body's orbit and atmosphere constants. The cook reads nothing else, so swapping this file for
//! planet-core output needs no cook change.
//!
//! Months are twelve equal parts of the body's year. Monthly values are placed at month centres
//! and interpolated linearly and periodically in day-of-year.

use std::f64::consts::TAU;
use std::io;
use std::path::Path;

use serde::Deserialize;

const MONTHS: usize = 12;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// Orbit and size of the body.
#[derive(Debug, Clone, Deserialize)]
pub struct Body {
    /// Mean radius in metres.
    pub radius_m: f64,
    /// Top-of-atmosphere irradiance at mean distance, W/m².
    pub solar_constant_w_m2: f64,
    /// Axial tilt in degrees.
    pub obliquity_deg: f64,
    /// Solar days per orbit.
    pub days_per_year: f64,
    /// Day number of the northward equinox, counted from day 0.
    pub vernal_equinox_day: f64,
    /// Orbital eccentricity.
    pub eccentricity: f64,
    /// Day number of perihelion.
    pub perihelion_day: f64,
}

/// Bulk atmosphere constants used by the surface energy balance.
#[derive(Debug, Clone, Deserialize)]
pub struct Atmosphere {
    /// Clear-sky shortwave transmissivity `a + b * elevation_m`.
    pub clear_sky_transmissivity: [f64; 2],
    /// Near-surface air density at sea level, kg/m³.
    pub air_density_sea_level_kg_m3: f64,
    /// Density e-folding height, metres.
    pub density_scale_height_m: f64,
    /// Specific heat of air at constant pressure, J/(kg K).
    pub air_heat_capacity_j_kg_k: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct GridSpec {
    west: f64,
    south: f64,
    step_deg: f64,
    width: usize,
    height: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct Temperature {
    sea_level_c: Vec<Vec<f64>>,
    lapse_c_per_m: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Deserialize)]
struct Precipitation {
    log_base_mm: Vec<Vec<f64>>,
    log_gradient_per_m: Vec<Vec<f64>>,
}

/// Day-to-day variability statistics, one value per month.
#[derive(Debug, Clone, Deserialize)]
pub struct Daily {
    /// Standard deviation of daily mean temperature about the monthly mean, °C.
    pub temperature_anomaly_std_c: Vec<f64>,
    /// Lag-one autocorrelation of the daily temperature anomaly.
    pub temperature_anomaly_lag1: Vec<f64>,
    /// Probability that a day is wet after a dry day.
    pub wet_after_dry: Vec<f64>,
    /// Probability that a day is wet after a wet day.
    pub wet_after_wet: Vec<f64>,
    /// Gamma shape of wet-day precipitation amounts.
    pub wet_amount_gamma_shape: Vec<f64>,
}

/// Wind during snowfall.
#[derive(Debug, Clone, Deserialize)]
pub struct SnowfallWind {
    /// Share of snowfall time with wind *from* each equal sector, starting at north, clockwise.
    pub from_share: Vec<f64>,
    /// Speed quantiles in m/s keyed by probability ("0.5" etc.).
    pub speed_m_s_quantiles: std::collections::BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct File {
    version: u32,
    name: String,
    kind: String,
    body: Body,
    atmosphere: Atmosphere,
    grid: GridSpec,
    temperature: Temperature,
    precipitation: Precipitation,
    shortwave_w_m2: Vec<Vec<f64>>,
    daily: Daily,
    snowfall_wind: SnowfallWind,
}

/// A loaded, validated climate forcing.
#[derive(Debug, Clone)]
pub struct Forcing {
    /// Free-form name from the file.
    pub name: String,
    /// `survey` or `procedural`.
    pub kind: String,
    /// Orbit and size.
    pub body: Body,
    /// Atmosphere constants.
    pub atmosphere: Atmosphere,
    /// Daily variability.
    pub daily: Daily,
    /// Snowfall wind distribution.
    pub wind: SnowfallWind,
    grid: GridSpec,
    sea_level_c: Vec<Vec<f32>>,
    lapse_c_per_m: Vec<Vec<f32>>,
    log_base_mm: Vec<Vec<f32>>,
    log_gradient_per_m: Vec<Vec<f32>>,
    shortwave_w_m2: Vec<Vec<f32>>,
}

impl Forcing {
    /// Reads and validates a forcing JSON file.
    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let file: File = serde_json::from_slice(&bytes).map_err(io::Error::other)?;
        if file.version != 1 {
            return Err(invalid(format!("forcing version {} is not 1", file.version)));
        }
        let cells = file.grid.width * file.grid.height;
        let fields: [(&str, &Vec<Vec<f64>>); 5] = [
            ("temperature.sea_level_c", &file.temperature.sea_level_c),
            ("temperature.lapse_c_per_m", &file.temperature.lapse_c_per_m),
            ("precipitation.log_base_mm", &file.precipitation.log_base_mm),
            (
                "precipitation.log_gradient_per_m",
                &file.precipitation.log_gradient_per_m,
            ),
            ("shortwave_w_m2", &file.shortwave_w_m2),
        ];
        for (name, field) in fields {
            if field.len() != MONTHS || field.iter().any(|m| m.len() != cells) {
                return Err(invalid(format!("{name} must be 12 x {cells} values")));
            }
            if field.iter().flatten().any(|v| !v.is_finite()) {
                return Err(invalid(format!("{name} has non-finite values")));
            }
        }
        let d = &file.daily;
        for (name, v) in [
            ("temperature_anomaly_std_c", &d.temperature_anomaly_std_c),
            ("temperature_anomaly_lag1", &d.temperature_anomaly_lag1),
            ("wet_after_dry", &d.wet_after_dry),
            ("wet_after_wet", &d.wet_after_wet),
            ("wet_amount_gamma_shape", &d.wet_amount_gamma_shape),
        ] {
            if v.len() != MONTHS || v.iter().any(|x| !x.is_finite()) {
                return Err(invalid(format!("daily.{name} must be 12 finite values")));
            }
        }
        if file.snowfall_wind.from_share.is_empty()
            || (file.snowfall_wind.from_share.iter().sum::<f64>() - 1.0).abs() > 1e-6
        {
            return Err(invalid("snowfall_wind.from_share must sum to 1"));
        }
        if file.body.radius_m <= 0.0 || file.body.days_per_year <= 0.0 {
            return Err(invalid("body radius and year length must be positive"));
        }
        let narrow = |f: Vec<Vec<f64>>| -> Vec<Vec<f32>> {
            f.into_iter()
                .map(|m| m.into_iter().map(|v| v as f32).collect())
                .collect()
        };
        Ok(Self {
            name: file.name,
            kind: file.kind,
            body: file.body,
            atmosphere: file.atmosphere,
            daily: file.daily,
            wind: file.snowfall_wind,
            grid: file.grid,
            sea_level_c: narrow(file.temperature.sea_level_c),
            lapse_c_per_m: narrow(file.temperature.lapse_c_per_m),
            log_base_mm: narrow(file.precipitation.log_base_mm),
            log_gradient_per_m: narrow(file.precipitation.log_gradient_per_m),
            shortwave_w_m2: narrow(file.shortwave_w_m2),
        })
    }

    /// Climate on one day: the two bracketing months `m0`, `m1` blended by `t`. Returns
    /// (temperature °C, precipitation mm/day, horizontal all-sky shortwave W/m²). Positions outside the
    /// grid clamp to its edge. This is the query planet-core will answer.
    pub fn day_at(
        &self,
        lon_deg: f64,
        lat_deg: f64,
        elevation_m: f64,
        (m0, m1, t): (usize, usize, f64),
    ) -> (f64, f64, f64) {
        let g = &self.grid;
        let fx = ((lon_deg - g.west) / g.step_deg - 0.5).clamp(0.0, (g.width - 1) as f64);
        let fy = ((lat_deg - g.south) / g.step_deg - 0.5).clamp(0.0, (g.height - 1) as f64);
        let i = (fx as usize).min(g.width.saturating_sub(2));
        let j = (fy as usize).min(g.height.saturating_sub(2));
        let (dx, dy) = (fx - i as f64, fy - j as f64);
        let taps = [
            (j * g.width + i, (1.0 - dx) * (1.0 - dy)),
            (j * g.width + i + 1, dx * (1.0 - dy)),
            ((j + 1) * g.width + i, (1.0 - dx) * dy),
            ((j + 1) * g.width + i + 1, dx * dy),
        ];
        let read = |field: &[Vec<f32>], m: usize| {
            taps.iter()
                .map(|&(k, w)| f64::from(field[m][k]) * w)
                .sum::<f64>()
        };
        let days_per_month = self.body.days_per_year / MONTHS as f64;
        let month = |m: usize| {
            (
                read(&self.sea_level_c, m) + read(&self.lapse_c_per_m, m) * elevation_m,
                (read(&self.log_base_mm, m) + read(&self.log_gradient_per_m, m) * elevation_m).exp()
                    / days_per_month,
                read(&self.shortwave_w_m2, m),
            )
        };
        let (a, b) = (month(m0), month(m1));
        (
            a.0 * (1.0 - t) + b.0 * t,
            a.1 * (1.0 - t) + b.1 * t,
            a.2 * (1.0 - t) + b.2 * t,
        )
    }

    /// Month index and interpolation weight toward the next month for a day number. Monthly
    /// values sit at month centres.
    pub fn month_weights(&self, day: f64) -> (usize, usize, f64) {
        let year = self.body.days_per_year;
        let pos = (day.rem_euclid(year) / year) * MONTHS as f64 - 0.5;
        let pos = pos.rem_euclid(MONTHS as f64);
        let m0 = pos.floor() as usize % MONTHS;
        (m0, (m0 + 1) % MONTHS, pos - pos.floor())
    }

    /// Solar declination (radians) and the inverse squared distance factor for a day number.
    pub fn solar_geometry(&self, day: f64) -> (f64, f64) {
        let b = &self.body;
        let season = TAU * (day - b.vernal_equinox_day) / b.days_per_year;
        let declination = (b.obliquity_deg.to_radians().sin() * season.sin()).asin();
        let anomaly = TAU * (day - b.perihelion_day) / b.days_per_year;
        let distance = 1.0 - b.eccentricity * anomaly.cos();
        (declination, 1.0 / (distance * distance))
    }

    /// Daily-mean top-of-atmosphere irradiance on a horizontal surface, W/m².
    pub fn toa_daily_mean(&self, lat_rad: f64, day: f64) -> f64 {
        let (dec, distance) = self.solar_geometry(day);
        let ws = (-lat_rad.tan() * dec.tan()).clamp(-1.0, 1.0).acos();
        self.body.solar_constant_w_m2 * distance / std::f64::consts::PI
            * (ws * lat_rad.sin() * dec.sin() + lat_rad.cos() * dec.cos() * ws.sin())
    }

    /// Clear-sky shortwave transmissivity at an elevation.
    pub fn clear_sky_transmissivity(&self, elevation_m: f64) -> f64 {
        let [a, b] = self.atmosphere.clear_sky_transmissivity;
        (a + b * elevation_m).clamp(0.05, 0.95)
    }

    /// Near-surface air density at an elevation, kg/m³.
    pub fn air_density(&self, elevation_m: f64) -> f64 {
        self.atmosphere.air_density_sea_level_kg_m3
            * (-elevation_m / self.atmosphere.density_scale_height_m).exp()
    }

    /// Wind speed at a cumulative probability, interpolated between the stored quantiles.
    pub fn wind_speed_quantile(&self, p: f64) -> f64 {
        let mut points: Vec<(f64, f64)> = self
            .wind
            .speed_m_s_quantiles
            .iter()
            .filter_map(|(k, v)| k.parse::<f64>().ok().map(|q| (q, *v)))
            .collect();
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        if points.is_empty() {
            return 0.0;
        }
        if p <= points[0].0 {
            return points[0].1 * p / points[0].0.max(1e-9);
        }
        for w in points.windows(2) {
            if p <= w[1].0 {
                let t = (p - w[0].0) / (w[1].0 - w[0].0);
                return w[0].1 + t * (w[1].1 - w[0].1);
            }
        }
        points[points.len() - 1].1
    }
}
