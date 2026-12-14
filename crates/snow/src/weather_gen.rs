//! Seeded daily weather from climate statistics.
//!
//! A first-order wet/dry Markov chain with gamma-distributed wet-day amounts (Richardson 1981,
//! Water Resources Research 17(1):182-190, doi:10.1029/WR017i001p00182) and an AR(1) daily
//! temperature anomaly. One sequence drives the whole cook domain: it carries day-to-day timing,
//! while all spatial pattern comes from the forcing fields. Weather systems are about as large as
//! the Säntis domain, so a shared sequence is a stated simplification, not a claim.

use crate::climate::Forcing;
use crate::noise::splitmix64;

/// One generated day.
#[derive(Debug, Clone, Copy)]
pub struct WeatherDay {
    /// Day number, counted from day 0 of the body's year (may exceed one year).
    pub day: f64,
    /// Daily-mean temperature departure from the monthly climate, °C.
    pub temperature_anomaly_c: f64,
    /// Whether precipitation fell.
    pub wet: bool,
    /// Precipitation as a multiple of the climatological daily mean. Its long-run mean is 1 in
    /// every month, so monthly totals follow the forcing.
    pub precipitation_factor: f64,
    /// Wind direction the snowfall wind blows *from*, degrees clockwise from north.
    pub wind_from_deg: f64,
    /// Snowfall wind speed at the forcing's reference height, m/s.
    pub wind_speed_m_s: f64,
}

/// Deterministic counter-based random stream.
struct Stream {
    state: u64,
}

impl Stream {
    fn uniform(&mut self) -> f64 {
        self.state = splitmix64(self.state);
        ((self.state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Gamma(shape, 1) by Marsaglia and Tsang (2000), with the shape < 1 boost.
    fn gamma(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            let u = self.uniform();
            return self.gamma(shape + 1.0) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u = self.uniform();
            if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                return d * v;
            }
        }
    }
}

fn lerp(values: &[f64], m0: usize, m1: usize, t: f64) -> f64 {
    values[m0] * (1.0 - t) + values[m1] * t
}

/// Stationary wet-day probability of the chain.
pub fn wet_probability(wet_after_dry: f64, wet_after_wet: f64) -> f64 {
    wet_after_dry / (1.0 - wet_after_wet + wet_after_dry).max(1e-9)
}

/// Generates `days` consecutive days starting at `first_day`.
pub fn generate(forcing: &Forcing, seed: u64, first_day: f64, days: usize) -> Vec<WeatherDay> {
    let mut rng = Stream {
        state: splitmix64(seed ^ 0x5eed_c11a_7e00_0001),
    };
    let daily = &forcing.daily;
    let sectors = forcing.wind.from_share.len();
    let mut anomaly = 0.0;
    let mut wet = false;
    let mut out = Vec::with_capacity(days);
    for k in 0..days {
        let day = first_day + k as f64;
        let (m0, m1, t) = forcing.month_weights(day);
        let sigma = lerp(&daily.temperature_anomaly_std_c, m0, m1, t);
        let phi = lerp(&daily.temperature_anomaly_lag1, m0, m1, t).clamp(0.0, 0.999);
        anomaly = if k == 0 {
            sigma * rng.normal()
        } else {
            phi * anomaly + sigma * (1.0 - phi * phi).sqrt() * rng.normal()
        };
        let p01 = lerp(&daily.wet_after_dry, m0, m1, t);
        let p11 = lerp(&daily.wet_after_wet, m0, m1, t);
        wet = rng.uniform() < if wet { p11 } else { p01 };
        let shape = lerp(&daily.wet_amount_gamma_shape, m0, m1, t).max(0.05);
        let p_wet = wet_probability(p01, p11);
        // Draw every stream value every day so a change in one month cannot shift later days.
        let amount = rng.gamma(shape) / shape;
        let sector_u = rng.uniform();
        let within = rng.uniform();
        let speed_u = rng.uniform();
        let mut acc = 0.0;
        let mut sector = sectors - 1;
        for (i, share) in forcing.wind.from_share.iter().enumerate() {
            acc += share;
            if sector_u < acc {
                sector = i;
                break;
            }
        }
        let width = 360.0 / sectors as f64;
        out.push(WeatherDay {
            day,
            temperature_anomaly_c: anomaly,
            wet,
            precipitation_factor: if wet { amount / p_wet.max(1e-6) } else { 0.0 },
            wind_from_deg: ((sector as f64 - 0.5 + within) * width).rem_euclid(360.0),
            wind_speed_m_s: forcing.wind_speed_quantile(speed_u),
        });
    }
    out
}

/// Long-run statistics of the generator per month, to compare with the forcing it was built from:
/// wet-day fraction against the chain's stationary value, mean precipitation factor (should be
/// 1), and the temperature-anomaly standard deviation.
pub fn check_statistics(forcing: &Forcing, seed: u64, years: usize) -> serde_json::Value {
    let year = forcing.body.days_per_year;
    let days = (years as f64 * year) as usize;
    let seq = generate(forcing, seed, 0.0, days);
    let mut wet = [0usize; 12];
    let mut count = [0usize; 12];
    let mut factor = [0f64; 12];
    let mut sq = [0f64; 12];
    for d in &seq {
        let m = ((d.day.rem_euclid(year) / year) * 12.0) as usize % 12;
        count[m] += 1;
        wet[m] += usize::from(d.wet);
        factor[m] += d.precipitation_factor;
        sq[m] += d.temperature_anomaly_c * d.temperature_anomaly_c;
    }
    let daily = &forcing.daily;
    let months: Vec<serde_json::Value> = (0..12)
        .map(|m| {
            let c = count[m].max(1) as f64;
            serde_json::json!({
                "wet_fraction": wet[m] as f64 / c,
                "wet_fraction_target": wet_probability(daily.wet_after_dry[m], daily.wet_after_wet[m]),
                "mean_precipitation_factor": factor[m] / c,
                "temperature_anomaly_std_c": (sq[m] / c).sqrt(),
                "temperature_anomaly_std_target_c": daily.temperature_anomaly_std_c[m],
            })
        })
        .collect();
    serde_json::json!({ "years": years, "seed": seed, "months": months })
}
