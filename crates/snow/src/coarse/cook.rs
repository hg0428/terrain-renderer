//! The daily coarse cook.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::terrain::{SECTORS, Terrain};
use super::{parallel_cells, parallel_rows};
use crate::climate::Forcing;
use crate::metamorphism::settle_column;
use crate::state::{ICE_DENSITY_KG_M3, compensated_sum};
use crate::weather_gen::{WeatherDay, generate};

const STEFAN_BOLTZMANN: f64 = 5.670_374e-8;
const LATENT_FUSION_J_KG: f64 = 3.34e5;
const ICE_HEAT_CAPACITY_J_KG_K: f64 = 2_100.0;
const WATER_HEAT_CAPACITY_J_KG_K: f64 = 4_186.0;
const KELVIN: f64 = 273.15;
const SECONDS_PER_DAY: f64 = 86_400.0;

/// Cook settings. Snow and water properties live here; nothing place-dependent does.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CookOptions {
    /// Weather-sequence seed.
    pub seed: u64,
    /// Day number at which the season starts with no snow.
    pub first_day: f64,
    /// Day number of the scene (may exceed one year).
    pub scene_day: f64,
    /// Air temperature at and below which precipitation is all snow, °C.
    pub all_snow_c: f64,
    /// Air temperature at and above which precipitation is all rain, °C.
    pub all_rain_c: f64,
    /// Clearness of a wet day as a fraction of the clear-sky transmissivity.
    pub wet_day_clearness: f64,
    /// Optical radius of new snow, metres.
    pub fresh_grain_radius_m: f64,
    /// Liquid water a snowpack holds as a fraction of its ice mass.
    pub liquid_holding_fraction: f64,
    /// Ice mass that exchanges heat with the air within one day, kg/m².
    pub active_layer_kg_m2: f64,
    /// Bulk transfer coefficient for sensible heat over snow.
    pub sensible_transfer_coefficient: f64,
    /// Shelter-index angle that marks a fully sheltered or fully exposed cell, degrees.
    pub shelter_scale_deg: f64,
    /// Saltation and suspension transport length over open snow, metres.
    pub transport_length_m: f64,
    /// Coefficient of variation of snow water equivalent within a cell's gentle area, used for the
    /// covered fraction during melt (Liston 2004). Uncalibrated: the satellite comparison in step C
    /// and the regeneration model in step E replace this single number.
    pub depletion_cv: f64,
    /// New-snow load that buries the previous surface optically and resets the melt
    /// distribution, kg/m².
    pub fresh_layer_kg_m2: f64,
}

impl Default for CookOptions {
    fn default() -> Self {
        Self {
            seed: 1,
            first_day: 212.0,
            scene_day: 365.0 + 45.0,
            all_snow_c: 0.0,
            all_rain_c: 2.0,
            wet_day_clearness: 0.3,
            fresh_grain_radius_m: 1.0e-4,
            liquid_holding_fraction: 0.05,
            active_layer_kg_m2: 100.0,
            sensible_transfer_coefficient: 0.0015,
            shelter_scale_deg: 10.0,
            transport_length_m: 300.0,
            depletion_cv: 0.5,
            fresh_layer_kg_m2: 5.0,
        }
    }
}

/// Per-cell snow state. Mass and energy are per unit *cell* area.
#[derive(Debug, Clone, Copy, Default)]
pub struct CellState {
    /// Ice mass, kg/m².
    pub solid_kg_m2: f64,
    /// Liquid water held in the pack, kg/m².
    pub liquid_kg_m2: f32,
    /// Cold content (<= 0), J/m².
    pub cold_j_m2: f32,
    /// Bulk density, kg/m³.
    pub density_kg_m3: f32,
    /// Bulk grain radius, metres.
    pub grain_bulk_m: f32,
    /// Optical surface grain radius, metres.
    pub grain_surface_m: f32,
    /// Surface crust fraction.
    pub crust: f32,
    /// Mean of the sub-grid SWE distribution on the gentle area since the last fresh layer.
    pub distribution_mean_kg_m2: f32,
    /// Melt depth applied to that distribution since the last fresh layer, kg/m².
    pub melt_since_kg_m2: f32,
}

#[derive(Debug, Clone, Copy, Default)]
struct Cell {
    state: CellState,
    day: DayCell,
}

#[derive(Debug, Clone, Copy, Default)]
struct DayCell {
    snow: f64,
    rain: f32,
    temperature_c: f32,
    shortwave_w_m2: f32,
    runoff: f64,
}

/// Mass budget over the domain, kg.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Ledger {
    /// Snowfall reaching the ground.
    pub snowfall_kg: f64,
    /// Rain (not stored; reported for context).
    pub rain_kg: f64,
    /// New snow blown out of the domain.
    pub drift_export_kg: f64,
    /// Meltwater that left the pack.
    pub runoff_kg: f64,
    /// Ice plus liquid in the pack at the scene day.
    pub stored_kg: f64,
    /// `snowfall - drift_export - runoff - stored`.
    pub residual_kg: f64,
    /// Residual relative to snowfall.
    pub relative_residual: f64,
}

/// What the cook measured.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CookReport {
    /// Settings used.
    pub options: CookOptions,
    /// Days simulated.
    pub days: usize,
    /// Wet days in the sequence.
    pub wet_days: usize,
    /// Mass budget.
    pub ledger: Ledger,
    /// Wall-clock milliseconds per stage, summed over days.
    pub milliseconds: BTreeMap<String, f64>,
}

/// Broadband albedo of clean snow from optical grain radius (Gardner and Sharp 2010,
/// J. Geophys. Res. 115, F01009, doi:10.1029/2009JF001444, eq. 4: `1.48 - S^-0.07` with S the
/// specific surface area in cm²/g).
pub fn snow_albedo(grain_radius_m: f64) -> f64 {
    let ssa_cm2_g = 3.0 / (0.917 * grain_radius_m.max(1e-6) * 100.0);
    (1.48 - ssa_cm2_g.powf(-0.07)).clamp(0.4, 0.95)
}

/// Diffuse fraction of daily global irradiance from the daily clearness index (Erbs, Klein and
/// Duffie 1982, Solar Energy 28(4):293-302, daily correlation for sunset hour angle < 81.4°).
fn diffuse_fraction(clearness: f64) -> f64 {
    let k = clearness.clamp(0.0, 1.0);
    if k < 0.715 {
        (1.0 - 0.2727 * k + 2.4495 * k * k - 11.9514 * k.powi(3) + 9.3879 * k.powi(4))
            .clamp(0.1, 1.0)
    } else {
        0.143
    }
}

/// Fresh-snow density from air temperature (Hedstrom and Pomeroy 1998, Hydrol. Process.
/// 12:1611-1625).
fn fresh_density(temperature_c: f64) -> f64 {
    67.92 + 51.25 * (temperature_c.min(0.0) / 2.59).exp()
}

/// Ten-metre wind speed that starts transport of dry new snow (Li and Pomeroy 1997, J. Appl.
/// Meteor. 36:205-213). Wet snow does not drift.
fn transport_threshold(temperature_c: f64) -> f64 {
    if temperature_c > 0.0 {
        f64::INFINITY
    } else {
        9.43 + 0.18 * temperature_c + 0.0033 * temperature_c * temperature_c
    }
}

/// Complementary error function, Numerical Recipes Chebyshev fit (|error| < 1.2e-7).
pub(crate) fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t
        * (-z * z - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
            .exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

/// Fraction of a lognormal SWE distribution (mean, CV) deeper than `melt`.
fn covered_fraction(mean: f64, cv: f64, melt: f64) -> f64 {
    if melt <= 0.0 {
        return 1.0;
    }
    if mean <= 0.0 {
        return 0.0;
    }
    let s2 = (1.0 + cv * cv).ln();
    let mu = mean.ln() - 0.5 * s2;
    0.5 * erfc((melt.ln() - mu) / (2.0 * s2).sqrt())
}

/// Daily-integrated direct-beam ratio of the tilted, horizon-shaded cell to an unobstructed
/// horizontal surface.
fn direct_ratio(lat: f64, declination: f64, gradient: [f32; 2], horizon: &[f32; SECTORS]) -> f64 {
    let ws = (-lat.tan() * declination.tan()).clamp(-1.0, 1.0).acos();
    if ws <= 0.0 {
        return 0.0;
    }
    let (gx, gy) = (f64::from(gradient[0]), f64::from(gradient[1]));
    let norm = (gx * gx + gy * gy + 1.0).sqrt();
    let n = [-gx / norm, -gy / norm, 1.0 / norm];
    const STEPS: usize = 24;
    let (mut tilted, mut flat) = (0.0, 0.0);
    for s in 0..STEPS {
        let w = -ws + (s as f64 + 0.5) * 2.0 * ws / STEPS as f64;
        let up = lat.sin() * declination.sin() + lat.cos() * declination.cos() * w.cos();
        if up <= 0.0 {
            continue;
        }
        let east = -declination.cos() * w.sin();
        let north = lat.cos() * declination.sin() - lat.sin() * declination.cos() * w.cos();
        flat += up;
        let elevation = up.asin();
        let az = east.atan2(north).rem_euclid(2.0 * PI);
        let pos = az / (2.0 * PI) * SECTORS as f64;
        let k0 = pos.floor() as usize % SECTORS;
        let t = pos - pos.floor();
        let h = f64::from(horizon[k0]) * (1.0 - t) + f64::from(horizon[(k0 + 1) % SECTORS]) * t;
        if elevation > h {
            tilted += (n[0] * east + n[1] * north + n[2] * up).max(0.0);
        }
    }
    if flat > 0.0 { tilted / flat } else { 0.0 }
}

/// Runs one season and returns the final state per cell with the report.
pub fn cook(
    terrain: &Terrain,
    forcing: &Forcing,
    options: &CookOptions,
) -> Result<(Vec<CellState>, CookReport), String> {
    if options.scene_day <= options.first_day {
        return Err("scene day must follow the first day".into());
    }
    let grid = terrain.grid;
    let n = grid.len();
    let width = grid.width;
    let days = (options.scene_day - options.first_day).round() as usize;
    let weather = generate(forcing, options.seed, options.first_day, days);
    let mut cells = vec![Cell::default(); n];
    let mut carry = vec![0f64; n];
    let mut direct = vec![0f32; n];
    let mut direct_period = usize::MAX;
    let mut ledger = Ledger::default();
    let mut ms: BTreeMap<String, f64> = BTreeMap::new();
    let mut add_ms = |k: &str, t: Instant| *ms.entry(k.into()).or_default() += t.elapsed().as_secs_f64() * 1e3;
    let cell_area: Vec<f64> = (0..grid.height)
        .map(|y| {
            let (a, b) = grid.cell_m(y);
            a * b
        })
        .collect();
    let shelter_scale = options.shelter_scale_deg.to_radians();
    const PERIOD_DAYS: usize = 15;
    // Only cells with a steep share move snow; flat cells just keep what reaches them.
    let steep_order: Vec<u32> = terrain
        .descending
        .iter()
        .copied()
        .filter(|&i| terrain.steep_fraction[i as usize] > 0.0)
        .collect();

    for (k, w) in weather.iter().enumerate() {
        // Direct-beam terrain ratios for the current half-month, at its middle day.
        let period = k / PERIOD_DAYS;
        if period != direct_period {
            let t = Instant::now();
            let mid = options.first_day + (period * PERIOD_DAYS) as f64 + PERIOD_DAYS as f64 * 0.5;
            let (dec, _) = forcing.solar_geometry(mid);
            parallel_rows(grid.height, &mut [&mut direct[..]], |y, rows| {
                let lat = grid.centre(0, y).1.to_radians();
                for x in 0..width {
                    let i = y * width + x;
                    rows[0][x] = if terrain.height_m[i].is_finite() {
                        direct_ratio(lat, dec, terrain.gradient[i], &terrain.horizon[i]) as f32
                    } else {
                        0.0
                    };
                }
            });
            direct_period = period;
            add_ms("direct_ratio", t);
        }

        // 1. Precipitation, phase and the day's shortwave.
        let t = Instant::now();
        let (m0, m1, mt) = forcing.month_weights(w.day);
        let wet_clear = options.wet_day_clearness;
        parallel_cells(&mut cells, width, |y, row| {
            let lat_deg = grid.centre(0, y).1;
            let toa = forcing.toa_daily_mean(lat_deg.to_radians(), w.day);
            for (x, Cell { day: cell, .. }) in row.iter_mut().enumerate() {
                let i = y * width + x;
                let z = f64::from(terrain.height_m[i]);
                *cell = DayCell::default();
                if !z.is_finite() {
                    continue;
                }
                let lon = grid.centre(x, y).0;
                let (t_clim, p_clim, sw_clim) = forcing.day_at(lon, lat_deg, z, (m0, m1, mt));
                let temperature = t_clim + w.temperature_anomaly_c;
                let precip = p_clim * w.precipitation_factor;
                let snow_share = ((options.all_rain_c - temperature)
                    / (options.all_rain_c - options.all_snow_c))
                    .clamp(0.0, 1.0);
                let tau = forcing.clear_sky_transmissivity(z);
                let mean_clear = if toa > 0.0 { (sw_clim / toa).min(tau) } else { 0.0 };
                // Wet and dry days share the month's mean clearness.
                let p_wet = crate::weather_gen::wet_probability(
                    forcing.daily.wet_after_dry[m0] * (1.0 - mt) + forcing.daily.wet_after_dry[m1] * mt,
                    forcing.daily.wet_after_wet[m0] * (1.0 - mt) + forcing.daily.wet_after_wet[m1] * mt,
                );
                let k_wet = wet_clear * tau;
                let k_dry = ((mean_clear - p_wet * k_wet) / (1.0 - p_wet).max(1e-6)).clamp(k_wet, tau);
                let clearness = if w.wet { k_wet.min(mean_clear) } else { k_dry };
                cell.snow = precip * snow_share;
                cell.rain = (precip * (1.0 - snow_share)) as f32;
                cell.temperature_c = temperature as f32;
                cell.shortwave_w_m2 = (toa * clearness) as f32;
            }
        });
        add_ms("precipitation", t);
        let t = Instant::now();
        for y in 0..grid.height {
            let row = &cells[y * width..(y + 1) * width];
            ledger.snowfall_kg +=
                compensated_sum(&row.iter().map(|c| c.day.snow).collect::<Vec<_>>()) * cell_area[y];
            ledger.rain_kg += row.iter().map(|c| f64::from(c.day.rain)).sum::<f64>() * cell_area[y];
        }
        add_ms("ledger", t);

        // 2. Wind redistribution of the new snow.
        if w.wet {
            let t = Instant::now();
            ledger.drift_export_kg +=
                drift(terrain, &mut cells, &mut carry, w, shelter_scale, options, &cell_area);
            add_ms("drift", t);
        }

        // 3. Gravity on the sub-grid steep area. Dry days have no new snow to route.
        if w.wet {
            let t = Instant::now();
            slide(terrain, &steep_order, &mut cells, &mut carry, &cell_area);
            add_ms("slide", t);
        }

        // 4-5. Energy balance, melt, refreeze, compaction.
        let t = Instant::now();
        let sector = ((w.wind_from_deg / (360.0 / SECTORS as f64)).round() as usize) % SECTORS;
        let direct_ref = &direct;
        parallel_cells(&mut cells, width, |y, row| {
            let lat_deg = grid.centre(0, y).1;
            let toa = forcing.toa_daily_mean(lat_deg.to_radians(), w.day);
            for (x, Cell { state: cell, day }) in row.iter_mut().enumerate() {
                let i = y * width + x;
                let z = f64::from(terrain.height_m[i]);
                if !z.is_finite() {
                    continue;
                }
                update_cell(
                    cell,
                    day,
                    terrain,
                    forcing,
                    options,
                    i,
                    z,
                    toa,
                    f64::from(direct_ref[i]),
                    w,
                    sector,
                    shelter_scale,
                );
            }
        });
        for y in 0..grid.height {
            let row = &cells[y * width..(y + 1) * width];
            ledger.runoff_kg +=
                compensated_sum(&row.iter().map(|c| c.day.runoff).collect::<Vec<_>>()) * cell_area[y];
        }
        add_ms("energy_balance", t);
    }

    for y in 0..grid.height {
        let row = &cells[y * width..(y + 1) * width];
        let mass: Vec<f64> = row
            .iter()
            .map(|c| c.state.solid_kg_m2 + f64::from(c.state.liquid_kg_m2))
            .collect();
        ledger.stored_kg += compensated_sum(&mass) * cell_area[y];
    }
    ledger.residual_kg =
        ledger.snowfall_kg - ledger.drift_export_kg - ledger.runoff_kg - ledger.stored_kg;
    ledger.relative_residual = ledger.residual_kg / ledger.snowfall_kg.max(1.0);
    Ok((
        cells.into_iter().map(|c| c.state).collect(),
        CookReport {
            options: options.clone(),
            days,
            wet_days: weather.iter().filter(|w| w.wet).count(),
            ledger,
            milliseconds: ms,
        },
    ))
}

/// Moves mobilised new snow downwind in one sweep. Cells are visited so that every receiver comes
/// after its senders: with the wind toward +x/+y, rows south to north and columns west to east,
/// mirrored for other quadrants. Outgoing mass splits between the axis and diagonal neighbours
/// that bracket the wind direction. Returns the mass blown out of the domain, kg.
fn drift(
    terrain: &Terrain,
    cells: &mut [Cell],
    carry: &mut [f64],
    w: &WeatherDay,
    shelter_scale: f64,
    options: &CookOptions,
    cell_area: &[f64],
) -> f64 {
    let grid = terrain.grid;
    let (wd, ht) = (grid.width, grid.height);
    let to = (w.wind_from_deg + 180.0).to_radians();
    let (ux, uy) = (to.sin(), to.cos());
    let sector = ((w.wind_from_deg / (360.0 / SECTORS as f64)).round() as usize) % SECTORS;
    let sx: i64 = if ux >= 0.0 { 1 } else { -1 };
    let sy: i64 = if uy >= 0.0 { 1 } else { -1 };
    carry.fill(0.0);
    let mut exported = 0.0;
    for yy in 0..ht {
        let y = if sy > 0 { yy } else { ht - 1 - yy };
        let (cdx, cdy) = grid.cell_m(y);
        let (a, b) = (ux.abs() / cdx, uy.abs() / cdy); // cells crossed per metre
        let path = 1.0 / a.max(b);
        for xx in 0..wd {
            let x = if sx > 0 { xx } else { wd - 1 - xx };
            let i = y * wd + x;
            let z = terrain.height_m[i];
            // Mass in transit, kg per unit cell area of *this* row.
            let mut moving = carry[i];
            if z.is_finite() {
                let shelter = f64::from(terrain.shelter[i][sector]);
                let temperature = f64::from(cells[i].day.temperature_c);
                let threshold = transport_threshold(temperature);
                let transport = if threshold.is_finite() {
                    ((w.wind_speed_m_s - threshold) / threshold).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let exposure = (0.5 - shelter / (2.0 * shelter_scale)).clamp(0.0, 1.0);
                let lifted = cells[i].day.snow * transport * exposure;
                cells[i].day.snow -= lifted;
                moving += lifted;
                let length = options.transport_length_m * (-shelter / shelter_scale).exp();
                let settle = moving * (1.0 - (-path / length.max(1.0)).exp());
                cells[i].day.snow += settle;
                moving -= settle;
            }
            if moving <= 0.0 {
                continue;
            }
            // Split toward the bracketing neighbours, converting per-area mass between rows.
            let (axis, diag, axis_is_x) = if a >= b {
                ((a - b) / a, b / a, true)
            } else {
                ((b - a) / b, a / b, false)
            };
            let targets = [
                (
                    if axis_is_x { (x as i64 + sx, y as i64) } else { (x as i64, y as i64 + sy) },
                    axis,
                ),
                ((x as i64 + sx, y as i64 + sy), diag),
            ];
            let kg = moving * cell_area[y];
            for ((tx, ty), share) in targets {
                if share <= 0.0 {
                    continue;
                }
                if tx < 0 || ty < 0 || tx >= wd as i64 || ty >= ht as i64 {
                    exported += kg * share;
                    continue;
                }
                let j = ty as usize * wd + tx as usize;
                if !terrain.height_m[j].is_finite() {
                    exported += kg * share;
                    continue;
                }
                carry[j] += kg * share / cell_area[ty as usize];
            }
        }
    }
    exported
}

/// Routes snow that lands on the sub-grid steep area: it stops on the gentle share of each cell it
/// reaches and the rest continues down the steepest-descent path. Pits and edges keep it.
/// `steep_order` lists the cells with a steep share, highest first; a cell without one stops
/// everything that reaches it, which the final pass adds.
fn slide(
    terrain: &Terrain,
    steep_order: &[u32],
    cells: &mut [Cell],
    moving: &mut [f64],
    cell_area: &[f64],
) {
    let width = terrain.grid.width;
    moving.fill(0.0);
    for &i in steep_order {
        let i = i as usize;
        if !terrain.height_m[i].is_finite() {
            continue;
        }
        let f = f64::from(terrain.steep_fraction[i]);
        let falling = moving[i] + cells[i].day.snow * f;
        let stop = falling * (1.0 - f);
        let pass = falling * f;
        cells[i].day.snow = cells[i].day.snow * (1.0 - f) + stop;
        let r = terrain.receiver[i] as usize;
        if r == i {
            cells[i].day.snow += pass;
        } else {
            moving[r] += pass * cell_area[i / width] / cell_area[r / width];
        }
    }
    for (i, cell) in cells.iter_mut().enumerate() {
        if terrain.steep_fraction[i] <= 0.0 && moving[i] > 0.0 {
            cell.day.snow += moving[i];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn update_cell(
    cell: &mut CellState,
    day: &mut DayCell,
    terrain: &Terrain,
    forcing: &Forcing,
    options: &CookOptions,
    i: usize,
    z: f64,
    toa: f64,
    direct_ratio: f64,
    w: &WeatherDay,
    sector: usize,
    shelter_scale: f64,
) {
    let gentle = (1.0 - f64::from(terrain.steep_fraction[i])).max(1e-3);
    let temperature = f64::from(day.temperature_c);
    let snow_g = day.snow / gentle;
    // New snow joins the pack on the gentle area.
    let mut solid = cell.solid_kg_m2 / gentle;
    let mut liquid = f64::from(cell.liquid_kg_m2) / gentle;
    let mut cold = f64::from(cell.cold_j_m2) / gentle;
    let mut density = f64::from(cell.density_kg_m3);
    let mut grain_bulk = f64::from(cell.grain_bulk_m);
    let mut grain_surface = f64::from(cell.grain_surface_m);
    let mut crust = f64::from(cell.crust);
    let mut dist_mean = f64::from(cell.distribution_mean_kg_m2);
    let mut melt_since = f64::from(cell.melt_since_kg_m2);
    if snow_g > 0.0 {
        let rho_new = fresh_density(temperature);
        let old_depth = if solid > 0.0 { solid / density } else { 0.0 };
        density = (solid + snow_g) / (old_depth + snow_g / rho_new);
        grain_bulk = if solid > 0.0 {
            (grain_bulk * solid + options.fresh_grain_radius_m * snow_g) / (solid + snow_g)
        } else {
            options.fresh_grain_radius_m
        };
        let burial = (snow_g / options.fresh_layer_kg_m2).min(1.0);
        grain_surface = if solid > 0.0 {
            grain_surface + (options.fresh_grain_radius_m - grain_surface) * burial
        } else {
            options.fresh_grain_radius_m
        };
        crust *= (-snow_g / options.fresh_layer_kg_m2).exp();
        cold += ICE_HEAT_CAPACITY_J_KG_K * snow_g * temperature.min(0.0);
        solid += snow_g;
        if snow_g >= options.fresh_layer_kg_m2 {
            dist_mean = solid + liquid;
            melt_since = 0.0;
        } else {
            dist_mean += snow_g;
        }
    }
    day.runoff = 0.0;
    if solid <= 0.0 {
        *cell = CellState::default();
        return;
    }

    // Surface energy balance on the snow-covered part, W/m².
    let albedo = snow_albedo(grain_surface);
    let sky = f64::from(terrain.sky_view[i]);
    let shortwave = f64::from(day.shortwave_w_m2);
    let tau = forcing.clear_sky_transmissivity(z);
    let clearness = if toa > 0.0 { shortwave / toa } else { 0.0 };
    let cloud = (1.0 - clearness / tau).clamp(0.0, 1.0);
    let kd = diffuse_fraction(clearness);
    let incident = shortwave * ((1.0 - kd) * direct_ratio + kd * sky + albedo * (1.0 - sky));
    let absorbed = (1.0 - albedo) * incident;
    let air_k = temperature + KELVIN;
    // Clear-sky emissivity of Swinbank (1963), Q. J. R. Meteorol. Soc. 89:339-348.
    let clear_emissivity = (9.365e-6 * air_k * air_k).min(1.0);
    let emissivity = (1.0 - cloud) * clear_emissivity + cloud;
    let longwave_in = STEFAN_BOLTZMANN * air_k.powi(4) * (sky * emissivity + (1.0 - sky));
    let surface_c = temperature.min(0.0);
    let longwave_out = 0.99 * STEFAN_BOLTZMANN * (surface_c + KELVIN).powi(4);
    let shelter = f64::from(terrain.shelter[i][sector]);
    let wind = w.wind_speed_m_s * (1.0 - 0.5 * (shelter / shelter_scale).clamp(0.0, 1.0));
    let sensible = forcing.air_density(z)
        * forcing.atmosphere.air_heat_capacity_j_kg_k
        * options.sensible_transfer_coefficient
        * wind
        * (temperature - surface_c);
    let rain_g = f64::from(day.rain) / gentle;
    let mut energy = (absorbed + longwave_in - longwave_out + sensible) * SECONDS_PER_DAY
        + rain_g * WATER_HEAT_CAPACITY_J_KG_K * temperature.max(0.0);

    // Melt only where snow lies (Liston 2004): the mean loses `covered * melt`.
    let covered = covered_fraction(dist_mean, options.depletion_cv, melt_since);
    let mut melted = false;
    if energy > 0.0 {
        let warm = energy.min(-cold);
        cold += warm;
        energy -= warm;
        let potential = energy / LATENT_FUSION_J_KG;
        let melt = (potential * covered).min(solid);
        solid -= melt;
        liquid += melt;
        melt_since += potential;
        melted = melt > 0.0;
    } else {
        let refreeze = liquid.min(-energy / LATENT_FUSION_J_KG);
        liquid -= refreeze;
        solid += refreeze;
        energy += refreeze * LATENT_FUSION_J_KG;
        crust = (crust + refreeze / options.fresh_layer_kg_m2).min(1.0);
        cold += energy;
        let floor =
            ICE_HEAT_CAPACITY_J_KG_K * solid.min(options.active_layer_kg_m2) * temperature.min(0.0);
        cold = cold.max(floor);
    }
    let capacity = options.liquid_holding_fraction * solid;
    let mut runoff = (liquid - capacity).max(0.0);
    liquid -= runoff;
    if solid <= 1e-6 {
        runoff += liquid + solid;
        day.runoff = runoff * gentle;
        *cell = CellState::default();
        return;
    }
    day.runoff = runoff * gentle;

    let (d, g) = settle_column(solid, density, grain_bulk, crust, 1.0, temperature.min(0.0));
    density = d.min(ICE_DENSITY_KG_M3 - 1.0);
    grain_bulk = g;
    let (_, gs) = settle_column(solid, density, grain_surface, crust, 1.0, temperature.min(0.0));
    grain_surface = gs;
    if melted {
        // Wet snow coarsens quickly toward millimetre grains.
        grain_surface += (1.0e-3 - grain_surface) * (1.0 - (-1.0f64 / 10.0).exp());
    }

    *cell = CellState {
        solid_kg_m2: solid * gentle,
        liquid_kg_m2: (liquid * gentle) as f32,
        cold_j_m2: (cold * gentle) as f32,
        density_kg_m3: density as f32,
        grain_bulk_m: grain_bulk as f32,
        grain_surface_m: grain_surface as f32,
        crust: crust as f32,
        distribution_mean_kg_m2: dist_mean as f32,
        melt_since_kg_m2: melt_since as f32,
    };
}

/// Covered fraction of a cell for output: the gentle share times the melt-depletion fraction.
pub fn cell_covered_fraction(cell: &CellState, steep_fraction: f32, cv: f64) -> f64 {
    if cell.solid_kg_m2 <= 0.0 {
        return 0.0;
    }
    (1.0 - f64::from(steep_fraction))
        * covered_fraction(
            f64::from(cell.distribution_mean_kg_m2),
            cv,
            f64::from(cell.melt_since_kg_m2),
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    // Guards the hemisphere bug of the old melt law (south-facing hardcoded as sunny): the
    // equator-facing slope must get the larger direct beam at both latitudes signs.
    #[test]
    fn direct_beam_favours_equator_facing_slopes_in_both_hemispheres() {
        let flat = [0f32; SECTORS];
        let tilt = 30f32.to_radians().tan();
        // gradient = (dz/dx east, dz/dy north): rising northward means the slope faces south.
        let faces_south = [0.0, tilt];
        let faces_north = [0.0, -tilt];
        let winter_north = -20f64.to_radians();
        let lat = 47f64.to_radians();
        let (s, n) = (
            direct_ratio(lat, winter_north, faces_south, &flat),
            direct_ratio(lat, winter_north, faces_north, &flat),
        );
        assert!(s > 1.5 && n < 0.5, "northern winter: south {s}, north {n}");
        let (s, n) = (
            direct_ratio(-lat, -winter_north, faces_south, &flat),
            direct_ratio(-lat, -winter_north, faces_north, &flat),
        );
        assert!(n > 1.5 && s < 0.5, "southern winter: south {s}, north {n}");
    }
}
