//! Serializable weather-history scenarios for offline snow formation.
//!
//! Angles use degrees clockwise from north. Wind direction is the direction the wind blows
//! **towards**, so reversing it by 180 degrees must move lee deposition to the opposite side.

use serde::{Deserialize, Serialize};

/// A complete ordered weather history. Events are applied in array order; `Snapshot` events only
/// copy state and have no physical effect.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeatherScenario {
    /// Schema version for forward-compatible tooling.
    pub version: u32,
    /// Deterministic seed. Every stochastic-looking spatial pattern derives from this value.
    pub seed: u64,
    /// Ordered formation events.
    pub events: Vec<WeatherEvent>,
}

/// One event in the offline weather history.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WeatherEvent {
    /// Snowfall input over a precipitation event.
    Snowfall(SnowfallEvent),
    /// Wind erosion, saltation and depositional redistribution.
    Wind(WindEvent),
    /// Mass-conserving gravitational sloughing/avalanche relaxation.
    Gravity(GravityEvent),
    /// Compaction and grain metamorphism over time.
    Settle(SettleEvent),
    /// A melt/refreeze period. Part of the meltwater drains; the remainder densifies and crusts.
    MeltRefreeze(MeltRefreezeEvent),
    /// Procedural ski/piste tracks impressed at this point in the history.
    Tracks(TracksEvent),
    /// Deterministic wind-ripple/sastrugi microrelief. This is displacement, not a normal map.
    Ripples(RippleEvent),
    /// Captures a named immutable snapshot for validation and rendering.
    Snapshot {
        /// Snapshot stem, for example `fresh` or `wind-loaded`.
        name: String,
    },
}

/// Orographic/depositional snowfall input.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SnowfallEvent {
    /// Area-mean water-equivalent input before spatial redistribution, kg/m².
    pub water_equivalent_kg_m2: f64,
    /// Fresh snow density in kg/m³.
    pub fresh_density_kg_m3: f64,
    /// Effective optical grain radius of fresh dendritic snow, metres.
    pub fresh_grain_radius_m: f64,
    /// Synoptic wind direction during precipitation, degrees clockwise from north.
    pub wind_direction_deg: f64,
    /// Strength of windward/orographic enhancement and lee shadowing. Zero disables it.
    pub orographic_strength: f64,
    /// Fractional low-frequency precipitation variability in `[0, 1]`.
    pub spatial_noise: f64,
    /// Whether snowfall sticks efficiently on gentler ground and less efficiently on very steep
    /// ground. This is a depositional input filter, not the later avalanche process.
    pub slope_stickiness: f64,
}

/// Wind redistribution event.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WindEvent {
    /// Direction the wind blows towards, degrees clockwise from north.
    pub direction_deg: f64,
    /// Open-air reference speed in m/s. This scales erosion and transport length.
    pub speed_m_s: f64,
    /// Effective event duration in hours. It scales total erodible exposure without introducing
    /// a time-stepped nondeterministic solver.
    pub duration_hours: f64,
    /// Dimensionless event-strength multiplier. One is the calibrated reference event.
    pub erosion_strength: f64,
    /// Maximum transport distance before suspended snow is deposited as the event ends, metres.
    pub max_transport_m: f64,
    /// Density toward which saltation-transported fragments are wind packed, kg/m³.
    pub wind_packing_density_kg_m3: f64,
}

/// Gravitational redistribution/stability pass.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GravityEvent {
    /// Fixed number of conservative relaxation sweeps. There is no adaptive termination because
    /// determinism and reproducible cost are more important here than a variable iteration count.
    pub iterations: u32,
    /// Fraction of computed instability moved per sweep.
    pub mobility: f64,
    /// Extra stripping applied on very steep ground where thin snow cannot be retained.
    pub steep_bare_angle_deg: f64,
}

/// Compaction and dry metamorphism.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SettleEvent {
    /// Elapsed days.
    pub days: f64,
    /// Mean snow-surface temperature in Celsius. Warmer snow compacts faster; values remain below
    /// melt for this event type.
    pub temperature_c: f64,
}

/// Melt/refreeze weathering.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MeltRefreezeEvent {
    /// Area-mean meltwater production before aspect/elevation modulation, kg/m².
    pub melt_mass_kg_m2: f64,
    /// Fraction of meltwater exported as runoff/evaporation. The remainder refreezes in place.
    pub loss_fraction: f64,
    /// Crust formation strength of one event in `[0, 1]`.
    pub crust_strength: f64,
    /// Additional grain growth for a melt-affected surface, metres.
    pub grain_growth_m: f64,
}

/// Procedural track impression.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TracksEvent {
    /// Number of independent downhill tracks.
    pub count: u32,
    /// Width of one compacted rut pair in metres.
    pub width_m: f64,
    /// Target centreline depression for a fresh sharp track in metres.
    pub depth_m: f64,
    /// Mean track length in metres.
    pub length_m: f64,
    /// Edge sharpness in `[0, 1]`; older tracks should use lower values.
    pub sharpness: f64,
    /// Fraction of the depression volume displaced into lateral berms rather than compacted.
    pub berm_fraction: f64,
    /// Preferred start/continuation slope as a tangent (rise over run). Ski/piste placement is
    /// infrastructure-like input rather than a universal snow process, so it is explicit.
    #[serde(default = "default_track_preferred_slope_tan")]
    pub preferred_slope_tan: f64,
    /// Width of the preferred-slope selection envelope, as a tangent.
    #[serde(default = "default_track_slope_tolerance_tan")]
    pub slope_tolerance_tan: f64,
    /// Additional preference for lower terrain within the crop in `[0, 1]`. Zero is purely
    /// slope/depth-driven; one gives elevation and slope equal weight in the placement factor.
    #[serde(default = "default_track_valley_bias")]
    pub valley_bias: f64,
    /// Minimum snow depth required at a candidate track start, metres.
    #[serde(default = "default_track_min_depth_m")]
    pub min_start_depth_m: f64,
}

fn default_track_preferred_slope_tan() -> f64 {
    0.22
}
fn default_track_slope_tolerance_tan() -> f64 {
    0.17
}
fn default_track_valley_bias() -> f64 {
    0.45
}
fn default_track_min_depth_m() -> f64 {
    0.35
}

/// Wind ripple/sastrugi microrelief in actual mass displacement.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RippleEvent {
    /// Forming wind direction, degrees clockwise from north.
    pub direction_deg: f64,
    /// Characteristic wavelength in metres. The simulator validates that it is resolved by at
    /// least four cells before applying the event.
    pub wavelength_m: f64,
    /// Zero-to-peak amplitude in metres before exposure/depth modulation.
    pub amplitude_m: f64,
    /// Along-crest irregularity in `[0, 1]`.
    pub irregularity: f64,
}

impl WeatherScenario {
    /// The reference alpine history used for the slice-one validation bakes.
    ///
    /// It is intentionally chronological rather than a stack of independent cosmetic filters:
    /// early snow is scoured, later snow partially fills drift hollows, old tracks are buried and
    /// softened, then fresh tracks and wind ripples remain sharp at the surface.
    pub fn alpine_reference(seed: u64, wind_direction_deg: f64) -> Self {
        let fresh_grain = 0.000_12;
        Self {
            version: 1,
            seed,
            events: vec![
                WeatherEvent::Snowfall(SnowfallEvent {
                    water_equivalent_kg_m2: 95.0,
                    fresh_density_kg_m3: 82.0,
                    fresh_grain_radius_m: fresh_grain,
                    wind_direction_deg: wind_direction_deg + 18.0,
                    orographic_strength: 0.58,
                    spatial_noise: 0.24,
                    slope_stickiness: 0.55,
                }),
                WeatherEvent::Gravity(GravityEvent {
                    iterations: 34,
                    mobility: 0.28,
                    steep_bare_angle_deg: 57.0,
                }),
                WeatherEvent::Snowfall(SnowfallEvent {
                    water_equivalent_kg_m2: 82.0,
                    fresh_density_kg_m3: 92.0,
                    fresh_grain_radius_m: fresh_grain,
                    wind_direction_deg,
                    orographic_strength: 0.68,
                    spatial_noise: 0.18,
                    slope_stickiness: 0.62,
                }),
                WeatherEvent::Gravity(GravityEvent {
                    iterations: 42,
                    mobility: 0.30,
                    steep_bare_angle_deg: 56.0,
                }),
                WeatherEvent::Snapshot {
                    name: "fresh".into(),
                },
                WeatherEvent::Wind(WindEvent {
                    direction_deg: wind_direction_deg,
                    speed_m_s: 18.0,
                    duration_hours: 7.0,
                    erosion_strength: 0.82,
                    max_transport_m: 950.0,
                    wind_packing_density_kg_m3: 285.0,
                }),
                WeatherEvent::Gravity(GravityEvent {
                    iterations: 46,
                    mobility: 0.30,
                    steep_bare_angle_deg: 55.0,
                }),
                WeatherEvent::Snowfall(SnowfallEvent {
                    water_equivalent_kg_m2: 34.0,
                    fresh_density_kg_m3: 76.0,
                    fresh_grain_radius_m: 0.000_10,
                    wind_direction_deg: wind_direction_deg - 9.0,
                    orographic_strength: 0.35,
                    spatial_noise: 0.22,
                    slope_stickiness: 0.72,
                }),
                WeatherEvent::Wind(WindEvent {
                    direction_deg: wind_direction_deg + 7.0,
                    speed_m_s: 22.0,
                    duration_hours: 5.0,
                    erosion_strength: 0.62,
                    max_transport_m: 1_150.0,
                    wind_packing_density_kg_m3: 325.0,
                }),
                WeatherEvent::Gravity(GravityEvent {
                    iterations: 52,
                    mobility: 0.32,
                    steep_bare_angle_deg: 54.0,
                }),
                WeatherEvent::Snapshot {
                    name: "wind-loaded".into(),
                },
                WeatherEvent::Settle(SettleEvent {
                    days: 17.0,
                    temperature_c: -7.5,
                }),
                WeatherEvent::MeltRefreeze(MeltRefreezeEvent {
                    melt_mass_kg_m2: 7.5,
                    loss_fraction: 0.36,
                    crust_strength: 0.40,
                    grain_growth_m: 0.000_12,
                }),
                WeatherEvent::Settle(SettleEvent {
                    days: 8.0,
                    temperature_c: -5.0,
                }),
                WeatherEvent::Tracks(TracksEvent {
                    count: 18,
                    width_m: 0.95,
                    depth_m: 0.14,
                    length_m: 750.0,
                    sharpness: 0.35,
                    berm_fraction: 0.20,
                    preferred_slope_tan: 0.23,
                    slope_tolerance_tan: 0.16,
                    valley_bias: 0.62,
                    min_start_depth_m: 0.30,
                }),
                WeatherEvent::Snowfall(SnowfallEvent {
                    water_equivalent_kg_m2: 16.0,
                    fresh_density_kg_m3: 72.0,
                    fresh_grain_radius_m: 0.000_09,
                    wind_direction_deg: wind_direction_deg + 4.0,
                    orographic_strength: 0.20,
                    spatial_noise: 0.18,
                    slope_stickiness: 0.82,
                }),
                WeatherEvent::Wind(WindEvent {
                    direction_deg: wind_direction_deg - 5.0,
                    speed_m_s: 11.0,
                    duration_hours: 3.5,
                    erosion_strength: 0.30,
                    max_transport_m: 600.0,
                    wind_packing_density_kg_m3: 265.0,
                }),
                WeatherEvent::Settle(SettleEvent {
                    days: 4.0,
                    temperature_c: -4.0,
                }),
                WeatherEvent::MeltRefreeze(MeltRefreezeEvent {
                    melt_mass_kg_m2: 4.0,
                    loss_fraction: 0.30,
                    crust_strength: 0.30,
                    grain_growth_m: 0.000_08,
                }),
                WeatherEvent::Tracks(TracksEvent {
                    count: 14,
                    width_m: 0.78,
                    depth_m: 0.22,
                    length_m: 680.0,
                    sharpness: 0.88,
                    berm_fraction: 0.27,
                    preferred_slope_tan: 0.23,
                    slope_tolerance_tan: 0.16,
                    valley_bias: 0.62,
                    min_start_depth_m: 0.30,
                }),
                WeatherEvent::Gravity(GravityEvent {
                    iterations: 12,
                    mobility: 0.18,
                    steep_bare_angle_deg: 55.0,
                }),
                // Sastrugi are the active surface-forming event after the last bulk-stability
                // pass. Keeping them last prevents the relaxation sweep from erasing the very
                // displacement this chronology is meant to leave visible.
                WeatherEvent::Ripples(RippleEvent {
                    direction_deg: wind_direction_deg,
                    wavelength_m: 6.0,
                    amplitude_m: 0.055,
                    irregularity: 0.72,
                }),
                WeatherEvent::Snapshot {
                    name: "aged".into(),
                },
            ],
        }
    }

    /// Validates numeric parameters. Every invalid value is reported as a value error before any
    /// simulation work happens.
    pub fn validate(&self) -> Result<(), String> {
        if self.version != 1 {
            return Err(format!(
                "unsupported weather scenario version {}",
                self.version
            ));
        }
        let mut snapshot_names = std::collections::BTreeSet::new();
        for (index, event) in self.events.iter().enumerate() {
            let bad = |message: &str| format!("weather event {index}: {message}");
            match event {
                WeatherEvent::Snowfall(e) => {
                    if !e.water_equivalent_kg_m2.is_finite()
                        || e.water_equivalent_kg_m2 <= 0.0
                        || !e.wind_direction_deg.is_finite()
                    {
                        return Err(bad("snowfall water equivalent must be positive and finite"));
                    }
                    if !(20.0..=250.0).contains(&e.fresh_density_kg_m3) {
                        return Err(bad("fresh snow density must be in 20..=250 kg/m³"));
                    }
                    if !e.fresh_grain_radius_m.is_finite() || e.fresh_grain_radius_m <= 0.0 {
                        return Err(bad("fresh grain radius must be positive"));
                    }
                    if !(0.0..=4.0).contains(&e.orographic_strength)
                        || !(0.0..=1.0).contains(&e.spatial_noise)
                        || !(0.0..=1.0).contains(&e.slope_stickiness)
                    {
                        return Err(bad("snowfall modifiers outside their physical ranges"));
                    }
                }
                WeatherEvent::Wind(e) => {
                    if !e.direction_deg.is_finite()
                        || !(0.0..=80.0).contains(&e.speed_m_s)
                        || !e.duration_hours.is_finite()
                        || e.duration_hours <= 0.0
                        || !e.erosion_strength.is_finite()
                        || e.erosion_strength < 0.0
                        || !e.max_transport_m.is_finite()
                        || e.max_transport_m <= 0.0
                        || !(150.0..=600.0).contains(&e.wind_packing_density_kg_m3)
                    {
                        return Err(bad(
                            "invalid wind speed, strength, transport length or packing density",
                        ));
                    }
                }
                WeatherEvent::Gravity(e) => {
                    if e.iterations == 0
                        || !(0.0..=1.0).contains(&e.mobility)
                        || !(35.0..=80.0).contains(&e.steep_bare_angle_deg)
                    {
                        return Err(bad("invalid gravitational relaxation parameters"));
                    }
                }
                WeatherEvent::Settle(e) => {
                    if !e.days.is_finite()
                        || e.days <= 0.0
                        || !(-40.0..0.0).contains(&e.temperature_c)
                    {
                        return Err(bad(
                            "settlement needs positive days and sub-freezing temperature",
                        ));
                    }
                }
                WeatherEvent::MeltRefreeze(e) => {
                    if !e.melt_mass_kg_m2.is_finite()
                        || e.melt_mass_kg_m2 < 0.0
                        || !(0.0..=1.0).contains(&e.loss_fraction)
                        || !(0.0..=1.0).contains(&e.crust_strength)
                        || !e.grain_growth_m.is_finite()
                        || e.grain_growth_m < 0.0
                    {
                        return Err(bad("invalid melt/refreeze parameters"));
                    }
                }
                WeatherEvent::Tracks(e) => {
                    if e.count > 10_000
                        || !(0.05..=20.0).contains(&e.width_m)
                        || !(0.001..=1.0).contains(&e.depth_m)
                        || !(1.0..=20_000.0).contains(&e.length_m)
                        || !(0.0..=1.0).contains(&e.sharpness)
                        || !(0.0..=0.8).contains(&e.berm_fraction)
                        || !(0.02..=0.8).contains(&e.preferred_slope_tan)
                        || !(0.01..=0.5).contains(&e.slope_tolerance_tan)
                        || !(0.0..=1.0).contains(&e.valley_bias)
                        || !(0.02..=3.0).contains(&e.min_start_depth_m)
                    {
                        return Err(bad("invalid track dimensions or count"));
                    }
                }
                WeatherEvent::Ripples(e) => {
                    if !e.direction_deg.is_finite()
                        || !(0.05..=80.0).contains(&e.wavelength_m)
                        || !(0.0..=0.3).contains(&e.amplitude_m)
                        || !(0.0..=1.0).contains(&e.irregularity)
                    {
                        return Err(bad("invalid ripple wavelength, amplitude or irregularity"));
                    }
                }
                WeatherEvent::Snapshot { name } => {
                    if name.trim().is_empty()
                        || !name
                            .chars()
                            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
                    {
                        return Err(bad(
                            "snapshot names must be non-empty filesystem-safe stems",
                        ));
                    }
                    if name == "final" || !snapshot_names.insert(name.clone()) {
                        return Err(bad(
                            "snapshot names must be unique and must not reserve `final`",
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn track_placement_defaults_keep_version_one_json_readable() {
        let event: TracksEvent = serde_json::from_str(
            r#"{
                "count": 1,
                "width_m": 1.0,
                "depth_m": 0.1,
                "length_m": 100.0,
                "sharpness": 0.5,
                "berm_fraction": 0.2
            }"#,
        )
        .unwrap();
        assert_eq!(event.preferred_slope_tan, 0.22);
        assert_eq!(event.slope_tolerance_tan, 0.17);
        assert_eq!(event.valley_bias, 0.45);
        assert_eq!(event.min_start_depth_m, 0.35);
    }
}
