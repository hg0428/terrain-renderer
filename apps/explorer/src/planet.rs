//! Terrain document for the interactive sandbox and repeatable terrain captures.

use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};

use glam::{DMat3, DQuat, DVec3};
use host::HostServices;
use render_core::SpaceId;
use render_core::precision::Pose;
use serde::{Deserialize, Serialize};
use terrain::ElevationAsset;

use crate::camera::Camera;
use crate::preview::Frame;

/// Nominal solar radius in metres. Explorer's terrain sun is a real body so the sky shader can
/// derive its angular diameter; scene files tune only direction, illuminance and colour.
pub const SUN_RADIUS_M: f64 = 6.957e8;

/// Distance from the planet centre to Explorer's physical sun body, in metres.
pub const SUN_DISTANCE_M: f64 = lighting::AU;

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct TerrainView {
    pub latitude: f64,
    pub longitude: f64,
    pub altitude_m: f64,
    pub pitch_degrees: f32,
    pub heading_degrees: f32,
    pub vertical_fov_degrees: f32,
    pub sun_azimuth_degrees: f64,
    pub sun_elevation_degrees: f64,
    /// Solar illuminance in lux at one astronomical unit, above the atmosphere. This is not the
    /// already-attenuated illuminance received at the ground; atmosphere shading applies that part.
    pub sun_lux: f64,
    /// Linear colour multiplier of the extraterrestrial sunlight. Atmospheric reddening belongs
    /// to the atmosphere model, so reference sunlight is white rather than a ground-tuned colour.
    pub sun_color: [f32; 3],
    pub exposure_ev100: f32,
}

impl Default for TerrainView {
    fn default() -> Self {
        Self {
            latitude: 46.5,
            longitude: 11.5,
            altitude_m: 25_000.0,
            pitch_degrees: -78.0,
            heading_degrees: 0.0,
            vertical_fov_degrees: 55.0,
            sun_azimuth_degrees: (-0.64_f64).atan2(0.62).to_degrees().rem_euclid(360.0),
            sun_elevation_degrees: 0.46_f64.atan2(0.64_f64.hypot(0.62)).to_degrees(),
            sun_lux: 127_500.0,
            sun_color: [1.0, 1.0, 1.0],
            exposure_ev100: 14.0,
        }
    }
}

impl TerrainView {
    pub fn load(path: &Path) -> Result<Self, String> {
        let parse = || -> Result<Self, Box<dyn std::error::Error>> {
            let file = std::fs::File::open(path)?;
            Ok(serde_json::from_reader(std::io::BufReader::new(file))?)
        };
        parse().map_err(|err| format!("{}: {err}", path.display()))
    }

    pub fn validate(&self) -> Result<(), String> {
        let invalid = [
            ("latitude", (-90.0..=90.0).contains(&self.latitude)),
            ("longitude", (-180.0..=180.0).contains(&self.longitude)),
            (
                "altitude_m",
                self.altitude_m.is_finite() && self.altitude_m > 0.0,
            ),
            (
                "pitch_degrees",
                (-90.0..=90.0).contains(&self.pitch_degrees),
            ),
            (
                "heading_degrees",
                (0.0..360.0).contains(&self.heading_degrees),
            ),
            (
                "vertical_fov_degrees",
                (1.0..=175.0).contains(&self.vertical_fov_degrees),
            ),
            (
                "sun_azimuth_degrees",
                (0.0..360.0).contains(&self.sun_azimuth_degrees),
            ),
            (
                "sun_elevation_degrees",
                (-90.0..=90.0).contains(&self.sun_elevation_degrees),
            ),
            ("sun_lux", self.sun_lux.is_finite() && self.sun_lux >= 0.0),
            (
                "sun_color",
                self.sun_color.iter().all(|c| c.is_finite() && *c >= 0.0),
            ),
            (
                "exposure_ev100",
                (-30.0..=30.0).contains(&self.exposure_ev100),
            ),
        ]
        .into_iter()
        .find(|(_, valid)| !valid);
        match invalid {
            Some((name, _)) => Err(format!("invalid terrain view field {name}")),
            None => Ok(()),
        }
    }

    pub fn sun_direction(&self) -> DVec3 {
        let (sin_azimuth, cos_azimuth) = self.sun_azimuth_degrees.to_radians().sin_cos();
        let (sin_elevation, cos_elevation) = self.sun_elevation_degrees.to_radians().sin_cos();
        DVec3::new(
            sin_azimuth * cos_elevation,
            sin_elevation,
            -cos_azimuth * cos_elevation,
        )
    }
}

pub struct PlanetScene {
    pub name: String,
    pub source_path: PathBuf,
    pub asset: Arc<ElevationAsset>,
    pub host: HostServices,
    pub view: TerrainView,
    pub diagnostic_levels: bool,
    pub settings: terrain::TerrainSettings,
    basis: DQuat,
}

impl PlanetScene {
    pub fn load(path: PathBuf, view: TerrainView, diagnostic_levels: bool, mesh_mib: Option<u32>) -> Result<Self, String> {
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        let host = HostServices::desktop().map_err(|err| err.to_string())?;
        let source_path = path.clone();
        let (tx, rx) = mpsc::sync_channel(1);
        ElevationAsset::load(host.io.clone(), path, move |result| {
            let _ = tx.send(result);
        });
        let asset = Arc::new(
            rx.recv()
                .map_err(|err| err.to_string())?
                .map_err(|err| format!("opening {name}: {err}"))?,
        );
        let (slat, clat) = view.latitude.to_radians().sin_cos();
        let (slon, clon) = view.longitude.to_radians().sin_cos();
        let radial = DVec3::new(clat * clon, clat * slon, slat);
        let east = DVec3::new(-slon, clon, 0.0);
        let basis = DQuat::from_mat3(&DMat3::from_cols(east, radial, east.cross(radial)));
        let mut settings = terrain::TerrainSettings::default();
        if let Some(mib) = mesh_mib {
            settings.mesh_bytes = u64::from(mib) << 20;
        }
        Ok(Self {
            settings,
            name,
            source_path,
            asset,
            host,
            view,
            diagnostic_levels,
            basis,
        })
    }

    pub fn up(&self) -> DVec3 {
        self.basis * DVec3::Y
    }

    /// Direction towards the sun in the planet space's axes, before the interactive light turn.
    pub fn sun_direction(&self) -> DVec3 {
        self.basis * self.view.sun_direction()
    }

    /// Luminous intensity that yields the configured illuminance at one astronomical unit.
    pub fn sun_luminous_intensity(&self) -> f64 {
        self.view.sun_lux * SUN_DISTANCE_M * SUN_DISTANCE_M
    }

    /// Driven pose of the physical sun body, one astronomical unit along the configured direction.
    /// The light turn is a diagnostic rotation of that direction around local up.
    pub fn sun_pose(&self, light_turn: f32) -> Pose {
        let turn = DQuat::from_axis_angle(self.up(), f64::from(light_turn));
        Pose {
            position: turn * self.sun_direction() * SUN_DISTANCE_M,
            rotation: DQuat::IDENTITY,
        }
    }

    /// Physical body sun for atmosphere rendering. `TerrainView::sun_lux` is the illuminance one
    /// astronomical unit from the body, above the atmosphere; `lighting` inverse-square-resolves it
    /// at the camera and `sky`/surface shading attenuate it through the atmosphere.
    pub fn sun(&self, star: SpaceId) -> lighting::DirectionalLight {
        lighting::DirectionalLight {
            source: lighting::Source::Body {
                space: star,
                radius: SUN_RADIUS_M,
            },
            illuminance: lighting::Illuminance::Intensity(self.sun_luminous_intensity()),
            color: self.view.sun_color,
            shadows: Some(lighting::CascadeConfig::default()),
        }
    }

    /// Earth-like atmosphere medium clipped to this elevation asset's planet radius. The bottom
    /// radius must agree with `Terrain::radius`; the 100 km thickness and optical properties are
    /// Earth's.
    pub fn atmosphere_medium(&self) -> render_core::shaders::atmosphere::Atmosphere {
        let mut medium = render_core::shaders::atmosphere::Atmosphere::earth();
        let bottom = self.asset.layout().radius() as f32;
        let thickness = medium.top_radius - medium.bottom_radius;
        medium.bottom_radius = bottom;
        medium.top_radius = bottom + thickness;
        medium
    }

    /// Atmosphere centered on the planet space, using [`Self::atmosphere_medium`].
    pub fn atmosphere(&self, space: SpaceId) -> lighting::AtmosphereDesc {
        lighting::AtmosphereDesc {
            space,
            medium: self.atmosphere_medium(),
        }
    }

    pub fn exposure_ev100(&self) -> f32 {
        self.view.exposure_ev100
    }

    pub fn camera(&self, altitude: f64, pitch: f32) -> Camera {
        Camera::from_local_frame(
            self.up() * (self.asset.layout().radius() + altitude),
            self.basis,
            self.view.heading_degrees.to_radians(),
            pitch.to_radians(),
            self.view.vertical_fov_degrees.to_radians(),
        )
    }

    pub fn frame(&self, shadows: bool) -> Frame {
        Frame {
            camera: self.camera(self.view.altitude_m, self.view.pitch_degrees),
            light_turn: 0.0,
            exposure_stops: 0.0,
            empty: false,
            shadows,
        }
    }
}
