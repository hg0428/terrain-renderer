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

#[derive(Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TerrainDisplay {
    #[default]
    Photographic,
    Neutral,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct TerrainView {
    pub alpine: Option<AlpineRegion>,
    pub rock: Option<String>,
    pub matte_rock: bool,
    #[serde(default)]
    pub wetness: f32,
    #[serde(default)]
    pub moss: f32,
    #[serde(default)]
    pub no_snow: bool,
    pub sky_occlusion_dem: Option<PathBuf>,
    /// Bake extent override in metres; `None` derives coverage from the DEM raster itself.
    pub sky_occlusion_half_extent_m: Option<f32>,
    /// Bake resolution override in texels; `None` derives 2.5-posting texels from the DEM.
    pub sky_occlusion_resolution: Option<u32>,
    pub valley_fog: Option<ValleyFogConfig>,
    /// High-altitude cloud/cirrus shell shared by the sky view, environment probes and the
    /// path tracer; absent means a clear sky.
    pub cloud: Option<CloudLayerConfig>,
    /// Local lights placed on the planet (see [`LightConfig`]); the sun is set by `sun_*`.
    pub lights: Vec<LightConfig>,
    pub patch_budget: Option<u16>,
    pub mesh_mib: Option<u32>,
    pub latitude: f64,
    pub longitude: f64,
    pub altitude_m: f64,
    /// When set, the camera sits this far above the stored surface (ground plus snow) below
    /// it, and `altitude_m` is replaced by that height at load.
    pub ground_clearance_m: Option<f64>,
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
    /// Output transform for captures and the interactive planet view.
    pub display: TerrainDisplay,
    /// `lighting::light_terms` bits left out of surface lighting, set by `--hide-light-terms`
    /// for component captures. Never read from a view file.
    #[serde(skip)]
    pub hidden_light_terms: u32,
    /// Redraw every requested shadow page every frame (`VirtualShadowConfig::cache` off), set by
    /// `--vsm-uncached`: what a continuously moving sun costs. Never read from a view file.
    #[serde(skip)]
    pub vsm_uncached: bool,
    /// `--vsm-pool`: side of the virtual shadow page pool in texels, for pool-pressure tests.
    /// Never read from a view file.
    #[serde(skip)]
    pub vsm_pool_size: Option<u32>,
    /// `--vsm-table`: the virtual shadow page-table budget in entries. Never read from a view file.
    #[serde(skip)]
    pub vsm_page_table_entries: Option<u32>,
    /// Snow surface forms for terrain whose pages carry none, set by `--snow-form` while the
    /// cook does not yet write them. Never read from a view file.
    #[serde(skip)]
    pub snow_form: Option<material::snow::SnowFormGpu>,
}

/// Scene-file mirror of `lighting::CloudLayer`; every field defaults to the cirrus-wisps
/// preset so a scene can say only `"cloud": {}` for a default wispy sky or override single
/// parameters. The conversion validates before GPU upload.
#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct CloudLayerConfig {
    pub altitude_m: f32,
    pub thickness_m: f32,
    pub optical_depth: f32,
    pub coverage: f32,
    pub scale_m: f32,
    pub wind_shear: [f32; 2],
    pub asymmetry: f32,
    pub albedo: [f32; 3],
    pub seed: u32,
}

impl Default for CloudLayerConfig {
    fn default() -> Self {
        let c = lighting::CloudLayer::cirrus_wisps();
        Self {
            altitude_m: c.altitude_m,
            thickness_m: c.thickness_m,
            optical_depth: c.optical_depth,
            coverage: c.coverage,
            scale_m: c.scale_m,
            wind_shear: c.wind_shear,
            asymmetry: c.asymmetry,
            albedo: c.albedo,
            seed: c.seed,
        }
    }
}

impl From<CloudLayerConfig> for lighting::CloudLayer {
    fn from(c: CloudLayerConfig) -> Self {
        lighting::CloudLayer {
            altitude_m: c.altitude_m,
            thickness_m: c.thickness_m,
            optical_depth: c.optical_depth,
            coverage: c.coverage,
            scale_m: c.scale_m,
            wind_shear: c.wind_shear,
            asymmetry: c.asymmetry,
            albedo: c.albedo,
            seed: c.seed,
        }
    }
}

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
pub enum LightKind {
    /// An emitting ball (radius 0 is a point), candela or lumens.
    Sphere,
    /// A sphere with a smooth cone about its direction, candela or lumens.
    Spot,
    /// A one-sided emitting rectangle, cd/m² or lumens.
    Rect,
}

/// A local light in a terrain view file, in the planet's own coordinates. It stands at a
/// latitude and longitude, `height_m` above the stored surface (ground plus snow) below it, or at
/// an absolute `altitude_m` above the planet's radius; the brightness is in physical units. The
/// aim (`heading_degrees` clockwise from north, `pitch_degrees` up from the horizon, as for the
/// camera) is the axis of a spot and the normal a rectangle emits toward; the rectangle's width
/// runs along the heading's right. Fields a kind does not use are rejected.
#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct LightConfig {
    pub kind: LightKind,
    pub latitude: f64,
    pub longitude: f64,
    pub height_m: Option<f64>,
    pub altitude_m: Option<f64>,
    /// Linear colour, scaled to luminance 1 at load.
    pub color: [f32; 3],
    /// Sphere and spot.
    pub radius_m: f64,
    pub candela: Option<f64>,
    /// Sphere (over the full sphere) and spot (over its smooth cone), and rectangle (over its face).
    pub lumens: Option<f64>,
    /// Rectangle.
    pub cd_per_m2: Option<f64>,
    /// Rectangle width and height.
    pub size_m: [f64; 2],
    pub heading_degrees: f64,
    pub pitch_degrees: f64,
    /// Spot: half-angle of full intensity and of zero intensity.
    pub inner_degrees: f64,
    pub outer_degrees: f64,
    /// Where the light ends; absent: where its peak illuminance falls to starlight.
    pub range_m: Option<f64>,
    /// Ask for shadows: perspective faces of virtual shadow maps, in the light's own space.
    pub shadows: bool,
}

impl Default for LightConfig {
    fn default() -> Self {
        Self {
            kind: LightKind::Sphere,
            latitude: 0.0,
            longitude: 0.0,
            height_m: None,
            altitude_m: None,
            color: [1.0; 3],
            radius_m: 0.0,
            candela: None,
            lumens: None,
            cd_per_m2: None,
            size_m: [0.0; 2],
            heading_degrees: 0.0,
            pitch_degrees: -90.0,
            inner_degrees: 20.0,
            outer_degrees: 35.0,
            range_m: None,
            shadows: false,
        }
    }
}

impl LightConfig {
    fn validate(&self) -> Result<(), String> {
        let positive = |name: &str, v: Option<f64>| v.map_or(Ok(()), |v| if v.is_finite() && v > 0.0 { Ok(()) } else { Err(format!("{name} must be positive")) });
        if !(-90.0..=90.0).contains(&self.latitude) || !(-180.0..=180.0).contains(&self.longitude) {
            return Err("latitude or longitude is out of range".into());
        }
        if self.height_m.is_some() == self.altitude_m.is_some() {
            return Err("give exactly one of height_m and altitude_m".into());
        }
        if self.height_m.is_some_and(|h| !h.is_finite()) || self.altitude_m.is_some_and(|h| !h.is_finite() || h <= 0.0) {
            return Err("height_m or altitude_m is not usable".into());
        }
        if !self.color.iter().all(|c| c.is_finite() && *c >= 0.0) || self.color.iter().all(|c| *c == 0.0) {
            return Err("color must be finite, not negative, and not black".into());
        }
        positive("range_m", self.range_m)?;
        positive("candela", self.candela)?;
        positive("lumens", self.lumens)?;
        positive("cd_per_m2", self.cd_per_m2)?;
        if !(self.radius_m.is_finite() && self.radius_m >= 0.0) {
            return Err("radius_m must not be negative".into());
        }
        let brightness = |a: Option<f64>, b: Option<f64>, names: &str| if a.is_some() != b.is_some() { Ok(()) } else { Err(format!("give exactly one of {names}")) };
        match self.kind {
            LightKind::Sphere | LightKind::Spot => {
                brightness(self.candela, self.lumens, "candela and lumens")?;
                if self.cd_per_m2.is_some() || self.size_m != [0.0; 2] {
                    return Err("cd_per_m2 and size_m are for rectangles".into());
                }
                if self.kind == LightKind::Spot && !(0.0 <= self.inner_degrees && self.inner_degrees <= self.outer_degrees && self.outer_degrees < 180.0) {
                    return Err("a spot needs 0 <= inner_degrees <= outer_degrees < 180".into());
                }
            }
            LightKind::Rect => {
                brightness(self.cd_per_m2, self.lumens, "cd_per_m2 and lumens")?;
                if self.candela.is_some() || self.radius_m != 0.0 {
                    return Err("candela and radius_m are for spheres and spots".into());
                }
                if !self.size_m.iter().all(|w| w.is_finite() && *w > 0.0) {
                    return Err("a rectangle needs size_m, both positive".into());
                }
            }
        }
        Ok(())
    }

    /// The light as `lighting` takes it in `space` (the planet's), standing at `position` with
    /// `local` turning the local frame (east, up, south) into the planet's axes.
    fn describe(&self, space: SpaceId, position: DVec3, local: DQuat) -> lighting::LightDesc {
        use lighting::{Intensity, Luminance};
        let (sh, ch) = self.heading_degrees.to_radians().sin_cos();
        let (sp, cp) = self.pitch_degrees.to_radians().sin_cos();
        // Local axes: X east, Y up, Z south, so heading 0 looks along −Z.
        let aim = DVec3::new(cp * sh, sp, -cp * ch);
        let shadows = self.shadows.then(lighting::LightShadows::default);
        let sphere = lighting::SphereLight {
            space,
            position,
            radius: self.radius_m,
            intensity: match (self.candela, self.lumens) {
                (Some(cd), _) => Intensity::Candela(cd),
                (_, lm) => Intensity::Lumens(lm.unwrap_or(0.0)),
            },
            color: self.color,
            range: self.range_m,
            shadows,
        };
        match self.kind {
            LightKind::Sphere => sphere.into(),
            LightKind::Spot => lighting::SpotLight {
                light: sphere,
                direction: local * aim,
                inner: self.inner_degrees.to_radians(),
                outer: self.outer_degrees.to_radians(),
            }
            .into(),
            LightKind::Rect => {
                let right = DVec3::new(ch, 0.0, sh);
                let up = aim.cross(right);
                lighting::RectLight {
                    space,
                    position,
                    rotation: local * DQuat::from_mat3(&DMat3::from_cols(right, up, aim)),
                    width: self.size_m[0],
                    height: self.size_m[1],
                    luminance: match (self.cd_per_m2, self.lumens) {
                        (Some(l), _) => Luminance::CdPerM2(l),
                        (_, lm) => Luminance::Lumens(lm.unwrap_or(0.0)),
                    },
                    color: self.color,
                    range: self.range_m,
                    shadows,
                }
                .into()
            }
        }
    }
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ValleyFogConfig {
    pub density: f32,
    pub top_altitude_m: f32,
    pub falloff_m: f32,
}

impl From<ValleyFogConfig> for lighting::FogLayer {
    fn from(fog: ValleyFogConfig) -> Self {
        lighting::FogLayer::water_droplets(fog.density, fog.top_altitude_m, fog.falloff_m)
    }
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AlpineRegion {
    latitude: f64,
    longitude: f64,
    pub radius_m: f32,
    pub pocket_depth_m: f32,
}

impl AlpineRegion {
    pub fn latitude(&self) -> f64 {
        self.latitude
    }

    pub fn longitude(&self) -> f64 {
        self.longitude
    }

    pub fn origin(self, radius: f64) -> DVec3 {
        let (s, c) = self.latitude.to_radians().sin_cos();
        let (sy, cx) = self.longitude.to_radians().sin_cos();
        DVec3::new(c * cx, c * sy, s) * radius
    }
}

impl Default for TerrainView {
    fn default() -> Self {
        Self {
            alpine: None,
            rock: None,
            matte_rock: false,
            wetness: 0.0,
            moss: 0.0,
            no_snow: false,
            sky_occlusion_dem: None,
            sky_occlusion_half_extent_m: None,
            sky_occlusion_resolution: None,
            valley_fog: None,
            cloud: None,
            lights: Vec::new(),
            patch_budget: None,
            mesh_mib: None,
            latitude: 46.5,
            longitude: 11.5,
            altitude_m: 25_000.0,
            ground_clearance_m: None,
            pitch_degrees: -78.0,
            heading_degrees: 0.0,
            vertical_fov_degrees: 55.0,
            sun_azimuth_degrees: (-0.64_f64).atan2(0.62).to_degrees().rem_euclid(360.0),
            sun_elevation_degrees: 0.46_f64.atan2(0.64_f64.hypot(0.62)).to_degrees(),
            sun_lux: 127_500.0,
            sun_color: [1.0, 1.0, 1.0],
            exposure_ev100: 14.0,
            display: TerrainDisplay::default(),
            hidden_light_terms: 0,
            vsm_uncached: false,
            vsm_pool_size: None,
            vsm_page_table_entries: None,
            snow_form: None,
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

    pub fn rock_descriptor(&self) -> Result<material::RockDescriptorGpu, String> {
        let mut desc = match self.rock.as_deref() {
            None => material::alpine_limestone_default(),
            Some(id) => material::rock_preset(id).ok_or_else(|| {
                format!(
                    "unknown rock preset '{id}'; expected one of: {}",
                    material::rock_preset_ids().join(", ")
                )
            })?,
        };
        desc.wetness = self.wetness;
        desc.moss = self.moss;
        if self.matte_rock {
            desc.base_color = [0.42, 0.42, 0.42];
            desc.secondary_color = [0.42, 0.42, 0.42];
            desc.oxide_color = [0.42, 0.42, 0.42];
            desc.light_color = [0.42, 0.42, 0.42];
            desc.debris_color = [0.42, 0.42, 0.42];
            desc.bedding_tone = 0.0;
            desc.weathering_strength = 0.0;
            desc.runoff_strength = 0.0;
            desc.fe_oxidation = 0.0;
            desc.grain_contrast = 0.0;
            desc.joint_darkening = 0.0;
        }
        Ok(desc.to_gpu())
    }

    pub fn validate(&self) -> Result<(), String> {
        self.rock_descriptor()?;
        let invalid = [
            ("rock", self.rock.is_none() || self.rock.is_some()),
            ("wetness", (0.0..=1.0).contains(&self.wetness)),
            ("moss", (0.0..=1.0).contains(&self.moss)),
            ("patch_budget", self.patch_budget.is_none_or(|count| count >= 6)),
            ("alpine", self.alpine.is_none_or(|r| {
                (-90.0..=90.0).contains(&r.latitude) && (-180.0..=180.0).contains(&r.longitude)
                    && r.radius_m.is_finite() && r.radius_m > 0.0
                    && r.pocket_depth_m.is_finite() && r.pocket_depth_m >= 0.0
            })),
            ("latitude", (-90.0..=90.0).contains(&self.latitude)),
            ("longitude", (-180.0..=180.0).contains(&self.longitude)),
            (
                "altitude_m",
                self.altitude_m.is_finite() && self.altitude_m > 0.0,
            ),
            ("ground_clearance_m", self.ground_clearance_m.is_none_or(|h| h.is_finite() && h > 0.0)),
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
        for (i, light) in self.lights.iter().enumerate() {
            light.validate().map_err(|why| format!("invalid light {i}: {why}"))?;
        }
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
    pub sky_occlusion: Option<terrain::SkyOcclusionMap>,
    pub diagnostic_levels: bool,
    pub settings: terrain::TerrainSettings,
    basis: DQuat,
    /// `view.lights` placed on the planet: position and local frame, in the planet's axes.
    placed_lights: Vec<(DVec3, DQuat)>,
}

impl PlanetScene {
    pub fn load(path: PathBuf, mut view: TerrainView, diagnostic_levels: bool, mesh_mib: Option<u32>) -> Result<Self, String> {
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
        if let Some(clearance) = view.ground_clearance_m {
            let ground = asset
                .surface_altitude(host.io.as_ref(), radial)
                .map_err(|err| format!("ground below the camera in {name}: {err}"))?;
            view.altitude_m = ground + clearance;
            println!("Camera ground: surface {ground:.3} m, camera {:.3} m ({clearance} m above)", view.altitude_m);
        }
        let east = DVec3::new(-slon, clon, 0.0);
        let basis = DQuat::from_mat3(&DMat3::from_cols(east, radial, east.cross(radial)));
        let mut placed_lights = Vec::new();
        for (i, light) in view.lights.iter().enumerate() {
            let (sa, ca) = light.latitude.to_radians().sin_cos();
            let (so, co) = light.longitude.to_radians().sin_cos();
            let up = DVec3::new(ca * co, ca * so, sa);
            let altitude = match (light.height_m, light.altitude_m) {
                (Some(height), _) => {
                    let ground = asset
                        .surface_altitude(host.io.as_ref(), up)
                        .map_err(|err| format!("ground below light {i} in {name}: {err}"))?;
                    ground + height
                }
                (_, altitude) => altitude.unwrap_or(0.0),
            };
            let east = DVec3::new(-so, co, 0.0);
            placed_lights.push((up * (asset.layout().radius() + altitude), DQuat::from_mat3(&DMat3::from_cols(east, up, east.cross(up)))));
        }
        let mut settings = terrain::TerrainSettings::default();
        if let Some(count) = view.patch_budget {
            let quads = u64::from(asset.layout().quads());
            settings.selection.draw.draws = u64::from(count);
            settings.selection.draw.triangles = 2 * quads * quads * u64::from(count);
            settings.selection.checks = 2 * usize::from(count);
            // Smaller grids need more sibling groups for the same area. Hold
            // the in-flight sample volume near the default 17×17 grid's.
            let points = asset.layout().patch_len();
            let groups = (settings.heights.in_flight * 17 * 17 / points)
                .clamp(settings.heights.in_flight, 32);
            settings.heights.in_flight = groups;
            settings.selection.requests = 8 * groups;
        }
        if let Some(mib) = mesh_mib.or(view.mesh_mib) {
            settings.mesh_bytes = u64::from(mib) << 20;
        }
        let sky_occlusion = match (&view.sky_occlusion_dem, view.alpine) {
            (Some(dem_path), Some(region)) if dem_path.exists() => {
                let cache_path = dem_path.with_extension("skyocc");
                match terrain::SkyOcclusionMap::load_or_bake_from_f32(
                    dem_path,
                    &cache_path,
                    region.latitude(),
                    region.longitude(),
                    asset.layout().radius(),
                    view.sky_occlusion_half_extent_m,
                    view.sky_occlusion_resolution,
                ) {
                    Ok(map) => Some(map),
                    Err(err) => {
                        eprintln!("warning: sky occlusion bake failed for {}: {err}", dem_path.display());
                        None
                    }
                }
            }
            _ => None,
        };
        Ok(Self {
            settings,
            name,
            source_path,
            asset,
            host,
            view,
            sky_occlusion,
            diagnostic_levels,
            basis,
            placed_lights,
        })
    }

    /// The view's local lights as `lighting` takes them, in the planet's `space`.
    pub fn local_lights(&self, space: SpaceId) -> Vec<lighting::LightDesc> {
        self.view.lights.iter().zip(&self.placed_lights).map(|(light, (position, local))| light.describe(space, *position, *local)).collect()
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
            // The sun's virtual shadow map, anchored to the camera's space (the planet).
            shadows: Some(lighting::LightShadows::default()),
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
        if self.view.alpine.is_some() {
            // Snow-covered alpine bowl reflects far more skylight than bare Earth soil (0.3),
            // feeding both the multiple-scattering LUT and the sky-view SH.
            medium.ground_albedo = glam::Vec3::new(0.68, 0.74, 0.84);
        }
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
