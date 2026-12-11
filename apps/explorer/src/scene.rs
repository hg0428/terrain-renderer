use std::path::Path;

use glam::Vec3;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    pub name: String,
    pub camera: CameraPreset,
    pub lighting: Lighting,
    pub objects: Vec<Object>,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraPreset {
    pub position: [f32; 3],
    pub target: [f32; 3],
    pub vertical_fov_degrees: f32,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lighting {
    pub sun_direction: [f32; 3],
    pub sun_radiance: [f32; 3],
    pub sky_zenith: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub sky_ground: [f32; 3],
    pub exposure: f32,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeshKind {
    Plane,
    Sphere,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Object {
    pub mesh: MeshKind,
    pub position: [f32; 3],
    pub scale: [f32; 3],
    pub material: Material,
    #[serde(default)]
    pub casts_shadow: bool,
    #[serde(default)]
    pub show_in_empty_scene: bool,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub base_color: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
}

impl Scene {
    pub fn load(path: Option<&Path>) -> Result<Self, String> {
        match path {
            Some(path) => {
                let text = std::fs::read_to_string(path)
                    .map_err(|err| format!("Read scene {}: {err}", path.display()))?;
                Self::parse(&text).map_err(|err| format!("Scene {}: {err}", path.display()))
            }
            None => Self::parse(include_str!("../scenes/material-sandbox.json")),
        }
    }

    fn parse(text: &str) -> Result<Self, String> {
        let mut scene: Self = serde_json::from_str(text).map_err(|err| err.to_string())?;
        let direction = Vec3::from(scene.camera.target) - Vec3::from(scene.camera.position);
        if direction.try_normalize().is_none() {
            return Err("camera position and target must be distinct finite points".into());
        }
        if !(1.0..179.0).contains(&scene.camera.vertical_fov_degrees) {
            return Err("camera field of view must be between 1 and 179 degrees".into());
        }
        scene.lighting.sun_direction = Vec3::from(scene.lighting.sun_direction)
            .try_normalize()
            .ok_or("sun_direction must be a finite, nonzero vector")?
            .to_array();
        let light_colors = [
            scene.lighting.sun_radiance,
            scene.lighting.sky_zenith,
            scene.lighting.sky_horizon,
            scene.lighting.sky_ground,
        ];
        if light_colors
            .iter()
            .flatten()
            .any(|v| !v.is_finite() || *v < 0.0)
            || !scene.lighting.exposure.is_finite()
            || scene.lighting.exposure <= 0.0
        {
            return Err("lighting colors must be nonnegative and exposure must be positive".into());
        }
        for (index, object) in scene.objects.iter().enumerate() {
            if object.position.iter().any(|v| !v.is_finite())
                || object.scale.iter().any(|v| !v.is_finite() || *v < 0.001)
            {
                return Err(format!(
                    "object {index} needs a finite position and scale of at least 0.001 on each axis"
                ));
            }
            let unit = 0.0..=1.0;
            let m = object.material;
            if !(unit.contains(&m.roughness)
                && unit.contains(&m.metallic)
                && m.base_color.iter().all(|value| unit.contains(value)))
            {
                return Err(format!(
                    "object {index} material values must be between 0 and 1"
                ));
            }
        }
        Ok(scene)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_has_a_white_floor_and_test_objects() {
        let scene = Scene::load(None).unwrap();
        let floor = &scene.objects[0];
        assert!(matches!(floor.mesh, MeshKind::Plane) && floor.show_in_empty_scene);
        assert_eq!(floor.material.base_color, [0.92; 3]);
        assert!(
            scene
                .objects
                .iter()
                .any(|object| object.material.metallic == 1.0)
        );
    }

    #[test]
    fn invalid_material_is_reported_with_its_object_index() {
        let invalid = include_str!("../scenes/material-sandbox.json")
            .replace(r#""roughness": 0.86"#, r#""roughness": 1.86"#);
        assert_eq!(
            Scene::parse(&invalid).err().unwrap(),
            "object 0 material values must be between 0 and 1"
        );
    }
}
