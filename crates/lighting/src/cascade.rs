//! Cascaded shadow maps for directional lights, built in render space.
//!
//! The method is Bevy's (`bevy_light/src/cascade.rs`, v0.20.1, MIT OR Apache-2.0; after the
//! NVIDIA cascaded shadow maps paper): split the view distance geometrically, bound each slice
//! of the view frustum with a sphere-sized square in light space, and snap the square to whole
//! shadow-map texels so shadows don't shimmer as the camera moves.
//!
//! What changes here: render space has the camera at the origin (decision 0004), so a grid
//! snapped in render space would move with the camera. The grid is fixed instead to an
//! **anchor**: the origin of a space at rest with the shadow receivers (by default the camera's
//! own space; a light can name the planet it shades). Only the camera's position *within one
//! texel* of that grid matters, and it is computed exactly (`fmod` is exact, and the light-space
//! dot product is compensated), so a point at rest keeps its place inside its texel however the
//! camera moves and however far the anchor is from the world origin.
//!
//! Why not the world origin: f64 positions 30 AU out are about 1 mm apart, and the nearest
//! cascade's texels are a few millimetres, so a grid anchored there shimmers by a fifth of a
//! texel (measured while building this).

use glam::{DMat4, DQuat, DVec3, DVec4, Mat4};
use render_core::{Projection, ViewInfo};

/// At most this many cascades per light and view.
pub const MAX_CASCADES: usize = 4;

/// How a light's shadow cascades cover a view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CascadeConfig {
    /// Number of cascades, 1 to [`MAX_CASCADES`].
    pub count: u32,
    /// Distance where shadows start (metres along the view direction).
    pub near: f64,
    /// Far bound of the first cascade. Later bounds grow geometrically to `max_distance`.
    pub first_far: f64,
    /// Far bound of the last cascade: no shadows beyond it from this light's maps.
    pub max_distance: f64,
    /// How much of each cascade overlaps the previous one, for blending (0 to 1).
    pub overlap: f64,
    /// Shadow map size in texels per side (a power of two).
    pub map_size: u32,
    /// How far toward the light, beyond the view slice, casters are kept (metres). Mountains
    /// that shade a valley must be inside it.
    pub caster_reach: f64,
    /// The space whose origin fixes the snap grid: one at rest with the receivers (a planet's
    /// space for terrain). `None`: the camera's space.
    pub anchor: Option<render_core::SpaceId>,
}

impl Default for CascadeConfig {
    /// Bevy's defaults (4 cascades, 0.1 m to 1 km, first at 5 m, 20 % overlap), 2048² maps and
    /// casters up to 2 km toward the light.
    fn default() -> Self {
        CascadeConfig { count: 4, near: 0.1, first_far: 5.0, max_distance: 1000.0, overlap: 0.2, map_size: 2048, caster_reach: 2000.0, anchor: None }
    }
}

impl CascadeConfig {
    /// The far bound of each cascade.
    pub fn far_bounds(&self) -> [f64; MAX_CASCADES] {
        let n = self.count.clamp(1, MAX_CASCADES as u32) as usize;
        let mut out = [self.max_distance; MAX_CASCADES];
        if n > 1 {
            let base = (self.max_distance / self.first_far).powf(1.0 / (n - 1) as f64);
            for (i, b) in out.iter_mut().enumerate().take(n) {
                *b = self.first_far * base.powi(i as i32);
            }
        }
        out
    }
}

/// One cascade of one light for one view.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Cascade {
    /// Render space → the cascade's clip space (orthographic, reversed-Z: 1 nearest the light).
    pub clip_from_render: Mat4,
    /// Shadow-map texel size, metres.
    pub texel_size: f32,
    /// View distances the cascade covers (its near bound includes the overlap).
    pub near: f32,
    /// See `near`.
    pub far: f32,
    /// Metres along the light direction spanned by clip z from 0 to 1 (converts depth biases).
    pub depth_range: f32,
}

/// The cascades of one light for one view.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Cascades {
    /// The first `count` are valid.
    pub cascades: [Cascade; MAX_CASCADES],
    /// How many.
    pub count: u32,
}

/// The rotation from render axes to the light's axes: the light looks down its −z, toward the
/// scene; +z points at the light. The up hint is world +z, or +x when the light is near the pole,
/// so the basis turns smoothly as the light moves.
pub fn light_from_render(toward_light: DVec3) -> DQuat {
    let z = toward_light.normalize();
    let hint = if z.z.abs() < 0.99 { DVec3::Z } else { DVec3::X };
    let x = hint.cross(z).normalize();
    let y = z.cross(x);
    // Columns x, y, z are the light's axes in render space; the inverse maps render to light.
    DQuat::from_mat3(&glam::DMat3::from_cols(x, y, z)).inverse()
}

/// Builds `config`'s cascades for `view`.
///
/// `toward_light` is the unit direction to the light in render axes; `camera_from_anchor` is
/// the camera's position relative to the anchor's origin, in render axes (f64): the snap grid
/// is fixed to the anchor. `None` for projections other than perspective (none exist yet).
pub fn build(config: &CascadeConfig, view: &ViewInfo, toward_light: DVec3, camera_from_anchor: DVec3) -> Option<Cascades> {
    let Projection::Perspective { fov_y, .. } = view.camera.projection else { return None };
    let tan_y = (fov_y as f64 * 0.5).tan();
    let tan_x = tan_y * view.size.0 as f64 / view.size.1.max(1) as f64;
    let light = light_from_render(toward_light);
    let camera_rotation = view.rotation; // camera axes → render axes
    let light_axes = glam::DMat3::from_quat(light);
    // The camera's light-space x and y relative to the anchor, as unevaluated sums (hi + lo).
    let camera_light = [dot2(light_axes.row(0), camera_from_anchor), dot2(light_axes.row(1), camera_from_anchor)];

    let n = config.count.clamp(1, MAX_CASCADES as u32) as usize;
    let fars = config.far_bounds();
    let mut out = Cascades { count: n as u32, ..Default::default() };
    for i in 0..n {
        let far = fars[i];
        let near = if i == 0 { config.near } else { fars[i - 1] * (1.0 - config.overlap) };
        // Slice corners in view space (looking down −z), near then far.
        let corners_view: [DVec3; 8] = {
            let c = |d: f64, sx: f64, sy: f64| DVec3::new(sx * d * tan_x, sy * d * tan_y, -d);
            [c(near, 1.0, -1.0), c(near, 1.0, 1.0), c(near, -1.0, 1.0), c(near, -1.0, -1.0), c(far, 1.0, -1.0), c(far, 1.0, 1.0), c(far, -1.0, 1.0), c(far, -1.0, -1.0)]
        };
        // The square's side: the larger of the slice's body diagonal and far-plane diagonal,
        // from view-space corners, so it is the same every frame for a given configuration.
        let diameter = (corners_view[0] - corners_view[6]).length().max((corners_view[4] - corners_view[6]).length());
        let texel = diameter / config.map_size as f64;

        let (mut min, mut max) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
        for c in corners_view {
            let p = light * (camera_rotation * c);
            min = min.min(p);
            max = max.max(p);
        }
        // Snap the square's centre to the anchor's grid, relative to the camera. With the camera
        // at q·t + f on the grid (0 <= f < t), the snapped centre is floor((c + f) / t)·t − f:
        // only f, the camera's place within a texel, is needed, and it is computed exactly.
        let centre = 0.5 * (min + max);
        let snap = |rel: f64, (hi, lo): (f64, f64)| {
            let f = (hi % texel + lo).rem_euclid(texel);
            ((rel + f) / texel).floor() * texel - f
        };
        let cx = snap(centre.x, camera_light[0]);
        let cy = snap(centre.y, camera_light[1]);
        let near_z = max.z + config.caster_reach; // toward the light
        let far_z = min.z;

        // clip = ortho · translate(−centre) · light, with reversed-Z (near_z → 1, far_z → 0).
        let ortho = DMat4::from_cols(
            DVec4::new(2.0 / diameter, 0.0, 0.0, 0.0),
            DVec4::new(0.0, 2.0 / diameter, 0.0, 0.0),
            DVec4::new(0.0, 0.0, 1.0 / (near_z - far_z), 0.0),
            DVec4::new(-2.0 * cx / diameter, -2.0 * cy / diameter, -far_z / (near_z - far_z), 1.0),
        );
        let clip_from_render = ortho * DMat4::from_quat(light);
        out.cascades[i] = Cascade {
            clip_from_render: clip_from_render.as_mat4(),
            texel_size: texel as f32,
            near: near as f32,
            far: far as f32,
            depth_range: (near_z - far_z) as f32,
        };
    }
    Some(out)
}

/// `a · b` as an unevaluated sum `hi + lo` about twice as accurate as f64 (Ogita, Rump and
/// Oishi's Dot2, with fused multiply-add products).
fn dot2(a: DVec3, b: DVec3) -> (f64, f64) {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for (x, y) in [(a.x, b.x), (a.y, b.y), (a.z, b.z)] {
        let p = x * y;
        let pe = x.mul_add(y, -p); // exact error of the product
        let t = s + p;
        let z = t - s;
        let se = (s - (t - z)) + (p - z); // exact error of the sum
        s = t;
        c += pe + se;
    }
    (s, c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Mat4, Vec4};
    use render_core::{Camera, Placement, SpaceId, ViewId, Viewport};

    fn view(rotation: DQuat) -> ViewInfo {
        let camera = Camera {
            placement: Placement { space: SpaceId::INVALID, position: DVec3::ZERO, rotation },
            projection: Projection::Perspective { fov_y: 1.0, near: 0.1 },
            ev100: 0.0,
        };
        let size = (1920, 1080);
        let projection = camera.projection.matrix(size.0 as f32 / size.1 as f32);
        let view = Mat4::from_quat(rotation.conjugate().as_quat());
        ViewInfo {
            id: ViewId::INVALID,
            index: 0,
            camera,
            pre_exposure: 1.0,
            previous_pre_exposure: 1.0,
            root: SpaceId::INVALID,
            rotation,
            view,
            projection,
            view_projection: projection * view,
            previous_clip_from_render: None,
            reproject_clip_from_render: None,
            camera_in_root: DVec3::ZERO,
            size,
            render_size: size,
            viewport: Viewport::full(size),
            target_size: size,
            target: 0,
            format: render_core::gpu::Format::Rgba8Unorm,
            layers: !0,
            temporal_index: 0,
            jitter: [0.0; 2],
            previous_jitter: [0.0; 2],
        }
    }

    /// Where a render-space point lands in a cascade's map, in texels.
    fn texel(c: &Cascade, size: u32, r: DVec3) -> (f64, f64, f32) {
        let p: Vec4 = c.clip_from_render * r.as_vec3().extend(1.0);
        ((p.x as f64 * 0.5 + 0.5) * size as f64, (p.y as f64 * 0.5 + 0.5) * size as f64, p.z)
    }

    #[test]
    fn slices_fit_and_bounds_grow_geometrically() {
        let cfg = CascadeConfig::default();
        let b = cfg.far_bounds();
        assert!((b[0] - 5.0).abs() < 1e-9 && (b[3] - 1000.0).abs() < 1e-9);
        assert!((b[1] / b[0] - b[2] / b[1]).abs() < 1e-9);
        let rot = DQuat::from_rotation_y(0.4) * DQuat::from_rotation_x(-0.2);
        let v = view(rot);
        let toward = DVec3::new(0.3, -0.5, 0.8).normalize();
        let cs = build(&cfg, &v, toward, DVec3::new(1234.5, -77.25, 9.0)).unwrap();
        let tan_y = 0.5f64.tan();
        let tan_x = tan_y * 1920.0 / 1080.0;
        for c in &cs.cascades[..cs.count as usize] {
            for d in [c.near as f64, c.far as f64] {
                for (sx, sy) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
                    let r = rot * DVec3::new(sx * d * tan_x, sy * d * tan_y, -d);
                    let p = c.clip_from_render * r.as_vec3().extend(1.0);
                    assert!(p.x.abs() <= 1.0 + 1e-4 && p.y.abs() <= 1.0 + 1e-4, "corner outside the map: {p}");
                    assert!(p.z >= -1e-6 && p.z <= 1.0, "corner outside the depth range: {p}");
                }
            }
        }
    }

    /// A point at rest keeps its place inside its texel as the camera moves by odd amounts:
    /// no shimmering. At the anchor, on a planet's surface from its centre, and a million
    /// kilometres from the anchor.
    #[test]
    fn snapping_is_stable_as_the_camera_moves_even_far_from_the_anchor() {
        let cfg = CascadeConfig::default();
        let v = view(DQuat::from_rotation_x(-0.3));
        let toward = DVec3::new(-0.2, 0.4, 0.9).normalize();
        for origin in [DVec3::ZERO, DVec3::new(6.371e6, -2.0e5, 3.3e4), DVec3::new(1.0e9, 3.0e8, -2.0e8)] {
            let point = origin + DVec3::new(3.3, -1.7, -12.0);
            let mut first: Option<[(f64, f64); MAX_CASCADES]> = None;
            for step in 0..12 {
                let camera = origin + DVec3::new(0.37, -0.113, 0.071) * step as f64;
                let cs = build(&cfg, &v, toward, camera).unwrap();
                let mut frac = [(0.0, 0.0); MAX_CASCADES];
                for (k, c) in cs.cascades.iter().enumerate().take(2) {
                    let (x, y, _) = texel(c, cfg.map_size, point - camera);
                    frac[k] = (x.rem_euclid(1.0), y.rem_euclid(1.0));
                }
                match first {
                    None => first = Some(frac),
                    Some(f) => {
                        for k in 0..2 {
                            let dx = (frac[k].0 - f[k].0).abs().min(1.0 - (frac[k].0 - f[k].0).abs());
                            let dy = (frac[k].1 - f[k].1).abs().min(1.0 - (frac[k].1 - f[k].1).abs());
                            // f32 matrices on positions a few metres from the camera.
                            assert!(dx < 2e-3 && dy < 2e-3, "cascade {k} at {origin}: moved {dx}, {dy} texels within a texel");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_light_basis_is_orthonormal_and_points_at_the_light() {
        for toward in [DVec3::Z, DVec3::new(0.0, 0.0, -1.0), DVec3::new(1.0, 2.0, 3.0).normalize(), DVec3::X] {
            let l = light_from_render(toward);
            assert!((l * toward - DVec3::Z).length() < 1e-12);
            let m = Mat4::from_quat(l.as_quat());
            assert!((m.determinant() - 1.0).abs() < 1e-5);
        }
    }
}
