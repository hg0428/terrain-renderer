use glam::{DQuat, DVec3};

/// A conservative representation bound in the same coordinate space as the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sphere {
    center: DVec3,
    radius: f64,
}

impl Sphere {
    /// A finite center and a finite, nonnegative radius are required.
    pub fn new(center: DVec3, radius: f64) -> Option<Self> {
        (center.is_finite() && radius.is_finite() && radius >= 0.0)
            .then_some(Self { center, radius })
    }

    /// Center in view-independent coordinates, in metres.
    pub fn center(self) -> DVec3 {
        self.center
    }

    /// Radius in metres.
    pub fn radius(self) -> f64 {
        self.radius
    }
}

/// The perspective parameters must describe a finite, nondegenerate camera.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidView;

impl std::fmt::Display for InvalidView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LOD view requires a finite position, unit rotation, nonzero viewport, FOV in (0, π), and a positive near plane")
    }
}

impl std::error::Error for InvalidView {}

/// Perspective view with an infinite far plane. The camera looks down local −Z.
#[derive(Clone, Copy, Debug)]
pub struct PerspectiveView {
    position: DVec3,
    world_to_camera: DQuat,
    near: f64,
    tan_half_x: f64,
    tan_half_y: f64,
    side_normal_x: f64,
    side_normal_y: f64,
    focal_pixels: f64,
}

impl PerspectiveView {
    /// Construct a view from its camera pose, vertical FOV (radians), render size, and near
    /// plane (metres). Work with positions from a common space, including large world offsets.
    pub fn new(
        position: DVec3,
        rotation: DQuat,
        vertical_fov: f64,
        size: (u32, u32),
        near: f64,
    ) -> Result<Self, InvalidView> {
        if !position.is_finite()
            || !rotation.is_normalized()
            || !(0.0 < vertical_fov && vertical_fov < std::f64::consts::PI)
            || size.0 == 0
            || size.1 == 0
            || !near.is_finite()
            || near <= 0.0
        {
            return Err(InvalidView);
        }
        let tan_half_y = (vertical_fov * 0.5).tan();
        let tan_half_x = tan_half_y * f64::from(size.0) / f64::from(size.1);
        let focal_pixels = f64::from(size.1) * 0.5 / tan_half_y;
        if !focal_pixels.is_finite() || tan_half_x == 0.0 {
            return Err(InvalidView);
        }
        Ok(Self {
            position,
            world_to_camera: rotation.conjugate(),
            near,
            tan_half_x,
            tan_half_y,
            side_normal_x: tan_half_x.hypot(1.0),
            side_normal_y: tan_half_y.hypot(1.0),
            focal_pixels,
        })
    }

    /// Pixels per metre at the nearest depth of a visible sphere, clamped to the near plane.
    /// `None` means the sphere is outside the frustum. A partially visible sphere still counts.
    /// Multiplying by its geometric deviation gives the screen-space LOD metric.
    pub fn pixel_scale(self, bounds: Sphere) -> Option<f64> {
        let center = self.world_to_camera * (bounds.center - self.position);
        let depth = -center.z;
        let r = bounds.radius;
        if depth + r < self.near
            || center.x.abs() - depth * self.tan_half_x > r * self.side_normal_x
            || center.y.abs() - depth * self.tan_half_y > r * self.side_normal_y
        {
            return None;
        }
        Some(self.focal_pixels / (depth - r).max(self.near))
    }
}

/// The maximum screen-space error across views where the bound is visible. A distant
/// view cannot suppress refinement needed by a closer view. `None` means no view sees it.
pub fn max_projected_error(
    views: &[PerspectiveView],
    bounds: Sphere,
    deviation_metres: f64,
) -> Option<f64> {
    views
        .iter()
        .filter_map(|view| view.pixel_scale(bounds))
        .reduce(f64::max)
        .map(|scale| scale * deviation_metres)
}
