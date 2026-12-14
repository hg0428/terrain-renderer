//! Physical samples at the shared, body-fixed terrain grid points.
//! The runtime layout can change independently of these producer inputs.

use crate::Layout;

/// Snow column measured along the outward body radius. A bare point uses
/// [`SnowState::BARE`]. Producers convert mass per area to depth before baking.
#[derive(Debug, Default, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct SnowState {
    /// Settled depth above ground in metres.
    pub depth_m: f32,
    /// Bulk mass density in kg/m³.
    pub density_kg_m3: f32,
    /// Effective optical grain radius in metres.
    pub grain_radius_m: f32,
    /// Fraction of the snow surface covered by crust, in [0, 1].
    pub crust: f32,
}

impl SnowState {
    /// No snow or residual optical state.
    pub const BARE: Self = Self {
        depth_m: 0.0,
        density_kg_m3: 0.0,
        grain_radius_m: 0.0,
        crust: 0.0,
    };

    /// Whether the column has a consistent physical state.
    pub fn is_valid(self) -> bool {
        self == Self::BARE
            || (self.depth_m.is_finite()
                && self.depth_m > 0.0
                && self.density_kg_m3.is_finite()
                && self.density_kg_m3 > 0.0
                && self.grain_radius_m.is_finite()
                && self.grain_radius_m > 0.0
                && (0.0..=1.0).contains(&self.crust))
    }
}

/// A single grid point before filtering or level blending.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainSurface {
    /// Bare elevation relative to the body's reference radius, in metres.
    pub ground_m: f32,
    /// Snow above this ground sample.
    pub snow: SnowState,
}

impl TerrainSurface {
    /// An exposed point, including an elevation-only asset sample.
    pub fn bare(ground_m: f32) -> Self {
        Self {
            ground_m,
            snow: SnowState::BARE,
        }
    }

    /// The elevation seen by geometry, shadows and terrain queries.
    pub fn height_m(self) -> f64 {
        f64::from(self.ground_m) + f64::from(self.snow.depth_m)
    }

    /// Cartesian position along a body-local unit direction, in metres.
    pub fn position(self, layout: Layout, direction: glam::DVec3) -> glam::DVec3 {
        direction * (layout.radius() + self.height_m())
    }

    /// Reject invalid ground even if snow would bring it above the body's centre.
    pub fn is_valid(self, layout: Layout) -> bool {
        self.snow.is_valid()
            && self.ground_m.is_finite()
            && layout.radius() + f64::from(self.ground_m) > 0.0
            && (layout.radius() + self.height_m()).is_finite()
    }
}
