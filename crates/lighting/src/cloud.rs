//! General parameterized high-altitude spherical cloud/cirrus shell (`lighting::cloud`).
//!
//! Shared by the real-time sky pass (`sky`) and the reference path tracer (`trace`) so both
//! evaluate the exact same cloud geometry, noise filaments, and scattering transport.

use bytemuck::{Pod, Zeroable};

/// The WESL module `lighting::cloud` (high-altitude parameterized cloud/cirrus shell).
pub const CLOUD_WGSL: &str = include_str!("cloud.wesl");

/// Parameterized high-altitude spherical cloud shell above a planet's surface.
///
/// When `optical_depth <= 0.0` (the [`Default`] from [`CloudLayer::none`]), GPU evaluation is
/// an exact no-op (`luminance = 0`, `transmittance = 1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloudLayer {
    /// Shell altitude above the planet's `bottom_radius` in metres (e.g. `10_500.0`).
    pub altitude_m: f32,
    /// Geometric shell thickness in metres (e.g. `1_200.0`).
    pub thickness_m: f32,
    /// Peak vertical optical depth. Values `<= 0.0` disable the layer as an exact no-op.
    pub optical_depth: f32,
    /// Fraction of the sky dome covered by cloud wisps, in `[0.0, 1.0]`.
    pub coverage: f32,
    /// Horizontal macro filament wavelength in metres (e.g. `16_000.0`).
    pub scale_m: f32,
    /// Horizontal wind-stretch direction and anisotropy (e.g. `[0.88, 0.32]`).
    pub wind_shear: [f32; 2],
    /// Henyey-Greenstein forward-scattering asymmetry `g` in `[-0.95, 0.95]`.
    pub asymmetry: f32,
    /// Single-scattering albedo RGB in linear space (e.g. `[0.98, 0.98, 0.99]` for ice cirrus).
    pub albedo: [f32; 3],
    /// Deterministic pattern seed.
    pub seed: u32,
}

impl Default for CloudLayer {
    fn default() -> Self {
        Self::none()
    }
}

impl CloudLayer {
    /// Disabled cloud layer (`optical_depth: 0.0`, exact no-op).
    pub const fn none() -> Self {
        Self {
            altitude_m: 10_500.0,
            thickness_m: 1_200.0,
            optical_depth: 0.0,
            coverage: 0.0,
            scale_m: 16_000.0,
            wind_shear: [1.0, 0.0],
            asymmetry: 0.72,
            albedo: [0.98, 0.98, 0.99],
            seed: 0,
        }
    }

    /// Subtle high-altitude ice cirrus wisps (*cirrus fibratus* / mare's tails).
    pub const fn cirrus_wisps() -> Self {
        Self {
            altitude_m: 10_500.0,
            thickness_m: 1_200.0,
            optical_depth: 0.14,
            coverage: 0.36,
            scale_m: 16_000.0,
            wind_shear: [0.88, 0.32],
            asymmetry: 0.72,
            albedo: [0.98, 0.98, 0.99],
            seed: 0x51a7_3c29,
        }
    }

    /// Validates parameter ranges before GPU upload.
    pub fn validate(&self) -> Result<(), String> {
        if !self.altitude_m.is_finite() || self.altitude_m < 0.0 {
            return Err(format!(
                "altitude_m must be finite and >= 0, got {}",
                self.altitude_m
            ));
        }
        if !self.thickness_m.is_finite() || self.thickness_m < 0.0 {
            return Err(format!(
                "thickness_m must be finite and >= 0, got {}",
                self.thickness_m
            ));
        }
        if !self.optical_depth.is_finite() || self.optical_depth < 0.0 {
            return Err(format!(
                "optical_depth must be finite and >= 0, got {}",
                self.optical_depth
            ));
        }
        if !self.coverage.is_finite() || !(0.0..=1.0).contains(&self.coverage) {
            return Err(format!(
                "coverage must be finite and in 0.0..=1.0, got {}",
                self.coverage
            ));
        }
        if !self.scale_m.is_finite() || self.scale_m < 0.0 {
            return Err(format!(
                "scale_m must be finite and >= 0, got {}",
                self.scale_m
            ));
        }
        if !self.wind_shear[0].is_finite() || !self.wind_shear[1].is_finite() {
            return Err(format!(
                "wind_shear must be finite, got {:?}",
                self.wind_shear
            ));
        }
        if !self.asymmetry.is_finite() || !(-0.95..=0.95).contains(&self.asymmetry) {
            return Err(format!(
                "asymmetry must be finite and in -0.95..=0.95, got {}",
                self.asymmetry
            ));
        }
        for (i, c) in self.albedo.iter().enumerate() {
            if !c.is_finite() || !(0.0..=1.0).contains(c) {
                return Err(format!(
                    "albedo[{i}] must be finite and in 0.0..=1.0, got {c}"
                ));
            }
        }
        if self.optical_depth > 0.0 {
            if self.thickness_m <= 0.0 {
                return Err(format!(
                    "thickness_m must be > 0 when optical_depth > 0, got {}",
                    self.thickness_m
                ));
            }
            if self.scale_m <= 0.0 {
                return Err(format!(
                    "scale_m must be > 0 when optical_depth > 0, got {}",
                    self.scale_m
                ));
            }
        }
        Ok(())
    }

    /// Packs this cloud layer into its 48-byte GPU representation matching `CloudLayerGpu` in
    /// `cloud.wesl`.
    pub fn to_gpu(&self) -> CloudLayerGpu {
        let optical_depth = if self.optical_depth.is_finite() && self.optical_depth > 0.0 {
            self.optical_depth
        } else {
            0.0
        };
        let coverage = if self.coverage.is_finite() {
            self.coverage.clamp(0.0, 1.0)
        } else {
            0.0
        };
        CloudLayerGpu {
            altitude_m: if self.altitude_m.is_finite() {
                self.altitude_m.max(0.0)
            } else {
                0.0
            },
            thickness_m: if self.thickness_m.is_finite() {
                self.thickness_m.max(1.0)
            } else {
                1.0
            },
            optical_depth,
            coverage,
            scale_m: if self.scale_m.is_finite() {
                self.scale_m.max(1.0)
            } else {
                1.0
            },
            wind_shear_x: if self.wind_shear[0].is_finite() {
                self.wind_shear[0]
            } else {
                0.0
            },
            wind_shear_y: if self.wind_shear[1].is_finite() {
                self.wind_shear[1]
            } else {
                0.0
            },
            asymmetry: if self.asymmetry.is_finite() {
                self.asymmetry.clamp(-0.95, 0.95)
            } else {
                0.0
            },
            albedo_r: if self.albedo[0].is_finite() {
                self.albedo[0].clamp(0.0, 1.0)
            } else {
                0.0
            },
            albedo_g: if self.albedo[1].is_finite() {
                self.albedo[1].clamp(0.0, 1.0)
            } else {
                0.0
            },
            albedo_b: if self.albedo[2].is_finite() {
                self.albedo[2].clamp(0.0, 1.0)
            } else {
                0.0
            },
            seed: self.seed,
        }
    }
}

/// 48-byte GPU layout of [`CloudLayer`], matching `CloudLayerGpu` in `cloud.wesl` byte-for-byte
/// (three 16-byte rows, no implicit padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CloudLayerGpu {
    /// Shell altitude above planet `bottom_radius`, metres.
    pub altitude_m: f32,
    /// Geometric shell thickness, metres.
    pub thickness_m: f32,
    /// Peak vertical optical depth (`<= 0.0` disables the layer).
    pub optical_depth: f32,
    /// Fraction of the sky dome with visible cloud wisps, `[0, 1]`.
    pub coverage: f32,
    /// Horizontal macro filament wavelength, metres.
    pub scale_m: f32,
    /// Horizontal wind-shear X component.
    pub wind_shear_x: f32,
    /// Horizontal wind-shear Y component.
    pub wind_shear_y: f32,
    /// Henyey-Greenstein forward-scattering asymmetry `g` in `[-0.95, 0.95]`.
    pub asymmetry: f32,
    /// Single-scattering albedo red channel.
    pub albedo_r: f32,
    /// Single-scattering albedo green channel.
    pub albedo_g: f32,
    /// Single-scattering albedo blue channel.
    pub albedo_b: f32,
    /// Deterministic pattern seed.
    pub seed: u32,
}

const _: () = assert!(size_of::<CloudLayerGpu>() == 48);

#[cfg(test)]
mod tests {
    use super::*;

    // Guards the 48-byte GPU layout and ensures CloudLayer::none() produces an exact no-op payload.
    #[test]
    fn cloud_layer_layout_and_defaults() {
        assert_eq!(size_of::<CloudLayerGpu>(), 48);
        let none = CloudLayer::default();
        assert_eq!(none, CloudLayer::none());
        assert!(none.validate().is_ok());
        assert_eq!(none.to_gpu().optical_depth, 0.0);

        let cirrus = CloudLayer::cirrus_wisps();
        assert!(cirrus.validate().is_ok());
        let gpu = cirrus.to_gpu();
        assert_eq!(gpu.altitude_m, 10_500.0);
        assert_eq!(gpu.optical_depth, 0.14);
        assert_eq!(gpu.coverage, 0.36);
        assert_eq!(gpu.seed, 0x51a7_3c29);
    }

    // Guards CloudLayer::validate against NaN/out-of-range parameters that would poison GPU shading.
    #[test]
    fn cloud_layer_validation_rejects_bad_values() {
        let mut c = CloudLayer::cirrus_wisps();
        c.optical_depth = -0.1;
        assert!(c.validate().is_err());

        let mut c = CloudLayer::cirrus_wisps();
        c.coverage = 1.2;
        assert!(c.validate().is_err());

        let mut c = CloudLayer::cirrus_wisps();
        c.asymmetry = 0.99;
        assert!(c.validate().is_err());

        let mut c = CloudLayer::cirrus_wisps();
        c.scale_m = 0.0;
        assert!(c.validate().is_err());

        let mut c = CloudLayer::cirrus_wisps();
        c.albedo[1] = f32::NAN;
        assert!(c.validate().is_err());
    }
}
