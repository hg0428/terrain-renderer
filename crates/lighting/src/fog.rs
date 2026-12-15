//! Fog layer medium (`lighting::fog`): a height-only scattering medium both the sky composite and
//! the reference path tracer evaluate (foundations §6, "Media are described once").
//!
//! The descriptor is the medium: extinction as a function of altitude, single-scattering albedo
//! and phase function. The WESL module `lighting::fog` holds the function of position and the
//! closed forms its declared class (height only) allows; consumers add transport, not a second
//! description.

use bytemuck::{Pod, Zeroable};

/// The WESL module `lighting::fog` (the medium as pure functions).
pub const FOG_WGSL: &str = include_str!("fog.wesl");

/// A fog layer: extinction falls off logistically with altitude above the planet's bottom radius.
///
/// `extinction <= 0.0` is an exact no-op everywhere. The medium fills the planet's bottom up to
/// the layer: it is cut by whatever surface the consumer renders, not by this descriptor, and it
/// does not vary horizontally (that variation is world data, not yet provided).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FogLayer {
    /// Peak extinction coefficient in m⁻¹ (visibility is about 3.9 / extinction). `<= 0` disables.
    pub extinction: f32,
    /// Altitude above `bottom_radius`, in metres, where the extinction is half its peak.
    pub top_altitude_m: f32,
    /// Distance in metres from the top over which the extinction runs from 3 % of its peak
    /// (above) to 97 % (below). The profile is cut off at 2.5 falloffs above the top.
    pub falloff_m: f32,
    /// Single-scattering albedo per channel, in `[0, 1]`.
    pub albedo: [f32; 3],
    /// Weight of the forward Henyey-Greenstein lobe; the back lobe has `1 - forward_weight`.
    pub forward_weight: f32,
    /// Asymmetry of the forward lobe, in `[-0.95, 0.99]`.
    pub g_forward: f32,
    /// Asymmetry of the back lobe, in `[-0.99, 0.95]`.
    pub g_back: f32,
}

impl Default for FogLayer {
    fn default() -> Self {
        Self::none()
    }
}

impl FogLayer {
    /// No fog.
    pub const fn none() -> Self {
        Self::water_droplets(0.0, 0.0, 1.0)
    }

    /// A layer of liquid-water droplets of effective radius 10 µm (radiation and advection fog
    /// are 5 to 15 µm). At that size the size parameter is about 110 at visible wavelengths, so
    /// scattering is independent of wavelength and water does not absorb: albedo 1. The phase is
    /// two Henyey-Greenstein lobes fitted to the Mie phase function of a gamma distribution of
    /// droplets (effective variance 0.1) at 550 nm, with the mean cosine fixed to the Mie value
    /// (0.864): see the test `phase_lobes_follow_the_mie_phase_of_ten_micron_droplets`.
    /// One Henyey-Greenstein lobe of that mean cosine has a twentieth of the Mie backscatter.
    pub const fn water_droplets(extinction: f32, top_altitude_m: f32, falloff_m: f32) -> Self {
        Self {
            extinction,
            top_altitude_m,
            falloff_m,
            albedo: [1.0; 3],
            forward_weight: 0.96,
            g_forward: 0.93,
            g_back: -0.73,
        }
    }

    /// Mean cosine of the phase function.
    pub fn asymmetry(&self) -> f32 {
        self.forward_weight * self.g_forward + (1.0 - self.forward_weight) * self.g_back
    }

    /// Validates parameter ranges before GPU upload.
    pub fn validate(&self) -> Result<(), String> {
        if !self.extinction.is_finite() || self.extinction < 0.0 {
            return Err(format!("extinction must be finite and >= 0, got {}", self.extinction));
        }
        if !self.top_altitude_m.is_finite() {
            return Err(format!("top_altitude_m must be finite, got {}", self.top_altitude_m));
        }
        if !self.falloff_m.is_finite() || self.falloff_m <= 0.0 {
            return Err(format!("falloff_m must be finite and > 0, got {}", self.falloff_m));
        }
        if !self.forward_weight.is_finite() || !(0.0..=1.0).contains(&self.forward_weight) {
            return Err(format!("forward_weight must be in 0..=1, got {}", self.forward_weight));
        }
        if !self.g_forward.is_finite() || !(-0.95..=0.99).contains(&self.g_forward) {
            return Err(format!("g_forward must be in -0.95..=0.99, got {}", self.g_forward));
        }
        if !self.g_back.is_finite() || !(-0.99..=0.95).contains(&self.g_back) {
            return Err(format!("g_back must be in -0.99..=0.95, got {}", self.g_back));
        }
        for (i, a) in self.albedo.iter().enumerate() {
            if !a.is_finite() || !(0.0..=1.0).contains(a) {
                return Err(format!("albedo[{i}] must be in 0..=1, got {a}"));
            }
        }
        Ok(())
    }

    /// Packs this layer into its 36-byte GPU representation (`FogLayerGpu` in `fog.wesl`).
    pub fn to_gpu(&self) -> FogLayerGpu {
        FogLayerGpu {
            extinction: if self.extinction.is_finite() { self.extinction.max(0.0) } else { 0.0 },
            top_altitude_m: self.top_altitude_m,
            falloff_m: self.falloff_m.max(1.0e-3),
            forward_weight: self.forward_weight.clamp(0.0, 1.0),
            g_forward: self.g_forward.clamp(-0.95, 0.99),
            g_back: self.g_back.clamp(-0.99, 0.95),
            albedo_r: self.albedo[0].clamp(0.0, 1.0),
            albedo_g: self.albedo[1].clamp(0.0, 1.0),
            albedo_b: self.albedo[2].clamp(0.0, 1.0),
        }
    }
}

/// 36-byte GPU layout of [`FogLayer`], matching `FogLayerGpu` in `fog.wesl` (nine scalars).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FogLayerGpu {
    /// Peak extinction, m⁻¹ (`<= 0` disables).
    pub extinction: f32,
    /// Altitude of the profile's midpoint above `bottom_radius`, m.
    pub top_altitude_m: f32,
    /// Falloff distance, m.
    pub falloff_m: f32,
    /// Weight of the forward lobe.
    pub forward_weight: f32,
    /// Forward lobe asymmetry.
    pub g_forward: f32,
    /// Back lobe asymmetry.
    pub g_back: f32,
    /// Single-scattering albedo red.
    pub albedo_r: f32,
    /// Single-scattering albedo green.
    pub albedo_g: f32,
    /// Single-scattering albedo blue.
    pub albedo_b: f32,
}

const _: () = assert!(size_of::<FogLayerGpu>() == 36);

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    // Guards the 36-byte layout the shaders read and that `none()` is an exact no-op payload.
    #[test]
    fn fog_layer_layout_and_defaults() {
        assert_eq!(size_of::<FogLayerGpu>(), 36);
        assert_eq!(FogLayer::none().to_gpu().extinction, 0.0);
        let fog = FogLayer::water_droplets(2.4e-4, 1240.0, 95.0);
        assert!(fog.validate().is_ok());
        assert!((fog.asymmetry() - 0.8636).abs() < 1e-3);
        assert_eq!(fog.to_gpu().top_altitude_m, 1240.0);
    }

    // Guards `validate` against values that would put NaN or a non-normalisable phase on the GPU.
    #[test]
    fn fog_layer_validation_rejects_bad_values() {
        let good = FogLayer::water_droplets(1e-3, 100.0, 50.0);
        for bad in [
            FogLayer { extinction: -1.0, ..good },
            FogLayer { falloff_m: 0.0, ..good },
            FogLayer { forward_weight: 1.5, ..good },
            FogLayer { g_forward: 1.0, ..good },
            FogLayer { albedo: [1.0, f32::NAN, 1.0], ..good },
        ] {
            assert!(bad.validate().is_err());
        }
    }

    type C = (f64, f64);
    fn cmul(a: C, b: C) -> C {
        (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
    }
    fn cadd(a: C, b: C) -> C {
        (a.0 + b.0, a.1 + b.1)
    }
    fn csub(a: C, b: C) -> C {
        (a.0 - b.0, a.1 - b.1)
    }
    fn cdiv(a: C, b: C) -> C {
        let d = b.0 * b.0 + b.1 * b.1;
        ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
    }
    fn cscale(a: C, k: f64) -> C {
        (a.0 * k, a.1 * k)
    }

    /// Mie coefficients `(a_n, b_n)` of a sphere of refractive index `m` and size parameter `x`
    /// (Bohren and Huffman 1983, section 4.4; downward recurrence for the logarithmic derivative).
    fn mie_coefficients(m: f64, x: f64) -> Vec<(C, C)> {
        let nmax = (x + 4.0 * x.cbrt() + 2.0) as usize;
        let mx = m * x;
        let top = nmax.max(mx as usize) + 16;
        let mut d = vec![(0.0, 0.0); top + 1];
        for n in (1..=top).rev() {
            let nf = n as f64 / mx;
            d[n - 1] = csub((nf, 0.0), cdiv((1.0, 0.0), cadd(d[n], (nf, 0.0))));
        }
        let (mut psi0, mut psi1) = (x.cos(), x.sin());
        let (mut chi0, mut chi1) = (-x.sin(), x.cos());
        let mut xi1: C = (psi1, -chi1);
        let mut out = Vec::with_capacity(nmax);
        for n in 1..=nmax {
            let nf = n as f64;
            let psi = (2.0 * nf - 1.0) / x * psi1 - psi0;
            let chi = (2.0 * nf - 1.0) / x * chi1 - chi0;
            let xi: C = (psi, -chi);
            let dn = d[n];
            let ta = cadd(cscale(dn, 1.0 / m), (nf / x, 0.0));
            let a = cdiv(csub(cscale(ta, psi), (psi1, 0.0)), csub(cmul(ta, xi), xi1));
            let tb = cadd(cscale(dn, m), (nf / x, 0.0));
            let b = cdiv(csub(cscale(tb, psi), (psi1, 0.0)), csub(cmul(tb, xi), xi1));
            out.push((a, b));
            (psi0, psi1, chi0, chi1) = (psi1, psi, chi1, chi);
            xi1 = (psi1, -chi1);
        }
        out
    }

    /// `(|S1|^2 + |S2|^2) / 2` at scattering-angle cosine `mu`.
    fn mie_intensity(coefficients: &[(C, C)], mu: f64) -> f64 {
        let (mut pi0, mut pi1) = (0.0, 1.0);
        let (mut s1, mut s2): (C, C) = ((0.0, 0.0), (0.0, 0.0));
        for (i, (a, b)) in coefficients.iter().enumerate() {
            let n = (i + 1) as f64;
            let tau = n * mu * pi1 - (n + 1.0) * pi0;
            let f = (2.0 * n + 1.0) / (n * (n + 1.0));
            s1 = cadd(s1, cadd(cscale(*a, f * pi1), cscale(*b, f * tau)));
            s2 = cadd(s2, cadd(cscale(*a, f * tau), cscale(*b, f * pi1)));
            let next = ((2.0 * n + 1.0) * mu * pi1 - (n + 1.0) * pi0) / n;
            (pi0, pi1) = (pi1, next);
        }
        0.5 * (s1.0 * s1.0 + s1.1 * s1.1 + s2.0 * s2.0 + s2.1 * s2.1)
    }

    // Measures the decision behind `water_droplets`: the two Henyey-Greenstein lobes against the
    // Mie phase function of 10 micron droplets. One lobe with the same mean cosine would put a
    // twentieth of the Mie light backwards (fog glory, bright fog seen against the sun's anti-direction).
    #[test]
    fn phase_lobes_follow_the_mie_phase_of_ten_micron_droplets() {
        let (lambda, index, r_eff, v_eff) = (0.55, 1.333, 10.0, 0.1);
        // Gamma size distribution n(r) ~ r^((1 - 3v) / v) exp(-r / (r_eff v)).
        let (shape, scale) = ((1.0 - 3.0 * v_eff) / v_eff, r_eff * v_eff);
        let angles = 361usize;
        let mut phase = vec![0.0f64; angles];
        let radii = 400usize;
        for i in 0..radii {
            let r = (i as f64 + 0.5) / radii as f64 * 3.0 * r_eff;
            let weight = r.powf(shape) * (-r / scale).exp();
            let x = 2.0 * PI * r / lambda;
            let coefficients = mie_coefficients(index, x);
            for (k, p) in phase.iter_mut().enumerate() {
                let theta = PI * k as f64 / (angles - 1) as f64;
                *p += weight * mie_intensity(&coefficients, theta.cos()) / (x * x);
            }
        }
        let dtheta = PI / (angles - 1) as f64;
        let integrate = |f: &dyn Fn(usize, f64) -> f64| -> f64 {
            (0..angles - 1)
                .map(|k| {
                    let theta = dtheta * (k as f64 + 0.5);
                    f(k, theta) * theta.sin() * dtheta * 2.0 * PI
                })
                .sum()
        };
        let norm = integrate(&|k, _| 0.5 * (phase[k] + phase[k + 1]));
        phase.iter_mut().for_each(|p| *p /= norm);
        let g = integrate(&|k, theta| 0.5 * (phase[k] + phase[k + 1]) * theta.cos());
        let fog = FogLayer::water_droplets(1e-3, 0.0, 100.0);
        eprintln!("Mie, 10 um droplets at 550 nm: g {g:.4}, lobes' g {:.4}", fog.asymmetry());
        assert!((g - fog.asymmetry() as f64).abs() < 0.01, "mean cosine {g}");
        let hg = |g: f64, c: f64| (1.0 - g * g) / (4.0 * PI * (1.0 + g * g - 2.0 * g * c).powf(1.5));
        let lobes = |c: f64| {
            let (w, gf, gb) = (fog.forward_weight as f64, fog.g_forward as f64, fog.g_back as f64);
            w * hg(gf, c) + (1.0 - w) * hg(gb, c)
        };
        for (name, k, cosine) in [("90 degrees", 180usize, 0.0), ("180 degrees", 360, -1.0)] {
            let ratio = lobes(cosine) / phase[k];
            eprintln!("  {name}: lobes / Mie = {ratio:.2}");
            assert!((0.4..2.5).contains(&ratio), "{name}: lobes are {ratio} times the Mie phase");
        }
    }
}
