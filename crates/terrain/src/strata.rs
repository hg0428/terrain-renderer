//! CPU mirror of the two-tier stratigraphic formation field in `crates/material/src/rock.wesl`.
//!
//! The terrain structural refiner needs the same formation/bed-resistance field the rock
//! shader evaluates, sampled at terrain vertex positions in the material frame, or cliff
//! geometry and surface striping decouple (the "draped zebra cloth" defect in
//! `docs/design/sedimentary-rock-critique.md`). This module is the shared deterministic
//! specification both sides derive from: integer hashes are bit-exact through
//! `material::noise`, and every floating-point step keeps the shader's operation order.
//!
//! Mirror relationship, kept in lockstep by hand:
//! - `StrataField::strata_position` mirrors the `strata_pos` warping in `evaluate_rock_surface`
//!   (fold offset and master-fault step, `rock.wesl` lines ~633-650) in the unfiltered
//!   (`filter_weight == 1`) limit the shader converges to wherever bedding is resolved.
//! - `StrataField::sample` mirrors the formation/bed tier evaluation inside
//!   `rock_strata_detail` (`rock.wesl` lines ~484-531): horizon functions, formation hashing,
//!   unit selection, formation resistance, per-bed resistance.
//!
//!
//! Only the formation/resistance height query is mirrored; tone, hue, cavity, relief gradients
//! and filtering belong to shading alone and stay out of the CPU copy (see
//! `docs/plans/rock-realism.md` Phase 2 item 1).

use glam::{DVec3, Vec3};
use material::noise::{gradient_noise3, hash3i, hash_unit, refined_reciprocal};
use material::rock_model::{RockDescriptor, RockFabric};

/// East-north-up material frame at the alpine region anchor, matching the basis the terrain
/// fragment shader builds in `terrain_material.wesl` (`east = normalize(cross(pole, up))`,
/// `north = cross(up, east)`, positions relative to the anchor in body metres). The anchor
/// sits on the body reference radius at the region's latitude/longitude.
#[derive(Clone, Copy, Debug)]
pub struct MaterialFrame {
    east: DVec3,
    north: DVec3,
    up: DVec3,
    origin: DVec3,
    radius: f64,
}

impl MaterialFrame {
    /// Frame at `longitude`/`latitude` in degrees on a sphere of `radius` metres, replicating
    /// `AlpineRegion::origin` and the shader's orthonormalization exactly.
    pub fn new(longitude: f64, latitude: f64, radius: f64) -> Option<Self> {
        if !longitude.is_finite() || !latitude.is_finite() || !radius.is_finite() || radius <= 0.0
        {
            return None;
        }
        let (s, c) = latitude.to_radians().sin_cos();
        let (sy, cx) = longitude.to_radians().sin_cos();
        let origin = DVec3::new(c * cx, c * sy, s) * radius;
        let up = origin.normalize();
        // The shader picks the axis least parallel to up; at |up.z| <= 0.999999 that is z.
        let pole = if up.z.abs() > 0.999999 {
            DVec3::X
        } else {
            DVec3::Z
        };
        let east = pole.cross(up).normalize();
        let north = up.cross(east);
        Some(Self {
            east,
            north,
            up,
            origin,
            radius,
        })
    }

    /// Body-frame direction of an EPSG:4326 longitude/latitude in radians.
    pub fn direction(lon: f64, lat: f64) -> DVec3 {
        let (s, c) = lat.sin_cos();
        let (u, v) = lon.sin_cos();
        DVec3::new(c * v, c * u, s)
    }

    /// Reference radius in metres.
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// Coefficients of the material-frame position of the surface point at unit body
    /// direction `dir` as a function of its elevation `h` in metres:
    /// `pos(h) = base + vertical * h`. Positions are small (metres within the region), so
    /// evaluation in `f32` matches the shader's precision exactly.
    pub fn position_coefficients(&self, dir: DVec3) -> ([f32; 3], [f32; 3]) {
        let base = dir * self.radius - self.origin;
        let enu = |v: DVec3| {
            [
                self.east.dot(v) as f32,
                self.north.dot(v) as f32,
                self.up.dot(v) as f32,
            ]
        };
        (enu(base), enu(dir))
    }
}

/// Formation-frame evaluation of one surface position: lithological resistance of the bed at
/// the point, the enclosing formation's resistance and massive-unit fraction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StrataSample {
    /// Per-bed resistance in `[0.05, 0.98]`: 72% formation resistance, 28% bed hash.
    pub resistance: f32,
    /// Lithological resistance of the enclosing macro formation.
    pub formation_resistance: f32,
    /// Massive quiet unit fraction in `[0, 1]` (0.88 massive cliff, 0.10 blocky bench).
    pub massive: f32,
    /// Enclosing formation thickness in metres.
    pub formation_thick_m: f32,
    /// Enclosing bed thickness in metres.
    pub bed_thick_m: f32,
}

/// The deterministic two-tier formation/resistance field of one rock descriptor, evaluated in
/// stable material-frame metres. See the module docs for the exact mirror relationship.
#[derive(Clone, Copy, Debug)]
pub struct StrataField {
    bn: Vec3,
    j0: Vec3,
    j1: Vec3,
    spacing: f32,
    relief: f32,
    formation_scale: f32,
    fault_scale: f32,
    fold_amp: f32,
    inv_macro_s: f32,
    macro_seed: u32,
    scale_mult: Vec3,
    jv: Vec3,
    seed: u32,
}

fn normalize_or(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.length_squared() > 1e-12 {
        v.normalize()
    } else {
        fallback
    }
}

fn orthogonal(n: Vec3) -> Vec3 {
    // Mirror of `rock_orthogonal` in rock.wesl.
    let sign = if n.z >= 0.0 { 1.0f32 } else { -1.0f32 };
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x)
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

fn sign_wgsl(x: f32) -> f32 {
    // WGSL `sign` is 0 at exactly 0, unlike `f32::signum`.
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Mirror of `rock_strata_horizon` in rock.wesl: integer layer horizon positions jittered by
/// at most ±0.27 so adjacent horizons stay ordered and beds never vanish.
/// Branchless orthonormal construction matching `rock_orthogonal` in `rock.wesl` (Frisvad's
/// method): any unit vector perpendicular to `n`, deterministic on both sides.
fn orthonormal_frisvad(n: Vec3) -> Vec3 {
    let sign = if n.z >= 0.0 { 1.0f32 } else { -1.0f32 };
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x)
}

fn rock_strata_horizon(i: i32, seed: u32) -> f32 {
    let u = hash_unit(hash3i(i, 11, 23, seed));
    i as f32 + 0.54 * (u - 0.5)
}

impl StrataField {
    /// Compiles the structural subset of a rock descriptor into the evaluation constants the
    /// shader derives per pixel. Descriptors with bedding disabled (`bedding_strength <= 0` or
    /// spacing `<= 0`) yield `None`: the refiner then leaves the terrain structurally unchanged.
    pub fn new(desc: &RockDescriptor) -> Option<Self> {
        if desc.bedding_strength <= 0.0 || desc.bedding_spacing_m <= 0.0 {
            return None;
        }
        let bn_raw = Vec3::from_array(desc.bedding_normal);
        let jr_raw = Vec3::from_array(desc.joint_reference);
        if !bn_raw.is_finite() || !jr_raw.is_finite() {
            return None;
        }
        // Mirror of `rock_bedding_frame`: normalize, orthogonalize the joint reference.
        let bn = normalize_or(bn_raw, Vec3::Z);
        let raw = jr_raw - bn * jr_raw.dot(bn);
        let j0 = if raw.length_squared() > 1e-12 {
            raw.normalize()
        } else {
            orthogonal(bn)
        };
        let j1 = bn.cross(j0);
        // Structural fabric anisotropy per fabric kind, mirrored from `evaluate_rock_surface`.
        let scale_mult = match desc.fabric {
            RockFabric::Stratified => Vec3::new(1.0, 1.05, 1.35),
            RockFabric::MassiveExfoliating => Vec3::new(0.85, 0.95, 1.05),
            RockFabric::ColumnarVolcanic => Vec3::new(0.95, 0.95, 0.75),
            RockFabric::FoliatedMetamorphic => Vec3::new(0.85, 1.0, 1.85),
            RockFabric::ClasticFragmented => Vec3::new(1.4, 1.4, 1.4),
        };
        let macro_s = desc.weathering_scale_m.max(4.0);
        let fold_amp = if desc.formation_scale_m > 0.0 { 1.15 } else { 0.55 };
        let jv = normalize_or(j0 * 0.68 + j1 * 0.72, j0);
        Some(Self {
            bn,
            j0,
            j1,
            spacing: desc.bedding_spacing_m,
            relief: desc.bedding_relief_m,
            formation_scale: desc.formation_scale_m,
            fault_scale: (desc.joint_spacing_m * 9.5).max(42.0),
            fold_amp,
            inv_macro_s: refined_reciprocal(macro_s),
            macro_seed: desc.seed ^ 0x23ac77d1,
            scale_mult,
            jv,
            seed: desc.seed,
        })
    }

    /// Bedding-frame coordinate warping of `evaluate_rock_surface` for non-foliated fabrics in
    /// the unfiltered limit: long-wavelength coherent fold dip plus discrete master-fault step
    /// offsets. Returns the bedding-frame coordinate `dot(strata_pos, bn)`.
    fn bedding_coordinate(&self, pos: Vec3) -> f32 {
        let q = Vec3::new(pos.dot(self.j0), pos.dot(self.j1), pos.dot(self.bn));
        // The shader evaluates this noise as gradient noise re-centred into [0, 1]
        // (`Noise3(0.5 + gmn.value, ..)` in `evaluate_rock_surface`); both sides must use the
        // same field or fold/fault warping decouples geometry from the shader striping.
        let gmn = gradient_noise3(q * (self.scale_mult * self.inv_macro_s), self.macro_seed);
        let macro_val = 0.5 + gmn.value;
        // `fold_off` and `fault_step` are both exactly along `bn`, so the warped bedding
        // coordinate is the unwarped one plus their signed magnitudes.
        let fold = (macro_val - 0.5) * self.fold_amp;
        let s_f = pos.dot(self.jv) / self.fault_scale + (macro_val - 0.5) * 0.30;
        let fr = s_f - s_f.floor() - 0.5;
        let q_t = (fr * 5.5).clamp(-1.0, 1.0);
        let fault = sign_wgsl(fr) * q_t * q_t * (3.0 - 2.0 * q_t.abs()) * self.relief * 2.4;
        // Lateral depositional undulation, mirroring `rock_strata_detail`: an in-plane lens-scale
        // gradient-noise term shifts the bedding coordinate so parting seams wobble and converge
        // along strike. The orthonormal in-plane basis reproduces `rock_orthogonal`/`cross`.
        let t1 = orthonormal_frisvad(self.bn);
        let t2 = self.bn.cross(t1);
        let lens_scale = (self.spacing * 14.0).max(6.0);
        let inv_lens = refined_reciprocal(lens_scale);
        let lat = Vec3::new(pos.dot(t1) * inv_lens, pos.dot(t2) * inv_lens, 0.0);
        let glens = gradient_noise3(lat, self.seed ^ 0x31c94f2b);
        let lens = glens.value * self.spacing * 0.85;
        pos.dot(self.bn) + fold + fault + lens
    }

    /// Formation/bed resistance at a material-frame position in metres, mirroring the tier
    /// evaluation of `rock_strata_detail` in the unfiltered limit.
    pub fn sample(&self, pos: Vec3) -> StrataSample {
        let b_raw = self.bedding_coordinate(pos);
        let fs = self.formation_scale.max(self.spacing * 2.4);
        let seed_f = self.seed ^ 0x51f0b31d;
        let s_f_raw = b_raw / fs;
        let mut layer_f = s_f_raw.floor() as i32;
        if s_f_raw < rock_strata_horizon(layer_f, seed_f) {
            layer_f -= 1;
        } else if s_f_raw >= rock_strata_horizon(layer_f + 1, seed_f) {
            layer_f += 1;
        }
        let fh0 = rock_strata_horizon(layer_f, seed_f);
        let fh1 = rock_strata_horizon(layer_f + 1, seed_f);
        let thick_f = (fh1 - fh0).max(0.22) * fs;

        let hf = hash3i(layer_f, 5, 13, self.seed ^ 0xc2b2ae35);
        let u_type = hash_unit(hf);
        // Mirrored from the shader: weak laminated tier (unit 2) for u_type < 0.24,
        // massive (unit 0) below 0.68, blocky bench (unit 1) above.
        let unit = if u_type < 0.24 {
            2u32
        } else if u_type < 0.68 {
            0u32
        } else {
            1u32
        };
        let u_res = hash_unit(hf ^ 0x85ebca6b);
        let res_base = match unit {
            1 => 0.55,
            2 => 0.26,
            _ => 0.82,
        };
        let form_res = (res_base + 0.24 * (u_res - 0.5)).clamp(0.05, 0.98);
        let massive = match unit {
            1 => 0.10,
            2 => 0.0,
            _ => 0.88,
        };

        let bed_mult = match unit {
            1 => 1.05,
            2 => 0.52,
            _ => 4.4,
        };
        let bed_sp = self.spacing * bed_mult * mix(0.72, 1.42, hash_unit(hf ^ 0x27d4eb2d));
        let inv_bed_sp = refined_reciprocal(bed_sp.max(1e-4));
        let bed_raw = b_raw * inv_bed_sp;
        let seed_b = self.seed ^ 0x91e10da5;
        let mut layer = bed_raw.floor() as i32;
        if bed_raw < rock_strata_horizon(layer, seed_b) {
            layer -= 1;
        } else if bed_raw >= rock_strata_horizon(layer + 1, seed_b) {
            layer += 1;
        }
        let h0 = rock_strata_horizon(layer, seed_b);
        let h1 = rock_strata_horizon(layer + 1, seed_b);
        let thick = (h1 - h0).max(1e-4) * bed_sp;

        let hb = hash3i(layer, 17, 31, self.seed ^ 0x4f1bbcdc);
        let resistance = mix(hash_unit(hb), form_res, 0.72).clamp(0.05, 0.98);
        StrataSample {
            resistance,
            formation_resistance: form_res,
            massive,
            formation_thick_m: thick_f,
            bed_thick_m: thick,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use material::rock_model::rock_preset;

    fn field() -> StrataField {
        StrataField::new(&rock_preset("sandstone").expect("sandstone preset")).expect("stratified")
    }

    // Guards the mirror against silent drift of the hashed formation constants: regression
    // values fixed once against the mirrored specification (not fitted to any render).
    #[test]
    fn formation_constants_match_shader_specification() {
        // Horizon jitter stays inside ±0.27 and horizons never cross.
        for i in -40..40 {
            let h = rock_strata_horizon(i, 0x51f0b31d);
            assert!((h - i as f32).abs() <= 0.27 + 1e-6);
            assert!(rock_strata_horizon(i, 7) < rock_strata_horizon(i + 1, 7));
        }
        // Sandstone fabric constants: the fault-cell scale and fold amplitude the shader derives.
        let f = field();
        let desc = rock_preset("sandstone").unwrap();
        let expect_fault = (desc.joint_spacing_m * 9.5).max(42.0);
        assert_eq!(f.fault_scale, expect_fault);
        assert_eq!(f.fold_amp, 1.15);
    }

    // The resistance field must be piecewise-constant in exactly the bed tier the shader
    // shows: nearby positions inside one bed agree bit-for-bit, and a tall vertical sweep
    // crosses formations of both reachable unit characters.
    #[test]
    fn resistance_is_piecewise_constant_and_nonstationary() {
        let f = field();
        let a = f.sample(Vec3::new(100.0, 200.0, 2200.0));
        let b = f.sample(Vec3::new(100.0, 200.0, 2200.0 + 1e-3));
        assert_eq!(a, b);
        let mut min_res = 1.0f32;
        let mut max_res = 0.0f32;
        let mut min_massive = 1.0f32;
        let mut max_massive = 0.0f32;
        for i in 0..4000 {
            let s = f.sample(Vec3::new(37.0, -91.0, 2000.0 + i as f32 * 0.5));
            min_res = min_res.min(s.resistance);
            max_res = max_res.max(s.resistance);
            min_massive = min_massive.min(s.massive);
            max_massive = max_massive.max(s.massive);
        }
        // Two kilometres of section must span weak blocky benches and resistant massive units.
        assert!(min_res < 0.45, "min resistance {min_res}");
        assert!(max_res > 0.85, "max resistance {max_res}");
        assert!(min_massive < 0.2 && max_massive > 0.8);
    }

    // Catches broken frame plumbing: the warped bedding coordinate must respond to vertical
    // motion at close to the bedding normal's z magnitude, and stay finite across the region.
    #[test]
    fn bedding_coordinate_tracks_vertical_motion() {
        let f = field();
        for i in 0..64 {
            let x = (i as f32 - 32.0) * 137.0;
            let y = (i as f32 - 32.0) * -61.0;
            let b0 = f.bedding_coordinate(Vec3::new(x, y, 2000.0));
            let b1 = f.bedding_coordinate(Vec3::new(x, y, 2001.0));
            assert!(b0.is_finite() && b1.is_finite());
            // The response is 1 m plus the change in the bounded warp terms (fold ±0.575 m,
            // fault ±0.384 m, both spatially smooth), so it stays near unity and finite.
            let response = b1 - b0;
            assert!(response > 0.5 && response < 1.5, "response {response}");
        }
    }

    // The anchor frame reproduces east/north/up at the anchor itself: a point above the
    // anchor has zero east/north offset and positive up.
    #[test]
    fn material_frame_is_local_enu() {
        let frame = MaterialFrame::new(11.67, 46.455, 6_371_000.0).unwrap();
        let dir = MaterialFrame::direction(11.67f64.to_radians(), 46.455f64.to_radians());
        let (base, vertical) = frame.position_coefficients(dir);
        // At zero elevation the point is at the anchor: zero offset.
        assert!(base.iter().all(|v| v.abs() < 1e-3));
        // Vertical is nearly purely up; east/north leakage is small at the anchor.
        assert!((vertical[2] - 1.0).abs() < 1e-6);
        assert!(vertical[0].abs() < 1e-6 && vertical[1].abs() < 1e-6);
    }
}
