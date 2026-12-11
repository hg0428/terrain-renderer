//! Physical checks of the OpenPBR layer stack (`shaders::pbr::layered`), by integrating its
//! response over the light hemisphere. The response is radiance per lux of a directional light
//! with the cosine included, so its integral over light directions is the directional albedo
//! toward the viewer (by reciprocity of the integrand's meaning: energy out per energy in, for
//! light from everywhere): 1 for a white, lossless stack, never more.

use glam::Vec3;
use shaders::pbr::layered::{IndirectQuery, LayeredResponse, layered_emission, layered_indirect, layered_oren_nayar, layered_reflection};
use shaders::surface::{SurfaceSample, profile};

const N: Vec3 = Vec3::Z;
const T: Vec3 = Vec3::X;

fn view(n_dot_v: f32) -> Vec3 {
    Vec3::new((1.0 - n_dot_v * n_dot_v).sqrt(), 0.0, n_dot_v)
}

/// ∫ response dω over the upper hemisphere, midpoint rule in (cos θ, φ), where dω = d(cos θ) dφ.
/// Refines near the specular peak by sheer resolution; used with roughness ≥ 0.25.
fn albedo(s: &SurfaceSample, v: Vec3) -> (Vec3, Vec3) {
    let (nc, np) = (600, 600);
    let (mut d, mut sp) = (Vec3::ZERO, Vec3::ZERO);
    for i in 0..nc {
        let c = (i as f32 + 0.5) / nc as f32;
        let sn = (1.0 - c * c).sqrt();
        for j in 0..np {
            let phi = (j as f32 + 0.5) / np as f32 * std::f32::consts::TAU;
            let l = Vec3::new(sn * phi.cos(), sn * phi.sin(), c);
            let LayeredResponse { diffuse, specular } = layered_reflection(s, l, v);
            d += diffuse;
            sp += specular;
        }
    }
    let dw = std::f32::consts::TAU / (nc * np) as f32;
    (d * dw, sp * dw)
}

fn sample() -> SurfaceSample {
    SurfaceSample::openpbr_default(Vec3::ZERO, N, T)
}

#[test]
fn a_white_dielectric_reflects_about_everything() {
    let mut worst = 0.0f32;
    for roughness in [0.25, 0.5, 1.0] {
        for diffuse_roughness in [0.0, 0.5, 1.0] {
            for n_dot_v in [0.2, 0.5, 0.9] {
                let mut s = sample();
                s.base.color = Vec3::ONE;
                s.base.specular_roughness = roughness;
                s.base.diffuse_roughness = diffuse_roughness;
                let (d, sp) = albedo(&s, view(n_dot_v));
                let total = (d + sp).x;
                worst = worst.max((total - 1.0).abs());
                // Albedo scaling uses the albedo toward the viewer only, and the GGX albedo is a
                // fit (≤ 0.035 for these roughnesses): close to 1, not exactly (measured ≤ 0.016).
                assert!((total - 1.0).abs() < 0.025, "r {roughness} dr {diffuse_roughness} n.v {n_dot_v}: {total}");
            }
        }
    }
    eprintln!("white dielectric: worst |albedo − 1| = {worst:.4}");
}

#[test]
fn energy_preserving_oren_nayar_needs_the_signed_l_dot_v() {
    // MaterialX's wrapper clamps l·v to ≥ 0; measured with that clamp, a white EON surface at
    // roughness 1 and n·v 0.2 reflected 1.116. With the signed cosine it is 1 everywhere.
    for dr in [0.0, 0.25, 0.5, 1.0] {
        for n_dot_v in [0.2, 0.5, 0.9] {
            let v = view(n_dot_v);
            let (nc, np) = (600, 600);
            let mut sum = 0.0;
            for i in 0..nc {
                let c = (i as f32 + 0.5) / nc as f32;
                let sn = (1.0 - c * c).sqrt();
                for j in 0..np {
                    let phi = (j as f32 + 0.5) / np as f32 * std::f32::consts::TAU;
                    let l = Vec3::new(sn * phi.cos(), sn * phi.sin(), c);
                    sum += layered_oren_nayar(N, l, v, 1.0, Vec3::ONE, dr).response.x;
                }
            }
            let albedo = sum * std::f32::consts::TAU / (nc * np) as f32;
            assert!((albedo - 1.0).abs() < 2e-3, "dr {dr} n.v {n_dot_v}: {albedo}");
        }
    }
}

#[test]
fn known_gap_an_interface_of_index_one_still_takes_grazing_energy() {
    // specular_weight 0 makes the interface index 1: nothing reflects, so the base should get
    // everything. MaterialX's throughput uses the GGX albedo fit with F90 = 1 whatever the
    // index, so the diffuse still loses its grazing share. Pinned at the measurement until the
    // dielectric albedo is tabulated by index (THIRD_PARTY.md, plan).
    let mut s = sample();
    s.base.color = Vec3::ONE;
    s.base.specular_weight = 0.0;
    s.base.specular_roughness = 0.25;
    let (d, sp) = albedo(&s, view(0.2));
    assert!(sp.max_element() < 1e-9, "nothing reflects at index 1: {sp}");
    eprintln!("specular_weight 0, n.v 0.2: diffuse albedo {:.4} (should be 1)", d.x);
    assert!(d.x > 0.70 && d.x < 0.80, "{}", d.x);
    let (d, _) = albedo(&s, view(0.9));
    assert!(d.x > 0.97, "near normal incidence the loss is small: {}", d.x);
}

#[test]
fn a_white_metal_reflects_about_everything_and_nothing_enters() {
    for roughness in [0.25, 0.5, 1.0] {
        for n_dot_v in [0.2, 0.5, 0.9] {
            let mut s = sample();
            s.base.color = Vec3::ONE;
            s.base.metalness = 1.0;
            s.base.specular_roughness = roughness;
            let (d, sp) = albedo(&s, view(n_dot_v));
            assert_eq!(d, Vec3::ZERO, "a metal has no diffuse");
            assert!((sp.x - 1.0).abs() < 0.04, "r {roughness} n.v {n_dot_v}: {}", sp.x);
        }
    }
}

/// Anisotropic GGX with the exact anisotropic Smith G2 (`layered_smith_g2`), viewed along the
/// tangent and across it. MaterialX's average-alpha G2 reached 1.95 here (the deviation noted in
/// `layered.wesl`); what remains is the compensation's known gap below.
#[test]
fn anisotropic_lobes_conserve_energy() {
    let (mut hi, mut lo) = (0.0f32, 2.0f32);
    for roughness in [0.3, 0.5, 1.0] {
        for anisotropy in [0.5, 0.9] {
            for n_dot_v in [0.1, 0.3, 0.9] {
                for along_tangent in [true, false] {
                    let mut s = sample();
                    s.base.color = Vec3::ONE;
                    s.base.metalness = 1.0;
                    s.base.specular_roughness = roughness;
                    s.base.specular_anisotropy = anisotropy;
                    let v = view(n_dot_v);
                    let v = if along_tangent { v } else { Vec3::new(0.0, v.x, v.z) };
                    let a = albedo_fine(&s, v).x;
                    eprintln!("r {roughness} anisotropy {anisotropy} n.v {n_dot_v} along tangent {along_tangent}: albedo {a:.4}");
                    hi = hi.max(a);
                    lo = lo.min(a);
                }
            }
        }
    }
    eprintln!("anisotropic white metal: albedo in [{lo:.4}, {hi:.4}]");
    // Measured: 0.648 to 1.046. KNOWN GAP: energy compensation uses MaterialX's isotropic
    // albedo fit at the average alpha. At roughness 1 and anisotropy 0.9, αx clamps to 1 and
    // the lobe loses a third of its energy uncompensated; at anisotropy 0.5 it over-compensates
    // by up to 4.6 %. A tabulated anisotropic albedo (n·v, αx, αy) removes both. Pinned here so
    // a change in either direction is seen.
    assert!(hi < 1.05, "anisotropic GGX creates energy: {hi}");
    assert!(lo > 0.64, "anisotropic GGX loses more than measured: {lo}");
}

#[test]
fn no_layer_combination_creates_energy() {
    // White everywhere, every optional layer on, coloured coat 1: the worst case for gain.
    let mut worst = 0.0f32;
    for (coat, fuzz, metal) in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (1.0, 1.0, 1.0), (0.5, 0.5, 0.5)] {
        for n_dot_v in [0.15, 0.5, 0.95] {
            let mut s = sample();
            s.base.color = Vec3::ONE;
            s.base.specular_roughness = 0.4;
            s.base.metalness = metal;
            s.coat.weight = coat;
            s.coat.roughness = 0.3;
            s.coat.darkening = 1.0;
            s.fuzz.weight = fuzz;
            s.fuzz.color = Vec3::ONE;
            s.fuzz.roughness = 0.5;
            s.profile = profile::COAT | profile::FUZZ;
            let (d, sp) = albedo(&s, view(n_dot_v));
            let total = (d + sp).max_element();
            worst = worst.max(total);
            assert!(total < 1.025, "coat {coat} fuzz {fuzz} metal {metal} n.v {n_dot_v}: {total}");
        }
    }
    eprintln!("all layers, white: largest albedo = {worst:.4}");
}

#[test]
fn coat_darkens_a_coloured_base_and_tints_it() {
    let v = view(0.7);
    let mut s = sample();
    s.base.color = Vec3::new(0.5, 0.3, 0.1);
    s.base.specular_roughness = 0.5;
    let (bare, _) = albedo(&s, v);
    s.coat.weight = 1.0;
    s.coat.roughness = 0.2;
    s.profile = profile::COAT;
    s.coat.darkening = 0.0;
    let (undarkened, _) = albedo(&s, v);
    s.coat.darkening = 1.0;
    let (darkened, _) = albedo(&s, v);
    // The coat reflects some light before it reaches the base, then internal reflection
    // darkens (and saturates) the base further.
    assert!(undarkened.x < bare.x && darkened.x < undarkened.x, "{bare} {undarkened} {darkened}");
    let ratio = darkened / undarkened;
    assert!(ratio.z < ratio.x, "darkening saturates: dimmer channels darken more ({ratio})");
    s.coat.color = Vec3::new(1.0, 0.5, 0.5);
    let (tinted, _) = albedo(&s, v);
    assert!((tinted.x - darkened.x).abs() < 1e-4 && (tinted.y / darkened.y - 0.5).abs() < 1e-3, "coat colour tints the base: {tinted} vs {darkened}");
}

#[test]
fn below_the_horizon_nothing_is_reflected_and_profile_bits_gate_layers() {
    let mut s = sample();
    s.coat.weight = 1.0; // weight without the profile bit: ignored
    let v = view(0.6);
    assert_eq!(layered_reflection(&s, Vec3::new(0.0, 0.6, -0.8), v), LayeredResponse::default());
    let l = Vec3::new(-0.3, 0.2, 0.93).normalize();
    let without = layered_reflection(&s, l, v);
    s.coat.weight = 0.0;
    assert_eq!(layered_reflection(&s, l, v), without, "coat weight without PROFILE_COAT changes nothing");
}

#[test]
fn coated_emission_loses_the_coat_reflectance() {
    let mut s = sample();
    s.emission = Vec3::splat(100.0);
    assert_eq!(layered_emission(&s, N), s.emission);
    s.profile = profile::COAT;
    s.coat.weight = 1.0;
    s.coat.ior = 1.5;
    let e = layered_emission(&s, N);
    // At normal incidence the coat transmits 1 − F0 = 0.96.
    assert!((e.x - 96.0).abs() < 1e-3, "{e}");
    // Toward grazing, the Schlick factor (1 − F0)(1 − (1 − cos)^5) goes to 0.
    assert!(layered_emission(&s, view(0.05)).x < 30.0);
}

// ---- Indirect light: the split-sum weights against the integral of the direct response --------

/// ∫ (diffuse + specular) dω for any lobe width: the hemisphere grid of [`albedo`] outside a cone
/// around the mirror direction of `v`, and polar sampling (dense toward the axis) inside it, so
/// that a GGX peak of alpha 0.01 is resolved.
fn albedo_fine(s: &SurfaceSample, v: Vec3) -> Vec3 {
    const CONE: f32 = 0.3;
    let r = Vec3::new(-v.x, -v.y, v.z).normalize();
    let a = if r.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let b = r.cross(a).normalize();
    let a = b.cross(r);
    let total = |l: Vec3| {
        let LayeredResponse { diffuse, specular } = layered_reflection(s, l, v);
        diffuse + specular
    };
    let (nc, np) = (600, 600);
    let mut sum = Vec3::ZERO;
    let cos_cone = CONE.cos();
    for i in 0..nc {
        let c = (i as f32 + 0.5) / nc as f32;
        let sn = (1.0 - c * c).sqrt();
        for j in 0..np {
            let phi = (j as f32 + 0.5) / np as f32 * std::f32::consts::TAU;
            let l = Vec3::new(sn * phi.cos(), sn * phi.sin(), c);
            if l.dot(r) < cos_cone {
                sum += total(l);
            }
        }
    }
    sum *= std::f32::consts::TAU / (nc * np) as f32;
    let (nr, nps) = (400, 240);
    let mut cone = Vec3::ZERO;
    for i in 0..nr {
        let u = (i as f32 + 0.5) / nr as f32;
        let rho = CONE * u * u;
        let drho = 2.0 * CONE * u / nr as f32;
        let w = rho.sin() * drho * std::f32::consts::TAU / nps as f32;
        for j in 0..nps {
            let psi = (j as f32 + 0.5) / nps as f32 * std::f32::consts::TAU;
            let l = r * rho.cos() + (a * psi.cos() + b * psi.sin()) * rho.sin();
            cone += total(l) * w;
        }
    }
    sum + cone
}

fn indirect_sum(q: &IndirectQuery) -> Vec3 {
    q.albedo()
}

/// The materials of the indirect checks: name, sample.
fn indirect_materials() -> Vec<(&'static str, SurfaceSample)> {
    let base = |color: Vec3, roughness: f32| {
        let mut s = sample();
        s.base.color = color;
        s.base.specular_roughness = roughness;
        s
    };
    let mut out = vec![
        ("white dielectric r0.1", base(Vec3::ONE, 0.1)),
        ("white dielectric r0.5", base(Vec3::ONE, 0.5)),
        ("white dielectric r1.0", base(Vec3::ONE, 1.0)),
        ("coloured dielectric r0.3 dr0.5", {
            let mut s = base(Vec3::new(0.8, 0.4, 0.1), 0.3);
            s.base.diffuse_roughness = 0.5;
            s
        }),
    ];
    for r in [0.1, 0.5] {
        let mut s = base(Vec3::ONE, r);
        s.base.metalness = 1.0;
        out.push((if r < 0.2 { "white metal r0.1" } else { "white metal r0.5" }, s));
    }
    let mut s = base(Vec3::splat(0.8), 0.4);
    s.coat.weight = 1.0;
    s.coat.roughness = 0.1;
    s.profile = profile::COAT;
    out.push(("coated dielectric", s));
    let mut s = base(Vec3::new(1.0, 0.78, 0.34), 0.3);
    s.base.metalness = 1.0;
    s.coat.weight = 1.0;
    s.coat.roughness = 0.2;
    s.coat.darkening = 1.0;
    s.coat.color = Vec3::new(1.0, 0.9, 0.8);
    s.profile = profile::COAT;
    out.push(("coated metal, darkening", s));
    let mut s = base(Vec3::new(0.6, 0.2, 0.2), 0.5);
    s.fuzz.weight = 1.0;
    s.fuzz.color = Vec3::new(0.9, 0.8, 0.7);
    s.fuzz.roughness = 0.5;
    s.profile = profile::FUZZ;
    out.push(("fuzz", s));
    let mut s = base(Vec3::splat(0.8), 0.3);
    s.thin_film.weight = 1.0;
    s.thin_film.thickness = 0.5;
    s.thin_film.ior = 1.4;
    s.profile = profile::THIN_FILM;
    out.push(("thin film dielectric", s));
    let mut s = base(Vec3::splat(0.9), 0.3);
    s.base.metalness = 1.0;
    s.thin_film.weight = 1.0;
    s.thin_film.thickness = 0.5;
    s.thin_film.ior = 1.4;
    s.profile = profile::THIN_FILM;
    out.push(("thin film metal", s));
    let mut s = base(Vec3::splat(0.8), 0.4);
    s.base.subsurface_weight = 1.0;
    s.base.subsurface_color = Vec3::new(0.8, 0.5, 0.3);
    out.push(("subsurface", s));
    let mut s = base(Vec3::splat(0.8), 0.4);
    s.base.subsurface_weight = 1.0;
    s.base.subsurface_color = Vec3::new(0.8, 0.5, 0.3);
    s.base.subsurface_scatter_anisotropy = 0.4;
    s.geom.thin_walled = true;
    out.push(("subsurface thin-walled", s));
    let mut s = base(Vec3::new(0.7, 0.5, 0.3), 0.3);
    s.base.transmission_weight = 0.6;
    out.push(("partial transmission", s));
    out
}

const INDIRECT_VIEWS: [f32; 5] = [0.1, 0.3, 0.6, 0.9, 1.0];

/// Allowed |sum of weights − integral of the direct response|, per material: (n·v ≥ 0.3, n·v = 0.1).
/// Each is 1.5× the error measured when this table was written (worst over the views of its class).
/// The grazing column holds the cases where MaterialX's fits are weakest, which are NOT within 5 %
/// everywhere; the reasons (measured, see the test below):
/// - white metal r0.1 (6.8 %): the GGX albedo fit says E(n·v 0.1, alpha 0.01) = 0.930; the true
///   single-scatter albedo of a near-mirror is 0.993 (the direct integral, 1.068, is the fit's
///   energy compensation 1/0.930 times it). The weights then sum to exactly 1 (comp · E_fit).
/// - white dielectric r0.1 (3.3 %) and coated dielectric (6.7 %, a coat of alpha 0.01): the
///   albedo fit is Schlick's F0·A + F90·B, which at grazing incidence is above the exact dielectric
///   Fresnel the direct response uses (0.61 against 0.56 at n·v 0.1, ior 1.5).
/// - thin film (18 % dielectric, 11 % metal): MaterialX's mirror-roughness blend takes the Airy
///   reflectance at n·v (0.538) as the albedo of a lobe whose Fresnel varies fast across its width
///   at grazing incidence (the direct integral of the specular is 0.301 against 0.482); it is
///   good (within 2.5 % dielectric, 5 % metal) from n·v 0.3.
const INDIRECT_TOLERANCE: [(&str, f32, f32); 14] = [
    ("white dielectric r0.1", 0.023, 0.049),
    ("white dielectric r0.5", 0.015, 0.004),
    ("white dielectric r1.0", 0.010, 0.010),
    ("coloured dielectric r0.3 dr0.5", 0.020, 0.032),
    ("white metal r0.1", 0.010, 0.103),
    ("white metal r0.5", 0.014, 0.012),
    ("coated dielectric", 0.042, 0.100),
    ("coated metal, darkening", 0.041, 0.052),
    ("fuzz", 0.013, 0.002),
    ("thin film dielectric", 0.037, 0.275),
    ("thin film metal", 0.074, 0.161),
    ("subsurface", 0.017, 0.010),
    ("subsurface thin-walled", 0.017, 0.010),
    ("partial transmission", 0.020, 0.032),
];

#[test]
fn indirect_weights_sum_to_the_directional_albedo() {
    let mut worst_all = 0.0f32;
    for (name, s) in indirect_materials() {
        let &(_, tol_mid, tol_grazing) = INDIRECT_TOLERANCE.iter().find(|t| t.0 == name).unwrap_or_else(|| panic!("no tolerance for {name}"));
        let mut worst = (0.0f32, 0.0f32, Vec3::ZERO, Vec3::ZERO);
        for n_dot_v in INDIRECT_VIEWS {
            let v = view(n_dot_v);
            let direct = albedo_fine(&s, v);
            let indirect = indirect_sum(&layered_indirect(&s, v));
            let err = (indirect - direct).abs().max_element();
            let tol = if n_dot_v < 0.2 { tol_grazing } else { tol_mid };
            assert!(err <= tol, "{name} n.v {n_dot_v}: indirect {indirect} vs integral {direct}, error {err} > {tol}");
            if err > worst.0 {
                worst = (err, n_dot_v, direct, indirect);
            }
        }
        eprintln!("{name:<32} worst |indirect - integral| = {:.4} at n.v {} (integral {:?}, indirect {:?})", worst.0, worst.1, worst.2, worst.3);
        worst_all = worst_all.max(worst.0);
    }
    eprintln!("indirect: worst over all = {worst_all:.4}");
}

/// Everything white, every layer on in every combination: without a thin film the weights never
/// sum past 1.03 (measured 1.000). A thin film breaks that, and not only in the indirect form:
/// MaterialX's layer throughputs ignore the film (they use the plain dielectric albedo), so a film
/// that reflects more than the plain interface adds energy. The DIRECT response does too (hemisphere
/// integral 1.07 for a coat over a 0.5 um film of index 1.4 at n.v 0.3 and roughness 0.05, where the
/// weights sum to 1.14; 1.33 for a 0.1 um film of index 3). With the film on, this test covers the
/// default film (0.5 um, index 1.4) at n.v >= 0.3 and bounds the sum at `FILM_BOUND`, which is
/// measured (1.16, 1.14 without anisotropy) plus about 3 %.
const FILM_BOUND: f32 = 1.2;

#[test]
fn indirect_weights_never_sum_past_one_for_white_colours() {
    let mut worst = 0.0f32;
    let mut worst_film = 0.0f32;
    let mut worst_film_iso = 0.0f32;
    let mut film_at = String::new();
    let mut count = 0;
    for coat in [0.0, 1.0] {
        for fuzz in [0.0, 1.0] {
            for metal in [0.0, 0.5, 1.0] {
                for film in [0.0, 1.0] {
                    for subsurface in [0.0, 1.0] {
                        for roughness in [0.05, 0.3, 1.0] {
                            for coat_roughness in [0.05, 0.5] {
                                for anisotropy in [0.0, 0.7] {
                                    for n_dot_v in [0.02, 0.1, 0.3, 0.6, 0.9, 1.0] {
                                        if film > 0.0 && n_dot_v < 0.3 {
                                            continue;
                                        }
                                        let mut s = sample();
                                        s.base.color = Vec3::ONE;
                                        s.base.subsurface_weight = subsurface;
                                        s.base.subsurface_color = Vec3::ONE;
                                        s.base.metalness = metal;
                                        s.base.specular_roughness = roughness;
                                        s.base.specular_anisotropy = anisotropy;
                                        s.coat.weight = coat;
                                        s.coat.roughness = coat_roughness;
                                        s.coat.darkening = 1.0;
                                        s.fuzz.weight = fuzz;
                                        s.fuzz.color = Vec3::ONE;
                                        s.fuzz.roughness = 0.5;
                                        s.thin_film.weight = film;
                                        s.profile = profile::COAT | profile::FUZZ | profile::THIN_FILM;
                                        let q = layered_indirect(&s, view(n_dot_v));
                                        let total = q.albedo().max_element();
                                        count += 1;
                                        if film > 0.0 {
                                            if total > worst_film {
                                                film_at = format!("coat {coat} fuzz {fuzz} metal {metal} ss {subsurface} r {roughness} cr {coat_roughness} an {anisotropy} n.v {n_dot_v}");
                                            }
                                            worst_film = worst_film.max(total);
                                            if anisotropy == 0.0 {
                                                worst_film_iso = worst_film_iso.max(total);
                                            }
                                        } else {
                                            worst = worst.max(total);
                                        }
                                        let bound = if film > 0.0 { FILM_BOUND } else { 1.03 };
                                        assert!(total <= bound, "coat {coat} fuzz {fuzz} metal {metal} film {film} ss {subsurface} r {roughness} cr {coat_roughness} an {anisotropy} n.v {n_dot_v}: {total}");
                                        for lobe in [q.diffuse, q.fuzz, q.specular, q.coat] {
                                            assert!(lobe.weight.min_element() >= 0.0 && lobe.weight.is_finite() && lobe.dir.is_finite(), "{lobe:?}");
                                            assert!((lobe.dir.length() - 1.0).abs() < 1e-4, "{lobe:?}");
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("indirect, white, {count} combinations: largest sum of weights = {worst:.4} without a film, {worst_film:.4} with the default film at n.v >= 0.3 ({worst_film_iso:.4} without anisotropy; worst: {film_at})");
}

#[test]
fn indirect_profile_bits_gate_layers_and_absent_layers_weigh_nothing() {
    let v = view(0.6);
    let mut s = sample();
    s.base.metalness = 0.3;
    s.coat.weight = 1.0;
    s.fuzz.weight = 1.0;
    s.thin_film.weight = 1.0;
    // Weights set, bits clear: the same as the weights zeroed.
    let mut zeroed = s;
    zeroed.coat.weight = 0.0;
    zeroed.fuzz.weight = 0.0;
    zeroed.thin_film.weight = 0.0;
    let gated = layered_indirect(&s, v);
    assert_eq!(gated.coat.weight, Vec3::ZERO);
    assert_eq!(gated.fuzz.weight, Vec3::ZERO);
    assert_eq!(gated.diffuse, layered_indirect(&zeroed, v).diffuse);
    assert_eq!(gated.specular, layered_indirect(&zeroed, v).specular);
    // Each bit switches on its own layer only.
    s.profile = profile::COAT;
    let q = layered_indirect(&s, v);
    assert!(q.coat.weight.x > 0.0 && q.fuzz.weight == Vec3::ZERO);
    assert!(q.diffuse.weight.x < gated.diffuse.weight.x, "the coat takes some of the light that reached the base");
    s.profile = profile::FUZZ;
    let q = layered_indirect(&s, v);
    assert!(q.fuzz.weight.x > 0.0 && q.coat.weight == Vec3::ZERO);
    s.profile = profile::THIN_FILM;
    let q = layered_indirect(&s, v);
    assert!(q.coat.weight == Vec3::ZERO && q.fuzz.weight == Vec3::ZERO);
    assert_ne!(q.specular.weight, gated.specular.weight, "the film changes the specular colour");
    // Bits set, weights zero: nothing from the layer, nothing taken from the rest.
    s.profile = profile::COAT | profile::FUZZ | profile::THIN_FILM;
    s.coat.weight = 0.0;
    s.fuzz.weight = 0.0;
    s.thin_film.weight = 0.0;
    let q = layered_indirect(&s, v);
    assert_eq!(q.coat.weight, Vec3::ZERO);
    assert_eq!(q.fuzz.weight, Vec3::ZERO);
    assert_eq!(q.diffuse, layered_indirect(&zeroed, v).diffuse);
    assert_eq!(q.specular, layered_indirect(&zeroed, v).specular);
    // A metal has no diffuse; a fully transmissive base has none either.
    let mut m = sample();
    m.base.metalness = 1.0;
    assert_eq!(layered_indirect(&m, v).diffuse.weight, Vec3::ZERO);
    let mut tr = sample();
    tr.base.transmission_weight = 1.0;
    assert_eq!(layered_indirect(&tr, v).diffuse.weight, Vec3::ZERO);
}

#[test]
fn indirect_directions_and_roughness_follow_the_lobes() {
    let n_dot_v = 0.6;
    let v = view(n_dot_v);
    let mirror = Vec3::new(-v.x, 0.0, v.z);
    let mut s = sample();
    s.base.specular_roughness = 0.001;
    let q = layered_indirect(&s, v);
    assert_eq!(q.diffuse.dir, N);
    assert_eq!(q.diffuse.roughness, 1.0);
    assert_eq!(q.fuzz.dir, N);
    assert!((q.specular.dir - mirror).length() < 1e-3, "a near-mirror looks along the mirror direction: {}", q.specular.dir);
    assert_eq!(q.specular.roughness, 0.001);
    // A fully rough lobe looks along the normal.
    s.base.specular_roughness = 1.0;
    let q = layered_indirect(&s, v);
    assert!((q.specular.dir - N).length() < 1e-5, "{}", q.specular.dir);
    // The coat roughens the base lobe, and its own lobe uses its own normal.
    s.base.specular_roughness = 0.2;
    s.coat.weight = 1.0;
    s.coat.roughness = 0.5;
    s.coat.anisotropy = 0.0;
    s.geom.coat_normal = Vec3::new(0.2, 0.0, 1.0).normalize();
    s.profile = profile::COAT;
    let q = layered_indirect(&s, v);
    assert!(q.specular.roughness > 0.2 && q.specular.roughness <= 1.0, "{}", q.specular.roughness);
    assert_eq!(q.coat.roughness, 0.5);
    s.coat.roughness = 0.001;
    let nc = s.geom.coat_normal;
    let mirror_about_coat = 2.0 * nc.dot(v) * nc - v;
    let q = layered_indirect(&s, v);
    assert!((q.coat.dir - mirror_about_coat).length() < 1e-3, "{} vs {mirror_about_coat}", q.coat.dir);
    // A view from behind sees the other side: normals flip toward the viewer.
    let mut back = sample();
    back.geom.normal = -N;
    back.geom.coat_normal = -N;
    assert_eq!(layered_indirect(&back, v).diffuse.dir, N);
}
