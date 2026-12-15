//! Physical checks of the OpenPBR layer stack (`shaders::pbr::layered`), by integrating its
//! response over the light hemisphere. The response is radiance per lux of a directional light
//! with the cosine included, so its integral over light directions is the directional albedo
//! toward the viewer (by reciprocity of the integrand's meaning: energy out per energy in, for
//! light from everywhere): 1 for a white, lossless stack, never more.

use glam::{Vec3, Vec4};
use shaders::pbr::layered::{
    IndirectQuery, LayeredResponse, layered_emission, layered_indirect, layered_oren_nayar,
    layered_reflection, layered_snow_rt, layered_snow_rt_scattering,
};
use shaders::surface::{
    EnvLayer, EnvironmentLayerError, SurfaceSample, env, profile, validate_environment_layers,
};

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
                assert!(
                    (total - 1.0).abs() < 0.025,
                    "r {roughness} dr {diffuse_roughness} n.v {n_dot_v}: {total}"
                );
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
            assert!(
                (albedo - 1.0).abs() < 2e-3,
                "dr {dr} n.v {n_dot_v}: {albedo}"
            );
        }
    }
}

#[test]
fn an_interface_of_index_one_takes_no_grazing_energy() {
    // Guards the F90 = 1 assumption of the MaterialX throughput: at specular_weight 0 nothing
    // reflects, so a white diffuse base must return everything (it returned 0.75 at n.v 0.2).
    let mut s = sample();
    s.base.color = Vec3::ONE;
    s.base.specular_weight = 0.0;
    s.base.specular_roughness = 0.25;
    let (d, sp) = albedo(&s, view(0.2));
    assert!(sp.max_element() < 1e-9, "nothing reflects at index 1: {sp}");
    assert!((d.x - 1.0).abs() < 0.01, "grazing diffuse albedo {}", d.x);
    let (d, _) = albedo(&s, view(0.9));
    assert!((d.x - 1.0).abs() < 0.01, "{}", d.x);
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
            assert!(
                (sp.x - 1.0).abs() < 0.04,
                "r {roughness} n.v {n_dot_v}: {}",
                sp.x
            );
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
                    let v = if along_tangent {
                        v
                    } else {
                        Vec3::new(0.0, v.x, v.z)
                    };
                    let a = albedo_fine(&s, v).x;
                    eprintln!(
                        "r {roughness} anisotropy {anisotropy} n.v {n_dot_v} along tangent {along_tangent}: albedo {a:.4}"
                    );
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
    for (coat, fuzz, metal) in [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 1.0, 0.0),
        (1.0, 1.0, 1.0),
        (0.5, 0.5, 0.5),
    ] {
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
            assert!(
                total < 1.025,
                "coat {coat} fuzz {fuzz} metal {metal} n.v {n_dot_v}: {total}"
            );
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
    assert!(
        undarkened.x < bare.x && darkened.x < undarkened.x,
        "{bare} {undarkened} {darkened}"
    );
    let ratio = darkened / undarkened;
    assert!(
        ratio.z < ratio.x,
        "darkening saturates: dimmer channels darken more ({ratio})"
    );
    s.coat.color = Vec3::new(1.0, 0.5, 0.5);
    let (tinted, _) = albedo(&s, v);
    assert!(
        (tinted.x - darkened.x).abs() < 1e-4 && (tinted.y / darkened.y - 0.5).abs() < 1e-3,
        "coat colour tints the base: {tinted} vs {darkened}"
    );
}

#[test]
fn below_the_horizon_nothing_is_reflected_and_profile_bits_gate_layers() {
    let mut s = sample();
    s.coat.weight = 1.0; // weight without the profile bit: ignored
    let v = view(0.6);
    assert_eq!(
        layered_reflection(&s, Vec3::new(0.0, 0.6, -0.8), v),
        LayeredResponse::default()
    );
    let l = Vec3::new(-0.3, 0.2, 0.93).normalize();
    let without = layered_reflection(&s, l, v);
    s.coat.weight = 0.0;
    assert_eq!(
        layered_reflection(&s, l, v),
        without,
        "coat weight without PROFILE_COAT changes nothing"
    );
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

// ---- Environment layers: snow --------------------------------------------------------------

fn snow(coverage: f32, thickness: f32) -> EnvLayer {
    EnvLayer::snow(coverage, Vec3::splat(0.85), 0.5, thickness)
}

fn assert_vec_close(got: Vec3, want: Vec3, tolerance: f32, what: &str) {
    let scale = want.abs().max_element().max(1.0);
    let err = (got - want).abs().max_element();
    assert!(
        err <= tolerance * scale,
        "{what}: got {got}, want {want}, error {err} > {} · {scale}",
        tolerance
    );
}

#[test]
fn snow_two_stream_transport_has_the_right_depth_and_absorption_limits() {
    let deep = layered_snow_rt(Vec3::new(0.85, 0.9, 0.95), 2.0);
    assert_vec_close(
        deep.reflectance,
        Vec3::new(0.85, 0.9, 0.95),
        2e-5,
        "deep snow reflectance is its volume albedo",
    );
    assert!(
        deep.transmittance.max_element() < 1e-8,
        "two metres of snow is opaque: {:?}",
        deep.transmittance
    );

    let thin = layered_snow_rt(Vec3::splat(0.85), 0.002);
    let thicker = layered_snow_rt(Vec3::splat(0.85), 0.02);
    assert!(
        thin.reflectance.x < thicker.reflectance.x
            && thicker.transmittance.x < thin.transmittance.x,
        "{thin:?} {thicker:?}"
    );
    assert!(
        thin.reflectance.x + thin.transmittance.x < 1.0,
        "absorbing snow loses energy in the volume"
    );
    let conservative = layered_snow_rt(Vec3::ONE, 0.02);
    assert!(
        (conservative.reflectance.x + conservative.transmittance.x - 1.0).abs() < 2e-6,
        "non-absorbing snow partitions all energy: {conservative:?}"
    );
    assert!(
        conservative.reflectance.x > 0.85 && conservative.reflectance.x < 0.95,
        "2 cm reference snow: {conservative:?}"
    );

    // f32 rounding made the direct `(rho + 1/rho)/2` inversion degenerate within about 1e-4 of
    // unit albedo (0/0 for thin slabs). This value was found by the GPU conformance sweep.
    let near_white = layered_snow_rt(Vec3::splat(0.9997667), 0.0006);
    assert!(
        near_white.reflectance.is_finite() && near_white.transmittance.is_finite(),
        "{near_white:?}"
    );
    assert!(
        near_white.reflectance.x > 0.0 && near_white.transmittance.x > 0.0,
        "{near_white:?}"
    );

    // Extreme but finite inputs stay finite: submillimetre dustings tend to the bare substrate,
    // and huge depths or very dark snow tend to the optically deep limit rather than overflowing.
    for (color, thickness) in [
        (Vec3::splat(0.9), f32::MIN_POSITIVE),
        (Vec3::splat(0.9), 1e30),
        (Vec3::splat(f32::MIN_POSITIVE), 0.01),
        (Vec3::ZERO, 0.01),
    ] {
        let rt = layered_snow_rt(color, thickness);
        assert!(
            rt.reflectance.is_finite() && rt.transmittance.is_finite(),
            "color {color} thickness {thickness}: {rt:?}"
        );
        assert!(
            rt.reflectance.min_element() >= 0.0 && rt.transmittance.min_element() >= 0.0,
            "{rt:?}"
        );
    }
}

#[test]
fn snow_scattering_coefficient_controls_optical_depth() {
    let color = Vec3::splat(0.85);
    for thickness in [0.002, 0.02, 0.2] {
        let sparse = layered_snow_rt_scattering(color, thickness, 80.0);
        let reference = layered_snow_rt_scattering(color, thickness, 300.0);
        let dense = layered_snow_rt_scattering(color, thickness, 1200.0);
        assert!(
            sparse.reflectance.x < reference.reflectance.x
                && reference.reflectance.x <= dense.reflectance.x + 1e-7,
            "thickness {thickness}: {sparse:?} {reference:?} {dense:?}"
        );
        assert!(
            sparse.transmittance.x > reference.transmittance.x
                && reference.transmittance.x > dense.transmittance.x,
            "thickness {thickness}: {sparse:?} {reference:?} {dense:?}"
        );
    }
}

#[test]
fn snow_forward_redistribution_is_directional_reciprocal_and_energy_bounded() {
    let make = |forward_strength: f32| {
        let mut s = sample();
        s.base.color = Vec3::ZERO;
        s.base.specular_weight = 0.0;
        s.env0 = snow(1.0, 0.4);
        s.env0.roughness = 0.65;
        s.env0.forward = forward_strength;
        s.profile = profile::ENV;
        s
    };
    let v = Vec3::new(0.6, 0.0, 0.8).normalize();
    // With light arriving from the horizontal direction opposite the viewer, the continuing
    // photon direction is toward the viewer: forward scattering strengthens this direction.
    let forward_light = Vec3::new(-0.6, 0.0, 0.8).normalize();
    // Light arriving from the viewer's side continues away from the viewer and is weakened.
    let back_light = Vec3::new(0.6, 0.0, 0.8).normalize();
    let isotropic = make(0.0);
    let forward = make(0.3);
    let iso_f = layered_reflection(&isotropic, forward_light, v).diffuse.x;
    let iso_b = layered_reflection(&isotropic, back_light, v).diffuse.x;
    let fwd_f = layered_reflection(&forward, forward_light, v).diffuse.x;
    let fwd_b = layered_reflection(&forward, back_light, v).diffuse.x;
    assert!(
        fwd_f > iso_f * 1.05,
        "forward direction: isotropic {iso_f}, forward {fwd_f}"
    );
    assert!(
        fwd_b < iso_b * 0.95,
        "backward direction: isotropic {iso_b}, forward {fwd_b}"
    );

    // The correction is reciprocal in l and v: swapping the forward-light and view directions
    // keeps the same tangent correlation and therefore the same redistribution factor.
    let swapped = layered_reflection(&forward, v, forward_light).diffuse;
    assert_vec_close(
        swapped,
        layered_reflection(&forward, forward_light, v).diffuse,
        2e-6,
        "forward redistribution reciprocity",
    );

    // Indirect snow is intentionally unchanged: the first-order correction has zero
    // cosine-weighted hemispherical mean before interface selection, so no separate indirect lobe
    // is needed for it.
    assert_eq!(
        layered_indirect(&forward, v),
        layered_indirect(&isotropic, v)
    );

    // Measure the directional albedo with the same moderately coarse furnace grid used by the
    // grazing snow test. The correction may redistribute through the direction-selective rough
    // interface, but it must not create energy.
    fn albedo_coarse(s: &SurfaceSample, v: Vec3) -> Vec3 {
        let (nc, np) = (120, 120);
        let mut sum = Vec3::ZERO;
        for i in 0..nc {
            let cz = (i as f32 + 0.5) / nc as f32;
            let sn = (1.0 - cz * cz).sqrt();
            for j in 0..np {
                let phi = (j as f32 + 0.5) / np as f32 * std::f32::consts::TAU;
                let l = Vec3::new(sn * phi.cos(), sn * phi.sin(), cz);
                sum += layered_reflection(s, l, v).total();
            }
        }
        sum * std::f32::consts::TAU / (nc * np) as f32
    }
    let mut rows = String::new();
    for nv in [0.2, 0.55, 0.9] {
        let vv = view(nv);
        let a0 = albedo_coarse(&isotropic, vv);
        let a1 = albedo_coarse(&forward, vv);
        rows.push_str(&format!(
            "n.v {nv}: isotropic {a0:?}, forward0.3 {a1:?}, delta {:?}\n",
            a1 - a0
        ));
        assert!(
            a1.is_finite() && a1.min_element() >= 0.0 && a1.max_element() <= 1.04,
            "n.v {nv}: forward furnace {a1}"
        );
        assert!(
            (a1 - a0).abs().max_element() < 0.035,
            "forward redistribution is hemispherically near-neutral through the interface, n.v {nv}: {a0} -> {a1}"
        );
    }
    eprintln!("snow forward redistribution directional albedo:\n{rows}");
}

// Guards against filtering ice highlights along with scattered snow light.
#[test]
fn snow_volume_normal_keeps_the_ice_highlight() {
    let mut s = sample();
    s.env0 = snow(1.0, 0.1);
    s.env0.normal = Vec3::new(0.3, 0.0, 1.0).normalize();
    s.profile = profile::ENV;
    let l = Vec3::new(0.6, 0.0, 0.8);
    let v = view(0.55);
    let interface = layered_reflection(&s, l, v);
    s.env0.volume_normal = Vec3::Z;
    let volume = layered_reflection(&s, l, v);
    assert_vec_close(interface.specular, volume.specular, 1e-6, "same ice highlight");
    assert!((interface.diffuse - volume.diffuse).length() > 1e-3);
}

// A Lambert lobe about a tilted volume or grain normal is only partly inside the interface
// hemisphere. The indirect weight has to follow that clip, or a wide sky keeps energy the
// direct response never returns. An aligned volume stays on the inherited path.
#[test]
fn tilted_volume_and_grains_keep_the_wide_sky_average() {
    fn deep_snow() -> SurfaceSample {
        let mut s = sample();
        s.base.color = Vec3::ZERO;
        s.base.specular_weight = 0.0;
        s.env0 = snow(1.0, 0.5);
        s.env0.color = Vec3::ONE;
        s.env0.roughness = 0.92;
        s.env0.normal = Vec3::Z;
        s.profile = profile::ENV;
        s
    }
    fn diffuse_upper(s: &SurfaceSample, v: Vec3) -> Vec3 {
        let (nc, np) = (160, 160);
        let mut sum = Vec3::ZERO;
        for i in 0..nc {
            let cz = (i as f32 + 0.5) / nc as f32;
            let sn = (1.0 - cz * cz).sqrt();
            for j in 0..np {
                let phi = (j as f32 + 0.5) / np as f32 * std::f32::consts::TAU;
                let l = Vec3::new(sn * phi.cos(), sn * phi.sin(), cz);
                sum += layered_reflection(s, l, v).diffuse;
            }
        }
        sum * std::f32::consts::TAU / (nc * np) as f32
    }

    let v = view(0.65);
    let light = Vec3::new(0.2, 0.1, 0.9).normalize();
    let aligned = deep_snow();
    let mut explicit = aligned;
    explicit.env0.volume_normal = Vec3::Z * 4.0;
    assert_vec_close(
        layered_reflection(&explicit, light, v).total(),
        layered_reflection(&aligned, light, v).total(),
        1e-5,
        "an aligned volume normal matches the inherited one",
    );
    assert_vec_close(
        layered_indirect(&explicit, v).diffuse.weight,
        layered_indirect(&aligned, v).diffuse.weight,
        1e-5,
        "an aligned volume normal keeps the sky weight",
    );

    let tilt = 58.0_f32.to_radians();
    let nv = Vec3::new(tilt.sin(), 0.0, tilt.cos());
    let mut tilted = aligned;
    tilted.env0.volume_normal = nv;
    let horizon = 0.5 * (1.0 + nv.dot(Vec3::Z));
    let w0 = layered_indirect(&aligned, v).diffuse.weight;
    let w1 = layered_indirect(&tilted, v).diffuse.weight;
    assert_vec_close(w1, w0 * horizon, 2e-4, "sky weight follows the clipped volume lobe");
    assert!(
        (layered_indirect(&tilted, v).env0.weight - layered_indirect(&aligned, v).env0.weight)
            .abs()
            .max_element()
            < 1e-5,
        "the volume normal does not move the ice lobe"
    );

    let d0 = diffuse_upper(&aligned, v);
    let d1 = diffuse_upper(&tilted, v);
    let ratio = d1.x / d0.x;
    assert!(
        (ratio - horizon).abs() < 0.04,
        "direct integral {ratio:.4} vs horizon {horizon:.4} (aligned {d0}, tilted {d1})"
    );

    // Full grain coverage on a steep face. The sky weight and the direct integral move
    // together, and the tilt does not create energy relative to the flat aggregate.
    let face = Vec3::new(65.0_f32.to_radians().sin(), 0.04, 65.0_f32.to_radians().cos()).normalize();
    let mut grains = aligned;
    grains.env0.interface_facets[0] = (face * 0.2).extend(0.92);
    grains.env0.grain_coverage = Vec4::new(1.0, 0.0, 0.0, 0.0);
    let wg = layered_indirect(&grains, v).diffuse.weight;
    let dg = diffuse_upper(&grains, v);
    let sky_ratio = wg.x / w0.x;
    let sun_ratio = dg.x / d0.x;
    assert!(
        (sky_ratio - sun_ratio).abs() < 0.06,
        "full-coverage grain sky {sky_ratio:.4} vs direct {sun_ratio:.4}"
    );
    assert!(
        sky_ratio < 0.98 && sun_ratio < 0.98,
        "a steep grain must not add energy: sky {sky_ratio:.4} sun {sun_ratio:.4}"
    );
}

// A crystal face is a share of the ice reflection, not an extra light. The same normal and
// roughness must reproduce the smooth lobe; a face on the half vector is brighter, and a face
// turned away from it is darker.
#[test]
fn snow_crystal_face_reallocates_the_ice_reflection() {
    let mut s = sample();
    s.env0 = snow(1.0, 0.2);
    s.env0.normal = Vec3::Z;
    s.env0.roughness = 0.45;
    s.profile = profile::ENV;
    let l = Vec3::new(0.15, 0.0, 0.9).normalize();
    let v = view(0.85);
    let plain = layered_reflection(&s, l, v);
    let plain_indirect = layered_indirect(&s, v);

    s.env0.interface_facets[0] = (Vec3::Z * 0.37).extend(0.45);
    s.env0.grain_coverage = Vec4::new(0.5, 0.0, 0.0, 0.0);
    let matched = layered_reflection(&s, l, v);
    assert_vec_close(matched.specular, plain.specular, 2e-5, "matching face keeps the highlight");
    assert_vec_close(matched.diffuse, plain.diffuse, 2e-5, "matching face keeps the volume");
    let matched_indirect = layered_indirect(&s, v);
    assert_vec_close(
        matched_indirect.env0.weight,
        plain_indirect.env0.weight,
        2e-5,
        "matching face keeps the indirect ice lobe",
    );

    let h = (l + v).normalize();
    s.env0.interface_facets[0] = (h * 0.3).extend(0.08);
    let aligned = layered_reflection(&s, l, v);
    assert!(
        aligned.specular.x > plain.specular.x * 2.0,
        "aligned face is the brighter highlight: {} vs {}",
        aligned.specular.x,
        plain.specular.x
    );

    s.env0.interface_facets[0] = (h * 0.15).extend(0.08);
    s.env0.interface_facets[1] = (h * 0.15).extend(0.08);
    let split = layered_reflection(&s, l, v);
    assert_vec_close(
        split.specular,
        aligned.specular,
        2e-5,
        "two coincident faces match one face of the summed area",
    );
    assert_vec_close(
        split.diffuse,
        aligned.diffuse,
        2e-5,
        "two coincident faces match the volume of the summed area",
    );
    s.env0.interface_facets[1] = Vec4::ZERO;

    let away = Vec3::new(0.92, 0.0, 0.39).normalize();
    assert!(away.dot(l) > 0.0);
    s.env0.interface_facets[0] = (away * 0.3).extend(0.08);
    let missed = layered_reflection(&s, l, v);
    assert!(
        missed.specular.x < plain.specular.x * 0.85,
        "a missed face returns less ice reflection: {} vs {}",
        missed.specular.x,
        plain.specular.x
    );

    s.env0.interface_facets[0] = Vec4::new(1.5, 0.0, 0.0, 0.1);
    assert!(validate_environment_layers(&s).is_err());
    assert_eq!(layered_reflection(&s, l, v).total(), Vec3::ZERO);

    s.env0 = snow(1.0, 0.2);
    s.env0.normal = Vec3::Z;
    s.env0.interface_facets[0] = (Vec3::Z * 0.6).extend(0.2);
    s.env0.interface_facets[1] = (Vec3::Z * 0.6).extend(0.2);
    assert!(validate_environment_layers(&s).is_err());
    assert_eq!(layered_reflection(&s, l, v).total(), Vec3::ZERO);
}

#[test]
fn snow_layer_normals_shade_the_snow_without_rotating_the_substrate() {
    let tilted_n = Vec3::new(0.45, 0.0, 1.0).normalize();
    let make = |layer_normal: Vec3| {
        let mut s = sample();
        s.base.color = Vec3::new(0.2, 0.5, 0.8);
        s.base.specular_roughness = 0.3;
        s.env0 = snow(0.5, 0.012);
        s.env0.normal = layer_normal;
        s.profile = profile::ENV;
        s
    };
    let inherited = make(Vec3::ZERO);
    let tilted = make(tilted_n);
    let l = Vec3::new(0.5, 0.0, 0.8).normalize();
    let v = view(0.55);
    let ri = layered_reflection(&inherited, l, v);
    let rt = layered_reflection(&tilted, l, v);
    assert!(
        (rt.total() - ri.total()).abs().max_element() > 1e-4,
        "a snow interface normal changes snow shading: {ri:?} -> {rt:?}"
    );
    let qi = layered_indirect(&inherited, v);
    let qt = layered_indirect(&tilted, v);
    assert!(
        (qt.env0.dir - qi.env0.dir).length() > 0.05,
        "the environment specular lobe follows the snow normal: {:?} -> {:?}",
        qi.env0.dir,
        qt.env0.dir
    );
    // Arbitrary finite nonzero normals are normalized by response code; scaling does not change
    // the result beyond a few floating-point rounding steps.
    let scaled = make(tilted_n * 17.0);
    let rs = layered_reflection(&scaled, l, v);
    assert_vec_close(rs.total(), rt.total(), 2e-6, "snow normal scale invariance");
}

#[test]
fn environment_layer_validation_is_strict_and_unsupported_kinds_fail_loudly() {
    let mut s = sample();
    s.profile = profile::ENV;
    s.env0 = snow(0.7, 0.05);
    s.env1 = snow(0.0, 0.05);
    assert_eq!(validate_environment_layers(&s), Ok(()));

    s.env1 = EnvLayer {
        kind: env::WET,
        coverage: 0.2,
        ..Default::default()
    };
    assert_eq!(
        validate_environment_layers(&s),
        Err(EnvironmentLayerError::UnsupportedKind {
            layer: 1,
            kind: env::WET
        })
    );
    // An inactive unsupported kind carries no meaning yet and is ignored, as is everything when
    // PROFILE_ENV is clear. Once it has positive coverage it is a hard error, never a fallback.
    s.env1.coverage = 0.0;
    assert_eq!(validate_environment_layers(&s), Ok(()));
    s.env1.coverage = f32::NAN;
    s.profile = 0;
    assert_eq!(validate_environment_layers(&s), Ok(()));
    // ENV_NONE has no layer at all, so even its coverage field is an unused payload.
    s.profile = profile::ENV;
    s.env1.kind = env::NONE;
    assert_eq!(validate_environment_layers(&s), Ok(()));

    s.env1 = snow(0.5, 0.0);
    assert_eq!(
        validate_environment_layers(&s),
        Err(EnvironmentLayerError::InvalidThickness {
            layer: 1,
            value: 0.0
        })
    );
    for bad in [-0.1, 1.2, f32::NAN, f32::INFINITY] {
        s.env1 = snow(bad, 0.1);
        assert!(
            matches!(
                validate_environment_layers(&s),
                Err(EnvironmentLayerError::InvalidCoverage { layer: 1, .. })
            ),
            "coverage {bad}"
        );
    }
    for bad in [-0.1, 1.1, f32::NAN, f32::INFINITY] {
        s.env1 = snow(0.5, 0.1);
        s.env1.color.y = bad;
        assert!(
            matches!(
                validate_environment_layers(&s),
                Err(EnvironmentLayerError::InvalidColor {
                    layer: 1,
                    channel: 1,
                    ..
                })
            ),
            "colour channel {bad}"
        );
        s.env1 = snow(0.5, 0.1);
        s.env1.roughness = bad;
        assert!(
            matches!(
                validate_environment_layers(&s),
                Err(EnvironmentLayerError::InvalidRoughness { layer: 1, .. })
            ),
            "roughness {bad}"
        );
    }
    for bad in [0.8, 2.1, f32::NAN, f32::INFINITY] {
        s.env1 = snow(0.5, 0.1);
        s.env1.ior = bad;
        assert!(
            matches!(
                validate_environment_layers(&s),
                Err(EnvironmentLayerError::InvalidIor { layer: 1, .. })
            ),
            "ior {bad}"
        );
    }
    for bad in [0.0, -0.1, f32::NAN, f32::INFINITY] {
        s.env1 = snow(0.5, bad);
        assert!(
            matches!(
                validate_environment_layers(&s),
                Err(EnvironmentLayerError::InvalidThickness { layer: 1, .. })
            ),
            "thickness {bad}"
        );
    }
    for bad in [0.0, -0.1, f32::NAN, f32::INFINITY] {
        s.env1 = snow(0.5, 0.1);
        s.env1.scattering = bad;
        assert!(
            matches!(
                validate_environment_layers(&s),
                Err(EnvironmentLayerError::InvalidScattering { layer: 1, .. })
            ),
            "scattering {bad}"
        );
    }
    for bad in [-0.1, 1.1, f32::NAN, f32::INFINITY] {
        s.env1 = snow(0.5, 0.1);
        s.env1.forward = bad;
        assert!(
            matches!(
                validate_environment_layers(&s),
                Err(EnvironmentLayerError::InvalidForward { layer: 1, .. })
            ),
            "forward {bad}"
        );
    }
    s.env1 = snow(0.5, 0.1);
    s.env1.normal = Vec3::new(0.0, f32::NAN, 1.0);
    assert!(matches!(
        validate_environment_layers(&s),
        Err(EnvironmentLayerError::InvalidNormal {
            layer: 1,
            channel: 1,
            ..
        })
    ));
}

#[test]
fn active_unsupported_environment_layers_are_poisoned_not_faked() {
    let mut s = sample();
    s.emission = Vec3::splat(10.0);
    s.profile = profile::ENV;
    s.env0 = EnvLayer {
        kind: env::FROST,
        coverage: 1.0,
        ..Default::default()
    };
    assert!(matches!(
        validate_environment_layers(&s),
        Err(EnvironmentLayerError::UnsupportedKind {
            layer: 0,
            kind: env::FROST
        })
    ));
    let lit = layered_reflection(&s, Vec3::new(0.2, 0.1, 1.0).normalize(), view(0.7));
    assert_eq!(
        lit,
        LayeredResponse::default(),
        "unsupported layers must not fall back to another model"
    );
    let q = layered_indirect(&s, view(0.7));
    assert_eq!(q.albedo(), Vec3::ZERO);
    assert_eq!(layered_emission(&s, view(0.7)), Vec3::ZERO);

    // Positive-coverage snow with zero thickness is malformed input, not a dusting approximation.
    s.env0 = snow(1.0, 0.0);
    assert_eq!(
        layered_reflection(&s, Vec3::Z, view(0.7)),
        LayeredResponse::default()
    );
    // So is coverage outside [0, 1]; it is never clamped into a valid-looking partial layer.
    s.env0 = snow(1.2, 0.1);
    assert_eq!(
        layered_reflection(&s, Vec3::Z, view(0.7)),
        LayeredResponse::default()
    );
    assert_eq!(layered_emission(&s, view(0.7)), Vec3::ZERO);
}

#[test]
fn env_none_leaves_every_layer_behaviour_bit_exactly_unchanged() {
    let mut s = sample();
    s.base.metalness = 0.25;
    s.base.specular_roughness = 0.45;
    s.coat.weight = 0.7;
    s.coat.roughness = 0.25;
    s.fuzz.weight = 0.4;
    s.thin_film.weight = 0.3;
    s.emission = Vec3::new(3.0, 4.0, 5.0);
    s.profile = profile::COAT | profile::FUZZ | profile::THIN_FILM;
    let l = Vec3::new(-0.2, 0.3, 1.0).normalize();
    let v = view(0.43);
    let direct_without = layered_reflection(&s, l, v);
    let indirect_without = layered_indirect(&s, v);
    let emission_without = layered_emission(&s, v);

    // Even positive coverage on ENV_NONE means "no layer": the kind, not the unused payload,
    // determines absence. This keeps sparse layer streams free to leave payload fields untouched.
    s.env0 = EnvLayer {
        kind: env::NONE,
        coverage: 0.8,
        color: Vec3::new(0.1, 0.2, 0.3),
        roughness: 0.9,
        ior: 1.7,
        thickness: 2.0,
        normal: Vec3::ZERO,
        volume_normal: Vec3::ZERO,
        scattering: 300.0,
        interface_facets: [Vec4::ZERO; 4],
        grain_coverage: Vec4::ZERO,
        grain_forward: 0.0,
        forward: 0.0,
    };
    s.env1 = s.env0;
    s.profile |= profile::ENV;
    assert_eq!(layered_reflection(&s, l, v), direct_without);
    let q = layered_indirect(&s, v);
    assert_eq!(q.diffuse, indirect_without.diffuse);
    assert_eq!(q.fuzz, indirect_without.fuzz);
    assert_eq!(q.specular, indirect_without.specular);
    assert_eq!(q.coat, indirect_without.coat);
    assert_eq!(q.env0.weight, Vec3::ZERO);
    assert_eq!(q.env1.weight, Vec3::ZERO);
    assert_eq!(layered_emission(&s, v), emission_without);

    // Active snow payloads without PROFILE_ENV are likewise inert.
    s.env0 = snow(1.0, 0.1);
    s.profile &= !profile::ENV;
    assert_eq!(layered_reflection(&s, l, v), direct_without);
    assert_eq!(layered_emission(&s, v), emission_without);
}

#[test]
fn snow_coverage_is_exact_horizontal_interpolation_direct_and_indirect() {
    let mut base = sample();
    base.base.color = Vec3::new(0.45, 0.3, 0.18);
    base.base.metalness = 0.2;
    base.base.specular_roughness = 0.35;
    base.coat.weight = 0.6;
    base.coat.roughness = 0.3;
    base.fuzz.weight = 0.25;
    base.thin_film.weight = 0.2;
    base.profile = profile::COAT | profile::FUZZ | profile::THIN_FILM;
    let l = Vec3::new(0.35, -0.2, 1.0).normalize();
    let v = view(0.43);
    let at = |c: f32| {
        let mut s = base;
        s.profile |= profile::ENV;
        s.env0 = snow(c, 0.025);
        s
    };
    let r0 = layered_reflection(&at(0.0), l, v);
    let r1 = layered_reflection(&at(1.0), l, v);
    let q0 = layered_indirect(&at(0.0), v);
    let q1 = layered_indirect(&at(1.0), v);
    for c in [0.13, 0.5, 0.87] {
        let rc = layered_reflection(&at(c), l, v);
        assert_vec_close(
            rc.diffuse,
            r0.diffuse * (1.0 - c) + r1.diffuse * c,
            2e-5,
            "direct diffuse coverage interpolation",
        );
        assert_vec_close(
            rc.specular,
            r0.specular * (1.0 - c) + r1.specular * c,
            2e-5,
            "direct specular coverage interpolation",
        );
        let qc = layered_indirect(&at(c), v);
        assert_vec_close(
            qc.albedo(),
            q0.albedo() * (1.0 - c) + q1.albedo() * c,
            2e-5,
            "indirect albedo coverage interpolation",
        );
        assert_vec_close(
            qc.env0.weight,
            q0.env0.weight * (1.0 - c) + q1.env0.weight * c,
            2e-5,
            "snow interface coverage interpolation",
        );
    }
}

#[test]
fn thin_snow_couples_to_the_substrate_and_deep_snow_occludes_it() {
    let make = |base_color: Vec3, thickness: f32| {
        let mut s = sample();
        s.base.color = base_color;
        s.base.specular_weight = 0.0; // isolate the substrate's diffuse coupling in this check
        s.env0 = snow(1.0, thickness);
        s.profile = profile::ENV;
        s
    };
    let l = Vec3::new(0.15, 0.2, 1.0).normalize();
    let v = view(0.62);
    let black_thin = layered_reflection(&make(Vec3::ZERO, 0.004), l, v).diffuse;
    let white_thin = layered_reflection(&make(Vec3::ONE, 0.004), l, v).diffuse;
    assert!(
        white_thin.x > black_thin.x * 1.2 + 1e-4,
        "thin snow transmits to the substrate: black {black_thin}, white {white_thin}"
    );
    let black_deep = layered_reflection(&make(Vec3::ZERO, 0.4), l, v).diffuse;
    let white_deep = layered_reflection(&make(Vec3::ONE, 0.4), l, v).diffuse;
    assert!(
        (white_deep - black_deep).abs().max_element() < 2e-4,
        "deep snow hides the substrate: black {black_deep}, white {white_deep}"
    );
}

#[test]
fn snow_stays_finite_and_energy_bounded_at_grazing_angles() {
    // A coarse furnace integral is enough here: the snow interface in these cases is rough
    // (0.35 or 0.8), so 120×120 midpoint directions resolve it. The bound is the same measured
    // GGX-fit bound as the layer stack without snow, not a loose pass/fail placeholder.
    fn albedo_coarse(s: &SurfaceSample, v: Vec3) -> Vec3 {
        let (nc, np) = (120, 120);
        let mut sum = Vec3::ZERO;
        for i in 0..nc {
            let cz = (i as f32 + 0.5) / nc as f32;
            let sn = (1.0 - cz * cz).sqrt();
            for j in 0..np {
                let phi = (j as f32 + 0.5) / np as f32 * std::f32::consts::TAU;
                let l = Vec3::new(sn * phi.cos(), sn * phi.sin(), cz);
                sum += layered_reflection(s, l, v).total();
            }
        }
        sum * std::f32::consts::TAU / (nc * np) as f32
    }

    let mut worst = 0.0f32;
    for coverage in [0.35, 1.0] {
        for thickness in [0.0015, 0.03, 0.5] {
            for roughness in [0.35, 0.8] {
                for n_dot_v in [0.03, 0.2, 0.8] {
                    let mut s = sample();
                    s.base.color = Vec3::ONE;
                    s.base.specular_roughness = 0.5;
                    s.env0 = snow(coverage, thickness);
                    s.env0.roughness = roughness;
                    s.profile = profile::ENV;
                    assert_eq!(validate_environment_layers(&s), Ok(()));
                    let a = albedo_coarse(&s, view(n_dot_v));
                    assert!(
                        a.is_finite() && a.min_element() >= 0.0,
                        "coverage {coverage} thickness {thickness} roughness {roughness} n.v {n_dot_v}: {a}"
                    );
                    worst = worst.max(a.max_element());
                    assert!(
                        a.max_element() <= 1.04,
                        "coverage {coverage} thickness {thickness} roughness {roughness} n.v {n_dot_v}: albedo {a}"
                    );
                }
            }
        }
    }
    // Absorbing and spectrally coloured snow use the same contract. Colour is not a tint of the
    // substrate: every channel still has to stay inside the white furnace bound.
    for snow_color in [Vec3::splat(0.85), Vec3::new(0.75, 0.86, 0.98)] {
        for thickness in [0.0015, 0.03, 0.5] {
            for roughness in [0.35, 0.8] {
                for n_dot_v in [0.03, 0.2, 0.8] {
                    let mut s = sample();
                    s.base.color = Vec3::ONE;
                    s.base.specular_roughness = 0.5;
                    s.env0 = snow(0.75, thickness);
                    s.env0.color = snow_color;
                    s.env0.roughness = roughness;
                    s.profile = profile::ENV;
                    let a = albedo_coarse(&s, view(n_dot_v));
                    worst = worst.max(a.max_element());
                    assert!(
                        a.is_finite() && a.min_element() >= 0.0 && a.max_element() <= 1.04,
                        "coloured snow {snow_color} thickness {thickness} roughness {roughness} n.v {n_dot_v}: {a}"
                    );
                }
            }
        }
    }

    // The coat and fuzz ordering is part of the energy test too. Thin film keeps the pre-existing
    // documented MaterialX fit overshoot; the looser 1.2 bound is a regression check that snow
    // does not make that known gap worse, not a claim that the film model is ideal.
    for (coat, fuzz) in [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
        for n_dot_v in [0.1, 0.5, 0.9] {
            let mut s = sample();
            s.base.color = Vec3::ONE;
            s.base.specular_roughness = 0.4;
            s.coat.weight = coat;
            s.coat.roughness = 0.3;
            s.fuzz.weight = fuzz;
            s.fuzz.color = Vec3::ONE;
            s.env0 = snow(0.75, 0.02);
            s.profile = profile::COAT | profile::FUZZ | profile::ENV;
            let a = albedo_coarse(&s, view(n_dot_v));
            worst = worst.max(a.max_element());
            assert!(
                a.max_element() <= 1.04,
                "snow with coat {coat} fuzz {fuzz} n.v {n_dot_v}: {a}"
            );
        }
    }
    let mut worst_film = 0.0f32;
    for n_dot_v in [0.1, 0.5, 0.9] {
        let mut s = sample();
        s.base.color = Vec3::ONE;
        s.base.specular_roughness = 0.4;
        s.thin_film.weight = 1.0;
        s.thin_film.thickness = 0.5;
        s.thin_film.ior = 1.4;
        s.env0 = snow(0.75, 0.02);
        s.profile = profile::THIN_FILM | profile::ENV;
        let a = albedo_coarse(&s, view(n_dot_v));
        worst_film = worst_film.max(a.max_element());
        assert!(
            a.is_finite() && a.min_element() >= 0.0 && a.max_element() <= 1.2,
            "snow with thin film n.v {n_dot_v}: {a}"
        );
    }
    eprintln!("snow grazing furnace: worst albedo {worst:.4}, with a thin film {worst_film:.4}");
}

#[test]
fn snow_is_over_coat_and_thin_film_but_under_fuzz() {
    let mut s = sample();
    s.base.specular_roughness = 0.25;
    s.coat.weight = 1.0;
    s.coat.roughness = 0.15;
    s.fuzz.weight = 0.8;
    s.fuzz.color = Vec3::ONE;
    s.thin_film.weight = 0.5;
    s.profile = profile::COAT | profile::FUZZ | profile::THIN_FILM;
    let v = view(0.55);
    let before = layered_indirect(&s, v);
    s.env0 = snow(1.0, 0.015);
    s.profile |= profile::ENV;
    let after = layered_indirect(&s, v);

    assert_eq!(
        after.fuzz, before.fuzz,
        "fuzz is above the environment layer, so its own lobe is unchanged"
    );
    assert!(
        after.coat.weight.x < before.coat.weight.x,
        "snow covers and attenuates the coat: {before:?} -> {after:?}"
    );
    assert!(
        after.specular.weight.x < before.specular.weight.x,
        "snow covers the base/thin-film specular"
    );
    assert!(
        after.env0.weight.x > 0.0,
        "the snow interface has its own indirect specular lobe"
    );

    // A second, deep upper snow layer covers the first one: env1 attenuates env0's interface.
    let lower_only = after;
    s.env1 = snow(1.0, 0.5);
    let both = layered_indirect(&s, v);
    assert!(
        both.env0.weight.x < lower_only.env0.weight.x * 0.01,
        "env1 is above env0: {:?} vs {:?}",
        both.env0.weight,
        lower_only.env0.weight
    );
    assert!(both.env1.weight.x > 0.0);

    // The same ordering holds in the direct path: once the upper layer is optically deep, changing
    // the lower layer cannot change the visible response. If env0 were incorrectly applied over
    // env1, the red lower layer instead becomes visible.
    let l = Vec3::new(0.25, 0.2, 1.0).normalize();
    let mut upper_only = sample();
    upper_only.env1 = snow(1.0, 0.5);
    upper_only.profile = profile::ENV;
    let mut lower_red = upper_only;
    lower_red.env0 = snow(1.0, 0.2);
    lower_red.env0.color = Vec3::new(0.9, 0.05, 0.05);
    let direct_upper = layered_reflection(&upper_only, l, v);
    let direct_lower_red = layered_reflection(&lower_red, l, v);
    assert_vec_close(
        direct_lower_red.diffuse,
        direct_upper.diffuse,
        1e-5,
        "direct env ordering diffuse",
    );
    assert_vec_close(
        direct_lower_red.specular,
        direct_upper.specular,
        1e-5,
        "direct env ordering specular",
    );
}

#[test]
fn snow_attenuates_emission_by_coverage_and_thickness() {
    let mut s = sample();
    s.emission = Vec3::new(10.0, 20.0, 30.0);
    let v = view(0.8);
    let bare = layered_emission(&s, v);
    s.profile = profile::ENV;
    s.env0 = snow(1.0, 0.05);
    let covered = layered_emission(&s, v);
    assert!(
        covered.x < bare.x * 0.1 && covered.x > 0.0,
        "5 cm of snow transmits little emission: {covered} from {bare}"
    );
    s.env0 = snow(0.5, 0.05);
    let half = layered_emission(&s, v);
    assert_vec_close(
        half,
        bare * 0.5 + covered * 0.5,
        2e-5,
        "emission coverage interpolation",
    );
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
        out.push((
            if r < 0.2 {
                "white metal r0.1"
            } else {
                "white metal r0.5"
            },
            s,
        ));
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
    let mut s = base(Vec3::new(0.25, 0.2, 0.15), 0.4);
    s.env0 = snow(1.0, 0.3);
    s.profile = profile::ENV;
    out.push(("deep snow, full coverage", s));
    let mut s = base(Vec3::new(0.35, 0.25, 0.15), 0.4);
    s.env0 = snow(0.45, 0.006);
    s.profile = profile::ENV;
    out.push(("thin snow, partial coverage", s));
    let mut s = base(Vec3::new(0.8, 0.65, 0.45), 0.25);
    s.base.metalness = 0.8;
    s.coat.weight = 0.7;
    s.coat.roughness = 0.2;
    s.env0 = snow(0.75, 0.02);
    s.profile = profile::COAT | profile::ENV;
    out.push(("snow over coated metal", s));
    let mut s = base(Vec3::new(0.45, 0.35, 0.25), 0.5);
    s.base.transmission_weight = 0.35;
    s.base.subsurface_weight = 0.6;
    s.base.subsurface_color = Vec3::new(0.8, 0.55, 0.35);
    s.env0 = snow(0.65, 0.012);
    s.profile = profile::ENV;
    out.push(("snow over transmitting subsurface", s));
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
/// - white dielectric r0.1 (4.9 %) and coated dielectric (6.7 %, a coat of alpha 0.01): the dielectric
///   albedo is the Fresnel-free fit A + B (the same fit as the metal's) times the exact Fresnel at one
///   effective angle (`mx_dielectric_fresnel_angle`), so at a near-mirror roughness and grazing view it
///   inherits the metal's 7 % error; before that (Schlick's F0·A + F90·B) the dielectric also missed
///   the exact Fresnel by 20 % at 60 degrees, and every other dielectric row here is within 1.3 % at
///   grazing views. The sums are 1 at most (weights clamp), the integrals up to 1.049.
/// - thin film (18 % dielectric, 11 % metal): MaterialX's mirror-roughness blend takes the Airy
///   reflectance at n·v (0.538) as the albedo of a lobe whose Fresnel varies fast across its width
///   at grazing incidence (the direct integral of the specular is 0.301 against 0.482); it is
///   good (within 2.5 % dielectric, 5 % metal) from n·v 0.3.
const INDIRECT_TOLERANCE: [(&str, f32, f32); 18] = [
    ("white dielectric r0.1", 0.023, 0.074),
    ("white dielectric r0.5", 0.015, 0.012),
    ("white dielectric r1.0", 0.010, 0.010),
    ("coloured dielectric r0.3 dr0.5", 0.020, 0.032),
    ("white metal r0.1", 0.010, 0.103),
    ("white metal r0.5", 0.014, 0.012),
    ("coated dielectric", 0.042, 0.100),
    ("coated metal, darkening", 0.041, 0.052),
    ("fuzz", 0.013, 0.006),
    ("thin film dielectric", 0.037, 0.275),
    ("thin film metal", 0.074, 0.161),
    ("subsurface", 0.017, 0.019),
    ("subsurface thin-walled", 0.017, 0.019),
    ("partial transmission", 0.020, 0.032),
    ("deep snow, full coverage", 0.020, 0.025),
    ("thin snow, partial coverage", 0.018, 0.018),
    ("snow over coated metal", 0.025, 0.035),
    ("snow over transmitting subsurface", 0.015, 0.015),
];

#[test]
fn indirect_weights_sum_to_the_directional_albedo() {
    let mut worst_all = 0.0f32;
    for (name, s) in indirect_materials() {
        let &(_, tol_mid, tol_grazing) = INDIRECT_TOLERANCE
            .iter()
            .find(|t| t.0 == name)
            .unwrap_or_else(|| panic!("no tolerance for {name}"));
        let mut worst = (0.0f32, 0.0f32, Vec3::ZERO, Vec3::ZERO);
        for n_dot_v in INDIRECT_VIEWS {
            let v = view(n_dot_v);
            let direct = albedo_fine(&s, v);
            let indirect = indirect_sum(&layered_indirect(&s, v));
            let err = (indirect - direct).abs().max_element();
            let tol = if n_dot_v < 0.2 { tol_grazing } else { tol_mid };
            assert!(
                err <= tol,
                "{name} n.v {n_dot_v}: indirect {indirect} vs integral {direct}, error {err} > {tol}"
            );
            if err > worst.0 {
                worst = (err, n_dot_v, direct, indirect);
            }
        }
        eprintln!(
            "{name:<32} worst |indirect - integral| = {:.4} at n.v {} (integral {:?}, indirect {:?})",
            worst.0, worst.1, worst.2, worst.3
        );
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
                                        s.profile =
                                            profile::COAT | profile::FUZZ | profile::THIN_FILM;
                                        let q = layered_indirect(&s, view(n_dot_v));
                                        let total = q.albedo().max_element();
                                        count += 1;
                                        if film > 0.0 {
                                            if total > worst_film {
                                                film_at = format!(
                                                    "coat {coat} fuzz {fuzz} metal {metal} ss {subsurface} r {roughness} cr {coat_roughness} an {anisotropy} n.v {n_dot_v}"
                                                );
                                            }
                                            worst_film = worst_film.max(total);
                                            if anisotropy == 0.0 {
                                                worst_film_iso = worst_film_iso.max(total);
                                            }
                                        } else {
                                            worst = worst.max(total);
                                        }
                                        let bound = if film > 0.0 { FILM_BOUND } else { 1.03 };
                                        assert!(
                                            total <= bound,
                                            "coat {coat} fuzz {fuzz} metal {metal} film {film} ss {subsurface} r {roughness} cr {coat_roughness} an {anisotropy} n.v {n_dot_v}: {total}"
                                        );
                                        for lobe in
                                            [q.diffuse, q.fuzz, q.specular, q.coat, q.env0, q.env1]
                                        {
                                            assert!(
                                                lobe.weight.min_element() >= 0.0
                                                    && lobe.weight.is_finite()
                                                    && lobe.dir.is_finite(),
                                                "{lobe:?}"
                                            );
                                            assert!(
                                                (lobe.dir.length() - 1.0).abs() < 1e-4,
                                                "{lobe:?}"
                                            );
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
    eprintln!(
        "indirect, white, {count} combinations: largest sum of weights = {worst:.4} without a film, {worst_film:.4} with the default film at n.v >= 0.3 ({worst_film_iso:.4} without anisotropy; worst: {film_at})"
    );
}

#[test]
fn indirect_snow_weights_stay_energy_bounded_across_coverage_depth_and_grazing_views() {
    let mut worst = 0.0f32;
    let mut count = 0usize;
    for coverage in [0.0, 0.37, 1.0] {
        for thickness in [0.001, 0.02, 0.5] {
            for snow_roughness in [0.0, 0.05, 0.5, 1.0] {
                for metal in [0.0, 0.5, 1.0] {
                    for coat in [0.0, 1.0] {
                        for fuzz in [0.0, 1.0] {
                            for n_dot_v in [0.02, 0.1, 0.3, 0.6, 0.9, 1.0] {
                                let mut s = sample();
                                s.base.color = Vec3::ONE;
                                s.base.metalness = metal;
                                s.base.specular_roughness = 0.4;
                                s.coat.weight = coat;
                                s.coat.roughness = 0.3;
                                s.fuzz.weight = fuzz;
                                s.fuzz.color = Vec3::ONE;
                                s.env0 = snow(coverage, thickness);
                                s.env0.color = Vec3::ONE;
                                s.env0.roughness = snow_roughness;
                                // Put a second thin partial layer over half of the cases through env1
                                // without enlarging the product further.
                                if coverage == 0.37 {
                                    s.env1 = snow(0.5, 0.005);
                                    s.env1.color = Vec3::ONE;
                                    s.env1.roughness = snow_roughness;
                                }
                                s.profile = profile::ENV | profile::COAT | profile::FUZZ;
                                let q = layered_indirect(&s, view(n_dot_v));
                                let total = q.albedo().max_element();
                                worst = worst.max(total);
                                count += 1;
                                assert!(
                                    total <= 1.03,
                                    "coverage {coverage} thickness {thickness} snow roughness {snow_roughness} metal {metal} coat {coat} fuzz {fuzz} n.v {n_dot_v}: {total}"
                                );
                                for lobe in [q.diffuse, q.fuzz, q.specular, q.coat, q.env0, q.env1]
                                {
                                    assert!(
                                        lobe.weight.min_element() >= 0.0
                                            && lobe.weight.is_finite()
                                            && lobe.dir.is_finite(),
                                        "{lobe:?}"
                                    );
                                    assert!((lobe.dir.length() - 1.0).abs() < 1e-4, "{lobe:?}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Thin film has a pre-existing documented overshoot in the indirect fit (bounded at
    // FILM_BOUND above). Exercise snow over that worst family rather than pretending the film is
    // ideal: snow may attenuate the film and add its own interface, but must not push the sum past
    // the existing bound.
    let mut worst_with_film = 0.0f32;
    let mut film_count = 0usize;
    for coverage in [0.37, 1.0] {
        for thickness in [0.001, 0.02] {
            for snow_roughness in [0.0, 0.05, 0.5] {
                for anisotropy in [0.0, 0.7] {
                    for n_dot_v in [0.02, 0.1, 0.3, 0.6, 0.9, 1.0] {
                        let mut s = sample();
                        s.base.color = Vec3::ONE;
                        s.base.specular_roughness = 1.0;
                        s.base.specular_anisotropy = anisotropy;
                        s.thin_film.weight = 1.0;
                        s.thin_film.thickness = 0.5;
                        s.thin_film.ior = 1.4;
                        s.env0 = snow(coverage, thickness);
                        s.env0.color = Vec3::ONE;
                        s.env0.roughness = snow_roughness;
                        s.profile = profile::ENV | profile::THIN_FILM;
                        let q = layered_indirect(&s, view(n_dot_v));
                        let total = q.albedo().max_element();
                        worst_with_film = worst_with_film.max(total);
                        film_count += 1;
                        assert!(
                            total <= FILM_BOUND,
                            "snow over thin film coverage {coverage} thickness {thickness} roughness {snow_roughness} anisotropy {anisotropy} n.v {n_dot_v}: {total}"
                        );
                    }
                }
            }
        }
    }
    eprintln!(
        "indirect snow, white, {count} combinations: largest sum of weights = {worst:.4}; {film_count} thin-film combinations reach {worst_with_film:.4}"
    );
    assert!(worst <= 1.03);
    assert!(worst_with_film <= FILM_BOUND);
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
    assert!(
        q.diffuse.weight.x < gated.diffuse.weight.x,
        "the coat takes some of the light that reached the base"
    );
    s.profile = profile::FUZZ;
    let q = layered_indirect(&s, v);
    assert!(q.fuzz.weight.x > 0.0 && q.coat.weight == Vec3::ZERO);
    s.profile = profile::THIN_FILM;
    let q = layered_indirect(&s, v);
    assert!(q.coat.weight == Vec3::ZERO && q.fuzz.weight == Vec3::ZERO);
    assert_ne!(
        q.specular.weight, gated.specular.weight,
        "the film changes the specular colour"
    );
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
    assert!(
        (q.specular.dir - mirror).length() < 1e-3,
        "a near-mirror looks along the mirror direction: {}",
        q.specular.dir
    );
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
    assert!(
        q.specular.roughness > 0.2 && q.specular.roughness <= 1.0,
        "{}",
        q.specular.roughness
    );
    assert_eq!(q.coat.roughness, 0.5);
    s.coat.roughness = 0.001;
    let nc = s.geom.coat_normal;
    let mirror_about_coat = 2.0 * nc.dot(v) * nc - v;
    let q = layered_indirect(&s, v);
    assert!(
        (q.coat.dir - mirror_about_coat).length() < 1e-3,
        "{} vs {mirror_about_coat}",
        q.coat.dir
    );
    // A view from behind sees the other side: normals flip toward the viewer.
    let mut back = sample();
    back.geom.normal = -N;
    back.geom.coat_normal = -N;
    assert_eq!(layered_indirect(&back, v).diffuse.dir, N);
}

// Buried limestone bedding punched dark stripes through sunlit alpine snow.
#[test]
fn snow_and_rock_have_independent_shading_horizons() {
    let mut s = sample();
    let l = Vec3::new(1.0, 0.0, 0.25).normalize();
    let away = Vec3::new(-1.0, 0.0, 1.0).normalize();
    s.geom.tangent = Vec3::Y;
    s.profile = profile::ENV;
    s.env0 = snow(1.0, 5.0);
    s.env0.normal = Vec3::Z;
    let lit = layered_reflection(&s, l, Vec3::Z).total();
    assert!(lit.min_element() > 0.01);
    s.geom.normal = away;
    let covered = layered_reflection(&s, l, Vec3::Z).total();
    assert_vec_close(covered, lit, 1e-5, "buried substrate");
    s.env0.coverage = 0.5;
    assert_vec_close(
        layered_reflection(&s, l, Vec3::Z).total(),
        lit * 0.5,
        1e-5,
        "half covered",
    );
    s.geom.normal = Vec3::Z;
    s.env0.normal = away;
    s.env0.coverage = 1.0;
    assert_eq!(layered_reflection(&s, l, Vec3::Z).total(), Vec3::ZERO);
}

#[test]
fn snow_interface_parallel_to_the_inherited_tangent_remains_finite() {
    let mut s = sample();
    s.geom.normal = Vec3::Z;
    s.geom.tangent = Vec3::X;
    s.profile = profile::ENV;
    s.env0 = snow(1.0, 0.02);
    // Valid environment normals are independent of the substrate frame. Exactly parallel to the
    // inherited tangent must select the stable fallback tangent rather than normalize zero.
    s.env0.normal = Vec3::X;
    let l = Vec3::new(0.8, 0.0, 0.6).normalize();
    let v = Vec3::new(0.7, 0.0, 0.7).normalize();
    let direct = layered_reflection(&s, l, v);
    assert!(direct.total().is_finite(), "direct {direct:?}");
    let indirect = layered_indirect(&s, v);
    for lobe in [
        indirect.diffuse,
        indirect.fuzz,
        indirect.specular,
        indirect.coat,
        indirect.env0,
        indirect.env1,
    ] {
        assert!(lobe.weight.is_finite() && lobe.dir.is_finite(), "{lobe:?}");
    }
}
