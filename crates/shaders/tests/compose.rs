//! Composition: imports, flags, constants, determinism and error attribution (no GPU).

use shaders::compose::{Library, Link, link};

fn library() -> Library {
    let mut l = Library::standard();
    l.add("noise", "import determinism::seed_random_unit;\nfn noise(s: vec2<u32>, x: u32) -> f32 { return seed_random_unit(s, 1u, x, 0u).x; }");
    l.add(
        "app::forward",
        r#"
import shaders::pbr::brdf::d_ggx;
import shaders::color::tonemap::srgb_encode;
import noise::noise;
import constants::MAX_VIEWS;
struct V { @location(0) p: vec3<f32>, @if(uv) @location(1) uv: vec2<f32> }
const VIEWS: u32 = MAX_VIEWS;
fn shade(v: V) -> vec4<f32> {
    let n = noise(vec2<u32>(1u, 2u), VIEWS);
    return vec4<f32>(srgb_encode(vec3<f32>(d_ggx(0.5, v.p.z))), n);
}
@fragment fn fs(v: V) -> @location(0) vec4<f32> { return shade(v) + tex2d_sample_level(0u, 0u, v.p.xy, 0.0); }
"#,
    );
    l
}

fn base() -> Link {
    Link::new("app::forward").constant("MAX_VIEWS", "4u").feature("uv", false)
}

#[test]
fn links_library_modules_into_one_module() {
    let out = link(&library(), &base()).unwrap();
    // Only what the entry point reaches: d_ggx is in, the tonemap operators are not.
    assert!(out.wgsl.contains(&out.name_of("shaders::pbr::brdf", "d_ggx")), "{}", out.wgsl);
    assert!(!out.wgsl.contains("aces"), "unreached library code is stripped");
    assert_eq!(out.name_of("app::forward", "shade"), "shade", "the root keeps its names");
    assert_eq!(out.origin_of(&out.name_of("determinism", "seed_random_unit")).as_deref(), Some("determinism::seed_random_unit"));
}

#[test]
fn flags_and_constants_select_the_permutation_and_misspelt_flags_fail() {
    let off = link(&library(), &base()).unwrap();
    let on = link(&library(), &base().feature("uv", true)).unwrap();
    assert!(!off.wgsl.contains("@location(1)") && on.wgsl.contains("@location(1)"));
    assert_ne!(off.key, on.key);
    assert!(link(&library(), &Link::new("app::forward").constant("MAX_VIEWS", "4u")).is_err(), "unlisted flag `uv` is an error");
    assert!(link(&library(), &Link::new("app::forward").feature("uv", false)).is_err(), "missing constant");
    assert!(link(&library(), &Link::new("app::nothing")).unwrap_err().message.contains("no module"));
}

#[test]
fn output_and_keys_are_stable() {
    let first = link(&library(), &base()).unwrap();
    for _ in 0..50 {
        let again = link(&library(), &base()).unwrap();
        assert_eq!(again.wgsl, first.wgsl);
        assert_eq!(again.key, first.key);
    }
    // The key changes with any module's text.
    let mut l = library();
    l.add("noise", "fn noise(s: vec2<u32>, x: u32) -> f32 { return 0.0; }");
    assert_ne!(base().key(&l), first.key);
    // Pinned: keys can name on-disk caches, so the hash must not drift between builds.
    assert_eq!(Link::new("a").feature("f", true).constant("C", "1u").key(&Library::new()), 0xc2c8_270c_da4d_6476);
}

#[test]
fn compiler_errors_are_attributed_to_their_module() {
    let mut l = library();
    l.add("bad", "fn broken(x: f32) -> f32 {\n    return x;\n}\n@compute @workgroup_size(1) fn main() { _ = broken(1.0); }");
    let out = link(&l, &Link::new("bad")).unwrap();
    let name = out.name_of("bad", "broken");
    let line = out.wgsl.lines().position(|t| t.contains(&name)).unwrap() + 2;
    let explained = out.explain(&format!("error at line {line}:5: made-up failure"));
    assert!(explained.contains("in `broken` of the root module"), "{explained}");
    let out = link(&library(), &base()).unwrap();
    let d = out.name_of("shaders::pbr::brdf", "d_ggx");
    let line = out.wgsl.lines().position(|t| t.starts_with(&format!("fn {d}"))).unwrap() + 2;
    let explained = out.explain(&format!("error at line {line}:1: made-up failure"));
    assert!(explained.contains("in `shaders::pbr::brdf::d_ggx`"), "{explained}");
}

#[test]
fn the_surface_contract_links() {
    let mut l = Library::standard();
    l.add(
        "app::uses_surface",
        "import shaders::surface::{SurfaceSample, surface_default, lit_total, LitSample, dual3, dual3_footprint, dual2_affine, dual2, dual3_zx};
         @compute @workgroup_size(1) fn main() {
             let s: SurfaceSample = surface_default(vec3f(0.0), vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0));
             let p = dual3(vec3f(1.0), vec3f(0.01, 0.0, 0.0), vec3f(0.0, 0.02, 0.0));
             let uv = dual2_affine(dual3_zx(p), mat2x2f(2.0, 0.0, 0.0, 2.0), vec2f(0.5));
             _ = lit_total(LitSample(s.base.color, vec3f(dual3_footprint(p)), vec3f(uv.v, 0.0), vec3f(0.0)));
         }",
    );
    let out = link(&l, &Link::new("app::uses_surface")).unwrap();
    assert!(out.wgsl.contains(&out.name_of("shaders::surface", "SurfaceSample")));
}
