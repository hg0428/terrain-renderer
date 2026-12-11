//! GPU-free checks of the claims in README.md.
use wesl_spike::*;

fn lib() -> Library {
    let mut l = Library::new();
    l.add_package("gpu", gpu::PRELUDE);
    l.add_package("precision", precision::WGSL);
    l.add_package("determinism", determinism::WGSL);
    l.add_package("noise", "import determinism::seed_random_unit;\nfn noise(s: vec2<u32>, x: u32) -> f32 { return seed_random_unit(s, 1u, x, 0u).x; }");
    l.add_root(
        r#"
import gpu::tex2d_sample;
import precision::{FrameView, frame_origin};
import noise::noise;
import constants::MAX_VIEWS;
@group(1) @binding(0) var<uniform> views: array<FrameView, MAX_VIEWS>;
struct V { @location(0) p: vec3<f32>, @if(uv) @location(1) uv: vec2<f32> }
@fragment fn fs(v: V) -> @location(0) vec4<f32> {
    let o = frame_origin(views[0]);
    return tex2d_sample(0u, 0u, v.p.xy) + vec4<f32>(noise(vec2<u32>(1u, 2u), 3u), f32(o.hi.x), 0.0, 1.0);
}
"#,
    );
    l
}

#[test]
fn links_and_validates_with_enable_kept() {
    let l = link(&lib(), "package", &LinkParams::default().constant("MAX_VIEWS", "4u")).unwrap();
    assert!(l.wgsl.starts_with("enable wgpu_binding_array;"));
    if let Ok(dev) = gpu::Device::new(&gpu::DeviceDesc::default()) {
        validate(&dev, &l).unwrap();
    }
}

#[test]
fn features_and_constants_change_the_output() {
    let p = LinkParams::default().constant("MAX_VIEWS", "2u");
    let off = link(&lib(), "package", &p).unwrap().wgsl;
    let on = link(&lib(), "package", &p.clone().feature("uv", true)).unwrap().wgsl;
    assert!(!off.contains("@location(1)") && on.contains("@location(1)"));
    assert!(off.contains("= 2u;"));
    assert!(link(&lib(), "package", &LinkParams::default()).is_err(), "missing constant");
    assert!(link(&lib(), "package", &p.strict()).is_err(), "strict mode rejects the unlisted `uv`");
}

#[test]
fn linking_is_byte_stable_once_canonicalized() {
    let p = LinkParams::default().constant("MAX_VIEWS", "4u");
    let first = link(&lib(), "package", &p).unwrap().wgsl;
    for _ in 0..100 {
        assert_eq!(link(&lib(), "package", &p).unwrap().wgsl, first);
    }
}

#[test]
fn package_importing_package_maps_back_to_its_source() {
    let l = link(&lib(), "package", &LinkParams::default().constant("MAX_VIEWS", "4u")).unwrap();
    assert_eq!(origin_of(&l.sourcemap, "_1noise_noise").as_deref(), None, "single-word package: `noise_noise`");
    assert_eq!(origin_of(&l.sourcemap, "noise_noise").as_deref(), Some("noise::noise"));
    assert_eq!(origin_of(&l.sourcemap, "determinism__2seed_random_unit").as_deref(), Some("determinism::seed_random_unit"));
}

#[test]
fn override_declarations_survive_linking_and_unknown_idents_are_not_link_errors() {
    let mut l = Library::new();
    l.add_root("override K: u32 = 4u;\n@compute @workgroup_size(1) fn main() { let x = K + not_declared_anywhere(1u); }");
    let out = link(&l, "package", &LinkParams::default()).unwrap();
    assert!(out.wgsl.contains("override K: u32 = 4u;"), "{}", out.wgsl);
    assert!(out.wgsl.contains("not_declared_anywhere"));
}

#[test]
fn comments_are_not_preserved() {
    let mut l = Library::new();
    l.add_root("// a comment\n/// a doc comment\n@compute @workgroup_size(1) fn main() { /* inline */ let x = 1u; }");
    let out = link(&l, "package", &LinkParams::default()).unwrap();
    assert!(!out.wgsl.contains("comment") && !out.wgsl.contains("inline"));
}
