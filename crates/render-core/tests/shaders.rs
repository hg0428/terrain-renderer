//! The shader library: caching by link key, error attribution, and the lane-operation rule for
//! material code (decision 0008 §3).

use gpu::{Device, DeviceDesc};
use render_core::shaders::compose::Link;
use render_core::{ShaderError, ShaderLibrary};

fn device() -> Device {
    Device::new(&DeviceDesc { label: "shader library test".into(), ..Default::default() }).expect("a GPU")
}

const MATERIAL: &str = r#"
import shaders::pbr::brdf::d_ggx;
import gpu::{tex2d_sample, tex2d_sample_grad};
fn helper(uv: vec2f) -> vec4f {
    @if(implicit) { return tex2d_sample(0u, 0u, uv); }
    @if(!implicit) { return tex2d_sample_grad(0u, 0u, uv, vec2f(0.001), vec2f(0.001)); }
}
fn evaluate_surface(uv: vec2f) -> vec4f { return helper(uv) * d_ggx(0.5, 0.3); }
"#;

const FORWARD: &str = r#"
import test::material::evaluate_surface;
@fragment fn fs(@location(0) uv: vec2f) -> @location(0) vec4f {
    // The forward entry may take derivatives itself; the material may not.
    return evaluate_surface(uv) + vec4f(fwidth(uv.x));
}
"#;

#[test]
fn materials_that_reach_implicit_derivatives_are_refused_with_the_chain() {
    let device = device();
    let mut lib = ShaderLibrary::new();
    lib.add("test::material", MATERIAL).add("test::forward", FORWARD);
    let pure = [("test::material", "evaluate_surface")];

    let ok = Link::new("test::forward").feature("implicit", false);
    lib.shader_checked(&device, "forward", &ok, &pure).unwrap();
    assert_eq!(lib.cached(), 1);
    lib.shader(&device, "forward", &ok).unwrap();
    assert_eq!(lib.cached(), 1, "the same link is a cache hit");

    let bad = Link::new("test::forward").feature("implicit", true);
    match lib.shader_checked(&device, "forward", &bad, &pure) {
        Err(ShaderError::LaneOps { function, uses }) => {
            assert_eq!(function, "test::material::evaluate_surface");
            assert_eq!(uses.len(), 1, "{uses:?}");
            assert_eq!(uses[0].chain, ["test::material::evaluate_surface", "test::material::helper", "gpu::tex2d_sample"]);
            assert_eq!(uses[0].op, gpu::LaneOp::ImplicitLodSample);
        }
        other => panic!("expected a lane-op refusal, got {other:?}"),
    }
}

#[test]
fn compile_errors_name_the_module() {
    let device = device();
    let mut lib = ShaderLibrary::new();
    lib.add("test::broken", "fn f(x: f32) -> f32 {\n    return vec2f(x);\n}").add("test::root", "import test::broken::f;\n@compute @workgroup_size(1) fn main() { _ = f(1.0); }");
    let e = lib.shader(&device, "root", &Link::new("test::root")).unwrap_err().to_string();
    assert!(e.contains("in `test::broken::f`"), "{e}");
}

#[test]
fn the_surface_contract_compiles() {
    let device = device();
    let mut lib = ShaderLibrary::new();
    lib.add(
        "test::surface",
        "import shaders::surface::{SurfaceSample, surface_default, lit_total, LitSample, dual3, dual3_footprint, dual2_affine, dual3_zx, PROFILE_COAT};
         @group(2) @binding(0) var<storage, read_write> out: array<f32>;
         @compute @workgroup_size(1) fn main() {
             var s: SurfaceSample = surface_default(vec3f(0.0), vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0));
             s.profile |= PROFILE_COAT;
             let p = dual3(vec3f(1.0), vec3f(0.01, 0.0, 0.0), vec3f(0.0, 0.02, 0.0));
             let uv = dual2_affine(dual3_zx(p), mat2x2f(2.0, 0.0, 0.0, 2.0), vec2f(0.5));
             let t = lit_total(LitSample(s.base.color, vec3f(dual3_footprint(p)), vec3f(uv.v, 0.0), vec3f(s.base.subsurface_radius)));
             out[0] = t.x; out[1] = t.y; out[2] = t.z; out[3] = f32(s.profile);
         }",
    );
    lib.shader(&device, "surface", &Link::new("test::surface")).unwrap();
}
