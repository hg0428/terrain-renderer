//! CPU/WGSL conformance and behavioural tests for procedural limestone and snow materials.

use glam::{Vec3, Vec4};
use material::{
    LIMESTONE_PURE, SNOW_PURE, add_modules,
    noise::{filter_weight, filtered_fbm3, folded_roughness, gradient_noise3, noise3},
    rock::{
        LimestoneParams, evaluate_limestone, limestone_default_params, validate_limestone_params,
    },
    snow::{
        SnowCover, SnowOpticsParams, SnowState, snow_default_optics_params, snow_optics,
        validate_snow_application, validate_snow_cover, validate_snow_optics_params,
        validate_snow_state,
    },
};
use render_core::ShaderLibrary;
use render_core::gpu::*;
use render_core::shaders::compose::Link;
use render_core::shaders::pbr::layered::layered_reflection;
use render_core::shaders::surface::{Dual3, EnvLayer, SurfaceInput, SurfaceSample, env, profile};

const CASES: usize = 64;
const WORDS: usize = 32;

/// Small deterministic generator for broad valid parameter sweeps. It is test-only: reproducible
/// across platforms without adding a random-number dependency to the crate.
struct TestRng(u64);

impl TestRng {
    fn new(case: usize) -> Self {
        Self(0x9e37_79b9_7f4a_7c15u64 ^ (case as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
    }

    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d) as u32
    }

    fn unit(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_216.0
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    fn vec3(&mut self, lo: f32, hi: f32) -> Vec3 {
        Vec3::new(self.range(lo, hi), self.range(lo, hi), self.range(lo, hi))
    }

    fn log_range(&mut self, lo: f32, hi: f32) -> f32 {
        (lo.ln() + (hi.ln() - lo.ln()) * self.unit()).exp()
    }

    fn uint(&mut self, n: u32) -> u32 {
        self.next_u32() % n
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Case {
    position_v: [f32; 4],  // xyz, mode
    position_dx: [f32; 4], // xyz, aggregate conditional covered snow depth
    position_dy: [f32; 4],
    normal: [f32; 4], // xyz, snow coverage
    tangent: [f32; 4],
    color: [f32; 4],
    state: [f32; 4], // depth, density, grain radius, crust

    // Complete material parameter records. Packing them per case keeps this a mirror sweep of the
    // public parameter contract rather than a duplicated handful of shader-only constants.
    rock0: [f32; 4], // base colour, bedding tone
    rock1: [f32; 4], // bedding normal, bedding spacing
    rock2: [f32; 4], // joint reference, joint spacing
    rock3: [f32; 4], // bedding relief, joint width/depth/jitter
    rock4: [f32; 4], // joint strength/darkening, grain scale/height
    rock5: [f32; 4], // grain octaves, weathering scale/strength, roughness
    rock6: [f32; 4], // seed, unused

    optics0: [f32; 4], // ice density, enhancement B, asymmetry g, unused
    optics1: [f32; 4], // ice absorption rgb, unused
    optics2: [f32; 4], // impurity absorption rgb, unused

    // The `SnowForm` the snow cases are evaluated with, field for field.
    form0: [f32; 4], // axis, elongation
    form1: [f32; 4], // rms height, wavelength, hurst, crest
    form2: [f32; 4], // presence, regularity, seed (exact as f32 below 2^24), unused
}

/// Wind-ripple form for the snow-relief tests: crests along x, 3 mm RMS over 15 cm.
const RIPPLE_FORM: SnowFormWords = (
    [1.0, 0.0, 0.0, 4.0],
    [0.003, 0.15, 0.7, 0.2],
    [0.6, 0.6, 4660.0, 0.0],
);

fn v4(v: Vec3, w: f32) -> [f32; 4] {
    [v.x, v.y, v.z, w]
}

fn vec3(a: [f32; 4]) -> Vec3 {
    Vec3::new(a[0], a[1], a[2])
}

type SnowFormWords = ([f32; 4], [f32; 4], [f32; 4]);

fn varied_params(case_index: usize) -> (LimestoneParams, SnowOpticsParams, SnowFormWords) {
    let mut r = TestRng::new(case_index);
    let mut rock = limestone_default_params();
    rock.base_color = Vec3::new(
        r.range(0.16, 0.42),
        r.range(0.13, 0.36),
        r.range(0.09, 0.29),
    );
    rock.bedding_tone = r.range(0.35, 0.9);
    rock.bedding_normal = r.vec3(-1.0, 1.0).normalize_or(Vec3::Z);
    rock.bedding_spacing_m = r.log_range(0.08, 1.8);
    rock.joint_reference = r.vec3(-1.0, 1.0).normalize_or(Vec3::X);
    rock.joint_spacing_m = r.log_range(0.12, 1.4);
    rock.bedding_relief_m = if case_index.is_multiple_of(6) {
        0.0
    } else {
        r.range(0.0, 0.035)
    };
    rock.joint_width_m = if case_index.is_multiple_of(5) {
        0.0
    } else {
        r.range(0.0, rock.joint_spacing_m * 0.35)
    };
    rock.joint_depth_m = if case_index.is_multiple_of(7) {
        0.0
    } else {
        r.range(0.0, 0.025)
    };
    rock.joint_jitter = r.range(0.0, 1.6);
    rock.joint_strength = r.range(0.0, 1.0);
    rock.joint_darkening = r.range(0.0, 1.0);
    rock.grain_scale_m = r.log_range(0.006, 0.08);
    rock.grain_height_m = if case_index.is_multiple_of(8) {
        0.0
    } else {
        r.range(0.0, 0.008)
    };
    rock.grain_octaves = r.uint(9);
    rock.weathering_scale_m = r.log_range(0.25, 4.0);
    rock.weathering_strength = if case_index.is_multiple_of(9) {
        0.0
    } else {
        r.range(0.0, 0.9)
    };
    rock.roughness = r.range(0.55, 0.92);
    rock.seed = 1 + r.uint(1_000_000);

    let mut optics = snow_default_optics_params();
    optics.ice_density_kg_m3 = r.range(850.0, 960.0);
    optics.absorption_enhancement = r.range(1.1, 2.2);
    optics.geometric_asymmetry = r.range(0.55, 0.9);
    optics.ice_absorption_rgb_m = Vec3::new(
        r.range(0.02, 0.08),
        r.range(0.008, 0.04),
        r.range(0.001, 0.012),
    );
    optics.impurity_absorption_rgb_m = if case_index.is_multiple_of(4) {
        Vec3::ZERO
    } else {
        Vec3::new(r.range(0.0, 0.08), r.range(0.0, 0.04), r.range(0.0, 0.015))
    };

    // Axis zero (isotropic) one case in five; every other field spans its documented range.
    let axis = if case_index.is_multiple_of(5) {
        Vec3::ZERO
    } else {
        r.vec3(-1.0, 1.0).normalize_or(Vec3::X)
    };
    let form = (
        v4(axis, r.range(1.0, 8.0)),
        [
            if case_index.is_multiple_of(7) {
                0.0
            } else {
                r.log_range(0.0005, 0.02)
            },
            r.log_range(0.02, 1.0),
            r.range(0.3, 1.0),
            r.range(-1.0, 1.0),
        ],
        [
            r.range(0.05, 1.0),
            r.unit(),
            (1 + r.uint(1_000_000)) as f32,
            0.0,
        ],
    );

    assert!(
        validate_limestone_params(&rock).is_ok(),
        "generated limestone case {case_index}"
    );
    assert!(
        validate_snow_optics_params(&optics).is_ok(),
        "generated optics case {case_index}"
    );
    (rock, optics, form)
}

fn case(i: usize) -> Case {
    // Cycle through noise, limestone, snow in env0 and snow in env1. Sixteen cases each at 64 total.
    let mode = (i % 4) as f32;
    let mut r = TestRng::new(10_000 + i);
    let position = Vec3::new(
        r.range(-35.0, 35.0),
        r.range(-35.0, 35.0),
        r.range(-35.0, 35.0),
    );
    let footprint = r.log_range(0.0001, 1.0);
    let dx = r.vec3(-1.0, 1.0).normalize_or(Vec3::X) * footprint * r.range(0.35, 1.0);
    let dy = r.vec3(-1.0, 1.0).normalize_or(Vec3::Y) * footprint * r.range(0.35, 1.0);
    let normal = Vec3::new(r.range(-0.8, 0.8), r.range(-0.8, 0.8), r.range(0.35, 1.0)).normalize();
    let tangent = r.vec3(-1.0, 1.0).normalize_or(Vec3::X).extend(1.0);
    let (rock, optics, form) = varied_params(i);

    let snow_seq = i / 4;
    let (state, coverage, covered_depth) = if mode >= 2.0 {
        if snow_seq.is_multiple_of(7) {
            // Production bare state: exact zero optical payload. The WGSL mirror must remain finite
            // and identical rather than dividing by zero before coverage disables the layer.
            ([0.0; 4], 0.0, 0.0)
        } else {
            let depth = r.log_range(0.0003, 2.0);
            let density = r.log_range(25.0, 880.0);
            let grain = r.log_range(0.00004, 0.009);
            let crust = r.unit();
            let coverage = match snow_seq % 5 {
                0 => 0.0,
                1 => 1.0,
                _ => r.range(0.02, 0.98),
            };
            let covered_depth = depth * r.range(0.45, 1.8);
            ([depth, density, grain, crust], coverage, covered_depth)
        }
    } else {
        ([0.0; 4], 0.0, 0.0)
    };

    Case {
        position_v: v4(position, mode),
        position_dx: v4(dx, covered_depth),
        position_dy: v4(dy, 0.0),
        normal: v4(normal, coverage),
        tangent: tangent.into(),
        color: [0.94, 0.9, 0.86, 0.82],
        state,
        rock0: v4(rock.base_color, rock.bedding_tone),
        rock1: v4(rock.bedding_normal, rock.bedding_spacing_m),
        rock2: v4(rock.joint_reference, rock.joint_spacing_m),
        rock3: [
            rock.bedding_relief_m,
            rock.joint_width_m,
            rock.joint_depth_m,
            rock.joint_jitter,
        ],
        rock4: [
            rock.joint_strength,
            rock.joint_darkening,
            rock.grain_scale_m,
            rock.grain_height_m,
        ],
        rock5: [
            rock.grain_octaves as f32,
            rock.weathering_scale_m,
            rock.weathering_strength,
            rock.roughness,
        ],
        rock6: [rock.seed as f32, 0.0, 0.0, 0.0],
        optics0: [
            optics.ice_density_kg_m3,
            optics.absorption_enhancement,
            optics.geometric_asymmetry,
            0.0,
        ],
        optics1: v4(optics.ice_absorption_rgb_m, 0.0),
        optics2: v4(optics.impurity_absorption_rgb_m, 0.0),
        form0: form.0,
        form1: form.1,
        form2: form.2,
    }
}

fn point(c: &Case) -> Dual3 {
    Dual3 {
        v: vec3(c.position_v),
        dx: vec3(c.position_dx),
        dy: vec3(c.position_dy),
    }
}

fn input(c: &Case) -> SurfaceInput {
    SurfaceInput {
        position: point(c),
        normal: vec3(c.normal),
        tangent: Vec4::from(c.tangent),
        color: Vec4::from(c.color),
        front_facing: true,
        material: 11,
        instance: 13,
        ..Default::default()
    }
}

fn state(c: &Case) -> SnowState {
    SnowState {
        depth_m: c.state[0],
        density_kg_m3: c.state[1],
        grain_radius_m: c.state[2],
        crust: c.state[3],
    }
}

fn rock_params(c: &Case) -> LimestoneParams {
    LimestoneParams {
        base_color: vec3(c.rock0),
        bedding_tone: c.rock0[3],
        bedding_normal: vec3(c.rock1),
        bedding_spacing_m: c.rock1[3],
        bedding_relief_m: c.rock3[0],
        joint_reference: vec3(c.rock2),
        joint_spacing_m: c.rock2[3],
        joint_width_m: c.rock3[1],
        joint_depth_m: c.rock3[2],
        joint_jitter: c.rock3[3],
        joint_strength: c.rock4[0],
        joint_darkening: c.rock4[1],
        grain_scale_m: c.rock4[2],
        grain_height_m: c.rock4[3],
        grain_octaves: c.rock5[0] as u32,
        weathering_scale_m: c.rock5[1],
        weathering_strength: c.rock5[2],
        roughness: c.rock5[3],
        seed: c.rock6[0] as u32,
    }
}

fn optics_params(c: &Case) -> SnowOpticsParams {
    SnowOpticsParams {
        ice_density_kg_m3: c.optics0[0],
        absorption_enhancement: c.optics0[1],
        geometric_asymmetry: c.optics0[2],
        ice_absorption_rgb_m: vec3(c.optics1),
        impurity_absorption_rgb_m: vec3(c.optics2),
    }
}

const SHADER: &str = r#"
import shaders::surface::{Dual2, Dual3, SurfaceInput, SurfaceSample, surface_default};
import material::noise::{material_noise3, material_gradient_noise3, material_filtered_fbm3, material_folded_roughness};
import material::rock::{LimestoneParams, evaluate_limestone};
import material::snow::{
    SnowCover, SnowState, SnowOpticsParams, SnowForm, snow_apply, snow_surface_relief,
};

struct Case {
    position_v: vec4f,
    position_dx: vec4f,
    position_dy: vec4f,
    normal: vec4f,
    tangent: vec4f,
    color: vec4f,
    state: vec4f,
    rock0: vec4f,
    rock1: vec4f,
    rock2: vec4f,
    rock3: vec4f,
    rock4: vec4f,
    rock5: vec4f,
    rock6: vec4f,
    optics0: vec4f,
    optics1: vec4f,
    optics2: vec4f,
    form0: vec4f,
    form1: vec4f,
    form2: vec4f,
}
@group(1) @binding(0) var<storage, read> cases: array<Case>;
@group(1) @binding(1) var<storage, read_write> out: array<f32>;

fn case_point(c: Case) -> Dual3 {
    return Dual3(c.position_v.xyz, c.position_dx.xyz, c.position_dy.xyz);
}

fn case_input(c: Case, point: Dual3) -> SurfaceInput {
    var input: SurfaceInput;
    input.position = point;
    input.normal = c.normal.xyz;
    input.tangent = c.tangent;
    input.uv0 = Dual2(vec2f(0.0), vec2f(0.0), vec2f(0.0));
    input.uv1 = input.uv0;
    input.color = c.color;
    input.front_facing = true;
    input.material = 11u;
    input.instance = 13u;
    return input;
}

fn case_rock_params(c: Case) -> LimestoneParams {
    var p: LimestoneParams;
    p.base_color = c.rock0.xyz;
    p.bedding_tone = c.rock0.w;
    p.bedding_normal = c.rock1.xyz;
    p.bedding_spacing_m = c.rock1.w;
    p.joint_reference = c.rock2.xyz;
    p.joint_spacing_m = c.rock2.w;
    p.bedding_relief_m = c.rock3.x;
    p.joint_width_m = c.rock3.y;
    p.joint_depth_m = c.rock3.z;
    p.joint_jitter = c.rock3.w;
    p.joint_strength = c.rock4.x;
    p.joint_darkening = c.rock4.y;
    p.grain_scale_m = c.rock4.z;
    p.grain_height_m = c.rock4.w;
    p.grain_octaves = u32(c.rock5.x);
    p.weathering_scale_m = c.rock5.y;
    p.weathering_strength = c.rock5.z;
    p.roughness = c.rock5.w;
    p.seed = u32(c.rock6.x);
    return p;
}

fn case_optics_params(c: Case) -> SnowOpticsParams {
    var p: SnowOpticsParams;
    p.ice_density_kg_m3 = c.optics0.x;
    p.absorption_enhancement = c.optics0.y;
    p.geometric_asymmetry = c.optics0.z;
    p.ice_absorption_rgb_m = c.optics1.xyz;
    p.impurity_absorption_rgb_m = c.optics2.xyz;
    return p;
}

fn case_form(c: Case) -> SnowForm {
    return SnowForm(
        c.form0.xyz, c.form0.w, c.form1.x, c.form1.y, c.form1.z, c.form1.w,
        c.form2.x, c.form2.y, u32(c.form2.z), 0u,
    );
}

@compute @workgroup_size(1) fn main(@builtin(workgroup_id) id: vec3u) {
    let c = cases[id.x];
    let point = case_point(c);
    let input = case_input(c, point);
    let mode = u32(c.position_v.w);
    let o = id.x * 32u;
    for (var k = 0u; k < 32u; k++) {
        out[o + k] = 0.0;
    }
    if mode == 4u {
        // Relief at one point: the case's normal, snow state and form; depth rides in position_dx.w.
        let st = SnowState(c.state.x, c.state.y, c.state.z, c.state.w);
        let n = normalize(c.normal.xyz);
        let a = snow_surface_relief(point, n, st, case_form(c), c.position_dx.w, 300.0, vec2f(0.0));
        out[o] = dot(a.normal.xy, a.normal.xy) / (a.normal.z * a.normal.z);
        out[o + 1u] = a.folded_slope_variance;
        out[o + 2u] = distance(a.normal, n);
        out[o + 3u] = a.normal.x; out[o + 4u] = a.normal.y; out[o + 5u] = a.normal.z;
        out[o + 6u] = a.grain_response;
        var facet_area = 0.0;
        var facet_cover = 0.0;
        for (var i = 0u; i < 4u; i++) {
            facet_area += length(a.facet[i].xyz);
            facet_cover += a.coverage[i];
        }
        out[o + 7u] = facet_area;
        out[o + 8u] = facet_cover;
        // Tangent slope of the diffuse body. Pores that never reach this normal
        // leave a smooth slab; word 9 is that slope squared for an upward surface.
        let vn = a.volume_normal;
        out[o + 9u] = dot(vn.xy, vn.xy) / max(vn.z * vn.z, 1e-8);
        out[o + 10u] = vn.x;
        out[o + 11u] = vn.y;
        out[o + 12u] = vn.z;
    } else if mode == 0u {
        let fp = max(length(point.dx), length(point.dy));
        let n = material_noise3(point.v, 0x71a5c391u);
        let f = material_filtered_fbm3(point.v, fp, 0.05, 0.004, 4u, 0x1c9e5527u);
        let gn = material_gradient_noise3(point.v, 0x71a5c391u);
        out[o + 0u] = n.value;
        out[o + 1u] = n.gradient.x; out[o + 2u] = n.gradient.y; out[o + 3u] = n.gradient.z;
        out[o + 4u] = f.value;
        out[o + 5u] = f.gradient.x; out[o + 6u] = f.gradient.y; out[o + 7u] = f.gradient.z;
        out[o + 8u] = f.folded_slope_variance;
        out[o + 9u] = material_folded_roughness(0.5, f.folded_slope_variance);
        out[o + 10u] = gn.value;
        out[o + 11u] = gn.gradient.x; out[o + 12u] = gn.gradient.y; out[o + 13u] = gn.gradient.z;
    } else if mode == 1u {
        let s = evaluate_limestone(input, point, case_rock_params(c));
        out[o + 0u] = s.base.color.x; out[o + 1u] = s.base.color.y; out[o + 2u] = s.base.color.z;
        out[o + 3u] = s.geom.normal.x; out[o + 4u] = s.geom.normal.y; out[o + 5u] = s.geom.normal.z;
        out[o + 6u] = s.geom.tangent.x; out[o + 7u] = s.geom.tangent.y; out[o + 8u] = s.geom.tangent.z;
        out[o + 9u] = s.base.specular_roughness;
        out[o + 10u] = s.base.porosity;
        out[o + 11u] = s.geom.opacity;
        out[o + 12u] = f32(s.profile);
        out[o + 13u] = s.geom.geometric_normal.x; out[o + 14u] = s.geom.geometric_normal.y; out[o + 15u] = s.geom.geometric_normal.z;
    } else {
        var substrate = surface_default(input.position.v, input.normal, input.tangent.xyz);
        substrate.ids.material = input.material;
        substrate.ids.instance = input.instance;
        let st = SnowState(c.state.x, c.state.y, c.state.z, c.state.w);
        let cover = SnowCover(c.normal.w, c.position_dx.w);
        let slot = select(1u, 0u, mode == 2u);
        let op = case_optics_params(c);
        let s = snow_apply(substrate, point, st, cover, op, case_form(c), slot);
        var layer = s.env0;
        if slot == 1u {
            layer = s.env1;
        }
        out[o + 0u] = layer.coverage;
        out[o + 1u] = f32(layer.kind);
        out[o + 2u] = layer.color.x; out[o + 3u] = layer.color.y; out[o + 4u] = layer.color.z;
        out[o + 5u] = layer.roughness;
        out[o + 6u] = layer.ior;
        out[o + 7u] = layer.thickness;
        out[o + 8u] = layer.normal.x; out[o + 9u] = layer.normal.y; out[o + 10u] = layer.normal.z;
        out[o + 11u] = layer.scattering;
        out[o + 12u] = layer.forward;
        out[o + 13u] = f32(s.profile);
        out[o + 14u] = f32(s.env0.kind); out[o + 15u] = s.env0.coverage;
        out[o + 16u] = f32(s.env1.kind); out[o + 17u] = s.env1.coverage;
    }
}
"#;

fn gpu_cases(cases: &[Case]) -> Vec<f32> {
    let device = Device::new(&DeviceDesc {
        label: "procedural material test".into(),
        ..Default::default()
    })
    .expect("a GPU");

    let mut lib = ShaderLibrary::new();
    add_modules(&mut lib);
    lib.add("test::procedural", SHADER);
    let shader = lib
        .shader_checked(
            &device,
            "procedural material test",
            &Link::new("test::procedural"),
            &[LIMESTONE_PURE, SNOW_PURE, material::SNOW_POWDER_PURE],
        )
        .unwrap();

    let io = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "io",
            entries: &[
                BindingKind::Storage { read_only: true },
                BindingKind::Storage { read_only: false },
            ],
        })
        .unwrap();
    let empty = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "empty",
            entries: &[],
        })
        .unwrap();
    let pipeline = device
        .create_compute_pipeline(&ComputePipelineDesc {
            label: "procedural",
            shader: &shader,
            entry: "main",
            sets: &[&io, &empty, &empty],
            immediate_size: 0,
        })
        .unwrap();
    let cases_buf = device
        .create_buffer(&BufferDesc {
            label: "cases",
            size: std::mem::size_of_val(&cases[..]) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    device.write_buffer(&cases_buf, 0, bytemuck::cast_slice(cases));
    let out = device
        .create_buffer(&BufferDesc {
            label: "out",
            size: (cases.len() * WORDS * 4) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    let io_set = device
        .create_binding_set(&io, &[Binding::Buffer(&cases_buf), Binding::Buffer(&out)])
        .unwrap();
    let empty_set = device.create_binding_set(&empty, &[]).unwrap();
    let mut enc = device.encoder("procedural");
    {
        let mut cp = enc.compute_pass("procedural", false);
        cp.set_pipeline(&pipeline);
        cp.set_binding_set(1, &io_set);
        cp.set_binding_set(2, &empty_set);
        cp.set_binding_set(3, &empty_set);
        cp.dispatch(cases.len() as u32, 1, 1);
    }
    let submission = device.submit(QueueKind::Graphics, enc);
    device.wait(&submission).unwrap();
    let got: Vec<f32> =
        bytemuck::cast_slice(&device.read_buffer(&out, 0, out.size()).unwrap()).to_vec();

    assert!(device.take_errors().is_empty(), "no GPU validation errors");
    got
}

/// One `snow_surface_relief` evaluation (mode 4): snow state, normal, depth, footprint along x
/// (y is 0.12 of it) and form are explicit; the rest of the case is irrelevant to that mode.
fn relief_case(
    position: Vec3,
    footprint: f32,
    normal: Vec3,
    depth_m: f32,
    form: SnowFormWords,
) -> Case {
    Case {
        position_v: v4(position, 4.0),
        position_dx: [footprint, 0.0, 0.0, depth_m],
        position_dy: [0.0, footprint * 0.12, 0.0, 0.0],
        normal: v4(normal, 0.0),
        state: [depth_m, 200.0, 0.0002, 0.0],
        form0: form.0,
        form1: form.1,
        form2: form.2,
        ..case(0)
    }
}

fn powder_case(position: Vec3, foot_x: f32, foot_y: f32, state: [f32; 4]) -> Case {
    let mut c = relief_case(position, foot_x, Vec3::Z, state[0], ([0.0; 4], [0.0; 4], [0.0; 4]));
    c.position_dy = [0.0, foot_y, 0.0, 0.0];
    c.state = state;
    c
}

fn field_mean_std(rows: &[f32], word: usize) -> (f32, f32) {
    let n = (rows.len() / WORDS) as f32;
    let mut sum = 0.0;
    for sample in rows.chunks_exact(WORDS) {
        sum += sample[word];
    }
    let mean = sum / n;
    let mut var = 0.0;
    for sample in rows.chunks_exact(WORDS) {
        let d = sample[word] - mean;
        var += d * d;
    }
    (mean, (var / n).sqrt())
}

// Measures the porous-aggregate decision against the powder cluster films: the packing
// response stays mean-free and inside the forward-lobe contract, has lab-scale width at
// 1 mm, dies on a wide square footprint, and survives on the short axis of a grazing one.
// The body-normal slope is the pore microshadow: resolved crowns and walls must tilt
// the diffuse normal, and that tilt must die with the same footprint filter.
#[test]
fn porous_aggregate_filters_both_footprint_axes_without_energy_gain() {
    let powder = [0.20, 150.0, 0.00018, 0.0];
    let crusted = [0.20, 150.0, 0.00018, 1.0];
    let mut points = Vec::new();
    for iy in 0..20 {
        for ix in 0..20 {
            let p = Vec3::new(ix as f32 * 0.03 + 0.017, iy as f32 * 0.03 - 0.41, 0.05);
            points.push(powder_case(p, 5.0e-5, 5.0e-5, powder));
            points.push(powder_case(p, 1.04e-3, 1.04e-3, powder));
            points.push(powder_case(p, 6.0e-3, 6.0e-3, powder));
            points.push(powder_case(p, 6.0e-3, 4.0e-4, powder));
            points.push(powder_case(p, 5.0e-5, 5.0e-5, crusted));
        }
    }
    points.push(powder_case(Vec3::new(0.2, 0.2, 0.0), 1.0e-4, 1.0e-4, powder));
    points.push(powder_case(Vec3::ZERO, 1.0e-4, 1.0e-4, [0.0, 150.0, 0.00018, 0.0]));
    let repeat = powder_case(Vec3::new(1.2, -0.4, 0.2), 2.0e-4, 8.0e-4, powder);
    points.push(repeat);
    points.push(repeat);
    let got = gpu_cases(&points);
    let stride = 5;
    let n = 400;
    let mut close = Vec::new();
    let mut mid = Vec::new();
    let mut far = Vec::new();
    let mut grazing = Vec::new();
    let mut crust = Vec::new();
    for k in 0..n {
        let base = k * stride * WORDS;
        close.extend_from_slice(&got[base..base + WORDS]);
        mid.extend_from_slice(&got[base + WORDS..base + 2 * WORDS]);
        far.extend_from_slice(&got[base + 2 * WORDS..base + 3 * WORDS]);
        grazing.extend_from_slice(&got[base + 3 * WORDS..base + 4 * WORDS]);
        crust.extend_from_slice(&got[base + 4 * WORDS..base + 5 * WORDS]);
        for sample in got[base..base + 5 * WORDS].chunks_exact(WORDS) {
            assert!(sample[..13].iter().all(|x| x.is_finite()), "{sample:?}");
            assert!(sample[6].abs() <= 1.0 + 1e-4, "response {}", sample[6]);
            assert!(sample[7] <= 1.0 + 1e-3, "fresnel area {}", sample[7]);
            assert!(sample[8] <= 1.0 + 1e-3, "coverage {}", sample[8]);
            assert!(sample[12] > 0.35, "body normal left the front hemisphere {}", sample[12]);
        }
    }
    let (close_mean, close_std) = field_mean_std(&close, 6);
    let (mid_mean, mid_std) = field_mean_std(&mid, 6);
    let (_, far_std) = field_mean_std(&far, 6);
    let (_, grazing_std) = field_mean_std(&grazing, 6);
    let (_, crust_std) = field_mean_std(&crust, 6);
    let (close_slope, _) = field_mean_std(&close, 9);
    let (mid_slope, _) = field_mean_std(&mid, 9);
    let (far_slope, _) = field_mean_std(&far, 9);
    let (grazing_slope, _) = field_mean_std(&grazing, 9);
    let (crust_slope, _) = field_mean_std(&crust, 9);
    eprintln!(
        "porous response std close {close_std:.3} (mean {close_mean:.3}), 1.04 mm {mid_std:.3} (mean {mid_mean:.3}), 6 mm {far_std:.3}, grazing {grazing_std:.3}, crust {crust_std:.3}"
    );
    eprintln!(
        "porous body slope² close {close_slope:.3}, 1.04 mm {mid_slope:.3}, 6 mm {far_slope:.3}, grazing {grazing_slope:.3}, crust {crust_slope:.3}"
    );
    assert!(close_mean.abs() < 0.12, "packing mean {close_mean} adds energy");
    assert!(mid_mean.abs() < 0.12, "1 mm packing mean {mid_mean}");
    assert!(close_std > 0.35, "resolved aggregate std {close_std}");
    // 0.81 * std ≈ non-specular CV. Lab CV at 1.04 mm is 0.157, so std ≈ 0.19.
    assert!(
        (0.12..0.32).contains(&mid_std),
        "1.04 mm std {mid_std} is outside the powder-film band"
    );
    assert!(far_std < 0.05, "a 6 mm footprint still has salt {far_std}");
    assert!(
        grazing_std > far_std + 0.04,
        "the long axis erased the short axis: grazing {grazing_std}, square {far_std}"
    );
    assert!(
        crust_std < close_std * 0.55,
        "crust did not close pores: crust {crust_std}, loose {close_std}"
    );
    // Catches a pore field that only modulates grain_forward. Without this tilt the
    // diffuse body stays a smooth slab and pit walls cannot lose the direct sun.
    assert!(
        close_slope > 0.12,
        "resolved pores do not tilt the diffuse body: slope² {close_slope}"
    );
    assert!(
        far_slope < 0.02,
        "a 6 mm footprint still tilts the body normal: slope² {far_slope}"
    );
    assert!(
        grazing_slope > far_slope + 0.02,
        "the long axis erased pore walls: grazing slope² {grazing_slope}, square {far_slope}"
    );
    assert!(
        crust_slope < close_slope * 0.55,
        "crust did not flatten pore walls: crust slope² {crust_slope}, loose {close_slope}"
    );
    let tail = &got[n * stride * WORDS..];
    assert_eq!(tail[WORDS + 6], 0.0, "zero depth still carries a packing response");
    assert_eq!(tail[WORDS + 7], 0.0, "zero depth still carries facet area");
    assert_eq!(
        tail[2 * WORDS + 6], tail[3 * WORDS + 6],
        "the aggregate is not deterministic"
    );
}

// Catches slope energy vanishing at distance (relief that fades with the pixel footprint but
// does not fold its variance into the roughness), which flattens and dulls distant snow.
#[test]
fn relief_minification_transfers_resolved_slope_to_variance() {
    // A patchy field (presence 0.6) folds its far-field variance with the mask's mean, but the
    // resolved mask has soft edges and a probit-approximated area, so its second moment is
    // lower: measured 6.4% less energy near than far, hence the wider bound. Without the mask
    // the two agree within 6%.
    let mut patchy = RIPPLE_FORM;
    patchy.2[0] = 0.6;
    let mut full = RIPPLE_FORM;
    full.2[0] = 1.0;
    for (form, tolerance) in [(full, 0.06), (patchy, 0.08)] {
        let mut points = Vec::new();
        let mut rng = TestRng::new(42);
        let widths = [0.0001, 0.006, 0.025, 0.070, 0.5];
        for _ in 0..4096 {
            let position = rng.vec3(-80.0, 80.0);
            for width in widths {
                points.push(relief_case(position, width, Vec3::Z, 1.0, form));
            }
        }
        let got = gpu_cases(&points);
        let mut sums = [0.0; 5];
        for row in got.chunks_exact(WORDS * widths.len()) {
            for (i, sample) in row.chunks_exact(WORDS).enumerate() {
                sums[i] += sample[0] + sample[1];
            }
            assert!(
                row[1] < 1e-6 && row[4 * WORDS] < 1e-6,
                "a fully resolved footprint folds nothing and a 0.5 m footprint resolves nothing"
            );
        }
        assert!(sums[4] > 0.0);
        for sum in sums {
            assert!(
                (sum / sums[4] - 1.0).abs() < tolerance,
                "presence {}: {sums:?}",
                form.2[0]
            );
        }
    }
}

// Catches a far-field snow normal or roughness that still depends on the sampled position
// (random ripple-train or patch amplitude), which shows up as shimmer on distant slopes.
#[test]
fn relief_far_field_is_a_spatial_moment_not_a_sampled_pattern() {
    let mut points = Vec::new();
    for footprint in [0.0005, 5.0] {
        for ix in 0..32 {
            for iy in 0..32 {
                let position = Vec3::new(ix as f32 * 0.75 + 0.11, iy as f32 * 0.75 - 0.23, 0.17);
                points.push(relief_case(position, footprint, Vec3::Z, 0.2, RIPPLE_FORM));
            }
        }
    }
    let got = gpu_cases(&points);
    let stats = |rows: &[f32]| {
        let (mut lo, mut hi, mut dev) = (f32::INFINITY, 0.0f32, 0.0);
        for sample in rows.chunks_exact(WORDS) {
            lo = lo.min(sample[1]);
            hi = hi.max(sample[1]);
            dev += sample[2];
        }
        (lo, hi, dev / (rows.len() / WORDS) as f32)
    };
    let near = stats(&got[..1024 * WORDS]);
    let far = stats(&got[1024 * WORDS..]);
    eprintln!("relief near (min var, max var, mean normal deviation) {near:?}, far {far:?}");
    assert!(
        far.1 - far.0 < 1e-7,
        "far folded variance varies with position: {far:?}"
    );
    assert!(
        far.2 < near.2,
        "resolved relief fades to the aggregate normal: near {near:?}, far {far:?}"
    );
}

#[test]
fn gpu_procedural_materials_match_their_rust_mirrors() {
    let cases: Vec<Case> = (0..CASES).map(case).collect();
    let got = gpu_cases(&cases);
    let mut worst = (0.0f32, 0usize, 0usize);
    let mut worst_unit = (0.0f32, 0usize, 0usize);
    let mut worst_scaled = 0.0f32;
    let mut failures = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let mut want = [0.0f32; WORDS];
        let pt = point(c);
        let mode = c.position_v[3] as u32;
        let mut skip: &[usize] = &[];
        if mode == 0 {
            let fp = pt.footprint();
            let n = noise3(pt.v, 0x71a5_c391);
            let f = filtered_fbm3(pt.v, fp, 0.05, 0.004, 4, 0x1c9e_5527);
            want[0] = n.value;
            want[1] = n.gradient.x;
            want[2] = n.gradient.y;
            want[3] = n.gradient.z;
            want[4] = f.value;
            want[5] = f.gradient.x;
            want[6] = f.gradient.y;
            want[7] = f.gradient.z;
            want[8] = f.folded_slope_variance;
            want[9] = folded_roughness(0.5, f.folded_slope_variance);
            let gn = gradient_noise3(pt.v, 0x71a5_c391);
            want[10] = gn.value;
            want[11] = gn.gradient.x;
            want[12] = gn.gradient.y;
            want[13] = gn.gradient.z;
        } else if mode == 1 {
            let s = evaluate_limestone(&input(c), pt, &rock_params(c));
            want[0] = s.base.color.x;
            want[1] = s.base.color.y;
            want[2] = s.base.color.z;
            want[3] = s.geom.normal.x;
            want[4] = s.geom.normal.y;
            want[5] = s.geom.normal.z;
            want[6] = s.geom.tangent.x;
            want[7] = s.geom.tangent.y;
            want[8] = s.geom.tangent.z;
            want[9] = s.base.specular_roughness;
            want[10] = s.base.porosity;
            want[11] = s.geom.opacity;
            want[12] = s.profile as f32;
            want[13] = s.geom.geometric_normal.x;
            want[14] = s.geom.geometric_normal.y;
            want[15] = s.geom.geometric_normal.z;
        } else {
            // The optical fields and layer bookkeeping have a CPU twin (`snow_optics`, used by the
            // snow labs). Roughness, normal and profile bits depend on the relief, which has no
            // twin; `snow_relief_outputs_are_finite_unit_normals` below covers those.
            let optics = snow_optics(state(c), &optics_params(c));
            let slot_is_env0 = mode == 2;
            want[0] = c.normal[3];
            want[1] = env::SNOW as f32;
            want[2] = optics.color.x;
            want[3] = optics.color.y;
            want[4] = optics.color.z;
            want[6] = optics.ior;
            want[7] = c.position_dx[3];
            want[11] = optics.scattering;
            want[12] = optics.forward;
            want[14] = if slot_is_env0 { env::SNOW } else { env::NONE } as f32;
            want[15] = if slot_is_env0 { c.normal[3] } else { 0.0 };
            want[16] = if slot_is_env0 { env::NONE } else { env::SNOW } as f32;
            want[17] = if slot_is_env0 { 0.0 } else { c.normal[3] };
            skip = &[5, 8, 9, 10, 13];
        }
        for (k, w) in want.iter().enumerate() {
            if skip.contains(&k) {
                continue;
            }
            let g = got[i * WORDS + k];
            let d = (g - w).abs();
            // Most outputs are unit-scale colours/normals; scattering coefficients are hundreds of
            // m⁻¹, where one f32 ulp is already several 1e-5. Keep a tight unit-scale absolute
            // bound and allow only a few ulps of relative error for large physical quantities.
            let tol = 5e-5f32.max(2e-7 * g.abs().max(w.abs()));
            if d > worst.0 {
                worst = (d, i, k);
            }
            if g.abs().max(w.abs()) <= 2.0 && d > worst_unit.0 {
                worst_unit = (d, i, k);
            }
            worst_scaled = worst_scaled.max(d / tol);
            if d > tol {
                failures.push((i, k, g, *w, d, tol));
            }
        }
    }
    eprintln!(
        "procedural material worst |gpu − mirror| = {:.3e} at case {} word {}; unit-scale worst {:.3e} at case {} word {}; worst error/tolerance {worst_scaled:.3}",
        worst.0, worst.1, worst.2, worst_unit.0, worst_unit.1, worst_unit.2
    );
    for (i, k, g, w, d, tol) in failures.iter().take(16) {
        eprintln!(
            "  mismatch case {i} word {k}: gpu {g}, mirror {w}, delta {d:e}, tolerance {tol:e}"
        );
    }
    assert!(
        failures.is_empty(),
        "{} GPU/mirror words exceed tolerance",
        failures.len()
    );
}

#[test]
fn validation_rejects_nonphysical_inputs() {
    let good_snow = SnowState {
        depth_m: 0.1,
        density_kg_m3: 250.0,
        grain_radius_m: 0.0005,
        crust: 0.2,
    };
    assert!(validate_snow_state(good_snow).is_ok());
    assert!(
        validate_snow_state(SnowState::default()).is_ok(),
        "the exact all-zero production bare state is valid"
    );
    assert!(
        validate_snow_state(SnowState {
            depth_m: 0.0,
            ..good_snow
        })
        .is_err(),
        "bare snow must not carry residual optical state"
    );
    assert!(
        validate_snow_state(SnowState {
            depth_m: -0.001,
            ..good_snow
        })
        .is_err()
    );
    assert!(
        validate_snow_state(SnowState {
            depth_m: f32::NAN,
            ..good_snow
        })
        .is_err()
    );
    assert!(
        validate_snow_state(SnowState {
            density_kg_m3: 0.0,
            ..good_snow
        })
        .is_err()
    );
    assert!(
        validate_snow_state(SnowState {
            density_kg_m3: 918.0,
            ..good_snow
        })
        .is_err()
    );
    assert!(
        validate_snow_state(SnowState {
            grain_radius_m: 0.0,
            ..good_snow
        })
        .is_err()
    );
    assert!(
        validate_snow_state(SnowState {
            crust: 1.1,
            ..good_snow
        })
        .is_err()
    );
    assert!(
        validate_snow_cover(SnowCover {
            coverage: 0.5,
            covered_depth_m: 0.0
        })
        .is_err()
    );
    assert!(
        validate_snow_cover(SnowCover {
            coverage: -0.01,
            covered_depth_m: 0.1
        })
        .is_err()
    );
    assert!(
        validate_snow_cover(SnowCover {
            coverage: 1.0,
            covered_depth_m: f32::INFINITY
        })
        .is_err()
    );
    assert!(
        validate_snow_application(
            good_snow,
            SnowCover {
                coverage: 0.4,
                covered_depth_m: good_snow.depth_m
            }
        )
        .is_ok()
    );
    assert!(
        validate_snow_application(
            SnowState::default(),
            SnowCover {
                coverage: 0.4,
                covered_depth_m: 0.1
            }
        )
        .is_err(),
        "fractional covered snow needs conditional optical state"
    );
    assert!(validate_snow_application(SnowState::default(), SnowCover::default()).is_ok());
    assert!(validate_snow_optics_params(&snow_default_optics_params()).is_ok());
    let optics = snow_default_optics_params();
    assert!(
        validate_snow_optics_params(&material::snow::SnowOpticsParams {
            geometric_asymmetry: 1.0,
            ..optics
        })
        .is_err()
    );
    assert!(
        validate_snow_optics_params(&material::snow::SnowOpticsParams {
            ice_absorption_rgb_m: Vec3::new(-1.0, 0.0, 0.0),
            ..optics
        })
        .is_err()
    );
    let rock = limestone_default_params();
    assert!(validate_limestone_params(&rock).is_ok());
    assert!(
        validate_limestone_params(&LimestoneParams {
            bedding_spacing_m: 0.0,
            ..rock
        })
        .is_err()
    );
    assert!(
        validate_limestone_params(&LimestoneParams {
            base_color: Vec3::splat(1.2),
            ..rock
        })
        .is_err()
    );
    assert!(
        validate_limestone_params(&LimestoneParams {
            bedding_normal: Vec3::ZERO,
            ..rock
        })
        .is_err()
    );
    assert!(
        validate_limestone_params(&LimestoneParams {
            joint_reference: Vec3::splat(f32::NAN),
            ..rock
        })
        .is_err()
    );
    assert!(
        validate_limestone_params(&LimestoneParams {
            joint_width_m: rock.joint_spacing_m + 0.01,
            ..rock
        })
        .is_err()
    );
    assert!(
        validate_limestone_params(&LimestoneParams {
            joint_strength: 1.01,
            ..rock
        })
        .is_err()
    );
    assert!(
        validate_limestone_params(&LimestoneParams {
            joint_darkening: 1.01,
            ..rock
        })
        .is_err()
    );
    assert!(
        validate_limestone_params(&LimestoneParams {
            grain_octaves: 9,
            ..rock
        })
        .is_err()
    );
    assert!(
        validate_limestone_params(&LimestoneParams {
            roughness: f32::NAN,
            ..rock
        })
        .is_err()
    );
    assert!(
        validate_limestone_params(&LimestoneParams {
            weathering_strength: -0.01,
            ..rock
        })
        .is_err()
    );
}

// Measures the direction of each optical mapping (the lab slab validation relies on `snow_optics`):
// density/grain/crust must move scattering, forward fraction and roughness the physical way.
#[test]
fn snow_optics_respond_to_physical_state() {
    let p = snow_default_optics_params();
    let fresh = SnowState {
        depth_m: 0.2,
        density_kg_m3: 120.0,
        grain_radius_m: 0.00018,
        crust: 0.0,
    };
    let settled = SnowState {
        density_kg_m3: 450.0,
        grain_radius_m: 0.0012,
        crust: 0.0,
        ..fresh
    };
    let crusted = SnowState {
        crust: 1.0,
        ..fresh
    };
    let a = snow_optics(fresh, &p);
    let b = snow_optics(settled, &p);
    let c = snow_optics(crusted, &p);
    assert!(
        a.scattering > b.scattering,
        "denser/coarser settled snow has lower transport scattering"
    );
    assert!(
        b.forward > a.forward,
        "coarse grains redistribute more light forward"
    );
    assert!(
        c.forward > a.forward && c.roughness < a.roughness,
        "crust is smoother and more forward-scattering"
    );
    assert!(
        a.color.x <= a.color.y && a.color.y <= a.color.z,
        "ice absorption increases redward in RGB order"
    );
    assert!(a.color.max_element() < 1.0 && a.color.min_element() > 0.9);
}

// Measures the decision that unresolved limestone relief roughens the surface rather than
// darkening it: far footprints keep colour in range and roughness no lower than near ones.
#[test]
fn limestone_filtering_folds_detail_into_roughness_instead_of_changing_the_mean_signal() {
    let n = Vec3::Z;
    let t = Vec3::X;
    let near = Dual3 {
        v: Vec3::new(0.31, -0.17, 0.22),
        dx: Vec3::X * 0.0004,
        dy: Vec3::Y * 0.0004,
    };
    let far = Dual3 {
        v: near.v,
        dx: Vec3::X * 0.8,
        dy: Vec3::Y * 0.8,
    };
    let inp = SurfaceInput {
        position: near,
        normal: n,
        tangent: t.extend(1.0),
        color: Vec4::ONE,
        ..Default::default()
    };
    let lp = limestone_default_params();
    let lr_near = evaluate_limestone(&inp, near, &lp);
    let lr_far = evaluate_limestone(&inp, far, &lp);
    assert!(lr_far.base.specular_roughness >= lr_near.base.specular_roughness - 0.08);
    assert!(
        lr_near
            .base
            .color
            .to_array()
            .iter()
            .all(|x| (0.0..=1.0).contains(x))
    );
    assert!(
        lr_far
            .base
            .color
            .to_array()
            .iter()
            .all(|x| (0.0..=1.0).contains(x))
    );
}

/// The CPU-side snow layer the layered-reflection tests shade: `snow_optics` fields in an
/// `EnvLayer` over `substrate`, with the layer normal left to inherit the geometry normal. The
/// relief and roughness folding are GPU-only and not part of these optical checks.
fn snow_over(substrate: SurfaceSample, state: SnowState, cover: SnowCover) -> SurfaceSample {
    let optics = snow_optics(state, &snow_default_optics_params());
    let mut sample = substrate;
    sample.env1 = EnvLayer::snow_optics(
        cover.coverage,
        optics.color,
        optics.roughness,
        cover.covered_depth_m,
        Vec3::ZERO,
        optics.scattering,
        optics.forward,
    );
    if cover.coverage > 0.0 {
        sample.profile |= profile::ENV;
    }
    sample
}

// Measures the decision that snow is a finite-thickness volume layer over the substrate: more
// depth never darkens, half a millimetre already shows, deep snow hides the dark rock.
#[test]
fn thin_to_deep_snow_brightens_through_volume_transport_without_touching_the_substrate() {
    let point = Dual3 {
        v: Vec3::new(0.2, 0.4, 0.1),
        dx: Vec3::X * 0.002,
        dy: Vec3::Y * 0.002,
    };
    let input = SurfaceInput {
        position: point,
        normal: Vec3::Z,
        tangent: Vec3::X.extend(1.0),
        color: Vec4::ONE,
        ..Default::default()
    };
    let substrate = evaluate_limestone(&input, point, &limestone_default_params());
    let l = Vec3::new(0.25, 0.2, 1.0).normalize();
    let v = Vec3::new(0.15, -0.1, 1.0).normalize();
    let lum = |c: Vec3| c.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    let bare = layered_reflection(&substrate, l, v).total();
    let mut previous = lum(bare);
    let mut values = Vec::new();
    for depth in [0.0005, 0.003, 0.02, 0.12, 0.6] {
        let state = SnowState {
            depth_m: depth,
            density_kg_m3: 180.0,
            grain_radius_m: 0.00035,
            crust: 0.1,
        };
        let snowy = snow_over(substrate, state, SnowCover::point(state));
        assert_eq!(
            snowy.base, substrate.base,
            "depth {depth}: snow application overwrote the substrate record"
        );
        let response = layered_reflection(&snowy, l, v).total();
        assert!(
            response.is_finite() && response.min_element() >= 0.0,
            "depth {depth}: invalid response {response:?}"
        );
        let y = lum(response);
        values.push(y);
        assert!(
            y >= previous - 2e-5,
            "depth {depth}: reflectance fell from {previous} to {y} as snow deepened"
        );
        previous = y;
    }
    assert!(
        values[0] > lum(bare) * 1.02,
        "even half-millimetre snow has a finite-volume effect: bare {:?}, values {values:?}",
        bare
    );
    assert!(
        values[4] > values[0] * 1.5,
        "deep snow is optically much brighter than the dark substrate/thin slab: {values:?}"
    );
    eprintln!(
        "snow depth transition luminance over limestone: bare {:.5}, {:?} ",
        lum(bare),
        values
    );
}

// Measures that fresh, wind-loaded and settled snow map to distinct optics in the directions
// the design note gives (crust smooths and forwards; coarse settled grains darken and forward).
#[test]
fn snow_states_are_distinct_in_the_optical_mapping() {
    let optics_p = snow_default_optics_params();
    let fresh = SnowState {
        depth_m: 0.18,
        density_kg_m3: 90.0,
        grain_radius_m: 0.00012,
        crust: 0.0,
    };
    let wind_loaded = SnowState {
        density_kg_m3: 430.0,
        grain_radius_m: 0.00055,
        crust: 0.55,
        ..fresh
    };
    let settled = SnowState {
        density_kg_m3: 330.0,
        grain_radius_m: 0.00085,
        crust: 0.15,
        ..fresh
    };
    let fresh_o = snow_optics(fresh, &optics_p);
    let wind_o = snow_optics(wind_loaded, &optics_p);
    let settled_o = snow_optics(settled, &optics_p);
    assert!(wind_o.roughness < fresh_o.roughness && wind_o.forward > fresh_o.forward);
    assert!(
        settled_o.forward > fresh_o.forward
            && settled_o.color.max_element() < fresh_o.color.max_element()
    );
    assert_ne!(wind_o, settled_o);
}

// Catches NaN or non-unit normals out of the form synthesis (zero axis, zero amplitude, odd
// crest or presence values, bare state) over the whole parameter sweep, which would blow up
// shading on the GPU where nothing validates the producer's form.
#[test]
fn snow_relief_outputs_are_finite_unit_normals_across_the_form_sweep() {
    let cases: Vec<Case> = (0..4 * CASES).map(case).collect();
    let got = gpu_cases(&cases);
    for (i, c) in cases.iter().enumerate() {
        let mode = c.position_v[3] as u32;
        let row = &got[i * WORDS..(i + 1) * WORDS];
        assert!(row.iter().all(|x| x.is_finite()), "case {i} mode {mode}: {row:?}");
        if mode >= 2 {
            let length = Vec3::new(row[8], row[9], row[10]).length();
            if row[0] > 0.0 {
                assert!((length - 1.0).abs() < 1e-3, "case {i}: layer normal length {length}");
                assert!((0.0..=1.0).contains(&row[5]), "case {i}: roughness {}", row[5]);
            } else {
                assert_eq!(length, 0.0, "case {i}: inactive layer carries a normal");
            }
        }
    }
}

// Catches steep-form relief producing normals below the horizon or non-finite values; the
// heightfield slope clamp is what keeps layered shading valid for any producer-supplied form.
#[test]
fn extreme_resolved_detail_remains_a_front_hemisphere_heightfield_normal() {
    let extreme: SnowFormWords = (
        [1.0, 0.0, 0.0, 1.0],
        [2.0, 0.02, 0.3, 1.0],
        [1.0, 1.0, 4660.0, 0.0],
    );
    let points: Vec<Case> = (0..64)
        .map(|i| {
            let f = i as f32;
            relief_case(
                Vec3::new(f * 0.017, f * -0.031, f * 0.011),
                0.0002,
                Vec3::Z,
                10.0,
                extreme,
            )
        })
        .collect();
    let got = gpu_cases(&points);
    let mut worst_z = 1.0f32;
    for row in got.chunks_exact(WORDS) {
        assert!(row[..6].iter().all(|x| x.is_finite()));
        worst_z = worst_z.min(row[5]);
    }
    assert!(
        worst_z > 0.2,
        "slope clamp keeps normals in the front hemisphere; worst z {worst_z}"
    );
}

// Catches procedural limestone or snow output depending on anything but position, seed and
// parameters: same inputs must give identical results, a different seed a different surface.
#[test]
fn procedural_evaluation_is_deterministic_and_seed_controlled() {
    let point = Dual3 {
        v: Vec3::new(0.37, -0.21, 0.49),
        dx: Vec3::X * 0.003,
        dy: Vec3::Y * 0.003,
    };
    let input = SurfaceInput {
        position: point,
        normal: Vec3::Z,
        tangent: Vec3::X.extend(1.0),
        color: Vec4::ONE,
        ..Default::default()
    };
    let lp = limestone_default_params();
    let a = evaluate_limestone(&input, point, &lp);
    let b = evaluate_limestone(&input, point, &lp);
    assert_eq!(
        a, b,
        "same stable point and seed must be bit-for-bit deterministic on one backend"
    );
    let c = evaluate_limestone(
        &input,
        point,
        &LimestoneParams {
            seed: lp.seed ^ 1,
            ..lp
        },
    );
    assert_ne!(
        a.base.color, c.base.color,
        "seed controls the procedural realization"
    );

    let mut other_seed = RIPPLE_FORM;
    other_seed.2[2] += 1.0;
    let relief = |form| relief_case(point.v, 0.003, Vec3::Z, 0.1, form);
    let got = gpu_cases(&[relief(RIPPLE_FORM), relief(RIPPLE_FORM), relief(other_seed)]);
    assert_eq!(got[3..6], got[WORDS + 3..WORDS + 6]);
    assert_ne!(got[3..6], got[2 * WORDS + 3..2 * WORDS + 6]);
}

// Catches ripple phase depending on the shading normal (the old frame was built from it), which
// made ripples swim when terrain shape changed slightly between streaming levels.
#[test]
fn small_shape_changes_cannot_rephase_wind_ripples() {
    let tilted = Vec3::new(0.00005, 0.0, 1.0).normalize();
    let mut points = Vec::new();
    for i in 0..64 {
        let position = Vec3::new(i as f32 * 0.13, -300.0, 2200.0);
        points.push(relief_case(position, 0.02, Vec3::Z, 0.4, RIPPLE_FORM));
        points.push(relief_case(position, 0.02, tilted, 0.4, RIPPLE_FORM));
    }
    let got = gpu_cases(&points);
    for pair in got.chunks_exact(2 * WORDS) {
        let a = Vec3::new(pair[3], pair[4], pair[5]);
        let b = Vec3::new(pair[WORDS + 3], pair[WORDS + 4], pair[WORDS + 5]);
        assert!((a - b).length() < 0.0002, "{a} vs {b}");
    }
}

#[test]
fn limestone_spatial_mean_colour_is_stable_across_filtering_scales() {
    let lp = limestone_default_params();
    let n = Vec3::Z;
    let tangent = Vec3::X.extend(1.0);
    let input = SurfaceInput {
        position: Dual3::constant(Vec3::ZERO),
        normal: n,
        tangent,
        color: Vec4::ONE,
        ..Default::default()
    };
    let mut means = Vec::new();
    let mut roughness = Vec::new();
    // Cover several bedding/joint periods and many granular cells. The plane samples the same
    // volumetric material field a surface would intersect; only the explicit footprint changes.
    for footprint in [0.001, 0.02, 0.5, 5.0] {
        let mut mean = Vec3::ZERO;
        let mut mean_roughness = 0.0;
        let side = 64;
        for ix in 0..side {
            for iy in 0..side {
                let p = Vec3::new(
                    ix as f32 / side as f32 * 48.0,
                    iy as f32 / side as f32 * 48.0,
                    0.17,
                );
                let point = Dual3 {
                    v: p,
                    dx: Vec3::X * footprint,
                    dy: Vec3::Y * footprint,
                };
                let sample = evaluate_limestone(&input, point, &lp);
                mean += sample.base.color;
                mean_roughness += sample.base.specular_roughness;
            }
        }
        means.push(mean / (side * side) as f32);
        roughness.push(mean_roughness / (side * side) as f32);
    }
    let near_far = (means[0] - means[3]).abs();
    let mid_far = (means[1] - means[3]).abs();
    eprintln!(
        "limestone mean colour by footprint: 1mm {:?}, 2cm {:?}, 0.5m {:?}, 5m {:?}; roughness {:?}",
        means[0], means[1], means[2], means[3], roughness
    );
    assert!(
        near_far.max_element() < 0.002 && mid_far.max_element() < 0.002,
        "mean colour must converge rather than vibrating or greying incorrectly: near/far {near_far}, mid/far {mid_far}"
    );
    assert!(
        roughness[3] > roughness[0],
        "unresolved detail is folded into roughness: {roughness:?}"
    );
}

#[test]
fn limestone_directional_filtering_follows_strata_intersection_not_surface_area() {
    let lp = limestone_default_params();
    // A steep cliff-like plane: its vertical tangent cuts across horizontal bedding. The same
    // one-metre footprint therefore filters bedding here even though it did not on the horizontal
    // plane in the previous test.
    let n = Vec3::new(0.95, 0.0, 0.31).normalize();
    let u = Vec3::Y.cross(n).normalize();
    let v = n.cross(u).normalize();
    let input = SurfaceInput {
        position: Dual3::constant(Vec3::ZERO),
        normal: n,
        tangent: u.extend(1.0),
        color: Vec4::ONE,
        ..Default::default()
    };
    let mut means = Vec::new();
    for footprint in [0.001, 1.0] {
        let mut mean = Vec3::ZERO;
        let side = 40;
        for ix in 0..side {
            for iy in 0..side {
                let along = ix as f32 / side as f32 * 12.0;
                let across = iy as f32 / side as f32 * 12.0;
                let p = u * along + v * across + Vec3::new(0.11, 0.23, 0.17);
                let point = Dual3 {
                    v: p,
                    dx: u * footprint,
                    dy: v * footprint,
                };
                mean += evaluate_limestone(&input, point, &lp).base.color;
            }
        }
        means.push(mean / (side * side) as f32);
    }
    let delta = (means[0] - means[1]).abs();
    eprintln!(
        "steep limestone mean colour: near {:?}, far {:?}, delta {delta:?}",
        means[0], means[1]
    );
    assert!(
        delta.max_element() < 0.002,
        "directional filtering preserves spatial mean even where the cliff cuts strata: {delta:?}"
    );
}

#[test]
fn noise_gradient_matches_finite_differences_and_filtering_is_monotonic() {
    let seed = 0x51ab_3371;
    for i in 0..20 {
        let f = i as f32;
        let p = Vec3::new(f * 0.173 - 1.1, f * -0.071 + 0.3, f * 0.047 + 2.0);
        let n = noise3(p, seed);
        let eps = 1e-3;
        for axis in 0..3 {
            let mut d = Vec3::ZERO;
            d[axis] = eps;
            let grad = (noise3(p + d, seed).value - noise3(p - d, seed).value) / (2.0 * eps);
            assert!(
                (grad - n.gradient[axis]).abs() < 2e-3,
                "axis {axis}: fd {grad}, analytic {}",
                n.gradient[axis]
            );
        }
    }
    assert_eq!(filter_weight(0.1, 0.0), 1.0);
    assert_eq!(filter_weight(0.1, 0.1), 0.0);
    assert_eq!(filter_weight(0.2, 0.1), 1.0);
    let p = Vec3::new(0.2, 0.4, -0.7);
    let near = filtered_fbm3(p, 0.001, 0.1, 0.01, 5, 3);
    let far = filtered_fbm3(p, 1.0, 0.1, 0.01, 5, 3);
    assert!(near.folded_slope_variance < far.folded_slope_variance);
    assert_eq!(folded_roughness(0.5, 0.0), 0.5);
}

// A curved ledge 2 km above the material origin showed aliased contour rings.
