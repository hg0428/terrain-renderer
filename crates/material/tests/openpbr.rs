//! `openpbr_evaluate_params` on the GPU against its Rust mirror, with and without textures, on
//! front and back faces; and the material code passes the lane-operation check.

use glam::{Mat2, Vec2, Vec3, Vec4};
use material::{OPENPBR_PURE, OpenPbr, OpenPbrGpu, TextureRef, add_modules, openpbr};
use render_core::ShaderLibrary;
use render_core::gpu::*;
use render_core::shaders::compose::Link;
use render_core::shaders::surface::{Dual2, Dual3, SurfaceInput};

const CASES: usize = 6;
const WORDS: usize = 24; // floats dumped per case

/// GPU input: SurfaceInput fields that matter here, flattened.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Case {
    position: [f32; 4],
    normal: [f32; 4],
    tangent: [f32; 4],
    uv: [f32; 4],    // v.xy, dx.xy
    uv_dy: [f32; 4], // dy.xy, front_facing, material
    color: [f32; 4],
}

const SHADER: &str = r#"
import shaders::surface::{SurfaceInput, Dual2, Dual3};
import material::openpbr::{openpbr_evaluate, OpenPbrParams};
@group(3) @binding(0) var<storage, read> materials: array<OpenPbrParams>;
struct Case { position: vec4f, normal: vec4f, tangent: vec4f, uv: vec4f, uv_dy: vec4f, color: vec4f }
@group(1) @binding(0) var<storage, read> cases: array<Case>;
@group(1) @binding(1) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(1) fn main(@builtin(workgroup_id) id: vec3u) {
    let c = cases[id.x];
    var input: SurfaceInput;
    input.position = Dual3(c.position.xyz, vec3f(0.001, 0.0, 0.0), vec3f(0.0, 0.001, 0.0));
    input.normal = c.normal.xyz;
    input.tangent = c.tangent;
    input.uv0 = Dual2(c.uv.xy, c.uv.zw, c.uv_dy.xy);
    input.uv1 = input.uv0;
    input.color = c.color;
    input.front_facing = c.uv_dy.z > 0.5;
    input.material = u32(c.uv_dy.w);
    input.instance = 7u;
    let s = openpbr_evaluate(input, materials[input.material]);
    let o = id.x * 24u;
    out[o + 0u] = s.geom.normal.x; out[o + 1u] = s.geom.normal.y; out[o + 2u] = s.geom.normal.z;
    out[o + 3u] = s.geom.tangent.x; out[o + 4u] = s.geom.tangent.y; out[o + 5u] = s.geom.tangent.z;
    out[o + 6u] = s.geom.geometric_normal.x; out[o + 7u] = s.geom.geometric_normal.y; out[o + 8u] = s.geom.geometric_normal.z;
    out[o + 9u] = s.base.color.x; out[o + 10u] = s.base.color.y; out[o + 11u] = s.base.color.z;
    out[o + 12u] = s.base.specular_roughness; out[o + 13u] = s.base.metalness;
    out[o + 14u] = s.emission.x; out[o + 15u] = s.emission.y; out[o + 16u] = s.emission.z;
    out[o + 17u] = s.geom.opacity; out[o + 18u] = f32(s.profile); out[o + 19u] = select(0.0, 1.0, s.geom.thin_walled);
    out[o + 20u] = s.coat.weight; out[o + 21u] = s.fuzz.roughness; out[o + 22u] = f32(s.ids.material); out[o + 23u] = f32(s.ids.instance);
}
"#;

#[test]
fn gpu_evaluation_matches_the_mirror() {
    let device = Device::new(&DeviceDesc { label: "openpbr test".into(), ..Default::default() }).expect("a GPU");
    // A 1×1 normal map and a 1×1 roughness/metal map: gradient sampling of one texel with
    // clamping returns the texel exactly, so the mirror can use the same value.
    let texel = |rgba: [u8; 4]| {
        let t = device.create_texture(&TextureDesc::d2("texel", 1, 1, Format::Rgba8Unorm, TextureUsage::SAMPLED | TextureUsage::COPY_DST, MemoryPool::TEXTURES)).unwrap();
        device.write_texture(&t, 0, &rgba).unwrap();
        t
    };
    let normal_tex = texel([153, 102, 230, 255]);
    let rm_tex = texel([0, 128, 64, 255]);
    let as_vec = |rgba: [u8; 4]| Vec4::from_array(rgba.map(|c| c as f32 / 255.0));

    let plain = OpenPbr { base_color: Vec3::new(0.9, 0.5, 0.25), specular_roughness: 0.4, base_metalness: 0.25, emission_luminance: 3.0, ..Default::default() };
    let textured = OpenPbr {
        normal_texture: TextureRef::new(&normal_tex),
        normal_scale: 0.75,
        roughness_metal_texture: TextureRef::new(&rm_tex),
        coat_weight: 0.5,
        geometry_thin_walled: true,
        uv_matrix: Mat2::from_cols(Vec2::new(2.0, 0.5), Vec2::new(-0.5, 2.0)),
        uv_offset: Vec2::new(0.25, -0.5),
        ..Default::default()
    };
    assert!(textured.normal_texture.is_some(), "1×1 sampled textures get bindless slots");
    let records = [plain.gpu(), textured.gpu()];

    let cases: Vec<Case> = (0..CASES)
        .map(|i| {
            let f = i as f32;
            let n = Vec3::new(0.3 * f - 0.6, 0.2, 1.0).normalize();
            // Case 4 has a degenerate tangent (parallel to the normal): the frame is rebuilt.
            let t = if i == 4 { n.extend(1.0) } else { Vec3::new(1.0, 0.1 * f, 0.0).extend(if i % 2 == 0 { 1.0 } else { -1.0 }) };
            Case {
                position: [f, 2.0 * f, -3.0, 0.0],
                normal: n.extend(0.0).into(),
                tangent: t.into(),
                uv: [0.1 * f, 0.2, 0.01, 0.0],
                uv_dy: [0.0, 0.01, if i == 3 { 0.0 } else { 1.0 }, (i % 2) as f32],
                color: [1.0, 0.9, 0.8, 0.5],
            }
        })
        .collect();

    let mut lib = ShaderLibrary::new();
    add_modules(&mut lib);
    lib.add("test::openpbr", SHADER);
    // The material function reaches only explicit-gradient sampling.
    let shader = lib.shader_checked(&device, "openpbr test", &Link::new("test::openpbr"), &[OPENPBR_PURE]).unwrap();

    let io = device.create_binding_layout(&BindingLayoutDesc { label: "io", entries: &[BindingKind::Storage { read_only: true }, BindingKind::Storage { read_only: false }] }).unwrap();
    let empty = device.create_binding_layout(&BindingLayoutDesc { label: "empty", entries: &[] }).unwrap();
    let mats = device.create_binding_layout(&BindingLayoutDesc { label: "materials", entries: &[BindingKind::Storage { read_only: true }] }).unwrap();
    let pipeline = device.create_compute_pipeline(&ComputePipelineDesc { label: "openpbr", shader: &shader, entry: "main", sets: &[&io, &empty, &mats], immediate_size: 0 }).unwrap();
    let storage = |label, bytes: &[u8]| {
        let b = device.create_buffer(&BufferDesc { label, size: bytes.len() as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_DST, pool: MemoryPool::BUFFERS }).unwrap();
        device.write_buffer(&b, 0, bytes);
        b
    };
    let cases_buf = storage("cases", bytemuck::cast_slice(&cases));
    let mats_buf = storage("materials", bytemuck::cast_slice(&records));
    let out = device.create_buffer(&BufferDesc { label: "out", size: (CASES * WORDS * 4) as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    let io_set = device.create_binding_set(&io, &[Binding::Buffer(&cases_buf), Binding::Buffer(&out)]).unwrap();
    let empty_set = device.create_binding_set(&empty, &[]).unwrap();
    let mats_set = device.create_binding_set(&mats, &[Binding::Buffer(&mats_buf)]).unwrap();
    let mut enc = device.encoder("openpbr");
    {
        let mut cp = enc.compute_pass("openpbr", false);
        cp.set_pipeline(&pipeline);
        cp.set_binding_set(1, &io_set);
        cp.set_binding_set(2, &empty_set);
        cp.set_binding_set(3, &mats_set);
        cp.dispatch(CASES as u32, 1, 1);
    }
    let s = device.submit(QueueKind::Graphics, enc);
    device.wait(&s).unwrap();
    let got: Vec<f32> = bytemuck::cast_slice(&device.read_buffer(&out, 0, out.size()).unwrap()).to_vec();

    let mut worst = 0.0f32;
    for (i, c) in cases.iter().enumerate() {
        let input = SurfaceInput {
            position: Dual3::constant(Vec4::from(c.position).truncate()),
            normal: Vec4::from(c.normal).truncate(),
            tangent: Vec4::from(c.tangent),
            uv0: Dual2 { v: Vec2::new(c.uv[0], c.uv[1]), dx: Vec2::new(c.uv[2], c.uv[3]), dy: Vec2::new(c.uv_dy[0], c.uv_dy[1]) },
            color: Vec4::from(c.color),
            front_facing: c.uv_dy[2] > 0.5,
            material: c.uv_dy[3] as u32,
            instance: 7,
            ..Default::default()
        };
        let rec: &OpenPbrGpu = &records[input.material as usize];
        let sample = |slot: u32, _uv: Dual2| {
            if slot == TextureRef::new(&normal_tex).unwrap_or_else(|| unreachable!()).texture().id().unwrap().index() {
                as_vec([153, 102, 230, 255])
            } else {
                as_vec([0, 128, 64, 255])
            }
        };
        let s = openpbr::evaluate(&input, rec, &sample);
        let want = [
            s.geom.normal.x, s.geom.normal.y, s.geom.normal.z,
            s.geom.tangent.x, s.geom.tangent.y, s.geom.tangent.z,
            s.geom.geometric_normal.x, s.geom.geometric_normal.y, s.geom.geometric_normal.z,
            s.base.color.x, s.base.color.y, s.base.color.z,
            s.base.specular_roughness, s.base.metalness,
            s.emission.x, s.emission.y, s.emission.z,
            s.geom.opacity, s.profile as f32, s.geom.thin_walled as u32 as f32,
            s.coat.weight, s.fuzz.roughness, s.ids.material as f32, s.ids.instance as f32,
        ];
        for (k, w) in want.iter().enumerate() {
            let g = got[i * WORDS + k];
            let d = (g - w).abs();
            worst = worst.max(d);
            // Normalizations and an 8-bit texel: a few ULP of single precision.
            assert!(d <= 2e-6, "case {i} word {k}: gpu {g}, mirror {w}");
        }
    }
    eprintln!("worst |gpu − mirror| = {worst:e}");
    assert!(device.take_errors().is_empty(), "no GPU validation errors");
    // Back faces flip the frame; a degenerate tangent is replaced by an orthogonal one.
    assert!(got[3 * WORDS + 8] < 0.0, "case 3 is a back face");
    let t4 = Vec3::new(got[4 * WORDS + 3], got[4 * WORDS + 4], got[4 * WORDS + 5]);
    let n4 = Vec3::new(got[4 * WORDS + 6], got[4 * WORDS + 7], got[4 * WORDS + 8]);
    assert!(t4.dot(n4).abs() < 1e-5 && (t4.length() - 1.0).abs() < 1e-5);
}
