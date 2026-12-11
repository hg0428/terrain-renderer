//! `precision` on the GPU (decision 0004): layouts, the CPU mirror, frames, seams, invariance.

use conformance::*;
use glam::{DMat3, DQuat, DVec3, IVec3, Mat4, Vec3};
use gpu::*;
use precision::*;

fn words<T: bytemuck::Pod>(v: &[T]) -> &[u8] {
    bytemuck::cast_slice(v)
}

fn f(w: u32) -> f32 {
    f32::from_bits(w)
}

fn bitwise_expected(device: &Device) -> bool {
    // Decision 0004: bit-identical to the CPU on Metal (measured); elsewhere, the bound only.
    device.caps().adapter.backend == Backend::Metal
}

#[test]
fn layouts_round_trip_through_storage_and_uniform_buffers() {
    let device = device();
    let mut rng = Rng(11);
    let positions: Vec<GpuPos> = (0..4).map(|_| GpuPos::from_f64(rng.vec(1e12)).unwrap()).collect();
    let frames: Vec<FrameView> = (0..4)
        .map(|i| FrameView::from_origin(positions[i], DQuat::from_euler(glam::EulerRot::XYZ, rng.unit(), rng.unit(), rng.unit())))
        .collect();
    let source = "
@group(1) @binding(0) var<storage, read> positions: array<GpuPos>;
@group(1) @binding(1) var<storage, read> frames: array<FrameView>;
@group(1) @binding(2) var<uniform> uframes: array<FrameView, 4>;
@group(1) @binding(3) var<storage, read_write> out: array<u32>;

fn put_frame(o: u32, f: FrameView) {
    let p = frame_origin(f);
    out[o] = bitcast<u32>(p.hi.x); out[o + 1u] = bitcast<u32>(p.hi.y); out[o + 2u] = bitcast<u32>(p.hi.z);
    out[o + 3u] = p.lo.x; out[o + 4u] = p.lo.y; out[o + 5u] = p.lo.z;
    for (var c = 0u; c < 4u; c++) {
        out[o + 6u + c] = bitcast<u32>(f.axis_x[c]);
        out[o + 10u + c] = bitcast<u32>(f.axis_y[c]);
        out[o + 14u + c] = bitcast<u32>(f.axis_z[c]);
    }
}

@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    let p = gpu_pos(positions[i]);
    let o = i * 48u;
    out[o] = bitcast<u32>(p.hi.x); out[o + 1u] = bitcast<u32>(p.hi.y); out[o + 2u] = bitcast<u32>(p.hi.z);
    out[o + 3u] = p.lo.x; out[o + 4u] = p.lo.y; out[o + 5u] = p.lo.z;
    put_frame(o + 6u, frames[i]);
    put_frame(o + 24u, uframes[i]);
}";
    let out = compute(&device, source, &[Input::Storage(words(&positions)), Input::Storage(words(&frames)), Input::Uniform(words(&frames))], 4 * 48, 1)
        .unwrap();
    for i in 0..4 {
        let o = &out[i * 48..];
        let p = positions[i];
        let expect_pos: Vec<u32> = p.hi.iter().map(|h| *h as u32).chain(p.lo).collect();
        assert_eq!(&o[..6], &expect_pos[..], "GpuPos {i}");
        let fr = frames[i];
        let mut expect_frame: Vec<u32> = fr.origin_hi.iter().map(|h| *h as u32).chain(fr.origin_lo).collect();
        expect_frame.extend(fr.axes.iter().flatten().map(|v| v.to_bits()));
        assert_eq!(&o[6..24], &expect_frame[..], "FrameView {i} (storage)");
        assert_eq!(&o[24..42], &expect_frame[..], "FrameView {i} (uniform)");
    }
    assert!(device.take_errors().is_empty());
}

/// Random but adversarial: positions at many scales, pairs straddling unit boundaries, every
/// shift, cell and period size.
/// Per case: two positions, a local offset (xyz) with its shift (w), and (cell log2, period log2).
type MirrorCases = (Vec<GpuPos>, Vec<GpuPos>, Vec<[i32; 4]>, Vec<[i32; 4]>);

fn mirror_cases(rng: &mut Rng, n: usize) -> MirrorCases {
    let (mut a, mut b, mut locals, mut params) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let scales = [1.0, 4096.0, 8192.0, 6.371e6, 4.2e7, 1.5e11, LIMIT];
    let dists = [1e-5, 1e-2, 1.0, 100.0, 4095.9, 4096.1, 1e5, 1e9, 1e12];
    for i in 0..n {
        let origin = if i % 5 == 0 {
            // On a unit boundary, give or take a few steps.
            let k = (rng.signed() * 1e6).round();
            DVec3::splat(k * UNIT + (rng.below(9) as f64 - 4.0) * RESOLUTION)
        } else {
            rng.vec(scales[i % scales.len()])
        };
        let pa = GpuPos::from_f64(origin.clamp(DVec3::splat(-LIMIT), DVec3::splat(LIMIT))).unwrap();
        let pb = pa.offset(rng.vec(dists[(i / 7) % dists.len()])).unwrap_or(pa);
        let shift = rng.below(32) as i32;
        let local = [(rng.signed() * 2.1e9) as i32, (rng.signed() * 5e4) as i32, (rng.signed() * 3.0) as i32, shift];
        let cell = rng.below(64) as i32 + RESOLUTION_LOG2;
        let period = rng.below(64) as i32 + RESOLUTION_LOG2;
        a.push(pa);
        b.push(pb);
        locals.push(local);
        params.push([cell, period, 0, 0]);
    }
    (a, b, locals, params)
}

#[test]
fn shader_functions_match_their_cpu_mirrors() {
    let device = device();
    let n = 64 * 400;
    let (a, b, locals, params) = mirror_cases(&mut Rng(12), n);
    let source = "
@group(1) @binding(0) var<storage, read> pa: array<GpuPos>;
@group(1) @binding(1) var<storage, read> pb: array<GpuPos>;
@group(1) @binding(2) var<storage, read> locals: array<vec4<i32>>;
@group(1) @binding(3) var<storage, read> params: array<vec4<i32>>;
@group(1) @binding(4) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    let a = gpu_pos(pa[i]);
    let b = gpu_pos(pb[i]);
    let o = i * 16u;
    let d = fixed3_sub(b, a);
    out[o] = bitcast<u32>(d.x); out[o + 1u] = bitcast<u32>(d.y); out[o + 2u] = bitcast<u32>(d.z);
    let l = fixed3_add_local(a, locals[i].xyz, u32(locals[i].w));
    out[o + 3u] = bitcast<u32>(l.hi.x); out[o + 4u] = bitcast<u32>(l.hi.y); out[o + 5u] = bitcast<u32>(l.hi.z);
    out[o + 6u] = l.lo.x; out[o + 7u] = l.lo.y; out[o + 8u] = l.lo.z;
    let c = fixed3_cell(b, params[i].x);
    out[o + 9u] = bitcast<u32>(c.x); out[o + 10u] = bitcast<u32>(c.y); out[o + 11u] = bitcast<u32>(c.z);
    let p = fixed3_periodic(b, params[i].y);
    out[o + 12u] = bitcast<u32>(p.x); out[o + 13u] = bitcast<u32>(p.y); out[o + 14u] = bitcast<u32>(p.z);
}";
    let out = compute(
        &device,
        source,
        &[Input::Storage(words(&a)), Input::Storage(words(&b)), Input::Storage(words(&locals)), Input::Storage(words(&params))],
        n * 16,
        (n / 64) as u32,
    )
    .unwrap();
    let bitwise = bitwise_expected(&device);
    let mut sub_mismatch = 0;
    let mut periodic_mismatch = 0;
    for i in 0..n {
        let o = &out[i * 16..i * 16 + 16];
        // sub: bound everywhere, bits where promised.
        let gpu = Vec3::new(f(o[0]), f(o[1]), f(o[2]));
        let cpu = b[i].relative_to(a[i]);
        let exact = b[i].relative_to_f64(a[i]);
        for ax in 0..3 {
            let bound = if exact[ax].abs() < NEAR { ulp(gpu[ax]) / 2.0 } else { 2.0 * ulp(gpu[ax]) };
            assert!((gpu[ax] as f64 - exact[ax]).abs() <= bound, "case {i} axis {ax}: {} vs {}", gpu[ax], exact[ax]);
        }
        sub_mismatch += (gpu.to_array().map(f32::to_bits) != cpu.to_array().map(f32::to_bits)) as usize;
        // add_local and cell are integer results: exact on every backend.
        let l = a[i].add_local(IVec3::new(locals[i][0], locals[i][1], locals[i][2]), locals[i][3] as u32);
        let expect: Vec<u32> = l.hi.iter().map(|h| *h as u32).chain(l.lo).collect();
        assert_eq!(&o[3..9], &expect[..], "add_local case {i}");
        let c = b[i].cell(params[i][0]);
        assert_eq!(&o[9..12], &c.to_array().map(|v| v as u32)[..], "cell case {i}, log2 {}", params[i][0]);
        // periodic: one f32 rounding.
        let p = b[i].periodic(params[i][1]);
        for ax in 0..3 {
            assert!((f(o[12 + ax]) - p[ax]).abs() as f64 <= ulp(p[ax]), "periodic case {i}");
        }
        periodic_mismatch += (o[12..15] != p.to_array().map(f32::to_bits)) as usize;
    }
    eprintln!("{n} cases: sub differs bitwise from the CPU in {sub_mismatch}, periodic in {periodic_mismatch}");
    if bitwise {
        assert_eq!(sub_mismatch, 0, "Metal is expected to match the CPU mirror bit for bit");
        assert_eq!(periodic_mismatch, 0);
    }
    assert!(device.take_errors().is_empty());
}

/// Several views and frames in one dispatch: two cameras far apart, the world frame and a
/// spinning body at 1 AU. Each result is checked against f64 truth.
/// system.md §5's precision check: a scene and camera shifted together by any fixed-point amount
/// (whole units or not) give bit-identical render-space positions on the GPU. (A shift applied
/// in f64 rounds each position to the 1.9 µm grid separately, so it agrees only to that.)
#[test]
fn shifting_camera_and_scene_together_changes_no_bits_on_the_gpu() {
    let device = device();
    let mut rng = Rng(17);
    let unit = 1i64 << (UNIT_LOG2 - RESOLUTION_LOG2);
    let rot = DQuat::from_euler(glam::EulerRot::ZXY, 0.7, 0.2, -1.3);
    let n = 64 * 64;
    let (mut points, mut frames) = (Vec::with_capacity(2 * n), Vec::with_capacity(2 * n));
    while points.len() < 2 * n {
        let c = GpuPos::from_f64(rng.vec(1e11)).unwrap();
        let scale = [0.5, 300.0, 5000.0, 1e6, 1e10][rng.below(5) as usize];
        let Ok(p) = c.offset(rng.vec(scale)) else { continue };
        let k = if points.len() % 4 == 0 {
            glam::I64Vec3::new(unit * 1_000_003, -unit * 77, unit * 5)
        } else {
            glam::I64Vec3::new((rng.signed() * 1e17) as i64, (rng.signed() * 1e17) as i64, (rng.signed() * 1e17) as i64)
        };
        let (Ok(c2), Ok(p2)) = (GpuPos::from_fixed(c.to_fixed() + k), GpuPos::from_fixed(p.to_fixed() + k)) else { continue };
        points.extend([p, p2]);
        frames.extend([FrameView::from_origin(c, rot), FrameView::from_origin(c2, rot)]);
    }
    let source = "
@group(1) @binding(0) var<storage, read> frames: array<FrameView>;
@group(1) @binding(1) var<storage, read> points: array<GpuPos>;
@group(1) @binding(2) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    let r = frame_to_render(frames[i], gpu_pos(points[i]));
    out[4u * i] = bitcast<u32>(r.x); out[4u * i + 1u] = bitcast<u32>(r.y); out[4u * i + 2u] = bitcast<u32>(r.z);
}";
    let out = compute(&device, source, &[Input::Storage(words(&frames)), Input::Storage(words(&points))], 2 * n * 4, (2 * n / 64) as u32).unwrap();
    let differ = (0..n).filter(|&i| out[8 * i..8 * i + 3] != out[8 * i + 4..8 * i + 7]).count();
    eprintln!("{n} shifted pairs: {differ} differ in any bit");
    assert_eq!(differ, 0);
    assert!(device.take_errors().is_empty());
}

#[test]
fn views_with_different_origins_and_rotating_frames_share_a_dispatch() {
    let device = device();
    let mut rng = Rng(13);
    let au = 1.495978707e11;
    let earth = Pose::spin(DVec3::new(au, 0.0, 0.0), DQuat::from_rotation_x(0.409), 7.292e-5, 1.0, 3.7e8);
    let moon = Pose::spin(DVec3::new(au + 3.844e8, 0.0, 1e7), DQuat::from_rotation_y(0.1), 2.66e-6, 0.0, 3.7e8);
    // View A stands on Earth; view B orbits the Moon 1000 km up.
    let site = DVec3::new(0.3, -0.5, 0.81).normalize() * 6.371e6;
    let cam_a = earth.to_world(site + DVec3::new(0.0, 0.0, 1.8));
    let cam_b = moon.to_world(DVec3::new(0.0, 2.737e6, 0.0));
    let poses = [Pose::WORLD, earth, moon];
    let cams = [cam_a, cam_b];
    let frames: Vec<FrameView> = cams.iter().flat_map(|c| poses.iter().map(move |p| FrameView::new(*c, p).unwrap())).collect();

    // Points stored in each frame, near each camera and far away.
    let n = 64 * 60;
    let (mut points, mut which) = (Vec::new(), Vec::new());
    for i in 0..n {
        let frame = i % 3;
        let view = (i / 3) % 2;
        let pose = &poses[frame];
        let near_cam = pose.to_local(cams[view]);
        let d = [0.5, 30.0, 4000.0, 1e6, 4e8][(i / 6) % 5];
        let p = GpuPos::from_f64(near_cam + rng.vec(d)).unwrap();
        points.push(p);
        which.push([(view * 3 + frame) as u32, 0, 0, 0]);
    }
    let source = "
@group(1) @binding(0) var<storage, read> frames: array<FrameView>;
@group(1) @binding(1) var<storage, read> points: array<GpuPos>;
@group(1) @binding(2) var<storage, read> which: array<vec4<u32>>;
@group(1) @binding(3) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    let r = frame_to_render(frames[which[i].x], gpu_pos(points[i]));
    out[4u * i] = bitcast<u32>(r.x); out[4u * i + 1u] = bitcast<u32>(r.y); out[4u * i + 2u] = bitcast<u32>(r.z);
}";
    let out = compute(&device, source, &[Input::Storage(words(&frames)), Input::Storage(words(&points)), Input::Storage(words(&which))], n * 4, (n / 64) as u32)
        .unwrap();
    let mut worst_rel: f64 = 0.0;
    let mut mismatch = 0;
    for i in 0..n {
        let fv = frames[which[i][0] as usize];
        let pose = &poses[which[i][0] as usize % 3];
        let gpu = Vec3::new(f(out[4 * i]), f(out[4 * i + 1]), f(out[4 * i + 2]));
        // Truth from the exact stored integers and the f64 rotation.
        let truth = DMat3::from_quat(pose.rotation) * points[i].relative_to_f64(fv.origin());
        let err = (gpu.as_dvec3() - truth).length();
        // f32 rotation of an f32 vector: a few f32 spacings of |r|.
        let bound = 4.0 * f32::EPSILON as f64 * truth.length() + 1e-9;
        assert!(err <= bound, "case {i}: err {err:e} at {:.3e} m", truth.length());
        worst_rel = worst_rel.max(err / truth.length().max(1e-9));
        mismatch += (gpu.to_array().map(f32::to_bits) != fv.to_render(points[i]).to_array().map(f32::to_bits)) as usize;
    }
    eprintln!("{n} cases over 2 views × 3 frames: worst relative error {worst_rel:.1e}; GPU differs from the CPU rotation in {mismatch} (multiply-add fusion; not promised)");
    assert!(device.take_errors().is_empty());
}

/// Shared edge points encoded by two neighbouring chunks: with integer local offsets they are
/// bit-identical in render space from every camera; with f32 offsets from each chunk's own
/// render-space origin (first-light before F2) they are not.
#[test]
fn integer_local_offsets_meet_exactly_and_f32_offsets_do_not() {
    let device = device();
    let mut rng = Rng(14);
    let shift = 3;
    let n = 64 * 200;
    let (mut chunks, mut locals, mut f32_locals, mut cams) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..n / 2 {
        let site = rng.vec(1.0).normalize() * 6.371e6;
        let a = GpuPos::from_f64(site + rng.vec(4000.0)).unwrap().align(shift);
        let b = GpuPos::from_f64(site + rng.vec(4000.0)).unwrap().align(shift);
        let edge = GpuPos::from_f64(site + rng.vec(100.0)).unwrap();
        // Cameras near the edge; every fourth sits on a unit boundary.
        let mut cam = site + rng.vec(50.0);
        if i % 4 == 0 {
            cam.x = (cam.x / UNIT).round() * UNIT + rng.signed() * 1e-3;
        }
        let cam = GpuPos::from_f64(cam).unwrap();
        for chunk in [a, b] {
            chunks.push(chunk);
            locals.push(chunk.local_offset(edge, shift).unwrap().extend(shift as i32).to_array());
            let off = edge.relative_to_f64(chunk).as_vec3();
            f32_locals.push([off.x, off.y, off.z, 0.0]);
            cams.push(cam);
        }
    }
    let source = "
@group(1) @binding(0) var<storage, read> chunks: array<GpuPos>;
@group(1) @binding(1) var<storage, read> locals: array<vec4<i32>>;
@group(1) @binding(2) var<storage, read> f32_locals: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read> cams: array<GpuPos>;
@group(1) @binding(4) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    let chunk = gpu_pos(chunks[i]);
    let cam = gpu_pos(cams[i]);
    let exact = fixed3_sub(fixed3_add_local(chunk, locals[i].xyz, u32(locals[i].w)), cam);
    let rounded = fixed3_sub(chunk, cam) + f32_locals[i].xyz;
    out[8u * i] = bitcast<u32>(exact.x); out[8u * i + 1u] = bitcast<u32>(exact.y); out[8u * i + 2u] = bitcast<u32>(exact.z);
    out[8u * i + 4u] = bitcast<u32>(rounded.x); out[8u * i + 5u] = bitcast<u32>(rounded.y); out[8u * i + 6u] = bitcast<u32>(rounded.z);
}";
    let out = compute(
        &device,
        source,
        &[Input::Storage(words(&chunks)), Input::Storage(words(&locals)), Input::Storage(words(&f32_locals)), Input::Storage(words(&cams))],
        n * 8,
        (n / 64) as u32,
    )
    .unwrap();
    let (mut exact_cracks, mut f32_cracks) = (0, 0);
    for pair in 0..n / 2 {
        let (i, j) = (2 * pair, 2 * pair + 1);
        exact_cracks += (out[8 * i..8 * i + 3] != out[8 * j..8 * j + 3]) as usize;
        f32_cracks += (out[8 * i + 4..8 * i + 7] != out[8 * j + 4..8 * j + 7]) as usize;
    }
    eprintln!("{} shared points: integer offsets differ in {exact_cracks}, f32 offsets in {f32_cracks}", n / 2);
    assert_eq!(exact_cracks, 0);
    // The f32 path must show the problem, or this test could not detect one.
    assert!(f32_cracks > 0, "the counterexample no longer cracks; the test has lost its power");
    assert!(device.take_errors().is_empty());
}

/// A depth prepass and a later pass with an equal depth test must compute the same clip
/// positions. Pass B computes extra outputs so its vertex code differs from pass A's.
fn equal_depth_misses(device: &Device, invariant: bool) -> usize {
    let size = 256u32;
    let attr = if invariant { "@builtin(position) @invariant" } else { "@builtin(position)" };
    let source = format!(
        "
struct Uniforms {{ view_proj: mat4x4<f32>, frame: FrameView, chunk_hi: vec4<i32>, chunk_lo: vec4<u32> }};
@group(1) @binding(0) var<uniform> u: Uniforms;

struct OutA {{ {attr} clip: vec4<f32> }};
struct OutB {{ {attr} clip: vec4<f32>, @location(0) tile: vec3<f32>, @location(1) up: vec3<f32> }};

fn position(local: vec3<i32>) -> Fixed3 {{
    return fixed3_add_local(Fixed3(u.chunk_hi.xyz, u.chunk_lo.xyz), local, 0u);
}}

@vertex
fn vs_a(@location(0) local: vec3<i32>) -> OutA {{
    let r = frame_to_render(u.frame, position(local));
    return OutA(u.view_proj * vec4<f32>(r, 1.0));
}}

@vertex
fn vs_b(@location(0) local: vec3<i32>) -> OutB {{
    let p = position(local);
    let r = frame_to_render(u.frame, p);
    let up = normalize(frame_dir_to_render(u.frame, vec3<f32>(fixed3_periodic(p, 10) - 512.0)));
    return OutB(u.view_proj * vec4<f32>(r, 1.0), fixed3_periodic(p, 4), up * sin(dot(r, up)));
}}

@fragment fn fs_a() -> @location(0) vec4<f32> {{ return vec4<f32>(1.0, 0.0, 0.0, 1.0); }}
@fragment fn fs_b(i: OutB) -> @location(0) vec4<f32> {{ return vec4<f32>(0.0, 1.0, fract(i.tile.x + i.up.y) * 0.001, 1.0); }}"
    );
    let shader = device.create_shader(&ShaderDesc { label: "invariance", source: &with_precision(&source) }).unwrap();
    let layout = device.create_binding_layout(&BindingLayoutDesc { label: "invariance", entries: &[BindingKind::Uniform] }).unwrap();
    let vertex = VertexLayout { stride: 16, step: StepMode::Vertex, attributes: &[VertexAttribute { location: 0, format: VertexFormat::Sint32x3, offset: 0 }] };
    let pipeline = |vs: &str, fs: &str, compare: Compare, write: bool| {
        device
            .create_render_pipeline(&RenderPipelineDesc {
                label: "invariance",
                shader: &shader,
                vertex_entry: vs,
                fragment_entry: Some(fs),
                vertex_buffers: std::slice::from_ref(&vertex),
                targets: &[ColorTarget { format: Format::Rgba8Unorm, blend: Blend::Replace }],
                depth: Some(DepthState { format: Format::Depth32Float, write, compare }),
                primitive: Primitive { cull: Cull::None, ..Default::default() },
                sets: &[&layout],
                immediate_size: 0,
            })
            .unwrap()
    };
    let (a, b) = (pipeline("vs_a", "fs_a", Compare::Greater, true), pipeline("vs_b", "fs_b", Compare::Equal, false));

    // A bumpy 128 × 128 terrain patch at Earth radius, 400 m square, under and ahead of a camera
    // 20 m up.
    let site = DVec3::new(0.6, -0.48, 0.64).normalize() * 6.371e6;
    let chunk = GpuPos::from_f64(site).unwrap();
    let up = site.normalize();
    let east = DVec3::Z.cross(up).normalize();
    let north = up.cross(east);
    let grid = 128;
    let mut verts: Vec<[i32; 4]> = Vec::new();
    for j in 0..=grid {
        for i in 0..=grid {
            let (x, y) = (i as f64 * 3.2 - 205.0, j as f64 * 3.2 - 60.0);
            let h = (x * 0.37).sin() * 0.8 + (y * 0.21).cos() * 1.3 + (x * y * 0.003).sin() * 0.4;
            let p = GpuPos::from_f64(site + east * x + north * y + up * h).unwrap();
            let l = chunk.local_offset(p, 0).unwrap();
            verts.push([l.x, l.y, l.z, 0]);
        }
    }
    let mut indices: Vec<u32> = Vec::new();
    let row = grid + 1;
    for j in 0..grid {
        for i in 0..grid {
            let k = j * row + i;
            indices.extend_from_slice(&[k, k + 1, k + row + 1, k, k + row + 1, k + row]);
        }
    }
    let camera = site + up * 20.0;
    let frame = FrameView::new(camera, &Pose::WORLD).unwrap();
    let forward = (north - up * 0.25).as_vec3().normalize();
    let right = forward.cross(up.as_vec3()).normalize();
    let look = Mat4::from_mat3(glam::Mat3::from_cols(right, right.cross(forward), -forward).transpose());
    let view_proj = reversed_infinite_perspective(1.2, 1.0, 0.05) * look;
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Uniforms {
        view_proj: [f32; 16],
        frame: FrameView,
        chunk_hi: [i32; 4],
        chunk_lo: [u32; 4],
    }
    let uniforms = Uniforms {
        view_proj: view_proj.to_cols_array(),
        frame,
        chunk_hi: [chunk.hi[0], chunk.hi[1], chunk.hi[2], 0],
        chunk_lo: [chunk.lo[0], chunk.lo[1], chunk.lo[2], 0],
    };
    let ubuf = device
        .create_buffer_init(&BufferDesc { label: "uniforms", size: 0, usage: BufferUsage::UNIFORM, pool: MemoryPool::BUFFERS }, bytemuck::bytes_of(&uniforms))
        .unwrap();
    let vbuf = device.create_buffer_init(&BufferDesc { label: "vertices", size: 0, usage: BufferUsage::VERTEX, pool: MemoryPool::BUFFERS }, words(&verts)).unwrap();
    let ibuf = device.create_buffer_init(&BufferDesc { label: "indices", size: 0, usage: BufferUsage::INDEX, pool: MemoryPool::BUFFERS }, words(&indices)).unwrap();
    let set = device.create_binding_set(&layout, &[Binding::Buffer(&ubuf)]).unwrap();
    let color = device
        .create_texture(&TextureDesc::d2("color", size, size, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC, MemoryPool::TARGETS))
        .unwrap();
    let depth = device.create_texture(&TextureDesc::d2("depth", size, size, Format::Depth32Float, TextureUsage::RENDER_TARGET, MemoryPool::TARGETS)).unwrap();
    let mut enc = device.encoder("invariance");
    for (k, pipe) in [&a, &b].into_iter().enumerate() {
        let mut pass = enc.render_pass(&RenderPassDesc {
            label: "invariance",
            color: &[ColorAttachment { view: color.view(), load: if k == 0 { Load::Clear([0.0, 0.0, 0.0, 1.0]) } else { Load::Load }, store: true }],
            depth: Some(DepthAttachment { view: depth.view(), load: if k == 0 { Load::Clear(0.0) } else { Load::Load }, store: true }),
            timed: false,
        });
        pass.set_pipeline(pipe);
        pass.set_binding_set(1, &set);
        pass.set_vertex_buffer(0, &vbuf, 0);
        pass.set_index_buffer(&ibuf, 0, IndexFormat::U32);
        pass.draw_indexed(0..indices.len() as u32, 0, 0..1);
    }
    device.submit(QueueKind::Graphics, enc);
    let pixels = device.read_texture_rgba8(&color).unwrap();
    let covered = pixels.chunks(4).filter(|p| p[0] > 0 || p[1] > 0).count();
    if let Ok(path) = std::env::var("CONFORMANCE_DUMP") {
        let mut ppm = format!("P6 {size} {size} 255\n").into_bytes();
        ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
        std::fs::write(format!("{path}-{invariant}.ppm"), ppm).unwrap();
    }
    assert!(covered > (size * size / 4) as usize, "the terrain should cover much of the view ({covered} px)");
    assert!(device.take_errors().is_empty());
    pixels.chunks(4).filter(|p| p[0] > 0).count()
}

#[test]
fn depth_prepass_and_equal_test_agree_with_invariant_positions() {
    let device = device();
    let with = equal_depth_misses(&device, true);
    let without = equal_depth_misses(&device, false);
    eprintln!("pixels the equal-depth pass missed: {with} with @invariant, {without} without");
    assert_eq!(with, 0);
}

#[test]
fn errors_in_the_callers_shader_keep_their_line_numbers() {
    let device = device();
    let source = "fn f() -> f32 {\n    let x: u32 = 1u;\n    let y: f32 = x;\n    return y;\n}\n";
    match device.create_shader(&ShaderDesc { label: "broken", source: &with_precision(source) }) {
        Err(Error::Shader { messages, .. }) => assert!(messages.contains("line 3:"), "{messages}"),
        other => panic!("expected a shader error, got ok={}", other.is_ok()),
    }
}
