//! Guards the decision to use hardware ray query through `gpu` for the path tracer, and the
//! silent all-miss failure lab/rayquery-spike saw (6 of 13 runs at 1M triangles x 1,000
//! instances: every ray missed, no error, until the TLAS was rebuilt).

use gpu::*;

/// Plane the heightfield lies on: y = A x + B z + C.
const A: f32 = 0.25;
const B: f32 = 0.5;
const C: f32 = 1.0;
const N: u32 = 8; // cells per side; the field covers x, z in [0, N]
const SECOND: [f32; 3] = [20.0, 5.0, 0.0]; // translation of instance 1

fn field() -> (Vec<f32>, Vec<u32>) {
    let mut v = Vec::new();
    for z in 0..=N {
        for x in 0..=N {
            v.extend([x as f32, A * x as f32 + B * z as f32 + C, z as f32]);
        }
    }
    let mut i = Vec::new();
    for z in 0..N {
        for x in 0..N {
            let a = z * (N + 1) + x;
            i.extend([a, a + N + 1, a + 1, a + 1, a + N + 1, a + N + 2]);
        }
    }
    (v, i)
}

const SHADER: &str = "enable wgpu_ray_query;
struct Ray { o: vec4<f32>, d: vec4<f32> };
struct Hit { t: f32, custom: u32, instance: u32, kind: u32 };
@group(1) @binding(0) var tlas: acceleration_structure;
@group(1) @binding(1) var<storage, read> rays: array<Ray>;
@group(1) @binding(2) var<storage, read_write> hits: array<Hit>;
@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= arrayLength(&rays) { return; }
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(0u, 0xFFu, 0.001, 1.0e4, rays[g.x].o.xyz, rays[g.x].d.xyz));
    loop { if !rayQueryProceed(&rq) { break; } }
    let h = rayQueryGetCommittedIntersection(&rq);
    var out = Hit(0.0, 0u, 0u, 0u);
    if h.kind != RAY_QUERY_INTERSECTION_NONE { out = Hit(h.t, h.instance_custom_data, h.instance_index, 1u); }
    hits[g.x] = out;
}";

/// Distance along unit `d` from `o` to the plane of instance with vertical offset `dy` and
/// x offset `dx` (a translation moves the plane to y = A (x - dx) + B z + C + dy).
fn plane_t(o: [f32; 3], d: [f32; 3], dx: f32, dy: f32) -> f32 {
    (A * (o[0] - dx) + B * o[2] + C + dy - o[1]) / (d[1] - A * d[0] - B * d[2])
}

fn unit(v: [f32; 3]) -> [f32; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / n, v[1] / n, v[2] / n]
}

#[test]
fn heightfield_blas_tlas_ray_query_matches_analytic_distances() {
    let device = Device::new(&DeviceDesc { label: "raytrace test".into(), ..Default::default() }).expect("a GPU");
    if !device.caps().features.contains(Features::RAY_QUERY) {
        println!("skipped: adapter {} has no ray query", device.caps().adapter.name);
        return;
    }
    let (verts, idx) = field();
    let usage = BufferUsage::BLAS_INPUT | BufferUsage::COPY_DST;
    let vb = device.create_buffer_init(&BufferDesc { label: "verts", size: 0, usage, pool: MemoryPool::BUFFERS }, bytemuck::cast_slice(&verts)).unwrap();
    let ib = device.create_buffer_init(&BufferDesc { label: "indices", size: 0, usage, pool: MemoryPool::BUFFERS }, bytemuck::cast_slice(&idx)).unwrap();
    let geometry = TriangleGeometry {
        vertices: &vb,
        first_vertex: 0,
        vertex_stride: 12,
        vertex_count: (verts.len() / 3) as u32,
        indices: &ib,
        first_index: 0,
        index_count: idx.len() as u32,
        opaque: true,
    };
    let blas = device.create_blas(&BlasDesc { label: "field", geometries: std::slice::from_ref(&geometry), prefer_fast_trace: true }).unwrap();
    // Capacity above the instance count: unused slots must be skipped, not trip the build.
    let mut tlas = device.create_tlas(&TlasDesc { label: "scene", max_instances: 4, prefer_fast_build: true }).unwrap();
    let instances = [
        Instance { blas: &blas, transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], custom_index: 7, mask: 0xFF },
        Instance { blas: &blas, transform: [1.0, 0.0, 0.0, SECOND[0], 0.0, 1.0, 0.0, SECOND[1], 0.0, 0.0, 1.0, SECOND[2]], custom_index: 9, mask: 0xFF },
    ];
    tlas.set_instances(&instances).unwrap();

    // (origin, direction, expected instance custom index or None for a miss)
    let down = [0.0, -1.0, 0.0];
    let rays: Vec<([f32; 3], [f32; 3], Option<(u32, f32)>)> = vec![
        ([3.3, 100.0, 2.1], down, Some((7, 0.0))),
        ([23.3, 100.0, 2.1], down, Some((9, SECOND[1]))),
        ([6.9, 50.0, 7.2], down, Some((7, 0.0))),
        ([20.5, 10.0, 0.4], unit([0.3, -1.0, 0.2]), Some((9, SECOND[1]))),
        ([-1.5, 9.0, 1.5], unit([0.3, -1.0, 0.2]), Some((7, 0.0))),
        ([50.0, 100.0, 50.0], down, None),
        ([3.0, 10.0, 3.0], [0.0, 1.0, 0.0], None), // above the field, points away
    ];
    let ray_data: Vec<f32> = rays.iter().flat_map(|(o, d, _)| [o[0], o[1], o[2], 0.0, d[0], d[1], d[2], 0.0]).collect();
    let ray_buf = device
        .create_buffer_init(&BufferDesc { label: "rays", size: 0, usage: BufferUsage::STORAGE, pool: MemoryPool::BUFFERS }, bytemuck::cast_slice(&ray_data))
        .unwrap();
    let hit_buf = device
        .create_buffer(&BufferDesc { label: "hits", size: 16 * rays.len() as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS })
        .unwrap();
    let layout = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "trace",
            entries: &[BindingKind::AccelerationStructure, BindingKind::Storage { read_only: true }, BindingKind::Storage { read_only: false }],
        })
        .unwrap();
    let set = device.create_binding_set(&layout, &[Binding::AccelerationStructure(&tlas), Binding::Buffer(&ray_buf), Binding::Buffer(&hit_buf)]).unwrap();
    let shader = device.create_shader(&ShaderDesc { label: "trace", source: SHADER }).expect("ray query WGSL compiles through the prelude path");
    let pipeline = device.create_compute_pipeline(&ComputePipelineDesc { label: "trace", shader: &shader, entry: "main", sets: &[&layout], immediate_size: 0 }).unwrap();

    // Like the production tracer, finish the BLAS before a TLAS can reference it. On Metal
    // a same-encoder build intermittently missed every ray on round 0, with no device error.
    let mut build = device.encoder("field BLAS");
    build.build_blas(&blas, std::slice::from_ref(&geometry)).unwrap();
    assert!(build.build_tlas(&tlas).is_err(), "a same-encoder TLAS can silently miss on Metal");
    let submitted = device.submit(QueueKind::Compute, build);
    device.wait(&submitted).unwrap();
    // Every round must hit, including the first build and later instance updates.
    for round in 0..24 {
        let mut enc = device.encoder("build and trace");
        if round % 3 == 1 {
            tlas.set_instances(&instances).unwrap();
        }
        enc.build_tlas(&tlas).unwrap();
        {
            let mut pass = enc.compute_pass("trace", false);
            pass.set_pipeline(&pipeline);
            pass.set_binding_set(1, &set);
            pass.dispatch((rays.len() as u32).div_ceil(8), 1, 1);
        }
        let s = device.submit(QueueKind::Compute, enc);
        device.wait(&s).unwrap();
        assert!(device.take_errors().is_empty(), "round {round}: {:?}", device.take_errors());
        let bytes = device.read_buffer(&hit_buf, 0, 16 * rays.len() as u64).unwrap();
        let words: &[u32] = bytemuck::cast_slice(&bytes);
        for (i, (o, d, expect)) in rays.iter().enumerate() {
            let (t, custom, kind) = (f32::from_bits(words[i * 4]), words[i * 4 + 1], words[i * 4 + 3]);
            match expect {
                Some((want_custom, dy)) => {
                    let dx = if *want_custom == 9 { SECOND[0] } else { 0.0 };
                    let want_t = plane_t(*o, *d, dx, *dy);
                    assert_eq!(kind, 1, "round {round}, ray {i}: missed (silent all-miss state)");
                    assert_eq!(custom, *want_custom, "round {round}, ray {i}: wrong instance");
                    assert!((t - want_t).abs() < 2e-3, "round {round}, ray {i}: t {t}, analytic {want_t}");
                }
                None => assert_eq!(kind, 0, "round {round}, ray {i}: expected a miss, got t {t}"),
            }
        }
    }
    println!("ray query on {}: 24 rounds x {} rays matched analytic distances", device.caps().adapter.name, rays.len());
}
