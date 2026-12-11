//! GPU cost of converting stored positions to render space, as a vertex shader would: read a
//! position, convert, write the result. Compared with reading an f32 position that is already
//! camera-relative. Wall time of one dispatch (median of 15), so it includes submit overhead
//! (~60 µs); the difference between rows is the conversion and its extra bytes.
//!
//! `cargo bench -p conformance --bench precision`

use std::time::Instant;

use conformance::*;
use glam::DVec3;
use gpu::*;
use precision::*;

const N: usize = 1 << 22; // 4M positions

fn main() {
    let device = device();
    let caps = device.caps();
    println!("{} ({:?}), {}M positions per dispatch\n", caps.adapter.name, caps.adapter.backend, N >> 20);
    let mut rng = Rng(21);
    let site = DVec3::new(6.371e6, 0.0, 0.0);
    let positions: Vec<GpuPos> = (0..N).map(|_| GpuPos::from_f64(site + rng.vec(2000.0)).unwrap()).collect();
    let chunk = GpuPos::from_f64(site).unwrap();
    let locals: Vec<[i32; 4]> = positions.iter().map(|p| chunk.local_offset(*p, 0).unwrap().extend(0).to_array()).collect();
    let plain: Vec<[f32; 4]> = positions.iter().map(|p| p.relative_to(chunk).extend(0.0).to_array()).collect();
    let frame = FrameView::new(site + DVec3::splat(1.0), &Pose::WORLD).unwrap();
    let chunk_words: [u32; 8] = [chunk.hi[0] as u32, chunk.hi[1] as u32, chunk.hi[2] as u32, 0, chunk.lo[0], chunk.lo[1], chunk.lo[2], 0];

    let common = "
@group(1) @binding(0) var<uniform> frame: FrameView;
@group(1) @binding(1) var<uniform> chunk: array<vec4<u32>, 2>;
@group(1) @binding(3) var<storage, read_write> out: array<vec4<f32>>;";
    let variants: [(&str, String, &[u8], usize); 3] = [
        (
            "f32, already camera-relative (16 B)",
            format!("{common}\n@group(1) @binding(2) var<storage, read> src: array<vec4<f32>>;\n@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) {{ out[g.x] = vec4<f32>(frame_dir_to_render(frame, src[g.x].xyz), 1.0); }}"),
            bytemuck::cast_slice(&plain),
            16,
        ),
        (
            "GpuPos per position (24 B)",
            format!("{common}\n@group(1) @binding(2) var<storage, read> src: array<GpuPos>;\n@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) {{ out[g.x] = vec4<f32>(frame_to_render(frame, gpu_pos(src[g.x])), 1.0); }}"),
            bytemuck::cast_slice(&positions),
            24,
        ),
        (
            "chunk GpuPos + i32 local (16 B)",
            format!("{common}\n@group(1) @binding(2) var<storage, read> src: array<vec4<i32>>;\n@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) {{ let c = Fixed3(bitcast<vec3<i32>>(chunk[0].xyz), chunk[1].xyz); out[g.x] = vec4<f32>(frame_to_render(frame, fixed3_add_local(c, src[g.x].xyz, 0u)), 1.0); }}"),
            bytemuck::cast_slice(&locals),
            16,
        ),
    ];

    let layout = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "bench",
            entries: &[BindingKind::Uniform, BindingKind::Uniform, BindingKind::Storage { read_only: true }, BindingKind::Storage { read_only: false }],
        })
        .unwrap();
    let fbuf = device
        .create_buffer_init(&BufferDesc { label: "frame", size: 0, usage: BufferUsage::UNIFORM, pool: MemoryPool::BUFFERS }, bytemuck::bytes_of(&frame))
        .unwrap();
    let cbuf = device
        .create_buffer_init(&BufferDesc { label: "chunk", size: 0, usage: BufferUsage::UNIFORM, pool: MemoryPool::BUFFERS }, bytemuck::cast_slice(&chunk_words))
        .unwrap();
    let out = device.create_buffer(&BufferDesc { label: "out", size: (N * 16) as u64, usage: BufferUsage::STORAGE, pool: MemoryPool::BUFFERS }).unwrap();
    // Two rounds; only the second is reported, so the GPU's clocks have ramped up for all rows.
    for round in 0..2 {
        for (name, source, bytes, stride) in &variants {
            let (name, bytes, stride) = (*name, *bytes, *stride);
            let src = device.create_buffer_init(&BufferDesc { label: "src", size: 0, usage: BufferUsage::STORAGE, pool: MemoryPool::BUFFERS }, bytes).unwrap();
            let set = device.create_binding_set(&layout, &[Binding::Buffer(&fbuf), Binding::Buffer(&cbuf), Binding::Buffer(&src), Binding::Buffer(&out)]).unwrap();
            let shader = device.create_shader(&ShaderDesc { label: "bench", source: &with_precision(source) }).unwrap();
            let pipeline =
                device.create_compute_pipeline(&ComputePipelineDesc { label: "bench", shader: &shader, entry: "main", sets: &[&layout], immediate_size: 0 }).unwrap();
            let mut times = Vec::new();
            for _ in 0..15 {
                let mut enc = device.encoder("bench");
                {
                    let mut pass = enc.compute_pass("bench", false);
                    pass.set_pipeline(&pipeline);
                    pass.set_binding_set(1, &set);
                    pass.dispatch((N / 256) as u32, 1, 1);
                }
                let t = Instant::now();
                device.submit(QueueKind::Compute, enc);
                device.wait_idle().unwrap();
                times.push(t.elapsed().as_secs_f64());
            }
            times.sort_by(f64::total_cmp);
            let s = times[times.len() / 2];
            let gb = (N * (stride + 16)) as f64 / s / 1e9;
            if round == 1 {
                println!("  {name:<38} {:>6.3} ms  ({:>5.2} ns per position, {gb:>5.0} GB/s moved)", s * 1e3, s * 1e9 / N as f64);
            }
        }
    }
    let errors = device.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
}
