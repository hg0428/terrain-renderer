//! Costs the binding model and frame loop depend on. Plain timing (no harness): each figure is
//! the median of several runs, wall-clock on the CPU, including GPU time where a wait is needed.
//!
//! `cargo bench -p gpu`

use std::time::Instant;

use gpu::*;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn solid(device: &Device) -> Texture {
    device
        .create_texture(&TextureDesc::d2("bench", 1, 1, Format::Rgba8Unorm, TextureUsage::SAMPLED, MemoryPool::TEXTURES))
        .expect("texture")
}

fn main() {
    let device = Device::new(&DeviceDesc { label: "bench".into(), tables: TableLimits { textures_2d: 65_536, samplers: 256 }, ..Default::default() })
        .expect("device");
    let caps = device.caps();
    println!("{} ({:?})\n", caps.adapter.name, caps.adapter.backend);

    // 1. Table rebuild at several bound sizes: one texture added, then an encoder created.
    println!("table rebuild (bind group with N bound textures, one change):");
    let mut textures = Vec::new();
    for target in [1_024usize, 4_096, 16_384, 65_000] {
        while textures.len() < target {
            textures.push(solid(&device));
        }
        let mut runs = Vec::new();
        for _ in 0..7 {
            let extra = solid(&device);
            let start = Instant::now();
            let enc = device.encoder("rebuild");
            runs.push(start.elapsed().as_secs_f64() * 1e3);
            device.submit(QueueKind::Graphics, enc);
            drop(extra);
            device.wait_idle().unwrap();
        }
        println!("  {target:>6} textures: {:.3} ms (TableStats says {:.3} ms)", median(runs), device.table_stats().last_rebuild_ms);
    }
    drop(textures);

    // 2. Encoder creation and submit when nothing changed.
    let mut runs = Vec::new();
    for _ in 0..2_000 {
        let start = Instant::now();
        let enc = device.encoder("empty");
        device.submit(QueueKind::Graphics, enc);
        runs.push(start.elapsed().as_secs_f64() * 1e6);
    }
    device.wait_idle().unwrap();
    println!("\nempty encoder + submit, tables unchanged: {:.1} µs", median(runs));

    // 3. Uploads: 64 MiB in 1 MiB pieces, through the encoder's staging belt and through
    //    Device::write_buffer, timed to completion.
    const TOTAL: u64 = 64 << 20;
    const PIECE: usize = 1 << 20;
    let dst = device
        .create_buffer(&BufferDesc { label: "upload target", size: TOTAL, usage: BufferUsage::STORAGE | BufferUsage::COPY_DST, pool: MemoryPool::BUFFERS })
        .unwrap();
    let data = vec![7u8; PIECE];
    let (mut belt, mut queue) = (Vec::new(), Vec::new());
    for _ in 0..5 {
        let start = Instant::now();
        let mut enc = device.encoder("upload");
        for i in 0..TOTAL / PIECE as u64 {
            enc.upload(&dst, i * PIECE as u64, &data).unwrap();
        }
        let sub = device.submit(QueueKind::Transfer, enc);
        device.wait(&sub).unwrap();
        belt.push(start.elapsed().as_secs_f64());

        let start = Instant::now();
        for i in 0..TOTAL / PIECE as u64 {
            device.write_buffer(&dst, i * PIECE as u64, &data);
        }
        let sub = device.submit(QueueKind::Transfer, device.encoder("write_buffer"));
        device.wait(&sub).unwrap();
        queue.push(start.elapsed().as_secs_f64());
    }
    let gbps = |s: f64| TOTAL as f64 / s / 1e9;
    println!("\nupload 64 MiB in 1 MiB pieces, to completion:");
    println!("  Encoder::upload (staging belt): {:.1} GB/s", gbps(median(belt)));
    println!("  Device::write_buffer:           {:.1} GB/s", gbps(median(queue)));

    // 4. Creation costs.
    let mut runs = Vec::new();
    let mut keep = Vec::new();
    for _ in 0..1_000 {
        let start = Instant::now();
        keep.push(solid(&device));
        runs.push(start.elapsed().as_secs_f64() * 1e6);
    }
    println!("\ncreate a 1x1 table texture: {:.1} µs (includes the error scope)", median(runs));
    drop(keep);

    let shader_src = "
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return VOut(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0), p);
}
@fragment fn fs(v: VOut) -> @location(0) vec4<f32> { return tex2d_sample(1u, 0u, v.uv); }";
    let mut shader_ms = Vec::new();
    let mut pipe_ms = Vec::new();
    for i in 0..9 {
        // A distinct source each time, so no cache in wgpu or the driver hides the cost.
        let src = format!("{shader_src}\nconst SALT: u32 = {i}u;");
        let start = Instant::now();
        let shader = device.create_shader(&ShaderDesc { label: "bench", source: &src }).unwrap();
        shader_ms.push(start.elapsed().as_secs_f64() * 1e3);
        let start = Instant::now();
        device
            .create_render_pipeline(&RenderPipelineDesc {
                label: "bench",
                shader: &shader,
                vertex_entry: "vs",
                fragment_entry: Some("fs"),
                vertex_buffers: &[],
                targets: &[ColorTarget { format: Format::Rgba8Unorm, blend: Blend::Replace }],
                depth: None,
                primitive: Primitive::default(),
                sets: &[],
                immediate_size: 0,
            })
            .unwrap();
        pipe_ms.push(start.elapsed().as_secs_f64() * 1e3);
    }
    println!("create shader (WGSL parse + validate, prelude included): {:.2} ms", median(shader_ms));
    println!("create render pipeline (backend compile): {:.2} ms", median(pipe_ms));
    assert!(device.take_errors().is_empty());
}
