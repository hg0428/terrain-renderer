//! timing-spike: are wgpu's timestamp queries trustworthy on this GPU?
//!
//! 1. Calibrate the GPU tick against the CPU clock (Metal: `sampleTimestamps`), instead of
//!    trusting wgpu's assumed period.
//! 2. Time compute and render passes whose cost we control (an ALU loop of N iterations) and
//!    check that the times are ordered and scale with N.
//! 3. Compare with wall-clock time around submit + wait.

use std::time::{Duration, Instant};

const SIZE: u32 = 1024; // render target and compute grid: SIZE × SIZE threads/pixels
const QUERIES: u32 = 64;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
}

fn gpu() -> Gpu {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("adapter");
    let wanted = wgpu::Features::TIMESTAMP_QUERY;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: None,
        required_features: wanted,
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .expect("device with TIMESTAMP_QUERY");
    Gpu { device, queue, info: adapter.get_info() }
}

/// Nanoseconds per GPU tick, from two CPU/GPU timestamp pairs `gap` apart (Metal only).
#[cfg(target_vendor = "apple")]
fn calibrate(g: &Gpu, gap: Duration) -> Option<f64> {
    use objc2_metal::MTLDevice;
    let sample = || -> Option<(u64, u64)> {
        let mut cpu = 0u64;
        let mut gpu = 0u64;
        // SAFETY: as_hal returns the live Metal device; the pointers are to locals.
        unsafe {
            let hal = g.device.as_hal::<wgpu::hal::api::Metal>()?;
            hal.raw_device().sampleTimestamps_gpuTimestamp(std::ptr::NonNull::from(&mut cpu), std::ptr::NonNull::from(&mut gpu));
        }
        Some((cpu, gpu))
    };
    let (c0, g0) = sample()?;
    let t0 = Instant::now();
    std::thread::sleep(gap);
    let (c1, g1) = sample()?;
    let wall_ns = t0.elapsed().as_nanos() as f64;
    // The CPU value is mach_absolute_time; convert through the wall clock rather than assume
    // a timebase.
    let cpu_ticks = (c1 - c0) as f64;
    let gpu_ticks = (g1 - g0) as f64;
    println!("  calibration over {:.0} ms: cpu ticks {cpu_ticks:.0} ({:.3} ns/tick), gpu ticks {gpu_ticks:.0}", wall_ns / 1e6, wall_ns / cpu_ticks);
    Some(wall_ns / gpu_ticks)
}

#[cfg(not(target_vendor = "apple"))]
fn calibrate(_: &Gpu, _: Duration) -> Option<f64> {
    None
}

const COMPUTE: &str = "
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@group(0) @binding(1) var<uniform> iters: u32;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    var x = f32(g.x) * 1e-3 + f32(g.y) * 1e-4;
    for (var i = 0u; i < iters; i++) { x = fract(x * 1.0001 + 0.37) * 1.3; }
    out[g.y * 1024u + g.x] = x;
}";

const RENDER: &str = "
@group(0) @binding(0) var<uniform> iters: u32;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    var x = p.x * 1e-3 + p.y * 1e-4;
    for (var i = 0u; i < iters; i++) { x = fract(x * 1.0001 + 0.37) * 1.3; }
    return vec4<f32>(x, 0.0, 0.0, 1.0);
}";

struct Kit {
    compute: wgpu::ComputePipeline,
    /// One uniform (and bind group) per pass slot, so passes in one encoder can differ.
    compute_groups: Vec<wgpu::BindGroup>,
    render: wgpu::RenderPipeline,
    render_groups: Vec<wgpu::BindGroup>,
    iters: Vec<wgpu::Buffer>,
    target: wgpu::TextureView,
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
}

fn kit(g: &Gpu) -> Kit {
    let d = &g.device;
    let out = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: (SIZE * SIZE * 4) as u64, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
    let cs = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(COMPUTE.into()) });
    let compute = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &cs,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let iters: Vec<wgpu::Buffer> = (0..QUERIES / 2)
        .map(|_| d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }))
        .collect();
    let compute_groups = iters
        .iter()
        .map(|u| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &compute.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: u.as_entire_binding() }],
            })
        })
        .collect();
    let rs = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(RENDER.into()) });
    let render = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState { module: &rs, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(wgpu::FragmentState {
            module: &rs,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let render_groups = iters
        .iter()
        .map(|u| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &render.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() }],
            })
        })
        .collect();
    let target = d
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    let queries = d.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: QUERIES });
    let resolve = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: QUERIES as u64 * 8,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: QUERIES as u64 * 8,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    Kit { compute, compute_groups, render, render_groups, iters, target, queries, resolve, readback }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Compute,
    Render,
}

/// Records `passes` passes (kind, iterations) in one encoder, each with begin/end timestamps.
/// Returns the raw (begin, end) tick pairs and the wall time of submit + wait.
fn run(g: &Gpu, k: &Kit, passes: &[(Kind, u32)]) -> (Vec<(u64, u64)>, f64) {
    let mut enc = g.device.create_command_encoder(&Default::default());
    record(g, k, &mut enc, passes);
    let n = passes.len() as u32 * 2;
    enc.resolve_query_set(&k.queries, 0..n, &k.resolve, 0);
    enc.copy_buffer_to_buffer(&k.resolve, 0, &k.readback, 0, n as u64 * 8);
    let t = Instant::now();
    g.queue.submit([enc.finish()]);
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let wall = t.elapsed().as_secs_f64() * 1e3;
    k.readback.slice(..n as u64 * 8).map_async(wgpu::MapMode::Read, |_| {});
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let ticks: Vec<u64> = bytemuck::cast_slice(&k.readback.slice(..n as u64 * 8).get_mapped_range().unwrap()).to_vec();
    k.readback.unmap();
    ((0..passes.len()).map(|i| (ticks[2 * i], ticks[2 * i + 1])).collect(), wall)
}

fn record(g: &Gpu, k: &Kit, enc: &mut wgpu::CommandEncoder, passes: &[(Kind, u32)]) {
    for (n, &(kind, iters)) in passes.iter().enumerate() {
        g.queue.write_buffer(&k.iters[n], 0, bytemuck::bytes_of(&iters));
        let (b, e) = (2 * n as u32, 2 * n as u32 + 1);
        match kind {
            Kind::Compute => {
                let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: &k.queries,
                        beginning_of_pass_write_index: Some(b),
                        end_of_pass_write_index: Some(e),
                    }),
                });
                p.set_pipeline(&k.compute);
                p.set_bind_group(0, &k.compute_groups[n], &[]);
                p.dispatch_workgroups(SIZE / 16, SIZE / 16, 1);
            }
            Kind::Render => {
                let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &k.target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                        query_set: &k.queries,
                        beginning_of_pass_write_index: Some(b),
                        end_of_pass_write_index: Some(e),
                    }),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                p.set_pipeline(&k.render);
                p.set_bind_group(0, &k.render_groups[n], &[]);
                p.draw(0..3, 0..1);
            }
        }
    }
}

/// Like `run`, but brackets the wgpu submission with two empty Metal command buffers on the
/// same queue and returns (gpu ms between the markers, marker-span ms, wall ms).
#[cfg(target_vendor = "apple")]
fn run_marked(g: &Gpu, k: &Kit, passes: &[(Kind, u32)]) -> (f64, f64, f64) {
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};
    // SAFETY: the hal queue outlives this function; command buffers are committed and waited on.
    unsafe {
        let hal = g.queue.as_hal::<wgpu::hal::api::Metal>().unwrap();
        let q = hal.as_raw();
        let mut enc = g.device.create_command_encoder(&Default::default());
        record(g, k, &mut enc, passes);
        let a = q.commandBuffer().unwrap();
        let t = Instant::now();
        a.commit();
        g.queue.submit([enc.finish()]);
        let b = q.commandBuffer().unwrap();
        b.commit();
        b.waitUntilCompleted();
        let wall = t.elapsed().as_secs_f64() * 1e3;
        let between = (b.GPUStartTime() - a.GPUEndTime()) * 1e3;
        let span = (b.GPUEndTime() - a.GPUStartTime()) * 1e3;
        (between, span, wall)
    }
}

/// CPU cost of the pieces of a marker pair, in µs (medians of 500, GPU idle between runs).
fn marker_costs(g: &Gpu) {
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};
    let (mut as_hal, mut create, mut create_unretained, mut commit, mut submit) = (vec![], vec![], vec![], vec![], vec![]);
    for _ in 0..500 {
        g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        // SAFETY: the hal queue outlives this block; buffers are committed before it ends.
        unsafe {
            let t = Instant::now();
            let hal = g.queue.as_hal::<wgpu::hal::api::Metal>().unwrap();
            as_hal.push(t.elapsed().as_secs_f64() * 1e6);
            let q = hal.as_raw();
            let t = Instant::now();
            let a = q.commandBuffer().unwrap();
            create.push(t.elapsed().as_secs_f64() * 1e6);
            let t = Instant::now();
            let b = q.commandBufferWithUnretainedReferences().unwrap();
            create_unretained.push(t.elapsed().as_secs_f64() * 1e6);
            let t = Instant::now();
            a.commit();
            commit.push(t.elapsed().as_secs_f64() * 1e6);
            b.commit();
            drop(hal);
            let t = Instant::now();
            g.queue.submit([g.device.create_command_encoder(&Default::default()).finish()]);
            submit.push(t.elapsed().as_secs_f64() * 1e6);
        }
    }
    println!(
        "\nCPU cost (µs, GPU idle): queue.as_hal {:.1}, commandBuffer {:.1}, commandBufferWithUnretainedReferences {:.1}, commit {:.1}; for comparison an empty wgpu submit {:.1}",
        median(&mut as_hal),
        median(&mut create),
        median(&mut create_unretained),
        median(&mut commit),
        median(&mut submit)
    );
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn plan_four() -> Vec<(Kind, u32)> {
    vec![(Kind::Compute, 1024), (Kind::Render, 1024), (Kind::Compute, 4096), (Kind::Render, 4096)]
}

fn main() {
    let g = gpu();
    println!("{} ({:?}), wgpu timestamp period {} ns/tick", g.info.name, g.info.backend, g.queue.get_timestamp_period());
    let ns_per_tick = calibrate(&g, Duration::from_millis(200));
    if let Some(p) = ns_per_tick {
        println!("  measured: {p:.4} ns per GPU tick");
        let again = calibrate(&g, Duration::from_millis(500)).unwrap();
        println!("  measured again: {again:.4} ns per GPU tick");
    }
    let period = ns_per_tick.unwrap_or(g.queue.get_timestamp_period() as f64);
    if std::env::args().any(|a| a == "--marker-costs") {
        marker_costs(&g);
        return;
    }
    let k = kit(&g);
    let to_ms = |t: (u64, u64)| (t.1 as f64 - t.0 as f64) * period / 1e6;
    for _ in 0..5 {
        run(&g, &k, &[(Kind::Compute, 64), (Kind::Render, 64)]); // warm-up and pipeline compile
    }

    for kind in [Kind::Compute, Kind::Render] {
        println!("\n{} pass, one pass per submission, 15 runs each:", if kind == Kind::Compute { "compute" } else { "render (fullscreen triangle)" });
        println!("  {:>6} {:>12} {:>12} {:>10} {:>10}", "iters", "gpu ms", "wall ms", "bad order", "zero");
        for iters in [256u32, 512, 1024, 2048, 4096] {
            let (mut gpu, mut wall, mut bad, mut zero) = (Vec::new(), Vec::new(), 0, 0);
            for _ in 0..15 {
                let (t, w) = run(&g, &k, &[(kind, iters)]);
                wall.push(w);
                if t[0].0 == 0 || t[0].1 == 0 {
                    zero += 1;
                } else if t[0].1 < t[0].0 {
                    bad += 1;
                } else {
                    gpu.push(to_ms(t[0]));
                }
            }
            let gm = if gpu.is_empty() { f64::NAN } else { median(&mut gpu) };
            println!("  {iters:>6} {gm:>12.3} {:>12.3} {bad:>10} {zero:>10}", median(&mut wall));
        }
    }

    #[cfg(target_vendor = "apple")]
    {
        println!("\nMetal command-buffer markers around the submission (15 runs, medians):");
        println!("  {:<44} {:>12} {:>12} {:>10}", "work", "between ms", "span ms", "wall ms");
        let cases: Vec<(String, Vec<(Kind, u32)>)> = vec![
            ("compute 1024".into(), vec![(Kind::Compute, 1024)]),
            ("compute 4096".into(), vec![(Kind::Compute, 4096)]),
            ("render 1024".into(), vec![(Kind::Render, 1024)]),
            ("render 4096".into(), vec![(Kind::Render, 4096)]),
            ("compute 1024, render 1024, compute 4096, render 4096".into(), plan_four()),
            ("render 256 × 8".into(), vec![(Kind::Render, 256); 8]),
        ];
        for (name, passes) in cases {
            let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..15 {
                let (x, y, z) = run_marked(&g, &k, &passes);
                a.push(x);
                b.push(y);
                c.push(z);
            }
            println!("  {name:<44} {:>12.3} {:>12.3} {:>10.3}", median(&mut a), median(&mut b), median(&mut c));
        }
    }

    println!("\nraw ticks (relative to the first compute begin), compute 256 → render N → compute 256:");
    for iters in [1024u32, 4096] {
        for _ in 0..3 {
            let (t, w) = run(&g, &k, &[(Kind::Compute, 256), (Kind::Render, iters), (Kind::Compute, 256)]);
            let o = t[0].0 as i64;
            let r = |x: u64| (x as i64 - o) as f64 * period / 1e6;
            println!(
                "  render {iters:>4}: c0 [{:.3}, {:.3}]  r [{:.3}, {:.3}]  c1 [{:.3}, {:.3}] ms; wall {w:.3}",
                r(t[0].0), r(t[0].1), r(t[1].0), r(t[1].1), r(t[2].0), r(t[2].1)
            );
        }
    }

    println!("\nfour passes in one encoder (compute 1024, render 1024, compute 4096, render 4096), 15 runs:");
    let plan = plan_four();
    let mut per: Vec<Vec<f64>> = vec![Vec::new(); 4];
    let (mut overlap, mut bad, mut walls, mut spans) = (0, 0, Vec::new(), Vec::new());
    for _ in 0..15 {
        let (t, w) = run(&g, &k, &plan);
        walls.push(w);
        for (i, &p) in t.iter().enumerate() {
            if p.1 < p.0 {
                bad += 1;
            } else {
                per[i].push(to_ms(p));
            }
        }
        for i in 1..t.len() {
            if t[i].0 < t[i - 1].1 {
                overlap += 1;
            }
        }
        spans.push((t[3].1 as f64 - t[0].0 as f64) * period / 1e6);
    }
    for (i, v) in per.iter_mut().enumerate() {
        let m = if v.is_empty() { f64::NAN } else { median(v) };
        println!("  pass {i}: median {m:.3} ms ({} samples)", v.len());
    }
    println!("  first begin → last end: median {:.3} ms; wall {:.3} ms", median(&mut spans), median(&mut walls));
    println!("  passes out of order: {bad}; a pass beginning before the previous ended: {overlap}");
}
