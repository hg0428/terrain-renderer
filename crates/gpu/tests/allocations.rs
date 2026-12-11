//! Heap allocations per steady-state frame: through `gpu`, and the same work in raw wgpu.
//! The difference is what using `gpu` adds; philosophy §8 asks for none in our own code.
//! (wgpu allocates internally on every submission, ~46 times for this frame; that is measured
//! here, not owned by us.)
//!
//! Its own test binary, because it installs a counting global allocator. Needs `interop` for
//! the raw-wgpu baseline: `cargo test -p gpu --features interop --test allocations -- --nocapture`

#![cfg(feature = "interop")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use gpu::*;

struct Counting;
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

std::thread_local! {
    /// Set while tracing: allocations made from frames in `gpu` print their stack.
    static TRACE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// With `GPU_ALLOC_TRACE=1`, prints for every allocation during one frame the wgpu call it
/// happened in and the frame code that made that call, for `gpu` and for the raw frame.
/// Count with `| sort | uniq -c`. (Capturing a backtrace allocates; tracing pauses meanwhile.)
fn trace(frame: impl FnOnce()) {
    if std::env::var_os("GPU_ALLOC_TRACE").is_none() {
        return;
    }
    TRACE.with(|t| t.set(true));
    frame();
    TRACE.with(|t| t.set(false));
}

fn note_allocation() {
    ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    if TRACE.with(|t| t.replace(false)) {
        let bt = std::backtrace::Backtrace::force_capture().to_string();
        let frames: Vec<&str> = bt
            .lines()
            .filter_map(|l| l.trim_start().split_once(": "))
            .filter(|(n, _)| n.parse::<u32>().is_ok())
            .map(|(_, f)| f)
            .collect();
        // Name the API call the frame code made: the outermost wgpu frame below the first
        // frame in `gpu` or in this test.
        if let Some(top) = frames.iter().position(|f| f.starts_with("<gpu::") || f.starts_with("gpu::") || f.starts_with("allocations::steady")) {
            let api = frames[..top].iter().rev().find(|f| f.starts_with("<wgpu::") || f.starts_with("wgpu::")).copied().unwrap_or("?");
            eprintln!("allocation via {} (from {})", api, frames[top]);
        }
        TRACE.with(|t| t.set(true));
    }
}

// SAFETY: forwards to the system allocator; only counts calls.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note_allocation();
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note_allocation();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

const SHADER: &str = "
struct Out { @builtin(position) p: vec4<f32> };
@group(1) @binding(0) var<storage, read> data: array<vec4<f32>>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return Out(vec4<f32>(p * 2.0 - 1.0, 0.5, 1.0));
}
@fragment fn fs() -> @location(0) vec4<f32> { return data[0]; }";

fn per_frame(frames: u64, mut frame: impl FnMut()) -> f64 {
    for _ in 0..30 {
        frame();
    }
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    for _ in 0..frames {
        frame();
    }
    (ALLOCATIONS.load(Ordering::Relaxed) - before) as f64 / frames as f64
}

#[test]
fn steady_state_frame_allocations() {
    let device = Device::new(&DeviceDesc { label: "alloc test".into(), timing: Timing::Off, ..Default::default() }).expect("GPU");
    let target = device.create_texture(&TextureDesc::d2("target", 64, 64, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET, MemoryPool::TARGETS)).unwrap();
    let depth = device.create_texture(&TextureDesc::d2("depth", 64, 64, Format::Depth32Float, TextureUsage::RENDER_TARGET, MemoryPool::TARGETS)).unwrap();
    let data = device.create_buffer(&BufferDesc { label: "data", size: 256, usage: BufferUsage::STORAGE | BufferUsage::COPY_DST, pool: MemoryPool::BUFFERS }).unwrap();
    let layout = device.create_binding_layout(&BindingLayoutDesc { label: "data", entries: &[BindingKind::Storage { read_only: true }] }).unwrap();
    let set = device.create_binding_set(&layout, &[Binding::Buffer(&data)]).unwrap();
    let shader = device.create_shader(&ShaderDesc { label: "alloc", source: SHADER }).unwrap();
    let pipeline = device
        .create_render_pipeline(&RenderPipelineDesc {
            label: "alloc",
            shader: &shader,
            vertex_entry: "vs",
            fragment_entry: Some("fs"),
            vertex_buffers: &[],
            targets: &[ColorTarget { format: Format::Rgba8Unorm, blend: Blend::Replace }],
            depth: Some(DepthState { format: Format::Depth32Float, write: true, compare: Compare::Greater }),
            primitive: Primitive::default(),
            sets: &[&layout],
            immediate_size: 0,
        })
        .unwrap();
    let color = [0.1f32, 0.2, 0.3, 1.0];

    let ours_frame = |upload: bool| {
        let mut enc = device.encoder("frame");
        if upload {
            enc.upload(&data, 0, bytemuck::cast_slice(&color)).unwrap();
        }
        {
            let mut pass = enc.render_pass(&RenderPassDesc {
                label: "main",
                color: &[ColorAttachment { view: target.view(), load: Load::Clear([0.0; 4]), store: true }],
                depth: Some(DepthAttachment { view: depth.view(), load: Load::Clear(0.0), store: false }),
                timed: false,
            });
            pass.set_pipeline(&pipeline);
            pass.set_binding_set(1, &set);
            pass.draw(0..3, 0..1);
        }
        let sub = device.submit(QueueKind::Graphics, enc);
        device.wait(&sub).unwrap();
    };

    // The same frame in raw wgpu: encoder, write_buffer (wgpu's simplest upload), one pass,
    // submit, wait.
    let (raw_device, raw_queue) = (device.wgpu_device().clone(), device.wgpu_queue().clone());
    let raw_layout = raw_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        }],
    });
    let raw_group = raw_device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &raw_layout,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: data.wgpu().as_entire_binding() }],
    });
    let module = raw_device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SHADER.replace("@group(1)", "@group(0)").into()) });
    let raw_pipeline = raw_device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&raw_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&raw_layout)], immediate_size: 0 })),
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())] }),
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let raw_frame = |upload: bool| {
        let mut enc = raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        if upload {
            raw_queue.write_buffer(data.wgpu(), 0, bytemuck::cast_slice(&color));
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target.view().wgpu(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth.view().wgpu(),
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&raw_pipeline);
            pass.set_bind_group(0, &raw_group, &[]);
            pass.draw(0..3, 0..1);
        }
        let index = raw_queue.submit([enc.finish()]);
        raw_device.poll(wgpu::PollType::Wait { submission_index: index, timeout: None }).unwrap();
    };
    // Without an upload the two frames do the same work, so the difference is ours.
    let ours = per_frame(200, || ours_frame(false));
    trace(|| ours_frame(false));
    if std::env::var_os("GPU_ALLOC_TRACE").is_some() {
        eprintln!("---- raw frame ----");
    }
    trace(|| raw_frame(false));
    let raw = per_frame(200, || raw_frame(false));
    // With an upload they differ in method (our staging belt vs wgpu's write_buffer), so this
    // pair compares the two upload paths rather than isolating our overhead.
    let ours_up = per_frame(200, || ours_frame(true));
    let raw_up = per_frame(200, || raw_frame(true));
    eprintln!("allocations per frame, no upload: through gpu {ours:.1}, raw wgpu {raw:.1}, gpu's own {:.1}", ours - raw);
    eprintln!("allocations per frame, one upload: gpu (staging belt) {ours_up:.1}, raw wgpu (write_buffer) {raw_up:.1}");
    // Measured (M3 Max, wgpu 31): gpu 48, raw 46. The difference, traced: wgpu boxes the
    // work-done callback `submit` registers to track completion (1 per submission), and binding
    // the group-0 tables makes wgpu's command recording grow (in `set_bind_group` and `finish`).
    // No allocation is made by gpu's own code. Guard against regressions:
    assert!(ours - raw <= 2.0, "gpu adds {:.1} allocations per frame", ours - raw);
    assert!(ours_up <= raw_up + 1.0, "an upload through gpu allocates more than write_buffer");
}
