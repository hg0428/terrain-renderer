//! Full-screen GPU cost of procedural limestone/snow material evaluation plus the bounded layer
//! response. On Metal the times are per-submission GPU times from command-buffer markers, not
//! untrusted pass timestamps.

use material::{LIMESTONE_PURE, ROCK_SURFACE_PURE, SNOW_PURE, add_modules, alpine_limestone_default};
use render_core::ShaderLibrary;
use render_core::gpu::*;
use render_core::shaders::compose::Link;

const W: u32 = 1920;
const H: u32 = 1080;
const RUNS: usize = 25;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    mode: u32,
    width: u32,
    height: u32,
    pad: u32,
}

const SHADER: &str = r#"
import shaders::surface::{Dual2, Dual3, SurfaceInput, SurfaceSample};
import shaders::pbr::layered::{layered_reflection};
import material::rock::{RockDescriptorGpu, evaluate_limestone, evaluate_rock_surface, limestone_default_params};
import material::snow::{
    SnowCover, SnowForm, SnowState, snow_apply, snow_default_optics_params,
};

struct Params { mode: u32, width: u32, height: u32, pad: u32 }
// Wind ripples over the always-on deposition roughness: the heaviest form the cook produces.
const RIPPLE_FORM = SnowForm(vec3f(1.0, 0.0, 0.0), 4.0, 0.003, 0.15, 0.7, 0.2, 0.6, 0.6, 0x1234u, 0u);
@group(1) @binding(0) var<uniform> params: Params;
@group(1) @binding(1) var<storage, read_write> out: array<f32>;
@group(1) @binding(2) var<uniform> rock_desc: RockDescriptorGpu;

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.width || id.y >= params.height {
        return;
    }
    let uv = vec2f((f32(id.x) + 0.5) / f32(params.width), (f32(id.y) + 0.5) / f32(params.height));
    let pos = vec3f(uv.x * 8.0, uv.y * 4.5, 0.2);
    let nz = normalize(vec3f(0.22 * sin(pos.x * 0.7), 0.16 * cos(pos.y * 0.9), 1.0));
    var input: SurfaceInput;
    input.position = Dual3(pos, vec3f(8.0 / f32(params.width), 0.0, 0.0), vec3f(0.0, 4.5 / f32(params.height), 0.0));
    input.normal = nz;
    input.tangent = vec4f(normalize(cross(vec3f(0.0, 1.0, 0.0), nz)), 1.0);
    input.uv0 = Dual2(uv, vec2f(1.0 / f32(params.width), 0.0), vec2f(0.0, 1.0 / f32(params.height)));
    input.uv1 = input.uv0;
    input.color = vec4f(1.0);
    input.front_facing = true;
    input.material = 1u;
    input.instance = 2u;

    var s: SurfaceSample;
    if params.mode == 3u {
        s = evaluate_rock_surface(input, input.position, rock_desc).sample;
    } else {
        s = evaluate_limestone(input, input.position, limestone_default_params());
    }
    if params.mode == 1u || params.mode == 2u {
        var depth = 0.28;
        var coverage = 1.0;
        var crust = 0.1;
        if params.mode == 2u {
            // Thin snow/rock mixture: representative of the costly transition case. Coverage is
            // aggregate horizontal cover, not a colour lerp.
            depth = 0.018;
            coverage = 0.65;
            crust = 0.0;
        }
        let state = SnowState(depth, 260.0, 0.00048, crust);
        s = snow_apply(
            s,
            input.position,
            state,
            SnowCover(coverage, depth),
            snow_default_optics_params(),
            RIPPLE_FORM,
            1u,
        );
    }
    let l = normalize(vec3f(0.45, 0.25, 0.86));
    let v = normalize(vec3f(-pos.x, -pos.y + 2.0, 8.0));
    let r = layered_reflection(s, l, v);
    let c = r.diffuse + r.specular;
    out[id.y * params.width + id.x] = dot(c, vec3f(0.2126, 0.7152, 0.0722));
}
"#;

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}

#[test]
fn procedural_material_cost_at_1080p() {
    let device = Device::new(&DeviceDesc {
        label: "material cost".into(),
        timing: Timing::Auto,
        ..Default::default()
    })
    .expect("a GPU");
    eprintln!(
        "material cost device: {} ({:?}); {}",
        device.caps().adapter.name,
        device.caps().adapter.backend,
        device.timer_status().note
    );

    let mut lib = ShaderLibrary::new();
    add_modules(&mut lib);
    lib.add("test::material_cost", SHADER);
    let shader = lib
        .shader_checked(
            &device,
            "material cost",
            &Link::new("test::material_cost"),
            &[LIMESTONE_PURE, ROCK_SURFACE_PURE, SNOW_PURE],
        )
        .unwrap();
    let io = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "io",
            entries: &[
                BindingKind::Uniform,
                BindingKind::Storage { read_only: false },
                BindingKind::Uniform,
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
            label: "material cost",
            shader: &shader,
            entry: "main",
            sets: &[&io, &empty, &empty],
            immediate_size: 0,
        })
        .unwrap();
    let out = device
        .create_buffer(&BufferDesc {
            label: "out",
            size: (W * H * 4) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();

    let names = [
        "bare limestone",
        "deep snow over limestone",
        "thin mixed snow/limestone",
        "generalized rock surface",
    ];
    let rock_gpu = alpine_limestone_default().to_gpu();
    let rock_uniform = device
        .create_buffer(&BufferDesc {
            label: "rock descriptor",
            size: std::mem::size_of::<material::RockDescriptorGpu>() as u64,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    device.write_buffer(&rock_uniform, 0, bytemuck::bytes_of(&rock_gpu));
    let mut report = format!(
        "procedural material microbenchmark: full-screen limestone/snow evaluation plus one layered direct-light response\ndevice: {} ({:?}); {}\nresolution: {W}x{H}, {RUNS} timed submissions in back-to-back batches after 12 warmups per mode\nnote: material-only compute cost, not a production frame or terrain/mesh pipeline cost; concurrent GPU/CPU work inflates these timings\n",
        device.caps().adapter.name,
        device.caps().adapter.backend,
        device.timer_status().note
    );
    let empty_set = device.create_binding_set(&empty, &[]).unwrap();
    let mut jobs = Vec::new();
    for mode in 0..4u32 {
        let params = Params {
            mode,
            width: W,
            height: H,
            pad: 0,
        };
        let uniform = device
            .create_buffer(&BufferDesc {
                label: "params",
                size: 16,
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                pool: MemoryPool::BUFFERS,
            })
            .unwrap();
        device.write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
        let set = device
            .create_binding_set(
                &io,
                &[
                    Binding::Buffer(&uniform),
                    Binding::Buffer(&out),
                    Binding::Buffer(&rock_uniform),
                ],
            )
            .unwrap();
        jobs.push((mode as usize, uniform, set));
    }
    let dispatch = |device: &Device, set: &BindingSet| {
        let mut enc = device.encoder("material cost");
        {
            let mut cp = enc.compute_pass("material evaluation and response", false);
            cp.set_pipeline(&pipeline);
            cp.set_binding_set(1, set);
            cp.set_binding_set(2, &empty_set);
            cp.set_binding_set(3, &empty_set);
            cp.dispatch(W.div_ceil(8), H.div_ceil(8), 1);
        }
        device.submit(QueueKind::Graphics, enc)
    };

    // Keep the queue busy and interleave the three material modes. Sequential per-mode bursts
    // measure clock ramping and thermal state as much as material cost; round-robin batches give
    // every mode the same frequency environment. The hardware queue remains ordered, so identical
    // full-screen submissions do not overlap one another.
    for _ in 0..4 {
        for (_, _, set) in &jobs {
            dispatch(&device, set);
        }
    }
    device.wait_idle().unwrap();

    let mut times = vec![Vec::new(); 4];
    let mut invalid_marker_times = [0usize; 4];
    // Metal occasionally completes an empty marker command buffer without a usable ordered
    // timestamp pair. Retry those batches and require the full sample count rather than silently
    // accepting a flaky benchmark or a biased short sample.
    while times.iter().any(|t| t.len() < RUNS)
        && invalid_marker_times.iter().sum::<usize>() < RUNS * 9
    {
        let mut batch = Vec::new();
        for _ in 0..4 {
            for (mode, _, set) in &jobs {
                batch.push((*mode, dispatch(&device, set)));
            }
        }
        device.wait_idle().unwrap();
        for (mode, submission) in batch {
            if let Some(time) = device.submission_time(submission.number) {
                times[mode].push(time.gpu_ms);
            } else {
                invalid_marker_times[mode] += 1;
            }
        }
    }
    for mode in 0..4usize {
        times[mode].truncate(RUNS);
        assert_eq!(
            times[mode].len(),
            RUNS,
            "mode {mode}: only {} valid GPU times ({} invalid marker results)",
            times[mode].len(),
            invalid_marker_times[mode]
        );
        let med = median(times[mode].clone());
        let min = times[mode].iter().copied().fold(f64::INFINITY, f64::min);
        let max = times[mode].iter().copied().fold(0.0, f64::max);
        let invalid = invalid_marker_times[mode];
        let line = format!(
            "{}: median {med:.3} ms, min {min:.3}, max {max:.3} at {W}x{H} ({invalid} invalid marker retries)",
            names[mode]
        );
        eprintln!("{line}");
        report.push_str(&line);
        report.push('\n');
        assert!(
            med.is_finite() && med > 0.0 && med < 100.0,
            "sanity, not a hardware-independent budget: {med} ms"
        );
    }
    assert!(device.take_errors().is_empty(), "no GPU validation errors");
    let dir = std::path::Path::new("../../target/material-cost");
    if let Ok(()) = std::fs::create_dir_all(dir) {
        let _ = std::fs::write(dir.join("procedural-cost.txt"), report);
    }
}
