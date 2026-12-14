//! GPU tap benchmark for the conservative hierarchical heightfield tracer.
//!
//! The benchmark is intentionally scoped: it measures shadow/visibility taps over a full
//! 1920×1080 receiver set, not a complete explorer frame. Inputs are surface positions spread
//! over the same Rosengarten grid plus the fixed summit sun direction. That matches the coherent
//! nature of directional-light visibility rays while remaining independent of the rasteriser.

use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use gpu::{
    AddressMode, Binding, BindingKind, BindingLayoutDesc, BufferDesc, BufferUsage,
    ComputePipelineDesc, Device, DeviceDesc, Filter, Format, MemoryPool, QueueKind, SampleKind,
    SamplerDesc, ShaderDesc, TextureDesc, TextureDimension, TextureUsage,
};
use serde_json::{Value, json};

use crate::heightfield::HeightGrid;
use crate::render::{Camera, sun_direction};
use crate::sky::{HemisphereSample, HorizonMap, SkyMap, hemisphere_samples};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuRay {
    origin: [f32; 3],
    _pad0: f32,
    direction: [f32; 3],
    _pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuTapInput {
    position: [f32; 3],
    _pad0: f32,
    normal: [f32; 3],
    _pad1: f32,
}

/// Runs validation and repeated GPU submissions. `mode` in the generated shader is:
/// 0 = boolean conservative visibility with definite-hit early exit;
/// 1 = exact closest-hit traversal (no definite-hit shortcut), still using the same pyramid.
pub fn run(
    grid: &HeightGrid,
    width: usize,
    height: usize,
    iterations: usize,
) -> Result<Value, String> {
    let sun = sun_direction(200.0, 24.0);
    let rays = generate_rays(grid, width, height, sun);
    let mut report = bench_direct_rays(grid, &rays, iterations, "heightfield tracing bench")?;
    report["width"] = json!(width);
    report["height"] = json!(height);
    report["ray_count"] = json!(rays.len());
    Ok(report)
}

/// Inputs for the sparse marginal-ray benchmark. Grouping them keeps the benchmark contract
/// explicit and leaves room for additional sun/cache scenarios without growing the call signature.
#[derive(Clone, Copy, Debug)]
pub struct SparseSunRefinementSpec {
    pub width: usize,
    pub height: usize,
    pub iterations: usize,
    pub sun_azimuth_degrees: f64,
    pub sun_elevation_degrees: f64,
    pub margin_degrees: f64,
    /// Existing near-cascade range in 3D ray metres. Zero disables the ownership experiment.
    pub cascade_distance_m: f64,
    /// When set, receivers are primary-camera terrain hits rather than the synthetic full-grid
    /// lattice. This measures the view-dependent sparse-refinement distribution for the lab view.
    pub camera: Option<Camera>,
}

/// Measures direct tracing for only the sun rays that fall inside a horizon-cache refinement
/// margin. The compaction is done on the CPU for measurement isolation; production must account
/// for its own mask/compaction or indirect-dispatch cost separately.
pub fn run_sparse_sun_refinement(
    grid: &HeightGrid,
    cache: &HorizonMap,
    spec: SparseSunRefinementSpec,
) -> Result<Value, String> {
    if spec.width == 0 || spec.height == 0 {
        return Err("sparse refinement dimensions must be nonzero".into());
    }
    if !spec.sun_azimuth_degrees.is_finite()
        || !spec.sun_elevation_degrees.is_finite()
        || !spec.margin_degrees.is_finite()
        || spec.margin_degrees < 0.0
        || !spec.cascade_distance_m.is_finite()
        || spec.cascade_distance_m < 0.0
    {
        return Err("sparse refinement sun angles, nonnegative margin and nonnegative cascade distance must be finite".into());
    }
    if spec.cascade_distance_m > 0.0 && cache.distance_codes.is_none() {
        return Err(
            "cascade-aware sparse refinement requires horizon-cache distance metadata".into(),
        );
    }
    let width = spec.width;
    let height = spec.height;
    let iterations = spec.iterations;
    let sun_azimuth_degrees = spec.sun_azimuth_degrees;
    let sun_elevation_degrees = spec.sun_elevation_degrees;
    let margin_degrees = spec.margin_degrees;
    let cascade_distance_m = spec.cascade_distance_m;
    let classify_started = Instant::now();
    let inputs = if let Some(camera) = spec.camera {
        generate_camera_tap_inputs(grid, width, height, camera)
    } else {
        generate_tap_inputs(grid, width, height)
    };
    let sun = sun_direction(sun_azimuth_degrees, sun_elevation_degrees);
    let quantized = cache.quantized8();
    let horizontal = sun.x.hypot(sun.y);
    let elevation = sun.z.atan2(horizontal);
    let azimuth = sun.y.atan2(sun.x);
    let margin = margin_degrees.to_radians();
    let cascade_horizontal_m = cascade_distance_m * horizontal;
    let mut rays = Vec::new();
    let mut near_shadowed_receivers = 0usize;
    let mut near_owned_clear_receivers = 0usize;
    let mut valid_receivers = 0usize;
    for input in &inputs {
        if input._pad0 < 0.5 {
            continue;
        }
        valid_receivers += 1;
        let x = f64::from(input.position[0]);
        let y = f64::from(input.position[1]);
        let z = f64::from(input.position[2]);
        let horizon = quantized.horizon_angle(x, y, azimuth);
        let mut far_cache_owns_ray = true;
        if cascade_distance_m > 0.0 {
            let position = DVec3::new(x, y, z);
            if grid.occluded_hierarchical_persistent(position, sun, 0.0, cascade_distance_m) {
                // Idealised existing-cascade oracle: already shadowed near, so the far cascade
                // does not classify or refine this receiver.
                near_shadowed_receivers += 1;
                far_cache_owns_ray = false;
            } else {
                let horizon_distance = quantized.conservative_horizon_distance(x, y, azimuth);
                if horizon_distance
                    .is_some_and(|distance| f64::from(distance) < cascade_horizontal_m)
                {
                    // Optimistic ownership experiment, not a conservative proof: endpoint-maximum
                    // distances do not bound lower far horizons under interpolation.
                    near_owned_clear_receivers += 1;
                    far_cache_owns_ray = false;
                }
            }
        }
        if far_cache_owns_ray && (elevation - horizon).abs() <= margin {
            let offset = if cascade_distance_m > 0.0 {
                cascade_distance_m as f32
            } else {
                0.0
            };
            rays.push(GpuRay {
                origin: [
                    input.position[0] + sun.x as f32 * offset,
                    input.position[1] + sun.y as f32 * offset,
                    input.position[2] + sun.z as f32 * offset,
                ],
                _pad0: 0.0,
                direction: [sun.x as f32, sun.y as f32, sun.z as f32],
                _pad1: 0.0,
            });
        }
    }
    let classify_cpu_seconds = classify_started.elapsed().as_secs_f64();
    if rays.is_empty() {
        return Err("refinement margin selected no rays; nothing meaningful to benchmark".into());
    }
    let mut report = bench_direct_rays(grid, &rays, iterations, "sparse sun refinement bench")?;
    report["width"] = json!(width);
    report["height"] = json!(height);
    report["receiver_pixels"] = json!(width * height);
    report["refined_rays"] = json!(rays.len());
    report["refinement_rate"] = json!(rays.len() as f64 / (width * height) as f64);
    report["valid_receiver_pixels"] = json!(valid_receivers);
    report["refinement_rate_of_valid_receivers"] =
        json!(rays.len() as f64 / valid_receivers.max(1) as f64);
    report["receiver_distribution"] = json!(if spec.camera.is_some() {
        "primary-camera-terrain-hits"
    } else {
        "synthetic-full-grid-lattice"
    });
    report["sun_azimuth_degrees"] = json!(sun_azimuth_degrees);
    report["sun_elevation_degrees"] = json!(sun_elevation_degrees);
    report["margin_degrees"] = json!(margin_degrees);
    report["cascade_distance_m"] = json!(cascade_distance_m);
    report["cascade_ownership_model"] = json!(if cascade_distance_m > 0.0 {
        "ideal-exact-near-oracle-plus-nonconservative-argmax-distance-skip"
    } else {
        "none"
    });
    report["cascade_ownership_conservative"] = json!(cascade_distance_m <= 0.0);
    report["cascade_ownership_note"] = json!(
        "when enabled, the experiment is optimistic: the stored distance belongs to the endpoint maximum horizon and does not bound lower far horizons under interpolation"
    );
    report["near_shadowed_receivers"] = json!(near_shadowed_receivers);
    report["near_owned_clear_receivers"] = json!(near_owned_clear_receivers);
    report["classification_cpu_seconds"] = json!(classify_cpu_seconds);
    report["measurement_note"] = json!(
        "CPU pre-compacted marginal rays; production mask/compaction or indirect dispatch cost is not included"
    );
    Ok(report)
}

fn bench_direct_rays(
    grid: &HeightGrid,
    rays: &[GpuRay],
    iterations: usize,
    device_label: &str,
) -> Result<Value, String> {
    let started = Instant::now();
    let device = Device::new(&DeviceDesc {
        label: device_label.into(),
        ..Default::default()
    })
    .map_err(|e| format!("creating GPU device: {e}"))?;
    let timer_status = device.timer_status();
    let ray_count = rays.len();
    let ray_bytes = bytemuck::cast_slice(rays);

    let heights = device
        .create_buffer_init(
            &BufferDesc {
                label: "heightfield vertices",
                size: 0,
                usage: BufferUsage::STORAGE,
                pool: MemoryPool::BUFFERS,
            },
            bytemuck::cast_slice(grid.heights()),
        )
        .map_err(|e| format!("creating height buffer: {e}"))?;
    let nodes = device
        .create_buffer_init(
            &BufferDesc {
                label: "heightfield minmax pyramid",
                size: 0,
                usage: BufferUsage::STORAGE,
                pool: MemoryPool::BUFFERS,
            },
            bytemuck::cast_slice(grid.pyramid_nodes()),
        )
        .map_err(|e| format!("creating pyramid buffer: {e}"))?;
    let ray_buffer = device
        .create_buffer_init(
            &BufferDesc {
                label: "visibility rays",
                size: 0,
                usage: BufferUsage::STORAGE,
                pool: MemoryPool::BUFFERS,
            },
            ray_bytes,
        )
        .map_err(|e| format!("creating ray buffer: {e}"))?;
    let out_size = (ray_count * 16) as u64;
    let out = device
        .create_buffer(&BufferDesc {
            label: "visibility results",
            size: out_size,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })
        .map_err(|e| format!("creating output buffer: {e}"))?;

    let layout = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "heightfield tracer",
            entries: &[
                BindingKind::Storage { read_only: true },
                BindingKind::Storage { read_only: true },
                BindingKind::Storage { read_only: true },
                BindingKind::Storage { read_only: false },
            ],
        })
        .map_err(|e| format!("creating binding layout: {e}"))?;
    let set = device
        .create_binding_set(
            &layout,
            &[
                Binding::Buffer(&heights),
                Binding::Buffer(&nodes),
                Binding::Buffer(&ray_buffer),
                Binding::Buffer(&out),
            ],
        )
        .map_err(|e| format!("creating binding set: {e}"))?;

    let mut modes = Vec::new();
    for (mode, label) in [
        (2u32, "trivial-write-floor"),
        (0u32, "boolean-conservative"),
        (1u32, "exact-closest"),
    ] {
        let source = shader_source(grid, mode);
        let shader = device
            .create_shader(&ShaderDesc {
                label,
                source: &source,
            })
            .map_err(|e| format!("compiling {label} shader: {e}"))?;
        let pipeline = device
            .create_compute_pipeline(&ComputePipelineDesc {
                label,
                shader: &shader,
                entry: "main",
                sets: &[&layout],
                immediate_size: 0,
            })
            .map_err(|e| format!("creating {label} pipeline: {e}"))?;

        // One warm submission also produces validation output. Iteration timings are measured
        // after GPU-visible data and shader compilation are fully warm.
        let mut submission_times = Vec::new();
        let mut wall_times = Vec::new();
        let total = iterations.max(1) + 3;
        for iteration in 0..total {
            let mut encoder = device.encoder(label);
            {
                let mut pass = encoder.compute_pass(label, true);
                pass.set_pipeline(&pipeline);
                pass.set_binding_set(1, &set);
                pass.dispatch((ray_count as u32).div_ceil(64), 1, 1);
            }
            let wall_start = Instant::now();
            let submission = device.submit(QueueKind::Compute, encoder);
            device
                .wait(&submission)
                .map_err(|e| format!("waiting for {label} submission: {e}"))?;
            wall_times.push(wall_start.elapsed().as_secs_f64() * 1e3);
            if iteration >= 3
                && let Some(time) = device.submission_time(submission.number)
            {
                submission_times.push(time.gpu_ms);
            }
        }

        let bytes = device
            .read_buffer(&out, 0, out_size)
            .map_err(|e| format!("reading {label} results: {e}"))?;
        let floats: &[f32] = bytemuck::cast_slice(&bytes);
        let mut validation = GpuValidation::default();
        let checks = 768usize.min(ray_count);
        for check in 0..checks {
            let index = check * ray_count / checks;
            let result = &floats[index * 4..index * 4 + 4];
            let gpu_occluded = result[0] > 0.5;
            let ray = rays[index];
            let origin = DVec3::new(
                f64::from(ray.origin[0]),
                f64::from(ray.origin[1]),
                f64::from(ray.origin[2]),
            );
            let direction = DVec3::new(
                f64::from(ray.direction[0]),
                f64::from(ray.direction[1]),
                f64::from(ray.direction[2]),
            );
            let cpu_measurement =
                grid.measure_hierarchical_persistent(origin, direction, 0.0, f64::INFINITY);
            let cpu_hit = cpu_measurement.hit;
            validation.mean_cpu_node_tests += f64::from(cpu_measurement.node_tests);
            validation.mean_cpu_leaf_tests += f64::from(cpu_measurement.leaf_tests);
            let cpu_occluded = cpu_hit.is_some();
            let fixed_occluded =
                grid.occluded_fixed_step(origin, direction, 0.0, f64::INFINITY, 1.0);
            validation.fixed_occluded += usize::from(fixed_occluded);
            validation.checked += 1;
            validation.cpu_occluded += usize::from(cpu_occluded);
            validation.gpu_occluded += usize::from(gpu_occluded);
            if mode != 2 {
                validation.mismatches += usize::from(gpu_occluded != cpu_occluded);
                validation.false_lit += usize::from(!gpu_occluded && cpu_occluded);
                validation.false_shadowed += usize::from(gpu_occluded && !cpu_occluded);
            }
            if mode != 2 && gpu_occluded != cpu_occluded && validation.examples.len() < 6 {
                validation.examples.push(json!({
                    "ray_index": index,
                    "origin": ray.origin,
                    "direction": ray.direction,
                    "gpu_hit_distance_m": result[1],
                    "gpu_node_tests": result[2],
                    "gpu_leaf_tests": result[3],
                }));
            }
            if mode == 1
                && let (true, Some(hit)) = (gpu_occluded, cpu_hit)
            {
                validation.max_hit_distance_error_m = validation
                    .max_hit_distance_error_m
                    .max((f64::from(result[1]) - hit.distance).abs());
            }
            validation.overflow_marked += usize::from(result[3] >= 1_000_000.0);
            validation.mean_gpu_node_tests += f64::from(result[2]);
            validation.mean_gpu_leaf_tests += f64::from(result[3]);
            validation.max_gpu_node_tests = validation.max_gpu_node_tests.max(f64::from(result[2]));
            validation.max_gpu_leaf_tests = validation
                .max_gpu_leaf_tests
                .max(f64::from(result[3] % 1_000_000.0));
        }
        validation.mean_gpu_node_tests /= validation.checked.max(1) as f64;
        validation.mean_gpu_leaf_tests /= validation.checked.max(1) as f64;
        validation.mean_cpu_node_tests /= validation.checked.max(1) as f64;
        validation.mean_cpu_leaf_tests /= validation.checked.max(1) as f64;
        submission_times.sort_by(f64::total_cmp);
        wall_times.sort_by(f64::total_cmp);
        let validation_json = if mode == 2 {
            json!({
                "applicable": false,
                "note": "immediate-write control measuring submission/dispatch floor for this benchmark shape",
                "checked_rays": validation.checked,
                "mean_gpu_node_tests": validation.mean_gpu_node_tests,
            })
        } else {
            json!({
                "applicable": true,
                "checked_rays": validation.checked,
                "cpu_occluded": validation.cpu_occluded,
                "gpu_occluded": validation.gpu_occluded,
                "fixed_step_1m_occluded": validation.fixed_occluded,
                "visibility_mismatches_against_cpu_hierarchical": validation.mismatches,
                "false_lit": validation.false_lit,
                "false_shadowed": validation.false_shadowed,
                "examples": validation.examples,
                "max_hit_distance_error_m": validation.max_hit_distance_error_m,
                "mean_gpu_node_tests": validation.mean_gpu_node_tests,
                "mean_gpu_leaf_tests": validation.mean_gpu_leaf_tests,
                "max_gpu_node_tests": validation.max_gpu_node_tests,
                "max_gpu_leaf_tests": validation.max_gpu_leaf_tests,
                "mean_cpu_node_tests": validation.mean_cpu_node_tests,
                "mean_cpu_leaf_tests": validation.mean_cpu_leaf_tests,
                "iteration_overflow_conservative_hits": validation.overflow_marked,
            })
        };
        modes.push(json!({
            "mode": label,
            "validation": validation_json,
            "timed_submissions": submission_times.len(),
            "gpu_ms_median": quantile(&submission_times, 0.5),
            "gpu_ms_p95": quantile(&submission_times, 0.95),
            "gpu_ms_worst": submission_times.last().copied().unwrap_or(0.0),
            "cpu_submit_wait_ms_median_including_gpu_wait": quantile(&wall_times, 0.5),
        }));
    }

    Ok(json!({
        "timer": {
            "submissions": timer_status.submissions,
            "passes": timer_status.passes,
            "note": timer_status.note,
        },
        "grid": {
            "cells": grid.cells(),
            "spacing_m": grid.spacing(),
            "height_bytes": grid.height_bytes(),
            "pyramid_bytes": grid.pyramid_bytes(),
            "pyramid_nodes": grid.pyramid_nodes().len(),
        },
        "benchmark_memory_bytes": {
            "heights": grid.height_bytes(),
            "pyramid": grid.pyramid_bytes(),
            "input_rays": size_of_val(rays),
            "output": ray_count * 16,
            "total": grid.height_bytes() + grid.pyramid_bytes() + size_of_val(rays) + ray_count * 16,
        },
        "modes": modes,
        "total_wall_seconds": started.elapsed().as_secs_f64(),
    }))
}

/// Measures full-screen horizon-cache taps. Mode 0 is one sun-visibility lookup per pixel.
/// Mode 1 integrates the same deterministic 24-direction cosine hemisphere used by the offline
/// renderer and writes cosine visibility plus a bent normal. The shader performs the real
/// bilinear-spatial/linear-azimuth lookup manually from the cache words, so this is a conservative
/// compute cost rather than a best-case texture-sampler benchmark.
pub fn run_horizon_taps(
    grid: &HeightGrid,
    cache: &HorizonMap,
    width: usize,
    height: usize,
    iterations: usize,
    camera: Option<Camera>,
) -> Result<Value, String> {
    if cache.azimuths > 64 || cache.width < 2 {
        return Err("horizon cache shape is unsupported by the tap benchmark".into());
    }
    let device = Device::new(&DeviceDesc {
        label: "horizon tap bench".into(),
        ..Default::default()
    })
    .map_err(|e| format!("creating GPU device: {e}"))?;
    let timer_status = device.timer_status();
    let screen_pixels = width.checked_mul(height).ok_or("tap count overflow")?;
    let inputs = if let Some(camera) = camera {
        // Terrain sky-occlusion taps are needed only for surface fragments. Compact the primary
        // hits rather than letting sky pixels degenerately sample the origin; this keeps the
        // camera measurement view-dependent without inventing work for the sky itself.
        generate_camera_tap_inputs(grid, width, height, camera)
            .into_iter()
            .filter(|input| input._pad0 >= 0.5)
            .collect()
    } else {
        generate_tap_inputs(grid, width, height)
    };
    let ray_count = inputs.len();
    let input = device
        .create_buffer_init(
            &BufferDesc {
                label: "tap surface inputs",
                size: 0,
                usage: BufferUsage::STORAGE,
                pool: MemoryPool::BUFFERS,
            },
            bytemuck::cast_slice(&inputs),
        )
        .map_err(|e| format!("creating tap input buffer: {e}"))?;
    let angles = device
        .create_buffer_init(
            &BufferDesc {
                label: "horizon angles",
                size: 0,
                usage: BufferUsage::STORAGE,
                pool: MemoryPool::BUFFERS,
            },
            bytemuck::cast_slice(&cache.angles),
        )
        .map_err(|e| format!("creating horizon angle buffer: {e}"))?;
    let quantized_cache = cache.quantized8();
    // Metal guarantees only 2048 in each 2D/3D texture dimension. Whole-crop lab caches can be
    // one texel larger because vertex-centered grids include both endpoints; production tiles are
    // much smaller. Crop the texture copy and keep the tested receiver inset inside the copy.
    let texture_width = cache.width.min(2048);
    let packed_angles = cache.quantized8_layer_major_bytes_cropped(texture_width);
    let angle_texture = device
        .create_texture(&TextureDesc {
            label: "quantized horizon angles",
            width: texture_width as u32,
            height: texture_width as u32,
            depth_or_layers: cache.azimuths as u32,
            mip_levels: 1,
            dimension: TextureDimension::D3,
            format: Format::R8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            pool: MemoryPool::TEXTURES,
        })
        .map_err(|e| format!("creating quantized horizon texture: {e}"))?;
    device
        .write_texture_layers(&angle_texture, 0, 0, &packed_angles)
        .map_err(|e| format!("uploading quantized horizon texture: {e}"))?;
    let angle_sampler = device
        .create_sampler(&SamplerDesc {
            label: "horizon trilinear repeat sampler",
            mag: Filter::Linear,
            min: Filter::Linear,
            mip: Filter::Nearest,
            address: AddressMode::Repeat,
            anisotropy: 1,
        })
        .map_err(|e| format!("creating horizon sampler: {e}"))?;
    let out_size = (ray_count * 16) as u64;
    let out = device
        .create_buffer(&BufferDesc {
            label: "horizon tap results",
            size: out_size,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })
        .map_err(|e| format!("creating tap output buffer: {e}"))?;
    let layout = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "horizon taps",
            entries: &[
                BindingKind::Storage { read_only: true },
                BindingKind::Storage { read_only: true },
                BindingKind::Storage { read_only: false },
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: true },
                    dimension: TextureDimension::D3,
                },
                BindingKind::Sampler { filtering: true },
            ],
        })
        .map_err(|e| format!("creating tap binding layout: {e}"))?;
    let set = device
        .create_binding_set(
            &layout,
            &[
                Binding::Buffer(&input),
                Binding::Buffer(&angles),
                Binding::Buffer(&out),
                Binding::Texture(angle_texture.view()),
                Binding::Sampler(&angle_sampler),
            ],
        )
        .map_err(|e| format!("creating tap binding set: {e}"))?;

    let canonical = hemisphere_samples(24);
    let sun = sun_direction(200.0, 24.0);
    let mut modes = Vec::new();
    for (mode, label) in [
        (2u32, "surface-stream-baseline"),
        (0u32, "sun-tap-f32-manual"),
        (1u32, "sky-24-tap-integrate-f32-manual"),
        (3u32, "sun-tap-u8-texture"),
        (4u32, "sky-24-tap-integrate-u8-texture"),
    ] {
        let source = horizon_shader_source(cache, texture_width, mode, &canonical, sun);
        let shader = device
            .create_shader(&ShaderDesc {
                label,
                source: &source,
            })
            .map_err(|e| format!("compiling {label} shader: {e}"))?;
        let pipeline = device
            .create_compute_pipeline(&ComputePipelineDesc {
                label,
                shader: &shader,
                entry: "main",
                sets: &[&layout],
                immediate_size: 0,
            })
            .map_err(|e| format!("creating {label} pipeline: {e}"))?;
        let mut submission_times = Vec::new();
        let total = iterations.max(1) + 3;
        for iteration in 0..total {
            let mut encoder = device.encoder(label);
            {
                let mut pass = encoder.compute_pass(label, true);
                pass.set_pipeline(&pipeline);
                pass.set_binding_set(1, &set);
                pass.dispatch((ray_count as u32).div_ceil(64), 1, 1);
            }
            let submission = device.submit(QueueKind::Compute, encoder);
            device
                .wait(&submission)
                .map_err(|e| format!("waiting for {label}: {e}"))?;
            if iteration >= 3
                && let Some(time) = device.submission_time(submission.number)
            {
                submission_times.push(time.gpu_ms);
            }
        }
        let bytes = device
            .read_buffer(&out, 0, out_size)
            .map_err(|e| format!("reading {label} output: {e}"))?;
        let floats: &[f32] = bytemuck::cast_slice(&bytes);
        let checks = 512usize.min(ray_count);
        let mut mismatches = 0usize;
        let mut max_cosine_error = 0.0f64;
        let mut cosine_pixels_over_1e3 = 0usize;
        let mut cosine_error_sum = 0.0f64;
        let mut cosine_error_count = 0usize;
        for check in 0..checks {
            let index = check * ray_count / checks;
            let input = inputs[index];
            let position = DVec3::new(
                f64::from(input.position[0]),
                f64::from(input.position[1]),
                f64::from(input.position[2]),
            );
            let normal = DVec3::new(
                f64::from(input.normal[0]),
                f64::from(input.normal[1]),
                f64::from(input.normal[2]),
            );
            let result = &floats[index * 4..index * 4 + 4];
            let validation_cache = if mode >= 3 { &quantized_cache } else { cache };
            let cpu_sun = validation_cache.visible(position, sun);
            mismatches += usize::from((result[0] > 0.5) != cpu_sun);
            if mode == 1 || mode == 4 {
                let cpu =
                    crate::sky::integrate_cached_visibility(normal, &canonical, |direction| {
                        validation_cache.visible(position, direction)
                    });
                let error = (f64::from(result[1]) - cpu.cosine_fraction).abs();
                max_cosine_error = max_cosine_error.max(error);
                cosine_error_sum += error;
                cosine_error_count += 1;
                cosine_pixels_over_1e3 += usize::from(error > 1e-3);
            }
        }
        submission_times.sort_by(f64::total_cmp);
        let validation = if mode == 2 {
            json!({
                "applicable": false,
                "note": "the memory-stream baseline deliberately performs no horizon lookup",
            })
        } else {
            json!({
                "applicable": true,
                "checked_pixels": checks,
                "sun_visibility_mismatches_against_cpu_cache": mismatches,
                "max_cosine_visibility_error_against_cpu_cache": max_cosine_error,
                "mean_cosine_visibility_error_against_cpu_cache": cosine_error_sum / cosine_error_count.max(1) as f64,
                "cosine_visibility_pixels_error_over_1e-3": cosine_pixels_over_1e3,
            })
        };
        modes.push(json!({
            "mode": label,
            "validation": validation,
            "timed_submissions": submission_times.len(),
            "gpu_ms_median": quantile(&submission_times, 0.5),
            "gpu_ms_p95": quantile(&submission_times, 0.95),
            "gpu_ms_worst": submission_times.last().copied().unwrap_or(0.0),
        }));
    }

    Ok(json!({
        "width": width,
        "height": height,
        "screen_pixels": screen_pixels,
        "pixels": ray_count,
        "receiver_distribution": if camera.is_some() { "compacted-primary-camera-terrain-hits" } else { "synthetic-full-grid-lattice" },
        "timer": {
            "submissions": timer_status.submissions,
            "passes": timer_status.passes,
            "note": timer_status.note,
        },
        "cache": {
            "width": cache.width,
            "azimuths": cache.azimuths,
            "stride_cells": cache.stride_cells,
            "spacing_m": cache.spacing_m,
            "bytes": cache.bytes(),
            "bake_step_m": cache.bake_step_m,
            "texture_width": texture_width,
            "texture_cropped_for_hardware_limit": texture_width != cache.width,
        },
        "benchmark_memory_bytes": {
            "cache_f32_buffer": cache.bytes(),
            "cache_u8_texture": packed_angles.len(),
            "surface_inputs": inputs.len() * size_of::<GpuTapInput>(),
            "output": ray_count * 16,
            "total": cache.bytes() + inputs.len() * size_of::<GpuTapInput>() + ray_count * 16,
            "note": "production inputs are existing visibility-buffer/G-buffer surface data, not an extra position/normal stream",
        },
        "modes": modes,
    }))
}

/// Measures the runtime cost of one preintegrated RGBA8 sky-cache tap per receiver. As with the
/// horizon benchmark, synthetic input/output streams are deliberately retained so the absolute
/// number is conservative; the important production comparison is the marginal cost over baseline.
pub fn run_sky_tap_bench(
    grid: &HeightGrid,
    cache: &SkyMap,
    width: usize,
    height: usize,
    iterations: usize,
) -> Result<Value, String> {
    if cache.width < 2 || cache.texels.len() != cache.width * cache.width {
        return Err("preintegrated sky cache shape is invalid for the tap benchmark".into());
    }
    let device = Device::new(&DeviceDesc {
        label: "preintegrated sky tap bench".into(),
        ..Default::default()
    })
    .map_err(|e| format!("creating GPU device: {e}"))?;
    let timer_status = device.timer_status();
    let ray_count = width.checked_mul(height).ok_or("tap count overflow")?;
    let inputs = generate_tap_inputs(grid, width, height);
    let input = device
        .create_buffer_init(
            &BufferDesc {
                label: "sky tap surface inputs",
                size: 0,
                usage: BufferUsage::STORAGE,
                pool: MemoryPool::BUFFERS,
            },
            bytemuck::cast_slice(&inputs),
        )
        .map_err(|e| format!("creating sky tap input buffer: {e}"))?;
    let packed = pack_sky_rgba8(cache);
    let texture = device
        .create_texture(&TextureDesc {
            label: "preintegrated sky rgba8",
            width: cache.width as u32,
            height: cache.width as u32,
            depth_or_layers: 1,
            mip_levels: 1,
            dimension: TextureDimension::D2,
            format: Format::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            pool: MemoryPool::TEXTURES,
        })
        .map_err(|e| format!("creating sky texture: {e}"))?;
    device
        .write_texture_layers(&texture, 0, 0, &packed)
        .map_err(|e| format!("uploading sky texture: {e}"))?;
    let sampler = device
        .create_sampler(&SamplerDesc {
            label: "sky bilinear clamp sampler",
            mag: Filter::Linear,
            min: Filter::Linear,
            mip: Filter::Nearest,
            address: AddressMode::Clamp,
            anisotropy: 1,
        })
        .map_err(|e| format!("creating sky sampler: {e}"))?;
    let out_size = (ray_count * 16) as u64;
    let out = device
        .create_buffer(&BufferDesc {
            label: "sky tap results",
            size: out_size,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })
        .map_err(|e| format!("creating sky output buffer: {e}"))?;
    let layout = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "preintegrated sky taps",
            entries: &[
                BindingKind::Storage { read_only: true },
                BindingKind::Storage { read_only: false },
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: true },
                    dimension: TextureDimension::D2,
                },
                BindingKind::Sampler { filtering: true },
            ],
        })
        .map_err(|e| format!("creating sky binding layout: {e}"))?;
    let set = device
        .create_binding_set(
            &layout,
            &[
                Binding::Buffer(&input),
                Binding::Buffer(&out),
                Binding::Texture(texture.view()),
                Binding::Sampler(&sampler),
            ],
        )
        .map_err(|e| format!("creating sky binding set: {e}"))?;

    let mut modes = Vec::new();
    for (mode, label) in [
        (0u32, "surface-stream-baseline"),
        (1u32, "preintegrated-sky-rgba8-texture"),
    ] {
        let source = sky_tap_shader_source(cache, mode);
        let shader = device
            .create_shader(&ShaderDesc {
                label,
                source: &source,
            })
            .map_err(|e| format!("compiling {label} shader: {e}"))?;
        let pipeline = device
            .create_compute_pipeline(&ComputePipelineDesc {
                label,
                shader: &shader,
                entry: "main",
                sets: &[&layout],
                immediate_size: 0,
            })
            .map_err(|e| format!("creating {label} pipeline: {e}"))?;
        let mut submission_times = Vec::new();
        let total = iterations.max(1) + 3;
        for iteration in 0..total {
            let mut encoder = device.encoder(label);
            {
                let mut pass = encoder.compute_pass(label, true);
                pass.set_pipeline(&pipeline);
                pass.set_binding_set(1, &set);
                pass.dispatch((ray_count as u32).div_ceil(64), 1, 1);
            }
            let submission = device.submit(QueueKind::Compute, encoder);
            device
                .wait(&submission)
                .map_err(|e| format!("waiting for {label}: {e}"))?;
            if iteration >= 3
                && let Some(time) = device.submission_time(submission.number)
            {
                submission_times.push(time.gpu_ms);
            }
        }
        let bytes = device
            .read_buffer(&out, 0, out_size)
            .map_err(|e| format!("reading {label} output: {e}"))?;
        let floats: &[f32] = bytemuck::cast_slice(&bytes);
        let checks = 512usize.min(ray_count);
        let mut visibility_error_sum = 0.0f64;
        let mut max_visibility_error = 0.0f64;
        let mut bent_angle_sum = 0.0f64;
        let mut max_bent_angle = 0.0f64;
        for check in 0..checks {
            let index = check * ray_count / checks;
            let input = inputs[index];
            let result = &floats[index * 4..index * 4 + 4];
            let cpu = sample_packed_sky(
                cache,
                &packed,
                f64::from(input.position[0]),
                f64::from(input.position[1]),
            );
            if mode == 1 {
                let error = (f64::from(result[0]) - cpu.0).abs();
                visibility_error_sum += error;
                max_visibility_error = max_visibility_error.max(error);
                let gpu_bent = DVec3::new(
                    f64::from(result[1]),
                    f64::from(result[2]),
                    f64::from(result[3]),
                );
                if gpu_bent.length_squared() > 1e-12 {
                    let angle = gpu_bent.normalize().angle_between(cpu.1).to_degrees();
                    bent_angle_sum += angle;
                    max_bent_angle = max_bent_angle.max(angle);
                }
            }
        }
        submission_times.sort_by(f64::total_cmp);
        modes.push(json!({
            "mode": label,
            "validation": {
                "checked_pixels": checks,
                "mean_visibility_error_against_packed_cpu": visibility_error_sum / checks.max(1) as f64,
                "max_visibility_error_against_packed_cpu": max_visibility_error,
                "mean_bent_angle_error_degrees": bent_angle_sum / checks.max(1) as f64,
                "max_bent_angle_error_degrees": max_bent_angle,
            },
            "timed_submissions": submission_times.len(),
            "gpu_ms_median": quantile(&submission_times, 0.5),
            "gpu_ms_p95": quantile(&submission_times, 0.95),
            "gpu_ms_worst": submission_times.last().copied().unwrap_or(0.0),
        }));
    }

    Ok(json!({
        "width": width,
        "height": height,
        "ray_count": ray_count,
        "cache": {
            "cache_width": cache.width,
            "spacing_m": cache.spacing_m,
            "sample_count": cache.sample_count,
            "packed_rgba8_bytes": packed.len(),
            "f32_bytes": cache.bytes_f32(),
        },
        "timer": {
            "submissions": timer_status.submissions,
            "passes": timer_status.passes,
            "note": timer_status.note,
        },
        "benchmark_memory_bytes": {
            "input_surfaces": inputs.len() * size_of::<GpuTapInput>(),
            "sky_rgba8": packed.len(),
            "output": ray_count * 16,
            "total": inputs.len() * size_of::<GpuTapInput>() + packed.len() + ray_count * 16,
        },
        "modes": modes,
        "measurement_note": "positions/normals are synthetic full-screen streams; production should reuse visibility/G-buffer inputs, so marginal tap cost is the useful comparison",
    }))
}

fn pack_sky_rgba8(cache: &SkyMap) -> Vec<u8> {
    let mut out = Vec::with_capacity(cache.texels.len() * 4);
    for texel in &cache.texels {
        let normal = DVec3::new(
            f64::from(texel.bent_normal[0]),
            f64::from(texel.bent_normal[1]),
            f64::from(texel.bent_normal[2]),
        )
        .normalize_or_zero();
        let (u, v) = octahedral_encode(normal);
        out.push((texel.cosine_visibility.clamp(0.0, 1.0) * 255.0).round() as u8);
        out.push((u.clamp(0.0, 1.0) * 255.0).round() as u8);
        out.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
        // Reserved for a page-valid/no-data marker or directional visibility in the production format.
        out.push(255);
    }
    out
}

fn octahedral_encode(normal: DVec3) -> (f64, f64) {
    let n = normal.normalize_or_zero();
    let scale = (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-12);
    let mut x = n.x / scale;
    let mut y = n.y / scale;
    if n.z < 0.0 {
        let old_x = x;
        x = (1.0 - y.abs()) * old_x.signum();
        y = (1.0 - old_x.abs()) * y.signum();
    }
    (x * 0.5 + 0.5, y * 0.5 + 0.5)
}

fn octahedral_decode(u: f64, v: f64) -> DVec3 {
    let mut x = u * 2.0 - 1.0;
    let mut y = v * 2.0 - 1.0;
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        let old_x = x;
        x = (1.0 - y.abs()) * old_x.signum();
        y = (1.0 - old_x.abs()) * y.signum();
    }
    let out = DVec3::new(x, y, z);
    if out.length_squared() > 1e-12 {
        out.normalize()
    } else {
        DVec3::Z
    }
}

fn sample_packed_sky(cache: &SkyMap, packed: &[u8], x: f64, y: f64) -> (f64, DVec3) {
    let max_coord = (cache.width - 1) as f64;
    let sx = (x / cache.spacing_m).clamp(0.0, max_coord);
    let sy = (y / cache.spacing_m).clamp(0.0, max_coord);
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(cache.width - 1);
    let y1 = (y0 + 1).min(cache.width - 1);
    let tx = sx - x0 as f64;
    let ty = sy - y0 as f64;
    let mut visibility = 0.0;
    let mut encoded_u = 0.0;
    let mut encoded_v = 0.0;
    for (yy, wy) in [(y0, 1.0 - ty), (y1, ty)] {
        for (xx, wx) in [(x0, 1.0 - tx), (x1, tx)] {
            let weight = wx * wy;
            let offset = (yy * cache.width + xx) * 4;
            visibility += f64::from(packed[offset]) / 255.0 * weight;
            encoded_u += f64::from(packed[offset + 1]) / 255.0 * weight;
            encoded_v += f64::from(packed[offset + 2]) / 255.0 * weight;
        }
    }
    (visibility, octahedral_decode(encoded_u, encoded_v))
}

fn sky_tap_shader_source(cache: &SkyMap, mode: u32) -> String {
    format!(
        r#"
const CACHE_WIDTH: f32 = {:?};
const CACHE_SPACING: f32 = {:?};
const MODE: u32 = {mode}u;

struct TapInput {{
    position: vec4f,
    normal: vec4f,
}}

@group(1) @binding(0) var<storage, read> inputs: array<TapInput>;
@group(1) @binding(1) var<storage, read_write> outputs: array<vec4f>;
@group(1) @binding(2) var sky_texture: texture_2d<f32>;
@group(1) @binding(3) var sky_sampler: sampler;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {{
    let index = id.x;
    if index >= arrayLength(&inputs) {{
        return;
    }}
    let input = inputs[index];
    if MODE == 0u {{
        outputs[index] = vec4f(input.position.x * 1e-6, input.position.y * 1e-6, input.normal.z, 1.0);
        return;
    }}
    let uv = (input.position.xy / CACHE_SPACING + vec2f(0.5, 0.5)) / CACHE_WIDTH;
    let value = textureSampleLevel(sky_texture, sky_sampler, uv, 0.0);
    var xy = value.yz * 2.0 - vec2f(1.0, 1.0);
    var z = 1.0 - abs(xy.x) - abs(xy.y);
    if z < 0.0 {{
        let old_x = xy.x;
        xy.x = (1.0 - abs(xy.y)) * sign(old_x);
        xy.y = (1.0 - abs(old_x)) * sign(xy.y);
    }}
    let bent = normalize(vec3f(xy, z));
    outputs[index] = vec4f(value.x, bent);
}}
"#,
        cache.width as f32, cache.spacing_m as f32
    )
}

fn generate_tap_inputs(grid: &HeightGrid, width: usize, height: usize) -> Vec<GpuTapInput> {
    let mut inputs = Vec::with_capacity(width * height);
    let margin = grid.spacing() * 8.0;
    let usable = grid.side() - 2.0 * margin;
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let rx = (x as f64 + 0.37) / width as f64;
            let ry = (y as f64 + 0.61) / height as f64;
            let jitter = lattice(index, 0.61803398875) - 0.5;
            let gx = margin + (rx + jitter / width as f64).clamp(0.0, 1.0) * usable;
            let gy = margin + (ry - jitter / height as f64).clamp(0.0, 1.0) * usable;
            let gz = grid.sample(gx, gy);
            let n = grid.normal(gx, gy);
            inputs.push(GpuTapInput {
                position: [
                    (gx + n.x * 0.08) as f32,
                    (gy + n.y * 0.08) as f32,
                    (gz + n.z * 0.08) as f32,
                ],
                _pad0: 1.0,
                normal: [n.x as f32, n.y as f32, n.z as f32],
                _pad1: 0.0,
            });
        }
    }
    inputs
}

fn generate_camera_tap_inputs(
    grid: &HeightGrid,
    width: usize,
    height: usize,
    camera: Camera,
) -> Vec<GpuTapInput> {
    let mut inputs = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let ray = camera.ray(x, y, width, height);
            if let Some(hit) =
                grid.trace_hierarchical_persistent(camera.position, ray, 0.0, f64::INFINITY)
            {
                let position = hit.position;
                let n = grid.normal(position.x, position.y);
                let biased = position + n * 0.08;
                inputs.push(GpuTapInput {
                    position: [biased.x as f32, biased.y as f32, biased.z as f32],
                    _pad0: 1.0,
                    normal: [n.x as f32, n.y as f32, n.z as f32],
                    _pad1: 0.0,
                });
            } else {
                inputs.push(GpuTapInput {
                    position: [0.0; 3],
                    _pad0: 0.0,
                    normal: [0.0, 0.0, 1.0],
                    _pad1: 0.0,
                });
            }
        }
    }
    inputs
}

fn horizon_shader_source(
    cache: &HorizonMap,
    texture_width: usize,
    mode: u32,
    samples: &[HemisphereSample],
    sun: DVec3,
) -> String {
    let sample_constants = samples
        .iter()
        .enumerate()
        .map(|(i, sample)| {
            format!(
                "const SAMPLE_{i}: vec4f = vec4f({:?}, {:?}, {:?}, {:?});",
                sample.direction.x as f32,
                sample.direction.y as f32,
                sample.direction.z as f32,
                sample.solid_angle as f32
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let sample_uses = samples.iter().enumerate().map(|(i, _sample)| format!("accumulate_sample(SAMPLE_{i}, position, normal, &visible_cosine, &total_cosine, &bent);")).collect::<Vec<_>>().join("\n        ");
    let template = r#"
const CACHE_WIDTH: u32 = @CACHE_WIDTH@u;
const TEXTURE_WIDTH: u32 = @TEXTURE_WIDTH@u;
const AZIMUTHS: u32 = @AZIMUTHS@u;
const CACHE_SPACING: f32 = @CACHE_SPACING@;
const MODE: u32 = @MODE@u;
const SUN_DIRECTION: vec3f = vec3f(@SUNX@, @SUNY@, @SUNZ@);
const TAU: f32 = 6.283185307179586;
const PI: f32 = 3.141592653589793;
const FRAC_PI_2: f32 = 1.5707963267948966;
@SAMPLES@

@group(1) @binding(0) var<storage, read> inputs: array<vec4f>;
@group(1) @binding(1) var<storage, read> angles: array<f32>;
@group(1) @binding(2) var<storage, read_write> results: array<vec4f>;
@group(1) @binding(3) var quantized_angles: texture_3d<f32>;
@group(1) @binding(4) var quantized_sampler: sampler;

fn angle_at(x: u32, y: u32, az: u32) -> f32 {
    return angles[(y * CACHE_WIDTH + x) * AZIMUTHS + az];
}

fn horizon_angle(x_m: f32, y_m: f32, azimuth: f32) -> f32 {
    let gx = clamp(x_m / CACHE_SPACING, 0.0, f32(CACHE_WIDTH - 2u));
    let gy = clamp(y_m / CACHE_SPACING, 0.0, f32(CACHE_WIDTH - 2u));
    if MODE >= 3u {
        // The cache stores azimuth-bin centres at (az + 0.5) * TAU / AZIMUTHS.
        // In texture coordinates that convention is simply fract(azimuth / TAU) in w.
        // R8Unorm normalises by 255 while the signed-angle format uses levels 0..254.
        let uvw = vec3f((gx + 0.5) / f32(TEXTURE_WIDTH), (gy + 0.5) / f32(TEXTURE_WIDTH), fract(azimuth / TAU));
        return textureSampleLevel(quantized_angles, quantized_sampler, uvw, 0.0).x * (255.0 / 254.0) * PI - FRAC_PI_2;
    }
    let x0 = u32(floor(gx));
    let y0 = u32(floor(gy));
    let fx = gx - f32(x0);
    let fy = gy - f32(y0);
    let az_scaled = fract(azimuth / TAU) * f32(AZIMUTHS) - 0.5;
    let az_wrapped = az_scaled - floor(az_scaled / f32(AZIMUTHS)) * f32(AZIMUTHS);
    let a0 = u32(floor(az_wrapped)) % AZIMUTHS;
    let a1 = (a0 + 1u) % AZIMUTHS;
    let fa = az_wrapped - f32(a0);
    let h00 = mix(angle_at(x0, y0, a0), angle_at(x0, y0, a1), fa);
    let h10 = mix(angle_at(x0 + 1u, y0, a0), angle_at(x0 + 1u, y0, a1), fa);
    let h01 = mix(angle_at(x0, y0 + 1u, a0), angle_at(x0, y0 + 1u, a1), fa);
    let h11 = mix(angle_at(x0 + 1u, y0 + 1u, a0), angle_at(x0 + 1u, y0 + 1u, a1), fa);
    return mix(mix(h00, h10, fx), mix(h01, h11, fx), fy);
}

fn cache_visible(position: vec3f, direction: vec3f) -> bool {
    let horizontal = length(direction.xy);
    if horizontal < 1e-8 {
        return direction.z > 0.0;
    }
    let elevation = atan2(direction.z, horizontal);
    let azimuth = atan2(direction.y, direction.x);
    return elevation > horizon_angle(position.x, position.y, azimuth);
}

fn orient_to_normal(direction: vec3f, normal: vec3f) -> vec3f {
    var axis = vec3f(0.0, 0.0, 1.0);
    if abs(normal.z) >= 0.92 {
        axis = vec3f(1.0, 0.0, 0.0);
    }
    let tangent = normalize(cross(axis, normal));
    let bitangent = cross(normal, tangent);
    return normalize(tangent * direction.x + bitangent * direction.y + normal * direction.z);
}

fn accumulate_sample(sample: vec4f, position: vec3f, normal: vec3f, visible_cosine: ptr<function, f32>, total_cosine: ptr<function, f32>, bent: ptr<function, vec3f>) {
    let cosine = max(sample.z, 0.0);
    if cosine <= 0.0 {
        return;
    }
    let direction = orient_to_normal(sample.xyz, normal);
    *total_cosine += cosine * sample.w;
    if cache_visible(position, direction) {
        *visible_cosine += cosine * sample.w;
        *bent += direction * (cosine * sample.w);
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let index = id.x;
    if index * 2u + 1u >= arrayLength(&inputs) {
        return;
    }
    let position = inputs[index * 2u].xyz;
    let normal = inputs[index * 2u + 1u].xyz;
    var sun_visible = false;
    if MODE != 2u {
        sun_visible = cache_visible(position, SUN_DIRECTION);
    }
    var cosine_fraction = 0.0;
    var bent_out = normal;
    if MODE == 1u || MODE == 4u {
        var visible_cosine = 0.0;
        var total_cosine = 0.0;
        var bent = vec3f(0.0);
        @SAMPLE_USES@
        if total_cosine > 0.0 {
            cosine_fraction = visible_cosine / total_cosine;
        }
        if dot(bent, bent) > 1e-12 {
            bent_out = normalize(bent);
        }
    }
    if MODE == 2u {
        results[index] = vec4f(position.x / 40960.0, position.y / 40960.0, normal.x, normal.y);
    } else {
        results[index] = vec4f(select(0.0, 1.0, sun_visible), cosine_fraction, bent_out.x, bent_out.y);
    }
}
"#;
    template
        .replace("@CACHE_WIDTH@", &cache.width.to_string())
        .replace("@TEXTURE_WIDTH@", &texture_width.to_string())
        .replace("@AZIMUTHS@", &cache.azimuths.to_string())
        .replace("@CACHE_SPACING@", &format!("{:?}", cache.spacing_m as f32))
        .replace("@MODE@", &mode.to_string())
        .replace("@SUNX@", &format!("{:?}", sun.x as f32))
        .replace("@SUNY@", &format!("{:?}", sun.y as f32))
        .replace("@SUNZ@", &format!("{:?}", sun.z as f32))
        .replace("@SAMPLES@", &sample_constants)
        .replace("@SAMPLE_USES@", &sample_uses)
}

#[derive(Default)]
struct GpuValidation {
    checked: usize,
    cpu_occluded: usize,
    gpu_occluded: usize,
    fixed_occluded: usize,
    examples: Vec<Value>,
    mismatches: usize,
    false_lit: usize,
    false_shadowed: usize,
    max_hit_distance_error_m: f64,
    mean_gpu_node_tests: f64,
    mean_gpu_leaf_tests: f64,
    max_gpu_node_tests: f64,
    max_gpu_leaf_tests: f64,
    mean_cpu_node_tests: f64,
    mean_cpu_leaf_tests: f64,
    overflow_marked: usize,
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

fn generate_rays(grid: &HeightGrid, width: usize, height: usize, direction: DVec3) -> Vec<GpuRay> {
    let mut rays = Vec::with_capacity(width * height);
    let margin = grid.spacing() * 8.0;
    let usable = grid.side() - 2.0 * margin;
    let direction = direction.normalize();
    for y in 0..height {
        // Full-screen rays need a dense but deterministic coverage of the whole experiment crop.
        // Interleaving bits avoids coherent row/column alignment with the terrain grid.
        for x in 0..width {
            let index = y * width + x;
            let rx = (x as f64 + 0.37) / width as f64;
            let ry = (y as f64 + 0.61) / height as f64;
            let jitter = lattice(index, 0.61803398875) - 0.5;
            let gx = margin + (rx + jitter / width as f64).clamp(0.0, 1.0) * usable;
            let gy = margin + (ry - jitter / height as f64).clamp(0.0, 1.0) * usable;
            let gz = grid.sample(gx, gy) + 0.08;
            rays.push(GpuRay {
                origin: [gx as f32, gy as f32, gz as f32],
                _pad0: 0.0,
                direction: [direction.x as f32, direction.y as f32, direction.z as f32],
                _pad1: 0.0,
            });
        }
    }
    rays
}

fn lattice(index: usize, alpha: f64) -> f64 {
    (index as f64 * alpha).fract()
}

fn shader_source(grid: &HeightGrid, mode: u32) -> String {
    let cells = grid.cells() as u32;
    let max_level = grid.max_level();
    let spacing = grid.spacing() as f32;
    let side = grid.side() as f32;
    let source = r#"
const CELLS: u32 = @CELLS@u;
const MAX_LEVEL: u32 = @MAX_LEVEL@u;
const SPACING: f32 = @SPACING@;
const SIDE: f32 = @SIDE@;
const MODE: u32 = @MODE@u;
const EPSILON: f32 = SPACING * 2e-3;
const HEIGHT_PAD: f32 = 0.05;
// Grid coordinates reach tens of kilometres in this lab. A smaller f32 traversal epsilon rounds away at that magnitude; two centimetres is small relative to the 10 m cells but large enough to advance robustly.

@group(1) @binding(0) var<storage, read> heights: array<f32>;
@group(1) @binding(1) var<storage, read> nodes: array<vec2f>;
@group(1) @binding(2) var<storage, read> rays: array<vec4f>;
@group(1) @binding(3) var<storage, read_write> results: array<vec4f>;

fn vertex(x: u32, y: u32) -> f32 {
    return heights[y * (CELLS + 1u) + x];
}

fn leaf_corners(cx: u32, cy: u32) -> vec4f {
    return vec4f(vertex(cx, cy), vertex(cx + 1u, cy), vertex(cx, cy + 1u), vertex(cx + 1u, cy + 1u));
}

fn leaf_minmax_from_corners(h: vec4f) -> vec2f {
    return vec2f(min(min(h.x, h.y), min(h.z, h.w)), max(max(h.x, h.y), max(h.z, h.w)));
}

fn level_offset(level: u32) -> u32 {
    let child_side = CELLS >> (level - 1u);
    return (CELLS * CELLS - child_side * child_side) / 3u;
}

fn node_minmax(level: u32, cx: u32, cy: u32) -> vec2f {
    if level == 0u {
        return leaf_minmax_from_corners(leaf_corners(cx, cy));
    }
    let side = CELLS >> level;
    return nodes[level_offset(level) + cy * side + cx];
}

fn cell_index(p: f32, size: f32, dir: f32) -> u32 {
    let q = floor(p / size);
    var i = i32(q);
    if dir < 0.0 && abs(p / size - q) < 1e-5 {
        i -= 1;
    }
    return u32(clamp(i, 0, i32(SIDE / size) - 1));
}

fn cell_exit_delta(x: f32, y: f32, cx: u32, cy: u32, size: f32, hx: f32, hy: f32, inv_hx: f32, inv_hy: f32) -> f32 {
    var out = 1e30;
    if hx > 0.0 {
        out = min(out, ((f32(cx) + 1.0) * size - x) * inv_hx);
    } else if hx < 0.0 {
        out = min(out, (f32(cx) * size - x) * inv_hx);
    }
    if hy > 0.0 {
        out = min(out, ((f32(cy) + 1.0) * size - y) * inv_hy);
    } else if hy < 0.0 {
        out = min(out, (f32(cy) * size - y) * inv_hy);
    }
    return max(out, size * 1e-6);
}

fn axis_span(p: f32, dir: f32) -> vec2f {
    if abs(dir) < 1e-12 {
        if p < 0.0 || p > SIDE {
            return vec2f(1.0, 0.0);
        }
        return vec2f(-1e30, 1e30);
    }
    var a = (0.0 - p) / dir;
    var b = (SIDE - p) / dir;
    if a > b {
        let t = a;
        a = b;
        b = t;
    }
    return vec2f(a, b);
}

fn solve_leaf(cx: u32, cy: u32, corners: vec4f, t0: f32, t1: f32, ox: f32, oy: f32, oz: f32, hx: f32, hy: f32, slope: f32) -> vec2f {
    let x0 = f32(cx) * SPACING;
    let y0 = f32(cy) * SPACING;
    let h00 = corners.x;
    let h10 = corners.y;
    let h01 = corners.z;
    let h11 = corners.w;
    let c0 = h00;
    let cu = h10 - h00;
    let cv = h01 - h00;
    let cuv = h11 - h10 - h01 + h00;
    let au = hx / SPACING;
    let bu = (ox - x0) / SPACING;
    let av = hy / SPACING;
    let bv = (oy - y0) / SPACING;
    let h2 = cuv * au * av;
    let h1 = cu * au + cv * av + cuv * (au * bv + av * bu);
    let h0 = c0 + cu * bu + cv * bv + cuv * bu * bv;
    let a = -h2;
    let b = slope - h1;
    let c = oz - h0;
    let tolerance = SPACING * 1e-4;
    var best = -1.0;
    if abs(a) < 1e-12 {
        if abs(b) > 1e-12 {
            best = -c / b;
        }
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let root_disc = sqrt(max(disc, 0.0));
            let q = -0.5 * (b + select(-root_disc, root_disc, b >= 0.0));
            var r0 = 1e30;
            var r1 = 1e30;
            if abs(q) > 1e-12 {
                r0 = q / a;
                r1 = c / q;
            } else {
                r0 = (-b - root_disc) / (2.0 * a);
                r1 = (-b + root_disc) / (2.0 * a);
            }
            best = min(r0, r1);
            if best < t0 - tolerance {
                best = max(r0, r1);
            }
        }
    }
    if best >= t0 - tolerance && best <= t1 + tolerance {
        return vec2f(1.0, max(best, t0));
    }
    // Conservative finite-precision fallback: if any sampled endpoint/midpoint is inside the
    // heightfield, answer hit rather than risking a missed razor-thin crossing. This can only
    // produce false shadow, never false light.
    let f0 = (a * t0 + b) * t0 + c;
    let tm = 0.5 * (t0 + t1);
    let fm = (a * tm + b) * tm + c;
    let f1 = (a * t1 + b) * t1 + c;
    if min(f0, min(fm, f1)) < -HEIGHT_PAD {
        return vec2f(1.0, t0);
    }
    return vec2f(0.0, -1.0);
}

fn trace_ray(origin: vec3f, direction: vec3f) -> vec4f {
    let horizontal_len = length(direction.xy);
    if horizontal_len < 1e-8 {
        return vec4f(0.0, -1.0, 0.0, 0.0);
    }
    let hx = direction.x / horizontal_len;
    let hy = direction.y / horizontal_len;
    let slope = direction.z / horizontal_len;
    let inv_hx = 1.0 / hx;
    let inv_hy = 1.0 / hy;
    let sx = axis_span(origin.x, hx);
    let sy = axis_span(origin.y, hy);
    var enter = max(max(sx.x, sy.x), 0.0);
    var exit = min(min(sx.y, sy.y), 1e30);
    if enter >= exit {
        return vec4f(0.0, -1.0, 0.0, 0.0);
    }
    var cursor = enter;
    var level = MAX_LEVEL;
    var node_tests = 0.0;
    var leaf_tests = 0.0;
    for (var outer = 0u; outer < 4096u; outer++) {
        if cursor >= exit {
            break;
        }
        let x = origin.x + hx * cursor;
        let y = origin.y + hy * cursor;
        let cell_size = SPACING * f32(1u << level);
        let cx = cell_index(x, cell_size, hx);
        let cy = cell_index(y, cell_size, hy);
        let raw_exit = cursor + cell_exit_delta(x, y, cx, cy, cell_size, hx, hy, inv_hx, inv_hy);
        let end = min(raw_exit, exit);
        let z0 = origin.z + slope * cursor;
        let z1 = origin.z + slope * end;
        let zmin = min(z0, z1);
        let zmax = max(z0, z1);
        var corners = vec4f(0.0);
        var mm = vec2f(0.0);
        if level == 0u {
            corners = leaf_corners(cx, cy);
            mm = leaf_minmax_from_corners(corners);
        } else {
            mm = node_minmax(level, cx, cy);
        }
        node_tests += 1.0;
        var advance = -1.0;
        if zmin > mm.y + HEIGHT_PAD {
            advance = raw_exit + EPSILON;
        } else if level == 0u {
            leaf_tests += 1.0;
            let hit = solve_leaf(cx, cy, corners, cursor, end, origin.x, origin.y, origin.z, hx, hy, slope);
            if hit.x > 0.5 {
                return vec4f(1.0, hit.y / horizontal_len, node_tests, leaf_tests);
            }
            advance = raw_exit + EPSILON;
        } else {
            if MODE == 0u && zmax < mm.x - HEIGHT_PAD {
                return vec4f(1.0, cursor / horizontal_len, node_tests, leaf_tests);
            }
            level -= 1u;
            continue;
        }

        if advance >= exit {
            cursor = advance;
            break;
        }
        // Persistent quadtree ascent: move up only across parent boundaries that the exit
        // actually crossed. This avoids restarting at the root for every leaf while retaining
        // exact nested-cell containment.
        let nx = origin.x + hx * advance;
        let ny = origin.y + hy * advance;
        var child_level = level;
        var child_cx = cx;
        var child_cy = cy;
        for (var ascent = 0u; ascent < MAX_LEVEL; ascent++) {
            if child_level >= MAX_LEVEL {
                break;
            }
            let parent_level = child_level + 1u;
            let parent_size = SPACING * f32(1u << parent_level);
            let old_parent_x = child_cx >> 1u;
            let old_parent_y = child_cy >> 1u;
            let new_parent_x = cell_index(nx, parent_size, hx);
            let new_parent_y = cell_index(ny, parent_size, hy);
            level = parent_level;
            if new_parent_x == old_parent_x && new_parent_y == old_parent_y {
                break;
            }
            child_level = parent_level;
            child_cx = old_parent_x;
            child_cy = old_parent_y;
        }
        cursor = advance;
    }
    if cursor >= exit {
        return vec4f(0.0, -1.0, node_tests, leaf_tests);
    }
    // Iteration overflow is conservatively occluded and marked in the leaf counter.
    return vec4f(1.0, cursor / horizontal_len, node_tests, leaf_tests + 2000000.0);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let ray_index = id.x;
    if ray_index * 2u + 1u >= arrayLength(&rays) {
        return;
    }
    if MODE == 2u {
        results[ray_index] = vec4f(0.0, -1.0, 0.0, 0.0);
        return;
    }
    let r0 = rays[ray_index * 2u];
    let r1 = rays[ray_index * 2u + 1u];
    results[ray_index] = trace_ray(r0.xyz, r1.xyz);
}
"#;
    source
        .replace("@CELLS@", &cells.to_string())
        .replace("@MAX_LEVEL@", &max_level.to_string())
        .replace("@SPACING@", &format!("{spacing:?}"))
        .replace("@SIDE@", &format!("{side:?}"))
        .replace("@MODE@", &mode.to_string())
}
