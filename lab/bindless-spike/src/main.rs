//! Spike for F1 (docs/plan.md §4.1): does wgpu 31 bindless work on this machine?
//!
//! 1. One compute shader reads three binding arrays with per-thread (non-uniform) indices:
//!    sampled textures, samplers, and storage buffers holding runtime-sized arrays.
//! 2. The arrays are declared with a large capacity and only a prefix is bound
//!    (PARTIALLY_BOUND_BINDING_ARRAY).
//! 3. Times bind-group creation at several table sizes (wgpu bind groups are immutable, so a
//!    table change means a rebuild).
//! 4. Times the alternative for buffers: one big pool with offsets.

use std::time::Instant;

const TEXTURES: u32 = 64;
const BUFFERS: u32 = 64;
const SAMPLERS: u32 = 2;
const CAPACITY: u32 = 4096;
const THREADS: u32 = 1024;

const SHADER: &str = r#"enable wgpu_binding_array;
struct Words { data: array<u32> };

@group(0) @binding(0) var textures: binding_array<texture_2d<f32>>;
@group(0) @binding(1) var samplers: binding_array<sampler>;
@group(0) @binding(2) var<storage, read> buffers: binding_array<Words>;
@group(1) @binding(0) var<storage, read_write> out: array<vec4<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    let ti = (t * 7u) % 64u;
    let si = t % 2u;
    let bi = (t * 3u) % 64u;
    // Texel (1,1) of a 4x4 texture whose red channel encodes its index. Nearest vs linear
    // sampling at that texel centre must give the same value.
    let uv = vec2<f32>(1.5, 1.5) / 4.0;
    let c = textureSampleLevel(textures[ti], samplers[si], uv, 0.0);
    let loaded = textureLoad(textures[ti], vec2<i32>(2, 3), 0);
    let len = (bi + 1u) * 4u; // arrayLength() on a binding-array element fails in naga MSL
    let word = buffers[bi].data[t % len];
    out[t] = vec4<u32>(u32(round(c.r * 255.0)), u32(round(loaded.g * 255.0)), word, len);
}
"#;

/// Alternative for buffers: textures and samplers stay bindless; buffer data lives in one pool
/// addressed by (offset, length) records. Must work with default bounds checks.
const POOL_SHADER: &str = r#"enable wgpu_binding_array;

struct Range { offset: u32, len: u32 };

@group(0) @binding(0) var textures: binding_array<texture_2d<f32>>;
@group(0) @binding(1) var samplers: binding_array<sampler>;
@group(0) @binding(2) var<storage, read> pool: array<u32>;
@group(0) @binding(3) var<storage, read> ranges: array<Range>;
@group(1) @binding(0) var<storage, read_write> out: array<vec4<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    let ti = (t * 7u) % 64u;
    let si = t % 2u;
    let bi = (t * 3u) % 64u;
    let uv = vec2<f32>(1.5, 1.5) / 4.0;
    let c = textureSampleLevel(textures[ti], samplers[si], uv, 0.0);
    let loaded = textureLoad(textures[ti], vec2<i32>(2, 3), 0);
    let r = ranges[bi];
    let word = pool[r.offset + t % r.len];
    out[t] = vec4<u32>(u32(round(c.r * 255.0)), u32(round(loaded.g * 255.0)), word, r.len);
}
"#;

fn main() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("adapter");
    let needed = wgpu::Features::TEXTURE_BINDING_ARRAY
        | wgpu::Features::BUFFER_BINDING_ARRAY
        | wgpu::Features::STORAGE_RESOURCE_BINDING_ARRAY
        | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
        | wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY;
    assert!(adapter.features().contains(needed), "adapter lacks bindless features");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("spike"),
        required_features: needed,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .expect("device");
    let info = adapter.get_info();
    println!("{} ({:?})", info.name, info.backend);

    // Resources.
    let textures: Vec<wgpu::Texture> = (0..TEXTURES)
        .map(|i| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("t"),
                size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let mut px = Vec::new();
            for y in 0..4u8 {
                for x in 0..4u8 {
                    px.extend_from_slice(&[i as u8, x * 10 + y, 0, 255]);
                }
            }
            queue.write_texture(
                tex.as_image_copy(),
                &px,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: Some(4) },
                wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
            );
            tex
        })
        .collect();
    let views: Vec<wgpu::TextureView> = textures.iter().map(|t| t.create_view(&Default::default())).collect();
    let samplers: Vec<wgpu::Sampler> = [wgpu::FilterMode::Nearest, wgpu::FilterMode::Linear]
        .into_iter()
        .map(|f| device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: f, min_filter: f, ..Default::default() }))
        .collect();
    let buffers: Vec<wgpu::Buffer> = (0..BUFFERS)
        .map(|i| {
            // Buffer i holds (i + 1) * 4 words with value i * 1000 + k.
            let words: Vec<u32> = (0..(i + 1) * 4).map(|k| i * 1000 + k).collect();
            let b = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("b"),
                size: (words.len() * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&b, 0, bytemuck::cast_slice(&words));
            b
        })
        .collect();

    let table_layout = |capacity: u32| {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bindless"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: std::num::NonZeroU32::new(capacity),
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: std::num::NonZeroU32::new(256),
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: std::num::NonZeroU32::new(capacity),
                },
            ],
        })
    };
    let layout0 = table_layout(CAPACITY);
    let layout1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("out"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        }],
    });
    let view_refs: Vec<&wgpu::TextureView> = views.iter().collect();
    let sampler_refs: Vec<&wgpu::Sampler> = samplers.iter().collect();
    let buffer_bindings: Vec<wgpu::BufferBinding> = buffers.iter().map(|b| b.as_entire_buffer_binding()).collect();
    let group0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bindless"),
        layout: &layout0,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureViewArray(&view_refs) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::SamplerArray(&sampler_refs) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::BufferArray(&buffer_bindings) },
        ],
    });
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out"),
        size: (THREADS * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (THREADS * 16) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("out"),
        layout: &layout1,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() }],
    });
    let unchecked = std::env::var("SPIKE_BOUNDS").as_deref() == Ok("off");
    if !unchecked {
        println!("buffer-array variant: skipped; with bounds checks on, naga's MSL backend fails with \"Could not find binding_array index for buffer size\" (run with SPIKE_BOUNDS=off)");
    } else {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        // SPIKE_BOUNDS=off compiles without bounds checks (unsafe "trusted" path) to test whether
        // the storage-buffer binding array works at all on Metal.
        let desc = wgpu::ShaderModuleDescriptor { label: Some("spike"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) };
        println!("bounds checks: {}", if unchecked { "off (trusted module)" } else { "on (default)" });
        let module = if unchecked {
            let mut checks = wgpu::ShaderRuntimeChecks::checked();
            checks.bounds_checks = false;
            // SAFETY: spike only; every index the shader uses is in range by construction.
            unsafe { device.create_shader_module_trusted(desc, checks) }
        } else {
            device.create_shader_module(desc)
        };
        let info = pollster::block_on(module.get_compilation_info());
        for m in &info.messages {
            println!("shader: {:?} {} at {:?}", m.message_type, m.message, m.location);
        }
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("shader failed: {e}");
        }
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout0), Some(&layout1)], immediate_size: 0 });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("spike"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group0, &[]);
            pass.set_bind_group(1, &group1, &[]);
            pass.dispatch_workgroups(THREADS / 64, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &readback, 0, (THREADS * 16) as u64);
        queue.submit([enc.finish()]);
        readback.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = readback.get_mapped_range(..).unwrap();
        let got: &[[u32; 4]] = bytemuck::cast_slice(&data);
        let mut bad = 0;
        for t in 0..THREADS {
            let (ti, bi) = ((t * 7) % 64, (t * 3) % 64);
            let len = (bi + 1) * 4;
            let expect = [ti, 2 * 10 + 3, bi * 1000 + t % len, len];
            if got[t as usize] != expect {
                if bad < 5 {
                    println!("  thread {t}: got {:?}, expected {:?}", got[t as usize], expect);
                }
                bad += 1;
            }
        }
        println!("buffer-array variant: {} of {THREADS} threads correct (capacity {CAPACITY}, bound {TEXTURES} textures, {SAMPLERS} samplers, {BUFFERS} buffers)", THREADS - bad);
        drop(data);
        readback.unmap();
    }

    // Pool variant, default (checked) shader module.
    {
        let mut words = Vec::new();
        let mut ranges = Vec::new();
        for i in 0..BUFFERS {
            ranges.extend_from_slice(&[words.len() as u32, (i + 1) * 4]);
            words.extend((0..(i + 1) * 4).map(|k| i * 1000 + k));
        }
        use wgpu::util::DeviceExt;
        let pool = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("pool"), contents: bytemuck::cast_slice(&words), usage: wgpu::BufferUsages::STORAGE });
        let range_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("ranges"), contents: bytemuck::cast_slice(&ranges), usage: wgpu::BufferUsages::STORAGE });
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bindless+pool"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: std::num::NonZeroU32::new(CAPACITY),
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: std::num::NonZeroU32::new(256),
                },
                storage(2),
                storage(3),
            ],
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureViewArray(&view_refs) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::SamplerArray(&sampler_refs) },
                wgpu::BindGroupEntry { binding: 2, resource: pool.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: range_buf.as_entire_binding() },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("pool"), source: wgpu::ShaderSource::Wgsl(POOL_SHADER.into()) });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout), Some(&layout1)], immediate_size: 0 });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pool"), layout: Some(&pl), module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.set_bind_group(1, &group1, &[]);
            pass.dispatch_workgroups(THREADS / 64, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &readback, 0, (THREADS * 16) as u64);
        queue.submit([enc.finish()]);
        readback.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = readback.get_mapped_range(..).unwrap();
        let got: &[[u32; 4]] = bytemuck::cast_slice(&data);
        let ok = (0..THREADS).filter(|&t| {
            let (ti, bi) = ((t * 7) % 64, (t * 3) % 64);
            let len = (bi + 1) * 4;
            got[t as usize] == [ti, 23, bi * 1000 + t % len, len]
        }).count();
        println!("pool variant (bounds checks on): {ok} of {THREADS} threads correct");
        drop(data);
        readback.unmap();
    }

    // Texture-only rebuild cost (the table that would still need rebuilding with pools).
    let tex_layout = |capacity: u32| device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: std::num::NonZeroU32::new(capacity),
        }],
    });

    // Bind-group rebuild cost at several table sizes, every slot bound (worst case).
    let many_tex: Vec<wgpu::Texture> = (0..256).map(|_| device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[], texture_binding_view_dimension: None,
    })).collect();
    let many_views: Vec<wgpu::TextureView> = many_tex.iter().map(|t| t.create_view(&Default::default())).collect();
    for n in [1024u32, 4096, 16384, 65536, 262144] {
        let layout = table_layout(n);
        let vr: Vec<&wgpu::TextureView> = (0..n).map(|i| &many_views[(i % 256) as usize]).collect();
        let br: Vec<wgpu::BufferBinding> = (0..n).map(|i| buffers[(i % BUFFERS) as usize].as_entire_buffer_binding()).collect();
        let mut times = Vec::new();
        for _ in 0..5 {
            let start = Instant::now();
            let g = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureViewArray(&vr) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::SamplerArray(&sampler_refs) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::BufferArray(&br) },
                ],
            });
            times.push(start.elapsed().as_secs_f64() * 1e3);
            drop(g);
        }
        times.sort_by(f64::total_cmp);
        println!("rebuild with {n} textures + {n} buffers bound: median {:.3} ms (min {:.3}, max {:.3})", times[2], times[0], times[4]);
        let tl = tex_layout(n);
        let mut times = Vec::new();
        for _ in 0..5 {
            let start = Instant::now();
            let g = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &tl,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureViewArray(&vr) }],
            });
            times.push(start.elapsed().as_secs_f64() * 1e3);
            drop(g);
        }
        times.sort_by(f64::total_cmp);
        println!("rebuild with {n} textures only: median {:.3} ms", times[2]);
    }
    // Same with only 64 bound in a 262144-capacity layout (the partially bound common case).
    let layout = table_layout(262144);
    let start = Instant::now();
    let _g = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureViewArray(&view_refs) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::SamplerArray(&sampler_refs) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::BufferArray(&buffer_bindings) },
        ],
    });
    println!("rebuild with 64 bound in a 262144-capacity layout: {:.3} ms", start.elapsed().as_secs_f64() * 1e3);
}
