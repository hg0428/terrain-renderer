//! GPU integration tests. They need a GPU with bindless support (decision 0003 §4); only Metal on
//! an M3 Max has run them so far.

use gpu::*;

const MAGENTA: [f32; 4] = [1.0, 0.0, 1.0, 1.0];

fn device() -> Device {
    let _ = env_logger::builder().is_test(true).try_init();
    Device::new(&DeviceDesc { label: "gpu test".into(), ..Default::default() }).expect("a GPU with bindless support")
}

fn solid(device: &Device, rgba: [u8; 4]) -> Texture {
    let t = device
        .create_texture(&TextureDesc::d2("solid", 1, 1, Format::Rgba8Unorm, TextureUsage::SAMPLED | TextureUsage::COPY_DST, MemoryPool::TEXTURES))
        .unwrap();
    device.write_texture(&t, 0, &rgba).unwrap();
    t
}

/// Reads table entries back through the prelude: for each id, `tex2d_load` and
/// `tex2d_sample_level` with an out-of-range sampler id.
struct TableProbe {
    layout: BindingLayout,
    pipeline: ComputePipeline,
}

impl TableProbe {
    fn new(device: &Device) -> Self {
        let layout = device
            .create_binding_layout(&BindingLayoutDesc {
                label: "probe",
                entries: &[BindingKind::Storage { read_only: true }, BindingKind::Storage { read_only: false }],
            })
            .unwrap();
        let shader = device
            .create_shader(&ShaderDesc {
                label: "probe",
                source: "
@group(1) @binding(0) var<storage, read> ids: array<u32>;
@group(1) @binding(1) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = arrayLength(&ids);
    out[g.x] = tex2d_load(ids[g.x], vec2<i32>(0, 0), 0);
    out[n + g.x] = tex2d_sample_level(ids[g.x], 4000000000u, vec2<f32>(0.5, 0.5), 0.0);
}",
            })
            .unwrap();
        let pipeline = device
            .create_compute_pipeline(&ComputePipelineDesc { label: "probe", shader: &shader, entry: "main", sets: &[&layout], immediate_size: 0 })
            .unwrap();
        Self { layout, pipeline }
    }

    /// Runs the probe in `encoder` and returns (loaded, sampled) colours per id.
    fn run(&self, device: &Device, mut encoder: Encoder, ids: &[u32]) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
        let id_buf = device
            .create_buffer_init(&BufferDesc { label: "ids", size: 0, usage: BufferUsage::STORAGE, pool: MemoryPool::BUFFERS }, bytemuck::cast_slice(ids))
            .unwrap();
        let out_size = ids.len() as u64 * 2 * 16;
        let out = device
            .create_buffer(&BufferDesc { label: "out", size: out_size, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS })
            .unwrap();
        let set = device.create_binding_set(&self.layout, &[Binding::Buffer(&id_buf), Binding::Buffer(&out)]).unwrap();
        {
            let mut pass = encoder.compute_pass("probe", false);
            pass.set_pipeline(&self.pipeline);
            pass.set_binding_set(1, &set);
            pass.dispatch(ids.len() as u32, 1, 1);
        }
        device.submit(QueueKind::Compute, encoder);
        let bytes = device.read_buffer(&out, 0, out_size).unwrap();
        let colors: Vec<[f32; 4]> = bytemuck::cast_slice::<u8, f32>(&bytes).chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
        let (a, b) = colors.split_at(ids.len());
        (a.to_vec(), b.to_vec())
    }
}

fn close(a: [f32; 4], b: [f32; 4]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3)
}

#[test]
fn table_ids_read_their_textures_and_bad_ids_read_the_placeholder() {
    let device = device();
    let red = solid(&device, [255, 0, 0, 255]);
    let green = solid(&device, [0, 255, 0, 255]);
    let probe = TableProbe::new(&device);
    let ids = [red.id().unwrap().index(), green.id().unwrap().index(), 0, 9_999, u32::MAX];
    let (loaded, sampled) = probe.run(&device, device.encoder("probe"), &ids);
    let expected = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], MAGENTA, MAGENTA, MAGENTA];
    for (i, e) in expected.iter().enumerate() {
        assert!(close(loaded[i], *e), "load id {}: {:?}, expected {e:?}", ids[i], loaded[i]);
        assert!(close(sampled[i], *e), "sample id {}: {:?}, expected {e:?}", ids[i], sampled[i]);
    }
    assert!(device.take_errors().is_empty());
}

#[test]
fn encoders_see_the_tables_as_they_were_when_created() {
    let device = device();
    let probe = TableProbe::new(&device);
    let early = device.encoder("early");
    let blue = solid(&device, [0, 0, 255, 255]);
    let id = blue.id().unwrap().index();
    let (before, _) = probe.run(&device, early, &[id]);
    assert!(close(before[0], MAGENTA), "a texture created after the encoder reads the placeholder: {:?}", before[0]);
    let (after, _) = probe.run(&device, device.encoder("late"), &[id]);
    assert!(close(after[0], [0.0, 0.0, 1.0, 1.0]), "{:?}", after[0]);
}

#[test]
fn freed_slots_read_the_placeholder_and_are_reused_after_the_gpu_finishes() {
    let device = device();
    let probe = TableProbe::new(&device);
    let keep = solid(&device, [255, 255, 255, 255]);
    let gone = solid(&device, [0, 255, 0, 255]);
    let slot = gone.id().unwrap().index();
    // Use it, then drop it while that submission may still be in flight.
    let (seen, _) = probe.run(&device, device.encoder("use"), &[slot]);
    assert!(close(seen[0], [0.0, 1.0, 0.0, 1.0]));
    drop(gone);
    let (freed, _) = probe.run(&device, device.encoder("after free"), &[slot]);
    assert!(close(freed[0], MAGENTA), "freed slot must read the placeholder: {:?}", freed[0]);
    device.wait_idle().unwrap();
    let reused = solid(&device, [0, 0, 255, 255]);
    assert_eq!(reused.id().unwrap().index(), slot, "lowest retired slot is reused once its submissions completed");
    let stats = device.table_stats();
    assert_eq!(stats.textures_live, 2);
    assert_eq!(stats.textures_bound, 3); // placeholder + keep + reused
    drop(keep);
}

#[test]
fn pool_grows_without_losing_contents_and_reuses_freed_ranges() {
    let device = device();
    let mut pool: Pool<u32> =
        Pool::new(&device, &PoolDesc { label: "test pool", capacity: 4, extra_usage: BufferUsage::empty(), memory: MemoryPool::BUFFERS }).unwrap();
    let a = pool.alloc(4).unwrap();
    pool.write(&a, 0, &[1, 2, 3, 4]).unwrap();
    assert_eq!(pool.generation(), 0);
    let b = pool.alloc(8).unwrap();
    assert_eq!(pool.generation(), 1, "allocation past capacity replaces the buffer");
    assert!(pool.capacity() >= 12);
    assert_eq!(b.offset, 4);
    pool.write(&b, 0, &[5, 6, 7, 8, 9, 10, 11, 12]).unwrap();
    let bytes = device.read_buffer(pool.buffer(), 0, 12 * 4).unwrap();
    assert_eq!(bytemuck::cast_slice::<u8, u32>(&bytes), &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    assert!(pool.write(&a, 2, &[0, 0, 0]).is_err(), "writes are bounded by their range");
    let a_offset = a.offset;
    pool.free(a);
    let c = pool.alloc(4).unwrap();
    assert_eq!(c.offset, a_offset);
    assert_eq!(pool.used(), 12);
    assert!(device.take_errors().is_empty());
}

#[test]
fn binding_sets_are_checked_against_their_layout() {
    let device = device();
    let layout = device.create_binding_layout(&BindingLayoutDesc { label: "uniform", entries: &[BindingKind::Uniform] }).unwrap();
    let storage = device
        .create_buffer(&BufferDesc { label: "storage only", size: 64, usage: BufferUsage::STORAGE, pool: MemoryPool::BUFFERS })
        .unwrap();
    match device.create_binding_set(&layout, &[Binding::Buffer(&storage)]) {
        Err(Error::Invalid(m)) => assert!(m.contains("binding 0"), "{m}"),
        other => panic!("expected Invalid, got {:?}", other.err()),
    }
    assert!(matches!(device.create_binding_set(&layout, &[]), Err(Error::Invalid(_))));
    assert!(device.take_errors().is_empty(), "rejected before reaching wgpu");
}

#[test]
fn shader_errors_name_the_callers_line() {
    let device = device();
    let source = "fn f() -> f32 {\n    let x: u32 = 1u;\n    let y: f32 = x;\n    return y;\n}\n";
    match device.create_shader(&ShaderDesc { label: "broken", source }) {
        Err(Error::Shader { label, messages }) => {
            assert_eq!(label, "broken");
            assert!(messages.contains("line 3:"), "{messages}");
        }
        other => panic!("expected a shader error, got ok={}", other.is_ok()),
    }
}

#[test]
fn memory_budgets_refuse_creations_and_leases_release() {
    let device = device();
    device.set_budget(MemoryPool::TEXTURES, Some(10_000));
    let desc = TextureDesc::d2("big", 64, 64, Format::Rgba8Unorm, TextureUsage::SAMPLED, MemoryPool::TEXTURES);
    assert!(matches!(device.create_texture(&desc), Err(Error::OverBudget { .. })));
    device.set_budget(MemoryPool::TEXTURES, None);
    let t = device.create_texture(&desc).unwrap();
    let used = |d: &Device| d.memory_report().pool(MemoryPool::TEXTURES).bytes;
    assert_eq!(used(&device), 64 * 64 * 4);
    drop(t);
    assert_eq!(used(&device), 0);
}

#[test]
fn render_pass_samples_a_table_texture_chosen_by_immediates() {
    let device = device();
    if !device.caps().features.contains(Features::IMMEDIATES) {
        eprintln!("skipped: no IMMEDIATES");
        return;
    }
    let green = solid(&device, [0, 255, 0, 255]);
    let sampler = device.create_sampler(&SamplerDesc { label: "nearest", mag: Filter::Nearest, min: Filter::Nearest, ..Default::default() }).unwrap();
    let target = device
        .create_texture(&TextureDesc::d2("target", 8, 8, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC, MemoryPool::TARGETS))
        .unwrap();
    let shader = device
        .create_shader(&ShaderDesc {
            label: "fullscreen",
            source: "
struct Ids { tex: u32, smp: u32 };
var<immediate> ids: Ids;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs() -> @location(0) vec4<f32> {
    return tex2d_sample(ids.tex, ids.smp, vec2<f32>(0.5, 0.5));
}",
        })
        .unwrap();
    let pipeline = device
        .create_render_pipeline(&RenderPipelineDesc {
            label: "fullscreen",
            shader: &shader,
            vertex_entry: "vs",
            fragment_entry: Some("fs"),
            vertex_buffers: &[],
            targets: &[ColorTarget { format: Format::Rgba8Unorm, blend: Blend::Replace }],
            depth: None,
            primitive: Primitive { cull: Cull::None, ..Default::default() },
            sets: &[],
            immediate_size: 8,
        })
        .unwrap();
    let mut enc = device.encoder("draw");
    {
        let mut pass = enc.render_pass(&RenderPassDesc {
            label: "draw",
            color: &[ColorAttachment { view: target.view(), load: Load::Clear([0.0, 0.0, 0.0, 1.0]), store: true }],
            depth: None,
            timed: true,
        });
        pass.set_pipeline(&pipeline);
        pass.set_immediates(0, bytemuck::cast_slice(&[green.id().unwrap().index(), sampler.id().index()]));
        pass.draw(0..3, 0..1);
    }
    device.submit(QueueKind::Graphics, enc);
    let pixels = device.read_texture_rgba8(&target).unwrap();
    assert_eq!(pixels.len(), 8 * 8 * 4);
    assert!(pixels.chunks(4).all(|p| p == [0, 255, 0, 255]), "first pixel {:?}", &pixels[..4]);
    assert!(device.take_errors().is_empty());
    let (submitted, completed) = device.submission_counts();
    assert_eq!(submitted, completed, "readback waited for everything");
    let timers = device.timer_status();
    if device.caps().adapter.backend == Backend::Metal {
        assert!(timers.submissions && !timers.passes && timers.note.contains("Metal"));
    }
}

/// wgpu's error scopes are per thread (wgpu-core `ErrorSink::scopes` is keyed by thread id), so
/// a failed creation on one thread must not be reported to, or hidden from, another.
#[test]
fn creation_errors_stay_on_the_thread_that_caused_them() {
    let device = device();
    let threads: Vec<_> = (0..8)
        .map(|t| {
            let device = device.clone();
            std::thread::spawn(move || {
                let mut results = Vec::new();
                for _ in 0..40 {
                    let format = if t == 3 { Format::Depth32Float } else { Format::Rgba8Unorm };
                    // Depth formats can't be storage textures: invalid on thread 3 only.
                    let usage = if t == 3 { TextureUsage::STORAGE } else { TextureUsage::SAMPLED };
                    results.push(device.create_texture(&TextureDesc::d2("threaded", 4, 4, format, usage, MemoryPool::TEXTURES)).is_ok());
                }
                (t, results)
            })
        })
        .collect();
    for handle in threads {
        let (t, results) = handle.join().unwrap();
        if t == 3 {
            assert!(results.iter().all(|ok| !ok), "every invalid creation fails on its own thread");
        } else {
            assert!(results.iter().all(|ok| *ok), "thread {t} saw a failure that wasn't its own");
        }
    }
    assert!(device.take_errors().is_empty(), "captured errors never leak to the uncaptured handler");
    assert_eq!(device.table_stats().textures_live, 0, "failed and dropped textures hold no slots");
}

#[test]
fn device_creation_leaves_no_uncaptured_errors() {
    let device = device();
    device.wait_idle().unwrap();
    assert!(device.take_errors().is_empty());
    assert!(device.lost().is_none());
}

/// Submission times come back without waiting on them, belong to the right submission, and
/// fit inside the wall-clock time around a blocking wait.
#[test]
fn submission_times_come_back_and_fit_the_wall_clock() {
    let device = device();
    if !device.timer_status().submissions {
        eprintln!("SKIPPED: no submission timing on this device ({})", device.timer_status().note);
        return;
    }
    let out = device
        .create_buffer(&BufferDesc { label: "out", size: 1 << 22, usage: BufferUsage::STORAGE, pool: MemoryPool::BUFFERS })
        .unwrap();
    let layout = device.create_binding_layout(&BindingLayoutDesc { label: "out", entries: &[BindingKind::Storage { read_only: false }] }).unwrap();
    let set = device.create_binding_set(&layout, &[Binding::Buffer(&out)]).unwrap();
    let shader = device
        .create_shader(&ShaderDesc {
            label: "busy",
            source: "@group(1) @binding(0) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    var x = f32(g.x) * 1e-6;
    for (var i = 0u; i < 2000u; i++) { x = fract(x * 1.0001 + 0.37) * 1.3; }
    out[g.x] = x;
}",
        })
        .unwrap();
    let pipeline = device
        .create_compute_pipeline(&ComputePipelineDesc { label: "busy", shader: &shader, entry: "main", sets: &[&layout], immediate_size: 0 })
        .unwrap();
    let mut numbers = Vec::new();
    let start = std::time::Instant::now();
    for k in 0..3 {
        let mut enc = device.encoder(&format!("busy {k}"));
        {
            let mut pass = enc.compute_pass("busy", true);
            pass.set_pipeline(&pipeline);
            pass.set_binding_set(1, &set);
            pass.dispatch(4096, 1, 1);
        }
        numbers.push(device.submit(QueueKind::Compute, enc).number);
    }
    device.wait_idle().unwrap();
    let wall_ms = start.elapsed().as_secs_f64() * 1e3;
    let times: Vec<SubmissionTime> = numbers.iter().map(|&n| device.submission_time(n).expect("time came back")).collect();
    let total: f64 = times.iter().map(|t| t.gpu_ms).sum();
    eprintln!("3 submissions: {:?} ms GPU, {wall_ms:.3} ms wall", times.iter().map(|t| t.gpu_ms).collect::<Vec<_>>());
    for (k, t) in times.iter().enumerate() {
        assert_eq!(t.label.as_str(), format!("busy {k}"));
        assert!(t.gpu_ms > 0.0);
    }
    assert!(total <= wall_ms, "GPU time {total} ms exceeds the wall-clock time {wall_ms} ms");
    assert_eq!(device.latest_submission_time().unwrap().number, *numbers.last().unwrap());
    assert!(device.take_errors().is_empty());
}

/// After the device is lost (here: destroyed), nothing panics: creation fails with
/// `DeviceLost`, recording and submitting are harmless, and waiting reports the loss.
#[test]
fn a_lost_device_fails_with_values_not_panics() {
    let device = device();
    let buffer = device.create_buffer(&BufferDesc { label: "before", size: 256, usage: BufferUsage::STORAGE | BufferUsage::COPY_DST, pool: MemoryPool::BUFFERS }).unwrap();
    device.destroy();
    let reason = device.lost().expect("device reports itself lost");
    eprintln!("lost: {reason}");
    let created = device.create_buffer(&BufferDesc { label: "after", size: 256, usage: BufferUsage::STORAGE, pool: MemoryPool::BUFFERS });
    assert!(matches!(created, Err(Error::DeviceLost(_))), "{:?}", created.err());
    let texture = device.create_texture(&TextureDesc::d2("after", 4, 4, Format::Rgba8Unorm, TextureUsage::SAMPLED, MemoryPool::TEXTURES));
    assert!(matches!(texture, Err(Error::DeviceLost(_))), "{:?}", texture.err());
    device.write_buffer(&buffer, 0, &[0u8; 16]);
    let mut enc = device.encoder("after loss");
    assert!(matches!(enc.upload(&buffer, 0, &[1u8; 16]), Err(Error::DeviceLost(_))));
    let sub = device.submit(QueueKind::Graphics, enc);
    assert!(matches!(device.wait(&sub), Err(Error::DeviceLost(_)) | Ok(())));
    assert!(matches!(device.read_buffer(&buffer, 0, 16), Err(Error::DeviceLost(_))));
    let _ = device.take_errors();
}

/// Staging memory is counted in the STAGING pool, reused once the GPU is done with it (so
/// repeated uploads don't grow it), bounded by a budget, and released by `trim_staging`.
#[test]
fn staging_is_counted_reused_budgeted_and_trimmed() {
    let device = device();
    let dst = device.create_buffer(&BufferDesc { label: "dst", size: 4 << 20, usage: BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    let staging = |d: &Device| d.memory_report().pools.iter().find(|(p, _)| *p == "staging").map(|(_, u)| u.bytes).unwrap_or(0);
    let data: Vec<u8> = (0..(3u32 << 20)).map(|i| (i * 7) as u8).collect();
    let mut after_first = 0;
    for round in 0..6 {
        let mut enc = device.encoder("upload");
        for k in 0..3 {
            enc.upload(&dst, k << 20, &data[(k as usize) << 20..((k as usize) + 1) << 20]).unwrap();
        }
        let sub = device.submit(QueueKind::Transfer, enc);
        device.wait(&sub).unwrap();
        if round == 0 {
            after_first = staging(&device);
        }
    }
    assert!(after_first >= 3 << 20, "staging counted: {after_first}");
    assert_eq!(staging(&device), after_first, "steady state reuses chunks instead of creating more");
    assert_eq!(device.read_buffer(&dst, 0, 3 << 20).unwrap(), data, "contents arrived");
    // An encoder dropped without submitting gives its chunks back: still counted, reused next.
    let mut enc = device.encoder("abandoned");
    for k in 0..3 {
        enc.upload(&dst, k << 20, &data[..1 << 20]).unwrap();
    }
    drop(enc);
    assert_eq!(staging(&device), after_first, "abandoned chunks kept, not destroyed");
    let mut enc = device.encoder("after abandon");
    for k in 0..3 {
        enc.upload(&dst, k << 20, &data[(k as usize) << 20..((k as usize) + 1) << 20]).unwrap();
    }
    device.wait(&device.submit(QueueKind::Transfer, enc)).unwrap();
    assert_eq!(staging(&device), after_first, "and reused");
    assert_eq!(device.read_buffer(&dst, 0, 3 << 20).unwrap(), data);
    // A budget stops growth: an upload needing a new chunk fails with OverBudget.
    device.set_budget(MemoryPool::STAGING, Some(after_first));
    let mut enc = device.encoder("over");
    for k in 0..3 {
        enc.upload(&dst, k << 20, &data[..1 << 20]).unwrap(); // reuses the existing chunks
    }
    let err = enc.upload(&dst, 3 << 20, &data[..1 << 20]);
    assert!(matches!(err, Err(Error::OverBudget { .. })), "{:?}", err.err());
    device.wait(&device.submit(QueueKind::Transfer, enc)).unwrap();
    device.set_budget(MemoryPool::STAGING, None);
    device.wait_idle().unwrap();
    let released = device.trim_staging(0);
    assert_eq!(released, after_first);
    assert_eq!(staging(&device), 0);
    assert!(device.take_errors().is_empty());
}

fn pool_bytes(device: &Device, pool: &str) -> u64 {
    device.memory_report().pools.iter().find(|(p, _)| *p == pool).map(|(_, u)| u.bytes).unwrap_or(0)
}

/// Misuse that wgpu would panic on, or that would corrupt `gpu`'s state, is refused and
/// reported instead (philosophy §8).
#[test]
fn misuse_is_refused_and_reported_not_panicked_on() {
    let device = device();
    // A range freed into the wrong pool.
    let desc = PoolDesc { label: "a", capacity: 8, extra_usage: BufferUsage::empty(), memory: MemoryPool::BUFFERS };
    let mut a: Pool<u32> = Pool::new(&device, &desc).unwrap();
    let mut b: Pool<u32> = Pool::new(&device, &PoolDesc { label: "b", ..desc }).unwrap();
    let range = a.alloc(4).unwrap();
    b.free(range);
    assert_eq!((a.used(), b.used()), (4, 0), "nothing was freed");
    let errors = device.take_errors();
    assert!(errors.iter().any(|e| e.contains("another pool")), "{errors:?}");

    // Mips past the texture's levels.
    let tex = device
        .create_texture(&TextureDesc::d2("one mip", 4, 4, Format::Rgba8Unorm, TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC, MemoryPool::TEXTURES))
        .unwrap();
    assert!(matches!(device.write_texture(&tex, 1, &[0; 16]), Err(Error::Invalid(_))));
    assert!(matches!(device.write_texture(&tex, 40, &[0; 4]), Err(Error::Invalid(_))));
    let dst = device.create_buffer(&BufferDesc { label: "dst", size: 4096, usage: BufferUsage::COPY_DST, pool: MemoryPool::STAGING }).unwrap();
    let mut enc = device.encoder("mips");
    assert!(matches!(enc.copy_texture_to_buffer(&tex, 33, &dst), Err(Error::Invalid(_))));

    // A vertex or index buffer offset past the end.
    let target = device.create_texture(&TextureDesc::d2("rt", 4, 4, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET, MemoryPool::TARGETS)).unwrap();
    let vb = device.create_buffer(&BufferDesc { label: "vb", size: 64, usage: BufferUsage::VERTEX | BufferUsage::INDEX, pool: MemoryPool::BUFFERS }).unwrap();
    {
        let mut pass = enc.render_pass(&RenderPassDesc {
            label: "offsets",
            color: &[ColorAttachment { view: target.view(), load: Load::Clear([0.0; 4]), store: true }],
            depth: None,
            timed: false,
        });
        pass.set_vertex_buffer(0, &vb, 65);
        pass.set_index_buffer(&vb, 1 << 40, IndexFormat::U32);
        pass.set_vertex_buffer(0, &vb, 64); // the end itself is a valid, empty slice
    }
    device.wait(&device.submit(QueueKind::Graphics, enc)).unwrap();
    let errors = device.take_errors();
    assert_eq!(errors.iter().filter(|e| e.contains("past the end")).count(), 2, "{errors:?}");

    // An empty initial content still makes a 4-byte buffer, and says so.
    let empty = device.create_buffer_init(&BufferDesc { label: "empty", size: 0, usage: BufferUsage::STORAGE, pool: MemoryPool::BUFFERS }, &[]).unwrap();
    assert_eq!(empty.size(), 4);
}

/// A view keeps its texture's memory accounted and its table slot taken until the last handle
/// goes, because that is when the GPU memory is actually released.
#[test]
fn views_keep_their_texture_accounted_until_the_last_handle_drops() {
    let device = device();
    let before = pool_bytes(&device, "textures");
    let live_before = device.table_stats().textures_live;
    let tex = solid(&device, [1, 2, 3, 4]);
    let view = tex.view().clone();
    let bytes = pool_bytes(&device, "textures") - before;
    assert!(bytes > 0);
    drop(tex);
    assert_eq!(pool_bytes(&device, "textures") - before, bytes, "the view still holds the memory");
    assert_eq!(device.table_stats().textures_live, live_before + 1, "and the table slot");
    drop(view);
    assert_eq!(pool_bytes(&device, "textures"), before);
    assert_eq!(device.table_stats().textures_live, live_before);
}
