//! GPU tests of the render graph (decision 0006). Run on Metal (M3 Max) so far.

use gpu::*;
use graph::*;
use std::result::Result;

const N: u32 = 4;

fn device() -> Device {
    let _ = env_logger::builder().is_test(true).try_init();
    Device::new(&DeviceDesc { label: "graph test".into(), ..Default::default() }).expect("a GPU with bindless support")
}

/// A fullscreen triangle that outputs `textureLoad(src) + add` at each pixel.
struct Copy {
    layout: BindingLayout,
    pipeline: RenderPipeline,
}

impl Copy {
    fn new(device: &Device, add: f32) -> Self {
        let layout = device
            .create_binding_layout(&BindingLayoutDesc {
                label: "copy",
                entries: &[BindingKind::Texture { sample: SampleKind::Float { filterable: true }, dimension: TextureDimension::D2 }],
            })
            .unwrap();
        let source = format!(
            "
@group(1) @binding(0) var src: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {{
    let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}}
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {{
    return textureLoad(src, vec2i(p.xy), 0) + vec4f({add:?}, 0.0, 0.0, 0.0);
}}"
        );
        let shader = device.create_shader(&ShaderDesc { label: "copy", source: &source }).unwrap();
        let pipeline = device
            .create_render_pipeline(&RenderPipelineDesc {
                label: "copy",
                shader: &shader,
                vertex_entry: "vs",
                fragment_entry: Some("fs"),
                vertex_buffers: &[],
                targets: &[ColorTarget { format: Format::Rgba8Unorm, blend: Blend::Replace }],
                depth: None,
                primitive: Primitive { cull: Cull::None, ..Default::default() },
                sets: &[&layout],
                immediate_size: 0,
            })
            .unwrap();
        Copy { layout, pipeline }
    }

    fn draw(&self, device: &Device, ctx: &mut PassContext, src: TextureRes) -> std::result::Result<(), PassError> {
        let view = ctx.texture(src)?.view();
        let set = device.create_binding_set(&self.layout, &[Binding::Texture(view)]).map_err(|e| e.to_string())?;
        let rp = ctx.render()?;
        rp.set_pipeline(&self.pipeline);
        rp.set_binding_set(1, &set);
        rp.draw(0..3, 0..1);
        Ok(())
    }
}

type Job<'a> = Box<dyn Fn(&mut PassContext) -> std::result::Result<(), PassError> + Sync + 'a>;

/// Runs pass `PassOwner(_, i)` with the `i`th job.
struct Jobs<'a>(Vec<Job<'a>>);

impl PassRunner for Jobs<'_> {
    fn run(&self, owner: PassOwner, ctx: &mut PassContext) -> std::result::Result<(), PassError> {
        (self.0[owner.1 as usize])(ctx)
    }
}

fn nothing<'a>() -> Job<'a> {
    Box::new(|_| Ok(()))
}

fn target(device: &Device) -> Texture {
    device
        .create_texture(&TextureDesc::d2(
            "target",
            N,
            N,
            Format::Rgba8Unorm,
            TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC | TextureUsage::SAMPLED,
            MemoryPool::TEXTURES,
        ))
        .unwrap()
}

fn info(label: &'static str) -> TextureInfo {
    TextureInfo::d2(label, N, N, Format::Rgba8Unorm)
}

fn first_pixel(device: &Device, t: &Texture) -> [u8; 4] {
    let px = device.read_texture_rgba8(t).unwrap();
    assert!(px.as_chunks::<4>().0.iter().all(|p| *p == px.as_chunks::<4>().0[0]), "uniform image");
    px.as_chunks::<4>().0[0]
}

#[test]
fn clears_flow_through_passes_unused_passes_are_culled_and_steady_frames_reuse_everything() {
    let device = device();
    let copy = Copy::new(&device, 0.0);
    let out = target(&device);
    let mut graph = Graph::new(&device, GraphDesc::default());
    for frame in 1..=3 {
        let mut fg = graph.begin();
        let a = fg.create_texture(info("a"));
        let unused = fg.create_texture(info("unused"));
        let o = fg.import_texture(&out, Import::TARGET);
        fg.render_pass("clear a", PassOwner(0, 0)).color(a, Attach::Clear([1.0, 0.0, 0.0, 1.0])).finish().unwrap();
        fg.render_pass("nobody reads this", PassOwner(0, 1)).color(unused, Attach::Clear([0.0, 1.0, 0.0, 1.0])).finish().unwrap();
        fg.render_pass("a to out", PassOwner(0, 2)).sample(a).color(o, Attach::Keep).finish().unwrap();
        let jobs = Jobs(vec![nothing(), Box::new(|_| panic!("culled pass ran")), Box::new(|ctx| copy.draw(&device, ctx, a))]);
        let (sub, stats) = fg.execute(&jobs).unwrap();
        device.wait(&sub.unwrap()).unwrap();
        assert_eq!(first_pixel(&device, &out), [255, 0, 0, 255]);
        assert_eq!((stats.passes, stats.culled, stats.submissions), (3, 1, 1));
        if frame == 1 {
            assert!(!stats.cached);
            assert_eq!(stats.created, 1, "only `a`: the culled pass's texture is never created");
            // `a` is cleared, stored for the next pass, and dead after it; `out` keeps nothing
            // (a target import) but is stored (it leaves the frame).
            assert_eq!(graph.plan(), "clear a run color0:clear/store\nnobody reads this culled\na to out run color0:clear/store\n");
        } else {
            assert!(stats.cached, "same structure, compiled form reused");
            assert_eq!(stats.created, 0);
        }
    }
    assert!(device.take_errors().is_empty());
}

#[test]
fn keep_loads_only_when_there_is_something_to_keep_and_last_uses_are_discarded() {
    let device = device();
    let out = target(&device);
    let mut graph = Graph::new(&device, GraphDesc::default());
    let mut fg = graph.begin();
    let depth = fg.create_texture(TextureInfo::d2("depth", N, N, Format::Depth32Float));
    let color = fg.create_texture(info("color"));
    let o = fg.import_texture(&out, Import::READ_WRITE);
    // First use of `color` with Keep: nothing to keep, so it clears to zero.
    fg.render_pass("prepass", PassOwner(0, 0)).depth(depth, Attach::Clear(0.0)).color(color, Attach::Keep).finish().unwrap();
    // Depth's last use: discarded. The read-write import keeps its contents: load.
    fg.render_pass("main", PassOwner(0, 1)).depth(depth, Attach::Keep).color(color, Attach::Keep).color(o, Attach::Keep).finish().unwrap();
    let (sub, _) = fg.execute(&Jobs(vec![nothing(), nothing()])).unwrap();
    device.wait(&sub.unwrap()).unwrap();
    assert_eq!(
        graph.plan(),
        "prepass run color0:clear/store depth:clear/store\nmain run color0:load/discard color1:load/store depth:load/discard\n"
    );
    assert!(device.take_errors().is_empty());
}

#[test]
fn transients_with_disjoint_lifetimes_share_memory() {
    let device = device();
    let copy = Copy::new(&device, 0.0);
    let add = Copy::new(&device, 0.25);
    let out = target(&device);
    let mut graph = Graph::new(&device, GraphDesc::default());
    let mut fg = graph.begin();
    let t1 = fg.create_texture(info("t1"));
    let mid = fg.create_texture(info("mid"));
    let t2 = fg.create_texture(info("t2"));
    let o = fg.import_texture(&out, Import::TARGET);
    fg.render_pass("fill t1", PassOwner(0, 0)).color(t1, Attach::Clear([0.25, 0.0, 0.0, 1.0])).finish().unwrap();
    fg.render_pass("t1 to mid", PassOwner(0, 1)).sample(t1).color(mid, Attach::Clear([0.0; 4])).finish().unwrap();
    fg.render_pass("mid+ to t2", PassOwner(0, 2)).sample(mid).color(t2, Attach::Clear([0.0; 4])).finish().unwrap();
    fg.render_pass("t2 to out", PassOwner(0, 3)).sample(t2).color(o, Attach::Clear([0.0; 4])).finish().unwrap();
    let jobs = Jobs(vec![
        nothing(),
        Box::new(|ctx| copy.draw(&device, ctx, t1)),
        Box::new(|ctx| add.draw(&device, ctx, mid)),
        Box::new(|ctx| copy.draw(&device, ctx, t2)),
    ]);
    let (sub, stats) = fg.execute(&jobs).unwrap();
    device.wait(&sub.unwrap()).unwrap();
    // t1 dies after pass 1 and t2 is born in pass 2: one texture serves both.
    assert_eq!(stats.created, 2, "t1 and t2 alias; mid needs its own");
    let px = first_pixel(&device, &out);
    assert!((px[0] as i32 - 128).abs() <= 1, "0.25 + 0.25 = 0.5, got {px:?}");
    assert!(device.take_errors().is_empty());
}

#[test]
fn history_ping_pongs_and_reports_validity() {
    let device = device();
    let inc = Copy::new(&device, 1.0 / 255.0);
    let copy = Copy::new(&device, 0.0);
    let out = target(&device);
    let mut graph = Graph::new(&device, GraphDesc::default());
    let key = PersistentKey("counter");
    let (device, inc, copy) = (&device, &inc, &copy);
    let run = |graph: &mut Graph| -> (bool, u8) {
        let mut fg = graph.begin();
        let h = fg.history_texture(key, Scope::View(0), info("counter").with_usage(TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED));
        let o = fg.import_texture(&out, Import::TARGET);
        let valid = h.prev_valid;
        if valid {
            fg.render_pass("increment", PassOwner(0, 0)).sample(h.prev).color(h.next, Attach::Clear([0.0; 4])).finish().unwrap();
        } else {
            fg.render_pass("start", PassOwner(0, 0)).color(h.next, Attach::Clear([10.0 / 255.0, 0.0, 0.0, 1.0])).finish().unwrap();
        }
        fg.render_pass("show", PassOwner(0, 1)).sample(h.next).color(o, Attach::Clear([0.0; 4])).finish().unwrap();
        let jobs = Jobs(vec![
            Box::new(move |ctx| if valid { inc.draw(device, ctx, h.prev) } else { Ok(()) }),
            Box::new(move |ctx| copy.draw(device, ctx, h.next)),
        ]);
        let (sub, _) = fg.execute(&jobs).unwrap();
        device.wait(&sub.unwrap()).unwrap();
        (valid, first_pixel(device, &out)[0])
    };
    assert_eq!(run(&mut graph), (false, 10));
    assert_eq!(run(&mut graph), (true, 11));
    assert_eq!(run(&mut graph), (true, 12));
    // A disabled feature used to resurrect history from two frames ago (R3).
    graph.begin().execute(&Jobs(vec![])).unwrap();
    assert_eq!(run(&mut graph), (false, 10), "the writer was absent");
    assert_eq!(run(&mut graph), (true, 11));
    {
        let mut abandoned = graph.begin();
        abandoned.history_texture(key, Scope::View(0), info("counter").with_usage(TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED));
    }
    assert_eq!(run(&mut graph), (false, 10), "declaring a writer is insufficient");
    assert_eq!(run(&mut graph), (true, 11));
    graph.reset_history(key, Scope::View(0));
    assert_eq!(run(&mut graph), (false, 10), "a reset invalidates prev");
    assert_eq!(run(&mut graph), (true, 11));
    graph.invalidate_view(1);
    assert_eq!(run(&mut graph), (true, 12), "another view's invalidation leaves this one alone");
    graph.invalidate_view(0);
    assert_eq!(run(&mut graph), (false, 10), "invalidating the view invalidates its history");
    assert_eq!(run(&mut graph), (true, 11));
    let before = graph.memory().1;
    graph.release_view(0);
    assert!(graph.memory().1 < before, "releasing the view frees its history");
    assert_eq!(run(&mut graph), (false, 10), "a released view starts again");
    assert!(device.take_errors().is_empty());
}

#[test]
fn malformed_frames_are_errors_and_submit_nothing() {
    let device = device();
    let out = target(&device);
    let input = target(&device);
    let mut graph = Graph::new(&device, GraphDesc::default());
    let (before, _) = device.submission_counts();

    let mut fg = graph.begin();
    let i = fg.import_texture(&input, Import::READ);
    fg.render_pass("writes an input", PassOwner(0, 0)).color(i, Attach::Clear([0.0; 4])).finish().unwrap();
    assert!(matches!(fg.execute(&Jobs(vec![nothing()])), Err(GraphError::Invalid(_))));

    let mut fg = graph.begin();
    let t = fg.create_texture(info("never written"));
    let o = fg.import_texture(&out, Import::TARGET);
    fg.render_pass("reads garbage", PassOwner(0, 0)).sample(t).color(o, Attach::Clear([0.0; 4])).finish().unwrap();
    assert!(matches!(fg.execute(&Jobs(vec![nothing()])), Err(GraphError::Invalid(_))));

    let mut fg = graph.begin();
    let small = fg.create_texture(TextureInfo::d2("small", 2, 2, Format::Rgba8Unorm));
    let o = fg.import_texture(&out, Import::TARGET);
    fg.render_pass("mismatched", PassOwner(0, 0)).color(small, Attach::Clear([0.0; 4])).color(o, Attach::Clear([0.0; 4])).finish().unwrap();
    assert!(matches!(fg.execute(&Jobs(vec![nothing()])), Err(GraphError::Invalid(_))));

    let mut fg = graph.begin();
    assert!(fg.render_pass("no attachments", PassOwner(0, 0)).finish().is_err());
    let t = fg.create_texture(info("t"));
    assert!(fg.compute_pass("colour in compute", PassOwner(0, 0)).color(t, Attach::Keep).finish().is_err());
    drop(fg); // abandoned without executing: nothing runs

    // A runner touching a resource its pass didn't declare fails the frame, naming the pass.
    let mut fg = graph.begin();
    let a = fg.create_texture(info("a"));
    let undeclared = fg.create_texture(info("b"));
    let o = fg.import_texture(&out, Import::TARGET);
    fg.render_pass("a", PassOwner(0, 0)).color(a, Attach::Clear([0.0; 4])).finish().unwrap();
    fg.render_pass("b", PassOwner(0, 1)).color(undeclared, Attach::Clear([0.0; 4])).finish().unwrap();
    fg.render_pass("sneaky", PassOwner(0, 2)).sample(a).color(o, Attach::Clear([0.0; 4])).finish().unwrap();
    let jobs = Jobs(vec![nothing(), nothing(), Box::new(move |ctx| ctx.texture(undeclared).map(|_| ()).map_err(Into::into))]);
    assert!(matches!(fg.execute(&jobs), Err(GraphError::Pass { pass: "sneaky", .. })));

    // Nothing above was submitted, and the graph still works.
    assert_eq!(device.submission_counts().0, before);
    let mut fg = graph.begin();
    let o = fg.import_texture(&out, Import::TARGET);
    fg.render_pass("fine", PassOwner(0, 0)).color(o, Attach::Clear([0.0, 0.0, 1.0, 1.0])).finish().unwrap();
    let (sub, _) = fg.execute(&Jobs(vec![nothing()])).unwrap();
    device.wait(&sub.unwrap()).unwrap();
    assert_eq!(first_pixel(&device, &out), [0, 0, 255, 255]);
}

#[test]
fn profiling_submits_each_pass_alone_and_reports_its_time() {
    let device = device();
    let copy = Copy::new(&device, 0.0);
    let out = target(&device);
    let mut graph = Graph::new(&device, GraphDesc { profiling: true, ..Default::default() });
    let mut last = None;
    for _ in 0..3 {
        let mut fg = graph.begin();
        let a = fg.create_texture(info("a"));
        let o = fg.import_texture(&out, Import::TARGET);
        fg.render_pass("clear a", PassOwner(0, 0)).color(a, Attach::Clear([0.0, 1.0, 0.0, 1.0])).finish().unwrap();
        fg.render_pass("a to out", PassOwner(0, 1)).sample(a).color(o, Attach::Keep).finish().unwrap();
        let (sub, stats) = fg.execute(&Jobs(vec![nothing(), Box::new(|ctx| copy.draw(&device, ctx, a))])).unwrap();
        assert_eq!(stats.submissions, 2);
        last = sub;
    }
    device.wait(&last.unwrap()).unwrap();
    assert_eq!(first_pixel(&device, &out), [0, 255, 0, 255]);
    let mut times = Vec::new();
    graph.pass_times(&mut times);
    if device.timer_status().submissions {
        assert_eq!(times.len(), 6, "{times:?}");
        assert!(times.iter().all(|t| t.gpu_ms >= 0.0 && t.gpu_ms < 1000.0));
        assert_eq!(times.iter().map(|t| t.name).collect::<Vec<_>>(), ["clear a", "a to out"].repeat(3));
        println!("profiled pass times: {:?}", times.iter().map(|t| (t.name, t.gpu_ms)).collect::<Vec<_>>());
    } else {
        println!("no per-submission timing on this device ({}): times not checked", device.timer_status().note);
    }
    assert!(device.take_errors().is_empty());
}

#[test]
fn unused_transients_are_released_after_the_set_number_of_frames() {
    let device = device();
    let out = target(&device);
    let mut graph = Graph::new(&device, GraphDesc { transient_release_frames: 2, ..Default::default() });
    let frame = |graph: &mut Graph, with_extra: bool| {
        let mut fg = graph.begin();
        let o = fg.import_texture(&out, Import::TARGET);
        if with_extra {
            let big = fg.create_texture(TextureInfo::d2("big", 256, 256, Format::Rgba8Unorm).with_usage(TextureUsage::COPY_SRC));
            fg.render_pass("big", PassOwner(0, 0)).color(big, Attach::Clear([0.0; 4])).side_effects().finish().unwrap();
        }
        fg.render_pass("out", PassOwner(0, 1)).color(o, Attach::Clear([0.0; 4])).finish().unwrap();
        let (sub, _) = fg.execute(&Jobs(vec![nothing(), nothing()])).unwrap();
        device.wait(&sub.unwrap()).unwrap();
        graph.memory().0
    };
    let with = frame(&mut graph, true);
    assert_eq!(with, 256 * 256 * 4);
    assert_eq!(frame(&mut graph, false), with, "kept for a frame");
    assert_eq!(frame(&mut graph, false), with, "and a second");
    assert_eq!(frame(&mut graph, false), 0, "released after two unused frames");
}

#[test]
fn cached_frames_use_this_frames_clear_values() {
    let device = device();
    let out = target(&device);
    let mut graph = Graph::new(&device, GraphDesc::default());
    for (i, rgba) in [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]].into_iter().enumerate() {
        let mut fg = graph.begin();
        let o = fg.import_texture(&out, Import::TARGET);
        fg.render_pass("sky", PassOwner(0, 0)).color(o, Attach::Clear(rgba)).finish().unwrap();
        let (sub, stats) = fg.execute(&Jobs(vec![nothing()])).unwrap();
        assert_eq!(stats.cached, i > 0);
        device.wait(&sub.unwrap()).unwrap();
        let px = first_pixel(&device, &out);
        assert_eq!(px, rgba.map(|c| (c * 255.0) as u8), "frame {i}");
    }
}

#[test]
fn a_failing_pass_submits_nothing_in_profiling_mode_either() {
    let device = device();
    let out = target(&device);
    let mut graph = Graph::new(&device, GraphDesc { profiling: true, ..Default::default() });
    let (before, _) = device.submission_counts();
    let mut fg = graph.begin();
    let a = fg.create_texture(info("a"));
    let o = fg.import_texture(&out, Import::TARGET);
    fg.render_pass("fine", PassOwner(0, 0)).color(a, Attach::Clear([0.0; 4])).finish().unwrap();
    fg.render_pass("fails", PassOwner(0, 1)).sample(a).color(o, Attach::Clear([0.0; 4])).finish().unwrap();
    let jobs = Jobs(vec![nothing(), Box::new(|_| Err("deliberate".into()))]);
    assert!(matches!(fg.execute(&jobs), Err(GraphError::Pass { pass: "fails", .. })));
    assert_eq!(device.submission_counts().0, before, "the first pass's encoder was not submitted");
    let mut times = Vec::new();
    graph.pass_times(&mut times);
    assert!(times.is_empty());
}

#[test]
fn persistent_resources_report_validity_and_require_declared_usages() {
    let device = device();
    let mut graph = Graph::new(&device, GraphDesc::default());
    let key = PersistentKey("exposure");
    let full = info("exposure").with_usage(TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED);
    let frame = |graph: &mut Graph, info: TextureInfo, write: bool| -> Result<bool, GraphError> {
        let mut fg = graph.begin();
        let p = fg.persistent_texture(key, Scope::Shared(7), info);
        if write {
            fg.render_pass("write", PassOwner(0, 0)).color(p.res, Attach::Clear([0.5; 4])).finish().unwrap();
        }
        let (sub, _) = fg.execute(&Jobs(vec![nothing()]))?;
        if let Some(sub) = sub {
            device.wait(&sub).unwrap();
        }
        Ok(p.valid)
    };
    assert!(!frame(&mut graph, full, true).unwrap(), "first use: nothing written yet");
    assert!(frame(&mut graph, full, true).unwrap(), "written last frame");
    assert!(frame(&mut graph, full, false).unwrap(), "kept even in a frame that doesn't write it");
    let bigger = TextureInfo { width: 8, ..full };
    assert!(!frame(&mut graph, bigger, true).unwrap(), "a new description drops the contents");
    assert!(frame(&mut graph, bigger, true).unwrap());
    // An access the description doesn't list is an error, not a silent recreation.
    assert!(matches!(frame(&mut graph, info("exposure"), true), Err(GraphError::Invalid(_))));
    assert!(device.take_errors().is_empty());
}

#[test]
fn passes_find_their_frame_resources_on_the_blackboard() {
    #[derive(Clone, Copy)]
    struct Mine {
        src: TextureRes,
    }
    struct Feature<'a> {
        device: &'a Device,
        copy: Copy,
    }
    impl PassRunner for Feature<'_> {
        fn run(&self, owner: PassOwner, ctx: &mut PassContext) -> std::result::Result<(), PassError> {
            match owner.1 {
                0 => Ok(()),
                _ => {
                    let mine: Mine = ctx.board().get().ok_or("Mine was not on the board")?;
                    self.copy.draw(self.device, ctx, mine.src)
                }
            }
        }
    }
    let device = device();
    let out = target(&device);
    let feature = Feature { device: &device, copy: Copy::new(&device, 0.0) };
    let mut graph = Graph::new(&device, GraphDesc::default());
    let mut fg = graph.begin();
    let a = fg.create_texture(info("a"));
    let o = fg.import_texture(&out, Import::TARGET);
    fg.blackboard().insert(Mine { src: a });
    fg.render_pass("fill", PassOwner(0, 0)).color(a, Attach::Clear([1.0, 1.0, 0.0, 1.0])).finish().unwrap();
    fg.render_pass("show", PassOwner(0, 1)).sample(a).color(o, Attach::Clear([0.0; 4])).finish().unwrap();
    let (sub, _) = fg.execute(&feature).unwrap();
    device.wait(&sub.unwrap()).unwrap();
    assert_eq!(first_pixel(&device, &out), [255, 255, 0, 255]);
}
