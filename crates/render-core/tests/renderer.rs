//! The renderer end to end on a GPU (decision 0005). Run on Metal (M3 Max) so far.

use std::sync::{Arc, Mutex};

use determinism::{Seed, SimTime};
use glam::{DQuat, DVec3, Mat4};
use gpu::{
    Binding, BindingKind, BindingLayoutDesc, BufferDesc, BufferUsage, ComputePipeline, ComputePipelineDesc, ColorTarget, Device, DeviceDesc, Format, MemoryPool, Primitive, RenderPipeline, RenderPipelineDesc, ShaderDesc, Texture, TextureDesc,
    TextureUsage,
};
use graph::{Attach, FrameGraph, PassContext, PersistentKey, TextureInfo};
use precision::{FrameView, Pose};
use render_core::*;

fn device() -> Device {
    let _ = env_logger::builder().is_test(true).try_init();
    Device::new(&DeviceDesc { label: "render-core test".into(), ..Default::default() }).expect("a GPU with bindless support")
}

fn target(device: &Device) -> Texture {
    device
        .create_texture(&TextureDesc::d2("target", 8, 8, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC, MemoryPool::TARGETS))
        .unwrap()
}

/// Per view: (temporal index, previous raw clip from render, reprojection clip from render).
type ViewSeen = (u32, Option<Mat4>, Option<Mat4>);

/// What the probe feature saw, per frame.
#[derive(Clone, Debug, Default)]
struct Seen {
    registered: u32,
    frames: Vec<(u64, Vec<ViewSeen>, Option<FrameView>)>,
    /// Per frame, per view: whether the graph said the view's history was valid.
    history: Vec<Vec<bool>>,
}

/// Clears every view to its colour and records what `prepare` saw.
struct Probe {
    color: [f64; 4],
    space: Option<SpaceId>,
    fail_in_prepare: bool,
    seen: Arc<Mutex<Seen>>,
}

impl RenderFeature for Probe {
    fn name(&self) -> &'static str {
        "probe"
    }
    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        self.seen.lock().unwrap().registered += 1;
        ctx.build_in(&[Phase::Output]);
        Ok(())
    }
    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), FeatureError> {
        if self.fail_in_prepare {
            return Err("deliberate".into());
        }
        let views = ctx.views.iter().map(|v| (v.temporal_index, v.previous_clip_from_render, v.reproject_clip_from_render)).collect();
        let fv = self.space.and_then(|s| ctx.frame_view(0, s));
        self.seen.lock().unwrap().frames.push((ctx.frame.number, views, fv));
        Ok(())
    }
    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        let mut valid = Vec::new();
        for (view, &t) in ctx.views.iter().zip(ctx.targets) {
            graph.render_pass("probe clear", ctx.owner(0)).color(t, Attach::Clear(self.color)).finish()?;
            // Per-view history, as TAA would keep it: read nothing, but write `next` each frame.
            let info = TextureInfo::d2("probe history", 4, 4, Format::Rgba8Unorm).with_usage(TextureUsage::RENDER_TARGET);
            let h = graph.history_texture(PersistentKey("probe history"), view.scope(), info);
            graph.render_pass("probe history", ctx.owner(1)).color(h.next, Attach::Clear([0.0; 4])).finish()?;
            valid.push(h.prev_valid);
        }
        self.seen.lock().unwrap().history.push(valid);
        Ok(())
    }
    fn execute(&self, _: u32, _: &mut PassContext) -> Result<(), FeatureError> {
        Ok(())
    }
}

fn probe(color: [f64; 4]) -> (Probe, Arc<Mutex<Seen>>) {
    let seen = Arc::new(Mutex::new(Seen::default()));
    (Probe { color, space: None, fail_in_prepare: false, seen: seen.clone() }, seen)
}

fn camera(space: SpaceId, position: DVec3) -> Camera {
    Camera { placement: Placement { space, position, rotation: DQuat::IDENTITY }, projection: Projection::Perspective { fov_y: 1.0, near: 0.1 }, ev100: 0.0 }
}

fn fixed(label: &str, parent: Option<SpaceId>, position: DVec3) -> SpaceDesc {
    SpaceDesc { label: label.into(), parent, motion: SpaceMotion::Fixed(Pose::new(position, DQuat::IDENTITY)) }
}

fn frame<'a>(t: f64, views: &'a [ViewDesc<'a>]) -> FrameDesc<'a> {
    FrameDesc { time: SimTime(t), seed: Seed(7), views }
}

#[test]
fn a_frame_draws_reports_and_reuses_its_compiled_graph() {
    let device = device();
    let out = target(&device);
    let mut r = Renderer::new(&device, RendererDesc::default()).unwrap();
    let (p, seen) = probe([0.0, 1.0, 0.0, 1.0]);
    let id = r.add_feature(p).unwrap();
    let q = r.queue();
    let world = q.create_space(fixed("world", None, DVec3::ZERO));
    let view = q.create_view();
    for n in 1..=3 {
        let views = [ViewDesc { view, camera: camera(world, DVec3::new(0.0, 0.0, 5.0)), target: Target::Texture(&out), viewport: None, layers: !0 }];
        let report = r.render(&frame(n as f64, &views)).unwrap();
        // Three passes: the renderer's view upload, the clear and the probe's history.
        assert_eq!((report.frame, report.views, report.passes, report.submissions, report.update_errors, report.gpu_errors), (n, 1, 3, 1, 0, 0));
        assert!(report.cpu.total >= report.cpu.prepare);
    }
    r.wait_idle().unwrap();
    assert_eq!(device.read_texture_rgba8(&out).unwrap()[..4], [0, 255, 0, 255]);
    assert_eq!(seen.lock().unwrap().registered, 1);
    // Features are reachable between frames by their typed id.
    r.feature_mut(id).unwrap().color = [1.0, 0.0, 0.0, 1.0];
    let views = [ViewDesc { view, camera: camera(world, DVec3::ZERO), target: Target::Texture(&out), viewport: None, layers: !0 }];
    r.render(&frame(4.0, &views)).unwrap();
    r.wait_idle().unwrap();
    assert_eq!(device.read_texture_rgba8(&out).unwrap()[..4], [255, 0, 0, 255]);
    assert!(r.take_gpu_errors().is_empty());
}

#[test]
fn views_carry_history_until_a_cut_and_none_in_deterministic_mode() {
    let device = device();
    let out = target(&device);
    for mode in [Mode::Realtime, Mode::Deterministic] {
        let mut r = Renderer::new(&device, RendererDesc { mode, ..Default::default() }).unwrap();
        let (p, seen) = probe([0.0; 4]);
        r.add_feature(p).unwrap();
        let q = r.queue();
        let world = q.create_space(fixed("world", None, DVec3::ZERO));
        let view = q.create_view();
        let draw = |r: &mut Renderer, t: f64| {
            let views = [ViewDesc { view, camera: camera(world, DVec3::new(t, 0.0, 0.0)), target: Target::Texture(&out), viewport: None, layers: !0 }];
            r.render(&frame(t, &views)).unwrap();
        };
        draw(&mut r, 1.0);
        draw(&mut r, 2.0);
        draw(&mut r, 3.0);
        q.reset_view_history(view);
        draw(&mut r, 4.0);
        draw(&mut r, 5.0);
        // A removed view's slot is reused by the next new view: none of its history carries over.
        q.remove_view(view);
        let view = q.create_view();
        let views = [ViewDesc { view, camera: camera(world, DVec3::ZERO), target: Target::Texture(&out), viewport: None, layers: !0 }];
        r.render(&frame(6.0, &views)).unwrap();
        r.render(&frame(7.0, &views)).unwrap();
        let s = seen.lock().unwrap();
        let got: Vec<(u32, bool)> = s.frames.iter().map(|(_, v, _)| (v[0].0, v[0].1.is_some())).collect();
        let history: Vec<bool> = s.history.iter().map(|v| v[0]).collect();
        match mode {
            Mode::Realtime => {
                assert_eq!(got, [(0, false), (1, true), (2, true), (0, false), (1, true), (0, false), (1, true)]);
                // The graph's history agrees with the view's: the two can't drift apart.
                assert_eq!(history, got.iter().map(|g| g.1).collect::<Vec<_>>());
                // Reprojection follows the camera: at frame 2 the camera is at x = 2, last frame
                // at x = 1. A point at rest at (0, 0, −10) is at (−2, 0, −10) in render space now
                // and must land where last frame's camera saw it, at (−1, 0, −10).
                let reproject = s.frames[1].1[0].2.unwrap();
                let projection = Projection::Perspective { fov_y: 1.0, near: 0.1 }.matrix(1.0);
                let now = reproject * glam::Vec4::new(-2.0, 0.0, -10.0, 1.0);
                let then = projection * glam::Vec4::new(-1.0, 0.0, -10.0, 1.0);
                assert!((now - then).abs().max_element() < 1e-5, "{now} vs {then}");
            }
            Mode::Deterministic => {
                assert!(got.iter().all(|&g| g == (0, false)), "{got:?}");
                assert!(history.iter().all(|&h| !h), "no graph history in deterministic mode: {history:?}");
            }
        }
        r.wait_idle().unwrap();
    }
}

#[test]
fn updates_apply_in_order_and_bad_ones_are_reported_not_fatal() {
    let device = device();
    let out = target(&device);
    let mut r = Renderer::new(&device, RendererDesc::default()).unwrap();
    let (mut p, seen) = probe([0.0; 4]);
    let q = r.queue();
    let world = q.create_space(fixed("world", None, DVec3::ZERO));
    let ship = q.create_space(SpaceDesc { label: "ship".into(), parent: Some(world), motion: SpaceMotion::Driven(Pose::WORLD) });
    p.space = Some(world);
    r.add_feature(p).unwrap();
    let view = q.create_view();
    // Same batch: created, moved twice (the last pose wins), referenced by the camera.
    q.set_space_pose(ship, Pose::new(DVec3::new(1.0, 0.0, 0.0), DQuat::IDENTITY));
    q.set_space_poses(&[(ship, Pose::new(DVec3::new(100.0, 0.0, 0.0), DQuat::IDENTITY))]);
    // Rejected, not fatal: removing a parent, posing a fixed space, removing a missing view.
    q.remove_space(world);
    q.set_space_pose(world, Pose::WORLD);
    q.remove_view(ViewId::INVALID);
    let views = [ViewDesc { view, camera: camera(ship, DVec3::new(0.0, 0.0, 2.0)), target: Target::Texture(&out), viewport: None, layers: !0 }];
    let report = r.render(&frame(0.0, &views)).unwrap();
    assert_eq!(report.update_errors, 3);
    assert_eq!(r.take_update_errors().len(), 3);
    // The camera in the ship sees the world's origin 100 m away along -x... from (100, 0, 2).
    let fv = seen.lock().unwrap().frames[0].2.expect("world frame view");
    let origin = fv.to_render(precision::GpuPos::from_f64(DVec3::ZERO).unwrap());
    assert!((origin.as_dvec3() - DVec3::new(-100.0, 0.0, -2.0)).length() < 1e-5, "{origin}");
    // A view that doesn't exist is an error naming it.
    let stale = q.create_view();
    q.remove_view(stale);
    r.render(&frame(1.0, &views)).unwrap();
    let bad = [ViewDesc { view: stale, camera: camera(world, DVec3::ZERO), target: Target::Texture(&out), viewport: None, layers: !0 }];
    assert!(matches!(r.render(&frame(2.0, &bad)), Err(RenderError::View { index: 0, .. })));
    r.wait_idle().unwrap();
}

#[test]
fn a_failing_feature_is_named_and_device_loss_recovers() {
    let device = device();
    let out = target(&device);
    let mut r = Renderer::new(&device, RendererDesc::default()).unwrap();
    let (p, seen) = probe([0.0, 0.0, 1.0, 1.0]);
    let id = r.add_feature(p).unwrap();
    let q = r.queue();
    let world = q.create_space(fixed("world", None, DVec3::ZERO));
    let view = q.create_view();
    let views = [ViewDesc { view, camera: camera(world, DVec3::ZERO), target: Target::Texture(&out), viewport: None, layers: !0 }];
    r.render(&frame(0.0, &views)).unwrap();
    r.feature_mut(id).unwrap().fail_in_prepare = true;
    match r.render(&frame(1.0, &views)) {
        Err(RenderError::Feature { feature: "probe", .. }) => {}
        other => panic!("{other:?}"),
    }
    r.feature_mut(id).unwrap().fail_in_prepare = false;
    r.wait_idle().unwrap();

    device.destroy();
    assert!(matches!(r.render(&frame(2.0, &views)), Err(RenderError::DeviceLost(_))));
    let device = self::device();
    let out = target(&device);
    r.recover(&device).unwrap();
    assert_eq!(seen.lock().unwrap().registered, 2, "features registered again on the new device");
    let views = [ViewDesc { view, camera: camera(world, DVec3::ZERO), target: Target::Texture(&out), viewport: None, layers: !0 }];
    r.render(&frame(3.0, &views)).unwrap();
    r.wait_idle().unwrap();
    assert_eq!(device.read_texture_rgba8(&out).unwrap()[..4], [0, 0, 255, 255], "the kept scene draws on the new device");
}

/// Fills its view's viewport with a colour, keeping the rest of the target.
struct Fill {
    pipelines: Vec<RenderPipeline>,
    viewports: Vec<Viewport>,
}

impl Fill {
    fn pipelines(device: &Device) -> Vec<RenderPipeline> {
        let source = "
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                let p = vec2f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0);
                return vec4f(p, 0.0, 1.0);
            }
            @fragment fn red() -> @location(0) vec4f { return vec4f(1.0, 0.0, 0.0, 1.0); }
            @fragment fn green() -> @location(0) vec4f { return vec4f(0.0, 1.0, 0.0, 1.0); }
        ";
        let shader = device.create_shader(&ShaderDesc { label: "fill", source }).unwrap();
        ["red", "green"]
            .iter()
            .map(|&entry| {
                device
                    .create_render_pipeline(&RenderPipelineDesc {
                        label: entry,
                        shader: &shader,
                        vertex_entry: "vs",
                        fragment_entry: Some(entry),
                        vertex_buffers: &[],
                        targets: &[ColorTarget { format: Format::Rgba8Unorm, blend: gpu::Blend::Replace }],
                        depth: None,
                        primitive: Primitive::default(),
                        sets: &[],
                        immediate_size: 0,
                    })
                    .unwrap()
            })
            .collect()
    }
}

impl RenderFeature for Fill {
    fn name(&self) -> &'static str {
        "fill"
    }
    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        self.pipelines = Fill::pipelines(ctx.device);
        ctx.build_in(&[Phase::Output]);
        Ok(())
    }
    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        self.viewports.clear();
        for (i, (view, &t)) in ctx.views.iter().zip(ctx.targets).enumerate() {
            graph.render_pass("fill", ctx.owner(i as u32)).color(t, Attach::Keep).finish()?;
            self.viewports.push(view.viewport);
        }
        Ok(())
    }
    fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let v = self.viewports[pass as usize];
        let rp = ctx.render()?;
        rp.set_viewport(v.x as f32, v.y as f32, v.width as f32, v.height as f32);
        rp.set_scissor(v.x, v.y, v.width, v.height);
        rp.set_pipeline(&self.pipelines[pass as usize % 2]);
        rp.draw(0..3, 0..1);
        Ok(())
    }
}

#[test]
fn views_can_share_a_target_through_viewports() {
    let device = device();
    let out = target(&device); // 8×8
    let mut r = Renderer::new(&device, RendererDesc::default()).unwrap();
    let fill = r.add_feature(Fill { pipelines: Vec::new(), viewports: Vec::new() }).unwrap();
    let q = r.queue();
    let world = q.create_space(fixed("world", None, DVec3::ZERO));
    let (left, right) = (q.create_view(), q.create_view());
    let half = |x| Some(Viewport { x, y: 0, width: 4, height: 8 });
    let views = [
        ViewDesc { view: left, camera: camera(world, DVec3::ZERO), target: Target::Texture(&out), viewport: half(0), layers: !0 },
        ViewDesc { view: right, camera: camera(world, DVec3::ZERO), target: Target::Texture(&out), viewport: half(4), layers: !0 },
    ];
    r.render(&frame(1.0, &views)).unwrap();
    r.wait_idle().unwrap();
    let px = device.read_texture_rgba8(&out).unwrap();
    let at = |x: usize, y: usize| &px[(y * 8 + x) * 4..][..4];
    assert_eq!((at(0, 0), at(3, 7)), (&[255, 0, 0, 255][..], &[255, 0, 0, 255][..]), "the left view kept its half");
    assert_eq!((at(4, 0), at(7, 7)), (&[0, 255, 0, 255][..], &[0, 255, 0, 255][..]), "the right view drew its half");
    // Views see their viewport's size and aspect, and which target they share.
    assert_eq!(r.feature(fill).unwrap().viewports, [half(0).unwrap(), half(4).unwrap()]);

    // A viewport outside its target is the view's error.
    let bad = [ViewDesc { view: left, camera: camera(world, DVec3::ZERO), target: Target::Texture(&out), viewport: half(5), layers: !0 }];
    assert!(matches!(r.render(&frame(2.0, &bad)), Err(RenderError::View { index: 0, .. })));
    assert!(r.take_gpu_errors().is_empty());
}

/// Records the phases it was built in, into a shared log, and declares one pass per phase.
struct Phased {
    name: &'static str,
    phases: &'static [Phase],
    log: Arc<Mutex<Vec<(&'static str, Phase)>>>,
}

impl RenderFeature for Phased {
    fn name(&self) -> &'static str {
        self.name
    }
    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        ctx.build_in(self.phases);
        Ok(())
    }
    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        self.log.lock().unwrap().push((self.name, ctx.phase));
        // Write the view's HDR colour in its phase, as a real feature would.
        let t = ctx.view_targets[0].color;
        graph.render_pass(self.name, ctx.owner(ctx.phase as u32)).color(t, Attach::Clear([0.0; 4])).side_effects().finish()?;
        Ok(())
    }
    fn execute(&self, _: u32, _: &mut PassContext) -> Result<(), FeatureError> {
        Ok(())
    }
}

#[test]
fn features_build_phase_by_phase_and_view_targets_cost_nothing_unused() {
    let device = device();
    let out = target(&device);
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut r = Renderer::new(&device, RendererDesc::default()).unwrap();
    // Added in the "wrong" order: phases, not insertion, order the frame.
    let (p, _) = probe([0.0; 4]); // Output
    r.add_feature(p).unwrap();
    r.add_feature(Phased { name: "late", phases: &[Phase::Post], log: log.clone() }).unwrap();
    r.add_feature(Phased { name: "early", phases: &[Phase::Opaque, Phase::Sky], log: log.clone() }).unwrap();
    let q = r.queue();
    let world = q.create_space(fixed("world", None, DVec3::ZERO));
    let view = q.create_view();
    let views = [ViewDesc { view, camera: camera(world, DVec3::ZERO), target: Target::Texture(&out), viewport: None, layers: !0 }];
    r.render(&frame(1.0, &views)).unwrap();
    assert_eq!(*log.lock().unwrap(), [("early", Phase::Opaque), ("early", Phase::Sky), ("late", Phase::Post)]);

    // Only the colour target was touched: depth and motion were never allocated.
    let transient = |r: &Renderer| r.memory_report().pool(graph::TRANSIENT_POOL).bytes;
    r.wait_idle().unwrap();
    assert_eq!(transient(&r), 8 * 8 * 8, "one 8×8 Rgba16Float colour target, no depth or motion");

    // A feature that declares no phases would never run: refused.
    let refused = r.add_feature(Phased { name: "none", phases: &[], log });
    assert!(matches!(refused, Err(RenderError::Feature { feature: "none", .. })));
}

#[test]
fn pre_exposure_follows_ev100() {
    let c = |ev100| Camera { ev100, ..camera(SpaceId::INVALID, DVec3::ZERO) };
    assert!((c(0.0).pre_exposure() - 1.0 / 1.2).abs() < 1e-7);
    assert!((c(15.0).pre_exposure() * 1.2 * 32768.0 - 1.0).abs() < 1e-6, "full sun: 2^-15 / 1.2");
}

/// Copies view 0 and the frame constants, as WGSL reads them, into a buffer.
struct ViewDump {
    pipeline: Option<(ComputePipeline, gpu::BindingSet)>,
    out: gpu::Buffer,
    view_set: Option<gpu::BindingSet>,
}

const VIEW_WORDS: usize = std::mem::size_of::<gpu_view::GpuView>() / 4;
const FRAME_WORDS: usize = std::mem::size_of::<gpu_view::GpuFrame>() / 4;

impl RenderFeature for ViewDump {
    fn name(&self) -> &'static str {
        "view dump"
    }
    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        // Every field, written out in declaration order as raw bits, through the shader library:
        // the view constants are imported, not pasted.
        ctx.shaders.add(
            "test::view_dump",
            "import render_core::view::{views, frame};
            @group(2) @binding(0) var<storage, read_write> out: array<u32>;
            fn m(o: u32, x: mat4x4f) { for (var c = 0u; c < 4u; c++) { for (var r = 0u; r < 4u; r++) { out[o + c * 4u + r] = bitcast<u32>(x[c][r]); } } }
            fn f4(o: u32, x: vec4f) { for (var i = 0u; i < 4u; i++) { out[o + i] = bitcast<u32>(x[i]); } }
            fn u4(o: u32, x: vec4u) { for (var i = 0u; i < 4u; i++) { out[o + i] = x[i]; } }
            @compute @workgroup_size(1) fn main() {
                let v = views[0];
                m(0u, v.clip_from_render); m(16u, v.render_from_clip); m(32u, v.view_from_render);
                m(48u, v.clip_from_view); m(64u, v.previous_clip_from_render); m(80u, v.reproject_clip_from_render);
                f4(96u, v.viewport); f4(100u, v.render_size); f4(104u, v.exposure); f4(108u, v.jitter);
                u4(112u, v.ids); u4(116u, v.seed);
                u4(120u, frame.seed); f4(124u, frame.time);
            }",
        );
        let shader = ctx.shaders.shader(ctx.device, "view dump", &shaders::compose::Link::new("test::view_dump"))?;
        let own = ctx.device.create_binding_layout(&BindingLayoutDesc { label: "dump", entries: &[BindingKind::Storage { read_only: false }] })?;
        let pipeline = ctx.device.create_compute_pipeline(&ComputePipelineDesc { label: "view dump", shader: &shader, entry: "main", sets: &[ctx.view_layout, &own], immediate_size: 0 })?;
        let set = ctx.device.create_binding_set(&own, &[Binding::Buffer(&self.out)])?;
        self.pipeline = Some((pipeline, set));
        ctx.build_in(&[Phase::Post]);
        Ok(())
    }
    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        self.view_set = Some(ctx.view_set.clone());
        graph.compute_pass("view dump", ctx.owner(0)).side_effects().finish()?;
        Ok(())
    }
    fn execute(&self, _: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let (pipeline, set) = self.pipeline.as_ref().ok_or("not registered")?;
        let cp = ctx.compute()?;
        cp.set_pipeline(pipeline);
        cp.set_binding_set(1, self.view_set.as_ref().ok_or("not built")?);
        cp.set_binding_set(2, set);
        cp.dispatch(1, 1, 1);
        Ok(())
    }
}

#[test]
fn shaders_see_the_view_constants_the_renderer_wrote() {
    let device = device();
    let out = target(&device);
    let dump = device
        .create_buffer(&BufferDesc { label: "dump", size: ((VIEW_WORDS + FRAME_WORDS) * 4) as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS })
        .unwrap();
    let mut r = Renderer::new(&device, RendererDesc::default()).unwrap();
    let (p, seen) = probe([0.0; 4]);
    r.add_feature(p).unwrap();
    r.add_feature(ViewDump { pipeline: None, out: dump.clone(), view_set: None }).unwrap();
    let q = r.queue();
    let world = q.create_space(fixed("world", None, DVec3::ZERO));
    let view = q.create_view();
    let mut cam = camera(world, DVec3::new(3.0, 0.0, 0.0));
    cam.ev100 = 12.0;
    for t in [10.0, 10.5] {
        cam.placement.position.x += 1.0;
        let views = [ViewDesc { view, camera: cam, target: Target::Texture(&out), viewport: Some(Viewport { x: 2, y: 1, width: 6, height: 4 }), layers: 0b101 }];
        r.render(&frame(t, &views)).unwrap();
    }
    r.wait_idle().unwrap();
    let words: Vec<u32> = bytemuck::cast_slice(&device.read_buffer(&dump, 0, dump.size()).unwrap()).to_vec();
    let f = |i: usize| f32::from_bits(words[i]);
    // The second frame: history, a moved camera, a 6×4 viewport at (2, 1).
    assert_eq!([f(96), f(97), f(98), f(99)], [2.0, 1.0, 6.0, 4.0]);
    assert_eq!([f(100), f(101)], [6.0, 4.0]);
    assert!((f(104) - cam.pre_exposure()).abs() < 1e-9 && (f(105) - cam.pre_exposure()).abs() < 1e-9 && f(106) == 12.0);
    // The camera translated but did not rotate: render space moved with it, so the previous and
    // current render→clip matrices are bit-identical even though the frame views are not.
    assert_eq!(&words[112..115], &[1, 0b11, 0b101], "temporal index 1, history flags, layers");
    assert_eq!(words[115], view.index());
    assert_eq!(&words[116..120], &Seed(7).random(determinism::tag("render-core view"), view.index(), 0));
    assert_eq!(&words[120..124], &[7, 0, 2, 0], "frame seed words, frame number 2");
    assert!((f(125) - 0.5).abs() < 1e-6, "dt = 0.5 s");
    assert!((f(124) - 10.5).abs() < 1e-6, "local time");
    // Matrices: the raw previous view-projection and the origin-corrected reprojection, both bit
    // for bit as the probe saw them (and not the same matrix once the camera has moved).
    let seen = seen.lock().unwrap();
    let raw = seen.frames[1].1[0].1.unwrap();
    let reproject = seen.frames[1].1[0].2.unwrap();
    assert_ne!(raw.to_cols_array(), reproject.to_cols_array());
    let got_raw: Vec<f32> = (64..80).map(f).collect();
    let got_reproject: Vec<f32> = (80..96).map(f).collect();
    assert_eq!(got_raw, raw.to_cols_array());
    assert_eq!(got_reproject, reproject.to_cols_array());
    drop(seen);
    assert!(r.take_gpu_errors().is_empty());
}
