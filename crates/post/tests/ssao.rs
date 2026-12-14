//! Screen-space indirect occlusion on a flat snow slope with a raised ledge.
use glam::{DQuat, DVec3};
use post::{Display, Ssao, Tonemap};
use render_core::determinism::{Seed, SimTime};
use render_core::gpu::{
    BindingKind, BindingLayout, BindingLayoutDesc, Blend, ColorTarget, Compare, Cull,
    DepthState, Device, DeviceDesc, Format, MemoryPool, Primitive, RenderPipeline,
    RenderPipelineDesc, SampleKind, TextureDesc, TextureDimension, TextureUsage,
};
use render_core::graph::{Attach, FrameGraph, PassBinding, PassContext, TextureRes};
use render_core::precision::Pose;
use render_core::shaders::compose::Link;
use render_core::*;

/// Writes the sloped depth buffer in the prepass; shading happens only after depth helpers.
#[derive(Default)]
struct SlopeDepth(Option<RenderPipeline>);

impl RenderFeature for SlopeDepth {
    fn name(&self) -> &'static str {
        "tilted plane with step depth"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        ctx.shaders.add("test::slope_depth", r#"
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
            }
            struct Output {
                @builtin(frag_depth) depth: f32,
            }
            @fragment fn fs(@builtin(position) p: vec4f) -> Output {
                // An affine reversed depth is exactly planar in perspective.
                let depth = 0.018 + 0.00008 * p.y + 0.00006 * p.x;
                return Output(depth + select(0.0, 0.006, p.x > 160.0));
            }
        "#);
        let shader = ctx.shaders.shader(ctx.device, "slope depth", &Link::new("test::slope_depth"))?;
        self.0 = Some(ctx.device.create_render_pipeline(&RenderPipelineDesc {
            label: "tilted plane depth",
            shader: &shader,
            vertex_entry: "vs",
            fragment_entry: Some("fs"),
            vertex_buffers: &[],
            targets: &[],
            depth: Some(DepthState {
                format: ViewTargets::DEPTH,
                write: true,
                compare: Compare::Greater,
            }),
            primitive: Primitive { cull: Cull::None, ..Primitive::default() },
            sets: &[],
            immediate_size: 0,
        })?);
        ctx.build_in(&[Phase::Prepass]);
        Ok(())
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        for vt in ctx.view_targets {
            graph.render_pass("tilted plane depth", ctx.owner(0))
                .depth(vt.depth, Attach::Clear(0.0))
                .finish()?;
        }
        Ok(())
    }

    fn execute(&self, _: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let rp = ctx.render()?;
        rp.set_pipeline(self.0.as_ref().unwrap());
        rp.draw(0..3, 0..1);
        Ok(())
    }
}

/// Consumes the blackboard occlusion as an indirect-light multiplier only. Red is direct light
/// and green is indirect light, so post-pass darkening of direct light (the L3 bug) is visible
/// in red even where green is occluded.
#[derive(Default)]
struct IndirectConsumer {
    layout: Option<BindingLayout>,
    pipeline: Option<RenderPipeline>,
    occlusion: Vec<TextureRes>,
}

impl RenderFeature for IndirectConsumer {
    fn name(&self) -> &'static str {
        "indirect occlusion consumer"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        ctx.shaders.add("test::indirect_consumer", r#"
            @group(1) @binding(0) var indirect_occlusion: texture_2d<f32>;
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
            }
            @fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
                let max_coord = vec2i(textureDimensions(indirect_occlusion)) - vec2i(1);
                let texel = clamp(vec2i(floor(p.xy)), vec2i(0), max_coord);
                let ao = textureLoad(indirect_occlusion, texel, 0).r;
                return vec4f(0.5, 0.5 * ao, 0.0, 1.0);
            }
        "#);
        let layout = ctx.device.create_binding_layout(&BindingLayoutDesc {
            label: "indirect occlusion consumer",
            entries: &[BindingKind::Texture {
                sample: SampleKind::Float { filterable: false },
                dimension: TextureDimension::D2,
            }],
        })?;
        let shader = ctx.shaders.shader(ctx.device, "indirect consumer", &Link::new("test::indirect_consumer"))?;
        self.pipeline = Some(ctx.device.create_render_pipeline(&RenderPipelineDesc {
            label: "indirect occlusion consumer",
            shader: &shader,
            vertex_entry: "vs",
            fragment_entry: Some("fs"),
            vertex_buffers: &[],
            targets: &[ColorTarget { format: ViewTargets::COLOR, blend: Blend::Replace }],
            depth: None,
            primitive: Primitive { cull: Cull::None, ..Primitive::default() },
            sets: &[&layout],
            immediate_size: 0,
        })?);
        self.layout = Some(layout);
        ctx.build_in(&[Phase::Opaque]);
        Ok(())
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        self.occlusion.clear();
        for (i, vt) in ctx.view_targets.iter().enumerate() {
            let occlusion = graph
                .board()
                .get::<IndirectOcclusion>()
                .and_then(|o| o.for_view(i as u32))
                .ok_or("ssao test: missing indirect occlusion for a view")?;
            self.occlusion.push(occlusion);
            graph.render_pass("indirect occlusion consumer", ctx.owner(i as u32))
                .sample(occlusion)
                .color(vt.color, Attach::Clear([0.0; 4]))
                .finish()?;
        }
        Ok(())
    }

    fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let occlusion = self.occlusion.get(pass as usize).copied().ok_or("ssao test: unknown consumer pass")?;
        let layout = self.layout.as_ref().ok_or("ssao test: consumer not registered")?;
        let pipeline = self.pipeline.as_ref().ok_or("ssao test: consumer not registered")?;
        let set = ctx.binding_set(layout, [PassBinding::SampledTexture(occlusion)])?;
        let rp = ctx.render()?;
        rp.set_pipeline(pipeline);
        rp.set_binding_set(1, &set);
        rp.draw(0..3, 0..1);
        Ok(())
    }
}

// Guards the L3 fix: the depth-helper occlusion texture must darken indirect light at the ledge
// while leaving the lighting pass's direct-light channel unchanged.
#[test]
fn tilted_plane_is_clear_while_ledge_occludes_indirect_only() {
    let device = Device::new(&DeviceDesc::default()).expect("a GPU");
    let (w, h) = (241, 131);
    let format = Format::Rgba8Unorm;
    let target = device.create_texture(&TextureDesc::d2(
        "slope", w, h, format, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
        MemoryPool::TARGETS,
    )).unwrap();
    let mut renderer = Renderer::new(&device, RendererDesc::default()).unwrap();
    renderer.add_feature(SlopeDepth::default()).unwrap();
    renderer.add_feature(Ssao::new(1.0)).unwrap();
    renderer.add_feature(IndirectConsumer::default()).unwrap();
    renderer.add_feature(Tonemap::new(&[format], Display {
        operator: None, ..Display::default()
    })).unwrap();
    let q = renderer.queue();
    let space = q.create_space(SpaceDesc {
        label: "world".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD),
    });
    let view = q.create_view();
    for frame in 0..4 {
        let camera = Camera {
            placement: Placement { space, position: DVec3::ZERO, rotation: DQuat::IDENTITY },
            projection: Projection::Perspective { fov_y: 1.0, near: 0.1 },
            ev100: 0.0,
        };
        let report = renderer.render(&FrameDesc {
            time: SimTime(frame as f64 / 60.0),
            seed: Seed(1),
            views: &[ViewDesc { view, camera, target: Target::Texture(&target), viewport: None, layers: !0 }],
        }).unwrap();
        assert_eq!(report.gpu_errors, 0, "frame {frame}: {:?}", renderer.take_gpu_errors());
        renderer.wait_idle().unwrap();
        let pixels = device.read_texture_rgba8(&target).unwrap();
        let channel = |x: u32, y: u32, c: usize| pixels[((y * w + x) * 4) as usize + c];
        let mut clear_red = 0u32;
        let mut clear_green = 0u32;
        let mut clear_n = 0u32;
        for y in 8..h - 8 {
            for x in 8..110 {
                clear_red += u32::from(channel(x, y, 0));
                clear_green += u32::from(channel(x, y, 1));
                clear_n += 1;
            }
        }
        let contact_n = h - 16;
        let contact_red = (8..h - 8).map(|y| u32::from(channel(156, y, 0))).sum::<u32>();
        let contact_green = (8..h - 8).map(|y| u32::from(channel(156, y, 1))).sum::<u32>();
        let clear_red_mean = clear_red as f32 / clear_n as f32;
        let clear_green_mean = clear_green as f32 / clear_n as f32;
        let contact_red_mean = contact_red as f32 / contact_n as f32;
        let contact_green_mean = contact_green as f32 / contact_n as f32;
        eprintln!(
            "frame {frame}: direct clear/contact {clear_red_mean:.1}/{contact_red_mean:.1}, indirect clear/contact {clear_green_mean:.1}/{contact_green_mean:.1}",
        );
        assert!(
            (contact_red_mean - clear_red_mean).abs() <= 1.0,
            "frame {frame}: direct light changed ({contact_red_mean} vs {clear_red_mean})",
        );
        assert!(
            contact_green_mean + 5.0 < clear_green_mean,
            "frame {frame}: indirect ledge mean {contact_green_mean}, clear mean {clear_green_mean}",
        );
    }
}
