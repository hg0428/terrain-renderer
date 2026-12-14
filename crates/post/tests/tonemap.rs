//! Tonemapping through the renderer: split-screen views with different operators, an sRGB
//! target, and values checked against the Rust mirror.

use glam::{DQuat, DVec3, Vec3};
use post::{Display, Operator, Tonemap};
use render_core::determinism::{Seed, SimTime};
use render_core::gpu::{
    Blend, ColorTarget, Device, DeviceDesc, Format, MemoryPool, Primitive, RenderPipeline, RenderPipelineDesc, Texture, TextureDesc,
    TextureUsage,
};
use render_core::graph::{Attach, FrameGraph, PassContext};
use render_core::precision::Pose;
use render_core::shaders::color::tonemap::srgb_encode;
use render_core::shaders::compose::Link;
use render_core::*;

/// Writes into every view's HDR colour a pattern that is exact in f16:
/// r = (x+1)/16 · 2^(y−6), g = r/2, b = ((x mod 7)+1)/8, for pixel (x, y) of the render size.
#[derive(Default)]
struct Pattern {
    pipeline: Option<RenderPipeline>,
    colors: Vec<render_core::graph::TextureRes>,
}

fn pattern(x: u32, y: u32) -> Vec3 {
    let r = (x + 1) as f32 / 16.0 * 2f32.powi(y as i32 - 6);
    Vec3::new(r, r * 0.5, ((x % 7) + 1) as f32 / 8.0)
}

impl RenderFeature for Pattern {
    fn name(&self) -> &'static str {
        "pattern"
    }
    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        ctx.shaders.add(
            "test::pattern",
            "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                 return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
             }
             @fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
                 let x = u32(p.x); let y = u32(p.y);
                 let r = ldexp(f32(x + 1u) / 16.0, i32(y) - 6);
                 return vec4f(r, r * 0.5, f32(x % 7u + 1u) / 8.0, 1.0);
             }",
        );
        let shader = ctx.shaders.shader(ctx.device, "pattern", &Link::new("test::pattern"))?;
        self.pipeline = Some(ctx.device.create_render_pipeline(&RenderPipelineDesc {
            label: "pattern",
            shader: &shader,
            vertex_entry: "vs",
            fragment_entry: Some("fs"),
            vertex_buffers: &[],
            targets: &[ColorTarget { format: ViewTargets::COLOR, blend: Blend::Replace }],
            depth: None,
            primitive: Primitive { cull: render_core::gpu::Cull::None, ..Primitive::default() },
            sets: &[],
            immediate_size: 0,
        })?);
        ctx.build_in(&[Phase::Opaque]);
        Ok(())
    }
    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        self.colors.clear();
        for (i, vt) in ctx.view_targets.iter().enumerate() {
            graph.render_pass("pattern", ctx.owner(i as u32)).color(vt.color, Attach::Clear([0.0; 4])).finish()?;
            self.colors.push(vt.color);
        }
        Ok(())
    }
    fn execute(&self, _: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let rp = ctx.render()?;
        rp.set_pipeline(self.pipeline.as_ref().ok_or("not registered")?);
        rp.draw(0..3, 0..1);
        Ok(())
    }
}

fn texture(device: &Device, w: u32, h: u32, format: Format) -> Texture {
    device.create_texture(&TextureDesc::d2("out", w, h, format, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC, MemoryPool::TARGETS)).unwrap()
}

fn to8(v: f32) -> i32 {
    (v.clamp(0.0, 1.0) * 255.0).round() as i32
}

#[test]
fn split_screen_views_tonemap_into_their_viewports() {
    let device = Device::new(&DeviceDesc { label: "tonemap test".into(), ..Default::default() }).expect("a GPU");
    let (w, h) = (64u32, 16u32);
    let split = texture(&device, 2 * w, h, Format::Rgba8Unorm);
    let srgb = texture(&device, w, h, Format::Rgba8UnormSrgb);

    let mut r = Renderer::new(&device, RendererDesc::default()).unwrap();
    r.add_feature(Pattern::default()).unwrap();
    let tm = r.add_feature(Tonemap::new(&[Format::Rgba8Unorm, Format::Rgba8UnormSrgb], Display { operator: Some(Operator::AcesFitted), ..Display::default() })).unwrap();
    let q = r.queue();
    let world = q.create_space(SpaceDesc { label: "world".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
    let [left, right, third] = [q.create_view(), q.create_view(), q.create_view()];
    r.feature_mut(tm).unwrap().set_view(right, Some(Display { operator: Some(Operator::Agx), ..Display::default() }));
    r.feature_mut(tm).unwrap().set_view(third, Some(Display { operator: Some(Operator::KhronosPbrNeutral), ..Display::default() }));
    let camera = Camera {
        placement: Placement { space: world, position: DVec3::ZERO, rotation: DQuat::IDENTITY },
        projection: Projection::Perspective { fov_y: 1.0, near: 0.1 },
        ev100: 0.0,
    };
    let vp = |x| Some(Viewport { x, y: 0, width: w, height: h });
    let views = [
        ViewDesc { view: left, camera, target: Target::Texture(&split), viewport: vp(0), layers: !0 },
        ViewDesc { view: right, camera, target: Target::Texture(&split), viewport: vp(w), layers: !0 },
        ViewDesc { view: third, camera, target: Target::Texture(&srgb), viewport: None, layers: !0 },
    ];
    r.render(&FrameDesc { time: SimTime(0.0), seed: Seed(1), views: &views }).unwrap();
    r.wait_idle().unwrap();

    let a = device.read_texture_rgba8(&split).unwrap();
    let b = device.read_texture_rgba8(&srgb).unwrap();
    let mut worst = 0;
    for y in 0..h {
        for x in 0..w {
            let c = pattern(x, y);
            let checks = [
                (&a, 2 * w, x, srgb_encode(Operator::AcesFitted.apply(c).clamp(Vec3::ZERO, Vec3::ONE))),
                (&a, 2 * w, x + w, srgb_encode(Operator::Agx.apply(c).clamp(Vec3::ZERO, Vec3::ONE))),
                // The sRGB target encodes in hardware; the expected value encodes on the CPU.
                (&b, w, x, srgb_encode(Operator::KhronosPbrNeutral.apply(c).clamp(Vec3::ZERO, Vec3::ONE))),
            ];
            for (img, stride, px, want) in checks {
                let i = ((y * stride + px) * 4) as usize;
                for k in 0..3 {
                    let d = (img[i + k] as i32 - to8(want[k])).abs();
                    worst = worst.max(d);
                    assert!(d <= 1, "pixel ({px}, {y}) channel {k}: got {}, want {} (value {c})", img[i + k], to8(want[k]));
                }
                assert_eq!(img[i + 3], 255);
            }
        }
    }
    eprintln!("worst difference: {worst} of 255");
    // Every (format, operator) pipeline was made in register, including linear output.
    assert_eq!(r.shaders_mut().cached(), 1 + 2 * (Operator::ALL.len() + 1), "pattern + every tonemap permutation for both target formats");

    // A target format the feature wasn't created for is refused, by name.
    let float = texture(&device, w, h, Format::Rgba16Float);
    let views = [ViewDesc { view: left, camera, target: Target::Texture(&float), viewport: None, layers: !0 }];
    let e = r.render(&FrameDesc { time: SimTime(1.0), seed: Seed(1), views: &views }).unwrap_err().to_string();
    assert!(e.contains("Rgba16Float"), "{e}");
}

#[test]
fn sdr_output_preserves_viewports_and_rebinds_resized_hdr_targets() {
    struct HdrWriter;

    impl RenderFeature for HdrWriter {
        fn name(&self) -> &'static str {
            "HDR viewport test"
        }

        fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
            ctx.build_in(&[Phase::Opaque]);
            Ok(())
        }

        fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
            for (i, (target, color)) in ctx.view_targets.iter().zip([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]]).enumerate() {
                graph.render_pass("HDR clear", ctx.owner(i as u32)).color(target.color, Attach::Clear(color)).finish()?;
            }
            Ok(())
        }

        fn execute(&self, _: u32, _: &mut PassContext) -> Result<(), FeatureError> {
            Ok(())
        }
    }

    let device = Device::new(&DeviceDesc::default()).expect("a GPU");
    let formats = [Format::Rgba8UnormSrgb, Format::Rgba8Unorm];
    let mut renderer = Renderer::new(&device, RendererDesc::default()).unwrap();
    renderer.add_feature(HdrWriter).unwrap();
    renderer.add_feature(Tonemap::new(&formats, Display { operator: Some(Operator::Exponential), ..Display::default() })).unwrap();
    let queue = renderer.queue();
    let world = queue.create_space(SpaceDesc { label: "world".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
    let [left, right] = [queue.create_view(), queue.create_view()];
    let camera = Camera { placement: Placement { space: world, position: DVec3::ZERO, rotation: DQuat::IDENTITY }, projection: Projection::Perspective { fov_y: 1.0, near: 0.1 }, ev100: 0.0 };

    for format in formats {
        for width in [8, 10] {
            let out = device.create_texture(&TextureDesc::d2(
                "SDR atlas", width, 4, format, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
                MemoryPool::TARGETS,
            )).unwrap();
            let target = Target::Texture(&out);
            let views = [
                ViewDesc { view: left, camera, target, viewport: Some(Viewport { x: 1, y: 1, width: 2, height: 2 }), layers: !0 },
                ViewDesc { view: right, camera, target, viewport: Some(Viewport { x: 4, y: 1, width: width - 5, height: 2 }), layers: !0 },
            ];
            renderer.render(&FrameDesc { time: SimTime(0.0), seed: Seed(0), views: &views }).unwrap();
            let pixels = device.read_texture_rgba8(&out).unwrap();
            for y in 0..4 {
                for x in 0..width {
                    let pixel = &pixels[((y * width + x) * 4) as usize..][..4];
                    match (x, y) {
                        (1..=2, 1..=2) => {
                            assert!((207..=209).contains(&pixel[0]), "left pixel {pixel:?}");
                            assert_eq!(&pixel[1..], &[0, 0, 255]);
                        }
                        (x, 1..=2) if (4..width - 1).contains(&x) => {
                            assert!((207..=209).contains(&pixel[2]), "right pixel {pixel:?}");
                            assert_eq!([pixel[0], pixel[1], pixel[3]], [0, 0, 255]);
                        }
                        _ => assert_eq!(&pixel[..3], &[0, 0, 0]),
                    }
                }
            }
        }
    }
    assert!(renderer.take_gpu_errors().is_empty());
}
