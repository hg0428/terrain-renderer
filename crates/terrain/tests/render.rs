use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

use glam::{DMat3, DQuat, DVec3};
use host::StdIo;
use lighting::{CascadeConfig, DirectionalLight, Illuminance, Lighting, Source};
use render_core::determinism::{Seed, SimTime};
use render_core::gpu::{Device, DeviceDesc, Format, MemoryPool, TextureDesc, TextureUsage};
use render_core::graph::{Attach, FrameGraph, PassContext};
use render_core::precision::Pose;
use render_core::{
    BuildContext, Camera, FeatureError, FrameDesc, Phase, Placement, Projection, RegisterContext,
    RenderFeature, Renderer, RendererDesc, SpaceDesc, SpaceMotion, Target, ViewDesc,
};
use terrain::{ElevationAsset, Layout, PlanetTerrain, TerrainSettings, SnowState, TerrainSurface, cook};

struct Temp(PathBuf);

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn elevation_asset(state: Option<SnowState>) -> (Arc<ElevationAsset>, Temp) {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let temporary =
        Temp(std::env::temp_dir().join(format!("terrain-render-{}-{stamp}", std::process::id())));
    std::fs::create_dir(&temporary.0).unwrap();
    let directory = temporary.0.join("elevation");
    let layout = Layout::new(150_000.0, 8).unwrap();
    let height = |dir: DVec3| 750.0 * (13.0 * dir.x).sin() * (9.0 * dir.y + dir.z * 14.0).sin();
    if let Some(snow) = state {
        cook::bake_surface(&directory, layout, 3, |dir| TerrainSurface {
            // Above the legacy snow line. Authored bare columns must still expose rock.
            ground_m: 5000.0 + height(dir) as f32,
            snow,
        }, |_| true).unwrap();
    } else {
        cook::bake(&directory, layout, 3, height, |_| true).unwrap();
    }

    let (tx, rx) = mpsc::sync_channel(1);
    // Keep the archive until the test returns, since detail pages are read during rendering.
    ElevationAsset::load(Arc::new(StdIo), directory, move |asset| {
        tx.send(asset).unwrap()
    });
    let asset = Arc::new(rx.recv().unwrap().unwrap());
    (asset, temporary)
}

#[derive(Default)]
struct Abort(bool);

impl RenderFeature for Abort {
    fn name(&self) -> &'static str {
        "terrain submission test gate"
    }
    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        ctx.build_in(&[Phase::Overlay]);
        Ok(())
    }
    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        if self.0 {
            graph
                .render_pass("reject this recording", ctx.owner(0))
                .color(ctx.targets[0], Attach::Keep)
                .finish()?;
        }
        Ok(())
    }
    fn execute(&self, _: u32, _: &mut PassContext) -> Result<(), FeatureError> {
        Err("deliberately abort terrain upload recording".into())
    }
}

#[test]
fn staged_uploads_are_committed_only_after_submit_and_moving_stitched_views_have_no_holes() {
    render_crossing(None);
}

// A changed vertex stride must preserve seams and deliver authored depth to the lit material.
#[test]
fn snow_survives_abandoned_uploads_and_stitched_draws() {
    let bare = render_crossing(Some(SnowState::BARE));
    let snow = render_crossing(Some(SnowState {
        depth_m: 1.25, density_kg_m3: 300.0, grain_radius_m: 0.0003, crust: 0.25,
    }));
    let mean_green = |pixels: &[u8]| {
        pixels.chunks_exact(4).map(|p| f64::from(p[1])).sum::<f64>() / (pixels.len() / 4) as f64
    };
    assert!(mean_green(&snow) > mean_green(&bare) + 20.0,
        "authored snow should cover the rocky terrain");
}

fn render_crossing(state: Option<SnowState>) -> Vec<u8> {
    let (asset, _archive) = elevation_asset(state);
    let device =
        Device::new(&DeviceDesc::default()).expect("GPU with the common renderer features");
    let mut core = Renderer::new(&device, RendererDesc::default()).unwrap();
    let queue = core.queue();
    let space = queue.create_space(SpaceDesc {
        label: "planet".into(),
        parent: None,
        motion: SpaceMotion::Fixed(Pose::WORLD),
    });
    let view = queue.create_view();
    let lighting = Lighting::with_atlas(512);
    lighting.queue().create(DirectionalLight {
        source: Source::Direction {
            space,
            toward: DVec3::new(1.0, 1.2, 1.5),
        },
        illuminance: Illuminance::Lux(90_000.0),
        color: [1.0; 3],
        shadows: Some(CascadeConfig::default()),
    });
    core.add_feature(lighting).unwrap();
    let settings = TerrainSettings {
        upload_bytes: (asset.layout().patch_len() * if state.is_some() { 36 } else { 20 }) as u64,
        ..TerrainSettings::default()
    };
    let radius = asset.layout().radius();
    let mut feature = PlanetTerrain::new(space, asset, settings);
    feature.diagnostic_levels = true;
    let terrain = core.add_feature(feature).unwrap();
    let format = Format::Rgba8UnormSrgb;
    core.add_feature(post::Tonemap::new(&[format], post::Display::default()))
        .unwrap();
    let abort = core.add_feature(Abort::default()).unwrap();
    let target = device
        .create_texture(&TextureDesc::d2(
            "terrain seam capture",
            192,
            120,
            format,
            TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
            MemoryPool::TARGETS,
        ))
        .unwrap();

    let draw = |core: &mut Renderer, idx: u32, offset: f64| {
        // Look straight down while crossing the +X/+Y cube face boundary.
        let radial = DVec3::new(1.0 + offset, 1.0 - offset, 0.06).normalize();
        let right = DVec3::Z.cross(radial).normalize();
        let up = radial.cross(right);
        let frame = FrameDesc {
            time: SimTime(f64::from(idx) / 60.0),
            seed: Seed(0),
            views: &[ViewDesc {
                view,
                camera: Camera {
                    placement: Placement {
                        space,
                        position: radial * (radius + if state.is_some() { 14_000.0 } else { 9_000.0 }),
                        rotation: DQuat::from_mat3(&DMat3::from_cols(right, up, radial)),
                    },
                    projection: Projection::Perspective {
                        fov_y: 54_f32.to_radians(),
                        near: 1.0,
                    },
                    ev100: 14.0,
                },
                target: Target::Texture(&target),
                viewport: None,
                layers: !0,
            }],
        };
        core.render(&frame)
    };

    let first = draw(&mut core, 0, 0.0).unwrap();
    assert_eq!(first.gpu_errors, 0, "{:?}", core.take_gpu_errors());
    let initial = core.feature(terrain).unwrap().report();
    assert_eq!(initial.resident, 6);
    assert_eq!(initial.deepest, 0);
    assert!(initial.reads > 0);

    core.feature_mut(abort).unwrap().0 = true;
    assert!(
        draw(&mut core, 1, 0.0)
            .unwrap_err()
            .to_string()
            .contains("deliberately abort")
    );
    let failed = core.feature(terrain).unwrap().report();
    assert!(failed.upload_bytes > 0);
    assert_eq!(failed.resident, 6);

    core.feature_mut(abort).unwrap().0 = false;
    let mut peak_stitches = 0;
    let mut peak_stitch_difference = 0;
    for i in 2..=64 {
        let offset = f64::from(i) * 0.0015 - 0.045;
        let rendered = draw(&mut core, i, offset).unwrap();
        assert_eq!(rendered.gpu_errors, 0, "{:?}", core.take_gpu_errors());
        let report = core.feature(terrain).unwrap().report();
        assert_eq!(report.failures, 0);
        assert_eq!(report.drawn, report.selected);
        assert_eq!(report.deepest, report.selected_deepest);
        assert_eq!(report.balance_coarsened, 0);
        assert_eq!(report.drawn_error_pixels, report.selected_error_pixels);
        assert!(report.upload_bytes <= settings.upload_bytes);
        if i == 2 {
            assert_eq!(report.deepest, 0, "one child cannot replace a parent");
            assert_eq!(report.resident, 7);
        }
        peak_stitches = peak_stitches.max(report.stitched);
        peak_stitch_difference = peak_stitch_difference.max(report.max_stitch_difference);
        if report.stitched != 0 {
            let pixels = device.read_texture_rgba8(&target).unwrap();
            let holes = pixels
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[..3] == [0, 0, 0] || px[3] != 255)
                .count();
            assert_eq!(holes, 0, "unexpected uncovered pixels on frame {i}");
        }
    }
    assert!(
        peak_stitches > 0,
        "the frame path must exercise a mixed-resolution seam"
    );
    assert!(
        peak_stitch_difference > 1,
        "the frame path must exercise an exact multi-level seam"
    );
    let report = core.feature(terrain).unwrap().report();
    assert!(report.deepest >= 2);
    assert!(report.resident_deepest >= report.deepest);
    assert!(report.drawn_error_pixels >= report.selected_error_pixels);
    // The remaining requests are mesh-upload work, not missing elevation pages: the inline
    // host completes every read before the next prepare, and the test uploads one patch per frame.
    if report.requests != 0 {
        assert_eq!(report.pending_pages, 0);
        assert!(report.upload_bytes > 0);
    }

    core.feature_mut(terrain).unwrap().diagnostic_levels = false;
    let lit = draw(&mut core, 65, 0.0).unwrap();
    assert_eq!(lit.gpu_errors, 0, "{:?}", core.take_gpu_errors());
    let pixels = device.read_texture_rgba8(&target).unwrap();
    assert!(
        pixels.as_chunks::<4>().0.iter().any(|pixel| pixel[1] > 10),
        "shared direct lighting should illuminate the terrain"
    );
    pixels
}
