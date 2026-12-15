use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

use glam::{DMat3, DQuat, DVec3};
use host::StdIo;
use lighting::{DirectionalLight, Illuminance, LightShadows, Lighting, Source};
use render_core::determinism::{Seed, SimTime};
use render_core::gpu::{Device, DeviceDesc, Features, Format, MemoryPool, TextureDesc, TextureUsage};
use render_core::graph::{Attach, FrameGraph, PassContext};
use render_core::precision::Pose;
use render_core::{
    BuildContext, Camera, FeatureError, FrameDesc, Phase, Placement, Projection, RegisterContext,
    RenderFeature, Renderer, RendererDesc, SpaceDesc, SpaceMotion, Target, ViewDesc,
};
use terrain::{
    ElevationAsset, Layout, PlanetTerrain, SnowState, TerrainSettings, TerrainSurface, cook,
};

struct Temp(PathBuf);

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn elevation_asset(state: Option<SnowState>) -> (Arc<ElevationAsset>, Temp) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let temporary = Temp(std::env::temp_dir().join(format!(
        "terrain-render-{}-{stamp}-{seq}",
        std::process::id()
    )));
    std::fs::create_dir(&temporary.0).unwrap();
    let directory = temporary.0.join("elevation");
    let layout = Layout::new(150_000.0, 8).unwrap();
    let height = |dir: DVec3| 750.0 * (13.0 * dir.x).sin() * (9.0 * dir.y + dir.z * 14.0).sin();
    if let Some(snow) = state {
        cook::bake_surface(
            &directory,
            layout,
            3,
            |dir| TerrainSurface {
                // Above the legacy snow line. Authored bare columns must still expose rock.
                ground_m: 5000.0 + height(dir) as f32,
                snow,
            },
            |_| true,
        )
        .unwrap();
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
    render_crossing(None, false);
}

// A changed vertex stride must preserve seams and deliver authored depth to the lit material.
#[test]
fn snow_survives_abandoned_uploads_and_stitched_draws() {
    let bare = render_crossing(Some(SnowState::BARE), true);
    let snow = render_crossing(
        Some(SnowState {
            depth_m: 1.25,
            density_kg_m3: 300.0,
            grain_radius_m: 0.0003,
            crust: 0.25,
        }),
        true,
    );
    let mean_green = |pixels: &[u8]| {
        pixels.chunks_exact(4).map(|p| f64::from(p[1])).sum::<f64>() / (pixels.len() / 4) as f64
    };
    assert!(
        mean_green(&snow) > mean_green(&bare) + 20.0,
        "authored snow should cover the rocky terrain"
    );
}

// An unconfigured regional frame used to drop all optics and paint a depth ramp.
#[test]
fn grain_changes_authored_snow_even_without_a_detail_region() {
    let draw = |grain_radius_m| {
        render_crossing(
            Some(SnowState {
                depth_m: 0.012,
                density_kg_m3: 350.0,
                grain_radius_m,
                crust: 0.2,
            }),
            false,
        )
    };
    let fine = draw(0.00015);
    let coarse = draw(0.0015);
    let sum = |pixels: &[u8]| pixels.chunks_exact(4).map(|p| u64::from(p[1])).sum::<u64>();
    assert!(
        sum(&fine) > sum(&coarse),
        "fine grains scatter more light in a thin layer"
    );
}

fn render_crossing(state: Option<SnowState>, alpine: bool) -> Vec<u8> {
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
    let lighting = Lighting::new();
    lighting.queue().create(DirectionalLight {
        source: Source::Direction {
            space,
            toward: DVec3::new(1.0, 1.2, 1.5),
        },
        illuminance: Illuminance::Lux(90_000.0),
        color: [1.0; 3],
        shadows: Some(LightShadows::default()),
    });
    core.add_feature(lighting).unwrap();
    let mut settings = TerrainSettings {
        // One resident page: bare ground, or ground plus the packed snow column.
        upload_bytes: (asset.layout().patch_len() * if state.is_some() { 12 } else { 4 }) as u64,
        ..TerrainSettings::default()
    };
    // A GPU-resident cut larger than the CPU cache used to stall at full occupancy.
    if state.is_none() {
        settings.heights.height_bytes = asset.layout().patch_len() * 4 * (6 + 4 * 3);
    }
    let radius = asset.layout().radius();
    let mut feature = PlanetTerrain::new(space, asset, settings);
    if alpine {
        let origin = DVec3::new(1.0, 1.0, 0.06).normalize() * radius;
        feature
            .set_alpine_region(origin, radius as f32, 0.065)
            .unwrap();
    }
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
                        position: radial
                            * (radius + if state.is_some() { 14_000.0 } else { 9_000.0 }),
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
    if state.is_none() {
        assert!(
            report.resident > 6 + 4 * 3,
            "GPU cut must outgrow the three CPU pages"
        );
    }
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

// Guards the reference tracer's input: the export must be the drawn cut (every patch, the
// raster's own stitched index patterns, vertices where the vertex stage puts them), and a
// frozen cut must not change while the camera moves.
#[test]
fn trace_export_is_the_drawn_cut_and_a_frozen_cut_stays() {
    let state = SnowState {
        depth_m: 1.25,
        density_kg_m3: 300.0,
        grain_radius_m: 0.0003,
        crust: 0.25,
    };
    let (asset, _archive) = elevation_asset(Some(state));
    let layout = asset.layout();
    let radius = layout.radius();
    let device = Device::new(&DeviceDesc::default()).expect("GPU with the common renderer features");
    let mut core = Renderer::new(&device, RendererDesc::default()).unwrap();
    let queue = core.queue();
    let space = queue.create_space(SpaceDesc {
        label: "planet".into(),
        parent: None,
        motion: SpaceMotion::Fixed(Pose::WORLD),
    });
    let view = queue.create_view();
    let lighting = Lighting::new();
    let lights = lighting.queue();
    let sun = lights.create(DirectionalLight {
        source: Source::Direction { space, toward: DVec3::new(1.0, 1.2, 1.5) },
        illuminance: Illuminance::Lux(90_000.0),
        color: [1.0; 3],
        shadows: Some(LightShadows::default()),
    });
    core.add_feature(lighting).unwrap();
    let settings = TerrainSettings {
        upload_bytes: (layout.patch_len() * 12 * 4) as u64,
        ..TerrainSettings::default()
    };
    let mut feature = PlanetTerrain::new(space, asset, settings);
    feature
        .set_alpine_region(DVec3::new(1.0, 1.0, 0.06).normalize() * radius, radius as f32, 0.065)
        .unwrap();
    let terrain = core.add_feature(feature).unwrap();
    let path = if device.caps().features.contains(Features::RAY_QUERY) {
        Some(core.add_feature(trace::PathTracer::new(trace::PathSettings {
            samples_per_frame: 1,
            target_samples: 4,
            max_bounces: 1,
            sky_steps: 1,
            ..trace::PathSettings::default()
        })).unwrap())
    } else {
        None
    };
    let format = Format::Rgba8UnormSrgb;
    core.add_feature(post::Tonemap::new(&[format], post::Display::default())).unwrap();
    let target = device
        .create_texture(&TextureDesc::d2(
            "trace export capture",
            192,
            120,
            format,
            TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
            MemoryPool::TARGETS,
        ))
        .unwrap();
    let camera_at = |offset: f64| {
        let radial = DVec3::new(1.0 + offset, 1.0 - offset, 0.06).normalize();
        let right = DVec3::Z.cross(radial).normalize();
        let up = radial.cross(right);
        (radial * (radius + 14_000.0), DQuat::from_mat3(&DMat3::from_cols(right, up, radial)))
    };
    let draw = |core: &mut Renderer, idx: u32, offset: f64| {
        let (position, rotation) = camera_at(offset);
        core.render(&FrameDesc {
            time: SimTime(f64::from(idx) / 60.0),
            seed: Seed(0),
            views: &[ViewDesc {
                view,
                camera: Camera {
                    placement: Placement { space, position, rotation },
                    projection: Projection::Perspective { fov_y: 54_f32.to_radians(), near: 1.0 },
                    ev100: 14.0,
                },
                target: Target::Texture(&target),
                viewport: None,
                layers: !0,
            }],
        })
    };
    for i in 0..48 {
        let rendered = draw(&mut core, i, f64::from(i) * 0.0015 - 0.045).unwrap();
        assert_eq!(rendered.gpu_errors, 0, "{:?}", core.take_gpu_errors());
    }
    let held = core.feature(terrain).unwrap().report();
    assert!(held.stitched > 0 && held.deepest >= 2, "the cut must be mixed resolution");

    // Freeze, move the camera, and export from the new position.
    core.feature_mut(terrain).unwrap().set_frozen(true);
    for i in 48..60 {
        let rendered = draw(&mut core, i, 0.03).unwrap();
        assert_eq!(rendered.gpu_errors, 0, "{:?}", core.take_gpu_errors());
    }
    core.feature_mut(terrain).unwrap().request_trace_export(0);
    let exported = draw(&mut core, 60, 0.03).unwrap();
    assert_eq!(exported.gpu_errors, 0, "{:?}", core.take_gpu_errors());
    let frozen = core.feature(terrain).unwrap().report();
    assert_eq!((frozen.drawn, frozen.resident, frozen.deepest), (held.drawn, held.resident, held.deepest));
    assert_eq!(frozen.staged_meshes, 0, "a frozen cut stages nothing");

    let geometry = core.feature(terrain).unwrap().trace_geometry().expect("an exported cut");
    let (vertices, attributes, indices) = (&geometry.vertices, &geometry.attributes, &geometry.indices);
    let points = (layout.quads() as usize + 1).pow(2);
    assert_eq!(geometry.vertex_count as usize, held.drawn * points, "every drawn patch is exported");
    assert!(geometry.triangle_count as u64 <= held.cost_triangles, "stitching only removes triangles");
    eprintln!(
        "trace export: {} patches, {} vertices, {} triangles (draw cost {})",
        held.drawn, geometry.vertex_count, geometry.triangle_count, held.cost_triangles
    );

    let floats = |bytes: Vec<u8>| bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
    let n = geometry.vertex_count as usize;
    let positions = floats(device.read_buffer(vertices, 0, n as u64 * 12).unwrap());
    let attrs = floats(device.read_buffer(attributes, 0, n as u64 * 64).unwrap());
    let triangles = device.read_buffer(indices, 0, u64::from(geometry.triangle_count) * 12).unwrap();
    let triangles: Vec<u32> = triangles.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();

    // Positions are camera relative in world axes: add the camera to get body coordinates, whose
    // distance from the centre is the sphere plus the separately stored ground plus snow depth.
    let (camera, _) = camera_at(0.03);
    let (mut worst, mut farthest) = (0.0f64, 0.0f64);
    for v in 0..n {
        let r = DVec3::new(positions[3 * v].into(), positions[3 * v + 1].into(), positions[3 * v + 2].into());
        farthest = farthest.max(r.length());
        let p = camera + r;
        let (height, depth) = (f64::from(attrs[16 * v + 3]), f64::from(attrs[16 * v + 4]));
        worst = worst.max((p.length() - radius - height - depth).abs());
        let radial = DVec3::new(attrs[16 * v].into(), attrs[16 * v + 1].into(), attrs[16 * v + 2].into());
        assert!((radial.length() - 1.0).abs() < 1e-5 && radial.dot(p.normalize()) > 0.999, "radial of vertex {v}");
    }
    // Camera-relative f32 positions carry a few spacings at the farthest vertex.
    let tolerance = 4.0 * f64::from(f32::EPSILON) * farthest;
    eprintln!("trace export: worst |p| - (R + ground + snow) = {worst:.5} m (tolerance {tolerance:.5}) over {n} vertices");
    assert!(worst < tolerance, "exported positions disagree with the resident pages by {worst} m");

    // Every patch's triangles are one of the raster's stitch patterns, rebased to its own vertices.
    let mut patterns = std::collections::HashSet::new();
    let levels = layout.quads().trailing_zeros() as u8;
    for code in 0..(u32::from(levels) + 1).pow(4) {
        let mut mask = terrain::EdgeMask::default();
        for (k, edge) in lod::Edge::ALL.into_iter().enumerate() {
            let d = (code / (u32::from(levels) + 1).pow(k as u32)) % (u32::from(levels) + 1);
            mask = mask.with_difference(edge, d as u8);
        }
        patterns.insert(terrain::patch_indices(layout, mask));
    }
    let mut per_patch = vec![Vec::new(); held.drawn];
    for &index in &triangles {
        assert!((index as usize) < n);
        per_patch[index as usize / points].push(index % points as u32);
    }
    for (p, local) in per_patch.iter().enumerate() {
        assert!(patterns.contains(local), "patch {p} indices are not a raster index pattern");
    }
    assert_eq!(per_patch.iter().map(Vec::len).sum::<usize>(), triangles.len());

    // Guards the production terrain `trace::hit` micro-relief surface link: a descriptor or
    // interface mismatch fails pipeline creation here rather than first in an explorer capture.
    if let Some(path) = path {
        core.feature_mut(path).unwrap().set_geometry(geometry.clone());
        for i in 61..69 {
            let rendered = draw(&mut core, i, 0.03).unwrap();
            assert_eq!(rendered.gpu_errors, 0, "{:?}", core.take_gpu_errors());
        }
        let tracer = core.feature(path).unwrap();
        let report = tracer.report();
        assert_eq!(report.samples, 4);
        assert_eq!(report.triangles, geometry.triangle_count);
        let coverage = tracer.read_coverage(&device).unwrap();
        assert!(coverage.traced > 0, "the acceleration structure missed every primary ray");
        assert!(
            u64::from(coverage.disagree) * 100 <= u64::from(coverage.raster),
            "traced coverage disagrees with the raster: {coverage:?}"
        );
        let image = tracer.read_mean(&device).unwrap();
        // Metal once reported successful dispatches but wrote components of the normal as
        // radiance. A white sun over this day-side cut must light all channels across the cut.
        let lit = image.mean.iter().filter(|rgb| rgb.iter().all(|&x| x > 1.0)).count();
        eprintln!("production trace: {coverage:?}, {lit} lit pixels");
        assert!(lit * 2 > image.mean.len(), "implausible day-side radiance");
        assert!(image.std_error.iter().all(|s| s.is_finite() && *s >= 0.0));
        // No camera change: removing the only source must invalidate the integrated daylight.
        lights.remove(sun);
        for i in 69..71 {
            let rendered = draw(&mut core, i, 0.03).unwrap();
            assert_eq!(rendered.gpu_errors, 0, "{:?}", core.take_gpu_errors());
        }
        let tracer = core.feature(path).unwrap();
        assert_eq!((tracer.report().samples, tracer.report().restarts), (2, 1));
        let dark = tracer.read_mean(&device).unwrap();
        assert!(dark.mean.iter().all(|&rgb| rgb == [0.0; 3]));
        assert!(dark.std_error.iter().all(|&s| s == 0.0));

        // A world export once overlaid parents on fine tiles or left holes. Check the actual
        // GPU triangles across BLAS boundaries, not just the CPU list of selected keys.
        let feature = core.feature_mut(terrain).unwrap();
        feature.set_frozen(false);
        feature.begin_world_trace(0);
        let mut frame = 71;
        while core.feature(terrain).unwrap().world_trace_blocked() != 0 {
            assert!(frame < 240, "the small, fully resident planet did not reach a complete cut");
            let rendered = draw(&mut core, frame, 0.03).unwrap();
            assert_eq!(rendered.gpu_errors, 0, "{:?}", core.take_gpu_errors());
            frame += 1;
        }
        core.feature_mut(terrain).unwrap().arm_world_trace();
        let rendered = draw(&mut core, frame, 0.03).unwrap();
        assert_eq!(rendered.gpu_errors, 0, "{:?}", core.take_gpu_errors());
        let world = core.feature(terrain).unwrap().trace_geometry().unwrap();
        assert_eq!(world.mode, trace::TraceMode::World);
        assert_eq!((world.absent_skirt, world.absent_far), (0, 0));
        assert!(world.ranges.len() > 1 && world.generation > geometry.generation);
        let vertices = device.read_buffer(&world.vertices, 0, u64::from(world.vertex_count) * 12).unwrap();
        let positions: &[[f32; 3]] = bytemuck::cast_slice(&vertices);
        let indices = device.read_buffer(&world.indices, 0, u64::from(world.triangle_count) * 12).unwrap();
        let triangles: &[u32] = bytemuck::cast_slice(&indices);
        // Each BLAS is its own manifold. Shared world boundaries reuse positions across
        // patches, so a global edge set would see duplicate oriented seams that are normal.
        for (r, range) in world.ranges.iter().enumerate() {
            let start = range.first_index as usize;
            let end = start + range.index_count as usize;
            assert_eq!(range.index_count % 3, 0);
            let mut edges = std::collections::HashSet::new();
            for tri in triangles[start..end].chunks_exact(3) {
                let corners = [tri[0], tri[1], tri[2]].map(|i| {
                    assert!(i < range.vertex_count, "patch {r}: index {i} outside BLAS");
                    let p = positions[(range.first_vertex + i) as usize];
                    assert!(p.iter().all(|x| x.is_finite()), "patch {r}: non-finite position");
                    i
                });
                for (from, to) in [(corners[0], corners[1]), (corners[1], corners[2]), (corners[2], corners[0])] {
                    assert_ne!(from, to, "patch {r}: collapsed edge");
                    assert!(edges.insert((from, to)), "patch {r}: duplicate oriented edge");
                }
            }
            let open = edges.iter().filter(|&&(a, b)| !edges.contains(&(b, a))).count();
            assert!(open > 0, "patch {r}: a closed surface with no boundary is not a terrain patch");
        }
        let generation = world.generation;
        let instances = world.ranges.len() as u32;
        let triangles_n = world.triangle_count;
        core.feature_mut(path).unwrap().set_geometry(world);
        for i in frame + 1..=frame + 6 {
            let rendered = draw(&mut core, i, 0.03001).unwrap();
            assert_eq!(rendered.gpu_errors, 0, "{:?}", core.take_gpu_errors());
        }
        let tracer = core.feature(path).unwrap();
        assert_eq!(tracer.report().instances, instances);
        assert_eq!(tracer.report().generation, generation);
        assert!(tracer.converged());
        let coverage = tracer.read_coverage(&device).unwrap();
        eprintln!("closed world: {instances} instances, {triangles_n} triangles, {coverage:?}");
        assert_eq!(coverage.disagree, 0, "world trace after moving the camera");
        assert!(coverage.traced > 0 && coverage.traced == coverage.raster);
        assert_eq!(core.feature(terrain).unwrap().trace_geometry().unwrap().generation, generation);
    }
}
