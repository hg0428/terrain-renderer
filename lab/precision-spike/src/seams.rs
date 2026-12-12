//! Probe the shared vertices of independently encoded terrain patches on the GPU.
mod grid;

use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use gpu::*;
use grid::{Address, Grid};
use lod::{CubeFace, Edge, TileKey};
use precision::{GpuPos, shift_for_extent};
use terrain::{EdgeMask, Layout, patch_indices};

type Experiment = std::result::Result<(), Box<dyn std::error::Error>>;
const Q: u32 = 16;
const RADIUS: f64 = 6_371_000.0;
const MODES: [&str; 8] = ["exact", "float", "shifted", "lossless", "page-u16", "shared-mm", "grid", "grid-split"];
const W: u32 = 960;
const H: u32 = 540;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Sample {
    reference: GpuPos,
    origin: GpuPos,
    camera: GpuPos,
    page_height: GpuPos,
    mm_height: GpuPos,
    pad: [u32; 2],
    local: [i32; 4],
    offset: [f32; 4],
    address: Address,
}

const _: () = assert!(size_of::<Sample>() == 176);

// Continuous in body coordinates, including across cube faces. The short waves
// give sub-centimetre detail on top of a rolling snow drift.
fn height(dir: DVec3) -> f64 {
    let p = dir * RADIUS;
    let drift = (p.y * 0.018 + p.z * 0.009).sin();
    f64::from((2860.37 + 2.3 * drift + 0.007 * (p.z * 0.51).cos()) as f32)
}

fn fixed(p: DVec3) -> GpuPos {
    GpuPos::from_f64(p).expect("Earth-sized synthetic surface")
}

struct Patch {
    key: TileKey,
    origin: GpuPos,
    shift: u32,
    min: f64,
    step: f64,
}

impl Patch {
    fn new(key: TileKey) -> Self {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut extent = 0.0f64;
        let center = key.sample(Q / 2, Q / 2, Q).unwrap();
        let anchor = center * (RADIUS + height(center));
        for y in 0..=Q {
            for x in 0..=Q {
                let dir = key.sample(x, y, Q).unwrap();
                let h = height(dir);
                min = min.min(h);
                max = max.max(h);
                extent = extent.max((dir * (RADIUS + h) - anchor).abs().max_element());
            }
        }
        // Allow one metre for rounding the two positions and aligning the anchor.
        let shift = shift_for_extent(extent + 1.0).unwrap();
        Self { key, origin: fixed(anchor).align(shift), shift, min, step: (max - min) / 65535.0 }
    }

    fn sample(&self, grid: &mut Grid, x: u32, y: u32, camera: GpuPos) -> Sample {
        let dir = self.key.sample(x, y, Q).unwrap();
        let h = height(dir);
        let reference = fixed(dir * (RADIUS + h));
        let local = self.origin.local_offset(reference, self.shift).unwrap();
        let offset = reference.relative_to_f64(self.origin).as_vec3();
        let page = if self.step > 0.0 {
            self.min + ((h - self.min) / self.step).round() * self.step
        } else {
            self.min
        };
        Sample {
            address: grid.address(self.key, x, y, h as f32),
            reference, origin: self.origin, camera,
            page_height: fixed(dir * (RADIUS + page)),
            mm_height: fixed(dir * (RADIUS + (h * 1000.0).round() / 1000.0)),
            pad: [0; 2],
            local: local.extend(self.shift as i32).to_array(),
            offset: offset.extend(0.0).to_array(),
        }
    }
}

fn edge_xy(edge: Edge, along: u32, last: u32) -> (u32, u32) {
    match edge {
        Edge::MinU => (0, along),
        Edge::MaxU => (last, along),
        Edge::MinV => (along, 0),
        Edge::MaxV => (along, last),
    }
}

// Enumerate every fine patch touching the coarse edge, including both ends.
// TileKey::neighbor returns matching sample order even at cube boundaries.
fn pairs(grid: &mut Grid) -> Vec<Sample> {
    let mut samples = Vec::new();
    for level in [0, 6, 10, 11, 12, 13, 16, 20] {
        let count = 1u32 << level;
        for face in CubeFace::ALL {
            for edge in Edge::ALL {
                let (x, y) = edge_xy(edge, count / 3, count - 1);
                let boundary = TileKey::new(face, level, x, y).unwrap();
                let interior = TileKey::new(face, level, count / 2, count / 2).unwrap();
                for key in std::iter::once(boundary).chain((level > 0).then_some(interior)) {
                    let coarse = Patch::new(key);
                    let (other, shared) = key.neighbor(edge);
                    let (ox, oy) = other.xy();
                    for gap in 0..=4 {
                        let ratio = 1 << gap;
                        for part in 0..ratio {
                            let (dx, dy) = edge_xy(shared, part, ratio - 1);
                            let child = TileKey::new(other.face(), level + gap,
                                ox * ratio + dx, oy * ratio + dy).unwrap();
                            let fine = Patch::new(child);
                            for i in 0..=Q / ratio {
                                let (ax, ay) = edge_xy(edge, part * (Q / ratio) + i, Q);
                                let (bx, by) = edge_xy(shared, i * ratio, Q);
                                let dir = key.sample(ax, ay, Q).unwrap();
                                let point = dir * (RADIUS + height(dir));
                                for distance in [0.3, 100.0, 32_000.0] {
                                    let cam = fixed(point + dir * distance + DVec3::new(0.13, -0.27, 0.03));
                                    let a = coarse.sample(grid, ax, ay, cam);
                                    let b = fine.sample(grid, bx, by, cam);
                                    assert_eq!(a.reference, b.reference, "{key:?} {child:?}");
                                    samples.extend([a, b]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    samples
}

fn input(device: &Device, bytes: &[u8], usage: BufferUsage) -> Result<Buffer> {
    device.create_buffer_init(&BufferDesc {
        label: "seam inputs", size: 0, usage, pool: MemoryPool::BUFFERS,
    }, bytes)
}

// The edge sweep deliberately hits dyadic boundaries. Also exercise interior
// samples, including heights that exceed the range of an unshifted local offset.
fn interior(grid: &mut Grid, samples: &mut Vec<Sample>) {
    let mut state = 0x4412_6b93u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for face in CubeFace::ALL {
        for level in [8, 13, 16, 20, 24, 30] {
            for n in 0..512 {
                let count = 1 << level;
                let key = TileKey::new(face, level, next() % count, next() % count).unwrap();
                let (x, y) = (next() % (Q + 1), next() % (Q + 1));
                let dir = key.sample(x, y, Q).unwrap();
                let h = match n % 4 {
                    0 => -11_000.0,
                    1 => 9_000.0,
                    _ => (next() as f64 / u32::MAX as f64 * 20_000.0 - 11_000.0) as f32,
                };
                let position = dir * (RADIUS + f64::from(h));
                // Only the full reference and grid path are scored for this sweep.
                samples.push(Sample {
                    reference: fixed(position),
                    camera: fixed(position + dir * 2.0),
                    address: grid.address(key, x, y, h),
                    ..Sample::zeroed()
                });
            }
        }
    }
}

fn compare(device: &Device, shader: &Shader) -> Experiment {
    let mut grid = Grid::default();
    let mut samples = pairs(&mut grid);
    let paired = samples.len();
    interior(&mut grid, &mut samples);
    let cells = input(device, bytemuck::cast_slice(&grid.cells), BufferUsage::STORAGE)?;
    let src = input(device, bytemuck::cast_slice(&samples), BufferUsage::STORAGE)?;
    let layout = device.create_binding_layout(&BindingLayoutDesc {
        label: "edge pairs",
        entries: &[BindingKind::Storage { read_only: true }, BindingKind::Storage { read_only: true }, BindingKind::Storage { read_only: false }],
    })?;
    let pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
        label: "seam comparison", shader, entry: "compare", sets: &[&layout], immediate_size: 0,
    })?;
    let size = (samples.len() * MODES.len() * 16) as u64;
    let out = device.create_buffer(&BufferDesc {
        label: "paired positions", size, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        pool: MemoryPool::BUFFERS,
    })?;
    let set = device.create_binding_set(&layout, &[Binding::Buffer(&src), Binding::Buffer(&cells), Binding::Buffer(&out)])?;
    let mut enc = device.encoder("edge pairs");
    {
        let mut pass = enc.compute_pass("edge pairs", false);
        pass.set_pipeline(&pipeline);
        pass.set_binding_set(1, &set);
        pass.dispatch((samples.len() as u32).div_ceil(64), 1, 1);
    }
    device.submit(QueueKind::Compute, enc);
    let bytes = device.read_buffer(&out, 0, size)?;
    let all = bytemuck::cast_slice::<u8, [f32; 4]>(&bytes);
    let (positions, interior) = all.split_at(paired * MODES.len());
    let samples = &samples[..paired];
    for mode in [6, 7] {
        let mut errors = Vec::new();
        for row in interior.chunks_exact(MODES.len()) {
            let reference = glam::Vec4::from_array(row[0]);
            let grid = glam::Vec4::from_array(row[mode]);
            assert!(reference.is_finite() && grid.is_finite());
            errors.push(reference.distance(grid));
        }
        errors.sort_unstable_by(f32::total_cmp);
        let worst = *errors.last().unwrap();
        println!("{} global samples, {} error p50 {:.9} p99 {:.9} max {worst:.9} m",
            errors.len(), MODES[mode], errors[errors.len() / 2], errors[errors.len() * 99 / 100]);
        // Regression alarms for this synthetic sweep, not analytic error bounds.
        let limit = if mode == 6 { 0.002 } else { 0.00025 };
        if worst > limit {
            return Err(format!("{} error {worst} m exceeds {limit} m", MODES[mode]).into());
        }
    }
    println!("{} paired edge observations, {} local and {} full-width endpoints",
        samples.len() / 2, samples.iter().filter(|s| s.local[3] == 0).count(),
        samples.iter().filter(|s| s.local[3] != 0).count());
    for (mode, name) in MODES.iter().enumerate() {
        let mut mismatches = 0;
        let mut changed = 0;
        let mut worst = 0.0f32;
        let mut near_error = 0.0f32;
        for pair in positions.chunks_exact(2 * MODES.len()) {
            let a = pair[mode];
            let b = pair[MODES.len() + mode];
            assert!(a.iter().chain(&b).all(|v| v.is_finite()));
            mismatches += usize::from(a.map(f32::to_bits) != b.map(f32::to_bits));
            for row in pair.chunks_exact(MODES.len()) {
                let r = glam::Vec4::from_array(row[0]);
                if r.length() < 101.0 {
                    near_error = near_error.max(r.distance(glam::Vec4::from_array(row[mode])));
                }
                changed += usize::from(row[mode].map(f32::to_bits) != row[0].map(f32::to_bits));
            }
            worst = worst.max(glam::Vec4::from_array(a).distance(glam::Vec4::from_array(b)));
        }
        println!("{name:10} seam mismatches {mismatches:6}, max gap {worst:.9} m, changed endpoints {changed}, near error {near_error:.9} m");
        if matches!(mode, 0 | 3 | 5 | 6 | 7) && mismatches != 0 { return Err("shared edge mismatch".into()); }
        if mode == 3 && changed != 0 { return Err("lossless reconstruction mismatch".into()); }
        if matches!(mode, 1 | 2 | 4) && mismatches == 0 { return Err("negative control did not fail".into()); }
    }
    Ok(())
}

// Diagnostic sheet around an actual uncovered pixel. Keep texel boundaries
// visible and turn transparent clear pixels opaque magenta for image viewers.
fn gap_sheet(panels: &[Vec<u8>]) -> Experiment {
    let gap = panels[1].chunks_exact(4).position(|p| p[3] == 0).unwrap() as u32;
    let x = (gap % W).saturating_sub(80).min(W - 160);
    let y = (gap / W).saturating_sub(45).min(H - 90);
    let mut sheet = image::RgbImage::new(3 * 160, 90);
    for (k, pixels) in panels.iter().enumerate() {
        for j in 0..90 {
            for i in 0..160 {
                let index = (((j + y) * W + i + x) * 4) as usize;
                let rgb = image::Rgb([pixels[index], pixels[index + 1], pixels[index + 2]]);
                sheet.put_pixel(k as u32 * 160 + i, j, rgb);
            }
        }
    }
    image::imageops::resize(&sheet, 1440, 270, image::imageops::FilterType::Nearest)
        .save("target/precision-seams/edge-comparison.png")?;
    Ok(())
}

fn raster(device: &Device, shader: &Shader) -> Experiment {
    let layout = device.create_binding_layout(&BindingLayoutDesc {
        label: "snow", entries: &[BindingKind::Storage { read_only: true }, BindingKind::Storage { read_only: true }],
    })?;
    let pipeline = device.create_render_pipeline(&RenderPipelineDesc {
        label: "grazing snow", shader, vertex_entry: "snow_vs", fragment_entry: Some("snow_fs"),
        vertex_buffers: &[], targets: &[ColorTarget { format: Format::Rgba8Unorm, blend: Blend::Replace }],
        depth: None, primitive: Primitive { cull: Cull::None, ..Default::default() },
        sets: &[&layout], immediate_size: 16,
    })?;
    let target = device.create_texture(&TextureDesc::d2(
        "grazing snow", W, H, Format::Rgba8Unorm,
        TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC, MemoryPool::TARGETS,
    ))?;
    let mut holes = [0usize; MODES.len()];
    let mut macro_holes = [0usize; MODES.len()];
    let mut changed = [0usize; MODES.len()];
    let mut max_delta = [0u8; MODES.len()];
    let mut squared_error = [0u64; MODES.len()];
    let mut frames = 0;
    let mut peak = 0;
    let mut comparison = Vec::new();
    for level in [10, 11, 12, 16] {
        let mid = 1 << (level - 1);
        let left = TileKey::new(CubeFace::PosX, level, mid - 1, mid).unwrap();
        let right = left.neighbor(Edge::MaxU).0;
        let center = left.sample(Q, Q / 2, Q).unwrap();
        let camera = fixed(center * (RADIUS + height(center)) + DVec3::new(3.0, 0.03, -0.04));
        let span = (left.sample(Q, Q, Q).unwrap().z * RADIUS) as f32;
        for gap in 0..=4 {
            let ratio = 1 << gap;
            let mut grid = Grid::default();
            let mut vertices = Vec::new();
            let mut indices = Vec::new();
            let mut append = |key, mask| {
                let patch = Patch::new(key);
                let start = vertices.len() as u32;
                let layout = Layout::new(RADIUS, Q).unwrap();
                indices.extend(patch_indices(layout, mask).into_iter().map(|i| start + i));
                for y in 0..=Q {
                    for x in 0..=Q {
                        vertices.push(patch.sample(&mut grid, x, y, camera));
                    }
                }
            };
            append(left, EdgeMask::default());
            let (rx, ry) = right.xy();
            for part in 0..ratio {
                let key = TileKey::new(right.face(), level + gap, rx * ratio, ry * ratio + part).unwrap();
                append(key, EdgeMask::default().with_difference(Edge::MinU, gap));
            }
            let src = input(device, bytemuck::cast_slice(&vertices), BufferUsage::STORAGE)?;
            let idx = input(device, bytemuck::cast_slice(&indices), BufferUsage::INDEX)?;
            let cells = input(device, bytemuck::cast_slice(&grid.cells), BufferUsage::STORAGE)?;
            let set = device.create_binding_set(&layout, &[Binding::Buffer(&src), Binding::Buffer(&cells)])?;
            // The crop stays inside the finest strip, even at 16:1.
            let phases = [0.0, 0.25, 0.5, 0.75];
            let crops = phases.map(|phase| (phase, false));
            // Stress pixel coverage independently of the ordinary grazing-light
            // error metric. A half-metre crop magnifies sub-mm differences.
            for (phase, zoom) in crops.into_iter().chain(phases.map(|p| (p, true))) {
                let width = if zoom { 0.25 } else { 0.85 * span / ratio as f32 };
                let height = width * H as f32 / W as f32;
                let mut pan = phase * 2.0 * width / W as f32;
                if zoom {
                    pan -= camera.to_f64().y as f32;
                } else {
                    frames += 1;
                }
                let mut baseline = Vec::new();
                let mut keep = false;
                for (mode, name) in MODES.iter().enumerate() {
                    let mut enc = device.encoder("grazing light");
                    {
                        let mut pass = enc.render_pass(&RenderPassDesc {
                            label: "snow", color: &[ColorAttachment {
                                view: target.view(), load: Load::Clear([1.0, 0.0, 1.0, 0.0]), store: true,
                            }], depth: None, timed: false,
                        });
                        pass.set_pipeline(&pipeline);
                        pass.set_binding_set(1, &set);
                        pass.set_index_buffer(&idx, 0, IndexFormat::U32);
                        let params = [mode as u32, pan.to_bits(), width.to_bits(), height.to_bits()];
                        pass.set_immediates(0, bytemuck::cast_slice(&params));
                        pass.draw_indexed(0..indices.len() as u32, 0, 0..1);
                    }
                    device.submit(QueueKind::Graphics, enc);
                    let pixels = device.read_texture_rgba8(&target)?;
                    let uncovered = pixels.chunks_exact(4).filter(|p| p[3] == 0).count();
                    if zoom {
                        if mode == 0 {
                            baseline = pixels;
                        } else if mode == 1 && uncovered > peak {
                            peak = uncovered;
                            keep = true;
                            comparison = vec![std::mem::take(&mut baseline), pixels];
                            println!("float gap peak {peak} pixels, level {level}, ratio {ratio}, phase {phase}");
                        } else if keep && mode == 7 {
                            comparison.push(pixels);
                        }
                        macro_holes[mode] += uncovered;
                        continue;
                    }
                    holes[mode] += uncovered;
                    if level == 16 && gap == 1 && phase == 0.5 {
                        image::save_buffer(format!("target/precision-seams/{name}.png"),
                            &pixels, W, H, image::ColorType::Rgba8)?;
                    }
                    if mode == 0 {
                        baseline = pixels;
                    } else {
                        for (a, b) in pixels.chunks_exact(4).zip(baseline.chunks_exact(4)) {
                            if a == b { continue; }
                            changed[mode] += 1;
                            for channel in 0..3 {
                                let delta = a[channel].abs_diff(b[channel]);
                                max_delta[mode] = max_delta[mode].max(delta);
                                squared_error[mode] += u64::from(delta).pow(2);
                            }
                        }
                    }
                }
            }
        }
    }
    if peak != 0 {
        gap_sheet(&comparison)?;
    }
    println!("{frames} ordinary and {frames} macro crops per mode at {W}x{H}");
    for (mode, name) in MODES.iter().enumerate() {
        let rms = (squared_error[mode] as f64 / f64::from(3 * W * H * frames)).sqrt();
        println!("{name:10} uncovered {}, macro holes {}, changed {}, RGB8 max {}, RMS {rms:.6}",
            holes[mode], macro_holes[mode], changed[mode], max_delta[mode]);
    }
    if changed[5] == 0 || changed[4] == 0 {
        return Err("grazing light failed to expose height quantization".into());
    }
    if [0, 3, 6, 7].iter().any(|&m| holes[m] != 0 || macro_holes[m] != 0) || changed[3] != 0 {
        return Err("reference coverage or lossless raster parity failed".into());
    }
    Ok(())
}

pub fn run() -> Experiment {
    std::fs::create_dir_all("target/precision-seams")?;
    let device = Device::new(&DeviceDesc::default())?;
    println!("{} {:?}", device.caps().adapter.name, device.caps().adapter.backend);
    let source = format!("{}\n{}", include_str!("seams.wgsl"), precision::WGSL);
    let shader = device.create_shader(&ShaderDesc { label: "terrain seams", source: &source })?;
    compare(&device, &shader)?;
    raster(&device, &shader)?;
    let errors = device.take_errors();
    if !errors.is_empty() { return Err(format!("device errors: {errors:?}").into()); }
    Ok(())
}
