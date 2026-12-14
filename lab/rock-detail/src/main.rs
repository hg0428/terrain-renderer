//! Phase 4.1 `lab/rock-detail` experiment.
//!
//! Answers two engineering questions on the M3 Max GPU (all shader maths live once in WESL,
//! checked by `ShaderLibrary::shader_checked` for zero implicit derivatives / lane ops):
//!   1. Mid/far rock relief cost & zoom stability at 1920x1080:
//!      (A) Pure 3D scale-continuous procedural detail + aggregate directional moments vs.
//!      (B1/B2) 3D macro/meso + Mikkelsen JCGT 2022 hex-tiled 512x512 RGBA8 micro-detail.
//!   2. Directional micro-shadowing accuracy & 1080p GPU cost:
//!      64-step dense heightfield ground truth vs. current isotropic `rock_micro_vis` heuristic
//!      vs. proposed 3-tap directional horizon micro-shadowing (plus parameter sweep).

use std::path::Path;

use bytemuck::{Pod, Zeroable};
use gpu::{
    AddressMode, Binding, BindingKind, BindingLayoutDesc, BindingSet, Buffer, BufferDesc,
    BufferUsage, ComputePipeline, ComputePipelineDesc, Device, DeviceDesc, Filter, Format,
    MemoryPool, QueueKind, SamplerDesc, Texture, TextureDesc, TextureDimension, TextureUsage,
    Timing,
};
use image::{ImageBuffer, Rgb};
use render_core::ShaderLibrary;
use render_core::shaders::compose::Link;

const BENCH_W: u32 = 1920;
const BENCH_H: u32 = 1080;
const BENCH_RUNS: usize = 25;
const PATCH_RES: u32 = 256;
const PATCH_SIZE_M: f32 = 40.0;
const MS_GRID: u32 = 512;
const MS_DOMAIN_M: f32 = 12.0;
const MS_FEATURE_SCALE: f32 = 1.2;

const HEX_TEX_SIZE: u32 = 512;
const HEX_MIP_LEVELS: u32 = 10; // 512 -> 256 -> ... -> 1
const TARGET_HEX_MEAN_CAVITY: f32 = 0.878;

const BENCH_WESL: &str = include_str!("bench.wesl");
const MICROSHADOW_WESL: &str = include_str!("microshadow.wesl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BenchParams {
    mode: u32,
    width: u32,
    height: u32,
    tex_id: u32,
    smp_id: u32,
    supersample: u32,
    pad0: u32,
    pad1: u32,
    footprint_m: f32,
    patch_size_m: f32,
    shift_x: f32,
    shift_y: f32,
    sun_dir: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MicroShadowParams {
    width: u32,
    height: u32,
    tap_count: u32,
    use_cavity_floor: u32,
    feature_scale: f32,
    domain_m: f32,
    penumbra_k: f32,
    max_darken: f32,
    steps: [f32; 4],
    weights: [f32; 4],
    sun_local: [f32; 4],
}

// ---- Seamless 512x512 chipped-stone RGBA8 texture synthesis + full mip chain ----

fn hash2i_periodic(x: i32, y: i32, period: i32, seed: u32) -> u32 {
    let wx = x.rem_euclid(period) as u32;
    let wy = y.rem_euclid(period) as u32;
    let mut h = seed ^ wx.wrapping_mul(0x8da6b343) ^ wy.wrapping_mul(0xd8163841);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a2d39);
    h ^= h >> 15;
    h
}

fn hash_u01(h: u32) -> f32 {
    (h & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
}

/// Toroidal 2D Voronoi returning (edge_dist_f2_minus_f1, cell_height, cell_slope_x, cell_slope_y).
fn periodic_voronoi_2d(u: f32, v: f32, cells: i32, seed: u32) -> (f32, f32, f32, f32) {
    let px = u * cells as f32;
    let py = v * cells as f32;
    let bx = px.floor() as i32;
    let by = py.floor() as i32;
    let fx = px - bx as f32;
    let fy = py - by as f32;

    let mut d1 = f32::INFINITY;
    let mut d2 = f32::INFINITY;
    let mut v1 = (0.0f32, 0.0f32);
    let mut v2 = (0.0f32, 0.0f32);
    let mut h1 = 0u32;

    for dy in -1..=1 {
        for dx in -1..=1 {
            let h = hash2i_periodic(bx + dx, by + dy, cells, seed);
            let rx = (h & 255) as f32 / 255.0 - 0.5;
            let ry = ((h >> 8) & 255) as f32 / 255.0 - 0.5;
            let cx = dx as f32 + 0.5 + rx * 0.86;
            let cy = dy as f32 + 0.5 + ry * 0.86;
            let ox = cx - fx;
            let oy = cy - fy;
            let d = ox * ox + oy * oy;
            if d < d1 {
                d2 = d1;
                v2 = v1;
                d1 = d;
                v1 = (ox, oy);
                h1 = h;
            } else if d < d2 {
                d2 = d;
                v2 = (ox, oy);
            }
        }
    }
    let sx = v2.0 - v1.0;
    let sy = v2.1 - v1.1;
    let sl = (sx * sx + sy * sy).sqrt();
    let edge_dist = if sl > 1e-4 { (0.5 * (d2 - d1) / sl).max(0.0) } else { 0.0 };
    let ch = hash_u01(h1) - 0.5;
    let gx = (hash_u01(h1 ^ 0x9e3779b9) - 0.5) * 0.65;
    let gy = (hash_u01(h1 ^ 0x85ebca6b) - 0.5) * 0.65;
    (edge_dist, ch, gx, gy)
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

struct SynthesizedMipChain {
    mips: Vec<Vec<u8>>,
    total_bytes: usize,
    mip0_mean_cav: f32,
    top_mip_cav: f32,
    seam_max_diff: f32,
}

/// Generates a seamless 512x512 chipped-stone RGBA8 texture (R,G = tangent slope derivatives,
/// B = micro-height, A = micro-cavity) and its complete 10-level box-filtered mipmap chain.
fn synthesize_chipped_stone_mips() -> SynthesizedMipChain {
    let n = HEX_TEX_SIZE as usize;
    let mut height = vec![0.0f32; n * n];
    let mut cav_raw = vec![1.0f32; n * n];

    for y in 0..n {
        let v = (y as f32 + 0.5) / n as f32;
        for x in 0..n {
            let u = (x as f32 + 0.5) / n as f32;
            // Multi-scale angular chipped Voronoi stone facets + micro-pitting (exact torus!)
            let (e0, h0, gx0, gy0) = periodic_voronoi_2d(u, v, 8, 0x11223344);
            let (e1, h1, gx1, gy1) = periodic_voronoi_2d(u, v, 20, 0x55667788);
            let (e2, h2, _, _) = periodic_voronoi_2d(u, v, 48, 0x99aabbcc);

            let c0 = 1.0 - smoothstep(0.0, 0.11, e0);
            let c1 = 1.0 - smoothstep(0.0, 0.13, e1);
            let c2 = 1.0 - smoothstep(0.0, 0.16, e2);

            // Chipped planar tilt + beveled edges + fine pitting
            let chip_h = (h0 * 0.52 + (gx0 * (u * 8.0).fract() + gy0 * (v * 8.0).fract()) * 0.12 - c0 * 0.38)
                + (h1 * 0.28 + (gx1 * (u * 20.0).fract() + gy1 * (v * 20.0).fract()) * 0.08 - c1 * 0.24)
                + (h2 * 0.14 - c2 * 0.11);

            height[y * n + x] = chip_h;
            let crev = (c0 * 0.62 + c1 * 0.42 + c2 * 0.20).clamp(0.0, 1.0);
            cav_raw[y * n + x] = (1.0 - crev * 0.72).clamp(0.18, 1.0);
        }
    }

    // Center height to exact zero mean and normalize cavity to exact TARGET_HEX_MEAN_CAVITY
    let h_mean = height.iter().sum::<f32>() / (n * n) as f32;
    for h in &mut height {
        *h -= h_mean;
    }
    let raw_c_mean = cav_raw.iter().sum::<f32>() / (n * n) as f32;
    let raw_dark_mean = (1.0 - raw_c_mean).max(1e-5);
    let target_dark = 1.0 - TARGET_HEX_MEAN_CAVITY;
    let dark_scale = target_dark / raw_dark_mean;
    for c in &mut cav_raw {
        *c = (1.0 - (1.0 - *c) * dark_scale).clamp(0.18, 1.0);
    }

    // Periodic central differences -> tangent slope derivatives (dh/du, dh/dv) in world units
    // Tile covers HEX_TILE_SIZE_M = 1.6 m, height scale = 0.065 m so micro slopes are realistic (~0.25 RMS)
    let height_m_scale = 0.065;
    let dx_m = 1.60 / n as f32;
    let mut mip0_f = vec![[0.0f32; 4]; n * n];
    for y in 0..n {
        let ym = (y + n - 1) % n;
        let yp = (y + 1) % n;
        for x in 0..n {
            let xm = (x + n - 1) % n;
            let xp = (x + 1) % n;
            let dh_dx = (height[y * n + xp] - height[y * n + xm]) * height_m_scale / (2.0 * dx_m);
            let dh_dy = (height[yp * n + x] - height[ym * n + x]) * height_m_scale / (2.0 * dx_m);
            let r = (0.5 + 0.5 * (dh_dx / 0.85).clamp(-1.0, 1.0)).clamp(0.0, 1.0);
            let g = (0.5 + 0.5 * (dh_dy / 0.85).clamp(-1.0, 1.0)).clamp(0.0, 1.0);
            let b = (0.5 + height[y * n + x] * 0.85).clamp(0.0, 1.0);
            let a = cav_raw[y * n + x];
            mip0_f[y * n + x] = [r, g, b, a];
        }
    }

    // Verify toroidal seam continuity across opposite edges
    let mut seam_max_diff = 0.0f32;
    for i in 0..n {
        for c in 0..4 {
            seam_max_diff = seam_max_diff.max((mip0_f[i * n][c] - mip0_f[i * n + (n - 1)][c]).abs());
            seam_max_diff = seam_max_diff.max((mip0_f[i][c] - mip0_f[(n - 1) * n + i][c]).abs());
        }
    }

    // Build complete 10-level box-filtered mip chain in float, then quantize each mip to RGBA8
    let mut mips = Vec::with_capacity(HEX_MIP_LEVELS as usize);
    let mut cur = mip0_f;
    let mut cur_w = n;
    let mut total_bytes = 0usize;
    let mip0_mean_cav = cur.iter().map(|p| p[3]).sum::<f32>() / cur.len() as f32;

    for _mip in 0..HEX_MIP_LEVELS {
        let mut bytes = Vec::with_capacity(cur_w * cur_w * 4);
        for px in &cur {
            for &ch in px {
                bytes.push((ch.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
        total_bytes += bytes.len();
        mips.push(bytes);
        if cur_w == 1 {
            break;
        }
        let next_w = cur_w / 2;
        let mut next = vec![[0.0f32; 4]; next_w * next_w];
        for y in 0..next_w {
            for x in 0..next_w {
                let mut sum = [0.0f32; 4];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let p = cur[(y * 2 + dy) * cur_w + (x * 2 + dx)];
                        for c in 0..4 {
                            sum[c] += p[c];
                        }
                    }
                }
                next[y * next_w + x] = [sum[0] * 0.25, sum[1] * 0.25, sum[2] * 0.25, sum[3] * 0.25];
            }
        }
        cur = next;
        cur_w = next_w;
    }

    let top_mip_cav = cur[0][3];
    SynthesizedMipChain {
        mips,
        total_bytes,
        mip0_mean_cav,
        top_mip_cav,
        seam_max_diff,
    }
}

fn upload_chipped_stone(device: &Device, chain: &SynthesizedMipChain) -> Texture {
    let tex = device
        .create_texture(&TextureDesc {
            label: "hex_chipped_stone_512",
            width: HEX_TEX_SIZE,
            height: HEX_TEX_SIZE,
            depth_or_layers: 1,
            mip_levels: HEX_MIP_LEVELS,
            dimension: TextureDimension::D2,
            format: Format::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            pool: MemoryPool::TEXTURES,
        })
        .expect("create chipped stone texture");
    for (mip, data) in chain.mips.iter().enumerate() {
        device
            .write_texture(&tex, mip as u32, data)
            .expect("upload mip");
    }
    tex
}

// ---- Timing helper (interleaved round-robin Metal command-buffer GPU markers) ----

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

struct TimingStats {
    median_ms: f64,
    p95_ms: f64,
    min_ms: f64,
    max_ms: f64,
    invalid_retries: usize,
}

fn benchmark_interleaved(
    device: &Device,
    pipeline: &ComputePipeline,
    empty_set: &BindingSet,
    sets: &[BindingSet],
    wg_x: u32,
    wg_y: u32,
    runs: usize,
) -> Vec<TimingStats> {
    let n = sets.len();
    let dispatch = |set: &BindingSet| {
        let mut enc = device.encoder("rock-detail bench");
        {
            let mut cp = enc.compute_pass("rock-detail pass", false);
            cp.set_pipeline(pipeline);
            cp.set_binding_set(1, set);
            cp.set_binding_set(2, empty_set);
            cp.set_binding_set(3, empty_set);
            cp.dispatch(wg_x, wg_y, 1);
        }
        device.submit(QueueKind::Graphics, enc)
    };

    // Warm up clocks & caches in round-robin order
    for _ in 0..4 {
        for set in sets {
            dispatch(set);
        }
    }
    device.wait_idle().expect("warmup idle");

    let mut times = vec![Vec::<f64>::new(); n];
    let mut invalid = vec![0usize; n];
    let max_invalid = runs * n * 4;

    while times.iter().any(|t| t.len() < runs) && invalid.iter().sum::<usize>() < max_invalid {
        let mut batch = Vec::with_capacity(n * 4);
        for _ in 0..4 {
            for (i, set) in sets.iter().enumerate() {
                batch.push((i, dispatch(set)));
            }
        }
        device.wait_idle().expect("batch idle");
        for (i, sub) in batch {
            if let Some(t) = device.submission_time(sub.number) {
                times[i].push(t.gpu_ms);
            } else {
                invalid[i] += 1;
            }
        }
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        times[i].truncate(runs);
        assert_eq!(
            times[i].len(),
            runs,
            "mode {i}: only {} valid GPU marker timings ({} invalid)",
            times[i].len(),
            invalid[i]
        );
        times[i].sort_by(f64::total_cmp);
        out.push(TimingStats {
            median_ms: percentile(&times[i], 0.50),
            p95_ms: percentile(&times[i], 0.95),
            min_ms: times[i][0],
            max_ms: *times[i].last().unwrap(),
            invalid_retries: invalid[i],
        });
    }
    out
}

fn read_vec4f_buffer(device: &Device, buf: &Buffer, count: usize) -> Vec<[f32; 4]> {
    let bytes = device
        .read_buffer(buf, 0, (count * 16) as u64)
        .expect("read_buffer");
    bytemuck::cast_slice::<u8, [f32; 4]>(&bytes).to_vec()
}

// ---- Question 1 Zoom-Sweep Statistics ----

struct PatchMetrics {
    mean_albedo: f64,
    mean_shaded: f64,
    mean_cavity: f64,
    mean_roughness: f64,
    global_rms_contrast: f64, // std(L) / mean(L)
    local_rms_contrast: f64,  // mean 5x5 local std(L) / mean(L)
    shimmer_rms_pct: f64,     // half-pixel shift residual vs bilinear midpoint (%)
}

fn compute_patch_metrics(
    base: &[[f32; 4]],
    shifted: &[[f32; 4]],
    w: usize,
    h: usize,
) -> PatchMetrics {
    let n = (w * h) as f64;
    let mean_albedo = base.iter().map(|p| p[0] as f64).sum::<f64>() / n;
    let mean_shaded = base.iter().map(|p| p[1] as f64).sum::<f64>() / n;
    let mean_cavity = base.iter().map(|p| p[2] as f64).sum::<f64>() / n;
    let mean_roughness = base.iter().map(|p| p[3] as f64).sum::<f64>() / n;

    let var_shaded = base
        .iter()
        .map(|p| {
            let d = p[1] as f64 - mean_shaded;
            d * d
        })
        .sum::<f64>()
        / n;
    let global_rms_contrast = var_shaded.sqrt() / mean_shaded.max(1e-9);

    // Local 5x5 high-pass RMS contrast (measures crisp micro/meso cliff readability)
    let mut local_std_sum = 0.0f64;
    let mut local_cnt = 0usize;
    for y in 2..(h - 2) {
        for x in 2..(w - 2) {
            let mut m = 0.0f64;
            for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    m += base[(y as i32 + dy) as usize * w + (x as i32 + dx) as usize][1] as f64;
                }
            }
            m /= 25.0;
            let mut v = 0.0f64;
            for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    let d = base[(y as i32 + dy) as usize * w + (x as i32 + dx) as usize][1] as f64 - m;
                    v += d * d;
                }
            }
            local_std_sum += (v / 25.0).sqrt();
            local_cnt += 1;
        }
    }
    let local_rms_contrast = (local_std_sum / local_cnt as f64) / mean_shaded.max(1e-9);

    // Half-pixel shimmer proxy: compare (x+0.5, y+0.5) sample against bilinear midpoint of 2x2 neighbors
    let mut shim_sq = 0.0f64;
    let mut shim_cnt = 0usize;
    for y in 0..(h - 1) {
        for x in 0..(w - 1) {
            let mid = 0.25
                * (base[y * w + x][1] as f64
                    + base[y * w + x + 1][1] as f64
                    + base[(y + 1) * w + x][1] as f64
                    + base[(y + 1) * w + x + 1][1] as f64);
            let s = shifted[y * w + x][1] as f64;
            let d = s - mid;
            shim_sq += d * d;
            shim_cnt += 1;
        }
    }
    let shimmer_rms_pct = 100.0 * (shim_sq / shim_cnt as f64).sqrt() / mean_shaded.max(1e-9);

    PatchMetrics {
        mean_albedo,
        mean_shaded,
        mean_cavity,
        mean_roughness,
        global_rms_contrast,
        local_rms_contrast,
        shimmer_rms_pct,
    }
}

fn tonemap_u8(linear: f32) -> u8 {
    let mapped = linear / (1.0 + linear);
    let srgb = mapped.clamp(0.0, 1.0).powf(1.0 / 2.2);
    (srgb * 255.0).round() as u8
}

fn save_zoom_sheet(path: &Path, tiles: &[Vec<[f32; 4]>], rows: usize, cols: usize, res: usize) {
    let mut img = ImageBuffer::<Rgb<u8>, Vec<u8>>::new((cols * res) as u32, (rows * res) as u32);
    for r in 0..rows {
        for c in 0..cols {
            let tile = &tiles[r * cols + c];
            for y in 0..res {
                for x in 0..res {
                    let v = tonemap_u8(tile[y * res + x][1] * 2.2);
                    img.put_pixel((c * res + x) as u32, (r * res + y) as u32, Rgb([v, v, v]));
                }
            }
        }
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = img.save(path);
}

// ---- Question 2 Micro-Shadowing Statistics ----

#[derive(Clone, Copy, Default)]
struct ShadowErrorStats {
    rmse: f64,
    mae: f64,
    undercut_rmse: f64,
    undercut_recall: f64,
    lip_mean_false_dark: f64,
    lip_max_false_dark: f64,
    crevice_rmse: f64,
    mean_vis: f64,
}

fn compute_shadow_stats(vis: &[[f32; 4]], meta: &[[f32; 4]], pred_channel: usize) -> ShadowErrorStats {
    let n = vis.len() as f64;
    let mut sq = 0.0;
    let mut abs_e = 0.0;
    let mut mean_vis = 0.0;

    let mut uc_sq = 0.0;
    let mut uc_cnt = 0usize;
    let mut uc_hit = 0usize;

    let mut lip_fd_sum = 0.0;
    let mut lip_fd_max = 0.0f64;
    let mut lip_cnt = 0usize;

    let mut crev_sq = 0.0;
    let mut crev_cnt = 0usize;

    for (v, m) in vis.iter().zip(meta.iter()) {
        let gt = v[0] as f64;
        let pr = v[pred_channel] as f64;
        let err = pr - gt;
        sq += err * err;
        abs_e += err.abs();
        mean_vis += pr;

        if gt < 0.50 {
            uc_sq += err * err;
            uc_cnt += 1;
            if pr < 0.65 {
                uc_hit += 1;
            }
        }
        if m[2] > 0.5 {
            // Protruding sunlit lip (`gt > 0.95` & `h > 0.05*fs`)
            let false_dark = (gt - pr).max(0.0);
            lip_fd_sum += false_dark;
            lip_fd_max = lip_fd_max.max(false_dark);
            lip_cnt += 1;
        }
        if m[3] > 0.25 {
            crev_sq += err * err;
            crev_cnt += 1;
        }
    }

    ShadowErrorStats {
        rmse: (sq / n).sqrt(),
        mae: abs_e / n,
        undercut_rmse: if uc_cnt > 0 { (uc_sq / uc_cnt as f64).sqrt() } else { 0.0 },
        undercut_recall: if uc_cnt > 0 { uc_hit as f64 / uc_cnt as f64 } else { 1.0 },
        lip_mean_false_dark: if lip_cnt > 0 { lip_fd_sum / lip_cnt as f64 } else { 0.0 },
        lip_max_false_dark: lip_fd_max,
        crevice_rmse: if crev_cnt > 0 { (crev_sq / crev_cnt as f64).sqrt() } else { 0.0 },
        mean_vis: mean_vis / n,
    }
}

fn save_microshadow_sheet(path: &Path, updip: &[[f32; 4]], downdip: &[[f32; 4]], res: usize) {
    // 2 rows (up-dip, down-dip) x 4 cols (Heightfield, GT 64-step, Isotropic rock_micro_vis, 3-Tap Directional)
    let mut img = ImageBuffer::<Rgb<u8>, Vec<u8>>::new((4 * res) as u32, (2 * res) as u32);
    for (row, data) in [updip, downdip].iter().enumerate() {
        for y in 0..res {
            for x in 0..res {
                let p = data[y * res + x];
                let h_u8 = ((0.5 + p[3] / (0.65 * MS_FEATURE_SCALE)).clamp(0.0, 1.0) * 255.0).round() as u8;
                let gt_u8 = (p[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                let iso_u8 = (p[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                let dir_u8 = (p[2].clamp(0.0, 1.0) * 255.0).round() as u8;
                let cols = [h_u8, gt_u8, iso_u8, dir_u8];
                for (c, &v) in cols.iter().enumerate() {
                    img.put_pixel((c * res + x) as u32, (row * res + y) as u32, Rgb([v, v, v]));
                }
            }
        }
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = img.save(path);
}

fn sun_local_from_angles(elev_deg: f32, azim_deg: f32) -> [f32; 4] {
    // elev_deg: angle above cliff geometric normal plane (11 = grazing along wall, 45 = steeper into wall)
    // azim_deg: 90 = up-dip (+v, above ledges), -90 = down-dip (-v, below ledges), 35 = oblique cross-joint
    let el = elev_deg.to_radians();
    let az = azim_deg.to_radians();
    let ct = el.cos();
    [ct * az.cos(), ct * az.sin(), el.sin(), 0.0]
}

fn main() {
    let device = Device::new(&DeviceDesc {
        label: "lab-rock-detail".into(),
        timing: Timing::Auto,
        ..Default::default()
    })
    .expect("GPU device required");

    println!("=== lab/rock-detail (Phase 4.1 Experiment) ===");
    println!(
        "Device: {} ({:?}) | Timer: {}",
        device.caps().adapter.name,
        device.caps().adapter.backend,
        device.timer_status().note
    );

    // 1. Synthesize & upload seamless 512x512 chipped-stone RGBA8 texture with full 10-level mip chain
    let mip_chain = synthesize_chipped_stone_mips();
    let hex_tex = upload_chipped_stone(&device, &mip_chain);
    let hex_smp = device
        .create_sampler(&SamplerDesc {
            label: "hex_aniso_repeat",
            mag: Filter::Linear,
            min: Filter::Linear,
            mip: Filter::Linear,
            address: AddressMode::Repeat,
            anisotropy: 8,
        })
        .expect("create sampler");
    let tex_id = hex_tex.id().expect("bindless slot for RGBA8 texture").index();
    let smp_id = hex_smp.id().index();
    let out_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/rock-detail");

    println!(
        "\n[Hex Texture] {}x{} RGBA8, {} mip levels, total VRAM = {} bytes ({:.3} MiB per archetype; {:.2} MiB for 5 archetypes)",
        HEX_TEX_SIZE,
        HEX_TEX_SIZE,
        HEX_MIP_LEVELS,
        mip_chain.total_bytes,
        mip_chain.total_bytes as f64 / (1024.0 * 1024.0),
        (mip_chain.total_bytes * 5) as f64 / (1024.0 * 1024.0),
    );
    println!(
        "[Hex Texture] mip0 mean cavity = {:.4}, mip9 (1x1) cavity = {:.4}, max toroidal edge diff = {:.4}",
        mip_chain.mip0_mean_cav, mip_chain.top_mip_cav, mip_chain.seam_max_diff
    );

    // 2. Compile & lane-op check WESL shaders (proving `crates/trace` parity!)
    let mut lib = ShaderLibrary::new();
    lib.add("rock_detail::bench", BENCH_WESL);
    lib.add("rock_detail::microshadow", MICROSHADOW_WESL);

    let bench_shader = lib
        .shader_checked(
            &device,
            "rock_detail_bench",
            &Link::new("rock_detail::bench"),
            &[("rock_detail::bench", "evaluate_rock_bench")],
        )
        .expect("bench.wesl must compile and have zero lane ops");
    let ms_shader = lib
        .shader_checked(
            &device,
            "rock_detail_microshadow",
            &Link::new("rock_detail::microshadow"),
            &[("rock_detail::microshadow", "directional_micro_shadow")],
        )
        .expect("microshadow.wesl must compile and have zero lane ops");
    println!("[Shaders] Both WESL modules passed `shader_checked` (zero implicit derivatives / lane ops).");

    let empty_layout = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "empty",
            entries: &[],
        })
        .unwrap();
    let empty_set = device.create_binding_set(&empty_layout, &[]).unwrap();

    // =========================================================================
    // QUESTION 1: 1920x1080 GPU Cost & Zoom-Sweep Radiometric/Contrast Stability
    // =========================================================================
    let bench_layout = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "bench_io",
            entries: &[
                BindingKind::Uniform,
                BindingKind::Storage { read_only: false },
                BindingKind::Storage { read_only: false },
            ],
        })
        .unwrap();

    let pipe_1080p = device
        .create_compute_pipeline(&ComputePipelineDesc {
            label: "bench_1080p",
            shader: &bench_shader,
            entry: "bench_1080p",
            sets: &[&bench_layout, &empty_layout, &empty_layout],
            immediate_size: 0,
        })
        .unwrap();
    let pipe_patch = device
        .create_compute_pipeline(&ComputePipelineDesc {
            label: "eval_zoom_patch",
            shader: &bench_shader,
            entry: "eval_zoom_patch",
            sets: &[&bench_layout, &empty_layout, &empty_layout],
            immediate_size: 0,
        })
        .unwrap();

    let out_lum_buf = device
        .create_buffer(&BufferDesc {
            label: "out_lum_1080p",
            size: (BENCH_W * BENCH_H * 4) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    let out_stats_buf = device
        .create_buffer(&BufferDesc {
            label: "out_stats_patch",
            size: (PATCH_RES * PATCH_RES * 16) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();

    // Grazing golden-hour sun (~22 deg elevation onto cliff wall)
    let sun_q1 = glam::Vec3::new(0.55, -0.74, 0.38).normalize();
    let sun_q1_arr = [sun_q1.x, sun_q1.y, sun_q1.z, 0.0];

    let footprints = [0.02f32, 0.15, 1.2, 8.0];
    let mode_names = [
        "Baseline (cutoff<0.2m)",
        "(A) Pure 3D Procedural",
        "(B1) 3D + Hex 3-tap",
        "(B2) 3D + Triplanar Hex",
    ];

    println!("\n=== QUESTION 1A: GPU Pass Time at 1920x1080 (M3 Max, {BENCH_RUNS} interleaved runs) ===");
    println!(
        "{:<24} | {:>10} | {:>10} | {:>10} | {:>10}",
        "Mode", "0.02 m", "0.15 m", "1.20 m", "8.00 m"
    );
    println!("{}", "-".repeat(76));

    let mut q1_times: Vec<Vec<TimingStats>> = (0..4).map(|_| Vec::new()).collect();
    for &fp in &footprints {
        let mut uniforms = Vec::new();
        let mut sets = Vec::new();
        for mode in 0..4u32 {
            let p = BenchParams {
                mode,
                width: BENCH_W,
                height: BENCH_H,
                tex_id,
                smp_id,
                supersample: 1,
                pad0: 0,
                pad1: 0,
                footprint_m: fp,
                patch_size_m: PATCH_SIZE_M,
                shift_x: 0.0,
                shift_y: 0.0,
                sun_dir: sun_q1_arr,
            };
            let ub = device
                .create_buffer(&BufferDesc {
                    label: "bench_params",
                    size: std::mem::size_of::<BenchParams>() as u64,
                    usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                    pool: MemoryPool::BUFFERS,
                })
                .unwrap();
            device.write_buffer(&ub, 0, bytemuck::bytes_of(&p));
            let set = device
                .create_binding_set(
                    &bench_layout,
                    &[
                        Binding::Buffer(&ub),
                        Binding::Buffer(&out_lum_buf),
                        Binding::Buffer(&out_stats_buf),
                    ],
                )
                .unwrap();
            uniforms.push(ub);
            sets.push(set);
        }
        let stats = benchmark_interleaved(
            &device,
            &pipe_1080p,
            &empty_set,
            &sets,
            BENCH_W.div_ceil(8),
            BENCH_H.div_ceil(8),
            BENCH_RUNS,
        );
        for (m, st) in stats.into_iter().enumerate() {
            q1_times[m].push(st);
        }
        drop(uniforms);
    }

    for m in 0..4 {
        println!(
            "{:<24} | {:>7.3} ms | {:>7.3} ms | {:>7.3} ms | {:>7.3} ms",
            mode_names[m],
            q1_times[m][0].median_ms,
            q1_times[m][1].median_ms,
            q1_times[m][2].median_ms,
            q1_times[m][3].median_ms,
        );
    }
    println!("\nDetailed p95 / min / max (ms) at 1920x1080:");
    for m in 0..4 {
        for (fi, &fp) in footprints.iter().enumerate() {
            let s = &q1_times[m][fi];
            println!(
                "  {:<24} fp={:>4.2}m: med={:.3} p95={:.3} min={:.3} max={:.3} (retries={})",
                mode_names[m], fp, s.median_ms, s.p95_ms, s.min_ms, s.max_ms, s.invalid_retries
            );
        }
    }

    // Question 1B: Zoom-sweep radiometric stability & local RMS contrast
    let patch_ub = device
        .create_buffer(&BufferDesc {
            label: "patch_params",
            size: std::mem::size_of::<BenchParams>() as u64,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    let patch_set = device
        .create_binding_set(
            &bench_layout,
            &[
                Binding::Buffer(&patch_ub),
                Binding::Buffer(&out_lum_buf),
                Binding::Buffer(&out_stats_buf),
            ],
        )
        .unwrap();

    let eval_patch = |mode: u32, fp: f32, ss: u32, sx: f32, sy: f32| -> Vec<[f32; 4]> {
        let p = BenchParams {
            mode,
            width: PATCH_RES,
            height: PATCH_RES,
            tex_id,
            smp_id,
            supersample: ss,
            pad0: 0,
            pad1: 0,
            footprint_m: fp,
            patch_size_m: PATCH_SIZE_M,
            shift_x: sx,
            shift_y: sy,
            sun_dir: sun_q1_arr,
        };
        device.write_buffer(&patch_ub, 0, bytemuck::bytes_of(&p));
        let mut enc = device.encoder("zoom_patch");
        {
            let mut cp = enc.compute_pass("zoom_patch", false);
            cp.set_pipeline(&pipe_patch);
            cp.set_binding_set(1, &patch_set);
            cp.set_binding_set(2, &empty_set);
            cp.set_binding_set(3, &empty_set);
            cp.dispatch(PATCH_RES.div_ceil(8), PATCH_RES.div_ceil(8), 1);
        }
        device.submit(QueueKind::Graphics, enc);
        device.wait_idle().unwrap();
        read_vec4f_buffer(&device, &out_stats_buf, (PATCH_RES * PATCH_RES) as usize)
    };

    println!("\n=== QUESTION 1B: Zoom-Sweep Albedo Drift, RMS Contrast & Shimmer (40m x 40m patch) ===");
    println!(
        "{:<24} | {:>5} | {:>9} | {:>9} | {:>9} | {:>9} | {:>8}",
        "Mode", "fp(m)", "AlbDrift%", "LumDrift%", "GlobRMS", "Loc5x5RMS", "Shim%"
    );
    println!("{}", "-".repeat(90));

    let mut zoom_tiles = Vec::with_capacity(16);
    for mode in 0..4u32 {
        // 8x8 supersampled 0.02 m ground-truth area average for this mode (4,194,304 samples!)
        let gt_near = eval_patch(mode, 0.02, 8, 0.0, 0.0);
        let gt_alb = gt_near.iter().map(|p| p[0] as f64).sum::<f64>() / gt_near.len() as f64;
        let gt_lum = gt_near.iter().map(|p| p[1] as f64).sum::<f64>() / gt_near.len() as f64;

        for &fp in &footprints {
            // Use 2x2 SS at 0.02 m only for near mean stability? No, evaluate single-sample per pixel
            // at the target footprint (matching real-time 1 spp!) to measure real aliasing & drift.
            let base = eval_patch(mode, fp, 1, 0.0, 0.0);
            let shifted = eval_patch(mode, fp, 1, 0.5, 0.5);
            let m = compute_patch_metrics(&base, &shifted, PATCH_RES as usize, PATCH_RES as usize);
            let alb_drift_pct = 100.0 * (m.mean_albedo - gt_alb) / gt_alb.max(1e-9);
            let lum_drift_pct = 100.0 * (m.mean_shaded - gt_lum) / gt_lum.max(1e-9);
            println!(
                "{:<24} | {:>5.2} | {:>+8.2}% | {:>+8.2}% | {:>9.4} | {:>9.4} | {:>7.2}%",
                mode_names[mode as usize],
                fp,
                alb_drift_pct,
                lum_drift_pct,
                m.global_rms_contrast,
                m.local_rms_contrast,
                m.shimmer_rms_pct,
            );
            zoom_tiles.push(base);
        }
    }
    save_zoom_sheet(
        &out_dir.join("q1-zoom-sweep.png"),
        &zoom_tiles,
        4,
        4,
        PATCH_RES as usize,
    );

    // =========================================================================
    // QUESTION 2: Directional Micro-Shadowing Accuracy, Parameter Sweep & Cost
    // =========================================================================
    let ms_layout = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "ms_io",
            entries: &[
                BindingKind::Uniform,
                BindingKind::Storage { read_only: false },
                BindingKind::Storage { read_only: false },
                BindingKind::Storage { read_only: false },
            ],
        })
        .unwrap();

    let pipe_ms_grid = device
        .create_compute_pipeline(&ComputePipelineDesc {
            label: "eval_microshadow_grid",
            shader: &ms_shader,
            entry: "eval_microshadow_grid",
            sets: &[&ms_layout, &empty_layout, &empty_layout],
            immediate_size: 0,
        })
        .unwrap();
    let pipe_ms_bench = device
        .create_compute_pipeline(&ComputePipelineDesc {
            label: "bench_microshadow_1080p",
            shader: &ms_shader,
            entry: "bench_microshadow_1080p",
            sets: &[&ms_layout, &empty_layout, &empty_layout],
            immediate_size: 0,
        })
        .unwrap();

    let ms_vis_buf = device
        .create_buffer(&BufferDesc {
            label: "ms_vis",
            size: (MS_GRID * MS_GRID * 16) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    let ms_meta_buf = device
        .create_buffer(&BufferDesc {
            label: "ms_meta",
            size: (MS_GRID * MS_GRID * 16) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    let ms_bench_buf = device
        .create_buffer(&BufferDesc {
            label: "ms_bench_1080p",
            size: (BENCH_W * BENCH_H * 4) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    let ms_ub = device
        .create_buffer(&BufferDesc {
            label: "ms_params",
            size: std::mem::size_of::<MicroShadowParams>() as u64,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    let ms_set = device
        .create_binding_set(
            &ms_layout,
            &[
                Binding::Buffer(&ms_ub),
                Binding::Buffer(&ms_vis_buf),
                Binding::Buffer(&ms_meta_buf),
                Binding::Buffer(&ms_bench_buf),
            ],
        )
        .unwrap();

    let run_ms_grid = |p: MicroShadowParams| -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
        device.write_buffer(&ms_ub, 0, bytemuck::bytes_of(&p));
        let mut enc = device.encoder("ms_grid");
        {
            let mut cp = enc.compute_pass("ms_grid", false);
            cp.set_pipeline(&pipe_ms_grid);
            cp.set_binding_set(1, &ms_set);
            cp.set_binding_set(2, &empty_set);
            cp.set_binding_set(3, &empty_set);
            cp.dispatch(MS_GRID.div_ceil(8), MS_GRID.div_ceil(8), 1);
        }
        device.submit(QueueKind::Graphics, enc);
        device.wait_idle().unwrap();
        let vis = read_vec4f_buffer(&device, &ms_vis_buf, (MS_GRID * MS_GRID) as usize);
        let meta = read_vec4f_buffer(&device, &ms_meta_buf, (MS_GRID * MS_GRID) as usize);
        (vis, meta)
    };

    // Illumination suite: 3 elevations x 3 azimuths = 9 test cases
    let angles = [
        ("11 deg up-dip", 11.0f32, 90.0f32),
        ("11 deg down-dip", 11.0, -90.0),
        ("11 deg oblique", 11.0, 35.0),
        ("22 deg up-dip", 22.0, 90.0),
        ("22 deg down-dip", 22.0, -90.0),
        ("22 deg oblique", 22.0, 35.0),
        ("45 deg up-dip", 45.0, 90.0),
        ("45 deg down-dip", 45.0, -90.0),
        ("45 deg oblique", 45.0, 35.0),
    ];

    // Step 1: Parameter sweep over tap count, step distances, weights, penumbra sharpness, cavity floor
    #[derive(Clone)]
    struct Candidate {
        name: &'static str,
        taps: u32,
        steps: [f32; 4],
        weights: [f32; 4],
        penumbra_k: f32,
        max_darken: f32,
        cav_floor: u32,
    }
    let candidates = [
        Candidate {
            name: "2-tap [0.22, 0.85] k=6.0",
            taps: 2,
            steps: [0.22, 0.85, 0.0, 0.0],
            weights: [1.0, 1.0, 0.0, 0.0],
            penumbra_k: 6.0,
            max_darken: 0.90,
            cav_floor: 0,
        },
        Candidate {
            name: "3-tap prop [0.18,0.55,1.35] k=4.5",
            taps: 3,
            steps: [0.18, 0.55, 1.35, 0.0],
            weights: [1.0, 1.0, 1.0, 0.0],
            penumbra_k: 4.5,
            max_darken: 0.90,
            cav_floor: 0,
        },
        Candidate {
            name: "3-tap prop [0.18,0.55,1.35] k=7.0",
            taps: 3,
            steps: [0.18, 0.55, 1.35, 0.0],
            weights: [1.0, 1.0, 1.0, 0.0],
            penumbra_k: 7.0,
            max_darken: 0.92,
            cav_floor: 0,
        },
        Candidate {
            name: "3-tap prop [0.18,0.55,1.35] k=9.5",
            taps: 3,
            steps: [0.18, 0.55, 1.35, 0.0],
            weights: [1.0, 1.0, 1.0, 0.0],
            penumbra_k: 9.5,
            max_darken: 0.95,
            cav_floor: 0,
        },
        Candidate {
            name: "3-tap prop + w=[1.05,1.08,1.15] k=8.0",
            taps: 3,
            steps: [0.18, 0.55, 1.35, 0.0],
            weights: [1.05, 1.08, 1.15, 0.0],
            penumbra_k: 8.0,
            max_darken: 0.95,
            cav_floor: 0,
        },
        Candidate {
            name: "3-tap tight [0.12,0.42,1.15] k=8.0",
            taps: 3,
            steps: [0.12, 0.42, 1.15, 0.0],
            weights: [1.0, 1.05, 1.10, 0.0],
            penumbra_k: 8.0,
            max_darken: 0.95,
            cav_floor: 0,
        },
        Candidate {
            name: "3-tap wide [0.16,0.52,1.45] w=[1.05,1.1,1.15]",
            taps: 3,
            steps: [0.16, 0.52, 1.45, 0.0],
            weights: [1.05, 1.10, 1.15, 0.0],
            penumbra_k: 8.5,
            max_darken: 0.95,
            cav_floor: 0,
        },
        Candidate {
            name: "3-tap prop + crack-floor k=8.0",
            taps: 3,
            steps: [0.18, 0.55, 1.35, 0.0],
            weights: [1.05, 1.08, 1.15, 0.0],
            penumbra_k: 8.0,
            max_darken: 0.95,
            cav_floor: 1,
        },
        Candidate {
            name: "4-tap [0.12,0.35,0.85,1.85] k=8.5",
            taps: 4,
            steps: [0.12, 0.35, 0.85, 1.85],
            weights: [1.0, 1.05, 1.08, 1.12],
            penumbra_k: 8.5,
            max_darken: 0.95,
            cav_floor: 0,
        },
    ];

    println!("\n=== QUESTION 2A: Directional Micro-Shadowing Parameter Sweep (mean over 9 sun angles) ===");
    println!(
        "{:<44} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7}",
        "Candidate", "RMSE", "UC_RMSE", "UC_Rec%", "LipFD", "CrevRMS"
    );
    println!("{}", "-".repeat(96));

    let mut best_3tap_idx = 1usize;
    let mut best_3tap_rmse = f64::INFINITY;
    let mut iso_agg = ShadowErrorStats::default();

    for (ci, cand) in candidates.iter().enumerate() {
        let mut agg = ShadowErrorStats::default();
        let mut agg_iso = ShadowErrorStats::default();
        for &(_, el, az) in &angles {
            let p = MicroShadowParams {
                width: MS_GRID,
                height: MS_GRID,
                tap_count: cand.taps,
                use_cavity_floor: cand.cav_floor,
                feature_scale: MS_FEATURE_SCALE,
                domain_m: MS_DOMAIN_M,
                penumbra_k: cand.penumbra_k,
                max_darken: cand.max_darken,
                steps: cand.steps,
                weights: cand.weights,
                sun_local: sun_local_from_angles(el, az),
            };
            let (vis, meta) = run_ms_grid(p);
            let s = compute_shadow_stats(&vis, &meta, 2);
            agg.rmse += s.rmse;
            agg.mae += s.mae;
            agg.undercut_rmse += s.undercut_rmse;
            agg.undercut_recall += s.undercut_recall;
            agg.lip_mean_false_dark += s.lip_mean_false_dark;
            agg.lip_max_false_dark = agg.lip_max_false_dark.max(s.lip_max_false_dark);
            agg.crevice_rmse += s.crevice_rmse;

            if ci == 0 {
                let si = compute_shadow_stats(&vis, &meta, 1);
                agg_iso.rmse += si.rmse;
                agg_iso.mae += si.mae;
                agg_iso.undercut_rmse += si.undercut_rmse;
                agg_iso.undercut_recall += si.undercut_recall;
                agg_iso.lip_mean_false_dark += si.lip_mean_false_dark;
                agg_iso.lip_max_false_dark = agg_iso.lip_max_false_dark.max(si.lip_max_false_dark);
                agg_iso.crevice_rmse += si.crevice_rmse;
            }
        }
        let k = angles.len() as f64;
        agg.rmse /= k;
        agg.undercut_rmse /= k;
        agg.undercut_recall /= k;
        agg.lip_mean_false_dark /= k;
        agg.crevice_rmse /= k;
        if ci == 0 {
            iso_agg = ShadowErrorStats {
                rmse: agg_iso.rmse / k,
                mae: agg_iso.mae / k,
                undercut_rmse: agg_iso.undercut_rmse / k,
                undercut_recall: agg_iso.undercut_recall / k,
                lip_mean_false_dark: agg_iso.lip_mean_false_dark / k,
                lip_max_false_dark: agg_iso.lip_max_false_dark,
                crevice_rmse: agg_iso.crevice_rmse / k,
                mean_vis: 0.0,
            };
            println!(
                "{:<44} | {:>7.4} | {:>7.4} | {:>6.1}% | {:>7.4} | {:>7.4}",
                "Current isotropic `rock_micro_vis`",
                iso_agg.rmse,
                iso_agg.undercut_rmse,
                iso_agg.undercut_recall * 100.0,
                iso_agg.lip_mean_false_dark,
                iso_agg.crevice_rmse,
            );
        }
        println!(
            "{:<44} | {:>7.4} | {:>7.4} | {:>6.1}% | {:>7.4} | {:>7.4}",
            cand.name,
            agg.rmse,
            agg.undercut_rmse,
            agg.undercut_recall * 100.0,
            agg.lip_mean_false_dark,
            agg.crevice_rmse,
        );
        if cand.taps == 3 && cand.cav_floor == 0 && agg.rmse < best_3tap_rmse {
            best_3tap_rmse = agg.rmse;
            best_3tap_idx = ci;
        }
    }

    // Step 2: Detailed per-angle breakdown for winning pure 3-tap vs. isotropic `rock_micro_vis`
    let best = &candidates[best_3tap_idx];
    println!(
        "\n=== QUESTION 2B: Per-Angle Breakdown — Isotropic vs. Best Pure 3-Tap ({}) ===",
        best.name
    );
    println!(
        "{:<16} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8}",
        "Sun Geometry", "IsoRMSE", "3TapRMSE", "IsoUC", "3TapUC", "IsoLipFD", "3TapLipFD"
    );
    println!("{}", "-".repeat(82));

    let mut vis_22_up = Vec::new();
    let mut vis_22_dn = Vec::new();
    let mut asym_gt_sum = 0.0;
    let mut asym_iso_sum = 0.0;
    let mut asym_dir_sum = 0.0;

    for &(label, el, az) in &angles {
        let p = MicroShadowParams {
            width: MS_GRID,
            height: MS_GRID,
            tap_count: best.taps,
            use_cavity_floor: best.cav_floor,
            feature_scale: MS_FEATURE_SCALE,
            domain_m: MS_DOMAIN_M,
            penumbra_k: best.penumbra_k,
            max_darken: best.max_darken,
            steps: best.steps,
            weights: best.weights,
            sun_local: sun_local_from_angles(el, az),
        };
        let (vis, meta) = run_ms_grid(p);
        let si = compute_shadow_stats(&vis, &meta, 1);
        let sd = compute_shadow_stats(&vis, &meta, 2);
        println!(
            "{:<16} | {:>8.4} | {:>8.4} | {:>8.4} | {:>8.4} | {:>8.4} | {:>8.4}",
            label,
            si.rmse,
            sd.rmse,
            si.undercut_rmse,
            sd.undercut_rmse,
            si.lip_mean_false_dark,
            sd.lip_mean_false_dark
        );
        if (el - 22.0).abs() < 0.1 && (az - 90.0).abs() < 0.1 {
            vis_22_up = vis.clone();
        }
        if (el - 22.0).abs() < 0.1 && (az + 90.0).abs() < 0.1 {
            vis_22_dn = vis.clone();
        }
    }

    // Measure directional asymmetry between up-dip and down-dip at 22 deg
    for (u, d) in vis_22_up.iter().zip(vis_22_dn.iter()) {
        asym_gt_sum += (u[0] - d[0]).abs() as f64;
        asym_iso_sum += (u[1] - d[1]).abs() as f64;
        asym_dir_sum += (u[2] - d[2]).abs() as f64;
    }
    let n_ms = vis_22_up.len() as f64;
    println!(
        "\n[Directional Asymmetry at 22 deg (mean |up-dip - down-dip|)] GT = {:.4}, Isotropic = {:.4}, 3-Tap = {:.4}",
        asym_gt_sum / n_ms,
        asym_iso_sum / n_ms,
        asym_dir_sum / n_ms
    );

    save_microshadow_sheet(
        &out_dir.join("q2-microshadow-22deg.png"),
        &vis_22_up,
        &vis_22_dn,
        MS_GRID as usize,
    );

    // Step 3: Standalone 1920x1080 GPU pass time of 2-tap, 3-tap, and 4-tap micro-shadowing
    println!("\n=== QUESTION 2C: Standalone Directional Micro-Shadowing GPU Cost at 1920x1080 ===");
    let mut ms_bench_ubs = Vec::new();
    let mut ms_bench_sets = Vec::new();
    let tap_configs = [
        ("2-tap directional", 2u32, [0.22, 0.85, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]),
        ("3-tap directional", 3u32, best.steps, best.weights),
        ("4-tap directional", 4u32, [0.12, 0.35, 0.85, 1.85], [1.0, 1.05, 1.08, 1.12]),
    ];
    for &(_, taps, steps, weights) in &tap_configs {
        let p = MicroShadowParams {
            width: BENCH_W,
            height: BENCH_H,
            tap_count: taps,
            use_cavity_floor: 0,
            feature_scale: MS_FEATURE_SCALE,
            domain_m: MS_DOMAIN_M,
            penumbra_k: best.penumbra_k,
            max_darken: best.max_darken,
            steps,
            weights,
            sun_local: sun_local_from_angles(22.0, 90.0),
        };
        let ub = device
            .create_buffer(&BufferDesc {
                label: "ms_bench_ub",
                size: std::mem::size_of::<MicroShadowParams>() as u64,
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                pool: MemoryPool::BUFFERS,
            })
            .unwrap();
        device.write_buffer(&ub, 0, bytemuck::bytes_of(&p));
        let set = device
            .create_binding_set(
                &ms_layout,
                &[
                    Binding::Buffer(&ub),
                    Binding::Buffer(&ms_vis_buf),
                    Binding::Buffer(&ms_meta_buf),
                    Binding::Buffer(&ms_bench_buf),
                ],
            )
            .unwrap();
        ms_bench_ubs.push(ub);
        ms_bench_sets.push(set);
    }
    let ms_times = benchmark_interleaved(
        &device,
        &pipe_ms_bench,
        &empty_set,
        &ms_bench_sets,
        BENCH_W.div_ceil(8),
        BENCH_H.div_ceil(8),
        BENCH_RUNS,
    );
    for (i, (label, _, _, _)) in tap_configs.iter().enumerate() {
        let s = &ms_times[i];
        println!(
            "  {:<20}: median {:.3} ms, p95 {:.3} ms, min {:.3}, max {:.3} ({} retries)",
            label, s.median_ms, s.p95_ms, s.min_ms, s.max_ms, s.invalid_retries
        );
    }
    drop(ms_bench_ubs);

    let errors = device.take_errors();
    assert!(errors.is_empty(), "GPU validation errors: {errors:?}");
    println!("\n[GPU Validation] 0 errors. Diagnostic PNGs written to target/rock-detail/.");
}
