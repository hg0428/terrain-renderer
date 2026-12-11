//! The atmosphere LUT bakes and the sky raymarch (`lighting::atmosphere_bake`,
//! `lighting::atmosphere`) on the GPU, against the CPU mirror in `shaders::atmosphere`, without
//! the Lighting feature: the test binds the bake's group-1 sets itself.
//!
//! Earth, Mars and an airless body (the Moon's radius) are baked into one transmittance array
//! (256 x 64) and one multiscattering array (32 x 32), one layer each. Run with `-- --nocapture`
//! for the measured errors; each test states the bound it asserts and why.

use glam::{Vec2, Vec3};
use render_core::gpu::*;
use render_core::shaders::atmosphere::*;
use render_core::shaders::compose::Link;
use render_core::ShaderLibrary;

const T_SIZE: (u32, u32) = (256, 64);
const MS_SIZE: (u32, u32) = (32, 32);
/// What the lighting feature will bake with: integration samples per transmittance texel; view
/// directions and samples per ray of the multiscattering bake (Bevy uses 64 and 20; at 64 directions
/// the sphere integral is off by up to 10 % at high altitude, measured against 512, see below).
const BAKE_STEPS: u32 = 2048;
const MS_DIRS: u32 = 256;
const MS_STEPS: u32 = 32;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BakeParams {
    atmosphere: u32,
    sampler: u32,
    steps: u32,
    dirs: u32,
}

/// The immediates of the test shader (`MARCH`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MarchParams {
    sampler: u32,
    count: u32,
}

const MARCH: &str = r#"
import shaders::atmosphere::Atmosphere;
import lighting::atmosphere::{atmosphere_transmittance, atmosphere_multiscattering, atmosphere_raymarch};

struct MarchParams { sampler: u32, count: u32 }
var<immediate> params: MarchParams;

@group(1) @binding(0) var<storage, read> atmospheres: array<Atmosphere>;
@group(1) @binding(1) var tlut: texture_2d_array<f32>;
@group(1) @binding(2) var mlut: texture_2d_array<f32>;
@group(1) @binding(3) var<storage, read> cases: array<f32>;
@group(1) @binding(4) var<storage, read_write> out: array<f32>;

// case: layer, r, mu, mu_sun. out: transmittance rgb, psi rgb.
@compute @workgroup_size(64)
fn lookup(@builtin(global_invocation_id) g: vec3u) {
    let i = g.x;
    if i >= params.count { return; }
    let c = i * 4u;
    let layer = u32(cases[c]);
    let atm = atmospheres[layer];
    let t = atmosphere_transmittance(tlut, params.sampler, layer, atm, cases[c + 1u], cases[c + 2u]);
    let psi = atmosphere_multiscattering(mlut, params.sampler, layer, atm, cases[c + 1u], cases[c + 3u]);
    let o = i * 6u;
    out[o] = t.x; out[o + 1u] = t.y; out[o + 2u] = t.z;
    out[o + 3u] = psi.x; out[o + 4u] = psi.y; out[o + 5u] = psi.z;
}

// case: layer, pos xyz, dir xyz, t_max, sun_dir xyz, illuminance rgb, steps, ground. out: luminance rgb, transmittance rgb.
@compute @workgroup_size(64)
fn march(@builtin(global_invocation_id) g: vec3u) {
    let i = g.x;
    if i >= params.count { return; }
    let c = i * 16u;
    let layer = u32(cases[c]);
    let atm = atmospheres[layer];
    let res = atmosphere_raymarch(
        tlut, mlut, params.sampler, layer, atm,
        vec3f(cases[c + 1u], cases[c + 2u], cases[c + 3u]),
        vec3f(cases[c + 4u], cases[c + 5u], cases[c + 6u]),
        cases[c + 7u],
        vec3f(cases[c + 8u], cases[c + 9u], cases[c + 10u]),
        vec3f(cases[c + 11u], cases[c + 12u], cases[c + 13u]),
        u32(cases[c + 14u]),
        cases[c + 15u] > 0.5);
    let o = i * 6u;
    out[o] = res.luminance.x; out[o + 1u] = res.luminance.y; out[o + 2u] = res.luminance.z;
    out[o + 3u] = res.transmittance.x; out[o + 4u] = res.transmittance.y; out[o + 5u] = res.transmittance.z;
}
"#;

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

fn atmospheres() -> [Atmosphere; 3] {
    [Atmosphere::earth(), Atmosphere::mars(), Atmosphere::none(1.737e6)]
}
const NAMES: [&str; 3] = ["Earth", "Mars", "airless"];

struct Baked {
    device: Device,
    atmospheres: Buffer,
    transmittance: Texture,
    multiscattering: Texture,
    sampler: Sampler,
    shaders: ShaderLibrary,
    t_data: Vec<Vec<[f32; 4]>>,
    ms_data: Vec<Vec<[f32; 4]>>,
}

fn library() -> ShaderLibrary {
    let mut lib = ShaderLibrary::new();
    lib.add("lighting::atmosphere", include_str!("../src/atmosphere.wesl"));
    lib.add("lighting::atmosphere_bake", include_str!("../src/atmosphere_bake.wesl"));
    lib.add("test::march", MARCH);
    lib
}

fn array_texture(device: &Device, label: &str, size: (u32, u32), layers: u32) -> Texture {
    device
        .create_texture(&TextureDesc {
            label,
            width: size.0,
            height: size.1,
            depth_or_layers: layers,
            mip_levels: 1,
            dimension: TextureDimension::D2Array,
            format: Format::Rgba16Float,
            usage: TextureUsage::STORAGE | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            pool: MemoryPool::TARGETS,
        })
        .unwrap()
}

fn read_layer(device: &Device, texture: &Texture, layer: u32) -> Vec<[f32; 4]> {
    let bytes = device.read_texture(texture, 0, layer).unwrap();
    let halves: Vec<half::f16> = bytemuck::pod_collect_to_vec(&bytes);
    halves.as_chunks::<4>().0.iter().map(|t| t.map(half::f16::to_f32)).collect()
}

fn layer_view(texture: &Texture, layer: u32) -> TextureView {
    texture.create_view(&TextureViewDesc { dimension: TextureDimension::D2Array, base_mip: 0, mip_count: Some(1), base_layer: layer, layer_count: Some(1) }).unwrap()
}

fn bake() -> Baked {
    let device = Device::new(&DeviceDesc { label: "atmosphere luts".into(), ..Default::default() }).expect("a GPU with bindless support");
    let mut shaders = library();
    let atms = atmospheres();
    let gpu_atms: Vec<AtmosphereGpu> = atms.iter().map(Atmosphere::to_gpu).collect();
    let atmospheres = device
        .create_buffer_init(&BufferDesc { label: "atmospheres", size: 0, usage: BufferUsage::STORAGE, pool: MemoryPool::BUFFERS }, bytemuck::cast_slice(&gpu_atms))
        .unwrap();
    let transmittance = array_texture(&device, "transmittance luts", T_SIZE, 3);
    let multiscattering = array_texture(&device, "multiscattering luts", MS_SIZE, 3);
    let sampler = device.create_sampler(&SamplerDesc { label: "lut sampler", ..Default::default() }).unwrap();

    let shader = shaders.shader(&device, "atmosphere bake", &Link::new("lighting::atmosphere_bake")).unwrap_or_else(|e| panic!("{e}"));
    let storage = BindingKind::StorageTexture { format: Format::Rgba16Float, access: StorageAccess::WriteOnly, dimension: TextureDimension::D2Array };
    let sampled = BindingKind::Texture { sample: SampleKind::Float { filterable: true }, dimension: TextureDimension::D2Array };
    let buffer = BindingKind::Storage { read_only: true };
    let t_layout = device.create_binding_layout(&BindingLayoutDesc { label: "transmittance bake", entries: &[buffer, storage] }).unwrap();
    let m_layout = device.create_binding_layout(&BindingLayoutDesc { label: "multiscattering bake", entries: &[buffer, sampled, storage] }).unwrap();
    let immediate_size = std::mem::size_of::<BakeParams>() as u32;
    let t_pipeline = device
        .create_compute_pipeline(&ComputePipelineDesc { label: "transmittance bake", shader: &shader, entry: "transmittance_lut", sets: &[&t_layout], immediate_size })
        .unwrap();
    let m_pipeline = device
        .create_compute_pipeline(&ComputePipelineDesc { label: "multiscattering bake", shader: &shader, entry: "multiscattering_lut", sets: &[&m_layout], immediate_size })
        .unwrap();

    for i in 0..3u32 {
        let params = BakeParams { atmosphere: i, sampler: sampler.id().index(), steps: BAKE_STEPS, dirs: MS_DIRS };
        let out = layer_view(&transmittance, i);
        let set = device.create_binding_set(&t_layout, &[Binding::Buffer(&atmospheres), Binding::Texture(&out)]).unwrap();
        let mut enc = device.encoder("transmittance bake");
        {
            let mut pass = enc.compute_pass("transmittance bake", false);
            pass.set_pipeline(&t_pipeline);
            pass.set_immediates(0, bytemuck::bytes_of(&params));
            pass.set_binding_set(1, &set);
            pass.dispatch(T_SIZE.0.div_ceil(8), T_SIZE.1.div_ceil(8), 1);
        }
        let sub = device.submit(QueueKind::Compute, enc);
        device.wait(&sub).unwrap();
    }
    for i in 0..3u32 {
        let params = BakeParams { atmosphere: i, sampler: sampler.id().index(), steps: MS_STEPS, dirs: MS_DIRS };
        let out = layer_view(&multiscattering, i);
        let set = device.create_binding_set(&m_layout, &[Binding::Buffer(&atmospheres), Binding::Texture(transmittance.view()), Binding::Texture(&out)]).unwrap();
        let mut enc = device.encoder("multiscattering bake");
        {
            let mut pass = enc.compute_pass("multiscattering bake", false);
            pass.set_pipeline(&m_pipeline);
            pass.set_immediates(0, bytemuck::bytes_of(&params));
            pass.set_binding_set(1, &set);
            pass.dispatch(MS_SIZE.0.div_ceil(8), MS_SIZE.1.div_ceil(8), 1);
        }
        let sub = device.submit(QueueKind::Compute, enc);
        device.wait(&sub).unwrap();
    }
    assert!(device.take_errors().is_empty(), "{:?}", device.take_errors());
    let t_data = (0..3).map(|i| read_layer(&device, &transmittance, i)).collect();
    let ms_data = (0..3).map(|i| read_layer(&device, &multiscattering, i)).collect();
    Baked { device, atmospheres, transmittance, multiscattering, sampler, shaders, t_data, ms_data }
}

/// Runs entry `entry` of the test shader over `cases` (floats, `stride` per case); 6 floats back each.
fn run(b: &mut Baked, entry: &'static str, stride: usize, cases: &[f32]) -> Vec<f32> {
    let n = cases.len() / stride;
    let shader = b.shaders.shader(&b.device, "march", &Link::new("test::march")).unwrap_or_else(|e| panic!("{e}"));
    let buffer = BindingKind::Storage { read_only: true };
    let sampled = BindingKind::Texture { sample: SampleKind::Float { filterable: true }, dimension: TextureDimension::D2Array };
    let layout = b
        .device
        .create_binding_layout(&BindingLayoutDesc { label: "march", entries: &[buffer, sampled, sampled, buffer, BindingKind::Storage { read_only: false }] })
        .unwrap();
    let pipeline = b
        .device
        .create_compute_pipeline(&ComputePipelineDesc { label: entry, shader: &shader, entry, sets: &[&layout], immediate_size: std::mem::size_of::<MarchParams>() as u32 })
        .unwrap();
    let input = b.device.create_buffer_init(&BufferDesc { label: "cases", size: 0, usage: BufferUsage::STORAGE, pool: MemoryPool::BUFFERS }, bytemuck::cast_slice(cases)).unwrap();
    let out = b
        .device
        .create_buffer(&BufferDesc { label: "out", size: (n * 6 * 4) as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS })
        .unwrap();
    let set = b
        .device
        .create_binding_set(
            &layout,
            &[Binding::Buffer(&b.atmospheres), Binding::Texture(b.transmittance.view()), Binding::Texture(b.multiscattering.view()), Binding::Buffer(&input), Binding::Buffer(&out)],
        )
        .unwrap();
    let mut enc = b.device.encoder(entry);
    {
        let mut pass = enc.compute_pass(entry, false);
        pass.set_pipeline(&pipeline);
        pass.set_immediates(0, bytemuck::bytes_of(&MarchParams { sampler: b.sampler.id().index(), count: n as u32 }));
        pass.set_binding_set(1, &set);
        pass.dispatch((n as u32).div_ceil(64), 1, 1);
    }
    let sub = b.device.submit(QueueKind::Compute, enc);
    b.device.wait(&sub).unwrap();
    assert!(b.device.take_errors().is_empty());
    let bytes = b.device.read_buffer(&out, 0, (n * 6 * 4) as u64).unwrap();
    bytemuck::cast_slice(&bytes).to_vec()
}

/// The unit coordinate of texel `i` of `n`.
fn unit(i: u32, n: u32) -> f32 {
    i as f32 / (n - 1) as f32
}

/// Worst `|g - c| / (rel c + abs)` and the worst relative error of `c` above `floor`.
struct Worst {
    ratio: f32,
    rel: f32,
    abs: f32,
    at: String,
}

impl Worst {
    fn new() -> Self {
        Worst { ratio: 0.0, rel: 0.0, abs: 0.0, at: String::new() }
    }
    fn add(&mut self, g: f32, c: f32, rel_bound: f32, abs_bound: f32, floor: f32, at: impl FnOnce() -> String) {
        assert!(g.is_finite() && c.is_finite(), "{} gpu {g} cpu {c}", at());
        let d = (g - c).abs();
        let ratio = d / (rel_bound * c.abs() + abs_bound);
        if ratio > self.ratio {
            self.ratio = ratio;
            self.at = at();
        }
        self.abs = self.abs.max(d);
        if c.abs() > floor {
            self.rel = self.rel.max(d / c.abs());
        }
    }
}

#[test]
fn the_bakes_match_the_cpu_mirror() {
    let b = bake();
    let atms = atmospheres();
    println!("backend {:?} ({})", b.device.caps().adapter.backend, b.device.caps().adapter.name);

    // ---- Transmittance texels against `ray_optical_depth_to_top` with 8192 steps -------------
    // Sources of difference, in order of size:
    //  - f16 storage: relative rounding 2^-11 = 4.9e-4 for normal values; subnormals (T < 6.1e-5,
    //    the blue channel of horizon rays) round to a multiple of 6e-8. Bound: 5.5e-4 relative +
    //    4e-8 absolute.
    //  - The texel's (r, mu) is computed in f32 on both sides, but r near 6.4e6 m has 0.5 m
    //    resolution and sqrt/fma round differently on the GPU: a 1 ulp difference in r or mu moves
    //    the ray by about 0.5 m, which changes a 1.2 km scale-height Mie density by 4e-4 and so T
    //    by up to 4e-4 * OD. The bound adds the CPU's own change in T when r and mu move by 2 ulp.
    //  - Integration: 2048 midpoint steps on the GPU against 8192 on the CPU; the midpoint error of
    //    the 1100 km horizon ray at 2048 steps is about 6e-5 of its optical depth (measured at 512
    //    steps: 1e-3 relative, which is why the default is 2048 and not 512).
    const T_REL: f32 = 5.5e-4;
    const T_ABS: f32 = 4e-8;
    let t_of = |atm: &Atmosphere, r: f32, mu: f32, c: usize| (-ray_optical_depth_to_top(atm, r, mu, 8192)[c]).exp();
    let ulp = |x: f32, n: i32| f32::from_bits((x.to_bits() as i64 + n as i64) as u32);
    for (a, atm) in atms.iter().enumerate() {
        let mut w = Worst::new();
        let mut checked = 0;
        for j in (0..T_SIZE.1).filter(|j| j % 3 == 0 || *j == T_SIZE.1 - 1) {
            for i in (0..T_SIZE.0).filter(|i| i % 5 == 0 || *i == T_SIZE.0 - 1) {
                let rm = transmittance_lut_r_mu(atm, Vec2::new(unit(i, T_SIZE.0), unit(j, T_SIZE.1)));
                let got = b.t_data[a][(j * T_SIZE.0 + i) as usize];
                assert_eq!(got[3], 1.0);
                for (c, &g) in got.iter().take(3).enumerate() {
                    let want = t_of(atm, rm.x, rm.y, c);
                    let spread = [(-2, 0), (2, 0), (0, -2), (0, 2)].iter().map(|(dr, dm)| (t_of(atm, ulp(rm.x, *dr), ulp(rm.y, *dm), c) - want).abs()).fold(0.0, f32::max);
                    w.add(g, want, T_REL, T_ABS + spread, 1e-4, || format!("{} texel ({i}, {j}) channel {c}: r {} mu {}", NAMES[a], rm.x, rm.y));
                }
                checked += 1;
            }
        }
        println!("transmittance {:<8} {checked} texels: worst |gpu - cpu| {:.2e}, worst relative (T > 1e-4) {:.2e}, {:.2}x the bound ({})", NAMES[a], w.abs, w.rel, w.ratio, w.at);
        assert!(w.ratio <= 1.0, "{}", w.at);
        if a == 2 {
            assert!(b.t_data[a].iter().all(|t| *t == [1.0, 1.0, 1.0, 1.0]), "airless: transmittance exactly 1");
        }
    }

    // ---- Multiscattering texels against `multiscattering_psi` --------------------------------
    // The CPU integrates the sun rays (128 steps) where the GPU reads the transmittance LUT, with
    // the same 256 directions and 32 steps, so the difference is the LUT's f16 storage and
    // interpolation, plus f16 on the output. Measured worst: 7e-4 relative (psi > 1e-3) and 3.6e-5
    // absolute (Earth); bound 1.5e-3 relative + 2e-5 absolute.
    const MS_REL: f32 = 1.5e-3;
    const MS_ABS: f32 = 2e-5;
    for (a, atm) in atms.iter().enumerate() {
        let mut w = Worst::new();
        let mut checked = 0;
        for j in (0..MS_SIZE.1).step_by(5).chain([MS_SIZE.1 - 1]) {
            for i in (0..MS_SIZE.0).step_by(5).chain([MS_SIZE.0 - 1]) {
                let rm = multiscattering_lut_r_mu(atm, Vec2::new((i as f32 + 0.5) / MS_SIZE.0 as f32, (j as f32 + 0.5) / MS_SIZE.1 as f32), Vec2::new(MS_SIZE.0 as f32, MS_SIZE.1 as f32));
                let want = multiscattering_psi(atm, rm.x, rm.y, MS_DIRS, MS_STEPS, 128);
                let got = b.ms_data[a][(j * MS_SIZE.0 + i) as usize];
                for c in 0..3 {
                    w.add(got[c], want[c], MS_REL, MS_ABS, 1e-3, || format!("{} texel ({i}, {j}) channel {c}: r {} mu_sun {}", NAMES[a], rm.x, rm.y));
                }
                checked += 1;
            }
        }
        println!("multiscattering {:<8} {checked} texels: worst |gpu - cpu| {:.2e}, worst relative (psi > 1e-3) {:.2e}, {:.2}x the bound ({})", NAMES[a], w.abs, w.rel, w.ratio, w.at);
        assert!(w.ratio <= 1.0, "{}", w.at);
    }
    // Sample-count convergence of the CPU reference itself: the bake's 64 x 20 against 512 x 48 at
    // a few texels (at 64 x 20, Bevy's counts, the same comparison is off by 10 % at (28, 15) and (31, 31): the sphere integral
    // is under-sampled; the LUT contains the bake's own sampling error, which is not f16 or
    // interpolation error, so it gets its own, looser, bound).
    let earth = &atms[0];
    let mut worst_conv: f32 = 0.0;
    for (i, j) in [(4u32, 0u32), (20, 8), (28, 15), (10, 31), (31, 31)] {
        let rm = multiscattering_lut_r_mu(earth, Vec2::new((i as f32 + 0.5) / 32.0, (j as f32 + 0.5) / 32.0), Vec2::new(32.0, 32.0));
        let fine = multiscattering_psi(earth, rm.x, rm.y, 1024, 64, 128);
        let got = b.ms_data[0][(j * 32 + i) as usize];
        for c in 0..3 {
            if fine[c] > 1e-3 {
                worst_conv = worst_conv.max((got[c] - fine[c]).abs() / fine[c]);
            }
        }
    }
    println!("multiscattering Earth, bake ({MS_DIRS} dirs, {MS_STEPS} steps, LUT sun rays) vs CPU 1024 dirs, 64 steps, 128 sun steps: worst relative {worst_conv:.2e}");
    assert!(worst_conv < 0.05, "{worst_conv}");
}

#[test]
fn lookups_and_the_raymarch_match_the_cpu_reference() {
    let mut b = bake();
    let atms = atmospheres();
    let sampler_free = |atm: &Atmosphere, r: f32, mu: f32| -> Vec3 {
        // The exact transmittance the lit pass wants, by integration.
        if ray_intersects_ground(atm, r, mu) {
            return Vec3::ZERO;
        }
        if r > atm.top_radius {
            if mu >= 0.0 {
                return Vec3::ONE;
            }
            let od = ray_optical_depth(atm, r, mu, 4096);
            return Vec3::new((-od.x).exp(), (-od.y).exp(), (-od.z).exp());
        }
        let od = ray_optical_depth_to_top(atm, r, mu, 4096);
        Vec3::new((-od.x).exp(), (-od.y).exp(), (-od.z).exp())
    };

    // ---- atmosphere_transmittance / atmosphere_multiscattering at random (r, mu) -------------
    // One bilinear tap in a 256 x 64 f16 LUT. Error sources: f16 (4.9e-4 relative), interpolating
    // exp(-OD) linearly between texels (largest where T changes fastest per texel: rays grazing the
    // ground from high up, where OD is large and one texel is a kilometre of closest-approach
    // height, so T changes by a factor of several per texel), and the bake's steps. Measured on
    // 9000 lookups: absolute error at most 2.5e-3 (Earth) and 1.3e-3 (Mars) anywhere, 99 % under
    // 8e-4, and 0.73 % relative where T > 0.1. Bound: 6e-3 relative + 3e-3 absolute: an error of
    // 3e-3 in the transmittance of sunlight is invisible, and the large relative errors sit at
    // T ~ 1e-2 and below. Storing optical depth instead of T would remove them (see the report).
    const L_REL: f32 = 6e-3;
    const L_ABS: f32 = 3e-3;
    let mut rng = Rng(0x2545F4914F6CDD1D);
    let mut cases = Vec::new();
    let mut meta = Vec::new();
    for (a, atm) in atms.iter().enumerate() {
        for k in 0..3000 {
            let altitude_cap = atm.top_radius - atm.bottom_radius;
            let r = match k % 6 {
                0 => atm.bottom_radius,
                1 => atm.top_radius + rng.range(0.0, 3.0e5),
                _ => atm.bottom_radius + altitude_cap * rng.unit().powi(2),
            };
            let mu = if k % 5 == 0 {
                // near the horizon of this radius, either side
                let h = -(1.0 - (atm.bottom_radius / r).powi(2)).max(0.0).sqrt();
                (h + rng.range(-0.05, 0.05)).clamp(-1.0, 1.0)
            } else {
                rng.range(-1.0, 1.0)
            };
            cases.extend_from_slice(&[a as f32, r, mu, rng.range(-1.0, 1.0)]);
            meta.push((a, r, mu, cases[cases.len() - 1]));
        }
    }
    let gpu = run(&mut b, "lookup", 4, &cases);
    let (mut wt, mut wp) = (Worst::new(), Worst::new());
    let mut ground_zero = 0;
    let mut above_one = 0;
    for (i, (a, r, mu, mu_sun)) in meta.iter().enumerate() {
        let atm = &atms[*a];
        let want_t = sampler_free(atm, *r, *mu);
        for c in 0..3 {
            wt.add(gpu[i * 6 + c], want_t[c], L_REL, L_ABS, 1e-3, || format!("{} r {r} mu {mu} channel {c}: gpu {} cpu {}", NAMES[*a], gpu[i * 6 + c], want_t[c]));
        }
        if ray_intersects_ground(atm, *r, *mu) {
            assert_eq!(&gpu[i * 6..i * 6 + 3], &[0.0; 3], "ground hit gives 0");
            ground_zero += 1;
        }
        if *r > atm.top_radius && *mu >= 0.0 {
            assert_eq!(&gpu[i * 6..i * 6 + 3], &[1.0; 3], "above the top, pointing away: 1");
            above_one += 1;
        }
        // psi against the CPU mirror of the LUT's bake with exact sun rays, 64 x 20.
        if i % 30 == 0 && *r <= atm.top_radius {
            let want = multiscattering_psi(atm, *r, *mu_sun, MS_DIRS, MS_STEPS, 128);
            for c in 0..3 {
                // Bound: 2 % relative (bilinear interpolation of a smooth 32 x 32 table, f16, the bake's
                // LUT sun rays) + 4e-4 absolute: the ground-reflection term is max(mu_sun, 0) * albedo /
                // pi, which has a kink at mu_sun = 0 that the table smooths over half a texel
                // (0.5 / 31 * 0.5 * albedo / pi ~ 3e-4 for albedo 0.3, more than psi itself on the
                // airless body, where psi is only the ground term and multiplies zero scattering).
                wp.add(gpu[i * 6 + 3 + c], want[c], 2e-2, 4e-4, 1e-3, || format!("{} r {r} mu_sun {mu_sun} channel {c}: gpu {} cpu {}", NAMES[*a], gpu[i * 6 + 3 + c], want[c]));
            }
        }
    }
    println!(
        "atmosphere_transmittance: {} lookups ({ground_zero} ground hits = 0, {above_one} above the top pointing away = 1): worst |gpu - cpu| {:.2e}, worst relative (T > 1e-3) {:.2e}, {:.2}x the bound ({})",
        meta.len(),
        wt.abs,
        wt.rel,
        wt.ratio,
        wt.at
    );
    println!("atmosphere_multiscattering: worst |gpu - cpu| {:.2e}, worst relative (psi > 1e-3) {:.2e}, {:.2}x the bound ({})", wp.abs, wp.rel, wp.ratio, wp.at);
    assert!(wt.ratio <= 1.0, "{}", wt.at);
    assert!(wp.ratio <= 1.0, "{}", wp.at);

    // ---- atmosphere_raymarch against the CPU reference ---------------------------------------
    struct March {
        label: &'static str,
        atmosphere: usize,
        pos: Vec3,
        dir: Vec3,
        t_max: f32,
        sun: Vec3,
        ground: bool,
    }
    let earth = &atms[0];
    let r_e = earth.bottom_radius;
    let up = Vec3::Y;
    // Directions by elevation above the horizontal plane at the viewer, azimuth in the x-z plane.
    let dir = |elevation_deg: f32, azimuth_deg: f32| {
        let (e, a) = (elevation_deg.to_radians(), azimuth_deg.to_radians());
        Vec3::new(a.sin() * e.cos(), e.sin(), -a.cos() * e.cos()).normalize()
    };
    let sun_at = |elevation_deg: f32| dir(elevation_deg, 0.0);
    let limb = {
        // From 400 km, looking at the limb: the ray whose closest approach is 30 km above the ground.
        let r = r_e + 4.0e5;
        let mu = -(1.0 - ((r_e + 3.0e4) / r).powi(2)).sqrt();
        Vec3::new(0.0, mu, -(1.0 - mu * mu).sqrt())
    };
    let marches = vec![
        March { label: "ground, horizon, sun 30 deg up, 90 deg off", atmosphere: 0, pos: up * (r_e + 2.0), dir: dir(2.0, 90.0), t_max: 1e30, sun: sun_at(30.0), ground: true },
        March { label: "ground, zenith, sun 3 deg up", atmosphere: 0, pos: up * (r_e + 2.0), dir: dir(90.0, 0.0), t_max: 1e30, sun: sun_at(3.0), ground: true },
        March { label: "ground, toward the sun 25 deg up (Mie lobe)", atmosphere: 0, pos: up * (r_e + 2.0), dir: dir(22.0, 0.0), t_max: 1e30, sun: sun_at(25.0), ground: true },
        March { label: "ground, 20 deg below the horizon, ground reflection", atmosphere: 0, pos: up * (r_e + 2.0), dir: dir(-20.0, 140.0), t_max: 1e30, sun: sun_at(40.0), ground: true },
        March { label: "ground, sun below the horizon (twilight, -4 deg)", atmosphere: 0, pos: up * (r_e + 2.0), dir: dir(10.0, 0.0), t_max: 1e30, sun: sun_at(-4.0), ground: true },
        March { label: "aerial perspective: 20 km, sun 20 deg up", atmosphere: 0, pos: up * (r_e + 100.0), dir: dir(1.0, 60.0), t_max: 2.0e4, sun: sun_at(20.0), ground: false },
        March { label: "5 km up, looking down 30 deg", atmosphere: 0, pos: up * (r_e + 5000.0), dir: dir(-30.0, 90.0), t_max: 1e30, sun: sun_at(35.0), ground: true },
        March { label: "orbit 400 km, at the limb (30 km grazing)", atmosphere: 0, pos: up * (r_e + 4.0e5), dir: limb, t_max: 1e30, sun: Vec3::new(1.0, 0.3, -0.5).normalize(), ground: true },
        March { label: "orbit 400 km, nadir, sun overhead", atmosphere: 0, pos: up * (r_e + 4.0e5), dir: -Vec3::Y, t_max: 1e30, sun: Vec3::Y, ground: true },
        March { label: "orbit 400 km, looking away", atmosphere: 0, pos: up * (r_e + 4.0e5), dir: Vec3::Y, t_max: 1e30, sun: Vec3::Y, ground: true },
        March { label: "Mars ground, horizon, sun 20 deg up", atmosphere: 1, pos: up * (atms[1].bottom_radius + 2.0), dir: dir(1.0, 90.0), t_max: 1e30, sun: sun_at(20.0), ground: true },
        March { label: "Mars ground, 15 deg up toward the sun", atmosphere: 1, pos: up * (atms[1].bottom_radius + 2.0), dir: dir(14.0, 0.0), t_max: 1e30, sun: sun_at(10.0), ground: true },
        March { label: "airless, looking at the horizon", atmosphere: 2, pos: up * (atms[2].bottom_radius + 2.0), dir: dir(1.0, 90.0), t_max: 1e30, sun: sun_at(30.0), ground: true },
        March { label: "airless, looking down at the ground", atmosphere: 2, pos: up * (atms[2].bottom_radius + 2.0), dir: dir(-30.0, 90.0), t_max: 1e30, sun: sun_at(30.0), ground: true },
    ];
    let illuminance = Vec3::new(1.0, 0.95, 0.85);
    // Reference: 256 midpoint samples, exact transmittance (4096 steps), psi_ms from 64 directions
    // x 20 steps x 128 sun steps: what the LUTs approximate.
    let reference = |m: &March| {
        let atm = &atms[m.atmosphere];
        atmosphere_raymarch_with(
            atm,
            m.pos,
            m.dir,
            m.t_max,
            m.sun,
            illuminance,
            256,
            m.ground,
            &|r, mu| sampler_free(atm, r, mu),
            &|r, mu| if atm.top_radius > atm.bottom_radius { multiscattering_psi(atm, r.min(atm.top_radius), mu, MS_DIRS, MS_STEPS, 64) } else { Vec3::ZERO },
        )
    };
    let refs: Vec<AtmosphereRaymarch> = marches.iter().map(reference).collect();
    // The same march on the CPU, but reading the baked texels back from the GPU with a CPU copy of the
    // bilinear clamp sampler: isolates the WGSL port from LUT error.
    let bilinear = |data: &[[f32; 4]], size: (u32, u32), uv: Vec2| -> Vec3 {
        let p = uv * Vec2::new(size.0 as f32, size.1 as f32) - 0.5;
        let (x0, y0) = (p.x.floor(), p.y.floor());
        let (fx, fy) = (p.x - x0, p.y - y0);
        let at = |x: f32, y: f32| {
            let t = data[(y.clamp(0.0, size.1 as f32 - 1.0) as u32 * size.0 + x.clamp(0.0, size.0 as f32 - 1.0) as u32) as usize];
            Vec3::new(t[0], t[1], t[2])
        };
        at(x0, y0).lerp(at(x0 + 1.0, y0), fx).lerp(at(x0, y0 + 1.0).lerp(at(x0 + 1.0, y0 + 1.0), fx), fy)
    };
    let (t_data, ms_data) = (b.t_data.clone(), b.ms_data.clone());
    let lut_march = |m: &March, steps: u32| {
        let atm = &atms[m.atmosphere];
        let (td, md) = (&t_data[m.atmosphere], &ms_data[m.atmosphere]);
        atmosphere_raymarch_with(
            atm,
            m.pos,
            m.dir,
            m.t_max,
            m.sun,
            illuminance,
            steps,
            m.ground,
            &|r, mu| {
                if ray_intersects_ground(atm, r, mu) {
                    return Vec3::ZERO;
                }
                bilinear(td, T_SIZE, unit_to_sub_uvs(transmittance_lut_uv(atm, r, mu), Vec2::new(T_SIZE.0 as f32, T_SIZE.1 as f32)))
            },
            &|r, mu| bilinear(md, MS_SIZE, multiscattering_lut_uv(atm, r, mu, Vec2::new(MS_SIZE.0 as f32, MS_SIZE.1 as f32))),
        )
    };
    // Three comparisons per case and step count, each with its own bound:
    //  1. GPU against the CPU march that reads the same baked texels with a CPU bilinear clamp
    //     sampler (`lut_march`, same step count): checks the WGSL port and nothing else. Only f32
    //     rounding and the GPU's sampler weight precision (8 fractional bits on Apple GPUs, so one
    //     tap can be off by 2^-9 of the texel difference) separate them. Bound 5e-3 of the peak.
    //  2. GPU against the exact reference (256 midpoints, exact transmittance, exact psi): the whole
    //     error of the LUT approach. Bound `lum_rel` of the peak channel, measured below.
    //  3. Transmittance output against the exact one, which has no LUT in it, only quadrature.
    const LUM_ABS: f32 = 1e-6;
    const TR_ABS: f32 = 1e-5;
    const PORT_REL: f32 = 5e-3;
    // (steps, lum_rel, tr_rel). The midpoint rule's error falls as 1/steps^2: at 32 steps uniform
    // samples are 30 km apart on the horizon ray and 2 km on the 25 degree ray through a 1.2 km Mie
    // layer, which is what makes the Mie lobe case 11 % off; at 128 steps it is 1 %. At 128 steps
    // the rest is LUT: psi is interpolated linearly in altitude with 3 km texels against an 8 km
    // scale height (measured by swapping one LUT for the exact function: psi's LUT alone costs
    // 1.9 % on the horizon case, the transmittance LUT 0.03 %), and in twilight T(sun) is tiny and
    // changes by a factor of e per texel, so linear interpolation of T is poor there: 11.6 % of the
    // peak at 128 steps, which gets its own bound of 15 % below. Measured worst elsewhere at 128
    // steps: 3.5 % (Mars horizon: psi LUT, as on Earth), 1.9 % (Earth horizon, aerial perspective).
    for (steps, lum_rel, tr_rel) in [(128u32, 0.05f32, 1e-3f32), (32, 0.15, 1.2e-2)] {
        let mut data = Vec::new();
        for m in &marches {
            data.extend_from_slice(&[m.atmosphere as f32, m.pos.x, m.pos.y, m.pos.z, m.dir.x, m.dir.y, m.dir.z, m.t_max, m.sun.x, m.sun.y, m.sun.z, illuminance.x, illuminance.y, illuminance.z, steps as f32, m.ground as u32 as f32]);
        }
        let gpu = run(&mut b, "march", 16, &data);
        println!("raymarch, {steps} steps on the GPU:");
        let (mut worst_lum, mut worst_port, mut worst_tr): (f32, f32, f32) = (0.0, 0.0, 0.0);
        for (i, m) in marches.iter().enumerate() {
            let want = &refs[i];
            let emu = lut_march(m, steps);
            let peak = want.luminance.max_element();
            let l = Vec3::new(gpu[i * 6], gpu[i * 6 + 1], gpu[i * 6 + 2]);
            let t = Vec3::new(gpu[i * 6 + 3], gpu[i * 6 + 4], gpu[i * 6 + 5]);
            assert!(l.is_finite() && t.is_finite(), "{}", m.label);
            let lum_err = (l - want.luminance).abs().max_element() / peak.max(1e-9);
            let port_err = (l - emu.luminance).abs().max_element() / peak.max(1e-9);
            let tr_err = (t - want.transmittance).abs() / (tr_rel * want.transmittance.abs() + TR_ABS);
            println!("  {:<54} L {:>9.4?} vs exact: {:.2e} of peak, vs CPU-on-texels: {:.2e}; T bound used {:.2}", m.label, l, lum_err, port_err, tr_err.max_element());
            if peak > 1e-6 {
                worst_lum = worst_lum.max(lum_err);
                worst_port = worst_port.max(port_err);
                let bound = if m.label.contains("twilight") { 0.15 } else { lum_rel };
                assert!((l - want.luminance).abs().max_element() <= bound * peak + LUM_ABS, "{}: {l:?} vs exact {:?}", m.label, want.luminance);
                assert!((l - emu.luminance).abs().max_element() <= PORT_REL * peak + LUM_ABS, "{}: {l:?} vs CPU on the same texels {:?}", m.label, emu.luminance);
            } else {
                assert!(l.max_element() <= LUM_ABS * 10.0, "{}: expected no light, got {l:?}", m.label);
            }
            worst_tr = worst_tr.max(tr_err.max_element());
            assert!(tr_err.max_element() <= 1.0, "{}: transmittance {t:?} vs {:?}", m.label, want.transmittance);
        }
        println!("  worst: {worst_lum:.2e} of peak vs exact (bound {lum_rel}), {worst_port:.2e} vs CPU-on-texels (bound {PORT_REL}), transmittance {worst_tr:.2}x its bound");
    }
    // The airless body scatters nothing and absorbs nothing; looking away from the planet from orbit
    // is empty.
    for i in [9usize, 12] {
        assert_eq!(refs[i].transmittance, Vec3::ONE, "{}", marches[i].label);
        assert_eq!(refs[i].luminance, Vec3::ZERO, "{}", marches[i].label);
    }
}
