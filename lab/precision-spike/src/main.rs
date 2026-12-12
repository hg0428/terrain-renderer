//! F2 lab: how precisely, how deterministically and how cheaply does the GPU turn an exact
//! (f64) position into a camera-relative f32 position, for each candidate representation?
//! Answers open decision 5 (sector size) and the sectors-vs-hi/lo question with measurements on
//! the GPU we have (M3 Max, Metal; wgpu compiles MSL with Metal's default fast math).
//!
//! Variants. Each runs on the GPU and is mirrored on the CPU with the same f32/integer operations
//! in the same order, so a bitwise mismatch means the GPU compiler changed the arithmetic.
//! - `f32`:            f32(p) − f32(c)
//! - `hilo`:           (p_hi − c_hi) + (p_lo − c_lo)                       (Unreal-LWC-like pair)
//! - `hilo-2diff`:     hi difference plus its exact error term (two-diff), then the lo difference
//! - `float S A`:      (p_sec − c_sec)·S + (p_off − c_off)                   (core-model §2 proposal)
//! - `float S B`:      (p_off + (p_sec − c_sec)·S) − c_off                   (sector shift first)
//! - `float S B+res`:  B, then minus the camera's f64 rounding residual
//! - `fixed S`:        64-bit fixed point split as (hi: i32 = floor(x/S), lo: u32 = frac·2^32);
//!   integer subtraction with borrow, converted to f32 once at the end.
//! - `fixed S+res`:    the same, minus the camera's residual (sub-micrometre)
//!
//! `cargo run -p precision-spike --release`

// Per-component loops over parallel arrays read more clearly with an index.
#![allow(clippy::needless_range_loop)]

use gpu::*;
use std::time::Instant;

// ---- Inputs -------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Case {
    cam: [f64; 3],
    point: [f64; 3],
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// Spacing of f32 values at `v`.
fn ulp(v: f32) -> f64 {
    let a = v.abs();
    (f32::from_bits(a.to_bits() + 1) - a) as f64
}

fn hilo(x: [f64; 3]) -> ([f32; 3], [f32; 3]) {
    let hi = x.map(|v| v as f32);
    let lo = [0, 1, 2].map(|i| (x[i] - hi[i] as f64) as f32);
    (hi, lo)
}

struct FloatSplit {
    sector: [i32; 3],
    offset: [f32; 3],
    /// The f64 value minus what (sector, offset) represents.
    residual: [f64; 3],
}

fn float_split(x: [f64; 3], s: f64) -> FloatSplit {
    let mut out = FloatSplit { sector: [0; 3], offset: [0.0; 3], residual: [0.0; 3] };
    for i in 0..3 {
        let k = (x[i] / s).round();
        let exact = x[i] - k * s; // exact: x and k·s are within a factor of two
        // Wrapping cast: out-of-range sectors show what the GPU would compute.
        out.sector[i] = k as i64 as i32;
        out.offset[i] = exact as f32;
        out.residual[i] = exact - out.offset[i] as f64;
    }
    out
}

struct FixedSplit {
    hi: [i32; 3],
    lo: [u32; 3],
    residual: [f64; 3],
}

fn fixed_split(x: [f64; 3], s: f64) -> FixedSplit {
    let scale = 4294967296.0 / s; // fixed-point units per metre
    let mut out = FixedSplit { hi: [0; 3], lo: [0; 3], residual: [0.0; 3] };
    for i in 0..3 {
        let f = (x[i] * scale).round() as i64;
        out.hi[i] = (f >> 32) as i32; // wraps out of range, like float_split
        out.lo[i] = f as u32;
        out.residual[i] = x[i] - f as f64 / scale;
    }
    out
}

fn v4f(a: [f32; 3], w: f32) -> [u32; 4] {
    [a[0].to_bits(), a[1].to_bits(), a[2].to_bits(), w.to_bits()]
}
fn v4i(a: [i32; 3]) -> [u32; 4] {
    [a[0] as u32, a[1] as u32, a[2] as u32, 0]
}
fn v4u(a: [u32; 3]) -> [u32; 4] {
    [a[0], a[1], a[2], 0]
}

// ---- Variants -----------------------------------------------------------------------------

type Encode = Box<dyn Fn(&Case) -> Vec<[u32; 4]>>;
type Mirror = Box<dyn Fn(&Case) -> Vec<([f32; 3], Option<f64>)>>;

/// One GPU pipeline that computes `outputs.len()` render-space results per case.
struct Group {
    /// The variant's unit (sector size); also the boundary the swimming test crosses.
    unit: f64,
    /// Whether the split floors (fixed) or rounds (float sectors) to its unit.
    floors: bool,
    outputs: Vec<String>,
    /// One vec4 (as raw 32-bit words) per input binding.
    encode: Encode,
    /// CPU mirror: per output, the value and (where derived) its per-component error bound.
    cpu: Mirror,
    pipeline: ComputePipeline,
    layout: BindingLayout,
    inputs: usize,
}

const FLOAT_SHADER: &str = "
@group(1) @binding(0) var<storage, read> c_hi: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> c_lo: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> p_hi: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read> p_lo: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= arrayLength(&c_hi)) { return; }
    let a = p_hi[i].xyz;
    let b = c_hi[i].xyz;
    let lo = p_lo[i].xyz - c_lo[i].xyz;
    out[3u * i] = vec4<f32>(a - b, 0.0);
    out[3u * i + 1u] = vec4<f32>((a - b) + lo, 0.0);
    let s = a - b;
    let bb = s - a;
    let err = (a - (s - bb)) - (b + bb);
    out[3u * i + 2u] = vec4<f32>(s + (err + lo), 0.0);
}";

fn sector_shader(s: f64) -> String {
    format!(
        "
const S: f32 = {s:.1};
@group(1) @binding(0) var<storage, read> c_sec: array<vec4<i32>>;
@group(1) @binding(1) var<storage, read> c_off: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> p_sec: array<vec4<i32>>;
@group(1) @binding(3) var<storage, read> p_off: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read> c_res: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let i = g.x;
    if (i >= arrayLength(&c_sec)) {{ return; }}
    let k = vec3<f32>(p_sec[i].xyz - c_sec[i].xyz);
    let po = p_off[i].xyz;
    let co = c_off[i].xyz;
    out[3u * i] = vec4<f32>(k * S + (po - co), 0.0);
    let b = (po + k * S) - co;
    out[3u * i + 1u] = vec4<f32>(b, 0.0);
    out[3u * i + 2u] = vec4<f32>(b - c_res[i].xyz, 0.0);
}}"
    )
}

/// The candidate `GpuPos` conversion, written as the library function would be.
fn fixed_wgsl(s: f64) -> String {
    format!(
        "
const UNIT: f32 = {s:.1};
const FRAC: f32 = {frac:e};

fn fixed_sub(p_hi: vec3<i32>, p_lo: vec3<u32>, c_hi: vec3<i32>, c_lo: vec3<u32>) -> vec3<f32> {{
    let lo = p_lo - c_lo;
    let borrow = select(vec3<u32>(0u), vec3<u32>(1u), p_lo < c_lo);
    let hi = bitcast<vec3<i32>>(bitcast<vec3<u32>>(p_hi) - bitcast<vec3<u32>>(c_hi) - borrow);
    let near = bitcast<vec3<i32>>(lo);
    let fits = hi == (near >> vec3<u32>(31u));
    let far = vec3<f32>(hi) * UNIT + vec3<f32>(lo) * FRAC;
    return select(far, vec3<f32>(near) * FRAC, fits);
}}",
        frac = s / 4294967296.0
    )
}

fn fixed_shader(s: f64) -> String {
    format!(
        "{}
@group(1) @binding(0) var<storage, read> c_hi: array<vec4<i32>>;
@group(1) @binding(1) var<storage, read> c_lo: array<vec4<u32>>;
@group(1) @binding(2) var<storage, read> p_hi: array<vec4<i32>>;
@group(1) @binding(3) var<storage, read> p_lo: array<vec4<u32>>;
@group(1) @binding(4) var<storage, read> c_res: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let i = g.x;
    if (i >= arrayLength(&c_hi)) {{ return; }}
    let r = fixed_sub(p_hi[i].xyz, p_lo[i].xyz, c_hi[i].xyz, c_lo[i].xyz);
    out[2u * i] = vec4<f32>(r, 0.0);
    out[2u * i + 1u] = vec4<f32>(r - c_res[i].xyz, 0.0);
}}",
        fixed_wgsl(s)
    )
}

fn cpu_float(c: &Case) -> Vec<([f32; 3], Option<f64>)> {
    let (ch, cl) = hilo(c.cam);
    let (ph, pl) = hilo(c.point);
    let mut out = [[0.0f32; 3]; 3];
    for i in 0..3 {
        let (a, b) = (ph[i], ch[i]);
        let lo = pl[i] - cl[i];
        out[0][i] = a - b;
        out[1][i] = (a - b) + lo;
        let s = a - b;
        let bb = s - a;
        let err = (a - (s - bb)) - (b + bb);
        out[2][i] = s + (err + lo);
    }
    out.into_iter().map(|v| (v, None)).collect()
}

fn cpu_sector(s: f64, c: &Case) -> Vec<([f32; 3], Option<f64>)> {
    let (a, b) = (float_split(c.cam, s), float_split(c.point, s));
    let s32 = s as f32;
    let mut out = [[0.0f32; 3]; 3];
    let mut bound = [0.0f64; 3];
    for i in 0..3 {
        let k = b.sector[i].wrapping_sub(a.sector[i]) as f32;
        let (po, co) = (b.offset[i], a.offset[i]);
        let d = po - co;
        out[0][i] = k * s32 + d;
        let q = po + k * s32;
        out[1][i] = q - co;
        out[2][i] = out[1][i] - a.residual[i] as f32;
        let enc = (a.residual[i] - b.residual[i]).abs();
        // A: rounding of (po − co), then of the sum.
        bound[0] = bound[0].max(enc + ulp(d) / 2.0 + ulp(out[0][i]) / 2.0);
        // B: rounding of q (none when k = 0), then of the difference.
        let rq = if k == 0.0 { 0.0 } else { ulp(q) / 2.0 };
        bound[1] = bound[1].max(enc + rq + ulp(out[1][i]) / 2.0);
        // B+res: B with the camera's residual removed, plus one more rounding.
        let e = b.residual[i].abs() + rq + ulp(out[1][i]) / 2.0 + ulp(out[2][i]) / 2.0 + ulp(a.residual[i] as f32) / 2.0;
        bound[2] = bound[2].max(e);
    }
    (0..3).map(|v| (out[v], Some(bound[v]))).collect()
}

fn cpu_fixed(s: f64, c: &Case) -> Vec<([f32; 3], Option<f64>)> {
    let (a, b) = (fixed_split(c.cam, s), fixed_split(c.point, s));
    let unit = s as f32;
    let frac = (s / 4294967296.0) as f32;
    let mut out = [[0.0f32; 3]; 2];
    let mut bound = [0.0f64; 2];
    for i in 0..3 {
        let lo = b.lo[i].wrapping_sub(a.lo[i]);
        let borrow = (b.lo[i] < a.lo[i]) as u32;
        let hi = (b.hi[i] as u32).wrapping_sub(a.hi[i] as u32).wrapping_sub(borrow) as i32;
        let near = lo as i32;
        let fits = hi == (near >> 31);
        let r = if fits { near as f32 * frac } else { hi as f32 * unit + lo as f32 * frac };
        out[0][i] = r;
        out[1][i] = r - a.residual[i] as f32;
        let enc = (a.residual[i] - b.residual[i]).abs();
        let conv = if fits {
            ulp(r) / 2.0
        } else {
            ulp(lo as f32) / 2.0 * frac as f64 + ulp(hi as f32) / 2.0 * s + ulp(r) / 2.0
        };
        bound[0] = bound[0].max(enc + conv);
        bound[1] = bound[1].max(b.residual[i].abs() + conv + ulp(out[1][i]) / 2.0 + ulp(a.residual[i] as f32) / 2.0);
    }
    (0..2).map(|v| (out[v], Some(bound[v]))).collect()
}

struct Lab {
    device: Device,
    groups: Vec<Group>,
}

impl Lab {
    fn new() -> Result<Self> {
        let device = Device::new(&DeviceDesc { label: "precision-spike".into(), ..Default::default() })?;
        let mut groups = Vec::new();
        let mut add = |unit: f64, floors: bool, outputs: Vec<String>, inputs: usize, src: String, encode: Encode, cpu: Mirror| -> Result<()> {
            let ro = BindingKind::Storage { read_only: true };
            let mut entries = vec![ro; inputs];
            entries.push(BindingKind::Storage { read_only: false });
            let layout = device.create_binding_layout(&BindingLayoutDesc { label: "lab", entries: &entries })?;
            let shader = device.create_shader(&ShaderDesc { label: "lab", source: &src })?;
            let pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
                label: "lab",
                shader: &shader,
                entry: "main",
                sets: &[&layout],
                immediate_size: 0,
            })?;
            groups.push(Group { unit, floors, outputs, encode, cpu, pipeline, layout, inputs });
            Ok(())
        };

        add(
            4096.0,
            false,
            vec!["f32".into(), "hilo".into(), "hilo-2diff".into()],
            4,
            FLOAT_SHADER.into(),
            Box::new(|c| {
                let (ch, cl) = hilo(c.cam);
                let (ph, pl) = hilo(c.point);
                vec![v4f(ch, 0.0), v4f(cl, 0.0), v4f(ph, 0.0), v4f(pl, 0.0)]
            }),
            Box::new(cpu_float),
        )?;
        for s in [1024.0, 4096.0, 8192.0, 65536.0] {
            let k = s / 1024.0;
            add(
                s,
                false,
                vec![format!("float {k}k A"), format!("float {k}k B"), format!("float {k}k B+res")],
                5,
                sector_shader(s),
                Box::new(move |c| {
                    let (a, b) = (float_split(c.cam, s), float_split(c.point, s));
                    vec![v4i(a.sector), v4f(a.offset, 0.0), v4i(b.sector), v4f(b.offset, 0.0), v4f(a.residual.map(|r| r as f32), 0.0)]
                }),
                Box::new(move |c| cpu_sector(s, c)),
            )?;
        }
        for s in [4096.0, 8192.0, 65536.0] {
            let k = s / 1024.0;
            add(
                s,
                true,
                vec![format!("fixed {k}k"), format!("fixed {k}k+res")],
                5,
                fixed_shader(s),
                Box::new(move |c| {
                    let (a, b) = (fixed_split(c.cam, s), fixed_split(c.point, s));
                    vec![v4i(a.hi), v4u(a.lo), v4i(b.hi), v4u(b.lo), v4f(a.residual.map(|r| r as f32), 0.0)]
                }),
                Box::new(move |c| cpu_fixed(s, c)),
            )?;
        }
        Ok(Self { device, groups })
    }

    fn storage(&self, bytes: &[u8]) -> Result<Buffer> {
        self.device
            .create_buffer_init(&BufferDesc { label: "lab input", size: 0, usage: BufferUsage::STORAGE, pool: MemoryPool::BUFFERS }, bytes)
    }

    /// Runs group `gi` over `cases`; returns, per case, one result per output.
    fn run(&self, gi: usize, cases: &[Case]) -> Result<Vec<Vec<[f32; 3]>>> {
        let g = &self.groups[gi];
        let mut ins: Vec<Vec<[u32; 4]>> = vec![Vec::with_capacity(cases.len()); g.inputs];
        for c in cases {
            for (v, x) in ins.iter_mut().zip((g.encode)(c)) {
                v.push(x);
            }
        }
        let bufs: Vec<Buffer> = ins.iter().map(|v| self.storage(bytemuck::cast_slice(v))).collect::<Result<_>>()?;
        let per = g.outputs.len();
        let size = (cases.len() * per * 16) as u64;
        let out = self.device.create_buffer(&BufferDesc {
            label: "lab output",
            size,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })?;
        let mut bindings: Vec<Binding> = bufs.iter().map(Binding::Buffer).collect();
        bindings.push(Binding::Buffer(&out));
        let set = self.device.create_binding_set(&g.layout, &bindings)?;
        let mut enc = self.device.encoder("lab");
        {
            let mut pass = enc.compute_pass("lab", false);
            pass.set_pipeline(&g.pipeline);
            pass.set_binding_set(1, &set);
            pass.dispatch((cases.len() as u32).div_ceil(64), 1, 1);
        }
        self.device.submit(QueueKind::Compute, enc);
        let bytes = self.device.read_buffer(&out, 0, size)?;
        let flat: Vec<[f32; 3]> = bytemuck::cast_slice::<u8, [f32; 4]>(&bytes).iter().map(|v| [v[0], v[1], v[2]]).collect();
        Ok(flat.chunks(per).map(|c| c.to_vec()).collect())
    }
}

fn err(gpu: [f32; 3], truth: [f64; 3]) -> f64 {
    norm([gpu[0] as f64 - truth[0], gpu[1] as f64 - truth[1], gpu[2] as f64 - truth[2]])
}

fn fmt_m(m: f64) -> String {
    if m >= 1.0 {
        format!("{m:.0} m")
    } else if m >= 1e-5 {
        format!("{:.3} mm", m * 1e3)
    } else if m == 0.0 {
        "0".into()
    } else {
        format!("{:.2} µm", m * 1e6)
    }
}

/// Deterministic xorshift.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn dir(&mut self) -> [f64; 3] {
        loop {
            let v = [self.next() * 2.0 - 1.0, self.next() * 2.0 - 1.0, self.next() * 2.0 - 1.0];
            let n = norm(v);
            if n > 0.1 && n <= 1.0 {
                return v.map(|c| c / n);
            }
        }
    }
}

// ---- Experiments ---------------------------------------------------------------------------

const RADII: [(f64, &str); 7] = [
    (0.0, "origin"),
    (6.371e6, "Earth"),
    (4.2164e7, "GEO"),
    (3.844e8, "Moon"),
    (1.496e11, "1 AU"),
    (2.9e12, "19 AU"),
    (8.0e12, "53 AU"),
];
const DISTANCES: [f64; 10] = [1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6];

fn accuracy(lab: &Lab) -> Result<()> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let base = {
        let v = [0.37, -0.81, 0.45];
        let n = norm(v);
        v.map(|c| c / n)
    };
    let (mut cases, mut tags) = (Vec::new(), Vec::new());
    for (ri, (r, _)) in RADII.iter().enumerate() {
        for (di, d) in DISTANCES.iter().enumerate() {
            for _ in 0..16 {
                let cam = [0, 1, 2].map(|i| base[i] * r + 123.456_789 * (i as f64 + 1.0) + rng.next());
                let dir = rng.dir();
                cases.push(Case { cam, point: [0, 1, 2].map(|i| cam[i] + dir[i] * d) });
                tags.push((ri, di));
            }
        }
    }

    println!("== Accuracy: |GPU render-space position − f64 truth| ==");
    println!("Columns: camera distance from the origin. Cells: worst absolute error for points 1 mm..100 m away.");
    println!("far rel = worst relative error for points 1 km..1000 km away (cameras out to 19 AU).");
    println!("mismatch = cases where the GPU differs bitwise from the CPU mirror; over bnd = cases above the analytic bound.\n");
    print!("{:<17}", "");
    for (_, n) in RADII {
        print!("{n:>11}");
    }
    println!("{:>10}{:>10}{:>10}", "far rel", "mismatch", "over bnd");
    for (gi, g) in lab.groups.iter().enumerate() {
        let gpu = lab.run(gi, &cases)?;
        for (v, name) in g.outputs.iter().enumerate() {
            let mut near = [0f64; RADII.len()];
            let mut far: f64 = 0.0;
            let (mut mismatch, mut over) = (0, 0);
            for (ci, c) in cases.iter().enumerate() {
                let truth = sub(c.point, c.cam);
                let e = err(gpu[ci][v], truth);
                let (ri, di) = tags[ci];
                if DISTANCES[di] <= 100.0 {
                    near[ri] = near[ri].max(e);
                } else if ri < 6 {
                    far = far.max(e / DISTANCES[di]);
                }
                let (cpu, bound) = (g.cpu)(c)[v];
                mismatch += (cpu.map(f32::to_bits) != gpu[ci][v].map(f32::to_bits)) as usize;
                if let Some(b) = bound {
                    over += (e > b * 3f64.sqrt() * (1.0 + 1e-9)) as usize;
                }
            }
            print!("{name:<17}");
            near.iter().for_each(|e| print!("{:>11}", fmt_m(*e)));
            let has_bound = (g.cpu)(&cases[0])[v].1.is_some();
            println!("{far:>10.1e}{mismatch:>10}{:>10}", if has_bound { over.to_string() } else { "-".into() });
        }
    }
    println!("({} cases per variant)", cases.len());
    Ok(())
}

/// A camera moving 0.1 mm per step across a unit boundary near Earth radius while points stay
/// still. A perfect method keeps each point's error constant; the step-to-step change in error
/// is swimming.
fn swimming(lab: &Lab) -> Result<()> {
    println!("\n== Swimming: camera moves in 0.1 mm steps for 10 cm across a unit boundary at Earth radius ==");
    println!("Worst step-to-step change of a static point's error (points 0.6 m, 6 m, 60 m away): elsewhere / at the crossing.\n");
    let offsets = [[0.5, 0.3, 0.1], [5.0, -3.0, 1.0], [50.0, 30.0, -10.0]];
    let steps = 1001;
    for (gi, g) in lab.groups.iter().enumerate() {
        let s = g.unit;
        // Float sectors round (boundary at k+½), fixed splits floor (boundary at k).
        let boundary = if g.floors { (6.371e6 / s).round() * s } else { ((6.371e6 / s).floor() + 0.5) * s };
        let (y, z) = (1234.567, 8901.234);
        let mut cases = Vec::new();
        for o in offsets {
            let point = [boundary + o[0], y + o[1], z + o[2]];
            cases.extend((0..steps).map(|i| Case { cam: [boundary + (i as f64 - 500.0) * 1e-4, y, z], point }));
        }
        let gpu = lab.run(gi, &cases)?;
        for (v, name) in g.outputs.iter().enumerate() {
            let (mut swim, mut at_cross) = (0f64, 0f64);
            for oi in 0..offsets.len() {
                for i in 1..steps {
                    let (a, b) = (oi * steps + i - 1, oi * steps + i);
                    let ea = sub(gpu[a][v].map(|x| x as f64), sub(cases[a].point, cases[a].cam));
                    let eb = sub(gpu[b][v].map(|x| x as f64), sub(cases[b].point, cases[b].cam));
                    let change = norm(sub(eb, ea));
                    if i == 500 || i == 501 {
                        at_cross = at_cross.max(change);
                    } else {
                        swim = swim.max(change);
                    }
                }
            }
            println!("  {name:<17} {:>12} / {:>12}", fmt_m(swim), fmt_m(at_cross));
        }
    }
    Ok(())
}

/// How far apart can the camera and a point be? Camera at +R, point at −R on the x axis.
fn range(lab: &Lab) -> Result<()> {
    println!("\n== Range: camera at +R, point at −R; relative error of the result ==");
    let rs = [1.0e12, 2.0e12, 4.3e12, 4.5e12, 8.0e12, 9.0e12, 1.7e13, 1.8e13, 1.4e14, 1.5e14];
    print!("{:<17}", "R (AU)");
    rs.iter().for_each(|r| print!("{:>9.1}", r / 1.496e11));
    println!();
    for (gi, g) in lab.groups.iter().enumerate().skip(1) {
        let cases: Vec<Case> = rs.iter().map(|r| Case { cam: [*r, 0.0, 0.0], point: [-r, 0.0, 0.0] }).collect();
        let gpu = lab.run(gi, &cases)?;
        let v = if g.floors { 0 } else { 1 };
        print!("{:<17}", g.outputs[v]);
        for (ci, c) in cases.iter().enumerate() {
            print!("{:>9.0e}", err(gpu[ci][v], sub(c.point, c.cam)) / (2.0 * c.cam[0]));
        }
        println!();
    }
    Ok(())
}

/// ALU cost: each thread converts 256 positions held in registers, so memory traffic is
/// negligible. The loop also synthesizes its inputs (float-to-int conversions, bitcasts), so
/// the figures are rough upper bounds, not a ranking; the hilo row in particular is not
/// meaningful (its inputs are not a real hi/lo pair).
fn cost(lab: &Lab) -> Result<()> {
    println!("\n== Cost: register-resident conversions (ALU only), median wall time of one dispatch ==");
    let body = |kind: &str| -> String {
        let (decl, conv) = match kind {
            "f32" => ("", "let r = p - c;"),
            "hilo" => ("", "let r = (p - c) + (p * 1e-7 - c * 1e-7);"),
            "float B" => ("const S: f32 = 4096.0;", "let r = (p + vec3<f32>(vec3<i32>(p) - vec3<i32>(c)) * S) - c;"),
            _ => ("", "let r = fixed_sub(vec3<i32>(p), bitcast<vec3<u32>>(p), vec3<i32>(c), bitcast<vec3<u32>>(c));"),
        };
        let lib = if kind == "fixed" { fixed_wgsl(4096.0) } else { String::new() };
        format!(
            "{lib}
{decl}
@group(1) @binding(0) var<storage, read_write> out: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    var acc = vec3<f32>(0.0);
    var p = vec3<f32>(f32(g.x), f32(g.x ^ 7u), f32(g.x * 3u)) * 1.25;
    let c = vec3<f32>(1.5, -2.25, 3.75) * f32(g.x & 255u);
    for (var j = 0u; j < 256u; j = j + 1u) {{
        {conv}
        acc = acc + r;
        p = p + vec3<f32>(0.5, 0.25, 0.125);
    }}
    out[g.x] = vec4<f32>(acc, 0.0);
}}"
        )
    };
    let threads: u32 = 1 << 20;
    let layout = lab.device.create_binding_layout(&BindingLayoutDesc { label: "cost", entries: &[BindingKind::Storage { read_only: false }] })?;
    let out = lab.device.create_buffer(&BufferDesc { label: "cost", size: threads as u64 * 16, usage: BufferUsage::STORAGE, pool: MemoryPool::BUFFERS })?;
    let set = lab.device.create_binding_set(&layout, &[Binding::Buffer(&out)])?;
    let mut base = 0.0;
    for kind in ["f32", "hilo", "float B", "fixed"] {
        let shader = lab.device.create_shader(&ShaderDesc { label: "cost", source: &body(kind) })?;
        let pipeline = lab.device.create_compute_pipeline(&ComputePipelineDesc { label: "cost", shader: &shader, entry: "main", sets: &[&layout], immediate_size: 0 })?;
        let mut times = Vec::new();
        for _ in 0..12 {
            let mut enc = lab.device.encoder("cost");
            {
                let mut pass = enc.compute_pass("cost", false);
                pass.set_pipeline(&pipeline);
                pass.set_binding_set(1, &set);
                pass.dispatch(threads / 64, 1, 1);
            }
            let t = Instant::now();
            lab.device.submit(QueueKind::Compute, enc);
            lab.device.wait_idle()?;
            times.push(t.elapsed().as_secs_f64());
        }
        times.sort_by(f64::total_cmp);
        let median = times[times.len() / 2];
        let per = median / (threads as f64 * 256.0) * 1e12; // ps per conversion
        if kind == "f32" {
            base = per;
        }
        println!("  {kind:<10} {:>7.2} ms per {}M conversions  ({per:.2} ps each, {:.2}× f32)", median * 1e3, threads as u64 * 256 / 1_000_000, per / base);
    }
    Ok(())
}

mod geometry;
mod mapping;
mod seams;

fn main() {
    if let Some(mode @ ("--geometry" | "--geometry-check")) = std::env::args().nth(1).as_deref() {
        if let Err(e) = geometry::run(mode == "--geometry") {
            eprintln!("geometry experiment failed: {e}");
            std::process::exit(1);
        }
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("--cube-mapping") {
        mapping::run();
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("--terrain-seams") {
        if let Err(e) = seams::run() {
            eprintln!("terrain seam experiment failed: {e}");
            std::process::exit(1);
        }
        return;
    }
    let result = (|| -> Result<()> {
        let lab = Lab::new()?;
        let caps = lab.device.caps();
        println!("{} ({:?})\n", caps.adapter.name, caps.adapter.backend);
        accuracy(&lab)?;
        swimming(&lab)?;
        range(&lab)?;
        cost(&lab)?;
        let errors = lab.device.take_errors();
        assert!(errors.is_empty(), "{errors:?}");
        Ok(())
    })();
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
