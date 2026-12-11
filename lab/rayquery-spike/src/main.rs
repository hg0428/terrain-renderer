//! Spike for the lighting architecture decision: does hardware ray query work through wgpu 31 on
//! this machine, how fast is it, and what are the adapter's real limits?
//!
//! 1. Adapter report: features and limits, printed whether or not ray query exists.
//! 2. If `EXPERIMENTAL_RAY_QUERY` is present: heightfield BLAS (100k and 1M triangles), TLAS with
//!    K instances, one primary ray per pixel at 1920x1080, a shadow-style second ray with
//!    terminate-on-first-hit, and a candidate-intersection variant that rejects every other
//!    triangle. K = 1 results are checked against a CPU ray/triangle reference.
//! 3. Probes of what the API accepts: 16-bit indices, 16-bit vertices, acceleration structure
//!    binding arrays.
//!
//! All timings are wall-clock: encoder creation through the return of `device.poll(wait)`.

use std::time::Instant;

use bytemuck::{Pod, Zeroable};

const W: u32 = 1920;
const H: u32 = 1080;
const TILE: f32 = 100.0;
const RUNS: usize = 11;
const WARMUP: usize = 2;
const SAMPLES: usize = 2000;
const SUN: [f32; 3] = [0.8, 0.3, 0.5];
const PRIMARY_TMIN: f64 = 0.01;
const SHADOW_TMIN: f64 = 0.05;

const SHADER: &str = r#"enable wgpu_ray_query;

struct Params {
    origin: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    fwd: vec4<f32>,
    sun: vec4<f32>,
    res: vec4<u32>,
};
struct Hit { t: f32, instance: u32, prim: u32, kind: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var tlas: acceleration_structure;
@group(0) @binding(2) var<storage, read_write> hits: array<Hit>;
@group(0) @binding(3) var<storage, read_write> shadow: array<u32>;

fn primary_dir(x: u32, y: u32) -> vec3<f32> {
    let u = (f32(x) + 0.5) / f32(p.res.x) * 2.0 - 1.0;
    let v = 1.0 - (f32(y) + 0.5) / f32(p.res.y) * 2.0;
    return normalize(p.fwd.xyz + u * p.right.xyz + v * p.up.xyz);
}

@compute @workgroup_size(8, 8)
fn primary(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= p.res.x || gid.y >= p.res.y { return; }
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(0u, 0xFFu, 0.01, 1.0e6, p.origin.xyz, primary_dir(gid.x, gid.y)));
    loop {
        if !rayQueryProceed(&rq) { break; }
    }
    let h = rayQueryGetCommittedIntersection(&rq);
    var out = Hit(0.0, 0u, 0u, 0u);
    if h.kind != RAY_QUERY_INTERSECTION_NONE {
        out = Hit(h.t, h.instance_index, h.primitive_index, 1u);
    }
    hits[gid.y * p.res.x + gid.x] = out;
}

// Same as `primary`, but the shader decides: accept even-numbered triangles, reject odd ones.
// Needs a BLAS whose geometry is not marked OPAQUE, otherwise nothing is a candidate.
@compute @workgroup_size(8, 8)
fn primary_candidate(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= p.res.x || gid.y >= p.res.y { return; }
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(0u, 0xFFu, 0.01, 1.0e6, p.origin.xyz, primary_dir(gid.x, gid.y)));
    loop {
        if !rayQueryProceed(&rq) { break; }
        let c = rayQueryGetCandidateIntersection(&rq);
        if c.kind == RAY_QUERY_INTERSECTION_TRIANGLE && (c.primitive_index & 1u) == 0u {
            rayQueryConfirmIntersection(&rq);
        }
    }
    let h = rayQueryGetCommittedIntersection(&rq);
    var out = Hit(0.0, 0u, 0u, 0u);
    if h.kind != RAY_QUERY_INTERSECTION_NONE {
        out = Hit(h.t, h.instance_index, h.primitive_index, 1u);
    }
    hits[gid.y * p.res.x + gid.x] = out;
}

// One shadow-style ray per primary hit toward the sun. 2 = primary missed, 1 = occluded, 0 = lit.
@compute @workgroup_size(8, 8)
fn shadow_ray(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= p.res.x || gid.y >= p.res.y { return; }
    let idx = gid.y * p.res.x + gid.x;
    let h = hits[idx];
    if h.kind == 0u {
        shadow[idx] = 2u;
        return;
    }
    let o = p.origin.xyz + primary_dir(gid.x, gid.y) * h.t;
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, 0.05, 1.0e6, o, p.sun.xyz));
    loop {
        if !rayQueryProceed(&rq) { break; }
    }
    let s = rayQueryGetCommittedIntersection(&rq);
    shadow[idx] = select(0u, 1u, s.kind != RAY_QUERY_INTERSECTION_NONE);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    origin: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    fwd: [f32; 4],
    sun: [f32; 4],
    res: [u32; 4],
}

type V3 = [f32; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: V3) -> V3 {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn height(x: f32, z: f32) -> f32 {
    6.0 * (x * 0.07).sin() * (z * 0.05).cos() + 2.0 * (x * 0.31 + z * 0.17).sin()
}

/// An n x n cell heightfield over [0, TILE]^2, two triangles per cell, indexed.
struct Grid {
    n: u32,
    verts: Vec<V3>,
    idx32: Vec<u32>,
}

impl Grid {
    fn new(n: u32) -> Grid {
        let s = TILE / n as f32;
        let mut verts = Vec::with_capacity(((n + 1) * (n + 1)) as usize);
        for j in 0..=n {
            for i in 0..=n {
                let (x, z) = (i as f32 * s, j as f32 * s);
                verts.push([x, height(x, z), z]);
            }
        }
        let v = |i: u32, j: u32| j * (n + 1) + i;
        let mut idx32 = Vec::with_capacity((n * n * 6) as usize);
        for j in 0..n {
            for i in 0..n {
                // Triangle 2c and 2c+1 of cell c = j*n + i.
                idx32.extend_from_slice(&[v(i, j), v(i, j + 1), v(i + 1, j)]);
                idx32.extend_from_slice(&[v(i + 1, j), v(i, j + 1), v(i + 1, j + 1)]);
            }
        }
        Grid { n, verts, idx32 }
    }
    fn triangles(&self) -> u32 {
        2 * self.n * self.n
    }
}

/// CPU reference. f64 Moller-Trumbore, double sided, with a per-cell AABB prefilter.
struct Cpu<'a> {
    g: &'a Grid,
    cell_min_y: Vec<f64>,
    cell_max_y: Vec<f64>,
}

impl<'a> Cpu<'a> {
    fn new(g: &'a Grid) -> Cpu<'a> {
        let n = g.n as usize;
        let mut lo = vec![0.0; n * n];
        let mut hi = vec![0.0; n * n];
        for c in 0..n * n {
            let (mut a, mut b) = (f64::MAX, f64::MIN);
            for t in 0..6 {
                let y = g.verts[g.idx32[c * 6 + t] as usize][1] as f64;
                a = a.min(y);
                b = b.max(y);
            }
            lo[c] = a;
            hi[c] = b;
        }
        Cpu { g, cell_min_y: lo, cell_max_y: hi }
    }

    fn tri(&self, o: [f64; 3], d: [f64; 3], t: usize) -> Option<f64> {
        let p = |k: usize| {
            let v = self.g.verts[self.g.idx32[t * 3 + k] as usize];
            [v[0] as f64, v[1] as f64, v[2] as f64]
        };
        let (a, b, c) = (p(0), p(1), p(2));
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = |x: [f64; 3], y: [f64; 3]| [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
        let dot = |x: [f64; 3], y: [f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
        let pv = cr(d, e2);
        let det = dot(e1, pv);
        if det.abs() < 1e-18 {
            return None;
        }
        let inv = 1.0 / det;
        let s = [o[0] - a[0], o[1] - a[1], o[2] - a[2]];
        let u = dot(s, pv) * inv;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = cr(s, e1);
        let v = dot(d, q) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        Some(dot(e2, q) * inv)
    }

    /// Closest (or, with `any`, any) hit in [tmin, 1e6]. `even_only` skips odd triangle ids.
    fn trace(&self, o: [f64; 3], d: [f64; 3], tmin: f64, even_only: bool, any: bool) -> Option<(f64, u32)> {
        let n = self.g.n as usize;
        let s = TILE as f64 / n as f64;
        let mut best: Option<(f64, u32)> = None;
        for c in 0..n * n {
            let (i, j) = ((c % n) as f64, (c / n) as f64);
            let lo = [i * s, self.cell_min_y[c], j * s];
            let hi = [(i + 1.0) * s, self.cell_max_y[c], (j + 1.0) * s];
            let (mut t0, mut t1) = (tmin, best.map_or(1.0e6, |b| b.0));
            let mut ok = true;
            for k in 0..3 {
                if d[k].abs() < 1e-300 {
                    if o[k] < lo[k] || o[k] > hi[k] {
                        ok = false;
                        break;
                    }
                } else {
                    let (a, b) = ((lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]);
                    t0 = t0.max(a.min(b));
                    t1 = t1.min(a.max(b));
                }
            }
            if !ok || t0 > t1 + 1e-9 {
                continue;
            }
            for t in [2 * c, 2 * c + 1] {
                if even_only && t % 2 == 1 {
                    continue;
                }
                if let Some(h) = self.tri(o, d, t) {
                    if h >= tmin && h <= best.map_or(1.0e6, |b| b.0) {
                        best = Some((h, t as u32));
                        if any {
                            return best;
                        }
                    }
                }
            }
        }
        best
    }
}

struct Camera {
    params: Params,
    origin: V3,
    right: V3,
    up: V3,
    fwd: V3,
}

fn camera(side: u32) -> Camera {
    let e = side as f32 * TILE;
    let center = [e * 0.5, 0.0, e * 0.5];
    let eye = [center[0], 0.8 * e + 40.0, center[2] - 0.6 * e - 30.0];
    let f = norm(sub(center, eye));
    let r = norm(cross(f, [0.0, 1.0, 0.0]));
    let u = norm(cross(r, f));
    let tv = (24.0f32.to_radians() * 0.5).tan();
    let th = tv * W as f32 / H as f32;
    let right = [r[0] * th, r[1] * th, r[2] * th];
    let up = [u[0] * tv, u[1] * tv, u[2] * tv];
    let sun = norm(SUN);
    Camera {
        params: Params {
            origin: [eye[0], eye[1], eye[2], 0.0],
            right: [right[0], right[1], right[2], 0.0],
            up: [up[0], up[1], up[2], 0.0],
            fwd: [f[0], f[1], f[2], 0.0],
            sun: [sun[0], sun[1], sun[2], 0.0],
            res: [W, H, 0, 0],
        },
        origin: eye,
        right,
        up,
        fwd: f,
    }
}

impl Camera {
    fn dir(&self, x: u32, y: u32) -> V3 {
        let u = (x as f32 + 0.5) / W as f32 * 2.0 - 1.0;
        let v = 1.0 - (y as f32 + 0.5) / H as f32 * 2.0;
        norm([
            self.fwd[0] + u * self.right[0] + v * self.up[0],
            self.fwd[1] + u * self.right[1] + v * self.up[1],
            self.fwd[2] + u * self.right[2] + v * self.up[2],
        ])
    }
}

#[derive(Clone, Copy)]
struct Hit {
    t: f32,
    instance: u32,
    prim: u32,
    hit: bool,
}

#[cfg(target_vendor = "apple")]
fn metal_allocated(device: &wgpu::Device) -> Option<u64> {
    use objc2_metal::MTLDevice;
    // SAFETY: as_hal returns the live Metal device; we only read a counter.
    unsafe {
        let hal = device.as_hal::<wgpu::hal::api::Metal>()?;
        Some(hal.raw_device().currentAllocatedSize() as u64)
    }
}
#[cfg(not(target_vendor = "apple"))]
fn metal_allocated(_: &wgpu::Device) -> Option<u64> {
    None
}

fn mib(bytes: i64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

struct Rig {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bgl: wgpu::BindGroupLayout,
    primary: wgpu::ComputePipeline,
    candidate: wgpu::ComputePipeline,
    shadow_p: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    hits: wgpu::Buffer,
    shadow: wgpu::Buffer,
    rb_hits: wgpu::Buffer,
    rb_shadow: wgpu::Buffer,
}

impl Rig {
    fn new(device: wgpu::Device, queue: wgpu::Queue) -> Rig {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let storage = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rq"),
            entries: &[
                entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
                entry(1, wgpu::BindingType::AccelerationStructure { vertex_return: false }),
                entry(2, storage),
                entry(3, storage),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("rq"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let pipe = |name: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (primary, candidate, shadow_p) = (pipe("primary"), pipe("primary_candidate"), pipe("shadow_ray"));
        let n = (W * H) as u64;
        let buf = |size: u64, usage| device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let sto = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let rb = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        Rig {
            params: buf(std::mem::size_of::<Params>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            hits: buf(n * 16, sto),
            shadow: buf(n * 4, sto),
            rb_hits: buf(n * 16, rb),
            rb_shadow: buf(n * 4, rb),
            device,
            queue,
            bgl,
            primary,
            candidate,
            shadow_p,
        }
    }

    fn bind(&self, tlas: &wgpu::Tlas) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: tlas.as_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.hits.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.shadow.as_entire_binding() },
            ],
        })
    }

    fn wait(&self) {
        self.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }

    /// Wall-clock ms: encoder creation, one dispatch over the whole image, submit, wait.
    fn dispatch(&self, pipe: &wgpu::ComputePipeline, bg: &wgpu::BindGroup) -> f64 {
        let t = Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(W.div_ceil(8), H.div_ceil(8), 1);
        }
        self.queue.submit([enc.finish()]);
        self.wait();
        t.elapsed().as_secs_f64() * 1e3
    }

    fn dispatch_median(&self, pipe: &wgpu::ComputePipeline, bg: &wgpu::BindGroup) -> f64 {
        for _ in 0..WARMUP {
            self.dispatch(pipe, bg);
        }
        let mut v: Vec<f64> = (0..RUNS).map(|_| self.dispatch(pipe, bg)).collect();
        median(&mut v)
    }

    fn set_camera(&self, cam: &Camera) {
        self.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&cam.params));
    }

    fn read<T: Pod + Copy>(&self, src: &wgpu::Buffer, rb: &wgpu::Buffer, bytes: u64) -> Vec<T> {
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, 0, rb, 0, bytes);
        self.queue.submit([enc.finish()]);
        rb.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        self.wait();
        let out = bytemuck::cast_slice::<u8, T>(&rb.get_mapped_range(..).unwrap()).to_vec();
        rb.unmap();
        out
    }

    fn read_hits(&self) -> Vec<Hit> {
        let raw: Vec<[u32; 4]> = self.read(&self.hits, &self.rb_hits, (W * H) as u64 * 16);
        raw.iter().map(|r| Hit { t: f32::from_bits(r[0]), instance: r[1], prim: r[2], hit: r[3] != 0 }).collect()
    }

    fn read_shadow(&self) -> Vec<u32> {
        self.read(&self.shadow, &self.rb_shadow, (W * H) as u64 * 4)
    }
}

struct Geo {
    vb: wgpu::Buffer,
    ib32: wgpu::Buffer,
    vcount: u32,
    icount: u32,
}

fn upload(device: &wgpu::Device, data: &[u8]) -> wgpu::Buffer {
    let b = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: data.len() as u64,
        usage: wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    b.get_mapped_range_mut(..).unwrap().copy_from_slice(data);
    b.unmap();
    b
}

fn blas_size(g: &Geo, fmt: wgpu::IndexFormat, opaque: bool) -> wgpu::BlasTriangleGeometrySizeDescriptor {
    wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3,
        vertex_count: g.vcount,
        index_format: Some(fmt),
        index_count: Some(g.icount),
        flags: if opaque { wgpu::AccelerationStructureGeometryFlags::OPAQUE } else { wgpu::AccelerationStructureGeometryFlags::empty() },
    }
}

fn create_blas(device: &wgpu::Device, size: &wgpu::BlasTriangleGeometrySizeDescriptor) -> wgpu::Blas {
    device.create_blas(
        &wgpu::CreateBlasDescriptor {
            label: Some("heightfield"),
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        },
        wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] },
    )
}

/// Wall-clock ms for one BLAS build (encode, submit, wait).
fn build_blas(rig: &Rig, blas: &wgpu::Blas, size: &wgpu::BlasTriangleGeometrySizeDescriptor, vb: &wgpu::Buffer, ib: &wgpu::Buffer) -> f64 {
    let t = Instant::now();
    let entry = wgpu::BlasBuildEntry {
        blas,
        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
            size,
            vertex_buffer: vb,
            first_vertex: 0,
            vertex_stride: 12,
            index_buffer: Some(ib),
            first_index: Some(0),
            transform_buffer: None,
            transform_buffer_offset: None,
        }]),
    };
    let mut enc = rig.device.create_command_encoder(&Default::default());
    enc.build_acceleration_structures(std::iter::once(&entry), std::iter::empty::<&wgpu::Tlas>());
    rig.queue.submit([enc.finish()]);
    rig.wait();
    t.elapsed().as_secs_f64() * 1e3
}

fn build_tlas(rig: &Rig, tlas: &wgpu::Tlas) -> f64 {
    let t = Instant::now();
    let mut enc = rig.device.create_command_encoder(&Default::default());
    enc.build_acceleration_structures(std::iter::empty::<&wgpu::BlasBuildEntry>(), std::iter::once(tlas));
    rig.queue.submit([enc.finish()]);
    rig.wait();
    t.elapsed().as_secs_f64() * 1e3
}

fn fill_tlas(tlas: &mut wgpu::Tlas, blas: &wgpu::Blas, k: u32, side: u32) {
    for i in 0..k {
        let (gx, gz) = ((i % side) as f32 * TILE, (i / side) as f32 * TILE);
        let transform = [1.0, 0.0, 0.0, gx, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, gz];
        tlas[i as usize] = Some(wgpu::TlasInstance::new(blas, transform, i, 0xFF, 0, wgpu::AccelerationStructureInstanceFlags::empty()));
    }
}

fn create_tlas(device: &wgpu::Device, k: u32) -> wgpu::Tlas {
    device.create_tlas(&wgpu::CreateTlasDescriptor {
        label: Some("scene"),
        max_instances: k,
        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD,
        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
    })
}

/// Image-wide sanity: hit fraction, distinct instances, hit point inside the reported tile.
fn image_stats(hits: &[Hit], cam: &Camera, k: u32, side: u32) -> String {
    let mut n_hit = 0usize;
    let mut bad_tile = 0usize;
    let mut bad_instance = 0usize;
    let (mut tmin, mut tmax) = (f32::MAX, 0.0f32);
    let mut seen = std::collections::HashSet::new();
    for (i, h) in hits.iter().enumerate() {
        if !h.hit {
            continue;
        }
        n_hit += 1;
        tmin = tmin.min(h.t);
        tmax = tmax.max(h.t);
        seen.insert(h.instance);
        if h.instance >= k {
            bad_instance += 1;
            continue;
        }
        let d = cam.dir(i as u32 % W, i as u32 / W);
        let p = [cam.origin[0] + d[0] * h.t, cam.origin[2] + d[2] * h.t];
        let (gx, gz) = ((h.instance % side) as f32 * TILE, (h.instance / side) as f32 * TILE);
        let eps = 0.05 + 2e-6 * h.t;
        if p[0] < gx - eps || p[0] > gx + TILE + eps || p[1] < gz - eps || p[1] > gz + TILE + eps {
            bad_tile += 1;
        }
    }
    format!(
        "hit {:.1}% of {} px, t in [{:.1}, {:.1}], {} distinct instances, instance index >= K: {}, hit point outside its instance tile: {}",
        n_hit as f64 * 100.0 / hits.len() as f64,
        hits.len(),
        tmin,
        tmax,
        seen.len(),
        bad_instance,
        bad_tile
    )
}

fn sample_pixels() -> Vec<u32> {
    let mut s = 0x2545F491u64;
    (0..SAMPLES)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) % (W as u64 * H as u64)) as u32
        })
        .collect()
}

struct Cmp {
    both_hit: usize,
    mismatched_hit_miss: usize,
    max_abs_err: f64,
    prim_mismatch: usize,
    cpu_hits: usize,
}

impl std::fmt::Display for Cmp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} samples: CPU hit {}, both hit {}, hit/miss mismatches {}, max |dt| {:.3e}, primitive index mismatches (among both hit) {}",
            SAMPLES, self.cpu_hits, self.both_hit, self.mismatched_hit_miss, self.max_abs_err, self.prim_mismatch
        )
    }
}

fn parallel<T: Send, F: Fn(u32) -> T + Sync>(items: &[u32], f: F) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = items.len().div_ceil(threads);
    std::thread::scope(|s| {
        let hs: Vec<_> = items.chunks(chunk).map(|c| s.spawn(|| c.iter().map(|&i| f(i)).collect::<Vec<_>>())).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

fn to64(v: V3) -> [f64; 3] {
    [v[0] as f64, v[1] as f64, v[2] as f64]
}

fn compare_primary(cpu: &Cpu, cam: &Camera, hits: &[Hit], even_only: bool) -> Cmp {
    let px = sample_pixels();
    let refs = parallel(&px, |i| cpu.trace(to64(cam.origin), to64(cam.dir(i % W, i / W)), PRIMARY_TMIN, even_only, false));
    let mut c = Cmp { both_hit: 0, mismatched_hit_miss: 0, max_abs_err: 0.0, prim_mismatch: 0, cpu_hits: 0 };
    for (i, r) in px.iter().zip(&refs) {
        let g = hits[*i as usize];
        c.cpu_hits += r.is_some() as usize;
        match (r, g.hit) {
            (Some((t, tri)), true) => {
                c.both_hit += 1;
                c.max_abs_err = c.max_abs_err.max((g.t as f64 - t).abs());
                c.prim_mismatch += (g.prim != *tri) as usize;
            }
            (None, false) => {}
            _ => c.mismatched_hit_miss += 1,
        }
    }
    c
}

fn compare_shadow(cpu: &Cpu, cam: &Camera, hits: &[Hit], shadow: &[u32]) -> String {
    let px = sample_pixels();
    let sun = to64(norm(SUN));
    let refs = parallel(&px, |i| {
        let d = to64(cam.dir(i % W, i / W));
        cpu.trace(to64(cam.origin), d, PRIMARY_TMIN, false, false).map(|(t, _)| {
            let o = [cam.origin[0] as f64 + d[0] * t, cam.origin[1] as f64 + d[1] * t, cam.origin[2] as f64 + d[2] * t];
            cpu.trace(o, sun, SHADOW_TMIN, false, true).is_some()
        })
    });
    let (mut checked, mut mism, mut occluded) = (0, 0, 0);
    for (i, r) in px.iter().zip(&refs) {
        if let Some(occ) = r {
            if !hits[*i as usize].hit {
                continue;
            }
            checked += 1;
            occluded += *occ as usize;
            mism += ((shadow[*i as usize] == 1) != *occ) as usize;
        }
    }
    format!("{checked} samples with a primary hit: CPU says occluded {occluded}, GPU/CPU shadow disagreements {mism}")
}

fn adapter_report(adapter: &wgpu::Adapter) {
    let info = adapter.get_info();
    println!("== 1. Adapter report ==");
    println!("name:    {}", info.name);
    println!("backend: {:?}", info.backend);
    println!("type:    {:?}", info.device_type);
    println!("driver:  {:?} / {:?}", info.driver, info.driver_info);
    println!("wgpu:    31.0.1 (pinned)");
    let f = adapter.features();
    println!("\nFeatures supported by the adapter:");
    macro_rules! feats {
        ($($n:ident),* $(,)?) => { $( println!("  {:<58} {}", stringify!($n), if f.contains(wgpu::Features::$n) { "yes" } else { "no" }); )* };
    }
    feats!(
        EXPERIMENTAL_RAY_QUERY,
        EXPERIMENTAL_RAY_HIT_VERTEX_RETURN,
        EXTENDED_ACCELERATION_STRUCTURE_VERTEX_FORMATS,
        ACCELERATION_STRUCTURE_BINDING_ARRAY,
        EXPERIMENTAL_RAY_TRACING_PIPELINES,
        EXPERIMENTAL_MESH_SHADER,
        TEXTURE_COMPRESSION_BC,
        TEXTURE_COMPRESSION_ASTC,
        TEXTURE_COMPRESSION_ASTC_HDR,
        TEXTURE_COMPRESSION_BC_SLICED_3D,
        TEXTURE_BINDING_ARRAY,
        BUFFER_BINDING_ARRAY,
        STORAGE_RESOURCE_BINDING_ARRAY,
        STORAGE_TEXTURE_ARRAY_NON_UNIFORM_INDEXING,
        SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
        PARTIALLY_BOUND_BINDING_ARRAY,
        MULTI_DRAW_INDIRECT_COUNT,
        INDIRECT_FIRST_INSTANCE,
        TIMESTAMP_QUERY,
        TIMESTAMP_QUERY_INSIDE_PASSES,
        TIMESTAMP_QUERY_INSIDE_ENCODERS,
        PIPELINE_CACHE,
        DUAL_SOURCE_BLENDING,
        FLOAT32_FILTERABLE,
        RG11B10UFLOAT_RENDERABLE,
        TEXTURE_FORMAT_16BIT_NORM,
        DEPTH_CLIP_CONTROL,
        CONSERVATIVE_RASTERIZATION,
        SHADER_F16,
        PRIMITIVE_INDEX,
        SHADER_BARYCENTRICS,
        SUBGROUP,
        MULTIVIEW,
        IMMEDIATES,
    );
    println!("\nLimits reported by the adapter:");
    let l = adapter.limits();
    macro_rules! lims {
        ($($n:ident),* $(,)?) => { $( println!("  {:<64} {}", stringify!($n), l.$n); )* };
    }
    lims!(
        max_bind_groups,
        max_bindings_per_bind_group,
        max_sampled_textures_per_shader_stage,
        max_samplers_per_shader_stage,
        max_storage_buffers_per_shader_stage,
        max_storage_textures_per_shader_stage,
        max_uniform_buffers_per_shader_stage,
        max_binding_array_elements_per_shader_stage,
        max_binding_array_sampler_elements_per_shader_stage,
        max_binding_array_acceleration_structure_elements_per_shader_stage,
        max_acceleration_structures_per_shader_stage,
        max_buffers_and_acceleration_structures_per_shader_stage,
        max_blas_primitive_count,
        max_blas_geometry_count,
        max_tlas_instance_count,
        max_texture_dimension_2d,
        max_texture_dimension_3d,
        max_texture_array_layers,
        max_buffer_size,
        max_storage_buffer_binding_size,
        max_uniform_buffer_binding_size,
        max_compute_workgroup_storage_size,
        max_compute_invocations_per_workgroup,
        max_compute_workgroup_size_x,
        max_compute_workgroups_per_dimension,
        max_color_attachments,
        max_color_attachment_bytes_per_sample,
        max_immediate_size,
        max_mesh_invocations_per_workgroup,
        max_mesh_output_vertices,
        max_mesh_output_primitives,
        max_mesh_workgroup_total_count,
        max_task_workgroup_total_count,
        max_task_payload_size,
        max_multiview_view_count,
    );
    println!("\nFull adapter limits (Debug):\n{l:#?}");
    println!("\nFull adapter features (Debug):\n{f:#?}");
    println!("\nVertex formats wgpu allows for BLAS given the adapter's features: {:?}", f.allowed_vertex_formats_for_blas());
}

fn main() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).expect("no adapter");
    adapter_report(&adapter);

    println!("\n== 2. Ray query ==");
    if !adapter.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
        println!("EXPERIMENTAL_RAY_QUERY is not supported by this adapter; nothing further was run.");
        return;
    }
    // SAFETY: the experimental-features token is the documented opt-in for EXPERIMENTAL_RAY_QUERY.
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("rayquery-spike"),
        required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY,
        required_limits: adapter.limits(),
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .expect("request_device with EXPERIMENTAL_RAY_QUERY failed");
    println!("device created with EXPERIMENTAL_RAY_QUERY and the adapter's full limits");
    println!("Timing method: WALL-CLOCK. Each number is the median of {RUNS} runs ({WARMUP} warm-up runs discarded), measured from");
    println!("command-encoder creation to the return of device.poll(wait). It includes wgpu CPU-side recording and validation.");
    println!("Image: {W}x{H}, {} rays per primary dispatch. Tile: {TILE} x {TILE} units, instances on a row-major square grid.", W * H);

    let rig = Rig::new(device, queue);
    let mem0 = metal_allocated(&rig.device);
    if let Some(m) = mem0 {
        println!("MTLDevice.currentAllocatedSize at start: {:.1} MiB", m as f64 / 1048576.0);
    }

    let mut summary: Vec<String> = Vec::new();
    let mut anomalies = 0u32;
    // RQ_TRIS (comma list of 100k,1M) and RQ_KS (comma list of K) narrow the run for investigation.
    let only_tris = std::env::var("RQ_TRIS").ok();
    let only_ks: Option<Vec<u32>> = std::env::var("RQ_KS").ok().map(|s| s.split(',').map(|k| k.trim().parse().unwrap()).collect());
    for (n, label) in [(224u32, "100k"), (707u32, "1M")] {
        if only_tris.as_ref().is_some_and(|t| !t.split(',').any(|x| x == label)) {
            continue;
        }
        let g = Grid::new(n);
        let cpu = Cpu::new(&g);
        println!("\n---- BLAS {label}: {n}x{n} cells = {} triangles, {} vertices (Float32x3, Uint32 indices) ----", g.triangles(), g.verts.len());
        let geo = Geo {
            vb: upload(&rig.device, bytemuck::cast_slice(&g.verts)),
            ib32: upload(&rig.device, bytemuck::cast_slice(&g.idx32)),
            vcount: g.verts.len() as u32,
            icount: g.idx32.len() as u32,
        };
        let size_o = blas_size(&geo, wgpu::IndexFormat::Uint32, true);
        let size_a = blas_size(&geo, wgpu::IndexFormat::Uint32, false);
        let m0 = metal_allocated(&rig.device);
        let blas_o = create_blas(&rig.device, &size_o);
        let m1 = metal_allocated(&rig.device);
        let blas_a = create_blas(&rig.device, &size_a);
        let m2 = metal_allocated(&rig.device);
        if let (Some(a), Some(b), Some(c)) = (m0, m1, m2) {
            println!("memory: create_blas (opaque) raised MTLDevice.currentAllocatedSize by {:.2} MiB; non-opaque by {:.2} MiB (device-wide counter, includes allocator rounding)", mib(b as i64 - a as i64), mib(c as i64 - b as i64));
        }
        let cold = build_blas(&rig, &blas_o, &size_o, &geo.vb, &geo.ib32);
        let m3 = metal_allocated(&rig.device);
        if let (Some(b), Some(c)) = (m2, m3) {
            println!("memory: after first build, counter moved {:+.2} MiB (scratch is allocated per build and may already be freed)", mib(c as i64 - b as i64));
        }
        for _ in 0..WARMUP {
            build_blas(&rig, &blas_o, &size_o, &geo.vb, &geo.ib32);
        }
        let mut v: Vec<f64> = (0..RUNS).map(|_| build_blas(&rig, &blas_o, &size_o, &geo.vb, &geo.ib32)).collect();
        let (lo, hi) = (v.iter().cloned().fold(f64::MAX, f64::min), v.iter().cloned().fold(0.0, f64::max));
        let blas_ms = median(&mut v);
        println!("BLAS build (opaque, PREFER_FAST_TRACE): first build {cold:.2} ms; median {blas_ms:.2} ms (min {lo:.2}, max {hi:.2}) [wall-clock]");
        build_blas(&rig, &blas_a, &size_a, &geo.vb, &geo.ib32);
        let mut v: Vec<f64> = (0..RUNS).map(|_| build_blas(&rig, &blas_a, &size_a, &geo.vb, &geo.ib32)).collect();
        println!("BLAS build (non-opaque geometry): median {:.2} ms [wall-clock]", median(&mut v));
        summary.push(format!("BLAS {label:>4} build            median {blas_ms:>9.2} ms"));

        for k in only_ks.clone().unwrap_or_else(|| vec![1u32, 1_000, 10_000, 100_000]) {
            let side = (k as f64).sqrt().ceil() as u32;
            println!("\n  -- {label} triangles x K = {k} instances ({side}x{side} grid, extent {} units) --", side as f32 * TILE);
            let mt0 = metal_allocated(&rig.device);
            let mut tlas = create_tlas(&rig.device, k);
            let mut tlas_a = create_tlas(&rig.device, k);
            let mt1 = metal_allocated(&rig.device);
            let t = Instant::now();
            fill_tlas(&mut tlas, &blas_o, k, side);
            let fill_ms = t.elapsed().as_secs_f64() * 1e3;
            fill_tlas(&mut tlas_a, &blas_a, k, side);
            let first = build_tlas(&rig, &tlas);
            build_tlas(&rig, &tlas_a);
            let probe = |stage: &str, tlas: &wgpu::Tlas| {
                if std::env::var("RQ_PROBE").is_ok() {
                    rig.set_camera(&camera(side));
                    let bgp = rig.bind(tlas);
                    rig.dispatch(&rig.primary, &bgp);
                    println!("    probe after {stage}: {} hits", rig.read_hits().iter().filter(|h| h.hit).count());
                }
            };
            probe("first build", &tlas);
            let mt2 = metal_allocated(&rig.device);
            if let (Some(a), Some(b), Some(c)) = (mt0, mt1, mt2) {
                println!("  memory: create_tlas x2 raised counter {:.2} MiB; after first builds {:+.2} MiB more", mib(b as i64 - a as i64), mib(c as i64 - b as i64));
            }
            for _ in 0..WARMUP {
                build_tlas(&rig, &tlas);
            }
            probe("warm-up builds", &tlas);
            let mut v: Vec<f64> = (0..RUNS).map(|_| build_tlas(&rig, &tlas)).collect();
            probe("timed builds", &tlas);
            let tlas_ms = median(&mut v);
            // Per-frame cost for a moving scene: refill every instance, then rebuild.
            let mut v: Vec<f64> = (0..RUNS)
                .map(|_| {
                    let t = Instant::now();
                    fill_tlas(&mut tlas, &blas_o, k, side);
                    build_tlas(&rig, &tlas);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            probe("refill+build loop", &tlas);
            let refill_ms = median(&mut v);
            println!("  TLAS build: first {first:.2} ms; median {tlas_ms:.2} ms; refill {k} instances on CPU ({fill_ms:.2} ms once) + build median {refill_ms:.2} ms [wall-clock]");

            let cam = camera(side);
            rig.set_camera(&cam);
            let bg = rig.bind(&tlas);
            let bg_a = rig.bind(&tlas_a);
            let mut primary_ms = rig.dispatch_median(&rig.primary, &bg);
            let mut hits = rig.read_hits();
            if !hits.iter().any(|h| h.hit) {
                println!("  primary dispatch (INVALID, every ray missed): median {primary_ms:.2} ms [wall-clock]");
                anomalies += 1;
                // Investigate rather than hide: which action, if any, recovers an all-miss image?
                println!("  ANOMALY: the opaque-TLAS primary image has zero hits. Diagnosing:");
                rig.dispatch(&rig.primary, &bg);
                let n1 = rig.read_hits().iter().filter(|h| h.hit).count();
                println!("    (a) dispatch again, same TLAS and bind group: {n1} hits");
                build_tlas(&rig, &tlas);
                rig.dispatch(&rig.primary, &bg);
                let n2 = rig.read_hits().iter().filter(|h| h.hit).count();
                println!("    (b) rebuild the TLAS, dispatch again: {n2} hits");
                let bg2 = rig.bind(&tlas);
                rig.dispatch(&rig.primary, &bg2);
                let n3 = rig.read_hits().iter().filter(|h| h.hit).count();
                println!("    (c) new bind group on the same TLAS: {n3} hits");
                build_blas(&rig, &blas_o, &size_o, &geo.vb, &geo.ib32);
                build_tlas(&rig, &tlas);
                rig.dispatch(&rig.primary, &bg);
                let n4 = rig.read_hits().iter().filter(|h| h.hit).count();
                println!("    (d) rebuild the BLAS, then the TLAS, dispatch again: {n4} hits");
                rig.dispatch(&rig.candidate, &bg);
                let n5 = rig.read_hits().iter().filter(|h| h.hit).count();
                println!("    (e) candidate-path shader on the same (opaque) TLAS: {n5} hits");
                for n in [1usize, 2, 5, 10, 26, 50] {
                    for _ in 0..n {
                        build_tlas(&rig, &tlas);
                    }
                    rig.dispatch(&rig.primary, &bg);
                    let hit = rig.read_hits().iter().filter(|h| h.hit).count();
                    println!("    (g) {n} consecutive TLAS builds with no trace in between, then dispatch: {hit} hits");
                }
                for refill in [false, true] {
                    let mut pattern = String::new();
                    for _ in 0..40 {
                        if refill {
                            fill_tlas(&mut tlas, &blas_o, k, side);
                        }
                        build_tlas(&rig, &tlas);
                        rig.dispatch(&rig.primary, &bg);
                        pattern.push(if rig.read_hits().iter().any(|h| h.hit) { '1' } else { '0' });
                    }
                    println!("    (f) 40 x [{}build TLAS, dispatch], 1 = image has hits: {pattern}", if refill { "refill instances, " } else { "" });
                }
                // The TLAS is valid again; re-time so the table below is a real measurement.
                primary_ms = rig.dispatch_median(&rig.primary, &bg);
                hits = rig.read_hits();
                println!("  re-timed after recovery:");
            }
            println!("  primary dispatch: median {primary_ms:.2} ms [wall-clock]  ({:.1} Mrays/s)", (W * H) as f64 / primary_ms / 1e3);
            println!("  primary image: {}", image_stats(&hits, &cam, k, side));
            if k == 1 {
                println!("  CPU check (primary, opaque BLAS): {}", compare_primary(&cpu, &cam, &hits, false));
            }
            let shadow_ms = rig.dispatch_median(&rig.shadow_p, &bg);
            let shadow = rig.read_shadow();
            let occ = shadow.iter().filter(|&&s| s == 1).count();
            let lit = shadow.iter().filter(|&&s| s == 0).count();
            println!("  shadow dispatch (TERMINATE_ON_FIRST_HIT): median {shadow_ms:.2} ms [wall-clock]; occluded {occ}, lit {lit}");
            if k == 1 {
                println!("  CPU check (shadow): {}", compare_shadow(&cpu, &cam, &hits, &shadow));
            }
            let cand_ms = rig.dispatch_median(&rig.candidate, &bg_a);
            let hits_c = rig.read_hits();
            println!("  candidate-path dispatch (accept even triangles, reject odd): median {cand_ms:.2} ms [wall-clock]");
            println!("  candidate image: {}", image_stats(&hits_c, &cam, k, side));
            let odd_hits = hits_c.iter().filter(|h| h.hit && h.prim % 2 == 1).count();
            println!("  candidate image: hits reporting an odd primitive index: {odd_hits} (expected 0)");
            if k == 1 {
                println!("  CPU check (candidate, even triangles only): {}", compare_primary(&cpu, &cam, &hits_c, true));
            }
            summary.push(format!("{label:>4} tris K={k:<6} TLAS build {tlas_ms:>8.2} ms | +refill {refill_ms:>8.2} ms | primary {primary_ms:>8.2} ms | shadow {shadow_ms:>8.2} ms | candidate {cand_ms:>8.2} ms"));
        }
    }

    println!("\n== 3. Format probes ==");
    format_probes(&rig, &adapter);

    println!("\n== Summary (all wall-clock medians) ==");
    println!("configurations whose first opaque primary image was all-miss (invalid until the TLAS was rebuilt): {anomalies}");
    for s in &summary {
        println!("{s}");
    }
    if let (Some(a), Some(b)) = (mem0, metal_allocated(&rig.device)) {
        println!("\nMTLDevice.currentAllocatedSize at end: {:.1} MiB (start {:.1} MiB)", b as f64 / 1048576.0, a as f64 / 1048576.0);
    }
}

fn scoped<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> (T, Option<String>) {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let r = f();
    let e = pollster::block_on(scope.pop()).map(|e| e.to_string());
    (r, e)
}

fn format_probes(rig: &Rig, adapter: &wgpu::Adapter) {
    let device = &rig.device;
    println!("Vertex formats allowed for BLAS on this device: {:?}", device.features().allowed_vertex_formats_for_blas());

    // 16-bit indices: build a small BLAS with Uint16 and compare the traced image with Uint32.
    let g = Grid::new(100);
    let idx16: Vec<u16> = g.idx32.iter().map(|&i| i as u16).collect();
    let geo = Geo {
        vb: upload(device, bytemuck::cast_slice(&g.verts)),
        ib32: upload(device, bytemuck::cast_slice(&g.idx32)),
        vcount: g.verts.len() as u32,
        icount: g.idx32.len() as u32,
    };
    let ib16 = upload(device, bytemuck::cast_slice(&idx16));
    let run = |fmt: wgpu::IndexFormat, ib: &wgpu::Buffer| {
        let size = blas_size(&geo, fmt, true);
        let blas = create_blas(device, &size);
        let ms = build_blas(rig, &blas, &size, &geo.vb, ib);
        let mut tlas = create_tlas(device, 1);
        fill_tlas(&mut tlas, &blas, 1, 1);
        build_tlas(rig, &tlas);
        let cam = camera(1);
        rig.set_camera(&cam);
        let bg = rig.bind(&tlas);
        rig.dispatch(&rig.primary, &bg);
        (rig.read_hits(), ms)
    };
    let ((h32, ms32), e32) = scoped(device, || run(wgpu::IndexFormat::Uint32, &geo.ib32));
    let ((h16, ms16), e16) = scoped(device, || run(wgpu::IndexFormat::Uint16, &ib16));
    println!("Uint32 indices, {} triangles, {} vertices: validation error: {e32:?}; first build {ms32:.2} ms", g.triangles(), g.verts.len());
    println!("Uint16 indices, same geometry: validation error: {e16:?}; first build {ms16:.2} ms");
    let same = h32.iter().zip(&h16).filter(|(a, b)| a.hit == b.hit && a.t.to_bits() == b.t.to_bits() && a.prim == b.prim).count();
    println!("Uint16 vs Uint32 traced images identical (hit, t bits, primitive) in {same} of {} pixels; hit pixels {}", h32.len(), h32.iter().filter(|h| h.hit).count());

    // 16-bit vertex formats: ask for them and print exactly what wgpu says.
    for fmt in [wgpu::VertexFormat::Float16x4, wgpu::VertexFormat::Snorm16x4, wgpu::VertexFormat::Float32x2] {
        let size = wgpu::BlasTriangleGeometrySizeDescriptor { vertex_format: fmt, vertex_count: 3, index_format: None, index_count: None, flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE };
        let (_, e) = scoped(device, || create_blas(device, &size));
        println!("create_blas with vertex_format {fmt:?}: {}", e.unwrap_or_else(|| "accepted (no validation error)".into()));
    }

    // Acceleration structure binding array.
    let (_, e) = scoped(device, || {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tlas array"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::AccelerationStructure { vertex_return: false },
                count: std::num::NonZeroU32::new(4),
            }],
        })
    });
    println!(
        "ACCELERATION_STRUCTURE_BINDING_ARRAY supported by adapter: {}; creating a bind group layout with a 4-element acceleration structure array: {}",
        adapter.features().contains(wgpu::Features::ACCELERATION_STRUCTURE_BINDING_ARRAY),
        e.unwrap_or_else(|| "accepted (no validation error)".into())
    );
}
