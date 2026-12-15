//! The fog medium's closed forms (`lighting::fog`) against a numerical march of its extinction
//! function, on the GPU: both run in one compute shader, so the test checks the shader's own
//! maths and not a Rust copy of it.

use render_core::ShaderLibrary;
use render_core::gpu::*;
use render_core::shaders::compose::Link;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    layer: lighting::FogLayerGpu,
    count: u32,
}

const SHADER: &str = r#"
import lighting::fog::{FogLayerGpu, fog_extinction, fog_altitude, fog_optical_depth, fog_transmittance_to_space, fog_ceiling_m};

struct Params { layer: FogLayerGpu, count: u32 }
var<immediate> params: Params;
const R: f32 = 6360000.0;

@group(1) @binding(0) var<storage, read> cases: array<vec4f>;
@group(1) @binding(1) var<storage, read_write> out: array<vec4f>;

// case: altitude of the start, cosine against the vertical, path length. out: numerical optical
// depth, closed-form optical depth, numerical transmittance to space, closed-form.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
    let i = g.x;
    if i >= params.count { return; }
    let c = cases[i];
    let h_c = c.x;
    let r_c = R + h_c;
    let up = vec3f(0.0, 1.0, 0.0);
    let dir = vec3f(sqrt(max(1.0 - c.y * c.y, 0.0)), c.y, 0.0);
    // Numerical: 8192 midpoints of the extinction at the altitude of the point on the sphere.
    let steps = 8192u;
    var tau = 0.0;
    for (var s = 0u; s < steps; s++) {
        let t = (f32(s) + 0.5) / f32(steps) * c.z;
        tau += fog_extinction(params.layer, fog_altitude(r_c, h_c, up, dir * t)) * (c.z / f32(steps));
    }
    let h1 = fog_altitude(r_c, h_c, up, dir * c.z);
    let closed = fog_optical_depth(params.layer, h_c, h1, c.z);
    // To space: march 5 m steps until the altitude passes the ceiling.
    var space = 0.0;
    var t = 0.0;
    for (var s = 0u; s < 20000u; s++) {
        let h = fog_altitude(r_c, h_c, up, dir * (t + 2.5));
        if h >= fog_ceiling_m(params.layer) { break; }
        space += fog_extinction(params.layer, h) * 5.0;
        t += 5.0;
    }
    out[i] = vec4f(tau, closed, exp(-space), fog_transmittance_to_space(params.layer, h_c, c.y));
}
"#;

#[test]
fn closed_form_optical_depth_matches_a_numerical_march() {
    let device = Device::new(&DeviceDesc { label: "fog".into(), ..Default::default() }).expect("a GPU");
    let mut shaders = ShaderLibrary::new();
    shaders.add("lighting::fog", lighting::FOG_WGSL);
    shaders.add("test::fog", SHADER);
    let shader = shaders.shader(&device, "fog", &Link::new("test::fog")).unwrap_or_else(|e| panic!("{e}"));
    let layout = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "fog",
            entries: &[BindingKind::Storage { read_only: true }, BindingKind::Storage { read_only: false }],
        })
        .unwrap();
    let pipeline = device
        .create_compute_pipeline(&ComputePipelineDesc { label: "fog", shader: &shader, entry: "main", sets: &[&layout], immediate_size: size_of::<Params>() as u32 })
        .unwrap();

    // The explorer's alpine fog, and a thick one.
    let layers = [lighting::FogLayer::water_droplets(2.4e-4, 1240.0, 95.0), lighting::FogLayer::water_droplets(4.0e-3, 300.0, 40.0)];
    let mut cases: Vec<[f32; 4]> = Vec::new();
    for &h in &[0.0f32, 400.0, 1100.0, 1240.0, 1500.0, 3000.0] {
        for &mu in &[0.02f32, 0.1, 0.3, 0.7, 1.0, -0.1, -0.5, -1.0] {
            for &len in &[100.0f32, 1_000.0, 10_000.0] {
                cases.push([h, mu, len, 0.0]);
            }
        }
    }
    for (name, layer) in ["alpine 2.4e-4", "thick 4e-3"].into_iter().zip(layers) {
        let input = device.create_buffer_init(&BufferDesc { label: "cases", size: 0, usage: BufferUsage::STORAGE, pool: MemoryPool::BUFFERS }, bytemuck::cast_slice(&cases)).unwrap();
        let out = device
            .create_buffer(&BufferDesc { label: "out", size: (cases.len() * 16) as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS })
            .unwrap();
        let set = device.create_binding_set(&layout, &[Binding::Buffer(&input), Binding::Buffer(&out)]).unwrap();
        let mut enc = device.encoder("fog");
        {
            let mut pass = enc.compute_pass("fog", false);
            pass.set_pipeline(&pipeline);
            pass.set_immediates(0, bytemuck::bytes_of(&Params { layer: layer.to_gpu(), count: cases.len() as u32 }));
            pass.set_binding_set(1, &set);
            pass.dispatch((cases.len() as u32).div_ceil(64), 1, 1);
        }
        let sub = device.submit(QueueKind::Compute, enc);
        device.wait(&sub).unwrap();
        assert!(device.take_errors().is_empty());
        let bytes = device.read_buffer(&out, 0, (cases.len() * 16) as u64).unwrap();
        let rows: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
        // Absolute error in transmittance exp(-tau): what the image sees.
        let (mut worst_t, mut worst_flat, mut worst_space, mut grazing) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (case, row) in cases.iter().zip(rows) {
            let dt = ((-row[0]).exp() - (-row[1]).exp()).abs();
            worst_t = worst_t.max(dt);
            // Rays within 1 km are flat-planet exact to the logistic scale.
            if case[2] <= 1_000.0 {
                worst_flat = worst_flat.max(dt);
            }
            // Flat-slab transmittance to space, from 5.7 degrees above the horizontal up (below
            // that the path is tens of km long and the planet's curvature is 100 m of altitude).
            if case[1] >= 0.1 {
                worst_space = worst_space.max((row[2] - row[3]).abs());
            } else if case[1] > 0.0 {
                grazing = grazing.max((row[2] - row[3]).abs());
            }
        }
        eprintln!("{name}: worst |T numeric - T closed form| {worst_t:.2e} (paths up to 10 km), {worst_flat:.2e} (up to 1 km); to space {worst_space:.2e} (mu >= 0.1), {grazing:.2e} (mu < 0.1, not asserted)");
        // The closed form assumes altitude linear in distance; the round planet's departure from
        // that over 10 km is 2 m, a few percent of the 28 m profile scale at worst.
        assert!(worst_t < 2.0e-2, "{name}: {worst_t}");
        assert!(worst_flat < 1.0e-3, "{name}: {worst_flat}");
        assert!(worst_space < 2.0e-3, "{name}: {worst_space}");
    }
}
