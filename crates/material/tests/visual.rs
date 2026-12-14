//! Reproducible isolated visual demonstrations of the procedural snow/limestone materials.
//! The renderer is deliberately self-contained: a heightfield ray marcher produces geometry,
//! while the production material functions and layer response do all material shading.

use glam::Vec3;
use image::{ImageBuffer, Rgb};
use material::{LIMESTONE_PURE, SNOW_PURE, add_modules};
use render_core::ShaderLibrary;
use render_core::gpu::*;
use render_core::shaders::compose::Link;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct DemoParams {
    width: u32,
    height: u32,
    snow_mode: u32,  // 0 fresh, 1 wind-loaded, 2 settled
    light_mode: u32, // 0 high sun, 1 grazing sun, 2 skylight only
    matte: u32,
    output_linear: u32,
    scene_mode: u32, // 0 analytic outcrop, 1 deep-snow plane measurement target
    pad2: u32,
}

const SHADER: &str = r#"
import shaders::surface::{Dual2, Dual3, SurfaceInput, SurfaceSample, surface_default};
import shaders::pbr::layered::{layered_reflection, layered_indirect};
import shaders::color::tonemap::{tonemap_aces_fitted, srgb_encode};
import material::noise::{material_noise3};
import material::rock::{LimestoneParams, evaluate_limestone, limestone_default_params};
import material::snow::{
    SnowCover, SnowForm, SnowState, snow_apply, snow_default_optics_params, snow_deposition_form,
};

struct DemoParams {
    width: u32,
    height: u32,
    snow_mode: u32,
    light_mode: u32,
    matte: u32,
    output_linear: u32,
    scene_mode: u32,
    pad2: u32,
}
@group(1) @binding(0) var<uniform> params: DemoParams;
@group(1) @binding(1) var<storage, read_write> out: array<vec4f>;

struct Hit {
    t: f32,
    pos: vec3f,
    ok: bool,
}

fn demo_smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Prescribed demo terrain, not a snow-formation model. It is a compact alpine-outcrop
// analogue: broad noise supplies continuous relief while steep-sided rational crags expose
// limestone. Snow depth is slope-dependent, so it persists on flatter ground and scours off
// risers. A separate deep-snow plane mode provides a controlled quantitative material target.
struct GroundSample {
    height: f32,
    gradient: vec2f,
}

fn ground_sample(p: vec2f) -> GroundSample {
    // A compact stepped-outcrop analogue: broad noisy ground plus two steep-sided limestone
    // crags. The rational falloff makes continuous steep slopes without heightfield overhangs.
    let n1 = material_noise3(vec3f(p.x, p.y, 0.0) / 3.8, 0x31ac79e5u);
    let n2 = material_noise3(vec3f(p.x, p.y, 0.0) / 1.6, 0x6b2d91c7u);
    var height = 0.08 * p.y;
    height += 0.16 * (n1.value * 2.0 - 1.0);
    height += 0.012 * (n2.value * 2.0 - 1.0);
    var gradient = vec2f(0.0, 0.08);
    gradient += 0.16 * 2.0 * n1.gradient.xy / 3.8;
    gradient += 0.012 * 2.0 * n2.gradient.xy / 1.6;

    // Main crag: h = a/(1+q³), q an elliptical radial coordinate. Its exact derivative is
    // dh = -a·3q²·dq/(1+q³)².
    let xa = (p.x + 0.4) / 2.15;
    let ya = (p.y - 0.15) / 1.55;
    let qa = xa * xa + ya * ya;
    let aa = 1.28;
    let da = 1.0 + qa * qa * qa;
    height += aa / da;
    let dqa = vec2f(2.0 * xa / 2.15, 2.0 * ya / 1.55);
    gradient += dqa * (-aa * 3.0 * qa * qa / (da * da));

    // Secondary lower crag, offset so the snow/rock contact is not one isolated ellipse.
    let xb = (p.x - 2.0) / 1.35;
    let yb = (p.y + 1.1) / 1.05;
    let qb = xb * xb + yb * yb;
    let ab = 0.64;
    let db = 1.0 + qb * qb * qb;
    height += ab / db;
    let dqb = vec2f(2.0 * xb / 1.35, 2.0 * yb / 1.05);
    gradient += dqb * (-ab * 3.0 * qb * qb / (db * db));
    return GroundSample(height, gradient);
}

fn ground_height(p: vec2f) -> f32 {
    return ground_sample(p).height;
}

struct SnowDepthSample {
    depth: f32,
    gradient: vec2f,
}

// Prescribed snow depth. It is intentionally simple but physically placed: accumulation falls
// smoothly to zero on steep risers and is modulated by a broad coherent redistribution field on
// the flatter ground. Metre-scale redistribution is a formation/geometry input here; centimetre
// snow detail is left to the filtered material functions rather than being baked into the
// heightfield. Geometry and material both read this exact depth field.
fn snow_depth(p: vec2f) -> f32 {
    let g = ground_sample(p);
    let slope = length(g.gradient);
    let flat = 1.0 - demo_smoothstep(0.24, 0.78, slope);
    if flat <= 0.0 {
        return 0.0;
    }
    // Two independent broad octaves avoid a single lattice-scale contour dominating the
    // formation proxy. The wide transition keeps snow-edge slopes banked rather than creased.
    let broad = material_noise3(vec3f(p.x, p.y, 0.0) / 5.5, 0x5a17c293u).value;
    let modulation = material_noise3(vec3f(p.x, p.y, 0.0) / 2.2, 0x2f79c451u).value;
    let redistribution = 0.7 * broad + 0.3 * modulation;
    let cover_patch = demo_smoothstep(0.36, 0.82, redistribution);
    let drift = 0.82 + 0.18 * redistribution;
    return 0.36 * flat * cover_patch * drift;
}

fn snow_depth_sample(p: vec2f) -> SnowDepthSample {
    // The depth depends on ground slope, so its exact derivative would need ground second
    // derivatives. A small central difference is the honest demo integrator here: the field is
    // continuous and much broader than the 3 cm difference width, unlike a clipped edge.
    let e = 0.03;
    let dx = (snow_depth(p + vec2f(e, 0.0)) - snow_depth(p - vec2f(e, 0.0))) / (2.0 * e);
    let dy = (snow_depth(p + vec2f(0.0, e)) - snow_depth(p - vec2f(0.0, e))) / (2.0 * e);
    return SnowDepthSample(snow_depth(p), vec2f(dx, dy));
}

fn height_at(p: vec2f) -> f32 {
    return ground_height(p) + snow_depth(p);
}

fn surface_normal_at(p: vec2f) -> vec3f {
    let total = ground_sample(p).gradient + snow_depth_sample(p).gradient;
    return normalize(vec3f(-total.x, -total.y, 1.0));
}

fn intersect_heightfield(ro: vec3f, rd: vec3f) -> Hit {
    var miss: Hit;
    miss.ok = false;
    var t0 = 0.0;
    var d0 = ro.z - height_at(ro.xy);
    for (var i = 1; i < 440; i++) {
        let t1 = f32(i) * 0.06;
        let p1 = ro + rd * t1;
        let d1 = p1.z - height_at(p1.xy);
        if d0 > 0.0 && d1 <= 0.0 {
            var a = t0;
            var b = t1;
            for (var j = 0; j < 14; j++) {
                let m = (a + b) * 0.5;
                let pm = ro + rd * m;
                if pm.z - height_at(pm.xy) > 0.0 {
                    a = m;
                } else {
                    b = m;
                }
            }
            let pos = ro + rd * b;
            return Hit(b, pos, true);
        }
        t0 = t1;
        d0 = d1;
    }
    return miss;
}

fn intersect_plane(ro: vec3f, rd: vec3f) -> Hit {
    var miss: Hit;
    miss.ok = false;
    if rd.z >= -1e-6 {
        return miss;
    }
    // A controlled material measurement plane near the outcrop height. The camera and lighting
    // remain identical, so scale-detail measurements isolate the material response rather than
    // formation/terrain shape.
    let plane_z = 0.8;
    let t = (ro.z - plane_z) / (-rd.z);
    if t <= 0.0 {
        return miss;
    }
    return Hit(t, ro + rd * t, true);
}

fn intersect_scene(ro: vec3f, rd: vec3f) -> Hit {
    if params.scene_mode == 1u {
        return intersect_plane(ro, rd);
    }
    return intersect_heightfield(ro, rd);
}

fn camera_ray(uv: vec2f) -> vec3f {
    let eye = vec3f(5.6, -8.4, 4.6);
    let look_target = vec3f(0.0, 0.2, 0.95);
    let forward = normalize(look_target - eye);
    let right = normalize(cross(forward, vec3f(0.0, 0.0, 1.0)));
    let up = cross(right, forward);
    let fov = 0.62;
    let aspect = f32(params.width) / f32(params.height);
    let x = (uv.x * 2.0 - 1.0) * tan(fov * 0.5) * aspect;
    let y = (1.0 - uv.y * 2.0) * tan(fov * 0.5);
    return normalize(forward + right * x + up * y);
}

fn camera_eye() -> vec3f {
    return vec3f(5.6, -8.4, 4.6);
}

fn snow_state_for_mode(depth: f32) -> SnowState {
    if params.snow_mode == 0u {
        return SnowState(depth, 105.0, 0.00013, 0.0);       // fresh, fine and loose
    }
    if params.snow_mode == 1u {
        return SnowState(depth, 430.0, 0.00048, 0.58);      // wind-loaded / crusted
    }
    return SnowState(depth, 330.0, 0.00085, 0.16);          // settled and coarser
}


fn demo_limestone_params() -> LimestoneParams {
    var p = limestone_default_params();
    // A moderately thin-bedded, slightly tilted limestone unit for this outcrop. These are
    // geological inputs to the reusable material, not display tuning.
    p.bedding_normal = normalize(vec3f(0.08, 0.16, 1.0));
    p.joint_reference = normalize(vec3f(0.86, 0.5, 0.08));
    p.bedding_spacing_m = 0.42;
    p.bedding_relief_m = 0.014;
    p.bedding_tone = 0.24;
    p.joint_spacing_m = 0.46;
    p.joint_width_m = 0.07;
    p.weathering_strength = 0.42;
    return p;
}

fn snow_form_for_mode() -> SnowForm {
    let wind = normalize(vec3f(0.8, 0.35, 0.05));
    if params.snow_mode == 0u {
        // Fresh loose snow: deposition roughness only, no organised relief.
        return snow_deposition_form();
    } else if params.snow_mode == 1u {
        // Wind-loaded snow: long, directional sastrugi, 8 mm RMS (4 mm added only 4% to the broad band the test measures).
        return SnowForm(wind, 6.0, 0.008, 0.5, 0.7, 0.5, 1.0, 0.5, 0x2c41u, 0u);
    }
    // Settled snow: muted, rounded relief.
    return SnowForm(wind, 3.0, 0.0015, 0.4, 0.7, 0.0, 1.0, 0.3, 0x2c42u, 0u);
}

fn aggregate_snow(centre: vec2f, radius: f32) -> SnowCover {
    // Estimate horizontal coverage from the signed pseudo-distance to the zero-depth contour.
    // This is the filtered coverage input a terrain producer is expected to provide; sparse point
    // classification would turn a continuous snow edge into one-pixel black/white quantisation.
    let ds = snow_depth_sample(centre);
    let r = max(radius, 0.002);
    var coverage = 0.0;
    let gradient_len = length(ds.gradient);
    if gradient_len > 1e-5 {
        let signed_distance = ds.depth / gradient_len;
        coverage = demo_smoothstep(-r, r, signed_distance);
    } else if ds.depth > 0.0 {
        coverage = 1.0;
    }

    // Conditional positive depth is a separate statistic from coverage. Sample it over the same
    // footprint; near an edge use the local linear depth field as a conservative fallback.
    var positive_weight = 0.0;
    var depth_sum = 0.0;
    let sample_r = r * 0.5;
    for (var ix = -1; ix <= 1; ix++) {
        for (var iy = -1; iy <= 1; iy++) {
            let d = snow_depth(centre + vec2f(f32(ix) * sample_r, f32(iy) * sample_r));
            if d > 0.0 {
                positive_weight += 1.0;
                depth_sum += d;
            }
        }
    }
    if coverage == 0.0 {
        return SnowCover(0.0, 0.0);
    }
    var conditional_depth = 0.0;
    if positive_weight > 0.0 {
        conditional_depth = depth_sum / positive_weight;
    } else {
        conditional_depth = max(ds.depth, 0.0) + 0.5 * r * gradient_len;
    }
    return SnowCover(coverage, max(conditional_depth, 1e-4));
}

fn sun_direction() -> vec3f {
    if params.light_mode == 0u {
        return normalize(vec3f(0.34, 0.24, 0.91));
    }
    return normalize(vec3f(0.91, 0.22, 0.18));
}

fn sun_shadow(pos: vec3f, n: vec3f, l: vec3f) -> f32 {
    // Use the same bisected heightfield intersection as the camera ray. Fixed-distance shadow
    // samples contour the surface into artificial creases; they are an integrator artifact, not
    // material detail. The small normal/light offsets only avoid self-intersection acne.
    let ro = pos + n * 0.035 + l * 0.03;
    let hit = intersect_heightfield(ro, l);
    if hit.ok && hit.t < 24.0 {
        return 0.03;
    }
    return 1.0;
}

fn sky_radiance(dir: vec3f) -> vec3f {
    let z = clamp(dir.z, 0.0, 1.0);
    let horizon = vec3f(5200.0, 6100.0, 7600.0);
    let zenith = vec3f(1500.0, 3100.0, 8600.0);
    return mix(horizon, zenith, pow(z, 0.65));
}

fn shade_hit(hit: Hit, hit_x: Hit, hit_y: Hit, pixel_uv: vec2f, rd: vec3f) -> vec3f {
    let p = hit.pos;
    var n = surface_normal_at(p.xy);
    var tangent = cross(vec3f(0.0, 1.0, 0.0), n);
    if dot(tangent, tangent) < 1e-8 {
        tangent = vec3f(1.0, 0.0, 0.0);
    }
    tangent = normalize(tangent);
    if params.scene_mode == 1u {
        n = vec3f(0.0, 0.0, 1.0);
        tangent = vec3f(1.0, 0.0, 0.0);
    }

    var dx = hit_x.pos - p;
    var dy = hit_y.pos - p;
    if !hit_x.ok || dot(dx, dx) < 1e-10 {
        dx = tangent * 0.01;
    }
    if !hit_y.ok || dot(dy, dy) < 1e-10 {
        dy = tangent * 0.01;
    }
    // Neighbour-ray differences are only a footprint estimate. Across an occlusion or silhouette
    // they can span metres of unrelated terrain; a mesh producer would instead provide continuous
    // per-primitive derivatives. Clamp those pathological differences to the local projective
    // footprint while preserving their direction.
    let image_footprint = 2.0 * tan(0.62 * 0.5) * hit.t / f32(params.height);
    let surface_footprint = image_footprint / max(abs(dot(rd, n)), 0.25);
    let max_step = max(surface_footprint * 2.5, 0.002);
    let ldx = length(dx);
    if ldx > max_step {
        dx *= max_step / ldx;
    }
    let ldy = length(dy);
    if ldy > max_step {
        dy *= max_step / ldy;
    }
    let point = Dual3(p, dx, dy);

    var input: SurfaceInput;
    input.position = point;
    input.normal = n;
    input.tangent = vec4f(tangent, 1.0);
    input.uv0 = Dual2(pixel_uv, vec2f(1.0 / f32(params.width), 0.0), vec2f(0.0, 1.0 / f32(params.height)));
    input.uv1 = input.uv0;
    input.color = vec4f(1.0);
    input.front_facing = true;
    input.material = 3u;
    input.instance = 4u;

    var s: SurfaceSample;
    if params.matte != 0u {
        s = surface_default(p, n, tangent);
        s.base.color = vec3f(0.68);
        s.base.diffuse_roughness = 0.75;
        s.base.specular_weight = 0.0;
    } else {
        s = evaluate_limestone(input, point, demo_limestone_params());
        let radius = max(length(dx), length(dy));
        var cover = aggregate_snow(p.xy, radius);
        if params.scene_mode == 1u {
            // Quantitative target: optically deep continuous snow. Formation patchiness belongs
            // to the outcrop demonstration, not to the material scale-detail measurement.
            cover = SnowCover(1.0, 1.0);
        }
        let state = snow_state_for_mode(cover.covered_depth_m);
        s = snow_apply(s, point, state, cover, snow_default_optics_params(), snow_form_for_mode(), 1u);
    }

    let v = normalize(camera_eye() - p);
    var radiance = vec3f(0.0);
    if params.light_mode != 2u {
        let l = sun_direction();
        let r = layered_reflection(s, l, v);
        let lux = select(68000.0, 92000.0, params.light_mode == 0u);
        var shadow = 1.0;
        if params.scene_mode == 0u {
            shadow = sun_shadow(p, n, l);
        }
        radiance += (r.diffuse + r.specular) * lux * shadow;
    }

    // Distant environment approximation for this isolated demo. The six bounded indirect lobes
    // are preserved; only the sky input is a simple analytic radiance field with slope occlusion.
    let q = layered_indirect(s, v);
    var indirect = q.diffuse.weight * sky_radiance(q.diffuse.dir);
    indirect += q.fuzz.weight * sky_radiance(q.fuzz.dir);
    indirect += q.specular.weight * sky_radiance(q.specular.dir);
    indirect += q.coat.weight * sky_radiance(q.coat.dir);
    indirect += q.env0.weight * sky_radiance(q.env0.dir);
    indirect += q.env1.weight * sky_radiance(q.env1.dir);
    let sky_occlusion = 0.38 + 0.62 * clamp(n.z, 0.0, 1.0);
    radiance += indirect * sky_occlusion;
    return radiance;
}

fn display_encode(c: vec3f) -> vec3f {
    // Fixed demo exposure. ACES expects scene-linear input; 10,000 nit is roughly unit exposure.
    return srgb_encode(clamp(tonemap_aces_fitted(c * 0.000068), vec3f(0.0), vec3f(1.0)));
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.width || id.y >= params.height {
        return;
    }
    let uv = vec2f((f32(id.x) + 0.5) / f32(params.width), (f32(id.y) + 0.5) / f32(params.height));
    let uvx = vec2f((f32(id.x) + 1.5) / f32(params.width), (f32(id.y) + 0.5) / f32(params.height));
    let uvy = vec2f((f32(id.x) + 0.5) / f32(params.width), (f32(id.y) + 1.5) / f32(params.height));
    let eye = camera_eye();
    let rd = camera_ray(uv);
    let rdx = camera_ray(uvx);
    let rdy = camera_ray(uvy);
    let hit = intersect_scene(eye, rd);
    var colour = sky_radiance(rd);
    if hit.ok {
        let hit_x = intersect_scene(eye, rdx);
        let hit_y = intersect_scene(eye, rdy);
        colour = shade_hit(hit, hit_x, hit_y, uv, rd);
    }
    if params.output_linear != 0u {
        out[id.y * params.width + id.x] = vec4f(colour, 1.0);
    } else {
        out[id.y * params.width + id.x] = vec4f(display_encode(colour), 1.0);
    }
}
"#;

struct Demo {
    device: Device,
    pipeline: ComputePipeline,
    io: BindingLayout,
    _empty: BindingLayout,
    empty_set: BindingSet,
}

fn demo() -> Demo {
    let device = Device::new(&DeviceDesc {
        label: "material visual demo".into(),
        ..Default::default()
    })
    .expect("a GPU");
    let mut lib = ShaderLibrary::new();
    add_modules(&mut lib);
    lib.add("test::material_visual", SHADER);
    let shader = lib
        .shader_checked(
            &device,
            "material visual demo",
            &Link::new("test::material_visual"),
            &[LIMESTONE_PURE, SNOW_PURE],
        )
        .unwrap();
    let io = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "demo io",
            entries: &[
                BindingKind::Uniform,
                BindingKind::Storage { read_only: false },
            ],
        })
        .unwrap();
    let empty = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "empty",
            entries: &[],
        })
        .unwrap();
    let empty_set = device.create_binding_set(&empty, &[]).unwrap();
    let pipeline = device
        .create_compute_pipeline(&ComputePipelineDesc {
            label: "material visual demo",
            shader: &shader,
            entry: "main",
            sets: &[&io, &empty, &empty],
            immediate_size: 0,
        })
        .unwrap();
    Demo {
        device,
        pipeline,
        io,
        _empty: empty,
        empty_set,
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct RenderOptions {
    snow_mode: u32,
    light_mode: u32,
    matte: bool,
    /// 0 is the analytic outcrop demonstration; 1 is the controlled deep-snow measurement plane.
    scene_mode: u32,
    /// Write scene-linear radiance instead of the fixed-display encoding. Linear output is for
    /// measurement only; PNG output always uses the display encoding.
    output_linear: bool,
}

fn render(d: &Demo, width: u32, height: u32, options: RenderOptions) -> Vec<Vec3> {
    let params = DemoParams {
        width,
        height,
        snow_mode: options.snow_mode,
        light_mode: options.light_mode,
        matte: options.matte as u32,
        output_linear: options.output_linear as u32,
        scene_mode: options.scene_mode,
        pad2: 0,
    };
    let uniform = d
        .device
        .create_buffer(&BufferDesc {
            label: "demo params",
            size: std::mem::size_of::<DemoParams>() as u64,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    d.device
        .write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
    let out = d
        .device
        .create_buffer(&BufferDesc {
            label: "demo pixels",
            size: (width * height * 16) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    let set = d
        .device
        .create_binding_set(&d.io, &[Binding::Buffer(&uniform), Binding::Buffer(&out)])
        .unwrap();
    let mut enc = d.device.encoder("material visual demo");
    {
        let mut cp = enc.compute_pass("heightfield material demo", false);
        cp.set_pipeline(&d.pipeline);
        cp.set_binding_set(1, &set);
        cp.set_binding_set(2, &d.empty_set);
        cp.set_binding_set(3, &d.empty_set);
        cp.dispatch(width.div_ceil(8), height.div_ceil(8), 1);
    }
    let submission = d.device.submit(QueueKind::Graphics, enc);
    d.device.wait(&submission).unwrap();
    let bytes = d.device.read_buffer(&out, 0, out.size()).unwrap();
    bytemuck::cast_slice::<u8, [f32; 4]>(&bytes)
        .iter()
        .map(|v| Vec3::new(v[0], v[1], v[2]))
        .collect()
}

fn output_dir() -> std::path::PathBuf {
    let dir = std::path::Path::new("../../target/material-demo");
    std::fs::create_dir_all(dir).unwrap();
    dir.to_path_buf()
}

fn write_png(path: &std::path::Path, width: u32, height: u32, pixels: &[Vec3]) {
    let bytes: Vec<u8> = pixels
        .iter()
        .flat_map(|c| {
            [
                (c.x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (c.y.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (c.z.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            ]
        })
        .collect();
    let image: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(width, height, bytes).unwrap();
    image.save(path).unwrap();
}

fn stats(pixels: &[Vec3]) -> (f32, f32, bool) {
    let mut mean = 0.0;
    let mut variance = 0.0;
    let mut finite = true;
    for c in pixels {
        finite &= c.is_finite();
        let l = c.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        mean += l;
        variance += l * l;
    }
    mean /= pixels.len() as f32;
    variance = variance / pixels.len() as f32 - mean * mean;
    (mean, variance.max(0.0), finite)
}

const DEMO_EXPOSURE: f32 = 0.000068;

#[derive(Clone, Copy, Debug)]
struct DetailMeasurement {
    mean: f64,
    band2: f64,
    band32: f64,
    relative2: f64,
    relative32: f64,
}

fn luminance_grid(pixels: &[Vec3]) -> Vec<f64> {
    pixels
        .iter()
        .map(|c| (c.dot(Vec3::new(0.2126, 0.7152, 0.0722)) * DEMO_EXPOSURE) as f64)
        .collect()
}

fn box_blur_luminance(input: &[f64], width: usize, height: usize, radius: usize) -> Vec<f64> {
    if radius == 0 {
        return input.to_vec();
    }
    let mut integral = vec![0.0; (width + 1) * (height + 1)];
    for y in 0..height {
        let mut row = 0.0;
        for x in 0..width {
            row += input[y * width + x];
            integral[(y + 1) * (width + 1) + x + 1] = integral[y * (width + 1) + x + 1] + row;
        }
    }
    let mut out = vec![0.0; width * height];
    for y in 0..height {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(height);
        for x in 0..width {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(width);
            let sum = integral[y1 * (width + 1) + x1]
                - integral[y0 * (width + 1) + x1]
                - integral[y1 * (width + 1) + x0]
                + integral[y0 * (width + 1) + x0];
            out[y * width + x] = sum / ((x1 - x0) * (y1 - y0)) as f64;
        }
    }
    out
}

/// Octave-band linear-luminance detail over the lower central part of the measurement plane.
/// The 2 px band is `image - blur(1 px)`; the 32 px band is `blur(8 px) - blur(16 px)`.
/// Relative values divide by the regional mean, making them independent of the fixed demo
/// exposure. This is an explicit measurement definition, not an inferred photographic truth.
fn measure_plane_detail(pixels: &[Vec3], width: u32, height: u32) -> DetailMeasurement {
    let (w, h) = (width as usize, height as usize);
    let x0 = w * 15 / 100;
    let x1 = w * 85 / 100;
    let y0 = h * 62 / 100;
    let y1 = h * 94 / 100;
    let linear = luminance_grid(pixels);
    let blur2_outer = box_blur_luminance(&linear, w, h, 1);
    let blur32_inner = box_blur_luminance(&linear, w, h, 8);
    let blur32_outer = box_blur_luminance(&linear, w, h, 16);
    let mut count = 0.0;
    let mut mean = 0.0;
    let mut sq2 = 0.0;
    let mut sq32 = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            let i = y * w + x;
            let b2 = linear[i] - blur2_outer[i];
            let b32 = blur32_inner[i] - blur32_outer[i];
            mean += linear[i];
            sq2 += b2 * b2;
            sq32 += b32 * b32;
            count += 1.0;
        }
    }
    mean /= count;
    let band2 = (sq2 / count).sqrt();
    let band32 = (sq32 / count).sqrt();
    DetailMeasurement {
        mean,
        band2,
        band32,
        relative2: band2 / mean.max(1e-12),
        relative32: band32 / mean.max(1e-12),
    }
}

fn plane_options(snow_mode: u32, light_mode: u32) -> RenderOptions {
    RenderOptions {
        snow_mode,
        light_mode,
        scene_mode: 1,
        output_linear: true,
        ..Default::default()
    }
}

fn measure_mode(
    d: &Demo,
    width: u32,
    height: u32,
    snow_mode: u32,
    light_mode: u32,
) -> DetailMeasurement {
    let pixels = render(d, width, height, plane_options(snow_mode, light_mode));
    assert!(
        pixels.iter().all(|c| c.is_finite()),
        "linear plane render contains non-finite pixels"
    );
    measure_plane_detail(&pixels, width, height)
}

#[test]
fn material_demo_smoke_renders_three_lighting_modes() {
    let d = demo();
    let (w, h) = (240, 135);
    let high = render(
        &d,
        w,
        h,
        RenderOptions {
            snow_mode: 0,
            light_mode: 0,
            ..Default::default()
        },
    );
    let grazing = render(
        &d,
        w,
        h,
        RenderOptions {
            snow_mode: 0,
            light_mode: 1,
            ..Default::default()
        },
    );
    let sky = render(
        &d,
        w,
        h,
        RenderOptions {
            snow_mode: 0,
            light_mode: 2,
            ..Default::default()
        },
    );
    let matte = render(
        &d,
        w,
        h,
        RenderOptions {
            snow_mode: 0,
            light_mode: 0,
            matte: true,
            ..Default::default()
        },
    );
    for (name, pixels) in [
        ("high", &high),
        ("grazing", &grazing),
        ("sky", &sky),
        ("matte", &matte),
    ] {
        let (mean, variance, finite) = stats(pixels);
        eprintln!("{name}: encoded mean {mean:.4}, variance {variance:.5}");
        assert!(finite, "{name} contains non-finite pixels");
        assert!(mean > 0.05 && mean < 0.98, "{name} mean {mean}");
        assert!(variance > 0.0005, "{name} is flat: variance {variance}");
    }
    let high_mean = stats(&high).0;
    let sky_mean = stats(&sky).0;
    assert!(
        high_mean > sky_mean * 1.05,
        "direct sun should read brighter than skylight: {high_mean} vs {sky_mean}"
    );
    assert_ne!(
        high, grazing,
        "grazing light changes relief, shadows and forward scattering"
    );
    assert_ne!(
        high, matte,
        "material demonstration is not the plain-matte diagnostic"
    );

    let dir = output_dir();
    write_png(&dir.join("fresh-high-sun.smoke.png"), w, h, &high);
    write_png(&dir.join("fresh-grazing-sun.smoke.png"), w, h, &grazing);
    write_png(&dir.join("fresh-skylight-only.smoke.png"), w, h, &sky);
    write_png(&dir.join("matte-high-sun.smoke.png"), w, h, &matte);
    assert!(
        d.device.take_errors().is_empty(),
        "no GPU validation errors"
    );
}

#[test]
fn snow_plane_linear_detail_metrics_are_physical_and_scale_stable() {
    let d = demo();
    let (w, h) = (320, 180);
    let fresh_high = measure_mode(&d, w, h, 0, 0);
    let fresh_grazing = measure_mode(&d, w, h, 0, 1);
    let fresh_sky = measure_mode(&d, w, h, 0, 2);
    let wind_grazing = measure_mode(&d, w, h, 1, 1);
    let settled_high = measure_mode(&d, w, h, 2, 0);
    for (name, m) in [
        ("fresh high", fresh_high),
        ("fresh grazing", fresh_grazing),
        ("fresh skylight", fresh_sky),
        ("wind grazing", wind_grazing),
        ("settled high", settled_high),
    ] {
        eprintln!(
            "{name}: mean {:.4}, 2 px {:.5} ({:.3}% rel), 32 px {:.5} ({:.3}% rel)",
            m.mean,
            m.band2,
            m.relative2 * 100.0,
            m.band32,
            m.relative32 * 100.0
        );
        assert!(m.mean.is_finite() && m.mean > 0.01, "{name} mean {:?}", m);
        assert!(
            m.relative2.is_finite() && m.relative2 > 1e-5,
            "{name} has no resolved fine detail: {:?}",
            m
        );
        assert!(
            m.relative32.is_finite() && m.relative32 >= 0.0,
            "{name} broad detail invalid: {:?}",
            m
        );
        assert!(
            m.relative2 < 0.25 && m.relative32 < 0.25,
            "{name} detail is implausibly large: {:?}",
            m
        );
    }
    assert!(
        fresh_high.mean > fresh_sky.mean * 1.1,
        "sunlit plane should be brighter than skylight-only plane"
    );
    assert!(
        wind_grazing.relative32 > fresh_grazing.relative32 * 1.15,
        "wind ripples must add broad directional detail at grazing incidence: fresh {:?}, wind {:?}",
        fresh_grazing,
        wind_grazing
    );
    assert!(
        settled_high.relative2 < wind_grazing.relative2 * 1.5,
        "settled fine detail should remain in the same physical range rather than sparkling excessively: settled {:?}, wind {:?}",
        settled_high,
        wind_grazing
    );
    assert!(
        d.device.take_errors().is_empty(),
        "no GPU validation errors"
    );
}

#[test]
#[ignore = "writes the full reproducible demonstration set"]
fn write_material_demo_images() {
    let d = demo();
    let (w, h) = (960, 540);
    let dir = output_dir();
    let snow = ["fresh", "wind-loaded", "settled"];
    let light = ["high-sun", "grazing-sun", "skylight-only"];
    let mut lines = String::new();
    for snow_mode in 0..3u32 {
        for light_mode in 0..3u32 {
            let pixels = render(
                &d,
                w,
                h,
                RenderOptions {
                    snow_mode,
                    light_mode,
                    ..Default::default()
                },
            );
            let (mean, variance, finite) = stats(&pixels);
            assert!(finite);
            let name = format!(
                "{}-{}.png",
                snow[snow_mode as usize], light[light_mode as usize]
            );
            write_png(&dir.join(&name), w, h, &pixels);
            lines.push_str(&format!(
                "{name}: encoded mean {mean:.4}, variance {variance:.5}\n"
            ));
        }
        let pixels = render(
            &d,
            w,
            h,
            RenderOptions {
                snow_mode,
                light_mode: 0,
                matte: true,
                ..Default::default()
            },
        );
        let name = format!("{}-matte-high-sun.png", snow[snow_mode as usize]);
        write_png(&dir.join(&name), w, h, &pixels);
        let (mean, variance, _) = stats(&pixels);
        lines.push_str(&format!(
            "{name}: encoded mean {mean:.4}, variance {variance:.5}\n"
        ));
    }

    // Controlled deep-snow-plane measurements isolate material scale detail from formation
    // patchiness. The octave-band definition is documented at `measure_plane_detail`.
    lines.push_str(&format!(
        "\nControlled deep-snow-plane linear detail at 960x540 (fixed exposure {DEMO_EXPOSURE}):\n"
    ));
    for (name, snow_mode, light_mode) in [
        ("fresh high-sun", 0, 0),
        ("fresh grazing-sun", 0, 1),
        ("fresh skylight-only", 0, 2),
        ("wind-loaded grazing-sun", 1, 1),
        ("settled high-sun", 2, 0),
    ] {
        let m = measure_mode(&d, 960, 540, snow_mode, light_mode);
        lines.push_str(&format!(
            "{name}: mean {:.4}, 2 px {:.5} ({:.3}% rel), 32 px {:.5} ({:.3}% rel)\n",
            m.mean,
            m.band2,
            m.relative2 * 100.0,
            m.band32,
            m.relative32 * 100.0
        ));
    }

    // Keep the relevant reference evidence beside the renders. These are inputs to visual
    // comparison, not calibration targets; see docs/design/snow-rock-materials.md.
    for reference in [
        "../../target/reference-study/crops/ref_snow_shadowpatches.png",
        "../../target/reference-study/crops/diagnostic_rock_snow_classification.png",
        "../../target/reference-study/crops/snow-covered-alpine-ridge-panorama.230x330-760x610.png",
    ] {
        let src = std::path::Path::new(reference);
        if src.exists() {
            let _ = std::fs::copy(src, dir.join(src.file_name().unwrap()));
        }
    }
    std::fs::write(
        dir.join("README.txt"),
        format!("Snow/limestone procedural material demo, {w}x{h}.\n{lines}"),
    )
    .unwrap();
    assert!(
        d.device.take_errors().is_empty(),
        "no GPU validation errors"
    );
}
