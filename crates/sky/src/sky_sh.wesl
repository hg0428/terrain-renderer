// Turns one view's sky-view luminance table into an environment's ambient light, in that
// environment's axes. The table has no sun disc, so the directional light is not counted twice.
// Both entry points take `dirs` Fibonacci samples of the sphere:
//   project_sky         one thread: band-2 SH of the radiance (specular reflections read it).
//   project_irradiance  one thread per entry of the irradiance table: the cosine-weighted mean
//                       radiance around a normal (diffuse light reads it). The SH can't stand in for it: this
//                       sky's bright horizon needs bands above 2.
//
// Group 1:
//   0  sky-view luminance, sampled, one layer per view
//   1  atmospheres (parameters, then views)
//   2  environments buffer, read-write: slots first (16 × 4 vec4), then SH (16 × 9 vec4),
//      bake records (16 vec4) and irradiance tables (16 × IRRADIANCE_STRIDE vec4)
//
// ShParams (16 bytes): view, environment slot, bindless sampler, direction count.

import gpu::pass_tex2d_array_sample_level;
import shaders::atmosphere::{Atmosphere, ray_segment};
import sky::map::{decode_sky_light, direction_to_lut_uv, horizontal_axes};
import lighting::atmosphere::{irradiance_normal, IRRADIANCE_COLUMNS, IRRADIANCE_STRIDE};

struct AtmosphereView {
    up: vec3f,
    r: f32,
    h: f32,
    atmosphere: u32,
    _pad0: u32,
    _pad1: u32,
}

struct Atmospheres {
    params: array<Atmosphere, 4>,
    views: array<AtmosphereView>,
}

struct ShParams {
    view: u32,
    slot: u32,
    sampler: u32,
    dirs: u32,
}
var<immediate> sh: ShParams;

@group(1) @binding(0) var sky_src: texture_2d_array<f32>;
@group(1) @binding(1) var<storage, read> atmospheres: Atmospheres;
@group(1) @binding(2) var<storage, read_write> env_out: array<vec4f>;

const NO_ATMOSPHERE: u32 = 0xffffffffu;
const SH_BASE: u32 = 64u; // 16 slots × 4 vec4
const IRRADIANCE_BASE: u32 = 224u; // after 16 × 9 SH and 16 bake records

fn sh_basis(d: vec3f) -> array<f32, 9> {
    return array<f32, 9>(
        0.282094792,
        0.488602512 * d.y, 0.488602512 * d.z, 0.488602512 * d.x,
        1.092548431 * d.x * d.y, 1.092548431 * d.y * d.z, 0.315391565 * (3.0 * d.z * d.z - 1.0),
        1.092548431 * d.x * d.z, 0.546274215 * (d.x * d.x - d.y * d.y),
    );
}

// Fibonacci direction with +y as the pole.
fn sphere_dir(i: u32, n: u32) -> vec3f {
    let y = 1.0 - (2.0 * (f32(i) + 0.5) / f32(max(n, 1u)));
    let radius = sqrt(max(0.0, 1.0 - y * y));
    let phi = f32(i) * 2.399963229728653;
    return vec3f(cos(phi) * radius, y, sin(phi) * radius);
}

// The table's radiance along sample `i`, and that direction in render axes; black for space.
struct SkySample {
    world: vec3f,
    radiance: vec3f,
}

fn sky_sample(atm: Atmosphere, av: AtmosphereView, axes: array<vec3f, 2>, i: u32) -> SkySample {
    let local = sphere_dir(i, sh.dirs);
    let world = axes[0] * local.x + av.up * local.y + axes[1] * local.z;
    let dims = vec2f(textureDimensions(sky_src));
    let uv = direction_to_lut_uv(atm, av.r, av.up, world, dims);
    let encoded = pass_tex2d_array_sample_level(sky_src, sh.sampler, uv, sh.view, 0.0).rgb;
    var radiance = vec3f(0.0);
    let segment = ray_segment(atm, av.r, dot(world, av.up));
    if segment.end > segment.start {
        radiance = decode_sky_light(encoded);
    }
    return SkySample(world, radiance);
}

// The sky once per workgroup, shared by its 64 entries: sampling it from every thread made each
// wait on hundreds of texture reads in series.
const MAX_SKY_SAMPLES: u32 = 512u;
var<workgroup> sky_samples: array<vec3f, MAX_SKY_SAMPLES>;

@compute @workgroup_size(64, 1, 1)
fn project_irradiance(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let av = atmospheres.views[sh.view];
    let lit = av.atmosphere != NO_ATMOSPHERE && av.atmosphere < 4u;
    let count = select(0u, min(sh.dirs, MAX_SKY_SAMPLES), lit);
    let atm = atmospheres.params[min(av.atmosphere, 3u)];
    let axes = horizontal_axes(av.up);
    for (var i = thread; i < count; i += 64u) {
        sky_samples[i] = sky_sample(atm, av, axes, i).radiance;
    }
    workgroupBarrier();
    if id.x >= IRRADIANCE_STRIDE {
        return;
    }
    let at = IRRADIANCE_BASE + min(sh.slot, 15u) * IRRADIANCE_STRIDE + id.x;
    if count == 0u {
        env_out[at] = vec4f(0.0);
        return;
    }
    if id.x < 2u { // the table's frame: its pole and azimuth zero
        env_out[at] = vec4f(select(av.up, axes[0], id.x == 1u), 0.0);
        return;
    }
    let entry = id.x - 2u;
    let n = irradiance_normal(av.up, axes[0], entry / IRRADIANCE_COLUMNS, entry % IRRADIANCE_COLUMNS);
    // The normal in the sample directions' frame (+y up), so each direction is one dot product.
    let n_local = vec3f(dot(n, axes[0]), dot(n, av.up), dot(n, axes[1]));
    var sum = vec3f(0.0);
    var weight = 0.0;
    for (var i = 0u; i < count; i++) {
        let w = max(dot(n_local, sphere_dir(i, count)), 0.0);
        sum += sky_samples[i] * w;
        weight += w;
    }
    // Normalised by the sampled weight, so a uniform sky comes out exact.
    env_out[at] = vec4f(sum / max(weight, 1e-6), 0.0);
}

@compute @workgroup_size(1, 1, 1)
fn project_sky(@builtin(global_invocation_id) id: vec3u) {
    if id.x != 0u {
        return;
    }
    let slot = min(sh.slot, 15u);
    let base = SH_BASE + slot * 9u;
    let av = atmospheres.views[sh.view];
    if av.atmosphere == NO_ATMOSPHERE || av.atmosphere >= 4u || sh.dirs == 0u {
        for (var k = 0u; k < 9u; k++) {
            env_out[base + k] = vec4f(0.0);
        }
        return;
    }
    let atm = atmospheres.params[av.atmosphere];
    let axes = horizontal_axes(av.up);
    let row0 = env_out[slot * 4u].xyz;
    let row1 = env_out[slot * 4u + 1u].xyz;
    let row2 = env_out[slot * 4u + 2u].xyz;
    let weight = 12.5663706144 / f32(sh.dirs); // 4π / n
    var acc: array<vec3f, 9>;
    for (var k = 0u; k < 9u; k++) {
        acc[k] = vec3f(0.0);
    }
    for (var i = 0u; i < sh.dirs; i++) {
        let s = sky_sample(atm, av, axes, i);
        let env_dir = vec3f(dot(row0, s.world), dot(row1, s.world), dot(row2, s.world));
        let y = sh_basis(env_dir);
        for (var k = 0u; k < 9u; k++) {
            acc[k] += s.radiance * y[k] * weight;
        }
    }
    for (var k = 0u; k < 9u; k++) {
        env_out[base + k] = vec4f(acc[k], 0.0);
    }
}
