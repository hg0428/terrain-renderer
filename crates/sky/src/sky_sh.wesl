// Projects one view's sky-view luminance table onto band-2 SH in an environment's axes and
// writes that environment's coefficients. The table has no sun disc, so the directional light
// is not counted twice. One thread, `dirs` Fibonacci samples of the sphere.
//
// Group 1:
//   0  sky-view luminance, sampled, one layer per view
//   1  atmospheres (parameters, then views)
//   2  environments buffer, read-write: slots first (16 × 4 vec4), then SH (16 × 9 vec4)
//
// ShParams (16 bytes): view, environment slot, bindless sampler, direction count.

import gpu::pass_tex2d_array_sample_level;
import shaders::atmosphere::{Atmosphere, ray_segment};
import sky::map::{decode_sky_light, direction_to_lut_uv, horizontal_axes};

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
    let dims = vec2f(textureDimensions(sky_src));
    let weight = 12.5663706144 / f32(sh.dirs); // 4π / n
    var acc: array<vec3f, 9>;
    for (var k = 0u; k < 9u; k++) {
        acc[k] = vec3f(0.0);
    }
    for (var i = 0u; i < sh.dirs; i++) {
        let local = sphere_dir(i, sh.dirs);
        let world = axes[0] * local.x + av.up * local.y + axes[1] * local.z;
        let uv = direction_to_lut_uv(atm, av.r, av.up, world, dims);
        let encoded = pass_tex2d_array_sample_level(sky_src, sh.sampler, uv, sh.view, 0.0).rgb;
        var radiance = vec3f(0.0);
        let segment = ray_segment(atm, av.r, dot(world, av.up));
        if segment.end > segment.start {
            radiance = decode_sky_light(encoded);
        }
        let env_dir = vec3f(dot(row0, world), dot(row1, world), dot(row2, world));
        let y = sh_basis(env_dir);
        for (var k = 0u; k < 9u; k++) {
            acc[k] += radiance * y[k] * weight;
        }
    }
    for (var k = 0u; k < 9u; k++) {
        env_out[base + k] = vec4f(acc[k], 0.0);
    }
}
