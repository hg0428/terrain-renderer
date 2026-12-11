// Atmosphere LUT bakes (decision 0010 §4): the transmittance LUT, then the multiscattering LUT
// that reads it. Compute only; each entry point has its own pass set at group 1. Dispatch
// ceil(width / 8) x ceil(height / 8) x 1 workgroups of 8 x 8 (the textures are 256 x 64 and 32 x 32;
// any size works). Re-bake in that order whenever an atmosphere's parameters change.
//
// BINDINGS (group 1; group 0 is the gpu bindless table, which the multiscattering bake's sampler
// id indexes). `A` is one lighting atmosphere's buffer: its first member is
// `params: array<Atmosphere, 4>`, which this shader reads as `array<Atmosphere>` (bind the whole
// buffer; the array length is taken from its size).
//
//   transmittance_lut (BakeParams immediates: 16 bytes)
//     0  storage buffer, read-only   atmospheres: array<Atmosphere>
//     1  storage texture, write-only transmittance_out: texture_storage_2d_array<rgba16float, write>
//        (a one-layer D2Array view of the target layer; the shader writes layer 0)
//
//   multiscattering_lut (BakeParams immediates: 16 bytes)
//     0  storage buffer, read-only   atmospheres: array<Atmosphere>
//     1  sampled texture, D2Array, float filterable   transmittance_luts: the whole transmittance
//        LUT array (the shader reads layer params.atmosphere)
//     2  storage texture, write-only multiscattering_out: texture_storage_2d_array<rgba16float, write>
//        (a one-layer D2Array view of the target layer; the shader writes layer 0)
//
//   BakeParams (var<immediate>), four u32:
//     atmosphere  index into `atmospheres`, and the layer of the transmittance LUT array to read
//     sampler     bindless sampler id (multiscattering_lut only): linear filtering, clamp to edge
//     steps       transmittance_lut: integration samples per texel (use 2048: 512 measured 1e-3
//                 relative on the horizon ray); multiscattering_lut: samples along each view ray (32)
//     dirs        multiscattering_lut: view directions per texel (256: Bevy's 64 dirs × 20 steps
//                 measured up to 13 % off at altitude); unused by transmittance_lut
//   Rust mirror: `#[repr(C)] struct { atmosphere: u32, sampler: u32, steps: u32, dirs: u32 }`.
//
// f16 rounding: Rgba16Float storage writes were measured to round toward zero on Metal (Apple M3 Max:
// 2835 of 2849 transmittance texels came out below the exact value, by up to 9.8e-4 relative, twice
// the round-to-nearest error). `round_f16` rounds to nearest in the shader (pack2x16float) so the
// stored value is exactly representable and the texture write cannot change it.
//
// Output texel mapping, as `lighting::atmosphere` reads it: texel i of n is unit coordinate
// i / (n - 1) of the parameterization (edges are texel centres).
//   transmittance: rgb = exp(-optical depth from (r, mu) to the top of the atmosphere), a = 1. The
//   parameterization only has rays that do not hit the ground, so every texel is a ray to the top.
//   multiscattering: rgb = psi_ms (Hillaire 2020 eq. 10), a = 1, for sun cosine mu_sun and radius r.
//
// Deviations from Bevy (Hillaire's LUT passes):
//   - Bevy's multiscattering bake uses a 64-thread workgroup per texel and a shared-memory
//     reduction; here one thread loops over the directions (the texel count is small and the
//     result is identical up to summation order).
//   - Bevy's multiscattering reads its transmittance LUT through the same raw-uv mapping it writes;
//     here both use texel-centre edges, and the light ray reads `atmosphere_transmittance`.
//   - The transmittance integral uses the midpoint rule with uniform steps, not Bevy's 0.3 offset
//     (see `shaders::atmosphere`, deviation 4).
// The multiscattering integrand duplicates `shaders::atmosphere::multiscattering_dir` with the
// sun ray read from the LUT instead of integrated (WGSL has no function pointers); keep them in step.
import shaders::atmosphere::{
    Atmosphere, MIN_EXTINCTION, MIN_ONE_MINUS_F_MS, ATM_FRAC_1_4PI, ATM_FRAC_1_PI, absorption_at,
    local_altitude, max_atmosphere_distance, multiscattering_lut_r_mu, ray_intersects_ground,
    ray_optical_depth_to_top, s2_sequence, scattering_at, sub_uvs_to_unit, transmittance_lut_r_mu,
    uv_to_sphere,
};
import lighting::atmosphere::atmosphere_transmittance;

struct BakeParams {
    atmosphere: u32,
    sampler: u32,
    steps: u32,
    dirs: u32,
}

var<immediate> params: BakeParams;

@group(1) @binding(0) var<storage, read> atmospheres: array<Atmosphere>;
@group(1) @binding(1) var transmittance_out: texture_storage_2d_array<rgba16float, write>;
@group(1) @binding(1) var transmittance_luts: texture_2d_array<f32>;
@group(1) @binding(2) var multiscattering_out: texture_storage_2d_array<rgba16float, write>;

// The parameterization's unit coordinates for texel `id` of an `size` texture.
fn texel_unit(id: vec2u, size: vec2u) -> vec2f {
    let resolution = vec2f(size);
    return sub_uvs_to_unit((vec2f(id) + 0.5) / resolution, resolution);
}

// `v` rounded to the nearest f16 (values here are in [0, 1] for transmittance and ~0.1 at most for
// psi, far inside f16's range).
fn round_f16(v: vec4f) -> vec4f {
    return vec4f(unpack2x16float(pack2x16float(v.xy)), unpack2x16float(pack2x16float(v.zw)));
}

@compute @workgroup_size(8, 8, 1)
fn transmittance_lut(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(transmittance_out).xy;
    if id.x >= size.x || id.y >= size.y {
        return;
    }
    let atm = atmospheres[params.atmosphere];
    let r_mu = transmittance_lut_r_mu(atm, texel_unit(id.xy, size));
    let optical_depth = ray_optical_depth_to_top(atm, r_mu.x, r_mu.y, params.steps);
    textureStore(transmittance_out, id.xy, 0u, round_f16(vec4f(exp(-optical_depth), 1.0)));
}

// One view direction's contribution to L_2 and F_ms at the point (0, r, 0): the integrand of
// `shaders::atmosphere::multiscattering_dir` with `atmosphere_transmittance` for the sun ray.
struct MsSample {
    l_2: vec3f,
    f_ms: vec3f,
}

fn ms_direction(atm: Atmosphere, r: f32, light_dir: vec3f, ray_dir: vec3f, steps: u32) -> MsSample {
    let mu_view = ray_dir.y;
    let t_max = max_atmosphere_distance(atm, r, mu_view);
    let dt = t_max / f32(max(steps, 1u));
    var optical_depth = vec3f(0.0);
    var l_2 = vec3f(0.0);
    var f_ms = vec3f(0.0);
    var throughput = vec3f(1.0);
    for (var i = 0u; i < steps; i++) {
        let t = dt * (f32(i) + 0.5);
        let h = local_altitude(atm, r, mu_view, t);
        let local_r = atm.bottom_radius + h;
        let local_up = normalize(vec3f(0.0, r, 0.0) + t * ray_dir);
        let scattering = scattering_at(atm, h);
        let extinction = scattering + absorption_at(atm, h);
        let sample_optical_depth = extinction * dt;
        let sample_transmittance = exp(-sample_optical_depth);
        optical_depth += sample_optical_depth;
        let ms_int = (scattering - scattering * sample_transmittance) / max(extinction, MIN_EXTINCTION);
        f_ms += throughput * ms_int;
        let mu_light = dot(light_dir, local_up);
        let to_sun = atmosphere_transmittance(transmittance_luts, params.sampler, params.atmosphere, atm, local_r, mu_light);
        let s = scattering * to_sun * ATM_FRAC_1_4PI;
        let s_int = (s - s * sample_transmittance) / max(extinction, MIN_EXTINCTION);
        l_2 += throughput * s_int;
        throughput *= sample_transmittance;
        if all(throughput < vec3f(0.001)) {
            break;
        }
    }
    if ray_intersects_ground(atm, r, mu_view) {
        let ground_up = normalize(vec3f(0.0, r, 0.0) + t_max * ray_dir);
        let mu_light = dot(light_dir, ground_up);
        let to_sun = atmosphere_transmittance(transmittance_luts, params.sampler, params.atmosphere, atm, atm.bottom_radius, mu_light);
        l_2 += to_sun * exp(-optical_depth) * max(mu_light, 0.0) * atm.ground_albedo * ATM_FRAC_1_PI;
    }
    return MsSample(l_2, f_ms);
}

@compute @workgroup_size(8, 8, 1)
fn multiscattering_lut(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(multiscattering_out).xy;
    if id.x >= size.x || id.y >= size.y {
        return;
    }
    let atm = atmospheres[params.atmosphere];
    let resolution = vec2f(size);
    let r_mu = multiscattering_lut_r_mu(atm, (vec2f(id.xy) + 0.5) / resolution, resolution);
    let r = r_mu.x;
    let mu_sun = r_mu.y;
    let light_dir = vec3f(0.0, mu_sun, -sqrt(max(1.0 - mu_sun * mu_sun, 0.0)));
    var l_2 = vec3f(0.0);
    var f_ms = vec3f(0.0);
    for (var n = 0u; n < params.dirs; n++) {
        let ms = ms_direction(atm, r, light_dir, uv_to_sphere(s2_sequence(n)), params.steps);
        l_2 += ms.l_2;
        f_ms += ms.f_ms;
    }
    let weight = 1.0 / f32(max(params.dirs, 1u));
    l_2 *= weight;
    f_ms *= weight;
    let psi = l_2 / max(vec3f(1.0) - f_ms, vec3f(MIN_ONE_MINUS_F_MS));
    textureStore(multiscattering_out, id.xy, 0u, round_f16(vec4f(psi, 1.0)));
}
