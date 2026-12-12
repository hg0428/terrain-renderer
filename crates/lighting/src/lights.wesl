// Lighting's group 2 in lit passes (decisions 0009 §1, §2 and 0010) and shadow lookups. Mirrored
// in Rust by `lighting::gpu`. Layout version 2: any change to these structs or bindings changes
// `LAYOUT_VERSION` there.
import gpu::{depth_gather, pass_cube_array_sample_level};
import render_core::view::views;
import shaders::surface::{SurfaceSample, LitSample};
import shaders::atmosphere::Atmosphere;
import shaders::pbr::layered::{layered_reflection, layered_emission, layered_indirect, IndirectQuery};
import lighting::atmosphere::atmosphere_transmittance;

const MAX_CASCADES: u32 = 4u;

struct ShadowCascade {
    clip_from_render: mat4x4f, // orthographic, reversed-Z: 1 nearest the light
    rect: vec4f,               // atlas uv offset (xy) and scale (zw)
    texel_size: f32,           // metres per shadow texel
    near: f32,                 // view distances covered (near includes the blend overlap)
    far: f32,
    depth_range: f32,          // metres spanned by clip z 0..1, for converting biases
}

struct LightRecord {
    toward: vec3f,             // unit, toward the light, render axes of this record's view
    angular_radius: f32,       // radians
    illuminance: vec3f,        // lux × linear colour (luminance-1 colour)
    cascade_count: u32,        // 0: no shadows
    flags: u32,                // LIGHT_TRANSMITTED
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    cascades: array<ShadowCascade, 4>,
}

// The illuminance is above the atmosphere: multiply by the view's atmosphere's transmittance at
// each shaded point.
const LIGHT_TRANSMITTED: u32 = 1u;

struct LightingHeader {
    gather_sampler: u32,       // bindless table sampler for depth_gather (nearest, clamp)
    atlas_size: u32,           // texels per side
    record_count: u32,
    view_count: u32,
    filter_sampler: u32,       // bindless table sampler for probes and LUTs (trilinear, clamp)
    probe_mips: u32,           // mips of each probe cube: mip m holds roughness m / (mips − 1)
    _pad0: u32,
    _pad1: u32,
}

struct LightRanges {
    header: LightingHeader,
    ranges: array<vec4u>,      // per view: first record, count, environment slot (NO_ENVIRONMENT), 0
}

const NO_ENVIRONMENT: u32 = 0xffffffffu;
const MAX_ENVIRONMENTS: u32 = 16u;
const NO_PROBE: i32 = -1;

// Distant light around a view (sky, studio, space), in the environment's own axes.
struct EnvironmentSlot {
    env_from_render: array<vec4f, 3>, // rows of the rotation render axes → environment axes
    probe: i32,                // cube of `probes`, or NO_PROBE (SH only)
    intensity: f32,            // multiplies both SH and probe radiance
    _pad0: u32,
    _pad1: u32,
}

struct Environments {
    slots: array<EnvironmentSlot, 16>,
    // Radiance as real spherical harmonics to band 2, rgb in xyz, nits (order: Y00; Y1−1, Y10,
    // Y11; Y2−2, Y2−1, Y20, Y21, Y22). Written by the CPU (uniform and SH sources) or by the probe
    // bake (cube sources).
    sh: array<array<vec4f, 9>, 16>,
    // Per environment, written by the probe bake: x = the brightest resampled channel's f32
    // bits, from which `probe_scale` gives the factor the probe was stored at.
    bake: array<vec4u, 16>,
}

// Mirrors `probe_scale` in `lighting::probe`.
fn probe_scale(max_bits: u32) -> f32 {
    let m = bitcast<f32>(max_bits);
    if max_bits == 0u || (max_bits & 0x7f800000u) == 0x7f800000u { return 1.0; }
    return exp2(clamp(floor(log2(16384.0 / m)), -64.0, 64.0));
}

@group(2) @binding(0) var<storage, read> light_ranges: LightRanges;
@group(2) @binding(1) var<storage, read> light_records: array<LightRecord>;
@group(2) @binding(2) var shadow_atlas: texture_depth_2d;
@group(2) @binding(3) var<storage, read> environments: Environments;
@group(2) @binding(4) var probes: texture_cube_array<f32>;
// Atmospheres (decision 0011): per-atmosphere tables, parameters, each view's place.
struct AtmosphereView {
    up: vec3f,                 // unit, planet centre → camera, render axes
    r: f32,                    // camera distance from the planet centre, m
    h: f32,                    // camera altitude above bottom_radius, m
    atmosphere: u32,           // index into params and table layers, or NO_ATMOSPHERE
    _pad0: u32,
    _pad1: u32,
}

const NO_ATMOSPHERE: u32 = 0xffffffffu;

struct Atmospheres {
    params: array<Atmosphere, 4>,
    views: array<AtmosphereView>,
}

@group(2) @binding(5) var transmittance_luts: texture_2d_array<f32>;
@group(2) @binding(6) var<storage, read> atmospheres: Atmospheres;
@group(2) @binding(7) var multiscattering_luts: texture_2d_array<f32>;

fn light_range(view: u32) -> vec4u {
    if view >= light_ranges.header.view_count { return vec4u(0u, 0u, NO_ENVIRONMENT, 0u); }
    return light_ranges.ranges[view];
}

fn sh_basis(d: vec3f) -> array<f32, 9> {
    return array<f32, 9>(
        0.282094792,
        0.488602512 * d.y, 0.488602512 * d.z, 0.488602512 * d.x,
        1.092548431 * d.x * d.y, 1.092548431 * d.y * d.z, 0.315391565 * (3.0 * d.z * d.z - 1.0),
        1.092548431 * d.x * d.z, 0.546274215 * (d.x * d.x - d.y * d.y));
}

// Cosine-weighted mean radiance over the hemisphere around `n` (irradiance / π), from the SH:
// band l scaled by Â_l / π = 1, 2/3, 1/4 (Ramamoorthi and Hanrahan 2001).
fn environment_irradiance(slot: u32, n_render: vec3f) -> vec3f {
    let e = environments.slots[slot];
    let n = vec3f(dot(e.env_from_render[0].xyz, n_render), dot(e.env_from_render[1].xyz, n_render), dot(e.env_from_render[2].xyz, n_render));
    let y = sh_basis(n);
    let band = array<f32, 9>(1.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.25, 0.25, 0.25, 0.25, 0.25);
    var sum = vec3f(0.0);
    for (var i = 0u; i < 9u; i++) {
        sum += environments.sh[slot][i].xyz * (y[i] * band[i]);
    }
    return max(sum, vec3f(0.0)) * e.intensity;
}

// Radiance arriving from `dir`, blurred as a GGX lobe of OpenPBR `roughness` would see it: the
// prefiltered probe (mip = roughness × (mips − 1)), or, without a probe, the SH (radiance for
// sharp lobes, moving to the cosine-blurred value as roughness grows: an approximation, exact
// for uniform and linear environments).
fn environment_radiance(slot: u32, dir_render: vec3f, roughness: f32) -> vec3f {
    let e = environments.slots[slot];
    let d = vec3f(dot(e.env_from_render[0].xyz, dir_render), dot(e.env_from_render[1].xyz, dir_render), dot(e.env_from_render[2].xyz, dir_render));
    if e.probe != NO_PROBE {
        let lod = saturate(roughness) * f32(light_ranges.header.probe_mips - 1u);
        let unscale = e.intensity / probe_scale(environments.bake[slot].x);
        return pass_cube_array_sample_level(probes, light_ranges.header.filter_sampler, d, u32(e.probe), lod).rgb * unscale;
    }
    let y = sh_basis(d);
    let blur = saturate(roughness * roughness);
    let band = array<f32, 9>(1.0, mix(1.0, 2.0 / 3.0, blur), mix(1.0, 2.0 / 3.0, blur), mix(1.0, 2.0 / 3.0, blur),
        mix(1.0, 0.25, blur), mix(1.0, 0.25, blur), mix(1.0, 0.25, blur), mix(1.0, 0.25, blur), mix(1.0, 0.25, blur));
    var sum = vec3f(0.0);
    for (var i = 0u; i < 9u; i++) {
        sum += environments.sh[slot][i].xyz * (y[i] * band[i]);
    }
    return max(sum, vec3f(0.0)) * e.intensity;
}

// Light from the view's environment, split-sum: each lobe of `layered_indirect` times the
// environment seen through it. Specular lobes whose lookup direction dips under the true
// surface fade out (horizon occlusion, Jimenez et al. 2016): light from below a surface can't
// reach it. No ambient or specular occlusion from nearby geometry yet.
fn environment_surface(s: SurfaceSample, slot: u32, v: vec3f) -> LitSample {
    let q = layered_indirect(s, v);
    let ng = s.geom.geometric_normal;
    var lit = LitSample(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0));
    lit.diffuse = q.diffuse.weight * environment_irradiance(slot, q.diffuse.dir);
    let hs = saturate(1.0 + 1.1 * dot(q.specular.dir, ng));
    let hc = saturate(1.0 + 1.1 * dot(q.coat.dir, ng));
    let he0 = saturate(1.0 + 1.1 * dot(q.env0.dir, ng));
    let he1 = saturate(1.0 + 1.1 * dot(q.env1.dir, ng));
    lit.specular = q.specular.weight * environment_radiance(slot, q.specular.dir, q.specular.roughness) * (hs * hs)
        + q.coat.weight * environment_radiance(slot, q.coat.dir, q.coat.roughness) * (hc * hc)
        + q.env0.weight * environment_radiance(slot, q.env0.dir, q.env0.roughness) * (he0 * he0)
        + q.env1.weight * environment_radiance(slot, q.env1.dir, q.env1.roughness) * (he1 * he1)
        + q.fuzz.weight * environment_irradiance(slot, q.fuzz.dir);
    return lit;
}

// Visibility of a light at a surface point, 0 (shadowed) to 1 (lit). `geometric_normal` is the
// true surface normal (toward the viewer's side); `view_distance` the point's distance along
// the view direction, which picks the cascade.
fn shadow_visibility(record: LightRecord, position: vec3f, geometric_normal: vec3f, view_distance: f32) -> f32 {
    if record.cascade_count == 0u { return 1.0; }
    var i = 0u;
    loop {
        if i >= record.cascade_count { return 1.0; } // beyond the last cascade: unshadowed
        if view_distance < record.cascades[i].far { break; }
        i += 1u;
    }
    let v = shadow_cascade_visibility(record.cascades[i], record.toward, position, geometric_normal);
    // Blend into the next cascade across the overlap, where the next one starts.
    if i + 1u < record.cascade_count {
        let next = record.cascades[i + 1u];
        let t = saturate((view_distance - next.near) / max(record.cascades[i].far - next.near, 1e-6));
        if t > 0.0 {
            return mix(v, shadow_cascade_visibility(next, record.toward, position, geometric_normal), t);
        }
    }
    return v;
}

// One cascade: normal-offset and slope-scaled biases, then a 3×3 bilinear (tent) PCF from four
// gathers over a 4×4 texel block, compared in ALU. Reversed-Z: a receiver is lit when its depth
// is at least the stored caster depth.
fn shadow_cascade_visibility(c: ShadowCascade, toward: vec3f, position: vec3f, n: vec3f) -> f32 {
    let n_dot_l = dot(n, toward);
    let sin_l = sqrt(max(1.0 - n_dot_l * n_dot_l, 0.0));
    // Offset along the normal by about a texel diagonal, more at grazing light.
    let offset = n * (c.texel_size * 1.5 * (1.0 + sin_l));
    let clip = c.clip_from_render * vec4f(position + offset, 1.0);
    let ndc = clip.xyz / clip.w;
    let local = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if any(local < vec2f(0.0)) || any(local > vec2f(1.0)) || ndc.z > 1.0 { return 1.0; }
    // Depth bias: half a texel of slope, in clip-z units (z falls away from the light).
    let tan_l = sin_l / max(n_dot_l, 0.05);
    let receiver = ndc.z + (c.texel_size * 0.5 * min(tan_l, 8.0)) / c.depth_range;

    let size = f32(light_ranges.header.atlas_size);
    let s = (c.rect.xy + local * c.rect.zw) * size - 0.5; // texel space, centres at integers
    let base = floor(s) - 1.0;
    let f = s - floor(s);
    // Per-axis weights of a 3-wide box convolved with bilinear: 1-f, 1, 1, f (sum 3).
    let wx = vec4f(1.0 - f.x, 1.0, 1.0, f.x);
    let wy = vec4f(1.0 - f.y, 1.0, 1.0, f.y);
    // A gather at texel-space point p + 1 reads texels p and p + 1 on each axis; keep both inside
    // this cascade's rectangle (edges then repeat their border texels).
    let lo = c.rect.xy * size + 1.0;
    let hi = (c.rect.xy + c.rect.zw) * size - 1.0;
    var sum = 0.0;
    for (var gy = 0u; gy < 2u; gy++) {
        for (var gx = 0u; gx < 2u; gx++) {
            let p = clamp(base + vec2f(f32(gx * 2u) + 1.0, f32(gy * 2u) + 1.0), lo, hi);
            let d = depth_gather(shadow_atlas, light_ranges.header.gather_sampler, p / size);
            let lit = select(vec4f(0.0), vec4f(1.0), vec4f(receiver) >= d);
            // Gather order: (0,1), (1,1), (1,0), (0,0) within the 2×2 block.
            let x0 = wx[gx * 2u];
            let x1 = wx[gx * 2u + 1u];
            let y0 = wy[gy * 2u];
            let y1 = wy[gy * 2u + 1u];
            sum += dot(lit, vec4f(x0 * y1, x1 * y1, x1 * y0, x0 * y0));
        }
    }
    return sum / 9.0;
}

// Transmittance of the view's atmosphere toward the sun at the shaded point `p` (render space),
// for a light whose illuminance is given above the atmosphere (LIGHT_TRANSMITTED). One LUT tap,
// softened over the light's angular radius where the planet's limb cuts the sun disc (the
// terminator): at the geometric horizon half the disc is visible, an angular radius below it
// none. 1 without an atmosphere, 0 (exactly) past the softening band.
fn sun_transmittance(view: u32, p: vec3f, toward: vec3f, angular_radius: f32) -> vec3f {
    if view >= light_ranges.header.view_count { return vec3f(1.0); }
    let av = atmospheres.views[view];
    if av.atmosphere == NO_ATMOSPHERE || av.atmosphere >= 4u { return vec3f(1.0); }
    let atm = atmospheres.params[av.atmosphere];
    // The point's altitude without cancellation (decision 0011 §3): the camera's place in the
    // atmosphere is exact in f64 on the CPU, and the correction here is small.
    let from_center = av.up * av.r + p;
    let r_p = length(from_center);
    let dr = (2.0 * av.r * dot(av.up, p) + dot(p, p)) / max(r_p + av.r, 1e-6);
    let h_p = max(av.h + dr, 0.0);
    let r_eval = atm.bottom_radius + h_p;
    let up_p = from_center / max(r_p, 1e-6);
    let mu = dot(toward, up_p);
    if angular_radius > 0.0 {
        // The horizon's cosine at r_eval (the limb's dip below the horizontal plane). The disc
        // sets smoothly across +/- angular_radius of it.
        let ratio = min(atm.bottom_radius / max(r_eval, atm.bottom_radius), 1.0);
        let mu_h = -sqrt(max(1.0 - ratio * ratio, 0.0));
        let theta = asin(clamp(mu, -1.0, 1.0));
        let theta_h = asin(clamp(mu_h, -1.0, 1.0));
        let limb = smoothstep(-angular_radius, angular_radius, theta - theta_h);
        if limb <= 0.0 { return vec3f(0.0); }
        // Inside the softening band read the transmittance of the disc's top edge, never below
        // the horizon (where the LUT has no rays).
        let mu_eval = max(mu, mu_h + 1e-5);
        return atmosphere_transmittance(transmittance_luts, light_ranges.header.filter_sampler, av.atmosphere, atm, r_eval, mu_eval) * limb;
    }
    return atmosphere_transmittance(transmittance_luts, light_ranges.header.filter_sampler, av.atmosphere, atm, r_eval, mu);
}

// Outgoing radiance toward the viewer from the view's environment and every light of `view`
// (nits, before pre-exposure),
// diffuse and specular apart (decision 0008). `v` is the unit direction from the point toward
// the camera.
//
// A light's angular radius floors the GGX roughness at sqrt(angular radius): a disk light's
// highlight is never sharper than the disk itself, so mirror surfaces don't alias to single
// pixels. (A representative-point treatment would also move the highlight's centre; at the
// Sun's 4.65 mrad it is the size, not the position, that matters.)
fn light_surface(s: SurfaceSample, view: u32, v: vec3f) -> LitSample {
    return light_surface_with_receiver(s, view, v, s.geom.geometric_normal);
}

// A smooth reconstructed surface can be rasterized by a much coarser plane.
// Use that plane only for the shadow atlas offset and slope bias. Clipping
// direct light against its normal makes the terminator jump per triangle.
fn light_surface_with_receiver(s: SurfaceSample, view: u32, v: vec3f, receiver: vec3f) -> LitSample {
    var lit = LitSample(vec3f(0.0), vec3f(0.0), layered_emission(s, v), vec3f(0.0));
    let range = light_range(view);
    if range.z != NO_ENVIRONMENT && range.z < MAX_ENVIRONMENTS {
        let env = environment_surface(s, range.z, v);
        lit.diffuse += env.diffuse;
        lit.specular += env.specular;
    }
    let view_distance = -(views[view].view_from_render * vec4f(s.geom.position, 1.0)).z;
    for (var i = range.x; i < range.x + range.y; i++) {
        let record = light_records[i];
        let l = record.toward;
        // Nothing reaches a surface from behind its true geometry.
        if dot(s.geom.geometric_normal, l) <= 0.0 { continue; }
        let visibility = shadow_visibility(record, s.geom.position, receiver, view_distance);
        if visibility <= 0.0 { continue; }
        var e = record.illuminance * visibility;
        if (record.flags & LIGHT_TRANSMITTED) != 0u {
            // The illuminance is the body's own, above the atmosphere: what reaches this point
            // is attenuated (and reddened) by the air along the direction to the light.
            e = e * sun_transmittance(view, s.geom.position, l, record.angular_radius);
            if all(e <= vec3f(0.0)) { continue; }
        }
        var sl = s;
        let floor_roughness = sqrt(record.angular_radius);
        sl.base.specular_roughness = max(sl.base.specular_roughness, floor_roughness);
        sl.coat.roughness = max(sl.coat.roughness, floor_roughness);
        sl.env0.roughness = max(sl.env0.roughness, floor_roughness);
        sl.env1.roughness = max(sl.env1.roughness, floor_roughness);
        let r = layered_reflection(sl, l, v);
        lit.diffuse += r.diffuse * e;
        lit.specular += r.specular * e;
    }
    return lit;
}
