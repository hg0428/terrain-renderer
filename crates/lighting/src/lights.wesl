// Lighting's group 2 in lit passes (decisions 0009 §1, §2 and 0010) and shadow lookups. Mirrored
// in Rust by `lighting::gpu`. Layout version 2: any change to these structs or bindings changes
// `LAYOUT_VERSION` there.
import gpu::{depth_gather, pass_cube_array_sample_level};
import render_core::view::views;
import shaders::surface::{SurfaceSample, LitSample, EnvLayer, ENV_SNOW};
import shaders::atmosphere::Atmosphere;
import shaders::pbr::layered::{layered_reflection, layered_emission, layered_indirect, IndirectQuery};
import lighting::atmosphere::{atmosphere_transmittance, irradiance_tap, IRRADIANCE_COLUMNS, IRRADIANCE_STRIDE};
import lighting::vsm::{
    VsmParams, VsmClip, VsmLevel, VSM_PAGE, VSM_WINDOW, VSM_ALLOCATED, VSM_RENDERED, VSM_PHYSICAL,
    VSM_NO_CLIPMAP, VSM_FILTER_REACH, vsm_light, vsm_level_f, vsm_texel, vsm_entry, vsm_physical_origin, vsm_depth_z, vsm_bias_word,
};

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
    vsm: u32,                  // its virtual shadow map clipmap, or VSM_NO_CLIPMAP (cascades)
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
    hidden_terms: u32,         // LIGHT_TERM_* bits left out of surface lighting, for component captures
    _pad1: u32,
}

struct LightRanges {
    header: LightingHeader,
    ranges: array<vec4u>,      // per view: first record, count, environment slot (NO_ENVIRONMENT), 0
}

const NO_ENVIRONMENT: u32 = 0xffffffffu;

// Surface lighting terms, mirrored by `lighting::light_terms`. A capture can leave any of them out
// so each one's contribution is measured on its own; all are kept by default.
const LIGHT_TERM_DIRECT_DIFFUSE: u32 = 1u;
const LIGHT_TERM_DIRECT_SPECULAR: u32 = 2u;
const LIGHT_TERM_SKY_DIFFUSE: u32 = 4u;
const LIGHT_TERM_SKY_SPECULAR: u32 = 8u;
const LIGHT_TERM_TERRAIN_FILL: u32 = 16u;

fn light_term_kept(term: u32) -> f32 {
    return select(1.0, 0.0, (light_ranges.header.hidden_terms & term) != 0u);
}
const MAX_ENVIRONMENTS: u32 = 16u;
const NO_PROBE: i32 = -1;

// Distant light around a view (sky, studio, space), in the environment's own axes.
struct EnvironmentSlot {
    env_from_render: array<vec4f, 3>, // rows of the rotation render axes → environment axes
    probe: i32,                // cube of `probes`, or NO_PROBE (SH only)
    intensity: f32,            // multiplies SH, probe and irradiance table
    irradiance_table: u32,     // 1: diffuse light reads `Environments::irradiance`, not the SH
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
    // Cosine-weighted mean radiance (irradiance / π), nits, over normals: see
    // `lighting::atmosphere::irradiance_tap`. Written by `sky` for `Atmosphere` sources, whose
    // bright horizon band-2 SH can't hold: from the SH an upward surface got 9% too much (13% in red).
    irradiance: array<array<vec4f, IRRADIANCE_STRIDE>, 16>,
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
// Virtual shadow maps (`lighting::vsm`): parameters, page tables, the physical page pool.
@group(2) @binding(8) var<storage, read> vsm_params: VsmParams;
@group(2) @binding(9) var<storage, read> vsm_table: array<vec4u>;
@group(2) @binding(10) var vsm_pool: texture_depth_2d;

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

// Cosine-weighted mean radiance over the hemisphere around `n` (irradiance / π): from the
// irradiance table where the slot has one, else from the SH, band l scaled by Â_l / π = 1, 2/3,
// 1/4 (Ramamoorthi and Hanrahan 2001).
fn environment_irradiance(slot: u32, n_render: vec3f) -> vec3f {
    let e = environments.slots[slot];
    if e.irradiance_table != 0u {
        let t = irradiance_tap(environments.irradiance[slot][0].xyz, environments.irradiance[slot][1].xyz, n_render);
        let low = 2u + t.rows.x * IRRADIANCE_COLUMNS;
        let high = 2u + t.rows.y * IRRADIANCE_COLUMNS;
        let near = mix(environments.irradiance[slot][low + t.columns.x].xyz, environments.irradiance[slot][low + t.columns.y].xyz, t.weights.y);
        let far = mix(environments.irradiance[slot][high + t.columns.x].xyz, environments.irradiance[slot][high + t.columns.y].xyz, t.weights.y);
        return mix(near, far, t.weights.x) * e.intensity;
    }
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
    return environment_surface_occluded(s, slot, v, 1.0, s.geom.geometric_normal, 1.0, 1.0, vec3f(0.0));
}

// Surrounding geometry that hides part of the sky still sends light: it reflects the sun and the
// sky it sees. The environment's irradiance already holds open ground below the horizon, so this
// fills only the occluded fraction `1 - sky_vis` that the caller removed from it. The occluding
// enclosure lies toward the centroid of the hidden sky, `up - sky_vis * bent` (cosine-weighted
// centroids of the visible and hidden parts sum to `up`). A slope rising from the receiver at
// angle α is seen at elevation α, so the occluder is taken to face back at that inclination. It
// shares the fill albedo, is fully sunlit, and sees the same fraction of sky; light exchanged
// within the enclosure adds the series 1 / (1 - albedo * enclosure). Driven strictly by macro
// `sky_vis` (never micro-crevice cavity) so tight cracks do not falsely inject sunlit bounce.
// An interim stand-in for the indirect-light method (foundations §6), measured against the path
// tracer in the capture log.
struct EnclosureFill {
    up: vec3f,
    albedo: vec3f,
    enabled: bool,
}

fn enclosure_fill_none() -> EnclosureFill {
    return EnclosureFill(vec3f(0.0, 0.0, 1.0), vec3f(0.0), false);
}

fn enclosure_fill_irradiance(fill: EnclosureFill, slot: u32, sky_vis: f32, bent: vec3f, sun: vec3f, l: vec3f) -> vec3f {
    let enclosure = 1.0 - saturate(sky_vis);
    if !fill.enabled || enclosure <= 0.0 {
        return vec3f(0.0);
    }
    let up = normalize(fill.up);
    var occluder = up;
    let hidden = up - saturate(sky_vis) * bent;
    let rise = dot(hidden, up);
    let across = hidden - up * rise;
    if dot(across, across) > 1e-8 && rise > 0.0 {
        let dir = normalize(hidden);
        let sin_a = saturate(dot(dir, up));
        let cos_a = sqrt(max(1.0 - sin_a * sin_a, 0.0));
        occluder = up * cos_a - normalize(across) * sin_a;
    }
    // `environment_irradiance` is irradiance / π; the occluder sees the sky it does not hide.
    let sky = 3.14159265 * environment_irradiance(slot, occluder) * saturate(sky_vis);
    let horizontal = sun * max(dot(occluder, l), 0.0) + sky;
    let albedo = clamp(fill.albedo, vec3f(0.0), vec3f(0.999));
    return horizontal * albedo * enclosure / (vec3f(1.0) - albedo * enclosure);
}

// Compatibility shim removed at Barrier B
struct TerrainFill {
    up: vec3f,
    albedo: vec3f,
    enabled: bool,
}

// Compatibility shim removed at Barrier B
fn terrain_fill_none() -> TerrainFill {
    let f = enclosure_fill_none();
    return TerrainFill(f.up, f.albedo, f.enabled);
}

// Compatibility shim removed at Barrier B
fn terrain_fill_irradiance(fill: TerrainFill, slot: u32, sky_vis: f32, bent: vec3f, sun: vec3f, l: vec3f) -> vec3f {
    return enclosure_fill_irradiance(EnclosureFill(fill.up, fill.albedo, fill.enabled), slot, sky_vis, bent, sun, l);
}

// Multi-bounce ambient occlusion (Jimenez et al. 2016 / OpenPBR): preserves chromatic saturation
// inside micro-crevices and screen-space cavities instead of crushing indirect light to grey.
fn multi_bounce_ao(ao: f32, albedo: vec3f) -> vec3f {
    let x = saturate(ao);
    let a = 2.0404 * albedo - 0.3324;
    let b = -4.7951 * albedo + 0.6417;
    let c = 2.7552 * albedo + 0.6903;
    return clamp(max(vec3f(x), ((x * a + b) * x + c) * x), vec3f(0.0), vec3f(1.0));
}

// One diffuse lookup represents the whole layer stack. Approximate the
// fraction returned by the snow with the nonabsorbing slab limit. Thin
// deposits retain the substrate direction and deep snow uses its own normal.
fn snow_sky_direction(below: vec3f, layer: EnvLayer) -> vec3f {
    if layer.kind != ENV_SNOW || layer.coverage <= 0.0 || dot(layer.normal, layer.normal) <= 1e-12 {
        return below;
    }
    let tau = layer.thickness * layer.scattering;
    let volume = select(layer.normal, layer.volume_normal, dot(layer.volume_normal, layer.volume_normal) > 1e-12);
    let dir = mix(below, normalize(volume), layer.coverage * (1.0 - 1.0 / (1.0 + tau)));
    if dot(dir, dir) <= 1e-12 { return below; }
    return normalize(dir);
}

// Fade perturbations at each light's geometric horizon. Applying this to the
// shared sample would flatten skylit grain across the entire shaded slope.
fn snow_direct_layer(layer: EnvLayer, ng: vec3f, l: vec3f, v: vec3f) -> EnvLayer {
    if layer.kind != ENV_SNOW || layer.coverage <= 0.0 || dot(layer.normal, layer.normal) <= 1e-12 {
        return layer;
    }
    var result = layer;
    let n = mix(ng, layer.normal, smoothstep(0.0, 0.12, dot(ng, l)));
    result.normal = normalize(n + v * max(0.0, 1e-4 - dot(n, v)));
    if dot(layer.volume_normal, layer.volume_normal) > 1e-12 {
        let nv = mix(ng, layer.volume_normal, smoothstep(0.0, 0.12, dot(ng, l)));
        result.volume_normal = normalize(nv + v * max(0.0, 1e-4 - dot(nv, v)));
    }
    return result;
}

// Environment lighting modulated by preintegrated macro hemisphere sky visibility
// (`sky_vis` in [0, 1]), directional bent normal (`bent_normal`, unit direction in render space
// toward open sky), material micro-crevice visibility (`micro_cavity` in [0, 1]), and
// screen-space indirect occlusion (`indirect_ao` in [0, 1]).
fn environment_surface_occluded(
    s: SurfaceSample,
    slot: u32,
    v: vec3f,
    sky_vis: f32,
    bent_normal: vec3f,
    micro_cavity: f32,
    indirect_ao: f32,
    fill_irradiance: vec3f,
) -> LitSample {
    let q = layered_indirect(s, v);
    let ng = s.geom.geometric_normal;
    var lit = LitSample(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0));
    let macro_vis = saturate(sky_vis);
    let ao_indirect = saturate(micro_cavity * indirect_ao);
    let ao_diff = multi_bounce_ao(ao_indirect, s.base.color);
    let ao_spec = select(0.0, saturate(pow(ao_indirect, 1.35)), ao_indirect > 0.0);
    // Keep snow micro-relief legible inside sky-lit shadows by moderating bent-normal blend.
    let bent_blend = saturate((1.0 - macro_vis) * 1.3) * 0.45;
    let lower = snow_sky_direction(q.diffuse.dir, s.env0);
    let upper = snow_sky_direction(lower, s.env1);
    let diff_dir = normalize(mix(upper, bent_normal, bent_blend));
    let spec_vis = mix(0.18, 1.0, macro_vis) * ao_spec;
    // `fill_irradiance` is in lux; the diffuse weight multiplies irradiance / π.
    let diffuse_in = environment_irradiance(slot, diff_dir) * macro_vis * light_term_kept(LIGHT_TERM_SKY_DIFFUSE)
        + fill_irradiance * 0.318309886 * light_term_kept(LIGHT_TERM_TERRAIN_FILL);
    lit.diffuse = q.diffuse.weight * diffuse_in * ao_diff;
    let hs = saturate(1.0 + 1.1 * dot(q.specular.dir, ng));
    let hc = saturate(1.0 + 1.1 * dot(q.coat.dir, ng));
    let he0 = saturate(1.0 + 1.1 * dot(q.env0.dir, ng));
    let he1 = saturate(1.0 + 1.1 * dot(q.env1.dir, ng));
    lit.specular = (q.specular.weight * environment_radiance(slot, q.specular.dir, q.specular.roughness) * (hs * hs)
        + q.coat.weight * environment_radiance(slot, q.coat.dir, q.coat.roughness) * (hc * hc)
        + q.env0.weight * environment_radiance(slot, q.env0.dir, q.env0.roughness) * (he0 * he0)
        + q.env1.weight * environment_radiance(slot, q.env1.dir, q.env1.roughness) * (he1 * he1)) * spec_vis
        + q.fuzz.weight * environment_irradiance(slot, diff_dir) * macro_vis * ao_diff;
    lit.specular *= light_term_kept(LIGHT_TERM_SKY_SPECULAR);
    return lit;
}

// Shared cascade selection and overlap for surface and volume samples.
// A medium has no receiver plane. Its visibility is integrated along the ray.
fn shadow_visibility(record: LightRecord, position: vec3f, geometric_normal: vec3f, view_distance: f32, volume: bool) -> f32 {
    return shadow_visibility_with_blocker(record, position, geometric_normal, view_distance, volume, 0.0).x;
}

// Returns vec2f(visibility, blocker_distance_m). `blocker_distance_m` is 1e9 when unoccluded.
fn shadow_visibility_with_blocker(
    record: LightRecord,
    position: vec3f,
    geometric_normal: vec3f,
    view_distance: f32,
    volume: bool,
    rotation: f32,
) -> vec2f {
    if record.vsm != VSM_NO_CLIPMAP {
        if volume { return vec2f(vsm_volume_visibility(record.vsm, position), 1e9); }
        return vec2f(vsm_visibility(record.vsm, position, geometric_normal, record.angular_radius, rotation), 1e9);
    }
    if record.cascade_count == 0u { return vec2f(1.0, 1e9); }
    var i = 0u;
    loop {
        if i >= record.cascade_count { return vec2f(1.0, 1e9); } // beyond the last cascade: unshadowed
        if view_distance < record.cascades[i].far { break; }
        i += 1u;
    }
    let v = shadow_cascade_visibility(record.cascades[i], record.toward, position, geometric_normal, record.angular_radius, volume, rotation);
    // Blend into the next cascade across the overlap, where the next one starts.
    if i + 1u < record.cascade_count {
        let next = record.cascades[i + 1u];
        let t = saturate((view_distance - next.near) / max(record.cascades[i].far - next.near, 1e-6));
        if t > 0.0 {
            let v1 = shadow_cascade_visibility(next, record.toward, position, geometric_normal, record.angular_radius, volume, rotation);
            return vec2f(mix(v.x, v1.x, t), min(v.y, v1.y));
        }
    }
    return v;
}

// A gather centre is the common corner of four texels in atlas space.
// Return signed blocker separation in texels along the light. Positive
// values occlude. Clamp within the cascade before computing tap offsets.
fn shadow_gaps(p: vec2f, uv: vec2f, depth: f32, depth_scale: f32, slope: vec2f) -> vec4f {
    let taps = depth_gather(shadow_atlas, light_ranges.header.gather_sampler,
        p / f32(light_ranges.header.atlas_size));
    let dx = p.x - uv.x + vec4f(-0.5, 0.5, 0.5, -0.5);
    let dy = p.y - uv.y + vec4f(0.5, 0.5, -0.5, -0.5);
    return (taps - depth) * depth_scale - dx * slope.x - dy * slope.y;
}

// Filter a circular source on an orthographic shadow map using a 2-stage isotropic
// golden-angle Vogel disk (12-tap blocker search + 24-tap Gaussian-weighted bilinear PCF).
// Returns vec2f(visibility, blocker_distance_m).
fn shadow_cascade_visibility(c: ShadowCascade, toward: vec3f, position: vec3f, n: vec3f, angle: f32, volume: bool, rotation: f32) -> vec2f {
    let size = f32(light_ranges.header.atlas_size);
    let extent = c.rect.zw * size;
    let origin = c.rect.xy * size;
    let lo = origin + 1.0;
    let hi = origin + extent - 1.0;
    let cosine = dot(n, toward);
    let grazing = sqrt(saturate(1.0 - cosine * cosine));
    let offset = select(n * (c.texel_size * (0.45 + 0.75 * grazing)), vec3f(0.0), volume);
    let clip = c.clip_from_render * vec4f(position + offset, 1.0);
    let ndc = clip.xyz / clip.w;
    let local = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if any(local < vec2f(0.0)) || any(local > vec2f(1.0)) || ndc.z > 1.0 { return vec2f(1.0, 1e9); }
    let uv = origin + local * extent;
    let base = floor(uv - 0.5);
    if volume {
        // Bilinear percentage-closer filtering, in gather order. Clamp
        // the lookup and interpolation together at the cascade border.
        let q = clamp(base + 1.0, lo, hi);
        let f = saturate(uv - q + 0.5);
        let taps = depth_gather(shadow_atlas, light_ranges.header.gather_sampler, q / size);
        let lit = select(vec4f(0.0), vec4f(1.0), vec4f(ndc.z) >= taps);
        return vec2f(mix(mix(lit.w, lit.z, f.x), mix(lit.x, lit.y, f.x), f.y), 1e9);
    }

    // Clamp receiver-plane slope so coarse grazing facets never explode into spikes,
    // while preserving enough slope range (~3.5) for curved sunlit spheres near their limb.
    let projected = (c.clip_from_render * vec4f(n, 0.0)).xy * extent * (0.5 * c.texel_size);
    let raw_slope = vec2f(-projected.x, projected.y) / max(cosine, 0.22);
    let slope_len = length(raw_slope);
    let slope = select(raw_slope, raw_slope * (3.5 / slope_len), slope_len > 3.5);
    let scale = c.depth_range / c.texel_size;
    let depth = ndc.z + 0.38 / scale;

    // Tight crisp physical penumbra range in texels.
    let max_penumbra = clamp(0.48 / max(c.texel_size, 0.04), 3.2, 5.5);
    let search_r = max_penumbra + 0.5;

    // Stage 1: 8-tap isotropic Vogel-disk blocker search over search_r.
    const GOLDEN_ANGLE: f32 = 2.39996323;
    var blocker_sum = 0.0;
    var blocker_weight = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let r = sqrt((f32(i) + 0.5) / 8.0) * search_r;
        let theta = f32(i) * GOLDEN_ANGLE + rotation;
        let sample_uv = clamp(uv + vec2f(cos(theta), sin(theta)) * r, lo, hi);
        let q = clamp(floor(sample_uv - 0.5) + 1.0, lo, hi);
        let gap = shadow_gaps(q, uv, depth, scale, slope);
        let occ = smoothstep(vec4f(0.0), vec4f(0.35), gap);
        blocker_sum += dot(occ, max(gap, vec4f(0.0)));
        blocker_weight += dot(occ, vec4f(1.0));
    }
    if blocker_weight <= 1e-4 {
        return vec2f(1.0, 1e9);
    }

    // Physical penumbra radius from blocker separation and light angular radius.
    let avg_gap = blocker_sum / blocker_weight;
    let blocker_dist_m = avg_gap * c.texel_size;
    let phys_penumbra = tan(angle) * avg_gap * 1.8;
    let min_penumbra = clamp(0.14 / max(c.texel_size, 0.05), 1.3, 2.5);
    let penumbra = clamp(max(min_penumbra, phys_penumbra), min_penumbra, max_penumbra);

    // Stage 2: 16-tap Gaussian-weighted Vogel-disk bilinear PCF (64 texels, monotone).
    var vis_sum = 0.0;
    var w_sum = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let u = (f32(i) + 0.5) / 16.0;
        let r = sqrt(u) * penumbra;
        let theta = f32(i) * GOLDEN_ANGLE + 0.37 + rotation;
        let sample_uv = clamp(uv + vec2f(cos(theta), sin(theta)) * r, lo, hi);
        let q = clamp(floor(sample_uv - 0.5) + 1.0, lo, hi);
        let f = saturate(sample_uv - q + 0.5);
        let gap = shadow_gaps(q, uv, depth, scale, slope);
        let lit = 1.0 - smoothstep(vec4f(0.0), vec4f(0.35), gap);
        let bil = mix(mix(lit.w, lit.z, f.x), mix(lit.x, lit.y, f.x), f.y);
        let w = exp(-2.6 * u);
        vis_sum += bil * w;
        w_sum += w;
    }
    return vec2f(vis_sum / w_sum, blocker_dist_m);
}

// ---- Virtual shadow maps ----
// A lookup reads one texel's stored depth through the page table, so a filter footprint may
// cross page edges freely (neighbouring pages are unrelated places in the pool).

// A level's page at window page `page`: x, y its first texel in the pool, z its depth base
// (f32 bits), w 1 when the page is resident (allocated and drawn), else 0.
fn vsm_page_at(ci: u32, c: VsmClip, level: u32, page: vec2i) -> vec4u {
    if any(page < vec2i(0)) || any(page >= vec2i(VSM_WINDOW)) { return vec4u(0u); }
    let world = vsm_params.clipmaps[ci].levels[level].origin + page;
    let e = vsm_table[vsm_entry(c, level, world)];
    if any(vec2i(bitcast<i32>(e.x), bitcast<i32>(e.y)) != world) || (e.z & (VSM_ALLOCATED | VSM_RENDERED)) != (VSM_ALLOCATED | VSM_RENDERED) {
        return vec4u(0u);
    }
    return vec4u(vsm_physical_origin(vsm_params.header, e.z & VSM_PHYSICAL), e.w, 1u);
}

// The level bias allocation set this frame (`vsm_bias_word`).
fn vsm_level_bias() -> f32 {
    let w = vsm_bias_word(vsm_params.header);
    return bitcast<f32>(vsm_table[w / 4u][w % 4u]);
}

// Light-space z standing for "no caster" where a texel isn't resident: below every receiver,
// so a missing page never reads as shadow (its lookup is then discarded by the resident flag).
const VSM_NOTHING: f32 = -3.0e38;

// The last page a lookup's taps read (they nearly all fall in one): `page` and its
// `vsm_page_at` result.
struct VsmPageCache {
    page: vec2i,
    at: vec4u,
}

fn vsm_page_cache() -> VsmPageCache {
    return VsmPageCache(vec2i(-1, -1), vec4u(0u));
}

fn vsm_cached_page(cache: ptr<function, VsmPageCache>, ci: u32, c: VsmClip, level: u32, page: vec2i) -> vec4u {
    if any(page != (*cache).page) {
        (*cache).page = page;
        (*cache).at = vsm_page_at(ci, c, level, page);
    }
    return (*cache).at;
}

// Light-space z (metres from the camera) of the nearest caster at window texel `texel` of a
// level, and whether the texel is resident. An empty texel reads as far below every receiver.
fn vsm_texel_z(cache: ptr<function, VsmPageCache>, ci: u32, c: VsmClip, lv: VsmLevel, level: u32, texel: vec2i) -> vec2f {
    let page = texel >> vec2u(7u); // floor division by VSM_PAGE
    let pg = vsm_cached_page(cache, ci, c, level, page);
    if pg.w == 0u { return vec2f(VSM_NOTHING, 0.0); }
    let depth = textureLoad(vsm_pool, pg.xy + vec2u(texel - page * i32(VSM_PAGE)), 0);
    return vec2f(vsm_depth_z(lv, depth, bitcast<i32>(pg.z)), 1.0);
}

// Receiver plane in light space: dz per metre of light x and y, from the flat surface normal
// (the plane the rasterized casters lie in). Grazing slopes are capped.
fn vsm_slope(c: VsmClip, n: vec3f) -> vec2f {
    let nl = vsm_light(c, n);
    let s = -nl.xy / max(nl.z, 0.08);
    let len = length(s);
    return select(s, s * (12.0 / len), len > 12.0);
}

// Bilinear percentage-closer visibility at window texel coordinate `t` of a level. `z0` is the
// receiver's light z at `t0` (the receiver's own texel coordinate); each texel compares against
// the receiver plane extended to its centre. y: 1 when every texel was resident. The four
// texels share one page lookup unless they straddle a page edge.
fn vsm_bilinear(cache: ptr<function, VsmPageCache>, ci: u32, c: VsmClip, lv: VsmLevel, level: u32, t: vec2f, t0: vec2f, z0: f32, slope_texel: vec2f, bias: f32) -> vec2f {
    let q = t - 0.5;
    let b = vec2i(floor(q));
    let f = q - floor(q);
    var lit = vec4f(0.0);
    var ok = 1.0;
    let page = b >> vec2u(7u);
    let within = b - page * i32(VSM_PAGE);
    let one_page = all(within < vec2i(i32(VSM_PAGE) - 1));
    let pg = vsm_cached_page(cache, ci, c, level, page);
    for (var k = 0u; k < 4u; k++) {
        let o = vec2i(i32(k & 1u), i32(k >> 1u));
        let texel = b + o;
        var occ: vec2f;
        if one_page {
            if pg.w == 0u {
                occ = vec2f(VSM_NOTHING, 0.0);
            } else {
                let depth = textureLoad(vsm_pool, pg.xy + vec2u(within + o), 0);
                occ = vec2f(vsm_depth_z(lv, depth, bitcast<i32>(pg.z)), 1.0);
            }
        } else {
            occ = vsm_texel_z(cache, ci, c, lv, level, texel);
        }
        let z_receiver = z0 + dot(vec2f(texel) + 0.5 - t0, slope_texel);
        ok = min(ok, occ.y);
        lit[k] = select(1.0, 0.0, occ.x - z_receiver > bias);
    }
    return vec2f(mix(mix(lit.x, lit.y, f.x), mix(lit.z, lit.w, f.x), f.y), ok);
}

// Vogel discs of the shadow lookups (golden-angle spiral, unit radius), rotated per pixel.
const VSM_BLOCKER_TAPS = array<vec2f, 8>(
    vec2f(0.2500000, 0.0000000),
    vec2f(-0.3192901, 0.2924959),
    vec2f(0.0488725, -0.5568765),
    vec2f(0.4024445, 0.5249176),
    vec2f(-0.7385351, -0.1306365),
    vec2f(0.6996049, -0.4450314),
    vec2f(-0.2340042, 0.8704838),
    vec2f(-0.4462713, -0.8592682),
);
const VSM_FILTER_TAPS = array<vec2f, 12>(
    vec2f(0.1903105, 0.0738144),
    vec2f(-0.3294187, 0.1283873),
    vec2f(0.2016259, -0.4094879),
    vec2f(0.1513717, 0.5184142),
    vec2f(-0.5236326, -0.3175042),
    vec2f(0.6639677, -0.1322128),
    vec2f(-0.4351509, 0.5935574),
    vec2f(-0.0860149, -0.7858762),
    vec2f(0.6326556, 0.5550497),
    vec2f(-0.8895513, 0.0191101),
    vec2f(0.6760153, -0.6465318),
    vec2f(-0.0646201, 0.9768099),
);
// exp(-2 r²) per filter tap, normalized to sum to one.
const VSM_FILTER_WEIGHTS = array<f32, 12>(0.1775466, 0.1502899, 0.1272177, 0.1076875, 0.0911555, 0.0771614, 0.0653157, 0.0552886, 0.0468008, 0.0396160, 0.0335342, 0.0283861);

fn vsm_rotate(v: vec2f, cs: vec2f) -> vec2f {
    return vec2f(v.x * cs.x - v.y * cs.y, v.x * cs.y + v.y * cs.x);
}

// Mean blocker height above the receiver plane (metres) around the receiver at a level, from 8
// taps within `radius` texels; x: summed height, y: blocking taps, z: 1 when resident.
fn vsm_blockers(ci: u32, c: VsmClip, level: u32, lp: vec3f, slope: vec2f, radius: f32, rotation: f32) -> vec3f {
    let lv = vsm_params.clipmaps[ci].levels[level];
    let t0 = vsm_texel(lv, lp.xy);
    let slope_texel = slope * lv.texel;
    let bias = lv.texel * (0.5 + 0.5 * length(slope));
    var sum = 0.0;
    var count = 0.0;
    var ok = 1.0;
    var cache = vsm_page_cache();
    let cs = vec2f(cos(rotation), sin(rotation));
    for (var i = 0u; i < 8u; i++) {
        let texel = vec2i(floor(t0 + vsm_rotate(VSM_BLOCKER_TAPS[i], cs) * radius));
        let occ = vsm_texel_z(&cache, ci, c, lv, level, texel);
        ok = min(ok, occ.y);
        let gap = occ.x - (lp.z + dot(vec2f(texel) + 0.5 - t0, slope_texel));
        if gap > bias {
            sum += gap;
            count += 1.0;
        }
    }
    return vec3f(sum, count, ok);
}

// Filtered visibility at one level: a 12-tap Vogel disc of bilinear lookups over `radius_m`.
fn vsm_filter_level(ci: u32, c: VsmClip, level: u32, lp: vec3f, slope: vec2f, radius_m: f32, rotation: f32) -> vec2f {
    let lv = vsm_params.clipmaps[ci].levels[level];
    let t0 = vsm_texel(lv, lp.xy);
    let slope_texel = slope * lv.texel;
    let radius = clamp(radius_m / lv.texel, 0.75, VSM_FILTER_REACH - 1.0);
    let bias = lv.texel * (0.5 + 0.5 * length(slope));
    var sum = 0.0;
    var ok = 1.0;
    var cache = vsm_page_cache();
    let cs = vec2f(cos(rotation), sin(rotation));
    for (var i = 0u; i < 12u; i++) {
        let v = vsm_bilinear(&cache, ci, c, lv, level, t0 + vsm_rotate(VSM_FILTER_TAPS[i], cs) * radius, t0, lp.z, slope_texel, bias);
        ok = min(ok, v.y);
        sum += v.x * VSM_FILTER_WEIGHTS[i];
    }
    return vec2f(sum, ok);
}

// Visibility of a directional light's disc from a surface point (render space, flat surface
// normal `n`) through clipmap `ci`. Penumbrae follow the blocker distance and the disc's
// angular radius; the level follows the pixel's footprint and the penumbra, blended
// continuously between two levels so no edge appears where the choice changes.
fn vsm_visibility(ci: u32, p: vec3f, n: vec3f, angular_radius: f32, rotation: f32) -> f32 {
    if ci >= vsm_params.header.clipmap_count { return 1.0; }
    let c = vsm_params.clipmaps[ci].clip;
    if c.level_count == 0u { return 1.0; }
    let lp = vsm_light(c, p);
    let slope = vsm_slope(c, n);
    let top = f32(c.level_count - 1u);
    let lf = clamp(vsm_level_f(c, length(p)) + vsm_level_bias(), 0.0, top);
    let l0 = u32(lf);
    // Blockers at the pixel's level; where it finds none (or isn't resident), three levels
    // coarser, to find distant casters' wide penumbrae.
    var b = vsm_blockers(ci, c, l0, lp, slope, 4.0, rotation);
    if b.z < 1.0 || b.y == 0.0 {
        let bc = vsm_blockers(ci, c, min(l0 + 3u, c.level_count - 1u), lp, slope, 4.0, rotation);
        if bc.y == 0.0 && bc.z > 0.0 { return 1.0; }
        b = vec3f(bc.x, bc.y, b.z);
    }
    let blocker_m = select(0.0, b.x / max(b.y, 1.0), b.y > 0.0);
    // Penumbra radius on the receiver, and the level whose texels hold it in a few texels.
    let penumbra_m = blocker_m * tan(angular_radius);
    let finest = vsm_params.clipmaps[ci].levels[0].texel;
    // Umbra: every blocker tap within 4 texels of the pixel's level is blocked and the filter
    // would reach at most 2 of them, so it would find nothing lit either.
    if b.y == 8.0 && b.z > 0.0 && penumbra_m <= 2.0 * finest * exp2(f32(l0)) { return 0.0; }
    let want = clamp(max(lf, log2(max(penumbra_m / (3.0 * finest), 1e-30))), 0.0, top);
    let la = u32(want);
    let lb = min(la + 1u, c.level_count - 1u);
    // The next level fades in over the top quarter of each level's band: continuous, and one
    // level's lookups for most pixels.
    let t = smoothstep(0.75, 1.0, want - f32(la));
    // A level that isn't resident (pool full, or not drawn yet) hands over to the next coarser.
    var va = vec2f(1.0, 0.0);
    var l = la;
    loop {
        va = vsm_filter_level(ci, c, l, lp, slope, penumbra_m, rotation);
        if va.y > 0.0 || l + 1u >= c.level_count { break; }
        l += 1u;
    }
    if t <= 0.001 || lb == la { return va.x; }
    let vb = vsm_filter_level(ci, c, max(lb, l), lp, slope, penumbra_m, rotation);
    if vb.y <= 0.0 { return va.x; }
    return mix(va.x, vb.x, t);
}

// Visibility of a light from a point in a medium (no receiver plane): one bilinear lookup at
// the finest resident level for the point's distance. 1 where no level is resident.
fn vsm_volume_visibility(ci: u32, p: vec3f) -> f32 {
    if ci >= vsm_params.header.clipmap_count { return 1.0; }
    let c = vsm_params.clipmaps[ci].clip;
    if c.level_count == 0u { return 1.0; }
    let lp = vsm_light(c, p);
    var l = u32(clamp(vsm_level_f(c, length(p)) + vsm_level_bias(), 0.0, f32(c.level_count - 1u)));
    loop {
        let lv = vsm_params.clipmaps[ci].levels[l];
        let t0 = vsm_texel(lv, lp.xy);
        var cache = vsm_page_cache();
        let v = vsm_bilinear(&cache, ci, c, lv, l, t0, t0, lp.z, vec2f(0.0), 0.0);
        if v.y > 0.0 { return v.x; }
        if l + 1u >= c.level_count { return 1.0; }
        l += 1u;
    }
    return 1.0;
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

// Visibility samples supplied by the shading pass for the primary directional light. The
// contact and far terms are shadow estimates used beside cascades only. `micro_visibility` is
// the material's own: relief below the drawn surface shadowing itself toward the light, applied
// whatever method shadows the light.
struct PrimaryShadowVisibility {
    contact_visibility: f32,
    contact_clear_distance_m: f32,
    far_visibility: f32,
    far_weight: f32,
    micro_visibility: f32,
}

fn primary_shadow_visibility_default() -> PrimaryShadowVisibility {
    return PrimaryShadowVisibility(1.0, 0.0, 1.0, 0.0, 1.0);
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

// Where a surface's shadow lookups start, and the plane they compare against. A smooth
// reconstructed surface can be rasterized by much coarser facets: `position` is then on the
// smooth surface (`shaders::surface::terminator_lifted`) and `normal` is the flat facet's, the
// plane the casters were drawn with. Clipping direct light against the facet normal would make
// the terminator jump per triangle, so it only places the lookup.
struct ShadowReceiver {
    position: vec3f,
    normal: vec3f,
}

fn light_surface_with_receiver(s: SurfaceSample, view: u32, v: vec3f, receiver: vec3f) -> LitSample {
    return light_surface_with_indirect(s, view, v, ShadowReceiver(s.geom.position, receiver), 1.0, s.geom.geometric_normal, 1.0, 1.0, primary_shadow_visibility_default(), false, enclosure_fill_none(), 1.0).lit;
}

// The snow model needs incident sunlight even behind the terminator for
// reflected fill. Keep the unshadowed irradiance separate from visibility.
struct SurfaceLighting {
    lit: LitSample,
    primary_irradiance: vec3f,
    primary_visibility: f32,
}

fn light_surface_with_indirect(
    s: SurfaceSample,
    view: u32,
    v: vec3f,
    receiver: ShadowReceiver,
    sky_vis: f32,
    bent_normal: vec3f,
    micro_cavity: f32,
    indirect_ao: f32,
    shadow: PrimaryShadowVisibility,
    retain_primary: bool,
    fill: EnclosureFill,
    // Multiplies the first light's specular: the caller's discrete highlight pattern, mean one.
    primary_specular_scale: f32,
) -> SurfaceLighting {
    var primary = vec3f(0.0);
    var primary_visibility = 0.0;

    var lit = LitSample(vec3f(0.0), vec3f(0.0), layered_emission(s, v), vec3f(0.0));
    let range = light_range(view);
    let has_environment = range.z != NO_ENVIRONMENT && range.z < MAX_ENVIRONMENTS;
    var fill_irradiance = vec3f(0.0);
    var first_incident = vec3f(0.0);
    let view_distance = -(views[view].view_from_render * vec4f(s.geom.position, 1.0)).z;
    // Per-pixel temporal IGN rotation of the Vogel disk when temporal jitter / TAA is active
    // (eliminates discrete tap-ringing streaks on grazing shadow edges; 0 without TAA).
    var shadow_rot = 0.0;
    if (views[view].ids.y & 1u) != 0u && dot(views[view].jitter, views[view].jitter) > 0.0 {
        let clip_cam = views[view].clip_from_render * vec4f(s.geom.position, 1.0);
        let px = (clip_cam.xy / max(clip_cam.w, 1e-6) * 0.5 + 0.5) * views[view].render_size.xy;
        let p_ign = px + 5.588238 * f32(views[view].ids.x & 63u);
        shadow_rot = fract(52.9829189 * fract(dot(p_ign, vec2f(0.06711056, 0.00583715)))) * 6.2831853;
    }
    for (var i = range.x; i < range.x + range.y; i++) {
        let record = light_records[i];
        let l = record.toward;
        let retain = retain_primary && i == range.x;
        let front = dot(s.geom.geometric_normal, l) > 0.0;
        if !front && !retain { continue; }
        var visibility = 0.0;
        if record.vsm != VSM_NO_CLIPMAP {
            // One method for every distance: no screen-space or far-field estimates to combine.
            visibility = vsm_visibility(record.vsm, receiver.position, receiver.normal, record.angular_radius, shadow_rot);
        } else if i == range.x && shadow.far_weight >= 1.0 {
            visibility = shadow.far_visibility;
        } else if i == range.x && shadow.contact_visibility <= 0.002 && shadow.far_weight <= 0.0 {
            // Screen-space ray already confirmed full umbra; skip CSM gathers completely.
            visibility = 0.0;
        } else {
            let csm = shadow_visibility_with_blocker(record, receiver.position, receiver.normal, view_distance, false, shadow_rot);
            visibility = csm.x;
            if i == range.x {
                if shadow.contact_clear_distance_m > 0.0 {
                    // If the screen-space ray marched unobstructed past the CSM blocker's
                    // distance, the CSM occlusion is shadow-map texel bleed on an on-screen
                    // caster; trust pixel-exact epipolar screen-space shadows instead.
                    // Off-screen or foreground-hidden casters beyond `shadow.contact_clear_distance_m` keep CSM.
                    let offscreen = smoothstep(0.65, 1.05, csm.y / max(shadow.contact_clear_distance_m, 0.25));
                    let csm_eff = mix(1.0, csm.x, offscreen);
                    visibility = min(csm_eff, shadow.contact_visibility);
                } else {
                    visibility = min(csm.x, shadow.contact_visibility);
                }
                visibility = mix(visibility, shadow.far_visibility, shadow.far_weight);
            }
        }
        if i == range.x { visibility *= shadow.micro_visibility; }
        if visibility <= 0.0 && !retain { continue; }
        var incident = record.illuminance;
        if (record.flags & LIGHT_TRANSMITTED) != 0u {
            incident *= sun_transmittance(view, s.geom.position, l, record.angular_radius);
        }
        if i == range.x {
            first_incident = incident;
        }
        if retain {
            primary = incident;
            primary_visibility = visibility;
        }
        if !front || visibility <= 0.0 || all(incident <= vec3f(0.0)) { continue; }
        let e = incident * visibility;
        var sl = s;
        sl.env0 = snow_direct_layer(s.env0, s.geom.geometric_normal, l, v);
        sl.env1 = snow_direct_layer(s.env1, s.geom.geometric_normal, l, v);
        let floor_roughness = sqrt(record.angular_radius);
        sl.base.specular_roughness = max(sl.base.specular_roughness, floor_roughness);
        sl.coat.roughness = max(sl.coat.roughness, floor_roughness);
        sl.env0.roughness = max(sl.env0.roughness, floor_roughness);
        sl.env1.roughness = max(sl.env1.roughness, floor_roughness);
        let r = layered_reflection(sl, l, v);
        lit.diffuse += r.diffuse * e * light_term_kept(LIGHT_TERM_DIRECT_DIFFUSE);
        lit.specular += r.specular * e * select(1.0, primary_specular_scale, i == range.x) * light_term_kept(LIGHT_TERM_DIRECT_SPECULAR);
    }
    if has_environment {
        if fill.enabled && range.y > 0u {
            fill_irradiance = enclosure_fill_irradiance(fill, range.z, sky_vis, bent_normal, first_incident, light_records[range.x].toward);
        }
        let env = environment_surface_occluded(s, range.z, v, sky_vis, bent_normal, micro_cavity, indirect_ao, fill_irradiance);
        lit.diffuse += env.diffuse;
        lit.specular += env.specular;
    }
    return SurfaceLighting(lit, primary, primary_visibility);
}

// Compatibility shim removed at Barrier B
fn light_surface_with_occlusion(
    s: SurfaceSample,
    view: u32,
    v: vec3f,
    receiver: vec3f,
    sky_vis: f32,
    bent_normal: vec3f,
    shadow: PrimaryShadowVisibility,
    retain_primary: bool,
    fill: TerrainFill,
    primary_specular_scale: f32,
) -> SurfaceLighting {
    return light_surface_with_indirect(
        s,
        view,
        v,
        ShadowReceiver(s.geom.position, receiver),
        sky_vis,
        bent_normal,
        1.0,
        1.0,
        shadow,
        retain_primary,
        EnclosureFill(fill.up, fill.albedo, fill.enabled),
        primary_specular_scale,
    );
}
