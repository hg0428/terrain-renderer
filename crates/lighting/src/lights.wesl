// Lighting's group 2 in lit passes (decisions 0009 §1, §2 and 0010) and shadow lookups. Mirrored
// in Rust by `lighting::gpu`. Layout version 8: any change to these structs or bindings changes
// `LAYOUT_VERSION` there.
import gpu::pass_cube_array_sample_level;
import render_core::view::views;
import shaders::surface::{SurfaceSample, LitSample, EnvLayer, ENV_SNOW};
import shaders::atmosphere::Atmosphere;
import shaders::pbr::layered::{layered_reflection, layered_emission, layered_indirect, layered_frame, layered_forward, IndirectQuery, LayeredResponse};
import lighting::local::{
    LocalLight, KIND_RECT, sphere_arrival, sphere_horizon, rect_corners, rect_faces, local_window, polygon_factor, basis,
};
import lighting::cluster_grid::{CLUSTER_ALL, cluster_slice};
import lighting::atmosphere::{atmosphere_transmittance, irradiance_tap, IRRADIANCE_COLUMNS, IRRADIANCE_STRIDE};
import lighting::vsm::{
    VsmParams, VsmMap, VsmLevel, VSM_PAGE, VSM_ALLOCATED, VSM_RENDERED, VSM_PHYSICAL,
    VSM_NO_CLIPMAP, VSM_FILTER_REACH, VSM_KIND_FACE, vsm_light, vsm_light_dir, vsm_level_f, vsm_map_level_f, vsm_map_texel, vsm_texel_metres, vsm_entry, vsm_physical_origin, vsm_depth_z, vsm_bias_word,
};

// 96 bytes, `LightRecordGpu`. A view's records are its directional lights, then its local ones
// (`light_range`). Which meaning the first three fields have depends on `kind`.
struct LightRecord {
    toward: vec3f,             // directional: unit, toward the light. local: its centre relative to the camera
    angular_radius: f32,       // directional: radians. local: sphere radius, m
    illuminance: vec3f,        // directional: lux × colour. sphere, spot: cd × colour. rectangle: cd/m² × colour
    flags: u32,                // LIGHT_TRANSMITTED (directional)
    vsm: u32,                  // directional: its virtual shadow map clipmap. local: its first face (`vsm_local_visibility`). Or VSM_NO_CLIPMAP (unshadowed)
    kind: u32,                 // LIGHT_DIRECTIONAL .. KIND_RECT (`lighting::local`)
    range: f32,                // local: metres from the centre where the light ends (`local_window`)
    _pad0: u32,
    axis: vec3f,               // spot: cone axis. rectangle: emitting normal. unit, render axes
    cos_outer: f32,            // spot
    tangent: vec3f,            // rectangle: direction of its width, unit
    cos_inner: f32,            // spot
    half_extent: vec2f,        // rectangle: half width, half height, m
    _pad1: vec2f,
}

fn local_light(r: LightRecord) -> LocalLight {
    return LocalLight(r.toward, r.angular_radius, r.illuminance, r.kind, r.range, r.axis, r.cos_outer, r.tangent, r.cos_inner, r.half_extent);
}

// The illuminance is above the atmosphere: multiply by the view's atmosphere's transmittance at
// each shaded point.
const LIGHT_TRANSMITTED: u32 = 1u;

struct LightingHeader {
    record_count: u32,
    view_count: u32,
    filter_sampler: u32,       // bindless table sampler for probes and LUTs (trilinear, clamp)
    probe_mips: u32,           // mips of each probe cube: mip m holds roughness m / (mips − 1)
    hidden_terms: u32,         // LIGHT_TERM_* bits left out of surface lighting, for component captures
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct LightRanges {
    header: LightingHeader,
    ranges: array<vec4u>,      // per view: first record, directional count, environment slot (NO_ENVIRONMENT), local count (the local records follow the directional ones)
}

const NO_ENVIRONMENT: u32 = 0xffffffffu;

// Surface lighting terms, mirrored by `lighting::light_terms`. A capture can leave any of them out
// so each one's contribution is measured on its own; all are kept by default.
const LIGHT_TERM_DIRECT_DIFFUSE: u32 = 1u;
const LIGHT_TERM_DIRECT_SPECULAR: u32 = 2u;
const LIGHT_TERM_SKY_DIFFUSE: u32 = 4u;
const LIGHT_TERM_SKY_SPECULAR: u32 = 8u;
const LIGHT_TERM_TERRAIN_FILL: u32 = 16u;
// Shadow lookup components (`vsm_visibility`), left out to time the others: all lookups skipped
// (visibility 1); only the pixel-level blocker search (visibility 1 − blocking taps / 8); the
// filter at one level only (no blend with the next); no coarse blocker search when the first finds none.
const LIGHT_TERM_SHADOW_LOOKUP: u32 = 32u;
const LIGHT_TERM_SHADOW_FILTER: u32 = 64u;
const LIGHT_TERM_SHADOW_BLEND: u32 = 128u;
const LIGHT_TERM_SHADOW_COARSE: u32 = 256u;
// Diagnostic: leave out the froxel lists; every pixel evaluates every local light of its view.
const LIGHT_TERM_CLUSTERS: u32 = 512u;

fn light_term_hidden(term: u32) -> bool {
    return (light_ranges.header.hidden_terms & term) != 0u;
}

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
    // The GGX linearly-transformed-cosine fit (`lab/ltc-fit`, `ltc_ggx.bin`): `LTC_SIZE`² entries,
    // row = √α, column = √(1 − cos θ_v). xyz = a, b, c of the inverse matrix
    // [[a, 0, b], [0, c, 0], [0, 0, 1]] taking a lobe's directions to the clamped cosine.
    ltc: array<vec4f, 1024>,
}

const LTC_SIZE: u32 = 32u;

// Mirrors `probe_scale` in `lighting::probe`.
fn probe_scale(max_bits: u32) -> f32 {
    let m = bitcast<f32>(max_bits);
    if max_bits == 0u || (max_bits & 0x7f800000u) == 0x7f800000u { return 1.0; }
    return exp2(clamp(floor(log2(16384.0 / m)), -64.0, 64.0));
}

@group(2) @binding(0) var<storage, read> light_ranges: LightRanges;
@group(2) @binding(1) var<storage, read> light_records: array<LightRecord>;
@group(2) @binding(2) var<storage, read> environments: Environments;
@group(2) @binding(3) var probes: texture_cube_array<f32>;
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

@group(2) @binding(4) var transmittance_luts: texture_2d_array<f32>;
@group(2) @binding(5) var<storage, read> atmospheres: Atmospheres;
@group(2) @binding(6) var multiscattering_luts: texture_2d_array<f32>;
// Virtual shadow maps (`lighting::vsm`): parameters (the header and the map descriptors), page
// tables, the physical page pool, and the levels of every map.
@group(2) @binding(7) var<storage, read> vsm_params: VsmParams;
@group(2) @binding(8) var<storage, read> vsm_table: array<vec4u>;
@group(2) @binding(9) var vsm_pool: texture_depth_2d;
@group(2) @binding(10) var<storage, read> vsm_levels: array<VsmLevel>;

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
    for (var i = 0u; i < 4u; i++) {
        let facet_area = length(layer.interface_facets[i].xyz);
        if facet_area > 1e-6 {
            let face_n = layer.interface_facets[i].xyz / facet_area;
            let faded = mix(ng, face_n, smoothstep(0.0, 0.12, dot(ng, l)));
            result.interface_facets[i] = vec4f(normalize(faded + v * max(0.0, 1e-4 - dot(faded, v))) * facet_area, layer.interface_facets[i].w);
        }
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

// Visibility of light `record` from a point in a medium (no receiver plane): 1 for a light
// without shadows.
fn light_volume_visibility(record: LightRecord, position: vec3f) -> f32 {
    if record.vsm == VSM_NO_CLIPMAP { return 1.0; }
    return vsm_volume_visibility(record.vsm, position);
}

// ---- Virtual shadow maps ----
// A lookup reads one texel's stored depth through the page table, so a filter footprint may
// cross page edges freely (neighbouring pages are unrelated places in the pool).

// A level's page at window page `page`: x, y its first texel in the pool, z its depth base
// (f32 bits), w 1 when the page is resident (allocated and drawn), else 0.
fn vsm_page_at(lv: VsmLevel, page: vec2i) -> vec4u {
    if any(page < vec2i(0)) || any(page >= vec2i(i32(lv.pages))) { return vec4u(0u); }
    let world = lv.origin + page;
    let e = vsm_table[vsm_entry(lv, world)];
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

fn vsm_cached_page(cache: ptr<function, VsmPageCache>, lv: VsmLevel, page: vec2i) -> vec4u {
    if any(page != (*cache).page) {
        (*cache).page = page;
        (*cache).at = vsm_page_at(lv, page);
    }
    return (*cache).at;
}

// Light-space z (metres from the camera) of the nearest caster at window texel `texel` of a
// level, and whether the texel is resident. An empty texel reads as far below every receiver.
fn vsm_texel_z(cache: ptr<function, VsmPageCache>, lv: VsmLevel, texel: vec2i) -> vec2f {
    let page = texel >> vec2u(7u); // floor division by VSM_PAGE
    let pg = vsm_cached_page(cache, lv, page);
    if pg.w == 0u { return vec2f(VSM_NOTHING, 0.0); }
    let depth = textureLoad(vsm_pool, pg.xy + vec2u(texel - page * i32(VSM_PAGE)), 0);
    return vec2f(vsm_depth_z(lv, depth, bitcast<i32>(pg.z)), 1.0);
}

// Receiver plane in light space: dz per metre of light x and y, from the flat surface normal
// (the plane the rasterized casters lie in). Grazing slopes are capped.
fn vsm_slope(c: VsmMap, n: vec3f) -> vec2f {
    let nl = vsm_light_dir(c, n);
    let s = -nl.xy / max(nl.z, 0.08);
    let len = length(s);
    return select(s, s * (12.0 / len), len > 12.0);
}

// The receiver plane of a face's lookup: `vsm_slope`'s receiver slope seen along the ray
// from the light through the receiver instead of the face's axis (the same grazing floor and
// cap, inherited from it). The plane's depth along the axis is linear in 1 / distance, which
// `vsm_tap_gap` uses; this is its first-order term per tangent of the face (so per texel after
// multiplying by the level's texel).
fn vsm_face_slope(c: VsmMap, lp: vec3f, n: vec3f) -> vec2f {
    let nl = vsm_light_dir(c, n);
    let along = max(-lp.z, 1e-30);
    let toward = vec3f(-lp.xy / along, 1.0);
    let s = -nl.xy / max(dot(nl, toward), 0.08 * length(toward));
    let len = length(s);
    return select(s, s * (12.0 / len), len > 12.0);
}

// The receiver plane of a face's blocker search, uncapped: the exact first-order term of the
// plane's 1 / z per tangent (`vsm_face_slope` without its grazing floor and cap of 12, which
// are the sun's). The search climbs to levels whose taps lie many metres from the receiver, and
// a plane that grazes the light's rays (a lamp just above the ground) has a slope far past 12:
// capped, the plane at a receding tap is nearer than the surface that lies on the true one, and
// that surface reads as a blocker. Only a plane through the light itself (dot = 0) is floored.
fn vsm_face_plane(c: VsmMap, lp: vec3f, n: vec3f) -> vec2f {
    let nl = vsm_light_dir(c, n);
    let along = max(-lp.z, 1e-30);
    let toward = vec3f(-lp.xy / along, 1.0);
    return -nl.xy / max(dot(nl, toward), 1e-4 * length(toward));
}

// The receiver plane slope for a lookup through map `c`: per metre of light x and y for a
// clipmap, per unit tangent for a face.
fn vsm_receiver_slope(c: VsmMap, lp: vec3f, n: vec3f) -> vec2f {
    if c.kind == VSM_KIND_FACE { return vsm_face_slope(c, lp, n); }
    return vsm_slope(c, n);
}

// The one per-tap compare of every shadow lookup: how far the stored occluder at a tap lies
// above the receiver, in the map's depth metric (metres toward the light). `z0` is the
// receiver's depth at its own texel coordinate `t0`, `dt` the tap's texel centre minus `t0`,
// and `plane` the receiver plane's change per texel (the receiver slope times the level's
// texel). A tap is blocked when the gap exceeds the lookup's bias. Today the receiver plane is
// extended to the tap; a caster-plane compare replaces the body here and nowhere else.
fn vsm_tap_gap(kind: u32, occ_z: f32, z0: f32, dt: vec2f, plane: vec2f) -> f32 {
    if kind == VSM_KIND_FACE {
        // A plane's depth along a face's axis is z0 / (1 + dt · plane): linear in 1 / z, so
        // exact at every tap, not first-order. The floor only stops the denominator reaching
        // zero or flipping sign (a plane through the light's origin at a coarse level's reach):
        // lowering it to 1e-3 changed no pixel of the four comparison cases in `local_shadows`.
        return occ_z - z0 / max(1.0 + dot(dt, plane), 0.0625);
    }
    return occ_z - (z0 + dot(dt, plane));
}

// Bilinear percentage-closer visibility at window texel coordinate `t` of a level. `z0` is the
// receiver's light z at `t0` (the receiver's own texel coordinate); each texel compares against
// the receiver plane extended to its centre. y: 1 when every texel was resident. The four
// texels share one page lookup unless they straddle a page edge.
fn vsm_bilinear(cache: ptr<function, VsmPageCache>, lv: VsmLevel, t: vec2f, t0: vec2f, z0: f32, slope_texel: vec2f, bias: f32) -> vec2f {
    let q = t - 0.5;
    let b = vec2i(floor(q));
    let f = q - floor(q);
    var lit = vec4f(0.0);
    var ok = 1.0;
    let page = b >> vec2u(7u);
    let within = b - page * i32(VSM_PAGE);
    let one_page = all(within < vec2i(i32(VSM_PAGE) - 1));
    let pg = vsm_cached_page(cache, lv, page);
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
            occ = vsm_texel_z(cache, lv, texel);
        }
        ok = min(ok, occ.y);
        lit[k] = select(1.0, 0.0, vsm_tap_gap(lv.kind, occ.x, z0, vec2f(texel) + 0.5 - t0, slope_texel) > bias);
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
fn vsm_blockers(c: VsmMap, level: u32, lp: vec3f, slope: vec2f, radius: f32, rotation: f32) -> vec3f {
    let lv = vsm_levels[c.first_level + level];
    let t0 = vsm_map_texel(lv, lp);
    let slope_texel = slope * lv.texel;
    let bias = vsm_texel_metres(lv, lp) * (0.5 + 0.5 * length(slope));
    var sum = 0.0;
    var count = 0.0;
    var ok = 1.0;
    var cache = vsm_page_cache();
    let cs = vec2f(cos(rotation), sin(rotation));
    for (var i = 0u; i < 8u; i++) {
        let texel = vec2i(floor(t0 + vsm_rotate(VSM_BLOCKER_TAPS[i], cs) * radius));
        let occ = vsm_texel_z(&cache, lv, texel);
        ok = min(ok, occ.y);
        let gap = vsm_tap_gap(lv.kind, occ.x, lp.z, vec2f(texel) + 0.5 - t0, slope_texel);
        if gap > bias {
            sum += gap;
            count += 1.0;
        }
    }
    return vec3f(sum, count, ok);
}

// Filtered visibility at one level: a 12-tap Vogel disc of bilinear lookups over `radius_m`.
fn vsm_filter_level(c: VsmMap, level: u32, lp: vec3f, slope: vec2f, radius_m: f32, rotation: f32) -> vec2f {
    let lv = vsm_levels[c.first_level + level];
    let t0 = vsm_map_texel(lv, lp);
    let slope_texel = slope * lv.texel;
    let texel_m = vsm_texel_metres(lv, lp);
    let radius = clamp(radius_m / texel_m, 0.75, VSM_FILTER_REACH - 1.0);
    let bias = texel_m * (0.5 + 0.5 * length(slope));
    var sum = 0.0;
    var ok = 1.0;
    var cache = vsm_page_cache();
    let cs = vec2f(cos(rotation), sin(rotation));
    for (var i = 0u; i < 12u; i++) {
        let v = vsm_bilinear(&cache, lv, t0 + vsm_rotate(VSM_FILTER_TAPS[i], cs) * radius, t0, lp.z, slope_texel, bias);
        ok = min(ok, v.y);
        sum += v.x * VSM_FILTER_WEIGHTS[i];
    }
    return vec2f(sum, ok);
}

// Visibility of a light from a surface point (render space, flat surface normal `n`) through
// map `ci`. `size` is a clipmap's light disc angular radius (radians), or a face's light
// radius (metres). Penumbrae follow the blocker distance and the light's size: a disc
// subtends a fixed angle, so its penumbra grows with the blocker's height above the receiver
// (× tan of the angle); a light of radius s at distance d_b from a blocker casts a penumbra
// (d_r − d_b) / d_b × s on a receiver at distance d_r. The level follows the pixel's footprint
// and the penumbra, blended continuously between two levels so no edge appears where the
// choice changes.
fn vsm_visibility(ci: u32, p: vec3f, n: vec3f, size: f32, rotation: f32) -> f32 {
    if ci >= vsm_params.header.map_count { return 1.0; }
    let c = vsm_params.maps[ci];
    if c.level_count == 0u { return 1.0; }
    if light_term_hidden(LIGHT_TERM_SHADOW_LOOKUP) { return 1.0; }
    let lp = vsm_light(c, p);
    let slope = vsm_receiver_slope(c, lp, n);
    let top = f32(c.level_count - 1u);
    let lf = clamp(vsm_map_level_f(c, length(p), lp) + vsm_level_bias(), 0.0, top);
    let l0 = u32(lf);
    // Blockers at the pixel's level; where it finds none (or isn't resident), three levels
    // coarser, to find distant casters' wide penumbrae.
    var b = vsm_blockers(c, l0, lp, slope, 4.0, rotation);
    if (b.z < 1.0 || b.y == 0.0) && !light_term_hidden(LIGHT_TERM_SHADOW_COARSE) {
        let bc = vsm_blockers(c, min(l0 + 3u, c.level_count - 1u), lp, slope, 4.0, rotation);
        if bc.y == 0.0 && bc.z > 0.0 { return 1.0; }
        b = vec3f(bc.x, bc.y, b.z);
    }
    if light_term_hidden(LIGHT_TERM_SHADOW_FILTER) { return 1.0 - b.y * 0.125; }
    let blocker_m = select(0.0, b.x / max(b.y, 1.0), b.y > 0.0);
    // Penumbra radius on the receiver, and the level whose texels hold it in a few texels.
    let first = vsm_levels[c.first_level];
    var penumbra_m: f32;
    if c.kind == VSM_KIND_FACE {
        // The blocker is `blocker_m` nearer the light than the receiver; no caster is drawn
        // nearer than the near plane, which also bounds the ratio.
        penumbra_m = blocker_m / max(-lp.z - blocker_m, first.depth_range) * size;
    } else {
        penumbra_m = blocker_m * tan(size);
    }
    let finest = vsm_texel_metres(first, lp);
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
        va = vsm_filter_level(c, l, lp, slope, penumbra_m, rotation);
        if va.y > 0.0 || l + 1u >= c.level_count { break; }
        l += 1u;
    }
    if t <= 0.001 || lb == la || light_term_hidden(LIGHT_TERM_SHADOW_BLEND) { return va.x; }
    let vb = vsm_filter_level(c, max(lb, l), lp, slope, penumbra_m, rotation);
    if vb.y <= 0.0 { return va.x; }
    return mix(va.x, vb.x, t);
}

// The face of a local light's shadow maps (the record's `vsm` is its first) that serves the
// render-space point `p`: the one whose axis the point is nearest to in the light's cube (its
// dominant axis), as `vsm_mark` picks, or VSM_NO_CLIPMAP where the light has no face there (a
// spot's cone outside its one face, a rectangle's back).
fn vsm_face_of(first: u32, p: vec3f) -> u32 {
    let faces = vsm_params.maps[first].faces;
    for (var k = 0u; k < faces; k++) {
        let c = vsm_params.maps[first + k];
        let lp = vsm_light(c, p);
        let along = -lp.z;
        if along > 0.0 && max(abs(lp.x), abs(lp.y)) <= c.dominant * along { return first + k; }
    }
    return VSM_NO_CLIPMAP;
}

// `vsm_blockers` for a face: mean blocker height above the receiver plane from 8 taps within
// `radius` texels of a level, counting only the blockers whose penumbra reaches the receiver.
// A blocker `gap` metres nearer the light than a receiver at distance z along the axis casts a
// penumbra of radius gap / (z − gap) × size / z in tangent units (`size` the light's radius), so
// a tap that lies further than that from the receiver's own tangent holds a caster that does not
// shade it. Without the test a coarse level's wide search finds casters well away from the
// penumbra and widens it where the shadow is not. x: summed height, y: blocking taps, z: 1 when
// resident.
fn vsm_face_blockers(c: VsmMap, level: u32, lp: vec3f, slope: vec2f, plane: vec2f, radius: f32, size: f32, rotation: f32) -> vec3f {
    let lv = vsm_levels[c.first_level + level];
    let t0 = vsm_map_texel(lv, lp);
    let slope_texel = plane * lv.texel;
    let bias = vsm_texel_metres(lv, lp) * (0.5 + 0.5 * length(slope));
    let along = max(-lp.z, 1e-30);
    let near = vsm_levels[c.first_level].depth_range;
    var sum = 0.0;
    var count = 0.0;
    var ok = 1.0;
    var cache = vsm_page_cache();
    let cs = vec2f(cos(rotation), sin(rotation));
    for (var i = 0u; i < 8u; i++) {
        let texel = vec2i(floor(t0 + vsm_rotate(VSM_BLOCKER_TAPS[i], cs) * radius));
        let occ = vsm_texel_z(&cache, lv, texel);
        ok = min(ok, occ.y);
        let offset = vec2f(texel) + 0.5 - t0;
        let gap = vsm_tap_gap(lv.kind, occ.x, lp.z, offset, slope_texel);
        // The tap's distance from the receiver's tangent, less a texel for rasterization, but
        // never more than the penumbra itself: a coarse level's texel is wider than the penumbra
        // of a small light's blocker, and with a whole texel of slack every tap within one of
        // them would count, whatever lies in that direction (terrain lit by a 0.08 m lamp read
        // 0.7 to 0.9 over whole facets).
        let reach = gap / max(along - gap, near) * size / along;
        if gap > bias && length(offset) * lv.texel - min(lv.texel, reach) <= reach {
            sum += gap;
            count += 1.0;
        }
    }
    return vec3f(sum, count, ok);
}

// Visibility of a light from a surface point through one of a local light's faces `ci`
// (render space, flat surface normal `n`): `vsm_visibility`'s method with a face's own geometry.
// `size` is the light's radius in metres at the receiver (see `vsm_local_size`). The penumbra is
// (d_r − d_b) / d_b × size for a blocker at distance d_b along the face's axis and the receiver
// at d_r, and a blocker near the light has a penumbra many texels wide at the pixel's level, so
// the blocker search climbs levels (three at a time, the sun's step) until one finds a blocker
// or the face's coarsest level is searched: a search that stopped three levels up found none of
// the casters whose penumbra reaches the pixel from further than 32 of its own texels away,
// which is most of a wide penumbra at the resolutions screens have.
fn vsm_face_visibility(ci: u32, p: vec3f, n: vec3f, size: f32, rotation: f32) -> f32 {
    if ci >= vsm_params.header.map_count { return 1.0; }
    let c = vsm_params.maps[ci];
    if c.level_count == 0u { return 1.0; }
    if light_term_hidden(LIGHT_TERM_SHADOW_LOOKUP) { return 1.0; }
    let lp = vsm_light(c, p);
    let slope = vsm_face_slope(c, lp, n);
    let top = f32(c.level_count - 1u);
    let lf = clamp(vsm_map_level_f(c, length(p), lp) + vsm_level_bias(), 0.0, top);
    let l0 = u32(lf);
    let plane = vsm_face_plane(c, lp, n);
    var b = vsm_face_blockers(c, l0, lp, slope, plane, 4.0, size, rotation);
    var searched = l0;
    if !light_term_hidden(LIGHT_TERM_SHADOW_COARSE) {
        var resident = b.z;
        while b.y == 0.0 && searched + 1u < c.level_count {
            searched = min(searched + 3u, c.level_count - 1u);
            b = vsm_face_blockers(c, searched, lp, slope, plane, 4.0, size, rotation);
            resident = b.z;
        }
        // Nothing blocks anywhere the search could see, and the last level searched was resident.
        if b.y == 0.0 && resident > 0.0 { return 1.0; }
    }
    if light_term_hidden(LIGHT_TERM_SHADOW_FILTER) { return 1.0 - b.y * 0.125; }
    let blocker_m = select(0.0, b.x / max(b.y, 1.0), b.y > 0.0);
    // The blocker is `blocker_m` nearer the light than the receiver; no caster is drawn nearer
    // than the near plane, which also bounds the ratio.
    let first = vsm_levels[c.first_level];
    let penumbra_m = blocker_m / max(-lp.z - blocker_m, first.depth_range) * size;
    let finest = vsm_texel_metres(first, lp);
    // Umbra: every blocker tap within 4 texels of the pixel's level is blocked and the filter
    // would reach at most 2 of them, so it would find nothing lit either.
    if searched == l0 && b.y == 8.0 && b.z > 0.0 && penumbra_m <= 2.0 * finest * exp2(f32(l0)) { return 0.0; }
    let want = clamp(max(lf, log2(max(penumbra_m / (3.0 * finest), 1e-30))), 0.0, top);
    let la = u32(want);
    let lb = min(la + 1u, c.level_count - 1u);
    let t = smoothstep(0.75, 1.0, want - f32(la));
    // A level that isn't resident hands over to the next coarser.
    var va = vec2f(1.0, 0.0);
    var l = la;
    loop {
        va = vsm_filter_level(c, l, lp, slope, penumbra_m, rotation);
        if va.y > 0.0 || l + 1u >= c.level_count { break; }
        l += 1u;
    }
    if t <= 0.001 || lb == la || light_term_hidden(LIGHT_TERM_SHADOW_BLEND) { return va.x; }
    let vb = vsm_filter_level(c, max(lb, l), lp, slope, penumbra_m, rotation);
    if vb.y <= 0.0 { return va.x; }
    return mix(va.x, vb.x, t);
}

// The radius (metres) of the disc whose penumbra stands for the light's, seen from the
// receiver at `p`: a sphere's own radius; a rectangle's is the disc with the area the
// rectangle's outline has projected on the plane across the line to the receiver (its solid
// angle from the receiver, foreshortened by |cos θ| to its normal), r = sqrt(w h |cos θ| / π).
// The lookup's filter is a disc, so one radius has to stand for a penumbra whose width depends
// on the edge's direction; the equal-area disc blocks the same share of the light as the
// rectangle does. The half-diagonal (`length(half_extent)`, the old choice) was too wide for a
// square in all but its diagonal directions (penumbra error 0.094 against 0.042 on the 0.8 m
// square of `local_shadows`); the disc of equal mean width (perimeter / π) measured 0.056.
fn vsm_local_size(record: LightRecord, p: vec3f) -> f32 {
    if record.kind != KIND_RECT { return record.angular_radius; }
    let d = normalize(record.toward - p);
    return sqrt(4.0 * record.half_extent.x * record.half_extent.y * abs(dot(record.axis, d)) / 3.14159265);
}

// Visibility of a local light (sphere, spot or rectangle) at a receiver (render space, flat
// surface normal `n`): 1 for a light without maps, a point no face covers, or a face not
// resident.
fn vsm_local_visibility(record: LightRecord, p: vec3f, n: vec3f, rotation: f32) -> f32 {
    if record.vsm >= vsm_params.header.map_count { return 1.0; }
    let ci = vsm_face_of(record.vsm, p);
    if ci == VSM_NO_CLIPMAP { return 1.0; }
    return vsm_face_visibility(ci, p, n, vsm_local_size(record, p), rotation);
}

// Visibility of a light from a point in a medium (no receiver plane): one bilinear lookup at
// the finest resident level for the point's distance. `ci` is a clipmap, or a local light's
// first face, whose own face for the point is chosen here. 1 where no face covers the point or no
// level is resident (a face nobody's pixels see has only the pages that a point in front of it
// happens to share).
fn vsm_volume_visibility(ci: u32, p: vec3f) -> f32 {
    if ci >= vsm_params.header.map_count { return 1.0; }
    var map = ci;
    if vsm_params.maps[ci].kind == VSM_KIND_FACE {
        map = vsm_face_of(ci, p);
        if map == VSM_NO_CLIPMAP { return 1.0; }
    }
    let c = vsm_params.maps[map];
    if c.level_count == 0u { return 1.0; }
    let lp = vsm_light(c, p);
    var l = u32(clamp(vsm_map_level_f(c, length(p), lp) + vsm_level_bias(), 0.0, f32(c.level_count - 1u)));
    loop {
        let lv = vsm_levels[c.first_level + l];
        let t0 = vsm_map_texel(lv, lp);
        var cache = vsm_page_cache();
        let v = vsm_bilinear(&cache, lv, t0, t0, lp.z, vec2f(0.0), 0.0);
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
    return light_surface_with_indirect(s, view, v, ShadowReceiver(s.geom.position, receiver), 1.0, s.geom.geometric_normal, 1.0, 1.0, 1.0, false, enclosure_fill_none(), 1.0).lit;
}

// The snow model needs incident sunlight even behind the terminator for
// reflected fill. Keep the unshadowed irradiance separate from visibility.
struct SurfaceLighting {
    lit: LitSample,
    primary_irradiance: vec3f,
    primary_visibility: f32,
}

// A GGX roughness (perceptual, OpenPBR) as a light of finite size sees it. A disc light of angular
// radius σ subtends half-vector angles up to σ / 2 (the half vector bisects the incoming and
// outgoing directions), so convolving the lobe with the disc widens its α by about σ / 2, adding in
// quadrature like the widths of two blurs: α' = sqrt(α² + (σ / 2)²) (`widen` is σ / 2). Every light
// with size uses it, the sun included (measured against the path tracer on 2026-12-13: the sun's
// former floor, α ≥ σ, was twice too wide).
fn light_roughness(roughness: f32, widen: f32) -> f32 {
    if !(widen > 0.0) { return roughness; }
    let alpha = roughness * roughness;
    return sqrt(sqrt(alpha * alpha + widen * widen));
}

// The surface as seen by a light from direction `l` that has size: every GGX roughness widened as
// `light_roughness` says, and the snow layers' direction-dependent state taken from `l`.
fn surface_for_light(s: SurfaceSample, l: vec3f, v: vec3f, widen: f32) -> SurfaceSample {
    var sl = s;
    sl.env0 = snow_direct_layer(s.env0, s.geom.geometric_normal, l, v);
    sl.env1 = snow_direct_layer(s.env1, s.geom.geometric_normal, l, v);
    sl.base.specular_roughness = light_roughness(sl.base.specular_roughness, widen);
    sl.coat.roughness = light_roughness(sl.coat.roughness, widen);
    sl.env0.roughness = light_roughness(sl.env0.roughness, widen);
    sl.env1.roughness = light_roughness(sl.env1.roughness, widen);
    for (var i = 0u; i < 4u; i++) {
        sl.env0.interface_facets[i].w = light_roughness(sl.env0.interface_facets[i].w, widen);
        sl.env1.interface_facets[i].w = light_roughness(sl.env1.interface_facets[i].w, widen);
    }
    return sl;
}

// ---- Local lights ---------------------------------------------------------------------------

// The inverse of the linear transform that takes a GGX lobe of roughness α, seen at cos θ_v, to the
// clamped cosine, bilinear in the fitted table (`environments.ltc`).
fn ltc_inverse(alpha: f32, cos_v: f32) -> mat3x3f {
    let last = f32(LTC_SIZE - 1u);
    let u = sqrt(clamp(alpha, 0.0, 1.0)) * last;
    let t = sqrt(1.0 - clamp(cos_v, 0.0, 1.0)) * last;
    let row = min(u32(u), LTC_SIZE - 2u);
    let col = min(u32(t), LTC_SIZE - 2u);
    let f = vec2f(t - f32(col), u - f32(row));
    let i = row * LTC_SIZE + col;
    let a = mix(environments.ltc[i].xyz, environments.ltc[i + 1u].xyz, f.x);
    let b = mix(environments.ltc[i + LTC_SIZE].xyz, environments.ltc[i + LTC_SIZE + 1u].xyz, f.x);
    let m = mix(a, b, f.y);
    return mat3x3f(vec3f(m.x, 0.0, 0.0), vec3f(0.0, m.z, 0.0), vec3f(m.y, 0.0, 1.0));
}

// A sphere or spot: the response at the direction to its centre times the illuminance, with the
// sphere's size widening every specular lobe (`light_roughness`) and its
// horizon clipping handled by `sphere_horizon`. Radiance toward the viewer, no visibility.
fn sphere_light_response(s: SurfaceSample, v: vec3f, light: LocalLight) -> LayeredResponse {
    let none = LayeredResponse(vec3f(0.0), vec3f(0.0));
    let a = sphere_arrival(light, s.geom.position);
    if !a.valid { return none; }
    let sin_s = sqrt(a.sin2);
    // Wholly below the true surface's plane: nothing arrives.
    if dot(s.geom.geometric_normal, a.l) <= -sin_s { return none; }
    let h = sphere_horizon(a.l, layered_forward(s.geom.normal, v), a.sin2);
    if !(h.scale > 0.0) { return none; }
    let sl = surface_for_light(s, h.l, v, 0.5 * asin(min(sin_s, 1.0)));
    let r = layered_reflection(sl, h.l, v);
    let e = a.illuminance * h.scale;
    return LayeredResponse(r.diffuse * e, r.specular * e);
}

// A rectangle lights every layer: for each lobe of the stack (`layered_indirect`), the lobe's
// weight times the fraction of that lobe's mass the rectangle covers. A cosine lobe's fraction is
// the exact polygon form factor; a GGX lobe's is the same polygon seen through the lobe's fitted
// linear transform (Heitz et al. 2016), so one integral serves the diffuse, coat, base and
// environment layers.
fn rect_light_response(s: SurfaceSample, v: vec3f, light: LocalLight) -> LayeredResponse {
    let none = LayeredResponse(vec3f(0.0), vec3f(0.0));
    let p = s.geom.position;
    if !rect_faces(light, p) { return none; }
    let window = local_window(length(light.position - p), light.range);
    if !(window > 0.0) { return none; }
    let corners = rect_corners(light, p);
    let q = layered_indirect(s, v);
    let weights = array<vec3f, 6>(q.diffuse.weight, q.fuzz.weight, q.specular.weight, q.coat.weight, q.env0.weight, q.env1.weight);
    var diffuse = vec3f(0.0);
    var specular = vec3f(0.0);
    for (var lobe = 0u; lobe < 6u; lobe++) {
        let w = weights[lobe];
        if !(max(w.x, max(w.y, w.z)) > 0.0) { continue; }
        let f = layered_frame(s, v, q, lobe);
        var factor = 0.0;
        if f.kind == 1u {
            factor = polygon_factor(corners, transpose(basis(f.normal)));
        } else if f.kind == 2u {
            let cos_v = dot(f.normal, v);
            let tangent = v - f.normal * cos_v;
            let t1 = select(basis(f.normal)[0], normalize(tangent), dot(tangent, tangent) > 1e-8);
            let frame = mat3x3f(t1, cross(f.normal, t1), f.normal);
            factor = polygon_factor(corners, ltc_inverse(sqrt(f.alpha.x * f.alpha.y), cos_v) * transpose(frame));
        }
        if lobe == 0u { diffuse += w * factor; } else { specular += w * factor; }
    }
    let e = light.emission * window;
    return LayeredResponse(diffuse * e, specular * e);
}

fn light_ranges_word(i: u32) -> u32 {
    return light_ranges.ranges[i >> 2u][i & 3u];
}

// The local lights a point can receive from: the list of its froxel (`lighting::cluster_grid`;
// `listed`, indices into the view's local lights starting at word `first`), or all `locals` of
// them (`!listed`) where there is no list: the view has no grid, the point is off the grid's
// screen, its froxel's lists ran out, or `LIGHT_TERM_CLUSTERS` is hidden. A depth outside
// [near, far] of the grid is out of every light's reach: an empty list.
struct LocalList {
    first: u32,
    count: u32,
    listed: bool,
}

fn local_list(view: u32, p: vec3f, locals: u32) -> LocalList {
    let all = LocalList(0u, locals, false);
    if locals == 0u || light_term_hidden(LIGHT_TERM_CLUSTERS) { return all; }
    let at = 4u * (light_ranges.header.view_count + 3u * view);
    let g0 = light_ranges.ranges[at >> 2u];
    if g0.x == 0u { return all; }
    let g2 = light_ranges.ranges[(at >> 2u) + 2u];
    let depth = -(views[view].view_from_render * vec4f(p, 1.0)).z;
    let scale = bitcast<f32>(g2.x);
    let bias = bitcast<f32>(g2.y);
    let slice = cluster_slice(depth, scale, bias);
    if !(depth > 0.0) || slice < 0 || u32(slice) >= g0.z { return LocalList(0u, 0u, true); }
    let clip = views[view].clip_from_render * vec4f(p, 1.0);
    if !(clip.w > 0.0) { return all; }
    let ndc = clip.xy / clip.w;
    let pixel = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * views[view].render_size.xy;
    let tile = vec2i(floor(pixel / f32(g0.w)));
    if any(tile < vec2i(0)) || any(tile >= vec2i(g0.xy)) { return all; }
    let g1 = light_ranges.ranges[(at >> 2u) + 1u];
    let cell = g1.x + 2u * ((u32(slice) * g0.y + u32(tile.y)) * g0.x + u32(tile.x));
    let count = light_ranges_word(cell + 1u);
    if count == CLUSTER_ALL { return all; }
    return LocalList(g1.z + light_ranges_word(cell), count, true);
}

fn local_light_response(s: SurfaceSample, v: vec3f, light: LocalLight) -> LayeredResponse {
    if light.kind == KIND_RECT { return rect_light_response(s, v, light); }
    return sphere_light_response(s, v, light);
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
    // The material's own visibility of the first light: relief below the drawn surface
    // shadowing itself toward it (1 for none). Multiplies the shadow map's visibility.
    primary_micro_visibility: f32,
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
        // One method at every distance: the light's virtual shadow map (none: unshadowed).
        var visibility = 1.0;
        if record.vsm != VSM_NO_CLIPMAP {
            visibility = vsm_visibility(record.vsm, receiver.position, receiver.normal, record.angular_radius, shadow_rot);
        }
        if i == range.x { visibility *= primary_micro_visibility; }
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
        let sl = surface_for_light(s, l, v, 0.5 * record.angular_radius);
        let r = layered_reflection(sl, l, v);
        lit.diffuse += r.diffuse * e * light_term_kept(LIGHT_TERM_DIRECT_DIFFUSE);
        lit.specular += r.specular * e * select(1.0, primary_specular_scale, i == range.x) * light_term_kept(LIGHT_TERM_DIRECT_SPECULAR);
    }
    // Local lights: those on the list of the pixel's froxel (every one of the view's when it has
    // none), shadowed by their faces' virtual shadow maps where they have them. They are not the
    // "first light", so they get neither its micro-visibility nor `LIGHT_TRANSMITTED`.
    let list = local_list(view, s.geom.position, range.w);
    for (var j = 0u; j < list.count; j++) {
        var index = j;
        if list.listed { index = light_ranges_word(list.first + j); }
        let record = light_records[range.x + range.y + index];
        var visibility = 1.0;
        if record.vsm != VSM_NO_CLIPMAP {
            visibility = vsm_local_visibility(record, receiver.position, receiver.normal, shadow_rot);
        }
        if visibility <= 0.0 { continue; }
        let r = local_light_response(s, v, local_light(record));
        lit.diffuse += r.diffuse * (visibility * light_term_kept(LIGHT_TERM_DIRECT_DIFFUSE));
        lit.specular += r.specular * (visibility * light_term_kept(LIGHT_TERM_DIRECT_SPECULAR));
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
