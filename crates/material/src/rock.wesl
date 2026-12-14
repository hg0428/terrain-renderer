// Procedural limestone evaluation: bedding, directional joints, weathering and filtered
// multiscale relief in stable volumetric material coordinates. Mirrored in Rust by
// `material::rock`; volumetric detail avoids heightfield UV stretching on vertical faces.
import shaders::surface::{Dual3, SurfaceInput, SurfaceSample, PROFILE_COAT, PROFILE_FUZZ, surface_default};
import material::noise::{Noise3, material_filter_weight, material_filtered_fbm3, material_folded_roughness, material_hash3i, material_hash_unit, material_noise3, material_refined_reciprocal, material_periodic_cos_turns, material_periodic_sin_turns, material_smoothstep, MAX_HEIGHTFIELD_SLOPE};

struct LimestoneParams {
    base_color: vec3f,
    bedding_normal: vec3f,
    joint_reference: vec3f,
    bedding_spacing_m: f32,
    bedding_relief_m: f32,
    bedding_tone: f32,
    joint_spacing_m: f32,
    joint_width_m: f32,
    joint_depth_m: f32,
    joint_jitter: f32,
    joint_strength: f32,
    joint_darkening: f32,
    grain_scale_m: f32,
    grain_height_m: f32,
    grain_octaves: u32,
    weathering_scale_m: f32,
    weathering_strength: f32,
    roughness: f32,
    seed: u32,
}

struct BeddingFrame {
    bedding: vec3f,
    joint0: vec3f,
    joint1: vec3f,
}

struct JointDetail {
    gradient: vec3f,
    filtered_peak: f32,
    folded_slope_variance: f32,
}

// 208-byte uniform/storage mirror of `material::rock_model::RockDescriptorGpu`.
// Every `vec3f` sits on a 16-byte boundary followed by one 4-byte scalar.
struct RockDescriptorGpu {
    base_color: vec3f,
    porosity: f32,
    secondary_color: vec3f,
    specular_ior: f32,
    oxide_color: vec3f,
    roughness: f32,
    bedding_normal: vec3f,
    diffuse_roughness: f32,
    joint_reference: vec3f,
    angularity: f32,
    bedding_spacing_m: f32,
    bedding_relief_m: f32,
    bedding_tone: f32,
    bedding_strength: f32,
    joint_spacing_m: f32,
    joint_width_m: f32,
    joint_depth_m: f32,
    joint_jitter: f32,
    joint_strength: f32,
    joint_darkening: f32,
    grain_scale_m: f32,
    grain_height_m: f32,
    weathering_scale_m: f32,
    weathering_strength: f32,
    runoff_strength: f32,
    fe_oxidation: f32,
    grain_contrast: f32,
    cleavage_glint: f32,
    anisotropy: f32,
    fabric_kind: u32,
    grain_octaves: u32,
    seed: u32,
    wetness: f32,
    moss: f32,
    light_color: vec3f,
    formation_scale_m: f32,
    debris_color: vec3f,
    repose_cos: f32,
}


fn limestone_default_params() -> LimestoneParams {
    return LimestoneParams(
        vec3f(0.24, 0.205, 0.165),
        vec3f(0.0, 0.0, 1.0),
        vec3f(0.8649749, 0.5017774, 0.0),
        0.65,
        0.018,
        0.18,
        0.44,
        0.04,
        0.009,
        0.52,
        0.85,
        0.32,
        0.028,
        0.003,
        4u,
        1.8,
        0.35,
        0.68,
        0x71d05a31u,
    );
}

const ROCK_TAU: f32 = 6.283185307179586;
// Spatial moments of the joint modulation noise, mirrored from rock.rs as approximate subpixel filtering targets.
const JOINT_MODULATION_MEAN: f32 = 0.4926;
const JOINT_MODULATION_MEAN_SQUARE: f32 = 0.4735;
// Spatial mean of positive oxide noise; subpixel weathering converges to its mean, not zero.
const OXIDE_POSITIVE_MEAN: f32 = 0.1514;

fn rock_orthogonal(n: vec3f) -> vec3f {
    let sign = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    return vec3f(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
}

fn rock_normalize_or(v: vec3f, fallback: vec3f) -> vec3f {
    return select(fallback, normalize(v), dot(v, v) > 1e-12);
}


fn rock_directional_footprint(point: Dual3, direction: vec3f) -> f32 {
    return max(abs(dot(point.dx, direction)), abs(dot(point.dy, direction)));
}

fn rock_bedding_frame(bedding_normal: vec3f, joint_reference: vec3f) -> BeddingFrame {
    let bn = rock_normalize_or(bedding_normal, vec3f(0.0, 0.0, 1.0));
    let raw = joint_reference - bn * dot(joint_reference, bn);
    let j0 = select(rock_orthogonal(bn), normalize(raw), dot(raw, raw) > 1e-12);
    return BeddingFrame(bn, j0, cross(bn, j0));
}

fn rock_footprint(p: Dual3) -> f32 {
    return max(length(p.dx), length(p.dy));
}

// Fast value-only 2D cubic-Hermite lattice noise (no analytic gradient ALU).
fn rock_value_noise2(p: vec2f, seed: u32) -> f32 {
    let base = vec2i(floor(p));
    let f = p - vec2f(base);
    let u = f * f * (3.0 - 2.0 * f);
    let v00 = material_hash_unit(material_hash3i(base.x, base.y, 0, seed));
    let v10 = material_hash_unit(material_hash3i(base.x + 1, base.y, 0, seed));
    let v01 = material_hash_unit(material_hash3i(base.x, base.y + 1, 0, seed));
    let v11 = material_hash_unit(material_hash3i(base.x + 1, base.y + 1, 0, seed));
    return mix(mix(v00, v10, u.x), mix(v01, v11, u.x), u.y);
}

// Fast value-only 3D cubic-Hermite lattice noise (zero derivative terms).
fn rock_value_noise3(p: vec3f, seed: u32) -> f32 {
    let base = vec3i(floor(p));
    let f = p - vec3f(base);
    let u = f * f * (3.0 - 2.0 * f);
    let c000 = material_hash_unit(material_hash3i(base.x, base.y, base.z, seed));
    let c100 = material_hash_unit(material_hash3i(base.x + 1, base.y, base.z, seed));
    let c010 = material_hash_unit(material_hash3i(base.x, base.y + 1, base.z, seed));
    let c110 = material_hash_unit(material_hash3i(base.x + 1, base.y + 1, base.z, seed));
    let c001 = material_hash_unit(material_hash3i(base.x, base.y, base.z + 1, seed));
    let c101 = material_hash_unit(material_hash3i(base.x + 1, base.y, base.z + 1, seed));
    let c011 = material_hash_unit(material_hash3i(base.x, base.y + 1, base.z + 1, seed));
    let c111 = material_hash_unit(material_hash3i(base.x + 1, base.y + 1, base.z + 1, seed));
    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

// One width-controlled, noise-jointed smooth crevice set. See the Rust mirror for the derivation.
fn rock_joint_detail(
    pos: vec3f,
    direction: vec3f,
    spacing: f32,
    width: f32,
    depth: f32,
    strength: f32,
    jitter: f32,
    footprint: f32,
    modulation_footprint: f32,
    seed: u32,
) -> JointDetail {
    if width <= 0.0 || strength <= 0.0 {
        return JointDetail(vec3f(0.0), 0.0, 0.0);
    }
    let w = material_filter_weight(width, footprint);
    let warp_scale = spacing * 4.0;
    let inv_spacing = material_refined_reciprocal(spacing);
    let inv_warp_scale = material_refined_reciprocal(warp_scale);
    // Subpixel crevice phase cannot affect colour or normals; skip its lattice work.
    var phase = 0.0;
    var dphase = vec3f(0.0);
    if w > 0.0 {
        let warp = material_noise3(pos * inv_warp_scale, seed);
        phase = dot(pos, direction) * inv_spacing + jitter * (warp.value * 2.0 - 1.0);
        dphase = direction * inv_spacing + warp.gradient * (2.0 * jitter * inv_warp_scale);
    }

    let modulation_scale = spacing * 3.0;
    let inv_modulation_scale = material_refined_reciprocal(modulation_scale);
    let modulation_w = material_filter_weight(modulation_scale, modulation_footprint);
    var m = 0.5;
    var dm = vec3f(0.0);
    if modulation_w > 0.0 {
        let modulation = material_noise3(pos * inv_modulation_scale, seed ^ 0x2c618f47u);
        m = modulation.value;
        dm = modulation.gradient * inv_modulation_scale;
    }
    let presence = material_smoothstep(0.38, 0.68, m);
    let pt = clamp((m - 0.38) / 0.3, 0.0, 1.0);
    var dpresence = 0.0;
    if m > 0.38 && m < 0.68 {
        dpresence = 6.0 * pt * (1.0 - pt) / 0.3;
    }
    let raw_amplitude = presence * (0.65 + 0.7 * m);
    let raw_damplitude = dm * (dpresence * (0.65 + 0.7 * m) + presence * 0.7);
    // Filter the modulation toward its spatial mean when the modulation scale is subpixel too.
    let amplitude = JOINT_MODULATION_MEAN + (raw_amplitude - JOINT_MODULATION_MEAN) * modulation_w;
    let damplitude = raw_damplitude * modulation_w;
    let amplitude_mean_square = JOINT_MODULATION_MEAN_SQUARE + (raw_amplitude * raw_amplitude - JOINT_MODULATION_MEAN_SQUARE) * modulation_w;

    let u = phase - floor(phase);
    let centre_sign = select(-1.0, 1.0, u < 0.5);
    let distance = select(1.0 - u, u, u < 0.5);
    let half_cycles = 0.5 * width / spacing;
    let x = clamp(1.0 - distance / half_cycles, 0.0, 1.0);
    let profile = x * x * (3.0 - 2.0 * x);
    let negative_dprofile = 6.0 * x * (1.0 - x) * centre_sign / half_cycles;
    let effective_depth = depth * strength;
    let crest = dphase * (effective_depth * w * amplitude * negative_dprofile);
    let modulation_term = damplitude * (-effective_depth * w * profile);
    let gradient = crest + modulation_term;
    let folded = (1.0 - w * w) * effective_depth * effective_depth * amplitude_mean_square * 4.8 / (width * spacing);
    let mean_profile = 0.5 * width / spacing;
    let filtered_peak = strength * amplitude * (mean_profile * (1.0 - w) + profile * w);
    return JointDetail(gradient, filtered_peak, folded);
}

// Evaluate one limestone material. `input` supplies render-space frame/ids; `point` is stable
// material-frame position with explicit screen derivatives and alone feeds procedural detail.
fn evaluate_limestone(input: SurfaceInput, point: Dual3, p: LimestoneParams) -> SurfaceSample {
    let n = rock_normalize_or(input.normal, vec3f(0.0, 0.0, 1.0));
    let frame = rock_bedding_frame(p.bedding_normal, p.joint_reference);
    let bn = frame.bedding;
    let j0 = frame.joint0;
    let j1 = frame.joint1;
    let pos = point.v;
    let footprint = rock_footprint(point);
    var gradient = vec3f(0.0);
    var folded = 0.0;

    let bed_w = material_filter_weight(p.bedding_spacing_m, rock_directional_footprint(point, bn));
    let warp_scale = max(p.bedding_spacing_m * 3.0, 1e-6);
    let inv_bedding_spacing = material_refined_reciprocal(p.bedding_spacing_m);
    let inv_warp_scale = material_refined_reciprocal(warp_scale);
    // Subpixel bedding phase cannot affect colour or normals; skip its lattice work.
    var bed_phase = 0.0;
    var bed_dphase = vec3f(0.0);
    if bed_w > 0.0 {
        let warp = material_noise3(pos * inv_warp_scale, p.seed ^ 0x1b735929u);
        bed_phase = dot(pos, bn) * inv_bedding_spacing + 0.35 * (warp.value * 2.0 - 1.0);
        bed_dphase = bn * inv_bedding_spacing + warp.gradient * (2.0 * 0.35 * inv_warp_scale);
    }
    let bed_wave = material_periodic_cos_turns(bed_phase);
    gradient += bed_dphase * (p.bedding_relief_m * bed_w * ROCK_TAU * bed_wave);
    let bed_slope_rms = p.bedding_relief_m * ROCK_TAU / p.bedding_spacing_m;
    folded += (1.0 - bed_w * bed_w) * bed_slope_rms * bed_slope_rms * 0.5;

    let joint0 = rock_joint_detail(pos, j0, p.joint_spacing_m, p.joint_width_m, p.joint_depth_m, p.joint_strength, p.joint_jitter, rock_directional_footprint(point, j0), footprint, p.seed ^ 0x3fa109c7u);
    let joint1 = rock_joint_detail(pos, j1, p.joint_spacing_m * 1.37, p.joint_width_m, p.joint_depth_m * 0.8, p.joint_strength * 0.65, p.joint_jitter * 1.13, rock_directional_footprint(point, j1), footprint, p.seed ^ 0x67b2e1d3u);
    gradient += joint0.gradient + joint1.gradient;
    folded += joint0.folded_slope_variance + joint1.folded_slope_variance;

    if p.grain_height_m > 0.0 && p.grain_octaves > 0u {
        let grain = material_filtered_fbm3(pos, footprint, p.grain_scale_m, p.grain_height_m, p.grain_octaves, p.seed ^ 0x529ec41du);
        gradient += grain.gradient;
        folded += grain.folded_slope_variance;
    }

    var tangent_slope = gradient - n * dot(gradient, n);
    let slope_len = length(tangent_slope);
    if slope_len > MAX_HEIGHTFIELD_SLOPE {
        tangent_slope *= MAX_HEIGHTFIELD_SLOPE / slope_len;
    }
    let shading_n = rock_normalize_or(n - tangent_slope, n);
    let raw_t = input.tangent.xyz - shading_n * dot(input.tangent.xyz, shading_n);
    let shading_t = select(rock_orthogonal(shading_n), normalize(raw_t), dot(raw_t, raw_t) > 1e-12);

    var s = surface_default(input.position.v, shading_n, shading_t);
    s.geom.geometric_normal = n;
    s.geom.coat_normal = n;
    s.geom.opacity = input.color.a;
    s.geom.thin_walled = false;

    let weather_w = material_filter_weight(p.weathering_scale_m, footprint);
    let mineral = material_noise3(pos * (material_refined_reciprocal(p.weathering_scale_m)), p.seed ^ 0x23ac77d1u);
    let oxide_noise = material_noise3(pos * (material_refined_reciprocal(p.weathering_scale_m * 0.63)), p.seed ^ 0x6d3190abu);
    let mineral_c = (mineral.value * 2.0 - 1.0) * weather_w;
    let oxide_positive = max(oxide_noise.value * 2.0 - 1.0, 0.0);
    let oxide_c = OXIDE_POSITIVE_MEAN + (oxide_positive - OXIDE_POSITIVE_MEAN) * weather_w;
    let bed_tone = material_periodic_sin_turns(bed_phase) * bed_w;
    let crack_peak = min(joint0.filtered_peak + joint1.filtered_peak, 1.0);
    var color = p.base_color * input.color.rgb;
    color *= vec3f(1.0) + vec3f(p.weathering_strength * 0.35 * mineral_c + p.bedding_tone * bed_tone);
    color += vec3f(0.10, 0.045, -0.025) * (p.weathering_strength * oxide_c);
    color *= vec3f(1.0 - p.joint_darkening * crack_peak);
    s.base.color = clamp(color, vec3f(0.0), vec3f(1.0));
    s.base.metalness = 0.0;
    s.base.diffuse_roughness = 0.48;
    s.base.porosity = 0.25;
    s.base.specular_weight = 1.0;
    s.base.specular_color = vec3f(1.0);
    let roughness_variation = 0.09 * mineral_c + 0.18 * crack_peak;
    s.base.specular_roughness = clamp(material_folded_roughness(clamp(p.roughness + roughness_variation, 0.0, 1.0), folded), 0.0, 1.0);
    s.base.specular_anisotropy = 0.0;
    s.base.specular_ior = 1.52;
    s.ids.material = input.material;
    s.ids.instance = input.instance;
    s.profile = 0u;
    return s;
}

struct RockEval {
    sample: SurfaceSample,
    cavity: f32,
    micro: RockMicroRelief,
}

// Light-independent stepped-bed and fracture relief profile exported by `evaluate_rock_surface`
// for shared direct-light directional micro-shadowing in `rock_directional_micro_visibility`.
// `bn` is in the same evaluation frame as the returned shading normals; callers lighting in a
// different frame transform it exactly like `geom.normal`.
struct RockMicroRelief {
    // Outward seam-to-face relief amplitude of the stepped bed profile in metres (0 = flat).
    bed_h: f32,
    // Thickness of the enclosing bed in metres.
    thick: f32,
    // Fractional coordinate within the bed in [0, 1] (0/1 = parting seams).
    f: f32,
    // Fracture crevice depth fraction in [0, 1] at the point.
    crevice: f32,
    // Bedding plane normal in the material evaluation frame.
    bn: vec3f,
}

struct StrataDetail {
    gradient: vec3f,
    tone: f32,
    cavity: f32,
    resistance: f32,
    bed_hue: f32,
    folded_slope_variance: f32,
    // Stepped-slab profile parameters of the enclosing bed: `bed_h` metres of seam-to-face
    // relief over thickness `thick` metres, fractional bed coordinate `f`, and `seam_d` the
    // recessed parting-seam depth fraction governing crevice cavity and debris shelving.
    bed_h: f32,
    thick: f32,
    f: f32,
    seam_d: f32,
    // Massive quiet unit fraction (0 = fully banded, 1 = broad planar slab).
    massive: f32,
    // Lithological resistance of the enclosing macro formation.
    formation_res: f32,
}


struct VoronoiCell {
    edge_dist: f32,
    edge_dir: vec3f,
    cell_hash: u32,
    neighbor_hash: u32,
    cell_offset: vec3f,
}

// Fast 8-tap 2x2x2 cellular Voronoi with bounded jitter (+/- 0.22) so F1 is globally exact
// and F2 is exact across every fracture edge (edge_dist < 0.35), avoiding 27-tap cost.
fn rock_voronoi_cell(p: vec3f, jitter: f32, seed: u32) -> VoronoiCell {
    let base = vec3i(floor(p - vec3f(0.5)));
    let j = clamp(jitter, 0.0, 1.0) * 0.22;
    let scale = j / 511.5;
    let offset = vec3f(0.5 - j);
    var d1 = 1e9;
    var d2 = 1e9;
    var v1 = vec3f(0.0);
    var v2 = vec3f(0.0);
    var h1 = 0u;
    var h2 = 0u;
    for (var dz = 0; dz <= 1; dz++) {
        for (var dy = 0; dy <= 1; dy++) {
            for (var dx = 0; dx <= 1; dx++) {
                let c = base + vec3i(dx, dy, dz);
                let h = material_hash3i(c.x, c.y, c.z, seed);
                let site = vec3f(c) + offset + vec3f(
                    f32(h & 1023u),
                    f32((h >> 10u) & 1023u),
                    f32((h >> 20u) & 1023u),
                ) * scale;
                let diff = site - p;
                let dist2 = dot(diff, diff);
                if dist2 < d1 {
                    d2 = d1;
                    v2 = v1;
                    h2 = h1;
                    d1 = dist2;
                    v1 = diff;
                    h1 = h;
                } else if dist2 < d2 {
                    d2 = dist2;
                    v2 = diff;
                    h2 = h;
                }
            }
        }
    }
    // Perpendicular distance to the Voronoi bisector plane between F1 and F2.
    let sep = v2 - v1;
    let sep_len = length(sep);
    let edge_dir = select(vec3f(0.0, 0.0, 1.0), sep / sep_len, sep_len > 1e-3);
    let edge_dist = select(1.0, max(0.5 * (d2 - d1) / sep_len, 0.0), sep_len > 1e-3);
    return VoronoiCell(edge_dist, edge_dir, h1, h2, v1);
}

fn rock_strata_horizon(i: i32, seed: u32) -> f32 {
    let u = material_hash_unit(material_hash3i(i, 11, 23, seed));
    return f32(i) + 0.54 * (u - 0.5);
}

// Stepped-slab protrusion profile P(f) of one resistant bed and its derivative dP/df:
// P = 0 in the recessed parting-seam grooves at bed boundaries (f = 0 and f = 1), rising
// smoothly to P = 1 across the proud slab face. The lower transition (0 → 0.15) is the sharper
// undercut beneath the slab's lower lip; the wider upper transition (0.76 → 1.0) is the
// weathered tread shoulder rolling into the seam above. Shared by the shading-normal gradient
// and `rock_directional_micro_visibility` so geometry and direct-light shadowing agree exactly.
fn rock_bed_protrusion(f: f32) -> vec2f {
    if f < 0.15 {
        let u = f / 0.15;
        return vec2f(u * u * (3.0 - 2.0 * u), 6.0 * u * (1.0 - u) / 0.15);
    }
    if f > 0.76 {
        let u = (f - 0.76) / 0.24;
        return vec2f(1.0 - u * u * (3.0 - 2.0 * u), -6.0 * u * (1.0 - u) / 0.24);
    }
    return vec2f(1.0, 0.0);
}

// Non-stationary two-tier stratigraphic column along `bn` (geological formations of 12–80 m
// variable thickness: massive cliff units, blocky caprock benches, laminated shale slopes),
// with planar tectonic bedding, recessed parting seams, and resistant stepped-slab bed relief.
fn rock_strata_detail(
    pos: vec3f,
    bn: vec3f,
    spacing: f32,
    relief: f32,
    tone_amp: f32,
    strength: f32,
    darkening: f32,
    formation_scale_m: f32,
    joint_spacing_m: f32,
    joint_strength: f32,
    footprint_bn: f32,
    seed: u32,
) -> StrataDetail {
    if strength <= 0.0 || spacing <= 0.0 {
        return StrataDetail(vec3f(0.0), 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, spacing, 0.5, 0.0, 0.0, 0.5);
    }
    let fp_dir = max(footprint_bn, 1e-4);
    let bed_w = material_filter_weight(spacing, fp_dir);
    var gradient = vec3f(0.0);
    var tone = 0.0;
    var cavity = 1.0 - 0.045 * darkening * strength;
    var resistance = 0.5;
    var bed_hue = 0.0;
    var bed_h_out = 0.0;
    var thick_out = spacing;
    var f_out = 0.5;
    var seam_d_out = 0.0;
    var massive_out = 0.0;
    var form_res_out = 0.5;
    if bed_w > 0.0 {
        let b_raw = dot(pos, bn);
        let fs = max(formation_scale_m, spacing * 2.4);

        // Tier 1: macro geological formations of variable thickness and lithology.
        let s_f_raw = b_raw / fs;
        var layer_f = i32(floor(s_f_raw));
        if s_f_raw < rock_strata_horizon(layer_f, seed ^ 0x51f0b31du) {
            layer_f -= 1;
        } else if s_f_raw >= rock_strata_horizon(layer_f + 1, seed ^ 0x51f0b31du) {
            layer_f += 1;
        }
        let fh0 = rock_strata_horizon(layer_f, seed ^ 0x51f0b31du);
        let fh1 = rock_strata_horizon(layer_f + 1, seed ^ 0x51f0b31du);
        let thick_f = max(fh1 - fh0, 0.22) * fs;

        let hf = material_hash3i(layer_f, 5, 13, seed ^ 0xc2b2ae35u);
        let u_type = material_hash_unit(hf);
        let unit = select(select(1u, 2u, u_type < 0.24), 0u, u_type < 0.68);
        let u_thick = material_hash_unit(hf ^ 0x9e3779b9u);
        let u_res = material_hash_unit(hf ^ 0x85ebca6bu);
        let thick_mul = mix(0.40, 2.75, u_thick * u_thick);
        let res_base = select(select(0.82, 0.26, unit == 2u), 0.55, unit == 1u);
        let form_res = clamp(res_base + 0.24 * (u_res - 0.5), 0.05, 0.98);
        let massive = select(select(0.88, 0.0, unit == 2u), 0.10, unit == 1u);

        // Tier 2: bed spacing and lithology inside the formation.
        let bed_sp = spacing
            * select(select(4.4, 0.52, unit == 2u), 1.05, unit == 1u)
            * mix(0.72, 1.42, material_hash_unit(hf ^ 0x27d4eb2du));
        let inv_bed_sp = material_refined_reciprocal(max(bed_sp, 1e-4));
        let bed_wl = material_filter_weight(bed_sp, fp_dir);

        let bed_raw = b_raw * inv_bed_sp;
        var layer = i32(floor(bed_raw));
        if bed_raw < rock_strata_horizon(layer, seed ^ 0x91e10da5u) {
            layer -= 1;
        } else if bed_raw >= rock_strata_horizon(layer + 1, seed ^ 0x91e10da5u) {
            layer += 1;
        }
        let h0 = rock_strata_horizon(layer, seed ^ 0x91e10da5u);
        let h1 = rock_strata_horizon(layer + 1, seed ^ 0x91e10da5u);
        let thick = max(h1 - h0, 1e-4) * bed_sp;
        let f = clamp((bed_raw - h0) / max(h1 - h0, 1e-4), 0.0, 1.0);

        let hb = material_hash3i(layer, 17, 31, seed ^ 0x4f1bbcdcu);
        resistance = clamp(mix(material_hash_unit(hb), form_res, 0.72), 0.05, 0.98);

        let base_tone = material_hash_unit(hb ^ 0x9e3779b9u);
        let form_tone = material_hash_unit(hf ^ 0x517cc1b7u);
        tone = (mix(base_tone, form_tone, 0.62) * 2.0 - 1.0) * tone_amp * strength * bed_wl;
        let hue_bias = select(select(0.0, -0.34, unit == 2u), 0.32, unit == 1u);
        bed_hue = clamp(
            (mix(material_hash_unit(hb ^ 0x517cc1b7u), 0.5 + hue_bias, 0.34) * 2.0 - 1.0) * strength * bed_wl,
            -1.0,
            1.0,
        );

        // Exact stepped-slab bed relief: outward protrusion H = bed_h · P(f) in metres whose
        // planar central face stands proud of recessed parting grooves. The shading gradient
        // dH/dx along the bedding axis projects onto the surface tangent below, so its in-plane
        // magnitude and direction agree with the profile sampled by directional micro-shadowing.
        let erosion = darkening * (1.0 - resistance);
        let bed_h = relief * strength
            * (0.24 + 0.98 * resistance)
            * clamp(thick / max(spacing, 1e-4), 0.5, 1.9)
            * (0.45 + 0.85 * bed_wl);
        let protr = rock_bed_protrusion(f);
        gradient = bn * (bed_h * protr.y / max(thick, 1e-4)) * bed_wl;

        let d_seam = min(f, 1.0 - f) * thick;
        let seam_w = max(0.055 * thick, 0.045 * spacing);
        let seam_t = clamp(1.0 - d_seam / seam_w, 0.0, 1.0);
        let seam_prof = seam_t * seam_t * (3.0 - 2.0 * seam_t);
        seam_d_out = clamp((0.12 + 0.75 * erosion + 1.9 * bed_h / max(thick, 0.3)) * strength * (0.55 + 0.65 * bed_wl), 0.0, 0.92);
        cavity = clamp(1.0 - mix(0.045 * darkening * strength, seam_prof * seam_d_out, bed_wl), 0.16, 1.0);

        bed_h_out = bed_h;
        thick_out = thick;
        f_out = f;
        massive_out = massive;
        form_res_out = form_res;
        // Massive formations keep a moderate large-scale tonal shift so broad units still read
        // as distinct rock packages rather than uniform plastic.
        tone *= mix(1.0, 0.52, massive);
    }
    let bed_rms = relief * strength * 2.4 / max(spacing, 1e-4);
    let folded = (1.0 - bed_w * bed_w) * bed_rms * bed_rms;
    return StrataDetail(gradient, tone, cavity, resistance, bed_hue, folded, bed_h_out, thick_out, f_out, seam_d_out, massive_out, form_res_out);
}

// Evaluates a generalized 3D rock surface with piecewise-planar Voronoi fracture facets,
// non-periodic stratigraphic beds, gravity runoff weathering, and cavity occlusion.
fn evaluate_rock_surface(input: SurfaceInput, point: Dual3, d: RockDescriptorGpu) -> RockEval {
    let n = rock_normalize_or(input.normal, vec3f(0.0, 0.0, 1.0));
    let frame = rock_bedding_frame(d.bedding_normal, d.joint_reference);
    let bn = frame.bedding;
    let j0 = frame.joint0;
    let j1 = frame.joint1;
    let pos = point.v;
    let footprint = rock_footprint(point);

    // Coordinate projection into the rock's structural fabric frame (j0, j1, bn).
    let q = vec3f(dot(pos, j0), dot(pos, j1), dot(pos, bn));
    let q_dx = vec3f(dot(point.dx, j0), dot(point.dx, j1), dot(point.dx, bn));
    let q_dy = vec3f(dot(point.dy, j0), dot(point.dy, j1), dot(point.dy, bn));
    let fabric_to_mat = mat3x3f(j0, j1, bn);

    // Structural fabric anisotropy in `(j0, j1, bn)`.
    var scale_mult = vec3f(1.0, 1.05, 1.35);
    if d.fabric_kind == 1u {
        scale_mult = vec3f(0.85, 0.95, 1.05);
    } else if d.fabric_kind == 2u {
        scale_mult = vec3f(0.95, 0.95, 0.75);
    } else if d.fabric_kind == 3u {
        scale_mult = vec3f(0.85, 1.0, 1.85);
    } else if d.fabric_kind == 4u {
        scale_mult = vec3f(1.4, 1.4, 1.4);
    }
    let fp_fabric = max(length(q_dx * scale_mult), length(q_dy * scale_mult));

    // Shared macro and meso 3D lattice noises in anisotropic fabric space (reused across strata warp,
    // ridged-multifractal fractures, basalt clustering, weathering, and oxidation).
    let macro_s = max(d.weathering_scale_m, 4.0);
    let inv_macro_s = material_refined_reciprocal(macro_s);
    let macro_w = material_filter_weight(macro_s, fp_fabric);
    var mn = Noise3(0.5, vec3f(0.0));
    var macro_val = 0.5;
    var macro_grad = vec3f(0.0);
    if macro_w > 0.0 {
        mn = material_noise3(q * (scale_mult * inv_macro_s), d.seed ^ 0x23ac77d1u);
        let mng = vec3f(mn.gradient.x, mn.gradient.y, mn.gradient.z);
        macro_val = 0.5 + (mn.value - 0.5) * macro_w;
        macro_grad = fabric_to_mat * (mng * (scale_mult * inv_macro_s * macro_w));
    }

    let meso_s = max(d.joint_spacing_m * 1.45, 1.4);
    let inv_meso_s = material_refined_reciprocal(meso_s);
    let meso_noise_w = material_filter_weight(meso_s, fp_fabric);
    var mn2 = Noise3(0.5, vec3f(0.0));
    var meso_val = 0.5;
    var meso_grad = vec3f(0.0);
    if meso_noise_w > 0.0 {
        mn2 = material_noise3(q * (scale_mult * inv_meso_s), d.seed ^ 0x91e10da5u);
        let m2g = vec3f(mn2.gradient.x, mn2.gradient.y, mn2.gradient.z);
        meso_val = 0.5 + (mn2.value - 0.5) * meso_noise_w;
        meso_grad = fabric_to_mat * (m2g * (scale_mult * inv_meso_s * meso_noise_w));
    }

    var strata_bn = bn;
    var strata_pos = pos;
    if d.fabric_kind == 3u {
        // Foliated metamorphic: fold bedding coordinate using shared macro noise.
        strata_pos += bn * ((macro_val - 0.5) * d.bedding_spacing_m * 0.38);
        strata_bn = rock_normalize_or(bn + macro_grad * (d.bedding_spacing_m * 0.38), bn);
    }

    // Broad planar tectonic bedding with long-wavelength coherent fold dip and discrete
    // master-fault step offsets (no isotropic Perlin woodgrain wobble).
    let fold_amp = select(0.55, 1.15, d.formation_scale_m > 0.0);
    let fold_off = bn * ((macro_val - 0.5) * fold_amp);
    let jv = rock_normalize_or(j0 * 0.68 + j1 * 0.72, j0);
    let fs_m = max(d.joint_spacing_m * 9.5, 42.0);
    let s_f = dot(pos, jv) / fs_m + (macro_val - 0.5) * 0.30;
    let q_t = clamp((s_f - floor(s_f) - 0.5) * 5.5, -1.0, 1.0);
    let fault_step = bn * (sign(s_f - floor(s_f) - 0.5) * q_t * q_t * (3.0 - 2.0 * abs(q_t)) * d.bedding_relief_m * 2.4);
    strata_pos = pos + fold_off + fault_step;

    // 1. Non-stationary two-tier stratigraphic column (formations of 12–80 m variable thickness).
    let strata = rock_strata_detail(
        strata_pos,
        strata_bn,
        d.bedding_spacing_m,
        d.bedding_relief_m,
        d.bedding_tone,
        d.bedding_strength,
        d.joint_darkening,
        d.formation_scale_m,
        d.joint_spacing_m,
        d.joint_strength,
        rock_directional_footprint(point, strata_bn),
        d.seed,
    );

    var gradient = strata.gradient;
    var folded = strata.folded_slope_variance;
    var cavity = strata.cavity;
    var facet_tone = 0.0;
    var convex_spall = 0.0;
    var vor_crevice = 0.0;

    let wall = material_smoothstep(0.15, 0.65, 1.0 - abs(dot(n, bn)));
    let sharp = (0.35 + 0.65 * d.angularity) * d.joint_strength;
    let mn_world = Noise3(mn.value, fabric_to_mat * (vec3f(mn.gradient.x, mn.gradient.y, mn.gradient.z) * scale_mult));
    let mn2_world = Noise3(mn2.value, fabric_to_mat * (vec3f(mn2.gradient.x, mn2.gradient.y, mn2.gradient.z) * scale_mult));

    // 2. Unified anisotropic ridged-multifractal fracture field, coupled to macro tectonic
    // strain damage belts so broad quiet planar slabs contrast against heavily shattered zones.
    // Brittle stratified rock is dominated by planar joint-block facets and stepped bedding,
    // not continuous wormy ridge undulation: `facet_dominance` suppresses the isotropic ridged
    // field as bedding and angularity rise, while massive rounded rock keeps its full amplitude.
    let massive = 1.0 - d.bedding_strength * 0.75;
    let facet_dominance = d.bedding_strength * d.angularity;
    let worm0_scale = 1.0 - 0.78 * facet_dominance;
    let worm1_scale = 1.0 - 0.88 * facet_dominance;
    let oct0_amp = macro_s * (0.20 + 0.18 * massive) * sharp * worm0_scale;
    // Macro/meso intrafacet relief is rounded billowing of weathered joint faces, NOT ridged
    // noise: ridged fields synthesize connected contour-parallel crease networks (the classic
    // fingerprint/brain artifact) no matter how small the amplitude, because the creases are
    // the field's zero-crossings. Crack networks belong to the Voronoi/master-joint systems.
    let oct0_grad = mn_world.gradient * (inv_macro_s * macro_w * oct0_amp);
    let oct0_val = mn.value;
    let oct1_amp = meso_s * (0.15 + 0.16 * massive) * sharp * worm1_scale;
    let oct1_mask = mix(0.55, 1.0, oct0_val);
    let oct1_grad = mn2_world.gradient * (inv_meso_s * meso_noise_w * oct1_mask * oct1_amp);
    let oct1_val = mn2.value;

    let fine_scale = clamp(d.grain_scale_m * 0.14, 0.08, 1.6);
    let fine_inv = material_refined_reciprocal(fine_scale);
    let fine_w = material_filter_weight(fine_scale, fp_fabric);
    // Intra-facet granular disintegration and case-hardening undulation: rounded, statistically
    // isotropic weathering relief — physically distinct from fracture structure, so it uses
    // plain value noise rather than ridged noise (ridged fields synthesize connected linear
    // crack networks, which is what the Voronoi/master-joint systems already own).
    var oct2_grad = vec3f(0.0);
    var oct2_val = 0.5;
    var oct2_rms = 0.0;
    let oct2_amp = fine_scale * (0.045 * (0.4 + 0.6 * d.angularity) + clamp(d.grain_height_m * 0.5, 0.008, 0.05));
    if d.grain_octaves > 0u && fine_w > 0.01 {
        let fn2 = material_noise3(q * (scale_mult * fine_inv), d.seed ^ 0x529ec41du);
        let fn2_world = Noise3(fn2.value, fabric_to_mat * (vec3f(fn2.gradient.x, fn2.gradient.y, fn2.gradient.z) * scale_mult));
        let a2 = fine_w * mix(0.55, 1.0, oct1_val) * oct2_amp;
        oct2_grad = fn2_world.gradient * (fine_inv * a2);
        oct2_val = fn2.value;
        oct2_rms = 0.29 * a2 * fine_inv;
    }

    var oct3_grad = vec3f(0.0);
    var oct3_folded = 0.0;
    let close_s = clamp(fine_scale * 0.28, 0.04, 0.25);
    let close_inv = material_refined_reciprocal(close_s);
    // Sharp angular mineral grit is preserved farther out so mid-range walls stay crisp instead
    // of airbrushed; remaining subpixel slope variance folds into diffuse/specular roughness.
    let close_w = select(0.0, material_filter_weight(close_s, fp_fabric), footprint < 0.75 && d.grain_octaves > 0u);
    let close_amp = close_s * 0.05;
    if close_w > 0.01 {
        let fn3 = material_noise3(q * (scale_mult * close_inv), d.seed ^ 0x1a9d4e73u);
        let fn3_world = Noise3(fn3.value, fabric_to_mat * (vec3f(fn3.gradient.x, fn3.gradient.y, fn3.gradient.z) * scale_mult));
        oct3_grad = fn3_world.gradient * (close_inv * close_w * mix(0.55, 1.0, oct2_val) * close_amp);
    }
    let close_rms = 0.29 * close_amp * close_inv;
    oct3_folded = (1.0 - close_w * close_w) * close_rms * close_rms;

    // Sparse solution pitting / granular-disintegration hollows: isolated smooth-walled pits a
    // few grain-widths across, strongest in porous rock on faces that hold moisture. Kept
    // isolated (high threshold) so the surface never reads as a connected wormy network.
    var pit_cavity = 0.0;
    var pit_grad = vec3f(0.0);
    let pit_w = fine_w * wall * clamp(d.porosity * 2.6, 0.0, 1.0) * (0.4 + 0.6 * d.bedding_strength);
    if pit_w > 0.01 {
        let pw = material_smoothstep(0.62, 0.88, oct2_val) * pit_w;
        let pit_depth = clamp(d.grain_height_m * 6.0, 0.02, 0.22);
        // The hollow normal tilt derives from the underlying granular gradient amplified around
        // pit centres, so pits read as shallow smooth bowls rather than sharp noise spikes.
        pit_grad = oct2_grad * (pw * 2.0);
        pit_cavity = pw * clamp(pit_depth * 4.0 / max(fine_scale, 0.05), 0.0, 0.55);
    }

    if d.fabric_kind == 2u {
        // Columnar volcanic: clean vertical Voronoi prisms + irregular ridged entablature breakup.
        let vor_scale = vec3f(0.85, 0.85, 0.04);
        let q_aniso = q * vor_scale;
        let fp_aniso = max(length(q_dx * vor_scale), length(q_dy * vor_scale));
        let macro_sp = max(d.joint_spacing_m * 1.35, 1.1);
        let vor_w = material_filter_weight(macro_sp, fp_aniso);
        let tilt_scale = 0.30 * (0.25 + 0.75 * d.angularity) * d.joint_strength;
        let crevice_w_frac = clamp(d.joint_width_m / macro_sp + 0.015, 0.02, 0.10);
        let colonnade = material_smoothstep(0.32, 0.72, strata.resistance);
        let col_wall = material_smoothstep(0.42, 0.82, 1.0 - abs(dot(n, bn)));
        let col_mask = col_wall * mix(0.24, 1.0, colonnade);
        let lateral_warp = mix(0.45, 0.08, colonnade);
        let warp_vec = vec3f((macro_val - 0.5) * lateral_warp, (meso_val - 0.5) * lateral_warp, (macro_val + meso_val) * 0.5 - 0.5) * 0.65
            + meso_grad * 0.25;
        let crack_open = mix(0.06, 0.82, material_smoothstep(0.28, 0.76, macro_val)) * col_mask;
        if vor_w > 0.0 {
            let inv_m = material_refined_reciprocal(macro_sp);
            let cell = rock_voronoi_cell(q_aniso * inv_m + warp_vec, 0.92, d.seed ^ 0x3fa109c7u);
            let tx = f32(cell.cell_hash & 255u) / 127.5 - 1.0;
            let ty = f32((cell.cell_hash >> 8u) & 255u) / 127.5 - 1.0;
            let tz = f32((cell.cell_hash >> 16u) & 255u) / 127.5 - 1.0;
            gradient += fabric_to_mat * (vec3f(tx, ty, tz) * (tilt_scale * vor_w));

            let cw = crevice_w_frac * (0.55 + 0.75 * crack_open);
            let ct = clamp(1.0 - cell.edge_dist / cw, 0.0, 1.0);
            let c_prof = ct * ct * (3.0 - 2.0 * ct);
            let d_cprof = 6.0 * ct * (1.0 - ct) / cw;
            let edge_local = vec3f(cell.edge_dir.x, cell.edge_dir.y, cell.edge_dir.z) * vor_scale;
            let edge_world = rock_normalize_or(fabric_to_mat * edge_local, j0);
            gradient += edge_world * (d.joint_depth_m * inv_m * 2.1 * d.joint_strength * vor_w * crack_open * d_cprof);

            let step_diff = material_hash_unit(cell.cell_hash) - material_hash_unit(cell.neighbor_hash);
            let bevel_t = clamp(1.0 - cell.edge_dist / clamp(cw * 2.4, 0.08, 0.26), 0.0, 1.0);
            gradient += edge_world * (step_diff * bevel_t * 1.45 * d.angularity * vor_w * (0.35 + 0.65 * crack_open));
            cavity *= clamp(1.0 + min(step_diff, 0.0) * 0.55 * bevel_t * vor_w, 0.38, 1.0);
            convex_spall = max(convex_spall, max(step_diff, 0.0) * bevel_t * vor_w);

            facet_tone += (f32((cell.cell_hash >> 24u) & 255u) / 127.5 - 1.0) * 0.14 * vor_w;
            vor_crevice = c_prof * crack_open * vor_w * d.joint_strength * (0.45 + 0.55 * abs(step_diff));
        }
        gradient += oct0_grad * ((1.0 - col_mask) * 0.85) + oct1_grad * 0.70 + oct2_grad + oct3_grad;
        let r0_rms = 0.35 * oct0_amp * ((1.0 - col_mask) * 0.85) * inv_macro_s;
        let r1_rms = 0.35 * oct1_amp * 0.70 * inv_meso_s;
        let vor_rms = tilt_scale * 0.58;
        folded += (1.0 - vor_w * vor_w) * vor_rms * vor_rms
            + (1.0 - macro_w * macro_w) * r0_rms * r0_rms
            + (1.0 - meso_noise_w * meso_noise_w) * r1_rms * r1_rms
            + (1.0 - fine_w * fine_w) * oct2_rms * oct2_rms
            + oct3_folded;
        let basalt_crev = vor_crevice;
        cavity *= clamp(1.0 - d.joint_darkening * 1.75 * basalt_crev, 0.16, 1.0);
    } else if d.joint_strength > 0.0 || d.grain_octaves > 0u {
        // Bed-bounded piecewise-planar joint blocks (stratified) and massive conjugate shear
        // planes (plutonic/metamorphic): crisp planar facets terminating cleanly at bed seams.
        // Tectonic strain damage belts modulate fracture intensity around a present-everywhere
        // baseline: joints and planar facets exist across the whole wall (real cliffs are
        // ubiquitously jointed), while the belts push some zones toward shattered breccia and
        // others toward quiet unbroken slabs.
        var damage = clamp(0.42 + (meso_val * 2.0 - 1.0) * 0.55 * meso_noise_w + (macro_val * 2.0 - 1.0) * 0.38 * macro_w, 0.0, 1.0);
        damage = damage * damage * (3.0 - 2.0 * damage);
        let thick_bed = max(strata.thick, 0.18);
        let dampen = mix(1.0, 0.42, strata.massive * clamp(d.formation_scale_m / 40.0, 0.0, 1.0));
        let js = clamp(d.joint_strength, 0.0, 1.0);
        let erosion = clamp(d.joint_darkening * (1.0 - 0.72 * strata.resistance) + 0.035, 0.0, 1.0);
        let z_sc = select(select(1.05, 2.1, d.fabric_kind == 3u), 1.0, d.fabric_kind == 4u);
        let vor_scale = vec3f(1.0, 1.0, z_sc);
        let pos_v = q * vor_scale;
        let fp_v = max(length(q_dx * vor_scale), length(q_dy * vor_scale));
        var damage_scale = damage;
        var sp = 0.0;
        var inv_sp = 0.0;
        var vor_w = 0.0;
        var cw_v = 0.0;
        var vor_seed = 0u;
        var tilt_scale = 0.0;
        var joint_eff = 0.0;
        var bed_face = 1.0;
        if d.fabric_kind == 0u {
            damage_scale = damage * dampen * (0.42 + 0.58 * strata.resistance) * (0.66 + 0.48 * meso_val);
            // Tectonic damage controls joint SPACING (mechanical stratigraphy): shattered belts
            // break into small dense blocks, quiet zones into large slabs — while facet tilts
            // and per-block tone of intact rock persist at full strength everywhere.
            let zone = floor(damage * 2.5 + 0.5) / 2.5;
            sp = max(thick_bed * select(mix(2.5, 0.9, zone), 2.8, strata.massive > 0.5), 0.28);
            inv_sp = material_refined_reciprocal(sp);
            vor_w = material_filter_weight(sp, fp_v) * wall;
            cw_v = vor_w * damage_scale * js * bed_face;
            vor_seed = ((u32(i32(floor(dot(strata_pos, bn) / thick_bed))) * 73856093u) ^ d.seed) ^ 0x2b1a49c7u;
            tilt_scale = 0.38 * (0.22 + 0.78 * d.angularity) * js;
            joint_eff = js;
        } else {
            damage_scale = damage * dampen;
            let zone = floor(damage * 2.5 + 0.5) / 2.5;
            sp = max(d.joint_spacing_m * select(2.4, 0.8, d.fabric_kind == 4u) * mix(1.6, 0.75, zone), 0.45);
            inv_sp = material_refined_reciprocal(sp);
            vor_w = material_filter_weight(sp, fp_v);
            let nb = 1.0 - abs(dot(n, bn));
            bed_face = select(1.0, material_smoothstep(0.06, 0.46, nb), d.fabric_kind == 3u);
            cw_v = vor_w * damage_scale * js * bed_face;
            vor_seed = d.seed ^ 0x7c3e9105u;
            tilt_scale = 0.22 * (0.22 + 0.78 * d.angularity) * js;
            joint_eff = js * 0.72;
        }
        let vor_active = vor_w * js * bed_face;
        if vor_active > 0.006 {
            let jitter = select(0.30, 0.82, d.fabric_kind != 0u);
            let cell = rock_voronoi_cell(pos_v * inv_sp, jitter, vor_seed);
            var tvec = vec3f(
                f32(cell.cell_hash & 255u) / 127.5 - 1.0,
                f32((cell.cell_hash >> 8u) & 255u) / 127.5 - 1.0,
                f32((cell.cell_hash >> 16u) & 255u) / 127.5 - 1.0,
            );
            // Joint-bounded facets tilt mostly within the bedding plane; rotation about the
            // bedding normal is small compared to the in-plane rake of the block faces.
            tvec = vec3f(tvec.x, tvec.y, tvec.z * 0.35);
            gradient += fabric_to_mat * (tvec * (tilt_scale * vor_active));

            // Per-edge dropout keyed on the identity of the two cells sharing each bisector
            // plane: many potential joint traces never open, so the network reads as
            // intermittent fracture segments rather than complete polygonal mudcrack tiling.
            let edge_id = material_hash_unit((cell.cell_hash ^ (cell.neighbor_hash * 0x9e3779b9u)) ^ vor_seed);
            let edge_open = material_smoothstep(0.24, 0.46, edge_id);
            let cw_frac = clamp((d.joint_width_m * (0.55 + 1.3 * edge_id) + 0.035) * inv_sp * 0.62, 0.025, 0.18);
            let ct = clamp(1.0 - cell.edge_dist / cw_frac, 0.0, 1.0) * edge_open;
            let c_prof = ct * ct * (3.0 - 2.0 * ct);
            let d_cprof = 6.0 * ct * (1.0 - ct) / max(cw_frac, 1e-4) * edge_open;
            let edge_world = rock_normalize_or(fabric_to_mat * vec3f(cell.edge_dir.x, cell.edge_dir.y, cell.edge_dir.z * z_sc), j0);
            gradient += edge_world * (d.joint_depth_m * inv_sp * 1.8 * cw_v * d_cprof);

            let step_diff = material_hash_unit(cell.cell_hash) - material_hash_unit(cell.neighbor_hash);
            let bevel_t = clamp(1.0 - cell.edge_dist / clamp(cw_frac * 2.3, 0.05, 0.24), 0.0, 1.0) * edge_open;
            gradient += edge_world * (step_diff * bevel_t * 1.35 * d.angularity * cw_v);
            cavity *= clamp(1.0 + min(step_diff, 0.0) * 0.50 * bevel_t * cw_v, 0.40, 1.0);
            convex_spall = max(convex_spall, max(step_diff, 0.0) * bevel_t * cw_v);

            vor_crevice = c_prof * cw_v * joint_eff * (0.42 + 0.58 * abs(step_diff));
            facet_tone += (f32((cell.cell_hash >> 24u) & 255u) / 127.5 - 1.0) * 0.10 * vor_active;
            cavity *= clamp(1.0 - erosion * 2.1 * vor_crevice, 0.16, 1.0);
        }

        gradient += oct0_grad + oct1_grad + oct2_grad + pit_grad + oct3_grad;
        let r0_rms = 0.35 * oct0_amp * inv_macro_s;
        let r1_rms = 0.35 * oct1_amp * inv_meso_s;
        let tilt_rms = tilt_scale * 0.55;
        folded += (1.0 - vor_w * vor_w) * tilt_rms * tilt_rms
            + (1.0 - macro_w * macro_w) * r0_rms * r0_rms
            + (1.0 - meso_noise_w * meso_noise_w) * r1_rms * r1_rms
            + (1.0 - fine_w * fine_w) * oct2_rms * oct2_rms
            + oct3_folded;

        cavity *= clamp(1.0 - pit_cavity, 0.30, 1.0);
        convex_spall = max(convex_spall, material_smoothstep(0.72, 0.95, oct0_val * oct1_val) * max(macro_w, meso_noise_w));
        facet_tone += (oct0_val - 0.5) * 0.10 * macro_w;

        // Sparse through-going master joints: long near-planar chimney fractures cutting
        // cleanly across the whole bed stack inside tectonic damage belts, in contrast to the
        // bed-bounded block joints above which terminate at every parting seam.
        let mj_spacing = max(d.joint_spacing_m * 13.0, 30.0);
        let mj_w = material_filter_weight(mj_spacing, fp_v);
        if mj_w > 0.01 && wall > 0.01 && js > 0.05 {
            let strike = vec2f(0.62, 0.78);
            let u_mj = (q.x * strike.x + q.y * strike.y) / mj_spacing;
            let cell_mj = floor(u_mj);
            let hmj = material_hash3i(i32(cell_mj), 37, 53, d.seed ^ 0x47a9f1b3u);
            let cpos = 0.30 + 0.40 * material_hash_unit(hmj ^ 0x9e3779b9u);
            let width_m = clamp(d.joint_width_m * (2.2 + 2.4 * material_hash_unit(hmj ^ 0x85ebca6bu)), 0.30, 1.6);
            let dist_m = abs(u_mj - cell_mj - cpos) * mj_spacing;
            // Cracks fade in and out over tens of metres along their vertical extent and are
            // strongest inside the macro damage belts.
            let zact = rock_value_noise2(vec2f(q.z / (mj_spacing * 0.9) + material_hash_unit(hmj) * 29.0, material_hash_unit(hmj ^ 0x27d4eb2du) * 11.0), d.seed ^ 0x1c9dc5a7u);
            let act = material_smoothstep(0.30, 0.62, zact) * (0.35 + 0.65 * damage) * select(0.55, 1.0, material_hash_unit(hmj) < 0.62);
            let ct_mj = clamp(1.0 - dist_m / width_m, 0.0, 1.0);
            let prof_mj = ct_mj * ct_mj * (3.0 - 2.0 * ct_mj);
            let mj = prof_mj * act * mj_w * wall * js;
            if mj > 0.004 {
                let side = select(1.0, -1.0, (u_mj - cell_mj - cpos) < 0.0);
                let strike_dir = rock_normalize_or(j0 * strike.x + j1 * strike.y, j0);
                let d_prof = 6.0 * ct_mj * (1.0 - ct_mj) / max(width_m, 1e-3);
                gradient += strike_dir * (side * d.joint_depth_m * 3.2 * mj_w * act * wall * js * d_prof);
                cavity *= clamp(1.0 - mj * (0.55 + 0.45 * erosion) * 1.6, 0.14, 1.0);
                vor_crevice = max(vor_crevice, mj * 0.85);
                facet_tone -= mj * 0.08;
            }
        }
    }

    // Project total relief gradient onto the geometric tangent plane.
    var tangent_slope = gradient - n * dot(gradient, n);
    let slope_len = length(tangent_slope);
    if slope_len > MAX_HEIGHTFIELD_SLOPE {
        tangent_slope *= MAX_HEIGHTFIELD_SLOPE / slope_len;
    }
    let shading_n = rock_normalize_or(n - tangent_slope, n);
    let raw_t = input.tangent.xyz - shading_n * dot(input.tangent.xyz, shading_n);
    let shading_t = select(rock_orthogonal(shading_n), normalize(raw_t), dot(raw_t, raw_t) > 1e-12);

    var s = surface_default(input.position.v, shading_n, shading_t);
    s.geom.geometric_normal = n;
    s.geom.coat_normal = n;
    s.geom.opacity = input.color.a;
    s.geom.thin_walled = false;

    // 4. Directional weathering, mineral phase contrast, runoff streaks, and Fe oxidation.
    var color = d.base_color * input.color.rgb;
    let mineral_c = (macro_val * 2.0 - 1.0) * macro_w;

    // Two-phase mineral speckling + meso feldspar/biotite mottle for phaneritic granite/gneiss.
    if d.grain_contrast > 0.0 {
        let speck_scale = clamp(d.grain_scale_m * 0.05, 0.02, 0.35);
        let speck_w = material_filter_weight(speck_scale, footprint);
        var speck = 0.5;
        if speck_w > 0.04 {
            speck = rock_value_noise3(pos * material_refined_reciprocal(speck_scale), d.seed ^ 0x4b1d2e93u);
        }
        var mottle = 0.5 + (speck - 0.5) * speck_w;
        if d.grain_contrast > 0.25 {
            let meso_sp_m = speck_scale * 4.5;
            let mw = material_filter_weight(meso_sp_m, footprint);
            var mm = 0.5;
            if mw > 0.04 {
                mm = rock_value_noise3(pos * material_refined_reciprocal(meso_sp_m), d.seed ^ 0x7c3e9105u);
            }
            mottle = mix(mottle, 0.5 + (mm - 0.5) * mw, 0.48);
        }
        let grain_mix = clamp(mottle, 0.0, 1.0) * d.grain_contrast * 0.52;
        color = mix(color, clamp(d.secondary_color * input.color.rgb, vec3f(0.0), vec3f(1.0)), grain_mix);

        // Diffusion-controlled iron redistribution (Liesegang-type cementation patchiness):
        // ferric staining in porous clastic rock is never uniform — it concentrates into
        // cm–dm rusty patches and bands while adjacent volumes bleach pale. This is the
        // dominant fine-scale albedo texture of real sandstone faces, and flat albedo detail
        // is what reads as crisp rock grain where smooth diffuse shading cannot.
        if d.fe_oxidation > 0.02 && d.porosity > 0.04 {
            let m2 = (mottle - 0.5) * 2.0;
            let stain_amt = material_smoothstep(0.10, 0.85, m2) * clamp(d.fe_oxidation + 0.15, 0.0, 1.0) * 0.42;
            let bleach_amt = material_smoothstep(0.10, 0.85, -m2) * clamp(d.fe_oxidation + 0.15, 0.0, 1.0) * 0.30;
            let stained = clamp(d.oxide_color * input.color.rgb, vec3f(0.0), vec3f(1.0));
            let bleached = mix(color, clamp(d.light_color * input.color.rgb, vec3f(0.0), vec3f(1.0)), 0.55);
            color = mix(color, stained, stain_amt);
            color = mix(color, bleached, bleach_amt);
        }
    }

    color *= vec3f(1.0 + d.weathering_strength * 0.28 * mineral_c + strata.tone + facet_tone);

    // Interbedded lithological separation: bright pale calcite/buff/felsic beds, iron-oxide
    // terracotta beds, and dark recessive shale/mafic parting seams, scaled by bed hue contrast.
    if abs(strata.bed_hue) > 1e-4 && d.bedding_strength > 0.0 {
        let h01 = clamp(strata.bed_hue * 0.5 + 0.5, 0.0, 1.0);
        var hue_col = mix(clamp(d.secondary_color * input.color.rgb, vec3f(0.0), vec3f(1.0)), clamp(d.base_color * input.color.rgb, vec3f(0.0), vec3f(1.0)), smoothstep(0.08, 0.48, h01));
        hue_col = mix(hue_col, clamp(d.oxide_color * input.color.rgb, vec3f(0.0), vec3f(1.0)), smoothstep(0.50, 0.78, h01));
        hue_col = mix(hue_col, clamp(d.light_color * input.color.rgb, vec3f(0.0), vec3f(1.0)), smoothstep(0.80, 0.97, h01));
        let hue_t = clamp(0.58 * abs(strata.bed_hue) * d.bedding_strength, 0.0, 0.72);
        color = mix(color, hue_col, hue_t);
    }
    color *= vec3f(1.0 + 0.16 * convex_spall);

    // Gravity-driven macro desert varnish / watercourse curtains: broad vertical manganese-iron
    // tapestries etching down steep resistant walls across dozens of beds.
    var curtain_mask = 0.0;
    var drip_mask = 0.0;
    if d.runoff_strength > 0.0 {
        let wall_var = wall * smoothstep(0.12, 0.58, strata.resistance);
        if wall_var > 0.004 {
            let var_w = max(d.joint_spacing_m * 6.2, 9.0);
            let x_seed = rock_value_noise2(vec2f(q.x * 0.007 + q.z * 0.0007, q.y * 0.006), d.seed ^ 0x9d2c4f71u);
            let warped_x = q.x + (x_seed - 0.5) * var_w * 0.55;
            let xr = warped_x / var_w;
            let yr = q.y / var_w;
            let zr = q.z / (var_w * 2.8);
            let sn0 = rock_value_noise2(vec2f(xr + zr * 0.4, yr), d.seed ^ 0x3fa109c7u);
            let sn1 = rock_value_noise2(vec2f(xr * 1.85 + zr * 1.35 + 3.7, yr * 1.85), d.seed ^ 0x67b2e1d3u);
            let sn_comb = clamp(sn0 * 0.62 + sn1 * 0.38, 0.0, 1.0);
            let col_cut = 1.0 - clamp(d.runoff_strength * 0.34, 0.0, 1.0);
            let col_dist = sn_comb - col_cut;
            if col_dist > 0.0 {
                let cw_var = (0.028 + 0.16 * sn1) / max(col_cut, 0.20);
                let ct_i = clamp(col_dist / max(cw_var, 1e-4), 0.0, 1.0);
                curtain_mask = ct_i * ct_i * (3.0 - 2.0 * ct_i) * wall_var;
            }
        }
        if curtain_mask > 0.001 {
            let varnish = curtain_mask * clamp(d.runoff_strength, 0.0, 1.0);
            let dark_col = clamp(mix(color * 0.42, clamp(d.oxide_color * input.color.rgb, vec3f(0.0), vec3f(1.0)) * 0.48, 0.55), vec3f(0.0), vec3f(1.0));
            color = mix(color, dark_col, clamp(varnish * (0.52 + 0.38 * d.fe_oxidation), 0.0, 0.86));
        }

        // Fine drip streaks: water runs straight down gravity-vertical paths on steep walls,
        // so streak intensity varies only with horizontal position — never along the vertical —
        // with a slow vertical fade where individual seeps wet or dry. Isotropic noise ridge
        // lines are physically wrong here: they meander into closed whorl contours.
        let erosion_w = clamp(d.joint_darkening * (1.0 - 0.72 * strata.resistance), 0.0, 1.0);
        if erosion_w > 0.02 {
            let dw = max(d.joint_spacing_m * 0.85, 0.45);
            let drip_w = material_filter_weight(dw, footprint);
            if drip_w > 0.01 {
                let sx = (pos.x * 0.83 + pos.y * 0.55) / dw;
                let cell_s = floor(sx);
                let hs = material_hash3i(i32(cell_s), 5, 91, d.seed ^ 0x811c9dc5u);
                let spos = 0.25 + 0.5 * material_hash_unit(hs ^ 0x9e3779b9u);
                let sw = 0.06 + 0.20 * material_hash_unit(hs ^ 0x85ebca6bu);
                let sd = clamp(1.0 - abs(sx - cell_s - spos) / max(sw, 1e-3), 0.0, 1.0);
                let prof = sd * sd * (3.0 - 2.0 * sd) * select(0.35, 1.0, material_hash_unit(hs) < 0.55);
                let fade = rock_value_noise2(vec2f(sx * 0.21, pos.z / (dw * 7.0)), d.seed ^ 0x529ec41du);
                drip_mask = prof * material_smoothstep(0.38, 0.72, fade) * wall * erosion_w * drip_w * (0.35 + 0.65 * strata.seam_d) * (0.35 + 0.65 * (1.0 - cavity));
            }
        }
        if drip_mask > 0.001 {
            let drip_t = drip_mask * d.runoff_strength * clamp(d.fe_oxidation + 0.24, 0.0, 1.0);
            color *= vec3f(1.0) - vec3f(clamp(drip_t * 0.30, 0.0, 0.42));
        }
    }

    // Sparse sharp-edged angular rockfall / slab-detachment scars expose slightly fresher,
    // less-oxidized interior rock than the weathered cliff face around them.
    var spall_mask = 0.0;
    if wall > 0.01 {
        let sp_wavelength = max(d.joint_spacing_m * 2.6, 4.2);
        let sp_w = material_filter_weight(sp_wavelength, footprint);
        if sp_w > 0.01 {
            let sp_val = rock_value_noise3(pos / sp_wavelength, d.seed ^ 0x6d3190abu);
            let sp_t = material_smoothstep(0.855, 0.945, sp_val);
            spall_mask = sp_t * sp_w * wall * clamp(d.angularity * d.joint_strength * 1.35, 0.0, 1.0);
        }
    }
    if spall_mask > 0.001 {
        let fresh = mix(clamp(d.light_color * input.color.rgb, vec3f(0.0), vec3f(1.0)), color, 0.45) * 1.06;
        color = mix(color, clamp(fresh, vec3f(0.0), vec3f(1.0)), spall_mask * 0.42);
    }

    // Light-independent micro-relief export: the stepped-bed profile and fracture crevice depth
    // drive shared direct-light directional micro-shadowing in the light response, where the
    // actual per-light direction is known (see `rock_directional_micro_visibility`).
    var micro = RockMicroRelief(strata.bed_h, strata.thick, strata.f, vor_crevice, bn);

    // Apply crevice darkening (and return `cavity` for indirect occlusion modulation in lighting).
    color *= vec3f(mix(1.0, cavity, 0.42));

    s.base.color = clamp(color, vec3f(0.0), vec3f(1.0));
    s.base.metalness = 0.0;
    s.base.diffuse_roughness = d.diffuse_roughness;
    s.base.porosity = d.porosity;
    s.base.specular_weight = 1.0;
    s.base.specular_color = vec3f(1.0);
    // Desert varnish cures into a slightly polished patina sheen; recessed seams stay matte.
    let rough_var = 0.08 * mineral_c + 0.18 * (1.0 - cavity)
        - curtain_mask * d.runoff_strength * 0.11 - spall_mask * 0.07 + drip_mask * 0.04;
    s.base.specular_roughness = clamp(material_folded_roughness(clamp(d.roughness + rough_var, 0.0, 1.0), folded), 0.0, 1.0);
    s.base.specular_anisotropy = d.anisotropy;
    s.base.specular_ior = d.specular_ior;
    s.ids.material = input.material;
    s.ids.instance = input.instance;
    s.profile = 0u;

    // Gravity-driven debris, talus, scree, dust and weathered regolith burial: steep bare
    // bedrock stays crisp while material collecting below the angle of repose on ledges,
    // recessed seams, gully benches and scoured concavities buries horizontal bed striping
    // under chaotic unbanded clastic grit.
    var debris_cover = 0.0;
    if d.repose_cos > 0.0 {
        // Surfaces flatter than the angle of repose (dot(n, bn) → repose_cos and above) collect
        // debris; steeper bedrock sheds it. The transition straddles the repose angle itself.
        let up_face = smoothstep(d.repose_cos - 0.04, d.repose_cos + 0.10, dot(n, bn));
        let seam_shelf = smoothstep(0.05, 0.45, strata.seam_d);
        let concavity = material_smoothstep(0.42, 0.78, macro_val * 0.55 + meso_val * 0.45);
        debris_cover = up_face * (0.14 + 0.50 * seam_shelf + 0.38 * concavity)
            * (0.30 + 0.70 * (1.0 - cavity))
            * (0.38 + 0.62 * material_smoothstep(0.12, 0.62, 1.0 - strata.resistance))
            * (1.0 - d.wetness * 0.55);
        if debris_cover > 0.002 {
            let grit_scale = clamp(d.grain_scale_m * 0.55, 0.35, 9.0);
            let grit_w = material_filter_weight(grit_scale, footprint);
            var grit = 0.5;
            if grit_w > 0.02 {
                grit = rock_value_noise3(pos * material_refined_reciprocal(grit_scale), d.seed ^ 0x1a9d4e73u);
            }
            let grit_c = (grit - 0.5) * 2.0 * grit_w;
            let debris_col = clamp(d.debris_color * input.color.rgb, vec3f(0.0), vec3f(1.0)) * vec3f(0.84 + 0.30 * grit_c);
            s.base.color = mix(s.base.color, clamp(debris_col, vec3f(0.0), vec3f(1.0)), clamp(debris_cover * 1.5, 0.0, 1.0));
            s.base.specular_roughness = mix(s.base.specular_roughness, 0.95, clamp(debris_cover * 1.2, 0.0, 1.0));
            s.base.diffuse_roughness = mix(s.base.diffuse_roughness, 0.92, clamp(debris_cover, 0.0, 1.0));
            cavity = mix(cavity, clamp(cavity * (0.72 + 0.38 * grit_c), 0.0, 1.0), clamp(debris_cover, 0.0, 1.0));
        }
    }

    var moss_cov = 0.0;
    if d.moss > 0.001 {
        let up_face = material_smoothstep(0.28, 0.78, dot(n, bn));
        let moss_patch = material_smoothstep(0.32, 0.72, macro_val * 0.65 + meso_val * 0.35 + (1.0 - cavity) * 0.25);
        moss_cov = saturate(d.moss * up_face * (0.25 + 0.75 * moss_patch) * 1.25);
        if moss_cov > 0.001 {
            let moss_col = mix(vec3f(0.055, 0.095, 0.028), vec3f(0.115, 0.145, 0.042), meso_val);
            s.base.color = mix(s.base.color, moss_col, moss_cov);
            s.base.specular_roughness = mix(s.base.specular_roughness, 0.94, moss_cov);
            s.base.diffuse_roughness = mix(s.base.diffuse_roughness, 0.95, moss_cov);
            s.geom.normal = rock_normalize_or(mix(s.geom.normal, n, moss_cov * 0.35), n);
            s.profile |= PROFILE_FUZZ;
            s.fuzz.weight = moss_cov * 0.72 * (1.0 - d.wetness * 0.45);
            s.fuzz.color = vec3f(0.18, 0.24, 0.09);
            s.fuzz.roughness = 0.75;
        }
    }
    if d.wetness > 0.001 {
        let damp = saturate(d.wetness * 1.35);
        s.base.color = clamp(s.base.color * vec3f(mix(1.0, mix(0.68, 0.22, d.porosity), damp)), vec3f(0.0), vec3f(1.0));
        s.base.specular_roughness = mix(s.base.specular_roughness, clamp(s.base.specular_roughness * 0.72, 0.16, 0.80), damp * 0.45);
        let flatness = material_smoothstep(0.76, 0.94, dot(n, bn));
        let puddle = saturate((d.wetness - 0.15) * 1.25) * flatness * saturate(1.35 - cavity) * (1.0 - moss_cov * 0.65);
        let wet_film = saturate(material_smoothstep(0.12, 0.78, d.wetness) * (0.14 + 0.86 * puddle + 0.65 * clamp(curtain_mask + drip_mask * 0.7, 0.0, 1.0) + 0.40 * (1.0 - cavity)));
        s.profile |= PROFILE_COAT;
        s.coat.weight = wet_film;
        s.coat.color = vec3f(1.0);
        s.coat.ior = 1.333;
        s.coat.darkening = 0.55;
        s.coat.anisotropy = 0.0;
        s.coat.roughness = mix(clamp(0.28 + s.base.specular_roughness * 0.32 + moss_cov * 0.20, 0.26, 0.68), 0.02, puddle);
        s.geom.coat_normal = rock_normalize_or(mix(s.geom.normal, n, puddle), n);
    }
    // Buried ledges and dust-filled cracks lose their crisp direct-light shadowing with the
    // debris mantle; massive beds in shadowed seams keep theirs.
    micro.bed_h *= 1.0 - debris_cover * 0.85;
    micro.crevice *= 1.0 - debris_cover * 0.7;
    return RockEval(s, cavity, micro);
}

// Shared direct-light directional micro-shadowing of stepped bedding ledges and fracture
// crevices, evaluated in the lighting frame with the actual per-light direction. `micro` is the
// light-independent relief export of `evaluate_rock_surface` with `bn` transformed into the
// same frame as `l` and `n` (exactly like `geom.normal`); `l` is the unit direction toward the
// light and `n` the macro geometric normal. Returns direct-light visibility in [0, 1]:
// recessed seam grooves and undercut lip undersides fall into crisp directional shadow while
// proud treads stay fully lit. Used by both the raster terrain shading and the path tracer so
// the two share the same material/lighting physics.
fn rock_directional_micro_visibility(micro: RockMicroRelief, l: vec3f, n: vec3f) -> f32 {
    var vis = 1.0;
    if micro.bed_h > 1e-4 && micro.thick > 1e-4 {
        // In-surface stratigraphic-up direction `w`: the direction in which position crosses
        // beds. When `gl` vanishes the surface runs parallel to bedding and there is nothing
        // to shadow (a flat bed top), matching the vanishing shading-normal perturbation.
        let g = micro.bn - n * dot(micro.bn, n);
        let gl = length(g);
        if gl > 0.03 {
            let w = g / gl;
            let l_w = dot(l, w);
            let l_n = clamp(dot(l, n), 0.0, 1.0);
            // The stepped-slab heightfield is invariant along the bed contour, so shadowing is
            // a 2D problem in the cross-plane spanned by `w` and `n`. Sample the protrusion
            // profile a fixed fraction of a bed width toward the light; because position
            // advances by `gl / thick` beds per metre along `w`, a fractional offset of 0.30
            // beds corresponds to the horizontal run `ds` in metres.
            let s_l = select(1.0, -1.0, l_w < 0.0);
            let f2 = fract(micro.f + 0.30 * s_l);
            let p1 = rock_bed_protrusion(micro.f).x;
            let p2 = rock_bed_protrusion(f2).x;
            let ds = 0.30 * micro.thick / gl;
            // Rise of the light ray along the surface normal over the horizontal run `ds`:
            // grazing light in the cross-plane (small `l_n / |l_w|`) is easily blocked by the
            // protruding lip; light travelling parallel to the bed contour (`l_w` ~ 0) shines
            // straight down the groove axis and never occludes.
            let climb = ds * l_n / max(abs(l_w), 0.02);
            let v_dist = (p1 - p2) * micro.bed_h + climb;
            if v_dist < 0.0 {
                let depth_ratio = clamp(-v_dist / micro.bed_h, 0.0, 1.0);
                vis = 1.0 - depth_ratio * 0.92 * material_smoothstep(0.03, 0.25, gl);
            }
        }
    }
    if micro.crevice > 0.001 {
        // Fracture crevice interiors catch direct light only when the light rises well above
        // the macro surface plane; grazing light leaves crack walls in shadow.
        let l_n2 = clamp(dot(l, n), 0.0, 1.0);
        vis *= 1.0 - micro.crevice * clamp(1.0 - l_n2 * 1.6, 0.0, 1.0) * 0.72;
    }
    return vis;
}

fn evaluate_rock_descriptor(input: SurfaceInput, point: Dual3, d: RockDescriptorGpu) -> SurfaceSample {
    return evaluate_rock_surface(input, point, d).sample;
}
