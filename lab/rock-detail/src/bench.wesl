// Phase 4.1 Question 1 benchmark shader:
// Compares four rock detail evaluation paths at 1920x1080 and across footprints 0.02 m -> 8.0 m:
//   mode 0: Current baseline (hard footprint < 0.20 cutoff + naive mid/far attenuation)
//   mode 1: (A) Pure 3D scale-continuous procedural detail + directional aggregate slope/cavity moments
//   mode 2: (B1) 3D macro/meso + single-plane Mikkelsen JCGT 2022 hex-tiled micro-detail (3 taps)
//   mode 3: (B2) 3D macro/meso + adaptive triplanar Mikkelsen JCGT 2022 hex-tiled micro-detail (3-9 taps)
//
// Pure explicit-derivative (`Dual3`/`Dual2`) evaluation: zero implicit derivatives or lane ops,
// verified with `ShaderLibrary::shader_checked` so identical WESL runs in both raster and `crates/trace`.

import gpu::tex2d_sample_grad;
import shaders::surface::{Dual2, Dual3, SurfaceInput, SurfaceSample, surface_default};
import shaders::pbr::layered::layered_reflection;

struct BenchParams {
    mode: u32,
    width: u32,
    height: u32,
    tex_id: u32,
    smp_id: u32,
    supersample: u32,
    pad0: u32,
    pad1: u32,
    footprint_m: f32,
    patch_size_m: f32,
    shift_x: f32,
    shift_y: f32,
    sun_dir: vec4f, // xyz unit sun vector, w = unused
}

@group(1) @binding(0) var<uniform> params: BenchParams;
@group(1) @binding(1) var<storage, read_write> out_lum: array<f32>;
@group(1) @binding(2) var<storage, read_write> out_stats: array<vec4f>;

const MAX_SLOPE: f32 = 4.0;
const HEX_TILE_SIZE_M: f32 = 1.60;
const HEX_MEAN_CAVITY: f32 = 0.878;

// ---- Deterministic hash, 3D value noise with analytic derivatives, and 3D Voronoi ----

fn hash3i(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    var h = seed ^ (bitcast<u32>(x) * 0x8da6b343u) ^ (bitcast<u32>(y) * 0xd8163841u) ^ (bitcast<u32>(z) * 0xcb1ab31fu);
    h ^= h >> 15u;
    h *= 0x2c1b3c6du;
    h ^= h >> 12u;
    h *= 0x297a2d39u;
    h ^= h >> 15u;
    return h;
}

fn hash_unit(h: u32) -> f32 {
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn lattice(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    return hash_unit(hash3i(x, y, z, seed));
}

fn mix1(a: f32, b: f32, t: f32) -> f32 {
    return a * (1.0 - t) + b * t;
}

fn sstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn filter_weight(feature_m: f32, footprint_m: f32) -> f32 {
    if footprint_m <= 0.0 {
        return 1.0;
    }
    return sstep(1.0, 2.0, feature_m / max(footprint_m, 1e-6));
}

fn normalize_or(v: vec3f, fallback: vec3f) -> vec3f {
    let l2 = dot(v, v);
    return select(fallback, v * inverseSqrt(l2), l2 > 1e-12);
}

fn orthogonal_to(n: vec3f) -> vec3f {
    let ref_v = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.7);
    return normalize(cross(ref_v, n));
}

struct Noise3 {
    value: f32,
    gradient: vec3f,
}

fn noise3(p: vec3f, seed: u32) -> Noise3 {
    let pf = floor(p);
    let i = vec3i(pf);
    let f = p - pf;
    let u = f * f * (vec3f(3.0) - f * 2.0);
    let du = f * (vec3f(1.0) - f) * 6.0;

    let x = i.x;
    let y = i.y;
    let z = i.z;
    let c000 = lattice(x, y, z, seed);
    let c100 = lattice(x + 1, y, z, seed);
    let c010 = lattice(x, y + 1, z, seed);
    let c110 = lattice(x + 1, y + 1, z, seed);
    let c001 = lattice(x, y, z + 1, seed);
    let c101 = lattice(x + 1, y, z + 1, seed);
    let c011 = lattice(x, y + 1, z + 1, seed);
    let c111 = lattice(x + 1, y + 1, z + 1, seed);

    let x00 = mix1(c000, c100, u.x);
    let x10 = mix1(c010, c110, u.x);
    let x01 = mix1(c001, c101, u.x);
    let x11 = mix1(c011, c111, u.x);
    let y0 = mix1(x00, x10, u.y);
    let y1 = mix1(x01, x11, u.y);
    let value = mix1(y0, y1, u.z);

    let gx = mix1(mix1((c100 - c000) * du.x, (c110 - c010) * du.x, u.y), mix1((c101 - c001) * du.x, (c111 - c011) * du.x, u.y), u.z);
    let gy = mix1(mix1((c010 - c000) * du.y, (c110 - c100) * du.y, u.x), mix1((c011 - c001) * du.y, (c111 - c101) * du.y, u.x), u.z);
    let gz = mix1(mix1((c001 - c000) * du.z, (c101 - c100) * du.z, u.x), mix1((c011 - c010) * du.z, (c111 - c110) * du.z, u.x), u.y);
    return Noise3(value, vec3f(gx, gy, gz));
}

struct VoronoiCell {
    edge_dist: f32,
    edge_dir: vec3f,
    cell_hash: u32,
    neighbor_hash: u32,
}

fn voronoi_cell_3d(p: vec3f, jitter: f32, seed: u32) -> VoronoiCell {
    let base = vec3i(floor(p));
    let frac = p - floor(p);
    var d1 = 1e9;
    var d2 = 1e9;
    var v1 = vec3f(0.0);
    var v2 = vec3f(0.0);
    var h1 = 0u;
    var h2 = 0u;

    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let c = base + vec3i(dx, dy, dz);
                let h = hash3i(c.x, c.y, c.z, seed);
                let rx = f32(h & 255u) / 255.0 - 0.5;
                let ry = f32((h >> 8u) & 255u) / 255.0 - 0.5;
                let rz = f32((h >> 16u) & 255u) / 255.0 - 0.5;
                let pt = vec3f(f32(dx), f32(dy), f32(dz)) + vec3f(0.5) + vec3f(rx, ry, rz) * jitter;
                let diff = pt - frac;
                let d = dot(diff, diff);
                if d < d1 {
                    d2 = d1;
                    v2 = v1;
                    h2 = h1;
                    d1 = d;
                    v1 = diff;
                    h1 = h;
                } else if d < d2 {
                    d2 = d;
                    v2 = diff;
                    h2 = h;
                }
            }
        }
    }
    let sep = v2 - v1;
    let sep_len = length(sep);
    let edge_dir = select(vec3f(0.0, 0.0, 1.0), sep / sep_len, sep_len > 1e-3);
    let edge_dist = select(1.0, max(0.5 * (d2 - d1) / sep_len, 0.0), sep_len > 1e-3);
    return VoronoiCell(edge_dist, edge_dir, h1, h2);
}

// ---- Shared macro/meso stratigraphic column + bed-bounded Voronoi facets ----

fn strata_horizon(i: i32, seed: u32) -> f32 {
    let u = hash_unit(hash3i(i, 11, 23, seed));
    return f32(i) + 0.54 * (u - 0.5);
}

struct MacroMesoRock {
    gradient: vec3f,
    albedo: vec3f,
    cavity: f32,
    folded_var: f32,
    form_resistance: f32,
    bed_w: f32,
    joint_w: f32,
    bed_layer: i32,
    bn: vec3f,
    j0: vec3f,
    j1: vec3f,
}

fn eval_macro_meso(point: Dual3, n: vec3f, mode: u32) -> MacroMesoRock {
    let seed = 0x51a7c321u;
    let bn = normalize(vec3f(0.10, -0.18, 0.978));
    let j0 = normalize(cross(vec3f(0.0, 1.0, 0.0), bn));
    let j1 = cross(bn, j0);
    let fabric_to_world = mat3x3f(j0, j1, bn);

    let pos = point.v;
    let q = vec3f(dot(pos, j0), dot(pos, j1), dot(pos, bn));
    let q_dx = vec3f(dot(point.dx, j0), dot(point.dx, j1), dot(point.dx, bn));
    let q_dy = vec3f(dot(point.dy, j0), dot(point.dy, j1), dot(point.dy, bn));
    let fp = max(length(point.dx), length(point.dy));
    let fp_bn = max(abs(dot(point.dx, bn)), abs(dot(point.dy, bn)));

    // 1. Macro formations (10 m mean thickness) -> always resolved even at 8.0 m footprint!
    let form_spacing = 10.0;
    let form_w = filter_weight(form_spacing, fp_bn);
    let form_coord = q.z / form_spacing;
    var form_idx = i32(floor(form_coord));
    if form_coord < strata_horizon(form_idx, seed ^ 0x13579bdfu) {
        form_idx -= 1;
    } else if form_coord >= strata_horizon(form_idx + 1, seed ^ 0x13579bdfu) {
        form_idx += 1;
    }
    let fh0 = strata_horizon(form_idx, seed ^ 0x13579bdfu);
    let fh1 = strata_horizon(form_idx + 1, seed ^ 0x13579bdfu);
    let form_f = clamp((form_coord - fh0) / max(fh1 - fh0, 1e-4), 0.0, 1.0);
    let hf = hash3i(form_idx, 5, 13, seed ^ 0x7a31c905u);
    let form_res = hash_unit(hf); // 0 = soft recessive laminated unit, 1 = hard caprock cliff
    let form_tone = (hash_unit(hf ^ 0x9e3779b9u) * 2.0 - 1.0) * 0.22;
    let form_hue = hash_unit(hf ^ 0x85ebca6bu) * 2.0 - 1.0;

    // Macro formation boundary ledge (stays sharp at 1.2 m - 8.0 m)
    let form_d_seam = min(form_f, 1.0 - form_f) * max(fh1 - fh0, 0.25);
    let form_st = clamp(1.0 - form_d_seam / 0.09, 0.0, 1.0);
    let form_seam = form_st * form_st * (3.0 - 2.0 * form_st);
    let form_sign = select(-1.0, 1.0, form_f < 0.5);
    let d_form_seam = 6.0 * form_st * (1.0 - form_st) * form_sign / 0.09;

    // 2. Sub-beds inside each formation (spacing 1.4 m)
    let bed_spacing = 1.4;
    let bed_w = filter_weight(bed_spacing, fp_bn);
    let bed_coord = q.z / bed_spacing;
    var layer = i32(floor(bed_coord));
    if bed_coord < strata_horizon(layer, seed ^ 0x91e10da5u) {
        layer -= 1;
    } else if bed_coord >= strata_horizon(layer + 1, seed ^ 0x91e10da5u) {
        layer += 1;
    }
    let bh0 = strata_horizon(layer, seed ^ 0x91e10da5u);
    let bh1 = strata_horizon(layer + 1, seed ^ 0x91e10da5u);
    let bthick = max(bh1 - bh0, 1e-4);
    let bf = clamp((bed_coord - bh0) / bthick, 0.0, 1.0);
    let hb = hash3i(layer, 17, 31, seed ^ 0x4f1bbcdcu);
    let bed_res = mix(hash_unit(hb), form_res, 0.55);
    let bed_tone = (hash_unit(hb ^ 0x9e3779b9u) * 2.0 - 1.0) * 0.16 * bed_w;
    let bed_hue = mix((hash_unit(hb ^ 0x517cc1b7u) * 2.0 - 1.0) * bed_w, form_hue * form_w, 0.55);

    var gradient = vec3f(0.0);
    var folded = 0.0;
    // Exact analytical area-mean cavity of sub-bed parting seams:
    // seam_width = 0.085 on both sides of unit thickness -> mean seam_prof ≈ 0.085 * 2 * 0.5 = 0.085.
    // Darkening strength 0.85 -> mean cavity loss ≈ 0.072 -> area-mean cavity ≈ 0.928.
    let strata_mean_cav = 0.928;
    var cavity = 1.0;

    if bed_w > 0.0 {
        let d_seam = min(bf, 1.0 - bf) * bthick;
        let seam_width = 0.085;
        let st = clamp(1.0 - d_seam / seam_width, 0.0, 1.0);
        let seam_prof = st * st * (3.0 - 2.0 * st);
        let seam_sign = select(-1.0, 1.0, bf < 0.5);
        let d_seam_prof = 6.0 * st * (1.0 - st) * seam_sign / seam_width;

        let t_lo = clamp((bf - 0.06) / 0.16, 0.0, 1.0);
        let t_hi = clamp((bf - 0.78) / 0.16, 0.0, 1.0);
        let d_step = 6.0 * t_lo * (1.0 - t_lo) / 0.16 - 6.0 * t_hi * (1.0 - t_hi) / 0.16;
        let ledge_slope = (bed_res - 0.45) * 1.45 * d_step;
        gradient += bn * ((0.22 / bed_spacing) * bed_w * (d_seam_prof * 0.45 + ledge_slope));

        let raw_cav = clamp(1.0 - seam_prof * 0.85, 0.18, 1.0);
        if mode == 0u {
            // Baseline (bug): naive fade toward 0.96 loses crevice contrast & shifts mean albedo!
            cavity *= mix(0.96, raw_cav, bed_w);
        } else {
            // Exact area-mean conservation across scale!
            cavity *= mix(strata_mean_cav, raw_cav, bed_w);
        }
    } else {
        cavity *= select(strata_mean_cav, 0.96, mode == 0u);
    }

    // Macro formation cliff step & parting band (active at mid/far distances in modes 1-3!)
    if mode != 0u && form_w > 0.0 {
        let form_step_t = clamp((form_f - 0.05) / 0.14, 0.0, 1.0) * (1.0 - clamp((form_f - 0.81) / 0.14, 0.0, 1.0));
        let form_step_d = (6.0 * clamp((form_f - 0.05) / 0.14, 0.0, 1.0) * (1.0 - clamp((form_f - 0.05) / 0.14, 0.0, 1.0))
            - 6.0 * clamp((form_f - 0.81) / 0.14, 0.0, 1.0) * (1.0 - clamp((form_f - 0.81) / 0.14, 0.0, 1.0))) / 0.14;
        let form_slope = (form_res - 0.45) * 1.65 * form_step_d * (0.75 + 0.25 * form_step_t);
        gradient += bn * ((1.25 / form_spacing) * form_w * (d_form_seam * 0.40 + form_slope));
        let form_cav = clamp(1.0 - form_seam * 0.58, 0.32, 1.0);
        cavity *= mix(0.955, form_cav, form_w);
    }

    let bed_rms = (0.22 * 2.2) / bed_spacing;
    folded += (1.0 - bed_w * bed_w) * bed_rms * bed_rms;

    // 3. Bed-bounded planar 3D Voronoi joint blocks (spacing 2.2 m, re-seeded per bed)
    let joint_spacing = 2.2;
    let fp_joint = max(length(q_dx.xy), length(q_dy.xy));
    let joint_w = filter_weight(joint_spacing, fp_joint);
    let joint_mean_cav = 0.915;
    var block_tone = 0.0;
    if joint_w > 0.0 {
        let inv_j = 1.0 / joint_spacing;
        let bed_reseed = select(0.0, f32(layer) * 1.73, mode != 0u);
        let jpos = vec3f(q.x * inv_j + bed_reseed, q.y * inv_j - bed_reseed * 0.61, q.z * inv_j * 0.35);
        let cell = voronoi_cell_3d(jpos, 0.88, seed ^ 0x3fa109c7u);

        let tx = f32(cell.cell_hash & 255u) / 127.5 - 1.0;
        let ty = f32((cell.cell_hash >> 8u) & 255u) / 127.5 - 1.0;
        let tz = f32((cell.cell_hash >> 16u) & 255u) / 127.5 - 1.0;
        gradient += fabric_to_world * (vec3f(tx, ty, tz) * (0.28 * joint_w));

        let cw = 0.075;
        let ct = clamp(1.0 - cell.edge_dist / cw, 0.0, 1.0);
        let c_prof = ct * ct * (3.0 - 2.0 * ct);
        let d_cprof = 6.0 * ct * (1.0 - ct) / cw;
        let edge_world = normalize_or(fabric_to_world * cell.edge_dir, j0);
        gradient += edge_world * (0.16 * inv_j * 2.2 * joint_w * d_cprof);

        block_tone = (f32((cell.cell_hash >> 24u) & 255u) / 127.5 - 1.0) * 0.11 * joint_w;
        let raw_jcav = clamp(1.0 - c_prof * 0.78, 0.20, 1.0);
        if mode == 0u {
            cavity *= mix(0.97, raw_jcav, joint_w);
        } else {
            cavity *= mix(joint_mean_cav, raw_jcav, joint_w);
        }
    } else {
        cavity *= select(joint_mean_cav, 0.97, mode == 0u);
    }
    let joint_rms = 0.28 * 0.58;
    folded += (1.0 - joint_w * joint_w) * joint_rms * joint_rms;

    // 4. Through-going master joint set (spacing 14.0 m — remains sharp at 1.2 m - 8.0 m!)
    if mode != 0u {
        let master_sp = 14.0;
        let master_w = filter_weight(master_sp, fp_joint);
        let master_mean_cav = 0.962;
        if master_w > 0.0 {
            let mp = (q.x * 0.94 + q.y * 0.34) / master_sp;
            let mi = i32(floor(mp));
            let mh = hash_unit(hash3i(mi, 41, 7, seed ^ 0x6c8e9cf5u));
            let mf = fract(mp);
            let d_m = abs(mf - (0.25 + 0.50 * mh));
            let mw = 0.055;
            let mt = clamp(1.0 - d_m / mw, 0.0, 1.0);
            let m_prof = mt * mt * (3.0 - 2.0 * mt);
            let m_sign = select(-1.0, 1.0, mf > (0.25 + 0.50 * mh));
            let d_mprof = 6.0 * mt * (1.0 - mt) * m_sign / mw;
            let m_dir = normalize(j0 * 0.94 + j1 * 0.34);
            gradient += m_dir * ((1.15 / master_sp) * master_w * d_mprof * 0.55);
            let raw_mcav = clamp(1.0 - m_prof * 0.75, 0.24, 1.0);
            cavity *= mix(master_mean_cav, raw_mcav, master_w);
        } else {
            cavity *= master_mean_cav;
        }
    }

    // 5. Directional tread/riser aggregate slope bias for unresolved sub-beds (modes 1-3):
    // Resistant caprock formations have net proud vertical risers & crisp upward treads; recessive
    // laminated units recess slightly. Preserves diffuse relief contrast on distant matte cliffs
    // with zero mean-albedo drift!
    if mode != 0u && bed_w < 1.0 {
        let unres = (1.0 - bed_w) * form_w;
        let asym_slope = (form_res - 0.50) * 0.38 * unres;
        gradient += bn * asym_slope;
        // Recessive laminated formations have higher sub-pixel seam density -> slightly lower mean cavity;
        // balanced around 0.5 so spatial mean cavity is conserved!
        cavity *= clamp(1.0 + (form_res - 0.50) * 0.16 * unres, 0.78, 1.15);
    }

    // Multi-phase mineral lithology palette (sandstone/limestone: light quartz, primary ochre, Fe-oxide, dark shale)
    let base_col = vec3f(0.32, 0.23, 0.17);
    let light_col = vec3f(0.49, 0.39, 0.29);
    let oxide_col = vec3f(0.44, 0.20, 0.11);
    let dark_col = vec3f(0.14, 0.11, 0.09);

    var albedo = base_col;
    let form_light = clamp((form_res - 0.42) * 1.4, 0.0, 1.0) * form_w;
    albedo = mix(albedo, light_col, form_light * 0.55);
    let hue_target = select(dark_col, oxide_col, bed_hue > 0.0);
    albedo = mix(albedo, hue_target, clamp(abs(bed_hue) * 0.48, 0.0, 0.55));
    albedo *= vec3f(clamp(1.0 + form_tone * form_w + bed_tone + block_tone, 0.45, 1.65));

    return MacroMesoRock(gradient, albedo, cavity, folded, form_res, bed_w, joint_w, layer, bn, j0, j1);
}

// ---- Method (A): 3 continuous filtered 3D micro octaves ----

struct MicroDetail {
    gradient: vec3f,
    cavity_mul: f32,
    tone_mul: f32,
    folded_var: f32,
}

fn ridged_micro_octave(p: vec3f, scale: f32, amp: f32, fp: f32, seed: u32) -> MicroDetail {
    let w = filter_weight(scale, fp);
    let inv_s = 1.0 / scale;
    let rms = 0.85 * amp * inv_s;
    // Exact analytical area-mean of t^3 where t = clamp(1 - sqrt(u^2 + 0.004), 0, 1), u in [-1, 1]:
    // E[t^3] ≈ 0.205, so cavity_mul = 1 - 0.24 * t^3 has area mean ≈ 0.9508.
    let mean_cav = 0.9508;
    var grad = vec3f(0.0);
    var cav = mean_cav;
    var tone = 1.0;
    if w > 0.0 {
        let n = noise3(p * inv_s, seed);
        let u = n.value * 2.0 - 1.0;
        let v = sqrt(u * u + 0.004);
        let t = clamp(1.0 - v, 0.0, 1.0);
        let dh_du = 2.0 * t * (u / v);
        grad = n.gradient * (2.0 * inv_s * dh_du * amp * w);
        let raw_cav = 1.0 - 0.24 * (t * t * t);
        cav = mix(mean_cav, raw_cav, w);
        tone = 1.0 + (u * 0.065) * w;
    }
    let folded = (1.0 - w * w) * rms * rms;
    return MicroDetail(grad, cav, tone, folded);
}

fn eval_micro_procedural_a(pos: vec3f, fp: f32, seed: u32) -> MicroDetail {
    let o0 = ridged_micro_octave(pos, 0.60, 0.072, fp, seed ^ 0x529ec41du);
    let o1 = ridged_micro_octave(pos, 0.18, 0.024, fp, seed ^ 0x1a9d4e73u);
    let o2 = ridged_micro_octave(pos, 0.055, 0.0075, fp, seed ^ 0x9c4b218fu);
    return MicroDetail(
        o0.gradient + o1.gradient + o2.gradient,
        o0.cavity_mul * o1.cavity_mul * o2.cavity_mul,
        o0.tone_mul * o1.tone_mul * o2.tone_mul,
        o0.folded_var + o1.folded_var + o2.folded_var,
    );
}

fn eval_micro_baseline(pos: vec3f, fp: f32, seed: u32) -> MicroDetail {
    // Mirrors current rock.wesl:602-621: fine octave + hard `fp < 0.20` cutoff on close octave,
    // no area-mean cavity preservation (fades to 1.0 when filtered out!).
    let o0_w = filter_weight(0.60, fp);
    var grad = vec3f(0.0);
    var cav = 1.0;
    var folded = 0.0;
    if o0_w > 0.01 {
        let o0 = ridged_micro_octave(pos, 0.60, 0.072, fp, seed ^ 0x529ec41du);
        grad += o0.gradient;
        cav *= mix(1.0, o0.cavity_mul, o0_w);
        folded += o0.folded_var;
    } else {
        let rms = 0.85 * 0.072 / 0.60;
        folded += rms * rms;
    }
    let close_w = select(0.0, filter_weight(0.16, fp), fp < 0.20);
    if close_w > 0.01 {
        let o1 = ridged_micro_octave(pos, 0.16, 0.016, fp, seed ^ 0x1a9d4e73u);
        grad += o1.gradient;
        cav *= mix(1.0, o1.cavity_mul, close_w);
        folded += o1.folded_var;
    } else {
        let rms = 0.85 * 0.016 / 0.16;
        folded += rms * rms;
    }
    return MicroDetail(grad, cav, 1.0, folded);
}

// ---- Method (B): Mikkelsen JCGT 2022 3-tap Hex-Tiled Micro-Detail ----

struct HexSample {
    dn: vec2f,   // tangent-space micro slope derivative (dh/du, dh/dv)
    height: f32, // zero-mean micro height in [-0.5, 0.5]
    cavity: f32, // area-mean-conserving cavity in [0.15, 1.0]
}

fn rot90(v: vec2f, q: u32) -> vec2f {
    let r = q & 3u;
    if r == 1u { return vec2f(-v.y, v.x); }
    if r == 2u { return vec2f(-v.x, -v.y); }
    if r == 3u { return vec2f(v.y, -v.x); }
    return v;
}

fn hex_tap(uv: Dual2, vertex: vec2f, tex_id: u32, smp_id: u32) -> HexSample {
    let vi = vec2i(vertex);
    let h = hash3i(vi.x, vi.y, 73, 0x243f6a88u);
    let off = vec2f(f32(h & 4095u), f32((h >> 12u) & 4095u)) * (1.0 / 4096.0);
    let rot = (h >> 24u) & 3u;
    let inv_rot = (4u - rot) & 3u;

    let uv_r = rot90(uv.v, rot) + off;
    let dx_r = rot90(uv.dx, rot);
    let dy_r = rot90(uv.dy, rot);
    let s = tex2d_sample_grad(tex_id, smp_id, uv_r, dx_r, dy_r);

    // Unpack tangent slope derivative and rotate back into unrotated plane frame
    let dn_local = (s.rg * 2.0 - vec2f(1.0)) * 0.85;
    let dn = rot90(dn_local, inv_rot);
    return HexSample(dn, s.b - 0.5, s.a);
}

fn hex_tile_sample(uv: Dual2, tex_id: u32, smp_id: u32) -> HexSample {
    // Mikkelsen JCGT 2022 skewed equilateral-triangle hex lattice
    let p = uv.v * 3.464101615;
    let s = vec2f(p.x - 0.57735027 * p.y, 1.15470054 * p.y);
    let base_id = floor(s);
    let f = s - base_id;
    let z = 1.0 - f.x - f.y;

    var v1: vec2f;
    var v2: vec2f;
    var v3: vec2f;
    var w: vec3f;
    if z > 0.0 {
        v1 = base_id;
        v2 = base_id + vec2f(1.0, 0.0);
        v3 = base_id + vec2f(0.0, 1.0);
        w = vec3f(z, f.x, f.y);
    } else {
        v1 = base_id + vec2f(1.0, 1.0);
        v2 = base_id + vec2f(1.0, 0.0);
        v3 = base_id + vec2f(0.0, 1.0);
        w = vec3f(-z, 1.0 - f.y, 1.0 - f.x);
    }

    // Sharpen hex weights (beta = 4) and compute variance-preserving normalization (JCGT 2022)
    let ws = w * w * w * w;
    let wn = ws / max(ws.x + ws.y + ws.z, 1e-6);
    let var_norm = inverseSqrt(max(dot(wn, wn), 1e-4));

    let t1 = hex_tap(uv, v1, tex_id, smp_id);
    let t2 = hex_tap(uv, v2, tex_id, smp_id);
    let t3 = hex_tap(uv, v3, tex_id, smp_id);

    let dn = (t1.dn * wn.x + t2.dn * wn.y + t3.dn * wn.z) * var_norm;
    let h = (t1.height * wn.x + t2.height * wn.y + t3.height * wn.z) * var_norm;
    let raw_c = t1.cavity * wn.x + t2.cavity * wn.y + t3.cavity * wn.z;
    let cav = clamp(HEX_MEAN_CAVITY + (raw_c - HEX_MEAN_CAVITY) * var_norm, 0.18, 1.0);
    return HexSample(dn, h, cav);
}

fn eval_micro_hex_b1(point: Dual3, j0: vec3f, bn: vec3f, tex_id: u32, smp_id: u32) -> MicroDetail {
    let inv_tile = 1.0 / HEX_TILE_SIZE_M;
    let uv = Dual2(
        vec2f(dot(point.v, j0), dot(point.v, bn)) * inv_tile,
        vec2f(dot(point.dx, j0), dot(point.dx, bn)) * inv_tile,
        vec2f(dot(point.dy, j0), dot(point.dy, bn)) * inv_tile,
    );
    let hs = hex_tile_sample(uv, tex_id, smp_id);
    let grad = j0 * hs.dn.x + bn * hs.dn.y;

    // Fold mip-filtered normal variance into roughness smoothly as footprint grows
    let fp_uv = max(length(uv.dx), length(uv.dy));
    let res_w = clamp(1.0 - fp_uv * 24.0, 0.0, 1.0);
    let micro_rms = 0.24;
    let folded = (1.0 - res_w * res_w) * micro_rms * micro_rms;
    let tone = 1.0 + hs.height * 0.14;
    return MicroDetail(grad, hs.cavity, tone, folded);
}

fn eval_micro_hex_b2(point: Dual3, n: vec3f, j0: vec3f, j1: vec3f, bn: vec3f, tex_id: u32, smp_id: u32) -> MicroDetail {
    // Adaptive 3D triplanar hex tiling in structural fabric frame (j0, j1, bn):
    // branch-skips negligible planes (< 0.04) so axis-aligned faces do 3 taps and corners do 6-9.
    let inv_tile = 1.0 / HEX_TILE_SIZE_M;
    let nf = abs(vec3f(dot(n, j0), dot(n, j1), dot(n, bn)));
    let p4 = nf * nf * nf * nf;
    let tw = p4 / max(p4.x + p4.y + p4.z, 1e-6);

    var grad = vec3f(0.0);
    var cav = 0.0;
    var h = 0.0;
    var wsum = 0.0;

    // Plane X (normal along j0 -> axes j1, bn)
    if tw.x > 0.04 {
        let uv = Dual2(
            vec2f(dot(point.v, j1), dot(point.v, bn)) * inv_tile,
            vec2f(dot(point.dx, j1), dot(point.dx, bn)) * inv_tile,
            vec2f(dot(point.dy, j1), dot(point.dy, bn)) * inv_tile,
        );
        let hs = hex_tile_sample(uv, tex_id, smp_id);
        grad += (j1 * hs.dn.x + bn * hs.dn.y) * tw.x;
        cav += hs.cavity * tw.x;
        h += hs.height * tw.x;
        wsum += tw.x;
    }
    // Plane Y (normal along j1 -> axes j0, bn)
    if tw.y > 0.04 {
        let uv = Dual2(
            vec2f(dot(point.v, j0), dot(point.v, bn)) * inv_tile,
            vec2f(dot(point.dx, j0), dot(point.dx, bn)) * inv_tile,
            vec2f(dot(point.dy, j0), dot(point.dy, bn)) * inv_tile,
        );
        let hs = hex_tile_sample(uv, tex_id, smp_id);
        grad += (j0 * hs.dn.x + bn * hs.dn.y) * tw.y;
        cav += hs.cavity * tw.y;
        h += hs.height * tw.y;
        wsum += tw.y;
    }
    // Plane Z (normal along bn -> axes j0, j1)
    if tw.z > 0.04 {
        let uv = Dual2(
            vec2f(dot(point.v, j0), dot(point.v, j1)) * inv_tile,
            vec2f(dot(point.dx, j0), dot(point.dx, j1)) * inv_tile,
            vec2f(dot(point.dy, j0), dot(point.dy, j1)) * inv_tile,
        );
        let hs = hex_tile_sample(uv, tex_id, smp_id);
        grad += (j0 * hs.dn.x + j1 * hs.dn.y) * tw.z;
        cav += hs.cavity * tw.z;
        h += hs.height * tw.z;
        wsum += tw.z;
    }
    let inv_w = 1.0 / max(wsum, 1e-6);
    grad *= inv_w;
    cav *= inv_w;
    h *= inv_w;

    let fp = max(length(point.dx), length(point.dy)) * inv_tile;
    let res_w = clamp(1.0 - fp * 24.0, 0.0, 1.0);
    let micro_rms = 0.24;
    let folded = (1.0 - res_w * res_w) * micro_rms * micro_rms;
    return MicroDetail(grad, cav, 1.0 + h * 0.14, folded);
}

// ---- Complete rock surface + shading evaluation (checked for zero lane ops!) ----

struct RockBenchEval {
    albedo_lum: f32,
    shaded_lum: f32,
    cavity: f32,
    roughness: f32,
}

fn evaluate_rock_bench(point: Dual3, n_geom: vec3f, mode: u32, tex_id: u32, smp_id: u32, sun: vec3f, view: vec3f) -> RockBenchEval {
    let mm = eval_macro_meso(point, n_geom, mode);
    let fp = max(length(point.dx), length(point.dy));

    var micro: MicroDetail;
    if mode == 0u {
        micro = eval_micro_baseline(point.v, fp, 0x51a7c321u);
    } else if mode == 1u {
        micro = eval_micro_procedural_a(point.v, fp, 0x51a7c321u);
    } else if mode == 2u {
        micro = eval_micro_hex_b1(point, mm.j0, mm.bn, tex_id, smp_id);
    } else {
        micro = eval_micro_hex_b2(point, n_geom, mm.j0, mm.j1, mm.bn, tex_id, smp_id);
    }

    let total_grad = mm.gradient + micro.gradient;
    var tangent_slope = total_grad - n_geom * dot(total_grad, n_geom);
    let sl = length(tangent_slope);
    if sl > MAX_SLOPE {
        tangent_slope *= MAX_SLOPE / sl;
    }
    let shading_n = normalize_or(n_geom - tangent_slope, n_geom);
    let shading_t = orthogonal_to(shading_n);

    let cavity = clamp(mm.cavity * micro.cavity_mul, 0.15, 1.0);
    let base_color = clamp(mm.albedo * vec3f(micro.tone_mul * mix(1.0, cavity, 0.42)), vec3f(0.0), vec3f(1.0));
    let folded_total = mm.folded_var + micro.folded_var;
    let base_rough = clamp(0.76 + 0.16 * (1.0 - cavity), 0.15, 0.98);
    let rough = clamp(sqrt(base_rough * base_rough + folded_total), 0.15, 1.0);

    var s = surface_default(point.v, shading_n, shading_t);
    s.geom.geometric_normal = n_geom;
    s.geom.coat_normal = n_geom;
    s.base.color = base_color;
    s.base.metalness = 0.0;
    s.base.diffuse_roughness = 0.85;
    s.base.porosity = 0.25;
    s.base.specular_weight = 1.0;
    s.base.specular_color = vec3f(1.0);
    s.base.specular_roughness = rough;
    s.base.specular_ior = 1.54;

    let r = layered_reflection(s, sun, view);
    // Direct grazing sunlight + hemisphere sky irradiance attenuated by micro-cavity
    let sun_irrad = vec3f(3.2, 2.75, 2.15);
    let sky_irrad = vec3f(0.32, 0.44, 0.65) * (0.5 + 0.5 * shading_n.z) * cavity;
    let lit = (r.diffuse + r.specular) * sun_irrad + (base_color * 0.318309886) * sky_irrad;

    let luma_w = vec3f(0.2126, 0.7152, 0.0722);
    return RockBenchEval(dot(base_color, luma_w), dot(lit, luma_w), cavity, rough);
}

// Entry 1: Full-screen 1920x1080 GPU cost benchmark.
@compute @workgroup_size(8, 8)
fn bench_1080p(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.width || id.y >= params.height {
        return;
    }
    let u = (f32(id.x) + 0.5) / f32(params.width);
    let v = (f32(id.y) + 0.5) / f32(params.height);
    let fp = params.footprint_m;

    // Cliff wall curving smoothly in azimuth & slope so triplanar B2 sees realistic faces & corners
    let theta = (u - 0.5) * 1.1;
    let slope_var = 0.22 + 0.35 * sin(v * 3.14159265) + 0.14 * cos(u * 6.2831853);
    let n_geom = normalize(vec3f(sin(theta), -cos(theta), slope_var));
    let tu = normalize(vec3f(cos(theta), sin(theta), 0.0));
    let tv = normalize(cross(n_geom, tu));

    let world_u = (f32(id.x) - f32(params.width) * 0.5) * fp;
    let world_v = (f32(id.y) - f32(params.height) * 0.5) * fp;
    let pos = vec3f(world_u * 0.96, 12.0 + 4.0 * sin(u * 4.0), world_v);
    let pt = Dual3(pos, tu * fp, tv * fp);

    let sun = normalize(params.sun_dir.xyz);
    let view = normalize(n_geom * 0.85 + vec3f(0.0, -0.5, 0.15));
    let res = evaluate_rock_bench(pt, n_geom, params.mode, params.tex_id, params.smp_id, sun, view);
    out_lum[id.y * params.width + id.x] = res.shaded_lum;
}

// Entry 2: Zoom-sweep & shimmer measurement on a fixed 40m x 40m cliff patch (256x256 samples).
@compute @workgroup_size(8, 8)
fn eval_zoom_patch(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.width || id.y >= params.height {
        return;
    }
    let patch_m = params.patch_size_m;
    let step_u = patch_m / f32(params.width);
    let step_v = patch_m / f32(params.height);
    let sun = normalize(params.sun_dir.xyz);

    // Representative steep cliff face (76 deg slope, oblique strike)
    let n_geom = normalize(vec3f(0.24, -0.94, 0.24));
    let tu = normalize(vec3f(0.94, 0.24, 0.0));
    let tv = normalize(cross(n_geom, tu));
    let view = normalize(vec3f(0.15, -0.96, 0.23));

    let ss = max(params.supersample, 1u);
    let inv_ss = 1.0 / f32(ss);
    var acc = vec4f(0.0);

    for (var sy = 0u; sy < ss; sy++) {
        for (var sx = 0u; sx < ss; sx++) {
            let ox = (f32(id.x) + (f32(sx) + 0.5) * inv_ss + params.shift_x) * step_u;
            let oy = (f32(id.y) + (f32(sy) + 0.5) * inv_ss + params.shift_y) * step_v;
            let pos = vec3f(10.0, 5.0, 10.0) + tu * ox + tv * oy;
            let fp = params.footprint_m;
            let pt = Dual3(pos, tu * fp, tv * fp);
            let res = evaluate_rock_bench(pt, n_geom, params.mode, params.tex_id, params.smp_id, sun, view);
            acc += vec4f(res.albedo_lum, res.shaded_lum, res.cavity, res.roughness);
        }
    }
    out_stats[id.y * params.width + id.x] = acc * (inv_ss * inv_ss);
}
