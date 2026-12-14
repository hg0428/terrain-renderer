// Phase 4.1 Question 2 benchmark shader:
// Evaluates directional micro-shadowing accuracy and GPU cost on a 2D analytic stepped
// sedimentary rock ledge + bed-bounded vertical joint heightfield:
//   1. Ground truth: 64-step dense heightfield horizon ray march (front-clustered to resolve
//      both 2 cm parting seam lips and 3.6 m caprock ledge overhangs).
//   2. Current isotropic heuristic (`rock_micro_vis` from `crates/terrain/src/terrain.wesl:403-407`):
//      `clamp(1.0 - (1.0 - cavity) * (1.25 - 0.80 * ndl_g), 0.20, 1.0)`.
//   3. Proposed N-tap directional horizon micro-shadowing along projected sun vector `l_proj`
//      in local rock structural coordinates using exact tangent-difference `tan(theta_h - theta_sun)`
//      (zero `atan`, guaranteed 0.000 false darkening on protruding sunlit lips!).

struct MicroShadowParams {
    width: u32,
    height: u32,
    tap_count: u32,
    use_cavity_floor: u32,
    feature_scale: f32,
    domain_m: f32,
    penumbra_k: f32,
    max_darken: f32,
    // Step distances as multiples of feature_scale (up to 4 taps)
    steps: vec4f,
    // Per-tap horizon slope weights
    weights: vec4f,
    // Sun direction in local cliff frame: x = along-strike (u), y = across-bedding (v), z = outward normal (n)
    sun_local: vec4f,
}

@group(1) @binding(0) var<uniform> mp: MicroShadowParams;
// Per-pixel evaluation output: x = gt_vis, y = iso_vis, z = dir_vis, w = height_m
@group(1) @binding(1) var<storage, read_write> out_vis: array<vec4f>;
// Per-pixel metadata: x = cavity, y = ndl_shaded, z = is_lip_mask, w = seam_or_joint
@group(1) @binding(2) var<storage, read_write> out_meta: array<vec4f>;
// Standalone 1080p timing sink
@group(1) @binding(3) var<storage, read_write> out_bench: array<f32>;

fn ms_hash3i(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    var h = seed ^ (bitcast<u32>(x) * 0x8da6b343u) ^ (bitcast<u32>(y) * 0xd8163841u) ^ (bitcast<u32>(z) * 0xcb1ab31fu);
    h ^= h >> 15u;
    h *= 0x2c1b3c6du;
    h ^= h >> 12u;
    h *= 0x297a2d39u;
    h ^= h >> 15u;
    return h;
}

fn ms_hash_unit(h: u32) -> f32 {
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn ms_sstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn ms_horizon(i: i32, seed: u32) -> f32 {
    let u = ms_hash_unit(ms_hash3i(i, 11, 23, seed));
    return f32(i) + 0.52 * (u - 0.5);
}

struct RockHeightSample {
    height_m: f32,
    cavity: f32,
    resistance: f32,
    crevice_mask: f32,
}

// Analytic 2D stepped sedimentary rock ledge + bed-bounded vertical joint heightfield.
// p.x = along-strike u (metres), p.y = across-bedding v (metres).
// height_m = outward protrusion along cliff geometric normal (metres).
fn rock_struct_height(p: vec2f, fs: f32) -> RockHeightSample {
    let seed = 0x51a7c321u;
    let bed_coord = p.y / fs;
    var layer = i32(floor(bed_coord));
    if bed_coord < ms_horizon(layer, seed ^ 0x91e10da5u) {
        layer -= 1;
    } else if bed_coord >= ms_horizon(layer + 1, seed ^ 0x91e10da5u) {
        layer += 1;
    }
    let h0 = ms_horizon(layer, seed ^ 0x91e10da5u);
    let h1 = ms_horizon(layer + 1, seed ^ 0x91e10da5u);
    let thick = max(h1 - h0, 1e-4);
    let f = clamp((bed_coord - h0) / thick, 0.0, 1.0);

    // Non-periodic bed resistance modulated by macro formation groups of 3-4 beds
    let hb = ms_hash3i(layer, 17, 31, seed ^ 0x4f1bbcdcu);
    let mega = i32(floor(f32(layer) * 0.28));
    let hm = ms_hash3i(mega, 7, 19, seed ^ 0x27d4eb2du);
    let res = mix(ms_hash_unit(hb), ms_hash_unit(hm), 0.55);

    // Resistant caprock bed protrudes outward with crisp beveled step lips near f = 0.06 & 0.94
    let step_lo = ms_sstep(0.05, 0.18, f);
    let step_hi = 1.0 - ms_sstep(0.82, 0.95, f);
    let bed_plateau = step_lo * step_hi;
    let bed_height = (res - 0.40) * 0.42 * fs * bed_plateau;

    // Recessed horizontal parting seam at bed boundaries
    let d_seam = min(f, 1.0 - f) * thick;
    let seam_w = 0.085;
    let st = clamp(1.0 - d_seam / seam_w, 0.0, 1.0);
    let seam_prof = st * st * (3.0 - 2.0 * st);
    let seam_depth = -0.17 * fs * seam_prof;

    // Bed-bounded vertical joint blocks along strike u (phase re-seeds per bed!)
    let j_sp = fs * (0.95 + 0.75 * res);
    let j_shift = ms_hash_unit(hb ^ 0x632be59bu) * 7.3;
    let ju = p.x / j_sp + j_shift;
    var jcell = i32(floor(ju));
    if ju < ms_horizon(jcell, seed ^ bitcast<u32>(layer * 1664525 + 1013904223)) {
        jcell -= 1;
    } else if ju >= ms_horizon(jcell + 1, seed ^ bitcast<u32>(layer * 1664525 + 1013904223)) {
        jcell += 1;
    }
    let jseed = seed ^ bitcast<u32>(layer * 1664525 + 1013904223);
    let jh0 = ms_horizon(jcell, jseed);
    let jh1 = ms_horizon(jcell + 1, jseed);
    let jthick = max(jh1 - jh0, 1e-4);
    let jf = clamp((ju - jh0) / jthick, 0.0, 1.0);

    let d_joint = min(jf, 1.0 - jf) * jthick;
    let joint_w = 0.08;
    let jt = clamp(1.0 - d_joint / joint_w, 0.0, 1.0);
    let joint_prof = jt * jt * (3.0 - 2.0 * jt);

    let hj = ms_hash3i(jcell, layer, 29, seed ^ 0x85ebca6bu);
    let block_offset = (ms_hash_unit(hj) - 0.5) * 0.20 * fs * ms_sstep(0.04, 0.14, jf) * (1.0 - ms_sstep(0.86, 0.96, jf));
    let joint_depth = -0.14 * fs * joint_prof * (0.45 + 0.55 * res);

    // Sparse through-going master joint cutting across beds (spacing 5.2 * fs)
    let m_sp = fs * 5.2;
    let mu = (p.x * 0.96 + p.y * 0.28) / m_sp;
    let m_cell = i32(floor(mu));
    let m_pos = 0.25 + 0.50 * ms_hash_unit(ms_hash3i(m_cell, 43, 5, seed ^ 0x1b873593u));
    let d_master = abs(fract(mu) - m_pos);
    let mt = clamp(1.0 - d_master / 0.045, 0.0, 1.0);
    let master_prof = mt * mt * (3.0 - 2.0 * mt);
    let master_depth = -0.22 * fs * master_prof;

    let total_h = bed_height + seam_depth + block_offset + joint_depth + master_depth;
    let crev = clamp(max(seam_prof, max(joint_prof * 0.85, master_prof)), 0.0, 1.0);
    let cav = clamp(1.0 - crev * 0.78, 0.18, 1.0);
    return RockHeightSample(total_h, cav, res, crev);
}

// Ground truth: 64-step front-clustered dense heightfield horizon march
fn ground_truth_shadow(p: vec2f, h0: f32, d_t: vec2f, sun_angle: f32, fs: f32) -> f32 {
    var max_slope = -1e9;
    for (var k = 1u; k <= 64u; k++) {
        let t = f32(k) / 64.0;
        // Front-clustered: resolves both 1.5 cm parting seam lips and 3.4 * fs ledge overhangs
        let s = (0.025 * t + 3.40 * t * t) * fs;
        let hk = rock_struct_height(p + d_t * s, fs).height_m;
        let slope = (hk - h0) / s;
        max_slope = max(max_slope, slope);
    }
    let horiz_angle = atan(max(max_slope, 0.0));
    // Physical solar angular diameter (~0.53 deg half-angle) + subtle 0.8 deg micro-bevel softening
    let penumbra_rad = 0.024;
    return ms_sstep(horiz_angle - penumbra_rad, horiz_angle + penumbra_rad, sun_angle);
}

// Proposed N-tap directional horizon micro-shadowing (exact tangent-difference, zero atan,
// guaranteed 0.000 false darkening on protruding sunlit lips where dh_k <= 0!).
fn directional_micro_shadow(
    p: vec2f,
    h0: f32,
    cavity: f32,
    d_t: vec2f,
    tan_sun: f32,
    fs: f32,
    tap_count: u32,
    steps: vec4f,
    weights: vec4f,
    penumbra_k: f32,
    max_darken: f32,
    use_cavity_floor: u32,
) -> f32 {
    var h_slope = 0.0;
    if tap_count >= 1u {
        let s0 = steps.x * fs;
        let dh0 = rock_struct_height(p + d_t * s0, fs).height_m - h0;
        h_slope = max(h_slope, (dh0 / s0) * weights.x);
    }
    if tap_count >= 2u {
        let s1 = steps.y * fs;
        let dh1 = rock_struct_height(p + d_t * s1, fs).height_m - h0;
        h_slope = max(h_slope, (dh1 / s1) * weights.y);
    }
    if tap_count >= 3u {
        let s2 = steps.z * fs;
        let dh2 = rock_struct_height(p + d_t * s2, fs).height_m - h0;
        h_slope = max(h_slope, (dh2 / s2) * weights.z);
    }
    if tap_count >= 4u {
        let s3 = steps.w * fs;
        let dh3 = rock_struct_height(p + d_t * s3, fs).height_m - h0;
        h_slope = max(h_slope, (dh3 / s3) * weights.w);
    }

    // Exact tan(theta_h - theta_sun) = (tan_h - tan_sun) / (1 + tan_h * tan_sun)
    // Strictly <= 0 whenever h_slope <= tan_sun (zero false darkening on sunlit lips!).
    let tan_diff = (h_slope - tan_sun) / (1.0 + h_slope * tan_sun);
    let occ = clamp(tan_diff * penumbra_k, 0.0, max_darken);
    var vis = 1.0 - occ;

    // Optional subtle deep-crack floor for sub-tap-0 narrow fissure interiors (only when cavity < 0.65)
    if use_cavity_floor != 0u && cavity < 0.65 {
        let crack_t = clamp((0.65 - cavity) / 0.47, 0.0, 1.0);
        let crack_occ = crack_t * (1.0 - clamp(tan_sun * 0.55, 0.0, 0.75)) * 0.45;
        vis = min(vis, 1.0 - crack_occ);
    }
    return clamp(vis, 1.0 - max_darken, 1.0);
}

@compute @workgroup_size(8, 8)
fn eval_microshadow_grid(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= mp.width || id.y >= mp.height {
        return;
    }
    let u = ((f32(id.x) + 0.5) / f32(mp.width)) * mp.domain_m;
    let v = ((f32(id.y) + 0.5) / f32(mp.height)) * mp.domain_m;
    let p = vec2f(u, v);
    let fs = mp.feature_scale;

    let c = rock_struct_height(p, fs);
    let eps = 0.004 * fs;
    let hx = rock_struct_height(p + vec2f(eps, 0.0), fs).height_m;
    let hy = rock_struct_height(p + vec2f(0.0, eps), fs).height_m;
    let n_shaded = normalize(vec3f(-(hx - c.height_m) / eps, -(hy - c.height_m) / eps, 1.0));

    let sun = normalize(mp.sun_local.xyz);
    let l_n = max(sun.z, 1e-4);
    let l_t = sun.xy;
    let l_t_len = max(length(l_t), 1e-5);
    let d_t = l_t / l_t_len;
    let tan_sun = l_n / l_t_len;
    let sun_angle = atan2(l_n, l_t_len);

    // 1. Ground truth 64-step dense heightfield march
    let gt_vis = ground_truth_shadow(p, c.height_m, d_t, sun_angle, fs);

    // 2. Current isotropic heuristic (`crates/terrain/src/terrain.wesl:403-407`)
    let iso_vis = clamp(1.0 - (1.0 - c.cavity) * (1.25 - 0.80 * l_n), 0.20, 1.0);

    // 3. Proposed directional N-tap horizon micro-shadowing
    let dir_vis = directional_micro_shadow(
        p,
        c.height_m,
        c.cavity,
        d_t,
        tan_sun,
        fs,
        mp.tap_count,
        mp.steps,
        mp.weights,
        mp.penumbra_k,
        mp.max_darken,
        mp.use_cavity_floor,
    );

    // Identify sunlit protruding lips (high local height & facing sun, near a ledge/seam)
    let is_lip = select(0.0, 1.0, c.height_m > 0.05 * fs && gt_vis > 0.95 && dot(n_shaded, sun) > 0.25);

    let idx = id.y * mp.width + id.x;
    out_vis[idx] = vec4f(gt_vis, iso_vis, dir_vis, c.height_m);
    out_meta[idx] = vec4f(c.cavity, max(dot(n_shaded, sun), 0.0), is_lip, c.crevice_mask);
}

// Standalone 1920x1080 GPU cost benchmark of the 3-tap directional micro-shadowing pass.
@compute @workgroup_size(8, 8)
fn bench_microshadow_1080p(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= mp.width || id.y >= mp.height {
        return;
    }
    let p = vec2f(f32(id.x) * 0.015, f32(id.y) * 0.015);
    let fs = mp.feature_scale;
    let c = rock_struct_height(p, fs);
    let sun = normalize(mp.sun_local.xyz);
    let l_n = max(sun.z, 1e-4);
    let l_t_len = max(length(sun.xy), 1e-5);
    let d_t = sun.xy / l_t_len;
    let tan_sun = l_n / l_t_len;

    let vis = directional_micro_shadow(
        p,
        c.height_m,
        c.cavity,
        d_t,
        tan_sun,
        fs,
        mp.tap_count,
        mp.steps,
        mp.weights,
        mp.penumbra_k,
        mp.max_darken,
        mp.use_cavity_floor,
    );
    out_bench[id.y * mp.width + id.x] = vis;
}
