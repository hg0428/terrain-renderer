// Snow material evaluation: physical snow-column inputs, optical mapping, filtered surface
// relief and application as an environment layer.
import shaders::surface::{Dual3, EnvLayer, SurfaceSample, ENV_NONE, ENV_SNOW, PROFILE_ENV};
import material::noise::{
    material_filter_weight, material_folded_roughness, material_gradient_noise3, material_hash3i, material_hash_unit,
    material_noise3, material_refined_reciprocal, material_periodic_cos_turns, material_periodic_sin_turns,
    material_smoothstep, MAX_HEIGHTFIELD_SLOPE,
};

struct SnowState {
    depth_m: f32,
    density_kg_m3: f32,
    grain_radius_m: f32,
    crust: f32,
}

struct SnowCover {
    coverage: f32,
    covered_depth_m: f32,
}

struct SnowOpticsParams {
    ice_density_kg_m3: f32,
    absorption_enhancement: f32,
    geometric_asymmetry: f32,
    ice_absorption_rgb_m: vec3f,
    impurity_absorption_rgb_m: vec3f,
}

struct SnowOptics {
    color: vec3f,
    scattering: f32,
    forward: f32,
    roughness: f32,
    ior: f32,
}

// Surface forms of a snow cover as one stationary random relief: calm deposition, wind ripples
// and dunes, sastrugi, melt hollows. Each is described by the statistics measured on real
// snow surfaces (Kochanski, Anderson and Tucker 2018, GRL 45; Lacroix et al. 2008, TCD):
// RMS height 0.5 to 9 mm over 4 to 50 cm, correlation length 0.6 to 46 cm, profile fractal
// dimension near 1.3. The producer (the snow cook, or a material's own author) decides the
// form from the snow's history; this shader only synthesises and filters it. All lengths
// are metres in the caller's stable, body-fixed material frame.
struct SnowForm {
    // Unit direction along which forms are long: the crest line of ripples and dunes, the
    // wind for sastrugi. Any vector is projected onto the local horizontal; zero gives
    // isotropic forms.
    axis: vec3f,
    // Length of a form along `axis` divided by its spacing across it, at least 1.
    elongation: f32,
    // RMS height of the forms, summed over every band from `wavelength_m` down to the grain
    // scale. Zero disables them.
    rms_height_m: f32,
    // Wavelength of the spectral peak. Relief longer than this belongs to resolved terrain
    // or the cook's own height field, so the forms carry none.
    wavelength_m: f32,
    // Roughness exponent below the peak: height amplitude per band scales as wavelength^H.
    // A profile fractal dimension D gives H = 2 - D.
    hurst: f32,
    // Crest shape: -1 rounded mounds meeting in creases (fresh drift pillows), 0 rounded both
    // ways, +1 sharp crests between rounded hollows (ripple crests, sastrugi, melt cups).
    crest: f32,
    // Fraction of the surface the forms occupy (patchy sastrugi fields, ripple trains), in
    // (0, 1]. Elsewhere the surface keeps only deposition roughness.
    presence: f32,
    // How periodic the peak band is: 0 random bumps, 1 a train of parallel crests.
    regularity: f32,
    // Seed of this form field. Keep it fixed across streaming levels.
    seed: u32,
    pad: u32,
}

struct SnowSurfaceDetail {
    normal: vec3f,
    volume_normal: vec3f,
    grain_response: f32,
    folded_slope_variance: f32,
    // Up to four crystal faces. xyz is the normal times its specular footprint fraction; w is roughness.
    facet: array<vec4f, 4>,
    // Fraction of the footprint each face shades as its own diffuse normal.
    coverage: vec4f,
}


fn snow_default_optics_params() -> SnowOpticsParams {
    return SnowOpticsParams(
        917.0,
        1.6,
        0.75,
        vec3f(0.135, 0.06399, 0.01926),
        vec3f(0.0),
    );
}

// Deposition roughness present on every snow surface, without forms: the smooth class of
// Kochanski et al. (2018), RMS height 0.5 mm with a 6 mm correlation length (peak near
// 2.5 cm), isotropic, fractal dimension 1.3. Producers add their own forms on top.
fn snow_deposition_form() -> SnowForm {
    return SnowForm(vec3f(0.0), 1.0, 0.0005, 0.025, 0.7, 0.0, 1.0, 0.0, 0x53a91f35u, 0u);
}

const SNOW_TAU: f32 = 6.283185307179586;

fn snow_mix1(a: f32, b: f32, t: f32) -> f32 {
    return a * (1.0 - t) + b * t;
}

// Physical snow state to optical response fields (design/snow-rock-materials.md).
fn snow_optics(state: SnowState, p: SnowOpticsParams) -> SnowOptics {
    // Exact bare state: finite inactive placeholder, never shaded because coverage is zero.
    if state.depth_m == 0.0 {
        return SnowOptics(vec3f(0.0), 300.0, 0.0, 1.0, 1.31);
    }
    let concentration = state.density_kg_m3 * material_refined_reciprocal(p.ice_density_kg_m3);
    let extinction = 1.5 * concentration * material_refined_reciprocal(state.grain_radius_m);
    let scattering = (1.0 - p.geometric_asymmetry) * extinction;
    let absorption = p.ice_absorption_rgb_m * (p.absorption_enhancement * concentration) + p.impurity_absorption_rgb_m;
    let q = absorption * material_refined_reciprocal(scattering);
    let a = vec3f(1.0) + q;
    let denominator = a + sqrt(max(a * a - vec3f(1.0), vec3f(0.0)));
    let color = vec3f(
        material_refined_reciprocal(denominator.x),
        material_refined_reciprocal(denominator.y),
        material_refined_reciprocal(denominator.z),
    );

    let grain01 = material_smoothstep(0.00015, 0.0015, state.grain_radius_m);
    let forward = min(0.04 + 0.14 * grain01 + 0.10 * state.crust, 0.3);

    let settlement = material_smoothstep(100.0, 500.0, state.density_kg_m3);
    let loose = snow_mix1(0.68, 0.55, settlement);
    let crusted = snow_mix1(0.35, 0.20, settlement);
    let roughness = clamp(snow_mix1(loose, crusted, state.crust) + 0.04 * grain01 * (1.0 - state.crust), 0.0, 1.0);
    return SnowOptics(color, scattering, forward, roughness, 1.31);
}


fn snow_directional_footprint(point: Dual3, direction: vec3f) -> f32 {
    return max(abs(dot(point.dx, direction)), abs(dot(point.dy, direction)));
}

fn snow_normalize_or(v: vec3f, fallback: vec3f) -> vec3f {
    return select(fallback, normalize(v), dot(v, v) > 1e-12);
}

fn snow_footprint(p: Dual3) -> f32 {
    return max(length(p.dx), length(p.dy));
}

// Moments of centred value noise x = 2·value - 1 from `material_noise3`: standard deviation
// sqrt(4·(1/12)·(26/35)³) and, per differentiated lattice axis, sqrt(4·(2/12)·1.2·(26/35)²).
const SNOW_NOISE_SIGMA: f32 = 0.36966;
const SNOW_NOISE_GRADIENT_SIGMA: f32 = 0.66443;
// Variance of the crest-shaped signal relative to its input: |x| of a near-Gaussian signal
// has variance (1 - 2/π)σ², so 1 - 2|x| has 4(1 - 2/π) = 1.4535 times the input's; for a
// sine it is 4(1/2 - 4/π²)/(1/2) = 0.7578.
const SNOW_CREST_NOISE_GAIN: f32 = 1.4535;
const SNOW_CREST_WAVE_GAIN: f32 = 0.7578;
const SNOW_FORM_MAX_BANDS: u32 = 10u;

struct SnowRelief {
    gradient: vec3f,
    volume_gradient: vec3f,
    folded_slope_variance: f32,
}

// Crest shaping of a centred signal x in [-1, 1]: returns the shaped value and its derivative.
fn snow_crest_shape(x: f32, crest: f32) -> vec2f {
    let sharp = max(crest, 0.0);
    let cusp = max(-crest, 0.0);
    let s = select(-1.0, 1.0, x >= 0.0);
    let value = x * (1.0 - sharp - cusp) + sharp * (1.0 - 2.0 * abs(x)) + cusp * (2.0 * abs(x) - 1.0);
    let slope = (1.0 - sharp - cusp) - 2.0 * s * sharp + 2.0 * s * cusp;
    return vec2f(value, slope);
}

// Inverse of the standard normal distribution, logistic approximation (error < 0.02 in the
// quantile over 0.02..0.98, which only sets how much area a patchy field covers).
fn snow_probit(p: f32) -> f32 {
    let q = clamp(p, 1e-4, 1.0 - 1e-4);
    return log(q / (1.0 - q)) / 1.702;
}

// One form field: bands from the peak wavelength down to a few grain diameters, each faded
// out by the pixel footprint along its own short axis. A faded band's slope variance is
// returned for folding into the interface roughness, so minified forms keep their effect on
// the specular lobe (the first rule of unresolved detail) and nothing else.
fn snow_form_relief(point: Dual3, n: vec3f, form: SnowForm, grain_radius_m: f32, depth_m: f32, transport_length: f32, resolve: bool) -> SnowRelief {
    var out = SnowRelief(vec3f(0.0), vec3f(0.0), 0.0);
    // Relief cannot be taller than the snow carrying it.
    let rms = form.rms_height_m * smoothstep(0.0, 4.0 * form.rms_height_m, depth_m);
    if rms <= 0.0 || form.wavelength_m <= 0.0 {
        return out;
    }
    let pos = point.v;
    // A fixed frame: forms are long along `a`, spaced along `c`, with z up in the material
    // frame. Projecting onto the shading normal first would move the phase by the distance
    // from the origin times the normal's variation.
    let up = vec3f(0.0, 0.0, 1.0);
    let horizontal = form.axis - up * dot(form.axis, up);
    let oriented = dot(horizontal, horizontal) > 1e-8;
    let a = select(vec3f(1.0, 0.0, 0.0), normalize(horizontal), oriented);
    let c = cross(up, a);
    let e = select(1.0, max(form.elongation, 1.0), oriented);
    let foot_a = snow_directional_footprint(point, a);
    let foot_c = snow_directional_footprint(point, c);

    // Bands stop at about five grain diameters; finer relief is the grains themselves and
    // already in the interface roughness of `snow_optics`.
    let finest = max(10.0 * grain_radius_m, 1e-3);
    let bands = clamp(u32(floor(log2(max(form.wavelength_m / finest, 1.0)))) + 1u, 1u, SNOW_FORM_MAX_BANDS);
    let ratio = exp2(-form.hurst);
    var energy = 0.0;
    var r2 = 1.0;
    for (var i = 0u; i < bands; i++) {
        energy += r2;
        r2 *= ratio * ratio;
    }
    let crest = clamp(form.crest, -1.0, 1.0);
    let shaped_slope2 = (1.0 - abs(crest)) * (1.0 - abs(crest)) + 4.0 * crest * crest;
    let noise_gain = inverseSqrt((1.0 - abs(crest)) * (1.0 - abs(crest)) + SNOW_CREST_NOISE_GAIN * crest * crest);
    let wave_gain = inverseSqrt((1.0 - abs(crest)) * (1.0 - abs(crest)) + SNOW_CREST_WAVE_GAIN * crest * crest);

    // Patchy fields: a broad mask covering the fraction `presence` of the area.
    let presence = clamp(form.presence, 0.0, 1.0);
    var field = 1.0;
    var dfield = vec3f(0.0);
    var field_mean_square = 1.0;
    if presence < 0.999 {
        let mask_spacing = 2.0 * form.wavelength_m * sqrt(e);
        let mask_w = material_filter_weight(mask_spacing, snow_footprint(point));
        var m = 0.5;
        var dm = vec3f(0.0);
        if mask_w > 0.0 {
            let mask = material_noise3(pos / mask_spacing, form.seed ^ 0x2f6b4c1du);
            m = mask.value;
            dm = mask.gradient / mask_spacing;
        }
        let threshold = 0.5 - 0.185 * snow_probit(presence);
        let lo = threshold - 0.12;
        let t = clamp((m - lo) / 0.24, 0.0, 1.0);
        let sharp_field = t * t * (3.0 - 2.0 * t);
        // Once the mask is below the pixel only its mean survives.
        field = mix(presence, sharp_field, mask_w);
        dfield = dm * (6.0 * t * (1.0 - t) / 0.24) * mask_w;
        field_mean_square = mix(presence, sharp_field * sharp_field, mask_w);
    }

    let regular = clamp(form.regularity, 0.0, 1.0);
    let mix_gain = inverseSqrt((1.0 - regular) * (1.0 - regular) + regular * regular);
    let turn = mat3x3f(
        vec3f(0.36, 0.48, -0.8),
        vec3f(-0.8, 0.60, 0.0),
        vec3f(0.48, 0.64, 0.60),
    );
    var rotation = turn;
    var wavelength = form.wavelength_m;
    var amplitude = rms * inverseSqrt(energy);
    for (var i = 0u; i < bands; i++) {
        // Lattice spacing half the band's wavelength; the band is drawn while that spacing
        // spans two pixels along the short axis and its long axis is resolved too.
        let spacing = 0.5 * wavelength;
        let w = select(0.0, min(material_filter_weight(spacing, foot_c), material_filter_weight(spacing * e, foot_a)), resolve);
        let seed = form.seed + i * 0x9e3779b9u;
        let wave = select(0.0, regular, i == 0u);
        let noise_weight = (1.0 - wave) * select(1.0, mix_gain, i == 0u);
        let wave_weight = wave * mix_gain;

        // Slope variance of this band over the surface, for folding where it is not drawn.
        let inv_c = 1.0 / spacing;
        let inv_a = 1.0 / (spacing * e);
        let noise_slope2 = noise_gain * noise_gain * shaped_slope2
            * (SNOW_NOISE_GRADIENT_SIGMA * SNOW_NOISE_GRADIENT_SIGMA / (SNOW_NOISE_SIGMA * SNOW_NOISE_SIGMA))
            * (inv_c * inv_c + inv_a * inv_a);
        let wave_k = SNOW_TAU / wavelength;
        let wave_slope2 = wave_gain * wave_gain * shaped_slope2 * wave_k * wave_k;
        let band_slope2 = amplitude * amplitude
            * (noise_weight * noise_weight * noise_slope2 + wave_weight * wave_weight * wave_slope2);
        out.folded_slope_variance += (1.0 - w * w) * band_slope2 * field_mean_square;

        if w > 0.0 {
            var height = 0.0;
            var gradient = vec3f(0.0);
            if noise_weight > 0.0 {
                var q: vec3f;
                if oriented {
                    q = vec3f(dot(pos, a) * inv_a, dot(pos, c) * inv_c, dot(pos, up) * inv_c);
                } else {
                    q = rotation * pos * inv_c;
                }
                let v = material_noise3(q, seed);
                let shaped = snow_crest_shape(v.value * 2.0 - 1.0, crest);
                var g: vec3f;
                if oriented {
                    g = a * (v.gradient.x * inv_a) + c * (v.gradient.y * inv_c) + up * (v.gradient.z * inv_c);
                } else {
                    g = transpose(rotation) * v.gradient * inv_c;
                }
                let k = noise_weight * noise_gain / SNOW_NOISE_SIGMA;
                height += k * shaped.x;
                gradient += g * (2.0 * k * shaped.y);
            }
            if wave_weight > 0.0 {
                // Crests along `a` that wander by a quarter wavelength over a form length.
                let warp_spacing = 0.5 * wavelength * e;
                let warp = material_noise3(pos / warp_spacing, seed ^ 0x6d2b79f5u);
                let phase = dot(pos, c) / wavelength + 0.25 * (warp.value * 2.0 - 1.0);
                let dphase = c / wavelength + warp.gradient * (0.5 / warp_spacing);
                let x = material_periodic_sin_turns(phase);
                let shaped = snow_crest_shape(x, crest);
                let k = wave_weight * wave_gain * sqrt(2.0);
                height += k * shaped.x;
                gradient += dphase * (k * shaped.y * SNOW_TAU * material_periodic_cos_turns(phase));
            }
            // d(field·A·h) = A·(field·dh + h·dfield)
            let slope = (gradient * field + dfield * height) * (amplitude * w);
            out.gradient += slope;
            // Fit to the slab edge profiles in the snow panorama plan. Use the
            // band's wavelength. The slower envelope derivative stays resolved.
            let transfer = 1.0 / (1.0 + pow(10.0 * transport_length / wavelength, 1.3));
            out.volume_gradient += (gradient * field * transfer + dfield * height) * (amplitude * w);
        }
        rotation = turn * rotation;
        wavelength *= 0.5;
        amplitude *= ratio;
    }
    return out;
}

struct SnowPorous {
    response: f32,
    normal: vec3f,
    coverage: f32,
    spec_area: f32,
    // Heightfield slope of the aggregate, tangent to `n`. This is the pore
    // micro-relief the diffuse body shades, not a colour.
    tangent_slope: vec3f,
}

// Unit-variance octave amplitudes of the packing deviation, before the footprint
// filter. At the 09 cluster film (sun zenith 78°, view zenith 73.5°, azimuth 158°,
// tangent correlation about -0.87, forward about 0.04) radiance CV is about 0.81
// times the filtered std of `response`. The packed-cluster non-specular CVs there
// are 0.47, 0.16 and 0.08 at 0.26, 1.04 and 2.08 mm (`target/powder-transport/grains09`).
const SNOW_AGG_FINE_AMP: f32 = 0.95;
const SNOW_AGG_MID_AMP: f32 = 0.15;
const SNOW_AGG_COARSE_AMP: f32 = 0.12;
const SNOW_AGG_SEED: u32 = 0xa4d30961u;
// Value RMS of `material_gradient_noise3`, from the same lattice the noise unit
// test measures. Value noise cannot build this heightfield: its gradient is
// forced to zero on every lattice plane, so the normal quilts into rectangular
// patches instead of rounded grains.
const SNOW_GRAD_VALUE_SIGMA: f32 = 0.192;

// Minor and major tangent-footprint lengths, in metres. Either axis filters the
// aggregate on its own; a long grazing axis must not discard a resolved short axis.
fn snow_footprint_axes(point: Dual3, n: vec3f) -> vec2f {
    let x = point.dx - n * dot(n, point.dx);
    let y = point.dy - n * dot(n, point.dy);
    let xx = dot(x, x);
    let yy = dot(y, y);
    let xy = dot(x, y);
    let span = sqrt((xx - yy) * (xx - yy) + 4.0 * xy * xy);
    let major2 = 0.5 * (xx + yy + span);
    let minor2 = max(xx + yy - major2, 0.0);
    return vec2f(sqrt(minor2), sqrt(major2));
}

// Alias gate on the short axis (nothing subpixel), times the count of correlation
// lengths inside both axes. The long axis therefore averages as 1/sqrt(N) and a
// resolved short axis still draws a streak.
fn snow_aggregate_weight(spacing_m: f32, foot_minor_m: f32, foot_major_m: f32) -> f32 {
    let gate = material_filter_weight(spacing_m, foot_minor_m);
    if gate <= 0.0 {
        return 0.0;
    }
    let inv = material_refined_reciprocal(spacing_m);
    let minor_r = foot_minor_m * inv;
    let major_r = foot_major_m * inv;
    return gate * inverseSqrt((1.0 + minor_r * minor_r) * (1.0 + major_r * major_r));
}

// Odd map of a centred signal. Mean stays zero when the input is symmetric, and
// the derivative grows with |x|, so pore walls and mound shoulders get steeper
// than a linear noise blob while crowns and pit floors stay rounded.
fn snow_pore_profile(x: f32) -> vec2f {
    let a = abs(x);
    return vec2f(x * (1.0 + 0.28 * a), 1.0 + 0.56 * a);
}

// One world-fixed porous aggregate. Three gradient-noise octaves (grain spacing,
// ×3, ×8) share a domain warp: finer grains sit on the coarse mounds and are
// absent in the gaps, so the holes stay open instead of filling with hash.
// Packing is mean-zero before the clamp, so `grain_forward` does not invent
// diffuse energy. The same field's slope is a resolved heightfield. That slope
// is what shades: a low sun lights the crowns and misses the pore walls, and
// the sky irradiance follows the wall normal. It is not a blue albedo.
fn snow_porous_aggregate(
    stable: vec3f, n: vec3f, state: SnowState, centre: f32, foot_minor: f32, foot_major: f32, occupied: f32,
) -> SnowPorous {
    let crust = clamp(state.crust, 0.0, 1.0);
    let phi = max(state.density_kg_m3 / 917.0, 1e-3);
    // Powder φ 0.164 against the φ 0.35 cluster run: (0.164/φ)^1.6 is 1 and about 0.30.
    let contrast = clamp(pow(0.1636 / phi, 1.6), 0.2, 1.35);
    let open_pores = 1.0 - 0.65 * crust;
    let fine_l = centre;
    let mid_l = centre * 3.0;
    let coarse_l = centre * 8.0;
    let w_f = snow_aggregate_weight(fine_l, foot_minor, foot_major);
    let w_m = snow_aggregate_weight(mid_l, foot_minor, foot_major);
    let w_c = snow_aggregate_weight(coarse_l, foot_minor, foot_major);
    if occupied <= 0.0 || w_f + w_m + w_c <= 0.0 {
        return SnowPorous(0.0, n, 0.0, 0.0, vec3f(0.0));
    }

    let inv_sigma = material_refined_reciprocal(SNOW_GRAD_VALUE_SIGMA);
    let nc = material_gradient_noise3(stable / coarse_l, SNOW_AGG_SEED);
    let c = nc.value * inv_sigma;
    let gc = nc.gradient * (inv_sigma * material_refined_reciprocal(coarse_l));
    let warp_c = nc.gradient * inv_sigma;
    // Coarse mounds against open pores. The low side of the cluster is a gap:
    // mid and fine grains are not drawn there, so the pit is the coarse bowl
    // rather than another octave of salt.
    let edge0 = -0.55;
    let edge1 = 0.45;
    let bt = clamp((c - edge0) / (edge1 - edge0), 0.0, 1.0);
    let belong = bt * bt * (3.0 - 2.0 * bt);
    let d_belong = gc * (6.0 * bt * (1.0 - bt) / (edge1 - edge0));
    let dome = snow_pore_profile(c);

    // Height per unit signal, in metres. On the powder test state the resolved
    // body slope² averages about 0.49 (length RMS ~0.7): a 12° sun misses the
    // away-facing wall while the crown still faces the beam.
    let h_c = centre * 0.95;
    let h_m = centre * 0.30;
    let h_f = centre * 0.09;

    var packing = SNOW_AGG_COARSE_AMP * dome.x * w_c;
    var slope = gc * (dome.y * h_c * w_c);
    if w_m > 0.0 || w_f > 0.0 {
        let nm = material_gradient_noise3(stable / mid_l + warp_c * 0.22, SNOW_AGG_SEED + 0x9e3779b9u);
        let m = nm.value * inv_sigma;
        let gm = nm.gradient * (inv_sigma * material_refined_reciprocal(mid_l));
        packing += SNOW_AGG_MID_AMP * m * belong * w_m;
        slope += (gm * belong + d_belong * m) * (h_m * w_m);
        if w_f > 0.0 {
            let warp_m = nm.gradient * inv_sigma;
            let nf = material_gradient_noise3(stable / fine_l + warp_c * 0.10 + warp_m * 0.18, SNOW_AGG_SEED + 0x3c6ef372u);
            let f = nf.value * inv_sigma;
            let gf = nf.gradient * (inv_sigma * material_refined_reciprocal(fine_l));
            packing += SNOW_AGG_FINE_AMP * f * belong * w_f;
            slope += (gf * belong + d_belong * f) * (h_f * w_f);
        }
    }
    let scale = contrast * open_pores * occupied;
    packing *= scale;
    slope *= scale;
    var tangent_slope = slope - n * dot(slope, n);
    let slope_len = length(tangent_slope);
    // About 53°. Steeper than a 12° sun's complement, short of an overhang.
    if slope_len > 1.35 {
        tangent_slope *= 1.35 / slope_len;
    }
    let resolved = max(w_c, max(w_m, w_f));
    // Rounded-ice Fresnel share of the footprint. Diffuse coverage stays zero:
    // the body normal carries the pores. A facet area here would only steal
    // the smooth lobe, not paint the pits.
    let spec_area = resolved * mix(0.008, 0.004, crust) * occupied * min(contrast, 1.0);
    let grain_n = snow_normalize_or(n - tangent_slope, n);
    return SnowPorous(clamp(-packing, -1.0, 1.0), grain_n, 0.0, spec_area, tangent_slope);
}

// A body-fixed tilt. `salt` keeps a plate from sharing another grain's orientation.
fn snow_tilted_normal(n: vec3f, t: vec3f, b: vec3f, cell: vec3i, slope_rms: f32, salt: u32, slope_limit: f32) -> vec3f {
    let h_mag = max(material_hash_unit(material_hash3i(cell.x, cell.y, cell.z, salt)), 1e-4);
    let h_ang = material_hash_unit(material_hash3i(cell.x, cell.y, cell.z, salt ^ 0x9e3779b9u));
    let mag = min(slope_rms * sqrt(-2.0 * log(h_mag)), slope_limit);
    let ang = h_ang * SNOW_TAU;
    return normalize(n + t * (cos(ang) * mag) + b * (sin(ang) * mag));
}

// Plates are a separate crystal control. The aggregate in slot 0 is the porous
// packing, shared with `response`. `sample_offset_px` is the shading position's
// offset from the pixel centre, in pixels; temporal jitter would otherwise swap
// which grain a pixel sees. Zero keeps the shading position.
struct SnowCrystalFaces {
    faces: array<vec4f, 4>,
    coverage: vec4f,
    // Mean-zero packing deviation consumed as `grain_forward`. A negative value
    // is a mound: less of the forward redistribution, so the lit face is brighter.
    // The pore colour itself is `tangent_slope` on the diffuse body normal.
    response: f32,
    tangent_slope: vec3f,
}

fn snow_crystal_facets(point: Dual3, n: vec3f, state: SnowState, depth_m: f32, sample_offset_px: vec2f) -> SnowCrystalFaces {
    var out: SnowCrystalFaces;
    if depth_m <= 0.0 || state.grain_radius_m <= 0.0 {
        return out;
    }
    let ice_fraction = max(state.density_kg_m3 / 917.0, 1e-3);
    // Mean centre spacing of grains in the aggregate.
    let spacing = max(2.0 * state.grain_radius_m * pow(ice_fraction, -1.0 / 3.0), 1e-5);
    let crust = clamp(state.crust, 0.0, 1.0);
    // One basal face, most of the grain's geometric cross-section. A smaller share
    // leaves the sun-sized highlight under the resolved lobe at centimetre footprints.
    let section = (0.5 * SNOW_TAU) * state.grain_radius_m * state.grain_radius_m;
    let face_area = min(section * (0.9 + 0.4 * crust), 0.5 * spacing * spacing);
    if face_area <= 0.0 {
        return out;
    }
    var faces: array<vec4f, 4>;

    let x = point.dx - n * dot(n, point.dx);
    let y = point.dy - n * dot(n, point.dy);
    let xx = dot(x, x);
    let yy = dot(y, y);
    let xy = dot(x, y);
    let pixel_area = sqrt(max(xx * yy - xy * xy, 0.0));
    let span_n = dot(cross(x, y), n);

    let stable = point.v - point.dx * sample_offset_px.x - point.dy * sample_offset_px.y;
    let axis = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(n.z) > 0.92);
    let t = normalize(cross(axis, n));
    let b = cross(n, t);
    let occupied = smoothstep(0.0, spacing, depth_m);
    let grain_cell = spacing * spacing;
    // Macro (one grain in the pixel) and the wide view are the same functions.
    // `close` only hands diffuse coverage to a plate; it does not switch fields.
    let close = 1.0 - material_smoothstep(0.5 * grain_cell, 1.5 * grain_cell, pixel_area);
    var coverages: array<f32, 4>;

    let foot = snow_footprint_axes(point, n);
    let porous = snow_porous_aggregate(stable, n, state, spacing, foot.x, foot.y, occupied);
    if porous.spec_area > 1e-4 {
        // Specular-only. The diffuse body uses `tangent_slope` through the volume normal.
        faces[0] = vec4f(porous.normal * porous.spec_area, 0.45);
        coverages[0] = 0.0;
    }

    let plate_roughness = mix(0.09, 0.07, crust);
    let plate_chance = mix(mix(0.22, 0.08, crust), mix(0.35, 0.12, crust), close);
    let plate_rms = mix(mix(0.5, 0.18, crust), mix(0.38, 0.14, crust), close);
    let plate_limit = mix(1.25, 1.1, close);
    // Every plate in this pixel has the same area fraction. Skip the search when
    // that fraction cannot move the smooth lobe.
    let plate_share = min(face_area * material_refined_reciprocal(max(pixel_area, 1e-12)), 1.0);
    var slot = 1u;
    var seen: array<vec3i, 25>;
    var seen_n = 0u;
    for (var ring: i32 = 0; ring <= 2 && plate_share > 1e-4; ring++) {
        if slot >= 4u {
            break;
        }
        for (var iu: i32 = -ring; iu <= ring; iu++) {
            for (var iv: i32 = -ring; iv <= ring; iv++) {
                if max(abs(iu), abs(iv)) != ring || slot >= 4u {
                    continue;
                }
                let sample = stable + (t * f32(iu) + b * f32(iv)) * spacing;
                let cell_f = floor(sample / spacing);
                let cell = vec3i(cell_f);
                var duplicate = false;
                for (var s = 0u; s < seen_n; s++) {
                    if all(seen[s] == cell) {
                        duplicate = true;
                    }
                }
                if duplicate {
                    continue;
                }
                if seen_n < 25u {
                    seen[seen_n] = cell;
                    seen_n++;
                }
                if material_hash_unit(material_hash3i(cell.x, cell.y, cell.z, 0x27d4eb2du)) >= plate_chance {
                    continue;
                }
                let h_u = material_hash_unit(material_hash3i(cell.x, cell.y, cell.z, 0x85ebca6bu));
                let h_v = material_hash_unit(material_hash3i(cell.x, cell.y, cell.z, 0xc2b2ae35u));
                let local = stable - cell_f * spacing;
                let du = dot(local, t) - (h_u - 0.5) * spacing;
                let dv = dot(local, b) - (h_v - 0.5) * spacing;
                let offset = -(t * du + b * dv);
                // The face belongs to this pixel only when its centre lies in the pixel.
                if abs(span_n) <= 1e-12 {
                    continue;
                }
                let alpha = dot(cross(offset, y), n) / span_n;
                let beta = dot(cross(x, offset), n) / span_n;
                if abs(alpha) > 0.5 || abs(beta) > 0.5 {
                    continue;
                }
                let unresolved = min(face_area * material_refined_reciprocal(max(pixel_area, 1e-12)), 1.0);
                if unresolved <= 1e-4 {
                    continue;
                }
                let plate_n = snow_tilted_normal(n, t, b, cell, plate_rms, 0x6c62272eu, plate_limit);
                faces[slot] = vec4f(plate_n * unresolved * occupied, plate_roughness);
                coverages[slot] = close * mix(0.82, 0.5, crust) * occupied * unresolved;
                slot++;
            }
        }
    }

    var total = 0.0;
    for (var s = 0u; s < 4u; s++) {
        total += length(faces[s].xyz);
    }
    if total > 1.0 {
        let scale = 1.0 / total;
        for (var s = 0u; s < 4u; s++) {
            faces[s] = vec4f(faces[s].xyz * scale, faces[s].w);
        }
    }
    var cover_sum = 0.0;
    for (var s = 0u; s < 4u; s++) {
        cover_sum += coverages[s];
    }
    if cover_sum > 1.0 {
        let scale = 1.0 / cover_sum;
        for (var s = 0u; s < 4u; s++) {
            coverages[s] *= scale;
        }
    }
    out.faces = faces;
    out.coverage = vec4f(coverages[0], coverages[1], coverages[2], coverages[3]);
    out.response = porous.response;
    out.tangent_slope = porous.tangent_slope;
    return out;
}

// Snow surface relief at a stable material point: deposition roughness everywhere plus the
// producer's forms. Returns the relief normal and the slope variance of relief finer than the
// pixel, which `snow_apply_detail` folds into the interface roughness.
fn snow_surface_relief(point: Dual3, normal: vec3f, state: SnowState, form: SnowForm, depth_m: f32, scattering: f32, sample_offset_px: vec2f) -> SnowSurfaceDetail {
    let n = snow_normalize_or(normal, vec3f(0.0, 0.0, 1.0));
    // A thin deposit truncates the available transport path. The measured
    // wavelength fit is a semi-infinite approximation for deep snow.
    let transport_length = min(depth_m, 1.0 / scattering);
    let base = snow_form_relief(point, n, snow_deposition_form(), state.grain_radius_m, depth_m, transport_length, false);
    let forms = snow_form_relief(point, n, form, state.grain_radius_m, depth_m, transport_length, true);
    var tangent_slope = base.gradient + forms.gradient;
    tangent_slope -= n * dot(tangent_slope, n);
    let slope_len = length(tangent_slope);
    if slope_len > MAX_HEIGHTFIELD_SLOPE {
        tangent_slope *= MAX_HEIGHTFIELD_SLOPE / slope_len;
    }
    let detail_normal = snow_normalize_or(n - tangent_slope, n);
    let crystals = snow_crystal_facets(point, detail_normal, state, depth_m, sample_offset_px);
    // Broad forms stay transport-filtered. Pore walls do not: they are a
    // first-hit microshadow on the diffuse body, so a crown facing the sun
    // stays in the direct beam and a wall facing away is left to the sky.
    var volume_slope = base.volume_gradient + forms.volume_gradient;
    volume_slope += crystals.tangent_slope;
    volume_slope -= n * dot(volume_slope, n);
    volume_slope *= min(1.0, MAX_HEIGHTFIELD_SLOPE / max(length(volume_slope), 1e-6));
    let volume_normal = snow_normalize_or(n - volume_slope, n);
    return SnowSurfaceDetail(detail_normal, volume_normal, crystals.response, base.folded_slope_variance + forms.folded_slope_variance, crystals.faces, crystals.coverage);
}

fn snow_cover_point(state: SnowState) -> SnowCover {
    if state.depth_m > 0.0 {
        return SnowCover(1.0, state.depth_m);
    }
    return SnowCover(0.0, 0.0);
}

fn snow_write_env(sample_in: SurfaceSample, slot: u32, layer: EnvLayer) -> SurfaceSample {
    var s = sample_in;
    var other_has_layer = false;
    if slot == 0u {
        s.env0 = layer;
        other_has_layer = s.env1.kind != ENV_NONE;
    } else {
        s.env1 = layer;
        other_has_layer = s.env0.kind != ENV_NONE;
    }
    if layer.coverage > 0.0 || other_has_layer {
        s.profile |= PROFILE_ENV;
    } else {
        s.profile = s.profile & ~PROFILE_ENV;
    }
    return s;
}

// Apply snow above an already evaluated substrate. No colour lerp happens here: finite slab
// transmission and horizontal coverage in the response layer perform the transition.
fn snow_apply(
    sample_in: SurfaceSample,
    point: Dual3,
    state: SnowState,
    cover: SnowCover,
    optics_params: SnowOpticsParams,
    form: SnowForm,
    slot: u32,
) -> SurfaceSample {
    var sample = sample_in;
    let optics = snow_optics(state, optics_params);
    // Exact zero coverage leaves the layer inactive; do not pay for detail that cannot shade.
    var detail = SnowSurfaceDetail(vec3f(0.0), vec3f(0.0), 0.0, 0.0, array<vec4f, 4>(), vec4f(0.0));
    if cover.coverage > 0.0 {
        detail = snow_surface_relief(point, sample.geom.normal, state, form, cover.covered_depth_m, optics.scattering, vec2f(0.0));
    }
    return snow_apply_detail(sample, optics, cover, detail, slot);
}

// Both terrain and general materials write the same optical layer. A custom
// relief source must supply its unresolved variance alongside the normal.
fn snow_apply_detail(
    sample: SurfaceSample, optics: SnowOptics, cover: SnowCover, detail: SnowSurfaceDetail, slot: u32,
) -> SurfaceSample {
    let roughness = clamp(material_folded_roughness(optics.roughness, detail.folded_slope_variance), 0.0, 1.0);
    let normal = select(vec3f(0.0), detail.normal, cover.coverage > 0.0);
    var layer: EnvLayer;
    layer.kind = ENV_SNOW;
    layer.coverage = cover.coverage;
    layer.color = optics.color;
    layer.roughness = roughness;
    layer.ior = optics.ior;
    layer.thickness = cover.covered_depth_m;
    layer.normal = normal;
    layer.volume_normal = detail.volume_normal;
    layer.scattering = optics.scattering;
    layer.forward = optics.forward;
    layer.grain_forward = (1.0 - optics.forward) * detail.grain_response;
    layer.interface_facets = detail.facet;
    layer.grain_coverage = detail.coverage;
    return snow_write_env(sample, slot, layer);
}

fn snow_apply_point(
    sample: SurfaceSample,
    point: Dual3,
    state: SnowState,
    optics_params: SnowOpticsParams,
    form: SnowForm,
    slot: u32,
) -> SurfaceSample {
    return snow_apply(sample, point, state, snow_cover_point(state), optics_params, form, slot);
}
