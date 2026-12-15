// Local lights (foundations §6): per kind, the light arriving at a point, a point on the light
// to sample, and the polygon integrals a rectangle needs. One module for the raster direct-light
// loop (`lighting::lights`) and the reference path tracer (`trace::path`), so the two agree on the
// light's definition: the same range window, the same cone, the same sphere form factor.
//
// Nothing here knows the material. Callers evaluate the response (`layered_reflection`, or each
// lobe of `layered_indirect`) and multiply it by what this module returns.
//
// Units: a sphere or spot emits `emission` candela (colour × luminous intensity on its axis); a
// rectangle emits `emission` cd/m² from its +axis face. A sphere of radius r has luminance
// I / (π r²). Positions are relative to the view's camera, render axes (so f32 is exact enough).

const PI: f32 = 3.14159265358979;

// `LightRecord::kind`. 0 is the directional kind (not handled here).
const KIND_SPHERE: u32 = 1u;
const KIND_SPOT: u32 = 2u;
const KIND_RECT: u32 = 3u;

struct LocalLight {
    position: vec3f,       // centre, relative to the camera
    radius: f32,           // sphere and spot; 0 for a point or a rectangle
    emission: vec3f,       // cd × colour (sphere, spot) or cd/m² × colour (rectangle)
    kind: u32,
    range: f32,            // metres from the centre; see `local_window`
    axis: vec3f,           // spot: the cone's axis. rectangle: the normal it emits toward
    cos_outer: f32,
    tangent: vec3f,        // rectangle: the width's direction
    cos_inner: f32,
    half_extent: vec2f,    // rectangle: half width, half height
}

fn luminance3(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// Orthonormal basis with `n` as its third column (Duff et al. 2017).
fn basis(n: vec3f) -> mat3x3f {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n);
}

// A direction uniform in solid angle inside the cone of cosine `cos_max` about `axis`.
fn cone_direction(axis: vec3f, cos_max: f32, u: vec2f) -> vec3f {
    let c = 1.0 - u.x * (1.0 - cos_max);
    let s = sqrt(max(1.0 - c * c, 0.0));
    let phi = 2.0 * PI * u.y;
    return normalize(basis(axis) * vec3f(s * cos(phi), s * sin(phi), c));
}

// The one smooth range window, shared by raster and path tracer: (1 − (d / range)⁴)², zero from
// `range` on. A culling bound shaped so no light ends in a visible edge, not a look.
fn local_window(d: f32, range: f32) -> f32 {
    let x = d / range;
    if !(x < 1.0) { return 0.0; }
    let x2 = x * x;
    let w = 1.0 - x2 * x2;
    return w * w;
}

// The spot's falloff for a point seen along unit `from_light` (from the light toward the point):
// smoothstep in cos θ from the outer to the inner cone. `SpotLight::solid_angle` on the CPU
// integrates exactly this function (lumens → candela).
fn spot_cone(axis: vec3f, cos_outer: f32, cos_inner: f32, from_light: vec3f) -> f32 {
    return smoothstep(cos_outer, cos_inner, dot(axis, from_light));
}

// What a sphere or spot looks like from a point: the unit direction to its centre, the distance,
// the illuminance on a surface facing it (lux × colour; window and cone included), and (r / d)².
struct SphereArrival {
    l: vec3f,
    distance: f32,
    illuminance: vec3f,
    sin2: f32,
    valid: bool,
}

fn sphere_arrival(light: LocalLight, p: vec3f) -> SphereArrival {
    let rel = light.position - p;
    let d = length(rel);
    // A point inside the emitter is not lit by it (no outside to receive from).
    if !(d > light.radius) || !(d > 0.0) { return SphereArrival(vec3f(0.0, 0.0, 1.0), d, vec3f(0.0), 0.0, false); }
    let l = rel / d;
    var factor = local_window(d, light.range);
    if light.kind == KIND_SPOT {
        factor *= spot_cone(light.axis, light.cos_outer, light.cos_inner, -l);
    }
    if !(factor > 0.0) { return SphereArrival(l, d, vec3f(0.0), 0.0, false); }
    let r = light.radius / d;
    return SphereArrival(l, d, light.emission * (factor / (d * d)), r * r, true);
}

// Irradiance over luminance (E / L) at a point whose normal makes angle θ with the direction to
// a sphere of angular radius σ (sin²σ = `sin2`): the cosine-weighted solid angle of the part
// above the horizon. Whole sphere above: π sin²σ cos θ. Across the horizon: the exact clipped
// form (Snyder 1996 as given in Lagarde and de Rousiers, "Moving Frostbite to PBR", 2014, §4.7).
fn sphere_form(cos_t: f32, sin2: f32) -> f32 {
    if cos_t * cos_t > sin2 { return PI * sin2 * max(cos_t, 0.0); }
    let sin_t = max(sqrt(max(1.0 - cos_t * cos_t, 0.0)), 1e-6);
    let x = sqrt(max(1.0 / sin2 - 1.0, 0.0));
    let y = clamp(-x * cos_t / sin_t, -1.0, 1.0);
    let s = sin_t * sqrt(max(1.0 - y * y, 0.0));
    return max((cos_t * acos(y) - x * s) * sin2 + atan2(s, x), 0.0);
}

// Where to evaluate the response for a sphere, and by how much to scale it, so that response ×
// illuminance equals the response times the true irradiance. Entirely above the normal's
// horizon, the sphere gives exactly the point formula: the centre, scale 1. Across the horizon,
// the response is evaluated at the horizon-grazing direction toward the centre (cos = sin σ,
// where the two formulas meet) and scaled by the clipped form factor over that cosine; wholly
// below, scale 0.
struct SphereHorizon {
    l: vec3f,
    scale: f32,
}

fn sphere_horizon(l: vec3f, n: vec3f, sin2: f32) -> SphereHorizon {
    let cos_t = dot(n, l);
    let sin_s = sqrt(sin2);
    if !(sin2 > 0.0) || cos_t >= sin_s { return SphereHorizon(l, 1.0); }
    if cos_t <= -sin_s { return SphereHorizon(l, 0.0); }
    let t = l - n * cos_t;
    let len = length(t);
    let around = select(basis(n)[0], t / max(len, 1e-12), len > 1e-6);
    let l_eval = normalize(n * sin_s + around * sqrt(max(1.0 - sin2, 0.0)));
    return SphereHorizon(l_eval, sphere_form(cos_t, sin2) / (PI * sin2 * sin_s));
}

// ---- Sampling: a point on the light --------------------------------------------------------

// One sample of the light from a point. `weight` is radiance × window × cone ÷ solid-angle pdf
// (lux × colour, per unit of response): the estimate of the light's contribution is
// `layered_reflection(s, dir, v) × weight`. `distance` is to the sampled point, for the shadow
// ray. `pdf` is the solid-angle density the sample was drawn with, within this light (zero for a
// point light, whose one direction is not a continuous strategy): the same function `local_hit`
// reports for a ray that finds the light, so a path tracer can weight the two strategies against
// each other. A point light has no area to sample, so it is its one direction with its illuminance
// as the weight.
struct LightSample {
    dir: vec3f,
    distance: f32,
    weight: vec3f,
    pdf: f32,
    valid: bool,
}

fn light_sample_none() -> LightSample {
    return LightSample(vec3f(0.0, 0.0, 1.0), 0.0, vec3f(0.0), 0.0, false);
}

// Solid angle of the cone a sphere subtends, 2π (1 − cos α), written so it survives a tiny
// (r / d)²: sin²α / (1 + cos α).
fn sphere_cone_omega(sin2: f32) -> f32 {
    return 2.0 * PI * sin2 / (1.0 + sqrt(max(1.0 - sin2, 0.0)));
}

fn local_sample(light: LocalLight, p: vec3f, u: vec2f) -> LightSample {
    if light.kind == KIND_RECT {
        return rect_sample(light, p, u);
    }
    let a = sphere_arrival(light, p);
    if !a.valid { return light_sample_none(); }
    if !(light.radius > 0.0) { return LightSample(a.l, a.distance, a.illuminance, 0.0, true); }
    // Uniform in solid angle over the cone the sphere subtends. The sampled direction's first
    // intersection with the sphere is the point on the light; its radiance is I / (π r²), and
    // radiance / pdf = I / (π r²) × Ω with Ω = 2π (1 − cos α).
    let cos_a = sqrt(max(1.0 - a.sin2, 0.0));
    let dir = cone_direction(a.l, cos_a, u);
    let omega = sphere_cone_omega(a.sin2);
    let radiance = a.illuminance * (a.distance * a.distance) / (PI * light.radius * light.radius);
    let t = a.distance * dot(a.l, dir);
    let h = sqrt(max(light.radius * light.radius - a.distance * a.distance * (1.0 - dot(a.l, dir) * dot(a.l, dir)), 0.0));
    return LightSample(dir, t - h, radiance * omega, 1.0 / omega, true);
}

// Rectangle corners relative to `p`, counter-clockwise seen from the emitting side.
fn rect_corners(light: LocalLight, p: vec3f) -> array<vec3f, 4> {
    let bitangent = cross(light.axis, light.tangent);
    let c = light.position - p;
    let x = light.tangent * light.half_extent.x;
    let y = bitangent * light.half_extent.y;
    return array<vec3f, 4>(c - x - y, c + x - y, c + x + y, c - x + y);
}

// A point is lit by a one-sided rectangle only from its front.
fn rect_faces(light: LocalLight, p: vec3f) -> bool {
    return dot(light.axis, p - light.position) > 0.0;
}

// Solid angle of the rectangle seen from `p`: two triangles by Van Oosterom and Strackee (1983),
// whose arctangent keeps its relative accuracy as the rectangle gets small.
fn rect_solid_angle(light: LocalLight, p: vec3f) -> f32 {
    let c = rect_corners(light, p);
    return triangle_solid_angle(c[0], c[1], c[2]) + triangle_solid_angle(c[0], c[2], c[3]);
}

fn triangle_solid_angle(a: vec3f, b: vec3f, c: vec3f) -> f32 {
    let la = length(a);
    let lb = length(b);
    let lc = length(c);
    let num = abs(dot(a, cross(b, c)));
    let den = la * lb * lc + dot(a, b) * lc + dot(a, c) * lb + dot(b, c) * la;
    return 2.0 * atan2(num, den);
}

// Below this solid angle the spherical rectangle's internal angles (π minus a nearly-π sum) lose
// their digits in f32; a rectangle this small is also a nearly constant integrand over its
// solid angle, so uniform area sampling is as good. The switch depends on the point and the
// rectangle only, so the sampler and `local_hit` agree on it.
const RECT_AREA_SAMPLING_BELOW: f32 = 1.0e-3;

// The solid-angle density of one rectangle's sampler along `dir` (the ray is known to hit the
// emitting face at distance `t`): 1 / Ω spherical, d² / (cos θ_light × area) when small.
fn rect_pdf(light: LocalLight, p: vec3f, dir: vec3f, t: f32) -> f32 {
    let omega = rect_solid_angle(light, p);
    if omega >= RECT_AREA_SAMPLING_BELOW { return 1.0 / omega; }
    let cos_l = -dot(light.axis, dir);
    let area = 4.0 * light.half_extent.x * light.half_extent.y;
    return t * t / (cos_l * area);
}

// Uniform in solid angle over the spherical rectangle (Ureña, Fajardo and King, "An Area-Preserving
// Parametrization for Spherical Rectangles", 2013), with the rectangle's own frame: x its width,
// y its height, z its emitting normal (point in front, so z0 < 0). Radiance over density is
// L × Ω, with no cosine and no distance in it.
fn rect_sample_spherical(light: LocalLight, p: vec3f, omega: f32, u: vec2f) -> LightSample {
    let bitangent = cross(light.axis, light.tangent);
    let ex = 2.0 * light.half_extent.x;
    let ey = 2.0 * light.half_extent.y;
    let corner = light.position - p - light.tangent * light.half_extent.x - bitangent * light.half_extent.y;
    let z0 = dot(corner, light.axis);
    let x0 = dot(corner, light.tangent);
    let y0 = dot(corner, bitangent);
    let x1 = x0 + ex;
    let y1 = y0 + ey;
    let v00 = vec3f(x0, y0, z0);
    let v01 = vec3f(x0, y1, z0);
    let v10 = vec3f(x1, y0, z0);
    let v11 = vec3f(x1, y1, z0);
    let n0 = normalize(cross(v00, v10));
    let n2 = normalize(cross(v11, v01));
    let n3 = normalize(cross(v01, v00));
    let g2 = acos(clamp(-dot(n2, n3), -1.0, 1.0));
    let g3 = acos(clamp(-dot(n3, n0), -1.0, 1.0));
    let b0 = n0.z;
    let b1 = n2.z;
    let k = 2.0 * PI - g2 - g3;
    // Where along the first edge direction: the cone of planes that cuts off fraction u of Ω.
    let au = u.x * omega + k;
    let fu = (cos(au) * b0 - b1) / sin(au);
    let cu = clamp(select(-1.0, 1.0, fu > 0.0) / sqrt(fu * fu + b0 * b0), -1.0, 1.0);
    let xu = clamp(-(cu * z0) / sqrt(max(1.0 - cu * cu, 1e-12)), x0, x1);
    // And along the second, between the two horizon-bounding planes at that x.
    let d2 = xu * xu + z0 * z0;
    let h0 = y0 / sqrt(d2 + y0 * y0);
    let h1 = y1 / sqrt(d2 + y1 * y1);
    let hv = h0 + u.y * (h1 - h0);
    let yv = select(y1, hv * sqrt(d2) / sqrt(1.0 - hv * hv), hv * hv < 1.0 - 1e-6);
    let rel = light.tangent * xu + bitangent * yv + light.axis * z0;
    let d = length(rel);
    let window = local_window(length(light.position - p), light.range);
    return LightSample(rel / d, d, light.emission * (window * omega), 1.0 / omega, true);
}

// Uniform in area, converted to solid angle: pdf = d² / (cos θ_light × area). Radiance is the
// rectangle's luminance, so radiance / pdf = L × cos θ_light × area / d².
fn rect_sample_area(light: LocalLight, p: vec3f, u: vec2f) -> LightSample {
    let bitangent = cross(light.axis, light.tangent);
    let q = light.position + light.tangent * (light.half_extent.x * (2.0 * u.x - 1.0)) + bitangent * (light.half_extent.y * (2.0 * u.y - 1.0));
    let rel = q - p;
    let d2 = dot(rel, rel);
    let d = sqrt(d2);
    let dir = rel / d;
    let cos_l = dot(light.axis, -dir);
    if !(cos_l > 0.0) || !(d2 > 0.0) { return light_sample_none(); }
    let area = 4.0 * light.half_extent.x * light.half_extent.y;
    let window = local_window(length(light.position - p), light.range);
    return LightSample(dir, d, light.emission * (window * cos_l * area / d2), d2 / (cos_l * area), true);
}

fn rect_sample(light: LocalLight, p: vec3f, u: vec2f) -> LightSample {
    if !rect_faces(light, p) { return light_sample_none(); }
    if !(local_window(length(light.position - p), light.range) > 0.0) { return light_sample_none(); }
    let omega = rect_solid_angle(light, p);
    if omega >= RECT_AREA_SAMPLING_BELOW { return rect_sample_spherical(light, p, omega, u); }
    return rect_sample_area(light, p, u);
}

// ---- Finding a light along a ray ------------------------------------------------------------

// A ray from `p` along unit `dir` that reaches the light's emitting surface: the distance, the
// radiance (nits × colour; window and cone included, the same value every sampled point of the
// light carries toward `p`) and the solid-angle density `local_sample` draws this direction with.
// A point light, a point inside a sphere and a rectangle's back are never found.
struct LightHit {
    t: f32,
    radiance: vec3f,
    pdf: f32,
    valid: bool,
}

fn light_hit_none() -> LightHit {
    return LightHit(0.0, vec3f(0.0), 0.0, false);
}

fn local_hit(light: LocalLight, p: vec3f, dir: vec3f) -> LightHit {
    if light.kind == KIND_RECT {
        if !rect_faces(light, p) { return light_hit_none(); }
        let facing = dot(light.axis, dir);
        if !(facing < 0.0) { return light_hit_none(); }
        let t = dot(light.axis, light.position - p) / facing;
        if !(t > 0.0) { return light_hit_none(); }
        let local = p + dir * t - light.position;
        let bitangent = cross(light.axis, light.tangent);
        if abs(dot(local, light.tangent)) > light.half_extent.x || abs(dot(local, bitangent)) > light.half_extent.y { return light_hit_none(); }
        let window = local_window(length(light.position - p), light.range);
        if !(window > 0.0) { return light_hit_none(); }
        return LightHit(t, light.emission * window, rect_pdf(light, p, dir, t), true);
    }
    if !(light.radius > 0.0) { return light_hit_none(); }
    let a = sphere_arrival(light, p);
    if !a.valid { return light_hit_none(); }
    // The ray meets the sphere inside the cone about the centre: |p + t dir − centre| = r.
    let oc = p - light.position;
    let b = dot(oc, dir);
    let disc = b * b - (dot(oc, oc) - light.radius * light.radius);
    if !(b < 0.0) || !(disc > 0.0) { return light_hit_none(); }
    let radiance = a.illuminance * (a.distance * a.distance) / (PI * light.radius * light.radius);
    return LightHit(-b - sqrt(disc), radiance, 1.0 / sphere_cone_omega(a.sin2), true);
}

// How much a light is worth sampling at `p`, for choosing among many: luminance of the
// illuminance it could deliver on a surface facing it. Never negative, zero when it reaches nothing.
fn local_selection_weight(light: LocalLight, p: vec3f) -> f32 {
    if light.kind == KIND_RECT {
        if !rect_faces(light, p) { return 0.0; }
        let rel = light.position - p;
        let d2 = max(dot(rel, rel), 1e-6);
        let window = local_window(sqrt(d2), light.range);
        let cos_l = max(dot(light.axis, -rel) / sqrt(d2), 0.0);
        return luminance3(light.emission) * 4.0 * light.half_extent.x * light.half_extent.y * window * cos_l / d2;
    }
    let a = sphere_arrival(light, p);
    return select(0.0, luminance3(a.illuminance), a.valid);
}

// ---- Polygon integrals ---------------------------------------------------------------------

// Cosine-weighted solid angle of a convex polygon over π (the Lambert form factor): the exact
// edge sum (Baum et al. 1989) after clipping the polygon to the horizon z > 0. `m` first turns
// the corners into the integration frame: the identity-with-z-up frame of a cosine lobe, or a
// linearly transformed cosine's inverse (Heitz et al. 2016) times the lobe frame. The result is
// the fraction of that lobe's mass the polygon covers.
fn polygon_factor(corners: array<vec3f, 4>, m: mat3x3f) -> f32 {
    var poly: array<vec3f, 5>;
    var count = 0u;
    var prev = m * corners[3];
    for (var i = 0u; i < 4u; i++) {
        let cur = m * corners[i];
        let prev_in = prev.z > 0.0;
        let cur_in = cur.z > 0.0;
        if prev_in != cur_in {
            let t = prev.z / (prev.z - cur.z);
            poly[count] = mix(prev, cur, t);
            count++;
        }
        if cur_in {
            poly[count] = cur;
            count++;
        }
        prev = cur;
    }
    if count < 3u { return 0.0; }
    var sum = 0.0;
    var a = normalize(poly[count - 1u]);
    for (var i = 0u; i < count; i++) {
        let b = normalize(poly[i]);
        let c = cross(a, b);
        let s = length(c);
        // The arc's angle times the z of its plane's normal; a zero-length edge adds nothing.
        if s > 1e-12 {
            sum += atan2(s, dot(a, b)) * c.z / s;
        }
        a = b;
    }
    return abs(sum) / (2.0 * PI);
}
