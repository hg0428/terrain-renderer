// Atmosphere-driven sky background and aerial perspective. One fullscreen composite in the Sky
// phase reads the opaque colour and motion copies, the depth, and the sky-view and aerial
// tables baked earlier in the frame. Above the atmosphere the table's zenith map recentres on
// the shell tangent, so the limb does not need a per-pixel march. A ray that misses the shell is
// exactly black. The composite writes the finished linear, pre-exposed HDR
// colour and the motion target. Empty pixels reproject at infinity; surfaces keep the motion
// their own pass wrote.
//
// Geometry and units:
//   - render space has the camera at the origin and world-frame axes (decision 0004);
//   - `AtmosphereView.up * r` is therefore the camera's position relative to the planet centre;
//   - depth is reversed-Z with an infinite far plane: exactly 0 means no opaque surface;
//   - lighting records with LIGHT_TRANSMITTED carry lux × colour above the atmosphere. Lux
//     records are already-received surface illumination by contract and cannot drive scattering.
//
// The ray marcher returns nits for lux in. The scene copy is already multiplied by the view's
// pre-exposure, so the in-scattered luminance is multiplied by it here before composition.

import gpu::pass_tex2d_array_sample_level;
import render_core::view::{VIEW_HISTORY_VALID, VIEW_PREVIOUS_EQUALS_CURRENT, views};
import lighting::atmosphere::atmosphere_raymarch;
import lighting::cloud::{CloudEval, CloudLayerGpu, cloud_composite_sky, cloud_layer_eval};
import lighting::fog::{
    FogLayerGpu, fog_albedo, fog_altitude, fog_ceiling_m, fog_column_above, fog_column_between, fog_enabled, fog_optical_depth, fog_phase, fog_phase_order,
    fog_sample_phase, fog_transmittance_to_space,
};
import shaders::atmosphere::{ATM_FRAC_1_PI, Atmosphere, ray_intersects_ground, ray_segment, ray_sphere_intersect};
import lighting::lights::{
    LIGHT_TRANSMITTED, NO_ATMOSPHERE, AtmosphereView, atmospheres, light_range, light_ranges,
    light_records, light_volume_visibility, multiscattering_luts, sun_transmittance, transmittance_luts,
};
import sky::map::{
    aerial_path_max, aerial_path_start, aerial_range, aerial_slice_coord_path,
    decode_sky_light, direction_to_lut_uv,
};

struct SkyDraw {
    view: u32,
    slices: u32,
    steps: u32,
    horizon_direct_width: f32,
    fog: FogLayerGpu,
    cloud: CloudLayerGpu,
}
var<immediate> sky_draw: SkyDraw;

@group(3) @binding(0) var scene_colour: texture_2d<f32>;
@group(3) @binding(1) var scene_depth: texture_depth_2d;
@group(3) @binding(2) var scene_motion: texture_2d<f32>;
@group(3) @binding(3) var sky_light: texture_2d_array<f32>;
@group(3) @binding(4) var sky_trans: texture_2d_array<f32>;
@group(3) @binding(5) var aerial_light: texture_2d_array<f32>;
@group(3) @binding(6) var aerial_trans: texture_2d_array<f32>;

struct SkyVertex {
    @builtin(position) position: vec4f,
}

@vertex
fn sky_vs(@builtin(vertex_index) vertex: u32) -> SkyVertex {
    let xy = vec2f(f32((vertex << 1u) & 2u), f32(vertex & 2u)) * 2.0 - 1.0;
    var out: SkyVertex;
    out.position = vec4f(xy, 0.0, 1.0);
    return out;
}

// The direction of the pixel centre in render space. At clip depth 1 the inverse projection's
// homogeneous scale is positive, so normalising the un-divided xyz gives the same direction.
fn pixel_direction(view: u32, ndc: vec2f) -> vec3f {
    let p = views[view].render_from_clip * vec4f(ndc, 1.0, 1.0);
    return normalize(p.xyz);
}

// The render-space position whose projection is `(ndc, depth)`. Only called for depth > 0.
fn pixel_position(view: u32, ndc: vec2f, depth: f32) -> vec3f {
    let p = views[view].render_from_clip * vec4f(ndc, depth, 1.0);
    return p.xyz / p.w;
}

// Angle between unit directions. `acos(dot)` loses several bits at pixel scale because the
// dot product rounds very close to one; atan2 of the perpendicular and parallel components is
// accurate for the small angles that control sun-disc antialiasing.
fn unit_angle(a: vec3f, b: vec3f) -> f32 {
    return atan2(length(cross(a, b)), clamp(dot(a, b), -1.0, 1.0));
}

// Angular radius of roughly one pixel around the ray, measured exactly from the same inverse
// projection rather than guessed from the vertical field of view. The disc edge is smoothed over
// ± this radius so a correctly exposed sun does not shimmer as camera resolution or pose changes.
fn pixel_angular_radius(view: u32, ndc: vec2f, direction: vec3f) -> f32 {
    let size = views[view].render_size.xy;
    let dx = pixel_direction(view, ndc + vec2f(2.0 / size.x, 0.0));
    let dy = pixel_direction(view, ndc + vec2f(0.0, 2.0 / size.y));
    let ax = unit_angle(direction, dx);
    let ay = unit_angle(direction, dy);
    return 0.25 * (ax + ay);
}

// Uniform-disc radiance for one directional light. `visible` is the atmosphere/terminator
// transmittance (or 1 in airless space or for an already received Lux record). Coverage is only
// the pixel-footprint antialiasing term.
fn sun_disc_radiance(toward: vec3f, angular_radius: f32, illuminance: vec3f, direction: vec3f, pixel_radius: f32, visible: vec3f) -> vec3f {
    if angular_radius <= 0.0 {
        return vec3f(0.0);
    }
    let angle = unit_angle(direction, toward);
    let coverage = 1.0 - smoothstep(angular_radius - pixel_radius, angular_radius + pixel_radius, angle);
    if coverage <= 0.0 {
        return vec3f(0.0);
    }
    let sin_alpha = sin(angular_radius);
    let projected_solid_angle = sin_alpha * sin_alpha / ATM_FRAC_1_PI;
    return coverage * visible * (illuminance / projected_solid_angle);
}

struct SkyOut {
    @location(0) color: vec4f,
    @location(1) motion: vec2f,
}

// Pixel position of a clip-space point, matching the mesh and terrain motion contract.
fn motion_pixel(clip: vec4f, render_size: vec2f) -> vec2f {
    let ndc = clip.xy / clip.w;
    return vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * render_size;
}

// Background pixels have no surface to track. Reproject the view ray at infinity: w = 0 drops
// translation, which is the parallax of a direction. Exact zero when the view has no history or
// its clip matrix is bit-identical to last frame.
fn background_motion(view: u32, direction: vec3f) -> vec2f {
    let flags = views[view].ids.y;
    if (flags & VIEW_HISTORY_VALID) == 0u || (flags & VIEW_PREVIOUS_EQUALS_CURRENT) != 0u {
        return vec2f(0.0);
    }
    let current = views[view].clip_from_render * vec4f(direction, 0.0);
    let previous = views[view].reproject_clip_from_render * vec4f(direction, 0.0);
    if abs(current.w) < 1e-6 || abs(previous.w) < 1e-6 {
        return vec2f(0.0);
    }
    return motion_pixel(previous, views[view].render_size.xy) - motion_pixel(current, views[view].render_size.xy);
}

// Direct cumulative aerial march for the narrow grazing band where the ground horizon makes the
// volume's angular interpolation a poor reconstruction filter. Outside this band the volume is
// accurate and much cheaper; inside it correctness is more important than the extra march. The
// step count is the sky/background quality count because these are long atmospheric paths.
fn march_aerial_direct(view: u32, layer: u32, atm: Atmosphere, pos: vec3f, dir: vec3f, distance: f32, include_ground: bool) -> AerialSample {
    var luminance = vec3f(0.0);
    var transmittance = vec3f(1.0);
    var have_transmitted = false;
    // These pixels are exactly the ones the volume reconstructs worst: long, sparse, grazing
    // chords near the shell top as well as short dense ground paths. Reduced midpoint counts were
    // accurate near the ground but produced double-digit errors at 50–100 km, so the direct band
    // deliberately uses the full sky/background quadrature everywhere.
    let direct_steps = max(sky_draw.steps, 1u);
    let range = light_range(view);
    for (var i = range.x; i < range.x + range.y; i += 1u) {
        let record = light_records[i];
        if (record.flags & LIGHT_TRANSMITTED) == 0u {
            continue;
        }
        let march = atmosphere_raymarch(
            transmittance_luts, multiscattering_luts, light_ranges.header.filter_sampler, layer, atm,
            pos, dir, distance, record.toward, record.illuminance, direct_steps, include_ground,
        );
        luminance += march.luminance;
        if !have_transmitted {
            transmittance = march.transmittance;
            have_transmitted = true;
        }
    }
    if !have_transmitted {
        let march = atmosphere_raymarch(
            transmittance_luts, multiscattering_luts, light_ranges.header.filter_sampler, layer, atm,
            pos, dir, distance, vec3f(0.0, 1.0, 0.0), vec3f(0.0), direct_steps, false,
        );
        transmittance = march.transmittance;
    }
    return AerialSample(luminance, transmittance);
}

fn sample_sky(view: u32, dir: vec3f, av: AtmosphereView, atm: Atmosphere) -> vec3f {
    let dims = vec2f(textureDimensions(sky_light));
    let uv = direction_to_lut_uv(atm, av.r, av.up, dir, dims);
    let smp = light_ranges.header.filter_sampler;
    let encoded = pass_tex2d_array_sample_level(sky_light, smp, uv, view, 0.0).rgb;
    return decode_sky_light(encoded);
}

fn sample_sky_transmittance(view: u32, dir: vec3f, av: AtmosphereView, atm: Atmosphere) -> vec3f {
    let dims = vec2f(textureDimensions(sky_trans));
    let uv = direction_to_lut_uv(atm, av.r, av.up, dir, dims);
    let smp = light_ranges.header.filter_sampler;
    return pass_tex2d_array_sample_level(sky_trans, smp, uv, view, 0.0).rgb;
}

struct AerialSample {
    luminance: vec3f,
    transmittance: vec3f,
}

fn texel_direction(view: u32, uv: vec2f) -> vec3f {
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return pixel_direction(view, ndc);
}

// Cumulative aerial values at one physical distance along one volume texel's ray. Slice meaning
// is direction-dependent near the ground, so depth interpolation must happen before spatial
// interpolation. Hardware trilinear sampling would do the opposite and mix unrelated path lengths
// across the horizon.
fn aerial_texel_at_distance(
    view: u32,
    texel: vec2i,
    distance: f32,
    slices: u32,
    r: f32,
    up: vec3f,
    atm: Atmosphere,
) -> AerialSample {
    let dims = vec2i(textureDimensions(aerial_light).xy);
    let xy = clamp(texel, vec2i(0), dims - vec2i(1));
    let uv = (vec2f(xy) + 0.5) / vec2f(dims);
    let direction = texel_direction(view, uv);
    var range = aerial_range(r, atm.bottom_radius, atm.top_radius);
    let mu = dot(direction, up);
    range.max_distance = aerial_path_max(atm, r, mu, range.max_distance);
    let start = aerial_path_start(atm, r, mu);
    let coord = aerial_slice_coord_path(distance, slices, range, start);
    let i0 = u32(clamp(floor(coord), 0.0, f32(slices - 1u)));
    let i1 = min(i0 + 1u, slices - 1u);
    let t = saturate(coord - f32(i0));
    let base = view * slices;
    let l0 = textureLoad(aerial_light, xy, base + i0, 0).rgb;
    let l1 = textureLoad(aerial_light, xy, base + i1, 0).rgb;
    let t0 = textureLoad(aerial_trans, xy, base + i0, 0).rgb;
    let t1 = textureLoad(aerial_trans, xy, base + i1, 0).rgb;
    return AerialSample(mix(l0, l1, t), mix(t0, t1, t));
}

fn sample_aerial(view: u32, uv: vec2f, distance: f32, up: vec3f, r: f32, atm: Atmosphere) -> AerialSample {
    let slices = max(sky_draw.slices, 1u);
    let dims = vec2i(textureDimensions(aerial_light).xy);
    let p = uv * vec2f(dims) - 0.5;
    let x0 = i32(floor(p.x));
    let y0 = i32(floor(p.y));
    let fx = saturate(p.x - f32(x0));
    let fy = saturate(p.y - f32(y0));
    var luminance = vec3f(0.0);
    var transmittance = vec3f(0.0);
    // Cubic Lagrange horizontally with the stencil shifted inward at the edges. The orbital
    // ground distance and scattering weight are smooth but strongly curved across the width;
    // linear interpolation was the dominant long-path error. Vertical variation is sharper and
    // already uses the volume's dense rows, so it stays linear.
    let dims_x = textureDimensions(aerial_light).x;
    let stencil = clamp(x0 - 1, 0, i32(dims_x) - 4);
    let u = p.x - f32(stencil);
    let wx = array<f32, 4>(
        -((u - 1.0) * (u - 2.0) * (u - 3.0)) / 6.0,
        (u * (u - 2.0) * (u - 3.0)) / 2.0,
        -(u * (u - 1.0) * (u - 3.0)) / 2.0,
        (u * (u - 1.0) * (u - 2.0)) / 6.0,
    );
    if r > atm.top_radius + 1.0 {
        for (var yy = 0; yy < 2; yy += 1) {
            for (var xx = 0; xx < 4; xx += 1) {
                let corner = vec2i(stencil + xx, y0 + yy);
                let sample = aerial_texel_at_distance(view, corner, distance, slices, r, up, atm);
                let wy = select(1.0 - fy, fy, yy == 1);
                let weight = wx[xx] * wy;
                luminance += sample.luminance * weight;
                transmittance += sample.transmittance * weight;
            }
        }
    } else {
        for (var yy = 0; yy < 2; yy += 1) {
            for (var xx = 0; xx < 2; xx += 1) {
                let corner = vec2i(x0 + xx, y0 + yy);
                let sample = aerial_texel_at_distance(view, corner, distance, slices, r, up, atm);
                let wx_linear = select(1.0 - fx, fx, xx == 1);
                let wy = select(1.0 - fy, fy, yy == 1);
                let weight = wx_linear * wy;
                luminance += sample.luminance * weight;
                transmittance += sample.transmittance * weight;
            }
        }
    }
    return AerialSample(max(luminance, vec3f(0.0)), clamp(transmittance, vec3f(0.0), vec3f(1.0)));
}

const FOG_TERMS: u32 = 5u; // TMPDEBUG
const FOG_STEPS: u32 = 12u;
const FOG_SKY_DIRS: u32 = 8u;
const FOG_MEAN_DIRS: u32 = 8u;

// Six-point Gauss-Legendre rule on [0, 1].
const GL_X = array<f32, 6>(0.0337652429, 0.1693953068, 0.3806904070, 0.6193095930, 0.8306046932, 0.9662347571);
const GL_W = array<f32, 6>(0.0856622462, 0.1803807865, 0.2339569673, 0.2339569673, 0.1803807865, 0.0856622462);

// The mean over the directions on one side of a plane-parallel layer of the transmittance to its
// edge through vertical optical depth `column`: the exponential integral E2(column), which is
// also the fraction of isotropic light that crosses the layer instead of scattering.
fn fog_exponential_integral(column: f32) -> f32 {
    var sum = 0.0;
    for (var i = 0u; i < 6u; i++) {
        sum += GL_W[i] * exp(-column / GL_X[i]);
    }
    return sum;
}

// Mean intensity at a point of light that has scattered once, per unit of the isotropic first-scatter
// emission the sun's beam leaves there (emission 1 at the point, falling with the beam's depth in the
// layer as exp(-optical depth / mu_sun)): the arrival of that emission along rays up and down, in
// closed form for each direction and integrated over the polar cosine with six nodes.
// `column_up` and `column_down` are the vertical optical depths from the point to space and to the
// medium's bottom; the beam's emission above the point is larger by exp(column / mu_sun).
fn fog_sun_arrival(column_up: f32, column_down: f32, mu_sun: f32) -> f32 {
    var sum = 0.0;
    for (var i = 0u; i < 6u; i++) {
        let mu = GL_X[i];
        // From above: emission exp((column_up - tau') / mu_sun) along the path to the top.
        let a = clamp(column_up * (1.0 / mu_sun - 1.0 / mu), -80.0, 60.0);
        let ratio = mu / mu_sun - 1.0;
        var up = column_up / mu_sun;
        if abs(ratio) > 1.0e-3 {
            up = (exp(a) - 1.0) / ratio;
        }
        // From below: emission exp(-(tau' - tau) / mu_sun) along the path to the bottom.
        let down = (1.0 - exp(-column_down * (1.0 / mu_sun + 1.0 / mu))) / (1.0 + mu / mu_sun);
        sum += GL_W[i] * (up + down);
    }
    return 0.5 * sum;
}

@fragment
fn sky_fs(in: SkyVertex) -> SkyOut {
    let view = sky_draw.view;
    let texel = vec2i(floor(in.position.xy));
    let scene = textureLoad(scene_colour, texel, 0);
    let copied_motion = textureLoad(scene_motion, texel, 0).xy;
    if view >= light_ranges.header.view_count {
        var out: SkyOut;
        out.color = vec4f(scene.rgb, 1.0);
        out.motion = copied_motion;
        return out;
    }
    let av = atmospheres.views[view];
    let has_atmosphere = av.atmosphere != NO_ATMOSPHERE && av.atmosphere < 4u;

    let size = views[view].render_size.xy;
    let uv = in.position.xy / size;
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let direction = pixel_direction(view, ndc);
    let pixel_radius = pixel_angular_radius(view, ndc, direction);
    let depth = textureLoad(scene_depth, texel, 0);

    // Reversed infinite depth: exactly zero is the far plane/no surface. The sky-view table
    // holds that ray, including the analytic ground. A surface distance samples the aerial
    // volume, whose march stopped at the surface so the shaded colour stays the caller's.
    var inscatter = vec3f(0.0);
    var transmittance = vec3f(1.0);
    // Whether the air was marched directly (the grazing band and the limb), where the aerial
    // volume is not a good reconstruction at distances short of the end of the ray.
    var aerial_direct = false;
    if has_atmosphere {
        let atm = atmospheres.params[av.atmosphere];
        let mu = dot(direction, av.up);
        if depth == 0.0 {
            // A ray that misses the shell is exactly black. Sampling the table would bleed the
            // limb into that pixel through bilinear filtering.
            let segment = ray_segment(atm, av.r, dot(direction, av.up));
            if segment.end <= segment.start {
                inscatter = vec3f(0.0);
                transmittance = vec3f(1.0);
            } else {
                let ratio = min(atm.bottom_radius / max(av.r, atm.bottom_radius), 1.0);
                let horizon_mu = -sqrt(max(1.0 - ratio * ratio, 0.0));
                let horizon_sine = sqrt(max(1.0 - horizon_mu * horizon_mu, 0.0));
                let direct_mu = sky_draw.horizon_direct_width * horizon_sine;
                if av.r > atm.top_radius + 1.0 && abs(mu - horizon_mu) < direct_mu {
                    let direct = march_aerial_direct(view, av.atmosphere, atm, av.up * av.r, direction, 1e30, true);
                    aerial_direct = true;
                    inscatter = direct.luminance;
                    transmittance = direct.transmittance;
                } else {
                    inscatter = sample_sky(view, direction, av, atm);
                    transmittance = sample_sky_transmittance(view, direction, av, atm);
                }
            }
        } else {
            let distance = min(length(pixel_position(view, ndc, depth)), 1e30);
            let ratio = min(atm.bottom_radius / max(av.r, atm.bottom_radius), 1.0);
            let horizon_mu = -sqrt(max(1.0 - ratio * ratio, 0.0));
            // `mu` is cosine zenith. Near the horizon its angular sensitivity is the horizontal
            // sine factor `sqrt(1 - mu_h²)`, so convert the configured small-angle width rather
            // than tying correctness to volume resolution, output resolution or field of view.
            let horizon_sine = sqrt(max(1.0 - horizon_mu * horizon_mu, 0.0));
            let direct_mu = sky_draw.horizon_direct_width * horizon_sine;
            let grazing = ray_intersects_ground(atm, av.r, mu) && mu > horizon_mu - direct_mu;
            if grazing {
                let aerial = march_aerial_direct(view, av.atmosphere, atm, av.up * av.r, direction, distance, false);
                aerial_direct = true;
                inscatter = aerial.luminance;
                transmittance = aerial.transmittance;
            } else {
                let aerial = sample_aerial(view, uv, distance, av.up, av.r, atm);
                inscatter = aerial.luminance;
                transmittance = aerial.transmittance;
            }
        }
    }
    let range = light_range(view);
    var cloud_transmittance = 1.0;
    if has_atmosphere && sky_draw.cloud.optical_depth > 0.0 && sky_draw.cloud.coverage > 0.0 {
        let atm = atmospheres.params[av.atmosphere];
        let cam_pos = av.up * av.r;
        var cloud_t_max = 1e30;
        if depth > 0.0 {
            cloud_t_max = min(length(pixel_position(view, ndc, depth)), 1e30);
        }
        var cloud_lum = vec3f(0.0);
        var cloud_evaled = false;
        for (var ci = range.x; ci < range.x + range.y; ci += 1u) {
            let rec = light_records[ci];
            if (rec.flags & LIGHT_TRANSMITTED) == 0u {
                continue;
            }
            let c = cloud_layer_eval(
                transmittance_luts,
                multiscattering_luts,
                light_ranges.header.filter_sampler,
                av.atmosphere,
                atm,
                sky_draw.cloud,
                cam_pos,
                direction,
                cloud_t_max,
                rec.toward,
                rec.illuminance,
            );
            cloud_lum += c.luminance;
            if !cloud_evaled {
                cloud_transmittance = c.transmittance;
                cloud_evaled = true;
            }
        }
        if cloud_evaled && cloud_transmittance < 1.0 {
            let above_shell = av.r >= atm.bottom_radius + sky_draw.cloud.altitude_m;
            inscatter = cloud_composite_sky(inscatter, CloudEval(cloud_lum, cloud_transmittance), above_shell);
            if depth > 0.0 {
                transmittance = transmittance * cloud_transmittance;
            }
        }
    }
    for (var i = range.x; i < range.x + range.y; i += 1u) {
        let record = light_records[i];
        let transmitted = (record.flags & LIGHT_TRANSMITTED) != 0u;
        // Every finite body record defines a direct disc radiance: uniform-disc radiance L gives
        // E = L pi sin^2(alpha) on a perpendicular receiver. A transmitted body's illuminance is
        // above the air, so it receives the same terminator-softened atmospheric transmittance as
        // surfaces. A Lux body's illuminance is already received at the camera and is used as it
        // is, exactly as lit surfaces use it; it still cannot drive scattering because the light
        // above the atmosphere is unknown. Opaque depth occludes either kind of disc. The disc is
        // not in the sky-view table, so it is not in the environment SH either.
        if depth == 0.0 {
            var visible = vec3f(1.0);
            if has_atmosphere && transmitted {
                visible = sun_transmittance(view, vec3f(0.0), record.toward, record.angular_radius);
            }
            visible *= cloud_transmittance;
            inscatter += sun_disc_radiance(record.toward, record.angular_radius, record.illuminance, direction, pixel_radius, visible);
        }
    }

    let pre_exposure = views[view].exposure.x;
    // The fog layer (`lighting::fog`) between the camera and the surface (or the sky). The march
    // is single scattering at each step with the sun, the sky and the second-order estimate below,
    // composed with the air so each is attenuated by the other: the aerial volume gives the air's
    // inscatter and transmittance where the fog starts and ends.
    if has_atmosphere && fog_enabled(sky_draw.fog) {
        let atm = atmospheres.params[av.atmosphere];
        let fog = sky_draw.fog;
        let mu_view = dot(direction, av.up);
        var t_end = 1.0e30;
        if depth > 0.0 {
            t_end = min(length(pixel_position(view, ndc, depth)), 1.0e30);
        } else if ray_intersects_ground(atm, av.r, mu_view) {
            t_end = ray_sphere_intersect(av.r, mu_view, atm.bottom_radius).x;
        }
        let shell = ray_sphere_intersect(av.r, mu_view, atm.bottom_radius + fog_ceiling_m(fog));
        let t0 = max(shell.x, 0.0);
        let t1 = min(shell.y, t_end);
        if shell.y > 0.0 && t1 > t0 {
            let dt = (t1 - t0) / f32(FOG_STEPS);
            // Interleaved gradient noise per pixel + temporal index for smooth TAA integration.
            let p_ign = in.position.xy + 5.588238 * f32(views[view].ids.x & 63u);
            let jitter = fract(52.9829189 * fract(dot(p_ign, vec2f(0.06711056, 0.00583715))));
            let albedo = fog_albedo(fog);

            var a0 = AerialSample(vec3f(0.0), vec3f(1.0));
            var a1 = AerialSample(inscatter, transmittance);
            if aerial_direct {
                if t0 > 0.0 {
                    a0 = march_aerial_direct(view, av.atmosphere, atm, av.up * av.r, direction, t0, false);
                }
                if t1 < t_end {
                    a1 = march_aerial_direct(view, av.atmosphere, atm, av.up * av.r, direction, t1, false);
                }
            } else {
                if t0 > 0.0 {
                    a0 = sample_aerial(view, uv, t0, av.up, av.r, atm);
                }
                if t1 < t_end {
                    a1 = sample_aerial(view, uv, t1, av.up, av.r, atm);
                }
            }

            // Sky light reaching the layer, from the sky table (the camera's sky). First scatter:
            // directions drawn from the phase function about the view ray, each with weight 1;
            // light from below the horizon is the ground the medium stops at, which has no
            // radiance here. Mean: the upper hemisphere on two equal-area rings of four.
            var sky_rad: array<vec3f, FOG_SKY_DIRS>;
            var sky_mu: array<f32, FOG_SKY_DIRS>;
            for (var k = 0u; k < FOG_SKY_DIRS; k++) {
                let u = fract(vec3f(jitter) + vec3f(0.0, 0.31, 0.67) + f32(k + 1u) * vec3f(0.8191725134, 0.6710436067, 0.5497004779));
                let d = fog_sample_phase(fog, direction, u);
                sky_mu[k] = dot(d, av.up);
                sky_rad[k] = select(vec3f(0.0), sample_sky(view, d, av, atm), sky_mu[k] > 0.0);
            }
            var mean_rad: array<vec3f, FOG_MEAN_DIRS>;
            var mean_mu: array<f32, FOG_MEAN_DIRS>;
            let ring_e1 = normalize(cross(av.up, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(av.up.x) > 0.9)));
            let ring_e2 = cross(av.up, ring_e1);
            for (var k = 0u; k < FOG_MEAN_DIRS; k++) {
                let ring_mu = select(0.25, 0.75, k >= FOG_MEAN_DIRS / 2u);
                let phi = 6.283185307 * (f32(k % (FOG_MEAN_DIRS / 2u)) + jitter) / f32(FOG_MEAN_DIRS / 2u);
                let ring_sin = sqrt(1.0 - ring_mu * ring_mu);
                let d = av.up * ring_mu + (ring_e1 * cos(phi) + ring_e2 * sin(phi)) * ring_sin;
                mean_mu[k] = ring_mu;
                mean_rad[k] = sample_sky(view, d, av, atm);
            }

            var fog_t = 1.0;
            var fog_L = vec3f(0.0);
            var fog_t_mean = 0.0;
            var h_start = fog_altitude(av.r, av.h, av.up, direction * t0);
            for (var s = 0u; s < FOG_STEPS; s++) {
                let t_a = t0 + f32(s) * dt;
                let h_end = fog_altitude(av.r, av.h, av.up, direction * (t_a + dt));
                let tau = fog_optical_depth(fog, h_start, h_end, dt);
                let step_t = exp(-tau);
                // The sample's place in the step follows the light the step contributes
                // (density exp(-tau s), s in [0, 1]), so the step's whole integral is the sample's
                // source times (1 - step_t) without a bias where the source falls across the step.
                var along_step = jitter;
                if tau > 1.0e-4 {
                    along_step = -log(1.0 - jitter * (1.0 - step_t)) / tau;
                }
                let t = t_a + along_step * dt;
                let pos_render = direction * t;
                let h = fog_altitude(av.r, av.h, av.up, pos_render);
                h_start = h_end;

                let column_up = fog_column_above(fog, h);
                let column_down = fog_column_between(fog, 0.0, max(h, 0.0));
                let up_x = normalize(av.up * av.r + pos_render);

                // Sun: its light at the sample (the atmosphere, the layer above it, the shadow
                // map) times the phase function.
                var sun_phase = vec3f(0.0);
                var ms_sun = vec3f(0.0);
                let escape = 0.5 * (fog_exponential_integral(column_up) + fog_exponential_integral(column_down));
                let one_minus_f = max(vec3f(1.0) - albedo * (1.0 - escape), vec3f(1.0e-30));
                for (var li = range.x; li < range.x + range.y; li += 1u) {
                    let rec = light_records[li];
                    if (rec.flags & LIGHT_TRANSMITTED) == 0u {
                        continue;
                    }
                    let mu_sun = dot(rec.toward, up_x);
                    let e_sun = rec.illuminance * sun_transmittance(view, pos_render, rec.toward, rec.angular_radius)
                        * (fog_transmittance_to_space(fog, h, mu_sun) * light_volume_visibility(rec, pos_render));
                    sun_phase += e_sun * fog_phase(fog, dot(direction, rec.toward));
                    if mu_sun > 0.0 {
                        let arrival = albedo * e_sun * (fog_sun_arrival(column_up, column_down, mu_sun) * 0.25 * ATM_FRAC_1_PI);
                        // Orders 2 to 4 by their own angular distribution, the rest isotropic.
                        let f_order = albedo * (1.0 - escape);
                        let cos_view = dot(direction, rec.toward);
                        let shape = 4.0 * 3.14159265 * (fog_phase_order(fog, 2u, cos_view) + f_order * fog_phase_order(fog, 3u, cos_view) + f_order * f_order * fog_phase_order(fog, 4u, cos_view))
                            + f_order * f_order * f_order / max(vec3f(1.0) - f_order, vec3f(1.0e-30));
                        ms_sun += albedo * arrival * shape;
                    }
                }
                // Sky: first scatter, and the second-order series on the sphere's mean intensity.
                var sky_first = vec3f(0.0);
                for (var k = 0u; k < FOG_SKY_DIRS; k++) {
                    if sky_mu[k] > 0.0 {
                        sky_first += sky_rad[k] * exp(-column_up / sky_mu[k]);
                    }
                }
                sky_first /= f32(FOG_SKY_DIRS);
                var mean_intensity = vec3f(0.0);
                for (var k = 0u; k < FOG_MEAN_DIRS; k++) {
                    mean_intensity += mean_rad[k] * exp(-column_up / mean_mu[k]);
                }
                mean_intensity *= 0.5 / f32(FOG_MEAN_DIRS);
                let f_geo = albedo * (1.0 - escape);
                let ms_sky = albedo * mean_intensity * f_geo / one_minus_f;

                let source = albedo * (sun_phase * f32(FOG_TERMS & 1u) + sky_first * f32((FOG_TERMS >> 1u) & 1u)) + ms_sun * f32((FOG_TERMS >> 2u) & 1u) + ms_sky * f32((FOG_TERMS >> 3u) & 1u); // TMPDEBUG
                // The air between the camera and the sample, from the aerial volume's two ends.
                let along = (t - t0) / (t1 - t0);
                let air_t = pow(max(a0.transmittance, vec3f(1.0e-6)), vec3f(1.0 - along)) * pow(max(a1.transmittance, vec3f(1.0e-6)), vec3f(along));
                fog_L += (fog_t * (1.0 - step_t)) * air_t * source;
                fog_t_mean += fog_t * (1.0 + step_t) * 0.5 / f32(FOG_STEPS);
                fog_t *= step_t;
            }
            // Air inscatter before the layer is unobstructed, inside it the layer's mean
            // transmittance applies, and beyond it the layer's whole transmittance.
            let air_in = max(a1.luminance - a0.luminance, vec3f(0.0));
            let air_beyond = max(inscatter - a1.luminance, vec3f(0.0));
            inscatter = a0.luminance + fog_t_mean * air_in + fog_t * air_beyond + fog_L;
            transmittance = transmittance * fog_t;
        }
    }
    let colour = scene.rgb * transmittance + inscatter * pre_exposure;
    // The physical sun disc is intentionally clipped at the HDR format's finite maximum when a
    // low exposure pushes it past 65504; converting an unclamped larger value could instead make
    // the target non-finite and poison every later post-process. This is format clipping, not a
    // physical scaling of the sun.
    var out: SkyOut;
    out.color = vec4f(min(colour, vec3f(65504.0)), 1.0);
    // Surfaces keep the motion their own pass wrote. The sky has no surface, so it reprojects
    // the view direction at infinity.
    out.motion = select(copied_motion, background_motion(view, direction), depth == 0.0);
    return out;
}
