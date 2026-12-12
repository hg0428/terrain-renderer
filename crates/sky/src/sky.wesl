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
import shaders::atmosphere::{ATM_FRAC_1_PI, Atmosphere, ray_intersects_ground, ray_segment};
import lighting::lights::{
    LIGHT_TRANSMITTED, NO_ATMOSPHERE, AtmosphereView, atmospheres, light_range, light_ranges,
    light_records, multiscattering_luts, sun_transmittance, transmittance_luts,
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
            inscatter += sun_disc_radiance(record.toward, record.angular_radius, record.illuminance, direction, pixel_radius, visible);
        }
    }

    let pre_exposure = views[view].exposure.x;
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
