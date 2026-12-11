// Sky-view and aerial-perspective bakes (decision 0011). One layer per view. The composite
// samples these instead of marching per pixel. The sun disc is not in either table: the
// composite draws it, and a directional light already represents the sun for surfaces.
//
// sky_view:  group 3 binding 0 luminance, binding 1 transmittance. Dispatch
//            ceil(width/8) × ceil(height/8) × view_count. Include the analytic ground, since an
//            empty pixel that looks at the planet has no shaded surface of its own.
// aerial:    group 3 binding 0 luminance, binding 1 transmittance. Dispatch
//            ceil(width/8) × ceil(height/8) × view_count; each thread composes all slices
//            along its ray. Layer = view * slices + slice. No analytic ground: the shaded
//            surface is the radiance beyond `t_max`.
//
// Both entry points share group 1 (views) and group 2 (lighting). `BakeParams` is 12 bytes:
// view_count, steps per aerial slice interval, slices. Aerial distances come from `aerial_range`.
// A view with no atmosphere stores black
// luminance and transmittance 1. With an atmosphere but no transmitted light, luminance is
// exactly 0 (a Lux body cannot drive scattering) and transmittance is still the extinction.

import render_core::view::views;
import shaders::atmosphere::{Atmosphere, ray_intersects_ground, ray_segment};
import lighting::atmosphere::atmosphere_raymarch;
import lighting::lights::{
    LIGHT_TRANSMITTED, NO_ATMOSPHERE, atmospheres, light_range, light_ranges, light_records,
    multiscattering_luts, transmittance_luts,
};
import sky::map::{
    AERIAL_HORIZON_BOOST, AERIAL_HORIZON_WIDTH, aerial_distance, aerial_path_max, aerial_range,
    encode_sky_light, horizon_screen_y, lut_direction, lut_zenith_azimuth, unwarp_volume_y,
};

struct BakeParams {
    view_count: u32,
    steps: u32,
    slices: u32,
}
var<immediate> bake: BakeParams;

@group(3) @binding(0) var sky_light_out: texture_storage_2d_array<rgba16float, write>;
@group(3) @binding(1) var sky_trans_out: texture_storage_2d_array<rgba16float, write>;
@group(3) @binding(0) var aerial_light_out: texture_storage_2d_array<rgba16float, write>;
@group(3) @binding(1) var aerial_trans_out: texture_storage_2d_array<rgba16float, write>;

fn pixel_direction(view: u32, ndc: vec2f) -> vec3f {
    let p = views[view].render_from_clip * vec4f(ndc, 1.0, 1.0);
    return normalize(p.xyz);
}

// Nearest f16, clamped to the finite range the colour target can hold. Exact 0 stays 0.
fn round_f16(v: vec3f) -> vec3f {
    let c = clamp(v, vec3f(0.0), vec3f(65504.0));
    let xy = unpack2x16float(pack2x16float(c.xy));
    let z = unpack2x16float(pack2x16float(vec2f(c.z, 0.0))).x;
    return vec3f(xy, z);
}

struct MarchSum {
    luminance: vec3f,
    transmittance: vec3f,
}

// Sum every transmitted light. Transmittance is the first such march (they share a direction).
// With none, one zero-illuminance march still records extinction and leaves luminance at 0.
fn march_lights(view: u32, layer: u32, atm: Atmosphere, pos: vec3f, dir: vec3f, t_max: f32, steps: u32, include_ground: bool) -> MarchSum {
    var luminance = vec3f(0.0);
    var transmittance = vec3f(1.0);
    var marched = false;
    let range = light_range(view);
    for (var i = range.x; i < range.x + range.y; i++) {
        let record = light_records[i];
        if (record.flags & LIGHT_TRANSMITTED) == 0u {
            continue;
        }
        let march = atmosphere_raymarch(
            transmittance_luts, multiscattering_luts, light_ranges.header.filter_sampler, layer, atm, pos, dir, t_max,
            record.toward, record.illuminance, steps, include_ground,
        );
        luminance += march.luminance;
        if !marched {
            transmittance = march.transmittance;
            marched = true;
        }
    }
    if !marched {
        let march = atmosphere_raymarch(
            transmittance_luts, multiscattering_luts, light_ranges.header.filter_sampler, layer, atm, pos, dir, t_max,
            vec3f(0.0, 1.0, 0.0), vec3f(0.0), steps, false,
        );
        transmittance = march.transmittance;
    }
    return MarchSum(luminance, transmittance);
}

@compute @workgroup_size(8, 8, 1)
fn sky_view(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(sky_light_out);
    if id.x >= size.x || id.y >= size.y || id.z >= bake.view_count {
        return;
    }
    if views[id.z].render_size.x <= 0.0 || views[id.z].render_size.y <= 0.0 {
        textureStore(sky_light_out, id.xy, id.z, vec4f(0.0, 0.0, 0.0, 1.0));
        textureStore(sky_trans_out, id.xy, id.z, vec4f(1.0, 1.0, 1.0, 1.0));
        return;
    }
    let av = atmospheres.views[id.z];
    if av.atmosphere == NO_ATMOSPHERE || av.atmosphere >= 4u {
        textureStore(sky_light_out, id.xy, id.z, vec4f(0.0, 0.0, 0.0, 1.0));
        textureStore(sky_trans_out, id.xy, id.z, vec4f(1.0, 1.0, 1.0, 1.0));
        return;
    }
    let atm = atmospheres.params[av.atmosphere];
    let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
    let za = lut_zenith_azimuth(atm, av.r, uv, vec2f(size));
    let dir = lut_direction(av.up, za.x, za.y);
    let march = march_lights(id.z, av.atmosphere, atm, av.up * av.r, dir, 1e30, bake.steps, true);
    textureStore(sky_light_out, id.xy, id.z, vec4f(round_f16(encode_sky_light(march.luminance)), 1.0));
    textureStore(sky_trans_out, id.xy, id.z, vec4f(round_f16(march.transmittance), 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn aerial(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(aerial_light_out);
    let slices = max(bake.slices, 1u);
    if id.x >= size.x || id.y >= size.y || id.z >= bake.view_count {
        return;
    }
    let view = id.z;
    let base = view * slices;
    let av = atmospheres.views[view];
    if av.atmosphere == NO_ATMOSPHERE || av.atmosphere >= 4u {
        for (var slice = 0u; slice < slices; slice += 1u) {
            textureStore(aerial_light_out, id.xy, base + slice, vec4f(0.0, 0.0, 0.0, 1.0));
            textureStore(aerial_trans_out, id.xy, base + slice, vec4f(1.0, 1.0, 1.0, 1.0));
        }
        return;
    }
    let atm = atmospheres.params[av.atmosphere];
    let texel_uv = (vec2f(id.xy) + 0.5) / vec2f(size);
    let horizon = horizon_screen_y(view, av.r, av.up, atm.bottom_radius);
    let uv = vec2f(
        texel_uv.x,
        unwarp_volume_y(texel_uv.y, horizon, AERIAL_HORIZON_WIDTH, AERIAL_HORIZON_BOOST),
    );
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let dir = pixel_direction(view, ndc);
    let range = aerial_range(av.r, atm.bottom_radius, atm.top_radius);
    let origin = av.up * av.r;

    // The slices are nested along one ray. Marching each one from the camera would repeat the
    // whole near path for every far slice (slices × steps samples per texel). Instead march each
    // slice interval once and compose it: emission along the interval is attenuated by the
    // cumulative transmittance before it, then that transmittance is multiplied in. Slice 0 is
    // exactly the camera. A ray that reaches the planet is frozen at the ground: farther slices
    // are behind the opaque surface that would occlude them anyway.
    var luminance = vec3f(0.0);
    var transmittance = vec3f(1.0);
    textureStore(aerial_light_out, id.xy, base, vec4f(0.0, 0.0, 0.0, 1.0));
    textureStore(aerial_trans_out, id.xy, base, vec4f(1.0, 1.0, 1.0, 1.0));
    let mu = dot(dir, av.up);
    let whole = ray_segment(atm, av.r, mu);
    let ground_end = select(1e30, whole.end, ray_intersects_ground(atm, av.r, mu));
    var ray_range = range;
    ray_range.max_distance = aerial_path_max(atm, av.r, mu, range.max_distance);
    var previous = 0.0;
    for (var slice = 1u; slice < slices; slice += 1u) {
        let slice_end = aerial_distance(slice, slices, ray_range);
        let end = min(slice_end, ground_end);
        let length = end - previous;
        if length > 0.0 {
            let start = origin + dir * previous;
            let segment = march_lights(view, av.atmosphere, atm, start, dir, length, bake.steps, false);
            luminance += transmittance * segment.luminance;
            transmittance *= segment.transmittance;
            previous = end;
        }
        textureStore(aerial_light_out, id.xy, base + slice, vec4f(round_f16(luminance), 1.0));
        textureStore(aerial_trans_out, id.xy, base + slice, vec4f(round_f16(transmittance), 1.0));
    }
}
