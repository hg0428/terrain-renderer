import render_core::view::views;
import precision::{GpuPos, fixed3_sub, gpu_pos};
import shaders::pbr::brdf::{d_ggx, f_schlick_vec, v_smith_ggx_correlated};

// Diagnostic lighting for the material fixtures. All passes write the engine view targets.
struct Globals {
    sun_view_projection: mat4x4<f32>,
    sun_direction: vec4<f32>,
    sun_radiance: vec4<f32>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_ground: vec4<f32>,
};

struct Instance {
    translation: vec4<f32>,
    scale: vec4<f32>,
    color_roughness: vec4<f32>,
    metallic: vec4<f32>,
    origin: GpuPos,
    padding: vec2u,
};

@group(2) @binding(0) var<uniform> globals: Globals;
@group(2) @binding(1) var<storage, read> instances: array<Instance>;
@group(2) @binding(2) var shadow_map: texture_depth_2d;

struct ViewDraw {
    index: u32,
    origin: GpuPos,
};
var<immediate> draw: ViewDraw;

const PI: f32 = 3.14159265;

fn environment(direction: vec3<f32>) -> vec3<f32> {
    let sky = mix(globals.sky_horizon.rgb, globals.sky_zenith.rgb, sqrt(clamp(direction.y, 0.0, 1.0)));
    return mix(sky, globals.sky_ground.rgb, smoothstep(0.0, 0.28, -direction.y));
}

fn pre_exposed_color(radiance: vec3f) -> vec4f {
    return vec4f(radiance * views[draw.index].exposure.x, 1.0);
}

struct SkyVertex {
    @builtin(position) @invariant position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn sky_vs(@builtin(vertex_index) index: u32) -> SkyVertex {
    let p = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u)) * 2.0 - 1.0;
    return SkyVertex(vec4<f32>(p, 0.0, 1.0), p);
}

@fragment
fn sky_fs(in: SkyVertex) -> @location(0) vec4<f32> {
    let near = views[draw.index].render_from_clip * vec4f(in.ndc, 1.0, 1.0);
    let ray = normalize(near.xyz);
    let sun = smoothstep(0.99979, 0.99987, dot(ray, globals.sun_direction.xyz));
    return pre_exposed_color(environment(ray) + sun * globals.sun_radiance.rgb);
}

@vertex
fn shadow_vs(@location(0) position: vec3<f32>, @builtin(instance_index) index: u32) -> @builtin(position) vec4<f32> {
    let object = instances[index];
    let world = position * object.scale.xyz + object.translation.xyz;
    return globals.sun_view_projection * vec4<f32>(world, 1.0);
}

struct MaterialVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) object_index: u32,
    @location(3) render_position: vec3f,
};

@vertex
fn material_vs(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @builtin(instance_index) index: u32,
) -> MaterialVertex {
    let object = instances[index];
    let local = position * object.scale.xyz;
    let world = local + object.translation.xyz;
    let render_position = fixed3_sub(gpu_pos(object.origin), gpu_pos(draw.origin)) + local;
    let transformed_normal = normalize(normal / object.scale.xyz);
    let clip = views[draw.index].clip_from_render * vec4f(render_position, 1.0);
    return MaterialVertex(clip, world, transformed_normal, index, render_position);
}

fn visibility(world: vec3<f32>, normal: vec3<f32>, no_l: f32) -> f32 {
    let light_clip = globals.sun_view_projection * vec4<f32>(world + normal * 0.009, 1.0);
    let position = light_clip.xyz / light_clip.w;
    let uv = position.xy * vec2<f32>(0.5, -0.5) + 0.5;
    if any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) || position.z < 0.0 || position.z > 1.0 {
        return 1.0;
    }
    let size = vec2<i32>(textureDimensions(shadow_map));
    let texel = vec2<i32>(uv * vec2<f32>(size));
    let reference = position.z - mix(0.0012, 0.0004, no_l);
    var visible = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let point = clamp(texel + vec2<i32>(x, y), vec2<i32>(0), size - 1);
            visible += select(0.0, 1.0, reference <= textureLoad(shadow_map, point, 0));
        }
    }
    return visible / 9.0;
}

fn shade_material(in: MaterialVertex, visible: f32) -> vec4f {
    let object = instances[in.object_index];
    let base_color = object.color_roughness.rgb;
    let roughness = max(object.color_roughness.w, 0.045);
    let metallic = object.metallic.x;
    let normal = normalize(in.normal);
    let eye_vector = -in.render_position;
    let view = eye_vector * inverseSqrt(max(dot(eye_vector, eye_vector), 1e-8));
    let light = globals.sun_direction.xyz;
    let half_vector = view + light;
    let half_dir = half_vector * inverseSqrt(max(dot(half_vector, half_vector), 1e-8));
    let no_l = clamp(dot(normal, light), 0.0, 1.0);
    let no_v = clamp(dot(normal, view), 0.0001, 1.0);
    let no_h = clamp(dot(normal, half_dir), 0.0, 1.0);
    let vo_h = clamp(dot(view, half_dir), 0.0, 1.0);
    let f0 = mix(vec3<f32>(0.04), base_color, metallic);
    let fresnel = f_schlick_vec(f0, 1.0, vo_h);

    // GGX distribution and correlated Smith visibility for the direct light.
    let alpha = roughness * roughness;
    let specular = fresnel * d_ggx(alpha, no_h) * v_smith_ggx_correlated(alpha, no_v, no_l);
    let diffuse_color = base_color * (1.0 - metallic);
    let diffuse = diffuse_color * (1.0 - fresnel) / PI;
    let direct = (diffuse + specular) * no_l * globals.sun_radiance.rgb * visible;

    // A simple analytic environment for the preview. Roughness blends its reflection with
    // a broad sky contribution rather than using a prefiltered environment map.
    let sky_average = mix(globals.sky_zenith.rgb, globals.sky_horizon.rgb, 0.55);
    let irradiance = mix(globals.sky_ground.rgb * 0.23, sky_average * 0.55, normal.y * 0.5 + 0.5);
    let reflection = mix(environment(reflect(-view, normal)), sky_average, roughness * roughness);
    let indirect = diffuse_color * irradiance
        + reflection * f_schlick_vec(f0, 1.0, no_v) * (1.0 - roughness * 0.42);
    return pre_exposed_color(direct + indirect);
}

@fragment
fn material_fs(in: MaterialVertex) -> @location(0) vec4f {
    return shade_material(in, 1.0);
}

@fragment
fn material_shadowed_fs(in: MaterialVertex) -> @location(0) vec4f {
    let normal = normalize(in.normal);
    let no_l = clamp(dot(normal, globals.sun_direction.xyz), 0.0, 1.0);
    return shade_material(in, visibility(in.world, normal, no_l));
}
