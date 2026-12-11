// The OpenPBR shading model's parameters and its evaluate_surface (decisions 0008, 0009).
// Mirrored in Rust by `material::OpenPbrGpu` and `material::openpbr::evaluate`.
import shaders::surface::{SurfaceInput, SurfaceSample, surface_default, dual2_affine};
import material::texture::{sample_2d, NO_TEXTURE};

// 192 bytes; field order and offsets are the contract with `OpenPbrGpu`.
struct OpenPbrParams {
    base_color: vec3f, base_weight: f32,
    specular_color: vec3f, specular_weight: f32,
    emission_color: vec3f, emission_luminance: f32,
    coat_color: vec3f, coat_weight: f32,
    fuzz_color: vec3f, fuzz_weight: f32,
    base_metalness: f32, base_diffuse_roughness: f32, specular_roughness: f32, specular_ior: f32,
    specular_anisotropy: f32, coat_roughness: f32, coat_ior: f32, coat_darkening: f32,
    fuzz_roughness: f32, thin_film_weight: f32, thin_film_thickness: f32, thin_film_ior: f32,
    opacity: f32, porosity: f32, normal_scale: f32, coat_anisotropy: f32,
    uv_transform: vec4f,      // columns of a 2×2 matrix: (m00, m10), (m01, m11)
    uv_offset: vec2f,
    sampler: u32,             // bindless sampler slot
    flags: u32,               // bit 0: thin-walled; bits 8..: the profile
    tex_base_color: u32,      // bindless slots, or NO_TEXTURE
    tex_normal: u32,          // tangent space, xy in [0, 1] encoding
    tex_roughness_metal: u32, // glTF convention: G = roughness, B = metalness (multiply the factors)
    tex_emission: u32,        // linear colour, multiplies emission_color
}

// The model's evaluate_surface. The drawing feature owns the parameter table (decision 0009 §1:
// libraries declare no bindings in its group), typically
//     @group(3) @binding(N) var<storage, read> materials: array<OpenPbrParams>;
//     let s = openpbr_evaluate(input, materials[input.material]);
fn openpbr_evaluate(input: SurfaceInput, p: OpenPbrParams) -> SurfaceSample {
    let uv = dual2_affine(input.uv0, mat2x2f(p.uv_transform.xy, p.uv_transform.zw), p.uv_offset);

    // The geometric frame, facing the viewer's side for back faces of two-sided geometry.
    let side = select(-1.0, 1.0, input.front_facing);
    let n = normalize(input.normal) * side;
    let t_raw = input.tangent.xyz - n * dot(input.tangent.xyz, n);
    let t = select(openpbr_any_tangent(n), normalize(t_raw), dot(t_raw, t_raw) > 1e-12);
    let b = cross(n, t) * select(-1.0, 1.0, input.tangent.w >= 0.0);

    var shading_n = n;
    if p.tex_normal != NO_TEXTURE {
        let m = sample_2d(p.tex_normal, p.sampler, uv).xy * 2.0 - 1.0;
        let xy = m * p.normal_scale;
        let z = sqrt(max(1.0 - dot(m, m), 0.0));
        shading_n = normalize(t * xy.x + b * xy.y + n * z);
    }
    let shading_t_raw = t - shading_n * dot(t, shading_n);
    let shading_t = select(openpbr_any_tangent(shading_n), normalize(shading_t_raw), dot(shading_t_raw, shading_t_raw) > 1e-12);

    var s = surface_default(input.position.v, shading_n, shading_t);
    s.geom.geometric_normal = n;
    s.geom.coat_normal = n; // a separate coat normal map is a later field
    s.geom.opacity = p.opacity;
    s.geom.thin_walled = (p.flags & 1u) != 0u;

    var base_color = p.base_color * input.color.rgb;
    if p.tex_base_color != NO_TEXTURE {
        let c = sample_2d(p.tex_base_color, p.sampler, uv);
        base_color *= c.rgb;
        s.geom.opacity *= c.a * input.color.a;
    }
    var roughness = p.specular_roughness;
    var metalness = p.base_metalness;
    if p.tex_roughness_metal != NO_TEXTURE {
        let rm = sample_2d(p.tex_roughness_metal, p.sampler, uv);
        roughness *= rm.g;
        metalness *= rm.b;
    }
    var emission = p.emission_color * p.emission_luminance;
    if p.tex_emission != NO_TEXTURE {
        emission *= sample_2d(p.tex_emission, p.sampler, uv).rgb;
    }

    s.base.weight = p.base_weight;
    s.base.color = base_color;
    s.base.metalness = metalness;
    s.base.diffuse_roughness = p.base_diffuse_roughness;
    s.base.porosity = p.porosity;
    s.base.specular_weight = p.specular_weight;
    s.base.specular_color = p.specular_color;
    s.base.specular_roughness = roughness;
    s.base.specular_anisotropy = p.specular_anisotropy;
    s.base.specular_ior = p.specular_ior;
    s.thin_film.weight = p.thin_film_weight;
    s.thin_film.thickness = p.thin_film_thickness;
    s.thin_film.ior = p.thin_film_ior;
    s.coat.weight = p.coat_weight;
    s.coat.color = p.coat_color;
    s.coat.roughness = p.coat_roughness;
    s.coat.anisotropy = p.coat_anisotropy;
    s.coat.ior = p.coat_ior;
    s.coat.darkening = p.coat_darkening;
    s.fuzz.weight = p.fuzz_weight;
    s.fuzz.color = p.fuzz_color;
    s.fuzz.roughness = p.fuzz_roughness;
    s.emission = emission;
    s.ids.material = input.material;
    s.ids.instance = input.instance;
    s.profile = p.flags >> 8u;
    return s;
}

// A unit vector orthogonal to `n` (Duff et al. 2017), for frames without a usable tangent.
fn openpbr_any_tangent(n: vec3f) -> vec3f {
    let sign = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    return vec3f(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
}
