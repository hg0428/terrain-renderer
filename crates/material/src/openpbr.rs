//! The OpenPBR shading model: a material description, its GPU record, and a Rust mirror of
//! `openpbr_evaluate` (`openpbr.wesl`).

use bytemuck::{Pod, Zeroable};
use glam::{Mat2, Vec2, Vec3, Vec4};
use render_core::gpu::{Sampler, Texture};
use render_core::shaders::surface::{Dual2, SurfaceInput, SurfaceSample, profile};

/// "No texture" in a GPU record.
pub const NO_TEXTURE: u32 = u32::MAX;

/// A texture a material reads, with the bindless slot it is read through. Keeps the texture
/// alive while a material uses it.
#[derive(Clone, Debug)]
pub struct TextureRef {
    texture: Texture,
    slot: u32,
}

impl TextureRef {
    /// `None` if the texture has no bindless slot: it must be 2D, `SAMPLED`, filterable float,
    /// and not a render target or storage texture (decision 0003 §5).
    pub fn new(texture: &Texture) -> Option<Self> {
        Some(TextureRef { slot: texture.id()?.index(), texture: texture.clone() })
    }

    /// The texture.
    pub fn texture(&self) -> &Texture {
        &self.texture
    }
}

/// An OpenPBR Surface material (v1.1.2 parameter names and defaults; lengths in metres).
///
/// Transmission, subsurface and environment layers are carried by the `SurfaceSample` contract
/// but not yet by this record: they arrive with their passes.
#[derive(Clone, Debug)]
#[allow(missing_docs)] // OpenPBR's own parameter names; see its specification.
pub struct OpenPbr {
    pub base_weight: f32,
    pub base_color: Vec3,
    pub base_metalness: f32,
    pub base_diffuse_roughness: f32,
    /// Not OpenPBR: the pore fraction a wet film can fill (materials §7).
    pub porosity: f32,
    pub specular_weight: f32,
    pub specular_color: Vec3,
    pub specular_roughness: f32,
    pub specular_roughness_anisotropy: f32,
    pub specular_ior: f32,
    pub coat_weight: f32,
    pub coat_color: Vec3,
    pub coat_roughness: f32,
    pub coat_roughness_anisotropy: f32,
    pub coat_ior: f32,
    pub coat_darkening: f32,
    pub fuzz_weight: f32,
    pub fuzz_color: Vec3,
    pub fuzz_roughness: f32,
    pub thin_film_weight: f32,
    /// Micrometres.
    pub thin_film_thickness: f32,
    pub thin_film_ior: f32,
    /// Nits.
    pub emission_luminance: f32,
    pub emission_color: Vec3,
    pub geometry_opacity: f32,
    pub geometry_thin_walled: bool,
    /// Multiplies `base_color` (alpha multiplies opacity).
    pub base_color_texture: Option<TextureRef>,
    /// Tangent-space normal map.
    pub normal_texture: Option<TextureRef>,
    /// Scales the normal map's xy.
    pub normal_scale: f32,
    /// glTF convention: G multiplies `specular_roughness`, B multiplies `base_metalness`.
    pub roughness_metal_texture: Option<TextureRef>,
    /// Multiplies `emission_color`.
    pub emission_texture: Option<TextureRef>,
    /// The sampler for every texture; `None` is the table's placeholder (linear, clamp).
    pub sampler: Option<Sampler>,
    /// `uv = uv_matrix · uv0 + uv_offset`.
    pub uv_matrix: Mat2,
    pub uv_offset: Vec2,
}

impl Default for OpenPbr {
    fn default() -> Self {
        OpenPbr {
            base_weight: 1.0,
            base_color: Vec3::splat(0.8),
            base_metalness: 0.0,
            base_diffuse_roughness: 0.0,
            porosity: 0.0,
            specular_weight: 1.0,
            specular_color: Vec3::ONE,
            specular_roughness: 0.3,
            specular_roughness_anisotropy: 0.0,
            specular_ior: 1.5,
            coat_weight: 0.0,
            coat_color: Vec3::ONE,
            coat_roughness: 0.0,
            coat_roughness_anisotropy: 0.0,
            coat_ior: 1.6,
            coat_darkening: 1.0,
            fuzz_weight: 0.0,
            fuzz_color: Vec3::ONE,
            fuzz_roughness: 0.5,
            thin_film_weight: 0.0,
            thin_film_thickness: 0.5,
            thin_film_ior: 1.4,
            emission_luminance: 0.0,
            emission_color: Vec3::ONE,
            geometry_opacity: 1.0,
            geometry_thin_walled: false,
            base_color_texture: None,
            normal_texture: None,
            normal_scale: 1.0,
            roughness_metal_texture: None,
            emission_texture: None,
            sampler: None,
            uv_matrix: Mat2::IDENTITY,
            uv_offset: Vec2::ZERO,
        }
    }
}

impl OpenPbr {
    /// Which optional layers are present (`SurfaceSample::profile`).
    pub fn profile(&self) -> u32 {
        let mut p = 0;
        if self.coat_weight > 0.0 {
            p |= profile::COAT;
        }
        if self.fuzz_weight > 0.0 {
            p |= profile::FUZZ;
        }
        if self.thin_film_weight > 0.0 {
            p |= profile::THIN_FILM;
        }
        if self.specular_roughness_anisotropy > 0.0 || self.coat_roughness_anisotropy > 0.0 {
            p |= profile::ANISOTROPY;
        }
        p
    }

    /// The GPU record.
    pub fn gpu(&self) -> OpenPbrGpu {
        let slot = |t: &Option<TextureRef>| t.as_ref().map_or(NO_TEXTURE, |t| t.slot);
        let m = self.uv_matrix;
        OpenPbrGpu {
            base_color: self.base_color.into(),
            base_weight: self.base_weight,
            specular_color: self.specular_color.into(),
            specular_weight: self.specular_weight,
            emission_color: self.emission_color.into(),
            emission_luminance: self.emission_luminance,
            coat_color: self.coat_color.into(),
            coat_weight: self.coat_weight,
            fuzz_color: self.fuzz_color.into(),
            fuzz_weight: self.fuzz_weight,
            base_metalness: self.base_metalness,
            base_diffuse_roughness: self.base_diffuse_roughness,
            specular_roughness: self.specular_roughness,
            specular_ior: self.specular_ior,
            specular_anisotropy: self.specular_roughness_anisotropy,
            coat_roughness: self.coat_roughness,
            coat_ior: self.coat_ior,
            coat_darkening: self.coat_darkening,
            fuzz_roughness: self.fuzz_roughness,
            thin_film_weight: self.thin_film_weight,
            thin_film_thickness: self.thin_film_thickness,
            thin_film_ior: self.thin_film_ior,
            opacity: self.geometry_opacity,
            porosity: self.porosity,
            normal_scale: self.normal_scale,
            coat_anisotropy: self.coat_roughness_anisotropy,
            uv_transform: [m.x_axis.x, m.x_axis.y, m.y_axis.x, m.y_axis.y],
            uv_offset: self.uv_offset.into(),
            sampler: self.sampler.as_ref().map_or(0, |s| s.id().index()),
            flags: self.geometry_thin_walled as u32 | (self.profile() << 8),
            tex_base_color: slot(&self.base_color_texture),
            tex_normal: slot(&self.normal_texture),
            tex_roughness_metal: slot(&self.roughness_metal_texture),
            tex_emission: slot(&self.emission_texture),
        }
    }
}

/// The GPU record of an OpenPBR material: `OpenPbrParams` in `openpbr.wesl`, 192 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[allow(missing_docs)]
pub struct OpenPbrGpu {
    pub base_color: [f32; 3],
    pub base_weight: f32,
    pub specular_color: [f32; 3],
    pub specular_weight: f32,
    pub emission_color: [f32; 3],
    pub emission_luminance: f32,
    pub coat_color: [f32; 3],
    pub coat_weight: f32,
    pub fuzz_color: [f32; 3],
    pub fuzz_weight: f32,
    pub base_metalness: f32,
    pub base_diffuse_roughness: f32,
    pub specular_roughness: f32,
    pub specular_ior: f32,
    pub specular_anisotropy: f32,
    pub coat_roughness: f32,
    pub coat_ior: f32,
    pub coat_darkening: f32,
    pub fuzz_roughness: f32,
    pub thin_film_weight: f32,
    pub thin_film_thickness: f32,
    pub thin_film_ior: f32,
    pub opacity: f32,
    pub porosity: f32,
    pub normal_scale: f32,
    pub coat_anisotropy: f32,
    pub uv_transform: [f32; 4],
    pub uv_offset: [f32; 2],
    pub sampler: u32,
    pub flags: u32,
    pub tex_base_color: u32,
    pub tex_normal: u32,
    pub tex_roughness_metal: u32,
    pub tex_emission: u32,
}

const _: () = assert!(std::mem::size_of::<OpenPbrGpu>() == 192);

/// Rust mirror of `openpbr_evaluate`. `sample(slot, uv)` reads a texture (the CPU
/// reference renderer's sampler); it is called only for slots other than [`NO_TEXTURE`].
pub fn evaluate(input: &SurfaceInput, p: &OpenPbrGpu, sample: &dyn Fn(u32, Dual2) -> Vec4) -> SurfaceSample {
    let m = Mat2::from_cols(Vec2::new(p.uv_transform[0], p.uv_transform[1]), Vec2::new(p.uv_transform[2], p.uv_transform[3]));
    let uv = input.uv0.affine(m, Vec2::from(p.uv_offset));
    let side = if input.front_facing { 1.0 } else { -1.0 };
    let n = input.normal.normalize() * side;
    let t_raw = input.tangent.truncate() - n * input.tangent.truncate().dot(n);
    let t = if t_raw.dot(t_raw) > 1e-12 { t_raw.normalize() } else { any_tangent(n) };
    let b = n.cross(t) * if input.tangent.w >= 0.0 { 1.0 } else { -1.0 };

    let mut shading_n = n;
    if p.tex_normal != NO_TEXTURE {
        let m = sample(p.tex_normal, uv).truncate().truncate() * 2.0 - 1.0;
        let xy = m * p.normal_scale;
        let z = (1.0 - m.dot(m)).max(0.0).sqrt();
        shading_n = (t * xy.x + b * xy.y + n * z).normalize();
    }
    let st_raw = t - shading_n * t.dot(shading_n);
    let shading_t = if st_raw.dot(st_raw) > 1e-12 { st_raw.normalize() } else { any_tangent(shading_n) };

    let mut s = SurfaceSample::openpbr_default(input.position.v, shading_n, shading_t);
    s.geom.geometric_normal = n;
    s.geom.coat_normal = n;
    s.geom.opacity = p.opacity;
    s.geom.thin_walled = p.flags & 1 != 0;

    let mut base_color = Vec3::from(p.base_color) * input.color.truncate();
    if p.tex_base_color != NO_TEXTURE {
        let c = sample(p.tex_base_color, uv);
        base_color *= c.truncate();
        s.geom.opacity *= c.w * input.color.w;
    }
    let mut roughness = p.specular_roughness;
    let mut metalness = p.base_metalness;
    if p.tex_roughness_metal != NO_TEXTURE {
        let rm = sample(p.tex_roughness_metal, uv);
        roughness *= rm.y;
        metalness *= rm.z;
    }
    let mut emission = Vec3::from(p.emission_color) * p.emission_luminance;
    if p.tex_emission != NO_TEXTURE {
        emission *= sample(p.tex_emission, uv).truncate();
    }
    s.base.weight = p.base_weight;
    s.base.color = base_color;
    s.base.metalness = metalness;
    s.base.diffuse_roughness = p.base_diffuse_roughness;
    s.base.porosity = p.porosity;
    s.base.specular_weight = p.specular_weight;
    s.base.specular_color = p.specular_color.into();
    s.base.specular_roughness = roughness;
    s.base.specular_anisotropy = p.specular_anisotropy;
    s.base.specular_ior = p.specular_ior;
    s.thin_film.weight = p.thin_film_weight;
    s.thin_film.thickness = p.thin_film_thickness;
    s.thin_film.ior = p.thin_film_ior;
    s.coat.weight = p.coat_weight;
    s.coat.color = p.coat_color.into();
    s.coat.roughness = p.coat_roughness;
    s.coat.anisotropy = p.coat_anisotropy;
    s.coat.ior = p.coat_ior;
    s.coat.darkening = p.coat_darkening;
    s.fuzz.weight = p.fuzz_weight;
    s.fuzz.color = p.fuzz_color.into();
    s.fuzz.roughness = p.fuzz_roughness;
    s.emission = emission;
    s.ids.material = input.material;
    s.ids.instance = input.instance;
    s.profile = p.flags >> 8;
    s
}

/// `openpbr_any_tangent` (Duff et al. 2017).
fn any_tangent(n: Vec3) -> Vec3 {
    let sign = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x)
}
