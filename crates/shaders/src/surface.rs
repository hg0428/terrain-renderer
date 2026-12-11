//! The shading contract's types (decisions 0008, 0009), mirroring `wesl/surface.wesl` field for
//! field, for the CPU reference renderer, bakes and tests. Units as in the WGSL: metres,
//! radians, nits; positions in render space.

use glam::{Mat2, Mat3, Vec2, Vec3, Vec4};

/// A value and its change per pixel step in x and y.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dual2 {
    /// The value.
    pub v: Vec2,
    /// Change per pixel in x.
    pub dx: Vec2,
    /// Change per pixel in y.
    pub dy: Vec2,
}

/// A 3-vector and its change per pixel step in x and y.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dual3 {
    /// The value.
    pub v: Vec3,
    /// Change per pixel in x.
    pub dx: Vec3,
    /// Change per pixel in y.
    pub dy: Vec3,
}

/// `dual2_add`.
impl std::ops::Add for Dual2 {
    type Output = Dual2;
    fn add(self, b: Dual2) -> Dual2 {
        Dual2 { v: self.v + b.v, dx: self.dx + b.dx, dy: self.dy + b.dy }
    }
}

/// `dual3_add`.
impl std::ops::Add for Dual3 {
    type Output = Dual3;
    fn add(self, b: Dual3) -> Dual3 {
        Dual3 { v: self.v + b.v, dx: self.dx + b.dx, dy: self.dy + b.dy }
    }
}

impl Dual2 {
    /// A constant.
    pub fn constant(v: Vec2) -> Self {
        Dual2 { v, dx: Vec2::ZERO, dy: Vec2::ZERO }
    }
    /// `dual2_scale`.
    pub fn scale(self, s: f32) -> Self {
        Dual2 { v: self.v * s, dx: self.dx * s, dy: self.dy * s }
    }
    /// `dual2_scale2`.
    pub fn scale2(self, s: Vec2) -> Self {
        Dual2 { v: self.v * s, dx: self.dx * s, dy: self.dy * s }
    }
    /// `dual2_offset`.
    pub fn offset(self, o: Vec2) -> Self {
        Dual2 { v: self.v + o, ..self }
    }
    /// `dual2_affine`: `m · a + o`.
    pub fn affine(self, m: Mat2, o: Vec2) -> Self {
        Dual2 { v: m * self.v + o, dx: m * self.dx, dy: m * self.dy }
    }
}

impl Dual3 {
    /// A constant.
    pub fn constant(v: Vec3) -> Self {
        Dual3 { v, dx: Vec3::ZERO, dy: Vec3::ZERO }
    }
    /// `dual3_scale`.
    pub fn scale(self, s: f32) -> Self {
        Dual3 { v: self.v * s, dx: self.dx * s, dy: self.dy * s }
    }
    /// `dual3_offset`.
    pub fn offset(self, o: Vec3) -> Self {
        Dual3 { v: self.v + o, ..self }
    }
    /// `dual3_transform`.
    pub fn transform(self, m: Mat3) -> Self {
        Dual3 { v: m * self.v, dx: m * self.dx, dy: m * self.dy }
    }
    /// `dual3_yz`: the projection along x.
    pub fn yz(self) -> Dual2 {
        Dual2 { v: Vec2::new(self.v.y, self.v.z), dx: Vec2::new(self.dx.y, self.dx.z), dy: Vec2::new(self.dy.y, self.dy.z) }
    }
    /// `dual3_zx`: the projection along y.
    pub fn zx(self) -> Dual2 {
        Dual2 { v: Vec2::new(self.v.z, self.v.x), dx: Vec2::new(self.dx.z, self.dx.x), dy: Vec2::new(self.dy.z, self.dy.x) }
    }
    /// `dual3_xy`: the projection along z.
    pub fn xy(self) -> Dual2 {
        Dual2 { v: self.v.truncate(), dx: self.dx.truncate(), dy: self.dy.truncate() }
    }
    /// `dual3_footprint`: the pixel's footprint on the surface, metres.
    pub fn footprint(self) -> f32 {
        self.dx.length().max(self.dy.length())
    }
}

/// What geometry gives a material (`SurfaceInput`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)] // fields documented in the WGSL
pub struct SurfaceInput {
    pub position: Dual3,
    pub normal: Vec3,
    pub tangent: Vec4,
    pub uv0: Dual2,
    pub uv1: Dual2,
    pub color: Vec4,
    pub front_facing: bool,
    pub footprint: f32,
    pub view_dir: Vec3,
    pub instance: u32,
    pub material: u32,
    pub primitive: u32,
}

/// `Geometry`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct Geometry {
    pub position: Vec3,
    pub normal: Vec3,
    pub tangent: Vec3,
    pub geometric_normal: Vec3,
    pub coat_normal: Vec3,
    pub opacity: f32,
    pub thin_walled: bool,
}

/// `BaseSlab`: OpenPBR's base, specular, transmission and subsurface parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct BaseSlab {
    pub weight: f32,
    pub color: Vec3,
    pub metalness: f32,
    pub diffuse_roughness: f32,
    pub porosity: f32,
    pub specular_weight: f32,
    pub specular_color: Vec3,
    pub specular_roughness: f32,
    pub specular_anisotropy: f32,
    pub specular_ior: f32,
    pub transmission_weight: f32,
    pub transmission_color: Vec3,
    pub transmission_depth: f32,
    pub transmission_scatter: Vec3,
    pub transmission_scatter_anisotropy: f32,
    pub transmission_dispersion_scale: f32,
    pub transmission_dispersion_abbe: f32,
    pub subsurface_weight: f32,
    pub subsurface_color: Vec3,
    pub subsurface_radius: f32,
    pub subsurface_radius_scale: Vec3,
    pub subsurface_scatter_anisotropy: f32,
}

/// `ThinFilm`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct ThinFilm {
    pub weight: f32,
    pub thickness: f32,
    pub ior: f32,
}

/// `Coat`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct Coat {
    pub weight: f32,
    pub color: Vec3,
    pub roughness: f32,
    pub anisotropy: f32,
    pub ior: f32,
    pub darkening: f32,
}

/// Environment layer kinds (`ENV_*`).
#[allow(missing_docs)]
pub mod env {
    pub const NONE: u32 = 0;
    pub const WET: u32 = 1;
    pub const SNOW: u32 = 2;
    pub const FROST: u32 = 3;
    pub const DUST: u32 = 4;
    pub const MOSS: u32 = 5;
}

/// `EnvLayer`: weather or growth on top of a surface.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct EnvLayer {
    pub kind: u32,
    pub coverage: f32,
    pub color: Vec3,
    pub roughness: f32,
    pub ior: f32,
    pub thickness: f32,
}

/// `Fuzz`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct Fuzz {
    pub weight: f32,
    pub color: Vec3,
    pub roughness: f32,
}

/// `SampleIds`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct SampleIds {
    pub material: u32,
    pub semantic: u32,
    pub instance: u32,
}

/// Profile bits (`PROFILE_*`): which optional layers are present.
#[allow(missing_docs)]
pub mod profile {
    pub const COAT: u32 = 1;
    pub const FUZZ: u32 = 2;
    pub const THIN_FILM: u32 = 4;
    pub const TRANSMISSION: u32 = 8;
    pub const SUBSURFACE: u32 = 16;
    pub const ENV: u32 = 32;
    pub const ANISOTROPY: u32 = 64;
}

/// What a material gives lighting (`SurfaceSample`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct SurfaceSample {
    pub geom: Geometry,
    pub base: BaseSlab,
    pub thin_film: ThinFilm,
    pub coat: Coat,
    pub env0: EnvLayer,
    pub env1: EnvLayer,
    pub fuzz: Fuzz,
    pub emission: Vec3,
    pub ids: SampleIds,
    pub profile: u32,
}

impl SurfaceSample {
    /// `surface_default`: OpenPBR v1.1.2's defaults at a geometry, no optional layers.
    pub fn openpbr_default(position: Vec3, normal: Vec3, tangent: Vec3) -> Self {
        let env = EnvLayer { kind: env::NONE, coverage: 0.0, color: Vec3::ONE, roughness: 0.0, ior: 1.33, thickness: 0.0 };
        SurfaceSample {
            geom: Geometry { position, normal, tangent, geometric_normal: normal, coat_normal: normal, opacity: 1.0, thin_walled: false },
            base: BaseSlab {
                weight: 1.0,
                color: Vec3::splat(0.8),
                metalness: 0.0,
                diffuse_roughness: 0.0,
                porosity: 0.0,
                specular_weight: 1.0,
                specular_color: Vec3::ONE,
                specular_roughness: 0.3,
                specular_anisotropy: 0.0,
                specular_ior: 1.5,
                transmission_weight: 0.0,
                transmission_color: Vec3::ONE,
                transmission_depth: 0.0,
                transmission_scatter: Vec3::ZERO,
                transmission_scatter_anisotropy: 0.0,
                transmission_dispersion_scale: 0.0,
                transmission_dispersion_abbe: 20.0,
                subsurface_weight: 0.0,
                subsurface_color: Vec3::splat(0.8),
                subsurface_radius: 0.01,
                subsurface_radius_scale: Vec3::new(1.0, 0.5, 0.25),
                subsurface_scatter_anisotropy: 0.0,
            },
            thin_film: ThinFilm { weight: 0.0, thickness: 0.5, ior: 1.4 },
            coat: Coat { weight: 0.0, color: Vec3::ONE, roughness: 0.0, anisotropy: 0.0, ior: 1.6, darkening: 1.0 },
            env0: env,
            env1: env,
            fuzz: Fuzz { weight: 0.0, color: Vec3::ONE, roughness: 0.5 },
            emission: Vec3::ZERO,
            ids: SampleIds::default(),
            profile: 0,
        }
    }
}

/// What lighting returns (`LitSample`): radiance toward the viewer in nits, before pre-exposure.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct LitSample {
    pub diffuse: Vec3,
    pub specular: Vec3,
    pub emission: Vec3,
    pub transmission: Vec3,
}

impl LitSample {
    /// `lit_total`.
    pub fn total(&self) -> Vec3 {
        self.diffuse + self.specular + self.emission + self.transmission
    }
}
