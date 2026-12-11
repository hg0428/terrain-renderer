//! Physically based shading terms.

pub mod brdf;
pub mod layered;
pub mod microfacet;

/// WGSL for [`brdf`]: the pure BRDF terms (`d_ggx`, `v_smith_ggx_correlated`, `fresnel`,
/// `specular_multiscatter`, `fd_burley`, `f_ab`, ..) and the combined `brdf_direct` with its
/// `BrdfSplit` result. Append it after your own source; it needs no bindings or other library,
/// but its names are unprefixed (see the shader header).
pub const BRDF: &str = include_str!("../../wesl/pbr/brdf.wesl");

/// WGSL for [`microfacet`]: MaterialX's pure BSDF math (GGX NDF and Smith G, the analytic GGX
/// directional-albedo fit and energy compensation, Fresnel including Hoffman-Schlick, exact
/// dielectric and conductor, and thin film, EON diffuse, Zeltner sheen). Every name is prefixed
/// `mx_` / `MX_` / `Mx`, so it can sit beside [`BRDF`]; it needs no bindings or other library.
pub const MICROFACET: &str = include_str!("../../wesl/pbr/microfacet.wesl");

/// WGSL for [`layered`]: the OpenPBR layer stack for one light direction
/// (`layered_reflection`, `layered_emission`), composed after MaterialX's `open_pbr_surface.mtlx`
/// from [`MICROFACET`]'s lobes. Module `shaders::pbr::layered`; imports `shaders::surface` and
/// `shaders::pbr::microfacet`.
pub const LAYERED: &str = include_str!("../../wesl/pbr/layered.wesl");
