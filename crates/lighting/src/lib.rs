//! Lights for the renderer (decision 0008; materials.md §13): physical units, placed in spaces,
//! updated from any thread, shadowed by virtual shadow maps.
//!
//! - [`DirectionalLight`]: a star or a fixed direction, in lux or candela.
//! - [`SphereLight`], [`SpotLight`], [`RectLight`]: local lights in candela, cd/m² or lumens,
//!   unshadowed (the shape is [`LightDesc`]).
//! - [`LightQueue`]: create, change and remove lights from any thread; applied at the start of
//!   the next frame, after the renderer's own updates (so a light can name a space created in
//!   the same batch).
//! - [`Lighting`]: the feature. Each frame it resolves every light for every view (direction in
//!   render axes, illuminance where the camera is, its shadow clipmap) into
//!   [`Lighting::view_lights`].
//!
//! - GPU interface ([`gpu`], decision 0009): each frame lighting uploads one record per (view,
//!   light) and publishes [`LightingFrame`] on the graph's blackboard in the `Upload` phase. Lit
//!   passes bind [`GROUP2_ENTRIES`] at group 2 (filled by [`LightingFrame::bindings`]) and
//!   import `lighting::lights`. Shadows are virtual shadow maps ([`vsm`]): in the
//!   `ShadowPages` phase lighting marks the pages each view's depth prepass needs and publishes
//!   [`VsmFrame`]; casters draw into the listed pages.
//!
//! - Environments ([`environment`], decision 0010): distant light around a view (sky, studio,
//!   stars) in nits, as SH for diffuse light and a prefiltered probe cube for reflections, baked
//!   on the GPU from a radiance cube. Lit passes get it from group 2 with everything else.
//!
//! Not built yet: shadows and clustering for local lights.

#![warn(missing_docs)]

pub mod atmosphere;
pub mod cloud;
pub mod cluster;
pub mod environment;
mod feature;
pub mod fog;
pub mod gpu;
mod light;
mod queue;
pub mod vsm;

pub use atmosphere::{AtmosphereDesc, AtmosphereId, MAX_ATMOSPHERES};
pub use cloud::{CLOUD_WGSL, CloudLayer, CloudLayerGpu};
pub use cluster::{ClusterSettings, ClusterStats};
pub use fog::{FOG_WGSL, FogLayer, FogLayerGpu};
pub use feature::{Lighting, ResolvedLight, ResolvedLocal};
pub use environment::{AtmosphereAmbient, EnvironmentDesc, EnvironmentId, MAX_ENVIRONMENTS, MAX_PROBES, PROBE_MIPS, PROBE_SIZE, Radiance};
pub use gpu::{GROUP2_ENTRIES, LightRecordGpu, LightingFrame, VSM_PAGE_ENTRIES, VsmFrame};
pub use vsm::{ShadowCasterChanges, ShadowCasterSpaces, ShadowCasterSphere, VirtualShadowConfig, VsmStats};
pub use light::{
    AU, DirectionalLight, Illuminance, Intensity, Light, LightDesc, LightId, LightShadows, Luminance, RANGE_ILLUMINANCE, RectLight, SUN_INTENSITY_CD, Source, SphereLight,
    SpotLight, default_range,
};
pub use queue::LightQueue;

/// Surface lighting terms a capture can leave out, so each one's contribution is measured on its
/// own (`LIGHT_TERM_*` in `lights.wesl`). Combine with `|` and pass to [`Lighting::set_hidden_terms`].
pub mod light_terms {
    /// Volume and diffuse response to lights (the sun).
    pub const DIRECT_DIFFUSE: u32 = 1;
    /// Interface and coat reflection of lights, including the snow grain highlights.
    pub const DIRECT_SPECULAR: u32 = 2;
    /// Diffuse response to the environment (sky irradiance).
    pub const SKY_DIFFUSE: u32 = 4;
    /// Reflection of the environment.
    pub const SKY_SPECULAR: u32 = 8;
    /// Light reflected by terrain that hides part of the sky.
    pub const TERRAIN_FILL: u32 = 16;
    /// Diagnostic, for timing: skip every sun shadow lookup (visibility 1).
    pub const SHADOW_LOOKUP: u32 = 32;
    /// Diagnostic: stop the shadow lookup after the pixel-level blocker search (visibility from the blocker count).
    pub const SHADOW_FILTER: u32 = 64;
    /// Diagnostic: filter at one level only, without the blend with the next level.
    pub const SHADOW_BLEND: u32 = 128;
    /// Diagnostic: no coarse blocker search where the pixel-level one finds nothing.
    pub const SHADOW_COARSE: u32 = 256;
    /// Diagnostic: leave out the local lights' froxel lists; every pixel evaluates every local light of its view.
    pub const CLUSTERS: u32 = 512;

    /// The bit for a command-line name, or `None`.
    pub fn parse(name: &str) -> Option<u32> {
        match name {
            "direct-diffuse" => Some(DIRECT_DIFFUSE),
            "direct-specular" => Some(DIRECT_SPECULAR),
            "sky-diffuse" => Some(SKY_DIFFUSE),
            "sky-specular" => Some(SKY_SPECULAR),
            "terrain-fill" => Some(TERRAIN_FILL),
            "shadow-lookup" => Some(SHADOW_LOOKUP),
            "shadow-filter" => Some(SHADOW_FILTER),
            "shadow-blend" => Some(SHADOW_BLEND),
            "shadow-coarse" => Some(SHADOW_COARSE),
            "clusters" => Some(CLUSTERS),
            _ => None,
        }
    }
}
