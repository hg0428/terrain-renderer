//! Lights for the renderer (decision 0008; materials.md §13): physical units, placed in spaces,
//! updated from any thread, with shadow cascades built in render space.
//!
//! - [`DirectionalLight`]: a star or a fixed direction, in lux or candela.
//! - [`LightQueue`]: create, change and remove lights from any thread; applied at the start of
//!   the next frame, after the renderer's own updates (so a light can name a space created in
//!   the same batch).
//! - [`Lighting`]: the feature. Each frame it resolves every light for every view (direction in
//!   render axes, illuminance where the camera is, cascades) into [`Lighting::view_lights`].
//!
//! - GPU contract ([`gpu`], decision 0009): each frame lighting uploads one record per (view,
//!   light) and allocates every cascade a rectangle of one `Depth32Float` atlas, then publishes
//!   [`LightingFrame`] and [`ShadowViews`] on the graph's blackboard in the `Upload` phase. Lit
//!   passes bind [`GROUP2_ENTRIES`] at group 2 (filled by [`LightingFrame::bindings`]) and import `lighting::lights`; casters draw each
//!   [`ShadowView`] in the `Shadows` phase.
//!
//! - Environments ([`environment`], decision 0010): distant light around a view (sky, studio,
//!   stars) in nits, as SH for diffuse light and a prefiltered probe cube for reflections, baked
//!   on the GPU from a radiance cube. Lit passes get it from group 2 with everything else.
//!
//! Not built yet: point, spot and area lights; contact shadows; PCSS from the angular radius;
//! caster culling per cascade (casters draw everything they would draw in the view); ambient
//! and specular occlusion; atmospheres (group 2 reserves their bindings).

#![warn(missing_docs)]

pub mod atmosphere;
pub mod cascade;
pub mod cloud;
pub mod environment;
mod feature;
pub mod gpu;
mod light;
mod queue;
pub mod vsm;

pub use atmosphere::{AtmosphereDesc, AtmosphereId, MAX_ATMOSPHERES};
pub use cascade::{Cascade, CascadeConfig, Cascades, MAX_CASCADES};
pub use cloud::{CLOUD_WGSL, CloudLayer, CloudLayerGpu};
pub use feature::{DEFAULT_ATLAS_SIZE, Lighting, ResolvedLight};
pub use environment::{AtmosphereAmbient, EnvironmentDesc, EnvironmentId, MAX_ENVIRONMENTS, MAX_PROBES, PROBE_MIPS, PROBE_SIZE, Radiance};
pub use gpu::{GROUP2_ENTRIES, LightRecordGpu, LightingFrame, MAX_SHADOW_VIEWS, SHADOW_RECORD_ENTRIES, ShadowView, ShadowViews, VSM_PAGE_ENTRIES, VsmFrame};
pub use vsm::{ShadowCasterChanges, ShadowCasterSphere, VirtualShadowConfig, VsmStats};
pub use light::{AU, DirectionalLight, Illuminance, Light, LightId, SUN_INTENSITY_CD, Source};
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

    /// The bit for a command-line name, or `None`.
    pub fn parse(name: &str) -> Option<u32> {
        match name {
            "direct-diffuse" => Some(DIRECT_DIFFUSE),
            "direct-specular" => Some(DIRECT_SPECULAR),
            "sky-diffuse" => Some(SKY_DIFFUSE),
            "sky-specular" => Some(SKY_SPECULAR),
            "terrain-fill" => Some(TERRAIN_FILL),
            _ => None,
        }
    }
}
