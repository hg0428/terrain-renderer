//! Light updates from any thread.

use std::sync::Arc;

use render_core::{Allocator, Updates, ViewId};

use crate::atmosphere::{AtmosphereDesc, AtmosphereId};
use crate::environment::{EnvironmentDesc, EnvironmentId};
use crate::light::{LightDesc, LightId};

#[derive(Debug)]
pub(crate) enum LightUpdate {
    Create(LightId, LightDesc),
    Set(LightId, LightDesc),
    Remove(LightId),
    CreateEnvironment(EnvironmentId, EnvironmentDesc),
    SetEnvironment(EnvironmentId, EnvironmentDesc),
    RemoveEnvironment(EnvironmentId),
    ViewEnvironment(ViewId, Option<EnvironmentId>),
    DefaultEnvironment(Option<EnvironmentId>),
    CreateAtmosphere(AtmosphereId, AtmosphereDesc),
    SetAtmosphere(AtmosphereId, AtmosphereDesc),
    RemoveAtmosphere(AtmosphereId),
    ViewAtmosphere(ViewId, Option<AtmosphereId>),
    DefaultAtmosphere(Option<AtmosphereId>),
}

/// Sends light and environment changes to a [`crate::Lighting`] feature. Cheap to clone; usable from any
/// thread. Changes apply at the start of the next frame, in the order sent.
#[derive(Clone, Debug)]
pub struct LightQueue {
    pub(crate) ids: Arc<Allocator>,
    pub(crate) environment_ids: Arc<Allocator>,
    pub(crate) atmosphere_ids: Arc<Allocator>,
    pub(crate) updates: Updates<LightUpdate>,
}

impl LightQueue {
    /// Creates a light. The handle can be used at once.
    pub fn create(&self, light: impl Into<LightDesc>) -> LightId {
        let id = self.ids.reserve();
        self.updates.push(LightUpdate::Create(id, light.into()));
        id
    }

    /// Replaces a light's description. A removed or unknown light is reported, not created.
    pub fn set(&self, id: LightId, light: impl Into<LightDesc>) {
        self.updates.push(LightUpdate::Set(id, light.into()));
    }

    /// Removes a light.
    pub fn remove(&self, id: LightId) {
        self.updates.push(LightUpdate::Remove(id));
    }

    /// Creates an environment (at most [`crate::MAX_ENVIRONMENTS`]; a cube source also takes one
    /// of [`crate::MAX_PROBES`] probes). The handle can be used at once.
    pub fn create_environment(&self, desc: EnvironmentDesc) -> EnvironmentId {
        let id = self.environment_ids.reserve();
        self.updates.push(LightUpdate::CreateEnvironment(id, desc));
        id
    }

    /// Replaces an environment's description (a cube source is baked again).
    pub fn set_environment(&self, id: EnvironmentId, desc: EnvironmentDesc) {
        self.updates.push(LightUpdate::SetEnvironment(id, desc));
    }

    /// Removes an environment; views using it fall back to the default.
    pub fn remove_environment(&self, id: EnvironmentId) {
        self.updates.push(LightUpdate::RemoveEnvironment(id));
    }

    /// The environment `view` uses, or `None` for the default.
    pub fn set_view_environment(&self, view: ViewId, env: Option<EnvironmentId>) {
        self.updates.push(LightUpdate::ViewEnvironment(view, env));
    }

    /// The environment of views that name none (`None`: no environment light).
    pub fn set_default_environment(&self, env: Option<EnvironmentId>) {
        self.updates.push(LightUpdate::DefaultEnvironment(env));
    }

    /// Creates an atmosphere (at most [`crate::MAX_ATMOSPHERES`]); its tables are baked in the
    /// next frame. The handle can be used at once.
    pub fn create_atmosphere(&self, desc: AtmosphereDesc) -> AtmosphereId {
        let id = self.atmosphere_ids.reserve();
        self.updates.push(LightUpdate::CreateAtmosphere(id, desc));
        id
    }

    /// Replaces an atmosphere's description; its tables are baked again.
    pub fn set_atmosphere(&self, id: AtmosphereId, desc: AtmosphereDesc) {
        self.updates.push(LightUpdate::SetAtmosphere(id, desc));
    }

    /// Removes an atmosphere; views using it fall back to the default.
    pub fn remove_atmosphere(&self, id: AtmosphereId) {
        self.updates.push(LightUpdate::RemoveAtmosphere(id));
    }

    /// The atmosphere `view` sees its lit surfaces through (the one around the planet it looks
    /// at), or `None` for the default.
    pub fn set_view_atmosphere(&self, view: ViewId, atmosphere: Option<AtmosphereId>) {
        self.updates.push(LightUpdate::ViewAtmosphere(view, atmosphere));
    }

    /// The atmosphere of views that name none (`None`: no atmosphere).
    pub fn set_default_atmosphere(&self, atmosphere: Option<AtmosphereId>) {
        self.updates.push(LightUpdate::DefaultAtmosphere(atmosphere));
    }
}
