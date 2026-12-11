//! The update queue: how changes reach the renderer (decision 0005 §2).

use std::sync::{Arc, Mutex};

use precision::Pose;

use crate::handle::Allocator;
use crate::space::{Space, SpaceDesc, SpaceId, SpaceMotion};
use crate::view::{View, ViewId};

pub(crate) enum Update {
    CreateSpace(SpaceId, SpaceDesc),
    RemoveSpace(SpaceId),
    SetSpacePose(SpaceId, Pose),
    SetSpaceMotion(SpaceId, SpaceMotion),
    CreateView(ViewId),
    RemoveView(ViewId),
    ResetViewHistory(ViewId),
}

pub(crate) struct Shared {
    pub(crate) updates: Mutex<Vec<Update>>,
    pub(crate) spaces: Allocator,
    pub(crate) views: Allocator,
}

/// Sends changes to the renderer from any thread. Cheap to clone; every clone feeds the same
/// queue. Changes apply at the start of the next `render`, in the order they were pushed.
///
/// Creating returns the new object's handle at once, so a host can create an object and refer
/// to it in the same batch, before the renderer has seen either.
#[derive(Clone)]
pub struct UpdateQueue {
    pub(crate) shared: Arc<Shared>,
}

impl std::fmt::Debug for UpdateQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let pending = crate::lock(&self.shared.updates).len();
        f.debug_struct("UpdateQueue").field("pending", &pending).finish()
    }
}

impl UpdateQueue {
    pub(crate) fn new() -> Self {
        UpdateQueue { shared: Arc::new(Shared { updates: Mutex::new(Vec::new()), spaces: Allocator::new(), views: Allocator::new() }) }
    }

    fn push(&self, u: Update) {
        crate::lock(&self.shared.updates).push(u);
    }

    /// Creates a space.
    pub fn create_space(&self, desc: SpaceDesc) -> SpaceId {
        let id = self.shared.spaces.reserve::<Space>();
        self.push(Update::CreateSpace(id, desc));
        id
    }

    /// Removes a space. Its child spaces must be removed first (or in this batch, before it).
    pub fn remove_space(&self, id: SpaceId) {
        self.push(Update::RemoveSpace(id));
    }

    /// Sets a `Driven` space's pose in its parent.
    pub fn set_space_pose(&self, id: SpaceId, pose: Pose) {
        self.push(Update::SetSpacePose(id, pose));
    }

    /// Sets many `Driven` poses under one lock: the path for moving many ships or vehicles.
    pub fn set_space_poses(&self, poses: &[(SpaceId, Pose)]) {
        let mut q = crate::lock(&self.shared.updates);
        q.extend(poses.iter().map(|&(id, p)| Update::SetSpacePose(id, p)));
    }

    /// Replaces a space's motion (a body's spin, or making a space driven).
    pub fn set_space_motion(&self, id: SpaceId, motion: SpaceMotion) {
        self.push(Update::SetSpaceMotion(id, motion));
    }

    /// Creates a view.
    pub fn create_view(&self) -> ViewId {
        let id = self.shared.views.reserve::<View>();
        self.push(Update::CreateView(id));
        id
    }

    /// Removes a view and its history.
    pub fn remove_view(&self, id: ViewId) {
        self.push(Update::RemoveView(id));
    }

    /// Forgets a view's history (a camera cut): its temporal index restarts and the previous
    /// camera is dropped.
    pub fn reset_view_history(&self, id: ViewId) {
        self.push(Update::ResetViewHistory(id));
    }
}

/// An ordered list of updates that any thread can append to and the owner drains at a frame
/// boundary: the building block of [`UpdateQueue`], public for features with their own objects.
/// Cheap to clone; clones share the list.
#[derive(Debug)]
pub struct Updates<U> {
    list: Arc<Mutex<Vec<U>>>,
}

impl<U> Clone for Updates<U> {
    fn clone(&self) -> Self {
        Updates { list: self.list.clone() }
    }
}

impl<U> Default for Updates<U> {
    fn default() -> Self {
        Updates { list: Arc::new(Mutex::new(Vec::new())) }
    }
}

impl<U> Updates<U> {
    /// Appends one update.
    pub fn push(&self, update: U) {
        crate::lock(&self.list).push(update);
    }

    /// Appends several under one lock, in order.
    pub fn extend(&self, updates: impl IntoIterator<Item = U>) {
        crate::lock(&self.list).extend(updates);
    }

    /// Moves every pending update into `out` (cleared first), in the order sent. Swaps vectors,
    /// so a steady frame allocates nothing.
    pub fn take(&self, out: &mut Vec<U>) {
        out.clear();
        std::mem::swap(&mut *crate::lock(&self.list), out);
    }
}
