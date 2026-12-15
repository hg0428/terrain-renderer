//! Spaces: a tree of reference frames (decision 0005 §3).
//!
//! Every position the renderer takes is relative to a space. A space has a parent and a motion
//! relative to it; a space without a parent is the root of a world. A planet is a space, a ship
//! is a space, and a camera in the ship's cabin is placed in the ship.
//!
//! Positions are carried between spaces through their lowest common ancestor, never through a
//! root above it, so numbers stay the size of the distances inside that ancestor. Parent each
//! space to the nearest body it moves with (a ship in orbit to its planet, not to the star),
//! and a camera 2 m from a rock never sees a number the size of an orbit.

use glam::{DQuat, DVec3};
use precision::{FrameView, GpuPos, Pose, PrecisionError};

use crate::handle::{Id, Slots};

/// Marker for space handles.
#[derive(Debug)]
pub enum Space {}

/// A space's handle.
pub type SpaceId = Id<Space>;

/// How a space moves relative to its parent (or to nothing, for a root).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum SpaceMotion {
    /// Never moves.
    Fixed(Pose),
    /// A body spinning uniformly about its own +z axis at a fixed position: the rotation is
    /// `pole · rot_z(phase + rate · t)`, with the angle reduced modulo 2π in f64 (so precision
    /// does not decay with time).
    Spin {
        /// Position in the parent.
        position: DVec3,
        /// Orientation at angle 0: +z is the spin axis, +x the prime meridian.
        pole: DQuat,
        /// Radians per second.
        rate: f64,
        /// Angle at t = 0.
        phase: f64,
    },
    /// Set by the host each frame through [`crate::UpdateQueue::set_space_pose`] (ships,
    /// vehicles, stations). Holds the latest pose.
    Driven(Pose),
}

/// Describes a space.
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceDesc {
    /// For logs and tools.
    pub label: String,
    /// The space this one moves in; `None` makes it the root of a new world.
    pub parent: Option<SpaceId>,
    /// How it moves in its parent.
    pub motion: SpaceMotion,
}

/// A position and orientation in a space. Keep `position` the size of distances inside the
/// space: that is what keeps it exact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    /// The space the position is in.
    pub space: SpaceId,
    /// Metres from the space's origin, in its axes.
    pub position: DVec3,
    /// Orientation relative to the space's axes.
    pub rotation: DQuat,
}

pub(crate) struct SpaceEntry {
    pub(crate) label: String,
    parent: Option<SpaceId>,
    motion: SpaceMotion,
    depth: u32,
    root: SpaceId,
    children: u32,
    /// Pose in the parent at the frame's time (evaluated once per frame).
    pose: Pose,
    /// Rotation from this space's axes to render axes (the world frame) at the frame's time.
    to_root: DQuat,
}

/// Why a space could not be created, changed or used.
#[derive(Clone, Debug, PartialEq)]
pub enum SpaceError {
    /// The handle is stale or was never created.
    Unknown(SpaceId),
    /// The two spaces are in different worlds (no common root).
    DifferentWorlds(SpaceId, SpaceId),
    /// The space still has child spaces.
    HasChildren(SpaceId),
    /// The pose can only be set on a `Driven` space.
    NotDriven(SpaceId),
    /// A position doesn't fit the GPU's fixed-point range in the target space.
    Precision(PrecisionError),
    /// A root space was given a position. A root is its world's origin; only its rotation
    /// (orientation in the world frame, render axes) means anything.
    RootPosition(SpaceId),
}

impl std::fmt::Display for SpaceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SpaceError::Unknown(id) => write!(f, "space {id:?} does not exist"),
            SpaceError::DifferentWorlds(a, b) => write!(f, "spaces {a:?} and {b:?} are in different worlds"),
            SpaceError::HasChildren(id) => write!(f, "space {id:?} still has child spaces: remove them first"),
            SpaceError::NotDriven(id) => write!(f, "space {id:?} is not Driven: its pose comes from its motion"),
            SpaceError::Precision(e) => write!(f, "{e}"),
            SpaceError::RootPosition(id) => write!(f, "space {id:?} is a root: its position must be zero (it is the world's origin)"),
        }
    }
}

impl std::error::Error for SpaceError {}

/// The position part of a motion (where the space's origin sits in its parent).
fn motion_position(motion: &SpaceMotion) -> DVec3 {
    match *motion {
        SpaceMotion::Fixed(p) | SpaceMotion::Driven(p) => p.position,
        SpaceMotion::Spin { position, .. } => position,
    }
}

/// Every space, with poses evaluated at the current frame's time. Features read it while
/// preparing a frame.
#[derive(Default)]
pub struct Spaces {
    slots: Slots<Space, SpaceEntry>,
    /// Slot indices with parents before children; rebuilt when spaces are added or removed.
    order: Vec<u32>,
    order_dirty: bool,
}

impl std::fmt::Debug for Spaces {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Spaces").field("slots", &self.slots.len()).finish()
    }
}

impl Spaces {
    pub(crate) fn create(&mut self, id: SpaceId, desc: SpaceDesc) -> Result<(), SpaceError> {
        if desc.parent.is_none() && motion_position(&desc.motion) != DVec3::ZERO {
            return Err(SpaceError::RootPosition(id));
        }
        let (depth, root) = match desc.parent {
            None => (0, id),
            Some(p) => {
                let parent = self.slots.get_mut(p).ok_or(SpaceError::Unknown(p))?;
                parent.children += 1;
                (parent.depth + 1, parent.root)
            }
        };
        let pose = Pose::WORLD;
        self.order_dirty = true;
        self.slots.insert(
            id,
            SpaceEntry { label: desc.label, parent: desc.parent, motion: desc.motion, depth, root, children: 0, pose, to_root: DQuat::IDENTITY },
        );
        Ok(())
    }

    pub(crate) fn remove(&mut self, id: SpaceId) -> Result<(), SpaceError> {
        let e = self.slots.get(id).ok_or(SpaceError::Unknown(id))?;
        if e.children > 0 {
            return Err(SpaceError::HasChildren(id));
        }
        let parent = e.parent;
        self.slots.remove(id);
        self.order_dirty = true;
        if let Some(p) = parent
            && let Some(pe) = self.slots.get_mut(p)
        {
            pe.children -= 1;
        }
        Ok(())
    }

    pub(crate) fn set_pose(&mut self, id: SpaceId, pose: Pose) -> Result<(), SpaceError> {
        let e = self.slots.get_mut(id).ok_or(SpaceError::Unknown(id))?;
        if e.parent.is_none() && pose.position != DVec3::ZERO {
            return Err(SpaceError::RootPosition(id));
        }
        match &mut e.motion {
            SpaceMotion::Driven(p) => {
                *p = pose;
                Ok(())
            }
            _ => Err(SpaceError::NotDriven(id)),
        }
    }

    pub(crate) fn set_motion(&mut self, id: SpaceId, motion: SpaceMotion) -> Result<(), SpaceError> {
        let e = self.slots.get_mut(id).ok_or(SpaceError::Unknown(id))?;
        if e.parent.is_none() && motion_position(&motion) != DVec3::ZERO {
            return Err(SpaceError::RootPosition(id));
        }
        e.motion = motion;
        Ok(())
    }

    /// Evaluates every pose at time `t` (seconds), then every rotation to the root.
    pub(crate) fn evaluate(&mut self, t: f64) {
        for (_, e) in self.slots.iter_mut() {
            e.pose = match e.motion {
                SpaceMotion::Fixed(p) | SpaceMotion::Driven(p) => p,
                SpaceMotion::Spin { position, pole, rate, phase } => Pose::spin(position, pole, rate, phase, t),
            };
        }
        // Rotations to the root, parents before children.
        if self.order_dirty {
            self.order.clear();
            self.order.extend(self.slots.iter().map(|(id, _)| id.index()));
            let slots = &self.slots;
            self.order.sort_by_key(|&i| slots.at(i).map(|e| e.depth).unwrap_or(0));
            self.order_dirty = false;
        }
        for k in 0..self.order.len() {
            let i = self.order[k];
            let Some(e) = self.slots.at(i) else { continue };
            let parent_rot = e.parent.and_then(|p| self.slots.get(p)).map(|pe| pe.to_root).unwrap_or(DQuat::IDENTITY);
            let rot = (parent_rot * e.pose.rotation).normalize();
            if let Some(e) = self.slots.at_mut(i) {
                e.to_root = rot;
            }
        }
    }

    /// Whether `id` exists.
    pub fn contains(&self, id: SpaceId) -> bool {
        self.slots.get(id).is_some()
    }

    /// The space's label.
    pub fn label(&self, id: SpaceId) -> Option<&str> {
        self.slots.get(id).map(|e| e.label.as_str())
    }

    /// The space's parent (`None` for a root, or if `id` doesn't exist).
    pub fn parent(&self, id: SpaceId) -> Option<SpaceId> {
        self.slots.get(id)?.parent
    }

    /// The root of the space's world.
    pub fn root(&self, id: SpaceId) -> Option<SpaceId> {
        self.slots.get(id).map(|e| e.root)
    }

    /// The space's pose in its parent at this frame's time.
    pub fn pose(&self, id: SpaceId) -> Option<Pose> {
        self.slots.get(id).map(|e| e.pose)
    }

    /// Rotation from the space's axes to render axes at this frame's time. Render axes are the
    /// world frame: the frame a root's pose is expressed in. A root's own rotation counts (a
    /// spinning root planet turns in render space), so for a root this is its pose's rotation.
    pub fn rotation_to_root(&self, id: SpaceId) -> Option<DQuat> {
        self.slots.get(id).map(|e| e.to_root)
    }

    /// Every space, in slot order.
    pub fn iter(&self) -> impl Iterator<Item = SpaceId> + '_ {
        self.slots.iter().map(|(id, _)| id)
    }

    /// The lowest common ancestor of `a` and `b` (a space is its own ancestor).
    pub fn common_ancestor(&self, a: SpaceId, b: SpaceId) -> Result<SpaceId, SpaceError> {
        let entry = |id: SpaceId| self.slots.get(id).ok_or(SpaceError::Unknown(id));
        let (mut ea, mut eb) = (entry(a)?, entry(b)?);
        if ea.root != eb.root {
            return Err(SpaceError::DifferentWorlds(a, b));
        }
        let (mut a, mut b) = (a, b);
        while ea.depth > eb.depth {
            a = ea.parent.ok_or(SpaceError::Unknown(a))?;
            ea = entry(a)?;
        }
        while eb.depth > ea.depth {
            b = eb.parent.ok_or(SpaceError::Unknown(b))?;
            eb = entry(b)?;
        }
        while a != b {
            a = ea.parent.ok_or(SpaceError::Unknown(a))?;
            b = eb.parent.ok_or(SpaceError::Unknown(b))?;
            ea = entry(a)?;
            eb = entry(b)?;
        }
        Ok(a)
    }

    /// `point`, given in `from`, in the coordinates of its ancestor `ancestor`.
    fn up(&self, mut from: SpaceId, ancestor: SpaceId, mut point: DVec3) -> Result<DVec3, SpaceError> {
        while from != ancestor {
            let e = self.slots.get(from).ok_or(SpaceError::Unknown(from))?;
            point = e.pose.to_world(point);
            from = e.parent.ok_or(SpaceError::Unknown(from))?;
        }
        Ok(point)
    }

    /// The pose of `space` in its ancestor `ancestor`.
    fn pose_in(&self, mut space: SpaceId, ancestor: SpaceId) -> Result<Pose, SpaceError> {
        let mut pose = Pose::WORLD;
        while space != ancestor {
            let e = self.slots.get(space).ok_or(SpaceError::Unknown(space))?;
            pose = Pose::new(e.pose.to_world(pose.position), (e.pose.rotation * pose.rotation).normalize());
            space = e.parent.ok_or(SpaceError::Unknown(space))?;
        }
        Ok(pose)
    }

    /// `point`, given in space `from`, in the coordinates of space `to`, carried through their
    /// lowest common ancestor.
    pub fn transform_point(&self, from: SpaceId, point: DVec3, to: SpaceId) -> Result<DVec3, SpaceError> {
        let lca = self.common_ancestor(from, to)?;
        let p = self.up(from, lca, point)?;
        Ok(self.pose_in(to, lca)?.to_local(p))
    }

    /// The pose of `space` in the coordinates of space `to` (a point `p` in `space` is at
    /// `pose.to_world(p)` in `to`), carried through their lowest common ancestor.
    pub fn pose_relative_to(&self, space: SpaceId, to: SpaceId) -> Result<Pose, SpaceError> {
        let lca = self.common_ancestor(space, to)?;
        let (a, b) = (self.pose_in(space, lca)?, self.pose_in(to, lca)?);
        Ok(Pose::new(b.to_local(a.position), (b.rotation.inverse() * a.rotation).normalize()))
    }

    /// What a shader needs to bring positions stored in `space` to render space for a camera
    /// at `camera` (decision 0004): the camera's position in `space` as a `GpuPos`, and the
    /// rotation from `space`'s axes to render axes (the world root's).
    pub fn frame_view(&self, camera: &Placement, space: SpaceId) -> Result<FrameView, SpaceError> {
        let origin = self.transform_point(camera.space, camera.position, space)?;
        let rot = self.rotation_to_root(space).ok_or(SpaceError::Unknown(space))?;
        Ok(FrameView::from_origin(GpuPos::from_f64(origin).map_err(SpaceError::Precision)?, rot))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handle::Allocator;

    const AU: f64 = 1.495_978_707e11;

    struct World {
        alloc: Allocator,
        spaces: Spaces,
    }

    impl World {
        fn new() -> Self {
            World { alloc: Allocator::new(), spaces: Spaces::default() }
        }
        fn add(&mut self, label: &str, parent: Option<SpaceId>, motion: SpaceMotion) -> SpaceId {
            let id = self.alloc.reserve();
            self.alloc.flush_and_release::<Space>(&[]);
            self.spaces.create(id, SpaceDesc { label: label.into(), parent, motion }).unwrap();
            id
        }
    }

    #[test]
    fn a_camera_two_metres_from_a_rock_30_au_out_stays_exact() {
        let mut w = World::new();
        let sun = w.add("sun", None, SpaceMotion::Fixed(Pose::WORLD));
        // A planet 30 AU out, spinning, with its pole tilted.
        let pole = DQuat::from_rotation_x(0.41);
        let planet = w.add("planet", Some(sun), SpaceMotion::Spin { position: DVec3::new(30.0 * AU, 1.0e9, -2.0e8), pole, rate: 7.292e-5, phase: 1.0 });
        // A ship in low orbit, parented to the planet, rolled.
        let ship_pose = Pose::new(DVec3::new(6.371e6 + 120.0, 15.0, -3.0), DQuat::from_rotation_y(0.3) * DQuat::from_rotation_z(1.1));
        let ship = w.add("ship", Some(planet), SpaceMotion::Driven(ship_pose));
        w.spaces.evaluate(8.0e8); // 25 years in: large time, small error
        let rock = DVec3::new(6.371e6, 0.0, 0.0);

        // Camera in the planet's space, 2 m above the rock.
        let cam = Placement { space: planet, position: rock + DVec3::new(2.0, 0.0, 0.0), rotation: DQuat::IDENTITY };
        let fv = w.spaces.frame_view(&cam, planet).unwrap();
        let r = fv.to_render(GpuPos::from_f64(rock).unwrap());
        assert!((r.length() - 2.0).abs() < 1e-6, "{r}");

        // Camera in the ship's cabin, placed where it sees the rock 2 m away.
        let rock_in_ship = w.spaces.transform_point(planet, rock, ship).unwrap();
        let cam = Placement { space: ship, position: rock_in_ship + DVec3::new(0.0, 2.0, 0.0), rotation: DQuat::IDENTITY };
        let fv = w.spaces.frame_view(&cam, planet).unwrap();
        let r = fv.to_render(GpuPos::from_f64(rock).unwrap());
        assert!((r.length() - 2.0).abs() < 1e-6, "sub-micrometre through the ship: {}", r.length() - 2.0);
        // And the rock lies along the ship's -y axis, in render (sun) axes.
        let ship_y_in_render = w.spaces.rotation_to_root(ship).unwrap() * DVec3::Y;
        assert!((r.as_dvec3().normalize() + ship_y_in_render).length() < 1e-6);

        // The same through the sun is what we avoid: f64 at 30 AU has ~0.5 mm spacing.
        let via_root = w.spaces.transform_point(ship, cam.position, sun).unwrap() - w.spaces.transform_point(planet, rock, sun).unwrap();
        assert!((via_root.length() - 2.0).abs() > 1e-7, "the naive path loses precision (sanity check of the test)");
    }

    // Guards `pose_relative_to`, which the shadow cache compares frame to frame: it must place
    // points exactly where `transform_point` does, for spaces on different branches.
    #[test]
    fn a_relative_pose_places_points_like_transform_point() {
        let mut w = World::new();
        let root = w.add("root", None, SpaceMotion::Fixed(Pose::WORLD));
        let a = w.add("a", Some(root), SpaceMotion::Fixed(Pose::new(DVec3::new(10.0, 0.0, 0.0), DQuat::from_rotation_z(0.5))));
        let b = w.add("b", Some(a), SpaceMotion::Driven(Pose::new(DVec3::new(0.0, 3.0, 1.0), DQuat::from_rotation_x(-0.2))));
        let c = w.add("c", Some(root), SpaceMotion::Spin { position: DVec3::new(-4.0, 1.0, 0.0), pole: DQuat::IDENTITY, rate: 0.1, phase: 0.0 });
        w.spaces.evaluate(3.0);
        let p = DVec3::new(1.0, -2.0, 0.5);
        for (from, to) in [(b, c), (c, b), (b, a), (a, b), (b, b)] {
            let pose = w.spaces.pose_relative_to(from, to).unwrap();
            assert!((pose.to_world(p) - w.spaces.transform_point(from, p, to).unwrap()).length() < 1e-12);
        }
    }

    #[test]
    fn transforms_round_trip_and_compose() {
        let mut w = World::new();
        let root = w.add("root", None, SpaceMotion::Fixed(Pose::WORLD));
        let a = w.add("a", Some(root), SpaceMotion::Fixed(Pose::new(DVec3::new(10.0, 0.0, 0.0), DQuat::from_rotation_z(0.5))));
        let b = w.add("b", Some(a), SpaceMotion::Driven(Pose::new(DVec3::new(0.0, 3.0, 1.0), DQuat::from_rotation_x(-0.2))));
        let c = w.add("c", Some(root), SpaceMotion::Spin { position: DVec3::new(-4.0, 1.0, 0.0), pole: DQuat::IDENTITY, rate: 0.1, phase: 0.0 });
        w.spaces.evaluate(3.0);
        let p = DVec3::new(1.0, -2.0, 0.5);
        let q = w.spaces.transform_point(b, p, c).unwrap();
        let back = w.spaces.transform_point(c, q, b).unwrap();
        assert!((back - p).length() < 1e-12);
        assert_eq!(w.spaces.common_ancestor(b, c).unwrap(), root);
        assert_eq!(w.spaces.common_ancestor(b, a).unwrap(), a);
        // Driven poses change; removing a parent with children is refused.
        w.spaces.set_pose(b, Pose::WORLD).unwrap();
        assert_eq!(w.spaces.set_pose(c, Pose::WORLD), Err(SpaceError::NotDriven(c)));
        assert_eq!(w.spaces.remove(a), Err(SpaceError::HasChildren(a)));
        // A root is its world's origin: a position on it is refused, a rotation is fine.
        assert_eq!(w.spaces.set_motion(root, SpaceMotion::Fixed(Pose::new(DVec3::X, DQuat::IDENTITY))), Err(SpaceError::RootPosition(root)));
        w.spaces.set_motion(root, SpaceMotion::Fixed(Pose::new(DVec3::ZERO, DQuat::from_rotation_z(0.5)))).unwrap();
        w.spaces.remove(b).unwrap();
        w.spaces.remove(a).unwrap();
        let other = w.add("other world", None, SpaceMotion::Fixed(Pose::WORLD));
        assert_eq!(w.spaces.common_ancestor(other, c), Err(SpaceError::DifferentWorlds(other, c)));
    }
}
