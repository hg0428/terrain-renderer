//! Typed slots for handing this frame's resources between features (decision 0006 §8).

use std::any::TypeId;

/// Storage unit of the arena: 16 bytes, 16-aligned (enough for SIMD matrices).
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Word([u8; 16]);

/// A frame's blackboard: at most one value per type, cleared every frame. Values are `Copy`
/// types (resource handles, structs of them, small fixed-capacity tables such as a frame's
/// shadow views), copied into an arena that keeps its capacity, so inserting allocates nothing
/// once the frame's values have been seen.
///
/// ```
/// use graph::Blackboard;
///
/// #[derive(Clone, Copy, Debug, PartialEq)]
/// struct SceneDepth(u32);
///
/// let mut b = Blackboard::default();
/// b.insert(SceneDepth(7));
/// assert_eq!(b.get::<SceneDepth>(), Some(SceneDepth(7)));
/// ```
#[derive(Default)]
pub struct Blackboard {
    /// (type, first word, words).
    entries: Vec<(TypeId, u32, u32)>,
    arena: Vec<Word>,
}

impl std::fmt::Debug for Blackboard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Blackboard").field("entries", &self.entries.len()).field("bytes", &(self.arena.len() * 16)).finish()
    }
}

/// Largest value the blackboard takes: it is for handles and small tables, not bulk data.
pub const MAX_BLACKBOARD_VALUE: usize = 64 * 1024;

impl Blackboard {
    /// Sets the value for `T`, replacing an earlier one. `T` must be at most
    /// [`MAX_BLACKBOARD_VALUE`] bytes with alignment at most 16 (checked at compile time).
    pub fn insert<T: Copy + 'static>(&mut self, value: T) {
        const { assert!(size_of::<T>() <= MAX_BLACKBOARD_VALUE && align_of::<T>() <= 16, "blackboard values are at most 64 KiB, 16-aligned") };
        let words = size_of::<T>().div_ceil(16) as u32;
        let id = TypeId::of::<T>();
        let start = match self.entries.iter().find(|(t, _, _)| *t == id) {
            Some(&(_, start, _)) => start,
            None => {
                let start = self.arena.len() as u32;
                self.arena.resize(self.arena.len() + words as usize, Word([0; 16]));
                self.entries.push((id, start, words));
                start
            }
        };
        // SAFETY: `start..start + words` is inside the arena (allocated for this type above, or
        // when it was first inserted: one type, one size), 16-aligned, and T needs at most 16;
        // T is Copy, so a bitwise copy is valid and has no destructor to run. For a zero-sized
        // T the pointer may be one past the end, which a zero-sized write allows.
        unsafe { std::ptr::write(self.arena.as_mut_ptr().add(start as usize).cast::<T>(), value) };
    }

    /// The value for `T` this frame, if a feature set one.
    pub fn get<T: Copy + 'static>(&self) -> Option<T> {
        let id = TypeId::of::<T>();
        let &(_, start, _) = self.entries.iter().find(|(t, _, _)| *t == id)?;
        // SAFETY: the entry for TypeId::of::<T>() was written by `insert::<T>` at `start`, so a
        // valid, suitably aligned T is there.
        Some(unsafe { std::ptr::read(self.arena.as_ptr().add(start as usize).cast::<T>()) })
    }

    /// Removes every value, keeping capacity.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.arena.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct A(u32);
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct B {
        x: u64,
        y: [u32; 6],
    }

    #[test]
    fn values_round_trip_by_type_and_replace() {
        let mut b = Blackboard::default();
        assert_eq!(b.get::<A>(), None);
        b.insert(A(1));
        b.insert(B { x: u64::MAX, y: [1, 2, 3, 4, 5, 6] });
        b.insert(A(2));
        assert_eq!(b.get::<A>(), Some(A(2)));
        assert_eq!(b.get::<B>(), Some(B { x: u64::MAX, y: [1, 2, 3, 4, 5, 6] }));
        b.clear();
        assert_eq!(b.get::<B>(), None);
    }

    #[test]
    fn large_and_aligned_values_round_trip_without_reallocating() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        #[repr(align(16))]
        struct Big([f32; 300]);
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Unit;
        let mut b = Blackboard::default();
        let big = Big(std::array::from_fn(|i| i as f32));
        b.insert(A(1));
        b.insert(big);
        b.insert(Unit);
        assert_eq!(b.get::<Big>(), Some(big));
        assert_eq!(b.get::<A>(), Some(A(1)));
        assert_eq!(b.get::<Unit>(), Some(Unit));
        let capacity = b.arena.capacity();
        for frame in 0..3 {
            b.clear();
            b.insert(Big([frame as f32; 300]));
            b.insert(A(frame));
            assert_eq!(b.get::<Big>().unwrap().0[299], frame as f32);
        }
        assert_eq!(b.arena.capacity(), capacity, "a steady frame reuses the arena");
    }
}
