//! Typed generational handles, reservable from any thread (decision 0005 §1).

use std::marker::PhantomData;
use std::sync::RwLock;
use std::sync::atomic::{AtomicI64, Ordering};

/// A handle to a renderer object of kind `T`. Stale handles (to a removed object) are detected
/// by their generation and never refer to a later object in the same slot.
pub struct Id<T> {
    index: u32,
    generation: u32,
    _kind: PhantomData<fn() -> T>,
}

impl<T> Id<T> {
    /// A handle that never refers to anything.
    pub const INVALID: Id<T> = Id { index: u32::MAX, generation: u32::MAX, _kind: PhantomData };

    pub(crate) const fn new(index: u32, generation: u32) -> Self {
        Id { index, generation, _kind: PhantomData }
    }

    /// The slot index: dense, reused after removal. Useful for side tables.
    pub const fn index(self) -> u32 {
        self.index
    }

    /// The generation: how many times the slot was reused.
    pub const fn generation(self) -> u32 {
        self.generation
    }

    /// Both as one number (index in the low 32 bits), e.g. as a hash key or an ID output.
    pub const fn to_bits(self) -> u64 {
        (self.generation as u64) << 32 | self.index as u64
    }
}

impl<T> Clone for Id<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Id<T> {}
impl<T> PartialEq for Id<T> {
    fn eq(&self, o: &Self) -> bool {
        self.index == o.index && self.generation == o.generation
    }
}
impl<T> Eq for Id<T> {}
impl<T> std::hash::Hash for Id<T> {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.to_bits().hash(h)
    }
}
impl<T> std::fmt::Debug for Id<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = std::any::type_name::<T>().rsplit("::").next().unwrap_or("?");
        write!(f, "{name}#{}v{}", self.index, self.generation)
    }
}

struct State {
    /// Current generation of every slot ever handed out.
    generations: Vec<u32>,
    /// Free slots. Entries at or beyond `cursor` have been reserved since the last flush.
    free: Vec<u32>,
}

/// Hands out ids for one kind of object. Public so features can give their own objects
/// (lights, instances, terrain bodies) the same handles the renderer's have: reservable from
/// any thread, made permanent at a frame boundary.
///
/// The scheme is Bevy's `Entities::reserve_entity`, as we understand it:
/// - `reserve` takes a read lock and decrements an atomic cursor: while the cursor is
///   positive it pops the free list (by index, without writing it); below zero, each step is a
///   brand-new slot past the end. Many threads reserve at once without contention.
/// - `flush_and_release` (at the start of a frame, under the write lock) makes the
///   reservations permanent (the free list is cut to what's left, new slots are added), frees
///   the slots of removed objects (bumping their generations), and resets the cursor.
pub struct Allocator {
    state: RwLock<State>,
    cursor: AtomicI64,
}

impl Default for Allocator {
    fn default() -> Self {
        Allocator::new()
    }
}

impl std::fmt::Debug for Allocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Allocator").finish_non_exhaustive()
    }
}

impl Allocator {
    /// An allocator with no slots.
    pub fn new() -> Self {
        Allocator { state: RwLock::new(State { generations: Vec::new(), free: Vec::new() }), cursor: AtomicI64::new(0) }
    }

    /// A new id, from any thread. It is valid at once as a handle; the object it names exists
    /// once the owner applies the update that creates it, after the next
    /// [`Allocator::flush_and_release`].
    pub fn reserve<T>(&self) -> Id<T> {
        let st = self.state.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        let n = self.cursor.fetch_sub(1, Ordering::AcqRel);
        if n > 0 {
            let index = st.free[(n - 1) as usize];
            Id::new(index, st.generations[index as usize])
        } else {
            let index = st.generations.len() as i64 - n;
            if index >= u32::MAX as i64 {
                log::error!("more than 2^32 - 1 live objects of one kind: handing out an invalid id");
                return Id::INVALID;
            }
            Id::new(index as u32, 0)
        }
    }

    /// At a frame boundary: makes every reservation since the last call permanent, then frees
    /// the slots of `released` (stale ids are skipped). Returns how many were freed.
    ///
    /// Both happen under one write lock. Reservations block for that moment; one made between
    /// a separate flush and release would have been lost when the cursor was reset.
    pub fn flush_and_release<T>(&self, released: &[Id<T>]) -> usize {
        let mut st = self.state.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        let n = self.cursor.load(Ordering::Acquire);
        if n >= 0 {
            st.free.truncate(n as usize);
        } else {
            st.free.clear();
            let len = st.generations.len() + (-n) as usize;
            st.generations.resize(len.min(u32::MAX as usize), 0);
        }
        let mut freed = 0;
        for id in released {
            let i = id.index as usize;
            if st.generations.get(i) != Some(&id.generation) || id.generation == u32::MAX {
                continue;
            }
            freed += 1;
            // A slot whose generation would reach u32::MAX is retired: `INVALID` must stay
            // invalid. Four billion reuses of one slot is a leak we accept.
            if id.generation == u32::MAX - 1 {
                st.generations[i] = u32::MAX;
                continue;
            }
            st.generations[i] += 1;
            st.free.push(id.index);
        }
        self.cursor.store(st.free.len() as i64, Ordering::Release);
        freed
    }

    /// The id is current (reserved and flushed, not released).
    #[cfg(test)]
    pub(crate) fn is_current<T>(&self, id: Id<T>) -> bool {
        let st = self.state.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        st.generations.get(id.index as usize) == Some(&id.generation) && id.generation != u32::MAX
    }

    /// Number of slots ever handed out (flushed), live or free.
    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.state.read().unwrap_or_else(std::sync::PoisonError::into_inner).generations.len()
    }
}

/// Values stored by id: a dense side table that checks generations.
pub struct Slots<T, V> {
    items: Vec<Option<(u32, V)>>,
    _kind: PhantomData<fn() -> T>,
}

impl<T, V> Default for Slots<T, V> {
    fn default() -> Self {
        Slots { items: Vec::new(), _kind: PhantomData }
    }
}

impl<T, V: std::fmt::Debug> std::fmt::Debug for Slots<T, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl<T, V> Slots<T, V> {
    /// Stores `value` for `id`, replacing whatever the slot held.
    pub fn insert(&mut self, id: Id<T>, value: V) {
        let i = id.index as usize;
        if self.items.len() <= i {
            self.items.resize_with(i + 1, || None);
        }
        self.items[i] = Some((id.generation, value));
    }
    /// The value for `id`, if it is current.
    pub fn get(&self, id: Id<T>) -> Option<&V> {
        match self.items.get(id.index as usize)? {
            Some((g, v)) if *g == id.generation => Some(v),
            _ => None,
        }
    }
    /// The value for `id`, if it is current.
    pub fn get_mut(&mut self, id: Id<T>) -> Option<&mut V> {
        match self.items.get_mut(id.index as usize)? {
            Some((g, v)) if *g == id.generation => Some(v),
            _ => None,
        }
    }
    /// Takes the value for `id`, if it is current.
    pub fn remove(&mut self, id: Id<T>) -> Option<V> {
        let slot = self.items.get_mut(id.index as usize)?;
        match slot {
            Some((g, _)) if *g == id.generation => slot.take().map(|(_, v)| v),
            _ => None,
        }
    }
    /// By slot index, ignoring generations (for walks over parents stored as indices).
    pub fn at(&self, index: u32) -> Option<&V> {
        self.items.get(index as usize)?.as_ref().map(|(_, v)| v)
    }
    /// By slot index, ignoring generations.
    pub fn at_mut(&mut self, index: u32) -> Option<&mut V> {
        self.items.get_mut(index as usize)?.as_mut().map(|(_, v)| v)
    }
    /// One past the highest slot index ever stored (not the number of live values).
    pub fn len(&self) -> usize {
        self.items.len()
    }
    /// Whether no slot was ever stored.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    /// Live values with their slot indices.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (u32, &mut V)> {
        self.items.iter_mut().enumerate().filter_map(|(i, s)| s.as_mut().map(|(_, v)| (i as u32, v)))
    }
    /// Live values with their ids.
    pub fn iter(&self) -> impl Iterator<Item = (Id<T>, &V)> {
        self.items.iter().enumerate().filter_map(|(i, s)| s.as_ref().map(|(g, v)| (Id::new(i as u32, *g), v)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::Arc;

    struct Thing;

    #[test]
    fn concurrent_reservations_are_unique_and_reuse_freed_slots() {
        let a = Arc::new(Allocator::new());
        let mut live: Vec<Id<Thing>> = Vec::new();
        for round in 0..20u32 {
            // Several threads reserve at once.
            let threads: Vec<_> = (0..8)
                .map(|_| {
                    let a = a.clone();
                    std::thread::spawn(move || (0..500).map(|_| a.reserve::<Thing>()).collect::<Vec<_>>())
                })
                .collect();
            let reserved: Vec<Id<Thing>> = threads.into_iter().flat_map(|t| t.join().unwrap()).collect();
            let unique: HashSet<u32> = reserved.iter().map(|id| id.index()).collect();
            assert_eq!(unique.len(), reserved.len(), "round {round}: an index was handed out twice");
            for id in &live {
                assert!(!unique.contains(&id.index()), "round {round}: a live slot was handed out again");
            }
            // Frame boundary: release every third id (old and new), while another thread keeps
            // reserving; its reservations must survive.
            live.extend(reserved);
            let (gone, kept): (Vec<_>, Vec<_>) = live.iter().copied().enumerate().partition(|(i, _)| i % 3 == round as usize % 3);
            let gone: Vec<Id<Thing>> = gone.into_iter().map(|(_, id)| id).collect();
            let racer = {
                let a = a.clone();
                std::thread::spawn(move || (0..200).map(|_| a.reserve::<Thing>()).collect::<Vec<_>>())
            };
            assert_eq!(a.flush_and_release(&gone), gone.len());
            let raced = racer.join().unwrap();
            a.flush_and_release::<Thing>(&[]);
            assert_eq!(a.flush_and_release(&gone), 0, "double release refused");
            assert!(gone.iter().all(|&id| !a.is_current(id)), "released ids are stale");
            live = kept.into_iter().map(|(_, id)| id).collect();
            assert!(live.iter().all(|&id| a.is_current(id)));
            let all: HashSet<u32> = live.iter().map(|id| id.index()).collect();
            assert!(raced.iter().all(|id| a.is_current(*id) && !all.contains(&id.index())), "a reservation made during the release was lost or doubled");
            live.extend(raced);
        }
        // Freed slots were reused: capacity is far below the 80 000 reservations made.
        assert!(a.capacity() < 40_000, "capacity {}", a.capacity());
        assert!(live.iter().all(|&id| a.is_current(id)));
    }

    #[test]
    fn a_reused_slot_gets_a_new_generation() {
        let a = Allocator::new();
        let first: Id<Thing> = a.reserve();
        a.flush_and_release::<Thing>(&[]);
        a.flush_and_release(&[first]);
        let second: Id<Thing> = a.reserve();
        a.flush_and_release::<Thing>(&[]);
        assert_eq!(first.index(), second.index());
        assert_ne!(first, second);
        assert!(!a.is_current(first) && a.is_current(second));
        let mut slots: Slots<Thing, &str> = Slots::default();
        slots.insert(second, "second");
        assert_eq!(slots.get(first), None, "a stale id reads nothing");
        assert_eq!(slots.get(second), Some(&"second"));
        assert!(!a.is_current(Id::<Thing>::INVALID));
    }
}
