//! Memory accounting per pool, with optional budgets.
//!
//! Sizes are what we asked for (buffer sizes; texel bytes summed over mips and layers), not the
//! driver's real allocations, which add alignment and metadata. They are good for budgets and
//! trends, not for matching an OS memory tool byte for byte.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use crate::error::{Error, Result};

/// A named memory pool. Use the constants or your own `&'static str`. Pools are created on
/// first use; the name is the identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MemoryPool(
    /// The pool's name, as it appears in `MemoryReport` and `Error::OverBudget`.
    pub &'static str,
);

impl MemoryPool {
    /// General GPU buffers (vertex, index, storage, uniform, `Pool`s).
    pub const BUFFERS: MemoryPool = MemoryPool("buffers");
    /// Textures that are not render targets.
    pub const TEXTURES: MemoryPool = MemoryPool("textures");
    /// Render targets and depth buffers.
    pub const TARGETS: MemoryPool = MemoryPool("targets");
    /// Staging and readback buffers.
    pub const STAGING: MemoryPool = MemoryPool("staging");
    /// Reserved for `gpu`'s own objects (table placeholders, the table-lengths buffer, timer
    /// buffers). Not used yet: those are not counted anywhere (README, known gaps).
    pub const INTERNAL: MemoryPool = MemoryPool("internal");
}

/// One pool's accounting. Bytes are what was requested (buffer sizes; texel bytes summed over
/// mips and layers), not the driver's real allocations, which add alignment and metadata.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PoolUsage {
    /// Bytes currently held by live objects.
    pub bytes: u64,
    /// Highest `bytes` ever reached. Never reset.
    pub peak: u64,
    /// Live objects counted in the pool.
    pub count: u32,
    /// Budget in bytes, if one is set (`Device::set_budget`).
    pub budget: Option<u64>,
}

/// A snapshot of every pool's usage (`Device::memory_report`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MemoryReport {
    /// Every pool that was ever allocated in or given a budget, sorted by name.
    pub pools: Vec<(&'static str, PoolUsage)>,
    /// Sum of `bytes` over all pools.
    pub total_bytes: u64,
}

impl MemoryReport {
    /// Usage of one pool (zero if nothing was ever allocated in it).
    pub fn pool(&self, pool: MemoryPool) -> PoolUsage {
        self.pools.iter().find(|(name, _)| *name == pool.0).map(|(_, u)| u.clone()).unwrap_or_default()
    }
}

#[derive(Default)]
pub(crate) struct MemoryTracker {
    pools: BTreeMap<&'static str, PoolUsage>,
}

pub(crate) type SharedTracker = Arc<Mutex<MemoryTracker>>;

impl MemoryTracker {
    pub(crate) fn set_budget(&mut self, pool: MemoryPool, budget: Option<u64>) {
        self.pools.entry(pool.0).or_default().budget = budget;
    }

    pub(crate) fn report(&self) -> MemoryReport {
        let pools: Vec<_> = self.pools.iter().map(|(k, v)| (*k, v.clone())).collect();
        let total_bytes = pools.iter().map(|(_, p)| p.bytes).sum();
        MemoryReport { pools, total_bytes }
    }
}

/// Reserves `bytes` in `pool`, failing if a budget would be exceeded. The lease returns the
/// bytes when dropped.
pub(crate) fn reserve(tracker: &SharedTracker, pool: MemoryPool, bytes: u64) -> Result<MemoryLease> {
    let mut t = crate::sync::lock(tracker);
    let usage = t.pools.entry(pool.0).or_default();
    if let Some(budget) = usage.budget
        && usage.bytes + bytes > budget {
            return Err(Error::OverBudget { pool: pool.0, requested: bytes, used: usage.bytes, budget });
        }
    usage.bytes += bytes;
    usage.peak = usage.peak.max(usage.bytes);
    usage.count += 1;
    Ok(MemoryLease { tracker: tracker.clone(), pool, bytes })
}

pub(crate) struct MemoryLease {
    tracker: SharedTracker,
    pool: MemoryPool,
    bytes: u64,
}

impl Drop for MemoryLease {
    fn drop(&mut self) {
        let mut t = crate::sync::lock(&self.tracker);
        if let Some(u) = t.pools.get_mut(self.pool.0) {
            u.bytes -= self.bytes;
            u.count -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leases_count_and_release() {
        let t: SharedTracker = Default::default();
        let a = reserve(&t, MemoryPool::BUFFERS, 100).unwrap();
        let b = reserve(&t, MemoryPool::BUFFERS, 50).unwrap();
        assert_eq!(t.lock().unwrap().report().total_bytes, 150);
        drop(a);
        let r = t.lock().unwrap().report();
        assert_eq!(r.pools[0].1.bytes, 50);
        assert_eq!(r.pools[0].1.peak, 150);
        assert_eq!(r.pools[0].1.count, 1);
        drop(b);
        assert_eq!(t.lock().unwrap().report().total_bytes, 0);
    }

    #[test]
    fn budgets_refuse_and_leave_usage_unchanged() {
        let t: SharedTracker = Default::default();
        t.lock().unwrap().set_budget(MemoryPool::TEXTURES, Some(100));
        let _a = reserve(&t, MemoryPool::TEXTURES, 80).unwrap();
        let err = reserve(&t, MemoryPool::TEXTURES, 30).err().unwrap();
        assert_eq!(err, Error::OverBudget { pool: "textures", requested: 30, used: 80, budget: 100 });
        assert_eq!(t.lock().unwrap().report().total_bytes, 80);
    }
}
