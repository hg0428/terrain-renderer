//! Services the host lends the renderer ([decision 0005 §8](../../docs/decisions/0005-core-api.md)).
//!
//! The renderer is a library: the host owns the threads, files and memory policy, and lends
//! them through these traits. Each has a default that needs nothing from the host:
//! - [`Jobs`]: [`InlineJobs`] runs work on the calling thread; [`ThreadJobs`] is a dedicated
//!   rayon pool for hosts that have none of their own.
//! - [`Io`]: [`StdIo`] reads files with `std::fs`.
//! - [`MemoryBudget`]: [`NoBudgets`] sets none.
//!
//! A game with its own job system implements [`Jobs`] over it, so renderer work shares its
//! threads instead of competing with them.
//!
//! ```
//! use host::{HostServices, Jobs};
//! use std::sync::atomic::{AtomicU32, Ordering};
//!
//! let host = HostServices::inline();
//! let sum = AtomicU32::new(0);
//! host.jobs.parallel_for(10, &|i| { sum.fetch_add(i as u32, Ordering::Relaxed); });
//! assert_eq!(sum.into_inner(), 45);
//! ```

#![warn(missing_docs)]

use std::path::Path;
use std::sync::Arc;

/// Runs work on the host's threads.
pub trait Jobs: Send + Sync {
    /// Calls `f(i)` for every `i` in `0..count`, possibly in parallel, and returns when all
    /// calls have returned. For frame work: the caller blocks, so `f` may borrow.
    fn parallel_for(&self, count: usize, f: &(dyn Fn(usize) + Sync));

    /// Runs `task` some time later, on any thread. For asynchronous work such as providers. A
    /// host without background threads may run it before returning. A task that panics is
    /// logged and dropped; it must not bring the host down.
    fn spawn(&self, task: Box<dyn FnOnce() + Send>);

    /// How many calls of `parallel_for` can usefully run at once (1 for inline).
    fn parallelism(&self) -> usize;
}

/// Reads data for the renderer (cooked assets, caches).
pub trait Io: Send + Sync {
    /// Reads all of `path` and passes the bytes to `done`, now or later, on any thread.
    fn read(&self, path: &Path, done: Box<dyn FnOnce(std::io::Result<Vec<u8>>) + Send>);
}

/// Budgets the host sets for the renderer's memory, by pool name (`gpu::MemoryPool` names for
/// GPU memory, such as `"textures"`; the renderer's own names for CPU memory).
pub trait MemoryBudget: Send + Sync {
    /// The budget for `pool` in bytes, or `None` for no limit.
    fn budget(&self, pool: &str) -> Option<u64>;
}

/// The services, as shared trait objects. Cheap to clone.
#[derive(Clone)]
pub struct HostServices {
    /// Threads for frame work and asynchronous tasks.
    pub jobs: Arc<dyn Jobs>,
    /// File access.
    pub io: Arc<dyn Io>,
    /// Memory budgets.
    pub memory: Arc<dyn MemoryBudget>,
}

impl std::fmt::Debug for HostServices {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostServices").field("parallelism", &self.jobs.parallelism()).finish_non_exhaustive()
    }
}

impl HostServices {
    /// Everything on the calling thread, files through `std::fs`, no budgets. Deterministic and
    /// thread-free: the right default for tests and tools.
    pub fn inline() -> Self {
        HostServices { jobs: Arc::new(InlineJobs), io: Arc::new(StdIo), memory: Arc::new(NoBudgets) }
    }

    /// For hosts without a job system: a [`ThreadJobs`] pool sized to the machine, `std::fs`,
    /// no budgets. Fails only if the operating system refuses to create threads.
    pub fn desktop() -> std::io::Result<Self> {
        Ok(HostServices { jobs: Arc::new(ThreadJobs::new(ThreadJobs::default_threads())?), io: Arc::new(StdIo), memory: Arc::new(NoBudgets) })
    }
}

/// Runs everything on the calling thread, in order.
#[derive(Clone, Copy, Debug, Default)]
pub struct InlineJobs;

impl Jobs for InlineJobs {
    fn parallel_for(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        (0..count).for_each(f);
    }
    fn spawn(&self, task: Box<dyn FnOnce() + Send>) {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(task)).is_err() {
            log::error!("a spawned render job panicked");
        }
    }
    fn parallelism(&self) -> usize {
        1
    }
}

/// Reads files with `std::fs`, synchronously, then calls `done`.
#[derive(Clone, Copy, Debug, Default)]
pub struct StdIo;

impl Io for StdIo {
    fn read(&self, path: &Path, done: Box<dyn FnOnce(std::io::Result<Vec<u8>>) + Send>) {
        done(std::fs::read(path));
    }
}

/// No budgets.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoBudgets;

impl MemoryBudget for NoBudgets {
    fn budget(&self, _pool: &str) -> Option<u64> {
        None
    }
}

/// Fixed budgets by pool name.
#[derive(Clone, Debug, Default)]
pub struct FixedBudgets(pub Vec<(String, u64)>);

impl MemoryBudget for FixedBudgets {
    fn budget(&self, pool: &str) -> Option<u64> {
        self.0.iter().find(|(p, _)| p == pool).map(|(_, b)| *b)
    }
}

/// A thread pool for hosts that have no job system of their own: a dedicated rayon pool (not
/// rayon's global one, so several renderers, or a host that uses rayon itself, don't share
/// it by accident). Threads are created once, with the pool.
pub struct ThreadJobs {
    pool: rayon::ThreadPool,
}

impl std::fmt::Debug for ThreadJobs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThreadJobs").field("threads", &self.pool.current_num_threads()).finish()
    }
}

impl ThreadJobs {
    /// The machine's available parallelism, at least 1.
    pub fn default_threads() -> usize {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    }

    /// A pool of `threads` worker threads (at least 1), named `render-jobs-N`. Fails only if the
    /// operating system refuses to create threads.
    pub fn new(threads: usize) -> std::io::Result<Self> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .thread_name(|i| format!("render-jobs-{i}"))
            // rayon aborts the process when a spawned task panics unless a handler is set. A
            // failing background task (a provider) must not take the game down: log it.
            .panic_handler(|payload| {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let msg = payload.downcast_ref::<&str>().copied().or_else(|| payload.downcast_ref::<String>().map(String::as_str)).unwrap_or("(non-string panic)");
                    log::error!("a spawned render job panicked: {msg}");
                }));
            })
            .build()
            .map_err(std::io::Error::other)?;
        Ok(ThreadJobs { pool })
    }
}

impl Jobs for ThreadJobs {
    fn parallel_for(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        use rayon::prelude::*;
        if count <= 1 {
            (0..count).for_each(f);
            return;
        }
        self.pool.install(|| (0..count).into_par_iter().for_each(f));
    }

    fn spawn(&self, task: Box<dyn FnOnce() + Send>) {
        self.pool.spawn(task);
    }

    fn parallelism(&self) -> usize {
        self.pool.current_num_threads()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn parallel_for_runs_every_index_once_and_may_borrow() {
        let local = vec![1usize; 10_000];
        for jobs in [&InlineJobs as &dyn Jobs, &ThreadJobs::new(4).unwrap()] {
            let hits: Vec<AtomicUsize> = (0..local.len()).map(|_| AtomicUsize::new(0)).collect();
            jobs.parallel_for(local.len(), &|i| {
                hits[i].fetch_add(local[i], Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
            jobs.parallel_for(0, &|_| panic!("no indices"));
        }
    }

    #[test]
    fn spawned_tasks_run() {
        let jobs = ThreadJobs::new(2).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        for i in 0..8 {
            let tx = tx.clone();
            jobs.spawn(Box::new(move || tx.send(i).unwrap()));
        }
        let mut got: Vec<i32> = (0..8).map(|_| rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap()).collect();
        got.sort();
        assert_eq!(got, (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn a_panicking_spawned_task_is_contained() {
        for jobs in [&InlineJobs as &dyn Jobs, &ThreadJobs::new(2).unwrap()] {
            let (tx, rx) = std::sync::mpsc::channel();
            jobs.spawn(Box::new(|| panic!("deliberate test panic")));
            jobs.spawn(Box::new(move || tx.send(42).unwrap()));
            assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap(), 42, "the pool still works");
        }
    }

    #[test]
    fn parallel_for_passes_a_panic_to_the_caller() {
        let jobs = ThreadJobs::new(2).unwrap();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| jobs.parallel_for(100, &|i| assert!(i != 50, "deliberate"))));
        assert!(r.is_err());
        let n = std::sync::atomic::AtomicUsize::new(0);
        jobs.parallel_for(10, &|_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.into_inner(), 10, "usable afterwards");
    }

    #[test]
    fn fixed_budgets_look_up_by_pool() {
        let b = FixedBudgets(vec![("textures".into(), 1 << 30)]);
        assert_eq!(b.budget("textures"), Some(1 << 30));
        assert_eq!(b.budget("buffers"), None);
        assert_eq!(NoBudgets.budget("textures"), None);
    }
}
