//! Locking that never panics.

use std::sync::{Mutex, MutexGuard, PoisonError};

/// Locks `m`, recovering the guard if another thread panicked while holding it.
///
/// Every critical section in `gpu` is short and leaves its state consistent at each step
/// (a push, a pop, a counter), so a panic elsewhere in the host must not make the device
/// unusable (philosophy §8: errors are values, no panics in core paths).
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}
