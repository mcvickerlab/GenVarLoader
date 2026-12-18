//! Serial execution that never touches rayon's global pool.
//!
//! Rayon's global pool cannot survive a fork: a process forked after it started
//! (a fork-start DataLoader worker) inherits the pool without its threads, so
//! the first job it is handed never runs. Kernels that call rayon
//! unconditionally (genoray's SVAR3 batch reads, seqpro-core's `to_padded_into`)
//! therefore hang there. [`with_parallelism`] runs them on a private one-thread
//! pool when the caller asks for a serial run.

use std::cell::RefCell;
use std::sync::Arc;

use pyo3::exceptions::PyRuntimeError;
use pyo3::PyResult;
use rayon::{ThreadPool, ThreadPoolBuilder};

thread_local! {
    /// This thread's one-thread pool, tagged with the pid that built it.
    static SERIAL_POOL: RefCell<Option<(u32, Arc<ThreadPool>)>> = const { RefCell::new(None) };
}

/// This calling thread's one-thread pool, (re)built when missing or when the
/// process has forked since it was built. A pool inherited across a fork has
/// no thread and is leaked rather than dropped: dropping it would signal a
/// worker that does not exist.
fn serial_pool() -> PyResult<Arc<ThreadPool>> {
    let pid = std::process::id();
    SERIAL_POOL.with(|cell| {
        let mut slot = cell.borrow_mut();
        if let Some((owner, pool)) = slot.as_ref() {
            if *owner == pid {
                return Ok(Arc::clone(pool));
            }
        }
        if let Some((_, stale)) = slot.take() {
            std::mem::forget(stale);
        }
        let pool = ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .map(Arc::new)
            .map_err(|e| PyRuntimeError::new_err(format!("build serial rayon pool: {e}")))?;
        *slot = Some((pid, Arc::clone(&pool)));
        Ok(pool)
    })
}

/// Runs `f`, letting rayon calls inside it use the global pool only when
/// `parallel` is set; otherwise `f` runs on this thread's private one-thread
/// pool, so a serial run never touches the global pool and is safe in a
/// forked child.
pub fn with_parallelism<R: Send>(parallel: bool, f: impl FnOnce() -> R + Send) -> PyResult<R> {
    if parallel {
        return Ok(f());
    }
    Ok(serial_pool()?.install(f))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_runs_on_a_private_one_thread_pool() {
        let n = with_parallelism(false, rayon::current_num_threads).unwrap();
        assert_eq!(n, 1);
        let a = serial_pool().unwrap();
        let b = serial_pool().unwrap();
        assert!(Arc::ptr_eq(&a, &b), "pool is cached per thread");
    }

    #[test]
    fn parallel_runs_inline() {
        assert_eq!(with_parallelism(true, || 7).unwrap(), 7);
    }
}
