pub mod extend;
pub mod reconstruct;
pub mod store;

use pyo3::exceptions::PyRuntimeError;
use pyo3::PyResult;

/// Runs `f`, letting genoray's batch reads inside it use rayon's global pool
/// only when `parallel` is set.
///
/// genoray's `ContigReader3` batch reads (`region_ilen_batch`,
/// `query_batch_overlap`) always fan out over rayon's global pool, whatever
/// the caller's `parallel` flag. That pool cannot survive a fork: a process
/// forked after it started (a DataLoader worker) inherits the pool without
/// its threads, so the first job it is handed never runs. When `parallel` is
/// false, `f` runs on a fresh one-thread pool instead, so serial reads never
/// touch the global pool and are safe in forked children.
pub fn with_parallelism<R: Send>(parallel: bool, f: impl FnOnce() -> R + Send) -> PyResult<R> {
    if parallel {
        return Ok(f());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .map(|pool| pool.install(f))
        .map_err(|e| PyRuntimeError::new_err(format!("build serial SVAR3 read pool: {e}")))
}
