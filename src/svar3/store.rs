use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use genoray_core::svar3::cold::ChunkCache;
use genoray_core::svar3::meta::Meta3;
use genoray_core::svar3::reader::{ContigReader3, OpenOptions3};
use pyo3::exceptions::{PyIOError, PyKeyError};
use pyo3::prelude::*;

/// `(name, "INFO" | "FORMAT", numpy dtype name, default)` of a stored field.
type FieldInfo = (String, String, String, Option<f64>);

/// Decoded-chunk cache budget for cold (compressed) stores, shared by every
/// contig of one store. genoray's per-reader default; hot chunks are mmapped
/// and never cached, so hot stores never fill it.
const CHUNK_CACHE_BYTES: u64 = 512 << 20;

/// Handle onto a genoray SVAR3 store. Loads `Meta3` once and opens one
/// `ContigReader3` per requested contig on first use (`OnceLock`, so readers are
/// shared across threads without locking after initialization).
#[pyclass]
pub struct Svar3Store {
    store_path: PathBuf,
    meta: Meta3,
    readers: HashMap<String, OnceLock<Result<ContigReader3, String>>>,
    /// One cold-chunk cache for the whole store, so its budget is store-wide
    /// rather than per contig.
    chunk_cache: Arc<ChunkCache>,
}

impl Svar3Store {
    /// Returns the reader for `contig`, opening it on first use. Raises
    /// `KeyError` for a contig not given at construction.
    pub fn reader(&self, contig: &str) -> PyResult<&ContigReader3> {
        let cell = self
            .readers
            .get(contig)
            .ok_or_else(|| PyKeyError::new_err(contig.to_string()))?;
        cell.get_or_init(|| {
            let opts = OpenOptions3 {
                cache: Arc::clone(&self.chunk_cache),
                ..OpenOptions3::default()
            };
            ContigReader3::open_with(&self.store_path, contig, &self.meta, opts)
                .map_err(|e| format!("open contig {contig}: {e}"))
        })
        .as_ref()
        .map_err(|e| PyIOError::new_err(e.clone()))
    }

    /// Returns the loaded store metadata.
    pub fn meta(&self) -> &Meta3 {
        &self.meta
    }
}

#[pymethods]
impl Svar3Store {
    /// Loads metadata from `store_path`; readers for `contigs` (default: every
    /// store contig) open lazily.
    #[new]
    #[pyo3(signature = (store_path, contigs=None))]
    fn new(store_path: &str, contigs: Option<Vec<String>>) -> PyResult<Self> {
        let path = PathBuf::from(store_path);
        let meta = Meta3::load(&path)
            .map_err(|e| PyIOError::new_err(format!("load SVAR3 meta {store_path}: {e}")))?;
        let contigs = contigs.unwrap_or_else(|| meta.contigs.clone());
        let readers = contigs.into_iter().map(|c| (c, OnceLock::new())).collect();
        Ok(Self {
            store_path: path,
            meta,
            readers,
            chunk_cache: Arc::new(ChunkCache::new(CHUNK_CACHE_BYTES)),
        })
    }

    /// Returns sample names in store order.
    fn samples(&self) -> Vec<String> {
        self.meta.samples.clone()
    }

    /// Returns the store ploidy.
    fn ploidy(&self) -> u32 {
        self.meta.ploidy
    }

    /// Returns the store's contig names (`meta.contigs`), in conversion order.
    fn store_contigs(&self) -> Vec<String> {
        self.meta.contigs.clone()
    }

    /// Returns the sorted contigs this handle was opened for.
    fn contigs(&self) -> Vec<String> {
        let mut v: Vec<String> = self.readers.keys().cloned().collect();
        v.sort();
        v
    }

    /// Returns the store's `meta.format_minor` (the writer's format revision).
    /// Diagnostic only.
    fn format_minor(&self) -> u32 {
        self.meta.format_minor
    }

    /// Returns the store's `meta.features` as `(required, optional)` names.
    /// Diagnostic only.
    fn features(&self) -> (Vec<String>, Vec<String>) {
        (
            self.meta.features.required.clone(),
            self.meta.features.optional.clone(),
        )
    }

    /// Returns the stored INFO/FORMAT fields as `(name, "INFO" | "FORMAT",
    /// numpy dtype name, default)`, in the store's (and reader's) field order.
    /// Raises `ValueError` for a field whose dtype was never resolved.
    fn fields(&self) -> PyResult<Vec<FieldInfo>> {
        use super::variants::{category_name, numpy_dtype};
        self.meta
            .fields
            .iter()
            .map(|f| {
                let dtype = numpy_dtype(f.dtype).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "SVAR3 field {} has an unresolved dtype",
                        f.name
                    ))
                })?;
                Ok((
                    f.name.clone(),
                    category_name(f.category).to_string(),
                    dtype.to_string(),
                    f.default,
                ))
            })
            .collect()
    }

    /// Returns the number of site ids on `contig` (the count `query_batch_ids` uses).
    fn n_sites(&self, contig: &str) -> PyResult<u64> {
        self.reader(contig)?
            .n_site_ids()
            .map_err(|e| PyIOError::new_err(format!("n_sites {contig}: {e}")))
    }
}
