use numpy::{PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Copy each ragged row into a pre-filled (n_rows, out_len) uint8 buffer via
/// the shared seqpro-core kernel. Mirrors seqpro's `_ragged_to_padded`.
///
/// The kernel always uses rayon; with `parallel=False` it runs on a private
/// one-thread pool instead of the global one (see `crate::pool`), which is
/// what a forked DataLoader worker needs.
#[pyfunction]
#[pyo3(signature = (data, offsets, out, itemsize, out_len, parallel=true))]
pub fn ragged_to_padded(
    data: PyReadonlyArray1<u8>,
    offsets: PyReadonlyArray1<i64>,
    mut out: PyReadwriteArray1<u8>,
    itemsize: usize,
    out_len: usize,
    parallel: bool,
) -> PyResult<()> {
    let data = data.as_slice()?;
    let offsets = offsets.as_slice()?;
    let out = out
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("out must be contiguous"))?;
    crate::pool::with_parallelism(parallel, || {
        seqpro_core::Ragged::new(offsets, data, itemsize).to_padded_into(out, itemsize, out_len)
    })?
    .map_err(PyValueError::new_err)
}

/// In-place masked reverse-complement of the `mask`-selected rows of a flat
/// uint8 buffer via the shared seqpro-core kernel. Mirrors seqpro's
/// `_ragged_reverse_complement`; `parallel` as in [`ragged_to_padded`].
#[pyfunction]
#[pyo3(signature = (data, offsets, comp_lut, mask, parallel=true))]
pub fn ragged_reverse_complement(
    mut data: PyReadwriteArray1<u8>,
    offsets: PyReadonlyArray1<i64>,
    comp_lut: PyReadonlyArray1<u8>,
    mask: PyReadonlyArray1<bool>,
    parallel: bool,
) -> PyResult<()> {
    let data = data
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("data must be contiguous"))?;
    let offsets = offsets.as_slice()?;
    let comp_lut = comp_lut.as_slice()?;
    let mask = mask.as_slice()?;
    crate::pool::with_parallelism(parallel, || {
        seqpro_core::ragged::reverse_complement_inplace(data, offsets, comp_lut, mask)
    })?
    .map_err(PyValueError::new_err)
}
