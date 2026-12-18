//! Flat per-cell variant records from an SVAR3 store (the `"variants"` output).
//!
//! A cell `k = q * P + p` gets exactly the calls the haplotype path consumes
//! for it ([`query_cells`]: `Overlap::Variant` over `[fetch_start, fetch_end)`,
//! truncated by [`super::reconstruct::walk_keep_len`]), so variant records and
//! reconstructed haplotypes always agree. Records are flattened row-major over
//! cells into CSR buffers.
//!
//! genoray stores no anchor base for a pure deletion (its ALT is empty). The
//! records always carry it: a pure deletion's ALT is `contig_ref[pos]` (`N`
//! past the contig end), as SVAR1 stores it and as [`CellCalls::provide`]
//! substitutes it for haplotypes.

use genoray_core::field::{FieldCategory, StorageDtype};
use genoray_core::field_finalize::ResolvedField;
use genoray_core::svar3::reader::{ContigReader3, ReadError};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use super::reconstruct::{query_cells, CellCalls};

/// ALT of a pure deletion whose anchor lies past the contig end.
const PAST_END_ANCHOR: &[u8] = b"N";

/// numpy dtype name of a stored field dtype; `None` for an unresolved `Auto`.
pub fn numpy_dtype(d: StorageDtype) -> Option<&'static str> {
    Some(match d {
        StorageDtype::Auto => return None,
        StorageDtype::Bool => "bool",
        StorageDtype::I8 => "int8",
        StorageDtype::U8 => "uint8",
        StorageDtype::I16 => "int16",
        StorageDtype::U16 => "uint16",
        StorageDtype::I32 => "int32",
        StorageDtype::U32 => "uint32",
        StorageDtype::F16 => "float16",
        StorageDtype::F32 => "float32",
    })
}

/// `"INFO"` or `"FORMAT"`.
pub fn category_name(c: FieldCategory) -> &'static str {
    match c {
        FieldCategory::Info => "INFO",
        FieldCategory::Format => "FORMAT",
    }
}

/// Indices into `stored` of each requested field name.
///
/// A name is a stored field's bare name when that is unique across INFO and
/// FORMAT, or `INFO/<name>` / `FORMAT/<name>` (genoray's `available_fields`
/// keys). Errors with the message for Python's `ValueError` on an unknown or
/// ambiguous name.
pub fn resolve_fields(stored: &[ResolvedField], names: &[String]) -> Result<Vec<usize>, String> {
    names
        .iter()
        .map(|name| {
            let (cat, bare) = match name.split_once('/') {
                Some(("INFO", b)) => (Some(FieldCategory::Info), b),
                Some(("FORMAT", b)) => (Some(FieldCategory::Format), b),
                _ => (None, name.as_str()),
            };
            let hits: Vec<usize> = stored
                .iter()
                .enumerate()
                .filter(|(_, f)| f.name == bare && cat.is_none_or(|c| f.category == c))
                .map(|(i, _)| i)
                .collect();
            match hits[..] {
                [i] => Ok(i),
                [] => {
                    let avail: Vec<String> =
                        field_keys(stored).iter().map(|k| format!("'{k}'")).collect();
                    Err(format!(
                        "SVAR3 store has no field '{name}'; available: [{}]",
                        avail.join(", ")
                    ))
                }
                _ => Err(format!(
                    "SVAR3 field name '{name}' is both INFO and FORMAT; use 'INFO/{name}' or 'FORMAT/{name}'"
                )),
            }
        })
        .collect()
}

/// genoray's `available_fields` keys: the bare name when unique across INFO
/// and FORMAT, else `INFO/<name>` / `FORMAT/<name>`.
fn field_keys(stored: &[ResolvedField]) -> Vec<String> {
    stored
        .iter()
        .map(|f| {
            if stored.iter().filter(|g| g.name == f.name).count() == 1 {
                f.name.clone()
            } else {
                format!("{}/{}", category_name(f.category), f.name)
            }
        })
        .collect()
}

/// Flat CSR variant records over cells `k = q * P + p`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellVariants {
    /// `n * P + 1`: cell `k`'s records are `[cell_offsets[k], cell_offsets[k + 1])`.
    pub cell_offsets: Vec<i64>,
    pub pos: Vec<i32>,
    pub ilen: Vec<i32>,
    /// Record `i`'s ALT is `alt[alt_offsets[i]..alt_offsets[i + 1]]`; never empty.
    pub alt_offsets: Vec<i64>,
    pub alt: Vec<u8>,
    /// Per requested field: raw little-endian values parallel to `pos`.
    pub fields: Vec<Vec<u8>>,
}

/// Call `i`'s ALT, with a pure deletion's empty ALT replaced by its anchor base.
fn alt_or_anchor<'a>(c: &'a CellCalls, i: usize, contig_ref: &'a [u8]) -> &'a [u8] {
    let alt = &c.alleles[c.allele_offsets[i] as usize..c.allele_offsets[i + 1] as usize];
    if !alt.is_empty() {
        return alt;
    }
    let p = c.pos[i] as usize;
    contig_ref.get(p..p + 1).unwrap_or(PAST_END_ANCHOR)
}

/// ALT length of call `i` in the records: a pure deletion counts its anchor.
fn alt_len(c: &CellCalls, i: usize) -> usize {
    ((c.allele_offsets[i + 1] - c.allele_offsets[i]) as usize).max(1)
}

/// Split `buf` into consecutive disjoint slices of `lens`.
fn carve<T>(mut buf: &mut [T], lens: impl Iterator<Item = usize>) -> Vec<&mut [T]> {
    lens.map(|n| {
        let (head, tail) = std::mem::take(&mut buf).split_at_mut(n);
        buf = tail;
        head
    })
    .collect()
}

/// Query every cell (see [`query_cells`]) and flatten its kept calls.
///
/// `fields` are indices into the reader's `fields()`; `contig_ref` is the
/// contig's reference, for deletion anchors. `reader = None` gives no records.
pub fn cell_variants(
    reader: Option<&ContigReader3>,
    windows: ArrayView2<i32>,
    haps: ArrayView2<u32>,
    fields: &[usize],
    contig_ref: &[u8],
    parallel: bool,
) -> Result<CellVariants, ReadError> {
    let calls = query_cells(reader, windows, haps, fields)?;
    Ok(variants_from_calls(&calls, contig_ref, parallel))
}

/// One cell's span and its output slices: `pos`, `ilen`, `alt`, one per field.
type CellJob<'a> = (
    (usize, usize),
    &'a mut [i32],
    &'a mut [i32],
    &'a mut [u8],
    Vec<&'a mut [u8]>,
);

/// Flatten each cell's kept calls (`calls.spans`) into [`CellVariants`].
pub(crate) fn variants_from_calls(
    c: &CellCalls,
    contig_ref: &[u8],
    parallel: bool,
) -> CellVariants {
    let mut cell_offsets = Vec::with_capacity(c.spans.len() + 1);
    cell_offsets.push(0i64);
    let mut alt_offsets = vec![0i64];
    let mut cell_alt_lens = Vec::with_capacity(c.spans.len());
    for &(lo, n) in &c.spans {
        cell_offsets.push(cell_offsets.last().unwrap() + n as i64);
        let before = *alt_offsets.last().unwrap();
        for i in lo..lo + n {
            alt_offsets.push(alt_offsets.last().unwrap() + alt_len(c, i) as i64);
        }
        cell_alt_lens.push((alt_offsets.last().unwrap() - before) as usize);
    }
    let total = *cell_offsets.last().unwrap() as usize;
    let mut pos = vec![0i32; total];
    let mut ilen = vec![0i32; total];
    let mut alt = vec![0u8; *alt_offsets.last().unwrap() as usize];
    let mut fields: Vec<Vec<u8>> = c
        .fields
        .iter()
        .map(|(sz, _)| vec![0u8; total * sz])
        .collect();

    let n_kept = || c.spans.iter().map(|&(_, n)| n);
    // Per field, its per-cell output slices; transposed to per-cell below.
    let mut field_chunks: Vec<std::vec::IntoIter<&mut [u8]>> = fields
        .iter_mut()
        .zip(&c.fields)
        .map(|(buf, &(sz, _))| carve(buf, n_kept().map(|n| n * sz)).into_iter())
        .collect();
    let jobs: Vec<_> = c
        .spans
        .iter()
        .zip(carve(&mut pos, n_kept()))
        .zip(carve(&mut ilen, n_kept()))
        .zip(carve(&mut alt, cell_alt_lens.into_iter()))
        .map(|(((&span, pos), ilen), alt)| {
            let f: Vec<&mut [u8]> = field_chunks
                .iter_mut()
                .map(|it| it.next().unwrap())
                .collect();
            (span, pos, ilen, alt, f)
        })
        .collect();

    let do_cell = |((lo, n), pos, ilen, alt, f): CellJob| {
        pos.copy_from_slice(&c.pos[lo..lo + n]);
        ilen.copy_from_slice(&c.ilen[lo..lo + n]);
        let mut at = 0;
        for i in lo..lo + n {
            let a = alt_or_anchor(c, i, contig_ref);
            alt[at..at + a.len()].copy_from_slice(a);
            at += a.len();
        }
        for (out, (sz, vals)) in f.into_iter().zip(&c.fields) {
            out.copy_from_slice(&vals[lo * sz..(lo + n) * sz]);
        }
    };
    if parallel {
        jobs.into_par_iter().for_each(do_cell);
    } else {
        jobs.into_iter().for_each(do_cell);
    }

    CellVariants {
        cell_offsets,
        pos,
        ilen,
        alt_offsets,
        alt,
        fields,
    }
}

/// Per-cell record sizes, without building the records.
pub struct CellVariantSizes {
    /// `(n, P)` records per cell.
    pub n_calls: Array2<i64>,
    /// `(n, P)` summed reference spans, `1 + max(-ilen, 0)` per record.
    pub ref_span: Array2<i64>,
    /// `(n, P)` summed ALT bytes (a pure deletion's anchor counts as 1).
    pub alt_bytes: Array2<i64>,
}

/// Query every cell (see [`query_cells`]) and size its records; agrees with
/// [`cell_variants`] on the same inputs.
pub fn cell_variant_sizes(
    reader: Option<&ContigReader3>,
    windows: ArrayView2<i32>,
    haps: ArrayView2<u32>,
    parallel: bool,
) -> Result<CellVariantSizes, ReadError> {
    let calls = query_cells(reader, windows, haps, &[])?;
    Ok(sizes_from_calls(&calls, haps.dim(), parallel))
}

/// Size each cell's kept calls; `dim` is `(n, P)`.
pub(crate) fn sizes_from_calls(
    c: &CellCalls,
    dim: (usize, usize),
    parallel: bool,
) -> CellVariantSizes {
    let per_cell = |&(lo, n): &(usize, usize)| -> (i64, i64, i64) {
        let span: i64 = c.ilen[lo..lo + n]
            .iter()
            .map(|&l| 1 + (-l as i64).max(0))
            .sum();
        let ab: i64 = (lo..lo + n).map(|i| alt_len(c, i) as i64).sum();
        (n as i64, span, ab)
    };
    let sizes: Vec<(i64, i64, i64)> = if parallel {
        c.spans.par_iter().map(per_cell).collect()
    } else {
        c.spans.iter().map(per_cell).collect()
    };
    let col = |f: fn(&(i64, i64, i64)) -> i64| {
        Array2::from_shape_vec(dim, sizes.iter().map(f).collect()).expect("one size per cell")
    };
    CellVariantSizes {
        n_calls: col(|s| s.0),
        ref_span: col(|s| s.1),
        alt_bytes: col(|s| s.2),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two cells over contig "ACGTACGTAC": cell 0 keeps 2 of its 3 calls
    /// (SNP at 1, pure DEL at 4), cell 1 keeps its INS at 6 and a pure DEL
    /// anchored past the contig end. One 2-byte field.
    fn calls() -> CellCalls {
        CellCalls {
            pos: vec![1, 4, 8, 6, 12],
            ilen: vec![0, -2, 0, 2, -3],
            allele_offsets: vec![0, 1, 1, 2, 5, 5],
            alleles: b"TGAGG".to_vec(),
            fields: vec![(2, (0u8..10).collect())],
            spans: vec![(0, 2), (3, 2)],
        }
    }

    #[test]
    fn deletion_alt_is_anchor_base() {
        let v = variants_from_calls(&calls(), b"ACGTACGTAC", false);
        assert_eq!(v.cell_offsets, vec![0, 2, 4]);
        assert_eq!(v.pos, vec![1, 4, 6, 12]);
        assert_eq!(v.ilen, vec![0, -2, 2, -3]);
        // "T", anchor ref[4] = "A", "AGG", past-end anchor "N".
        assert_eq!(v.alt_offsets, vec![0, 1, 2, 5, 6]);
        assert_eq!(v.alt, b"TAAGGN");
        // Field bytes of kept calls 0, 1, 3, 4 (2 bytes each).
        assert_eq!(v.fields, vec![vec![0, 1, 2, 3, 6, 7, 8, 9]]);
        assert_eq!(variants_from_calls(&calls(), b"ACGTACGTAC", true), v);
    }

    #[test]
    fn sizes_agree_with_variants() {
        let c = calls();
        let v = variants_from_calls(&c, b"ACGTACGTAC", false);
        for parallel in [false, true] {
            let s = sizes_from_calls(&c, (1, 2), parallel);
            assert_eq!(s.n_calls.as_slice().unwrap(), &[2, 2]);
            // 1 + (1 + 2) and (1 + 0) + (1 + 3).
            assert_eq!(s.ref_span.as_slice().unwrap(), &[4, 5]);
            let ab: Vec<i64> = [0usize, 2, 4]
                .windows(2)
                .map(|w| v.alt_offsets[w[1]] - v.alt_offsets[w[0]])
                .collect();
            assert_eq!(s.alt_bytes.as_slice().unwrap(), &ab[..]);
        }
    }

    fn field(name: &str, category: FieldCategory) -> ResolvedField {
        ResolvedField {
            name: name.into(),
            category,
            dtype: StorageDtype::F32,
            default: None,
        }
    }

    #[test]
    fn resolve_fields_by_bare_and_qualified_name() {
        let stored = [
            field("AF", FieldCategory::Info),
            field("DS", FieldCategory::Format),
            field("DP", FieldCategory::Info),
            field("DP", FieldCategory::Format),
        ];
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            resolve_fields(&stored, &names(&["DS", "AF"])),
            Ok(vec![1, 0])
        );
        assert_eq!(
            resolve_fields(&stored, &names(&["FORMAT/DP", "INFO/DP"])),
            Ok(vec![3, 2])
        );
        let err = resolve_fields(&stored, &names(&["XX"])).unwrap_err();
        assert_eq!(
            err,
            "SVAR3 store has no field 'XX'; available: ['AF', 'DS', 'INFO/DP', 'FORMAT/DP']"
        );
        assert!(resolve_fields(&stored, &names(&["DP"]))
            .unwrap_err()
            .contains("INFO/DP"));
    }
}
