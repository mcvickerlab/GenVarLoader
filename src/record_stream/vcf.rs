//! `VcfWindowFiller` — decode one VCF window into a `DecodedWindow` (issue #276 task 4).
//!
//! Drives genoray's `VcfRecordSource -> ChunkAssembler` pipeline for a single job's
//! region set on one contig, then runs the Task 2 transpose (`fill_decoded_window`).
//! VCF and PGEN (Task 10) differ ONLY in this filler; `engine.rs`'s `RecordBackend`
//! is source-agnostic (see that module's `WindowFiller` trait).
//!
//! ## Normalization config (parity with `gvl.write`'s VCF path)
//!
//! `gvl.write` reads VCF genotypes through genoray's *Python* `VCF` class
//! (`python/genvarloader/_dataset/_write.py::_write_from_vcf` ->
//! `_vcf_region_chunks` -> `VCF.chunk` / `VCF._chunk_ranges_with_length`,
//! `.pixi/envs/dev/lib/python3.10/site-packages/genoray/_vcf.py`), a thin
//! `cyvcf2` wrapper whose `__init__` (`_vcf.py:188`) takes no reference/FASTA
//! parameter at all. `gvl.write` constructs it as plain `VCF(variants)`
//! (`_write.py:228`) — no left-alignment or REF/FASTA check happens at read
//! time; users are expected to pre-normalize upstream with
//! `bcftools norm -f ref --normalize --ref-from-fa` (`docs/format.md`,
//! `docs/write.md`). This filler matches that: **`fasta_path: None`** by
//! default (a real path may be threaded through later, e.g. if Task 5/6 wants
//! to opt into read-time left-alignment for un-normalized inputs — that would
//! be a deliberate deviation from today's write-path parity, not the default).
//! `ChunkAssembler::new`'s `has_reference` gate (`genoray_core::chunk_assembler
//! ::decompose_raw_record`) skips BOTH `left_align` and `apply_check_ref` when
//! `fasta_path` is `None`, so `check_ref` is inert in the default config; a
//! value is still required by the signature, so `CheckRef::Exclude` is passed
//! (the more permissive of the two — matches `bcftools norm --check-ref x`,
//! the exclude-not-abort convention `docs/write.md` points users toward).
//!
//! **`OverlapMode::Variant`** (extent-overlap, no POS filter) matches htslib's
//! standard tabix/CSI region-fetch semantics that cyvcf2's
//! `vcf(f"{c}:{s}-{e}")` region query uses under the hood: a deletion whose
//! POS is upstream of the query start but whose extent reaches into it is
//! still returned. This is also exactly what `engine.rs`'s
//! `RecordBackend::generate` doc comment requires — a spanning upstream DEL
//! must be present in the decoded table for the kernel to clip it per-row.
//!
//! No FORMAT fields are ever requested. INFO fields are requested only when
//! `want_af` is set at construction (Wave B PR-B2, #319): the single `AF`
//! `FieldSpec` (`Info`/`Float`/`F32`), staged by genoray into
//! `DenseChunk.info_staged[0]` and copied into `DecodedWindow.afs` by
//! `fill_decoded_window`. Otherwise `fields: Vec::new()` — haplotype
//! reconstruction only needs POS/ILEN/ALT/GT, so no-filter jobs pay no
//! INFO-decode cost.
//!
//! ## Single-chunk invariant
//!
//! A window's variant count is bounded (region size x local variant density),
//! so `chunk_size` is sized generously (`DEFAULT_CHUNK_SIZE`) to make one
//! `read_next_chunk` call cover the whole window; `fill` asserts this by
//! checking a second call drains to `None` with no variants, and returns an
//! error (not a silent truncation) if it doesn't. This lets `fill` skip the
//! `concat_dense`-across-chunks machinery the sketch anticipated.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::ensure;

use genoray_core::chunk_assembler::ChunkAssembler;
use genoray_core::error::ConversionError;
use genoray_core::field::{FieldCategory, FieldSpec, HtslibType, StorageDtype};
use genoray_core::normalize::CheckRef;
use genoray_core::record_source::{RawRecord, RecordSource};
use genoray_core::svar2_view::OverlapMode;
use genoray_core::types::{BitGrid3, DenseChunk};
use genoray_core::vcf_reader::VcfRecordSource;

use crate::record_stream::engine::{ContigRef, RecordJob, WindowFiller};
use crate::record_stream::{fill_decoded_window, DecodedWindow};

/// Upper bound on a single window's variant count. See the module doc's
/// "Single-chunk invariant" section.
const DEFAULT_CHUNK_SIZE: usize = 1 << 20;

/// Process-wide count of O(k×n_header) sample-NAME resolutions
/// (`VcfRecordSource::resolve_sample_indices` calls) `VcfWindowFiller` performs.
/// `new` calls this exactly once per filler (at construction); `fill` must NEVER
/// bump it — `fill` reuses the indices resolved at construction time via
/// `VcfRecordSource::with_sample_indices`, which is window-independent. This is
/// the perf gate for issue #276 task 6 phase C (was: one name-resolution walk
/// per window, `74.6%` of VCF producer time by profiling).
static VCF_SAMPLE_RESOLUTIONS: AtomicUsize = AtomicUsize::new(0);

pub fn vcf_sample_resolutions() -> usize {
    VCF_SAMPLE_RESOLUTIONS.load(Ordering::Relaxed)
}
pub fn vcf_sample_resolutions_reset() {
    VCF_SAMPLE_RESOLUTIONS.store(0, Ordering::Relaxed);
}

/// Decodes one VCF window via genoray's record-stream pipeline. Holds only a
/// path/strings/config (no file handles), so it is trivially `Send + Sync` —
/// `fill` opens a fresh `VcfRecordSource` per call.
/// One contig's records in file order: just enough to turn "the k-th record this
/// window yields" back into its ordinal within the contig (issue #305).
///
/// genoray leaves `RawRecord::global_idx = -1` for VCF and its `VcfRecordSource` has
/// no per-contig variant index, so `VcfWindowFiller` builds this itself, lazily and
/// once per contig, by streaming the whole contig through a sample-less
/// `VcfRecordSource` (no genotype decode). Records are position-sorted within a
/// contig (an indexed VCF/BCF requires it), so a window record is located by binary
/// search on `pos` plus an exact `(REF, ALTs)` match among the records sharing that
/// POS -- robust to same-POS records, which a bare position search is not.
struct ContigRecords {
    pos: Vec<u32>,
    /// FNV-1a over `(REF, ALT...)`, parallel to `pos`.
    key: Vec<u64>,
}

fn record_key(reference: &[u8], alts: &[Vec<u8>]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |b: u8| {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    };
    reference.iter().for_each(|&b| eat(b));
    for a in alts {
        eat(b','); // separator so (AB, C) != (A, BC)
        a.iter().for_each(|&b| eat(b));
    }
    h
}

impl ContigRecords {
    /// Stream every record of `contig` once.
    fn scan(vcf_path: &str, contig: &str, ploidy: usize) -> anyhow::Result<Self> {
        let mut src = VcfRecordSource::with_sample_indices(
            vcf_path,
            contig,
            Vec::new(),
            1,
            ploidy,
            &[],
            vec![(0, i32::MAX as u32)],
            OverlapMode::Variant,
        )?;
        let (mut pos, mut key) = (Vec::new(), Vec::new());
        while let Some(rec) = src.next_record()? {
            pos.push(rec.pos);
            key.push(record_key(&rec.reference, &rec.alts));
        }
        Ok(Self { pos, key })
    }

    /// Ordinal of the record `(pos, key)`, preferring the first match strictly after
    /// `after` (identical duplicate records then resolve in file order) and falling
    /// back to the first match overall (a later region re-reading earlier records).
    fn ordinal(&self, pos: u32, key: u64, after: Option<usize>) -> Option<usize> {
        let lo = self.pos.partition_point(|&p| p < pos);
        let hi = lo + self.pos[lo..].partition_point(|&p| p == pos);
        let mut matches = (lo..hi).filter(|&i| self.key[i] == key);
        let first = matches.next()?;
        Some(match after {
            Some(a) if first <= a => matches.find(|&i| i > a).unwrap_or(first),
            _ => first,
        })
    }
}

/// Per-filler state behind annotated output's dataset-global variant ids: each
/// contig's first-record row (from the `.gvi` the written path also indexes by) and
/// the lazily scanned per-contig record tables.
struct GlobalIds {
    bases: HashMap<String, i32>,
    tables: Mutex<HashMap<String, Arc<ContigRecords>>>,
}

/// Wraps a record source, stamping each record's `global_idx` = contig base + the
/// record's ordinal within its contig.
struct GlobalIdSource<S> {
    inner: S,
    records: Arc<ContigRecords>,
    base: i32,
    last: Option<usize>,
}

impl<S: RecordSource> RecordSource for GlobalIdSource<S> {
    fn next_record(&mut self) -> Result<Option<RawRecord>, ConversionError> {
        let Some(mut rec) = self.inner.next_record()? else {
            return Ok(None);
        };
        // An unmatched record keeps genoray's `-1` ("unknown"), which the gather
        // leaves window-local rather than corrupting to the no-variant sentinel.
        if let Some(i) =
            self.records
                .ordinal(rec.pos, record_key(&rec.reference, &rec.alts), self.last)
        {
            self.last = Some(i);
            rec.global_idx = self.base + i as i32;
        }
        Ok(Some(rec))
    }
}

pub struct VcfWindowFiller {
    vcf_path: String,
    /// The full cohort's sample names, resolved ONCE at construction (via
    /// `VcfRecordSource::resolve_sample_indices`) to their VCF header-column
    /// indices, in `s_lo`/`s_hi`-indexable order matching the cohort's public
    /// sample order. `fill` slices `[job.s_lo..job.s_hi]` out of this list and
    /// passes the indices straight to `VcfRecordSource::with_sample_indices`,
    /// skipping the O(k×n_header) name lookup `fill` used to perform every
    /// window (issue #276 task 6 phase C: `74.6%` of VCF producer time by
    /// profiling). No sample *names* are retained past construction — only
    /// their resolved indices are needed downstream.
    sample_indices: Vec<usize>,
    ploidy: usize,
    fasta_path: Option<String>,
    check_ref: CheckRef,
    overlap: OverlapMode,
    fields: Vec<FieldSpec>,
    /// Whether the `AF` INFO `FieldSpec` was requested (Wave B PR-B2, #319); threaded
    /// through to `fill_decoded_window` so it knows whether `info_staged[0]` is AF or
    /// the first requested `var_fields` column (Wave B PR-B3a).
    want_af: bool,
    /// Names of the requested non-AF INFO `var_fields` columns, in request order —
    /// parallel to the tail of `fields` (Wave B PR-B3a). Passed to
    /// `fill_decoded_window` so it can label `DecodedWindow.info_cols`.
    info_names: Vec<String>,
    htslib_threads: usize,
    chunk_size: usize,
    /// `Some` iff annotated output needs dataset-global variant ids (issue #305).
    global_ids: Option<GlobalIds>,
}

impl VcfWindowFiller {
    /// `fasta_path: None` matches `gvl.write`'s VCF normalization (no
    /// read-time left-alignment) — see the module doc. Pass `Some(path)` only
    /// to deliberately deviate from that parity contract.
    ///
    /// `want_af`: request the `AF` INFO `FieldSpec` (Wave B PR-B2, #319), so
    /// `fill` populates `DecodedWindow.afs`. Pass `false` when no AF filter is
    /// configured — no-filter jobs then pay no INFO-decode cost.
    ///
    /// `info_fields`: additional `(name, is_float)` INFO fields requested via
    /// `var_fields` (Wave B PR-B3a), staged after AF (when requested) in the
    /// given order and surfaced on `DecodedWindow.info_cols`. Pass `&[]` when no
    /// `var_fields` INFO column is configured.
    pub fn new(
        vcf_path: &str,
        samples: &[&str],
        ploidy: usize,
        fasta_path: Option<&str>,
        want_af: bool,
        info_fields: &[(String, bool)],
    ) -> anyhow::Result<Self> {
        let sample_indices = VcfRecordSource::resolve_sample_indices(vcf_path, samples)?;
        VCF_SAMPLE_RESOLUTIONS.fetch_add(1, Ordering::Relaxed);
        let mut fields: Vec<FieldSpec> = Vec::new();
        if want_af {
            fields.push(FieldSpec {
                name: "AF".into(),
                category: FieldCategory::Info,
                htype: HtslibType::Float,
                dtype: StorageDtype::F32,
                default: None,
            });
        }
        for (name, is_float) in info_fields {
            fields.push(FieldSpec {
                name: name.clone().into(),
                category: FieldCategory::Info,
                htype: if *is_float {
                    HtslibType::Float
                } else {
                    HtslibType::Int
                },
                dtype: if *is_float {
                    StorageDtype::F32
                } else {
                    StorageDtype::I32
                },
                default: None,
            });
        }
        let info_names: Vec<String> = info_fields.iter().map(|(n, _)| n.clone()).collect();
        Ok(Self {
            vcf_path: vcf_path.to_string(),
            sample_indices,
            ploidy,
            fasta_path: fasta_path.map(str::to_string),
            check_ref: CheckRef::Exclude,
            overlap: OverlapMode::Variant,
            fields,
            want_af,
            info_names,
            htslib_threads: 1,
            chunk_size: DEFAULT_CHUNK_SIZE,
            global_ids: None,
        })
    }

    /// Enable dataset-global variant ids (annotated output, issue #305).
    ///
    /// `contig_bases` maps each contig to the dataset-global id of its first record
    /// (its row offset in the `.gvi` variant index, which `gvl.write` numbers by).
    pub fn with_contig_bases(mut self, contig_bases: HashMap<String, i32>) -> Self {
        self.global_ids = Some(GlobalIds {
            bases: contig_bases,
            tables: Mutex::new(HashMap::new()),
        });
        self
    }

    /// The contig's record table, scanned on first use. Held under the lock so
    /// concurrent producers scan a contig once.
    fn contig_records(&self, g: &GlobalIds, contig: &str) -> anyhow::Result<Arc<ContigRecords>> {
        let mut tables = g
            .tables
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(t) = tables.get(contig) {
            return Ok(Arc::clone(t));
        }
        let t = Arc::new(ContigRecords::scan(&self.vcf_path, contig, self.ploidy)?);
        tables.insert(contig.to_string(), Arc::clone(&t));
        Ok(t)
    }

    /// Override the single-chunk size bound (tests only need a handful of
    /// variants; production callers may want to tune this against expected
    /// window density).
    #[cfg(test)]
    fn with_chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size;
        self
    }
}

impl WindowFiller for VcfWindowFiller {
    fn fill(
        &self,
        job: &RecordJob,
        contig: &ContigRef,
        slot: &mut DecodedWindow,
    ) -> anyhow::Result<()> {
        let sample_indices = self.sample_indices[job.s_lo..job.s_hi].to_vec();
        let n_local_samples = sample_indices.len();

        // Window-local -> dataset-global annotation-id remap is per-variant via
        // `slot.global_v_idxs`, filled below by `fill_decoded_window` from genoray's
        // `DenseChunk.global_idx` (not a scalar base added to a local index). genoray
        // hard-codes VCF ids to `-1`, so when annotated output asks for global ids
        // (`with_contig_bases`) the record source is wrapped in `GlobalIdSource`,
        // which stamps `global_idx` (issue #305). Without it
        // `remap_annot_local_to_global` skips the `-1`s and ids stay window-local.

        let source = VcfRecordSource::with_sample_indices(
            &self.vcf_path,
            &contig.name,
            sample_indices,
            self.htslib_threads,
            self.ploidy,
            &self.fields,
            job.regions.clone(),
            self.overlap,
        )?;
        let source: Box<dyn RecordSource + Send> = match &self.global_ids {
            Some(g) => Box::new(GlobalIdSource {
                inner: source,
                records: self.contig_records(g, &contig.name)?,
                base: g.bases.get(&contig.name).copied().unwrap_or(0),
                last: None,
            }),
            None => Box::new(source),
        };
        let mut asm = ChunkAssembler::new(
            source,
            n_local_samples,
            self.ploidy,
            self.fasta_path.as_deref(),
            &contig.name,
            /* skip_out_of_scope */ true,
            self.check_ref,
            &self.fields,
            /* track_missing */ false,
        )?;

        match asm.read_next_chunk(self.chunk_size, 0, None)? {
            Some(chunk) => {
                // Single-chunk invariant (see module doc): a window must fit in one
                // `read_next_chunk` call. If it didn't, the chunk above is a silent
                // truncation of the real window — fail loudly instead of decoding a
                // partial table.
                ensure!(
                    asm.read_next_chunk(self.chunk_size, 1, None)?.is_none(),
                    "VcfWindowFiller single-chunk invariant violated: window on {} \
                     regions {:?} has more variants than chunk_size ({}) — raise \
                     DEFAULT_CHUNK_SIZE or shrink the job's regions",
                    contig.name,
                    job.regions,
                    self.chunk_size,
                );
                fill_decoded_window(
                    &chunk,
                    n_local_samples,
                    self.ploidy,
                    self.want_af,
                    &self.info_names,
                    slot,
                );
            }
            None => {
                // Empty window (no variants in range): decode an empty `DenseChunk`
                // through the same transpose path, so the "empty" contract stays in
                // exactly one place (`fill_decoded_window`'s all-zero-CSR behavior,
                // covered by `transpose::tests::transpose_empty_chunk_is_all_zero_csr`).
                let empty = DenseChunk {
                    chunk_id: 0,
                    pos: Vec::new(),
                    global_idx: Vec::new(),
                    ilens: Vec::new(),
                    alt: Vec::new(),
                    alt_offsets: vec![0],
                    genos: BitGrid3::zeros(0, n_local_samples, self.ploidy),
                    missing: BitGrid3::zeros(0, 0, 0),
                    info_staged: Vec::new(),
                    format_staged: Vec::new(),
                    carriers: None,
                    format_by_carrier: None,
                };
                fill_decoded_window(
                    &empty,
                    n_local_samples,
                    self.ploidy,
                    self.want_af,
                    &self.info_names,
                    slot,
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_path() -> String {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/streaming/two_var_two_sample.vcf.gz")
            .to_str()
            .unwrap()
            .to_string()
    }

    /// `VCF_SAMPLE_RESOLUTIONS` must be bumped exactly once — at `new` — never
    /// again across any number of `fill` calls (issue #276 task 6 phase C: the
    /// per-window O(k×n_header) name lookup is hoisted out of `fill`).
    #[test]
    fn vcf_sample_resolutions_counter_is_construction_only() {
        let _guard = crate::record_stream::transpose::FILLER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        vcf_sample_resolutions_reset();
        assert_eq!(vcf_sample_resolutions(), 0);

        let filler =
            VcfWindowFiller::new(&fixture_path(), &["s1", "s2"], 2, None, false, &[]).unwrap();
        assert_eq!(
            vcf_sample_resolutions(),
            1,
            "sample-name resolution must happen exactly once, at construction"
        );

        let contig = ContigRef {
            name: "chr1".into(),
            ref_bytes: vec![b'A'; 100],
        };
        for regions in [
            vec![(0, 100)],
            vec![(0, 15)],
            vec![(15, 100)],
            vec![(500, 600)],
        ] {
            let job = RecordJob {
                contig_idx: 0,
                regions,
                s_lo: 0,
                s_hi: 2,
            };
            let mut slot = DecodedWindow::default();
            filler.fill(&job, &contig, &mut slot).unwrap();
            assert_eq!(
                vcf_sample_resolutions(),
                1,
                "fill must NOT re-resolve sample names — it is window-independent"
            );
        }
    }

    /// Fixture: `tests/data/streaming/two_var_two_sample.vcf.gz` (+ `.tbi`), 2 samples
    /// (s1, s2) on `chr1`:
    ///   chr1  POS=11 (1-based)  REF=A     ALT=G     GT: s1=0|1  s2=0|0   (SNP)
    ///   chr1  POS=21 (1-based)  REF=ACGT  ALT=A     GT: s1=0|0  s2=1|1   (DEL)
    ///
    /// Expected atomization (`genoray_core::normalize::atomize_biallelic`):
    ///   - SNP: 0-based pos = 10, ilen = 0, alt = 'G' (no boundary/anchor games for
    ///     a pure 1bp substitution).
    ///   - DEL: REF=ACGT (rlen=4) vs ALT=A (alen=1); shared-suffix trim can't apply
    ///     (both ends already differ), so k = min(rlen,alen)-1 = 0. Boundary at k=0:
    ///     alen<rlen => deletion branch, del_ref_len = rlen-k = 4,
    ///     ilen = 1-4 = -3. r[0]='A' == a[0]='A' => clean anchor (pure DEL):
    ///     pos = POS+k = 20 (0-based), alt = [r[0]] = 'A'.
    ///   Atoms are heap-ordered by (pos, seq), so v0=SNP@10, v1=DEL@20.
    ///
    /// Expected per-hap CSR (hap-major s1p0,s1p1,s2p0,s2p1; `fill_decoded_window`
    /// scans variants ascending per hap): s1 GT for v0 is 0|1 (ALT on p1 only), 0|0
    /// for v1 (neither hap); s2 GT is 0|0 for v0 (neither hap), 1|1 for v1 (both
    /// haps). So hap0(s1p0)=[], hap1(s1p1)=[0], hap2(s2p0)=[1], hap3(s2p1)=[1].
    #[test]
    fn vcf_filler_decodes_window_to_local_table() {
        let _guard = crate::record_stream::transpose::FILLER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let filler =
            VcfWindowFiller::new(&fixture_path(), &["s1", "s2"], 2, None, false, &[]).unwrap();
        let job = RecordJob {
            contig_idx: 0,
            regions: vec![(0, 100)],
            s_lo: 0,
            s_hi: 2,
        };
        let contig = ContigRef {
            name: "chr1".into(),
            ref_bytes: vec![b'A'; 100],
        };
        let mut slot = DecodedWindow::default();
        filler.fill(&job, &contig, &mut slot).unwrap();

        assert_eq!(slot.v_starts, vec![10, 20]);
        assert_eq!(slot.ilens, vec![0, -3]);
        assert_eq!(slot.alt_alleles, vec![b'G', b'A']);
        assert_eq!(slot.alt_offsets, vec![0, 1, 2]);
        assert_eq!(slot.geno_v_idxs, vec![0, 1, 1]);
        assert_eq!(slot.geno_offsets, vec![0, 0, 1, 2, 3]);
    }

    /// A region with no variants must decode to the empty-CSR state (all-zero
    /// offsets over `n_samples*ploidy` haps, no variants), not an error.
    #[test]
    fn vcf_filler_stamps_global_ids_for_narrowed_windows() {
        let _guard = crate::record_stream::transpose::FILLER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Contig base 100: the SNP (ordinal 0) is global 100, the DEL (ordinal 1) 101.
        let filler = VcfWindowFiller::new(&fixture_path(), &["s1", "s2"], 2, None, false, &[])
            .unwrap()
            .with_contig_bases(HashMap::from([("chr1".to_string(), 100)]));
        let contig = ContigRef {
            name: "chr1".into(),
            ref_bytes: vec![b'A'; 100],
        };
        for (regions, want) in [
            (vec![(0, 100)], vec![100, 101]),
            // Starts past the SNP: the window-local id 0 is the DEL, global 101.
            (vec![(15, 100)], vec![101]),
        ] {
            let job = RecordJob {
                contig_idx: 0,
                regions,
                s_lo: 0,
                s_hi: 2,
            };
            let mut slot = DecodedWindow::default();
            filler.fill(&job, &contig, &mut slot).unwrap();
            assert_eq!(slot.global_v_idxs, want);
        }
    }

    #[test]
    fn vcf_filler_empty_window_is_all_zero_csr() {
        let _guard = crate::record_stream::transpose::FILLER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let filler =
            VcfWindowFiller::new(&fixture_path(), &["s1", "s2"], 2, None, false, &[]).unwrap();
        let job = RecordJob {
            contig_idx: 0,
            regions: vec![(500, 600)],
            s_lo: 0,
            s_hi: 2,
        };
        let contig = ContigRef {
            name: "chr1".into(),
            ref_bytes: vec![b'A'; 1000],
        };
        let mut slot = DecodedWindow::default();
        filler.fill(&job, &contig, &mut slot).unwrap();

        assert!(slot.v_starts.is_empty());
        assert!(slot.ilens.is_empty());
        assert!(slot.alt_alleles.is_empty());
        assert_eq!(slot.alt_offsets, vec![0]);
        assert!(slot.geno_v_idxs.is_empty());
        assert_eq!(slot.geno_offsets, vec![0, 0, 0, 0, 0]);
    }

    /// A job that only selects a sample sub-range (`s_lo`/`s_hi` narrower than the
    /// full cohort) must decode ONLY those samples, in `s_lo`-order — proving the
    /// filler honors sample-scoping generally, not just the full-cohort case the
    /// other tests exercise.
    #[test]
    fn vcf_filler_honors_sample_subrange() {
        let _guard = crate::record_stream::transpose::FILLER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let filler =
            VcfWindowFiller::new(&fixture_path(), &["s1", "s2"], 2, None, false, &[]).unwrap();
        // s_lo=1,s_hi=2 selects only s2.
        let job = RecordJob {
            contig_idx: 0,
            regions: vec![(0, 100)],
            s_lo: 1,
            s_hi: 2,
        };
        let contig = ContigRef {
            name: "chr1".into(),
            ref_bytes: vec![b'A'; 100],
        };
        let mut slot = DecodedWindow::default();
        filler.fill(&job, &contig, &mut slot).unwrap();

        assert_eq!(slot.v_starts, vec![10, 20]);
        // s2 alone: hap0(p0)=[1] hap1(p1)=[1] (GT 0|0 for v0, 1|1 for v1).
        assert_eq!(slot.geno_v_idxs, vec![1, 1]);
        assert_eq!(slot.geno_offsets, vec![0, 1, 2]);
    }

    /// The single-chunk invariant: a `chunk_size` too small for the window's
    /// variant count must fail loudly (an error), never silently truncate.
    #[test]
    fn vcf_filler_errors_when_window_exceeds_chunk_size() {
        let _guard = crate::record_stream::transpose::FILLER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let filler = VcfWindowFiller::new(&fixture_path(), &["s1", "s2"], 2, None, false, &[])
            .unwrap()
            .with_chunk_size(1);
        let job = RecordJob {
            contig_idx: 0,
            regions: vec![(0, 100)],
            s_lo: 0,
            s_hi: 2,
        };
        let contig = ContigRef {
            name: "chr1".into(),
            ref_bytes: vec![b'A'; 100],
        };
        let mut slot = DecodedWindow::default();
        let err = filler.fill(&job, &contig, &mut slot).unwrap_err();
        assert!(
            format!("{err:?}").contains("single-chunk invariant"),
            "expected the single-chunk guard to fire, got: {err:?}"
        );
    }
}
