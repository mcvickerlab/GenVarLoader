# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


# Changelog


## v0.47.0 (2026-12-29)

### Feat

- **splicing**: wire Dataset.with_alt_splicing and RefDataset.with_alt_splicing
- **splicing**: add Svar3SpliceSource and predict_splicing batch materializer
- **splicing**: implement Numba reference-anchored top-k ViterbiDecoder
- **splicing**: add GeneReg, SpliceAI2, OpenSpliceAI, and Pangolin adapters
- **splicing**: add MaxEntScan and VCF/TSV/table/Zarr splice adapters
- **splicing**: add Numba ref-to-hap coordinate lifter and AltSpliceMap
- **splicing**: add canonical IR primitives, anchor normalization, and protocols
- add PairDataset.to_dataloader
- build a PairDataset from a table and an SVAR3 store
- add PairDataset over an existing Dataset (#479)
- export StratifiedSampler
- carry landmark positions through every dataloader mode
- return landmark positions with SVAR3 haplotypes (#480)
- **svar3**: fill landmark positions in the haplotype kernels
- **rust**: record landmark output positions with a wrapping HapSink

### Fix

- **splicing**: match haplotype-coordinate columnar Zarr rows by region bounds
- **splicing**: address final whole-branch review findings (multi-contig, genomic lift, svar3 presets, junction scaling/deltas, zarr round-trip, guards)
- **splicing**: normalize flank indel lengths, boundary deletion slicing, and string list sample indexing
- **splicing**: preserve RefDataset alt_splice, variant-aware flank slicing, and disk index mapping
- **splicing**: apply IR penalty directly on intron edges via O(1) prefix sums
- **splicing**: address Svar3SpliceSource and predict_splicing review findings
- **splicing**: address tabular and Zarr adapter review findings
- **splicing**: address ViterbiDecoder review findings (mask parity, IR pass scaling, sparse splice_any)
- **splicing**: use 5'->3' sense strand orientation in SpliceAI2 and GeneReg adapters
- **splicing**: handle boolean masks and deterministic region match in AltSpliceMap
- **pairs**: share BED coordinate validation and int32 bounds check (#492)
- reject bad pair tables and keep landmarks with their regions
- keep strand and landmarks exact for merged pair regions
- **dataset**: validate BED coordinates in from_svar3 and write (#492)
- **dataloader**: preserve full ragged shape through shm layout (#491)
- **tracks**: shift tracks of variant-free haplotypes (changes deterministic=False fixed-length track output)
- reshuffle StratifiedSampler every epoch
- **dataloader**: return indices into the full dataset from subsets
- **dataloader**: count padding when sizing buffered chunks
- **dataloader**: fresh epoch orders, indices, transforms and samplers in every mode
- accept array columns and keep masks in with_landmarks
- **svar3**: raise ValueError for a read-only or aliased landmark_pos

### Refactor

- **splicing**: port Numba kernels to Rust/PyO3 and guard optional triton test

### Perf

- **splicing**: implement Rust-native .gvlsplice v2 codec and streaming batch writes
- **splicing**: optimize Viterbi/lifting hot paths and add .gvlsplice binary store
- **svar3**: write multi-contig rows directly to output buffer (#490)

## v0.46.0 (2026-12-18)

### Feat

- **svar3**: support var_filter="exonic" with haplotype output

## v0.45.0 (2026-12-18)

### BREAKING CHANGE

- new datasets are written with format_version 3.0.0, which
genvarloader versions without format-3 support refuse to open.

### Feat

- **svar3**: read cold SVAR3 stores (genoray main, genoray#239)
- **svar3**: explain cold-store open failures; add cold-tier streaming parity tests
- **streaming**: haplotype-realigned tracks= for .svar3 sources
- **streaming**: .svar3 backend for StreamingDataset (haplotypes, variants, variant-windows, jitter)
- **streaming**: dataset-global var_idxs for VCF annotated output (#305)
- **streaming**: size track windows from sampled interval density (#382)
- **streaming**: annot_tracks= support in StreamingDataset
- **streaming**: jitter with variants + realigned tracks (#383)
- **streaming**: jitter for tracks-only StreamingDataset (#383)
- **tracks**: guard per-haplotype tracks outside realigned haplotypes; docs for format 3.1
- **tracks**: realign each per-haplotype track onto its own haplotype (SVAR1/2/3)
- **tracks**: per-haplotype figwig tracks on disk (hap_intervals/, format 3.1)
- **tracks**: per_hap window index in the realign kernels
- **tracks**: write FigWigs through gvl.write and gvl.update (MultiTrackSource)
- **tracks**: gvl.FigWigs multi-track figwig source (discovery and validation)
- **tracks**: share BigWig intervals across overlapping regions
- **tracks**: compact lossless track encoding (format 3.0)
- **tracks**: merge touching equal-valued intervals at write time
- **svar3**: haplotype-realigned tracks on SVAR3 datasets
- **streaming**: expose the current window's realign inputs (#400)
- **streaming**: var_fields ride-alongs for with_seqs("variant-windows")
- **streaming**: per-dataset parallel= policy on StreamingDataset
- **streaming**: mixed variants+tracks parity for VCF and PGEN
- **streaming**: wire VCF/PGEN window CSR into the fused realign kernel
- **streaming**: expose a record-stream window's variant table and CSR
- **streaming**: SVAR2 mixed track edge cases, with_len guard, docs
- **streaming**: support mixed variants+tracks on the SVAR2 backend
- **streaming**: add SVAR2 split-kernel mixed realign state
- **streaming**: mixed variants+tracks yields (haplotypes, tracks) (#380)
- **streaming**: expose iteration_order_is_active
- **streaming**: guard unsupported track combinations
- **streaming**: mixed SVAR1 variants + re-aligned tracks
- **streaming**: tracks-only reconstruction at byte parity
- **streaming**: accept tracks= and allow tracks-only datasets
- **streaming**: add iteration_order and the _plan sample-major swap
- **streaming**: add _TrackBackend interval window reads
- **streaming**: with_seqs("variant-windows") surface + FFI (PR-B4, #304)
- **streaming**: generate_variant_windows via assemble_windows_mode (PR-B4, #304)
- **streaming**: SVAR1 per-call FORMAT/dosage var_fields (PR-B3b, #304)
- **streaming**: var_fields on with_settings + available/active_var_fields (PR-B3a, #304)
- **streaming**: marshal ref + INFO columns from next_batch_variants (PR-B3a, #304)
- **streaming**: REF bytes for variants output on all three backends (PR-B3a, #304)
- **streaming**: ride-along INFO columns on VariantsBatch (PR-B3a, #304)
- **streaming**: N staged INFO columns on DecodedWindow (PR-B3a, #304)
- **streaming**: VCF/PGEN has_cached_af + AF-missing guard parity (PR-B2, #317, #319)
- **streaming**: fold min_af/max_af keep into the VCF record variants assembly (PR-B2, #319)
- **streaming**: VCF filler requests INFO/AF FieldSpec into DecodedWindow.afs (PR-B2, #319)
- **write**: cache AF from VCF INFO/AF into the .gvi index (PR-B2, #317, #319)
- **streaming**: SVAR1 loads cached AF + threads min_af/max_af to engine (PR-B2, #317)
- **streaming**: SVAR1 generate_variants folds min_af/max_af into keep (PR-B2, #317)
- **streaming**: guard min_af/max_af to variants output only (PR-B2, #317)
- **streaming**: with_settings(min_af, max_af) params + storage (PR-B2, #317)
- **streaming**: with_seqs("variants") for SVAR1 — shared variants assembly
- **streaming**: with_seqs("variants") for VCF/PGEN — RaggedVariants byte-identical to written
- **streaming**: RecordBackend variants generate core — window CSR -> flat variant buffers
- **streaming**: remap annot var_idxs via per-variant global gather; retire var_base param
- **streaming**: carry per-variant global_v_idxs on DecodedWindow
- **streaming**: annotated output (AnnotatedHaps) with global var_idxs (#277, #300)
- **streaming**: read-time jitter with documented rng contract (#277)
- **streaming**: fixed-length output (with_len) through both stream engines (#277)
- **streaming**: with_len/with_settings/with_seqs(annotated) config surface (#277)
- **streaming**: _PgenBackend + wire PGEN into the StreamingDataset ladder
- **streaming**: PgenWindowFiller rejects multiallelic PGEN loudly at construction
- **streaming**: PgenWindowFiller decodes a PGEN window via pvar range + pgenlib
- **streaming**: _VcfBackend + wire VCF into the StreamingDataset ladder
- **streaming**: RecordStreamEngine Python constructor (VCF) + registration
- **streaming**: VcfWindowFiller decodes a VCF window to a DecodedWindow
- **streaming**: RecordBackend + RecordStreamEngine core over the shared engine
- **streaming**: DecodedWindow buffer + DenseChunk->geno_v_idxs transpose
- **streaming**: wire Svar2StreamEngine behind svar2_engine strategy + parity (#278)
- **streaming**: Svar2StreamEngine producer-thread pipeline (#278)
- **streaming**: GIL-free svar2_fill_super_batch core (find_ranges->gather->reconstruct) (#278)
- **streaming**: Python super-batch drive for SVAR2 reconstruct (#278)
- **streaming**: Svar2ReconBuf recycled buffer + super-batch reconstruct FFI (#278)
- **streaming**: SVAR2 read_window uses GIL-free Rust find_ranges (#278)
- **streaming**: svar2_read_window Rust FFI over genoray find_ranges (#278)
- **streaming**: SVAR2 backend (live _find_ranges + read-bound kernel), byte-parity (#278)
- **streaming**: Design C single-thread read-through prefetch + cold-cache A-vs-C harness (#283)
- **streaming**: drive Svar1StreamEngine from _iter_batches; producer/consumer overlap (Design A, #283)
- **streaming**: Svar1StreamEngine producer/consumer engine, Rust half (Design A, #283)
- **streaming**: WindowSpec sample span + Svar1Window Default for the engine
- **streaming**: per-batch SVAR1 generation, output bounded by batch_size (#284)
- **streaming**: max_mem byte budget + sample-chunked window plan (#284)
- **streaming**: add StreamingDataset.samples, document sample_idx ordering
- **streaming**: crossbeam double-buffer engine behind StreamBackend
- **streaming**: to_iter is the one iteration entry point
- **streaming**: public StreamingDataset (haplotypes/SVAR1) + to_dataloader parity
- **streaming**: SVAR1 window read + reconstruct haplotypes via existing kernel
- **streaming**: Svar1Store pyclass (metadata + per-contig table scaffold)
- **streaming**: StreamingDataset region-major scheduler + iteration skeleton

### Fix

- **write**: picklable Table, default BED score, empty annot tracks
- **streaming**: align .svar3 mixed tracks with #398 and #383
- **streaming**: match written zero-padded track tail past deletion-shrunk haplotypes
- final-review fixes for per-haplotype tracks
- **tracks**: FigWigs write stays under figwig's dense-read limit; edge parity tests
- **tracks**: FigWigs from_table cross-check and common dtype
- **reconstruct**: clamp leading pad to the output length
- **tracks**: fixed-length haplotype tracks no longer panic past the region
- **streaming**: decline INFO/AF when a record carries multiple values
- **streaming**: release the GIL when joining the producer on engine drop
- **streaming**: stop record engines duplicating the reference, and correct stale docs
- **streaming**: make the record mixed-tracks tests actually discriminate
- **streaming**: release the GIL in debug_decode_window too
- **streaming**: serialize the record-stream window decode against the producer
- **streaming**: address SVAR2 edge-case review findings (#375 Track A, fix round 1)
- **streaming**: address SVAR2 mixed-tracks review findings (#375 Track A, fix round 1)
- **streaming**: address SVAR2 mixed-realign review findings (#375 Track A)
- **streaming**: correct the mixed seam's contract docs and shape gate (#375 re-review)
- **dataset**: clip variants on the tracks-active dispatch too
- **streaming**: count batches over the drive's super-batch nesting
- **streaming**: close four whole-branch review findings
- **streaming**: correct iteration_order cohort-size threshold with tracks
- **streaming**: close the Task 7 review's spec-compliance gaps
- **streaming**: reject jitter on tracks-only, and correct a false comment
- **tables**: recover from a poisoned tree_cache lock
- **streaming**: repair test-only drift exposed by the main merge
- **streaming**: NumPy-style docstrings + readahead guard for variant-windows (PR-B4, #304)
- **streaming**: gather per-call fields in SVAR1 variant-windows (PR-B4, #304)
- **streaming**: preserve custom FORMAT dtypes in streaming var_fields (PR-B3b, #304)
- **streaming**: close var_fields reserved-name collision + fail unservable fields early (PR-B3a, #304)
- **write**: decline (not raise) AF caching on ambiguous multi-value INFO/AF (PR-B2, #319)
- **write**: coerce List INFO/AF to scalar + value-verify test (PR-B2 review, #317, #319)
- **streaming**: clip written with_seqs("variants") to the region window (#202)
- **streaming**: fail-fast VCF + with_seqs("annotated"); defer VCF global variant ids
- **streaming**: record-backend var_base=0 with #305 deferral (was buggy PGEN var_start) (#277)
- **streaming**: draw jitter offset per region, not per sample-chunk (#277)
- **streaming**: PgenWindowFiller maps sorted-name sample_idx to physical .psam columns
- **streaming**: RecordBackend.generate expands genotype CSR per (region,sample)
- **streaming**: svar2_engine drive must nest over super-batches to match engine grain (#278)
- **streaming**: clean up per-repeat temp stores in svar2 cold-cache harness (#278)
- **streaming**: engine holds phys_sample_idx once — cohort-independent job residency (#283)
- **streaming**: make CSR entries-touched counter process-wide (engine reads on producer thread)
- **streaming**: _parse_max_mem accepts bare-letter size units
- **streaming**: fix contig-naming-style crash in StreamingDataset ref lookup
- **streaming**: close deadlock in run_windows on consumer panic
- **streaming**: index samples by sorted name, not store column order (#275)
- **streaming**: zero-copy v_starts_c/v_ends_c + guard non-ascending SVAR1 POS
- **streaming**: correct DataLoader __len__ under contig grouping; validate variants
- **streaming**: duplicate-safe original-row order via positional row-index carry

### Refactor

- **streaming**: split ensure_current_window out of advance (#400)
- **streaming**: share the mixed variants+tracks drive composition
- **streaming**: make the mixed re-align seam's contract explicit (#375 review)
- **streaming**: extract backend-agnostic mixed re-align seam
- **streaming**: reuse regions fixture + precise Rust citation in #202 clip
- **streaming**: remove retired scalar var_base; per-variant global ids only (#305)
- **streaming**: extract generic StreamEngineCore; Svar1StreamEngine wraps it
- **streaming**: generate_batch_core takes geno_v_idxs + ploidy, not Svar1Store
- **svar2**: use require_contiguous_1d for friendly ref_ message (#307)
- **streaming**: extract svar2_readbound_chain shared reconstruct helper (#278)
- **streaming**: PR-1 review cleanups — drop dead geno_offset_idx, fix stale docs/types (#284)
- **streaming**: split svar1 window read from per-batch generation
- **streaming**: make Reference.contig_slice private, scope its docstring
- **streaming**: fail fast on non-contiguous SVAR index; use Reference.pad_char

### Perf

- **streaming**: skip identity track reorder for single-track batches
- **streaming**: measure track read on mixed drive; GIL release not warranted (#378)
- **streaming**: fold the mixed record decode into the producer (#400)
- **tables**: cache per-contig COITrees in RustTable query path
- **streaming**: reuse resolved VCF sample indices across windows (genoray with_sample_indices)
- **streaming**: word-level two-pass counting-sort transpose
- **streaming**: narrow PGEN per-window var_start/var_end via pvar POS index
- **streaming**: deterministic transpose + PGEN decode counters
- **svar2**: defer producer phys alloc to find-ranges cache miss (#307)
- **streaming**: materialize only touched-contig reference bytes in build_engine (#307)
- **streaming**: SVAR2 per-batch reconstruct is serial (parallel=False) (#278)
- **streaming**: SVAR2 synchronous cold-cache baseline + IO/CPU bound split (#278)
- **streaming**: window-granular GIL-free SVAR1 reads via genoray svar1_query

## v0.44.0 (2026-12-09)

### BREAKING CHANGE

- SVAR2- and SVAR3-backed "variants" output now requires a
reference FASTA (ValueError otherwise). SVAR2 pure-deletion ALT is now the
anchor base reference[pos] instead of b"". SVAR2 variants-path guards
(splice, exonic variant-windows, jitter right-clip) and min_af/max_af now
raise ValueError instead of NotImplementedError. min_af/max_af are deprecated
on every backend (DeprecationWarning) and raise ValueError on SVAR3.
Dataset.from_svar3 now requires `reference`.

### Feat

- **dataset**: add Dataset.n_allele_bases; document paired n_variants
- **dataset**: public region metadata and variant-filter accessors
- **api**: export FlatWindow and StrIdx; un-prefix FlatVariantWindows
- **svar3**: deferred/device variant-window payloads; docs
- **svar3**: haplotype-source flanks for variants and variant windows
- **svar3**: variant-windows output with SVAR1 parity
- **svar3**: exonic/dummy/union/flanks on SVAR3 variants; deprecate min_af/max_af
- **svar3**: INFO/FORMAT var_fields on SVAR3 variants
- **svar3**: variants output on SVAR3 with SVAR1 parity
- **svar3**: svar3_variants FFI returns flat calls and stored fields per cell
- **loaders**: rebuild datasets from a picklable recipe so from_svar3 works with every loader mode
- **dataset**: Dataset.from_svar3 opens an SVAR3 store without gvl.write
- **api**: VariantsOpt and VarWindowOpt(deferred) replace with_settings flank_build/flank_device
- **api**: HapOpt output option replaces with_settings hap_build/hap_device/hap_translate
- **gpu**: translate spliced SVAR3 haplotypes to protein on device
- **gpu**: translate DNA to protein on device
- **gpu**: deliver SVAR3 haplotypes on device via ds[...], payloads and DataLoader
- **gpu**: gather haplotypes on device from a segment payload
- **svar3**: plan haplotypes as copy segments sharing the CPU core
- **svar3**: spliced haplotypes from SVAR3-backed datasets
- **svar3**: read haplotypes from SVAR3-backed datasets
- **svar3**: write datasets backed by a .svar3 store
- **svar3**: Svar3Store reader handle
- **gpu**: device delivery via Dataset indexing and to_dataloader(device=)
- **gpu**: Triton variant-window and flank-token kernels with build_windows
- **gpu**: WindowPayload deferred build for variant windows and flank tokens
- **gpu**: 2-bit GpuReference with Triton decode kernel
- haplotype (personalized) variant flanks via flank_source (#430)
- **svar2**: flat "variants" output with ride-along flank_tokens (#427)

### Fix

- **svar3**: require flat output for variant windows; review follow-ups
- **svar**: final-review fixes; SVAR2/SVAR3 variants breaking changes
- **svar2**: ref var_field, ValueError guards, doc corrections
- **svar2**: deletions carry the anchor base; variants output requires a reference
- **svar3**: replay unspliced views in double_buffered, validate from_svar3 jitter
- **api**: attribute with_seqs/with_settings deprecations to the user's call
- **api**: HapOpt tracks/buffered-mode conflicts raise ValueError
- **gpu**: require CUDA (or the interpreter) for translate_on_device
- **gpu**: keep the haplotype segment planner off rayon's global pool in forked workers
- **svar3**: forked workers pad serially; narrow fork docs
- **svar3**: DataLoader workers no longer hang after a parallel read in the parent
- **gpu**: address task 3 review
- **svar3**: read .svar3 without Python SparseVar3; final review fixes
- **gpu**: clear ImportError without gpu extra, weak GPU ref cache, namedtuple batches
- **tracks**: lay out multi-track output (b, t, [p], l), not track-major

### Refactor

- **svar3**: rename the extended region end to fetch_end and compute it per batch when not stored

### Perf

- **gpu**: re-benchmark GPU variant windows after the overhead cut
- **gpu**: cut per-batch host overhead of GPU variant-window builds
- **svar3**: per-row read fetch bound without a contig site table
- **gpu**: fix CPU baseline device copy in haplotype benchmark; rerun
- **gpu**: benchmark GPU haplotypes at Borzoi scale
- **gpu**: benchmark GPU variant windows vs CPU
- **bench**: re-run Rayon prefault sweep with fixed mmap threshold and fault counts
- **bench**: Rayon retest with pre-faulted haplotype output buffer
- **genotypes**: zero-copy (2, n) offsets view instead of per-batch copy
- **flat**: single-pass tokenized flank and window assembly

## v0.43.2 (2026-11-17)

### Fix

- **svar2**: restore the anchor base in alt_window for empty-ALT deletions

## v0.43.1 (2026-09-29)

### Fix

- **deps**: require seqpro 0.23 and genoray 6.0.1
- **svar2**: scope the link fingerprint to payload files (#419)

## v0.43.0 (2026-09-17)

### BREAKING CHANGE

- datasets written by 0.43.0+ cannot be opened by earlier
GenVarLoader, which fails with KeyError: 'vk_snp_range'. Reading older datasets
is unaffected. Re-run gvl.write to shrink an existing dataset; there is no
migration tool.

### Feat

- **concat**: merge svar2 range caches by region batch
- **svar2**: project the range cache from realized fill
- **svar2**: write the range cache sparsely
- **svar2**: add the sparse region-CSR range layout
- **threads**: let a dataset state its own parallelism policy

### Fix

- **svar2**: name the offending cell id, not the maximum beside it
- harden svar2 sparse range cache against silent-error regressions
- **docs**: correct svar2 accumulator GB figures and add genome-wide size
- **svar2**: guard sparse writer preconditions that corrupted silently
- **svar2**: cross-check dense vk shapes, align lookup input handling
- **svar2**: validate CSR invariants, bound entries_for_regions, bind Protocol
- **ci**: cache the 1kg Zenodo source and retry the download
- **svar2**: account for indels in haplotype_lengths

### Refactor

- **concat**: clear final-review findings on analytic run planning
- **concat**: dedupe region-only plan, tighten docstring/comments from review
- **svar2**: read ranges through a layout protocol
- **haps**: split the Haps role from its SVAR1 implementation
- **haps**: dispatch track realignment through the reconstructor
- **haps**: measure variant payload through the reconstructor
- **haps**: query the reconstructor, not SVAR1 storage

### Perf

- **svar2**: consume genoray's sparse range stream in the writer
- **concat**: yield source-dataset uniques from slot_batches
- **concat**: plan every merge through RunPlan, dropping the provenance map
- **concat**: build merged offsets from slot batches, cumsum in place
- **concat**: add vectorized slot batches and analytic slot count to RunPlan
- **concat**: derive merge runs from order without materializing slots
- **svar2**: add the sparse range-lookup benchmark gate
- **svar2**: stop allocating a dense n_variants at open
- **svar2**: cut the ascending-cell-id guard from ~25n to ~n bytes
- **write**: replace O(S^2) svar2 sample_cols with a hash lookup
- **svar2**: stop re-doing work on the read-bound spliced path

## v0.42.1 (2026-08-21)

### Fix

- **deps**: pick up genoray 4.0.1 and drop tracing from the build

## v0.42.0 (2026-08-03)

### Feat

- **write**: preflight the svar2 range cache and accept max_mem
- **concat**: verify variants.arrow fingerprint at open
- **concat**: tracks, annot tracks, and svar/svar2 backends
- **concat**: gvl.concat entry point for PGEN/VCF-backed datasets
- **concat**: buffered streaming IO primitives
- **concat**: preconditions and variants.arrow fingerprint
- **concat**: provenance map and run coalescing for dataset merge

### Fix

- **write**: bound svar2 genotype-writing memory with max_mem
- **concat**: scope duplicate-coordinate guard to axis="regions"
- **concat**: close tie-order/schema gaps and drop full-array copies
- **concat**: verify annot-track data agrees before copying on sample axis
- **concat**: resolve has_dosages/fingerprint from the real store, enforce one variant source

## v0.41.0 (2026-07-31)

### BREAKING CHANGE

- indexing a RaggedVariants allele field by integer
(rv.alt[b][h], rv.ref[b][h]) now yields per-variant alleles instead of
one concatenated bytes object. Callers relying on the concatenated
value can recover it with b"".join(...). Requires seqpro>=0.22.

### Fix

- **svar2**: normalize contig names on the read path (#336)
- seqpro>=0.22 for per-variant allele indexing (#330)

## v0.40.2 (2026-07-24)

### Fix

- **dataloader**: #315 estimate upper-bounds Svar2Haps variant-windows payload

## v0.40.1 (2026-07-23)

### Fix

- **dataloader**: charge variants flank_tokens overhead + clarify guard comments
- **dataloader**: raise actionable SlotOverflowError on oversized chunk write
- **dataloader**: derive double_buffered slot overhead from schema, drop magic 4096

## v0.40.0 (2026-07-21)

### Feat

- **dataloader**: support variant-windows and flank tokens in mode='double_buffered'
- **dataloader**: pass _FlatVariantWindows through the double-buffered consumer reshape
- **dataloader**: shm kind=2 carries _FlatVariants.flank_tokens
- **dataloader**: shm kind=4 serialization for _FlatVariantWindows
- **dataloader**: replay VarWindowOpt and flank config in the producer schema
- **dataloader**: support variant-windows and flank tokens in mode='buffered'
- **dataloader**: instance-axis slicing for flat window and flank types
- **dataloader**: byte accounting for variant-windows and variants flank_tokens

### Fix

- **dataloader**: propagate unphased_union to producer, Svar2 info-dtype guard + start accounting in variant-windows
- **dataloader**: AF-filter-safe dummy_variant byte accounting + direct bound test
- **dataloader**: store token_alphabet on Haps, drop lossy LUT inversion (restores double_buffered parity for colliding unknown_token)
- **dataloader**: replace contiguity heuristic with round-trip verification in _token_alphabet_from_lut
- **dataloader**: key producer-schema Config A/B on sequence_type, not stale window_opt
- **flat-variants**: accept str/bytes/NucleotideAlphabet for with_settings(token_alphabet=...)

## v0.39.0 (2026-07-17)

### Feat

- **flat-variants**: accept str/bytes/NucleotideAlphabet for VarWindowOpt.token_alphabet
- **svar2**: support spliced variant records
- **svar2**: scatter-write FFI entry for read-bound haplotypes
- **reverse**: rc_bounded_rows_inplace for scattered rows

### Fix

- **svar2**: deterministic tie-break for scatter-write bounds sort
- **svar2**: validate out_bounds and to_rc in scatter-write FFI entry
- **reference**: reject in_memory=False with reordered/subset contigs (#285)

### Refactor

- **svar2**: per-row destination bounds in the reconstruct core

### Perf

- **svar2**: vectorize build_splice_plan permutation
- **svar2**: scatter-write spliced haplotypes, no Python re-order

## v0.38.0 (2026-07-16)

### Feat

- **svar2**: support spliced exonic haplotypes

### Perf

- **svar2**: vectorize spliced haplotype row reorder

## v0.37.0 (2026-07-15)

### BREAKING CHANGE

- requires genoray>=3; VCF/PGEN _chunk_ranges_with_length now
both yield (data, end, chunk_idxs).

### Feat

- **write**: add structured progress reporting
- **svar2**: route INFO/FORMAT fields into variant-windows output
- **svar2**: route INFO/FORMAT fields into RaggedVariants
- **svar2**: discover store INFO/FORMAT fields and skip SVAR1 lazy-loading
- **svar2**: decode_variants_from_svar2_readbound returns INFO/FORMAT field buffers
- **svar2**: field-byte gather with vk_src/dense provenance in split decode
- **svar2**: Svar2Store retains store_path for field-sidecar paths
- adopt genoray 3.0.0 API (privatized SVAR2 FFI, available_samples, no Reader, ContigNormalizer moved)
- consume reconciled genoray chunk_idxs contract (genoray 3.0)
- **svar2**: unphased_union for variant-windows (ploidy-1 fold)
- **svar2**: unphased_union for variants mode (ploidy-1 fold)
- **svar2**: variant-windows read path (ref=window, alt window/allele)
- **dataset**: svar2 haplotype-realigned tracks via HapsTracks
- **dataset**: Svar2Haps reconstructor + svar2 read dispatch (haplotypes, variants)
- **rust**: read-bound svar2 per-hap diffs FFI (for jitter shift computation)
- **rust**: read-bound svar2 variants/variant-windows decode
- **rust**: read-bound svar2 track re-alignment kernel
- **svar2**: read-bound haplotype kernel (one all-Rust FFI call)
- **rust**: link genoray_core (query-only) + Svar2Store pyclass
- **write**: _write_from_svar2 6-array ranges cache + dispatch
- **dataset**: Svar2Link resolution/fingerprint + Metadata.svar2_link
- **svar2**: additive Python SVAR2 reconstruction adapter (gvl M6b)
- **svar2**: PyO3 fused wrappers for two-source reconstruct/realign (gvl M6b)
- **svar2**: two-source track realign driver (gvl M6b)
- **svar2**: two-source reconstruct driver via closure source (gvl M6b)
- **svar2**: per-hap var_key⋈dense merge + key decode source (gvl M6b)
- **threads**: add GVL_FORCE_PARALLEL to bypass the size gate

### Fix

- **deps**: bump genoray to Windows-compatible rev
- **write**: harden structured progress publication
- **svar2**: global fill-seed for multi-contig FlankSample tracks (#267)
- **svar2**: raise (not assert) on max_ends packing-width overflow
- **svar2**: pack bounded tie-break in max_ends key (fix >2Mb overflow)
- **svar2**: reject extend_to_length=False for .svar2 sources
- **svar2**: drop over-strict anchor region guard; assert at read site
- **svar2**: raise PyValueError on non-contiguous / OOB Python input
- **svar2**: guard serial unsafe carve path with monotonicity debug_assert
- **svar2**: validate open(var_fields=), size buffered output, de-degenerate oracle
- **svar2**: honor Dataset.open(var_fields=) and cover multi-contig windows fields
- **write**: copy variant index across filesystems on EXDEV
- **dataset**: guard svar2 FlankSample multi-contig + annotated tracks
- **dataset**: svar2 min_af/max_af guard + variants jitter guard + coverage
- **svar2**: byte-size split_to_flat presence buffer; cover dense_snp + byte boundary
- **threads**: overwrite ambient RAYON_NUM_THREADS with resolved cap (#263)
- **threads**: honor CFS cpu quota in CPU detection (#263)

### Refactor

- **svar2**: hoist shared present_bit to svar2::present_bit
- **svar2**: drop dead annot_* capability from readbound haps kernel
- **svar2**: move test-only oracles out of the shipped package
- **svar2**: drop unused region_starts from the ranges cache
- **svar2**: migrate gvl read-bound Rust to genoray Range<usize> API
- **svar2**: adopt genoray HapRanges for gather_haps_readbound
- **svar2**: hoist Any import + document union guard omission
- **dataset**: retire svar2 live overlap_batch dispatch (oracle-only)

### Perf

- **svar2**: vectorize _svar2_region_max_ends (byte-identical)
- **svar2**: fuse variant decode, stream-merge from gather
- **svar2**: skip identity row-reorder for single-contig getitem
- **svar2**: read-bound getitem optimization results summary
- **svar2**: split_to_flat asm fix — hoist q=h/ploidy division out of hot loops (byte-identical)
- **svar2**: debug_assert guard for decode_variants_from_split get_unchecked invariant
- **svar2**: decode_variants_from_split asm fix — hoist q=h/ploidy div, unchecked present_bit (byte-identical)
- **svar2**: re-profile native layer after B1-B3; enumerate cargo-asm work-list
- **svar2**: compute the pos/ilen ragged reorder index once in variants decode
- **svar2**: pre-size split_to_flat + decode_variants_from_split allocations (byte-identical)
- **svar2**: skip redundant pre-reconstruct gather for deterministic haplotype reads
- **svar2**: native-layer baseline profile (perf DSO/symbol/callgraph + instr reference)
- **svar2**: Python-layer baseline profile (cProfile + pyinstrument)
- **svar2**: live read-bound Dataset.__getitem__ profiling driver + pyinstrument
- **ffi**: release the GIL around rayon parallel regions

## v0.36.0 (2026-06-28)

### Feat

- **rayon**: parallelize get_diffs_sparse + intervals_to_tracks (C3)
- **rayon**: parallelize shift_and_realign_tracks_sparse and tracks_to_intervals (Task C2)
- **rayon**: parallelize reconstruct_haplotypes_from_sparse with rayon batch parallelism
- delete numba backend — rust-only read path (Phase 5 W5)
- **rust**: fuse annotated+spliced haplotype reconstruction into one FFI crossing (Phase 5 W3)
- register rc_alleles dispatch (rust default, seqpro reference)
- **rust**: rc_alleles PyO3 wrapper + registration
- **rust**: rc_alleles_inplace core for variant-allele RC
- **rust**: debug_assert to_rc mask length in kernel RC blocks
- fold strand RC into rust kernels; numba post-pass retained as oracle
- **rust**: optional in-kernel RC for spliced haplotype kernel
- **rust**: optional in-kernel RC for annotated haplotype kernel
- **rust**: optional in-kernel reverse for track realign kernel
- **rust**: optional in-kernel RC for reconstruct_haplotypes_fused
- **rust**: optional in-kernel RC for get_reference
- **rust**: in-place reverse/reverse-complement primitives for read path
- **py**: assemble_variant_buffers numba oracle, rust shim, and dict parity harness
- **ffi**: assemble_variant_buffers_{u8,i32} pyfunctions
- **variants**: assemble_windows_mode (token windows + bare alleles)
- **variants**: assemble_variants_mode (alt/ref bytes + flank tokens)
- **variants**: add fetch_windows reference-read helper
- **variants**: add tokenize/slice_flanks/assemble_alt_window cores
- **ffi**: zero-copy boundary guard for sample-scale memmaps
- **migrate**: add gvl.migrate for 1.x AoS -> 2.0 SoA
- **open**: gate dataset open on format_version major
- **format**: store track intervals as struct-of-arrays (gvl 2.0)
- **intervals**: route intervals_to_tracks through backend dispatch (default rust)
- **ffi**: Rust intervals_to_tracks + ffi seam module
- **utils**: route splits_sum_le_value through backend dispatch (default rust)
- **ffi**: Rust splits_sum_le_value + ffi seam module
- **dispatch**: backend registry for Rust migration strangler window
- **ragged**: route to_padded through seqpro-core Rust bridge
- **rust**: consume seqpro-core via rlib; add ragged_to_padded bridge

### Fix

- **rayon**: debug_assert offset monotonicity in C1 carve; correct test comment
- **env**: keep conda numba pin (seqpro needs working libllvmlite); guard stays own-code
- **threads**: remove conditional numba import; update thread tests for pure-OS detection
- **test**: drop stale _recon_mod.intervals_to_tracks spy (B2 removed that import)
- **test**: restore generate_goldens regeneration; clean dead GVL_BACKEND in bench conftest (W5 B1)
- **reconstruct,tracks**: pad full tail in numba trailing-fill on ref overshoot
- **reconstruct**: pad full tail when ref exhausted, not from index 0
- **test**: add __init__.py to disambiguate test_write collision; ruff fmt
- **variants**: drop unused ArrayView2 import
- **indexing**: SpliceIndexer.parse_idx double-applies sample-subset map
- **intervals**: clip sub-query interval starts in both kernels (#242)
- **tracks**: clamp writable_ref when deletion extends past track end
- **reconstruct**: guard non-annotated parity test against numba SystemError; correct rayon-deferral comment
- **reconstruct**: strengthen SAFETY comments; rename batch test to match serial-only impl
- **reconstruct**: clamp writable_ref when ref_idx past contig end; skip numba annotated flake
- **reference**: revert padded_slice leniency — mirror numba's loud failure for start>=clen (parity twin)
- **test**: update stale _gather_v_idxs_ss import after Task 5 rename; lint/docstring cleanup
- **variants**: gather_rows must preserve data dtype (dosage/custom fields)
- **bench**: profile variants variable-length (with_len is meaningless for variants)
- **stub**: sync genvarloader.pyi — bigwig_intervals rename + intervals_to_tracks
- **test**: drop stale rv._rag access in flat_mode_equivalence after Ragged subclass refactor
- **dispatch**: guard isinstance(Ragged) sites for RaggedVariants subclass

### Refactor

- delete numba kernels; numpy fallbacks for #231 dtype paths
- **backend**: B2 — collapse backend-conditional branches; delete GVL_BACKEND/_active_backend
- **dispatch**: B1 — replace all get() call sites with direct rust calls, delete _dispatch
- **rust**: extract reverse::rc_row shared helper
- **write**: delete dead legacy track path + splits_sum_le_value
- drop unreachable spliced variant-RC guard
- route variant-allele RC through dispatched rc_alleles kernel
- **genotypes**: delete dead filter_af kernel + its dead test (superseded by inline numpy)
- **variants**: RaggedVariants subclasses Ragged, drop _rag composition

### Perf

- **rust**: fuse rc_alleles_inplace — 186→308 instrs (rc_row inlined), drop Vec<bool> alloc + rescan
- **rust**: tune reconstruct_haplotypes_from_sparse — 2839→1279 instrs, 0.655→0.589 rust÷numba
- **rust**: tune rc_flat_rows_inplace — 212→283 instrs (vectorized), 0.664→0.635 rust÷numba
- **rust**: tune assemble_alt_window — 518→727 asm lines (memcpy-expanded), 35→30 cmp/jae/imul, 1.146→0.835 ms/batch
- **rust**: tune slice_flanks — 389→429 total instrs (hot-path: byte-loop→memcpy), 2.115→1.136 ms/batch
- **rust**: tune shift_and_realign_tracks_sparse — 550→605 lines (3 do_slice calls→0 in hot path), ratio 1.178→1.179
- **rust**: tune tokenize — 16→4 hot instr/elem, 0.55→0.43 rust÷numba
- **rust**: tune intervals_to_tracks — 480→283 instrs, 0.628→0.624 rust÷numba
- **intervals**: paint tracks via raw contiguous slice
- **variants**: route windows/variants assembly through one rust call
- **ffi**: skip zero-init of fully-overwritten fused output buffers
- **haps**: cache FFI-ready sub-linear per-variant arrays
- **reconstruct**: fused spliced-haps __getitem__ kernel (dataset parity)
- **reconstruct**: fused annotated-haps __getitem__ kernel (dataset parity)
- **reference**: route Reference.fetch through rust get_reference; drop dead _fetch_* numba
- **tracks**: fused tracks __getitem__ kernel (dataset parity; throughput recorded)
- **reconstruct**: fused haplotypes __getitem__ kernel (dataset parity; throughput recorded)
- **intervals**: port tracks_to_intervals RLE numba->rust (parity, default rust)
- **tracks**: port shift_and_realign_tracks_sparse (parity, default rust)
- **tracks**: port apply_insertion_fill (4 strategies) core (cargo-tested)
- **tracks**: port xorshift64/hash4 PRNG (direct numba parity)
- **reconstruct**: port reconstruct_haplotypes_from_sparse batch (parity, default rust)
- **reconstruct**: port reconstruct_haplotype_from_sparse core (cargo-tested)
- **reference**: port get_reference numba->rust (parity, default rust)
- **reference**: port padded_slice numba->rust core (cargo-tested)
- **variants**: port _fill_empty_seq numba->rust (u8/i32, dtype-preserving)
- **variants**: port _fill_empty_scalar + _fill_empty_fixed numba->rust (dtype-preserving)
- **variants**: port _compact_keep numba->rust (i32/f32, dtype-preserving)
- **variants**: port _gather_alleles numba->rust (parity-gated)
- **variants**: port _gather_v_idxs(+_ss) numba->rust as gather_rows (parity)
- **genotypes**: port choose_exonic_variants numba->rust (parity-gated)
- **genotypes**: port get_diffs_sparse numba->rust (parity-gated)
- **roadmap**: capture getitem read-path baseline on Carter; Phase 0 ✅
- write/update (1kg) + getitem (profile.py) baseline drivers

## v0.35.0 (2026-06-23)

### Feat

- promote gvl.Table to public API; remove experimental subpackage
- route Table/annot writes through Rust; vectorize contig norm
- back gvl.Table with Rust COITrees engine; drop polars-bio
- **rust**: streaming Table writer + PyO3 RustTable methods
- **rust**: materialize ordered intervals from offsets
- **rust**: COITrees overlap count for RustTable
- **rust**: table interval store + RustTable::build
- warn when opening datasets with variant-truncated track windows (#233)

### Fix

- **rag-variants**: string-key field access + __getattr__ for record fields
- **rag-variants**: __getitem__ preserves leading fixed axes for slice/array indexing
- **rag-variants**: _share_offsets uses inner char offsets for opaque-string fields
- adapt GenVarLoader to rust-backed seqpro _core.Ragged backend
- un-skip annot e2e test; guard empty annot; prune dead Rust field
- floor track-write window at the input region (#233 follow-up)

### Refactor

- **write**: drop unreachable nomask branch; defensive max init; test empty-group region max
- **write**: per-region max + concat without awkward
- **torch**: to_nested_tensor accepts _core.Ragged only
- **chunked**: detect RaggedVariants by type, not ak.Array
- **flat-variants**: build RaggedVariants via _core.Ragged
- **haps**: allele layout returns _core.Ragged; AF filter without awkward
- **splice**: splice_map as _core.Ragged; drop awkward aggregations
- **ragged**: prepend_pad_itv via seqpro.rag.concatenate; drop awkward RC helpers
- **shm**: serialize RaggedVariants via _core buffers (no awkward)
- **rag-variants**: nested-tensor batch from char-view buffers; drop awkward walker
- **rag-variants**: pad via seqpro.rag.concatenate (empty-group sentinels)
- **rag-variants**: rc_ via flat allele-level reverse_complement_masked
- **rag-variants**: to_packed via record Ragged; drop awkward packing helpers
- **rag-variants**: record-Ragged wrapper skeleton (construction, access, indexing)

### Perf

- vectorize _ragged_stack_tracks (remove per-batch Python loop on interval hot path)

## v0.34.0 (2026-06-19)

### Feat

- route annotation bigWig writes through rust behind switch
- route per-sample bigWig writes through rust behind GVL_RUST_BIGWIG_WRITE
- PyO3 binding for bigwig_write_track
- rust single-pass streaming bigWig write_track
- gather custom FORMAT fields into RaggedVariants like dosage (#231)
- **haps**: load custom FORMAT fields into Haps.var_field_data (#231)
- discover genoray custom FORMAT fields in available_var_fields (#231)

### Fix

- silence E402 for required sys.path bootstrap in bench corpus builder
- surface bigWig write_track I/O and contig errors as PyRuntimeError instead of panic
- off-by-one in bigWig interval start collapsed wide annot tracks (#233)
- resolve svar override path in _lazy_load_custom_fields (#231)

### Refactor

- make rust the default bigWig write path; delete legacy + switch

## v0.33.0 (2026-06-18)

### Feat

- realign_tracks setting decouples track re-alignment from seq mode
- flat interval reconstruction via FlatIntervals
- add FlatIntervals flat-buffer interval container

### Fix

- update RefTracks→SeqsTracks unit tests; pin flat seqs; trim dead union

### Refactor

- generalize RefTracks into SeqsTracks (seqs + un-realigned tracks)

## v0.32.0 (2026-06-17)

### Feat

- add gvl.update for atomic post-hoc track addition
- parallelize gvl.write over track categories (variants first)
- gvl.write accepts annot_tracks
- polars-bio annotation extraction + bigwig annot source

### Fix

- guard duplicate track names in update; flat_ends symmetry; test polish
- restore DATASET_FORMAT_VERSION attribute docstring placement
- pyrefly search-path resolves local source; drop stale ignore and unused import

### Refactor

- remove Dataset.write_annot_tracks and _annot_to_intervals
- _write_track takes explicit out_dir; add _write_ragged_intervals

## v0.31.0 (2026-06-15)

### Feat

- **table**: ship polars-bio as the `table` extra
- **table**: make gvl.Table an opt-in experimental feature

### Fix

- **write**: raise clear ValueError when variant/track sample intersection is empty (#225)

## v0.30.0 (2026-06-14)

### Feat

- **dataset**: fold haplotypes into ploidy-1 union in variant decode (#222)
- **dataset**: reject haplotypes/annotated output under unphased_union (#222)
- **dataset**: report ploidy=1 and fold n_variants under unphased_union (#222)
- **dataset**: add unphased_union flag on Haps + with_settings (#222)

### Fix

- **dataset**: keep n_variants int32 under unphased_union fold (#222)

### Refactor

- **variants**: drop retired order-dependent germline-CCF inference (#222)

### Perf

- **threads**: tolerate malformed GVL_NUM_THREADS at import (#221)
- **variant-windows**: single fused fetch for both-window decode (#221)
- **flanks**: fuse 3 ref-window fetches into 1 via flank slicing (#221)
- **reference**: dispatch get_reference kernel serial/parallel (#221)
- **reference**: dispatch fetch kernel serial/parallel by per-thread bytes (#221)
- **threads**: cap numba workers to cgroup cores + add dispatch predicate (#221)

## v0.29.0 (2026-06-13)

### Feat

- **flat**: dummy padding for flank_tokens and variant-windows in get_variants_flat
- **flat**: thread unknown_token onto Haps for dummy token fill
- **flat**: fill_empty_groups fills flank_tokens with unknown_token
- **flat**: _FlatVariantWindows.fill_empty_groups (all-unknown_token dummy)
- **flat**: _fill_empty_fixed kernel for flank_tokens empty-row dummy fill
- **flat**: double_buffered carries flat buffers without awkward re-wrap
- **flat**: slice_chunk handles flat containers
- **flat**: shm write/read flat types (kind 1/2/3) without awkward
- **flat**: instance-axis __getitem__ on flat containers
- **flat**: with_settings(dummy_variant=...) + export DummyVariant + non-variant guard
- **flat**: Haps.dummy_variant + apply empty-group fill in get_variants_flat
- **flat**: DummyVariant + empty-group fill kernels + fill_empty_groups
- **flat**: export FlatVariantWindows and VarWindowOpt
- **flat**: VarWindowOpt-driven per-allele variant-windows (window|allele matrix)
- **flat**: VarWindowOpt + per-allele window/allele computation + optional window fields
- **flat**: register variant-windows kind end-to-end
- **flat**: attach flank_tokens / emit windows from get_variants_flat
- **flat**: ref/alt window assembly + tokenization
- **flat**: _FlatWindow + _FlatVariantWindows two-level token types
- **flat**: compute ride-along flank tokens from reference
- **flat**: thread flank_length + token LUT settings onto Haps
- **flat**: byte->int token LUT builder for flank tokenization
- **flat**: A flat variant decode (get_variants_flat) with no awkward
- **flat**: A0 flat passthrough for seqs/haps/annot/reference outputs
- **flat**: output_format field + with_output_format + QueryView.flat_output
- **flat**: export FlatRagged/FlatAnnotatedHaps/FlatVariants/FlatAlleles
- **flat**: _FlatVariants/_FlatAlleles types with to_ragged()

### Fix

- **torch**: reject variant-windows output over buffered transport up front
- **flat**: allow dummy_variant with variant-windows output kind
- **flat**: _fill_empty_seq preserves input dtype for token windows
- **flat**: reject flat+buffered variants with flank tokens at construction
- **flat**: harden _FlatVariants slice for flank_tokens; test polish
- **flat**: with_settings(dummy_variant=False) is a no-op on non-variant datasets
- **flat**: narrow _seqs to Haps before flank-field replace (pyrefly)
- **flat**: clear error for variant-windows + active tracks; drop dead alias
- **flat**: clear error for VarWindowOpt(ref='allele') on REF-less dataset
- **flat**: clearer splice-unsupported messages for variant-windows
- **flat**: windows reshape must keep ploidy dim ([1:-1] not [1:-2])
- **flat**: guard flank-without-LUT, document Haps fields, test validation paths
- **flat**: shape-driven _FlatAlleles.to_ragged fixes scalar-scalar squeeze byte-identity
- **flat**: _FlatAlleles.reshape re-appends ragged axis; docstrings + 2D-index test
- **flat**: add _FlatAlleles.squeeze so _FlatVariants.squeeze works

### Refactor

- **flat**: clarify flat-variant reader names; annotated shm round-trip test
- **flat**: retire awkward _get_variants; ragged variants decode via flat path
- **flat**: normalize _FlatVariants.reshape shape arg; drop redundant import

## v0.28.0 (2026-06-08)

### Feat

- **variants**: numba allele-pack kernel + layout decomposition for non-canonical views
- **write**: reject symbolic/breakend variants from SVAR inputs
- **write**: reject symbolic/breakend variants from PGEN inputs
- **write**: reject symbolic/breakend variants from VCF inputs
- **write**: add consolidated unsupported-variant validator

### Fix

- **variants**: rc_() on sliced/reordered views via materialized copy
- **variants**: to_packed() handles sliced/reordered alt/ref via numba kernel
- **open**: default to variants when genotypes have no reference
- **write**: validate VCF variants before creating output directory

## v0.27.0 (2026-06-05)

### Feat

- **_open**: validate dataset format version + integrity on open
- **_write**: atomic dataset creation + format_version in Metadata
- **_fasta_cache**: publish cache atomically via atomic_dir + locked double-check
- **_atomic**: add atomic_dir directory-publish primitive
- **fasta**: use .gvlfa cache module and accept .gvlfa input
- **_fasta_cache**: add ensure_cache orchestrator and dispatch
- **_fasta_cache**: migrate legacy .gvl caches by reusing bytes
- **_fasta_cache**: add build, load, and validity guards
- **_fasta_cache**: add source hints and three-way resolution
- **_fasta_cache**: add FastaCache models and fingerprint

### Fix

- **torch**: warn when BatchSampler overrides explicit batch_size
- **torch**: buffered modes honor drop_last=False
- **torch**: do not forward drop_last to DataLoader in default mode
- **chunked**: keep trailing partial batch in ChunkPlanner
- **test_fasta**: move mid-file imports to top (E402, CI lint)
- **_fasta_cache**: guard legacy migration against stale/truncated bytes
- **_fasta_cache**: raise on format-too-new sibling cache instead of silent downgrade

### Refactor

- **_write**: use plain with-atomic_dir; restore warnings filter; add atomicity + format_version on-disk tests
- **reference**: build cache via ensure_cache, accept .gvlfa
- **_fasta_cache**: fix progress bar advance and tighten load status type

## v0.26.0 (2026-06-01)

### Feat

- **query**: flat-aware getitem boundary (legacy Ragged still supported)
- **flat**: masked reverse/RC on flat buffers
- **flat**: _Flat numpy ragged transport (no awkward kernels)
- **write**: add _window_to_sparse dense->sparse dispatch helper
- **bench**: log CPU/system/microarch info for all benchmarks
- **bench**: add MiB/s bandwidth plot; trim 1KG regression test data
- **bench**: add 3x4 small-multiples results plot
- **bench**: add bench.py thread-pinned orchestration
- **bench**: add CSV header/append helpers
- **bench**: add per-cell measurement protocol
- **bench**: add exact output-bytes table helper
- **bench**: add BED resize + per-region-length dataset prep
- **bench**: enumerate deduped dataloader bench cells
- **bench**: scaffold dataloader bench axis constants
- mode='double_buffered' dataloader happy path
- **producer**: subprocess entrypoint for double_buffered mode
- **shm**: Ragged and RaggedVariants serialization
- **shm**: hand-rolled slot header + dense round-trip
- mode='buffered' dataloader
- **chunked**: ChunkPlanner and slice_chunk
- **dataset**: _output_bytes_per_instance tracks branch
- **dataset**: _output_bytes_per_instance variants branch with var_fields
- **dataset**: _output_bytes_per_instance annotated branch
- **dataset**: _output_bytes_per_instance reference + haplotypes
- **haps**: add _allele_bytes_sum for exact variant footprint
- **dataset**: with_settings lazily loads new var_fields
- **open**: Dataset.open accepts var_fields, forwards to Haps.from_path
- **haps**: from_path honors var_fields for lazy info+dosage loading
- **haps**: _Variants.load_info lazily extends info dict
- **haps**: _Variants.from_table accepts info_fields filter
- **haps**: add _Variants.available_info_fields schema peek
- **reconstruct**: promote view-state to explicit _seqs_kind field
- **reconstruct**: add _build_reconstructor factory
- **splice**: Tracks._call_float32 accepts SplicePlan
- **splice**: Haps._get_haplotypes accepts SplicePlan
- **splice**: Ref.__call__ accepts optional SplicePlan for zero-copy spliced layout
- **splice**: add SplicePlan + build_splice_plan helper
- **refds**: support with_settings(splice_info) and spliced subset_to
- **refds**: implement spliced __getitem__ via SpliceMap + _cat_length
- **refds**: add splice_info field and is_spliced/spliced_regions
- **splice**: add sample-agnostic SpliceMap

### Fix

- **write**: handle empty regions in no-extend VCF path; assert chunk/index alignment
- **table**: temporarily disable gvl.Table to avoid polars-bio segfault
- **double_buffered**: release producer+shm per loader, not at process exit
- **double_buffered**: serialize RaggedAnnotatedHaps (annotated output)
- **double_buffered**: size shm slots for serialized ragged footprint
- **bench**: open datasets with hg38 reference; revert out-of-scope _open.py change
- **double_buffered**: replay all Dataset settings in producer subprocess
- **sitesonly**: use correct genoray VCF.get_record_info kwargs (fields= not attrs=)
- **ragged**: to_padded numeric branch handles clip=True RegularArray output
- **torch**: forward generator from DataLoader through to RandomSampler for reproducible shuffle
- **dataset**: with_settings(rng=...) maps to _rng dataclass field
- inline offset computation in filter_af 2-D path; reorder test_torch imports
- **rag_variants**: accept positional axis arg in RaggedVariants.squeeze
- **haps**: gate dosage output by var_fields (#191)
- **utils**: copy read-only inputs in idx_like_to_array
- **types**: annotate Fasta.pad as bytes | None
- **Dataset.open**: promote to haplotypes before with_settings(splice_info)
- **choose_exonic_variants**: use (2, n_slices) indexing for 2-D offsets
- **with_settings**: propagate var_filter to _recon, preserving kind

### Refactor

- **variants**: remove orphaned _rc_helper/_rc_numba_helper
- **haps**: extract _build_allele_layout/_alt_layout_parts helpers
- **query**: overloads for reverse_complement_ragged/pad match flat runtime contract
- **flat**: document + guard reverse_masked comp as DNA-RC mode selector
- **write**: assemble full PGEN windows, dispatch via _window_to_sparse, fix max_ends
- **write**: assemble full VCF windows, dispatch via _window_to_sparse, fix max_ends
- trim dead code and over-commenting per CLAUDE.md
- **types**: remove stale type:ignore and annotate the rest
- **naming**: rename SplicePlan.perm -> SplicePlan.permutation
- **naming**: standardize geno_offset_idxs -> geno_offset_idx
- **naming**: rename rsp_idx -> region_sample_ploid_idx
- **dataset**: split _reconstruct.py + extract _query.py via QueryView (PR6)
- **reconstruct**: delete dead body of write_transformed_track + add roadmap
- **reconstruct**: ReconstructionRequest + restructure _get_haplotypes
- **open**: extract OpenRequest + decompose Dataset.open
- **write**: extract shared phased-chunked writer for VCF/PGEN
- **impl**: migrate _impl.py from attrs to stdlib dataclass
- **reconstruct**: migrate _reconstruct.py from attrs to stdlib dataclass
- **reference**: migrate _reference.py from attrs to stdlib dataclass
- **indexing**: migrate _indexing.py from attrs to stdlib dataclass
- **splice**: migrate _splice.py from attrs to stdlib dataclass
- **insertion-fill**: migrate _insertion_fill.py from attrs to stdlib dataclass
- **ragged**: migrate _ragged.py from attrs to stdlib dataclass
- **variants**: migrate _records.py from attrs to stdlib dataclass
- **types**: migrate _types.py from attrs to stdlib dataclass
- **impl**: route remaining _recon construction/checks through view-state
- **impl**: sequence_type returns the _seqs_kind field directly
- **impl**: collapse with_settings _recon propagation via factory
- **impl**: simplify with_tracks via factory + active_tracks check
- **impl**: simplify with_seqs via _seqs_kind + factory
- **impl**: route Dataset.open construction through factory
- **splice**: Dataset spliced path uses SplicePlan
- **splice**: RefDataset spliced path uses SplicePlan
- **splice**: compose SpliceIndexer from SpliceMap + DatasetIndexer
- **splice**: annotate SpliceMap method signatures
- **splice**: clean up _splice imports per review
- **splice**: move _cat_length helpers to _splice module
- **Dataset.open**: delegate splice_info/var_filter to with_settings

### Perf

- **haps**: seqpro to_packed for _allele_bytes_sum gather
- **variants**: field-wise RaggedVariants.to_packed (seqpro + layout rebuild)
- **variants**: flat in-place rc_ via seqpro reverse_complement_masked
- **variants**: seqpro to_packed for allele/genotype/dosage gathers
- **getitem**: remove dead legacy branches + guard awkward out of hot path + A/B write-up
- **variants**: documented awkward-native limit for RaggedVariants (Task 10)
- **splice**: flat-buffer spliced reconstruction + _regroup (Task 9)
- **reconstruct**: _Flat tracks in HapsTracks; RefTracks flat via leaves
- **ref**: return _Flat from reference reconstruction
- **haps**: return _Flat / _FlatAnnotatedHaps from reconstruction
- **tracks**: return _Flat from float32 reconstruction
- **bench**: 10x profiling iterations (N_BATCHES=2000) + sudo py-spy script
- **ragged**: delegate to_padded to seqpro 0.13 flat-buffer kernel
- **rc**: flat-buffer reverse-complement via seqpro 0.12.1
- **bench**: open hg38 reference as memmap (in_memory=False)

## v0.25.0 (2026-05-21)

### Feat

- add migrate_svar_link for upgrading legacy datasets
- **dataset**: wire svar_link resolver into Haps.from_path; Dataset.open(svar=)
- **dataset**: add _resolve_svar and _verify_fingerprint
- **write**: record SvarLink in metadata, drop link.svar symlink
- **dataset**: add SvarLink / SvarFingerprint pydantic models
- **write**: subtract genoray nbytes from max_mem; warn when index dominates

### Fix

- ndim guard on geno_offsets in choose_exonic_variants second loop
- **write**: clarify max_mem docstring and skip index-accounting log for SparseVar
- **write**: eager-load variant index for accurate max_mem accounting

### Refactor

- **dataset**: switch Haps.from_path version compare to SemanticVersion
- **dataset**: use SemanticVersion in Metadata, add svar_link field

## v0.24.1 (2026-05-13)

### Fix

- bump genoray, VCF bug

## v0.24.0 (2026-05-12)

### Feat

- Dataset.with_insertion_fill + public API exports
- route per-track insertion fill into HapsTracks kernel call
- per-track insertion-fill on Tracks reconstructor
- kernel-level insertion-fill strategy dispatch
- add InsertionFill strategy classes and lowering helper

### Fix

- bump genoray
- **insertion-fill**: strengthen tests, Self return type, clearer error
- **insertion-fill**: lazy fallback to Repeat5p for unpopulated insertion_fill
- **insertion-fill**: derive base_seed from full idx array, use full uint64 range
- **insertion-fill**: require params, document fallback, broaden flank-sample tests
- **insertion-fill**: non-instantiable base, tighter MAX_PARAMS, add test coverage

## v0.23.1 (2026-05-11)

### Fix

- **perf**: benchmarks
- **perf**: bench gvl.Table query algs
- **perf**: use single polars-bio overlap (no xprod) in gvl.Table
- types

### Refactor

- **perf**: vectorize scatter, use replace_strict and lexsort in gvl.Table

## 0.23.0 (2026-05-09)

### Feat

- generalize gvl.write() to accept Table tracks
- rename write() param bigwigs= -> tracks=, support mixed sequences
- Table._intervals_from_offsets via polars_bio.overlap
- Table.count_intervals via polars_bio.count_overlaps
- add Table.from_path for csv/tsv/parquet/arrow files
- add Table skeleton with long-form DataFrame init
- add IntervalTrack Protocol for unified track sources
- export get_splice_bed from package root
- add get_splice_bed for GTF→splicing-BED conversion

### Fix

- normalize contig names in Table; correct unavail set warning
- cast chrom and strand to Utf8 in get_splice_bed

### Refactor

- rename _write_bigwigs -> _write_track
- tighten IntervalTrack Protocol annotation and docstring

## 0.22.3 (2026-05-08)

### Fix

- **ci**: exclude _impl.py from debug-statements hook (match syntax)
- **deps**: bump seqpro to 0.11.0 and genoray to 2.3.0
- **_utils**: handle Categorical strand in bed_to_regions

## 0.22.2 (2026-04-28)

### Fix

- make tbb and pyomp optional dependencies

## 0.22.1 (2026-04-22)

### Fix

- skip overlapping variants in get_diffs_sparse to match reconstruction logic

## 0.22.0 (2026-04-20)

### Fix

- scope RUSTFLAGS rpath to osx-arm64 only
- support osx-arm64, add contributing instructions
- enable cargo test for PyO3 extension crate
- correct ploidy interleaving in _cat_length
- pack ak.where results in _rc to prevent buffer leak

## 0.21.4 (2026-03-26)

### Fix

- chained subset_to y str names

## 0.21.3 (2026-03-25)

### Fix

- repeated subset_to

## 0.21.2 (2026-03-17)

### Fix

- repeated subset_to
- bump genoray

## 0.21.1 (2026-03-09)

### Fix

- bump genoray

## 0.21.0 (2026-02-26)

### Feat

- add option to extend lengths or not for gvl.write() fix: contig normalization

### Fix

- add cli as optional dependency

## 0.20.0 (2026-02-05)

### Feat

- support python 3.13
- upgrade to genoray 2

### Fix

- numba weirdness

## 0.19.1 (2025-12-20)

### Fix

- **perf**: upgrade genoray for (much) faster writes. test: idempotent fixutres in test_ds_haps

## 0.19.0 (2025-12-03)

### Feat

- allow subsetting by region name. fix: convert eligible ak.Array to sp.rag.Ragged for gvl.RaggedVariants whenever possible

## 0.18.3 (2025-11-09)

### Fix

- **perf**: faster reverse complementing

## 0.18.2 (2025-11-03)

### Fix

- correctly parse and load variant fields (skip duplicates)
- use ak.str.length instead of ak.num to get ref and alt lengths. docs: shape docstring

## 0.18.1 (2025-10-23)

### Fix

- track file format version

## 0.18.0 (2025-10-22)

### Feat

- make RaggedVariants an Awkward Array subclass supporting arbitrary additional fields.

## 0.17.0 (2025-08-22)

### Feat

- use new seqpro.Ragged interface
- method to obtain the number of variants per region,sample,haplotype.
- support for reverse complementing alt alleles of RaggedVariants
- ragvariant methods for pytorch, fix squeeze for scalar indexing, upstream genoray fix for extending genotypes from PGEN, (perf) batched contig normalization
- subsetting for RefDataset

### Fix

- right shape for double slice indexing
- shape/broadcasting bug for reverse complementing variants
- **perf**: breaking changes to ragged data layout from seqpro to eliminate copies when converting non-contiguous ragged data to/from awkward arrays.
- when ref not passed to Dataset.open, emit a warning instead of error and let ds return raggedvariants
- refdataset transforms with indices

## 0.16.0 (2025-06-05)

### Feat

- make DatasetWithSites return both wild-type and mutant haplotypes

### Fix

- transform not applied when dataset returns single item. docs: add basenji2 evaluation
- use genoray>=0.12. docs: basenji2 eval
- ensure samples are re-ordered by subset_to if necessary
- Let GVL recognize bgz-compressed VCFs
- pad ref_coords with max value for dtype to ensure ref coords are sorted
- remove transform arg for dummy dataset
- finish deprecating the transform setting on Dataset, which was moved to dataloading functionality
- PR #101, ensure variable length output corresponds to ArrayDataset
- update genoray pixi version
- permit ragged output for dataloading, emitting a warning instead of raising an error
- constrain genoray for breaking changes
- make sure exonic filter gets applied. style: adhere to pre-commit
- exons are already in reverse order for negative stranded genes
- torch dataset issues
- bump seqpro to 0.4.2

## 0.15.0 (2025-05-23)

### Feat

- add reference property to Dataset and add path attribute to Reference
- add RefDataset to work with one or more reference genomes. Also change internal indexing to never materialize a full dataset index, dramatically reducing memory usage to support datasets with 1M+ regions. BREAKING CHANGE: move returning indices and transforms to torch API, since these features are generally unnecessary for non-dataloading contexts.
- sites-only changes for QoL. fix: consider output length < region length for sites overlap
- allow tracks to pass-through dataset with sites since SNPs have no affect on them
- **wip**: pad ragged annotated ref coords with max dtype value. pass sanity checks.
- **wip**: change ref_coord annotation so that right-pad values have position MAX_I32
- type-safe Dataset, passes all tests.
- refactor Dataset implementation to be (almost) fully type-safe.
- **wip**: sites-only variants
- **wip**: use sp.bed functions.
- **wip**: small updates
- apply sites-only SNPs, filtering non-SNPs out from VCFs.
- sites-only classes, intersecting them with Datasets, and obtaining information necessary to apply variants.
- add annot track to dummy dataset
- **wip**: initial implementation for read/write annotation tracks, incorporating them along the track dimension.
- deprecate unphased variants
- **wip**: dosages/CCFs on ragged variants
- prototype of returning ragged variants from Dataset

### Fix

- shape of single item from RefDataset
- update init for seqpro bump
- bump seqpro to 0.4.0 which includes basic gtf ops
- update dummy dataset for changes to Reference. docs: add more docstrings
- virtual indexing for splice indexer
- jittering by folding it into data (re)construction
- contig offset mapping for in-memory reference and incrementing offset when writing cache
- bump genoray version to handle unsorted PVAR contigs
- bump genoray version for filtered PGEN fix
- ensure annot tracks match on-disk ordering
- update for internal breaking changes
- check for SNPs
- bump genoray so bioconda pgenlib is valid
- pass all tests
- internal breaking changes
- treat POS as 1-based to match VCF spec
- type annotations
- type annotation
- contig naming for reference fasta.
- contig normalization
- pass all tests.
- pass tests.
- pass tests.
- Dataset.open returns highest complexity ds by default (haps + all tracks, sorted).
- use pandera polars not pandas
- correct manipulation of active tracks
- dummy dataset
- wrong germline ccfs for 3rd germline variant and beyond
- wrong geno path
- parsing SVAR metadata, bump genoray

### Refactor

- use genoray

## 0.14.4 (2025-05-12)

### Fix

- data corruption when rc_helper is parallelized

## 0.14.3 (2025-05-10)

### Fix

- data corruption when rc_helper is parallelized
- bump genoray to 0.10.3
- bounds checking on ds regions vs. reference contig lengths
- map contig names appropriately for bounds checking on ds regions + ref

## 0.14.2 (2025-05-08)

### Fix

- unpack tuple for contig names when writing PGEN
- **wip**: handle queries on contigs that do not exist in source variants
- remove print statement gvl write

### Refactor

- remove dead code

## 0.14.1 (2025-05-02)

### Fix

- wrong assumed shapes when checking regions with no variants

## 0.14.0 (2025-05-01)

### Feat

- expose the Reference class and allow it to be passed to Dataset.open to avoid data duplication. feat: begin work for returning variant info
- SVAR support passes all tests
- expose the Reference class and allow it to be passed to Dataset.open to avoid data duplication. feat: begin work for returning variant info

### Fix

- dummy data
- dummy data with Ragged sparsegenotypes
- continue migrating to seqpro Ragged, enable logger at module level, add warnings about potential reference genome mismatches
- add spanning dels to test and fix hap ilens for this case
- dummy data
- dummy data with Ragged sparsegenotypes

## 0.13.0 (2025-04-30)

### Feat

- SVAR support passes all tests
- SVAR support passes all tests
- SVAR support passes all tests

### Fix

- continue migrating to seqpro Ragged, enable logger at module level, add warnings about potential reference genome mismatches
- add spanning dels to test and fix hap ilens for this case
- continue migrating to seqpro Ragged, enable logger at module level, add warnings about potential reference genome mismatches
- add spanning dels to test and fix hap ilens for this case
- variant index -> variant info mapping
- add spanning dels to test and fix hap ilens for this case
- parsing splice info and returning single item instead of list
- update spliced_bed in with_settings for splice_info

## 0.12.0 (2025-04-18)

### Feat

- remove Variants from public API. lets variants be a path and automatically infer if it is a VCF or PGEN
- automatically write or update genoray VCF index to be GVL compatible during write
- use genoray for variant I/O

## 0.11.0 (2025-04-09)

### Feat

- change format of variant file indices so they can be one file, change naming to add .gvi extension to source.

### Refactor

- let starts and ends be optional for variant queries

## 0.10.8 (2025-04-08)

### Fix

- reverse helper wrong when parallel=True
- reverse helper wrong when parallel=True

## 0.10.7 (2025-04-04)

### Fix

- pass all tests.

## 0.10.6 (2025-04-04)

### Feat

- add members to conveniently inspect dataset splicing info.
- move indices and transformation to torch dataset/dataloader API since these are generally never needed outside that context. feat: fully functional zero-copy splicing mechanics. fix: bug in rev and rev comp causing garbage output.

### Fix

- bug in rev and rev comp causing garbage output for negative stranded data.
- __getitem__ type annotations for StrIdx
- spliced i2d_map

## 0.10.5 (2025-04-01)

### Fix

- (breaks experimental API) rename dosage to CCF and adjust alg to handle missing CCF from e.g. germline variants.

## 0.10.4 (2025-04-01)

### Fix

- hotfix for indexer usage

## 0.10.3 (2025-04-01)

### Fix

- shape of dataset return values.

## 0.10.2 (2025-04-01)

### Fix

- pass relevant tests.
- faster VCF reading.

## 0.10.1 (2025-03-25)

### Fix

- bump polars version, breaking changes upstream.

## 0.10.0 (2025-03-21)

### Feat

- type-safe Dataset, passes all tests.
- refactor Dataset implementation to be (almost) fully type-safe.
- **wip**: testing spliced return values
- initial prototype for splicing.

### Fix

- Dataset.open returns highest complexity ds by default (haps + all tracks, sorted).

## 0.9.0 (2025-03-06)

### Feat

- option to return ragged data from gvl.Dataset. output_length is set dynamically. fix: hap reconstruction matches bcftools. change default for Dataset.deterministic from False to True. change track output from a list of arrays to having a track dimension i.e. from shape (b [p] l) to (b t [p] l). docs: add dataset.md, faq.md and overhaul geuvadis.ipynb to be simpler and reflect changes in API.

## 0.8.1 (2025-02-12)

### Fix

- incorrect mask from get_keep_mask_for_length (#37)

## 0.8.0 (2025-02-05)

### Feat

- sequence annotations

## v0.7.3 (2025-01-27)

### Feat

- allow subset_to() to accept boolean masks and polars Series
- allow subset_to() to accept boolean masks and polars Series

### Fix

- add test for subset_to
- add test for subset_to
- update tests to match internal API changes
- update tests to match internal API changes
- bug in mark_keep_variants with spanning deletions.

## v0.7.2 (2025-01-26)

### Fix

- change loop order to only open files once.
- respect memory limits when writing bigwig data.
- online docs notebook syntax highlightning
- better docs.

## v0.7.1 (2025-01-17)

### Fix

- bump version
- scalar dataset indexing, region_indices order, updated docs, hotfixes

## v0.37.0 (2026-07-14)

### BREAKING CHANGE

- requires genoray>=3; VCF/PGEN _chunk_ranges_with_length now
both yield (data, end, chunk_idxs).

### Feat

- **svar2**: route INFO/FORMAT fields into variant-windows output
- **svar2**: route INFO/FORMAT fields into RaggedVariants
- **svar2**: discover store INFO/FORMAT fields and skip SVAR1 lazy-loading
- **svar2**: decode_variants_from_svar2_readbound returns INFO/FORMAT field buffers
- **svar2**: field-byte gather with vk_src/dense provenance in split decode
- **svar2**: Svar2Store retains store_path for field-sidecar paths
- adopt genoray 3.0.0 API (privatized SVAR2 FFI, available_samples, no Reader, ContigNormalizer moved)
- consume reconciled genoray chunk_idxs contract (genoray 3.0)
- **svar2**: unphased_union for variant-windows (ploidy-1 fold)
- **svar2**: unphased_union for variants mode (ploidy-1 fold)
- **svar2**: variant-windows read path (ref=window, alt window/allele)
- **dataset**: svar2 haplotype-realigned tracks via HapsTracks
- **dataset**: Svar2Haps reconstructor + svar2 read dispatch (haplotypes, variants)
- **rust**: read-bound svar2 per-hap diffs FFI (for jitter shift computation)
- **rust**: read-bound svar2 variants/variant-windows decode
- **rust**: read-bound svar2 track re-alignment kernel
- **svar2**: read-bound haplotype kernel (one all-Rust FFI call)
- **rust**: link genoray_core (query-only) + Svar2Store pyclass
- **write**: _write_from_svar2 6-array ranges cache + dispatch
- **dataset**: Svar2Link resolution/fingerprint + Metadata.svar2_link
- **svar2**: additive Python SVAR2 reconstruction adapter (gvl M6b)
- **svar2**: PyO3 fused wrappers for two-source reconstruct/realign (gvl M6b)
- **svar2**: two-source track realign driver (gvl M6b)
- **svar2**: two-source reconstruct driver via closure source (gvl M6b)
- **svar2**: per-hap var_key⋈dense merge + key decode source (gvl M6b)
- **threads**: add GVL_FORCE_PARALLEL to bypass the size gate

### Fix

- **svar2**: global fill-seed for multi-contig FlankSample tracks (#267)
- **svar2**: raise (not assert) on max_ends packing-width overflow
- **svar2**: pack bounded tie-break in max_ends key (fix >2Mb overflow)
- **svar2**: reject extend_to_length=False for .svar2 sources
- **svar2**: drop over-strict anchor region guard; assert at read site
- **svar2**: raise PyValueError on non-contiguous / OOB Python input
- **svar2**: guard serial unsafe carve path with monotonicity debug_assert
- **svar2**: validate open(var_fields=), size buffered output, de-degenerate oracle
- **svar2**: honor Dataset.open(var_fields=) and cover multi-contig windows fields
- **write**: copy variant index across filesystems on EXDEV
- **dataset**: guard svar2 FlankSample multi-contig + annotated tracks
- **dataset**: svar2 min_af/max_af guard + variants jitter guard + coverage
- **svar2**: byte-size split_to_flat presence buffer; cover dense_snp + byte boundary
- **threads**: overwrite ambient RAYON_NUM_THREADS with resolved cap (#263)
- **threads**: honor CFS cpu quota in CPU detection (#263)

### Refactor

- **svar2**: hoist shared present_bit to svar2::present_bit
- **svar2**: drop dead annot_* capability from readbound haps kernel
- **svar2**: move test-only oracles out of the shipped package
- **svar2**: drop unused region_starts from the ranges cache
- **svar2**: migrate gvl read-bound Rust to genoray Range<usize> API
- **svar2**: adopt genoray HapRanges for gather_haps_readbound
- **svar2**: hoist Any import + document union guard omission
- **dataset**: retire svar2 live overlap_batch dispatch (oracle-only)

### Perf

- **svar2**: vectorize _svar2_region_max_ends (byte-identical)
- **svar2**: fuse variant decode, stream-merge from gather
- **svar2**: skip identity row-reorder for single-contig getitem
- **svar2**: read-bound getitem optimization results summary
- **svar2**: split_to_flat asm fix — hoist q=h/ploidy division out of hot loops (byte-identical)
- **svar2**: debug_assert guard for decode_variants_from_split get_unchecked invariant
- **svar2**: decode_variants_from_split asm fix — hoist q=h/ploidy div, unchecked present_bit (byte-identical)
- **svar2**: re-profile native layer after B1-B3; enumerate cargo-asm work-list
- **svar2**: compute the pos/ilen ragged reorder index once in variants decode
- **svar2**: pre-size split_to_flat + decode_variants_from_split allocations (byte-identical)
- **svar2**: skip redundant pre-reconstruct gather for deterministic haplotype reads
- **svar2**: native-layer baseline profile (perf DSO/symbol/callgraph + instr reference)
- **svar2**: Python-layer baseline profile (cProfile + pyinstrument)
- **svar2**: live read-bound Dataset.__getitem__ profiling driver + pyinstrument
- **ffi**: release the GIL around rayon parallel regions

## v0.36.0 (2026-06-28)

### Feat

- **rayon**: parallelize get_diffs_sparse + intervals_to_tracks (C3)
- **rayon**: parallelize shift_and_realign_tracks_sparse and tracks_to_intervals (Task C2)
- **rayon**: parallelize reconstruct_haplotypes_from_sparse with rayon batch parallelism
- delete numba backend — rust-only read path (Phase 5 W5)
- **rust**: fuse annotated+spliced haplotype reconstruction into one FFI crossing (Phase 5 W3)
- register rc_alleles dispatch (rust default, seqpro reference)
- **rust**: rc_alleles PyO3 wrapper + registration
- **rust**: rc_alleles_inplace core for variant-allele RC
- **rust**: debug_assert to_rc mask length in kernel RC blocks
- fold strand RC into rust kernels; numba post-pass retained as oracle
- **rust**: optional in-kernel RC for spliced haplotype kernel
- **rust**: optional in-kernel RC for annotated haplotype kernel
- **rust**: optional in-kernel reverse for track realign kernel
- **rust**: optional in-kernel RC for reconstruct_haplotypes_fused
- **rust**: optional in-kernel RC for get_reference
- **rust**: in-place reverse/reverse-complement primitives for read path
- **py**: assemble_variant_buffers numba oracle, rust shim, and dict parity harness
- **ffi**: assemble_variant_buffers_{u8,i32} pyfunctions
- **variants**: assemble_windows_mode (token windows + bare alleles)
- **variants**: assemble_variants_mode (alt/ref bytes + flank tokens)
- **variants**: add fetch_windows reference-read helper
- **variants**: add tokenize/slice_flanks/assemble_alt_window cores
- **ffi**: zero-copy boundary guard for sample-scale memmaps
- **migrate**: add gvl.migrate for 1.x AoS -> 2.0 SoA
- **open**: gate dataset open on format_version major
- **format**: store track intervals as struct-of-arrays (gvl 2.0)
- **intervals**: route intervals_to_tracks through backend dispatch (default rust)
- **ffi**: Rust intervals_to_tracks + ffi seam module
- **utils**: route splits_sum_le_value through backend dispatch (default rust)
- **ffi**: Rust splits_sum_le_value + ffi seam module
- **dispatch**: backend registry for Rust migration strangler window
- **ragged**: route to_padded through seqpro-core Rust bridge
- **rust**: consume seqpro-core via rlib; add ragged_to_padded bridge

### Fix

- **rayon**: debug_assert offset monotonicity in C1 carve; correct test comment
- **env**: keep conda numba pin (seqpro needs working libllvmlite); guard stays own-code
- **threads**: remove conditional numba import; update thread tests for pure-OS detection
- **test**: drop stale _recon_mod.intervals_to_tracks spy (B2 removed that import)
- **test**: restore generate_goldens regeneration; clean dead GVL_BACKEND in bench conftest (W5 B1)
- **reconstruct,tracks**: pad full tail in numba trailing-fill on ref overshoot
- **reconstruct**: pad full tail when ref exhausted, not from index 0
- **test**: add __init__.py to disambiguate test_write collision; ruff fmt
- **variants**: drop unused ArrayView2 import
- **indexing**: SpliceIndexer.parse_idx double-applies sample-subset map
- **intervals**: clip sub-query interval starts in both kernels (#242)
- **tracks**: clamp writable_ref when deletion extends past track end
- **reconstruct**: guard non-annotated parity test against numba SystemError; correct rayon-deferral comment
- **reconstruct**: strengthen SAFETY comments; rename batch test to match serial-only impl
- **reconstruct**: clamp writable_ref when ref_idx past contig end; skip numba annotated flake
- **reference**: revert padded_slice leniency — mirror numba's loud failure for start>=clen (parity twin)
- **test**: update stale _gather_v_idxs_ss import after Task 5 rename; lint/docstring cleanup
- **variants**: gather_rows must preserve data dtype (dosage/custom fields)
- **bench**: profile variants variable-length (with_len is meaningless for variants)
- **stub**: sync genvarloader.pyi — bigwig_intervals rename + intervals_to_tracks
- **test**: drop stale rv._rag access in flat_mode_equivalence after Ragged subclass refactor
- **dispatch**: guard isinstance(Ragged) sites for RaggedVariants subclass

### Refactor

- delete numba kernels; numpy fallbacks for #231 dtype paths
- **backend**: B2 — collapse backend-conditional branches; delete GVL_BACKEND/_active_backend
- **dispatch**: B1 — replace all get() call sites with direct rust calls, delete _dispatch
- **rust**: extract reverse::rc_row shared helper
- **write**: delete dead legacy track path + splits_sum_le_value
- drop unreachable spliced variant-RC guard
- route variant-allele RC through dispatched rc_alleles kernel
- **genotypes**: delete dead filter_af kernel + its dead test (superseded by inline numpy)
- **variants**: RaggedVariants subclasses Ragged, drop _rag composition

### Perf

- **rust**: fuse rc_alleles_inplace — 186→308 instrs (rc_row inlined), drop Vec<bool> alloc + rescan
- **rust**: tune reconstruct_haplotypes_from_sparse — 2839→1279 instrs, 0.655→0.589 rust÷numba
- **rust**: tune rc_flat_rows_inplace — 212→283 instrs (vectorized), 0.664→0.635 rust÷numba
- **rust**: tune assemble_alt_window — 518→727 asm lines (memcpy-expanded), 35→30 cmp/jae/imul, 1.146→0.835 ms/batch
- **rust**: tune slice_flanks — 389→429 total instrs (hot-path: byte-loop→memcpy), 2.115→1.136 ms/batch
- **rust**: tune shift_and_realign_tracks_sparse — 550→605 lines (3 do_slice calls→0 in hot path), ratio 1.178→1.179
- **rust**: tune tokenize — 16→4 hot instr/elem, 0.55→0.43 rust÷numba
- **rust**: tune intervals_to_tracks — 480→283 instrs, 0.628→0.624 rust÷numba
- **intervals**: paint tracks via raw contiguous slice
- **variants**: route windows/variants assembly through one rust call
- **ffi**: skip zero-init of fully-overwritten fused output buffers
- **haps**: cache FFI-ready sub-linear per-variant arrays
- **reconstruct**: fused spliced-haps __getitem__ kernel (dataset parity)
- **reconstruct**: fused annotated-haps __getitem__ kernel (dataset parity)
- **reference**: route Reference.fetch through rust get_reference; drop dead _fetch_* numba
- **tracks**: fused tracks __getitem__ kernel (dataset parity; throughput recorded)
- **reconstruct**: fused haplotypes __getitem__ kernel (dataset parity; throughput recorded)
- **intervals**: port tracks_to_intervals RLE numba->rust (parity, default rust)
- **tracks**: port shift_and_realign_tracks_sparse (parity, default rust)
- **tracks**: port apply_insertion_fill (4 strategies) core (cargo-tested)
- **tracks**: port xorshift64/hash4 PRNG (direct numba parity)
- **reconstruct**: port reconstruct_haplotypes_from_sparse batch (parity, default rust)
- **reconstruct**: port reconstruct_haplotype_from_sparse core (cargo-tested)
- **reference**: port get_reference numba->rust (parity, default rust)
- **reference**: port padded_slice numba->rust core (cargo-tested)
- **variants**: port _fill_empty_seq numba->rust (u8/i32, dtype-preserving)
- **variants**: port _fill_empty_scalar + _fill_empty_fixed numba->rust (dtype-preserving)
- **variants**: port _compact_keep numba->rust (i32/f32, dtype-preserving)
- **variants**: port _gather_alleles numba->rust (parity-gated)
- **variants**: port _gather_v_idxs(+_ss) numba->rust as gather_rows (parity)
- **genotypes**: port choose_exonic_variants numba->rust (parity-gated)
- **genotypes**: port get_diffs_sparse numba->rust (parity-gated)
- **roadmap**: capture getitem read-path baseline on Carter; Phase 0 ✅
- write/update (1kg) + getitem (profile.py) baseline drivers

## v0.35.0 (2026-06-23)

### Feat

- promote gvl.Table to public API; remove experimental subpackage
- route Table/annot writes through Rust; vectorize contig norm
- back gvl.Table with Rust COITrees engine; drop polars-bio
- **rust**: streaming Table writer + PyO3 RustTable methods
- **rust**: materialize ordered intervals from offsets
- **rust**: COITrees overlap count for RustTable
- **rust**: table interval store + RustTable::build
- warn when opening datasets with variant-truncated track windows (#233)
- route annotation bigWig writes through rust behind switch
- route per-sample bigWig writes through rust behind GVL_RUST_BIGWIG_WRITE
- PyO3 binding for bigwig_write_track
- rust single-pass streaming bigWig write_track

### Fix

- **rag-variants**: string-key field access + __getattr__ for record fields
- **rag-variants**: __getitem__ preserves leading fixed axes for slice/array indexing
- **rag-variants**: _share_offsets uses inner char offsets for opaque-string fields
- adapt GenVarLoader to rust-backed seqpro _core.Ragged backend
- un-skip annot e2e test; guard empty annot; prune dead Rust field
- floor track-write window at the input region (#233 follow-up)
- silence E402 for required sys.path bootstrap in bench corpus builder
- surface bigWig write_track I/O and contig errors as PyRuntimeError instead of panic

### Refactor

- **write**: drop unreachable nomask branch; defensive max init; test empty-group region max
- **write**: per-region max + concat without awkward
- **torch**: to_nested_tensor accepts _core.Ragged only
- **chunked**: detect RaggedVariants by type, not ak.Array
- **flat-variants**: build RaggedVariants via _core.Ragged
- **haps**: allele layout returns _core.Ragged; AF filter without awkward
- **splice**: splice_map as _core.Ragged; drop awkward aggregations
- **ragged**: prepend_pad_itv via seqpro.rag.concatenate; drop awkward RC helpers
- **shm**: serialize RaggedVariants via _core buffers (no awkward)
- **rag-variants**: nested-tensor batch from char-view buffers; drop awkward walker
- **rag-variants**: pad via seqpro.rag.concatenate (empty-group sentinels)
- **rag-variants**: rc_ via flat allele-level reverse_complement_masked
- **rag-variants**: to_packed via record Ragged; drop awkward packing helpers
- **rag-variants**: record-Ragged wrapper skeleton (construction, access, indexing)
- make rust the default bigWig write path; delete legacy + switch

### Perf

- vectorize _ragged_stack_tracks (remove per-batch Python loop on interval hot path)

## v0.34.0 (2026-06-19)

### Feat

- gather custom FORMAT fields into RaggedVariants like dosage (#231)
- **haps**: load custom FORMAT fields into Haps.var_field_data (#231)
- discover genoray custom FORMAT fields in available_var_fields (#231)

### Fix

- off-by-one in bigWig interval start collapsed wide annot tracks (#233)
- resolve svar override path in _lazy_load_custom_fields (#231)

## v0.33.0 (2026-06-18)

### Feat

- realign_tracks setting decouples track re-alignment from seq mode
- flat interval reconstruction via FlatIntervals
- add FlatIntervals flat-buffer interval container

### Fix

- update RefTracks→SeqsTracks unit tests; pin flat seqs; trim dead union

### Refactor

- generalize RefTracks into SeqsTracks (seqs + un-realigned tracks)

## v0.32.0 (2026-06-17)

### Feat

- add gvl.update for atomic post-hoc track addition
- parallelize gvl.write over track categories (variants first)
- gvl.write accepts annot_tracks
- polars-bio annotation extraction + bigwig annot source
- **tracks**: `with_settings(realign_tracks=...)` toggles haplotype-coordinate track re-alignment (default `True`); `realign_tracks=False` returns reference-coordinate tracks/intervals and enables tracks alongside `variants` / `variant-windows`.
- **flat**: `FlatIntervals` flat-buffer interval output for `with_tracks(kind="intervals")` + `with_output_format("flat")`; flat float tracks return `FlatRagged`.
- **flat**: `with_seqs("reference").with_tracks(...).with_output_format("flat")` now returns `FlatRagged` sequences (previously returned awkward-backed sequences).

### Breaking

- `kind="intervals"` with a variant-aware seq mode now requires `realign_tracks=False` (previously `haplotypes`+`intervals` silently returned un-realigned intervals). `with_insertion_fill` now raises when `realign_tracks=False`.

### Fix

- guard duplicate track names in update; flat_ends symmetry; test polish
- restore DATASET_FORMAT_VERSION attribute docstring placement
- pyrefly search-path resolves local source; drop stale ignore and unused import

### Refactor

- remove Dataset.write_annot_tracks and _annot_to_intervals
- _write_track takes explicit out_dir; add _write_ragged_intervals

## v0.31.0 (2026-06-15)

### Feat

- **table**: ship polars-bio as the `table` extra
- **table**: make gvl.Table an opt-in experimental feature

### Fix

- **write**: raise clear ValueError when variant/track sample intersection is empty (#225)

## v0.30.0 (2026-06-14)

### Feat

- **dataset**: fold haplotypes into ploidy-1 union in variant decode (#222)
- **dataset**: reject haplotypes/annotated output under unphased_union (#222)
- **dataset**: report ploidy=1 and fold n_variants under unphased_union (#222)
- **dataset**: add unphased_union flag on Haps + with_settings (#222)

### Fix

- **dataset**: keep n_variants int32 under unphased_union fold (#222)

### Refactor

- **variants**: drop retired order-dependent germline-CCF inference (#222)

### Perf

- **threads**: tolerate malformed GVL_NUM_THREADS at import (#221)
- **variant-windows**: single fused fetch for both-window decode (#221)
- **flanks**: fuse 3 ref-window fetches into 1 via flank slicing (#221)
- **reference**: dispatch get_reference kernel serial/parallel (#221)
- **reference**: dispatch fetch kernel serial/parallel by per-thread bytes (#221)
- **threads**: cap numba workers to cgroup cores + add dispatch predicate (#221)

## v0.29.0 (2026-06-13)

### Feat

- **flat**: dummy padding for flank_tokens and variant-windows in get_variants_flat
- **flat**: thread unknown_token onto Haps for dummy token fill
- **flat**: fill_empty_groups fills flank_tokens with unknown_token
- **flat**: _FlatVariantWindows.fill_empty_groups (all-unknown_token dummy)
- **flat**: _fill_empty_fixed kernel for flank_tokens empty-row dummy fill
- **flat**: double_buffered carries flat buffers without awkward re-wrap
- **flat**: slice_chunk handles flat containers
- **flat**: shm write/read flat types (kind 1/2/3) without awkward
- **flat**: instance-axis __getitem__ on flat containers
- **flat**: with_settings(dummy_variant=...) + export DummyVariant + non-variant guard
- **flat**: Haps.dummy_variant + apply empty-group fill in get_variants_flat
- **flat**: DummyVariant + empty-group fill kernels + fill_empty_groups
- **flat**: export FlatVariantWindows and VarWindowOpt
- **flat**: VarWindowOpt-driven per-allele variant-windows (window|allele matrix)
- **flat**: VarWindowOpt + per-allele window/allele computation + optional window fields
- **flat**: register variant-windows kind end-to-end
- **flat**: attach flank_tokens / emit windows from get_variants_flat
- **flat**: ref/alt window assembly + tokenization
- **flat**: _FlatWindow + _FlatVariantWindows two-level token types
- **flat**: compute ride-along flank tokens from reference
- **flat**: thread flank_length + token LUT settings onto Haps
- **flat**: byte->int token LUT builder for flank tokenization
- **flat**: A flat variant decode (get_variants_flat) with no awkward
- **flat**: A0 flat passthrough for seqs/haps/annot/reference outputs
- **flat**: output_format field + with_output_format + QueryView.flat_output
- **flat**: export FlatRagged/FlatAnnotatedHaps/FlatVariants/FlatAlleles
- **flat**: _FlatVariants/_FlatAlleles types with to_ragged()

### Fix

- **torch**: reject variant-windows output over buffered transport up front
- **flat**: allow dummy_variant with variant-windows output kind
- **flat**: _fill_empty_seq preserves input dtype for token windows
- **flat**: reject flat+buffered variants with flank tokens at construction
- **flat**: harden _FlatVariants slice for flank_tokens; test polish
- **flat**: with_settings(dummy_variant=False) is a no-op on non-variant datasets
- **flat**: narrow _seqs to Haps before flank-field replace (pyrefly)
- **flat**: clear error for variant-windows + active tracks; drop dead alias
- **flat**: clear error for VarWindowOpt(ref='allele') on REF-less dataset
- **flat**: clearer splice-unsupported messages for variant-windows
- **flat**: windows reshape must keep ploidy dim ([1:-1] not [1:-2])
- **flat**: guard flank-without-LUT, document Haps fields, test validation paths
- **flat**: shape-driven _FlatAlleles.to_ragged fixes scalar-scalar squeeze byte-identity
- **flat**: _FlatAlleles.reshape re-appends ragged axis; docstrings + 2D-index test
- **flat**: add _FlatAlleles.squeeze so _FlatVariants.squeeze works

### Refactor

- **flat**: clarify flat-variant reader names; annotated shm round-trip test
- **flat**: retire awkward _get_variants; ragged variants decode via flat path
- **flat**: normalize _FlatVariants.reshape shape arg; drop redundant import

## v0.28.0 (2026-06-08)

### Feat

- **variants**: numba allele-pack kernel + layout decomposition for non-canonical views
- **write**: reject symbolic/breakend variants from SVAR inputs
- **write**: reject symbolic/breakend variants from PGEN inputs
- **write**: reject symbolic/breakend variants from VCF inputs
- **write**: add consolidated unsupported-variant validator

### Fix

- **variants**: rc_() on sliced/reordered views via materialized copy
- **variants**: to_packed() handles sliced/reordered alt/ref via numba kernel
- **open**: default to variants when genotypes have no reference
- **write**: validate VCF variants before creating output directory

## v0.27.0 (2026-06-05)

### Feat

- **_open**: validate dataset format version + integrity on open
- **_write**: atomic dataset creation + format_version in Metadata
- **_fasta_cache**: publish cache atomically via atomic_dir + locked double-check
- **_atomic**: add atomic_dir directory-publish primitive
- **fasta**: use .gvlfa cache module and accept .gvlfa input
- **_fasta_cache**: add ensure_cache orchestrator and dispatch
- **_fasta_cache**: migrate legacy .gvl caches by reusing bytes
- **_fasta_cache**: add build, load, and validity guards
- **_fasta_cache**: add source hints and three-way resolution
- **_fasta_cache**: add FastaCache models and fingerprint

### Fix

- **torch**: warn when BatchSampler overrides explicit batch_size
- **torch**: buffered modes honor drop_last=False
- **torch**: do not forward drop_last to DataLoader in default mode
- **chunked**: keep trailing partial batch in ChunkPlanner
- **test_fasta**: move mid-file imports to top (E402, CI lint)
- **_fasta_cache**: guard legacy migration against stale/truncated bytes
- **_fasta_cache**: raise on format-too-new sibling cache instead of silent downgrade

### Refactor

- **_write**: use plain with-atomic_dir; restore warnings filter; add atomicity + format_version on-disk tests
- **reference**: build cache via ensure_cache, accept .gvlfa
- **_fasta_cache**: fix progress bar advance and tighten load status type

## v0.26.0 (2026-06-01)

### Feat

- **query**: flat-aware getitem boundary (legacy Ragged still supported)
- **flat**: masked reverse/RC on flat buffers
- **flat**: _Flat numpy ragged transport (no awkward kernels)
- **write**: add _window_to_sparse dense->sparse dispatch helper
- **bench**: log CPU/system/microarch info for all benchmarks
- **bench**: add MiB/s bandwidth plot; trim 1KG regression test data
- **bench**: add 3x4 small-multiples results plot
- **bench**: add bench.py thread-pinned orchestration
- **bench**: add CSV header/append helpers
- **bench**: add per-cell measurement protocol
- **bench**: add exact output-bytes table helper
- **bench**: add BED resize + per-region-length dataset prep
- **bench**: enumerate deduped dataloader bench cells
- **bench**: scaffold dataloader bench axis constants
- mode='double_buffered' dataloader happy path
- **producer**: subprocess entrypoint for double_buffered mode
- **shm**: Ragged and RaggedVariants serialization
- **shm**: hand-rolled slot header + dense round-trip
- mode='buffered' dataloader
- **chunked**: ChunkPlanner and slice_chunk
- **dataset**: _output_bytes_per_instance tracks branch
- **dataset**: _output_bytes_per_instance variants branch with var_fields
- **dataset**: _output_bytes_per_instance annotated branch
- **dataset**: _output_bytes_per_instance reference + haplotypes
- **haps**: add _allele_bytes_sum for exact variant footprint
- **dataset**: with_settings lazily loads new var_fields
- **open**: Dataset.open accepts var_fields, forwards to Haps.from_path
- **haps**: from_path honors var_fields for lazy info+dosage loading
- **haps**: _Variants.load_info lazily extends info dict
- **haps**: _Variants.from_table accepts info_fields filter
- **haps**: add _Variants.available_info_fields schema peek
- **reconstruct**: promote view-state to explicit _seqs_kind field
- **reconstruct**: add _build_reconstructor factory
- **splice**: Tracks._call_float32 accepts SplicePlan
- **splice**: Haps._get_haplotypes accepts SplicePlan
- **splice**: Ref.__call__ accepts optional SplicePlan for zero-copy spliced layout
- **splice**: add SplicePlan + build_splice_plan helper
- **refds**: support with_settings(splice_info) and spliced subset_to
- **refds**: implement spliced __getitem__ via SpliceMap + _cat_length
- **refds**: add splice_info field and is_spliced/spliced_regions
- **splice**: add sample-agnostic SpliceMap

### Fix

- **write**: handle empty regions in no-extend VCF path; assert chunk/index alignment
- **table**: temporarily disable gvl.Table to avoid polars-bio segfault
- **double_buffered**: release producer+shm per loader, not at process exit
- **double_buffered**: serialize RaggedAnnotatedHaps (annotated output)
- **double_buffered**: size shm slots for serialized ragged footprint
- **bench**: open datasets with hg38 reference; revert out-of-scope _open.py change
- **double_buffered**: replay all Dataset settings in producer subprocess
- **sitesonly**: use correct genoray VCF.get_record_info kwargs (fields= not attrs=)
- **ragged**: to_padded numeric branch handles clip=True RegularArray output
- **torch**: forward generator from DataLoader through to RandomSampler for reproducible shuffle
- **dataset**: with_settings(rng=...) maps to _rng dataclass field
- inline offset computation in filter_af 2-D path; reorder test_torch imports
- **rag_variants**: accept positional axis arg in RaggedVariants.squeeze
- **haps**: gate dosage output by var_fields (#191)
- **utils**: copy read-only inputs in idx_like_to_array
- **types**: annotate Fasta.pad as bytes | None
- **Dataset.open**: promote to haplotypes before with_settings(splice_info)
- **choose_exonic_variants**: use (2, n_slices) indexing for 2-D offsets
- **with_settings**: propagate var_filter to _recon, preserving kind

### Refactor

- **variants**: remove orphaned _rc_helper/_rc_numba_helper
- **haps**: extract _build_allele_layout/_alt_layout_parts helpers
- **query**: overloads for reverse_complement_ragged/pad match flat runtime contract
- **flat**: document + guard reverse_masked comp as DNA-RC mode selector
- **write**: assemble full PGEN windows, dispatch via _window_to_sparse, fix max_ends
- **write**: assemble full VCF windows, dispatch via _window_to_sparse, fix max_ends
- trim dead code and over-commenting per CLAUDE.md
- **types**: remove stale type:ignore and annotate the rest
- **naming**: rename SplicePlan.perm -> SplicePlan.permutation
- **naming**: standardize geno_offset_idxs -> geno_offset_idx
- **naming**: rename rsp_idx -> region_sample_ploid_idx
- **dataset**: split _reconstruct.py + extract _query.py via QueryView (PR6)
- **reconstruct**: delete dead body of write_transformed_track + add roadmap
- **reconstruct**: ReconstructionRequest + restructure _get_haplotypes
- **open**: extract OpenRequest + decompose Dataset.open
- **write**: extract shared phased-chunked writer for VCF/PGEN
- **impl**: migrate _impl.py from attrs to stdlib dataclass
- **reconstruct**: migrate _reconstruct.py from attrs to stdlib dataclass
- **reference**: migrate _reference.py from attrs to stdlib dataclass
- **indexing**: migrate _indexing.py from attrs to stdlib dataclass
- **splice**: migrate _splice.py from attrs to stdlib dataclass
- **insertion-fill**: migrate _insertion_fill.py from attrs to stdlib dataclass
- **ragged**: migrate _ragged.py from attrs to stdlib dataclass
- **variants**: migrate _records.py from attrs to stdlib dataclass
- **types**: migrate _types.py from attrs to stdlib dataclass
- **impl**: route remaining _recon construction/checks through view-state
- **impl**: sequence_type returns the _seqs_kind field directly
- **impl**: collapse with_settings _recon propagation via factory
- **impl**: simplify with_tracks via factory + active_tracks check
- **impl**: simplify with_seqs via _seqs_kind + factory
- **impl**: route Dataset.open construction through factory
- **splice**: Dataset spliced path uses SplicePlan
- **splice**: RefDataset spliced path uses SplicePlan
- **splice**: compose SpliceIndexer from SpliceMap + DatasetIndexer
- **splice**: annotate SpliceMap method signatures
- **splice**: clean up _splice imports per review
- **splice**: move _cat_length helpers to _splice module
- **Dataset.open**: delegate splice_info/var_filter to with_settings

### Perf

- **haps**: seqpro to_packed for _allele_bytes_sum gather
- **variants**: field-wise RaggedVariants.to_packed (seqpro + layout rebuild)
- **variants**: flat in-place rc_ via seqpro reverse_complement_masked
- **variants**: seqpro to_packed for allele/genotype/dosage gathers
- **getitem**: remove dead legacy branches + guard awkward out of hot path + A/B write-up
- **variants**: documented awkward-native limit for RaggedVariants (Task 10)
- **splice**: flat-buffer spliced reconstruction + _regroup (Task 9)
- **reconstruct**: _Flat tracks in HapsTracks; RefTracks flat via leaves
- **ref**: return _Flat from reference reconstruction
- **haps**: return _Flat / _FlatAnnotatedHaps from reconstruction
- **tracks**: return _Flat from float32 reconstruction
- **bench**: 10x profiling iterations (N_BATCHES=2000) + sudo py-spy script
- **ragged**: delegate to_padded to seqpro 0.13 flat-buffer kernel
- **rc**: flat-buffer reverse-complement via seqpro 0.12.1
- **bench**: open hg38 reference as memmap (in_memory=False)

## v0.25.0 (2026-05-21)

### Feat

- add migrate_svar_link for upgrading legacy datasets
- **dataset**: wire svar_link resolver into Haps.from_path; Dataset.open(svar=)
- **dataset**: add _resolve_svar and _verify_fingerprint
- **write**: record SvarLink in metadata, drop link.svar symlink
- **dataset**: add SvarLink / SvarFingerprint pydantic models
- **write**: subtract genoray nbytes from max_mem; warn when index dominates

### Fix

- ndim guard on geno_offsets in choose_exonic_variants second loop
- **write**: clarify max_mem docstring and skip index-accounting log for SparseVar
- **write**: eager-load variant index for accurate max_mem accounting

### Refactor

- **dataset**: switch Haps.from_path version compare to SemanticVersion
- **dataset**: use SemanticVersion in Metadata, add svar_link field

## v0.24.1 (2026-05-13)

### Fix

- bump genoray, VCF bug

## v0.24.0 (2026-05-12)

### Feat

- Dataset.with_insertion_fill + public API exports
- route per-track insertion fill into HapsTracks kernel call
- per-track insertion-fill on Tracks reconstructor
- kernel-level insertion-fill strategy dispatch
- add InsertionFill strategy classes and lowering helper

### Fix

- bump genoray
- **insertion-fill**: strengthen tests, Self return type, clearer error
- **insertion-fill**: lazy fallback to Repeat5p for unpopulated insertion_fill
- **insertion-fill**: derive base_seed from full idx array, use full uint64 range
- **insertion-fill**: require params, document fallback, broaden flank-sample tests
- **insertion-fill**: non-instantiable base, tighter MAX_PARAMS, add test coverage

## v0.23.1 (2026-05-11)

### Fix

- **perf**: benchmarks
- **perf**: bench gvl.Table query algs
- **perf**: use single polars-bio overlap (no xprod) in gvl.Table
- types

### Refactor

- **perf**: vectorize scatter, use replace_strict and lexsort in gvl.Table

## 0.23.0 (2026-05-09)

### Feat

- generalize gvl.write() to accept Table tracks
- rename write() param bigwigs= -> tracks=, support mixed sequences
- Table._intervals_from_offsets via polars_bio.overlap
- Table.count_intervals via polars_bio.count_overlaps
- add Table.from_path for csv/tsv/parquet/arrow files
- add Table skeleton with long-form DataFrame init
- add IntervalTrack Protocol for unified track sources
- export get_splice_bed from package root
- add get_splice_bed for GTF→splicing-BED conversion

### Fix

- normalize contig names in Table; correct unavail set warning
- cast chrom and strand to Utf8 in get_splice_bed

### Refactor

- rename _write_bigwigs -> _write_track
- tighten IntervalTrack Protocol annotation and docstring

## 0.22.3 (2026-05-08)

### Fix

- **ci**: exclude _impl.py from debug-statements hook (match syntax)
- **deps**: bump seqpro to 0.11.0 and genoray to 2.3.0
- **_utils**: handle Categorical strand in bed_to_regions

## 0.22.2 (2026-04-28)

### Fix

- make tbb and pyomp optional dependencies

## 0.22.1 (2026-04-22)

### Fix

- skip overlapping variants in get_diffs_sparse to match reconstruction logic

## 0.22.0 (2026-04-20)

### Feat

- SVAR support passes all tests
- SVAR support passes all tests
- add members to conveniently inspect dataset splicing info.
- move indices and transformation to torch dataset/dataloader API since these are generally never needed outside that context. feat: fully functional zero-copy splicing mechanics. fix: bug in rev and rev comp causing garbage output.
- **wip**: testing spliced return values
- initial prototype for splicing.

### Fix

- scope RUSTFLAGS rpath to osx-arm64 only
- support osx-arm64, add contributing instructions
- enable cargo test for PyO3 extension crate
- correct ploidy interleaving in _cat_length
- pack ak.where results in _rc to prevent buffer leak
- make sure exonic filter gets applied. style: adhere to pre-commit
- exons are already in reverse order for negative stranded genes
- virtual indexing for splice indexer
- data corruption when rc_helper is parallelized
- map contig names appropriately for bounds checking on ds regions + ref
- continue migrating to seqpro Ragged, enable logger at module level, add warnings about potential reference genome mismatches
- add spanning dels to test and fix hap ilens for this case
- variant index -> variant info mapping
- add spanning dels to test and fix hap ilens for this case
- parsing splice info and returning single item instead of list
- update spliced_bed in with_settings for splice_info
- __getitem__ type annotations for StrIdx
- spliced i2d_map

## 0.21.4 (2026-03-26)

### Fix

- chained subset_to y str names

## 0.21.3 (2026-03-25)

### Fix

- repeated subset_to

## 0.21.2 (2026-03-17)

### Fix

- repeated subset_to
- bump genoray

## 0.21.1 (2026-03-09)

### Fix

- bump genoray

## 0.21.0 (2026-02-26)

### Feat

- add option to extend lengths or not for gvl.write() fix: contig normalization

### Fix

- add cli as optional dependency

## 0.20.0 (2026-02-05)

### Feat

- support python 3.13
- upgrade to genoray 2

### Fix

- numba weirdness

## 0.19.1 (2025-12-20)

### Fix

- **perf**: upgrade genoray for (much) faster writes. test: idempotent fixutres in test_ds_haps

## 0.19.0 (2025-12-03)

### Feat

- allow subsetting by region name. fix: convert eligible ak.Array to sp.rag.Ragged for gvl.RaggedVariants whenever possible

## 0.18.3 (2025-11-09)

### Fix

- **perf**: faster reverse complementing

## 0.18.2 (2025-11-03)

### Fix

- correctly parse and load variant fields (skip duplicates)
- use ak.str.length instead of ak.num to get ref and alt lengths. docs: shape docstring

## 0.18.1 (2025-10-23)

### Fix

- track file format version

## 0.18.0 (2025-10-22)

### Feat

- make RaggedVariants an Awkward Array subclass supporting arbitrary additional fields.

## 0.17.0 (2025-08-22)

### Feat

- use new seqpro.Ragged interface
- method to obtain the number of variants per region,sample,haplotype.
- support for reverse complementing alt alleles of RaggedVariants
- ragvariant methods for pytorch, fix squeeze for scalar indexing, upstream genoray fix for extending genotypes from PGEN, (perf) batched contig normalization
- subsetting for RefDataset

### Fix

- right shape for double slice indexing
- shape/broadcasting bug for reverse complementing variants
- **perf**: breaking changes to ragged data layout from seqpro to eliminate copies when converting non-contiguous ragged data to/from awkward arrays.
- when ref not passed to Dataset.open, emit a warning instead of error and let ds return raggedvariants
- refdataset transforms with indices

## 0.16.0 (2025-06-05)

### Feat

- make DatasetWithSites return both wild-type and mutant haplotypes

### Fix

- transform not applied when dataset returns single item. docs: add basenji2 evaluation
- use genoray>=0.12. docs: basenji2 eval
- ensure samples are re-ordered by subset_to if necessary
- Let GVL recognize bgz-compressed VCFs
- pad ref_coords with max value for dtype to ensure ref coords are sorted
- remove transform arg for dummy dataset
- finish deprecating the transform setting on Dataset, which was moved to dataloading functionality
- PR #101, ensure variable length output corresponds to ArrayDataset
- update genoray pixi version
- permit ragged output for dataloading, emitting a warning instead of raising an error
- constrain genoray for breaking changes
- torch dataset issues
- bump seqpro to 0.4.2

## 0.15.0 (2025-05-23)

### Feat

- add reference property to Dataset and add path attribute to Reference
- add RefDataset to work with one or more reference genomes. Also change internal indexing to never materialize a full dataset index, dramatically reducing memory usage to support datasets with 1M+ regions. BREAKING CHANGE: move returning indices and transforms to torch API, since these features are generally unnecessary for non-dataloading contexts.
- sites-only changes for QoL. fix: consider output length < region length for sites overlap
- allow tracks to pass-through dataset with sites since SNPs have no affect on them
- **wip**: pad ragged annotated ref coords with max dtype value. pass sanity checks.
- **wip**: change ref_coord annotation so that right-pad values have position MAX_I32
- type-safe Dataset, passes all tests.
- refactor Dataset implementation to be (almost) fully type-safe.
- **wip**: sites-only variants
- **wip**: use sp.bed functions.
- **wip**: small updates
- apply sites-only SNPs, filtering non-SNPs out from VCFs.
- sites-only classes, intersecting them with Datasets, and obtaining information necessary to apply variants.
- add annot track to dummy dataset
- **wip**: initial implementation for read/write annotation tracks, incorporating them along the track dimension.
- deprecate unphased variants
- **wip**: dosages/CCFs on ragged variants
- prototype of returning ragged variants from Dataset

### Fix

- shape of single item from RefDataset
- update init for seqpro bump
- bump seqpro to 0.4.0 which includes basic gtf ops
- update dummy dataset for changes to Reference. docs: add more docstrings
- jittering by folding it into data (re)construction
- contig offset mapping for in-memory reference and incrementing offset when writing cache
- bump genoray version to handle unsorted PVAR contigs
- bump genoray version for filtered PGEN fix
- ensure annot tracks match on-disk ordering
- update for internal breaking changes
- check for SNPs
- bump genoray so bioconda pgenlib is valid
- pass all tests
- internal breaking changes
- treat POS as 1-based to match VCF spec
- type annotations
- type annotation
- contig naming for reference fasta.
- contig normalization
- pass all tests.
- pass tests.
- pass tests.
- Dataset.open returns highest complexity ds by default (haps + all tracks, sorted).
- use pandera polars not pandas
- correct manipulation of active tracks
- dummy dataset
- wrong germline ccfs for 3rd germline variant and beyond
- wrong geno path
- parsing SVAR metadata, bump genoray

### Refactor

- use genoray

## 0.14.4 (2025-05-12)

### Fix

- data corruption when rc_helper is parallelized

## 0.14.3 (2025-05-10)

### Fix

- bump genoray to 0.10.3
- bounds checking on ds regions vs. reference contig lengths

## 0.14.2 (2025-05-08)

### Fix

- unpack tuple for contig names when writing PGEN
- **wip**: handle queries on contigs that do not exist in source variants
- remove print statement gvl write

### Refactor

- remove dead code

## 0.14.1 (2025-05-02)

### Fix

- wrong assumed shapes when checking regions with no variants

## 0.14.0 (2025-05-01)

### Feat

- expose the Reference class and allow it to be passed to Dataset.open to avoid data duplication. feat: begin work for returning variant info
- SVAR support passes all tests
- expose the Reference class and allow it to be passed to Dataset.open to avoid data duplication. feat: begin work for returning variant info

### Fix

- dummy data
- dummy data with Ragged sparsegenotypes
- continue migrating to seqpro Ragged, enable logger at module level, add warnings about potential reference genome mismatches
- add spanning dels to test and fix hap ilens for this case
- dummy data
- dummy data with Ragged sparsegenotypes

## 0.13.0 (2025-04-30)

### Feat

- SVAR support passes all tests

### Fix

- continue migrating to seqpro Ragged, enable logger at module level, add warnings about potential reference genome mismatches
- add spanning dels to test and fix hap ilens for this case

## 0.12.0 (2025-04-18)

### Feat

- remove Variants from public API. lets variants be a path and automatically infer if it is a VCF or PGEN
- automatically write or update genoray VCF index to be GVL compatible during write
- use genoray for variant I/O

## 0.11.0 (2025-04-09)

### Feat

- change format of variant file indices so they can be one file, change naming to add .gvi extension to source.

### Refactor

- let starts and ends be optional for variant queries

## 0.10.8 (2025-04-08)

### Fix

- reverse helper wrong when parallel=True
- reverse helper wrong when parallel=True

## 0.10.7 (2025-04-04)

### Fix

- pass all tests.

## 0.10.6 (2025-04-04)

### Fix

- bug in rev and rev comp causing garbage output for negative stranded data.

## 0.10.5 (2025-04-01)

### Fix

- (breaks experimental API) rename dosage to CCF and adjust alg to handle missing CCF from e.g. germline variants.

## 0.10.4 (2025-04-01)

### Fix

- hotfix for indexer usage

## 0.10.3 (2025-04-01)

### Fix

- shape of dataset return values.

## 0.10.2 (2025-04-01)

### Fix

- pass relevant tests.
- faster VCF reading.

## 0.10.1 (2025-03-25)

### Fix

- bump polars version, breaking changes upstream.

## 0.10.0 (2025-03-21)

### Feat

- type-safe Dataset, passes all tests.
- refactor Dataset implementation to be (almost) fully type-safe.

### Fix

- Dataset.open returns highest complexity ds by default (haps + all tracks, sorted).

## 0.9.0 (2025-03-06)

### Feat

- option to return ragged data from gvl.Dataset. output_length is set dynamically. fix: hap reconstruction matches bcftools. change default for Dataset.deterministic from False to True. change track output from a list of arrays to having a track dimension i.e. from shape (b [p] l) to (b t [p] l). docs: add dataset.md, faq.md and overhaul geuvadis.ipynb to be simpler and reflect changes in API.

## 0.8.1 (2025-02-12)

### Fix

- incorrect mask from get_keep_mask_for_length (#37)

## 0.8.0 (2025-02-05)

### Feat

- sequence annotations

## v0.7.3 (2025-01-27)

### Feat

- allow subset_to() to accept boolean masks and polars Series
- allow subset_to() to accept boolean masks and polars Series

### Fix

- add test for subset_to
- add test for subset_to
- update tests to match internal API changes
- update tests to match internal API changes
- bug in mark_keep_variants with spanning deletions.

## v0.7.2 (2025-01-26)

### Fix

- change loop order to only open files once.
- respect memory limits when writing bigwig data.
- online docs notebook syntax highlightning
- better docs.

## v0.7.1 (2025-01-17)

### Fix

- bump version
- scalar dataset indexing, region_indices order, updated docs, hotfixes

## v0.7.0 (2025-01-17)

### Feat

- indexing matches input bed file. make sel() a private method pending better API design. fix: pass tests for indexing and separate indexing and subsetting logic into DatasetIndexer.
- write input regions to disk with a column mapping each to a row in the sorted dataset regions

### Fix

- passing tests
- passing tests
- passing tests

## v0.6.4 (2024-12-16)

### Fix

- update rust dependencies.

## v0.6.3 (2024-12-16)

### Fix

- unintended torch requirements

## v0.6.2 (2024-12-16)

### Fix

- update version
- StratifiedSampler requires torch. fix: remove deprecated conda env files.

## v0.6.1 (2024-11-25)

### Fix

- handle empty genotypes during gvl write. fix: PgenGenos sample_idx should be sorted when compared to current sample_idx.

## v0.6.0 (2024-09-03)

### Feat

- bump version
- geuvadis tutorial.
- tutorial notebook, pooch dependency.

### Fix

- update available tracks after writing transformed ones to disk.

## v0.5.6 (2024-08-07)

### Fix

- bump version
- offsets can overflow int32, use int64 instead.

## v0.5.5 (2024-08-02)

### Fix

- make Records.vars_in_range... functions fallible by returning None instead of "empty" RecordInfo instances. This fixes downstream behavior of the Variants.read.. methods when there are no variants in the query. feat: when reading VCFs for the first time and no index is found, try to index them first before raising an error. fix: better docstrings on attributes of private API.
- add build number to replace yanked release

## v0.5.4 (2024-07-05)

### Fix

- fix breaking changes from polars 1.0
- fix breaking changes from polars 1.0

## v0.5.3 (2024-07-05)

### Fix

- fix breaking changes from polars 1.0
- fix breaking changes from polars 1.0

## v0.5.2 (2024-07-05)

### Fix

- typo in pyproject causing dependencies to be ignored.
- typo in pyproject causing dependencies to be ignored.

## v0.5.1 (2024-06-29)

### Feat

- prep for readthedocs
- prepare for online documentation.

### Fix

- add favicon
- documentation formatting
- rtd config
- rtd config
- rtd config
- rtd config
- rtd config
- rtd config
- rtd config
- readthedocs dependencies
- readthedocs config
- readthedocs config
- readthedocs config
- readthedocs config
- readthedocs config
- readthedocs config

## v0.5.0 (2024-06-13)

### Feat

- bump version
- multiprocess reading of genotypes, both VCF and PGEN. fix: bug in reading genotypes from PGEN

## v0.4.1 (2024-06-11)

### Fix

- bump version
- got number of regions from wrong array in get_reference

## v0.4.0 (2024-06-05)

### Feat

- deprecate old loader, worse performance. reorganize code.

### Fix

- better documentation in README. feat!: rename write_transformed_tracks to write_transformed_track. feat: more ergonomic indexing.

## v0.3.3 (2024-06-01)

### Fix

- bump version
- wrong max_ends from SparseGenotypes.from_dense_with_length due to data races/incorrect parallel semantics for numba
- diffs need to be clipped and negated when computing shifts

### Perf

- pad haplotypes on-the-fly to avoid extra copying of reference subsequences

## v0.3.2 (2024-04-29)

### Feat

- can convert Records back to a polars DataFrame with minimal copying via conversion of VLenAlleles to pyarrow buffers
- make open_with_settings the standard open function. fix: recognize .bgz extension for fasta files

### Fix

- remove dynamic versioning table
- move cli to __main__ feat: generalize Variants to automatically identify whether vcf or pgen is passed
- move cli to script in python source directory, maturin limitation?
- wrong implementation of heuristic for extending genotypes.

### Perf

- faster sparsifying genotypes. feat: log level for cli. fix: clip missing lengths for appropriate end extension.

## v0.3.1 (2024-04-16)

### Feat

- benchmark interval decompression on cpu with numba vs. cpu with taichi vs. gpu with taichi
- optionally decompress intervals to tracks on gpu
- initial support for stranded regions
- option to cache fasta files as numpy arrays.
- implement BigWig intervals as Rust extension.
- finishing touches on multi-track implementation. Block is cryptic issue where writing genotypes is somehow preventing joblib from launching new processes.
- stop overwriting by default, add option.
- transforms directly on tracks. feat: intervals as array of structs for better data locality.
- let extra tracks get added via paths
- let extra tracks get added via paths
- initial support for indels in tracks and WIP on also returning auxiliary genome wide tracks.
- initial sparse genos -> haplotypes and sparse hap diffs.
- wip sparse genotypes.
- properties for getting haplotypes, references, or tracks only.
- properties for getting haplotypes, references, or tracks only.
- encourage num_workers <= 1 with GVL dataloader.
- freeze gvl.Dataset to prevent user from accidentally introducing invalid states. feat: warn if any query contigs have either no variatns or intervals associated with them.
- warn instead of error when no reference passed and genos present.
- disable overwriting by default, have no args be help.
- also report number of samples.
- add .from_table constructor for BigWigs.
- move CLI to script, include in package.
- use a table to specify bigwigs instead. fix: jittering.
- add script to write datasets to disk.
- more quality of life improvements. relax dependency version constraints.
- with_seed method
- quality of life methods for subsetting and converting to dataloaders.
- torch convenience functions fix: ensure genotypes and intervals written in sorted order wrt the BED file.
- pre-computed implementation.

### Fix

- dependency typo
- remove taichi interval to track implementation since it did not improve performance, even on GPU
- need to subset arrays to be reverse complemented
- change argument order of subset_to to match the rest of the API. fix: simplify subset implementation.
- remove python 3.10 type hints
- dimension order on subsets.
- make variant indices absolute on write.
- sparse genotypes layout
- sparse genotypes layout
- wrong layout out genotypes and wrong max ends computation.
- ragged array layouts for correct concatenation when writing datasets one contig at a time.
- bug where init_intervals would not initialize all available tracks.
- track_to_intervals had wrong n_intervals and thus, wrong offsets.
- track_to_intervals had wrong n_intervals and thus, wrong offsets.
- bug in computing max ends.
- match serde for genome tracks.
- bug in open state management.
- bug when writing genotypes where the chromosome of the requested regions is not present in the VCF.
- bug getting intersection of samples available.
- bug getting intersection of samples available.
- sum wrong axis in adjust multi index.
- make GVLDataset __getitem__ API  match torch Dataset API (i.e. use raveled index)
- QOL improvements.
- incorrect genotypes returned from VCF when queries have overlapping ranges.
- wrong shape.
- wrong shape.

### Refactor

- move construct virtual data to loader so utils import faster.
- move construct virtual data to loader so utils import faster.
- rename util to utils.
- rename util to utils.
- move write under dataset directory. perf?: move indexing operations into numba.
- move cli to script outside package, faster help message.
- break up dataset implementation into smaller files. refactor!: condense with_ methods into single with_settings() methods. feat: sel() and isel() methods for eager retrieval by sample and region.

### Perf

- when opening witih settings and providing a reference, but return_sequences is false, don't load the reference into memory.

## v0.3.0 (2024-03-15)

### Feat

- write ZarrTracks in smaller chunks.
- write ZarrTracks in smaller chunks.

### Fix

- remove wip vidx feature.
- relax numba version constraint
- rounding issues for setting fixed lengths on BED regions.
- more informative vcf record progress bar.

## v0.3.0rc6 (2024-03-11)

### Feat

- improve record query performance by allowing nearest_nonoverlapping index adjustment to be computed on-the-fly in the weighted activity selection algorithm and thus also benefit from early stopping.
- more descriptive progress bar for constructing ZarrGenos from another file.
- add progress bar for reading VCF records.

### Fix

- pylance update, catch possibly unbound variables.
- instead of failing, raise warning when encountering non-SNP, non-INDEL variants and skip them.

## v0.3.0rc5 (2024-03-04)

### Fix

- more descriptive pbar when writing ZarrTracks from another reader.
- BigWigs, only keep contigs that are shared across all bigwigs.
- better error messages and catching cases for non-SNP, non-INDEL variants.
- avoid segfault caused when a TensorStore is forked to new processes.
- make ZarrTracks implement Reader protocol. feat: add NumpyGenos for in-memory representation. feat: better ZarrGenos.from_recs_genos progress bar.

## v0.3.0rc4 (2024-02-29)

### Fix

- naming of .ends.gvl.arrow to .gvl.ends.arrow so file suffix parsing works correctly.

## v0.3.0rc3 (2024-02-29)

## v0.3.0rc2 (2024-02-29)

### Fix

- remove pyd4 dependency, had unspectacular performance.

## v0.3.0-rc.1 (2024-02-28)

### Feat

- add ZarrTracks for much faster performance than D4.
- finish deprecating parallel GVL.

### Fix

- implementation of Haplotypes with re-alignment of tracks, no runtime errors. Pending unit tests.
- implementation of Haplotypes with re-alignment of tracks, no runtime errors. Pending unit tests.
- deprecate vcf, tiledb, and zarr readers and associated types.

## v0.2.5 (2024-02-26)

### Fix

- raise informative error for unnormalized VCFs.
- remove print statement and add zarr dependency.

## v0.2.4 (2024-02-25)

### Fix

- VCFGenos needed offset information.
- bug in construct_haplotypes, updated shift too early. feat: support for VCF and Zarr/Tensorstore for parallel access to genotypes.

## v0.2.3 (2024-02-12)

### Fix

- wrong syntax with in_memory FASTA and cast queries to 1d for FastaVariants.

## v0.2.2 (2024-02-07)

## v0.2.1 (2024-02-02)

### Fix

- update seqpro version.
- update seqpro version.

## v0.2.0 (2023-12-29)

### Feat

- rename RLE table to intervals. WIP generalizing to arbitrary groupings and value columns.
- rename RLE table to intervals. WIP generalizing to arbitrary groupings and value columns.

### Fix

- include tqdm dependency
- non-contiguous genotypes array when using multiple regions in pgen.
- update tests to use relative paths and reflect changes to API
- handle contig normalization when file has mixed contigs prefixes.
- bug in Buffer class
- bug in Buffer class
- infer contig prefix for FASTA.
- return NDArray from Reader instead of DataArray for greater portability and performance.
- only slice batch_dims when fetching buffers.
- faster FASTA reads, skip sequences that aren't needed.
- broadcast track to have ploid dimension.

## v0.1.18 (2023-12-20)

### Feat

- **api**: remove jitter_bed from GVL.set and GVLDataset.set

### Fix

- big speed up of GVL initialization, especially when BED file has many unique contigs.
- make jitter_bed jitter each instance independently.
- speed up partition_bed when # of unique contigs is very large by parallelizing execution across contigs.

## v0.1.17 (2023-12-17)

### Feat

- pass all tests with weighted activity selection implementation.
- lazily open Fasta file handle, keeping it open after first read.
- lazily open Fasta file handle, keeping it open after first read.
- generic type annotation for random_chain.
- automatically infer torch DDP usage.
- add transform to map-style dataset. fix: remove region from GVL.sizes, should only have batch_dims excluding region.
- better protocol typing for Reader. feat: random_chain utility function to facilitate randomly chaining GVL loaders.
- experimental map-style torch dataset.
- support torch DDP by specifying distributed framework to GVL. fix: work-in-progress on proper max_end calculation.
- minimum batch dim sizes when shuffle=True (i.e. for training). feat: parallel processing of query regions in pgen and fastavariants. fix: compute max deletion lengths with weighted activity selection, remark on intractable aspects of problem and when heuristic fails. Handle failure in construct haplotypes function. feat[wip]: optionally converting PGEN genotypes to an N5 store, currently segfaults for unknown reasons. Gets further with longer sleep cycles. feat: add chunked attribute to readers so that GVL can attempt to respect chunked layouts. fix: negative indices when slicing VLenAlleles. feat: concat VLenAlleles.

### Fix

- reset partition counters on iteration start.
- randomly sample keys in random_chain.

## v0.1.16 (2023-11-28)

### Fix

- batch dimension can end up in wrong axis after vectorized indexing depending on batch_dims.

## v0.1.15 (2023-11-20)

### Fix

- in_memory Fasta holds wrong data.

## v0.1.14 (2023-11-20)

## v0.1.13 (2023-11-17)

## 0.1.12 (2023-11-16)

## v0.1.11 (2023-11-14)

## v0.1.9 (2023-11-06)

### Feat

- do not pre-compute diffs since it is only used once and this reduces memory usage.
- initial implementation of generalized haplotype construction for re-aligning tracks.
- switch buffer slicing alg depending on batch size.
- change type annotation to Mapping for covariance.
- better docstring.
- add method to get PyTorch dataset from GVL class.

### Fix

- better docstring.
- return region index with return_index. feat: specify order of arrays in return_tuples.
- increment buffer idx_slice by amount actually copied from buffer instead of batch_size, which is sometimes too large.
- readers with no non-length dimensions. feat: allow Fasta to be in-memory.

## v0.1.10 (2023-11-08)

### Feat

- improve speed for short seq lengths, large batch sizes. fix: bug in reverse complementing.

### Fix

- not all batch dims need be in every loader, handle this case.
- work-in-progress on wrong output lengths from fasta_variants.
- buffer length axis slicer was wrong length, should be computed by total length of *merged* regions.
- buffer length axis slicer was wrong length, should be computed by total length of regions.
- splice utils.
- attribute error.
- comment why versions are 0.0.0.
- dynamic versioning config.

## 0.1.9 (2023-11-06)

### Feat

- update README.

### Fix

- relax virtual data alignment constraints from exact join to inner join. feat: use dynamic versioning.
- make splicing util funcs generalize to n-dim arrays with length as the final axis.

## 0.1.7 (2023-11-03)

### Fix

- improve perf by not having batches as xr.Datasets.

## 0.1.6 (2023-10-31)

### Fix

- partitioned the wrong bed, jittered bed at wrong point in loop.
- forgot to cache jit function.

## 0.1.5 (2023-10-31)

### Fix

- batch_idx generation.

## 0.1.4 (2023-10-31)

### Fix

- computing relative starts for slicing buffers.

## 0.1.3 (2023-10-31)

### Fix

- computing max_ends.

## 0.14.2 (2025-05-07)

### Fix

- **wip**: handle queries on contigs that do not exist in source variants
- remove print statement gvl write

### Refactor

- remove dead code

## 0.14.1 (2025-05-02)

### Fix

- wrong assumed shapes when checking regions with no variants

## 0.14.0 (2025-05-01)

### Feat

- expose the Reference class and allow it to be passed to Dataset.open to avoid data duplication. feat: begin work for returning variant info
- SVAR support passes all tests

### Fix

- dummy data
- dummy data with Ragged sparsegenotypes
- continue migrating to seqpro Ragged, enable logger at module level, add warnings about potential reference genome mismatches
- add spanning dels to test and fix hap ilens for this case

## v0.13.0 (2025-04-30)

### Feat

- SVAR support passes all tests

### Fix

- continue migrating to seqpro Ragged, enable logger at module level, add warnings about potential reference genome mismatches
- add spanning dels to test and fix hap ilens for this case

## v0.12.0 (2025-04-18)

### Feat

- remove Variants from public API. lets variants be a path and automatically infer if it is a VCF or PGEN
- automatically write or update genoray VCF index to be GVL compatible during write
- use genoray for variant I/O

## v0.11.0 (2025-04-09)

### Feat

- change format of variant file indices so they can be one file, change naming to add .gvi extension to source.

### Refactor

- let starts and ends be optional for variant queries

## v0.10.8 (2025-04-08)

### Fix

- reverse helper wrong when parallel=True
- reverse helper wrong when parallel=True

## v0.10.7 (2025-04-04)

### Fix

- pass all tests.

## v0.10.6 (2025-04-04)

### Fix

- bug in rev and rev comp causing garbage output for negative stranded data.

## v0.10.5 (2025-04-01)

### Fix

- (breaks experimental API) rename dosage to CCF and adjust alg to handle missing CCF from e.g. germline variants.

## v0.10.4 (2025-04-01)

### Fix

- hotfix for indexer usage

## v0.10.3 (2025-04-01)

### Fix

- shape of dataset return values.

## v0.10.2 (2025-04-01)

### Fix

- pass relevant tests.
- faster VCF reading.

## v0.10.1 (2025-03-25)

### Fix

- bump polars version, breaking changes upstream.

## v0.10.0 (2025-03-21)

### Feat

- type-safe Dataset, passes all tests.
- refactor Dataset implementation to be (almost) fully type-safe.

### Fix

- Dataset.open returns highest complexity ds by default (haps + all tracks, sorted).

## v0.9.0 (2025-03-06)

This is a breaking change for GVL. Users should view the ["What's a `gvl.Dataset`?"](https://genvarloader.readthedocs.io/en/latest/dataset.html) page in the documentation for details, but major breaks include:

- removed the `length` argument from `gvl.write()`. Regions/BED files are now used as-is. If you want uniform length regions centered on inputs/peaks as before, preprocess your BED file with `gvl.with_length`.
- changed `Dataset.output_length` from a property to a dynamic setting with behavior describe in the "What's a gvl.Dataset?" page.
- changed track output shape to have a track axis.
- Datasets are now deterministic by default.

As a result of these changes, GVL seamlessly supports ragged length output and also paves the way for on-the-fly splicing. Since many changes were made, I wouldn't be surprised if a few bugs crop up despite my best efforts -- please leave issues if so!

### Feat

- option to return ragged data from gvl.Dataset. output_length is set dynamically. fix: hap reconstruction matches bcftools. change default for Dataset.deterministic from False to True. change track output from a list of arrays to having a track dimension i.e. from shape (b [p] l) to (b t [p] l). docs: add dataset.md, faq.md and overhaul geuvadis.ipynb to be simpler and reflect changes in API.

## v0.8.1 (2025-02-12)

### Fix

- incorrect mask from get_keep_mask_for_length (#37)

## v0.8.0 (2025-02-05)

### Feat

- sequence annotations

## v0.7.3 (2025-01-27)

### Feat

- allow subset_to() to accept boolean masks and polars Series
- allow subset_to() to accept boolean masks and polars Series

### Fix

- add test for subset_to
- add test for subset_to
- update tests to match internal API changes
- update tests to match internal API changes
- bug in mark_keep_variants with spanning deletions.

## v0.7.2 (2025-01-26)

### Fix

- change loop order to only open files once.
- respect memory limits when writing bigwig data.
- online docs notebook syntax highlightning
- better docs.

## v0.7.1 (2025-01-17)

### Fix

- bump version
- scalar dataset indexing, region_indices order, updated docs, hotfixes

## v0.7.0 (2025-01-17)

### Feat

- indexing matches input bed file. make sel() a private method pending better API design. fix: pass tests for indexing and separate indexing and subsetting logic into DatasetIndexer.
- write input regions to disk with a column mapping each to a row in the sorted dataset regions

### Fix

- passing tests
- passing tests
- passing tests

## v0.6.4 (2024-12-16)

### Fix

- update rust dependencies.

## v0.6.3 (2024-12-16)

### Fix

- unintended torch requirements

## v0.6.2 (2024-12-16)

### Fix

- update version
- StratifiedSampler requires torch. fix: remove deprecated conda env files.

## v0.6.1 (2024-11-25)

### Fix

- handle empty genotypes during gvl write. fix: PgenGenos sample_idx should be sorted when compared to current sample_idx.

## v0.6.0 (2024-09-03)

### Feat

- bump version
- geuvadis tutorial.
- tutorial notebook, pooch dependency.

### Fix

- update available tracks after writing transformed ones to disk.

## v0.5.6 (2024-08-07)

### Fix

- bump version
- offsets can overflow int32, use int64 instead.

## v0.5.5 (2024-08-02)

### Fix

- make Records.vars_in_range... functions fallible by returning None instead of "empty" RecordInfo instances. This fixes downstream behavior of the Variants.read.. methods when there are no variants in the query. feat: when reading VCFs for the first time and no index is found, try to index them first before raising an error. fix: better docstrings on attributes of private API.
- add build number to replace yanked release

## v0.5.4 (2024-07-05)

### Fix

- fix breaking changes from polars 1.0
- fix breaking changes from polars 1.0

## v0.5.3 (2024-07-05)

### Fix

- fix breaking changes from polars 1.0
- fix breaking changes from polars 1.0

## v0.5.2 (2024-07-05)

### Fix

- typo in pyproject causing dependencies to be ignored.
- typo in pyproject causing dependencies to be ignored.

## v0.5.1 (2024-06-29)

### Feat

- prep for readthedocs
- prepare for online documentation.

### Fix

- add favicon
- documentation formatting
- rtd config
- rtd config
- rtd config
- rtd config
- rtd config
- rtd config
- rtd config
- readthedocs dependencies
- readthedocs config
- readthedocs config
- readthedocs config
- readthedocs config
- readthedocs config
- readthedocs config

## v0.5.0 (2024-06-13)

### Feat

- bump version
- multiprocess reading of genotypes, both VCF and PGEN. fix: bug in reading genotypes from PGEN

## v0.4.1 (2024-06-11)

### Fix

- bump version
- got number of regions from wrong array in get_reference

## v0.4.0 (2024-06-05)

### Feat

- deprecate old loader, worse performance. reorganize code.

### Fix

- better documentation in README. feat!: rename write_transformed_tracks to write_transformed_track. feat: more ergonomic indexing.

## v0.3.3 (2024-06-01)

### Fix

- bump version
- wrong max_ends from SparseGenotypes.from_dense_with_length due to data races/incorrect parallel semantics for numba
- diffs need to be clipped and negated when computing shifts

### Perf

- pad haplotypes on-the-fly to avoid extra copying of reference subsequences

## v0.3.2 (2024-04-29)

### Feat

- can convert Records back to a polars DataFrame with minimal copying via conversion of VLenAlleles to pyarrow buffers
- make open_with_settings the standard open function. fix: recognize .bgz extension for fasta files

### Fix

- remove dynamic versioning table
- move cli to __main__ feat: generalize Variants to automatically identify whether vcf or pgen is passed
- move cli to script in python source directory, maturin limitation?
- wrong implementation of heuristic for extending genotypes.

### Perf

- faster sparsifying genotypes. feat: log level for cli. fix: clip missing lengths for appropriate end extension.

## v0.3.1 (2024-04-16)

### Feat

- benchmark interval decompression on cpu with numba vs. cpu with taichi vs. gpu with taichi
- optionally decompress intervals to tracks on gpu
- initial support for stranded regions
- option to cache fasta files as numpy arrays.
- implement BigWig intervals as Rust extension.
- finishing touches on multi-track implementation. Block is cryptic issue where writing genotypes is somehow preventing joblib from launching new processes.
- stop overwriting by default, add option.
- transforms directly on tracks. feat: intervals as array of structs for better data locality.
- let extra tracks get added via paths
- let extra tracks get added via paths
- initial support for indels in tracks and WIP on also returning auxiliary genome wide tracks.
- initial sparse genos -> haplotypes and sparse hap diffs.
- wip sparse genotypes.
- properties for getting haplotypes, references, or tracks only.
- properties for getting haplotypes, references, or tracks only.
- encourage num_workers <= 1 with GVL dataloader.
- freeze gvl.Dataset to prevent user from accidentally introducing invalid states. feat: warn if any query contigs have either no variatns or intervals associated with them.
- warn instead of error when no reference passed and genos present.
- disable overwriting by default, have no args be help.
- also report number of samples.
- add .from_table constructor for BigWigs.
- move CLI to script, include in package.
- use a table to specify bigwigs instead. fix: jittering.
- add script to write datasets to disk.
- more quality of life improvements. relax dependency version constraints.
- with_seed method
- quality of life methods for subsetting and converting to dataloaders.
- torch convenience functions fix: ensure genotypes and intervals written in sorted order wrt the BED file.
- pre-computed implementation.

### Fix

- dependency typo
- remove taichi interval to track implementation since it did not improve performance, even on GPU
- need to subset arrays to be reverse complemented
- change argument order of subset_to to match the rest of the API. fix: simplify subset implementation.
- remove python 3.10 type hints
- dimension order on subsets.
- make variant indices absolute on write.
- sparse genotypes layout
- sparse genotypes layout
- wrong layout out genotypes and wrong max ends computation.
- ragged array layouts for correct concatenation when writing datasets one contig at a time.
- bug where init_intervals would not initialize all available tracks.
- track_to_intervals had wrong n_intervals and thus, wrong offsets.
- track_to_intervals had wrong n_intervals and thus, wrong offsets.
- bug in computing max ends.
- match serde for genome tracks.
- bug in open state management.
- bug when writing genotypes where the chromosome of the requested regions is not present in the VCF.
- bug getting intersection of samples available.
- bug getting intersection of samples available.
- sum wrong axis in adjust multi index.
- make GVLDataset __getitem__ API  match torch Dataset API (i.e. use raveled index)
- QOL improvements.
- incorrect genotypes returned from VCF when queries have overlapping ranges.
- wrong shape.
- wrong shape.

### Refactor

- move construct virtual data to loader so utils import faster.
- move construct virtual data to loader so utils import faster.
- rename util to utils.
- rename util to utils.
- move write under dataset directory. perf?: move indexing operations into numba.
- move cli to script outside package, faster help message.
- break up dataset implementation into smaller files. refactor!: condense with_ methods into single with_settings() methods. feat: sel() and isel() methods for eager retrieval by sample and region.

### Perf

- when opening witih settings and providing a reference, but return_sequences is false, don't load the reference into memory.

## v0.3.0 (2024-03-15)

### Feat

- write ZarrTracks in smaller chunks.
- write ZarrTracks in smaller chunks.

### Fix

- remove wip vidx feature.
- relax numba version constraint
- rounding issues for setting fixed lengths on BED regions.
- more informative vcf record progress bar.

## v0.3.0rc6 (2024-03-11)

### Feat

- improve record query performance by allowing nearest_nonoverlapping index adjustment to be computed on-the-fly in the weighted activity selection algorithm and thus also benefit from early stopping.
- more descriptive progress bar for constructing ZarrGenos from another file.
- add progress bar for reading VCF records.

### Fix

- pylance update, catch possibly unbound variables.
- instead of failing, raise warning when encountering non-SNP, non-INDEL variants and skip them.

## v0.3.0rc5 (2024-03-04)

### Fix

- more descriptive pbar when writing ZarrTracks from another reader.
- BigWigs, only keep contigs that are shared across all bigwigs.
- better error messages and catching cases for non-SNP, non-INDEL variants.
- avoid segfault caused when a TensorStore is forked to new processes.
- make ZarrTracks implement Reader protocol. feat: add NumpyGenos for in-memory representation. feat: better ZarrGenos.from_recs_genos progress bar.

## v0.3.0rc4 (2024-02-29)

### Fix

- naming of .ends.gvl.arrow to .gvl.ends.arrow so file suffix parsing works correctly.

## v0.3.0rc3 (2024-02-29)

## v0.3.0rc2 (2024-02-29)

### Fix

- remove pyd4 dependency, had unspectacular performance.

## v0.3.0-rc.1 (2024-02-28)

### Feat

- add ZarrTracks for much faster performance than D4.
- finish deprecating parallel GVL.

### Fix

- implementation of Haplotypes with re-alignment of tracks, no runtime errors. Pending unit tests.
- implementation of Haplotypes with re-alignment of tracks, no runtime errors. Pending unit tests.
- deprecate vcf, tiledb, and zarr readers and associated types.

## v0.2.5 (2024-02-26)

### Fix

- raise informative error for unnormalized VCFs.
- remove print statement and add zarr dependency.
- VCFGenos needed offset information.
- bug in construct_haplotypes, updated shift too early. feat: support for VCF and Zarr/Tensorstore for parallel access to genotypes.

## v0.2.3 (2024-02-12)

### Fix

- wrong syntax with in_memory FASTA and cast queries to 1d for FastaVariants.

## v0.2.2 (2024-02-07)

## v0.2.1 (2024-02-02)

### Fix

- update seqpro version.
- update seqpro version.

## v0.2.0 (2023-12-29)

### Feat

- rename RLE table to intervals. WIP generalizing to arbitrary groupings and value columns.
- rename RLE table to intervals. WIP generalizing to arbitrary groupings and value columns.

### Fix

- include tqdm dependency
- non-contiguous genotypes array when using multiple regions in pgen.
- update tests to use relative paths and reflect changes to API
- handle contig normalization when file has mixed contigs prefixes.
- bug in Buffer class
- bug in Buffer class
- infer contig prefix for FASTA.
- return NDArray from Reader instead of DataArray for greater portability and performance.
- only slice batch_dims when fetching buffers.
- faster FASTA reads, skip sequences that aren't needed.
- broadcast track to have ploid dimension.

## v0.1.18 (2023-12-20)

### Feat

- **api**: remove jitter_bed from GVL.set and GVLDataset.set

### Fix

- big speed up of GVL initialization, especially when BED file has many unique contigs.
- make jitter_bed jitter each instance independently.
- speed up partition_bed when # of unique contigs is very large by parallelizing execution across contigs.

## v0.1.17 (2023-12-17)

### Feat

- pass all tests with weighted activity selection implementation.
- lazily open Fasta file handle, keeping it open after first read.
- lazily open Fasta file handle, keeping it open after first read.
- generic type annotation for random_chain.
- automatically infer torch DDP usage.
- add transform to map-style dataset. fix: remove region from GVL.sizes, should only have batch_dims excluding region.
- better protocol typing for Reader. feat: random_chain utility function to facilitate randomly chaining GVL loaders.
- experimental map-style torch dataset.
- support torch DDP by specifying distributed framework to GVL. fix: work-in-progress on proper max_end calculation.
- minimum batch dim sizes when shuffle=True (i.e. for training). feat: parallel processing of query regions in pgen and fastavariants. fix: compute max deletion lengths with weighted activity selection, remark on intractable aspects of problem and when heuristic fails. Handle failure in construct haplotypes function. feat[wip]: optionally converting PGEN genotypes to an N5 store, currently segfaults for unknown reasons. Gets further with longer sleep cycles. feat: add chunked attribute to readers so that GVL can attempt to respect chunked layouts. fix: negative indices when slicing VLenAlleles. feat: concat VLenAlleles.

### Fix

- reset partition counters on iteration start.
- randomly sample keys in random_chain.

## v0.1.16 (2023-11-28)

### Fix

- batch dimension can end up in wrong axis after vectorized indexing depending on batch_dims.

## v0.1.15 (2023-11-20)

### Fix

- in_memory Fasta holds wrong data.

## v0.1.14 (2023-11-20)

## v0.1.13 (2023-11-17)

## v0.1.12 (2023-11-16)

## v0.1.11 (2023-11-14)

## v0.1.9 (2023-11-06)

### Feat

- do not pre-compute diffs since it is only used once and this reduces memory usage.
- initial implementation of generalized haplotype construction for re-aligning tracks.
- switch buffer slicing alg depending on batch size.
- change type annotation to Mapping for covariance.
- better docstring.
- add method to get PyTorch dataset from GVL class.

### Fix

- better docstring.
- return region index with return_index. feat: specify order of arrays in return_tuples.
- increment buffer idx_slice by amount actually copied from buffer instead of batch_size, which is sometimes too large.
- readers with no non-length dimensions. feat: allow Fasta to be in-memory.

## v0.1.10 (2023-11-08)

### Feat

- improve speed for short seq lengths, large batch sizes. fix: bug in reverse complementing.
- update README.
- bump version.
- build 0.1.1
- draft support for PGEN split by contig.
- bump version to 0.1.0
- tests for indel support.
- option to disable jittering of haplotypes that are longer than query regions.
- implement stranded regions.
- add option to jitter bed regions.
- passing strand info to read(), 1 for forward and -1 for reverse.
- initial (buggy) implementation drafting spliced, multiregion `read` functions.
- split non-overlapping ROIs into separate partitions.
- organize kwargs docstring.
- make SyncBuffer work. Several errors in construct haplotypes with indels.
- enable make concurrent reads again, but without single buffer allocation per process. This remains WIP. Comm overhead might make this a bad idea anyway.
- allocate a buffer once and only once for each call to iter(). Pass a sliced view of this buffer to readers to fill up. Not implemented for multi-process work.
- bump version.
- infer contig prefix for TileDB-VCF. Also deprecate TileDB-VCF for now given issues creating TileDB-VCF datasets (segfaults) and no implementation for indels from TileDB-VCF (yet).
- bump version for bugfix.
- add license info to pyproject.toml

### Fix

- not all batch dims need be in every loader, handle this case.
- work-in-progress on wrong output lengths from fasta_variants.
- buffer length axis slicer was wrong length, should be computed by total length of *merged* regions.
- buffer length axis slicer was wrong length, should be computed by total length of regions.
- splice utils.
- attribute error.
- comment why versions are 0.0.0.
- dynamic versioning config.
- relax virtual data alignment constraints from exact join to inner join. feat: use dynamic versioning.
- make splicing util funcs generalize to n-dim arrays with length as the final axis.
- improve perf by not having batches as xr.Datasets.
- partitioned the wrong bed, jittered bed at wrong point in loop.
- forgot to cache jit function.
- batch_idx generation.
- computing relative starts for slicing buffers.
- computing max_ends.
- dim idx iteration.
- make strand column optional.
- forgot to pass contig to end_to_var_idx in Pgen read_for_hap.
- init Fasta.rev_strand_fn when alphabet is str. fix: using sample subsets with Pgen.
- uppercase alphabet when passed as a string.
- pass all tests! allow ploid kwarg in pgen reader, fix bugs with variant searching and max_end and end_idx calculation.
- pass all tests! allow ploid kwarg in pgen reader, fix bugs with variant searching and max_end and end idx calculation.
- consts for tracking buffer_idx column meanings. TODO reverse complement (or just reverse) data when slicing it from the buffer. Reverse complementing while constructing buffers requires partitions to be broken up more since only regions on the same strand can be merged.
- add pre-commit to dev dependencies.
- no variants in any query regions.
- ignore false positive dask.empty typing error.
- forgot to jit construct_haplotypes_with_indels().
- forgot comma.
- handle overlapping variants (i.e. genotype == ALT at same position in same sample) by only applying the first encountered.
- move ref_idx for deletions. feat: expose seed arg for fastavariants for determinism.
- checking that sample subset is all in pgen file.
- VLenAlleles slicing with None start. feat: cache pvar as arrow file.
- slicing VLenAlleles with start=None

## v0.0.2 (2023-10-11)

### Feat

- update README
- prepare to publish on pypi.
- reorganize loader code and add `set` method to update parameters that dont require re-initializing Ray Actors. fix: clean up BigWig docstring, plan for deprecation in favor of a method to convert to RLE table for big performance boost.
- reorganize code, minor changes.
- tested that ray-based loader runs.
- initial concurrent implementation with Ray.
- concurrent.futures based async buffering. Unfortunately, benchmarking shows this is slower than a single-threaded implementation.
- optimize buffer slicing. fix: setting uniform length.
- minor updates, increase fudge factor for memory usage.
- make libraries for different variant formats optional.
- reorganize, move loader into separate file.
- add pgen reader.
- optional lazy loading for RLE table.
- RLE table reader, corresponding to the BED5+ format.
- better docstring on Zarr reader.
- initial Zarr reader.
- more docstrings. fix: dtype conversion in bigwig.
- view_virtual_data to preview dimensions from combined readers and test that they are compatible. feat: weighted upsampling for entries that appear in batch dimensions.
- include GVL in __all__ imports. fix: Reader docstring.
- comments on how to implement async reads.
- return batch dim indices.

### Fix

- change shuffle of GVL.partitioned_bed to respect deprecation of random.shuffle's second argument. feat: make GVL.readers a dict.
- add license, description, repo link.
- prep for poetry to pypi.
- poetry build issues.
- wrong dtype for Fasta without padding. feat: optimize construct haplotypes with indels, parallel helps. fix: pgen position from 1-based to 0-based. fix: indexing bugs from converting code for 1 contig to multiple contigs in pgen.read().
- dtype of variant sizes.
- make construct_haplotypes_with_indels jittable.
- relax ray version constraint by not using subscript ObjectRef type.
- passing sample subsets correctly and tracking buffer use.
- update bnfo-environment.yml.
- wrong col names.
- export view_virtual_data in __all__. fix: switch bigwig to shared memmap and joblib, ray docs on shared memmory were less clear.
- partial batches.
- make GVL a proper iterator.
- accessing and padding for out of bounds regions.
- batch_dim issues, return_index issues, drop_last issues.
