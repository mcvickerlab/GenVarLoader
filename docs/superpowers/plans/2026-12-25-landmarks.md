# Landmark Positions (#480) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `ds.with_landmarks(...)` makes every `.svar3` haplotype read also return each landmark's index in each returned haplotype.

**Architecture:** A `LandmarkSink` wraps the existing `HapSink`s and records output indices while `reconstruct_haplotype_core` (unchanged) writes bases. The two SVAR3 kernels take optional landmarks and fill a caller-owned position array. In Python, `Dataset` holds the coordinates in on-disk region order; the query path makes one per-batch `LandmarkBatch`, passes it to the reconstructor, and appends its positions as the last output.

**Tech Stack:** Rust (ndarray, rayon, PyO3/numpy), Python, NumPy, polars, pytest.

**Spec:** `docs/superpowers/specs/2026-12-25-landmarks-and-pairs-design.md` ("PR 1: landmarks"). Read it first.

## Global Constraints

- `.svar3` only, `"haplotypes"` output only. No feature work in SVAR1/SVAR2 code.
- `reconstruct_haplotype_core` is not modified. Reads without landmarks run the current code.
- `pos` is dense `int32`, `(batch, ploidy, K)`; `-1` means no position. `K` is the longest row in the whole dataset.
- Output order: `(haps[, tracks], pos)`, then `return_indices` indices.
- Existing FFI return types and positional arguments do not change; new arguments are keyword, default `None`.
- Docstrings are Google style. Branch `feat/landmarks-and-pairs`, PR to `main`.
- After any `src/` edit run `pixi run -e dev maturin develop --release` before pytest.
- Builds and test suites run through Slurm (`srun -c 8 --mem=32G ...`; read the `slurm` skill). Never raise pytest's `-n` above the task default. `rtk` is not installed on this pod.

## Review Focus

1. A subset that repeats a region (`subset_to(regions=[0, 0])`) given an array whose repeated rows differ: `ValueError`, not a silent last-write-wins. (Task 3)
2. Regions not in sorted order: positions follow `ds.regions` order, not on-disk order. (Task 3)
3. Float columns or values outside int32: `ValueError` naming the problem, never a wrapped or truncated coordinate. (Task 3)
4. Every row empty (`K = 0`): `pos` has shape `(batch, ploidy, 0)` and loaders still work. (Tasks 3 and 4)
5. Calling `with_len` after `with_landmarks`: landmarks are kept (`with_len` rebuilds the dataset field by field). (Task 3)

## Files

| File | Change |
|---|---|
| `src/reconstruct/landmarks.rs` (new) | `LandmarkSink` and its tests |
| `src/reconstruct/mod.rs` | `mod landmarks`, re-export |
| `src/svar3/reconstruct.rs`, `src/svar3/plan.rs`, `src/ffi/mod.rs` | optional landmarks through both kernels |
| `python/genvarloader/_dataset/_landmarks.py` (new) | parsing, storage, per-batch request |
| `python/genvarloader/_dataset/{_impl,_query,_svar3_haps,_reconstruct}.py` | API and plumbing |
| `python/genvarloader/{_double_buffered_loader,_producer,_slot_overhead}.py` | producer replay and sizing |
| `tests/dataset/test_landmarks.py`, `tests/dataset/test_landmarks_loaders.py` (new) | Python tests |

---

### Task 1: `LandmarkSink`

**Files:** Create `src/reconstruct/landmarks.rs`; modify `src/reconstruct/mod.rs`.

**Interfaces:**
- Produces:

```rust
/// One query's landmarks, sorted by coordinate; `.1` is the input column.
pub(crate) fn sort_landmarks(row: ArrayView1<i32>) -> Vec<(i32, usize)>;

pub(crate) struct LandmarkSink<'a, S: HapSink> { /* inner, sorted, pos, at */ }
impl<'a, S: HapSink> LandmarkSink<'a, S> {
    /// `pos` has one slot per input column and is filled with -1 here.
    pub(crate) fn new(inner: S, sorted: &'a [(i32, usize)], pos: &'a mut [i32]) -> Self;
    pub(crate) fn into_inner(self) -> S;
}
```

- [ ] **Step 1: Write the failing hand-written tests** in `landmarks.rs`. Helper `run(vars: &[(i64, i64, &[u8])], ref_len, ref_start, shift, length, landmarks: &[i32]) -> Vec<i32>` drives `reconstruct_haplotype_core` with a `LandmarkSink<ByteSink>`; `vars` are `(pos, ilen, alt)`. Reference length is 20 unless noted.

| Test | vars | start, shift, length | landmarks | expected |
|---|---|---|---|---|
| `reference_and_outside` | none | 5, 0, 5 | `[4, 5, 9, 10, -1]` | `[-1, 0, 4, -1, -1]` |
| `snp` | `(7, 0, "T")` | 5, 0, 5 | `[7, 8]` | `[2, 3]` |
| `insertion` | `(7, 2, "ATT")` | 5, 0, 8 | `[7, 8]` | `[2, 5]` |
| `deletion` | `(7, -2, "A")` | 5, 0, 5 | `[7, 8, 9, 10]` | `[2, -1, -1, 3]` |
| `deletion_spans_start` | `(3, -4, "A")` | 5, 0, 5 | `[5, 7, 8]` | `[-1, -1, 0]` |
| `snp_and_deletion_same_pos` | `(7, 0, "T")`, `(7, -2, "A")` | 5, 0, 5 | `[7, 8]` | `[2, 3]` |
| `shift_cuts_allele_start` | `(5, 2, "ATT")` | 5, 1, 4 | `[5, 6]` | `[-1, 2]` |
| `padding` | none, ref_len 8 | -2, 0, 12 | `[-2, 0, 7, 8]` | `[-1, 2, 9, -1]` |
| `unsorted_duplicates_nulls` | none | 5, 0, 5 | `[8, -1, 6, 8]` | `[3, -1, 1, 3]` |

- [ ] **Step 2: Write the failing randomized test** `landmarks_match_annotated_bytes` (2,000 seeded cases; copy the splitmix64 `Rng` pattern from `src/svar3/plan.rs` tests). Random sorted variants (SNP, insertion, deletion, repeated positions), `ref_start` in `[-10, ref_len)`, shifts and lengths. Reference bytes are uppercase, each allele's first byte is `b'a'` and later bytes are `b'b'`. Landmarks are every coordinate in `[-3, ref_len + 3)`, shuffled. The oracle for coordinate `g` is the output index `i` with `annot_ref_pos[i] == g` and (`annot_v_idxs[i] == -1` or `out[i] == b'a'`), else `-1`; coordinates outside `[0, ref_len)` are always `-1`. Assert that:
  - `LandmarkSink<ByteSink>` positions equal the oracle;
  - its bytes equal a plain `ByteSink`'s;
  - `LandmarkSink<SegmentSink>` gives the same positions and the same segments as a plain `SegmentSink`.

- [ ] **Step 3: Run** `srun -c 8 --mem=32G pixi run -e dev cargo test --release landmarks`. Expected: does not compile (`LandmarkSink` undefined).

- [ ] **Step 4: Implement.** `sort_landmarks` keeps every entry. Each `HapSink` method forwards to `inner`, then advances `at`:
  - `pad(n)`: records nothing.
  - `ref_copy(ref_pos, n)`: for each entry with coordinate in `[ref_pos, ref_pos + n)` (start found with `partition_point`), `pos[col] = at + (coord - ref_pos)`.
  - `allele(.., byte_off, n, a)`: only when `byte_off == 0 && n > 0`, every entry with coordinate `a.pos` gets `at`.

- [ ] **Step 5: Run** the Step 3 command. Expected: PASS.
- [ ] **Step 6: Commit** `feat(rust): record landmark output positions with a wrapping HapSink`.

---

### Task 2: Landmarks through the SVAR3 kernels

**Files:** Modify `src/svar3/reconstruct.rs` (`reconstruct_haplotypes`, `reconstruct_cells_into`), `src/svar3/plan.rs` (`plan_haplotypes`), `src/ffi/mod.rs:3852` and `:4240`. Test: `tests/dataset/test_svar3_plan.py`.

**Interfaces:**
- Consumes: Task 1.
- Produces: both `reconstruct_haplotypes_from_svar3` and `plan_svar3_haplotype_segments` accept keyword arguments `landmarks: int32 (n, K) | None = None` and `landmark_pos: writable C-contiguous int32 (n * P, K) | None = None`. Row `q * P + p` receives positions in the haplotype **before** reverse-complement (`to_rc` does not change them). `K >= 1`.

- [ ] **Step 1: Write failing tests** in `test_svar3_plan.py`, using its `_groups` and `_cpu` helpers, for `output_length` in `(-1, 50)`, jitter in `(0, 3)`, random shifts, and `filter_exonic` in `(False, True)`:

```python
def test_landmarks_cpu_and_plan_agree(...):
    # landmarks: per query, np.arange(start - 2, start + 70) reshaped to (n, 72)
    assert_array_equal(pos_cpu, pos_plan)
    assert_array_equal(bytes_with_landmarks, bytes_without)
    assert (pos_cpu >= 0).any() and (pos_cpu == -1).any()

@pytest.mark.parametrize("bad", ["only_one_given", "wrong_n", "wrong_k", "not_contiguous"])
def test_landmarks_bad_shapes_raise(bad): ...  # pytest.raises(ValueError, match="landmark")
```

- [ ] **Step 2: Run** `srun -c 8 --mem=32G pixi run -e dev pytest tests/dataset/test_svar3_plan.py -q`. Expected: the new tests FAIL with an unexpected keyword argument.
- [ ] **Step 3: Implement.** Add `landmarks: Option<(ArrayView2<i32>, &mut [i32])>` as the last parameter of `reconstruct_haplotypes`, `reconstruct_cells_into` and `plan_haplotypes`; the spliced driver passes `None`. Sort each query's row once and share it across ploids. Split `landmark_pos` with `chunks_mut(K)` and pair one chunk with each row, so rows stay disjoint under rayon. Branch per row: `None` calls the core with the bare sink exactly as today; `Some` wraps it. Validate shapes in one FFI helper shared by both entry points.
- [ ] **Step 4: Rebuild, then run** the Step 2 command and `srun -c 8 --mem=32G pixi run -e dev cargo test --release svar3`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(svar3): fill landmark positions in the haplotype kernels`.

---

### Task 3: `Dataset.with_landmarks`

**Files:** Create `python/genvarloader/_dataset/_landmarks.py`, `tests/dataset/test_landmarks.py`. Modify `_impl.py`, `_query.py`, `_svar3_haps.py`, `_reconstruct.py`.

**Interfaces:**
- Consumes: Task 2's keyword arguments.
- Produces:

```python
# _landmarks.py
def landmark_matrix(values: pl.Series | NDArray) -> NDArray[np.int32]:
    """(n, K) coordinates; short rows and nulls are -1. Integer or list-of-integer Series, or 2-D integer array."""

@dataclass(frozen=True, slots=True)
class Landmarks:
    coords: NDArray[np.int32]   # (R, K), ON-DISK region order, full dataset
    ploidy: int
    def batch(self, r_idx: NDArray[np.integer]) -> "LandmarkBatch": ...

@dataclass(slots=True)
class LandmarkBatch:
    coords: NDArray[np.int32]   # (b, K)
    pos: NDArray[np.int32]      # (b, P, K), starts at -1
    def reverse(self, to_rc: NDArray[np.bool_] | None, lengths: NDArray[np.integer]) -> None:
        """i -> L - 1 - i for valid positions of marked queries; lengths is (b, P)."""

# _impl.py, on Dataset
_landmarks: Landmarks | None = None
def with_landmarks(self, landmarks: str | NDArray[np.integer] | None) -> "Dataset": ...
def _check_landmarks(self) -> None: ...
```

- [ ] **Step 1: Write failing tests** in `test_landmarks.py`, reusing the `src`, `stores`, `written` fixtures and `_BED` from `test_svar3_dataset.py`:

```python
def test_matches_svar1_annotated(written, src, output_length, jitter, deterministic): ...
```
  Parametrize `output_length` over `("ragged", "variable", 50)`, jitter `(0, 3)`, deterministic `(True, False)`. Open both written datasets with `rng=1234`. Landmarks are `chromStart - 4 .. chromEnd + 4` for each region. The oracle uses SVAR1 `with_seqs("annotated")`: look up `ref_coords == g` in each row, taking the lowest index in reference orientation (the highest for a reverse-complemented row, over its unpadded length). Skip a landmark whose allele may have lost its first base: it matches an allele byte (`var_idxs >= 0`), `deterministic=False`, and that byte is the row's first in reference orientation. Also assert that haplotypes are identical with and without landmarks.

```python
def test_from_svar3_equals_written(...)            # same pos from both ways of opening
def test_region_order(...)                         # shuffled BED: ds[i, s] pos equals the sorted BED's row
def test_column_and_array_inputs_agree(...)        # int column -> K == 1; list column, null and short rows -> -1
def test_index_shapes(...)                         # ds[0, 0] -> (P, K); ds[:2, :3] -> (2, 3, P, K); 2-D index arrays
def test_subset(...)                               # kept by subset_to; array on a subset -> -1 elsewhere after to_full_dataset
def test_repeated_region_conflict_raises(...)      # subset_to([0, 0]) with differing rows; identical rows are fine
def test_settings_after_landmarks_are_kept(...)    # with_len, with_settings, with_seqs(HapOpt(deferred=True))
def test_none_turns_off(...)                       # ds[0, 0] is no longer a tuple
def test_empty_rows(...)                           # all-empty lists -> shape (b, P, 0)
def test_bad_values_raise(...)                     # float column, float array, 1-D array, wrong n_regions, 2**31, missing column
def test_deferred_pos_equals_eager(...)            # HapOpt(deferred=True): (HapPayload, pos), same pos, both strands
def test_exonic(...)                               # var_filter="exonic": pos matches SVAR1 annotated with the same filter
def test_tracks(...)                               # (haps, tracks, pos) with realign_tracks True and False
def test_unsupported_raise_in_either_order(setting) # SVAR1 store, spliced, translate, reference, annotated, variants, windows, no seqs
```
  In the last test, set the option before and after `with_landmarks`; `with_landmarks` or the first read must raise `ValueError` naming the setting. Build the track dataset the way `test_svar3_dataset.py` builds its own.

- [ ] **Step 2: Run** `srun -c 8 --mem=32G pixi run -e dev pytest tests/dataset/test_landmarks.py -q`. Expected: FAIL, `Dataset` has no attribute `with_landmarks`.
- [ ] **Step 3: Implement `_landmarks.py`** as specified above. Reject non-integer dtypes and values outside int32 with `ValueError`.
- [ ] **Step 4: Implement the `Dataset` side.**
  - A column name is read from `_full_bed`, so it covers every region even on a subset. An array has one row per `self.regions` row; map row `i` to input region `region_subset_idxs[i]` (or `i`), fill other rows with `-1`, and raise if repeated regions disagree.
  - Convert input order to on-disk order: `coords[idxer.full_region_idxs] = by_input`.
  - `ploidy` is `_seqs.ploidy`.
  - Pass `_landmarks=self._landmarks` in **both** constructors inside `with_len`.
  - `_check_landmarks` raises unless `_seqs` is `Svar3Haps`, `_seqs_kind == "haplotypes"`, the dataset is unspliced and `hap_opt.translate` is off. Call it from `with_landmarks`, `__getitem__`, `_output_bytes_per_instance` and `to_dataloader`.
- [ ] **Step 5: Implement the read path.**
  - `QueryView` gets `landmarks: Landmarks | None = None`. `_getitem_unspliced` builds `batch = view.landmarks.batch(r_idx)`, passes `landmarks=batch` to `view.recon` only when set, and appends `batch.pos` after the RC step. In `getitem`, add `np.ndarray` to `_AS_IS` so `pos` is never padded or cut.
  - Add `landmarks: LandmarkBatch | None = None` to `Svar3Haps.__call__`, `get_haps_and_shifts`, `_payload` and `_plan_rows`, and to `HapsTracks.__call__` and `SeqsTracks.__call__`. The composed ones forward it to the sequence reconstructor only when set, so other backends keep their signatures.
  - Per contig group, pass `coords[qsel]` and a scratch `(len(qsel) * P, K)` array, then write it to `pos[qsel]`. Skip the kernel arguments when `K == 0`.
  - After the groups, call `reverse(to_rc, lengths)` once with row lengths before padding: `out_lengths` for bytes, the plan's `row_len` for payloads.
- [ ] **Step 6: Run in parallel** the Step 2 command and `srun -c 8 --mem=32G pixi run -e dev pytest tests/dataset/test_svar3_dataset.py tests/dataset/test_from_svar3.py tests/dataset/test_svar3_plan.py -q`. Expected: PASS.
- [ ] **Step 7: Commit** `feat: return landmark positions with SVAR3 haplotypes (#480)`.

---

### Task 4: Loaders

**Files:** Modify `_impl.py` (`_output_bytes_per_instance`), `_double_buffered_loader.py` (`_build_producer_schema`), `_producer.py` (`_apply_schema`), `_slot_overhead.py`. Create `tests/dataset/test_landmarks_loaders.py`.

**Interfaces:**
- Consumes: `Dataset._landmarks`.
- Produces: schema key `"landmarks"`: `Landmarks.coords` as an int32 ndarray, absent when off.

- [ ] **Step 1: Write failing tests**, following the fresh-interpreter-with-timeout pattern in `test_from_svar3_loaders.py`:

```python
def test_loader_matches_indexing(mode, n_landmarks): ...
    # mode in (None, "buffered", "double_buffered"), n_landmarks in (0, 3), batch_size 7
    # concatenated (haps, pos) equal ds[:, :] flattened region-major
def test_return_indices_order(): ...     # mode=None: batch is (haps, pos, r_idx, s_idx)
def test_subset_double_buffered(): ...   # subset_to(regions=[5, 0, 9], samples=["S2", "S0"])
def test_spawned_worker(): ...           # mode=None, num_workers=1, spawn context
def test_bytes_per_instance(): ...       # with landmarks minus without == 4 * ploidy * K, every cell
def test_unsupported_raises_at_construction(): ...  # to_dataloader raises, not the first batch
```
  In `tests/gpu/test_hap_device_delivery.py`, extend the existing haplotype loader test: `to_dataloader(device=...)` yields `(DeviceHaps, pos)` with `pos` equal to the CPU read.

- [ ] **Step 2: Run** `srun -c 8 --mem=32G pixi run -e dev pytest tests/dataset/test_landmarks_loaders.py -q`. Expected: the `double_buffered` and byte-size tests FAIL.
- [ ] **Step 3: Implement.** Add `4 * ploidy * K` in the haplotypes branch of `_output_bytes_per_instance`, with or without `include_offsets`. Count one more array in `_array_counts`. Emit the schema key, and in `_apply_schema` restore it last with `dataclasses.replace(ds, _landmarks=Landmarks(coords, ds._seqs.ploidy))`: the coordinates are already in on-disk order.
- [ ] **Step 4: Run in parallel** the Step 2 command and `srun -c 8 --mem=32G pixi run -e dev pytest tests/dataset/test_from_svar3_loaders.py tests/unit/test_buffered_loader.py tests/unit/test_double_buffered_loader.py -q`. If the pod has a free GPU, also run `srun --gres=gpu:1 -c 8 --mem=32G pixi run -e dev pytest tests/gpu -q`; otherwise report it as not run. Expected: PASS.
- [ ] **Step 5: Commit** `feat: carry landmark positions through every dataloader mode`.

---

### Task 5: Docs, speed check and PR

**Files:** `docs/source/{api,dataset,faq}.md`, `README.md`, `skills/genvarloader/SKILL.md`.

- [ ] **Step 1: Write docs.** `dataset.md`: a "Landmark positions" section with the spec's API example, its position table, and the `.svar3`/haplotypes/unspliced limits. `faq.md`: "Where is my splice site in each haplotype?" linking to it. `api.md`: make sure `Dataset.with_landmarks` renders. `README.md`: one feature line. `SKILL.md`: the method, output order and `-1` meaning, plus a gotcha that array rows follow `ds.regions` order.
- [ ] **Step 2: Speed check.** Time `ds[:, :]` for SVAR3 haplotypes without landmarks on this branch and on `main`, both built `--release`, in the same Slurm allocation. Alternate the two builds for at least 5 rounds, keep the script under about a minute, and record medians. If the branch is more than 3% slower, find the cause before continuing.
- [ ] **Step 3: Full checks,** as separate parallel Slurm jobs sized so they fit the node together: `pixi run -e dev test`; `pixi run -e dev test-slow`; `ruff check python/ tests/`, `ruff format --check python/ tests/`, `typecheck` and `python scripts/docstring_style.py --check python/genvarloader`; `cargo clippy --release`; `pixi run -e docs doc`. Expected: all pass.
- [ ] **Step 4: Commit** `docs: document landmark positions`. Ask the user before pushing and opening the PR ("Closes #480").
