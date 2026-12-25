# PairDataset (#479) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `gvl.PairDataset` turns a table of `(region, sample)` pairs into a one-dimensional dataset with batching and shuffling, without a written dataset.

**Architecture:** `PairDataset` holds a `Dataset` plus parallel `r_idx`/`s_idx` arrays and reads `dataset[r_idx[i], s_idx[i]]`. `from_svar3` merges repeated regions and opens only the named samples. Loading reuses the `Dataset` loaders; `ChunkPlanner` learns to take one byte size per listed pair.

**Tech Stack:** Python, NumPy, polars, PyTorch (optional), pytest.

**Spec:** `docs/superpowers/specs/2026-12-25-landmarks-and-pairs-design.md` ("PR 2: `PairDataset`"). Read it first.

**Prerequisites:** the landmarks plan (#480) is done, and the fixes for #481, #482 and #483 are merged into `main` and into this branch. Tasks 1 and 2 need only #480. Task 3 needs both.

**Change from the spec:** the spec says buffered `shuffle=True` keeps one order per loader. #481 fixes that, so pairs reshuffle on every `iter(loader)` in every mode, and the "build a new loader each epoch" note is dropped.

## Global Constraints

- Table columns are `chrom`, `chromStart`, `chromEnd`, `sample` and optional `strand`; no aliases.
- Row order is preserved, repeated pairs are allowed, extra columns are kept in `pairs.table`.
- There is no `PairDataset.with_landmarks`.
- `return_indices=True` appends pair indices, not region and sample indices.
- Nothing in the pair path allocates or sizes `R x S`.
- Importing `genvarloader` without torch must still work.
- Builds and test suites run through Slurm; never raise pytest's `-n` above the task default. `rtk` is not installed on this pod.

## Review Focus

1. `sample` read as integers from a CSV (IDs like `1001`): matched to the store's string names, not "unknown sample". (Task 2)
2. Null `sample` or coordinates, and an empty table: `ValueError` naming the column or the empty table. (Task 2)
3. Regions equal except for landmarks: kept as separate regions, each pair gets its own positions. (Task 2)
4. Negative, out-of-range and empty selections: `pairs[-1]` works, `pairs[len(pairs)]` raises `IndexError`, `pairs[:0]` has a batch of 0. (Task 1)
5. Labels joined by index under shuffle: `pairs.table[idx]` matches the batch in every mode. (Task 3)

---

### Task 1: `PairDataset` over an existing `Dataset`

**Files:** Create `python/genvarloader/_dataset/_pairs.py`, `tests/dataset/test_pairs.py`. Modify `python/genvarloader/__init__.py`, `docs/source/api.md`.

**Interfaces:**
- Produces:

```python
class PairDataset:
    def __init__(self, dataset: Dataset, r_idx: ArrayLike, s_idx: ArrayLike, *, table: pl.DataFrame | None = None): ...
    dataset: Dataset
    r_idx: NDArray[np.intp]
    s_idx: NDArray[np.intp]
    table: pl.DataFrame | None
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int | slice | ArrayLike) -> Any: ...
    def with_len(self, output_length) -> "PairDataset": ...
    def with_seqs(self, *args, **kwargs) -> "PairDataset": ...
    def with_tracks(self, *args, **kwargs) -> "PairDataset": ...
    def with_settings(self, **kwargs) -> "PairDataset": ...
```

- [ ] **Step 1: Write failing tests** (fixtures from `test_svar3_dataset.py`; 40 seeded random pairs with repeats):

```python
def test_reads_match_dataset(kind): ...   # reference, haplotypes, haplotypes with landmarks, variants
    # pairs[i] == ds[r[i], s[i]]; pairs[3:17], pairs[[5, 0, 5]], pairs[mask] == ds[r[sel], s[sel]]
def test_index_edges(): ...               # pairs[-1]; IndexError at len(pairs); pairs[:0] batch of 0; wrong-length mask raises
def test_forwarding_returns_new_pairs(): ...  # with_len(50) changes the copy, not the original; table and indices kept
def test_bad_inputs_raise(): ...          # unequal lengths, 2-D or float indices, index beyond ds.shape, spliced dataset,
                                          # with_settings(splice_info=...)  -> ValueError
def test_with_landmarks_absent(): ...     # not hasattr(pairs, "with_landmarks")
```
- [ ] **Step 2: Run** `srun -c 8 --mem=32G pixi run -e dev pytest tests/dataset/test_pairs.py -q`. Expected: FAIL, no attribute `PairDataset`.
- [ ] **Step 3: Implement.** Negative region or sample indices are normalized against `dataset.shape` in the constructor. An integer index passes two Python ints, so the `Dataset` drops the batch dimension. If `Dataset` cannot serve an empty array index for some output kind, fix that in `_query.py` rather than special-casing it here. Export `PairDataset` in `__all__` and add its `api.md` entry.
- [ ] **Step 4: Run** the Step 2 command. Expected: PASS.
- [ ] **Step 5: Commit** `feat: add PairDataset over an existing Dataset (#479)`.

---

### Task 2: `PairDataset.from_svar3`

**Files:** Modify `_pairs.py`, `tests/dataset/test_pairs.py`.

**Interfaces:**
- Consumes: `landmark_matrix(values) -> (n, K) int32` from `_landmarks.py`; `Table._read_path(path) -> pl.DataFrame` from `_table.py`; `Dataset.from_svar3`; `Dataset.with_landmarks`.
- Produces:

```python
@classmethod
def from_svar3(cls, svar3, pairs: str | Path | pl.DataFrame, reference, *, landmarks: str | None = None,
               max_jitter: int = 0, jitter: int = 0, rng=False, deterministic: bool = True,
               rc_neg: bool = True, var_fields: list[str] | None = None) -> "PairDataset": ...
```

- [ ] **Step 1: Write failing tests:**

```python
def test_from_svar3_matches_grid(): ...
    # shuffled table with repeated pairs and an extra "label" column; each pairs[i] equals the same cell of
    # Dataset.from_svar3 over the full BED; pairs.table equals the input, including "label"
def test_merges_regions_and_samples(): ...
    # pairs.dataset.shape == (distinct regions, distinct named samples)
def test_same_coordinates_different_strand_or_landmarks_stay_separate(): ...
def test_table_formats(suffix): ...       # .csv, .tsv, .txt, .parquet, .arrow, .ipc give equal reads
def test_list_landmarks_from_parquet(): ...
def test_integer_samples(): ...           # store whose sample names are "1001", "1002"; table column is Int64
def test_bad_tables_raise(): ...          # each missing column, unknown sample, null sample, null chromStart,
                                          # empty table, landmarks column missing -> ValueError naming it
def test_seeded_jitter_and_shifts(): ...  # same rng, jitter, deterministic=False: equals ds[r_idx, s_idx] with that rng
```
- [ ] **Step 2: Run** the Task 1 test command. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** Cast `sample` to string. Build a key frame from `chrom`, `chromStart`, `chromEnd`, `strand` if present, and the `K` integer columns of `landmark_matrix`; take unique rows in first-seen order. Join back with `maintain_order="left"` and `nulls_equal=True` to get `r_idx` (read the `polars` skill). Pass unique regions and first-seen samples to `Dataset.from_svar3`, then set landmarks with the unique rows' matrix.
- [ ] **Step 4: Run** the Task 1 test command. Expected: PASS.
- [ ] **Step 5: Commit** `feat: build a PairDataset from a table and an SVAR3 store`.

---

### Task 3: `PairDataset.to_dataloader`

**Files:** Modify `_pairs.py`, `python/genvarloader/_chunked.py` (`ChunkPlanner`), `_torch.py`, `_buffered_loader.py`, `_double_buffered_loader.py`, `_impl.py`. Test: `tests/unit/dataset/test_output_bytes_dummy_variant.py`, create `tests/dataset/test_pairs_loaders.py`.

**Interfaces:**
- Consumes: the merged #481–#483 loader code. **Read it before Step 1**; it owns per-epoch reshuffling, consumer-side `return_indices`/`transform`, and sampler batching. Extend those helpers instead of adding a second copy.
- Produces:
  - `ChunkPlanner(..., bytes_per_instance=...)` accepts a 1-D array with one size per instance, in epoch order, as well as the `(R, S)` grid.
  - `PairDataset.to_dataloader(...)` with the same parameters and defaults as `Dataset.to_dataloader`.

- [ ] **Step 1: Write failing tests.** Planner: `test_plan_accepts_per_instance_sizes` (a grid and `grid[r, s]` give the same chunks and `peak_chunk_bytes`; a 1-D array of the wrong length raises `ValueError`). Loaders, using the fresh-interpreter pattern from `test_from_svar3_loaders.py`, for each mode in `(None, "buffered", "double_buffered")`:

```python
def test_in_order(mode): ...                    # batch_size 7: concatenated batches equal pairs[:]; len(loader) is right
def test_shuffle_and_labels(mode): ...          # return_indices=True: each batch equals pairs[idx]; idx covers every pair once;
                                                # two epochs differ; a seeded generator reproduces both
def test_transform(mode): ...                   # called as transform(*data, idx) with return_indices=True
def test_samplers(mode): ...                    # plain sampler is batched with batch_size and drop_last; BatchSampler used as is
def test_uneven_batch_sampler(mode): ...        # mode None yields its batches; buffered modes raise ValueError;
                                                # a short final batch is accepted
def test_landmarks_and_tracks(mode): ...        # (haps, tracks, pos) equals indexing
def test_never_sizes_the_grid(mode): ...        # patch Dataset._output_bytes_per_instance: every call has at most len(pairs) cells
def test_buffered_rejects_deferred(): ...       # same ValueError as Dataset
def test_spawned_worker(): ...                  # mode=None, num_workers=1, spawn
```
  In `tests/gpu/test_hap_device_delivery.py`, add one `to_dataloader(device=...)` test comparing with CPU reads.

- [ ] **Step 2: Run in parallel** `srun -c 4 --mem=16G pixi run -e dev pytest tests/unit/dataset/test_output_bytes_dummy_variant.py -q` and `srun -c 8 --mem=32G pixi run -e dev pytest tests/dataset/test_pairs_loaders.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement the planner change.** The size of instance `i` is `bytes_per_instance[i]` for a 1-D array, else `bytes_per_instance[r_idx[i], s_idx[i]]`.
- [ ] **Step 4: Implement `to_dataloader`.** The sampler yields pair indices in `range(len(self))`. For `mode=None`, use a torch dataset, module-level so it pickles, that returns `self[idx]` and appends the pair indices. For buffered modes, get sizes once with `dataset._output_bytes_per_instance(self.r_idx, self.s_idx, include_offsets=...)`, then index them, `r_idx` and `s_idx` by each epoch's pair order. Move `Dataset.to_dataloader`'s deferred/device check for buffered modes and its device wrapping into helpers that both classes call.
- [ ] **Step 5: Run in parallel** the Step 2 commands and `srun -c 8 --mem=32G pixi run -e dev pytest tests/dataset/test_from_svar3_loaders.py tests/unit/test_buffered_loader.py tests/unit/test_double_buffered_loader.py tests/dataset/test_landmarks_loaders.py -q`. Run `tests/gpu` if a GPU is free, else report it as not run. Expected: PASS.
- [ ] **Step 6: Commit** `feat: add PairDataset.to_dataloader`.

---

### Task 4: Docs, scale check and PR

**Files:** `docs/source/{api,dataset,faq}.md`, `README.md`, `skills/genvarloader/SKILL.md`, `docs/roadmaps/streaming-dataset.md`.

- [ ] **Step 1: Write docs.** `dataset.md`: a "Sparse pairs" section with the spec's example, a label join with `return_indices=True`, and when to prefer the full grid. `faq.md`: "How do I load only some (region, sample) pairs?" `README.md`: one feature line. `SKILL.md`: constructor, table columns and pair indices. Roadmap: one line that sparse pairs are served by `PairDataset`, not `StreamingDataset`.
- [ ] **Step 2: Scale check.** With a synthetic store, a table of 1.2M pairs over 28.7k regions and at least 1,000 samples: record the time and peak memory of `from_svar3` plus building a `buffered` loader and reading 10 batches. Peak memory must not grow when unused samples are added to the store beyond what opening the store itself costs. Keep the measured part near a minute.
- [ ] **Step 3: Full checks,** as separate parallel Slurm jobs that fit the node together: `pixi run -e dev test`; `pixi run -e dev test-slow`; ruff check and format check, typecheck, docstring check, and CLAUDE.md's `__all__` versus `api.md` check; `pixi run -e docs doc`. Expected: all pass.
- [ ] **Step 4: Commit** `docs: document PairDataset`. Ask the user before pushing and opening the PR ("Closes #479").
