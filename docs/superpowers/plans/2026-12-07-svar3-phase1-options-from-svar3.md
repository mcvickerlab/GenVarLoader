# SVAR3 Phase 1 — Typed Output Options, `Dataset.from_svar3`, Loaders — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Output options become typed objects that *are* the output kind (the five GPU kwargs leave `with_settings`), SVAR3 stores open write-free via `Dataset.from_svar3`, and such datasets work with every loader mode.

**Architecture:** New frozen option dataclasses (`HapOpt`, `VariantsOpt`; `VarWindowOpt` reshaped) are accepted by `with_seqs` and stored on the reconstructor. `from_svar3` builds the same `Dataset` as `Dataset.open` from in-memory metadata via a sibling of `OpenRequest`, with the SVAR3 fetch bound computed per batch instead of at write time. Datasets carry a picklable *recipe* that loader producers and spawned workers use to rebuild themselves instead of `Dataset.open(ds.path)`.

**Tech Stack:** Python 3.10+ (dataclasses, polars, numpy), Rust/PyO3 (`src/svar3/`), genoray 6.2.0, pytest, pixi.

**Spec:** `docs/superpowers/specs/2026-12-07-svar3-only-api-design.md` — Phase 1 section, plus Decisions 4, 8, 9 and "Fetch bound" / "Loaders".

## Global Constraints

- Work in `/root/.claude/jobs/abed7856/tmp/svar3-parity` on branch `feat/svar3-parity` (stacked on `feat/gpu-protein`). Never push to `main`; never merge.
- genoray `>=6.2.0,<7`; Rust links `genoray_core` tag `6.2.0`. No genoray changes.
- After editing anything under `src/`: `pixi run -e dev maturin develop --release` before pytest.
- Every SVAR3 FFI that reaches genoray batch queries runs inside `crate::pool::with_parallelism` (fork safety, #439).
- No `NotImplementedError` on any path this plan touches; invalid combinations raise `ValueError` (or are unrepresentable).
- Public API changes update `skills/genvarloader/SKILL.md`, `docs/source/api.md` (every `__all__` name present), `docs/source/dataset.md`, `docs/source/faq.md`; Google-style docstrings (`python scripts/docstring_style.py --check python/genvarloader`).
- `with_settings` must not accept `flank_build`, `flank_device`, `hap_build`, `hap_device`, `hap_translate` at the end of this plan.
- Deprecated (still working, `DeprecationWarning`): `with_settings(flank_length=, token_alphabet=, unknown_token=, flank_source=)` and `with_seqs("variant-windows", window_opt)`.
- The fetch bound must never change user-facing output: identical bytes for a `(region, sample)` regardless of `samples=` subset or batch composition.
- Before each commit: `pixi run -e dev ruff check python/ tests/` and `pixi run -e dev ruff format python/ tests/`. Before the final push: full tree `pixi run -e dev pytest tests -q` and `pixi run -e dev typecheck`.
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Conventional commits.

## Review Focus

1. A `samples=` list containing a name absent from the store, or duplicates → `ValueError` naming the sample(s), never a silent drop or a Rust panic (Task 4).
2. BED contig names spelled differently from the store (`chr1` vs `1`), and a BED contig the store lacks → normalized like `_write_from_svar3`; the missing contig yields reference haplotypes (Task 4).
3. A from_svar3 dataset used with `multiprocessing_context="spawn"` workers → rebuilds and yields the same bytes as the main process (Task 5).
4. `HapOpt()` (no device) on an SVAR1/SVAR2 dataset → plain CPU haplotypes, same as `"haplotypes"`; `HapOpt(device=...)` there → `ValueError` at `with_seqs` naming genoray conversion (Task 1).
5. The chosen option surviving later lazy calls (`with_len`, `with_settings(jitter=...)`, `subset_to`, `to_dataloader`) (Task 1).

---

### Task 1: `HapOpt` replaces `hap_build` / `hap_device` / `hap_translate`

**Files:**
- Create: `python/genvarloader/_dataset/_options.py` (`HapOpt`; Task 2 adds `VariantsOpt` here)
- Modify: `python/genvarloader/_dataset/_impl.py` (`with_settings` signature/docs/body ~233-610; `with_seqs` ~828-960 + overloads ~2473), `python/genvarloader/_dataset/_svar3_haps.py` (replace `hap_build`/`hap_device`/`hap_translate` fields), `_haps.py`/`_reconstruct.py`/`_gpu/_hap_payload.py`/`_gpu/__init__.py` references, `python/genvarloader/__init__.py` (`HapOpt` in `__all__`)
- Test: `tests/unit/test_options.py` (new); update `tests/gpu/test_hap_build.py`, `tests/gpu/test_hap_device_delivery.py`, `tests/gpu/test_hap_translate.py`
- Docs: `skills/genvarloader/SKILL.md`, `docs/source/api.md`, `dataset.md`, `faq.md`

**Interfaces:**
- Produces: `HapOpt(device: str | None = None, deferred: bool = False, translate: bool = False)`, `@dataclass(frozen=True)`, exported as `gvl.HapOpt`. `device` normalized to `str` (accepts `torch.device`); setting it calls `_gpu._deps._require_gpu_extra()` (→ `ImportError`). `__post_init__` raises `ValueError` for `deferred=True` with a `device`, and for `translate=True` with neither `device` nor `deferred`.
- Produces: `Dataset.with_seqs(kind: Literal["reference","haplotypes","annotated","variants","variant-windows"] | HapOpt | VarWindowOpt | VariantsOpt | None, window_opt: VarWindowOpt | None = None)`. `HapOpt` ⇒ kind `"haplotypes"`. `with_seqs("haplotypes")` ≡ `with_seqs(HapOpt())`.
- Produces: `with_seqs` `@overload`s (~2473) map `HapOpt` to the same dataset return types today's `hap_*` combinations give (`DeviceHaps` for device, `HapPayload` for deferred, bytes otherwise); `pixi run -e dev typecheck` clean.
- Produces: `Svar3Haps.hap_opt: HapOpt` (default `HapOpt()`), the single source of truth read by the eager/deferred/device/translate paths and by `to_dataloader(device=)`.

- [ ] **Step 1: Write failing tests** in `tests/unit/test_options.py`:

```python
def test_hapopt_invalid_combos():
    with pytest.raises(ValueError, match="deferred"):
        gvl.HapOpt(device="cpu", deferred=True)
    with pytest.raises(ValueError, match="translate"):
        gvl.HapOpt(translate=True)

def test_hapopt_default_equals_haplotypes_string(svar1_ds):  # any SVAR1 dataset fixture
    a = svar1_ds.with_seqs("haplotypes")[0, 0]
    b = svar1_ds.with_seqs(gvl.HapOpt())[0, 0]
    assert np.array_equal(np.asarray(a.data), np.asarray(b.data))

def test_hapopt_device_on_svar1_raises(svar1_ds):
    with pytest.raises(ValueError, match="SparseVar3"):
        svar1_ds.with_seqs(gvl.HapOpt(deferred=True))

@pytest.mark.parametrize("kw", ["hap_build", "hap_device", "hap_translate"])
def test_with_settings_rejects_gpu_kwargs(svar1_ds, kw):
    with pytest.raises(TypeError):
        svar1_ds.with_settings(**{kw: None})
```

And in `tests/gpu/test_hap_build.py` (interpreter-capable): an SVAR3 dataset with `with_seqs(gvl.HapOpt(deferred=True))` returns `HapPayload`, and after `.with_len(50).with_settings(jitter=1)` still returns `HapPayload` (Review Focus 5).

- [ ] **Step 2: Run** `pixi run -e dev pytest tests/unit/test_options.py -v` → FAIL (`HapOpt` missing).
- [ ] **Step 3: Implement** `HapOpt`, the `with_seqs` dispatch, and `Svar3Haps.hap_opt`; delete the three kwargs and their branches from `with_settings`. Non-SVAR3 + `HapOpt` with `device`/`deferred`/`translate` → `ValueError` at `with_seqs` whose message names the backend (SVAR1/SVAR2) and `genoray.SparseVar3.from_svar1` / `from_svar2` / `from_vcf` and `gvl.Dataset.from_svar3`. `HapOpt` on a non-haplotype backend kind is impossible by construction (it sets the kind). Port every `hap_build=`/`hap_device=`/`hap_translate=` call site in `tests/gpu/` to `HapOpt`.
- [ ] **Step 4: Run** `pixi run -e dev pytest tests/unit tests/gpu -q` (GPU tests under `TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES=` are fine) → PASS.
- [ ] **Step 5: Docs** — SKILL.md, api.md (`HapOpt` autodoc entry), dataset.md, faq.md: replace every `hap_build`/`hap_device`/`hap_translate` mention with `HapOpt`. Run the api.md check from CLAUDE.md → `MISSING: none`.
- [ ] **Step 6: Commit** `feat(api)!: HapOpt output option replaces with_settings hap_build/hap_device/hap_translate`.

### Task 2: `VariantsOpt` and `VarWindowOpt(device, deferred)`; flank kwargs leave `with_settings`

**Files:**
- Modify: `python/genvarloader/_dataset/_options.py` (`VariantsOpt`), `_dataset/_flat_variants.py` (`VarWindowOpt`), `_dataset/_impl.py` (`with_settings`, `with_seqs`), `_haps.py`, `_gpu/_payload.py`, `python/genvarloader/_producer.py` (`_apply_schema`), `_double_buffered_loader.py` (`_build_producer_schema`), `__init__.py`
- Test: `tests/unit/test_options.py`; update `tests/unit/test_window_payload.py`, `tests/gpu/test_build_windows.py`, `tests/gpu/test_device_delivery.py`, `tests/unit/test_gpu_extra.py`, `tests/unit/test_import_hygiene.py`
- Docs: SKILL.md, api.md, dataset.md, faq.md

**Interfaces:**
- Consumes: `HapOpt` validation pattern from Task 1.
- Produces: `VariantsOpt(flank_length: int, token_alphabet: str | bytes | sp.NucleotideAlphabet, unknown_token: int, flank_source: Literal["reference","haplotype"] = "reference", device: str | None = None, deferred: bool = False)`, frozen, `gvl.VariantsOpt`. ⇒ kind `"variants"` with ride-along `flank_tokens`; `token_alphabet` normalized via `_normalize_token_alphabet`. Same `device`/`deferred` rules as `HapOpt`; `flank_source="haplotype"` with `device` or `deferred` → `ValueError` (was `NotImplementedError`).
- Produces: `VarWindowOpt` loses `build`; gains `deferred: bool = False` (same rules). Its `flank_source="haplotype"` + deferred/device check becomes `ValueError`.
- Produces: `with_seqs("variant-windows", window_opt)` still works with `DeprecationWarning` pointing to `with_seqs(VarWindowOpt(...))`.

- [ ] **Step 1: Write failing tests:**

```python
def test_variantsopt_equals_deprecated_settings(svar1_ds):
    new = svar1_ds.with_seqs(gvl.VariantsOpt(flank_length=4, token_alphabet="ACGT", unknown_token=4))
    with pytest.warns(DeprecationWarning):
        old = svar1_ds.with_seqs("variants").with_settings(flank_length=4, token_alphabet="ACGT", unknown_token=4)
    # flat output: compare every field incl. flank_tokens byte-for-byte
    _assert_flat_equal(new.with_output_format("flat")[:2, :2], old.with_output_format("flat")[:2, :2])

def test_varwindowopt_deferred_device_invalid():
    with pytest.raises(ValueError):
        gvl.VarWindowOpt(flank_length=2, token_alphabet="ACGT", unknown_token=4, device="cpu", deferred=True)
    with pytest.raises(ValueError):
        gvl.VarWindowOpt(flank_length=2, token_alphabet="ACGT", unknown_token=4, flank_source="haplotype", deferred=True)

def test_with_seqs_window_opt_positional_deprecated(svar1_ds):
    with pytest.warns(DeprecationWarning):
        svar1_ds.with_seqs("variant-windows", gvl.VarWindowOpt(flank_length=2, token_alphabet="ACGT", unknown_token=4))

@pytest.mark.parametrize("kw", ["flank_build", "flank_device"])
def test_with_settings_rejects_flank_build_kwargs(svar1_ds, kw):
    with pytest.raises(TypeError):
        svar1_ds.with_settings(**{kw: None})
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** The producer schema replays the variants option via `with_seqs(VariantsOpt(...))`, not the deprecated `with_settings` kwargs, so loaders emit no `DeprecationWarning`. Port test call sites of `flank_build`/`flank_device`/`VarWindowOpt(build=...)`.
- [ ] **Step 4: Run** `pixi run -e dev pytest tests/unit tests/gpu tests/dataset -q` → PASS, and `pytest -W error::DeprecationWarning tests/unit/test_window_payload.py` → PASS (no internal use of deprecated paths).
- [ ] **Step 5: Docs** as Task 1 for `VariantsOpt`/`VarWindowOpt(deferred=)`; api.md check → `MISSING: none`.
- [ ] **Step 6: Commit** `feat(api)!: VariantsOpt and VarWindowOpt(deferred) replace with_settings flank_build/flank_device`.

### Task 3: Fetch bound — rename to `fetch_end`, compute per batch when not stored

**Files:**
- Modify: `src/svar3/extend.rs` (`svar3_max_ends` → `svar3_fetch_ends`; module/doc comments), `src/svar3/reconstruct.rs`, `src/svar3/plan.rs`, `src/ffi/mod.rs`/`src/lib.rs` registration, `python/genvarloader/_dataset/_svar3_haps.py`, `python/genvarloader/_dataset/_write.py` (`_write_from_svar3` call), `genvarloader.pyi` if present
- Test: `tests/dataset/test_svar3_dataset.py`

**Interfaces:**
- Produces: Rust/Python `svar3_fetch_ends(store, contig: str, starts: i32[], ends: i32[], haps: u32[]) -> i32[]` (same semantics as today's `svar3_max_ends`).
- Produces: `Svar3Haps.windows: NDArray[np.int32] | None` with columns documented as `(fetch_start, walk_end, fetch_end)`. One doc comment (Rust `reconstruct.rs` module doc and the `Svar3Haps.windows` docstring) states: "`fetch_end` is a store query bound only; it never changes output. Per-haplotype truncation is `walk_keep_len`."
- Produces: `Svar3Haps._windows_for(r_q: NDArray[np.intp], cells_haps: NDArray[np.uint32]) -> NDArray[np.int32]` — returns stored rows when `windows` is not `None`; otherwise computes `(start - max_jitter, end + max_jitter, svar3_fetch_ends(...))` for those rows over exactly the batch's haplotypes, with the same start/end inputs `_write_from_svar3` uses. All three read paths (eager, spliced, plan) call it.

- [ ] **Step 1: Write failing test** (uses `written`, `stores`, `src` fixtures):

```python
@pytest.mark.parametrize("output_length", ["ragged", "variable", 50])
def test_per_batch_fetch_bound_matches_stored(written, src, output_length):
    _, ref = src
    _, ds3 = _open_pair(written, ref)
    ds3 = ds3.with_seqs("haplotypes").with_len(output_length)
    no_bound = dataclasses.replace(ds3, _seqs=dataclasses.replace(ds3._seqs, windows=None))
    for r in range(ds3.n_regions):
        for s in range(ds3.n_samples):
            _assert_same(ds3[r, s], no_bound[r, s])          # single cell
    _assert_same(ds3[:, :], no_bound[:, :])                  # whole batch
```

(If `Dataset`/`Svar3Haps` aren't `dataclasses.replace`-able in that way, the test uses whatever internal constructor the implementation provides to build the `windows=None` variant; the assertions stay.)

- [ ] **Step 2: Run** → FAIL (`windows=None` unsupported).
- [ ] **Step 3: Implement** the rename (Rust + Python + docs, no old name left: `rg -n "max_ends|extended end" src python` returns only unrelated SVAR1/SVAR2 hits) and `_windows_for`, wrapping the new per-batch FFI call in `with_parallelism`.
- [ ] **Step 4: Rebuild + run** `pixi run -e dev maturin develop --release && pixi run -e dev pytest tests/dataset/test_svar3_dataset.py tests/dataset/test_svar3_plan.py tests/dataset/test_write_svar3.py tests/gpu -q` → PASS; `pixi run -e dev cargo test` → PASS.
- [ ] **Step 5: Commit** `refactor(svar3): rename the extended region end to fetch_end and compute it per batch when not stored`.

### Task 4: `gvl.Dataset.from_svar3`

**Files:**
- Create: `python/genvarloader/_dataset/_from_svar3.py` (`Svar3OpenRequest`, sibling of `OpenRequest` in `_open.py`)
- Create: `python/genvarloader/_dataset/_recipe.py` (recipes; Task 5 consumes)
- Modify: `_dataset/_impl.py` (`Dataset.from_svar3` classmethod + `_recipe` field), `_dataset/_open.py` (attach `WrittenRecipe`), `_dataset/_svar3_haps.py` (a constructor taking an open store and computed metadata, shared by `from_path`)
- Test: `tests/dataset/test_from_svar3.py` (new; import fixtures from `test_svar3_dataset.py` via `conftest` or local copies)
- Docs: SKILL.md (new "Open an SVAR3 store directly" section), api.md, dataset.md, faq.md, README.md feature list

**Interfaces:**
- Produces: `Dataset.from_svar3(svar3: str | Path | "genoray.SparseVar3", regions: str | Path | pl.DataFrame, reference: str | Path | Reference | None = None, samples: list[str] | None = None, *, max_jitter: int = 0, region_names: str | None = None, splice_info: str | tuple[str, str] | None = None, jitter: int = 0, rng: int | np.random.Generator | None = False, deterministic: bool = True, rc_neg: bool = True) -> RaggedDataset`. Region parsing as `gvl.write` (BED path or frame; sorted; `region_names` column kept). `samples=None` → all store samples in store order. Returned dataset's `_seqs` is `Svar3Haps` with `windows=None`; `ds.path` is the store path.
- Produces (`_recipe.py`): `WrittenRecipe(path: Path, svar3: Path | None = None)` and `Svar3Recipe(svar3: Path, regions: pl.DataFrame, samples: list[str], max_jitter: int, region_names: str | None, splice_info: str | tuple[str, str] | None)`; both frozen, picklable, with `open(self, reference: Reference | None) -> Dataset` returning the dataset *before* settings replay. `Dataset._recipe: WrittenRecipe | Svar3Recipe`.

- [ ] **Step 1: Write failing tests:**

```python
@pytest.mark.parametrize("output_length", ["ragged", "variable", 50])
@pytest.mark.parametrize("jitter", [0, 3])
def test_from_svar3_matches_written(written, stores, src, output_length, jitter):
    _, ref = src
    _, svar3 = stores
    _, w3 = _open_pair(written, ref)
    f3 = gvl.Dataset.from_svar3(svar3, _BED, reference=ref, max_jitter=_MAX_JITTER, rng=_SEED)
    for ds in (w3, f3):
        ds = ds.with_seqs("haplotypes").with_settings(jitter=jitter).with_len(output_length)
    _assert_same(_cfg(w3)[:, :], _cfg(f3)[:, :])

def test_from_svar3_subset_identical(stores, src):
    _, ref = src; _, svar3 = stores
    full = gvl.Dataset.from_svar3(svar3, _BED, reference=ref).with_seqs("haplotypes")
    sub = gvl.Dataset.from_svar3(svar3, _BED, reference=ref, samples=["S2", "S0"]).with_seqs("haplotypes")
    _assert_same(full[:, "S0"], sub[:, "S0"])
    _assert_same(full[:, "S2"], sub[:, "S2"])

def test_from_svar3_bad_samples(stores, src):
    _, ref = src; _, svar3 = stores
    with pytest.raises(ValueError, match="NOPE"):
        gvl.Dataset.from_svar3(svar3, _BED, reference=ref, samples=["S0", "NOPE"])
    with pytest.raises(ValueError, match="duplicate"):
        gvl.Dataset.from_svar3(svar3, _BED, reference=ref, samples=["S0", "S0"])

def test_from_svar3_contig_alias_and_missing(stores, src):
    # BED uses "1"-style names for chr1 and includes chr3, which the store lacks
    ...  # assert chr1 rows equal the "chr1"-named BED's rows; chr3 rows equal ds.with_seqs("reference")

def test_from_svar3_spliced_matches_written(...):  # same splice_info on both
    ...
```

(Fill the two `...` bodies with the stated assertions; sample/row selection by name follows existing `ds[r, "S0"]` indexing support — if string sample indexing isn't supported, index by position via `ds.samples.index(...)`.)

- [ ] **Step 2: Run** `pixi run -e dev pytest tests/dataset/test_from_svar3.py -v` → FAIL.
- [ ] **Step 3: Implement.** `Svar3OpenRequest.resolve()` mirrors `OpenRequest.resolve()` stage by stage: metadata (samples, ploidy, contigs, max_jitter) computed from the store and BED; contig normalization identical to `_write_from_svar3`'s `normalize_contig_name` loop; indexer via `DatasetIndexer.from_region_and_sample_idxs`; `Svar3Haps` with `windows=None`; `_apply_post_settings`; `_recipe=Svar3Recipe(...)`. `Dataset.open` sets `_recipe=WrittenRecipe(path, svar3=override)`.
- [ ] **Step 4: Run** `pixi run -e dev pytest tests/dataset -q` → PASS.
- [ ] **Step 5: Docs**; api.md check → `MISSING: none`.
- [ ] **Step 6: Commit** `feat(dataset): Dataset.from_svar3 opens an SVAR3 store without gvl.write`.

### Task 5: Loaders rebuild from the recipe

**Files:**
- Modify: `python/genvarloader/_producer.py` (`producer_main(recipe, schema, ...)` instead of `dataset_path`), `_double_buffered_loader.py` (`_spawn_producer`, `_build_producer_schema` docstring, drop the `is_dir()` requirement in favour of the recipe), `_buffered_loader.py` if it touches the path, `_dataset/_svar3_haps.py` (`__reduce__`: reopen `Svar3Store(store_path)` on unpickle; never pickle the Rust handle), `_dataset/_impl.py` (`to_dataloader`: the `mode`+device/deferred `NotImplementedError` at ~2228-2246 becomes `ValueError`, same message)
- Test: `tests/dataset/test_from_svar3_loaders.py` (new)

**Interfaces:**
- Consumes: `Dataset._recipe` and `recipe.open(reference)` from Task 4; `_apply_schema(ds, schema)` from Task 2.
- Produces: `producer_main(recipe: WrittenRecipe | Svar3Recipe, schema: dict, shm_names, events, index_queue, exc_q) -> None`. Pickled `Svar3Haps` round-trips (`pickle.loads(pickle.dumps(h))` reads identical bytes).

- [ ] **Step 1: Write failing tests** (all on `gvl.Dataset.from_svar3(svar3, _BED, reference=ref, max_jitter=_MAX_JITTER).with_seqs("haplotypes").with_len(50)`; compare against `ds[:, :]` concatenated in sampler order):

```python
@pytest.mark.parametrize("mode", ["buffered", "double_buffered"])
def test_from_svar3_prefetch_modes(fds, mode):
    got = _collect(fds.to_dataloader(batch_size=4, mode=mode))
    _assert_same(got, _expected(fds))

@pytest.mark.parametrize("ctx", ["fork", "spawn"])
def test_from_svar3_workers(fds, ctx):
    dl = fds.to_dataloader(batch_size=4, num_workers=2, multiprocessing_context=ctx)
    _assert_same(_collect(dl), _expected(fds))

def test_svar3haps_pickle_roundtrip(fds):
    h2 = pickle.loads(pickle.dumps(fds._seqs))
    ...  # a dataset built on h2 returns identical bytes for [:, :]

def test_written_dataset_still_double_buffers(written, src):  # regression: WrittenRecipe path
    ...
```

Each subprocess-launching test runs with a timeout (`pytest.mark.timeout(300)` if the plugin is available, otherwise a subprocess wrapper like `tests/gpu/test_hap_device_delivery.py::_loader_main`) so a hang fails instead of blocking.

- [ ] **Step 2: Run** `pixi run -e dev pytest tests/dataset/test_from_svar3_loaders.py -v` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pixi run -e dev pytest tests -q` (full tree) → PASS; `pixi run -e dev typecheck` → clean; docstring check → clean.
- [ ] **Step 5: Docs** — dataset.md / SKILL.md loader notes: from_svar3 datasets work with every `to_dataloader` mode; device/deferred outputs need `mode=None` (now a `ValueError`).
- [ ] **Step 6: Commit** `feat(loaders): rebuild datasets from a picklable recipe so from_svar3 works with every loader mode`.
