# FigWig track source and per-haplotype tracks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `gvl.FigWigs`, a source that writes several gvl tracks from many `.fw` files in one pass (PR 1). Then add per-haplotype tracks: track ploid `p` holds haplotype `p`'s signal and is realigned only onto haplotype `p` (PR 2).

**Architecture:** `FigWigs` finds `(sample, track)` pairs from each file's track attributes. It reads regions in memory-bounded chunks, run-length encodes the rows with gvl's Rust `tracks_to_intervals`, and appends them to the legacy track layout. `encode_track_dir` then compresses each track. `gvl.write` and `gvl.update` send any source that has `_write_tracks` (the `MultiTrackSource` protocol) down that path. PR 2 stores per-haplotype rows in `hap_intervals/<name>/`, with row index `(r*S + s)*P + p`. They are read as `TrackType.HAP`. A `per_hap` flag in the three Rust realign kernels makes each haplotype read its own reference-space window: `t = k` instead of `q = k / ploidy`.

**Tech Stack:** Python 3.10–3.13, Rust (PyO3/maturin), figwig 0.3.2 (optional extra, imported lazily), pytest, pixi.

**Spec:** `docs/superpowers/specs/2026-12-11-figwig-hap-tracks-design.md`. Its "Decided" items 1–4 bind this plan.

## Global Constraints

- Two stacked PRs. PR 1 is branch `feat/figwig-tracks`, cut from `d5f895af`. PR 2 is branch `feat/hap-tracks`, cut from the tip of PR 1.
- Optional extra: `genvarloader[figwig] = ["figwig>=0.3.2,<0.4"]`. Import figwig lazily. If it is missing, raise an `ImportError` that names `genvarloader[figwig]`.
- No `import numba` / `from numba` in any `python/genvarloader/**` module (`tests/parity/test_import_no_numba.py`).
- New dependencies must be on the licence allow-list: MIT, Apache-2.0, BSD-2/3, ISC, Unicode-3.0, Zlib, CC0, PSF-2.0, 0BSD. figwig is MIT. Its deps numpy, numba and llvmlite are BSD.
- Native code is Rust. Do not write any C++.
- `tracks=` takes a `Mapping[str, str]` (gvl name → figwig name) or a plain list (`["unassigned", "total"]` means `{n: n}`).
- A sample that lacks any requested figwig track raises `ValueError` at construction. There is no drop and no zero-fill.
- C3 tracks, `hap1`/`hap2` included, are in reference coordinates. `hap1` is GT ploid 0 and `hap2` is GT ploid 1.
- Every construction error is a `ValueError` that lists every offender.
- Never silently feed both haplotypes the same hap signal, and never feed hap 1's signal to hap 2. Never silently cast lossily. Never change what existing datasets return.
- Dataset format becomes `3.1.0` in PR 2. Readers still gate on the major version only.
- Run git only as plain single commands of the form `git -C /root/gvl-wt/figwig ...`. Never push `main`. Never force-push.
- Prefix every CPU-heavy command (pixi, pytest, cargo, maturin) with `nice -n 10 taskset -c 96-119`. Never use cores 48-79.
- GPU work runs only under `flock /root/.locks/gpuN` with `CUDA_VISIBLE_DEVICES=N` pinned. This plan needs no GPU, so run all tests on CPU.
- Never write to `/workspace`.
- Run `pixi run -e dev maturin develop --release` after any `src/` edit and before any Python test.
- Use conventional commits (commitizen). `docs/source/changelog.md` is generated from commit messages, so never hand-edit it.
- When the public API changes, update `docs/source/api.md` (it must match `__all__`) and `skills/genvarloader/SKILL.md`. Keep docstrings Google style.

## Maintainer decisions (approved 2026-12-11)

- **D1, multi-sample files.** figwig rejects duplicate `name`s within one file ("track 'hap1' is named twice"). So a two-sample file cannot have two tracks both named `hap1`, and keying on `(sample, name)` cannot select from it. The plan adds `name_attr: str = "name"`: the attribute that holds the figwig track name to match. Multi-sample files can then use `name="S0.hap1", track="hap1"` with `name_attr="track"`.
- **D2, HAP tracks on open.** `Dataset.open` activates every track by default (`_open.py:247`). A HAP track can only be served by realigned haplotypes. The plan therefore keeps HAP tracks **inactive by default**: `with_tracks(...)` must name them. This means opening such a dataset without a reference never raises.

## Review Focus

1. **Contig missing from one `.fw` file.** `contigs` is the intersection of the files' contigs. Writing a region on a contig that some file lacks raises a `ValueError` naming the contig. It does not leak figwig's internal error. Test: `test_write_contig_missing_from_one_file_raises` (Task 3).
2. **`max_mem` smaller than one region's row block.** Each chunk still holds at least one region, so the write finishes and the output is unchanged. Test: `test_chunks_min_one_region` (Task 2) and `test_tiny_max_mem_same_dataset` (Task 3).
3. **`paths` given in a different order from the dataset's sorted samples.** Rows follow the dataset sample order, not the file order. Test: `test_file_order_irrelevant` (Task 3).
4. **A dataset whose only tracks are HAP tracks.** It opens with defaults, with or without a reference. `with_tracks("atac")` on a haplotype view works. Test: `test_hap_only_dataset_opens` (Task 6).
5. **`gvl.update` adds a hap track whose name already exists under `intervals/`, or the reverse.** It raises a `ValueError` before writing anything. Test: `test_update_hap_name_clash_raises` (Task 5).

---

# PR 1 — `feat/figwig-tracks`

## File structure (PR 1)

- Create `python/genvarloader/_figwig.py`. It holds `FigWigs` (discovery, validation, `_write_tracks`) and the private helpers `_require_figwig`, `_to_f32_exact`, `_chunks` and `_LegacyAppender`.
- Modify `python/genvarloader/_types.py`. Add the `MultiTrackSource` protocol next to `IntervalTrack` (`:122`).
- Modify `python/genvarloader/_dataset/_write.py`. Add `_source_names`, `_source_dirs` and `_write_source`. Use them in `write` (`:220-225`, `:399-405`) and in `update` (`:485-489`, `:511-518`).
- Modify `python/genvarloader/__init__.py`. Export `FigWigs`.
- Modify `pyproject.toml` (the extra), `pixi.toml` (the test dependency) and `pixi.lock`.
- Create test helpers in `tests/_figwig_fixtures.py`. Create tests in `tests/unit/test_figwig_env.py`, `tests/unit/test_figwig.py` and `tests/dataset/test_figwig_write.py`.
- Update docs: `docs/source/api.md`, `docs/source/write.md`, `README.md` (install extras) and `skills/genvarloader/SKILL.md`.

### Task 1: figwig dependency, and the py310 round-trip gate

**Files:**
- Modify: `pyproject.toml` (`[project.optional-dependencies]`, after `gpu = [...]`)
- Modify: `pixi.toml` (`[dependencies]`, after `pyrefly = "*"`)
- Modify: `pixi.lock`
- Create: `tests/unit/test_figwig_env.py`
- Add to git: `docs/superpowers/specs/2026-12-11-figwig-hap-tracks-design.md` and this plan

**Interfaces:**
- Produces: `figwig` is importable in the `dev`, `py310`…`py313` envs. It comes from conda (bioconda `figwig-0.3.2-pyhdfd78af_0`, noarch, deps `numba >=0.58`, `numpy >=1.23`), not PyPI. Keep `[pypi-dependencies] genvarloader` at `extras = ["cli"]`. Do not add `figwig` there, because that would pull the PyPI numba wheel, which does not load in py310.

- [ ] **Step 1: Create the PR 1 branch and commit the spec and plan.**

```bash
git -C /root/gvl-wt/figwig switch -c feat/figwig-tracks
git -C /root/gvl-wt/figwig add docs/superpowers/specs/2026-12-11-figwig-hap-tracks-design.md docs/superpowers/plans/2026-12-11-figwig-hap-tracks.md
git -C /root/gvl-wt/figwig commit -m "docs: figwig tracks and per-haplotype tracks spec and plan"
```

- [ ] **Step 2: Write the round-trip test.** It ports `/root/.claude/jobs/540143a0/tmp/fwcheck/fw310_check.py` into pytest.

```python
# tests/unit/test_figwig_env.py
import sys
import numpy as np
import pytest

figwig = pytest.importorskip("figwig")

def test_figwig_round_trip_exact(tmp_path):
    rng = np.random.default_rng(0)
    vals = rng.random((3, 2, 1000)).astype(np.float32)
    vals[vals < 0.5] = 0
    meta = [{"name": n, "dtype": "float32", "sample": "S", "assay": "atac", "kind": "signal"} for n in ("hap1", "hap2")]
    w = figwig.FigWigWriter(tmp_path / "t.fw", {"chr1": 5000, "chr2": 3000}, meta, n_jobs=1)
    w.write(["chr1", "chr1", "chr2"], [0, 2000, 500], vals)
    w.close()
    r = figwig.FigWigReader(tmp_path / "t.fw")
    assert np.array_equal(r.read(["chr1", "chr1", "chr2"], [0, 2000, 500], 1000, n_jobs=1), vals)
    by_name = r.read(["chr1"], [0], 1000, tracks=["hap2"], n_jobs=1)
    assert np.array_equal(by_name.reshape(-1), vals[0, 1])

@pytest.mark.skipif(sys.version_info[:2] != (3, 10), reason="py310 pins only")
def test_py310_pins():
    import numba
    assert numba.__version__ == "0.59.1"
    assert np.__version__.startswith("1.26.")
```

- [ ] **Step 3: Confirm the test is skipped before the dependency exists.**
Run `nice -n 10 taskset -c 96-119 pixi run -e py310 pytest tests/unit/test_figwig_env.py -q`.
Expected: `2 skipped`, because `importorskip` cannot find figwig.

- [ ] **Step 4: Add the dependency.**
  - In `pyproject.toml`, add `figwig = ["figwig>=0.3.2,<0.4"]`.
  - In `pixi.toml`, add `figwig = ">=0.3.2,<0.4"` under `[dependencies]`, with the comment `# test-only (conda numba); runtime users get it via genvarloader[figwig]`.
  - Then run `nice -n 10 taskset -c 96-119 pixi install -e py310` and `nice -n 10 taskset -c 96-119 pixi install -e dev`. Expected: `pixi.lock` changes, and `pixi run -e py310 python -c "import figwig; print(figwig.__version__)"` prints `0.3.2`.

- [ ] **Step 5: Run the gate in the pixi `py310` env.**
Run `nice -n 10 taskset -c 96-119 pixi run -e py310 pytest tests/unit/test_figwig_env.py -v`.
Expected: `2 passed`. Skips do not count.
**If anything fails or skips: STOP.** Do not pin, patch, vendor or work around it. Do not continue to Task 2. Report the failure output to the maintainer. Spec Decided-3 depends on this passing.

- [ ] **Step 6: Commit.**

```bash
git -C /root/gvl-wt/figwig add pyproject.toml pixi.toml pixi.lock tests/unit/test_figwig_env.py
git -C /root/gvl-wt/figwig commit -m "build: optional figwig extra (figwig>=0.3.2,<0.4); py310 round-trip test"
```

### Task 2: `FigWigs` construction (discovery, validation, lazy import)

**Files:**
- Create: `python/genvarloader/_figwig.py`
- Create: `tests/_figwig_fixtures.py`
- Create: `tests/unit/test_figwig.py`
- Modify: `python/genvarloader/__init__.py` (import and `__all__`)
- Modify: `docs/source/api.md` (autodoc entry for `FigWigs`)

**Interfaces:**
- Produces, in `genvarloader._figwig`:
  - `_require_figwig() -> ModuleType`. It does `import figwig`. On `ImportError` it raises `ImportError("gvl.FigWigs needs the optional figwig package: pip install 'genvarloader[figwig]'")`. Every reader construction goes through `figwig = _require_figwig(); figwig.FigWigReader(path)`, so tests can spy on `figwig.FigWigReader`.
  - `class FigWigs:`
    - `__init__(self, paths: str | Path | Sequence[str | Path], tracks: Mapping[str, str] | Sequence[str] | None = None, where: Mapping[str, str] | None = None, sample_attr: str = "sample", name_attr: str = "name") -> None`. The `name_attr` parameter is decision D1 (approved).
    - `from_table(cls, table: str | Path | pl.DataFrame, tracks=..., where=..., sample_attr="sample", name_attr="name") -> FigWigs`, a classmethod. It reads `.csv`/`.tsv`/`.txt` like `BigWigs.from_table`. It needs column `path`; column `sample` is optional and only cross-checks.
    - Attributes:
      - `names: list[str]`: gvl names, in `tracks` order.
      - `hap_names: list[str] = []`. PR 2 fills it.
      - `hap_ploidy: int | None = None`. PR 2 fills it.
      - `samples: list[str]`: sorted; every sample that has all requested names.
      - `contigs: dict[str, int]`: the intersection of the files' `chrom_sizes`, in the first file's order.
      - `dtypes: dict[str, np.dtype]`: gvl name → declared figwig dtype.
      - `paths: list[Path]`.
      - `_where: dict[tuple[str, str], tuple[int, int, np.dtype]]`: `(sample, figwig_name)` → `(file_idx, track_idx, dtype)`. `track_idx` is the position in that file's `FigWigReader.tracks`.
  - Construction opens each file once, with `figwig.FigWigReader(p)`, to read `.tracks` and `.chrom_sizes`. It keeps no reader afterwards, so the object pickles for the loky track jobs.
  - `_chunks(widths: NDArray[np.int64], bytes_per_base: int, max_mem: int) -> list[slice]`. It splits consecutive regions greedily so that `widths[sl].sum() * bytes_per_base <= max_mem`. Every slice holds at least one region.
  - `_to_f32_exact(values: NDArray, track: str) -> NDArray[np.float32]`. It applies the spec's dtype rule after `nan_to_num`:
    - float32: return as is;
    - integer: return if every `|v| <= 2**24`;
    - float64: return if `values.astype(np.float32).astype(np.float64) == values` everywhere.
    - Otherwise raise `ValueError(f"track {track!r} ({dtype}) cannot be cast exactly to float32 ...")`.
- Produces, in `tests/_figwig_fixtures.py`:
  - `C3_ATTRS = ("name", "dtype", "sample", "assay", "kind")`.
  - `write_fw(path: Path, chrom_sizes: dict[str, int], signals: dict[str, dict[str, np.ndarray]], *, sample: str | None, assay: str = "atac", dtypes: dict[str, str] | None = None, extra: dict[str, dict] | None = None) -> Path`. Here `signals[track_name][contig]` is the full per-base array. Attributes follow `haptracks.fwio.track_meta`: `kind="density"` for `assignable`, else `signal`. A `sample=None` omits the attribute. `extra[name]` merges in extra attributes or overrides. It writes one `FigWigWriter.write([c], [0], arr[None])` per contig, then `close()`.
  - `write_bw(path: Path, chrom_sizes: dict[str, int], signal: dict[str, np.ndarray]) -> Path`. It writes one pyBigWig entry per non-zero base and no explicit zeros.

- [ ] **Step 1: Write the failing tests.** Put this at the top of `tests/unit/test_figwig.py`: `pytest.importorskip("figwig")`. Use `write_fw` fixtures with samples `S0`, `S1` and tracks `hap1, hap2, unassigned, assignable, total`.

```python
def test_list_tracks_is_identity_mapping(c3_files):
    a = gvl.FigWigs(c3_files, tracks=["unassigned", "total"])
    b = gvl.FigWigs(c3_files, tracks={"unassigned": "unassigned", "total": "total"})
    assert a.names == b.names == ["unassigned", "total"] and a.samples == b.samples == ["S0", "S1"]

def test_where_filters_assay(tmp_path):  # an atac and an rna file for S0; where={"assay": "atac"} picks the atac one
    ...; assert fw.samples == ["S0"] and fw._where[("S0", "total")][0] == atac_file_idx

def test_missing_sample_attr_raises(tmp_path):      # write_fw(..., sample=None)
    with pytest.raises(ValueError, match="lacks attribute 'sample'"): gvl.FigWigs([p], tracks=["total"])

def test_duplicate_sample_name_raises(c3_files):    # same file passed twice
    with pytest.raises(ValueError, match=r"duplicate \(sample, track\).*'S0'.*'total'"):
        gvl.FigWigs([c3_files[0], c3_files[0]], tracks=["total"])

def test_missing_pair_raises_listing_all(tmp_path): # S1's file lacks 'total' and 'assignable'
    with pytest.raises(ValueError, match="missing") as e: gvl.FigWigs(files, tracks=["total", "assignable"])
    assert "('S1', 'total')" in str(e.value) and "('S1', 'assignable')" in str(e.value)

def test_no_tracks_raises(c3_files):
    with pytest.raises(ValueError, match="at least one of `tracks`"): gvl.FigWigs(c3_files)

def test_from_table_sample_cross_check(tmp_path, c3_files):  # table row says sample 'S9' for S0's file
    with pytest.raises(ValueError, match="'S9'"): gvl.FigWigs.from_table(df, tracks=["total"])

def test_name_attr_multi_sample(tmp_path):  # one file: names 'S0.total','S1.total', attr track='total'
    fw = gvl.FigWigs([p], tracks=["total"], name_attr="track"); assert fw.samples == ["S0", "S1"]

def test_contigs_intersection(tmp_path):    # files with {chr1,chr2} and {chr1}
    assert gvl.FigWigs(files, tracks=["total"]).contigs == {"chr1": 100}

def test_opens_each_file_once_and_pickles(c3_files, monkeypatch):  # counting wrapper on figwig.FigWigReader
    fw = gvl.FigWigs(c3_files, tracks=["total"]); assert calls == len(c3_files)
    assert pickle.loads(pickle.dumps(fw)).samples == fw.samples

@pytest.mark.parametrize("dtype,vals,ok", [
    ("uint16", np.array([0, 3, 65535]), True), ("int32", np.array([2**24]), True),
    ("int32", np.array([2**24 + 1]), False), ("float64", np.array([0.1]), False),
    ("float64", np.array([0.5, 3.0]), True)])
def test_to_f32_exact(dtype, vals, ok): ...  # ok -> equal values as float32; else ValueError match "cannot be cast exactly"

def test_chunks_min_one_region():
    assert _chunks(np.array([10, 10, 10]), 4, 1) == [slice(0, 1), slice(1, 2), slice(2, 3)]
    assert _chunks(np.array([10, 10, 10]), 4, 80) == [slice(0, 2), slice(2, 3)]

def test_import_without_extra():  # subprocess: python -I -c with sys.modules['figwig'] = None
    # `import genvarloader as gvl; gvl.FigWigs` succeeds; `gvl.FigWigs([p], tracks=['t'])` raises ImportError matching r"genvarloader\[figwig\]"
```

- [ ] **Step 2: Confirm they fail.**
Run `nice -n 10 taskset -c 96-119 pixi run -e dev pytest tests/unit/test_figwig.py -q`.
Expected: FAIL with `AttributeError: module 'genvarloader' has no attribute 'FigWigs'`.

- [ ] **Step 3: Implement `_figwig.py`.**
Use the signatures above. Discovery runs in this order:
  1. `where` filter: a track matches when `str(t.get(k)) == v` for every item.
  2. Keep only tracks whose `t[name_attr]` is a requested figwig name.
  3. Require `sample_attr` on each kept track.
  4. Check for duplicate `(sample, name)` pairs.
  5. Check for missing pairs.

Each check collects every offender before it raises. The missing-pair error lists `(sample, figwig_name)` tuples. Then:
  - Export `FigWigs` from `__init__.py`. The module must not import figwig at import time.
  - Give the class a Google-style docstring. State the C3 example from the spec and that file names are never trusted.
  - Add `.. autoclass:: genvarloader.FigWigs` to `docs/source/api.md`, next to `BigWigs`.

- [ ] **Step 4: Confirm the tests pass.**
Run the same pytest command, then `pixi run -e dev python -c "import re,genvarloader as g; api=open('docs/source/api.md').read(); print([n for n in g.__all__ if n not in api] or 'none')"`.
Expected: all pass, and the second command prints `none`.

- [ ] **Step 5: Commit.**

```bash
git -C /root/gvl-wt/figwig add python/genvarloader/_figwig.py python/genvarloader/__init__.py docs/source/api.md tests/_figwig_fixtures.py tests/unit/test_figwig.py
git -C /root/gvl-wt/figwig commit -m "feat(tracks): gvl.FigWigs multi-track figwig source (discovery and validation)"
```

### Task 3: `MultiTrackSource` write path (`gvl.write`, `gvl.update`), parity, docs

**Files:**
- Modify: `python/genvarloader/_figwig.py` (add `_write_tracks` and `_LegacyAppender`)
- Modify: `python/genvarloader/_types.py` (add `MultiTrackSource` after `IntervalTrack`, `:122`)
- Modify: `python/genvarloader/_dataset/_write.py`:
  - `write` signature `tracks:` type, and docstring;
  - `:220-225` (the names check);
  - `:399-405` (the job loop);
  - `update` `:485-489`, `:492-500` and `:511-518`.
- Create: `tests/dataset/test_figwig_write.py`
- Modify: `docs/source/write.md`, `README.md` and `skills/genvarloader/SKILL.md`

**Interfaces:**
- Consumes: from Task 2, `FigWigs._where`, `_chunks`, `_to_f32_exact` and `_require_figwig`.
- Produces:
  - `class MultiTrackSource(Protocol)` in `_types.py`. Members:
    - `names: list[str]`
    - `hap_names: list[str]`
    - `hap_ploidy: int | None`
    - `samples: list[str]`
    - `contigs: Mapping[str, int]`
    - `def _write_tracks(self, dirs: dict[str, Path], bed: pl.DataFrame, samples: list[str], max_mem: int) -> None`

    Add `def is_multi_track(tr: object) -> TypeGuard[MultiTrackSource]` (true when `hasattr(tr, "_write_tracks")`).
  - In `_write.py`:
    - `_source_names(tr) -> list[str]` returns `tr.names + tr.hap_names` for a multi-track source, else `[tr.name]`.
    - `_source_dirs(root: Path, tr) -> dict[str, Path]` returns `root / "intervals" / n` for every name. PR 2 extends it.
    - `_write_source(root: Path, tr, bed: pl.DataFrame, samples: list[str], max_mem: int, *, atomic: bool, overwrite: bool = False) -> None`. A single-track source goes to `_write_track(root / "intervals" / tr.name, ...)` as today, wrapped in `atomic_dir` when `atomic`. A multi-track source enters one `atomic_dir(d, overwrite=overwrite)` per name inside an `ExitStack` when `atomic`, else does `mkdir(parents=True)`. Then it calls `tr._write_tracks(tmp_dirs, bed, samples, max_mem)`.
  - `FigWigs._write_tracks(dirs, bed, samples, max_mem) -> None`. For each `dirs[name]`, it leaves an encoded track dir with one row per `(region, sample)`, rows region-major (`r * len(samples) + s`) in `bed` row order.
  - `_LegacyAppender(out_dir: Path)` has `.append(starts: NDArray[np.int32], ends: NDArray[np.int32], values: NDArray[np.float32], counts: NDArray[np.int64]) -> None` and `.close() -> None`. It writes raw (header-less) `starts.npy`, `ends.npy` and `values.npy`, appended per chunk, plus `offsets.npy` (i64, `n_rows + 1`) on close. This is the same byte layout `_write_ragged_intervals` (`_write.py:1664`) produces.

`_write_tracks` algorithm. It is not fixed by the tests, so it is spelled out here:

```text
cnorm = ContigNormalizer(list(self.contigs)); chroms = cnorm.norm(bed["chrom"])  -> any None: ValueError(f"Contig {c!r} not found in figwig source (files: ...)")
starts, widths = bed chromStart, chromEnd - chromStart          (bytes_per_base = len(samples) * (len(names) + P*len(hap_names)) * 4)
readers = [figwig.FigWigReader(p) for p in self.paths]        (opened once per call; dropped at the end, since FigWigReader has no close())
for sl in _chunks(widths, bytes_per_base, max_mem):
    per name: buf = zeros(sum(widths[sl]) * S [* P]) f32, row_off = lengths_to_offsets(repeat(widths[sl], S [* P]))
    for w in unique(widths[sl]); sel = rows of width w:
        for file f; for each dtype group g of the (sample, figwig_name) pairs that live in f and that samples/names need:
            arr = readers[f].read(chroms[sel], starts[sel], w, tracks=[track_idx...])   # (len(sel), len(g), w), native dtype
            arr = _to_f32_exact(np.nan_to_num(arr, nan=0.0), name)  -> scatter each (region, sample[, ploid]) row into its buf slot
    per name: s, e, v, off = tracks_to_intervals(regions=[[0, start, end] per row], tracks=buf, track_offsets=row_off)
              drop v == 0 (keep = v != 0; counts = per-row keep sums); appender[name].append(s[keep], e[keep], v[keep], counts)
close appenders; encode_track_dir(dirs[name]) per name
```

Import `tracks_to_intervals` (`_dataset/_intervals.py:49`), `encode_track_dir` and `lengths_to_offsets` inside the method, to avoid an import cycle.

- [ ] **Step 1: Write the failing tests** in `tests/dataset/test_figwig_write.py`. Start the module with `pytest.importorskip("figwig")`.

  The fixture reuses `_REF`, `_BED`, `_MAX_JITTER`, `_vcf_text`, `_assert_same` and `_configure` from `tests/dataset/test_svar3_dataset.py`. Build module-scoped `src` (bcf + ref) and `svar1` (`SparseVar.from_vcf`) fixtures. Then build signals per sample and contig:
  - per-base distinct values `1000*ci + j + 0.25*i + 1`;
  - every 7th base `0`;
  - a constant run (`7.0`) over bases 20–29;
  - a float32 `total`, and a `uint16` count track `cnt`.

  Write them to `S{i}.atac.fw` with `write_fw`, and the same float32 signal to `S{i}.bw` with `write_bw`. `_BED` already gives mixed widths, three contigs, `-` strands, and regions that run past chr2's end once jitter is applied.

```python
def test_bigwig_figwig_parity(written):  # gvl.write(p, _BED, variants=SparseVar(svar1), tracks=[gvl.BigWigs("bw", bws), gvl.FigWigs(fws, tracks={"fw": "total"})], max_jitter=_MAX_JITTER)
    for view in ("haplotypes", None):            # haplotype-realigned and reference-coordinate
        for ol in ("ragged", "variable", 50, 7):
            a = _ds(written, view, ol).with_tracks("bw")[:, :]; b = _ds(written, view, ol).with_tracks("fw")[:, :]
            _assert_same(a if view is None else a[1], b if view is None else b[1])

def test_three_tracks_one_source(written_multi):  # FigWigs(fws, tracks={"atac_total": "total", "atac_unassigned": "unassigned", "atac_assignable": "assignable"})
    assert sorted(p.name for p in (written_multi / "intervals").iterdir()) == ["atac_assignable", "atac_total", "atac_unassigned"]

def test_one_vs_two_sample_files_identical(tmp_path, src, svar1):  # per-sample files vs one file with names 'S0.total' etc., name_attr="track"
    # every intervals/<name>/ file is byte-identical between the two datasets

def test_each_file_opened_once_during_write(...):  # counting wrapper on figwig.FigWigReader, installed after construction; tracks only (inline job)
    assert calls == len(fws)

def test_uint16_counts_accepted_and_exact(written_cnt):  # FigWigs(..., tracks={"cnt": "cnt"}); decoded with_seqs(None) tracks == the uint16 signal as float32
def test_inexact_int_raises(tmp_path, ...):    # int32 track holding 2**24 + 1 -> ValueError match "cannot be cast exactly"
def test_inexact_float64_raises(tmp_path, ...): # float64 track holding 0.1 -> ValueError match "cannot be cast exactly"
def test_name_collision_across_sources_raises(...):  # BigWigs("total", ...) + FigWigs(tracks=["total"]) -> ValueError match "Duplicate track names"
def test_write_contig_missing_from_one_file_raises(...):  # one fw lacks chr3 -> ValueError match "Contig 'chr3' not found in figwig source"
def test_tiny_max_mem_same_dataset(...):  # max_mem=1 vs default -> byte-identical intervals/ files
def test_file_order_irrelevant(...):      # FigWigs(list(reversed(fws))) -> byte-identical intervals/ files
def test_update_adds_figwig_tracks(...):  # gvl.update(ds_without_tracks, tracks=FigWigs(...)) == the same tracks via gvl.write; re-adding without overwrite -> FileExistsError
```

- [ ] **Step 2: Confirm they fail.**
Run `nice -n 10 taskset -c 96-119 pixi run -e dev pytest tests/dataset/test_figwig_write.py -q`.
Expected: FAIL in `_write_track_legacy` with `TypeError: Unsupported track type 'FigWigs'`.

- [ ] **Step 3: Implement.** Write `MultiTrackSource`, `is_multi_track`, `_LegacyAppender` and `FigWigs._write_tracks` as above. In `_write.py`:
  - change the names checks (`:220-225`, `:485-489`) to flatten with `_source_names`;
  - make the job loops call `_write_source(path, tr, _bed, samples, mm, atomic=False)` in `write` and `_write_source(path, tr, _bed, ds_samples, mm, atomic=True, overwrite=overwrite)` in `update`;
  - widen the `tracks` type hints to `IntervalTrack | MultiTrackSource | Sequence[IntervalTrack | MultiTrackSource]`;
  - document `FigWigs` in the `write`/`update` docstrings.

- [ ] **Step 4: Confirm the tests pass.** Then run the shared-code sweep:
  - `nice -n 10 taskset -c 96-119 pixi run -e dev pytest tests/dataset/test_figwig_write.py tests/unit/test_figwig.py -q`. Expected: all pass.
  - `nice -n 10 taskset -c 96-119 pixi run -e dev gen`, then `nice -n 10 taskset -c 96-119 pixi run -e dev pytest tests -q`. Expected: no new failures against `d5f895af` (the existing write and update paths are unchanged for `BigWigs`/`Table`).

- [ ] **Step 5: Docs.**
  - `docs/source/write.md`: add a "FigWig tracks" section with the C3 example (from the spec, without `haps=`), the discovery rule, the dtype rule and the error list.
  - `README.md`: add the `pip install 'genvarloader[figwig]'` line.
  - `skills/genvarloader/SKILL.md`: add `FigWigs` to the API section. Add a gotcha: one source makes several tracks; a missing track raises; use `name_attr` for multi-sample files.

- [ ] **Step 6: Lint, typecheck, docstrings.**
Run `nice -n 10 taskset -c 96-119 pixi run -e dev ruff check python/ tests/`, `pixi run -e dev ruff format --check python/ tests/`, `pixi run -e dev typecheck` and `pixi run -e dev python scripts/docstring_style.py --check python/genvarloader`.
Expected: no errors.

- [ ] **Step 7: Commit, push the branch, open PR 1.**

```bash
git -C /root/gvl-wt/figwig add python/genvarloader/_figwig.py python/genvarloader/_types.py python/genvarloader/_dataset/_write.py tests/dataset/test_figwig_write.py docs/source/write.md README.md skills/genvarloader/SKILL.md
git -C /root/gvl-wt/figwig commit -m "feat(tracks): write FigWigs through gvl.write and gvl.update (MultiTrackSource)"
git -C /root/gvl-wt/figwig push -u origin feat/figwig-tracks
gh pr create --repo mcvickerlab/GenVarLoader --base main --head feat/figwig-tracks --title "feat(tracks): gvl.FigWigs multi-track figwig source"
```

---

# PR 2 — `feat/hap-tracks` (stacked on PR 1)

## File structure (PR 2)

- Rust:
  - `src/tracks/mod.rs`: `shift_and_realign_tracks_sparse` (`:517`, sites `:589`, `:629`) and `shift_and_realign_tracks_from_svar2` (`:727`, site `:781`), plus their `mod tests` (`:1140`, callers `:2255`, `:2563`);
  - `src/svar3/tracks.rs`: `realign_tracks` (`:38`, site `:76`);
  - `src/ffi/mod.rs`: `shift_and_realign_tracks_from_svar2_readbound` (`:1778`, kernel call `:1905`), the union-path call (`:2202`), `shift_and_realign_tracks_sparse` (`:2710`), `intervals_and_realign_track_fused` (`:2824`) and `realign_tracks_from_svar3` (`:3238`).
- Python write side: `_figwig.py` (`haps=`), `_dataset/_write.py` (format `3.1.0`, `_source_dirs`, ploidy checks).
- Python read side:
  - `_dataset/_tracks.py`: `TrackType.HAP`, `Tracks.hap_ploidy` and `from_path`;
  - `_dataset/_open.py`: `_has_intervals` and `_build_tracks`;
  - `_dataset/_protocol.py`: `TrackRealigner.fill(per_hap)`;
  - `_dataset/_reconstruct.py`: `HapsTracks`, `_interval_spans` and the guards in `_build_reconstructor`;
  - the realigners in `_dataset/_haps.py` (`_Svar1TrackRealigner`, `:1724`), `_dataset/_svar2_haps.py` (`realign_track_block`, `:935`; `_Svar2TrackRealigner`, `:1927`) and `_dataset/_svar3_haps.py` (`_Svar3TrackGroup`, `:1187`; `_Svar3TrackRealigner`, `:1204`).
- Other guards: `_dataset/_impl.py` (`write_transformed_track`, `:2270`) and `_dataset/_concat_validate.py` (`:118`).
- Tests: `tests/dataset/test_hap_tracks.py`, plus the Rust tests in `src/tracks/mod.rs`. Pinned `"3.0.0"` literals in `tests/integration/test_format_3_tracks.py` (`:21`, `:23`, `:97`, `:106`), `tests/integration/test_migrate.py` (`:82`, `:113`) and `tests/unit/dataset/test_write_atomic.py` (`:20`, `:31`, `:90`) become `str(DATASET_FORMAT_VERSION)`.
- Docs: `docs/source/format.md` (the `hap_intervals/` layout, plus a `3.1.0` row in the version table at `:277`), `docs/source/dataset.md`, `docs/source/write.md` and `skills/genvarloader/SKILL.md`.

### Task 4: Rust `per_hap` flag in the three realign kernels and three FFI entries

The spec says "two FFI entries". There are three: one per realigner (SVAR1 fused, SVAR2 readbound, SVAR3).

**Files:**
- Modify: `src/tracks/mod.rs`, `src/svar3/tracks.rs`, `src/ffi/mod.rs`
- Test: `src/tracks/mod.rs` `mod tests`

**Interfaces:**
- Produces, in Rust:
  - `shift_and_realign_tracks_sparse(..., base_seed: u64, per_hap: bool, parallel: bool)`;
  - `shift_and_realign_tracks_from_svar2(..., query_seed: Option<ArrayView1<i64>>, per_hap: bool, parallel: bool)`;
  - `svar3::tracks::realign_tracks(..., query_seed: Option<ArrayView1<i64>>, per_hap: bool, parallel: bool)`.

  In each, the window index is `let t = if per_hap { k } else { query };` and the window is `track_offsets[t]..track_offsets[t + 1]`. So `track_offsets` has `n_q * ploidy + 1` entries when `per_hap` is set. In the serial path of `shift_and_realign_tracks_sparse`, move the `q_track` slice inside the hap loop.
- Produces, in Python FFI (new trailing keyword defaulting to `False`, so existing positional callers and the parity tests still work):
  - `intervals_and_realign_track_fused(..., parallel, per_hap=False)`. When set, `offset_idxs` must be `(b*P,)` and `track_offsets` must be `(b*P+1,)`. The scratch paint uses `q_starts` with each `regions[q, 1]` repeated `P` times. On a length mismatch it raises `PyValueError`.
  - `shift_and_realign_tracks_from_svar2_readbound(..., parallel, per_hap=False)`. This needs `#[pyo3(signature = (...))]` listing all the parameters.
  - `realign_tracks_from_svar3(..., query_seed=None, to_rc=None, per_hap=False)`. Its `track_offsets` length check becomes `n * (if per_hap { P } else { 1 }) + 1`.

  The SVAR2 union-path call (`ffi/mod.rs:2202`) and the standalone `shift_and_realign_tracks_sparse` FFI (`:2710`) pass `false`.

- [ ] **Step 0: Cut the PR 2 branch from the tip of PR 1.** Run `git -C /root/gvl-wt/figwig switch -c feat/hap-tracks feat/figwig-tracks`.

- [ ] **Step 1: Write the failing Rust test** in `src/tracks/mod.rs` `mod tests`.

```rust
#[test]
fn per_hap_reads_own_window() {
    // one query, ploidy 2, no variants: geno_offset_idx [[0,1]], geno_o_starts/stops [0,0], empty geno_v_idxs
    // tracks = [1,2,3,4, 10,20,30,40]; region [0, 0, 4); out_offsets [0,4,8]
    // per_hap=true,  track_offsets [0,4,8] -> out == [1,2,3,4, 10,20,30,40]
    // per_hap=false, track_offsets [0,4]   -> out == [1,2,3,4, 1,2,3,4]
    // assert both for parallel = false and parallel = true
}
```

Add the same pair for `shift_and_realign_tracks_from_svar2`, built from the existing test at `:2563` with an empty var_key/dense window.

- [ ] **Step 2: Confirm it fails.**
Run `nice -n 10 taskset -c 96-119 pixi run -e dev cargo test --release per_hap`.
Expected: compile error, "this function takes 18 arguments but 19 arguments were supplied".

- [ ] **Step 3: Implement** the flag at the four kernel sites and the three FFI entries. Update the existing Rust test callers (`:2255`, `:2563`) to pass `false`.

- [ ] **Step 4: Confirm the tests pass and nothing else changed.**
  - `nice -n 10 taskset -c 96-119 pixi run -e dev cargo test --release`. Expected: all pass.
  - Rebuild with `nice -n 10 taskset -c 96-119 pixi run -e dev maturin develop --release`.
  - `nice -n 10 taskset -c 96-119 pixi run -e dev pytest tests/parity/test_fused_tracks_parity.py tests/parity/test_shift_and_realign_tracks_parity.py tests/dataset/test_svar3_dataset.py tests/dataset/test_svar2_readbound_tracks.py -q`. Expected: all pass, with no Python changes.

- [ ] **Step 5: Commit.**

```bash
git -C /root/gvl-wt/figwig add src/tracks/mod.rs src/svar3/tracks.rs src/ffi/mod.rs
git -C /root/gvl-wt/figwig commit -m "feat(tracks): per_hap window index in the realign kernels"
```

### Task 5: write side — `haps=`, `hap_intervals/`, format 3.1, `TrackType.HAP` on open

**Files:**
- Modify: `python/genvarloader/_figwig.py`, `python/genvarloader/_dataset/_write.py`, `python/genvarloader/_dataset/_tracks.py` (`:208`, `:263-334`), `python/genvarloader/_dataset/_open.py` (`:162-165`, `:243-247`)
- Modify: the pinned `"3.0.0"` tests listed in the PR 2 file structure
- Test: `tests/dataset/test_hap_tracks.py`

**Interfaces:**
- Consumes: from Task 3, `MultiTrackSource`, `_source_dirs`, `_write_source` and `_LegacyAppender`.
- Produces:
  - `FigWigs.__init__(..., haps: Mapping[str, Sequence[str]] | None = None, ...)`, placed after `tracks`. The same keyword goes on `from_table`. It sets:
    - `hap_names` (in `haps` order);
    - `hap_ploidy = len(any tuple)`;
    - `dtypes[name]`, the common dtype of the tuple's tracks.

    New construction errors (each a `ValueError`):
    - a gvl name in both `tracks` and `haps` (match ``"both `tracks` and `haps`"``);
    - `haps` tuples of different lengths (match `"same length"`).

    The figwig names inside `haps` join discovery and the missing-pair check. `tracks=None` is allowed when `haps` is given.
  - `_write_tracks` writes `dirs[hap_name]` with rows `(r*S + s)*P + p`. The ploid `p` row reads figwig name `haps[hap_name][p]`. It also writes `dirs[hap_name] / "meta.json"` as `{"ploidy": P, "source_names": [...]}`.
  - `_source_dirs` maps `hap_names` to `root / "hap_intervals" / n`.
  - `DATASET_FORMAT_VERSION = SemanticVersion.parse("3.1.0")`.
  - `write` raises `ValueError` before any track is written when `tr.hap_ploidy is not None` and either no `variants` are given (match `"per-haplotype tracks need variants"`) or `tr.hap_ploidy != variants.ploidy` (match `"ploidy"`).
  - `update` applies the same ploidy check against `meta.ploidy`. It also raises `ValueError` (match `"already exists as"`) if a new hap name exists under `intervals/` or `annot_intervals/`, or a new per-sample name exists under `hap_intervals/`. After writing a hap track it sets `meta.format_version = DATASET_FORMAT_VERSION` when that is higher.
  - `TrackType.HAP` (a new enum member).
  - `Tracks.hap_ploidy: dict[str, int] = field(default_factory=dict)`, a new last field.
  - `Tracks.from_path` also scans `hap_intervals/`. It reads `meta.json["ploidy"]` and opens each hap track with `_open_intervals(dir, n_regions, n_samples * P)`. The name-clash check covers all three directories.
  - `_DatasetOpener._has_intervals` includes `hap_intervals/`. `_build_tracks` activates only non-HAP tracks (D2).

- [ ] **Step 1: Write the failing tests** in `tests/dataset/test_hap_tracks.py`. Start with `pytest.importorskip("figwig")`.

  Toy fixture `toy` (module scope):
  - Reference: `tests.conftest._SVAR2_REF` (chr1, 40 bp).
  - VCF, samples `S0 S1`. No `bcftools norm`; use `bcftools view -Ob` plus `index`, as in `tests/dataset/conftest.py:47`:
    - chr1 POS 6: `REF=_REF[5:9]`, `ALT=_REF[5]`, a 3 bp deletion of 0-based 6..8, GT `1|0` / `0|0`;
    - chr1 POS 13: `REF=_REF[12]`, `ALT=_REF[12]+"TT"`, a 2 bp insertion after 0-based 12, GT `0|1` / `0|0`.
  - BED: chr1 `[0,20)` and `[20,40)`, both `+`.
  - Ramps:
    - S0: `hap1 = 100 + i`, `hap2 = 200 + i`;
    - S1: `hap1 = 300 + i`, `hap2 = 400 + i`.
    - `unassigned = 7` everywhere. All are float32 over the full contig.
  - Build stores: SVAR1 (`SparseVar.from_vcf`), SVAR2 (`genoray._core.run_conversion_pipeline` with `RegionSpec(chroms=["chr1"], samples=["S0","S1"])` and `ploidy=2`, as in `tests/dataset/conftest.py:63`) and SVAR3 (`SparseVar3.from_vcf`).
  - Write each with `tracks=gvl.FigWigs(fws, tracks=["unassigned"], haps={"atac": ("hap1", "hap2")})`.

```python
def test_hap_layout_on_disk(toy):
    d = toy.svar1 / "hap_intervals" / "atac"
    assert json.loads((d / "meta.json").read_text()) == {"ploidy": 2, "source_names": ["hap1", "hap2"]}
    assert not (toy.svar1 / "intervals" / "atac").exists() and (toy.svar1 / "intervals" / "unassigned").exists()
    itv = open_encoded(d, (2, 2 * 2, None))        # row (r*S+s)*P+p
    assert decoded row (0*2+0)*2+1 paints [200..219] over [0,20) and row (1*2+1)*2+0 paints [320..339]
    assert json.loads((toy.svar1 / "metadata.json").read_text())["format_version"] == "3.1.0"

def test_hap_tracks_inactive_by_default(toy, ref):
    ds = gvl.Dataset.open(toy.svar1, reference=ref)
    assert "atac" not in ds.active_tracks and "atac" in ds.available_tracks   # use the dataset's existing track accessors

def test_haps_ploidy_mismatch_raises(...):     # haps={"atac": ("hap1",)} on a diploid store -> ValueError match "ploidy"
def test_haps_without_variants_raises(...):    # gvl.write(p, bed, tracks=FigWigs(..., haps=...)) -> match "per-haplotype tracks need variants"
def test_name_in_tracks_and_haps_raises(...):  # tracks=["atac"], haps={"atac": (...)} -> match "both `tracks` and `haps`"
def test_haps_unequal_lengths_raises(...):     # haps={"a": ("hap1","hap2"), "b": ("hap1",)} -> match "same length"
def test_update_hap_name_clash_raises(...):    # update(ds_with_intervals_unassigned, FigWigs(haps={"unassigned": ("hap1","hap2")})) -> match "already exists as"; no new dirs on disk
def test_old_format_dataset_still_opens(...):  # rewrite metadata format_version "3.0.0" on a hap-free dataset -> opens, ds[0, 0] unchanged
def test_hap_dirs_invisible_to_30_scan(toy):   # 3.0 readers scan only intervals/ and annot_intervals/: hap names appear in neither
```

- [ ] **Step 2: Confirm they fail.**
Run `nice -n 10 taskset -c 96-119 pixi run -e dev pytest tests/dataset/test_hap_tracks.py -q`.
Expected: FAIL with `TypeError: FigWigs.__init__() got an unexpected keyword argument 'haps'`.

- [ ] **Step 3: Implement** the items listed under Interfaces. Replace the pinned `"3.0.0"` literals with `str(DATASET_FORMAT_VERSION)`. Find any others with `grep -rn '"3\.0\.0"' tests`.

- [ ] **Step 4: Confirm the tests pass.**
Run the step-1 command, then `nice -n 10 taskset -c 96-119 pixi run -e dev pytest tests/integration tests/unit/dataset tests/dataset -q`.
Expected: all pass.

- [ ] **Step 5: Commit.**

```bash
git -C /root/gvl-wt/figwig add python/genvarloader/_figwig.py python/genvarloader/_dataset/_write.py python/genvarloader/_dataset/_tracks.py python/genvarloader/_dataset/_open.py tests/dataset/test_hap_tracks.py tests/integration/test_format_3_tracks.py tests/integration/test_migrate.py tests/unit/dataset/test_write_atomic.py
git -C /root/gvl-wt/figwig commit -m "feat(tracks): per-haplotype figwig tracks on disk (hap_intervals/, format 3.1)"
```

### Task 6: read side — per-haplotype realignment on SVAR1, SVAR2 and SVAR3

**Files:**
- Modify: `python/genvarloader/_dataset/_protocol.py` (`:60`)
- Modify: `python/genvarloader/_dataset/_reconstruct.py` (`_interval_spans` `:125-148`, `__call__` `:266-277`)
- Modify: `python/genvarloader/_dataset/_haps.py` (`:1366-1440`, `_Svar1TrackRealigner` `:1724-1780`)
- Modify: `python/genvarloader/_dataset/_svar2_haps.py` (`realign_track_block` `:935-1045`, `_Svar2TrackRealigner.fill` `:1942`)
- Modify: `python/genvarloader/_dataset/_svar3_haps.py` (`track_realigner` `:316-380`, `_Svar3TrackGroup`, `_Svar3TrackRealigner.fill`)
- Test: `tests/dataset/test_hap_tracks.py`

**Interfaces:**
- Consumes: from Task 4, the FFI `per_hap=` keyword on all three entries. From Task 5, `TrackType.HAP` and `Tracks.hap_ploidy`.
- Produces:
  - `TrackRealigner.fill(self, out, o_idx, intervals, params, strategy_id, per_hap: bool = False) -> None`. When `per_hap` is set, `o_idx` has `b * P` entries in `(q, p)` C-order.
  - `HapsTracks.__call__` and `_interval_spans` treat a HAP track as follows:
    - rows `= (np.asarray(idx)[:, None] * P + np.arange(P)).ravel()`, with `P = self.haps.stored_ploidy`;
    - `gather_rows(intervals, rows)`, then `fill(..., per_hap=True)`;
    - in `_interval_spans`, the per-row span is reshaped `(b, P)` and reduced with `.max(1)`.
  - `_Svar1TrackRealigner` gains `hap_track_offsets: NDArray[np.int64] = lengths_to_offsets(np.repeat(track_lengths, P))`. `fill` passes it, plus `per_hap=True`, to `intervals_and_realign_track_fused`.
  - `Svar2Haps.realign_track_block(..., per_hap: bool = False)`. Per group, `o_g = o_idx.reshape(b, P)[qsel].ravel()`, starts `np.repeat(regions[qsel, 1], P)` and lengths `np.repeat(track_lengths[qsel], P)`. The FFI gets `per_hap=per_hap`.
  - `_Svar3TrackGroup` gains `hap_track_offsets`. `fill` uses `o_idx.reshape(-1, P)[g.qsel].ravel()`, repeated starts and `per_hap=per_hap`.

- [ ] **Step 1: Write the failing tests** (`toy` fixture from Task 5, parametrized over `backend in ("svar1", "svar2", "svar3")`).

```python
EXP = {  # ragged output, region 0 [0,20), jitter 0, Repeat5p (hand-computed, reference coordinates realigned per hap)
    ("S0", 0): np.r_[100:106, 109:120],                  # hap1 ramp through the 3 bp deletion (len 17)
    ("S0", 1): np.r_[200:213, 212, 212, 213:220],        # hap2 ramp through the 2 bp insertion, fill = value at POS (len 22)
    ("S1", 0): np.r_[300:320], ("S1", 1): np.r_[400:420],
}

def test_each_hap_gets_own_signal(toy, ref, backend):
    ds = gvl.Dataset.open(toy[backend], reference=ref).with_seqs("haplotypes").with_len("ragged").with_tracks("atac")
    for s_i, s in enumerate(["S0", "S1"]):
        t = ds[0, s_i][1]          # (t=1, p=2, ~l)
        for p in (0, 1): assert np.array_equal(t[0, p], EXP[(s, p)].astype(np.float32))

def test_swapped_haps_swap_outputs(tmp_path, toy_src, ref, backend):  # haps={"atac": ("hap2","hap1")}
    # S0 ploid 0 == np.r_[200:206, 209:220]; ploid 1 == np.r_[100:113, 112, 112, 113:120]

def test_matches_per_sample_oracle(toy, ref, backend):  # oracle: BigWigs "h1" (hap1 ramps) and "h2" (hap2 ramps) in the same dataset
    for ol in (["ragged", "variable"] if backend == "svar2" else ["ragged", "variable", 20, 7]):
        # atac[:, :, 0] == h1[:, :, 0] and atac[:, :, 1] == h2[:, :, 1], byte-identical, for every (region, sample)

@pytest.mark.parametrize("fill", ["repeat5p", "constant", "flank"])
def test_identical_haps_byte_identical_to_per_sample(written_rich, ref, backend, fill):
    # svar3-parity fixture (_REF/_VARS/_BED from test_svar3_dataset) written with BigWigs("bw", bws) and
    # FigWigs(fws, haps={"hx": ("h1", "h2")}) where h1 == h2 == the bw signal
    # sweep output_length x jitter {0, 3} x rc_neg x deterministic (svar2: ragged/variable, rc_neg False only)
    # _assert_same(ds.with_tracks("bw")[:, :][1], ds.with_tracks("hx")[:, :][1]) with the same rng seed

def test_hap_only_dataset_opens(tmp_path, toy_src, ref):  # FigWigs(haps=...) only, no tracks=
    gvl.Dataset.open(p); gvl.Dataset.open(p, reference=ref)                       # both open
    gvl.Dataset.open(p, reference=ref).with_seqs("haplotypes").with_tracks("atac")[0, 0]  # serves
```

- [ ] **Step 2: Confirm they fail.**
Run `nice -n 10 taskset -c 96-119 pixi run -e dev pytest tests/dataset/test_hap_tracks.py -q -k "own_signal or swapped or oracle or identical or hap_only"`.
Expected: FAIL. Before this task, the HAP track rows are indexed per sample, so the shapes or values are wrong.

- [ ] **Step 3: Implement** the items listed under Interfaces. Keep SAMPLE and ANNOT tracks byte-for-byte unchanged by always calling with `per_hap=False` for them.

- [ ] **Step 4: Confirm the tests pass and nothing else regressed.**
  - `nice -n 10 taskset -c 96-119 pixi run -e dev pytest tests/dataset/test_hap_tracks.py tests/dataset/test_svar3_dataset.py tests/dataset/test_svar2_dataset.py tests/parity -q`. Expected: all pass.
  - If an `EXP` row fails but `test_matches_per_sample_oracle` passes, re-derive that row by hand from the VCF before touching it. Never copy the output into `EXP`.

- [ ] **Step 5: Commit.**

```bash
git -C /root/gvl-wt/figwig add python/genvarloader/_dataset/_protocol.py python/genvarloader/_dataset/_reconstruct.py python/genvarloader/_dataset/_haps.py python/genvarloader/_dataset/_svar2_haps.py python/genvarloader/_dataset/_svar3_haps.py tests/dataset/test_hap_tracks.py
git -C /root/gvl-wt/figwig commit -m "feat(tracks): realign each per-haplotype track onto its own haplotype (SVAR1/2/3)"
```

### Task 7: guards, docs, PR 2

**Files:**
- Modify: `python/genvarloader/_dataset/_reconstruct.py` (`_build_reconstructor` `:303-420`, `HapsTracks.__call__`)
- Modify: `python/genvarloader/_dataset/_impl.py` (`write_transformed_track` `:2270`)
- Modify: `python/genvarloader/_dataset/_concat_validate.py` (`:118`)
- Modify: `docs/source/format.md`, `docs/source/dataset.md`, `docs/source/write.md`, `skills/genvarloader/SKILL.md`
- Test: `tests/dataset/test_hap_tracks.py`

**Interfaces:**
- Produces `_check_hap_tracks(seqs_kind, active_seqs, tracks: Tracks | None, recon: Reconstructor) -> None` in `_reconstruct.py`. `_build_reconstructor` calls it on every return path. Let `hap = [n for n, t in tracks.active_tracks.items() if t is TrackType.HAP]`. If `hap` is non-empty, it raises `ValueError("Per-haplotype track(s) {hap} need haplotype-realigned output: ...")` unless all of the following hold:
  - `recon` is a `HapsTracks`;
  - `seqs_kind in ("haplotypes", "annotated")`;
  - `issubclass(tracks.kind, RaggedTracks)`;
  - `not getattr(active_seqs, "unphased_union", False)`;
  - `tracks.hap_ploidy[n] == active_seqs.stored_ploidy` for every `n`.

  The message must name `with_seqs('haplotypes')`, `realign_tracks=True`, `kind='tracks'` and `unphased_union=False`.

  Further guards:
  - `HapsTracks.__call__` raises the same `ValueError` (match `"Per-haplotype track"`) when `splice_plan is not None` and any HAP track is active.
  - `write_transformed_track` raises `NotImplementedError` (match `"per-haplotype"`) when `existing_track` is HAP.
  - `_concat_validate` raises `NotImplementedError` (match `"per-haplotype"`) when an input has any directory under `hap_intervals/`.

- [ ] **Step 1: Write the failing tests.**

```python
@pytest.mark.parametrize("make", [
    lambda ds: ds.with_seqs(None).with_tracks("atac"),
    lambda ds: ds.with_seqs("reference").with_tracks("atac"),
    lambda ds: ds.with_seqs("variants").with_tracks("atac"),
    lambda ds: ds.with_tracks("atac").with_settings(realign_tracks=False),
    lambda ds: ds.with_tracks("atac", kind="intervals"),
    lambda ds: ds.with_tracks("atac").with_settings(unphased_union=True),
], ids=["no-seqs", "reference", "variants", "no-realign", "intervals", "unphased-union"])
def test_hap_guard_raises(toy, ref, make):
    ds = gvl.Dataset.open(toy.svar1, reference=ref).with_seqs("haplotypes")
    with pytest.raises(ValueError, match="Per-haplotype track"): make(ds)[0, 0]

def test_hap_guard_spliced(...):          # svar1 toy + splice_info (as in tests/dataset/test_flat_splice.py setup) -> match "Per-haplotype track"
def test_write_transformed_track_rejects_hap(...):  # NotImplementedError match "per-haplotype"
def test_concat_rejects_hap(...):         # gvl.concat(out, [toy.svar1, toy.svar1], axis="regions") -> NotImplementedError match "per-haplotype"
def test_guard_does_not_touch_sample_tracks(toy, ref):  # with_seqs("reference").with_tracks("unassigned")[0, 0] still works
```

- [ ] **Step 2: Confirm they fail.**
Run `nice -n 10 taskset -c 96-119 pixi run -e dev pytest tests/dataset/test_hap_tracks.py -q -k "guard or transformed or concat"`.
Expected: FAIL, because nothing is raised yet.

- [ ] **Step 3: Implement** the guards.

- [ ] **Step 4: Confirm the tests pass.** Then run the full tree:
  - `nice -n 10 taskset -c 96-119 pixi run -e dev maturin develop --release`
  - `nice -n 10 taskset -c 96-119 pixi run -e dev gen`
  - `nice -n 10 taskset -c 96-119 pixi run -e dev pytest tests -q`
  - `nice -n 10 taskset -c 96-119 pixi run -e dev cargo test --release`

  Expected: all pass, including `tests/parity/test_import_no_numba.py`.

- [ ] **Step 5: Docs.**
  - `format.md`: add the `hap_intervals/<name>/` layout (rows `(r*S+s)*P+p`, `meta.json`). Add a version-table row: "`format_version` `3.1.0`: optional `hap_intervals/`; 3.0 readers ignore it."
  - `dataset.md`: add per-haplotype tracks. Explain:
    - they are inactive by default;
    - they need `with_seqs('haplotypes')` and realignment;
    - the guard list;
    - the producer contract that `haps[i]` is GT ploid `i`.
  - `write.md`: add a `haps=` example (the full C3 call from the spec).
  - `SKILL.md`: document `haps=` and the gotchas.

  Then lint, typecheck and run the docstring check as in Task 3 Step 6.

- [ ] **Step 6: Commit, push, open stacked PR 2.**

```bash
git -C /root/gvl-wt/figwig add python/genvarloader/_dataset/_reconstruct.py python/genvarloader/_dataset/_impl.py python/genvarloader/_dataset/_concat_validate.py tests/dataset/test_hap_tracks.py docs/source/format.md docs/source/dataset.md docs/source/write.md skills/genvarloader/SKILL.md
git -C /root/gvl-wt/figwig commit -m "feat(tracks): guard per-haplotype tracks outside realigned haplotypes; docs for format 3.1"
git -C /root/gvl-wt/figwig push -u origin feat/hap-tracks
gh pr create --repo mcvickerlab/GenVarLoader --base feat/figwig-tracks --head feat/hap-tracks --title "feat(tracks): per-haplotype tracks (haps=, format 3.1)"
```
