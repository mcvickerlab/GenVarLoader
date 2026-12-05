# PR 433 side items: zero-copy genotype offsets + Rayon pre-fault retest — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the per-batch copy of the full genotype offsets array, and settle whether Rayon helps the haplotype kernel once output pages are pre-faulted.

**Architecture:** Task 1 turns `_as_starts_stops` into a zero-copy, read-only `as_strided` view: the Rust kernels already take `PyReadonlyArray2<i64>` and only use `.row(0)` / `.row(1)` by index, so no Rust change. Task 2 is a measurement: capture the real arguments of one production `reconstruct_haplotypes_fused` call, then replay the shared reconstruct core through the non-fused FFI entry (`reconstruct_haplotypes_from_sparse`, which takes a caller-owned `out`) under {fresh vs pre-faulted output} × {serial vs Rayon} × thread counts.

**Tech Stack:** Python 3 / numpy, PyO3 Rust extension (built with maturin), pixi.

**Spec:** `docs/superpowers/notes/2026-11-18-read-path-10x-investigation.md` on branch `origin/perf/read-path-10x` (read with `git show origin/perf/read-path-10x:docs/superpowers/notes/2026-11-18-read-path-10x-investigation.md`). Relevant sections: "GVL read path facts" (offsets copy) and "Headline conclusions" (Rayon / first-touch hypothesis).

## Global Constraints

- Branch: `perf/offsets-view-rayon-prefault`, based on `origin/main`. Never commit to `main`.
- Run everything through pixi: `pixi run -e dev <cmd>`. After any change under `src/`, run `pixi run -e dev maturin develop --release` before pytest (this plan makes none, but the fresh branch needs one build).
- Prefix shell commands with `rtk` where available; if `rtk` is not installed, run the command directly.
- No public API change. `_as_starts_stops` stays private, same name and signature: `_as_starts_stops(offsets: NDArray[np.integer]) -> NDArray[np.int64]`.
- Docstrings in `python/genvarloader/` are Google style (`Args:` / `Returns:`).
- Lint must pass on both trees: `pixi run -e dev ruff check python/ tests/` and `pixi run -e dev ruff format python/ tests/`; `pixi run -e dev typecheck` reports 0 errors.
- Before the last commit, the full tree passes: `pixi run -e dev pytest tests -q`.
- Conventional commits, ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- GPU locks do not apply (CPU-only work).

## Review Focus

1. **Writes through the view.** The `(2, n)` view's two rows overlap in memory; a caller writing into it would corrupt the dataset's offsets. Expected: the returned view is read-only (`flags.writeable is False`). Pinned in Task 1 (`test_1d_view_is_readonly`).
2. **Read-only memmap offsets** (how opened datasets store them). Expected: no copy and no error. Pinned in Task 1 (`test_1d_memmap_zero_copy`).
3. **Non-contiguous 1-D input** (e.g. `o[::2]`). Expected: correct starts/stops; strides come from the input. Pinned in Task 1 (`test_1d_noncontiguous_values`).
4. **Already-normalized input passed again** (callers in `_haps.py` normalize, then the `_genotypes.py` wrappers normalize again). Expected: the second call copies nothing. Pinned in Task 1 (`test_idempotent_no_copy`).
5. **"Parallel" runs that are silently serial.** The W6 rebaseline measured no Rayon speedup because the size threshold (`should_parallelize`, 1 MiB floor) kept every run serial. Expected: the benchmark passes `parallel=True` straight to the Rust function, never via `should_parallelize`. Pinned in Task 2 (Step 2 design + the README's "parallel actually engaged" check).

---

### Task 1: Zero-copy `_as_starts_stops`

**Files:**
- Modify: `python/genvarloader/_dataset/_genotypes.py:13-21`
- Create: `tests/unit/dataset/test_as_starts_stops.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `_as_starts_stops(offsets) -> NDArray[np.int64]`, shape `(2, n)`. For 1-D int64 input it is a read-only view sharing memory with the input; for 2-D int64 input it is the input array itself (no copy); other dtypes are converted to int64 (copy allowed). Callers are unchanged.

- [ ] **Step 1: Write the failing tests** in `tests/unit/dataset/test_as_starts_stops.py`

```python
import numpy as np
from genvarloader._dataset._genotypes import _as_starts_stops


def _expected(o):
    o = np.asarray(o, np.int64)
    return np.stack([o[:-1], o[1:]])


def test_1d_int64_zero_copy():
    o = np.arange(11, dtype=np.int64) * 3
    r = _as_starts_stops(o)
    assert r.shape == (2, 10) and r.dtype == np.int64
    assert np.shares_memory(r, o)
    np.testing.assert_array_equal(r, _expected(o))


def test_1d_view_is_readonly():
    r = _as_starts_stops(np.arange(5, dtype=np.int64))
    assert r.flags.writeable is False


def test_1d_memmap_zero_copy(tmp_path):
    p = tmp_path / "o.npy"
    np.arange(6, dtype=np.int64).tofile(p)
    o = np.memmap(p, dtype=np.int64, mode="r")
    r = _as_starts_stops(o)
    assert np.shares_memory(r, o)
    np.testing.assert_array_equal(r, _expected(o))


def test_1d_noncontiguous_values():
    base = np.arange(20, dtype=np.int64)
    o = base[::2]
    np.testing.assert_array_equal(_as_starts_stops(o), _expected(o))


def test_2d_int64_passthrough():
    s = np.ascontiguousarray(_expected(np.arange(7)))
    assert np.shares_memory(_as_starts_stops(s), s)


def test_idempotent_no_copy():
    o = np.arange(9, dtype=np.int64)
    r2 = _as_starts_stops(_as_starts_stops(o))
    assert np.shares_memory(r2, o)
    np.testing.assert_array_equal(r2, _expected(o))


def test_non_int64_converted():
    o = np.array([0, 2, 5, 9], dtype=np.int32)
    r = _as_starts_stops(o)
    assert r.dtype == np.int64
    np.testing.assert_array_equal(r, _expected(o))


def test_single_offset_gives_zero_rows():
    r = _as_starts_stops(np.array([0], dtype=np.int64))
    assert r.shape == (2, 0)
```

- [ ] **Step 2: Run the tests; confirm the zero-copy ones fail**

Run: `pixi run -e dev pytest tests/unit/dataset/test_as_starts_stops.py -v`
Expected: `test_1d_int64_zero_copy`, `test_1d_view_is_readonly`, `test_1d_memmap_zero_copy`, `test_idempotent_no_copy` FAIL (today's `np.stack` + `ascontiguousarray` copies); the value/dtype/shape tests PASS.

- [ ] **Step 3: Implement** in `python/genvarloader/_dataset/_genotypes.py`

1-D: convert to int64 only if the dtype differs, then return `np.lib.stride_tricks.as_strided(o, shape=(2, len(o) - 1), strides=(o.strides[0], o.strides[0]), writeable=False)`. 2-D: return `o` unchanged if already int64, else `o.astype(np.int64)`. No `ascontiguousarray` on either path. Update the docstring (Google style) to say the 1-D result is a read-only zero-copy view whose rows overlap.

- [ ] **Step 4: Run the new tests**

Run: `pixi run -e dev pytest tests/unit/dataset/test_as_starts_stops.py -v`
Expected: 8 passed.

- [ ] **Step 5: Build the extension, then run the full tree** (every VCF/PGEN/SVAR1 read now hands Rust the strided view)

Run: `pixi run -e dev maturin develop --release && pixi run -e dev gen && pixi run -e dev pytest tests -q`
Expected: 0 failed.

- [ ] **Step 6: Record the before/after cost** (goes in the commit message)

Time `_as_starts_stops` on a 1-D int64 array of 44,104,001 elements (149k regions × 148 samples × 2 ploidy + 1, the calla-asca scale from the spec) with `timeit`, on this commit and on `origin/main` (`git stash`-free: use `git show origin/main:python/genvarloader/_dataset/_genotypes.py` into a scratch module under `$CLAUDE_JOB_DIR/tmp` if set, else `/tmp`). Expected: main ≈ hundreds of ms; this branch ≈ µs.

- [ ] **Step 7: Lint, typecheck, commit**

```bash
pixi run -e dev ruff format python/ tests/ && pixi run -e dev ruff check python/ tests/ && pixi run -e dev typecheck
git add python/genvarloader/_dataset/_genotypes.py tests/unit/dataset/test_as_starts_stops.py
git commit -m "perf(genotypes): zero-copy (2, n) offsets view instead of per-batch copy"
```

---

### Task 2: Rayon retest with pre-faulted output buffer

**Files:**
- Create: `experiments/bench_rayon_prefault/bench.py`
- Create: `experiments/bench_rayon_prefault/run_sweep.sh`
- Create: `experiments/bench_rayon_prefault/README.md` (method, results table, verdict)
- Create: `experiments/bench_rayon_prefault/results.csv` (committed output)

**Interfaces:**
- Consumes: from the package, `genvarloader._dataset._haps.reconstruct_haplotypes_fused` (module attribute; monkeypatch it to capture kwargs) and the raw FFI `genvarloader.genvarloader.reconstruct_haplotypes_from_sparse` (positional order exactly as passed in `python/genvarloader/_dataset/_genotypes.py::reconstruct_haplotypes_from_sparse`: `out, out_offsets, regions, shifts, geno_offset_idx, geno_offsets, geno_v_idxs, v_starts, ilens, alt_alleles, alt_offsets, ref, ref_offsets, pad_char, keep, keep_offsets, annot_v_idxs, annot_ref_pos, parallel`).
- Produces: `results.csv` with columns `threads,kernel,alloc,parallel,batch,length,total_bytes,min_ms,median_ms,gbps,loadavg1,nproc`.

- [ ] **Step 1: Generate the 1kg data**

Run: `pixi run -e dev gen-1kg` (downloads public 1kGP thin BCF from Zenodo and hg38 chr21/chr22 from UCSC).
Expected: `tests/data/1kg/phased_1kg.svar.gvl` and `tests/data/fasta/hg38.fa.bgz` exist.

- [ ] **Step 2: Write `bench.py`**

CLI (argparse): `--dataset` (default `tests/data/1kg/phased_1kg.svar.gvl`), `--reference` (default `tests/data/fasta/hg38.fa.bgz`), `--batch` 1024, `--length` 10000, `--reps` 30, `--warmup` 5, `--seed` 0, `--threads` (required int), `--csv` (append; write header if file is new).

Behaviour, in order:
1. Before importing `genvarloader`, set `os.environ["GVL_NUM_THREADS"] = os.environ["RAYON_NUM_THREADS"] = str(threads)` (Rayon's global pool reads it once per process).
2. Open `gvl.Dataset.open(dataset, reference=reference)`, `.with_seqs("haplotypes").with_settings(rc_neg=False)`, `.with_len(L)` where `L = min(--length, <dataset's max output length>)`; if `--length` is too large, catch the `ValueError` and fall back to the dataset's minimum region length. Record the `L` used.
3. Draw `batch` random `(region, sample)` pairs with `np.random.default_rng(seed)`. Monkeypatch `genvarloader._dataset._haps.reconstruct_haplotypes_fused` with a wrapper that stores its kwargs and return value, read `ds[r, s]` once, then restore the original. Assert the wrapper was called exactly once (if it was not, this dataset's haplotype read does not go through the fused kernel: stop and report).
4. Rows to time, each `reps` times after `warmup` untimed calls, `time.perf_counter_ns` around the FFI call only:
   - `kernel=fused, alloc=rust-uninit, parallel∈{False, True}`: call the original fused function with the captured kwargs and `parallel` overridden.
   - `kernel=core, alloc=fresh, parallel∈{False, True}`: `out = np.empty(total, np.uint8)` allocated **inside** the timed region each rep, then the non-fused FFI with captured arrays and `out_offsets` = the fused call's returned offsets.
   - `kernel=core, alloc=prefault, parallel∈{False, True}`: one `out` allocated and filled with `out[:] = 0` before warmup, reused every rep.
   Pass `parallel` as a literal bool to Rust — never through `should_parallelize`.
5. Correctness gate, once before timing: the `core` output bytes (`parallel=False`) equal the fused output bytes; assert, and abort the run if not.
6. Append one CSV row per timed configuration, `gbps = total_bytes / min_ns`, plus `os.getloadavg()[0]` and `os.cpu_count()`.

- [ ] **Step 3: Smoke-run**

Run: `pixi run -e dev python experiments/bench_rayon_prefault/bench.py --threads 1 --reps 3 --warmup 1 --csv $CLAUDE_JOB_DIR/tmp/smoke.csv`
Expected: exits 0, correctness gate passes, 6 rows written.

- [ ] **Step 4: Write `run_sweep.sh` and run it**

Loops `T in 1 2 4 8 16 32`, one process per `T`, appending to `experiments/bench_rayon_prefault/results.csv` (delete it first). Print `uptime` before and after.
Run: `bash experiments/bench_rayon_prefault/run_sweep.sh`
Expected: 36 rows.

- [ ] **Step 5: Write `README.md`**

Sections: question (first-touch page-fault hypothesis from the spec), method (the 3 kernel/alloc rows, why `parallel` is passed directly, the correctness gate), machine (`nproc`, CPU model from `lscpu`, load average), results table (min ms and GB/s per `threads × kernel × alloc × parallel`), verdict. Verdict rule, decided up front:
- **Confirmed** if `core/prefault/parallel=True` at some `T ≥ 4` is ≥ 1.5× faster (min ms) than `core/prefault/parallel=False`, AND `core/fresh/parallel=True` at the same `T` is < 1.2× faster than `core/fresh/parallel=False`.
- **Refuted** if `core/prefault/parallel=True` is < 1.2× faster than serial at every `T`.
- **Inconclusive** otherwise; say which condition failed.
Also include a "parallel actually engaged" check: if `parallel=True` timings at `T=1` vs `T=32` differ by < 5% for every row, say Rayon may not have engaged and name it as a caveat.
End with one line of recommended next step (e.g. "reuse output buffers in the fused kernel" if confirmed).

- [ ] **Step 6: Lint and commit**

```bash
pixi run -e dev ruff format experiments/bench_rayon_prefault && pixi run -e dev ruff check experiments/bench_rayon_prefault
git add experiments/bench_rayon_prefault
git commit -m "perf(bench): Rayon retest with pre-faulted haplotype output buffer"
```
