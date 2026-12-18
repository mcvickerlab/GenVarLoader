# GPU reference + GPU variant windows Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** build variant-window tokens and ride-along flank tokens on the GPU from a 2-bit GPU-resident reference, byte-identical to the CPU path. A picklable CPU `WindowPayload` carries the per-variant inputs from DataLoader workers to the training process.

**Architecture:**
- A new `python/genvarloader/_gpu/` package.
- Host-side 2-bit packing (numpy) feeds `GpuReference`, which lives on the device.
- On the CPU, `WindowPayload` replaces the Rust window assembly at the SVAR1 seam in `get_variants_flat` whenever `build="deferred"`. It precomputes every output offset, so the GPU side needs no host sync.
- `build_windows` launches Triton kernels: one program per variant, decoding 2-bit plus non-ACGT runs and applying the LUT.
- A main-process wrapper around the torch DataLoader runs step 2.

**Tech Stack:** Python 3.10+, numpy, torch ≥ 2, Triton ≥ 3 (interpreter mode `TRITON_INTERPRET=1` for CPU tests), pixi `dev` env (torch 2.13+cu130, triton 3.7.1 already present), existing Rust FFI `assemble_variant_buffers_{u8,i32}` as the oracle.

**Spec:** `docs/superpowers/specs/2026-12-06-gpu-reference-variant-windows-design.md`

## Global Constraints

- GPU outputs (tokens, every offset array, field buffers, `.shape`) must be byte-identical to the CPU eager path for every input the CPU path accepts. The CPU path is the oracle.
- Encoding: A=0, C=1, G=2, T=3. Base `i` lives in byte `i >> 2` at bits `(i & 3) * 2` (little-endian within the byte). Every byte not in `b"ACGT"` is stored in a sorted run table `(start, end, byte)` of maximal same-byte runs, global coordinates over the concatenated `Reference.reference`.
- A position outside `[0, contig_len)` decodes to `Reference.pad_char` (`ord("N")`), then goes through the LUT, exactly like `push_ref_tok` in `src/variants/windows.rs:421`.
- Window semantics must mirror `src/variants/windows.rs`:
  - `end = start - min(ilen, 0) + 1`;
  - `ref_window = ref[start-L, end+L)`;
  - `alt_window = ref[start-L, start) · ALT · ref[end, end+L)`, and an empty ALT with `ilen < 0` emits the single padded byte `ref[start]` in place of ALT;
  - `flank_tokens = [ref[start-L, start) | ref[end, end+L)]`, `2L` per variant;
  - bare `ref`/`alt` = LUT over stored REF / ALT bytes.
- Token dtype: `uint8` if the LUT is uint8, `int32` otherwise (`build_token_lut`). All offsets are `int64`.
- torch and triton stay optional. Add `gpu = ["torch>=2", "triton>=3"]` to `[project.optional-dependencies]`. `import genvarloader` must not import triton or initialize CUDA. `build="deferred"` (the CPU payload) needs neither torch nor triton.
- No CUDA in DataLoader workers. `device=` inside a worker (`torch.utils.data.get_worker_info() is not None`) raises `RuntimeError`.
- v1 raises:
  - `NotImplementedError` for: `flank_source="haplotype"` with deferred or device; tracks combined with deferred or device windows; `to_dataloader(mode="buffered" | "double_buffered")` with deferred or device; SVAR2 (`.svar2`) datasets with deferred or device.
  - `ValueError` for deferred or device with `output_format != "flat"`.
  - `TypeError` from the numpy helpers (`to_ragged`, `__getitem__` slicing, `fill_empty_groups`) on device-backed `_FlatWindow` / `_FlatVariantWindows` / `_FlatVariants`.
- GPU jobs hold `flock /root/.locks/gpuN` with `CUDA_VISIBLE_DEVICES=N` on the launch line. Find a free N with `flock -n /root/.locks/gpuN true`.
- After any `src/` change, run `pixi run -e dev maturin develop --release` before pytest. This plan should need no `src/` changes.
- Docstrings are Google style. Public API changes update `skills/genvarloader/SKILL.md`, `docs/source/api.md` (in sync with `__all__`) and the docs pages.
- New public symbols: `gvl.GpuReference`, `gvl.WindowPayload`, `gvl.build_windows`.

## Review Focus

1. `with_settings(unphased_union=True)`: row offsets folded by `[::ploidy]`. Device offsets and shapes must equal the CPU path's. Pinned in Task 3's dataset parity matrix.
2. `min_af` / `max_af` filtering: the payload must use the compacted `v_idxs`, not the raw ones, so starts and ALTs line up with fields. Pinned in Task 2 (`test_payload_respects_af_filter`).
3. A payload built against one reference and finished with a `GpuReference` from another (different contig lengths) must raise `ValueError`, not produce garbage tokens. Pinned in Task 3 (`test_reference_mismatch_raises`).
4. `unknown_token > 255` gives an int32 LUT, so the kernels must write int32 tokens. Pinned in Task 3's matrix (`unk=300`).
5. A batch with zero selected variants and `dummy_variant=None` must give zero-length device buffers with correct offsets, and no zero-size-grid launch error. Pinned in Task 3 (`test_empty_batch`).

---

### Task 1: Packaging, `GpuReference`, and the decode kernel

**Files:**
- Modify: `pyproject.toml:45-48` (add the `gpu` extra)
- Modify: `pixi.toml` `[tasks]` (add `test-gpu = "pytest tests/gpu -q"`)
- Modify: `.github/workflows/test.yaml`: new job "triton kernels (interpreter)". It copies the setup and `gen` steps of the pytest job, uses `environments: dev`, and runs `pixi run -e dev test-gpu` with `env: TRITON_INTERPRET: "1"`. The py31x envs have no triton; this job is how the kernels get CI coverage.
- Create: `python/genvarloader/_gpu/__init__.py`, `_gpu/_pack.py` (numpy only), `_gpu/_reference.py` (torch imported inside functions), `_gpu/_kernels.py` (imports triton at top; imported only lazily)
- Test: `tests/gpu/conftest.py`, `tests/gpu/test_pack.py`, `tests/gpu/test_gpu_reference.py`

**Interfaces:**
- Produces:
  - `_pack.pack_2bit(seq: NDArray[np.uint8]) -> tuple[packed: NDArray[np.uint8], runs_start: NDArray[np.int64], runs_end: NDArray[np.int64], runs_byte: NDArray[np.uint8]]`
  - `_pack.unpack_2bit(packed, runs_start, runs_end, runs_byte, n: int) -> NDArray[np.uint8]`
  - `GpuReference` with:
    - attributes `packed`, `ctg_offsets` (int64 tensor), `runs_start`, `runs_end`, `runs_byte`, `contig_lengths` (host int64 ndarray), `pad_char: int`, `device: torch.device`;
    - `from_reference(cls, ref: Reference, device: str | torch.device, *, cache: bool = True) -> GpuReference`;
    - `fetch(self, contig_idx: int, start: int, end: int) -> torch.Tensor` (uint8 on device, OOB → pad_char);
    - `nbytes -> int`.
  - `_kernels._decode` (`@triton.jit` helper: global position → byte, applying runs) and `_kernels.ref_bytes_kernel`. Both are reused by Task 3.
  - The `tests/gpu/conftest.py` fixture `device` (`"cpu"` under the interpreter, `"cuda"` when `GVL_TEST_CUDA=1`).

- [ ] **Step 1: Write the failing tests**

`tests/gpu/conftest.py`:
- At import, if `GVL_TEST_CUDA != "1"`, call `os.environ.setdefault("TRITON_INTERPRET", "1")`.
- `pytest.importorskip("torch")` and `pytest.importorskip("triton")`.
- Fixture `device`.

`test_pack.py`:
```python
@pytest.mark.parametrize("seq", [b"", b"A", b"ACGT", b"ACGTA", b"NNNNACGTNNRYacgt", bytes(rng.choice(list(b"ACGTN"), 10_001))])
def test_pack_roundtrip(seq):
    a = np.frombuffer(seq, np.uint8)
    packed, rs, re, rb = pack_2bit(a)
    assert packed.dtype == np.uint8 and len(packed) == (len(a) + 3) // 4
    np.testing.assert_array_equal(unpack_2bit(packed, rs, re, rb, len(a)), a)

def test_pack_bit_layout():
    packed, rs, *_ = pack_2bit(np.frombuffer(b"ACGTTGCA", np.uint8))
    assert packed.tolist() == [0b11100100, 0b00011011] and len(rs) == 0

def test_runs_are_maximal_same_byte():
    _, rs, re, rb = pack_2bit(np.frombuffer(b"ANNNRRNA", np.uint8))
    assert rs.tolist() == [1, 4, 6] and re.tolist() == [4, 6, 7] and bytes(rb) == b"NRN"
```

`test_gpu_reference.py`:
- Write a 3-contig FASTA to `tmp_path`: lengths 1, 13 and 1000, with N runs at a contig start, in the middle and at the end, the IUPAC bytes `RYKM`, and contig 2 random ACGT.
- `ref = Reference.from_path(fa)`.
- `test_fetch_matches_reference`: for every contig `c` and for `(start, end)` in a grid that includes negative starts, ends past the contig, `start == end`, and windows straddling runs, assert `gref.fetch(c, s, e).cpu().numpy()` equals `padded_slice`-style bytes. The expected value is `ref.fetch(contig_name, s, e)` when that pads; otherwise build it with `np.full(e-s, ord("N"))` and overlay the in-bounds slice.
- `test_contig_lengths`: assert `gref.contig_lengths` equals `np.diff(ref.offsets)`.
- `test_cache_roundtrip`: call with `cache=True` twice on a gvlfa-backed ref. The second call loads the `twobit-v1.npz` file in the `.gvlfa/` directory (assert the file exists) and yields equal tensors. When `ctg_offsets` in the file mismatch, it rebuilds.
- `test_cpu_device_requires_interpreter`: with `TRITON_INTERPRET` unset (monkeypatch), `from_reference(ref, "cpu")` raises `ValueError`.

- [ ] **Step 2: Run the tests and check they fail**

Run: `pixi run -e dev test-gpu`
Expected: FAIL (ImportError: no module `genvarloader._gpu`).

- [ ] **Step 3: Implement `_pack.py`**

Vectorized numpy:
- 256-entry code LUT;
- `np.isin`-style non-ACGT mask;
- run boundaries where the mask or the byte changes;
- pack with shifts and `np.bitwise_or.reduce` over a `(-1, 4)` view (pad the tail to a multiple of 4).

It must handle a memmapped `Reference.reference` of about 3.1 GB in chunks of about 64 MiB, so peak extra host memory stays bounded.

- [ ] **Step 4: Implement `GpuReference` and `_kernels._decode` / `ref_bytes_kernel`**

`_decode(g, ...)`:
1. Read the 2-bit code from `packed[g >> 2]`.
2. Map it to `b"ACGT"`.
3. Binary-search `runs_start` for the last start ≤ g; use a fixed iteration count `ceil(log2(n_runs + 1))` passed as a kernel argument. If `g < runs_end[k]`, take `runs_byte[k]`.

The caller masks out-of-contig lanes to `pad_char`.

The cache goes in `_fasta_cache._cache_dir_for(ref.path)`, but only when that directory exists and is writable. Write to a temp file and rename atomically. On any read error or `ctg_offsets` mismatch, rebuild.

`"cpu"` is accepted only when `os.environ.get("TRITON_INTERPRET") == "1"`.

- [ ] **Step 5: Run the tests and check they pass**

Run: `pixi run -e dev test-gpu`
Expected: all of `tests/gpu/test_pack.py` and `test_gpu_reference.py` PASS.

- [ ] **Step 6: Commit**

```bash
rtk git add pyproject.toml pixi.toml .github/workflows/test.yaml python/genvarloader/_gpu tests/gpu
rtk git commit -m "feat(gpu): 2-bit GpuReference with Triton decode kernel"
```

---

### Task 2: `WindowPayload` and the deferred CPU path

**Files:**
- Create: `python/genvarloader/_gpu/_payload.py` (numpy only, no torch import)
- Modify: `python/genvarloader/_dataset/_flat_variants.py`:
  - `VarWindowOpt` (:291-330): add `build`, `device`;
  - `get_variants_flat` (:884): windows seam at :1022-1062, flank seam at :1065-1127.
- Modify: `python/genvarloader/_dataset/_impl.py`:
  - `with_settings` (:222-241, flank block :401-438): add `flank_build`, `flank_device`.
- Modify: `python/genvarloader/_dataset/_haps.py`: Haps fields (~:282-323) `flank_build`, `flank_device`.
- Modify: `python/genvarloader/_dataset/_svar2_haps.py`: `Svar2Haps.__call__` (:510) raises for deferred/device.
- Modify: `python/genvarloader/_dataset/_reconstruct.py`: the tracks check (:340-343) also raises for deferred/device.
- Test: `tests/gpu/test_payload.py` (no torch/triton needed. Put it in `tests/unit/test_window_payload.py` instead so it also runs in the py31x CI envs.)

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces:
  - `VarWindowOpt(..., build: Literal["eager", "deferred"] = "eager", device: str | None = None)`. `device` is stored as `str(torch.device(...))`-compatible text, so `VarWindowOpt` stays importable without torch.
  - `with_settings(..., flank_build: Literal["eager","deferred"] | None = None, flank_device: str | None = None)`.
  - `WindowPayload`, a frozen dataclass with these fields:
    - `kind: Literal["windows", "variants"]`
    - `outputs: tuple[str, ...]` (in CPU attribute order, from `"ref_window" | "ref", "alt_window" | "alt"` or `("flank_tokens",)`)
    - `flank_length: int`, `lut: NDArray`, `pad_char: int`, `unknown_token: int`
    - `contig_lengths: NDArray[np.int64]`
    - `v_contigs: NDArray[np.int32]`, `starts: NDArray[np.int32]`, `ilens: NDArray[np.int32]` (per output variant, dummies included)
    - `alt_bytes: NDArray[np.uint8]`, `alt_offsets: NDArray[np.int64]`
    - `ref_bytes: NDArray[np.uint8] | None`, `ref_offsets: NDArray[np.int64] | None` (only for `ref="allele"`; these are the stored REF alleles)
    - `is_dummy: NDArray[np.bool_]`
    - `out_offsets: dict[str, NDArray[np.int64]]` (`n+1` per output)
    - `row_offsets: NDArray[np.int64]`
    - `fields: dict[str, Any]` (the same field objects the CPU path builds, after dummy fill)
    - `variants_extra: dict[str, Any]` (for `kind="variants"`: every other `_FlatVariants` attribute the CPU path returns, except `flank_tokens`)
  - `WindowPayload` constructor and methods:
    - `WindowPayload.from_arrays(*, kind, outputs, flank_length, lut, pad_char, unknown_token, contig_lengths, v_contigs, starts, ilens, row_offsets, fields, alt_bytes=None, alt_offsets=None, ref_bytes=None, ref_offsets=None, dummy: DummyVariant | None = None, variants_extra=None) -> WindowPayload`. It inserts one dummy variant per empty row when `dummy` is set, and computes `out_offsets`.
    - `reshape(shape)`, `squeeze(axis=None)`: these apply the same calls to every field object (and `variants_extra`), mirroring `_FlatVariantWindows.reshape/squeeze` / `_FlatVariants.reshape/squeeze`.
    - `shape` (property, from `fields["start"].shape`).
    - `to_device(gpu_ref)` (lazy import of `_gpu._build.build_windows`; implemented in Task 3).
  - `ds[...]` returns a `WindowPayload` wherever it would return `_FlatVariantWindows` (variant-windows with `build="deferred"`), or `_FlatVariants` (variants with `flank_build="deferred"` and flank tokens requested).

Output lengths per variant, computed on the host into `out_offsets`. For dummies, the length is the CPU `fill_empty_groups` length (`_flat_variants.py:382-408, 514, 545, 715`):

| output | non-dummy length | dummy length |
|---|---|---|
| `ref_window` | `2L + 1 - min(ilen, 0)` | `2L + len(dummy.ref)` |
| `alt_window` | `2L + (1 if alt_len == 0 and ilen < 0 else alt_len)` | `2L + len(dummy.alt)` |
| `ref` | `len(stored REF)` | `len(dummy.ref)` |
| `alt` | `alt_len` | `len(dummy.alt)` |
| `flank_tokens` | `2L` | `2L` |

- [ ] **Step 1: Write the failing tests** (`tests/unit/test_window_payload.py`, on the `phased_svar_gvl` + `reference` fixtures, `output_format="flat"`)

```python
@pytest.mark.parametrize("ref_mode,alt_mode", [("window","window"),("allele","window"),("window","allele"),("allele","allele")])
@pytest.mark.parametrize("dummy", [None, gvl.DummyVariant()])
def test_payload_offsets_match_cpu(ds, ref_mode, alt_mode, dummy):
    opt = gvl.VarWindowOpt(flank_length=4, token_alphabet="ACGT", unknown_token=4, ref=ref_mode, alt=alt_mode)
    ds = ds.with_settings(dummy_variant=dummy)
    cpu = ds.with_seqs("variant-windows", opt)[:, :]
    pay = ds.with_seqs("variant-windows", replace(opt, build="deferred"))[:, :]
    assert isinstance(pay, gvl.WindowPayload) and pay.shape == cpu.shape
    for name in pay.outputs:
        w = getattr(cpu, name)
        np.testing.assert_array_equal(pay.out_offsets[name], w.seq_offsets)
        np.testing.assert_array_equal(pay.row_offsets, w.var_offsets)
    for k in cpu.fields: assert_flat_equal(pay.fields[k], cpu.fields[k])
```

The other tests:
- `test_payload_flank_tokens_variants_kind`: `with_settings(flank_length=4, token_alphabet="ACGT", unknown_token=4, flank_build="deferred")` with `with_seqs("variants")`. Assert `pay.outputs == ("flank_tokens",)`, `np.all(np.diff(pay.out_offsets["flank_tokens"]) == 2*L)`, and `pay.row_offsets` equals `cpu.flank_tokens.offsets` (the CPU `_Flat` offsets count variants per row; the Task 3 output keeps that `_Flat` layout).
- `test_payload_respects_af_filter`: with `min_af=0.3`, `pay.starts` equals the CPU `fields["start"]` data.
- `test_payload_pickles`: `pickle.loads(pickle.dumps(pay))` keeps equal arrays.
- `test_payload_index_forms`: for `ds[0, 0]`, `ds[0]`, `ds[[0, 1], :]`, `pay.shape == cpu.shape`.
- `test_payload_no_torch_import`: in a subprocess, build a payload and assert `"triton" not in sys.modules`.
- Error tests:
  - `VarWindowOpt(build="x")` raises `ValueError`;
  - `VarWindowOpt(..., flank_source="haplotype", build="deferred")` raises `NotImplementedError`;
  - deferred flank tokens with `output_format="ragged"` raise `ValueError` at `ds[...]`;
  - a `.svar2` dataset with deferred raises `NotImplementedError`;
  - tracks plus deferred raise `NotImplementedError`.

- [ ] **Step 2: Run the tests and check they fail**

Run: `pixi run -e dev pytest tests/unit/test_window_payload.py -q`
Expected: FAIL (`VarWindowOpt` has no `build`).

- [ ] **Step 3: Implement**

At the windows seam, when `opt.build == "deferred" or opt.device is not None`, build the payload in place of the `_assemble_variant_buffers_rust` call. Gather per selected variant:
- `starts = stat.v_starts[v_idxs]`, `ilens = stat.ilens[v_idxs]`;
- ALT via `_gather_alleles` (:550);
- stored REF via the same helper on `ref_global` / `ref_off_global` when `ref="allele"`;
- `v_contigs` as already computed (:1004-1009). Ensure the real contig ids are computed even where today it uses zeros (:1009), because the payload always needs them.

Leave `fields` exactly as the CPU path builds them. `contig_lengths = np.diff(stat.ref_offsets)`.

The `device` path is left to Task 4: here, `device` alone behaves like `"deferred"` at this seam.

- [ ] **Step 4: Run the tests and check they pass**

Run: `pixi run -e dev pytest tests/unit/test_window_payload.py tests/dataset tests/unit -q`
Expected: PASS, no regressions (eager is the default).

- [ ] **Step 5: Commit**

```bash
rtk git add python/genvarloader tests/unit/test_window_payload.py
rtk git commit -m "feat(gpu): WindowPayload deferred build for variant windows and flank tokens"
```

---

### Task 3: Triton window kernels and `build_windows`

**Files:**
- Create: `python/genvarloader/_gpu/_build.py`
- Modify: `python/genvarloader/_gpu/_kernels.py` (add the window kernels)
- Modify: `python/genvarloader/_dataset/_flat_variants.py` (`_FlatWindow`, `_FlatVariantWindows`, `_FlatVariants`: numpy-only methods raise `TypeError` on tensor data)
- Test: `tests/gpu/test_build_windows.py`

**Interfaces:**
- Consumes: `GpuReference`, `_kernels._decode` (Task 1); `WindowPayload` (Task 2).
- Produces:
  - `build_windows(payload: WindowPayload, gpu_ref: GpuReference) -> _FlatVariantWindows | _FlatVariants`.
  - Every buffer is a torch tensor on `gpu_ref.device`:
    - window `data`;
    - `seq_offsets` / `var_offsets` (from `out_offsets` / `row_offsets`);
    - every ndarray inside each field object;
    - for `kind="variants"`, every ndarray inside `variants_extra`.
  - `flank_tokens` is a `_Flat` with shape `(*outer, None, 2L)`, identical to the CPU shape.
  - Host-to-device copies use pinned host memory plus `non_blocking=True`, skipping pinning when `device.type == "cpu"`.
  - Output sizes come from `out_offsets[name][-1]` on the host, so there is no `.item()` sync.
  - A mismatch between `payload.contig_lengths` and `gpu_ref.contig_lengths` raises `ValueError`.

Kernel algorithm. One program per output variant `i` loops over its span `[o_i, o_{i+1})` in `BLOCK` lanes; `j` is the lane's offset in the span:
- `is_dummy[i]`: write `unknown_token`.
- `ref_window`: write `lut[decode(start-L+j)]`.
- `alt_window`, with `a` = the ALT segment length (1 for an anchored empty deletion):
  - `j < L`: write `ref(start-L+j)`;
  - `L ≤ j < L+a`: write `lut[alt_bytes[alt_off_i + j-L]]`, or `lut[ref(start)]` when anchored;
  - otherwise: write `ref(end + j-L-a)`.
- `flank_tokens`: `j < L` gives `ref(start-L+j)`, else `ref(end+j-L)`.
- `ref` / `alt`: write `lut[bytes[off_i + j]]`.

Here `ref(p) = pad_char` when `p ∉ [0, contig_len)`. Tiling, autotune configs and kernel fusion are the builder's choice.

- [ ] **Step 1: Write the failing tests**

```python
# synthetic oracle: Rust FFI vs build_windows on random arrays over the Task-1 multi-contig FASTA (N runs, IUPAC, edges)
@pytest.mark.parametrize("L", [0, 1, 16, 128])
@pytest.mark.parametrize("ref_mode,alt_mode", [(1,1),(2,1),(1,2),(2,2)])
@pytest.mark.parametrize("unk", [4, 300])
def test_matches_ffi_random(device, ref_fixture, L, ref_mode, alt_mode, unk):
    # ~500 variants: starts in [-5, len+5) incl. contig edges, ilens in {-40..5}, ALT len 0..60 (incl. empty with ilen<0), rows with 0 variants
    cpu = _assemble_variant_buffers_rust(1, v_idxs, row_offsets, alt, alt_off, ref_b, ref_off, False, False, ref_mode, alt_mode, L, lut, v_contigs, starts, ilens, ref.reference, ref.offsets, ord("N"))
    out = build_windows(WindowPayload.from_arrays(...same inputs, gathered...), gpu_ref)
    for name, (data, off) in cpu.items():
        w = getattr(out, name)
        assert w.data.dtype == (torch.uint8 if unk <= 255 else torch.int32)
        np.testing.assert_array_equal(w.data.cpu().numpy(), data)
        np.testing.assert_array_equal(w.seq_offsets.cpu().numpy(), off)
```

The other tests:
- `test_flank_tokens_match_ffi_random`: the same random arrays with mode 0 and `want_flank=True`; the result equals the FFI `flank_tokens`.
- `test_dataset_parity`: on `phased_svar_gvl`, parametrized over ref/alt modes × `dummy_variant ∈ {None, DummyVariant()}` × `unphased_union ∈ {False, True}` × flank 4 and 16. Run the eager CPU path and `pay.to_device(GpuReference.from_reference(reference, device))`. Assert tokens, both offset arrays, every field buffer and `.shape` are equal, and that `isinstance(out.ref_window.data, torch.Tensor)`. Add the same check for flank tokens with `with_seqs("variants")`.
- `test_reference_mismatch_raises`: a payload from the dataset finished with a `GpuReference` from the Task-1 FASTA raises `ValueError`.
- `test_empty_batch`: zero variants and no dummy. Every output has `data.numel() == 0`, and the offsets equal the CPU offsets.
- `test_device_object_numpy_helpers_raise`: `out.ref_window.to_ragged()`, `out.ref_window[0]` and `out.fill_empty_groups(...)` raise `TypeError`, while `out.reshape(...)` / `out.squeeze()` work.

- [ ] **Step 2: Run the tests and check they fail**

Run: `pixi run -e dev test-gpu`
Expected: FAIL (no `build_windows`).

- [ ] **Step 3: Implement the kernels, `build_windows` and `WindowPayload.to_device`, and the `TypeError` guards**

- [ ] **Step 4: Run the tests on the interpreter, then on a real GPU**

Run: `pixi run -e dev test-gpu`, then `for n in 0 1 2 3 4 5 6 7; do flock -n /root/.locks/gpu$n true && break; done; flock /root/.locks/gpu$n env CUDA_VISIBLE_DEVICES=$n GVL_TEST_CUDA=1 pixi run -e dev test-gpu`
Expected: PASS both ways.

- [ ] **Step 5: Commit**

```bash
rtk git add python/genvarloader tests/gpu
rtk git commit -m "feat(gpu): Triton variant-window and flank-token kernels with build_windows"
```

---

### Task 4: Device delivery: direct `ds[...]`, `to_dataloader(device=)`, public exports

**Files:**
- Modify: `python/genvarloader/_dataset/_impl.py`:
  - `Dataset.__getitem__` (:1976): after `_query.getitem`, convert payloads when a device is set;
  - `to_dataloader` (:1865-1958): add `device`.
- Create: `python/genvarloader/_gpu/_loader.py` (`DeviceDataLoader`)
- Modify: `python/genvarloader/_gpu/_reference.py` (process cache `get_gpu_reference`)
- Modify: `python/genvarloader/__init__.py` (export `GpuReference`, `WindowPayload`, `build_windows` lazily through a module `__getattr__`, so importing gvl does not import torch or triton for these)
- Test: `tests/gpu/test_device_delivery.py`; `tests/unit/test_import_hygiene.py`

**Interfaces:**
- Consumes: `build_windows`, `GpuReference` (Tasks 1 and 3); `WindowPayload` (Task 2).
- Produces:
  - `get_gpu_reference(ref: Reference, device) -> GpuReference`, cached per process on `(id(ref.reference), str(torch.device(device)))`.
  - `Dataset.to_dataloader(..., device: str | torch.device | None = None)`:
    - the effective device is `device`, else `window_opt.device` (variant-windows), else `flank_device` (variants);
    - workers get a dataset copy with `build="deferred"` / `flank_build="deferred"` and the device cleared;
    - it returns `DeviceDataLoader(loader, gpu_ref)`.
  - `DeviceDataLoader`:
    - `__iter__` yields each batch with every `WindowPayload` replaced by `payload.to_device(gpu_ref)`. Payloads may sit at the top level or inside a top-level tuple, list or dict.
    - `__len__` delegates to the wrapped loader; `__getattr__` forwards everything else.

- [ ] **Step 1: Write the failing tests**

- `test_direct_getitem_device`: `ds.with_seqs("variant-windows", VarWindowOpt(..., device=device))[:, :]` returns tensors on `device`, equal to the eager CPU path.
- `test_dataloader_device_workers`: `to_dataloader(batch_size=2, num_workers=2, device=device)`. Every batch is device-backed and equals the eager CPU batch for the same indices (`shuffle=False`). The workers ran with `build="deferred"`: record it in a `transform` that asserts `isinstance(x, gvl.WindowPayload)` and returns it unchanged.
- `test_dataloader_device_flank_tokens`: the same with `with_seqs("variants")` and `flank_device`.
- `test_device_in_worker_raises`: a plain `td.DataLoader` over a torch dataset wrapping `ds[...]` with `device` set, `num_workers=1`, raises `RuntimeError` mentioning `build="deferred"`.
- `test_buffered_modes_raise`: `mode="buffered"` and `mode="double_buffered"` with a device raise `NotImplementedError`.
- `test_gpu_reference_cached`: two `get_gpu_reference(ref, device)` calls return the same object.
- `test_import_hygiene` (unit; runs in a subprocess): after `import genvarloader`, `"triton" not in sys.modules`. If torch is imported, `torch.cuda.is_initialized()` is False.

- [ ] **Step 2: Run the tests and check they fail**

Run: `pixi run -e dev test-gpu && pixi run -e dev pytest tests/unit/test_import_hygiene.py -q`
Expected: FAIL.

- [ ] **Step 3: Implement**

The `__getitem__` device path raises `RuntimeError` when `torch.utils.data.get_worker_info() is not None`.

- [ ] **Step 4: Run the tests and check they pass, plus the full tree**

Run: `pixi run -e dev test-gpu && pixi run -e dev pytest tests -q && pixi run -e dev ruff check python/ tests/ && pixi run -e dev typecheck`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
rtk git add python/genvarloader tests
rtk git commit -m "feat(gpu): device delivery via Dataset indexing and to_dataloader(device=)"
```

---

### Task 5: Docs and skill

**Files:**
- Modify: `docs/source/api.md` (autodoc entries for `GpuReference`, `WindowPayload`, `build_windows`)
- Modify: `docs/source/dataset.md` (new "GPU variant windows" section: the two-step flow, the `to_dataloader(device=)` example, the custom-DataLoader example with `build="deferred"` and `payload.to_device(gpu_ref)`, and the v1 restrictions)
- Modify: `docs/source/faq.md` (an entry on why `device=` raises inside workers and what to use instead)
- Modify: `README.md` (one features line plus `pip install genvarloader[gpu]`)
- Modify: `skills/genvarloader/SKILL.md` (VarWindowOpt `build`/`device`, `with_settings` `flank_build`/`flank_device`, the new symbols, a common-gotchas entry for the v1 raises, and the pointer table)

- [ ] **Step 1: Write the docs**

Every example must be runnable as written against the Task 4 API.

- [ ] **Step 2: Verify**

Run: `pixi run -e dev python -c "import re,genvarloader as g; api=open('docs/source/api.md').read(); print('MISSING:', [n for n in g.__all__ if n not in api] or 'none')"` and `pixi run -e dev python scripts/docstring_style.py --check python/genvarloader`
Expected: `MISSING: none`; the docstring check is clean.

- [ ] **Step 3: Commit**

```bash
rtk git add docs README.md skills
rtk git commit -m "docs(gpu): GPU variant windows, WindowPayload, GpuReference"
```

---

### Task 6: Benchmark on a pod GPU

**Files:**
- Create: `experiments/bench_gpu_windows/bench.py`, `run.sh`, `README.md`, `results.csv`

**Interfaces:**
- Consumes: the public API from Tasks 1-4; the 1kg chr21/22 fixture (`pixi run -e dev gen-1kg`) for a real hg38 reference and variants.

- [ ] **Step 1: Write `bench.py`**

Build time:
- Payload already on the device, timed with `torch.cuda.Event`s after a warm-up.
- Compare against the Rust FFI `assemble_variant_buffers` on the same inputs.
- Grid: `n_var ∈ {350, 4096, 16384}` × `L ∈ {16, 128}`, `ref=alt="window"`, positions sampled from the real chr21/22 variants.

End-to-end:
- `ds[...]` eager plus copying the tokens `.to(device)`, against `ds[...]` deferred plus `payload.to_device`.
- Batch sizes that give about 350 and about 4096 variants.

Other measurements: record `GpuReference.nbytes`, and the hg38 full-genome pack time if `/workspace` has an hg38 FASTA (otherwise chr21/22 scaled).

Write `results.csv` with columns `config,n_var,L,cpu_ms,gpu_ms,speedup`.

- [ ] **Step 2: Run under the GPU lock**

Run: `for n in 0 1 2 3 4 5 6 7; do flock -n /root/.locks/gpu$n true && break; done; flock /root/.locks/gpu$n env CUDA_VISIBLE_DEVICES=$n bash experiments/bench_gpu_windows/run.sh`
Expected: `results.csv` populated. The run verifies byte parity on every config before timing it.

- [ ] **Step 3: Write `README.md`**

Report the results against the spec targets: build ≥ 10×, a net end-to-end gain at every size, a reference ≤ 0.8 GB for hg38. Report misses honestly. Note the pod load.

- [ ] **Step 4: Commit**

```bash
rtk git add experiments/bench_gpu_windows
rtk git commit -m "perf(gpu): benchmark GPU variant windows vs CPU"
```
