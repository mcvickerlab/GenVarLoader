# GPU Protein Translation (L3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Translate DNA held in device tensors into protein on the GPU, identical to `seqpro.AA.translate`; then wire it to spliced GPU haplotypes via `with_settings(hap_translate=True)`.

**Architecture:** A Triton kernel maps each codon to an amino acid through a 64-entry standard-table LUT. A public `gvl.translate_on_device` wraps it for flat ragged device tensors. Task 2 connects it to L2's device haplotype result and is blocked until L2 lands.

**Tech Stack:** Python, torch ≥2, triton ≥3 (optional `gpu` extra), seqpro 0.23 (oracle only).

**Spec:** `docs/superpowers/specs/2026-12-06-svar3-gpu-haplotypes-design.md` (section L3 and "Decisions").

## Global Constraints

- Branch `feat/gpu-protein`, its own stack. Task 1 is based on `feat/svar3-dataset`; it is rebased onto `feat/gpu-haplotypes` before Task 2.
- Importing `genvarloader` never imports torch/triton; new GPU symbols are lazy exports (`_LAZY_GPU` in `python/genvarloader/__init__.py:46`) and call `_require_gpu_extra` (`_gpu/_deps.py`).
- Byte-identical to `seqpro.AA.translate(..., unknown="X")` on the same DNA trimmed to a multiple of 3. Standard table only: `seqpro.alphabets.canonical_codons_to_aas` (64 entries, stops `*` for TAA/TAG/TGA).
- Partial codons: translate `floor(len/3)` codons; drop the trailing 1–2 bases (user decision).
- Any codon containing a byte outside `ACGTacgt` → `X`. Case-insensitive.
- `truncate_stop=True` cuts each row after its first `*`, inclusive (seqpro semantics).
- Google docstrings; `pixi run -e dev ruff check python/ tests/`, `pixi run -e dev typecheck` clean.
- GPU runs only under a held lock: `for n in 0 1 2 3 4 5 6 7; do flock -n /root/.locks/gpu$n true && break; done; flock /root/.locks/gpu$n env CUDA_VISIBLE_DEVICES=$n GVL_TEST_CUDA=1 pixi run -e dev pytest tests/gpu -q`.
- Public API changes update `docs/source/api.md` (in sync with `__all__`), `skills/genvarloader/SKILL.md`, and the GPU docs section added by #436 (`grep -rn GpuReference docs/source`).

## Review Focus

1. Rows shorter than 3 bases (0, 1, 2) → empty protein row, offsets still monotone.
2. A batch of zero rows → empty outputs with `aa_offsets == [0]`, no kernel launch error.
3. Lowercase and IUPAC bytes (`acgt`, `N`, `R`, `-`) → lowercase translates like uppercase; any other byte makes that codon `X`.
4. A row whose first stop is its very first codon, and a row with no stop, under `truncate_stop=True`.
5. Rows longer than the kernel's block (e.g. 10,000 bp) and many short rows in one batch → correct row boundaries (no codon straddles rows).

---

### Task 1: `translate_on_device` kernel and public function

**Files:**
- Create: `python/genvarloader/_gpu/_translate.py`
- Modify: `python/genvarloader/__init__.py` (`_LAZY_GPU`, `__all__`), `python/genvarloader/_gpu/__init__.py` if it re-exports
- Modify: `docs/source/api.md`, `skills/genvarloader/SKILL.md`, GPU docs section
- Test: `tests/gpu/test_translate.py`

**Interfaces:**
- Produces: `translate_on_device(seqs: torch.Tensor, offsets: torch.Tensor, *, truncate_stop: bool = False) -> tuple[torch.Tensor, torch.Tensor]` — `seqs` is 1-D `uint8` on any device, `offsets` 1-D `int64` of length `n_rows + 1`; returns `(aa, aa_offsets)` with `aa` 1-D `uint8` (ASCII amino acids) and `aa_offsets` 1-D `int64` of length `n_rows + 1`, on the input's device. Exported as `gvl.translate_on_device`.
- Produces: `_codon_lut(device) -> torch.Tensor` — `uint8[64]`, index `16*b0 + 4*b1 + b2` with A=0, C=1, G=2, T=3, built from `canonical_codons_to_aas`.

- [ ] **Step 1: Write the failing tests** in `tests/gpu/test_translate.py` (use the `device` fixture from `tests/gpu/conftest.py`)

```python
def _oracle(rows: list[bytes], truncate_stop: bool) -> list[bytes]:
    import seqpro as sp
    from seqpro.rag import Ragged
    trimmed = [r[: len(r) - len(r) % 3] for r in rows]
    # seqpro.AA.translate on a Ragged S1 batch, unknown="X", truncate_stop as given
    ...  # build Ragged from trimmed, translate, return list of bytes per row

def test_translate_matches_seqpro_random(device): ...
    # 500 rows, lengths 0..40 (all residues mod 3), alphabet b"ACGTacgtNR-",
    # seeded; assert per-row bytes == _oracle(rows, False)

def test_translate_truncate_stop(device): ...
    # rows: [b"ATGTAAATG", b"TAGCCC", b"ATGCCC", b"", b"AT"]
    # expect [b"M*", b"*", b"MP", b"", b""]

def test_translate_short_and_empty_rows(device): ...
    # lengths 0,1,2 -> empty; zero-row batch -> aa.numel()==0, aa_offsets.tolist()==[0]

def test_translate_long_row_boundaries(device): ...
    # one 10_000 bp row + 1000 rows of length 7; equals oracle

def test_codon_lut_standard_table():
    # lut[16*3+4*0+0] == ord("*")  (TAA); lut[0] == ord("K") (AAA); lut[16*0+4*3+2] == ord("M") (ATG)
```

- [ ] **Step 2: Run to verify they fail**

Run: `pixi run -e dev pytest tests/gpu/test_translate.py -q`
Expected: FAIL (ImportError: `translate_on_device`).

- [ ] **Step 3: Implement `_gpu/_translate.py`**

Output offsets are `aa_offsets = cumsum(lengths // 3)` computed on device. The kernel decodes each codon's three bytes (uppercase via `b & 0xDF` for letters), maps ACGT→0..3, any other byte → `X`, else `lut[16*b0+4*b1+b2]`. Grid and block shape are yours, but no codon may cross a row boundary. For `truncate_stop`: find each row's first `*` on device (e.g. `scatter_reduce` with `amin` over star positions), compute new lengths, compact into a fresh buffer. The one host sync needed to size that buffer is allowed. Import torch/triton lazily inside functions, after `_require_gpu_extra()`.

- [ ] **Step 4: Run tests under the interpreter and on a real GPU (lock held)**

Run: `pixi run -e dev pytest tests/gpu/test_translate.py -q`, then the locked GPU command from Global Constraints.
Expected: all PASS in both.

- [ ] **Step 5: Docs, exports, hygiene**

Add `translate_on_device` to `_LAZY_GPU` and `__all__`. Add an autodoc entry to `api.md`, a short section in the GPU docs and SKILL.md (partial codons are floored; standard table only; device tensors in and out). Run the `api.md` check from CLAUDE.md, `pixi run -e dev pytest tests/unit/test_import_hygiene.py tests/unit/test_gpu_extra.py -q`, ruff, and typecheck.
Expected: `MISSING: none`; all pass.

- [ ] **Step 6: Commit**

```bash
git add python/genvarloader/_gpu/_translate.py python/genvarloader/__init__.py tests/gpu/test_translate.py docs/source skills/genvarloader/SKILL.md
git commit -m "feat(gpu): translate DNA to protein on device"
```

### Task 2: `with_settings(hap_translate=True)` (blocked on L2)

Starts only after `feat/gpu-haplotypes` lands its device haplotype result. Rebase `feat/gpu-protein` onto it first. The exact interfaces are filled in from L2's plan at that time.

**Requirements (from the spec):**
- `ds.with_settings(hap_translate=True)` is valid only on spliced SVAR3 datasets on the device path. Otherwise it raises `ValueError`, naming the missing splice map or device.
- The device result per transcript is protein (`aa`, `aa_offsets`), produced by running `translate_on_device` on the spliced device haplotypes.
- Parity: for each (transcript, haplotype), the protein equals `seqpro.AA.translate` of L1's CPU spliced haplotype trimmed to a multiple of 3.
- Docs: SKILL.md, the GPU docs section and the `with_settings` docstring.
