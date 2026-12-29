# Alternative Splicing Haplotypes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development with superpowers:dispatching-parallel-agents (Wave 1: Tasks 1–2 in parallel; Wave 2: Tasks 3–6 in parallel; Wave 3: Task 7) to implement this plan task-by-task. Use `Gemini Neon (Medium)` as orchestrator/reviewer and `Gemini Helium (Medium)` as implementer. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable GenVarLoader `Dataset` and `RefDataset` to reconstruct alternatively spliced haplotype sequences (dominant `k=1` or top-$k$ weighted `SplicedIsoforms`) from any major or custom splicing predictor (`GeneRegSpliceModel`, `SpliceAI2`, `OpenSpliceAI`, `Pangolin`, `MaxEntScan`, `.svar3` INFO/FORMAT fields, VCF/TSV/Parquet/Zarr, or custom Python protocols).

**Architecture:** Normalize all predictors at the adapter boundary into one immutable `SpliceMetadata` header and three typed primitives (`SiteSignals`, `JunctionEdges`, `VariantDeltas`). Lift reference GTF exon boundaries forward into haplotype coordinates via a backend-uniform piecewise-linear `(start, ilen)` lifter, then decode top-$k$ spliced isoforms with a Numba-accelerated reference-anchored k-best Viterbi splice-graph DP.

**Tech Stack:** Python 3.11+, NumPy, Numba, Polars, `seqpro.rag.Ragged`, `genoray` (`SparseVar3`), `pixi` (`pixi run -e dev`), `pytest`, `ruff`, `pyrefly`. Optional lazy-imported adapter deps: `torch`, `spliceai2`, `openspliceai`, `pangolin`, `maxentpy`, `gr_oracle`, `zarr`.

**Spec:** [docs/superpowers/specs/2026-12-29-alt-splicing-haplotypes-design.md](../specs/2026-12-29-alt-splicing-haplotypes-design.md)

## Global Constraints

- **Zero heavy imports at `import genvarloader`:** `torch`, `spliceai2`, `openspliceai`, `pangolin`, `maxentpy`, `gr_oracle`, and `zarr` must be strictly lazy-imported inside adapter modules/methods; missing optional deps raise an actionable `ImportError`.
- **No behavior-changing environment variables:** all model, condition, anchor, threshold, and decoder choices are explicit arguments or dataclass fields.
- **No Rust FFI changes in v1:** coordinate lifting and `.svar3` splicing reads are pure Python/Numba over existing `svar3_variants_flat` and haplotype reconstructors.
- **No custom `.gvlsplice` binary container format in v1:** deferred per user decision; use standard Parquet/Zarr/VCF/TSV/`.svar3`.
- **Strict typing & formatting:** every task must pass `pixi run -e dev ruff check python/ tests/`, `pixi run -e dev ruff format --check python/ tests/`, and `pixi run -e dev typecheck` (`pyrefly`).
- **Canonical IR invariants:** 0-based half-open coordinates, forward `+` genomic orientation (or 5′→3′ haplotype-local `[0, L_tx)`), canonical `SiteAnchor.EXONIC_BOUNDARY` (converted once at adapter ingest), `ALT - REF` delta sign, raw unmasked scores, ordered `conditions: tuple[str, ...]`.
- **Pre-commit hooks:** `prek` is installed; commit each task cleanly by path.

## Review Focus

1. **Minus-strand transcript with indels + `INTRONIC_BOUNDARY` predictor (`SpliceAI2`):** anchor conversion on `-` strand must not silently shift donor/acceptor by 1–2 bp — pinned in Tasks 1, 2, and 4.
2. **Deletion completely removing a canonical reference exon boundary:** `lift_ref_to_hap` must return `-1` for deleted boundaries so `ViterbiDecoder` skips the exon or activates a cryptic site without out-of-bounds slicing — pinned in Tasks 2 and 3.
3. **Single-exon / zero-intron transcript or fewer than `k` valid paths:** `ViterbiDecoder` must emit the unspliced transcript cleanly with finite softmax weights (zero weight for unused slots when fewer than `k` paths exist, never `NaN`) — pinned in Task 3.
4. **`N` / lowercase / IUPAC bases in haplotype sequences:** `MaxEntScanPredictor` must return `NaN` (never call `sys.exit()` or raise `KeyError`), and neural one-hot encoders must emit all-zeros for non-`ACGT` — pinned in Tasks 4 and 5.
5. **Narrow BED row near contig start/end (`tx_start < context_flank`) on SVAR1/2:** reference-FASTA flank padding must N-pad past `[0, contig_len)` and emit a one-time `UserWarning` without `IndexError` — pinned in Task 7.

## Parallel Execution Plan

- **Wave 1 (parallel):** Task 1 (Core IR & Protocols) ∥ Task 2 (Coordinate Lifter & `AltSpliceMap`)
- **Wave 2 (parallel, after Wave 1):** Task 3 (`ViterbiDecoder`) ∥ Task 4 (Neural Adapters) ∥ Task 5 (MaxEntScan & File/Tabular Adapters) ∥ Task 6 (`Svar3SpliceSource` & `predict_splicing`)
- **Wave 3 (serial, after Wave 2):** Task 7 (`Dataset` / `RefDataset` Integration, Lazy Exports, Docs & Skill)

## File Structure

- `python/genvarloader/_splicing/__init__.py` — public re-exports for `genvarloader.splicing` (lazy adapter imports)
- `python/genvarloader/_splicing/_ir.py` — `SiteAnchor`, `ScoreScale`, `SpliceMetadata`, `SiteSignals`, `JunctionEdges`, `VariantDeltas`, `SplicePrediction`, `SplicedIsoforms`, `normalize_site_positions`
- `python/genvarloader/_splicing/_protocols.py` — `SplicePredictor`, `SplicePredictionSource`, `SpliceDecoder`
- `python/genvarloader/_splicing/_coords.py` — Numba `lift_ref_to_hap`, `AltSpliceMap` (1-to-many GTF→locus mapping)
- `python/genvarloader/_splicing/_decoder.py` — `ViterbiDecoder` + Numba k-best Viterbi DP kernel
- `python/genvarloader/_splicing/adapters/__init__.py` — lazy adapter exports
- `python/genvarloader/_splicing/adapters/_neural.py` — `GeneRegSplicePredictor`, `SpliceAI2Predictor`, `OpenSpliceAIPredictor`, `PangolinPredictor`
- `python/genvarloader/_splicing/adapters/_maxent.py` — `MaxEntScanPredictor`
- `python/genvarloader/_splicing/adapters/_tabular.py` — `from_vcf`, `from_spliceai2_tsv`, `from_table`, `from_zarr`
- `python/genvarloader/_splicing/adapters/_svar3.py` — `Svar3SpliceSource`
- `python/genvarloader/_splicing/_materialize.py` — `predict_splicing` offline batch helper
- Modify: `python/genvarloader/_dataset/_impl.py`, `python/genvarloader/_dataset/_query.py`, `python/genvarloader/_dataset/_reference.py`, `python/genvarloader/__init__.py`, `skills/genvarloader/SKILL.md`

---

### Task 1: Core IR, Anchor Normalization & Protocols

**Files:**
- Create: `python/genvarloader/_splicing/_ir.py`
- Create: `python/genvarloader/_splicing/_protocols.py`
- Create: `python/genvarloader/_splicing/__init__.py`
- Test: `tests/unit/splicing/test_ir.py`

**Interfaces:**
- Consumes: `seqpro.rag.Ragged`, `polars`, `numpy`
- Produces:
  - `SiteAnchor(Enum)`: `EXONIC_BOUNDARY`, `INTRONIC_BOUNDARY`
  - `ScoreScale(Enum)`: `PROBABILITY`, `LOGIT`, `LOG2_ODDS`, `LOGIT_PSI`, `USAGE`
  - `SpliceMetadata(model_id: str, score_scale: ScoreScale, conditions: tuple[str, ...] = ("agnostic",), coord_space: Literal["haplotype", "genomic"] = "haplotype", site_anchor: SiteAnchor = SiteAnchor.EXONIC_BOUNDARY, assembly: str | None = None, annotation_version: str | None = None)`
  - `SiteSignals(donor, acceptor, splice_any, donor_usage, acceptor_usage, intron_retention, positions=None)`
  - `JunctionEdges(intron_starts: NDArray[np.int32], intron_ends: NDArray[np.int32], scores: NDArray[np.float32])`
  - `VariantDeltas(table: pl.DataFrame)` (validates required columns: `chrom`, `pos`, `ref`, `alt`, `strand`, `condition`, `event_type`, `delta_score`, `delta_pos`)
  - `SplicePrediction(metadata: SpliceMetadata, sites: SiteSignals | None = None, junctions: JunctionEdges | None = None, deltas: VariantDeltas | None = None)`
  - `SplicedIsoforms(seqs: Ragged[np.bytes_], weights: NDArray[np.float32], exon_starts: Ragged[np.int32], exon_ends: Ragged[np.int32])`
  - `normalize_site_positions(positions: NDArray[np.int32], *, is_donor: bool, source_anchor: SiteAnchor, strand: int = 1) -> NDArray[np.int32]`
  - Protocols: `SplicePredictor`, `SplicePredictionSource`, `SpliceDecoder`

- [ ] **Step 1: Write failing unit tests for IR validation, anchor normalization (including `-` strand), and protocols**

Create `tests/unit/splicing/test_ir.py` asserting:
- `SplicePrediction(metadata)` with all three primitives `None` raises `ValueError`.
- `SpliceMetadata` with empty `conditions=()` raises `ValueError`.
- `SiteSignals` with all signal arrays `None` raises `ValueError`; mismatched `C` vs `len(metadata.conditions)` raises `ValueError`.
- `JunctionEdges` with `intron_ends <= intron_starts` raises `ValueError`.
- `VariantDeltas` rejects missing required columns and rejects invalid `event_type` values.
- `normalize_site_positions` converts `INTRONIC_BOUNDARY` → `EXONIC_BOUNDARY`:
  - `strand=+1`: donor `d_intronic -> d_intronic - 1`, acceptor `a_intronic -> a_intronic + 1`.
  - `strand=-1` (genomic `+` coords): donor `d_intronic -> d_intronic + 1`, acceptor `a_intronic -> a_intronic - 1`.
  - `EXONIC_BOUNDARY` is a no-op on both strands.
- `isinstance(dummy, SplicePredictor)` and `isinstance(dummy, SplicePredictionSource)` work as `@runtime_checkable` protocols.

- [ ] **Step 2: Run test to verify it fails**

Run: `pixi run -e dev pytest tests/unit/splicing/test_ir.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'genvarloader._splicing'`)

- [ ] **Step 3: Implement `_ir.py`, `_protocols.py`, and initial `__init__.py`**

Implement the dataclasses, enums, `__post_init__` invariants, `normalize_site_positions`, and `@runtime_checkable` protocols matching the exact signatures above and Spec §§4.1–4.2. Keep zero optional-dependency imports.

- [ ] **Step 4: Run tests, ruff, and pyrefly**

Run: `pixi run -e dev pytest tests/unit/splicing/test_ir.py -v && pixi run -e dev ruff check python/genvarloader/_splicing tests/unit/splicing && pixi run -e dev typecheck`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add python/genvarloader/_splicing/_ir.py python/genvarloader/_splicing/_protocols.py python/genvarloader/_splicing/__init__.py tests/unit/splicing/test_ir.py
git commit -m "feat(splicing): add canonical IR primitives, anchor normalization, and protocols"
```

---

### Task 2: Coordinate Lifter & `AltSpliceMap`

**Files:**
- Create: `python/genvarloader/_splicing/_coords.py`
- Test: `tests/unit/splicing/test_coords.py`

**Interfaces:**
- Consumes: `polars`, `numpy`, `numba`, `hirola.HashTable`, `seqpro.rag.Ragged`, `genvarloader._dataset._indexing.s2i`
- Produces:
  - `lift_ref_to_hap(ref_positions: NDArray[np.int32], var_starts: NDArray[np.int32], var_ilens: NDArray[np.int32], tx_start: int, tx_end: int, *, reverse: bool = False) -> NDArray[np.int32]` — Numba-accelerated piecewise-linear lifter; returns 0-based haplotype-local indices relative to `[tx_start, tx_end)` (flipped to `hap_len - 1 - pos` when `reverse=True`), or `-1` when a reference position is deleted or outside `[tx_start, tx_end)`.
  - `AltSpliceMap` frozen dataclass with:
    - `from_gtf_bed(gtf_bed: pl.DataFrame, region_bed: pl.DataFrame, *, transcript_col: str = "transcript_id", exon_order_col: str = "exon_number", region_id_col: str | None = None) -> AltSpliceMap`
    - `n_transcripts: int`, `transcript_ids: NDArray[np.str_]`, `tx_to_region: NDArray[np.intp]` (1-to-many mapping from each transcript to its containing row in `region_bed`), `tx_spans: NDArray[np.int32]` `(n_tx, 2)` `[tx_start, tx_end)`, `tx_strands: NDArray[np.int8]`, `ref_exon_starts: Ragged[np.int32]`, `ref_exon_ends: Ragged[np.int32]`
    - `subset_to(rows: StrIdx | None) -> AltSpliceMap`, `to_full() -> AltSpliceMap`, `parse_rows(rows: Idx | StrIdx) -> tuple[NDArray[np.intp], tuple[int, ...] | None, bool]`

- [ ] **Step 1: Write failing unit tests for `lift_ref_to_hap` and `AltSpliceMap`**

Create `tests/unit/splicing/test_coords.py` asserting:
- SNP at `pos` leaves all coordinates unchanged.
- Insertion (`ilen > 0`) shifts downstream positions by `+ilen`, keeps anchor base mapped to first ALT base.
- Deletion (`ilen < 0`) spanning a reference exon boundary maps the deleted position(s) strictly to **`-1`** (Review Focus #2) and shifts downstream positions by `ilen`.
- Complex `delins` (adjacent/overlapping normalized indel calls) and multiple *in cis* indels produce exact hand-verified coordinates.
- `reverse=True` (minus-strand transcript with indels) maps genomic positions cleanly into 5′→3′ reversed haplotype coordinates (Review Focus #1).
- `AltSpliceMap.from_gtf_bed` maps two transcripts inside one gene-locus BED row (`n_transcripts == 2`, both pointing to `region_idx == 0`), orders exons by `exon_number`, and raises `ValueError` if a transcript is not contained in any region row.
- `subset_to` by transcript name and integer slice preserves `tx_to_region` and `ref_exon_starts/ends`.

- [ ] **Step 2: Run test to verify it fails**

Run: `pixi run -e dev pytest tests/unit/splicing/test_coords.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `lift_ref_to_hap` (Numba `@nb.njit`) and `AltSpliceMap` in `_splicing/_coords.py`**

Compute haplotype length `hap_len = (tx_end - tx_start) + sum(ilens_in_tx)` and walk sorted active `(var_starts, var_ilens)` in one $O(V + Q)$ pass to lift sorted or unsorted `ref_positions`. Implement `AltSpliceMap.from_gtf_bed` using Polars group-by + interval containment join (or explicit `region_id_col` join).

- [ ] **Step 4: Run tests, ruff, and pyrefly**

Run: `pixi run -e dev pytest tests/unit/splicing/test_coords.py -v && pixi run -e dev ruff check python/genvarloader/_splicing tests/unit/splicing && pixi run -e dev typecheck`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add python/genvarloader/_splicing/_coords.py tests/unit/splicing/test_coords.py
git commit -m "feat(splicing): add Numba ref-to-hap coordinate lifter and AltSpliceMap"
```

---

### Task 3: Reference-Anchored Top-$k$ Splice-Graph Decoder (`ViterbiDecoder`)

**Files:**
- Create: `python/genvarloader/_splicing/_decoder.py`
- Test: `tests/unit/splicing/test_decoder.py`

**Interfaces:**
- Consumes: Task 1 (`SiteSignals`, `JunctionEdges`, `VariantDeltas`, `SplicePrediction`, `SplicedIsoforms`, `ScoreScale`, `SpliceDecoder`), Task 2 (`lift_ref_to_hap`)
- Produces:
  - `ViterbiDecoder` frozen dataclass implementing `SpliceDecoder`:
    - Parameters: `anchor_to_reference: bool = True`, `ref_anchor_bonus: float = 0.0`, `site_threshold: float = 0.05`, `delta_threshold: float = 0.1`, `ref_site_prior: float = 0.95`, `min_intron_len: int = 20`, `max_intron_len: int = 500_000`, `pass_score: float = 0.0`, `ir_weight: float = 1.0`, `temperature: float = 1.0`, `delta_combine: Literal["logit_sum", "prob_sum", "max_abs"] = "logit_sum"`, `log2_odds_offset: float = 4.0`, `log2_odds_temp: float = 2.0`, `exon_psi_weight: float = 1.0`
    - Method: `decode(hap_seq: bytes, ref_exon_starts: NDArray[np.int32], ref_exon_ends: NDArray[np.int32], prediction: SplicePrediction, *, top_k: int = 1, condition_idx: int = 0) -> tuple[list[bytes], NDArray[np.float32], list[NDArray[np.int32]], list[NDArray[np.int32]]]`
    - Low-level Numba kernel: `_viterbi_topk_dp(edge_scores: NDArray[np.float32], pass_scores: NDArray[np.float32], k: int) -> tuple[NDArray[np.float32], NDArray[np.int32], NDArray[np.int32]]`

- [ ] **Step 1: Write failing unit tests for `ViterbiDecoder`**

Create `tests/unit/splicing/test_decoder.py` asserting:
- **SpliceAI2 DP parity:** `_viterbi_topk_dp` on random `(M, M)` junction score matrices with `pass_score=0.0` produces bit-identical exon/intron masks to Illumina's reference `decode_topk_tx` for `k=1` and `k=3`.
- **Canonical 4-event goldens** on a 3-exon synthetic haplotype sequence:
  1. Canonical splicing (2 introns excised → exact spliced bytes).
  2. Exon skipping (middle exon acceptor disrupted → intron skips exon 2).
  3. Cryptic 5′/3′ SS activation (canonical donor lost + cryptic donor 15 bp downstream gained → shifted exon boundary).
  4. Intron retention (high `SiteSignals.intron_retention` / low junction score → intron retained in output sequence).
  5. Pseudoexon inclusion (strong cryptic acceptor + donor inside intron → extra exon spliced in).
- **Hybrid `JunctionEdges` + `SiteSignals.intron_retention`:** IR modulates pass edges without overriding junction edge scores.
- **Multi-variant *in cis* `VariantDeltas`:** two weak deltas on the same site combine via `logit_sum`, `prob_sum`, and `max_abs` as configured; `exon_psi` delta shifts exon skipping vs inclusion.
- **`ScoreScale.LOG2_ODDS` (`MaxEntScan`) & `Pangolin` `splice_any`:** logistic calibration scores 9-mer/23-mer log2-odds; `splice_any` disambiguates donor (`GT`/`GC`) vs acceptor (`AG`) from `hap_seq`.
- **Edge cases (Review Focus #2 & #3):** deleted reference boundary (`-1` in lifted exon starts/ends) cleanly triggers skipping/cryptic rescue; single-exon / zero-intron transcript with `top_k=3` returns full unspliced sequence at rank 0 with weight `1.0` and zero-weight padding (no `NaN`).

- [ ] **Step 2: Run test to verify it fails**

Run: `pixi run -e dev pytest tests/unit/splicing/test_decoder.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `_viterbi_topk_dp` (Numba `@nb.njit`) and `ViterbiDecoder` in `_splicing/_decoder.py`**

Implement the $O(M^2 k)$ k-best Viterbi DP kernel, graph construction for junction-native/hybrid/site-only/delta-only modes, softmax path weighting (ignoring `-inf` unused ranks so weights stay finite and sum to 1.0), and exon interval extraction + byte slicing.

- [ ] **Step 4: Run tests, ruff, and pyrefly**

Run: `pixi run -e dev pytest tests/unit/splicing/test_decoder.py -v && pixi run -e dev ruff check python/genvarloader/_splicing tests/unit/splicing && pixi run -e dev typecheck`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add python/genvarloader/_splicing/_decoder.py tests/unit/splicing/test_decoder.py
git commit -m "feat(splicing): implement Numba reference-anchored top-k ViterbiDecoder"
```

---

### Task 4: Neural Sequence-Native Predictor Adapters (`GeneReg`, `SpliceAI2`, `OpenSpliceAI`, `Pangolin`)

**Files:**
- Create: `python/genvarloader/_splicing/adapters/__init__.py`
- Create: `python/genvarloader/_splicing/adapters/_neural.py`
- Test: `tests/unit/splicing/test_neural_adapters.py`

**Interfaces:**
- Consumes: Task 1 (`SplicePredictor`, `SpliceMetadata`, `SiteSignals`, `JunctionEdges`, `SplicePrediction`, `SiteAnchor`, `ScoreScale`, `normalize_site_positions`)
- Produces:
  - `GeneRegSplicePredictor(model, *, rbp_expression=None, protocol_id=0, nmd_state_id=0, context_flank=None, device="cpu", batch_size=4, use_dag_marginals=False)` — consumes `gr_oracle.splice_torch.SpliceModelOutput` (`site_logits` `(B, 5, L)` → sense donor/acceptor, `donor_ssu`, `acceptor_ssu`, `boundary_efficiency`, `pair_logits`/`dag_mu_intron` over `donor_pos`/`acceptor_pos` filtered by `valid_pair_mask`).
  - `SpliceAI2Predictor(models, *, assembly="GRCh38", site_prob_cutoff=0.01, device="cpu", batch_size=2)` + `@classmethod from_checkpoints(checkpoint_dirs, *, assembly="GRCh38", device="cpu", ...)` — `context_flank=65_536`, 14-channel one-hot, averages `forward_1d` & `forward_2d`, converts `INTRONIC_BOUNDARY` → `EXONIC_BOUNDARY` (`d - 1`, `a + 1`), emits both `SiteSignals` and `JunctionEdges`.
  - `OpenSpliceAIPredictor(models, *, context_flank=5_000, device="cpu", batch_size=8)` — channels-first `(B, 3, L)` `[neither, acc, don]`, direct tensor inference (no BED offset quirk).
  - `PangolinPredictor(models, *, context_flank=5_000, device="cpu", batch_size=8)` — 4 conditions `("heart", "liver", "brain", "testis")`, emits unmasked `SiteSignals(splice_any=..., donor_usage=..., acceptor_usage=...)`, zero shared-buffer mutation.

- [ ] **Step 1: Write failing unit tests with lightweight mock models (CPU-only, no weights required)**

Create `tests/unit/splicing/test_neural_adapters.py` asserting:
- Importing `genvarloader._splicing.adapters._neural` does **not** import `torch` (`"torch" not in sys.modules` in a subprocess check).
- `GeneRegSplicePredictor` with a mock callable returning a mock `SpliceModelOutput` emits both `SiteSignals` (donor/acceptor/SSU/IR) and `JunctionEdges` (filtered by `valid_pair_mask`, 0-based `[intron_start, intron_end)`).
- `SpliceAI2Predictor` with a mock 1D+2D model trims `context_flank`, converts `INTRONIC_BOUNDARY` → `EXONIC_BOUNDARY` cleanly on `+` and `-` sense sequences (Review Focus #1), and pads `L` to multiple of 16 then trims back to `L_tx`.
- `OpenSpliceAIPredictor` extracts channel 2 (`donor`) and channel 1 (`acceptor`) with `ScoreScale.PROBABILITY`.
- `PangolinPredictor` preserves all 4 tissue conditions unmasked and returns independent arrays across sequential calls (no shared-buffer leak).
- All 4 one-hot encoders map lowercase `acgt` cleanly and emit all-zeros for `N`/IUPAC bases (Review Focus #4).

- [ ] **Step 2: Run test to verify it fails**

Run: `pixi run -e dev pytest tests/unit/splicing/test_neural_adapters.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `_splicing/adapters/_neural.py` and `adapters/__init__.py`**

Keep all `torch` / `spliceai2` / `gr_oracle` imports strictly inside methods. Enforce `len(predict(seqs, strands)) == len(seqs)` and trim `context_flank` to `[0, L_tx)`.

- [ ] **Step 4: Run tests, ruff, and pyrefly**

Run: `pixi run -e dev pytest tests/unit/splicing/test_neural_adapters.py -v && pixi run -e dev ruff check python/genvarloader/_splicing tests/unit/splicing && pixi run -e dev typecheck`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add python/genvarloader/_splicing/adapters/__init__.py python/genvarloader/_splicing/adapters/_neural.py tests/unit/splicing/test_neural_adapters.py
git commit -m "feat(splicing): add GeneReg, SpliceAI2, OpenSpliceAI, and Pangolin adapters"
```

---

### Task 5: Lightweight (`MaxEntScan`) & Tabular/File Adapters (`from_vcf`, `from_spliceai2_tsv`, `from_table`, `from_zarr`)

**Files:**
- Create: `python/genvarloader/_splicing/adapters/_maxent.py`
- Create: `python/genvarloader/_splicing/adapters/_tabular.py`
- Modify: `python/genvarloader/_splicing/adapters/__init__.py`
- Test: `tests/unit/splicing/test_maxent_and_tabular.py`

**Interfaces:**
- Consumes: Task 1 (`SplicePredictor`, `SplicePredictionSource`, `SpliceMetadata`, `SiteSignals`, `JunctionEdges`, `VariantDeltas`, `SplicePrediction`, `SiteAnchor`, `ScoreScale`, `normalize_site_positions`)
- Produces:
  - `MaxEntScanPredictor(*, score5_fn=None, score3_fn=None, min_score=None, canonical_dinucleotides_only=True)` — CPU sliding-window 9-mer/23-mer scorer (`context_flank=20`); lazy-imports `maxentpy.maxent_fast` (falling back to `maxentpy.maxent`); guards `N`/IUPAC → `NaN` so `maxentpy` never calls `sys.exit()`.
  - `from_vcf(path: str | Path, *, format: Literal["spliceai", "openspliceai", "pangolin"] = "openspliceai") -> SplicePredictionSource` (`is_sample_agnostic=True`, 1-based → 0-based, `ALT - REF` sign, unmasked).
  - `from_spliceai2_tsv(path: str | Path) -> SplicePredictionSource` (parses 260-column `.spliceai2` TSV into `VariantDeltas` covering top-10 site + junction gain/loss).
  - `from_table(table: pl.DataFrame | pl.LazyFrame | str | Path, *, kind: Literal["sites", "junctions", "deltas"], metadata: SpliceMetadata, columns: Mapping[str, str] | None = None, one_based: bool = False) -> SplicePredictionSource` (custom tabular format adapter).
  - `from_zarr(path: str | Path) -> SplicePredictionSource` (lazy `zarr` import, reads standard Zarr group with `metadata` attrs).

- [ ] **Step 1: Write failing unit tests for `MaxEntScanPredictor` and all 4 file/tabular loaders**

Create `tests/unit/splicing/test_maxent_and_tabular.py` asserting:
- `MaxEntScanPredictor` with injected mock `score5_fn`/`score3_fn` scores canonical `GT`/`AG` sites at exact `EXONIC_BOUNDARY` positions, handles lowercase bases, and returns `NaN` on windows containing `N` or IUPAC `R`/`Y` without crashing (Review Focus #4).
- `from_vcf` parses synthetic SpliceAI, OpenSpliceAI, and Pangolin VCF `INFO` records into 0-based `VariantDeltas` with `ALT - REF` sign (`*_loss` negative, `*_gain` positive).
- `from_spliceai2_tsv` parses a fixture `.spliceai2` TSV row with site + junction top-$k$ columns into normalized 0-based `VariantDeltas`.
- `from_table` renames custom columns via `columns={...}`, converts `INTRONIC_BOUNDARY` → `EXONIC_BOUNDARY` and 1-based → 0-based when specified, and raises `ValueError` on missing required columns.
- `from_zarr` reads a synthetic Zarr store (skipped cleanly if `zarr` isn't installed, or tested via `pytest.importorskip("zarr")`).

- [ ] **Step 2: Run test to verify it fails**

Run: `pixi run -e dev pytest tests/unit/splicing/test_maxent_and_tabular.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `_maxent.py` and `_tabular.py` and re-export in `adapters/__init__.py`**

Keep `maxentpy` and `zarr` strictly lazy-imported. Normalize all coordinates and signs at load time.

- [ ] **Step 4: Run tests, ruff, and pyrefly**

Run: `pixi run -e dev pytest tests/unit/splicing/test_maxent_and_tabular.py -v && pixi run -e dev ruff check python/genvarloader/_splicing tests/unit/splicing && pixi run -e dev typecheck`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add python/genvarloader/_splicing/adapters/_maxent.py python/genvarloader/_splicing/adapters/_tabular.py python/genvarloader/_splicing/adapters/__init__.py tests/unit/splicing/test_maxent_and_tabular.py
git commit -m "feat(splicing): add MaxEntScan and VCF/TSV/table/Zarr splice adapters"
```

---

### Task 6: `.svar3` Splice Source (`Svar3SpliceSource`) & Offline Batch Materializer (`predict_splicing`)

**Files:**
- Create: `python/genvarloader/_splicing/adapters/_svar3.py`
- Create: `python/genvarloader/_splicing/_materialize.py`
- Modify: `python/genvarloader/_splicing/adapters/__init__.py`
- Test: `tests/unit/splicing/test_svar3_source.py`

**Interfaces:**
- Consumes: Task 1 (`SplicePredictionSource`, `SplicePredictor`, `SpliceMetadata`, `VariantDeltas`, `SplicePrediction`, `SiteAnchor`, `ScoreScale`), `genoray.SparseVar3`, `genvarloader._dataset._svar3_haps`
- Produces:
  - `Svar3SpliceSource(store: str | Path | SparseVar3, *, preset: Literal["openspliceai", "spliceai", "spliceai2", "pangolin"] | None = None, field_map: Mapping[str, str] | None = None, conditions: tuple[str, ...] | None = None, site_anchor: SiteAnchor = SiteAnchor.EXONIC_BOUNDARY)`
    - `@classmethod from_dataset(ds: Dataset, *, preset=..., field_map=..., ...) -> Svar3SpliceSource` (reuses `ds`'s open `SparseVar3` store; raises `ValueError` if `ds` is not `.svar3`-backed).
    - `is_sample_agnostic = False` (returns per-haplotype `VariantDeltas` for each `(region, sample, ploid)` using `store`'s INFO + FORMAT fields directly).
  - `predict_splicing(ds: Dataset, predictor: SplicePredictor, out_path: str | Path, *, format: Literal["parquet", "zarr"] = "parquet", batch_size: int = 32, conditions: Sequence[str] | None = None) -> Path`

- [ ] **Step 1: Write failing unit tests for `Svar3SpliceSource` and `predict_splicing`**

Create `tests/unit/splicing/test_svar3_source.py` asserting:
- Build a real mini `.svar3` store (via `genoray.SparseVar3.from_vcf` on a temp VCF with numeric `INFO/DS_DG`, `INFO/DP_DG`, `INFO/DS_DL`, `INFO/DP_DL`, `INFO/DS_AG`, `INFO/DP_AG`, `INFO/DS_AL`, `INFO/DP_AL` AND a custom `FORMAT/HAP_DG` field).
- `Svar3SpliceSource(svar3_path, preset="openspliceai").fetch(...)` returns per-haplotype `VariantDeltas` containing **only** the variants actually carried by each `(sample, ploid)`, with `ALT - REF` signs (`*_loss` negative, `*_gain` positive).
- `Svar3SpliceSource(svar3_path, field_map={"ds_dg": "FORMAT/HAP_DG", "dp_dg": "INFO/DP_DG"})` reads per-haplotype FORMAT scores accurately.
- Missing required fields in the `.svar3` store raise a clear `ValueError` listing `store.available_fields`.
- `predict_splicing(ds, mock_predictor, tmp_path / "preds.parquet", format="parquet")` writes a standard Parquet file readable back via `from_table(...)`.

- [ ] **Step 2: Run test to verify it fails**

Run: `pixi run -e dev pytest tests/unit/splicing/test_svar3_source.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `_splicing/adapters/_svar3.py` and `_splicing/_materialize.py`**

Use `SparseVar3` decode over queried regions/samples to extract active `(start, ilen)` calls + mapped INFO/FORMAT fields into per-haplotype `VariantDeltas`. Implement `predict_splicing` iterating over unspliced `Dataset` batches and writing Parquet (or Zarr when `format="zarr"`).

- [ ] **Step 4: Run tests, ruff, and pyrefly**

Run: `pixi run -e dev pytest tests/unit/splicing/test_svar3_source.py -v && pixi run -e dev ruff check python/genvarloader/_splicing tests/unit/splicing && pixi run -e dev typecheck`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add python/genvarloader/_splicing/adapters/_svar3.py python/genvarloader/_splicing/_materialize.py python/genvarloader/_splicing/adapters/__init__.py tests/unit/splicing/test_svar3_source.py
git commit -m "feat(splicing): add Svar3SpliceSource and predict_splicing batch materializer"
```

---

### Task 7: `Dataset` & `RefDataset` Integration, Lazy Exports, Docs & Skill Update

**Files:**
- Modify: `python/genvarloader/_dataset/_impl.py`
- Modify: `python/genvarloader/_dataset/_query.py`
- Modify: `python/genvarloader/_dataset/_reference.py`
- Modify: `python/genvarloader/_splicing/__init__.py`
- Modify: `python/genvarloader/__init__.py`
- Modify: `skills/genvarloader/SKILL.md`
- Create: `tests/dataset/test_alt_splicing.py`

**Interfaces:**
- Consumes: Tasks 1–6 (full `_splicing` package)
- Produces:
  - `Dataset.with_alt_splicing(gtf_bed: str | Path | pl.DataFrame | None, predictions: SplicePredictor | SplicePredictionSource | str | Path | None = None, *, condition: str | Sequence[str] | None = None, top_k: int = 1, decoder: SpliceDecoder | None = None, transcript_col: str = "transcript_id", exon_order_col: str = "exon_number", region_id_col: str | None = None) -> Self`
  - `RefDataset.with_alt_splicing(...) -> Self` (same signature for reference-only prediction testing)
  - Lazy top-level exports in `genvarloader/__init__.py`: `splicing` namespace + `SplicedIsoforms`, `ViterbiDecoder`, `Svar3SpliceSource`
  - Updated `skills/genvarloader/SKILL.md` documenting `with_alt_splicing` and `genvarloader.splicing`

- [ ] **Step 1: Write failing integration tests for `Dataset.with_alt_splicing` and `RefDataset.with_alt_splicing`**

Create `tests/dataset/test_alt_splicing.py` asserting:
- End-to-end on a real synthetic GVL dataset (both `.svar` and `.svar3`) + `RefDataset`:
  - `top_k=1` returns `Ragged[S1]` of shape `(n_tx, n_samples, ploidy, ~length)` (and `FlatRagged` when `with_output_format("flat")`).
  - `top_k=3` returns `SplicedIsoforms` with `.seqs`, `.weights`, `.exon_starts`, `.exon_ends`.
  - Multi-condition prediction (`condition=["heart", "brain"]`) returns the condition axis cleanly; single `condition="brain"` slices to 1 condition.
  - Indel-bearing haplotype (deletion removing canonical donor) + `SplicePredictor` produces the exact alternatively spliced mRNA sequence on both `+` and `-` strand (`rc_neg=True`).
  - Narrow BED row with `tx_start < context_flank` on SVAR1 pads from `ds.reference` with `N` past contig 0 and emits a one-time `UserWarning` (Review Focus #5).
  - `with_alt_splicing(None)` restores the unspliced view.
  - `subset_to(transcript_ids)` works on alt-spliced `Dataset`.
  - Order-independent `ValueError` guards when combined with: static `splice_info`, `with_tracks(...)`, `with_len(<int>)`, `jitter > 0`, `deterministic=False`, `HapOpt(device=...)`/`HapOpt(deferred=True)`, `to_dataloader(mode="double_buffered")`.
  - `import genvarloader` in a fresh Python subprocess does not import `torch`, `spliceai2`, `maxentpy`, or `zarr`.

- [ ] **Step 2: Run test to verify it fails**

Run: `pixi run -e dev pytest tests/dataset/test_alt_splicing.py -v`
Expected: FAIL (`AttributeError: 'RaggedDataset' object has no attribute 'with_alt_splicing'`)

- [ ] **Step 3: Wire `with_alt_splicing` into `Dataset`, `RefDataset`, `_query.py`, `__init__.py`, and `skills/genvarloader/SKILL.md`**

- Add `_alt_splice: _AltSpliceState | None = None` to `Dataset` and `RefDataset`.
- Auto-dispatch `Path`/`str` passed to `predictions=` by extension (`.svar3` → `Svar3SpliceSource`, `.vcf`/`.vcf.gz`/`.bcf` → `from_vcf`, `.spliceai2` → `from_spliceai2_tsv`, `.zarr` → `from_zarr`).
- Enforce order-independent compatibility guards in `with_alt_splicing`, `with_seqs`, `with_tracks`, `with_len`, `with_settings`, and `to_dataloader`.
- In `_query.py`, implement `_getitem_alt_spliced`: fetch unspliced locus haplotypes (with flank expansion on SVAR3 or ref-FASTA flank padding + one-time warning on SVAR1/2) and active `(var_starts, var_ilens)`, run `predictor.predict` or `source.fetch` (intersecting `VariantDeltas` per haplotype when `is_sample_agnostic=True`), lift ref exons via `lift_ref_to_hap`, decode via `ViterbiDecoder`, and wrap into `Ragged`/`FlatRagged` (`top_k=1`) or `SplicedIsoforms` (`top_k > 1`).
- Update `skills/genvarloader/SKILL.md` with the new public API per `CLAUDE.md`.

- [ ] **Step 4: Run full test suite, ruff, and pyrefly**

Run: `pixi run -e dev pytest tests/unit/splicing tests/dataset/test_alt_splicing.py -v && pixi run -e dev ruff check python/ tests/ && pixi run -e dev ruff format --check python/ tests/ && pixi run -e dev typecheck`
Expected: PASS

- [ ] **Step 5: Run full repo fast test suite & commit**

Run: `pixi run -e dev test`
Expected: PASS (zero regressions)

```bash
git add python/genvarloader/_dataset/_impl.py python/genvarloader/_dataset/_query.py python/genvarloader/_dataset/_reference.py python/genvarloader/_splicing/__init__.py python/genvarloader/__init__.py skills/genvarloader/SKILL.md tests/dataset/test_alt_splicing.py
git commit -m "feat(splicing): wire Dataset.with_alt_splicing and RefDataset.with_alt_splicing"
```
