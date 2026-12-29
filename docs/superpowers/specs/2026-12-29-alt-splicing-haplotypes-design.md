# Alternative Splicing Predictions for Spliced Haplotype Sequences

**Date:** 2026-12-29
**Status:** Draft (pending approval)
**Research basis:** [Alternative splicing predictor catalog](../../../reports/Alternative%20splicing%20predictor%20catalog.md)

---

## 1. Intent & Why

GenVarLoader's existing splicing path (`splice_info` in `_dataset/_splice.py`) is **sample-agnostic**: every sample and haplotype receives the exact same reference GTF exon boundaries, with personal variants substituted inside those fixed intervals. It cannot represent **variant-induced or condition-specific alternative splicing** — exon skipping, cryptic 5′/3′ splice-site activation, intron retention, or pseudoexon inclusion — where the spliced exon coordinates themselves vary per `(transcript, sample, ploid[, condition])`.

This feature lets users attach alternative splicing predictions from any major or custom predictor (`GeneRegSpliceModel` from `~/gene-reg`, `SpliceAI2`, `OpenSpliceAI`, `Pangolin`, `MaxEntScan`, precomputed VCF/TSV/Parquet/Zarr tables, or `.svar3` INFO/FORMAT fields) to a `Dataset` so that GenVarLoader reconstructs **alternatively spliced haplotype sequences** (single dominant isoform or top-$k$ weighted isoforms) in exact haplotype coordinates.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Unified 3-primitive IR** (`SiteSignals`, `JunctionEdges`, `VariantDeltas`) behind a shared `SpliceMetadata` header that eliminates cross-tool coordinate, anchor, strand, sign, and masking bugs at the adapter boundary.
2. **Haplotype-native inference** as the primary paradigm for sequence-callable models, preserving exact indel/delins offsets and *in cis* multi-variant epistasis without lossy projection back onto reference coordinates.
3. **Reference-anchored top-$k$ splice-graph decoder** (`ViterbiDecoder`) that uniformly handles exon skipping, cryptic donors/acceptors, intron retention, and pseudoexon inclusion, generalizing SpliceAI2's `decode_topk_tx` and `~/gene-reg`'s Semi-CRF DAG.
4. **First-class v1 adapters:**
   - Sequence-native (lazy optional deps): `GeneRegSplicePredictor`, `SpliceAI2Predictor`, `OpenSpliceAIPredictor`, `PangolinPredictor`, `MaxEntScanPredictor`.
   - Precomputed & cohort-scale: `Svar3SpliceSource` (`.svar3` INFO/FORMAT fields with zero-join read path), `from_table` (custom Polars/Parquet/Arrow/TSV column mapping), `from_vcf` (SpliceAI / OpenSpliceAI / Pangolin), `from_spliceai2_tsv` (260-column `.spliceai2`), and `from_zarr`.
   - Custom Python protocols: `SplicePredictor` (on-the-fly sequence callable) and `SplicePredictionSource` (arbitrary backing store).
5. **Drop-in ergonomics for `top_k=1`:** returns `Ragged[S1]` (or `FlatRagged` in flat mode) matching existing spliced haplotype output shape; `top_k > 1` returns a typed `SplicedIsoforms` container carrying sequences, weights, and haplotype-coordinate exon intervals.

### Non-Goals (explicitly deferred)
- **Custom `.gvlsplice` on-disk binary container format:** deferred until real-world profiling clarifies bottlenecks and warrants a dedicated file format spec. V1 uses standard Parquet/Zarr/VCF/TSV/`.svar3` directly.
- **Bundling or auto-downloading gated model weights** (e.g., `illumina-ai/SpliceAI2` non-commercial HF repo). Users pass local checkpoint paths or pre-instantiated model objects.
- **Haplotype-realigned tracks on alt-spliced haplotypes** and **GPU Triton splice-graph decoding** (`HapOpt(device=...)` with alt splicing): raise a clear `ValueError` in v1; follow-ups once CPU/Numba parity is proven.
- **`StreamingDataset` and `PairDataset` integration** for alt splicing: raise `ValueError` in v1; core `Dataset` (and `RefDataset` for reference-only prediction testing) comes first.

### Anti-Goals
- **No heavy imports at `import genvarloader`:** `torch`, `spliceai2`, `maxentpy`, `gr_oracle`, `zarr`, etc. must be strictly lazy-imported inside adapter modules/methods.
- **No behavior-changing environment variables:** all model/decoder/condition/anchor/masking choices are explicit arguments or dataclass fields.
- **No silent coordinate/sign coercion:** every adapter must declare its `SiteAnchor`, `coord_system`, and `score_scale` explicitly in `SpliceMetadata`; missing/ambiguous metadata raises `ValueError` rather than guessing.
- **No mutating shared buffers or post-argmax masking** (explicitly avoiding the upstream `SpliceAI` and `Pangolin` CLI bugs).

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **A. VCF delta-only + rule-based exon editor** (like `SAI-10k-calc`) | Parse VCF `DS_*/DP_*` tags and apply hard-coded event rules (skip/partial/pseudo/IR) to a GTF exon table. | Cannot represent junction-native models (`SpliceAI2`, `GeneRegSpliceModel`), fails on `delins` and multi-variant *in cis* epistasis, blind to combined events (e.g. skip + IR). | **Rejected** as primary architecture (supported only as a fallback `VariantDeltas` adapter). |
| **B. Flat per-base track only** (treat splice scores as GVL `BigWigs` tracks) | Store per-base donor/acceptor arrays as tracks and threshold them on read. | Cannot represent 2D junction edges (`SpliceAI2`, `GeneRegSpliceModel`, `AlphaGenome`), cannot represent multi-allelic variant deltas or `.svar3` INFO/FORMAT fields without dense genome-wide materialization. | **Rejected** — loses junction structure and blows up storage for sparse predictors. |
| **C. 3-primitive IR + haplotype-native inference + reference-anchored top-$k$ splice-graph DP** | Normalize all models into `SiteSignals`, `JunctionEdges`, and/or `VariantDeltas` under one `SpliceMetadata` header; run sequence models on haplotypes directly; decode via unified k-best Viterbi DAG. | Slightly more up-front abstraction (3 small dataclasses + 1 DP decoder), but cleanly unifies every predictor class from `MaxEntScan` to `SpliceAI2` and `GeneRegSpliceModel`, handles indels/epistasis natively, and supports `.svar3`/Parquet/Zarr/custom sources. | **Selected.** |

---

## 4. Architecture & Contracts

All new modules live under `python/genvarloader/_splicing/` (re-exported via a lazy `genvarloader.splicing` namespace and select top-level symbols in `genvarloader/__init__.py` matching `_LAZY_GPU`).

### 4.1 Canonical Intermediate Representation (`_splicing/_ir.py`)

#### Invariants (enforced at adapter boundary)
1. **Coordinates:** `0-based`, half-open `[start, end)`, forward (`+`) genomic strand when in genomic coordinates, or `0-based` 5′→3′ haplotype-local index when in haplotype coordinates (`coord_space: Literal["haplotype", "genomic"]`).
2. **Site Anchor (`SiteAnchor` enum):**
   - `EXONIC_BOUNDARY` (**canonical internal anchor**): donor index = **last exonic base** before the intron (`seq[d+1:d+3] == "GT"` on sense strand); acceptor index = **first exonic base** after the intron (`seq[a-2:a] == "AG"` on sense strand). Matches `SpliceAI` and `OpenSpliceAI` training labels.
   - `INTRONIC_BOUNDARY`: donor index = **first intronic base** (`G` of `GT`); acceptor index = **last intronic base** (`G` of `AG`). Matches `SpliceAI2` (`decode_topk_tx` excises `[d : a + 1]`) and `0-based` intron intervals `[intron_start, intron_end)` where `d_intronic = intron_start` and `a_intronic = intron_end - 1`.
   - Adapters convert `INTRONIC_BOUNDARY` → `EXONIC_BOUNDARY` **once at ingest** (`d_canon = d_intronic - 1`, `a_canon = a_intronic + 1` in 5′→3′ transcript order; mirrored on `-` genomic strand).
3. **Delta sign:** strictly `ALT - REF` (positive = gain, negative = loss). Raw `ref_score` and `alt_score` are preserved whenever available.
4. **Masking:** adapters store **raw unmasked** scores; canonical-site masking is only ever an explicit, pure query-time option.
5. **Conditions:** ordered `conditions: tuple[str, ...]` (e.g. `("agnostic",)` for tissue-agnostic models, `("heart", "liver", "brain", "testis")` for Pangolin). Never collapsed at ingest.

#### Metadata & Primitives
```python
class SiteAnchor(Enum):
    EXONIC_BOUNDARY = "exonic_boundary"     # canonical internal form
    INTRONIC_BOUNDARY = "intronic_boundary" # converted on ingest

class ScoreScale(Enum):
    PROBABILITY = "probability"   # [0, 1]
    LOGIT = "logit"               # (-inf, +inf), sigmoid -> prob
    LOG2_ODDS = "log2_odds"       # MaxEntScan bits
    LOGIT_PSI = "logit_psi"       # MMSplice / MTSplice
    USAGE = "usage"               # SSU [0, 1]

@dataclass(frozen=True, slots=True)
class SpliceMetadata:
    model_id: str
    score_scale: ScoreScale
    conditions: tuple[str, ...] = ("agnostic",)
    coord_space: Literal["haplotype", "genomic"] = "haplotype"
    site_anchor: SiteAnchor = SiteAnchor.EXONIC_BOUNDARY
    assembly: str | None = None
    annotation_version: str | None = None
```

Three typed primitives (all pure NumPy arrays / Polars DataFrames, zero torch tensors in IR):
1. **`SiteSignals`** (dense per-base or sparse per-site):
   - `donor: NDArray[np.float32] | None` — shape `(C, L)` (dense) or `(C, S)` with `positions: NDArray[np.int32]` (sparse), where `C = len(conditions)`.
   - `acceptor: NDArray[np.float32] | None` — same shape.
   - `splice_any: NDArray[np.float32] | None` — for models like `Pangolin` that collapse donor/acceptor into a single `P(splice)` channel (disambiguated during decoding via local dinucleotide/motif or lifted reference site class).
   - `donor_usage: NDArray[np.float32] | None`, `acceptor_usage: NDArray[np.float32] | None` — SSU channels (e.g. `GeneRegSpliceModel`, `Pangolin` usage, `SpliceTransformer`).
   - `intron_retention: NDArray[np.float32] | None` — boundary efficiency / IR signal (e.g. `GeneRegSpliceModel.boundary_efficiency`).
2. **`JunctionEdges`** (sparse directed donor→acceptor intron spans):
   - `intron_starts: NDArray[np.int32]` — 0-based inclusive first intronic base (5′→3′ in haplotype space, or genomic `+` start).
   - `intron_ends: NDArray[np.int32]` — 0-based exclusive (base after last intronic base).
   - `scores: NDArray[np.float32]` — shape `(C, E)` (log-odds, logits, or probabilities per `metadata.score_scale`).
3. **`VariantDeltas`** (per-variant or per-call delta records):
   - Polars DataFrame (or columnar arrays) with normalized columns: `chrom`, `pos` (0-based), `ref`, `alt`, `strand`, `condition`, `event_type` (`donor_gain` | `donor_loss` | `acceptor_gain` | `acceptor_loss` | `jxn_gain` | `jxn_loss` | `exon_psi`), `delta_score` (`ALT - REF`), `delta_pos` (signed 0-based offset from variant `pos`, or `donor_pos`/`acceptor_pos` for `jxn_*`), optional `ref_score`, `alt_score`, `sample`, `ploid`.

A **`SplicePrediction`** bundles `metadata: SpliceMetadata` with at least one non-`None` primitive (`sites`, `junctions`, `deltas`) — validated in `__post_init__` so an empty prediction is unrepresentable.

---

### 4.2 Unified Protocols (`_splicing/_protocols.py`)

```python
@runtime_checkable
class SplicePredictor(Protocol):
    """Sequence-native predictor operating on unspliced haplotype sequences.

    Input ``seqs`` is a flat batch of ``N = B * S * P`` haplotypes in
    ``(region, sample, ploid)`` C-order, each already including
    ``context_flank`` bp on both sides of the scored transcript span.
    Returns ``list[SplicePrediction]`` of length ``N`` (1-to-1) whose
    haplotype-local coordinates are indexed relative to the inner scored
    transcript span ``[0, L_tx)`` (adapter trims ``context_flank``).
    """
    @property
    def metadata(self) -> SpliceMetadata: ...
    @property
    def context_flank(self) -> int: ...  # required bp on each side of the scored locus

    def predict(
        self,
        seqs: Sequence[bytes] | Ragged[np.bytes_],
        strands: NDArray[np.int8],  # +1 / -1 (seqs are already 5'->3' if rc_neg=True)
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]: ...

@runtime_checkable
class SplicePredictionSource(Protocol):
    """Precomputed or custom prediction provider keyed by queried (region, sample, ploid).

    When ``is_sample_agnostic`` is ``True`` (e.g. site-level VCF/TSV/table
    sources), ``fetch`` returns ``list[SplicePrediction]`` of length ``B``
    (one per region) and ``Dataset`` intersects ``VariantDeltas`` against each
    haplotype's active variant calls. When ``False`` (e.g. ``Svar3SpliceSource``
    with FORMAT fields, or per-haplotype Zarr), ``fetch`` returns length
    ``N = B * S * P`` in ``(region, sample, ploid)`` C-order.
    """
    @property
    def metadata(self) -> SpliceMetadata: ...
    @property
    def is_sample_agnostic(self) -> bool: ...

    def fetch(
        self,
        regions: NDArray[np.int32],       # (B, 4): contig_idx, start, end, strand
        contig_names: Sequence[str],
        samples: Sequence[str],
        ploidy: int,
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]: ...
```

Both `SplicePredictor` and `SplicePredictionSource` are accepted by `Dataset.with_alt_splicing(..., predictions=...)`.

---

### 4.3 Built-in Adapters (`_splicing/adapters/`)

All model adapters use lazy imports and raise an actionable `ImportError` if their optional package is missing.

| Adapter | Input / Backing | Emitted Primitives | Key Normalization Details |
|---|---|---|---|
| **`GeneRegSplicePredictor`** | `gr_oracle.splice_torch.GeneRegSpliceModel` instance (or checkpoint path + config + optional `rbp_expression`/`protocol_id`/`nmd_state_id`) | `SiteSignals` (`site_logits` → donor/acceptor, `donor_ssu`, `acceptor_ssu`, `boundary_efficiency`) + `JunctionEdges` (`pair_logits` or `dag_mu_intron` over `donor_pos`/`acceptor_pos` filtered by `valid_pair_mask`) | Consumes `SpliceModelOutput` natively; maps 5-class `(None, D+, A+, D-, A-)` to sense-strand donor/acceptor channels; respects `context_len` / `scored_len`. |
| **`SpliceAI2Predictor`** | Local checkpoint dirs (`SpliceAI2.load_from_checkpoint`, ensemble averaged), `assembly="GRCh38"` | `SiteSignals` (`forward_1d` → donor ch 0, acceptor ch 1) + `JunctionEdges` (`out_tx = out_ss[d] + forward_2d + out_ss[a]` over candidate `out_2d_idxs`) | `context_flank = 65_536` (`L + 131_072`, `L % 16 == 0`); converts `INTRONIC_BOUNDARY` → `EXONIC_BOUNDARY` (`d - 1`, `a + 1`); never auto-downloads gated HF weights. |
| **`OpenSpliceAIPredictor`** | `openspliceai` / local 5-model `.pt` weights | `SiteSignals` (`donor`, `acceptor`, `ScoreScale.PROBABILITY`) | `context_flank = 5_000`; channels-first `(B, 3, L)` `[neither, acc, don]`; direct tensor inference avoids `predict.py` BED `DONOR_WINDOW` 1-bp quirk. |
| **`PangolinPredictor`** | `pangolin` / local 4-tissue × 3-fold `.v2` weights | `SiteSignals` (`splice_any`, `donor_usage`/`acceptor_usage` via shared `usage`, 4 conditions: `heart, liver, brain, testis`) | `context_flank = 5_000`; raw unmasked outputs; never mutates shared strand arrays across genes. |
| **`MaxEntScanPredictor`** | `maxentpy` (prefers Cython `maxent_fast`, falls back to `maxent`) | `SiteSignals` (`donor` over 9-mers, `acceptor` over 23-mers, `ScoreScale.LOG2_ODDS`, sparse or dense above motif cutoff) | Pure CPU sliding window on haplotype sequence; guards `N`/IUPAC bases → `NaN` so `maxentpy` never calls `sys.exit()`. |
| **`Svar3SpliceSource`** | `.svar3` path, `SparseVar3`, or `from_dataset(...)` (reuses the open `Svar3Store` via `svar3_variants_flat` alongside haplotype reconstruction; no Rust FFI changes in v1) | `VariantDeltas` (and `JunctionEdges` if junction fields present) | `.svar3` stores numeric/bool INFO & FORMAT fields only. Presets map flattened numeric field names: `"openspliceai"`/`"spliceai"` → `DS_{AG,AL,DG,DL}` + `DP_{AG,AL,DG,DL}`; `"spliceai2"` → `{donor,acceptor,jxn}_{gain,loss}_{delta_score,ref_score,alt_score,dist|donor_dist|acceptor_dist}_{0..k}` (auto-discovered from `store.available_fields`); `"pangolin"` → `PANGOLIN_{tissue}_{GAIN,LOSS,GAIN_POS,LOSS_POS}` (or tissue-agnostic `PANGOLIN_{GAIN,LOSS,GAIN_POS,LOSS_POS}`). Arbitrary `field_map: Mapping[str, str]` supported for custom INFO/FORMAT layouts. |
| **`from_vcf`** | Indexed VCF/BCF (`SpliceAI`, `OpenSpliceAI`, `Pangolin` INFO tags) | `VariantDeltas` | Parses pipe-delimited INFO records; normalizes 1-based POS → 0-based; enforces `ALT - REF` sign; preserves raw scores when present. |
| **`from_spliceai2_tsv`** | `.spliceai2` 260-column TSV (or Parquet conversion) | `VariantDeltas` (site + junction `gain`/`loss` top-10) | Normalizes 1-based `pos` → 0-based; preserves `ref_score`, `alt_score`, `dist`, `donor_dist`, `acceptor_dist`. |
| **`from_table`** | Polars DataFrame / LazyFrame / Parquet / Arrow / TSV + `columns={...}` + `SpliceMetadata` | `SiteSignals` (sparse), `JunctionEdges`, or `VariantDeltas` | Custom tabular adapter — validates required columns and explicit `SpliceMetadata` (`site_anchor`, `coord_system`, `score_scale`). |
| **`from_zarr`** | Standard Zarr group with `(region, sample, ploid, condition, channel, pos)` arrays + attrs | `SiteSignals` | Lazy chunked reads via optional `zarr` dependency. |

**Offline batch helper:** `gvl.splicing.predict_splicing(ds, predictor, out_path, *, format="parquet"|"zarr", batch_size=32, conditions=None)` runs any `SplicePredictor` over an unspliced `Dataset` and writes standard Parquet (for `JunctionEdges` / sparse `SiteSignals`) or Zarr (for dense `SiteSignals`) so training dataloaders run with zero on-the-fly model inference.

---

### 4.4 Reference-Anchored Top-$k$ Splice-Graph Decoder (`_splicing/_decoder.py`)

```python
@dataclass(frozen=True, slots=True)
class SplicedIsoforms:
    seqs: Ragged[np.bytes_]        # shape (..., k, ~seq_len)
    weights: NDArray[np.float32]   # shape (..., k), softmax-normalized path scores
    exon_starts: Ragged[np.int32]  # shape (..., k, ~n_exons), 0-based haplotype-local starts
    exon_ends: Ragged[np.int32]    # shape (..., k, ~n_exons), 0-based haplotype-local ends
```

#### Locus-to-Transcript Mapping, Flanks & Coordinate Lifting (Design Calls)
1. **1-to-many locus-to-transcript mapping:** `gtf_bed` rows are grouped by `transcript_id` (ordered by `exon_number`) to form transcript spans `[tx_start, tx_end)` and matched to `Dataset.regions` by `chrom` + interval containment (`region_start <= tx_start` and `tx_end <= region_end`, or explicit `region_id` column). One gene-locus BED row may contain multiple transcripts; `ds.shape[0]` becomes `n_transcripts` (matching existing `SpliceMap` semantics).
2. **`context_flank` ownership:** When a `SplicePredictor` requires `context_flank > 0`:
   - If the containing BED row already covers `[tx_start - context_flank, tx_end + context_flank)`, the flanked haplotype is sliced directly.
   - If narrower: on **SVAR3**, GenVarLoader expands the query window to `[tx_start - context_flank, tx_end + context_flank)`; on **SVAR1/SVAR2/VCF/PGEN**, GenVarLoader pads the missing outer flank from `ds.reference` (and emits a one-time `UserWarning` that variants outside the written BED row are not included in the padded flank).
   - Adapters trim `context_flank` so all emitted haplotype-space coordinates and `SplicedIsoforms.exon_starts`/`exon_ends` are **0-based relative to the inner `[tx_start, tx_end)` haplotype span**, with DAG start = `0` and DAG end = `L_tx`.
3. **Backend-uniform coordinate lifting (pure Python/Numba, no Rust FFI changes):** Every haplotype's active `(start, ilen)` variant calls define an exact piecewise-linear reference-to-haplotype coordinate map (`lift_ref_to_hap(ref_pos, var_starts, var_ilens, tx_start, rc_neg)`). This works identically across SVAR1, SVAR2, SVAR3, VCF, and PGEN without requiring `AnnotatedHaps` or new Rust FFI entry points. Deleted reference boundaries are flagged as disrupted/absent rather than distorting haplotype predictions backward onto the reference.

#### Unified Splice-Graph DP (`ViterbiDecoder`)
Implemented in Numba (`@nb.njit`, parallel over batch elements) for microsecond-scale per-haplotype decoding:
1. **Candidate nodes:** sorted haplotype-local positions $p_0 < p_1 < \dots < p_{M-1}$ formed by the union of:
   - Lifted reference donor and acceptor boundaries (when `anchor_to_reference=True`, default),
   - `JunctionEdges` endpoints (when present),
   - Predicted donor/acceptor peaks in `SiteSignals` exceeding `site_threshold` (default `0.05` probability or calibrated equivalent),
   - Cryptic positions introduced by `VariantDeltas` (`var_hap_pos + delta_pos`) exceeding `delta_threshold` (default `0.1`).
2. **Candidate intron edges $(i \to j)$** with valid intron length `min_intron_len <= intron_len <= max_intron_len` (defaults `20 .. 500_000` bp):
   - **Junction-native & hybrid mode** (when `JunctionEdges` is present, e.g. `SpliceAI2`, `GeneRegSpliceModel`): intron edge weight = junction logit/log-prob directly (+ optional reference-anchor bonus $\lambda_{\text{ref}}$ for annotated junctions); if `SiteSignals.intron_retention` is also present, it modulates the pass (unspliced) edges.
   - **Site-only mode** (when only `SiteSignals` is present, e.g. `OpenSpliceAI`, `Pangolin`, `MaxEntScan`): intron edge weight = $\log p_{\text{donor}}(i) + \log p_{\text{acceptor}}(j) + \text{len\_prior}(j - i)$. For `ScoreScale.LOG2_ODDS` (`MaxEntScan`), raw bit scores are mapped to probabilities via configurable logistic calibration `sigmoid((score - offset) / temp)` (defaults `offset=4.0, temp=2.0`). For `Pangolin`'s collapsed `splice_any`, donor vs acceptor role is disambiguated via lifted reference site class and canonical `GT`/`GC` vs `AG` dinucleotides on the haplotype sequence.
   - **Delta-only mode** (when only `VariantDeltas` is present, e.g. VCF / `.svar3`): initialize reference exon boundaries at `ref_site_prior` (default `0.95`, or `ref_score` if provided). Multiple *in cis* deltas hitting the same site combine via configurable `delta_combine: Literal["logit_sum", "prob_sum", "max_abs"] = "logit_sum"` (logit-space additive when `ref_score`/`alt_score` are present, else clamped probability sum). Exon-level `event_type="exon_psi"` (`MMSplice`/`MTSplice`) applies a bonus/penalty to the flanking exon-inclusion intron edges relative to the exon-skipping edge `(prev_donor -> next_acceptor)`.
3. **Pass edges (unspliced / intron retention):** adjacent nodes $(m \to m+1)$ carry `pass_score` (default `0.0`, modulated by `SiteSignals.intron_retention` if present), generalizing `SpliceAI2`'s `decode_topk_tx`.
4. **K-best Viterbi DP:** computes the top-$k$ highest-scoring non-overlapping intron sets from transcript 5′ start (`0`) to 3′ end (`L_tx`) in $O(M^2 \cdot k)$ time, converts each intron set into complementary 0-based haplotype-local exon intervals `[exon_start, exon_end)`, and slices & concatenates the haplotype bytes to produce spliced transcript sequences.
   - `weights` = softmax over the top-$k$ path scores (temperature configurable, default `1.0`).
   - All four canonical alt-splicing events — exon skipping, cryptic 5′/3′ SS, intron retention, and pseudoexon inclusion — emerge naturally as valid paths in this single DAG.

---

### 4.5 `Dataset` API (`_dataset/_impl.py`, `_dataset/_options.py`)

```python
ds = (
    gvl.Dataset.open("genes.gvl", reference="hg38.fa")
    .with_seqs("haplotypes")
    .with_alt_splicing(
        gtf_bed,                          # Polars DF / BED path with transcript_id, exon_number, chrom, chromStart, chromEnd, strand
        predictions=...,                  # SplicePredictor | SplicePredictionSource | Path (VCF/TSV/Parquet/Zarr/.svar3)
        *,
        condition: str | Sequence[str] | None = None,
        top_k: int = 1,
        decoder: SpliceDecoder | None = None,  # default: ViterbiDecoder()
    )
)
```

#### Return shapes & modes
- `top_k == 1` and single/agnostic condition: `Ragged[S1]` of shape `(n_transcripts, n_samples, ploidy, ~length)` (or `FlatRagged` when `with_output_format("flat")`). Drop-in compatible with existing spliced haplotypes.
- `top_k == 1` and multiple conditions (`C > 1`): `Ragged[S1]` of shape `(n_transcripts, n_samples, ploidy, C, ~length)`.
- `top_k > 1`: `SplicedIsoforms` with `.seqs` shape `(n_transcripts, n_samples, ploidy[, C], k, ~length)`, `.weights` shape `(n_transcripts, n_samples, ploidy[, C], k)`, and `.exon_starts`/`.exon_ends`.
- `with_alt_splicing(None)` disables alt splicing and restores the unspliced locus view.

#### Validation & Compatibility Matrix
- **Requires:** unspliced locus-level `Dataset` (each BED row = one gene/transcript locus, or grouped via `gtf_bed` locus span), `with_seqs("haplotypes")` (or `RefDataset` for reference-only), `output_length in {"ragged", "variable"}`, `jitter == 0`, `deterministic == True`.
- **Mutual exclusion:** cannot be combined simultaneously with static `splice_info`, `with_tracks(...)`, `HapOpt(device=...)` / `HapOpt(deferred=True)`, or `to_dataloader(mode="double_buffered")` — raises `ValueError` naming the conflicting setting (order-independent, checked in both `with_alt_splicing` and the conflicting `with_*` method).
- **Strand handling (`rc_neg=True` default):** sequence-native predictors run in 5′→3′ sense orientation; negative-strand transcripts are reverse-complemented *before* prediction and decoding so spliced mRNA output is always 5′→3′ transcript order (matching existing `splice_info` behavior).

---

## 5. Testing & Verification Strategy

1. **Unit tests (CPU-only, no torch/weights required — runs in default `pixi run -e dev test`):**
   - **IR & anchor normalization:** verify `EXONIC_BOUNDARY` vs `INTRONIC_BOUNDARY` conversion on both `+` and `-` strands; verify `ALT - REF` sign normalization across VEP/Kipoi/VCF inputs; verify `SplicePrediction` rejects empty payloads.
   - **ViterbiDecoder synthetic goldens:** construct deterministic `SiteSignals`, `JunctionEdges`, and `VariantDeltas` triggering (a) canonical splicing, (b) exon skipping, (c) cryptic 5′/3′ SS, (d) intron retention, (e) pseudoexon inclusion, and (f) multi-isoform `top_k=3` with exact expected exon coordinates and softmax weights.
   - **SpliceAI2 DP parity:** verify `ViterbiDecoder` on `JunctionEdges` reproduces `Illumina/SpliceAI2`'s `decode_topk_tx` bit-for-bit on random score matrices.
   - **Indel & *in cis* epistasis tests:** synthetic haplotypes with deletions spanning a canonical donor, insertions creating a cryptic acceptor, complex `delins`, and two *in cis* SNVs — verify exact spliced sequence bytes against hand-derived expected mRNA.
   - **Adapter contract tests (with lightweight mock models / fixture files):** `GeneRegSplicePredictor` (mock `SpliceModelOutput`), `SpliceAI2Predictor` (mock 1D/2D forward + `.spliceai2` TSV fixture), `OpenSpliceAIPredictor`, `PangolinPredictor` (verifying no cross-gene mask leak), `MaxEntScanPredictor` (including `N`/IUPAC `NaN`-safety), `Svar3SpliceSource` (real mini `.svar3` store with INFO + FORMAT fields), `from_vcf`, `from_table`, `from_zarr`.
   - **`Dataset.with_alt_splicing` integration tests:** `top_k=1` vs `top_k=3`, `subset_to`, `rc_neg=True/False`, `with_output_format("flat")`, and order-independent `ValueError` guards for unsupported combinations.
2. **Docs & skill audit:** update `skills/genvarloader/SKILL.md` and `docs/source/` for all new public symbols.

---

## 6. Left to the Builder

- Exact Numba kernel signature and scratch-buffer layout inside `_splicing/_decoder.py` (as long as $O(M^2 k)$ complexity and zero Python-loop-over-bases invariant hold).
- Exact internal helper decomposition across `_splicing/adapters/*.py`.
- Exact default intron-length prior curve in `ViterbiDecoder` (e.g. piecewise log-normal or flat within `[min_intron_len, max_intron_len]`, configurable via a callable/parameter).
- Exact error message wording (must name offending setting/field clearly).
