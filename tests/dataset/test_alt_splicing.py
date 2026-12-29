from __future__ import annotations

import shutil
import subprocess
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from genoray import SparseVar3
from numpy.typing import NDArray
from seqpro.rag import Ragged

import genvarloader as gvl
from genvarloader._splicing._decoder import ViterbiDecoder
from genvarloader._splicing._ir import (
    ScoreScale,
    SiteSignals,
    SplicedIsoforms,
    SpliceMetadata,
    SplicePrediction,
    VariantDeltas,
)
from genvarloader._splicing._protocols import SpliceDecoder


def _tool(name: str) -> str:
    found = shutil.which(name)
    if found is not None:
        return found
    candidate = Path(sys.executable).parent / name
    if candidate.exists():
        return str(candidate)
    raise FileNotFoundError(f"Could not locate {name!r} on PATH or next to Python.")


def _bgzip_and_index(vcf_path: Path) -> Path:
    gz_path = vcf_path.with_suffix(".vcf.gz")
    with open(gz_path, "wb") as out:
        subprocess.check_call([_tool("bgzip"), "-c", str(vcf_path)], stdout=out)
    subprocess.check_call([_tool("tabix"), "-p", "vcf", str(gz_path)])
    return gz_path


_RC = bytes.maketrans(b"ACGTNacgtn", b"TGCANtgcan")


def _rc(seq: str) -> str:
    return seq.encode("ascii").translate(_RC)[::-1].decode("ascii")


def _make_ref_seq() -> str:
    # 200 bp contig with recognizable exons on [10, 40), [80, 110), [150, 180)
    # Exon1 [10, 40): 30bp; Intron1 [40, 80): 40bp (GT...AG)
    # Exon2 [80, 110): 30bp; Intron2 [110, 150): 40bp (GT...AG)
    # Exon3 [150, 180): 30bp
    seq = list("A" * 200)
    # Make exons distinct bases so we can verify splicing unambiguously
    for i in range(10, 40):
        seq[i] = "C"
    seq[40:42] = list("GT")
    seq[78:80] = list("AG")
    for i in range(80, 110):
        seq[i] = "G"
    seq[110:112] = list("GT")
    seq[148:150] = list("AG")
    for i in range(150, 180):
        seq[i] = "T"
    return "".join(seq)


class FakePredictor:
    """Configurable SplicePredictor emitting site probabilities at specified 5'->3' positions."""

    def __init__(
        self,
        *,
        donors: dict[int, list[float]] | None = None,
        acceptors: dict[int, list[float]] | None = None,
        conditions: tuple[str, ...] = ("heart", "brain"),
        context_flank: int = 0,
        donor_fn=None,
        acceptor_fn=None,
    ) -> None:
        self._meta = SpliceMetadata(
            model_id="fake_predictor",
            score_scale=ScoreScale.PROBABILITY,
            conditions=conditions,
        )
        self._flank = context_flank
        self._donors = donors or {}
        self._acceptors = acceptors or {}
        self._donor_fn = donor_fn
        self._acceptor_fn = acceptor_fn
        self.last_seqs: list[bytes] = []

    @property
    def metadata(self) -> SpliceMetadata:
        return self._meta

    @property
    def context_flank(self) -> int:
        return self._flank

    def predict(
        self,
        seqs: Sequence[bytes] | Ragged[np.bytes_],
        strands: NDArray[np.int8],
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        seq_list = (
            list(seqs)
            if not isinstance(seqs, Ragged)
            else [
                bytes(seqs.data[int(seqs.offsets[i]) : int(seqs.offsets[i + 1])])
                for i in range(len(seqs.offsets) - 1)
            ]
        )
        self.last_seqs = seq_list
        use_conds = (
            tuple(conditions) if conditions is not None else self._meta.conditions
        )
        cond_idxs = [self._meta.conditions.index(c) for c in use_conds]
        meta = SpliceMetadata(
            model_id=self._meta.model_id,
            score_scale=self._meta.score_scale,
            conditions=use_conds,
        )
        out: list[SplicePrediction] = []
        for idx, seq in enumerate(seq_list):
            inner_len = len(seq) - 2 * self._flank
            inner = (
                seq[self._flank : len(seq) - self._flank] if self._flank > 0 else seq
            )
            d_arr = np.zeros((len(use_conds), inner_len), dtype=np.float32)
            a_arr = np.zeros((len(use_conds), inner_len), dtype=np.float32)
            if self._donor_fn is not None:
                self._donor_fn(idx, inner, int(strands[idx]), cond_idxs, d_arr)
            else:
                for pos, vals in self._donors.items():
                    if 0 <= pos < inner_len:
                        for out_c, src_c in enumerate(cond_idxs):
                            d_arr[out_c, pos] = vals[src_c]
            if self._acceptor_fn is not None:
                self._acceptor_fn(idx, inner, int(strands[idx]), cond_idxs, a_arr)
            else:
                for pos, vals in self._acceptors.items():
                    if 0 <= pos < inner_len:
                        for out_c, src_c in enumerate(cond_idxs):
                            a_arr[out_c, pos] = vals[src_c]
            out.append(
                SplicePrediction(
                    metadata=meta,
                    sites=SiteSignals(donor=d_arr, acceptor=a_arr),
                )
            )
        return out


class FakeDeltaSource:
    """Sample-agnostic SplicePredictionSource emitting VariantDeltas."""

    def __init__(
        self, deltas: pl.DataFrame, conditions: tuple[str, ...] = ("agnostic",)
    ) -> None:
        self._meta = SpliceMetadata(
            model_id="fake_delta_source",
            score_scale=ScoreScale.PROBABILITY,
            conditions=conditions,
            coord_space="genomic",
        )
        self._deltas = deltas

    @property
    def metadata(self) -> SpliceMetadata:
        return self._meta

    @property
    def is_sample_agnostic(self) -> bool:
        return True

    def fetch(
        self,
        regions: NDArray[np.int32],
        contig_names: Sequence[str],
        samples: Sequence[str],
        ploidy: int,
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        use_conds = (
            tuple(conditions) if conditions is not None else self._meta.conditions
        )
        meta = SpliceMetadata(
            model_id=self._meta.model_id,
            score_scale=self._meta.score_scale,
            conditions=use_conds,
            coord_space="genomic",
        )
        out: list[SplicePrediction] = []
        for i in range(regions.shape[0]):
            out.append(
                SplicePrediction(
                    metadata=meta,
                    deltas=VariantDeltas(table=self._deltas),
                )
            )
        return out


@pytest.fixture
def alt_splice_env(tmp_path: Path):
    """Build a synthetic FASTA, VCF/SVAR3, GVL dataset (SVAR3), and exon GTF BED."""
    ref_seq = _make_ref_seq()
    fasta = tmp_path / "ref.fa"
    fasta.write_text(f">chr1\n{ref_seq}\n")
    ref = gvl.Reference.from_path(fasta)

    # S0 has a 3bp deletion on hap 0 removing ref donor at pos 39 (1-based pos 39 anchor A, del 40..42 = C? Wait:
    # VCF 1-based POS=39 is 0-based 38 (anchor 'C'). Deleting 0-based [39, 42) removes 'CGT' (pos 39, 40, 41)
    # including exon1 end donor base at 0-based 39!
    vcf = tmp_path / "vars.vcf"
    vcf.write_text(
        "\n".join(
            [
                "##fileformat=VCFv4.2",
                "##contig=<ID=chr1,length=200>",
                '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1",
                f"chr1\t39\t.\t{ref_seq[38:42]}\t{ref_seq[38]}\t.\t.\t.\tGT\t1|0\t0|0",
            ]
        )
        + "\n"
    )
    gz = _bgzip_and_index(vcf)
    svar3_path = tmp_path / "vars.svar3"
    SparseVar3.from_vcf(svar3_path, gz, overwrite=True)

    # Narrow BED row [10, 180) (exact transcript span, narrower than context_flank=20)
    region_bed = pl.DataFrame(
        {
            "chrom": ["chr1"],
            "chromStart": [10],
            "chromEnd": [180],
            "strand": ["+"],
        }
    )

    gtf_pos = pl.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1"],
            "chromStart": [10, 80, 150],
            "chromEnd": [40, 110, 180],
            "strand": ["+", "+", "+"],
            "transcript_id": ["TX1", "TX1", "TX1"],
            "exon_number": [1, 2, 3],
        }
    )

    gtf_neg = pl.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1"],
            "chromStart": [150, 80, 10],
            "chromEnd": [180, 110, 40],
            "strand": ["-", "-", "-"],
            "transcript_id": ["TX_NEG", "TX_NEG", "TX_NEG"],
            "exon_number": [1, 2, 3],
        }
    )

    gvl_dir = tmp_path / "ds.gvl"
    gvl.write(gvl_dir, region_bed, variants=gz, overwrite=True)

    return {
        "tmp_path": tmp_path,
        "ref_seq": ref_seq,
        "fasta": fasta,
        "ref": ref,
        "vcf_gz": gz,
        "svar3_path": svar3_path,
        "region_bed": region_bed,
        "gtf_pos": gtf_pos,
        "gtf_neg": gtf_neg,
        "gvl_dir": gvl_dir,
    }


def _to_bytes(x) -> bytes:
    if isinstance(x, np.ndarray):
        return x.tobytes()
    if hasattr(x, "offsets") and hasattr(x, "data"):
        offs = np.asarray(x.offsets, dtype=np.int64).reshape(-1)
        data = np.asarray(x.data)
        return data[int(offs[0]) : int(offs[1])].tobytes()
    return np.asarray(x).tobytes()


def test_viterbi_decoder_satisfies_protocol():
    assert isinstance(ViterbiDecoder(), SpliceDecoder)


def test_dataset_top_k_1_ragged_and_flat(alt_splice_env):
    ds = gvl.Dataset.from_svar3(
        alt_splice_env["svar3_path"],
        alt_splice_env["region_bed"],
        alt_splice_env["ref"],
    )
    # In TX1 [10, 180) (len 170), canonical donors are at local 29 (genomic 39) and 99 (genomic 109),
    # acceptors at local 70 (genomic 80) and 140 (genomic 150).
    pred = FakePredictor(
        donors={29: [0.95, 0.95], 99: [0.95, 0.95]},
        acceptors={70: [0.95, 0.95], 140: [0.95, 0.95]},
        conditions=("heart",),
    )
    alt_ds = ds.with_alt_splicing(alt_splice_env["gtf_pos"], pred, top_k=1)

    out = alt_ds[:]
    assert isinstance(out, Ragged)
    assert out.shape == (1, 2, 2, None)

    # S1 hap 0 (no deletion) has canonical 3 exons: 30C + 30G + 30T = 90 bp
    expected_ref = (b"C" * 30) + (b"G" * 30) + (b"T" * 30)
    s1_h0 = _to_bytes(out[0, 1, 0])
    assert s1_h0 == expected_ref

    # Flat output format returns FlatRagged
    flat_out = alt_ds.with_output_format("flat")[:]
    assert isinstance(flat_out, gvl.FlatRagged)
    assert flat_out.shape == (1, 2, 2, None)


def test_dataset_top_k_3_returns_spliced_isoforms(alt_splice_env):
    ds = gvl.Dataset.from_svar3(
        alt_splice_env["svar3_path"],
        alt_splice_env["region_bed"],
        alt_splice_env["ref"],
    )
    pred = FakePredictor(
        donors={29: [0.95], 99: [0.95]},
        acceptors={70: [0.85], 140: [0.95]},
        conditions=("heart",),
    )
    alt_ds = ds.with_alt_splicing(alt_splice_env["gtf_pos"], pred, top_k=3)
    iso = alt_ds[:]
    assert isinstance(iso, SplicedIsoforms)
    assert iso.seqs.shape == (1, 2, 2, 3, None)
    assert iso.weights.shape == (1, 2, 2, 3)
    assert iso.exon_starts.shape == (1, 2, 2, 3, None)
    assert iso.exon_ends.shape == (1, 2, 2, 3, None)
    assert np.allclose(iso.weights.sum(axis=-1), 1.0, atol=1e-5)


def test_dataset_multi_condition_and_single_condition_slice(alt_splice_env):
    ds = gvl.Dataset.from_svar3(
        alt_splice_env["svar3_path"],
        alt_splice_env["region_bed"],
        alt_splice_env["ref"],
    )
    pred = FakePredictor(
        donors={29: [0.95, 0.95], 99: [0.95, 0.01]},
        acceptors={70: [0.95, 0.01], 140: [0.95, 0.95]},
        conditions=("heart", "brain"),
    )
    multi = ds.with_alt_splicing(
        alt_splice_env["gtf_pos"], pred, condition=["heart", "brain"], top_k=1
    )
    out = multi[:]
    assert isinstance(out, Ragged)
    assert out.shape == (1, 2, 2, 2, None)
    # Heart keeps exon2; brain skips exon2 (only intron 29->140)
    heart_seq = _to_bytes(out[0, 1, 0, 0])
    brain_seq = _to_bytes(out[0, 1, 0, 1])
    assert heart_seq == (b"C" * 30) + (b"G" * 30) + (b"T" * 30)
    assert brain_seq == (b"C" * 30) + (b"T" * 30)

    single = ds.with_alt_splicing(
        alt_splice_env["gtf_pos"], pred, condition="brain", top_k=1
    )
    single_out = single[:]
    assert isinstance(single_out, Ragged)
    assert single_out.shape == (1, 2, 2, None)
    assert _to_bytes(single_out[0, 1, 0]) == brain_seq


def test_indel_deleted_donor_plus_and_minus_strand(alt_splice_env):
    ds = gvl.Dataset.from_svar3(
        alt_splice_env["svar3_path"],
        alt_splice_env["region_bed"],
        alt_splice_env["ref"],
    )
    # + strand: S0 hap 0 has 3bp deletion removing genomic 39..41 (donor 39).
    # Remaining exon1 is [10, 39) -> 29 'C's. Cryptic donor at local 28 (genomic 38) splices to 70/140.
    pred_pos = FakePredictor(
        donors={28: [0.99], 29: [0.95], 96: [0.95], 99: [0.95]},
        acceptors={67: [0.95], 70: [0.95], 137: [0.95], 140: [0.95]},
        conditions=("heart",),
    )

    def _d_fn(idx, inner, strand, cond_idxs, d_arr):
        if len(inner) == 167:
            # Deletion haplotype: shifted by -3 after pos 29; donor at 28
            d_arr[0, 28] = 0.99
            d_arr[0, 96] = 0.95
        else:
            d_arr[0, 29] = 0.95
            d_arr[0, 99] = 0.95

    def _a_fn(idx, inner, strand, cond_idxs, a_arr):
        if len(inner) == 167:
            a_arr[0, 67] = 0.95
            a_arr[0, 137] = 0.95
        else:
            a_arr[0, 70] = 0.95
            a_arr[0, 140] = 0.95

    pred_pos = FakePredictor(
        conditions=("heart",),
        donor_fn=_d_fn,
        acceptor_fn=_a_fn,
    )
    alt_pos = ds.with_alt_splicing(alt_splice_env["gtf_pos"], pred_pos, top_k=1)
    out_pos = alt_pos[:]
    # S0 hap 0 (del): 29 'C' + 30 'G' + 30 'T'
    assert _to_bytes(out_pos[0, 0, 0]) == (b"C" * 29) + (b"G" * 30) + (b"T" * 30)
    # S0 hap 1 (ref): 30 'C' + 30 'G' + 30 'T'
    assert _to_bytes(out_pos[0, 0, 1]) == (b"C" * 30) + (b"G" * 30) + (b"T" * 30)

    # - strand with rc_neg=True on RefDataset
    ref_ds = gvl.RefDataset(
        alt_splice_env["ref"],
        alt_splice_env["region_bed"],
        rc_neg=True,
    )
    # On - strand, exons in 5'->3' order are [150,180) (T->A), [80,110) (G->C), [10,40) (C->G)
    # Local 5'->3' donors: 29, 99; acceptors: 70, 140.
    pred_neg = FakePredictor(
        donors={29: [0.95], 99: [0.95]},
        acceptors={70: [0.95], 140: [0.95]},
        conditions=("heart",),
    )
    alt_ref_neg = ref_ds.with_alt_splicing(alt_splice_env["gtf_neg"], pred_neg, top_k=1)
    out_neg = alt_ref_neg[:]
    assert isinstance(out_neg, Ragged)
    assert out_neg.shape == (1, None)
    assert _to_bytes(out_neg[0]) == (b"A" * 30) + (b"C" * 30) + (b"G" * 30)


def test_narrow_bed_row_svar1_pads_with_n_and_warns_once(alt_splice_env):
    ds = gvl.Dataset.open(alt_splice_env["gvl_dir"], reference=alt_splice_env["ref"])
    # context_flank=20 extends left past 10 -> [-10, 10) (10 N's + 10 ref bases)
    pred = FakePredictor(
        donors={29: [0.95], 99: [0.95]},
        acceptors={70: [0.95], 140: [0.95]},
        conditions=("heart",),
        context_flank=20,
    )
    alt_ds = ds.with_alt_splicing(alt_splice_env["gtf_pos"], pred, top_k=1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out1 = alt_ds[:]
        out2 = alt_ds[:]

    assert isinstance(out1, Ragged)
    assert isinstance(out2, Ragged)
    flank_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(flank_warnings) == 1
    assert pred.last_seqs[0].startswith(b"N" * 10)


def test_clear_alt_splicing_and_subset_to(alt_splice_env):
    gtf_two = pl.concat(
        [
            alt_splice_env["gtf_pos"],
            alt_splice_env["gtf_pos"].with_columns(
                pl.lit("TX2").alias("transcript_id")
            ),
        ]
    )
    ds = gvl.Dataset.from_svar3(
        alt_splice_env["svar3_path"],
        alt_splice_env["region_bed"],
        alt_splice_env["ref"],
    )
    pred = FakePredictor(
        donors={29: [0.95], 99: [0.95]},
        acceptors={70: [0.95], 140: [0.95]},
        conditions=("heart",),
    )
    alt_ds = ds.with_alt_splicing(gtf_two, pred, top_k=1)
    assert alt_ds.shape == (2, 2)

    sub = alt_ds.subset_to(regions=["TX2"])
    assert sub.shape == (1, 2)
    out = sub[:]
    assert out.shape == (1, 2, 2, None)

    restored = alt_ds.with_alt_splicing(None)
    assert restored.shape == (1, 2)
    assert restored.sequence_type == "haplotypes"


def test_order_independent_compatibility_guards(alt_splice_env):
    ds = gvl.Dataset.from_svar3(
        alt_splice_env["svar3_path"],
        alt_splice_env["region_bed"],
        alt_splice_env["ref"],
    )
    pred = FakePredictor(conditions=("heart",))
    alt_ds = ds.with_alt_splicing(alt_splice_env["gtf_pos"], pred)

    # Fixed int length
    with pytest.raises(ValueError):
        alt_ds.with_len(50)
    with pytest.raises(ValueError):
        ds.with_len(50).with_alt_splicing(alt_splice_env["gtf_pos"], pred)

    # deterministic=False
    with pytest.raises(ValueError):
        alt_ds.with_settings(deterministic=False)
    with pytest.raises(ValueError):
        ds.with_settings(deterministic=False).with_alt_splicing(
            alt_splice_env["gtf_pos"], pred
        )

    # jitter > 0 (on dataset with max_jitter > 0)
    ds_jit = gvl.Dataset.from_svar3(
        alt_splice_env["svar3_path"],
        alt_splice_env["region_bed"],
        alt_splice_env["ref"],
        max_jitter=5,
    )
    with pytest.raises(ValueError):
        ds_jit.with_settings(jitter=2).with_alt_splicing(
            alt_splice_env["gtf_pos"], pred
        )
    with pytest.raises(ValueError):
        ds_jit.with_alt_splicing(alt_splice_env["gtf_pos"], pred).with_settings(
            jitter=2
        )

    # static splice_info
    region_with_sp = alt_splice_env["region_bed"].with_columns(pl.Series("tx", ["T1"]))
    ds_sp = gvl.Dataset.from_svar3(
        alt_splice_env["svar3_path"],
        region_with_sp,
        alt_splice_env["ref"],
        splice_info="tx",
    )
    with pytest.raises(ValueError):
        ds_sp.with_alt_splicing(alt_splice_env["gtf_pos"], pred)
    with pytest.raises(ValueError):
        alt_ds.with_settings(splice_info="chrom")

    # HapOpt(deferred=True)
    with pytest.raises(ValueError):
        ds.with_seqs(gvl.HapOpt(deferred=True)).with_alt_splicing(
            alt_splice_env["gtf_pos"], pred
        )
    with pytest.raises(ValueError):
        alt_ds.with_seqs(gvl.HapOpt(deferred=True))

    # HapOpt(device=...)
    with pytest.raises(ValueError):
        ds.with_seqs(gvl.HapOpt(device="cpu")).with_alt_splicing(
            alt_splice_env["gtf_pos"], pred
        )
    with pytest.raises(ValueError):
        alt_ds.with_seqs(gvl.HapOpt(device="cpu"))

    # to_dataloader(mode="double_buffered")
    with pytest.raises(ValueError):
        alt_ds.to_dataloader(mode="double_buffered")


def test_lazy_imports_clean_subprocess():
    code = """
import sys
import genvarloader as gvl
forbidden = ("spliceai2", "openspliceai", "pangolin", "maxentpy", "gr_oracle", "zarr")
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"Heavy optional modules imported eagerly: {loaded}"

# Access lazy top-level exports
_ = gvl.splicing
_ = gvl.SplicedIsoforms
_ = gvl.ViterbiDecoder
_ = gvl.Svar3SpliceSource
loaded_after = [m for m in forbidden if m in sys.modules]
assert not loaded_after, f"Heavy optional modules imported on lazy access: {loaded_after}"
"""
    subprocess.check_call([sys.executable, "-c", code])

    # Note: importing `genvarloader._splicing` in Python first executes
    # `genvarloader/__init__.py`, whose pre-existing `_torch` import loads
    # `torch`. Verify none of `_splicing`'s own modules import `torch`.
    code_splicing_source = """
import ast
from pathlib import Path

pkg = Path("python/genvarloader/_splicing")
if not pkg.exists():
    pkg = Path("/root/GenVarLoader/.claude/worktrees/alt-splicing/python/genvarloader/_splicing")
for path in pkg.rglob("*.py"):
    if "adapters" in path.parts:
        continue
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "torch" for alias in node.names), f"torch imported in {path}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "torch", f"torch imported in {path}"
"""
    subprocess.check_call([sys.executable, "-c", code_splicing_source])
