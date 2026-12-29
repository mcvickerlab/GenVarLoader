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

    # HapOpt(device=...) — requires optional triton/gpu extra to construct the first path
    with pytest.raises((ValueError, ImportError)):
        ds.with_seqs(gvl.HapOpt(device="cpu")).with_alt_splicing(
            alt_splice_env["gtf_pos"], pred
        )
    with pytest.raises((ValueError, ImportError)):
        alt_ds.with_seqs(gvl.HapOpt(device="cpu"))

    # to_dataloader(mode="double_buffered")
    with pytest.raises(ValueError):
        alt_ds.to_dataloader(mode="double_buffered")

    # with_tracks order-independent guard (when a track exists on the dataset)
    bw_bed = alt_splice_env["region_bed"]
    tmp = alt_splice_env["tmp_path"]
    trk_gvl = tmp / "trk_ds.gvl"
    trk_df = pl.DataFrame(
        {
            "sample_id": ["S0", "S1"],
            "chrom": ["chr1", "chr1"],
            "start": [10, 10],
            "end": [180, 180],
            "value": [1.0, 2.0],
        }
    )
    gvl.write(
        trk_gvl,
        bw_bed,
        variants=alt_splice_env["vcf_gz"],
        tracks=[gvl.Table("trk", trk_df)],
        overwrite=True,
    )
    ds_trk = gvl.Dataset.open(trk_gvl, reference=alt_splice_env["ref"])
    with pytest.raises(ValueError):
        ds_trk.with_alt_splicing(alt_splice_env["gtf_pos"], pred)
    with pytest.raises(ValueError):
        ds_trk.with_tracks(False).with_alt_splicing(
            alt_splice_env["gtf_pos"], pred
        ).with_tracks(["trk"])


def test_ref_dataset_preserves_alt_splice_and_guards(alt_splice_env):
    ref_ds = gvl.RefDataset(
        alt_splice_env["ref"],
        alt_splice_env["region_bed"],
        rc_neg=True,
    )
    pred = FakePredictor(
        donors={29: [0.95], 99: [0.95]},
        acceptors={70: [0.95], 140: [0.95]},
        conditions=("heart",),
    )
    alt_ref = ref_ds.with_alt_splicing(alt_splice_env["gtf_neg"], pred, top_k=1)

    with pytest.raises(ValueError):
        alt_ref.with_len(50)
    with pytest.raises(ValueError):
        alt_ref.with_settings(jitter=2)

    # Valid setting change preserves _alt_splice
    alt_ref_fwd = alt_ref.with_settings(rc_neg=False)
    assert alt_ref_fwd._alt_splice is not None
    out_fwd = alt_ref_fwd[:]
    assert out_fwd.shape == (1, None)

    # subset_to & to_full_dataset on RefDataset with alt splicing
    gtf_two = pl.concat(
        [
            alt_splice_env["gtf_neg"],
            alt_splice_env["gtf_neg"].with_columns(
                pl.lit("TX_NEG2").alias("transcript_id")
            ),
        ]
    )
    alt_two = ref_ds.with_alt_splicing(gtf_two, pred, top_k=1)
    assert alt_two.shape == (2,)
    alt_two.subset_to(["TX_NEG2"])
    assert alt_two.shape == (1,)
    assert alt_two[:].shape == (1, None)
    alt_two.to_full_dataset()
    assert alt_two.shape == (2,)


def test_variant_aware_flank_slicing_svar3_and_widened_svar1(tmp_path: Path):
    # 200 bp contig with an SNP at 0-based 5 (1-based POS=6: A->G) in left flank
    # for transcript TX1 [10, 180) with context_flank=10.
    ref_seq = _make_ref_seq()
    assert ref_seq[5] == "A"
    fasta = tmp_path / "ref.fa"
    fasta.write_text(f">chr1\n{ref_seq}\n")
    ref = gvl.Reference.from_path(fasta)

    vcf = tmp_path / "flank_vars.vcf"
    vcf.write_text(
        "\n".join(
            [
                "##fileformat=VCFv4.2",
                "##contig=<ID=chr1,length=200>",
                '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1",
                "chr1\t6\t.\tA\tG\t.\t.\t.\tGT\t1|0\t0|0",
            ]
        )
        + "\n"
    )
    gz = _bgzip_and_index(vcf)
    svar3_path = tmp_path / "flank_vars.svar3"
    SparseVar3.from_vcf(svar3_path, gz, overwrite=True)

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

    # 1) SVAR3 with narrow BED [10, 180) expands window to [0, 190) and sees SNP at pos 5
    narrow_bed = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [10], "chromEnd": [180], "strand": ["+"]}
    )
    ds_svar3 = gvl.Dataset.from_svar3(svar3_path, narrow_bed, ref)
    pred_svar3 = FakePredictor(conditions=("heart",), context_flank=10)
    ds_svar3.with_alt_splicing(gtf_pos, pred_svar3, top_k=1)[:]
    # S0 hap 0 carries G at index 5; S0 hap 1 carries A
    assert chr(pred_svar3.last_seqs[0][5]) == "G"
    assert chr(pred_svar3.last_seqs[1][5]) == "A"

    # 2) Widened SVAR1 BED [0, 200) includes the flank variant without warning
    wide_bed = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [200], "strand": ["+"]}
    )
    gvl_dir = tmp_path / "wide.gvl"
    gvl.write(gvl_dir, wide_bed, variants=gz, overwrite=True)
    ds_svar1 = gvl.Dataset.open(gvl_dir, reference=ref)
    pred_svar1 = FakePredictor(conditions=("heart",), context_flank=10)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ds_svar1.with_alt_splicing(gtf_pos, pred_svar1, top_k=1)[:]
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert chr(pred_svar1.last_seqs[0][5]) == "G"
    assert chr(pred_svar1.last_seqs[1][5]) == "A"


def test_unsorted_input_bed_rows_map_correctly(tmp_path: Path):
    # 700 bp contig with distinct bases in [100, 150) (all 'C') and [500, 550) (all 'G')
    seq = ["A"] * 700
    for i in range(100, 150):
        seq[i] = "C"
    for i in range(500, 550):
        seq[i] = "G"
    fasta = tmp_path / "unsorted.fa"
    fasta.write_text(f">chr1\n{''.join(seq)}\n")
    ref = gvl.Reference.from_path(fasta)

    vcf = tmp_path / "empty.vcf"
    vcf.write_text(
        "\n".join(
            [
                "##fileformat=VCFv4.2",
                "##contig=<ID=chr1,length=700>",
                '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1",
                "chr1\t101\t.\tC\tT\t.\t.\t.\tGT\t1|0\t0|0",
            ]
        )
        + "\n"
    )
    gz = _bgzip_and_index(vcf)

    # Region at start=500 listed BEFORE start=100 (unsorted input BED!)
    unsorted_bed = pl.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "chromStart": [500, 100],
            "chromEnd": [550, 150],
            "strand": ["+", "+"],
        }
    )
    gvl_dir = tmp_path / "unsorted.gvl"
    gvl.write(gvl_dir, unsorted_bed, variants=gz, overwrite=True)

    gtf = pl.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "chromStart": [500, 100],
            "chromEnd": [550, 150],
            "strand": ["+", "+"],
            "transcript_id": ["TX_G", "TX_C"],
            "exon_number": [1, 1],
        }
    )
    ds = gvl.Dataset.open(gvl_dir, reference=ref)
    pred = FakePredictor(conditions=("heart",))
    alt_ds = ds.with_alt_splicing(gtf, pred, top_k=1)

    out = alt_ds[:]
    assert _to_bytes(out[0, 0, 0]) == b"G" * 50
    assert _to_bytes(out[1, 0, 0]) == b"T" + (b"C" * 49)
    assert _to_bytes(out[1, 0, 1]) == b"C" * 50


def test_sample_indexing_negative_and_string_names(alt_splice_env):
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
    alt_ds = ds.with_alt_splicing(alt_splice_env["gtf_pos"], pred, top_k=1)

    # S0 hap 0 has the 3bp deletion (87 bp); S1 hap 0 is ref (90 bp)
    last_sample = alt_ds[:, -1]
    assert len(_to_bytes(last_sample[0, 0])) == 90

    s0 = alt_ds[:, "S0"]
    assert s0.shape == (1, 2, None)
    assert len(_to_bytes(s0[0, 0])) == 87
    assert len(_to_bytes(s0[0, 1])) == 90

    # List of string sample names
    both = alt_ds[:, ["S0", "S1"]]
    assert both.shape == (1, 2, 2, None)
    assert len(_to_bytes(both[0, 0, 0])) == 87
    assert len(_to_bytes(both[0, 1, 0])) == 90

    # Scalar str on sample-subsetted dataset preserves squeeze_s=True
    sub_s0 = alt_ds.subset_to(samples=["S0"])[:, "S0"]
    assert sub_s0.shape == (1, 2, None)
    assert len(_to_bytes(sub_s0[0, 0])) == 87

    # Empty sample slice does not raise IndexError
    empty_s = alt_ds[:, []]
    assert empty_s.shape == (1, 0, 2, None)


def test_flank_indel_preserves_exact_flank_len_and_alignment(tmp_path: Path):
    # 220 bp contig: TX1 [20, 190) (len 170) with context_flank=10.
    # Insert 3 bp at 0-based 14 (1-based POS=15) in left flank [10, 20),
    # and delete 2 bp at 0-based [195, 197) (1-based POS=195 anchor) in right flank [190, 200).
    ref_seq = "A" * 20 + _make_ref_seq()[10:180] + "A" * 30
    assert len(ref_seq) == 220
    fasta = tmp_path / "ref.fa"
    fasta.write_text(f">chr1\n{ref_seq}\n")
    ref = gvl.Reference.from_path(fasta)

    vcf = tmp_path / "flank_indels.vcf"
    vcf.write_text(
        "\n".join(
            [
                "##fileformat=VCFv4.2",
                "##contig=<ID=chr1,length=220>",
                '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0",
                f"chr1\t15\t.\t{ref_seq[14]}\t{ref_seq[14]}TTT\t.\t.\t.\tGT\t1|0",
                f"chr1\t195\t.\t{ref_seq[194:197]}\t{ref_seq[194]}\t.\t.\t.\tGT\t1|0",
            ]
        )
        + "\n"
    )
    gz = _bgzip_and_index(vcf)
    svar3_path = tmp_path / "flank_indels.svar3"
    SparseVar3.from_vcf(svar3_path, gz, overwrite=True)

    bed = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [20], "chromEnd": [190], "strand": ["+"]}
    )
    gtf = pl.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1"],
            "chromStart": [20, 90, 160],
            "chromEnd": [50, 120, 190],
            "strand": ["+", "+", "+"],
            "transcript_id": ["TX1", "TX1", "TX1"],
            "exon_number": [1, 2, 3],
        }
    )
    ds = gvl.Dataset.from_svar3(svar3_path, bed, ref)
    flank = 10
    pred = FakePredictor(
        donors={29: [0.95], 99: [0.95]},
        acceptors={70: [0.95], 140: [0.95]},
        conditions=("heart",),
        context_flank=flank,
    )
    out = ds.with_alt_splicing(gtf, pred, top_k=1)[:]
    # Both haplotypes must have exact inner len 170 + 2 * flank = 190
    assert len(pred.last_seqs[0]) == 170 + 2 * flank
    assert len(pred.last_seqs[1]) == 170 + 2 * flank
    # Left flank anchored to tx_s carries the inserted TTT; right flank is N-padded to exact flank
    assert b"TTT" in pred.last_seqs[0][:flank]
    assert pred.last_seqs[0][flank:-flank] == pred.last_seqs[1][flank:-flank]
    assert pred.last_seqs[0][-2:] == b"NN"
    # Spliced exon output matches canonical 30C + 30G + 30T despite flank indels
    expected = (b"C" * 30) + (b"G" * 30) + (b"T" * 30)
    assert _to_bytes(out[0, 0, 0]) == expected
    assert _to_bytes(out[0, 0, 1]) == expected


def test_boundary_deletion_does_not_swallow_transcript_into_flank(tmp_path: Path):
    # TX1 [20, 190) with context_flank=10. Deletions cover tx_s - 1 (0-based 19)
    # and tx_e (0-based 190) without swallowing inner transcript bases into flanks.
    ref_seq = "A" * 20 + _make_ref_seq()[10:180] + "A" * 30
    fasta = tmp_path / "ref.fa"
    fasta.write_text(f">chr1\n{ref_seq}\n")
    ref = gvl.Reference.from_path(fasta)

    vcf = tmp_path / "bdel.vcf"
    vcf.write_text(
        "\n".join(
            [
                "##fileformat=VCFv4.2",
                "##contig=<ID=chr1,length=220>",
                '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0",
                # 1-based POS=19 (0-based anchor 18) deletes 0-based [19, 20) == tx_s - 1
                f"chr1\t19\t.\t{ref_seq[18:20]}\t{ref_seq[18]}\t.\t.\t.\tGT\t1|0",
                # 1-based POS=190 (0-based anchor 189) deletes 0-based [190, 191) == tx_e
                f"chr1\t190\t.\t{ref_seq[189:191]}\t{ref_seq[189]}\t.\t.\t.\tGT\t1|0",
            ]
        )
        + "\n"
    )
    gz = _bgzip_and_index(vcf)
    svar3_path = tmp_path / "bdel.svar3"
    SparseVar3.from_vcf(svar3_path, gz, overwrite=True)

    bed = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [20], "chromEnd": [190], "strand": ["+"]}
    )
    gtf = pl.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1"],
            "chromStart": [20, 90, 160],
            "chromEnd": [50, 120, 190],
            "strand": ["+", "+", "+"],
            "transcript_id": ["TX1", "TX1", "TX1"],
            "exon_number": [1, 2, 3],
        }
    )
    ds = gvl.Dataset.from_svar3(svar3_path, bed, ref)
    flank = 10
    pred = FakePredictor(
        donors={29: [0.95], 99: [0.95]},
        acceptors={70: [0.95], 140: [0.95]},
        conditions=("heart",),
        context_flank=flank,
    )
    out = ds.with_alt_splicing(gtf, pred, top_k=1)[:]
    assert len(pred.last_seqs[0]) == 170 + 2 * flank
    # Inner transcript is untouched (starts with C*30, ends with T*30)
    inner_h0 = pred.last_seqs[0][flank:-flank]
    assert inner_h0.startswith(b"C" * 30)
    assert inner_h0.endswith(b"T" * 30)
    # Flanks contain no swallowed transcript bases (only N-pad and A)
    assert set(pred.last_seqs[0][:flank]).issubset({ord("N"), ord("A")})
    assert set(pred.last_seqs[0][-flank:]).issubset({ord("N"), ord("A")})
    expected = (b"C" * 30) + (b"G" * 30) + (b"T" * 30)
    assert _to_bytes(out[0, 0, 0]) == expected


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
    splicing_pkg_path = (
        Path(__file__).resolve().parents[2] / "python" / "genvarloader" / "_splicing"
    )
    code_splicing_source = f"""
import ast
from pathlib import Path

pkg = Path({str(splicing_pkg_path)!r})
for path in pkg.rglob("*.py"):
    if "adapters" in path.parts:
        continue
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "torch" for alias in node.names), f"torch imported in {{path}}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "torch", f"torch imported in {{path}}"
"""
    subprocess.check_call([sys.executable, "-c", code_splicing_source])


def test_multicontig_nonzero_offset_and_guards(tmp_path: Path):
    """End-to-end multi-contig (chr1, chr2) + non-zero offset (>= 1000) integration test."""
    from genvarloader._splicing._materialize import predict_splicing
    from genvarloader._splicing.adapters._tabular import (
        from_spliceai2_tsv,
        from_table,
        from_vcf,
        from_zarr,
    )

    chr1_len = 2000
    chr2_len = 2000
    chr1_seq = "A" * chr1_len
    chr2_seq = "".join(
        [
            "C" * 1000,
            "A" * 60,  # [1000, 1060) exon 0
            "G" * 100,  # [1060, 1160) intron 0
            "T" * 60,  # [1160, 1220) exon 1
            "G" * 100,  # [1220, 1320) intron 1
            "C" * 80,  # [1320, 1400) exon 2
            "A" * 600,
        ]
    )
    fasta = tmp_path / "mc.fa"
    fasta.write_text(f">chr1\n{chr1_seq}\n>chr2\n{chr2_seq}\n")

    vcf = tmp_path / "mc.vcf"
    vcf.write_text(
        "\n".join(
            [
                "##fileformat=VCFv4.2",
                f"##contig=<ID=chr1,length={chr1_len}>",
                f"##contig=<ID=chr2,length={chr2_len}>",
                '##INFO=<ID=DS_DG,Number=1,Type=Float,Description="dg">',
                '##INFO=<ID=DP_DG,Number=1,Type=Integer,Description="dg pos">',
                '##INFO=<ID=DS_DL,Number=1,Type=Float,Description="dl">',
                '##INFO=<ID=DP_DL,Number=1,Type=Integer,Description="dl pos">',
                '##INFO=<ID=DS_AG,Number=1,Type=Float,Description="ag">',
                '##INFO=<ID=DP_AG,Number=1,Type=Integer,Description="ag pos">',
                '##INFO=<ID=DS_AL,Number=1,Type=Float,Description="al">',
                '##INFO=<ID=DP_AL,Number=1,Type=Integer,Description="al pos">',
                '##INFO=<ID=SpliceAI,Number=.,Type=String,Description="SpliceAI">',
                '##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">',
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1",
                "chr2\t1060\t.\tA\tG\t.\t.\tDS_DG=0.0;DP_DG=0;DS_DL=0.95;DP_DL=0;DS_AG=0.0;DP_AG=0;DS_AL=0.0;DP_AL=0;SpliceAI=G|TX2|0.0|0.0|0.0|0.95|0|0|0|0\tGT\t1|0\t0|0",
            ]
        )
        + "\n"
    )
    gz = _bgzip_and_index(vcf)
    svar3_path = tmp_path / "mc.svar3"
    SparseVar3.from_vcf(
        svar3_path,
        gz,
        info_fields=[
            "DS_DG",
            "DP_DG",
            "DS_DL",
            "DP_DL",
            "DS_AG",
            "DP_AG",
            "DS_AL",
            "DP_AL",
        ],
        overwrite=True,
    )

    bed = pl.DataFrame(
        {
            "chrom": ["chr1", "chr2", "chr2"],
            "chromStart": [100, 1000, 1000],
            "chromEnd": [500, 1400, 1400],
            "strand": ["+", "+", "-"],
        }
    )
    gtf_bed = pl.DataFrame(
        {
            "chrom": ["chr1", "chr2", "chr2", "chr2", "chr2", "chr2", "chr2"],
            "chromStart": [100, 1000, 1160, 1320, 1000, 1160, 1320],
            "chromEnd": [500, 1060, 1220, 1400, 1060, 1220, 1400],
            "strand": ["+", "+", "+", "+", "-", "-", "-"],
            "transcript_id": [
                "tx1",
                "tx2_p",
                "tx2_p",
                "tx2_p",
                "tx2_m",
                "tx2_m",
                "tx2_m",
            ],
            "exon_number": [1, 1, 2, 3, 3, 2, 1],
        }
    )
    ds = gvl.Dataset.from_svar3(svar3_path, bed, reference=fasta)

    def _first_seq(rag) -> bytes:
        offs = np.asarray(rag.offsets, dtype=np.int64).reshape(-1)
        return np.asarray(rag.data[int(offs[0]) : int(offs[1])]).tobytes()

    # 1. Auto-dispatch .svar3 on multi-contig chr2 (contig idx 1) + non-zero offset 1000
    alt_svar3 = ds.with_alt_splicing(gtf_bed, svar3_path)
    out_svar3 = alt_svar3[1, :]  # tx2_p on chr2: shape (S=2, P=2, L)
    # S0 hap0 carries donor_loss at genomic 1059 (exon 0 end) -> intron 0 retained (len 300)
    # S1 hap0 carries no variant -> canonical (len 200)
    s0_h0 = _first_seq(out_svar3[0, 0])
    s1_h0 = _first_seq(out_svar3[1, 0])
    assert len(s0_h0) == 300
    assert len(s1_h0) == 200
    assert s0_h0 != s1_h0

    # 2. PairDataset and predict_splicing reject alt-spliced Dataset
    with pytest.raises(ValueError, match="spliced"):
        gvl.PairDataset(alt_svar3, [0], [0])
    with pytest.raises(ValueError, match="unspliced"):
        predict_splicing(alt_svar3, _DummyJxnPredictor(), tmp_path / "nope.parquet")

    # 3. subset_to updates is_region_subset / is_subset
    sub_alt = alt_svar3.subset_to(regions=[1])
    assert sub_alt.is_region_subset is True
    assert sub_alt.is_subset is True
    assert sub_alt.to_full_dataset().is_region_subset is False

    # 4. from_vcf on chr2 non-zero offset
    alt_vcf = ds.with_alt_splicing(gtf_bed, from_vcf(vcf))
    out_vcf = alt_vcf[1, :]
    assert _first_seq(out_vcf[0, 0]) != _first_seq(out_vcf[1, 0])

    # 5. from_spliceai2_tsv with jxn_gain skipping exon 1 on chr2
    sa2_tsv = tmp_path / "mc.spliceai2.tsv"
    sa2_tsv.write_text(
        "\n".join(
            [
                "chrom\tpos\tref\talt\tjxn_gain_delta_score_0\tjxn_gain_ref_score_0\tjxn_gain_alt_score_0\tjxn_gain_donor_dist_0\tjxn_gain_acceptor_dist_0",
                "chr2\t1060\tA\tG\t0.99\t0.01\t0.999\t0\t261",
            ]
        )
        + "\n"
    )
    alt_sa2 = ds.with_alt_splicing(gtf_bed, from_spliceai2_tsv(sa2_tsv))
    out_sa2 = alt_sa2[1, :]
    # S0 hap0 gets jxn_gain (1059 -> 1320), skipping exon 1 -> len = 60 + 80 = 140
    assert len(_first_seq(out_sa2[0, 0])) == 140
    # S1 hap0 has no variant -> canonical -> len = 60 + 60 + 80 = 200
    assert len(_first_seq(out_sa2[1, 0])) == 200

    # 6. from_table(coord_space="genomic") for junctions on both + and - strands
    jxn_df = pl.DataFrame(
        {
            "chrom": ["chr2", "chr2"],
            "intron_start": pl.Series([1060, 1220], dtype=pl.Int32),
            "intron_end": pl.Series([1160, 1320], dtype=pl.Int32),
            "condition": ["agnostic", "agnostic"],
            "score": pl.Series([8.0, 8.0], dtype=pl.Float32),
        }
    )
    jxn_meta = SpliceMetadata(
        model_id="genomic-jxn",
        score_scale=ScoreScale.LOGIT,
        coord_space="genomic",
    )
    alt_jxn = ds.with_alt_splicing(
        gtf_bed, from_table(jxn_df, kind="junctions", metadata=jxn_meta)
    )
    # '+' strand tx2_p: both introns spliced -> 60 + 60 + 80 = 200
    assert len(alt_jxn[1, 0][0].tobytes()) == 200
    # '-' strand tx2_m: both introns spliced -> 80 + 60 + 60 = 200
    assert len(alt_jxn[2, 0][0].tobytes()) == 200

    # 7. predict_splicing -> from_zarr (when zarr installed) / from_table round-trip (sites + junctions)
    import importlib.util

    if importlib.util.find_spec("zarr") is not None:
        zarr_out = tmp_path / "roundtrip.zarr"
        predict_splicing(ds, _DummyJxnPredictor(), zarr_out, format="zarr")
        zsrc = from_zarr(zarr_out)
        zpreds = zsrc.fetch(
            np.array([[1, 1000, 1400]], dtype=np.int32),
            contig_names=ds.contigs,
            samples=ds.samples,
            ploidy=2,
        )
        assert len(zpreds) == 4
        assert zpreds[0].junctions is not None
        assert zpreds[0].junctions.intron_starts.tolist() == [1060, 1220]
        assert zpreds[0].sites is not None

    pq_out = tmp_path / "roundtrip.parquet"
    predict_splicing(ds, _DummyJxnPredictor(), pq_out, format="parquet")
    pq_df = pl.read_parquet(pq_out)
    assert {"intron_start", "intron_end", "score", "donor"}.issubset(pq_df.columns)


class _DummyJxnPredictor:
    def __init__(self) -> None:
        self._meta = SpliceMetadata(
            model_id="dummy-jxn",
            score_scale=ScoreScale.LOGIT,
            conditions=("agnostic",),
            coord_space="genomic",
        )

    @property
    def metadata(self) -> SpliceMetadata:
        return self._meta

    @property
    def context_flank(self) -> int:
        return 0

    def predict(self, seqs, strands, *, conditions=None):
        from genvarloader._splicing._ir import JunctionEdges, SiteSignals

        out = []
        for _ in seqs:
            donor = np.zeros((1, 2), dtype=np.float32)
            donor[0, :] = 5.0
            sites = SiteSignals(
                donor=donor,
                positions=np.array([1059, 1219], dtype=np.int32),
            )
            jxns = JunctionEdges(
                intron_starts=np.array([1060, 1220], dtype=np.int32),
                intron_ends=np.array([1160, 1320], dtype=np.int32),
                scores=np.array([[6.0, 6.0]], dtype=np.float32),
            )
            out.append(
                SplicePrediction(metadata=self._meta, sites=sites, junctions=jxns)
            )
        return out
