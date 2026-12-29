from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from genvarloader._splicing._coords import AltSpliceMap, lift_ref_to_hap


class TestLiftRefToHap:
    def test_snp_leaves_coordinates_unchanged(self):
        ref_pos = np.array([100, 105, 110, 119], dtype=np.int32)
        var_starts = np.array([105], dtype=np.int32)
        var_ilens = np.array([0], dtype=np.int32)

        out = lift_ref_to_hap(ref_pos, var_starts, var_ilens, tx_start=100, tx_end=120)
        np.testing.assert_array_equal(out, np.array([0, 5, 10, 19], dtype=np.int32))

    def test_no_variants(self):
        ref_pos = np.array([99, 100, 110, 119, 120], dtype=np.int32)
        empty = np.empty(0, dtype=np.int32)

        out = lift_ref_to_hap(ref_pos, empty, empty, tx_start=100, tx_end=120)
        np.testing.assert_array_equal(
            out, np.array([-1, 0, 10, 19, -1], dtype=np.int32)
        )

    def test_insertion_shifts_downstream_and_keeps_anchor(self):
        # Insertion of 3 bp after anchor base 105: hap_len = 20 + 3 = 23
        ref_pos = np.array([100, 104, 105, 106, 119], dtype=np.int32)
        var_starts = np.array([105], dtype=np.int32)
        var_ilens = np.array([3], dtype=np.int32)

        out = lift_ref_to_hap(ref_pos, var_starts, var_ilens, tx_start=100, tx_end=120)
        np.testing.assert_array_equal(out, np.array([0, 4, 5, 9, 22], dtype=np.int32))

    def test_deletion_spanning_exon_boundary_returns_minus_one(self):
        # Deletion with anchor 105, ilen=-3 deletes genomic bases 106, 107, 108.
        # Suppose an exon boundary sits at 107 -> must map strictly to -1.
        ref_pos = np.array([100, 105, 106, 107, 108, 109, 119], dtype=np.int32)
        var_starts = np.array([105], dtype=np.int32)
        var_ilens = np.array([-3], dtype=np.int32)

        out = lift_ref_to_hap(ref_pos, var_starts, var_ilens, tx_start=100, tx_end=120)
        np.testing.assert_array_equal(
            out, np.array([0, 5, -1, -1, -1, 6, 16], dtype=np.int32)
        )

    def test_deletion_crossing_tx_start(self):
        # Deletion with anchor 99, ilen=-3 deletes 100, 101, 102 inside [100, 120).
        ref_pos = np.array([100, 101, 102, 103, 119], dtype=np.int32)
        var_starts = np.array([99], dtype=np.int32)
        var_ilens = np.array([-3], dtype=np.int32)

        out = lift_ref_to_hap(ref_pos, var_starts, var_ilens, tx_start=100, tx_end=120)
        np.testing.assert_array_equal(
            out, np.array([-1, -1, -1, 0, 16], dtype=np.int32)
        )

    def test_complex_delins_and_multiple_in_cis_indels(self):
        # Transcript [100, 130) (len 30)
        # 1) del at 105, ilen=-3 (deletes 106, 107, 108)
        # 2) ins at 105, ilen=+2 (inserts 2 bp after anchor 105) -> net -1 after 108
        # 3) ins at 115, ilen=+4 (inserts 4 bp after anchor 115) -> net +3 after 115
        # 4) del at 120, ilen=-2 (deletes 121, 122) -> net +1 after 122
        # hap_len = 30 - 3 + 2 + 4 - 2 = 31
        var_starts = np.array([120, 105, 115, 105], dtype=np.int32)  # unsorted input
        var_ilens = np.array([-2, -3, 4, 2], dtype=np.int32)
        ref_pos = np.array(
            [125, 100, 105, 106, 108, 109, 115, 116, 120, 121, 122, 123, 129],
            dtype=np.int32,
        )  # unsorted queries

        out = lift_ref_to_hap(ref_pos, var_starts, var_ilens, tx_start=100, tx_end=130)
        expected = np.array(
            [
                26,  # 125 - 100 + 1
                0,  # 100
                5,  # 105 (anchor)
                -1,  # 106 (deleted)
                -1,  # 108 (deleted)
                8,  # 109 - 100 - 1
                14,  # 115 - 100 - 1 (anchor)
                19,  # 116 - 100 + 3
                23,  # 120 - 100 + 3 (anchor)
                -1,  # 121 (deleted)
                -1,  # 122 (deleted)
                24,  # 123 - 100 + 1
                30,  # 129 - 100 + 1
            ],
            dtype=np.int32,
        )
        np.testing.assert_array_equal(out, expected)

    def test_overlapping_deletions_do_not_double_subtract(self):
        # Transcript [100, 120) (len 20)
        # del1: anchor 105, ilen=-3 (deletes 106, 107, 108)
        # del2: anchor 106, ilen=-4 (deletes 107, 108, 109, 110)
        # Union deleted: {106, 107, 108, 109, 110} (5 bases). hap_len = 15.
        var_starts = np.array([105, 106], dtype=np.int32)
        var_ilens = np.array([-3, -4], dtype=np.int32)
        ref_pos = np.array([105, 106, 108, 109, 110, 111, 119], dtype=np.int32)

        out = lift_ref_to_hap(ref_pos, var_starts, var_ilens, tx_start=100, tx_end=120)
        np.testing.assert_array_equal(
            out, np.array([5, -1, -1, -1, -1, 6, 14], dtype=np.int32)
        )

    def test_reverse_strand_with_indels(self):
        # Transcript [100, 120) (len 20)
        # ins at 104, ilen=+2; del at 110, ilen=-3 (deletes 111, 112, 113)
        # hap_len = 20 + 2 - 3 = 19
        # Forward lifted:
        #   100 -> 0
        #   104 -> 4
        #   105 -> 7
        #   110 -> 12
        #   111, 112, 113 -> -1
        #   114 -> 13
        #   119 -> 18
        # Reversed (hap_len - 1 - pos = 18 - pos):
        #   100 -> 18, 104 -> 14, 105 -> 11, 110 -> 6, 111..113 -> -1, 114 -> 5, 119 -> 0
        var_starts = np.array([104, 110], dtype=np.int32)
        var_ilens = np.array([2, -3], dtype=np.int32)
        ref_pos = np.array([100, 104, 105, 110, 111, 113, 114, 119], dtype=np.int32)

        out = lift_ref_to_hap(
            ref_pos, var_starts, var_ilens, tx_start=100, tx_end=120, reverse=True
        )
        np.testing.assert_array_equal(
            out, np.array([18, 14, 11, 6, -1, -1, 5, 0], dtype=np.int32)
        )

    def test_variants_outside_tx_ignored(self):
        var_starts = np.array([50, 120, 150], dtype=np.int32)
        var_ilens = np.array([5, 3, -4], dtype=np.int32)
        ref_pos = np.array([100, 110, 119], dtype=np.int32)

        out = lift_ref_to_hap(ref_pos, var_starts, var_ilens, tx_start=100, tx_end=120)
        np.testing.assert_array_equal(out, np.array([0, 10, 19], dtype=np.int32))


class TestAltSpliceMap:
    def _make_sample_beds(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        # Two transcripts inside a single gene locus region [1000, 2000) on chr1
        gtf_bed = pl.DataFrame(
            {
                "chrom": ["chr1", "chr1", "chr1", "chr1", "chr1"],
                "chromStart": [1300, 1100, 1600, 1500, 1200],
                "chromEnd": [1400, 1200, 1700, 1580, 1280],
                "strand": ["+", "+", "+", "-", "-"],
                "transcript_id": ["tx1", "tx1", "tx1", "tx2", "tx2"],
                "exon_number": [2, 1, 3, 1, 2],
            }
        )
        region_bed = pl.DataFrame(
            {
                "chrom": ["chr1"],
                "chromStart": [1000],
                "chromEnd": [2000],
                "gene_id": ["g1"],
            }
        )
        return gtf_bed, region_bed

    def test_from_gtf_bed_one_to_many_and_exon_ordering(self):
        gtf_bed, region_bed = self._make_sample_beds()
        smap = AltSpliceMap.from_gtf_bed(gtf_bed, region_bed)

        assert smap.n_transcripts == 2
        np.testing.assert_array_equal(smap.transcript_ids, np.array(["tx1", "tx2"]))
        np.testing.assert_array_equal(smap.tx_to_region, np.array([0, 0]))
        np.testing.assert_array_equal(
            smap.tx_spans, np.array([[1100, 1700], [1200, 1580]], dtype=np.int32)
        )
        np.testing.assert_array_equal(smap.tx_strands, np.array([1, -1], dtype=np.int8))

        # Exons ordered by exon_number
        np.testing.assert_array_equal(
            smap.ref_exon_starts[0], np.array([1100, 1300, 1600], dtype=np.int32)
        )
        np.testing.assert_array_equal(
            smap.ref_exon_ends[0], np.array([1200, 1400, 1700], dtype=np.int32)
        )
        np.testing.assert_array_equal(
            smap.ref_exon_starts[1], np.array([1500, 1200], dtype=np.int32)
        )
        np.testing.assert_array_equal(
            smap.ref_exon_ends[1], np.array([1580, 1280], dtype=np.int32)
        )

    def test_from_gtf_bed_raises_when_transcript_uncontained(self):
        gtf_bed, _ = self._make_sample_beds()
        narrow_region = pl.DataFrame(
            {
                "chrom": ["chr1"],
                "chromStart": [1000],
                "chromEnd": [1650],  # tx1 extends to 1700
            }
        )
        with pytest.raises(ValueError, match="tx1"):
            AltSpliceMap.from_gtf_bed(gtf_bed, narrow_region)

    def test_from_gtf_bed_with_region_id_col(self):
        gtf_bed = pl.DataFrame(
            {
                "chrom": ["chr1", "chr1"],
                "chromStart": [1100, 1400],
                "chromEnd": [1200, 1500],
                "strand": ["+", "+"],
                "transcript_id": ["tx1", "tx2"],
                "exon_number": [1, 1],
                "gene_id": ["g1", "g2"],
            }
        )
        region_bed = pl.DataFrame(
            {
                "chrom": ["chr1", "chr1"],
                "chromStart": [1000, 1000],
                "chromEnd": [2000, 2000],
                "gene_id": ["g1", "g2"],
            }
        )
        smap = AltSpliceMap.from_gtf_bed(gtf_bed, region_bed, region_id_col="gene_id")
        np.testing.assert_array_equal(smap.tx_to_region, np.array([0, 1]))

    def test_subset_to_and_to_full(self):
        gtf_bed, region_bed = self._make_sample_beds()
        smap = AltSpliceMap.from_gtf_bed(gtf_bed, region_bed)

        by_name = smap.subset_to(["tx2"])
        assert by_name.n_transcripts == 1
        np.testing.assert_array_equal(by_name.transcript_ids, np.array(["tx2"]))
        np.testing.assert_array_equal(by_name.tx_to_region, np.array([0]))
        np.testing.assert_array_equal(
            by_name.ref_exon_starts[0], np.array([1500, 1200], dtype=np.int32)
        )
        np.testing.assert_array_equal(
            by_name.ref_exon_ends[0], np.array([1580, 1280], dtype=np.int32)
        )

        by_slice = smap.subset_to(slice(1, 2))
        assert by_slice.n_transcripts == 1
        np.testing.assert_array_equal(by_slice.transcript_ids, np.array(["tx2"]))

        restored = by_name.to_full()
        assert restored.n_transcripts == 2
        np.testing.assert_array_equal(restored.transcript_ids, np.array(["tx1", "tx2"]))

    def test_parse_rows(self):
        gtf_bed, region_bed = self._make_sample_beds()
        smap = AltSpliceMap.from_gtf_bed(gtf_bed, region_bed)

        idxs, out_reshape, squeeze = smap.parse_rows("tx2")
        np.testing.assert_array_equal(idxs, np.array([1]))
        assert out_reshape is None
        assert squeeze is True

        idxs, out_reshape, squeeze = smap.parse_rows(slice(0, 2))
        np.testing.assert_array_equal(idxs, np.array([0, 1]))
        assert out_reshape is None
        assert squeeze is False

        idxs, out_reshape, squeeze = smap.parse_rows(np.array([[0, 1], [1, 0]]))
        np.testing.assert_array_equal(idxs, np.array([0, 1, 1, 0]))
        assert out_reshape == (2, 2)
        assert squeeze is False

        sub = smap.subset_to(["tx2"])
        idxs, out_reshape, squeeze = sub.parse_rows(0)
        np.testing.assert_array_equal(idxs, np.array([1]))
        assert out_reshape is None
        assert squeeze is True

    def test_boolean_mask_subset_to_and_parse_rows(self):
        gtf_bed, region_bed = self._make_sample_beds()
        smap = AltSpliceMap.from_gtf_bed(gtf_bed, region_bed)

        mask = np.array([False, True], dtype=np.bool_)
        sub = smap.subset_to(mask)
        assert sub.n_transcripts == 1
        np.testing.assert_array_equal(sub.transcript_ids, np.array(["tx2"]))

        sub_list = smap.subset_to([False, True])
        np.testing.assert_array_equal(sub_list.transcript_ids, np.array(["tx2"]))

        idxs, out_reshape, squeeze = smap.parse_rows(mask)
        np.testing.assert_array_equal(idxs, np.array([1]))
        assert out_reshape is None
        assert squeeze is False

        idxs_list, out_reshape, squeeze = smap.parse_rows([True, False])
        np.testing.assert_array_equal(idxs_list, np.array([0]))
        assert out_reshape is None
        assert squeeze is False

        with pytest.raises(IndexError, match="Boolean mask"):
            smap.subset_to(np.array([True], dtype=np.bool_))

        with pytest.raises(IndexError, match="Boolean mask"):
            smap.parse_rows(np.array([True, False, True], dtype=np.bool_))

    def test_multiple_containing_regions_picks_first_deterministically(self):
        gtf_bed, _ = self._make_sample_beds()
        region_bed = pl.DataFrame(
            {
                "chrom": ["chr1", "chr1", "chr1"],
                "chromStart": [900, 1000, 1050],
                "chromEnd": [2100, 2000, 1900],
            }
        )
        smap = AltSpliceMap.from_gtf_bed(gtf_bed, region_bed)
        np.testing.assert_array_equal(smap.tx_to_region, np.array([0, 0]))
