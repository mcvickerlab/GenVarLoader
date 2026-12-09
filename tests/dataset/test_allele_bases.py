"""Public per-(region, sample) variant measures: paired ``n_variants`` and ``n_allele_bases``."""

import numpy as np
import pytest

import genvarloader as gvl


def _oracle(ds, alleles: str) -> np.ndarray:
    """Allele bases per (region, sample) from the reconstructed variants output."""
    vds = ds.with_seqs("variants").with_output_format("ragged")
    n_r, n_s = ds.shape
    out = np.zeros((n_r, n_s), np.int64)
    for r in range(n_r):
        for s in range(n_s):
            ilen = np.asarray(vds[r, s].ilen.data, np.int64)
            ref = 1 + np.maximum(-ilen, 0)
            alt = 1 + np.maximum(ilen, 0)
            out[r, s] = {
                "ref": ref.sum(),
                "alt": alt.sum(),
                "ref+alt": ref.sum() + alt.sum(),
            }[alleles]
    return out


@pytest.fixture
def svar1_ds(phased_svar_gvl, reference):
    return gvl.Dataset.open(phased_svar_gvl, reference=reference)


@pytest.fixture
def svar2_ds(phased_svar2_gvl, svar2_slot_reference):
    return gvl.Dataset.open(phased_svar2_gvl, reference=svar2_slot_reference)


@pytest.mark.parametrize("alleles", ["ref+alt", "ref", "alt"])
@pytest.mark.parametrize("which", ["svar1_ds", "svar2_ds"])
def test_n_allele_bases_matches_reconstruction(which, alleles, request):
    ds = request.getfixturevalue(which)
    expected = _oracle(ds, alleles)
    assert expected.sum() > 0, "fixture should carry variants"
    got = ds.n_allele_bases(alleles=alleles)
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("which", ["svar1_ds", "svar2_ds"])
def test_n_allele_bases_indexing_follows_getitem(which, request):
    ds = request.getfixturevalue(which)
    full = ds.n_allele_bases()
    n_r, n_s = ds.shape
    rng = np.random.default_rng(0)
    r_idx = rng.integers(0, n_r, 7)
    s_idx = rng.integers(0, n_s, 7)
    # paired, not outer product
    np.testing.assert_array_equal(ds.n_allele_bases(r_idx, s_idx), full[r_idx, s_idx])
    # scalar item
    assert ds.n_allele_bases(1, 0) == full[1, 0]
    # subset view indexes in view coordinates
    sub = ds.subset_to(regions=[n_r - 1, 0])
    np.testing.assert_array_equal(sub.n_allele_bases(), full[[n_r - 1, 0]])


def test_n_variants_paired_indexing(svar1_ds):
    full = svar1_ds.n_variants()
    n_r, n_s = svar1_ds.shape
    r_idx = np.array([0, n_r - 1, 1])
    s_idx = np.array([n_s - 1, 0, 0])
    paired = svar1_ds.n_variants(r_idx, s_idx)
    assert paired.shape == (3, full.shape[-1])
    np.testing.assert_array_equal(paired, full[r_idx, s_idx])


def test_n_allele_bases_unphased_union_is_ploidy_sum(svar1_ds):
    folded = svar1_ds.with_seqs("variants").with_settings(unphased_union=True)
    np.testing.assert_array_equal(folded.n_allele_bases(), svar1_ds.n_allele_bases())


def test_n_allele_bases_errors(svar1_ds):
    with pytest.raises(ValueError, match="alleles"):
        svar1_ds.n_allele_bases(alleles="both")  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        gvl.get_dummy_dataset(spliced=True).n_allele_bases()
