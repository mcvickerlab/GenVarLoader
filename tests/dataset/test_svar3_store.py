import pytest
from genoray import SparseVar3

from genvarloader.genvarloader import Svar3Store


def test_svar3_store_metadata(svar3_store):
    sv = SparseVar3(svar3_store)
    store = Svar3Store(str(svar3_store), list(sv.contigs))
    assert store.samples() == list(sv.available_samples)
    assert store.ploidy() == sv.ploidy
    assert store.contigs() == sorted(sv.contigs)
    assert store.n_sites(sv.contigs[0]) > 0


def test_svar3_store_unknown_contig(svar3_store):
    sv = SparseVar3(svar3_store)
    store = Svar3Store(str(svar3_store), list(sv.contigs))
    with pytest.raises(KeyError):
        store.n_sites("nope")


def test_svar3_store_defaults_to_every_store_contig(svar3_store):
    sv = SparseVar3(svar3_store)
    store = Svar3Store(str(svar3_store))
    assert store.store_contigs() == list(sv.contigs)
    assert store.contigs() == sorted(sv.contigs)
    for c in sv.contigs:
        assert store.n_sites(c) >= 0
