import genvarloader as gvl
from genvarloader import _types
from genvarloader._dataset import _flat_variants


def test_flat_window_types_are_public():
    assert gvl.FlatVariantWindows.__name__ == "FlatVariantWindows"
    assert gvl.FlatWindow.__name__ == "FlatWindow"
    assert "FlatWindow" in gvl.__all__
    assert "FlatVariantWindows" in gvl.__all__


def test_private_aliases_kept_for_back_compat():
    assert _flat_variants._FlatVariantWindows is gvl.FlatVariantWindows
    assert _flat_variants._FlatWindow is gvl.FlatWindow


def test_str_idx_exported():
    assert gvl.StrIdx is _types.StrIdx
    assert "StrIdx" in gvl.__all__
