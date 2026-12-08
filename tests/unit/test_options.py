"""Typed output options passed to ``Dataset.with_seqs`` (``HapOpt``)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import genvarloader as gvl
from tests.dataset import test_svar3_dataset as _fx

src = _fx.src
stores = _fx.stores
written = _fx.written


@pytest.fixture(scope="module")
def svar1_ds(written, src):
    """A small SVAR1-backed dataset with haplotypes and a reference."""
    _, ref = src
    p1, _ = written
    return gvl.Dataset.open(p1, reference=ref)


def test_hapopt_invalid_combos():
    with pytest.raises(ValueError, match="deferred"):
        gvl.HapOpt(device="cpu", deferred=True)
    with pytest.raises(ValueError, match="translate"):
        gvl.HapOpt(translate=True)


def test_hapopt_valid_combos():
    assert gvl.HapOpt() == gvl.HapOpt(device=None, deferred=False, translate=False)
    assert gvl.HapOpt(deferred=True, translate=True).translate


def test_hapopt_device_normalized_to_str():
    torch = pytest.importorskip("torch")
    # A device needs the whole 'gpu' extra; CI's py31x envs have torch only.
    pytest.importorskip("triton")
    opt = gvl.HapOpt(device=torch.device("cpu"))
    assert opt.device == "cpu" and isinstance(opt.device, str)


def test_hapopt_device_requires_gpu_extra(monkeypatch):
    from genvarloader._gpu import _deps

    def _missing():
        raise ImportError("gpu extra missing")

    monkeypatch.setattr(_deps, "_require_gpu_extra", _missing)
    with pytest.raises(ImportError):
        gvl.HapOpt(device="cpu")
    # Deferred alone needs neither torch nor triton.
    gvl.HapOpt(deferred=True)


def test_hapopt_default_equals_haplotypes_string(svar1_ds):
    a = svar1_ds.with_seqs("haplotypes")[0, 0]
    b = svar1_ds.with_seqs(gvl.HapOpt())[0, 0]
    assert np.array_equal(np.asarray(a.data), np.asarray(b.data))


def test_hapopt_sets_haplotypes_kind(svar1_ds):
    ds = svar1_ds.with_seqs("reference").with_seqs(gvl.HapOpt())
    assert ds._seqs_kind == "haplotypes"


def test_hapopt_device_on_svar1_raises(svar1_ds):
    with pytest.raises(ValueError, match="SparseVar3"):
        svar1_ds.with_seqs(gvl.HapOpt(deferred=True))


@pytest.mark.parametrize("kw", ["hap_build", "hap_device", "hap_translate"])
def test_with_settings_rejects_gpu_kwargs(svar1_ds, kw):
    with pytest.raises(TypeError):
        svar1_ds.with_settings(**{kw: None})


# --- VariantsOpt / VarWindowOpt -----------------------------------------------


def _assert_flat_equal(a, b):
    """Every field of two flat variants outputs (incl. ``flank_tokens``) is byte-identical."""
    assert type(a) is type(b)
    assert list(a.fields) == list(b.fields)
    for k in a.fields:
        fa, fb = a.fields[k], b.fields[k]
        assert type(fa) is type(fb), k
        assert fa.shape == fb.shape, k
        for attr in ("data", "byte_data", "offsets", "seq_offsets", "var_offsets"):
            if hasattr(fa, attr):
                va, vb = np.asarray(getattr(fa, attr)), np.asarray(getattr(fb, attr))
                assert va.dtype == vb.dtype, (k, attr)
                assert va.tobytes() == vb.tobytes(), (k, attr)
    assert (a.flank_tokens is None) == (b.flank_tokens is None)
    if a.flank_tokens is not None:
        ta, tb = a.flank_tokens, b.flank_tokens
        assert ta.shape == tb.shape
        assert ta.data.dtype == tb.data.dtype
        assert np.asarray(ta.data).tobytes() == np.asarray(tb.data).tobytes()
        assert np.asarray(ta.offsets).tobytes() == np.asarray(tb.offsets).tobytes()


def test_variantsopt_equals_deprecated_settings(svar1_ds):
    new = svar1_ds.with_seqs(
        gvl.VariantsOpt(flank_length=4, token_alphabet="ACGT", unknown_token=4)
    )
    with pytest.warns(DeprecationWarning):
        old = svar1_ds.with_seqs("variants").with_settings(
            flank_length=4, token_alphabet="ACGT", unknown_token=4
        )
    a = new.with_output_format("flat")[:2, :2]
    b = old.with_output_format("flat")[:2, :2]
    assert a.flank_tokens is not None
    _assert_flat_equal(a, b)


def test_variantsopt_sets_variants_kind(svar1_ds):
    ds = svar1_ds.with_seqs("reference").with_seqs(
        gvl.VariantsOpt(flank_length=4, token_alphabet="ACGT", unknown_token=4)
    )
    assert ds.sequence_type == "variants"


def test_variantsopt_invalid_combos():
    with pytest.raises(ValueError, match="deferred"):
        gvl.VariantsOpt(
            flank_length=2,
            token_alphabet="ACGT",
            unknown_token=4,
            device="cpu",
            deferred=True,
        )
    with pytest.raises(ValueError, match="haplotype"):
        gvl.VariantsOpt(
            flank_length=2,
            token_alphabet="ACGT",
            unknown_token=4,
            flank_source="haplotype",
            deferred=True,
        )
    with pytest.raises(ValueError, match="flank_source"):
        gvl.VariantsOpt(
            flank_length=2,
            token_alphabet="ACGT",
            unknown_token=4,
            flank_source="nope",  # type: ignore[arg-type]
        )


def test_variantsopt_normalizes_alphabet():
    import seqpro as sp

    opt = gvl.VariantsOpt(flank_length=2, token_alphabet=sp.DNA, unknown_token=4)
    assert opt.token_alphabet == b"ACGT"


def test_varwindowopt_deferred_device_invalid():
    with pytest.raises(ValueError):
        gvl.VarWindowOpt(
            flank_length=2,
            token_alphabet="ACGT",
            unknown_token=4,
            device="cpu",
            deferred=True,
        )
    with pytest.raises(ValueError):
        gvl.VarWindowOpt(
            flank_length=2,
            token_alphabet="ACGT",
            unknown_token=4,
            flank_source="haplotype",
            deferred=True,
        )


def test_varwindowopt_has_no_build():
    with pytest.raises(TypeError):
        gvl.VarWindowOpt(
            flank_length=2,
            token_alphabet="ACGT",
            unknown_token=4,
            build="deferred",  # type: ignore[call-arg]
        )


def test_with_seqs_window_opt_positional_deprecated(svar1_ds):
    with pytest.warns(DeprecationWarning):
        svar1_ds.with_seqs(
            "variant-windows",
            gvl.VarWindowOpt(flank_length=2, token_alphabet="ACGT", unknown_token=4),
        )


def test_with_seqs_window_opt_direct(svar1_ds):
    opt = gvl.VarWindowOpt(flank_length=2, token_alphabet="ACGT", unknown_token=4)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        ds = svar1_ds.with_seqs(opt)
    assert ds.sequence_type == "variant-windows"


def test_with_seqs_resets_flank_device_build(svar1_ds):
    from genvarloader._gpu._payload import WindowPayload

    opt = gvl.VariantsOpt(
        flank_length=4, token_alphabet="ACGT", unknown_token=4, deferred=True
    )
    ds = svar1_ds.with_seqs(opt).with_output_format("flat")
    assert isinstance(ds[0, 0], WindowPayload)
    # Any with_seqs call other than a VariantsOpt drops the deferred build.
    assert not isinstance(ds.with_seqs("variants")[0, 0], WindowPayload)


@pytest.mark.parametrize("kw", ["flank_build", "flank_device"])
def test_with_settings_rejects_flank_build_kwargs(svar1_ds, kw):
    with pytest.raises(TypeError):
        svar1_ds.with_settings(**{kw: None})


@pytest.mark.parametrize(
    "kw",
    [
        {"flank_length": 4, "token_alphabet": "ACGT", "unknown_token": 4},
        {"flank_source": "reference"},
    ],
)
def test_with_settings_flank_kwargs_deprecated(svar1_ds, kw):
    with pytest.warns(DeprecationWarning, match="VariantsOpt"):
        svar1_ds.with_seqs("variants").with_settings(**kw)


def _deprecation_records(fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fn()
    return [r for r in w if issubclass(r.category, DeprecationWarning)]


@pytest.mark.parametrize("cls", ["RaggedDataset", "ArrayDataset"])
def test_deprecations_attributed_to_caller(svar1_ds, cls):
    """Deprecations must point at the user's call, not gvl internals.

    ``ArrayDataset``/``RaggedDataset`` override ``with_seqs`` and call
    ``super()``, so a fixed ``stacklevel`` would land inside ``_impl.py`` and
    Python's default filter would hide the warning from scripts.
    """
    ds = svar1_ds if cls == "RaggedDataset" else svar1_ds.with_len(8)
    assert type(ds).__name__ == cls
    opt = gvl.VarWindowOpt(flank_length=2, token_alphabet="ACGT", unknown_token=4)
    calls = [
        lambda: ds.with_seqs("variant-windows", opt),
        # with_settings is not overridden, but pin it too.
        lambda: ds.with_settings(flank_source="reference"),
    ]
    for call in calls:
        recs = _deprecation_records(call)
        assert recs, "expected a DeprecationWarning"
        assert all(r.filename == __file__ for r in recs), [r.filename for r in recs]


_AF_MSG = "min_af/max_af are deprecated and will be removed with SVAR1/SVAR2 support"


def _no_cached_afs(fn):
    """``fn`` with SVAR1's missing-AF error swallowed: this store has no AFs cached."""

    def call():
        try:
            fn()
        except RuntimeError as e:
            assert "AFs" in str(e)

    return call


@pytest.mark.parametrize("kw", [{"min_af": 0.1}, {"max_af": 0.9}, {"min_af": False}])
def test_min_max_af_deprecated(svar1_ds, written, src, stores, kw):
    _, ref = src
    p1, p3 = written
    # SVAR1: with_settings and Dataset.open warn once, attributed to the caller
    # (the warning comes before SVAR1 finds this store has no cached AFs).
    calls = [lambda: svar1_ds.with_settings(**kw)]
    if kw.get("min_af") is not False:
        calls.append(lambda: gvl.Dataset.open(p1, reference=ref, **kw))
    for call in calls:
        recs = _deprecation_records(_no_cached_afs(call))
        assert [str(r.message) for r in recs] == [_AF_MSG]
        assert recs[0].filename == __file__
    # SVAR3 rejects them: at open and in with_settings, written or write-free.
    if kw.get("min_af") is not False:
        with pytest.warns(DeprecationWarning, match="min_af/max_af"):
            with pytest.raises(ValueError, match="not supported for SVAR3"):
                gvl.Dataset.open(p3, reference=ref, **kw)
    for ds3 in (
        gvl.Dataset.open(p3, reference=ref),
        gvl.Dataset.from_svar3(stores[1], _fx._BED, reference=ref),
    ):
        with pytest.warns(DeprecationWarning, match="min_af/max_af"):
            with pytest.raises(ValueError, match="not supported for SVAR3"):
                ds3.with_settings(**kw)


def test_min_max_af_unset_does_not_warn(svar1_ds):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        svar1_ds.with_settings(jitter=0)
