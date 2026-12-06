"""``build="deferred"``: ``ds[...]`` returns a CPU ``WindowPayload`` (no torch/triton).

Lives in ``tests/unit`` (not ``tests/gpu``) so it runs in the torch-less py31x CI
envs. The eager CPU path is the oracle for every offset, field and shape.
"""

import pickle
import subprocess
import sys
from dataclasses import fields as dc_fields
from dataclasses import is_dataclass, replace

import genvarloader as gvl
import numpy as np
import pytest
from genvarloader._gpu._payload import WindowPayload

L = 4


@pytest.fixture
def fake_gpu_extra(monkeypatch):
    """Pretend the ``gpu`` extra is installed: these tests only set a device and never
    build on it, and must also run in the py31x envs (torch without triton)."""
    import importlib.util

    real = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name in ("torch", "triton"):
            return object()
        return real(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


@pytest.fixture
def ds(phased_svar_gvl, reference):
    return gvl.Dataset.open(phased_svar_gvl, reference=reference).with_output_format(
        "flat"
    )


def _opt(ref_mode="window", alt_mode="window", **kw):
    return gvl.VarWindowOpt(
        flank_length=L,
        token_alphabet="ACGT",
        unknown_token=4,
        ref=ref_mode,
        alt=alt_mode,
        **kw,
    )


def _slots(obj):
    if is_dataclass(obj):
        return {f.name: getattr(obj, f.name) for f in dc_fields(obj)}
    raise TypeError(type(obj))


def assert_flat_equal(a, b):
    assert type(a) is type(b)
    sa, sb = _slots(a), _slots(b)
    assert sa.keys() == sb.keys()
    for k in sa:
        va, vb = sa[k], sb[k]
        if isinstance(va, np.ndarray):
            assert va.dtype == vb.dtype, k
            np.testing.assert_array_equal(va, vb, err_msg=k)
        else:
            assert va == vb, k


def _assert_payload_equal(a: WindowPayload, b: WindowPayload):
    for f in dc_fields(WindowPayload):
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if isinstance(va, np.ndarray):
            np.testing.assert_array_equal(va, vb)
        elif f.name == "out_offsets":
            assert va.keys() == vb.keys()
            for k in va:
                np.testing.assert_array_equal(va[k], vb[k])
        elif f.name in ("fields", "variants_extra"):
            assert va.keys() == vb.keys()
            for k in va:
                assert_flat_equal(va[k], vb[k])
        else:
            assert va == vb


@pytest.mark.parametrize(
    "ref_mode,alt_mode",
    [
        ("window", "window"),
        ("allele", "window"),
        ("window", "allele"),
        ("allele", "allele"),
    ],
)
@pytest.mark.parametrize("dummy", [None, gvl.DummyVariant()])
def test_payload_offsets_match_cpu(ds, ref_mode, alt_mode, dummy):
    opt = _opt(ref_mode, alt_mode)
    ds = ds.with_settings(dummy_variant=dummy) if dummy is not None else ds
    cpu = ds.with_seqs("variant-windows", opt)[:, :]
    pay = ds.with_seqs("variant-windows", replace(opt, build="deferred"))[:, :]
    assert isinstance(pay, WindowPayload) and pay.shape == cpu.shape
    assert pay.kind == "windows"
    expected_outputs = tuple(
        n
        for n in ("ref_window", "alt_window", "ref", "alt")
        if getattr(cpu, n) is not None
    )
    assert pay.outputs == expected_outputs
    n = len(pay.starts)
    assert len(pay.v_contigs) == len(pay.ilens) == len(pay.is_dummy) == n
    for name in pay.outputs:
        w = getattr(cpu, name)
        assert pay.out_offsets[name].dtype == np.int64
        np.testing.assert_array_equal(pay.out_offsets[name], w.seq_offsets)
        np.testing.assert_array_equal(pay.row_offsets, w.var_offsets)
    assert pay.fields.keys() == cpu.fields.keys()
    for k in cpu.fields:
        assert_flat_equal(pay.fields[k], cpu.fields[k])
    if dummy is None:
        assert not pay.is_dummy.any()
    # Non-dummy starts/ilens are the CPU fields' data.
    real = ~pay.is_dummy
    np.testing.assert_array_equal(
        pay.starts[real], cpu.fields["start"].data[real].astype(np.int32)
    )
    if ref_mode == "allele":
        assert pay.ref_bytes is not None and pay.ref_offsets is not None
    else:
        assert pay.ref_bytes is None and pay.ref_offsets is None
    np.testing.assert_array_equal(
        pay.contig_lengths, np.diff(ds._seqs.reference.offsets)
    )


def test_payload_dummy_rows_flagged(ds):
    dummy = gvl.DummyVariant()
    opt = _opt()
    d = ds.with_settings(dummy_variant=dummy)
    pay = d.with_seqs("variant-windows", replace(opt, build="deferred"))[:, :]
    nodummy = ds.with_seqs("variant-windows", replace(opt, build="deferred"))[:, :]
    n_empty = int((np.diff(nodummy.row_offsets) == 0).sum())
    assert n_empty > 0, "fixture must have empty rows to exercise dummy fill"
    assert int(pay.is_dummy.sum()) == n_empty


def _flank_ds(ds, **kw):
    return ds.with_seqs("variants").with_settings(
        flank_length=L, token_alphabet="ACGT", unknown_token=4, **kw
    )


@pytest.mark.parametrize("dummy", [None, gvl.DummyVariant()])
def test_payload_flank_tokens_variants_kind(ds, dummy):
    base = _flank_ds(ds)
    if dummy is not None:
        base = base.with_settings(dummy_variant=dummy)
    cpu = base[:, :]
    pay = base.with_settings(flank_build="deferred")[:, :]
    assert isinstance(pay, WindowPayload)
    assert pay.kind == "variants"
    assert pay.outputs == ("flank_tokens",)
    assert pay.shape == cpu.shape
    assert np.all(np.diff(pay.out_offsets["flank_tokens"]) == 2 * L)
    assert len(pay.out_offsets["flank_tokens"]) == len(pay.starts) + 1
    np.testing.assert_array_equal(pay.row_offsets, cpu.flank_tokens.offsets)
    assert pay.fields.keys() == cpu.fields.keys()
    assert list(pay.fields) == list(cpu.fields)
    for k in cpu.fields:
        assert_flat_equal(pay.fields[k], cpu.fields[k])


def test_payload_flank_without_flank_length_is_eager(ds):
    """flank_build='deferred' is a no-op when no flank tokens are requested."""
    out = ds.with_seqs("variants").with_settings(flank_build="deferred")[:, :]
    assert not isinstance(out, WindowPayload)


def test_payload_respects_af_filter(tmp_path, source_bed, filtered_svar, reference):
    """The payload uses the AF-compacted variants, so starts line up with fields."""
    out = tmp_path / "af.gvl"
    gvl.write(path=out, bed=source_bed, variants=filtered_svar, overwrite=True)
    base = gvl.Dataset.open(out, reference=reference).with_output_format("flat")
    d = base.with_settings(var_fields=["alt", "ilen", "start", "AF"], min_af=0.3)
    opt = _opt()
    cpu = d.with_seqs("variant-windows", opt)[:, :]
    pay = d.with_seqs("variant-windows", replace(opt, build="deferred"))[:, :]
    np.testing.assert_array_equal(pay.starts, cpu.fields["start"].data)
    np.testing.assert_array_equal(pay.row_offsets, cpu.ref_window.var_offsets)
    np.testing.assert_array_equal(
        pay.out_offsets["ref_window"], cpu.ref_window.seq_offsets
    )
    np.testing.assert_array_equal(
        pay.out_offsets["alt_window"], cpu.alt_window.seq_offsets
    )
    full = base.with_seqs("variant-windows", replace(opt, build="deferred"))[:, :]
    assert len(pay.starts) < len(full.starts), "min_af must drop some variants"


def test_payload_pickles(ds):
    opt = _opt("allele", "window")
    pay = ds.with_settings(dummy_variant=gvl.DummyVariant()).with_seqs(
        "variant-windows", replace(opt, build="deferred")
    )[:, :]
    _assert_payload_equal(pickle.loads(pickle.dumps(pay)), pay)
    fpay = _flank_ds(ds, flank_build="deferred")[:, :]
    _assert_payload_equal(pickle.loads(pickle.dumps(fpay)), fpay)


@pytest.mark.parametrize(
    "idx", [(0, 0), 0, ([0, 1], slice(None)), (slice(None), [0, 1])]
)
def test_payload_index_forms(ds, idx):
    opt = _opt()
    cpu = ds.with_seqs("variant-windows", opt)[idx]
    pay = ds.with_seqs("variant-windows", replace(opt, build="deferred"))[idx]
    assert isinstance(pay, WindowPayload)
    assert pay.shape == cpu.shape
    for k in cpu.fields:
        assert_flat_equal(pay.fields[k], cpu.fields[k])

    fd = _flank_ds(ds)
    fcpu = fd[idx]
    fpay = fd.with_settings(flank_build="deferred")[idx]
    assert fpay.shape == fcpu.shape
    for k in fcpu.fields:
        assert_flat_equal(fpay.fields[k], fcpu.fields[k])


def test_payload_device_routes_through_deferred(ds, fake_gpu_extra):
    # A device build is a deferred CPU payload finished on the device in
    # Dataset.__getitem__ (tests/gpu/test_device_delivery.py covers that step);
    # its deferred copy (what DataLoader workers run) returns the payload.
    opt = _opt()
    dev = ds.with_seqs("variant-windows", replace(opt, device="cuda:0"))
    assert dev._window_device() == "cuda:0"
    deferred = dev._as_deferred()
    assert deferred._window_device() is None
    assert isinstance(deferred[:, :], WindowPayload)
    fdev = _flank_ds(ds, flank_device="cuda:0")
    assert fdev._window_device() == "cuda:0"
    fdeferred = fdev._as_deferred()
    assert fdeferred._window_device() is None
    assert isinstance(fdeferred[:, :], WindowPayload)


def test_payload_no_torch_import(phased_svar_gvl, reference):
    code = f"""
import sys
import genvarloader as gvl
from dataclasses import replace
from genvarloader._gpu._payload import WindowPayload
ref = gvl.Reference.from_path({str(reference.path)!r}, in_memory=False)
ds = gvl.Dataset.open({str(phased_svar_gvl)!r}, reference=ref).with_output_format("flat")
opt = gvl.VarWindowOpt(flank_length=4, token_alphabet="ACGT", unknown_token=4, build="deferred")
pay = ds.with_seqs("variant-windows", opt)[:, :]
assert isinstance(pay, WindowPayload)
assert "triton" not in sys.modules, "triton imported"
print("OK")
"""
    r = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert r.returncode == 0, r.stderr
    assert "OK" in r.stdout


# --- error paths --------------------------------------------------------------


def test_bad_build_raises():
    with pytest.raises(ValueError, match="build"):
        _opt(build="x")


def test_hap_flanks_deferred_raises(fake_gpu_extra):
    with pytest.raises(NotImplementedError, match="haplotype"):
        _opt(flank_source="haplotype", build="deferred")
    with pytest.raises(NotImplementedError, match="haplotype"):
        _opt(flank_source="haplotype", device="cuda")


def test_device_normalized_to_str(fake_gpu_extra):
    class _Dev:
        def __str__(self):
            return "cuda:1"

    assert _opt(device=_Dev()).device == "cuda:1"  # type: ignore[arg-type]


def test_bad_flank_build_raises(ds):
    with pytest.raises(ValueError, match="flank_build"):
        _flank_ds(ds, flank_build="x")


def test_hap_flank_tokens_deferred_raises(ds):
    d = _flank_ds(ds, flank_source="haplotype", flank_build="deferred")
    with pytest.raises(NotImplementedError, match="haplotype"):
        d[:, :]


def test_deferred_flank_tokens_ragged_raises(ds):
    d = _flank_ds(ds, flank_build="deferred").with_output_format("ragged")
    with pytest.raises(ValueError, match="flat"):
        d[:, :]


def test_deferred_windows_ragged_raises(ds):
    d = ds.with_output_format("ragged").with_seqs(
        "variant-windows", _opt(build="deferred")
    )
    with pytest.raises(ValueError, match="flat"):
        d[:, :]


def test_svar2_deferred_raises(phased_svar2_gvl, svar2_slot_reference):
    ds = gvl.Dataset.open(
        phased_svar2_gvl, reference=svar2_slot_reference
    ).with_output_format("flat")
    with pytest.raises(NotImplementedError, match="svar2|SVAR2"):
        ds.with_seqs("variant-windows", _opt(build="deferred"))[0, 0]
    d = _flank_ds(ds, flank_build="deferred")
    with pytest.raises(NotImplementedError, match="svar2|SVAR2"):
        d[0, 0]


def test_tracks_deferred_raises():
    ds = gvl.get_dummy_dataset().with_settings(realign_tracks=False)
    ds = ds.with_output_format("flat")
    with pytest.raises(NotImplementedError, match="[Tt]racks"):
        ds.with_seqs("variant-windows", _opt(build="deferred"))
    with pytest.raises(NotImplementedError, match="[Tt]racks"):
        ds.with_seqs("variants").with_settings(
            flank_length=L,
            token_alphabet="ACGT",
            unknown_token=4,
            flank_build="deferred",
        )


def test_payload_rc_neg_matches_cpu(ds):
    """rc_neg reverse-complements the payload's allele fields exactly like the CPU output."""
    assert (ds.regions["strand"] == "-").any(), "fixture needs '-' strand regions"
    fd = _flank_ds(ds).with_settings(rc_neg=True)
    cpu = fd[:, :]
    # Non-vacuous: rc_neg must actually change at least one allele.
    plain = _flank_ds(ds).with_settings(rc_neg=False)[:, :]
    assert not np.array_equal(
        cpu.fields["alt"].byte_data, plain.fields["alt"].byte_data
    )
    pay = fd.with_settings(flank_build="deferred")[:, :]
    assert list(pay.fields) == list(cpu.fields)
    for k in cpu.fields:
        assert_flat_equal(pay.fields[k], cpu.fields[k])

    wd = ds.with_settings(rc_neg=True)
    opt = _opt("allele", "allele")
    wcpu = wd.with_seqs("variant-windows", opt)[:, :]
    wpay = wd.with_seqs("variant-windows", replace(opt, build="deferred"))[:, :]
    assert wpay.fields.keys() == wcpu.fields.keys()
    for k in wcpu.fields:
        assert_flat_equal(wpay.fields[k], wcpu.fields[k])
