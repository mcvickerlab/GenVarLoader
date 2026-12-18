"""``build_windows``: device-built variant windows / flank tokens vs the CPU oracle.

The oracle is the Rust FFI (``_assemble_variant_buffers_rust``) on random arrays,
and the eager CPU dataset path on ``phased_svar_gvl``. Every token, offset, field
buffer and shape must be byte-identical.
"""

from dataclasses import fields as dc_fields
from dataclasses import replace

import numpy as np
import pytest
import torch

import genvarloader as gvl
from genvarloader._dataset._flat_flanks import build_token_lut
from genvarloader._dataset._flat_variants import (
    _assemble_variant_buffers_rust,
    _FlatVariants,
    FlatVariantWindows,
)
from genvarloader._flat import _Flat
from genvarloader._gpu import GpuReference
from genvarloader._gpu._build import build_windows
from genvarloader._gpu._payload import WindowPayload

_ALT_ALPHABET = np.frombuffer(b"ACGTACGTACGTNacgtRYK", np.uint8)


def _gather(v_idxs, data, offsets):
    lens = np.diff(offsets)[v_idxs]
    off = np.zeros(len(v_idxs) + 1, np.int64)
    np.cumsum(lens, out=off[1:])
    parts = [data[offsets[v] : offsets[v + 1]] for v in v_idxs]
    out = np.concatenate(parts) if parts else np.zeros(0, np.uint8)
    return out.astype(np.uint8), off


def _random_case(ref, seed: int, n_rows: int = 12, n_glob: int = 400):
    """Random global variant tables + a row-grouped selection over ``ref``.

    The interpreter launches one program per selected variant, so ``n_rows`` is
    the main cost knob (~35 ms/program); 12 rows still hit every edge (empty rows, contig-edge
    starts, empty ALTs) while the slow tier uses 120.
    """
    rng = np.random.default_rng(seed)
    ctg_len = np.diff(ref.offsets)
    g_contigs = rng.integers(0, len(ctg_len), n_glob).astype(np.int32)
    lens = ctg_len[g_contigs]
    starts = (rng.integers(-5, lens + 5)).astype(np.int32)
    # Pin a few starts to contig edges.
    edge = rng.random(n_glob) < 0.15
    starts[edge] = rng.choice([-1, 0, 1], edge.sum()) + np.where(
        rng.random(edge.sum()) < 0.5, 0, lens[edge] - 1
    )
    ilens = rng.integers(-40, 6, n_glob).astype(np.int32)
    alt_lens = rng.integers(0, 61, n_glob)
    # Some empty ALTs with ilen < 0 (anchored deletions) and with ilen >= 0.
    alt_lens[rng.random(n_glob) < 0.15] = 0
    alt_off = np.zeros(n_glob + 1, np.int64)
    np.cumsum(alt_lens, out=alt_off[1:])
    alt = rng.choice(_ALT_ALPHABET, int(alt_off[-1])).astype(np.uint8)
    ref_lens = rng.integers(1, 30, n_glob)
    ref_off = np.zeros(n_glob + 1, np.int64)
    np.cumsum(ref_lens, out=ref_off[1:])
    ref_b = rng.choice(_ALT_ALPHABET, int(ref_off[-1])).astype(np.uint8)

    counts = rng.integers(0, 9, n_rows)
    counts[rng.random(n_rows) < 0.25] = 0  # rows with 0 variants
    row_offsets = np.zeros(n_rows + 1, np.int64)
    np.cumsum(counts, out=row_offsets[1:])
    v_idxs = rng.integers(0, n_glob, int(row_offsets[-1])).astype(np.int32)
    return dict(
        g_contigs=g_contigs,
        starts=starts,
        ilens=ilens,
        alt=alt,
        alt_off=alt_off,
        ref_b=ref_b,
        ref_off=ref_off,
        row_offsets=row_offsets,
        v_idxs=v_idxs,
    )


def _payload(c, kind, outputs, L, lut, unk, ref, ref_alleles: bool):
    v = c["v_idxs"]
    alt_b, alt_o = _gather(v, c["alt"], c["alt_off"])
    ref_b = ref_o = None
    if ref_alleles:
        ref_b, ref_o = _gather(v, c["ref_b"], c["ref_off"])
    n_rows = len(c["row_offsets"]) - 1
    starts = c["starts"][v]
    return WindowPayload.from_arrays(
        kind=kind,
        outputs=outputs,
        flank_length=L,
        lut=lut,
        pad_char=ref.pad_char,
        unknown_token=unk,
        contig_lengths=np.diff(ref.offsets),
        v_contigs=c["g_contigs"][v],
        starts=starts,
        ilens=c["ilens"][v],
        row_offsets=c["row_offsets"],
        fields={"start": _Flat(starts, c["row_offsets"], (n_rows, None))},
        alt_bytes=alt_b if kind == "windows" else None,
        alt_offsets=alt_o if kind == "windows" else None,
        ref_bytes=ref_b,
        ref_offsets=ref_o,
    )


def _ffi(c, mode, ref_mode, alt_mode, L, lut, ref, want_flank=False):
    return _assemble_variant_buffers_rust(
        mode,
        c["v_idxs"],
        c["row_offsets"],
        c["alt"],
        c["alt_off"],
        c["ref_b"],
        c["ref_off"],
        False,
        want_flank,
        ref_mode,
        alt_mode,
        L,
        lut,
        c["g_contigs"][c["v_idxs"]],
        c["starts"],
        c["ilens"],
        ref.reference,
        ref.offsets,
        ref.pad_char,
    )


def _tok_dtype(unk):
    return torch.uint8 if unk <= 255 else torch.int32


def _check_matches_ffi(device, ref, L, ref_mode, alt_mode, unk, n_rows):
    lut, _ = build_token_lut("ACGT", unk)
    c = _random_case(ref, seed=L * 31 + ref_mode * 7 + alt_mode + unk, n_rows=n_rows)
    cpu = _ffi(c, 1, ref_mode, alt_mode, L, lut, ref)
    outputs = tuple(
        n
        for n, on in (
            ("ref_window", ref_mode == 1),
            ("alt_window", alt_mode == 1),
            ("ref", ref_mode == 2),
            ("alt", alt_mode == 2),
        )
        if on
    )
    assert set(outputs) == set(cpu)
    pay = _payload(c, "windows", outputs, L, lut, unk, ref, ref_mode == 2)
    gref = GpuReference.from_reference(ref, device, cache=False)
    out = build_windows(pay, gref)
    assert isinstance(out, FlatVariantWindows)
    for name, (data, off) in cpu.items():
        w = getattr(out, name)
        assert w.data.dtype == _tok_dtype(unk)
        assert w.data.device.type == device
        np.testing.assert_array_equal(w.data.cpu().numpy(), data, err_msg=name)
        np.testing.assert_array_equal(w.seq_offsets.cpu().numpy(), off)
        np.testing.assert_array_equal(w.var_offsets.cpu().numpy(), c["row_offsets"])
        assert w.shape == (len(c["row_offsets"]) - 1, None, None)


# Default grid: every L / (ref, alt) mode / unk value appears at least once, with
# every mode pair and both unk values covered; the exhaustive grid is slow-tier.
@pytest.mark.parametrize(
    "L,ref_mode,alt_mode,unk",
    [
        (0, 1, 1, 4),
        (1, 2, 1, 300),
        (16, 1, 2, 4),
        (128, 2, 2, 300),
        (16, 2, 2, 4),
        (1, 1, 1, 300),
    ],
)
def test_matches_ffi_random(device, ref, L, ref_mode, alt_mode, unk):
    _check_matches_ffi(device, ref, L, ref_mode, alt_mode, unk, n_rows=12)


@pytest.mark.slow
@pytest.mark.parametrize("L", [0, 1, 16, 128])
@pytest.mark.parametrize("ref_mode,alt_mode", [(1, 1), (2, 1), (1, 2), (2, 2)])
@pytest.mark.parametrize("unk", [4, 300])
def test_matches_ffi_random_full(device, ref, L, ref_mode, alt_mode, unk):
    _check_matches_ffi(device, ref, L, ref_mode, alt_mode, unk, n_rows=120)


@pytest.mark.parametrize("L,unk", [(1, 4), (16, 300), (128, 4)])
def test_flank_tokens_match_ffi_random(device, ref, L, unk):
    lut, _ = build_token_lut("ACGT", unk)
    c = _random_case(ref, seed=1000 + L + unk)
    cpu = _ffi(c, 0, 0, 0, L, lut, ref, want_flank=True)
    data, off = cpu["flank_tokens"]
    pay = _payload(c, "variants", ("flank_tokens",), L, lut, unk, ref, False)
    gref = GpuReference.from_reference(ref, device, cache=False)
    out = build_windows(pay, gref)
    assert isinstance(out, _FlatVariants)
    ft = out.flank_tokens
    assert ft.data.dtype == _tok_dtype(unk)
    np.testing.assert_array_equal(ft.data.cpu().numpy(), data)
    np.testing.assert_array_equal(ft.offsets.cpu().numpy(), off)
    assert ft.shape == (len(c["row_offsets"]) - 1, None, 2 * L)


def test_empty_batch(device, ref):
    lut, _ = build_token_lut("ACGT", 4)
    c = _random_case(ref, seed=7)
    c["row_offsets"] = np.zeros(6, np.int64)
    c["v_idxs"] = np.zeros(0, np.int32)
    gref = GpuReference.from_reference(ref, device, cache=False)
    for ref_mode, alt_mode in [(1, 1), (2, 2)]:
        cpu = _ffi(c, 1, ref_mode, alt_mode, 8, lut, ref)
        outputs = tuple(
            n
            for n in ("ref_window", "alt_window", "ref", "alt")
            if n in cpu  # CPU attribute order
        )
        out = build_windows(
            _payload(c, "windows", outputs, 8, lut, 4, ref, ref_mode == 2), gref
        )
        for name, (_, off) in cpu.items():
            w = getattr(out, name)
            assert w.data.numel() == 0
            np.testing.assert_array_equal(w.seq_offsets.cpu().numpy(), off)
            np.testing.assert_array_equal(w.var_offsets.cpu().numpy(), np.zeros(6))
    cpu = _ffi(c, 0, 0, 0, 8, lut, ref, want_flank=True)
    out = build_windows(
        _payload(c, "variants", ("flank_tokens",), 8, lut, 4, ref, False), gref
    )
    assert out.flank_tokens.data.numel() == 0
    np.testing.assert_array_equal(
        out.flank_tokens.offsets.cpu().numpy(), cpu["flank_tokens"][1]
    )


# --- dataset parity -----------------------------------------------------------


@pytest.fixture(scope="module")
def gpu_ref(reference, device):
    return GpuReference.from_reference(reference, device, cache=False)


@pytest.fixture(scope="module")
def ds(phased_svar_gvl, reference):
    return gvl.Dataset.open(phased_svar_gvl, reference=reference).with_output_format(
        "flat"
    )


def _to_np(x):
    return x.cpu().numpy() if isinstance(x, torch.Tensor) else x


def _assert_obj_equal(dev, cpu, device, what):
    assert type(dev) is type(cpu), what
    for f in dc_fields(cpu):
        a, b = getattr(dev, f.name), getattr(cpu, f.name)
        if isinstance(b, np.ndarray):
            assert isinstance(a, torch.Tensor), f"{what}.{f.name}"
            assert a.device.type == device
            a = a.cpu().numpy()
            assert a.dtype == b.dtype, f"{what}.{f.name}"
            np.testing.assert_array_equal(a, b, err_msg=f"{what}.{f.name}")
        else:
            assert a == b, f"{what}.{f.name}"


def _assert_fields_equal(dev_fields, cpu_fields, device):
    assert list(dev_fields) == list(cpu_fields)
    for k in cpu_fields:
        _assert_obj_equal(dev_fields[k], cpu_fields[k], device, k)


def _opt(ref_mode, alt_mode, L, **kw):
    return gvl.VarWindowOpt(
        flank_length=L,
        token_alphabet="ACGT",
        unknown_token=4,
        ref=ref_mode,
        alt=alt_mode,
        **kw,
    )


def _check_dataset_parity(
    ds, gpu_ref, device, ref_mode, alt_mode, dummy, unphased_union, L
):
    settings = dict(dummy_variant=dummy, unphased_union=unphased_union)
    opt = _opt(ref_mode, alt_mode, L)
    cpu = ds.with_seqs(opt).with_settings(**settings)[:, :]
    pay = ds.with_seqs(replace(opt, deferred=True))
    pay = pay.with_settings(**settings)[:, :]
    out = pay.to_device(gpu_ref)
    assert isinstance(out, FlatVariantWindows)
    assert out.shape == cpu.shape
    for name in ("ref_window", "alt_window", "ref", "alt"):
        w, cw = getattr(out, name), getattr(cpu, name)
        assert (w is None) == (cw is None), name
        if cw is not None:
            _assert_obj_equal(w, cw, device, name)
    assert isinstance(next(iter(out._present().values())).data, torch.Tensor)
    _assert_fields_equal(out.fields, cpu.fields, device)

    # Flank tokens on the plain-variants output.
    fopt = gvl.VariantsOpt(flank_length=L, token_alphabet="ACGT", unknown_token=4)
    fcpu = ds.with_seqs(fopt).with_settings(**settings)[:, :]
    fd = ds.with_seqs(replace(fopt, deferred=True)).with_settings(**settings)
    fout = fd[:, :].to_device(gpu_ref)
    assert isinstance(fout, _FlatVariants)
    assert fout.shape == fcpu.shape
    _assert_obj_equal(fout.flank_tokens, fcpu.flank_tokens, device, "flank_tokens")
    _assert_fields_equal(fout.fields, fcpu.fields, device)


_MODES = [
    ("window", "window"),
    ("allele", "window"),
    ("window", "allele"),
    ("allele", "allele"),
]
_DUMMY = gvl.DummyVariant()


# Default: every value of every axis (store, L, union, dummy, ref/alt mode) appears
# in at least two cases and each store sees all four mode pairs; the full cross
# product runs in the slow tier.
@pytest.mark.parametrize(
    "which,L,unphased_union,dummy,ref_mode,alt_mode",
    [
        ("ds", 4, False, None, "window", "window"),
        ("ds", 16, True, _DUMMY, "allele", "window"),
        ("ds", 4, True, None, "window", "allele"),
        ("ds", 16, False, _DUMMY, "allele", "allele"),
        ("ds3", 16, True, None, "window", "window"),
        ("ds3", 4, False, _DUMMY, "allele", "window"),
        ("ds3", 16, False, None, "window", "allele"),
        ("ds3", 4, True, _DUMMY, "allele", "allele"),
    ],
)
def test_dataset_parity(
    which, request, gpu_ref, device, ref_mode, alt_mode, dummy, unphased_union, L
):
    ds = request.getfixturevalue(which)
    _check_dataset_parity(
        ds, gpu_ref, device, ref_mode, alt_mode, dummy, unphased_union, L
    )


@pytest.mark.slow
@pytest.mark.parametrize("L", [4, 16])
@pytest.mark.parametrize("unphased_union", [False, True])
@pytest.mark.parametrize("dummy", [None, _DUMMY])
@pytest.mark.parametrize("ref_mode,alt_mode", _MODES)
@pytest.mark.parametrize("which", ["ds", "ds3"])
def test_dataset_parity_full(
    which, request, gpu_ref, device, ref_mode, alt_mode, dummy, unphased_union, L
):
    ds = request.getfixturevalue(which)
    _check_dataset_parity(
        ds, gpu_ref, device, ref_mode, alt_mode, dummy, unphased_union, L
    )


@pytest.mark.parametrize("idx", [(0, 0), 0, ([0, 1], slice(None))])
def test_dataset_parity_index_forms(ds, gpu_ref, device, idx):
    d = ds.with_settings(dummy_variant=gvl.DummyVariant())
    opt = _opt("window", "window", 4)
    cpu = d.with_seqs(opt)[idx]
    out = d.with_seqs(replace(opt, deferred=True))[idx]
    out = out.to_device(gpu_ref)
    assert out.shape == cpu.shape
    for name in ("ref_window", "alt_window"):
        _assert_obj_equal(getattr(out, name), getattr(cpu, name), device, name)
    _assert_fields_equal(out.fields, cpu.fields, device)


def test_reference_mismatch_raises(ds, ref, device):
    pay = ds.with_seqs(_opt("window", "window", 4, deferred=True))[:, :]
    other = GpuReference.from_reference(ref, device, cache=False)
    with pytest.raises(ValueError, match="contig"):
        build_windows(pay, other)


def test_device_object_numpy_helpers_raise(ds, gpu_ref):
    opt = _opt("window", "window", 4, deferred=True)
    out = ds.with_seqs(opt)[:, :].to_device(gpu_ref)
    with pytest.raises(TypeError):
        out.ref_window.to_ragged()
    with pytest.raises(TypeError):
        out.ref_window[0]
    with pytest.raises(TypeError):
        out.ref_window[0:1]
    with pytest.raises(TypeError):
        out[0:1]
    with pytest.raises(TypeError):
        out.to_ragged()
    with pytest.raises(TypeError):
        out.fill_empty_groups(gvl.DummyVariant(), 4, 4)
    n = out.shape[0]
    assert out.reshape((n, 2)).shape == (n, 2, None)
    assert out.reshape((n, 2)).ref_window.shape == (n, 2, None, None)
    assert out.reshape((n * 2, 1)).squeeze().shape == (n * 2, None)

    fd = ds.with_seqs(
        gvl.VariantsOpt(
            flank_length=4, token_alphabet="ACGT", unknown_token=4, deferred=True
        )
    )
    fout = fd[:, :].to_device(gpu_ref)
    with pytest.raises(TypeError):
        fout.to_ragged()
    with pytest.raises(TypeError):
        fout[0:1]
    with pytest.raises(TypeError):
        fout.fill_empty_groups(gvl.DummyVariant(), 4)
    assert fout.reshape((n * 2, 1)).squeeze().flank_tokens.shape == (n * 2, None, 8)


def test_torch_dtype_old_torch_fallback(monkeypatch):
    """torch<2.3 has no uint16/uint32/uint64: stage those as same-width signed ints."""
    from genvarloader._gpu import _build

    real = torch.from_numpy

    def old_from_numpy(a):
        if a.dtype.kind == "u" and a.dtype.itemsize > 1:
            raise TypeError(f"can't convert np.ndarray of type numpy.{a.dtype}")
        return real(a)

    assert _build._torch_dtype(np.dtype(np.int32)) == torch.int32
    monkeypatch.setattr(torch, "from_numpy", old_from_numpy)
    assert _build._torch_dtype(np.dtype(np.uint8)) == torch.uint8
    assert _build._torch_dtype(np.dtype(np.uint16)) == torch.int16
    assert _build._torch_dtype(np.dtype(np.uint32)) == torch.int32
    assert _build._torch_dtype(np.dtype(np.uint64)) == torch.int64


# --- staging: lifetime and reuse safety ----------------------------------------


def _windows_case(ref, seed, unk=4, L=16, n_rows=6):
    lut, _ = build_token_lut("ACGT", unk)
    c = _random_case(ref, seed=seed, n_rows=n_rows)
    cpu = _ffi(c, 1, 1, 1, L, lut, ref)
    # The payload gets its own copies so tests may clobber them.
    own = {k: v.copy() for k, v in c.items()}
    pay = _payload(
        own, "windows", ("ref_window", "alt_window"), L, lut, unk, ref, False
    )
    return c, cpu, pay


def _assert_matches(out, c, cpu):
    for name, (data, off) in cpu.items():
        w = getattr(out, name)
        np.testing.assert_array_equal(w.data.cpu().numpy(), data, err_msg=name)
        np.testing.assert_array_equal(w.seq_offsets.cpu().numpy(), off)
        np.testing.assert_array_equal(w.var_offsets.cpu().numpy(), c["row_offsets"])
    np.testing.assert_array_equal(
        out.fields["start"].data.cpu().numpy(), c["starts"][c["v_idxs"]]
    )


def test_live_outputs_survive_later_builds(device, ref):
    """Outputs of earlier builds stay correct while later builds reuse staging."""
    gref = GpuReference.from_reference(ref, device, cache=False)
    cases = [_windows_case(ref, seed=s) for s in range(3)]
    outs = [build_windows(pay, gref) for _, _, pay in cases]
    # Cycle more builds (of different sizes) through any reused staging memory.
    for _, _, pay in reversed(cases):
        build_windows(pay, gref)
    for (c, cpu, _), out in zip(cases, outs):
        _assert_matches(out, c, cpu)


def test_host_payload_reusable_after_build(device, ref):
    """``build_windows`` never reads host payload memory after it returns."""
    gref = GpuReference.from_reference(ref, device, cache=False)
    c, cpu, pay = _windows_case(ref, seed=11)
    out = build_windows(pay, gref)
    host = [pay.v_contigs, pay.starts, pay.ilens, pay.row_offsets, pay.alt_bytes]
    host += [*pay.out_offsets.values(), pay.fields["start"].data]
    for a in host:
        a[...] = 0
    _assert_matches(out, c, cpu)


def test_shared_host_arrays_share_one_device_tensor(device, ref):
    """Host arrays that alias each other are staged once, as the CPU output shares them."""
    gref = GpuReference.from_reference(ref, device, cache=False)
    c, cpu, pay = _windows_case(ref, seed=12)
    start = pay.fields["start"]
    rows = pay.row_offsets
    pay = replace(
        pay,
        fields={
            "start": _Flat(start.data, rows, start.shape),
            "start2": _Flat(start.data, rows, start.shape),
        },
    )
    out = build_windows(pay, gref)
    s1, s2 = out.fields["start"], out.fields["start2"]
    assert s1.data.data_ptr() == s2.data.data_ptr()
    assert s1.offsets.data_ptr() == s2.offsets.data_ptr()
    assert out.ref_window.var_offsets.data_ptr() == s1.offsets.data_ptr()
    _assert_matches(out, c, cpu)


@pytest.mark.parametrize(
    "dtypes",
    [
        (np.uint8, np.int64, np.bool_, np.int32),
        (np.bool_, np.float32, np.int16, np.float64, np.uint8),
    ],
)
def test_stager_round_trip(device, dtypes):
    """Mixed dtypes, sizes and shapes come back byte-identical and correctly typed."""
    from genvarloader._gpu._build import _Stager

    rng = np.random.default_rng(0)
    arrays = []
    for i, dt in enumerate(dtypes):
        shape = (i + 1, 3) if i % 2 else (2 * i + 1,)
        vals = rng.integers(0, 100, shape)
        arrays.append((vals % 2 if dt == np.bool_ else vals).astype(dt))
    arrays.append(np.zeros(0, np.int64))
    stage = _Stager()
    keys = [stage.add(a) for a in arrays]
    dev = stage.to(torch.device(device))
    for a, k in zip(arrays, keys):
        t = dev(k)
        assert tuple(t.shape) == a.shape
        assert t.device.type == device
        np.testing.assert_array_equal(t.cpu().numpy(), a)
        assert t.cpu().numpy().dtype == a.dtype
