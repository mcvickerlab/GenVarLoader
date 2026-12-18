# Streaming track extension parity (#398, #376)

Status: decided. Issues:
[#398](https://github.com/mcvickerlab/GenVarLoader/issues/398),
[#376](https://github.com/mcvickerlab/GenVarLoader/issues/376).

## The quantity in question

A written dataset stores each region's track intervals out to a per-region
**stored extent** `E_r`, not to the BED end:

- `max_jitter=J` widens the BED by `J` on both sides before anything else.
- `extend_to_length=True` (the `gvl.write` default) keeps reading variants past
  the end until every haplotype reaches the region length; `E_r` becomes the end
  of the *last kept variant* over **all samples and haplotypes** (SVAR1: the
  variant with the greatest index, `_write.py::_write_from_svar`; VCF/PGEN:
  `_region_ends_from_list`; SVAR3: `svar3_fetch_ends`, whose own doc notes it is
  not even a plain max over haplotypes).
- Otherwise `E_r = max(end_r, end of the last overlapping variant)`.

Re-aligned track values past `E_r` are zero. The extent only affects output when
a re-aligned haplotype consumes reference past the region end, i.e. a fixed
`with_len(L)` larger than a deletion-shrunk haplotype's natural length. The
ragged output never reaches it (`shift_and_realign_track_core` caps the last
reference index at `region_len - 1`).

## #398: fixed

Streaming queried tracks out to `t_ends_ext = t_ends + max_del`. The writer
never does, so streaming had real signal where the written path zero-pads.
`t_ends_ext` was dead code on the ragged path and wrong on the fixed-length
path; it is removed, tracks are queried over `[start, end)` only, and
`mixed_realign_window` returns just the realign state. With
`extend_to_length=False, max_jitter=None` streaming now matches the written path
byte-for-byte for every `L` (SVAR1 on the 20 bp fixture, VCF/BCF and PGEN on the record
fixture at `L = 78, 79, 80`; SVAR2 rejects `with_len` with tracks). The reason this case is exact: a variant overlapping
the region contributes non-deleted bases only before the region end, so
`E_r = end_r` is observationally equivalent to the writer's extent.

## #376: decision

**Do not reproduce `E_r` for `extend_to_length=True` / `max_jitter>0`.**
Streaming keeps `E_r = end_r` and zero-fills the tail. This is a documented,
deliberate difference.

What is exact regardless: ragged output, and any fixed `L` that does not exceed
every haplotype's natural length (tested for `extend_to_length` x `max_jitter`
combinations on SVAR1 and VCF, `tests/dataset/test_streaming_tracks_extend.py`).
The only difference is in tail positions of cells with `L` above the natural
length: the written path has real signal up to `E_r`, streaming has zeros. The
test pins that streaming is exactly zero there and that nothing else differs.

### Cost of exact parity (measured)

Synthetic cohort: 2000 samples, 20k variants (70% SNP, 30% indel) on a 4 Mb
contig, 1 kb regions, 120-core host.

| Operation | Cost |
| --- | --- |
| SVAR1 `_find_starts_ends_with_length`, all 2000 samples | 0.22 ms/region (0.9 s for 4000 regions); 100k regions ~22 s |
| same, 100-sample chunk | 0.016 ms/region |
| VCF genotype decode, all 2000 samples | 84 ms/region; 100k regions ~2.3 h |

- Exact `E_r` needs *all* samples' kept variants per region, whereas a streaming
  window only holds a sample chunk. The result is just an `(R,)` int32 array, so
  residency is not the problem; the pass is.
- For SVAR1/SVAR3 the pass is offset-only (no genotype decode) and would be
  affordable (~20 s per 100k regions at 2000 samples, could be lazy per region).
- For VCF/BCF/PGEN it is a **full genotype pass** (hours at cohort scale), which
  is exactly what a write-free design exists to avoid.
- SVAR2 has no fixed-length track path at all.

Doing it for only the offset-based backends would make the same call return
different bytes depending on the source format, and would copy a writer artifact
(a cohort-dependent, not-a-plain-max cutoff past which the written path
zero-pads) rather than a meaningful quantity. A uniform, window-independent
rule (`E_r = end_r`) is the cheapest correct alternative: deterministic, no
construction cost, identical across backends.

### What would change this

If a user needs byte parity with an `extend_to_length=True` dataset at
`L` above the natural length, write the oracle with `extend_to_length=False,
max_jitter=None`, or open it with `L` at or below the shortest natural length.
An SVAR1/SVAR3-only lazy `E_r` could be added later behind an explicit
argument if there is demand; it is not worth the divergence today.
