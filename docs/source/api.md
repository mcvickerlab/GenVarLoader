# API Reference

## Writing

```{eval-rst}
.. currentmodule:: genvarloader

.. autofunction:: write

.. autofunction:: update

.. autofunction:: concat

.. autofunction:: get_splice_bed

.. autofunction:: read_bedlike

.. autofunction:: with_length

.. autoclass:: BigWigs
    :members: __init__, from_table
    :exclude-members: __new__

.. autoclass:: FigWigs
    :members: __init__, from_table
    :exclude-members: __new__

.. autoclass:: genvarloader.Table
    :members:
    :exclude-members: __new__
```

## Insertion fill

Strategies controlling how re-aligned track values are filled across inserted bases (indels). Pass an instance to [`gvl.Dataset.with_insertion_fill()`](#genvarloader.Dataset.with_insertion_fill). `InsertionFill` is the abstract base; instantiate one of the concrete strategies.

```{eval-rst}
.. currentmodule:: genvarloader

.. autoclass:: InsertionFill
    :members:

.. autoclass:: Constant
    :members:

.. autoclass:: FlankSample
    :members:

.. autoclass:: Interpolate
    :members:

.. autoclass:: Repeat5p
    :members:

.. autoclass:: Repeat5pNormalized
    :members:
```

## Dataset maintenance

Utilities for upgrading on-disk datasets written by older GVL versions.

```{eval-rst}
.. currentmodule:: genvarloader

.. autofunction:: migrate

.. autofunction:: migrate_svar_link
```

## Reading

### Personalized data

Open a written dataset with [`Dataset.open()`](#genvarloader.Dataset.open), or an SVAR3 store directly over BED regions, with no write step, with [`Dataset.from_svar3()`](#genvarloader.Dataset.from_svar3).
[`Dataset.with_landmarks()`](#genvarloader.Dataset.with_landmarks) also returns where genomic coordinates fall in each haplotype.

```{eval-rst}
.. currentmodule:: genvarloader

.. autoclass:: Dataset
    :members:
    :exclude-members: __init__

.. autofunction:: get_dummy_dataset

.. autoclass:: DummyVariant
    :members:

.. autoclass:: VarWindowOpt
    :members:

.. autoclass:: HapOpt
    :members:

.. autoclass:: VariantsOpt
    :members:

.. autoclass:: RaggedDataset
    :exclude-members: __new__, __init__

.. autoclass:: ArrayDataset
    :exclude-members: __new__, __init__
```

### Sparse (region, sample) pairs

[`PairDataset`](#genvarloader.PairDataset) reads a list of (region, sample) pairs of a dataset rather than every combination. Build one from a table of pairs and an SVAR3 store with [`PairDataset.from_svar3()`](#genvarloader.PairDataset.from_svar3), or from any unspliced [`Dataset`](#genvarloader.Dataset).

```{eval-rst}
.. currentmodule:: genvarloader

.. autoclass:: PairDataset
    :members: from_svar3, dataset, r_idx, s_idx, table, __len__, __getitem__, with_len, with_seqs, with_tracks, with_settings, to_dataloader
```

### Streaming (write-free)

```{eval-rst}
.. currentmodule:: genvarloader

.. autoclass:: StreamingDataset
    :members: __init__, shape, samples, with_seqs, to_iter, to_torch_dataset, to_dataloader, n_batches
    :exclude-members: __new__
```

### Reference genome(s)

```{eval-rst}
.. currentmodule:: genvarloader

.. autoclass:: Reference
    :members:
    :exclude-members: __new__, __init__

.. autoclass:: RefDataset
    :members:
    :exclude-members: __new__
```

### Non-personal/site-only variants

```{eval-rst}
.. currentmodule:: genvarloader

.. autoclass:: DatasetWithSites
    :members:
    :exclude-members: __new__

.. autofunction:: sites_vcf_to_table

.. autodata:: SitesSchema
```

## Data registry

```{eval-rst}
.. autofunction:: genvarloader.data_registry.fetch
```

## Containers

Classes that GVL Datasets may return.

```{eval-rst}
.. currentmodule:: genvarloader

.. autoclass:: AnnotatedHaps
    :members:
    :exclude-members: __init__

.. autoclass:: Ragged
    :members:
    :exclude-members: __init__

.. autoclass:: RaggedAnnotatedHaps
    :members:
    :exclude-members: __init__

.. autoclass:: RaggedVariants
    :members:
    :exclude-members: __init__

.. autoclass:: RaggedIntervals
    :members:
    :exclude-members: __init__
```

### Flat containers

Returned in place of the ragged containers when a Dataset uses [`with_output_format("flat")`](#genvarloader.Dataset.with_output_format). Each carries flat `data`/`offsets` buffers and a `to_ragged()` escape hatch back to the ragged form.

```{eval-rst}
.. currentmodule:: genvarloader

.. autoclass:: FlatRagged
    :members:
    :exclude-members: __init__

.. autoclass:: FlatAnnotatedHaps
    :members:
    :exclude-members: __init__

.. autoclass:: FlatIntervals
    :members:
    :exclude-members: __init__

.. autoclass:: FlatVariants
    :members:
    :exclude-members: __init__

.. autoclass:: FlatAlleles
    :members:
    :exclude-members: __init__

.. autoclass:: FlatVariantWindows
    :members:
    :exclude-members: __init__

.. autoclass:: FlatWindow
    :members:
    :exclude-members: __init__
```

### Type aliases

```{eval-rst}
.. currentmodule:: genvarloader

.. autodata:: StrIdx
```

### PyTorch interop

```{eval-rst}
.. currentmodule:: genvarloader

.. autofunction:: to_nested_tensor

.. autoclass:: StratifiedSampler
```

### GPU variant windows and haplotypes

Needs the `gpu` extra (`pip install genvarloader[gpu]`). See
the "GPU variant windows" and "GPU haplotypes" sections of `dataset.md`.
`HapPayload`, `DeviceHaps` and `build_haplotypes` serve SVAR3 haplotypes
(`with_seqs(HapOpt(deferred=True))` / `HapOpt(device=...)`).

```{eval-rst}
.. currentmodule:: genvarloader

.. autoclass:: GpuReference
    :members:
    :exclude-members: __init__

.. autoclass:: WindowPayload
    :members:
    :exclude-members: __init__

.. autofunction:: build_windows

.. autoclass:: HapPayload
    :members:
    :exclude-members: __init__

.. autoclass:: DeviceHaps
    :members:
    :exclude-members: __init__

.. autofunction:: build_haplotypes

.. autofunction:: translate_on_device
```
