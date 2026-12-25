<img src=docs/source/_static/gvl_logo.svg width="200">

[![PyPI version](https://badge.fury.io/py/genvarloader.svg)](https://pypi.org/project/genvarloader/)
[![Documentation Status](https://readthedocs.org/projects/genvarloader/badge/?version=latest)](https://genvarloader.readthedocs.io)
[![Downloads](https://static.pepy.tech/badge/genvarloader)](https://pepy.tech/project/genvarloader)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/genvarloader)](https://img.shields.io/pypi/dm/genvarloader)
[![GitHub stars](https://badgen.net/github/stars/mcvickerlab/GenVarLoader)](https://github.com/mcvickerlab/GenVarLoader)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-2025.01.15.633240-b31b1b.svg)](https://www.biorxiv.org/content/10.1101/2025.01.15.633240)

## Features

GenVarLoader provides a fast, memory efficient data structure for training sequence models on genetic variation. For example, this can be used to train a DNA language model on human genetic variation (e.g. [Dalla-Torre et al.](https://www.biorxiv.org/content/10.1101/2023.01.11.523679)) or train sequence to function models with genetic variation (e.g. [Celaj et al.](https://www.biorxiv.org/content/10.1101/2023.09.20.558508v1), [Drusinsky et al.](https://www.biorxiv.org/content/10.1101/2024.07.27.605449v1), [He et al.](https://www.biorxiv.org/content/10.1101/2024.10.15.618510v1), and [Rastogi et al.](https://www.biorxiv.org/content/10.1101/2024.09.23.614632v1)).

- Avoid writing any sequences to disk (can save >2,000x storage vs. writing personalized genomes with bcftools consensus)
- Open a genoray `.svar3` variant store directly over BED regions with `gvl.Dataset.from_svar3`, with no dataset write step, and read haplotypes or variants from it
- Generate haplotypes up to 1,000 times faster than reading a FASTA file
- Generate tracks up to 450 times faster than reading a BigWig
- **Supports indels** and re-aligns tracks to haplotypes that have them
- Returns where splice sites, TSSs or other genomic coordinates fall in each haplotype (`Dataset.with_landmarks`, `.svar3` datasets)
- Loads only the (region, sample) pairs you list, e.g. from a table with labels, instead of every combination (`gvl.PairDataset`)
- Optionally build variant windows, flank tokens and (for SVAR3 datasets) haplotypes on the GPU from a 2-bit packed reference (`pip install genvarloader[gpu]`)
- Extensible to new file formats: drop a feature request! Currently supports VCF, PGEN, BigWig, and [genoray](https://github.com/mcvickerlab/genoray)'s sparse `.svar`/`.svar2`/`.svar3` variant stores
- **Write-free streaming:** `gvl.StreamingDataset` reads haplotypes straight from a VCF/BCF, PGEN (biallelic only), `.svar`, `.svar2`, or `.svar3` store — no `gvl.write()` step, no on-disk dataset (see the [FAQ](https://genvarloader.readthedocs.io/en/latest/faq.html))

Documentation is available [here](https://genvarloader.readthedocs.io/). See our [preprint](https://www.biorxiv.org/content/10.1101/2025.01.15.633240) for benchmarking and implementation details.

## Installation

```bash
pip install genvarloader
```

Prebuilt wheels cover Linux (x86_64, aarch64; glibc) and macOS (Intel, Apple silicon), the same platforms as its [genoray](https://github.com/mcvickerlab/genoray) dependency. Other platforms (Windows, musl Linux) would have to build from the source distribution, which needs a Rust toolchain, a C compiler and libclang for the bundled htslib.

For GPU variant windows and haplotypes, install the optional extra with `pip install genvarloader[gpu]` (adds `torch>=2` and `triton>=3`).

To write tracks from figwig files with `gvl.FigWigs`, install the figwig extra:

```bash
pip install 'genvarloader[figwig]'
```

A PyTorch dependency is **not** included since it may require [special instructions](https://pytorch.org/get-started/locally/). GenVarLoader parallelizes its data-loading hot paths in Rust (rayon) out of the box, with no extra dependencies required; you can tune the worker count with the `GVL_NUM_THREADS` environment variable (see the [FAQ](https://genvarloader.readthedocs.io/en/latest/faq.html)).

The wheel statically links htslib (via [genoray](https://github.com/mcvickerlab/genoray)'s Rust core) to read VCF/BCF directly for both `gvl.write` and `gvl.StreamingDataset` — no separate htslib install is required. Streaming PGEN requires a `plink2`-produced `.pgen`/`.pvar`/`.psam` file-set built from bcftools-normalized (left-aligned, biallelic-split) input — e.g. `bcftools norm -m - normed.vcf.gz | bcftools norm -f ref.fa -Ob -o normed.bcf` then `plink2 --bcf normed.bcf --make-pgen --out normed`; multiallelic PGEN is rejected at construction.

## Contributing

1. Clone the repo.
2. Assuming you have [Pixi](https://pixi.sh/latest/), install pre-commit hooks `pixi run -e dev pre-commit`. If you forget to do this, your PR will likely fail to pass CI checks.
3. Activate and use the appropriate Pixi environment for your needs. A decent catch-all is `dev` but you might need a different environment if using a GPU.
4. If you add or remove a public symbol, keep `docs/source/api.md` in sync with `__all__`. This check lists any exported symbol missing from the API reference: `pixi run -e dev python -c "import genvarloader as g; api=open('docs/source/api.md').read(); print('MISSING:', [n for n in g.__all__ if n not in api] or 'none')"`
5. If you are developing with osx-arm64 you will need to install plink2 manually from [here](https://www.cog-genomics.org/plink/2.0/) in order to run the tests (needs plink2 to convert VCF -> PGEN).

All the tests are designed to use pytest (sans Rust extension code) and live under `tests/`. These tests ensure the code works as intended so they must all pass before any features are merged into `main` and subsequently released. These tests will automatically run on every PR and failing tests will block PRs from being merged.

If your PR has merge conflicts, this is usually because the `main` branch received updates while you've been working on it. In this case, please **rebase** your branch via `git rebase main` to resolve merge conflicts, rather than using a merge commit via `git merge main`.

> [!NOTE]
> Do not edit the version number in `pyproject.toml`. This is handled automatically by GitHub Actions.
