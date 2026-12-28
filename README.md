# SpaTune (v1.0.4)

**Adaptive frequency-tuned graph learning for resolving fine-scale tissue microdomains in spatial omics**

[![Documentation](https://img.shields.io/badge/Docs-SpaTune%20Website-2980b9.svg)](https://wjhmath.github.io/SpaTune/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](https://www.python.org/)

> **Online Documentation & Interactive Tutorials:** https://wjhmath.github.io/SpaTune/

---

## Overview

**SpaTune** is an unsupervised graph learning framework designed to resolve rare cell populations, single-cell-thick anatomical barriers, and fine-scale tissue microdomains alongside macroscopic tissue compartments across spatial transcriptomics and multiplexed spatial proteomics.

Core capabilities:
- **Spatial domain & microdomain discovery**: Pairs boundary-pruned dual spatial graphs with multi-frequency spatial filtering (low-pass, high-pass, and identity channels) and channel attention.
- **Microdomain-preserving label refinement**: Replaces blind spatial majority voting with exact hypergeometric homotypic microcluster protection and repeated subsampling consensus verification.
- **Boundary-preserving expression denoising**: Reconstructs denoised gene expression (`adata.layers["spatune_reconstructed"]`) without blurring thin anatomical borders.
- **Cross-slice alignment & 3D reconstruction**: Supports rotation-invariant rigid initialization, diffeomorphic non-rigid alignment, and 3D multi-section modeling.

![SpaTune Overview](./docs/framework.png)

---

## Repository Architecture

```text
SpaTune/
├── SpaTune/                  # Core installable Python package (Methods 4.1–4.11)
├── tutorials/                # Executed Jupyter notebooks with rendered output figures
├── analysis/                 # Modular downstream biological analysis scripts (Methods 4.12)
├── benchmarks/               # Clean benchmark runners & Slurm GPU template
├── docs/                     # Sphinx Read-the-Docs website source & figures
├── tests/                    # Automated unit & end-to-end smoke tests
├── run_spatune.py            # CLI entrypoint for 2D/3D spatial domain discovery
└── run_spatune_alignment.py  # CLI entrypoint for cross-slice non-rigid alignment
```

---

## Installation

```bash
conda create -n spatune python=3.10 -y
conda activate spatune

git clone https://github.com/wjhmath/SpaTune.git
cd SpaTune
pip install -r requirements.txt
pip install -e .
```

*(Optional)* For R `mclust` Gaussian mixture clustering (matching our Linux HPC benchmark node `gnode11`: NVIDIA RTX A6000 48 GB GPU, Driver `535.146.02`, CUDA `11.7`, `Python 3.10.8`, `torch 1.13.1+cu117`, `R 4.2.2`, `mclust 6.1`):
```bash
conda install -c conda-forge r-base r-mclust -y
pip install rpy2
```

Two distinct dependency lockfiles are provided for full transparency:
- **Modern public Python 3.10+ / PyTorch >= 2.0 lockfile**: [`requirements-modern-lock.txt`](./requirements-modern-lock.txt) (also mirrored at [`requirements-lock.txt`](./requirements-lock.txt) for compatibility).
- **Archived `gnode11` formal manuscript benchmark runtime snapshot**: [`requirements-hpc-gnode11.txt`](./requirements-hpc-gnode11.txt) (`Python 3.10.8`, `torch 1.13.1+cu117`, `torch_geometric 2.2.0`, `R 4.2.2`, `mclust 6.1`, `NVIDIA RTX A6000`).

When R `mclust` is unavailable, `SpaTune.cluster(...)` automatically falls back to `sklearn.mixture.GaussianMixture(covariance_type="tied")` and records the active clustering backend in `adata.uns["spatune_cluster_info"]["backend"]`.

---

## Quick Start

### Python API (`AnnData` / `Scanpy`)
```python
import scanpy as sc
from SpaTune import SpaTune, plot_domains, plot_frequency_weights

adata = sc.read_h5ad("data/spatial_section.h5ad")

# Train SpaTune (default k=6; k=10 for >100,000 units; modality="proteomics" for CODEX)
model = SpaTune(adata, modality="transcriptomics", epochs=600, seed=0)
adata = model.train(verbose=True)

# Cluster and run two-stage microdomain-preserving statistical label refinement
adata = model.cluster(adata, n_clusters=8, refine=True)

# Visualize domains and learned frequency attention weights
plot_domains(adata)
plot_frequency_weights(adata)
```

### Command Line
```bash
# 2D or 3D spatial domain identification
python run_spatune.py --input section.h5ad --output out.h5ad --n-clusters 8

# Multiplexed spatial proteomics (CODEX)
python run_spatune.py --input codex.h5ad --output out_codex.h5ad --n-clusters 8 --modality proteomics

# Large-angle non-rigid cross-slice alignment
python run_spatune_alignment.py --moving slice1.h5ad --target slice2.h5ad --output slice1_aligned.h5ad
```

---

## Tutorials

Executed step-by-step notebooks with visual outputs are documented in [`tutorials/`](./tutorials/README.md):

| Tutorial | Scope | Preview |
| :--- | :--- | :--- |
| [`01_spatial_domains.ipynb`](./tutorials/01_spatial_domains.ipynb) | STARmap PLUS olfactory bulb (`19,870` cells): isolating `<5%` rare brain microdomains | [Output](./docs/tutorials/tut01_domains.png) |
| [`02_spatial_proteomics.ipynb`](./tutorials/02_spatial_proteomics.ipynb) | HuBMAP CODEX 47-protein intestine (`25,063` cells): thin double-ribbon wall barrier | [Output](./docs/tutorials/tut02_codex_ribbons.png) |
| [`03_enhancement_and_ablation.ipynb`](./tutorials/03_enhancement_and_ablation.ipynb) | Visium mouse kidney H&E: 1–2-spot glomerular micro-islands, frequency ablation & expression reconstruction | [Output](./docs/tutorials/tut03_kidney_ablation.png) |
| [`04_alignment_and_3d.ipynb`](./tutorials/04_alignment_and_3d.ipynb) | STARmap hippocampus $90^{\circ}$ CA1–DG micro-ribbon warp & Flysta3D 3D volumetric organs | [Output](./docs/tutorials/tut04_hippocampus_warp.png) |

---

## Reproducibility & Benchmarks

- **Benchmarks & Slurm HPC**: See [`benchmarks/README.md`](./benchmarks/README.md) for domain benchmarks, controlled frequency ablations, six-angle alignment ($45^{\circ}$–$270^{\circ}$), 3D embryo modeling, and the Slurm GPU job template.
- **Downstream biological analyses**: See [`analysis/README.md`](./analysis/README.md) for Wilcoxon DEGs & GO enrichment, Hotspot spatial gene programs, Aβ plaque proximity & domain co-occurrence, and TLS interface ligand-receptor enrichment.

---

## License & Citation

Released under the **MIT License** (see [`LICENSE`](./LICENSE) and [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)).

> *SpaTune resolves fine-scale tissue microdomains in spatial omics through adaptive frequency-tuned graph learning* (manuscript under review, 2026).
