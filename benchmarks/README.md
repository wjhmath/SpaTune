# Benchmarks and HPC Reproducibility

This directory contains five self-contained scripts reproducing the quantitative benchmarks and HPC GPU workflows reported in the SpaTune manuscript (`SpaTune v1.0.4`).

## Verified HPC Execution Environment (`gnode11`)

Formal GPU benchmarks and multi-slice volumetric runs were executed on Linux GPU compute node `gnode11` under the following environment:

- **GPU**: NVIDIA RTX A6000 (48 GB VRAM, NVIDIA Driver `535.146.02`, CUDA `11.7`, `TF32=False`)
- **Python & R toolchain**: `Python 3.10.8`, `torch 1.13.1+cu117`, `torch_geometric 2.2.0`, `R 4.2.2`, `mclust 6.1`
- **Clustering backend provenance**: Every `SpaTune.cluster(...)` run records the active backend (`"r_mclust_rscript"`, `"r_mclust_rpy2"`, `"sklearn_gmm_tied"`, `"sklearn_minibatch_kmeans"`, `"leiden"`, or `"louvain"`) in `adata.uns["spatune_cluster_info"]` and in the exported benchmark `metrics*.json`, along with `n_total`, `n_train`, `n_eval`, `excluded_labels`, `eval_mask_sha256`, and `obs_ids_sha256`.
- **Archived HPC runtime snapshot vs. modern public lockfile**: See [`../requirements-hpc-gnode11.txt`](../requirements-hpc-gnode11.txt) for the exact frozen `gnode11` runtime used for formal manuscript benchmarks, and [`../requirements-modern-lock.txt`](../requirements-modern-lock.txt) (aliased at [`../requirements-lock.txt`](../requirements-lock.txt)) for modern Python 3.10+ / PyTorch >= 2.0 public installations.

## Scripts

| Script | Purpose | Manuscript Figures |
| :--- | :--- | :--- |
| `run_domain_benchmark.py` | End-to-end SpaTune spatial domain and microdomain benchmark (supports 2D transcriptomics, CODEX proteomics, and $>10^5$-unit atlases) | Figs. 2, 4, 5, 6, 7, 8, 9; Supp. Figs. S1, S3–S5 |
| `run_frequency_ablation.py` | Controlled low-frequency vs. high-frequency vs. full SpaTune ablation evaluation (spectral and sparse engines) | Fig. 3; Supp. Fig. S2 |
| `run_alignment_benchmark.py` | Multi-angle ($45^{\circ}$–$270^{\circ}$) cross-slice rigid and diffeomorphic registration benchmark with disjoint 75%/25% gene holdout (`--holdout-fraction 0.25`) and tissue-masked Jacobian checks | Fig. 10a–f |
| `run_3d_reconstruction.py` | Multi-section 3D spatial domain reconstruction benchmark (disconnected within-slice 2D `--section-key` vs. full 3D volumetric modeling, e.g., Flysta3D) | Fig. 10g–i |
| `slurm_gpu_template.sbatch` | Clean Slurm GPU job submission template for Linux HPC clusters | All HPC runs |

## Example Commands

```bash
# 1. Single-section spatial domain benchmark (e.g., STARmap PLUS or Visium)
python benchmarks/run_domain_benchmark.py \
  --input data/starmap_ob.h5ad --label-key region --n-clusters 8 --output results/starmap_ob

# 2a. Controlled spectral frequency ablation (e.g., 10x Visium Mouse Kidney, C=18)
python benchmarks/run_frequency_ablation.py \
  --input data/visium_kidney.h5ad --label-key region --n-clusters 18 --output results/ablation_kidney

# 2b. Controlled sparse single-factor & frequency ablations on >10^5-bin 10x Visium HD human colorectal cancer (P2CRC, Fig. 3)
python benchmarks/run_frequency_ablation.py \
  --input P2CRC_16um.h5ad --output results/p2crc --n-clusters 14 \
  --label-key UnsupervisedL1 --binary-target-labels Endothelial \
  --engine sparse --k 8 --epochs 200 \
  --ablation-suite all --cluster-method minibatch_kmeans --no-refine --seed 0

# 3. Six-angle cross-slice alignment benchmark (45 to 270 deg, 75%/25% fit/held-out gene split)
python benchmarks/run_alignment_benchmark.py \
  --moving data/dlpfc_151669.h5ad --target data/dlpfc_151670.h5ad \
  --label-key domain --holdout-fraction 0.25 --output results/align_dlpfc

# 4. 3D volumetric embryo reconstruction (3D joint stack vs disconnected 2D --section-key slice_ID)
python benchmarks/run_3d_reconstruction.py \
  --input data/flysta3d_e14_16h.h5ad --label-key annotation --n-clusters 10 \
  --gene-selection variance --gene-graph knn --no-pre-smooth --output results/flysta3d_3d

python benchmarks/run_3d_reconstruction.py \
  --input data/flysta3d_e14_16h.h5ad --label-key annotation --n-clusters 10 \
  --section-key slice_ID --gene-selection variance --gene-graph knn --no-pre-smooth --output results/flysta3d_2d

# 5. Submit on a Slurm GPU cluster
sbatch benchmarks/slurm_gpu_template.sbatch
```
