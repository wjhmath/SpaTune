# Benchmarks and HPC Reproducibility

This directory contains five self-contained scripts reproducing the quantitative benchmarks and HPC GPU workflows reported in the SpaTune manuscript.

## Scripts

| Script | Purpose | Manuscript Figures |
| :--- | :--- | :--- |
| `run_domain_benchmark.py` | End-to-end SpaTune spatial domain and microdomain benchmark (supports 2D transcriptomics, CODEX proteomics, and $>10^5$-unit atlases) | Figs. 2, 4, 5, 6, 7, 8, 9; Supp. Figs. S1, S3–S5 |
| `run_frequency_ablation.py` | Controlled low-frequency vs. high-frequency vs. full SpaTune ablation evaluation | Fig. 3; Supp. Fig. S2 |
| `run_alignment_benchmark.py` | Multi-angle ($45^{\circ}$–$270^{\circ}$) cross-slice rigid and non-rigid registration benchmark | Fig. 10a–f |
| `run_3d_reconstruction.py` | Multi-section 3D spatial domain reconstruction benchmark (e.g., Flysta3D) | Fig. 10g–i |
| `slurm_gpu_template.sbatch` | Clean Slurm GPU job submission template for Linux HPC clusters | All HPC runs |

## Example Commands

```bash
# 1. Single-section spatial domain benchmark (e.g., STARmap PLUS or Visium)
python benchmarks/run_domain_benchmark.py \
  --input data/starmap_ob.h5ad --label-key region --n-clusters 8 --output results/starmap_ob

# 2. Controlled frequency ablation (Low-freq vs High-freq vs SpaTune)
python benchmarks/run_frequency_ablation.py \
  --input data/visium_kidney.h5ad --label-key region --n-clusters 18 --output results/ablation_kidney

# 3. Six-angle cross-slice alignment benchmark (45 to 270 deg)
python benchmarks/run_alignment_benchmark.py \
  --moving data/dlpfc_151669.h5ad --target data/dlpfc_151670.h5ad \
  --label-key domain --output results/align_dlpfc

# 4. 3D volumetric embryo reconstruction
python benchmarks/run_3d_reconstruction.py \
  --input data/flysta3d_e14_16h.h5ad --label-key annotation --n-clusters 10 \
  --gene-selection variance --gene-graph knn --no-pre-smooth --output results/flysta3d

# 5. Submit on a Slurm GPU cluster
sbatch benchmarks/slurm_gpu_template.sbatch
```
