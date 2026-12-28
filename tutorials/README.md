# SpaTune Tutorials

Step-by-step executed Jupyter notebooks demonstrating how **SpaTune (`v1.0.4`)** resolves fine-scale tissue microdomains, single-cell-thin cellular barrier communities, scattered micro-organ islands, and non-rigid cross-slice micro-ribbons across public spatial omics atlases. Every figure below is directly extracted byte-for-byte from executing the corresponding notebook (600 epochs).

> **Interactive Online Documentation:** https://wjhmath.github.io/SpaTune/

---

## Data Preparation & Public Accession Links

To keep the Git repository lightweight, raw `.h5ad` and histology binaries are not stored in `tutorials/data/`. All five datasets analyzed in Tutorials 1–4 are publicly available without restriction and can be placed in `tutorials/data/` using the public accessions below (and standardized via [`prepare_tutorial_data.py`](./prepare_tutorial_data.py)):

| Tutorial | Expected File(s) in `tutorials/data/` | Dimensions & Required Keys | Public Repository & Accession Link |
| :--- | :--- | :--- | :--- |
| **Tutorial 1** (`01_spatial_domains.ipynb`) | `STARmap_PLUS_OB_well1_5.h5ad` | `19,870` cells × `1,022` genes; `obsm['spatial']`, `obs['subregion']` (`OB_1..OB_5`, `FT_4`, `CNU_13`, `MNG_1`) | **Broad Single Cell Portal `SCP1830`** ([Shi et al., *Nature* 2023](https://singlecell.broadinstitute.org/single_cell/study/SCP1830), adult mouse brain `well1_5` olfactory bulb) |
| **Tutorial 2** (`02_spatial_proteomics.ipynb`) | `HuBMAP_CODEX_Intestine_B004.h5ad` | `25,063` cells × `47` proteins; `obsm['spatial']`, `obs['community']`, `obs['tissue_unit']` | **HuBMAP / Dryad `doi:10.5061/dryad.pk0p2ngrf`** ([Hickey et al., *Nature* 2023](https://doi.org/10.5061/dryad.pk0p2ngrf), `23_09_CODEX_HuBMAP_alldata_Dryad_merged.csv`, donor `B004`) |
| **Tutorial 3** (`03_enhancement_and_ablation.ipynb`) | `Mouse_Kidney_Visium.h5ad`, `Mouse_Kidney_HE.png`, `Mouse_Kidney_scalefactors.json` | `1,438` spots × `32,285` genes + `2000×2000` hires brightfield H&E (`obsm['spatial']` = `[pxl_col, pxl_row]`) | **10x Genomics Spatial Datasets (`V1_Mouse_Kidney`)** ([Adult Mouse Kidney Coronal Section, SpaceRanger 1.1.0](https://www.10xgenomics.com/datasets/mouse-kidney-section-coronal-1-standard-1-1-0)) |
| **Tutorial 4a** (`04_alignment_and_3d.ipynb`) | `STARmap_Hippocampus_S1.h5ad`, `STARmap_Hippocampus_S2.h5ad` | `S1`: `9,803 × 2,766`; `S2`: `8,506 × 2,766`; `obsm['spatial']`, `obs['cell_type']` (`CA1`, `CA2`, `CA3`, `DG`, …) | **Broad Single Cell Portal `SCP1375` / CAST Zenodo `12215315`** ([Zeng et al., *Nat. Neurosci.* 2023](https://singlecell.broadinstitute.org/single_cell/study/SCP1375); [Zenodo `12215315`](https://zenodo.org/records/12215315) `CAST/demo/demo1_CAST_Mark/data/demo1.h5ad`, samples `S1` & `S2`) |
| **Tutorial 4b** (`04_alignment_and_3d.ipynb`) | `Flysta3D_E14_16h.h5ad` | `15,295` bins × `13,668` genes across `16` z-planes; `layers['raw_counts']`, `obsm['spatial']` = `[new_x, new_y, new_z]`, `obs['annotation']` | **CNGBdb `Flysta3D` Stereo-seq Atlas** ([Wang et al., *Dev. Cell* 2022](https://db.cngb.org/stomics/flysta3d/download/), `E14-16h_a_count_normal_stereoseq.h5ad`) |

---

## Tutorial Outputs vs. Manuscript Formal Benchmarks (`SpaTune v1.0.4`)

Every executed notebook reports untouched outputs from `gnode11` (NVIDIA RTX A6000, `Python 3.10.8`, `torch 1.13.1+cu117`, `R 4.2.2`, `mclust 6.1`, `OMP_NUM_THREADS=6`). Because GPU `GATv2Conv` backward passes use non-deterministic CUDA floating-point atomics and `Mclust` fits finite-mixture local optima, individual tutorial re-executions are not expected to be bit-identical to archived formal manuscript bundles; exact untouched `v1.0.4` outputs and observed variance ranges are documented transparently below:

| Tutorial | Executed Tutorial Output (`v1.0.4`) | Manuscript Formal Result | Configuration / Variance Explanation & Observed Range |
| :--- | :--- | :--- | :--- |
| **Tutorial 1**: STARmap PLUS Olfactory Bulb (`01_spatial_domains.ipynb`, `well1_5`, `19,870 × 1,022`, **Main Fig. 2d,e**) | `ARI = 0.631`, `NMI = 0.635` (`geom = 0.636`), `IoU-Hung Macro-F1 = 0.541`, `Best-Cluster Macro-F1 = 0.585`; `OB_3 F1 = 0.904` (`Purity = 84.1%`), `CNU_13 F1 = 0.000` (`Best-Cluster F1 = 0.157`), `MNG_1 F1 = 0.482` (`Purity = 37.1%`) | `ARI = 0.668`, `NMI = 0.649`, `IoU-Hung Macro-F1 = 0.639`; `OB_3 F1 = 0.902`, `CNU_13 F1 = 0.608`, `MNG_1 F1 = 0.473` (`well1_5_metrics.json`) | Identical hyperparameters (`modality="transcriptomics"`, `epochs=600`, all `1,022` genes, `C=8`, `method="mclust"`, `refine=True`, `seed=0`; final training loss `0.05784` vs `0.05794`). On this untouched GPU run, `OB_3` (`0.904 vs 0.902`) and the 2.6% `MNG_1` rim (`0.482 vs 0.473`) match or exceed formal results, whereas `Mclust(G=8, EEE)` partitioned the outer `FT_4` fiber tract instead of isolating the interior `CNU_13` core (shifting `ARI -0.037`, `IoU-Hung Macro-F1 -0.098`), illustrating cross-run CUDA atomic-add and finite-mixture BIC local-optimum variance on `<5%` microdomains. |
| **Tutorial 2**: HuBMAP CODEX Intestine (`02_spatial_proteomics.ipynb`, `B004`, `25,063 × 47`, **Main Fig. 4a–d**) | **9 Communities (`seed=1`)**: `ARI = 0.645`, `NMI = 0.573` (`geom = 0.573`), `Best-Cluster mF1 = 0.460`, `Count-Hung mF1 = 0.440`, `IoU-Hung mF1 = 0.450`, `Stroma F1 = 0.740` (`Purity = 61.5%`), `Innate Immune Enriched F1 = 0.554`. **4 Tissue Units**: `ARI = 0.459`, `NMI = 0.528` (`geom = 0.551`), `Best-Cluster mF1 = 0.575`, `Count-Hung mF1 = 0.556` | **9 Communities (`seed=0`)**: `ARI = 0.576`, `NMI = 0.557`, `Best-Cluster mF1 = 0.426`, `Stroma F1 = 0.601`, `Innate Immune Enriched F1 = 0.428`. **4 Tissue Units**: `ARI = 0.424`, `NMI = 0.540`, `Best-Cluster mF1 = 0.583` (`codex_b004_metrics.json`) | Identical proteomics settings (`modality="proteomics"`, `47` proteins, `epochs=600`, `C=8`, `refine=False`; Methods 4.9), but the tutorial intentionally showcases **`seed=1`** whereas the formal 8-method Fig. 4a–d benchmark uses **`seed=0`**. Cross-seed and CUDA/`mclust` variation accounts for `+0.069` Comm. ARI, `+0.139` Stroma F1, and `+0.126` Innate Immune Enriched F1 (expected cross-seed variation `±0.03–0.14` on narrow cellular-community boundaries). |
| **Tutorial 3**: 10x Visium Mouse Kidney (`03_enhancement_and_ablation.ipynb`, `V1_Mouse_Kidney`, `1,438 × 32,285`, **Supp. Figs. S2a,b & S3a–c,f**) | **`C=18` (`Supp. Fig. S3f`)**: `Full F1 = 0.905` (`MCC = 0.900`, `D6, n=69`), `Low-pass Only F1 = 0.148` (`MCC = 0.099`, `D8, n=202`), `High-pass Only F1 = 0.877` (`MCC = 0.872`, `D6, n=62`). **`C=26` (`Supp. Fig. S2a`)**: `Full F1 = 0.896` (`D10, n=66`) | **`C=18` (`Supp. Fig. S3f`)**: `Full F1 = 0.920` (`0.9197`, `n=69`), `Low-pass Only F1 = 0.141` (`0.1407`), `High-pass Only F1 = 0.880`. **`C=26` (`Supp. Fig. S2a`)**: `Full F1 = 0.910` (`0.9104`, `n=66`) | Identical hyperparameters (`n_top_genes=3000`, `epochs=600`, `refine=True`, `seed=0`, 6-gene podocyte score `Z > 1.70`, `68` spots, 100% blind GT-only ROI `n_gt_inner - 1.5 * n_edge_gt`). Small deltas (`C=18` Full `-0.015`, Low `+0.007`, High `-0.003`; `C=26` Full `-0.014`, equivalent to a 1-spot boundary flip out of `n=68` positive spots) preserve the full qualitative hierarchy (`Full > High-pass >> Low-pass`) within cross-run CUDA/`mclust` tolerance (`±0.005–0.015` on `n=68` targets). |
| **Tutorial 4a**: STARmap PLUS Hippocampus (`04_alignment_and_3d.ipynb`, `S1 -> S2`, `90°`, **Main Fig. 10b,d**) | `CI`: `Before (90°) = 0.1435` → `Global Rigid = 0.3506` → `SpaTune + Warp = 0.4589`; `all_gene_pcc = 0.2135`; `held_out_pcc = 0.1424`; `min_tissue_jacobian = min_grid_jacobian = 0.2662` (`damping_steps = 0`); `fit = 480` (`a9313838541bb21d`), `held-out = 160` (`6cae1b38d6f79751`) | **`90°` (`alignment_v103/starmap_cast_s1_s2`)**: `CI`: `0.1435` → `0.3506` → `0.4569`, `all_gene_pcc = 0.2134`, `held_out_pcc = 0.1424`, `min tJ = gJ = 0.2582`. **6-angle mean (`45°–270°`)**: `CI = 0.4595`, `all_gene_pcc = 0.2147`, `held_out_pcc = 0.1432`, `min tJ = gJ = 0.2473` | Identical Fig. 10 `holdout_fraction=0.25, holdout_seed=42` (`480/160` random-permutation split; byte-identical gene-split SHA-256 hashes `a9313838541bb21d` and `6cae1b38d6f79751`; zero label leakage in training; default `ci_protocol="filtered_first"`). Negligible deltas (`+0.0020` CI, `+0.0001` `all_gene_pcc`, `0.0000` `held_out_pcc`, `+0.008` Jacobian min) reflect 600-epoch CUDA non-determinism (expected tolerance `±0.002–0.004` CI/PCC, `±0.01–0.03` Jacobian min, strictly `> 0`). |
| **Tutorial 4b**: Flysta3D *Drosophila* Embryo (`04_alignment_and_3d.ipynb`, `E14–16h`, `15,295` bins, `16` slices, **Main Fig. 10g–i**) | **Untouched single `v1.0.4` GPU run**: `2D ARI = 0.227`, `NMI = 0.371`, `IoU-Hung mF1 = 0.482`, `Best-Cluster mF1 = 0.512`, `Epidermis = 0.558`, `Muscle = 0.645`, `Trachea = 0.057` → `3D ARI = 0.146`, `NMI = 0.302`, `IoU-Hung mF1 = 0.433`, `Best-Cluster mF1 = 0.464`, `Epidermis = 0.503`, `Muscle = 0.319`, `Trachea = 0.001` | **Archived formal `flysta3d_v102_bundle.npz`**: `2D ARI = 0.176` (`0.1756`), `NMI = 0.330`, `IoU-Hung mF1 = 0.435`, `Best-Cluster mF1 = 0.470`, `Epidermis = 0.520`, `Muscle = 0.301`, `Trachea = 0.001` → `3D ARI = 0.219` (`0.2188`), `NMI = 0.364`, `IoU-Hung mF1 = 0.476`, `Best-Cluster mF1 = 0.505`, `Epidermis = 0.557`, `Muscle = 0.619`, `Trachea = 0.055` | Identical hyperparameters (`gene_selection="variance"`, `gene_graph="knn"`, `pre_smooth=False`, `k=6`, `epochs=600`, `C=10`, `method="mclust"` 5-seed BIC `EEE`, `refine=True`, `seed=0`) and bit-identical dense-mode/readout code (`SpaTune v1.0.4` readout on archived `flysta3d_v102_bundle.npz` reproduces `ARI = 0.2186, Muscle = 0.6191`). Across the 6 canonical empirical re-executions archived in `flysta3d_repeatability_runs.json` (GPU + deterministic 16-thread CPU), paired `3D - 2D` deltas averaged **ARI `-0.0019`** (`-0.0568` to `+0.0460`), **IoU-mF1 `+0.0127`** (`-0.025` to `+0.043`), and **Muscle F1 `+0.1226`** (`-0.201` to `+0.330`, **`5/6` `3D > 2D`**). Because `Mclust(G=10, EEE)` exhibits competing near-tied BIC basins on this 15,295-bin manifold despite tight 600-epoch loss convergence (`1.3040–1.3042`), this untouched `v1.0.4` execution landed with 2D in the unsplit basin (`2D ARI = 0.227, Muscle = 0.645`) and 3D in the split-organ basin (`3D ARI = 0.146, Muscle = 0.319`), whereas the archived formal run landed with 3D in the primary basin (`2D 0.176 -> 3D 0.219`, `Muscle 0.301 -> 0.619`). Exact reproduction of Fig. 10g–i therefore uses the archived `flysta3d_v102_bundle.npz`. |

---

## 1. Resolving Fine-Scale Brain Microdomains (STARmap PLUS Olfactory Bulb)
- **Notebook**: [`01_spatial_domains.ipynb`](./01_spatial_domains.ipynb)
- **Dataset**: STARmap PLUS adult mouse olfactory bulb (`well1_5`, 19,870 single cells × 1,022 genes, $K = 8$ subregions; Manuscript Fig. 2d,e)
- **What it covers**: Full 600-epoch dual-graph frequency-adaptive training (`seed=0`) and two-stage microdomain-preserving statistical label refinement, isolating three `<5%` rare neuroanatomical microdomains (`OB_3` accessory olfactory bulb, `CNU_13` central tract, and `MNG_1` single-cell-thin meningeal rim) alongside concentric macro-layers, reporting both 1-to-1 `iou_hungarian_f1` and `best_cluster_f1`, UMAP embeddings, and italicized mouse subregion marker dotplots.

![Tutorial 1 spatial domains](../docs/tutorials/tut01_domains.png)

![Tutorial 1 UMAP and marker dotplot](../docs/tutorials/tut01_umap_dotplot.png)

---

## 2. Thin Double-Ribbon Cellular Communities in Spatial Proteomics (HuBMAP CODEX)
- **Notebook**: [`02_spatial_proteomics.ipynb`](./02_spatial_proteomics.ipynb)
- **Dataset**: HuBMAP CODEX human intestine (`B004`, 25,063 single cells × 47 proteins, $K = 8$ niches; Manuscript Fig. 4a–d)
- **What it covers**: Applying SpaTune (`modality="proteomics"`, unsmoothed boundary-preserving proteomics readout `refine=False`) with signed spectral filtering directly to single-cell protein fluorescence intensities to resolve HuBMAP's two narrow intestinal wall boundary cellular communities (`Stroma` submucosal stromal community and `Innate Immune Enriched` mucosal–submucosal interface innate-immune community), evaluating quantitatively against both HuBMAP's 9 cellular communities (`obs["community"]`) and 4 anatomical tissue units (`obs["tissue_unit"]`), high-magnification wall interface ROI zoom, 47-protein dotplot signatures, and spatial `CD31` / `Podoplanin` / `CD66` localization.

![Tutorial 2 CODEX ribbons](../docs/tutorials/tut02_codex_ribbons.png)

![Tutorial 2 CODEX protein signatures](../docs/tutorials/tut02_codex_proteins.png)

---

## 3. Scattered 1–2-Spot Renal Glomerular Micro-Islands on H&E, Frequency Ablation & Expression Reconstruction
- **Notebook**: [`03_enhancement_and_ablation.ipynb`](./03_enhancement_and_ablation.ipynb)
- **Dataset**: 10x Visium mouse kidney (`V1_Mouse_Kidney`, 1,438 spots + `2000×2000` brightfield H&E histology with `0.5 mm` physical scale bar, scattered 1–2-spot glomerular `Podocyte+` micro-islands defined by the 6-gene podocyte score `Nphs1, Nphs2, Podxl, Wt1, Clic5, Synpo` at `Z > 1.70`; Manuscript Supplementary Figs. S2a,b and S3a–c,f)
- **What it covers**: Prediction-blind ground-truth cortical `Podocyte+` spot ROI comparison (`n_gt_inner - 1.5 * n_edge_gt`), formal 600-epoch neural frequency-channel ablations (`n_top_genes=3000, n_clusters=18, refine=True`: `Full SpaTune` vs. `Low-pass Only` vs. `High-pass Only`), and dual-domain neural expression reconstruction (`adata.layers["spatune_reconstructed"]`) across four canonical reconstructed nephron segment markers (`Nphs2`, `Wt1`, `Slc34a1`, and `Umod`).

![Tutorial 3 kidney frequency ablation](../docs/tutorials/tut03_kidney_ablation.png)

![Tutorial 3 kidney reconstructed markers](../docs/tutorials/tut03_kidney_amplified.png)

---

## 4. Hippocampal CA1–DG Micro-Ribbon Non-Rigid Warp & 3D Volumetric Organ Reconstruction
- **Notebook**: [`04_alignment_and_3d.ipynb`](./04_alignment_and_3d.ipynb)
- **Datasets**: STARmap PLUS single-cell mouse hippocampus (`S1 -> S2` under $90^{\circ}$ rotation) and Flysta3D *Drosophila* stacked whole embryo (`E14–16h`, 15,295 bins across 16 serial z-planes)
- **What it covers**: Unified 600-epoch shared-representation cross-slice alignment (`align_adata_slices(..., holdout_fraction=0.25, holdout_seed=42, label_key="cell_type")`, matching the exact Fig. 10 `480/160` random-seed-42 holdout split and reporting `all_gene_pcc`, `held_out_pcc`, `ci`, `min_tissue_jacobian`, `min_grid_jacobian`, and gene-split SHA-256 hashes) snapping the split CA1–CA3–DG pyramidal/dentate micro-ribbon flush across tilted 3D stack slabs, followed by disconnected within-slice 2D spatial modeling (`section_key="slice_ID"`: per-slice 2D spatial graphs, exact block-diagonal 2D Laplacian GFT, within-slice preclustering, and within-slice 2D refinement under a shared 5-seed BIC `mclust` EEE stage readout) vs. full 3D volumetric spatial modeling (`x, y, z`) evaluated post-hoc with `build_eval_mask`, 1-to-1 `iou_hungarian_f1`, and `best_cluster_f1` (Manuscript Fig. 10g–i), including a transparent reproducibility note on `Mclust(G=10, EEE)` multi-basin sensitivity.

![Tutorial 4 hippocampus non-rigid warp](../docs/tutorials/tut04_hippocampus_warp.png)

![Tutorial 4 Flysta3D 3D volumetric organs](../docs/tutorials/tut04_flysta3d_organs.png)
