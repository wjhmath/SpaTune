# Downstream Biological Analyses

Modular Python scripts reproducing the downstream biological analyses in the SpaTune manuscript (Methods Section 4.12):

| Script | Method & Tools | Manuscript Figures |
| :--- | :--- | :--- |
| `differential_expression_go.py` | Wilcoxon rank-sum DEGs (`Scanpy`) & GO Biological Process enrichment (`GSEApy`) | Figs. 2, 6, 7; Supp. Fig. S5 |
| `spatial_gene_programs.py` | Spatial autocorrelation gene modules (`Hotspot`, $k = 30$, FDR $< 0.05$) | Fig. 7; Supp. Fig. S5 |
| `plaque_proximity_cooccurrence.py` | Nearest Aβ plaque Euclidean distance (`Mann-Whitney U`) & multi-radius domain co-occurrence | Fig. 6 |
| `interface_lr_signaling.py` | Local ligand-receptor interaction scoring, domain-defined interface enrichment (`Mann-Whitney U`), & joint BH-FDR | Fig. 8 |
| `spectral_energy_ablation.py` | Per-spot low-frequency and high-frequency spectral energy quantification | Fig. 3; Supp. Fig. S2 |
