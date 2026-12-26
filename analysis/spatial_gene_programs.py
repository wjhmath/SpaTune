"""Spatial gene program discovery using Hotspot (Methods Section 4.12)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


def run_hotspot_modules(
    h5ad_path: Path,
    out_dir: Path,
    n_neighbors: int = 30,
    fdr_cutoff: float = 0.05,
    min_genes_per_module: int = 10,
) -> None:
    try:
        import hotspot
    except ImportError as exc:
        raise ImportError("Install hotspotsc (`pip install hotspotsc`) to run spatial gene program discovery.") from exc
    out_dir.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(h5ad_path)

    # Filter zero-count and zero-variance genes prior to Hotspot initialization
    if sparse.issparse(adata.X):
        x_csr = adata.X.tocsr()
        n_obs = max(x_csr.shape[0], 1)
        col_sum = np.asarray(x_csr.sum(axis=0)).ravel()
        mean = col_sum / n_obs
        x_sq = x_csr.copy()
        x_sq.data = x_sq.data ** 2
        mean_sq = np.asarray(x_sq.sum(axis=0)).ravel() / n_obs
        var = np.maximum(mean_sq - mean ** 2, 0.0)
        nnz_per_gene = np.asarray((x_csr != 0).sum(axis=0)).ravel()
    else:
        x_arr = np.asarray(adata.X, dtype=np.float64)
        col_sum = np.sum(x_arr, axis=0)
        var = np.var(x_arr, axis=0)
        nnz_per_gene = np.sum(x_arr != 0, axis=0)
    keep_genes = (nnz_per_gene > 0) & (np.abs(col_sum) > 1e-12) & (var > 1e-12)
    adata = adata[:, keep_genes].copy()

    arr = adata.X.data if sparse.issparse(adata.X) else np.asarray(adata.X).ravel()
    sample = arr[: min(len(arr), 50_000)]
    is_counts = bool(
        sample.size > 0
        and np.all(sample >= 0)
        and (np.nanmax(sample) > 25.0 or np.allclose(sample, np.round(sample), atol=1e-4))
    )
    hs = hotspot.Hotspot(
        adata,
        layer_key=None,
        model="danb" if is_counts else "normal",
        latent_obsm_key="spatial",
        umi_counts_obs_key=("total_counts" if is_counts and "total_counts" in adata.obs else None),
    )
    hs.create_knn_graph(weighted_graph=False, n_neighbors=n_neighbors)
    hs_results = hs.compute_autocorrelations()
    hs_genes = hs_results.loc[hs_results["FDR"] < fdr_cutoff].index
    local_corrs = hs.compute_local_correlations(hs_genes)
    modules = hs.create_modules(min_gene_threshold=min_genes_per_module, core_only=True, fdr_threshold=fdr_cutoff)
    scores = hs.calculate_module_scores()

    hs_results.to_csv(out_dir / "hotspot_autocorrelations.csv")
    local_corrs.to_csv(out_dir / "hotspot_local_correlations.csv")
    pd.DataFrame({"gene": modules.index, "module": modules.values}).to_csv(out_dir / "hotspot_modules.csv", index=False)
    scores.to_csv(out_dir / "hotspot_module_scores.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n-neighbors", type=int, default=30)
    a = p.parse_args()
    run_hotspot_modules(a.input, a.output, n_neighbors=a.n_neighbors)
