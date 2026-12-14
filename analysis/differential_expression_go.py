"""Differential expression (Scanpy Wilcoxon) and GO Biological Process enrichment (GSEApy)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import scanpy as sc


def run_deg_and_go(
    h5ad_path: Path,
    domain_key: str,
    out_dir: Path,
    species: str = "human",
    fdr_cutoff: float = 0.05,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(h5ad_path)
    adata.obs[domain_key] = adata.obs[domain_key].astype("category")

    sc.tl.rank_genes_groups(
        adata,
        groupby=domain_key,
        method="wilcoxon",
        corr_method="benjamini-hochberg",
    )
    deg_df = sc.get.rank_genes_groups_df(adata, group=None)
    deg_sig = deg_df[deg_df["pvals_adj"] < fdr_cutoff].copy()
    deg_sig.to_csv(out_dir / "domain_degs_wilcoxon.csv", index=False)

    try:
        import gseapy as gp

        org = "Human" if species == "human" else "Mouse"
        records = []
        for dom, grp in deg_sig.groupby("group"):
            top_genes = grp.sort_values("scores", ascending=False)["names"].head(150).tolist()
            if len(top_genes) < 5:
                continue
            enr = gp.enrichr(gene_list=top_genes, gene_sets="GO_Biological_Process_2023", organism=org, outdir=None)
            res = enr.results
            res = res[res["Adjusted P-value"] < fdr_cutoff].copy()
            res.insert(0, "domain", dom)
            records.append(res)
        if records:
            pd.concat(records, ignore_index=True).to_csv(out_dir / "domain_gobp_enrichment.csv", index=False)
    except ImportError:
        print("[Note] Install gseapy to run GO Biological Process enrichment.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--domain-key", default="spatune_domain")
    p.add_argument("--species", choices=["human", "mouse"], default="human")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run_deg_and_go(a.input, a.domain_key, a.output, species=a.species)
