#!/usr/bin/env python3
"""Controlled single-frequency ablation benchmark: Low-frequency vs High-frequency vs Full SpaTune."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import scanpy as sc

from SpaTune import (
    SpaTune,
    evaluate_clustering,
    evaluate_microdomain_segmentation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled frequency ablation benchmark.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-clusters", type=int, required=True)
    parser.add_argument("--label-key", required=True)
    parser.add_argument("--modality", choices=["transcriptomics", "proteomics"], default="transcriptomics")
    parser.add_argument("--k", type=int, default=None, help="Spatial k-NN degree (default: 6, or 10 for N>10^5).")
    parser.add_argument(
        "--engine",
        choices=["auto", "spectral", "sparse"],
        default="auto",
        help="SpaTune computational engine.",
    )
    parser.add_argument(
        "--cluster-method",
        choices=["auto", "mclust", "gmm", "minibatch_kmeans", "leiden", "louvain"],
        default="auto",
        help="Clustering backend method.",
    )
    parser.add_argument(
        "--matching",
        choices=["best", "iou_hungarian", "count_hungarian", "f1_hungarian"],
        default="best",
        help="Domain-to-reference matching rule.",
    )
    parser.add_argument("--n-top-genes", type=int, default=3000, help="Maximum informative genes to retain.")
    parser.add_argument("--no-refine", action="store_true", help="Disable spatial label refinement.")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(args.input)

    refine = (args.modality != "proteomics") and (not args.no_refine)
    variants = [("SpaTune", None), ("Low-frequency", "low_only"), ("High-frequency", "high_only")]
    rows = []
    full_report = {}

    for name, ablation in variants:
        model = SpaTune(
            adata,
            modality=args.modality,
            k=args.k,
            engine=args.engine,
            n_top_genes=args.n_top_genes,
            epochs=args.epochs,
            ablation=ablation,
            device=args.device,
            seed=args.seed,
        )
        out = model.train(verbose=False)
        out = model.cluster(
            out,
            n_clusters=args.n_clusters,
            method=args.cluster_method,
            refine=refine,
        )

        s_lbl = out.obs[args.label_key]
        valid = s_lbl.notna().to_numpy() & (
            ~s_lbl.astype(str).str.strip().str.lower().isin(["nan", "none", "na", "null", ""]).to_numpy()
        )
        y_true = s_lbl.astype(str).to_numpy()[valid]
        y_pred = out.obs["spatune_domain"].astype(str).to_numpy()[valid]
        emb_key = "X_spatune_joint" if "X_spatune_joint" in out.obsm else "X_spatune"
        c_res = evaluate_clustering(y_true, y_pred, embedding=out.obsm[emb_key][valid])
        m_res = evaluate_microdomain_segmentation(y_true, y_pred, matching=args.matching)

        rows.append(
            {
                "variant": name,
                **c_res,
                "Macro_F1": m_res["Macro_F1"],
                "matching": args.matching,
                "backend": out.uns.get("spatune_cluster_info", {}).get("backend"),
            }
        )
        full_report[name] = {
            "clustering": c_res,
            "microdomains": m_res,
            "cluster_info": out.uns.get("spatune_cluster_info", {}),
        }
        print(f"[{name:14s}] ARI={c_res['ARI']:.4f}  NMI={c_res['NMI']:.4f}  Macro-F1={m_res['Macro_F1']:.4f}")

    pd.DataFrame(rows).to_csv(args.output / "ablation_summary.csv", index=False)
    (args.output / "ablation_metrics.json").write_text(json.dumps(full_report, indent=2) + "\n")


if __name__ == "__main__":
    main()
