#!/usr/bin/env python3
"""Multi-section 3D volumetric spatial domain reconstruction benchmark (e.g., Flysta3D)."""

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
    parser = argparse.ArgumentParser(description="Run SpaTune 3D volumetric tissue modeling.")
    parser.add_argument("--input", type=Path, required=True, help="Aligned 3D stack .h5ad with obsm['spatial'] (N, 3).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-clusters", type=int, required=True)
    parser.add_argument("--label-key", default=None)
    parser.add_argument("--z-scale", type=float, default=1.0, help="Z-axis distance multiplier.")
    parser.add_argument(
        "--section-key",
        default=None,
        help="Optional obs column for disconnected within-slice 2D baseline across a multi-slice stack.",
    )
    parser.add_argument(
        "--gene-selection",
        choices=["gft", "variance"],
        default="gft",
        help="Feature selection mode: 'gft' (default) or 'variance' (median-library log1p variance).",
    )
    parser.add_argument(
        "--gene-graph",
        choices=["threshold", "knn"],
        default="threshold",
        help="Gene co-expression graph mode: 'threshold' (default) or 'knn' (top-6 positive Pearson neighbors).",
    )
    parser.add_argument(
        "--no-pre-smooth",
        action="store_true",
        help="Disable spectral low-pass pre-smoothing and mu+sigma spatial k-NN pruning.",
    )
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(args.input)

    model = SpaTune(
        adata,
        section_key=args.section_key,
        gene_selection=args.gene_selection,
        gene_graph=args.gene_graph,
        pre_smooth=(not args.no_pre_smooth),
        k=args.k,
        z_scale=args.z_scale,
        epochs=args.epochs,
        device=args.device,
        seed=args.seed,
    )
    out = model.train(verbose=True)
    out = model.cluster(out, n_clusters=args.n_clusters, refine=True)

    pd.DataFrame(
        {
            "observation_id": out.obs_names.astype(str),
            "domain_3d": out.obs["spatune_domain"].astype(str),
        }
    ).to_csv(args.output / "domains_3d.csv", index=False)

    summary = {
        "model": "SpaTune",
        "version": "1.0.2",
        "n_obs": int(out.n_obs),
        "n_clusters": int(args.n_clusters),
        "z_scale": args.z_scale,
        "section_key": args.section_key,
        "gene_selection": args.gene_selection,
        "gene_graph": args.gene_graph,
        "pre_smooth": not args.no_pre_smooth,
        "cluster_info": out.uns.get("spatune_cluster_info", {}),
    }
    if args.label_key and args.label_key in out.obs:
        s_lbl = out.obs[args.label_key]
        valid = s_lbl.notna().to_numpy() & (
            ~s_lbl.astype(str).str.strip().str.lower().isin(["nan", "none", "na", "null", ""]).to_numpy()
        )
        y_true = s_lbl.astype(str).to_numpy()[valid]
        y_pred = out.obs["spatune_domain"].astype(str).to_numpy()[valid]
        emb_key = "X_spatune_joint" if "X_spatune_joint" in out.obsm else "X_spatune"
        summary["clustering"] = evaluate_clustering(y_true, y_pred, embedding=out.obsm[emb_key][valid])
        summary["organs"] = evaluate_microdomain_segmentation(y_true, y_pred, matching="iou_hungarian")
        summary["organs_best_cluster"] = evaluate_microdomain_segmentation(y_true, y_pred, matching="best")

    (args.output / "metrics_3d.json").write_text(json.dumps(summary, indent=2) + "\n")
    out.write_h5ad(args.output / "spatune_3d_output.h5ad")
    print(json.dumps(summary.get("clustering", summary), indent=2))


if __name__ == "__main__":
    main()
