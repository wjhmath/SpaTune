#!/usr/bin/env python3
"""Unified SpaTune spatial domain and microdomain benchmark runner."""

from __future__ import annotations

import argparse
import json
import sys
import time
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
    parser = argparse.ArgumentParser(description="Run SpaTune spatial domain benchmark.")
    parser.add_argument("--input", type=Path, required=True, help="Input .h5ad file.")
    parser.add_argument("--output", type=Path, required=True, help="Output directory.")
    parser.add_argument("--n-clusters", type=int, required=True, help="Target domain count C.")
    parser.add_argument("--label-key", default=None, help="Optional reference annotation column in adata.obs.")
    parser.add_argument("--modality", choices=["transcriptomics", "proteomics"], default="transcriptomics")
    parser.add_argument("--k", type=int, default=None, help="Spatial k-NN degree (default: 6, or 10 for N>10^5).")
    parser.add_argument("--rad-cutoff", type=float, default=None, help="Optional spatial radius cutoff (overrides k-NN).")
    parser.add_argument("--engine", choices=["auto", "spectral", "sparse"], default="auto", help="SpaTune computational engine.")
    parser.add_argument("--n-top-genes", type=int, default=3000, help="Maximum informative genes to retain.")
    parser.add_argument("--section-key", default=None, help="Optional obs column for within-section 2D modeling.")
    parser.add_argument("--no-refine", action="store_true", help="Disable spatial label refinement (default off for proteomics).")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument(
        "--cluster-method",
        choices=["auto", "mclust", "gmm", "minibatch_kmeans", "leiden", "louvain"],
        default="auto",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    t0 = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(args.input)

    refine = (args.modality != "proteomics") and (not args.no_refine)
    model = SpaTune(
        adata,
        modality=args.modality,
        section_key=args.section_key,
        k=args.k,
        rad_cutoff=args.rad_cutoff,
        n_top_genes=args.n_top_genes,
        engine=args.engine,
        epochs=args.epochs,
        device=args.device,
        seed=args.seed,
    )
    out = model.train(verbose=True)
    out = model.cluster(out, n_clusters=args.n_clusters, method=args.cluster_method, refine=refine)

    pred_df = pd.DataFrame(
        {
            "observation_id": out.obs_names.astype(str),
            "initial_domain": out.obs["spatune_domain_initial"].astype(str),
            "refined_domain": out.obs["spatune_domain"].astype(str),
        }
    )
    pred_df.to_csv(args.output / "predictions.csv", index=False)

    summary: dict[str, object] = {
        "model": "SpaTune",
        "version": "1.0.2",
        "n_obs": int(out.n_obs),
        "n_vars": int(out.n_vars),
        "n_clusters": int(args.n_clusters),
        "modality": args.modality,
        "cluster_info": out.uns.get("spatune_cluster_info", {}),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    if args.label_key and args.label_key in out.obs:
        s_lbl = out.obs[args.label_key]
        valid = s_lbl.notna().to_numpy() & (
            ~s_lbl.astype(str).str.strip().str.lower().isin(["nan", "none", "na", "null", ""]).to_numpy()
        )
        y_true = s_lbl.astype(str).to_numpy()[valid]
        y_pred = out.obs["spatune_domain"].astype(str).to_numpy()[valid]
        emb_key = "X_spatune_joint" if "X_spatune_joint" in out.obsm else "X_spatune"
        emb = out.obsm[emb_key][valid]
        summary["clustering"] = evaluate_clustering(y_true, y_pred, embedding=emb)
        summary["microdomains"] = evaluate_microdomain_segmentation(y_true, y_pred)

    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    out.write_h5ad(args.output / "spatune_output.h5ad")
    print(json.dumps(summary.get("clustering", summary), indent=2))


if __name__ == "__main__":
    main()
