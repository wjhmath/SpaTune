#!/usr/bin/env python3
"""Unified SpaTune spatial domain and microdomain benchmark runner."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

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
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--cluster-method", choices=["auto", "mclust", "gmm", "minibatch_kmeans"], default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    t0 = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(args.input)

    model = SpaTune(
        adata,
        modality=args.modality,
        k=args.k,
        epochs=args.epochs,
        device=args.device,
        seed=args.seed,
    )
    out = model.train(verbose=True)
    out = model.cluster(out, n_clusters=args.n_clusters, method=args.cluster_method, refine=True)

    pred_df = pd.DataFrame(
        {
            "observation_id": out.obs_names.astype(str),
            "initial_domain": out.obs["spatune_domain_initial"].astype(str),
            "refined_domain": out.obs["spatune_domain"].astype(str),
        }
    )
    pred_df.to_csv(args.output / "predictions.csv", index=False)

    summary: dict[str, object] = {
        "n_obs": int(out.n_obs),
        "n_vars": int(out.n_vars),
        "n_clusters": int(args.n_clusters),
        "modality": args.modality,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    if args.label_key and args.label_key in out.obs:
        valid = out.obs[args.label_key].notna().to_numpy()
        y_true = out.obs[args.label_key].astype(str).to_numpy()[valid]
        y_pred = out.obs["spatune_domain"].astype(str).to_numpy()[valid]
        emb = out.obsm["X_spatune"][valid]
        summary["clustering"] = evaluate_clustering(y_true, y_pred, embedding=emb)
        summary["microdomains"] = evaluate_microdomain_segmentation(y_true, y_pred)

    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    out.write_h5ad(args.output / "spatune_output.h5ad")
    print(json.dumps(summary.get("clustering", summary), indent=2))


if __name__ == "__main__":
    main()
