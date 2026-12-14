#!/usr/bin/env python3
"""Multi-section 3D volumetric spatial domain reconstruction benchmark (e.g., Flysta3D)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(args.input)

    model = SpaTune(
        adata,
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

    summary = {"n_obs": int(out.n_obs), "n_clusters": int(args.n_clusters), "z_scale": args.z_scale}
    if args.label_key and args.label_key in out.obs:
        valid = out.obs[args.label_key].notna().to_numpy()
        y_true = out.obs[args.label_key].astype(str).to_numpy()[valid]
        y_pred = out.obs["spatune_domain"].astype(str).to_numpy()[valid]
        summary["clustering"] = evaluate_clustering(y_true, y_pred, embedding=out.obsm["X_spatune"][valid])
        summary["organs"] = evaluate_microdomain_segmentation(y_true, y_pred)

    (args.output / "metrics_3d.json").write_text(json.dumps(summary, indent=2) + "\n")
    out.write_h5ad(args.output / "spatune_3d_output.h5ad")
    print(json.dumps(summary.get("clustering", summary), indent=2))


if __name__ == "__main__":
    main()
