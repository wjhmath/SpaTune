#!/usr/bin/env python3
"""Controlled single-frequency ablation benchmark: Low-frequency vs High-frequency vs Full SpaTune."""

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
    parser = argparse.ArgumentParser(description="Run controlled frequency ablation benchmark.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-clusters", type=int, required=True)
    parser.add_argument("--label-key", required=True)
    parser.add_argument("--modality", choices=["transcriptomics", "proteomics"], default="transcriptomics")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(args.input)

    variants = [("SpaTune", None), ("Low-frequency", "low_only"), ("High-frequency", "high_only")]
    rows = []
    full_report = {}

    for name, ablation in variants:
        model = SpaTune(
            adata,
            modality=args.modality,
            epochs=args.epochs,
            ablation=ablation,
            device=args.device,
            seed=args.seed,
        )
        out = model.train(verbose=False)
        out = model.cluster(out, n_clusters=args.n_clusters, refine=True)

        valid = out.obs[args.label_key].notna().to_numpy()
        y_true = out.obs[args.label_key].astype(str).to_numpy()[valid]
        y_pred = out.obs["spatune_domain"].astype(str).to_numpy()[valid]
        c_res = evaluate_clustering(y_true, y_pred, embedding=out.obsm["X_spatune"][valid])
        m_res = evaluate_microdomain_segmentation(y_true, y_pred)

        rows.append({"variant": name, **c_res, "Macro_F1": m_res["Macro_F1"]})
        full_report[name] = {"clustering": c_res, "microdomains": m_res}
        print(f"[{name:14s}] ARI={c_res['ARI']:.4f}  NMI={c_res['NMI']:.4f}  Macro-F1={m_res['Macro_F1']:.4f}")

    pd.DataFrame(rows).to_csv(args.output / "ablation_summary.csv", index=False)
    (args.output / "ablation_metrics.json").write_text(json.dumps(full_report, indent=2) + "\n")


if __name__ == "__main__":
    main()
