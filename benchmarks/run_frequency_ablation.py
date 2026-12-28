#!/usr/bin/env python3
"""Controlled frequency & single-factor ablation benchmark for spectral and sparse SpaTune."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import scanpy as sc

from SpaTune import (
    DEFAULT_EXCLUDED_LABELS,
    SpaTune,
    __version__,
    build_eval_mask,
    evaluate_clustering,
    evaluate_microdomain_segmentation,
)
from SpaTune.sparse_model import VALID_SPARSE_ABLATIONS

_MODE_DISPLAY: dict[str, str] = {
    "full": "SpaTune",
    "fixed_gate": "Fixed-gate",
    "no_high": "No-high",
    "no_pruned_graph": "No-pruned-graph",
    "no_align_loss": "No-align-loss",
    "low_only": "Low-frequency",
    "high_only": "High-frequency",
}

_SUITES: dict[str, list[str]] = {
    "frequency": ["full", "low_only", "high_only"],
    "single_factor": ["full", "fixed_gate", "no_high", "no_pruned_graph", "no_align_loss"],
    "all": ["full", "fixed_gate", "no_high", "no_pruned_graph", "no_align_loss", "low_only", "high_only"],
}


def _parse_exclude_labels(raw: list[str] | None) -> tuple[str, ...]:
    if raw is None:
        return DEFAULT_EXCLUDED_LABELS
    out: list[str] = []
    for tok in raw:
        for part in str(tok).split(","):
            out.append(part.strip())
    return tuple(out)


def _sha256_ids(ids) -> str:
    return hashlib.sha256("\n".join(str(x) for x in ids).encode("utf-8")).hexdigest()


def _sha256_mask(mask: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled frequency and single-factor ablation benchmark.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-clusters", type=int, required=True)
    parser.add_argument("--label-key", required=True)
    parser.add_argument(
        "--exclude-labels",
        nargs="*",
        default=None,
        help="Optional label values excluded strictly post-hoc during evaluation (default: DEFAULT_EXCLUDED_LABELS).",
    )
    parser.add_argument(
        "--eval-mask-key",
        default=None,
        help="Optional boolean column in adata.obs specifying post-hoc evaluation spots.",
    )
    parser.add_argument("--modality", choices=["transcriptomics", "proteomics"], default="transcriptomics")
    parser.add_argument("--k", type=int, default=None, help="Spatial k-NN degree (default: 6, or 10 for N>10^5).")
    parser.add_argument(
        "--engine",
        choices=["auto", "spectral", "sparse"],
        default="auto",
        help="SpaTune computational engine.",
    )
    parser.add_argument(
        "--ablation-suite",
        choices=list(_SUITES.keys()),
        default="frequency",
        help="Preset suite: 'frequency' (full/low_only/high_only), 'single_factor' (sparse single-factor controls), or 'all'.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(VALID_SPARSE_ABLATIONS),
        default=None,
        help="Explicit list of ablation modes to run (overrides --ablation-suite).",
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
    exclude_labels = _parse_exclude_labels(args.exclude_labels)

    refine = (args.modality != "proteomics") and (not args.no_refine)
    selected_modes = list(args.modes) if args.modes is not None else list(_SUITES[args.ablation_suite])
    rows = []
    full_report: dict[str, object] = {}
    provenance: dict[str, object] = {}

    for mode in selected_modes:
        name = _MODE_DISPLAY[mode]
        ablation_arg = None if mode == "full" else mode
        model = SpaTune(
            adata,
            modality=args.modality,
            k=args.k,
            engine=args.engine,
            n_top_genes=args.n_top_genes,
            epochs=args.epochs,
            ablation=ablation_arg,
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

        valid = build_eval_mask(out.obs[args.label_key], exclude_labels=exclude_labels)
        if args.eval_mask_key:
            if args.eval_mask_key not in out.obs:
                raise KeyError(f"eval_mask_key {args.eval_mask_key!r} not found in adata.obs")
            valid = valid & out.obs[args.eval_mask_key].astype(bool).to_numpy()

        n_total = int(out.n_obs)
        n_train = n_total
        n_eval = int(valid.sum())
        if not provenance:
            provenance = {
                "model": "SpaTune",
                "version": __version__,
                "n_total": n_total,
                "n_train": n_train,
                "n_eval": n_eval,
                "excluded_labels": list(exclude_labels),
                "eval_mask_key": args.eval_mask_key,
                "eval_mask_sha256": _sha256_mask(valid),
                "obs_ids_sha256": _sha256_ids(out.obs_names.astype(str)),
                "modes": selected_modes,
            }

        y_true = out.obs[args.label_key].astype(str).to_numpy()[valid]
        y_pred = out.obs["spatune_domain"].astype(str).to_numpy()[valid]
        emb_key = "X_spatune_joint" if "X_spatune_joint" in out.obsm else "X_spatune"
        c_res = evaluate_clustering(y_true, y_pred, embedding=out.obsm[emb_key][valid])
        m_res = evaluate_microdomain_segmentation(y_true, y_pred, matching=args.matching)

        rows.append(
            {
                "variant": name,
                "mode": mode,
                **c_res,
                "Macro_F1": m_res["Macro_F1"],
                "matching": args.matching,
                "n_total": n_total,
                "n_train": n_train,
                "n_eval": n_eval,
                "backend": out.uns.get("spatune_cluster_info", {}).get("backend"),
            }
        )
        full_report[name] = {
            "mode": mode,
            "n_total": n_total,
            "n_train": n_train,
            "n_eval": n_eval,
            "clustering": c_res,
            "microdomains": m_res,
            "cluster_info": out.uns.get("spatune_cluster_info", {}),
        }
        print(f"[{name:16s}] ARI={c_res['ARI']:.4f}  NMI={c_res['NMI']:.4f}  Macro-F1={m_res['Macro_F1']:.4f}")

    full_report["_provenance"] = provenance
    full_report.update(provenance)
    pd.DataFrame(rows).to_csv(args.output / "ablation_summary.csv", index=False)
    (args.output / "ablation_metrics.json").write_text(json.dumps(full_report, indent=2) + "\n")


if __name__ == "__main__":
    main()
