#!/usr/bin/env python3
"""Unified SpaTune spatial domain and microdomain benchmark runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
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
    parse_bool_mask,
)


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
    parser = argparse.ArgumentParser(description="Run SpaTune spatial domain benchmark.")
    parser.add_argument("--input", type=Path, required=True, help="Input .h5ad file.")
    parser.add_argument("--output", type=Path, required=True, help="Output directory.")
    parser.add_argument("--n-clusters", type=int, required=True, help="Target domain count C.")
    parser.add_argument("--label-key", default=None, help="Optional reference annotation column in adata.obs.")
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
    exclude_labels = _parse_exclude_labels(args.exclude_labels)
    if args.eval_mask_key:
        if args.eval_mask_key not in adata.obs:
            raise KeyError(f"eval_mask_key {args.eval_mask_key!r} not found in adata.obs")
        _ = parse_bool_mask(adata.obs[args.eval_mask_key])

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

    n_total = int(out.n_obs)
    n_train = n_total
    valid = np.ones(n_total, dtype=bool)
    if args.label_key and args.label_key in out.obs:
        valid = build_eval_mask(out.obs[args.label_key], exclude_labels=exclude_labels)
    if args.eval_mask_key:
        if args.eval_mask_key not in out.obs:
            raise KeyError(f"eval_mask_key {args.eval_mask_key!r} not found in adata.obs")
        valid = valid & parse_bool_mask(out.obs[args.eval_mask_key])

    summary: dict[str, object] = {
        "model": "SpaTune",
        "version": __version__,
        "n_obs": n_total,
        "n_total": n_total,
        "n_train": n_train,
        "n_eval": int(valid.sum()),
        "n_vars": int(out.n_vars),
        "n_clusters": int(args.n_clusters),
        "modality": args.modality,
        "excluded_labels": list(exclude_labels),
        "eval_mask_key": args.eval_mask_key,
        "eval_mask_sha256": _sha256_mask(valid),
        "obs_ids_sha256": _sha256_ids(out.obs_names.astype(str)),
        "cluster_info": out.uns.get("spatune_cluster_info", {}),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    if args.label_key and args.label_key in out.obs and np.any(valid):
        y_true = out.obs[args.label_key].astype(str).to_numpy()[valid]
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
