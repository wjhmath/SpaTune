#!/usr/bin/env python3
"""Multi-section 3D volumetric spatial domain reconstruction benchmark (e.g., Flysta3D)."""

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
    parser = argparse.ArgumentParser(description="Run SpaTune 3D volumetric tissue modeling.")
    parser.add_argument("--input", type=Path, required=True, help="Aligned 3D stack .h5ad with obsm['spatial'] (N, 3).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-clusters", type=int, required=True)
    parser.add_argument("--label-key", default=None)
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
    exclude_labels = _parse_exclude_labels(args.exclude_labels)
    if args.eval_mask_key:
        if args.eval_mask_key not in adata.obs:
            raise KeyError(f"eval_mask_key {args.eval_mask_key!r} not found in adata.obs")
        _ = parse_bool_mask(adata.obs[args.eval_mask_key])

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
        "n_clusters": int(args.n_clusters),
        "z_scale": args.z_scale,
        "section_key": args.section_key,
        "gene_selection": args.gene_selection,
        "gene_graph": args.gene_graph,
        "pre_smooth": not args.no_pre_smooth,
        "excluded_labels": list(exclude_labels),
        "eval_mask_key": args.eval_mask_key,
        "eval_mask_sha256": _sha256_mask(valid),
        "obs_ids_sha256": _sha256_ids(out.obs_names.astype(str)),
        "cluster_info": out.uns.get("spatune_cluster_info", {}),
    }
    if args.label_key and args.label_key in out.obs and np.any(valid):
        y_true = out.obs[args.label_key].astype(str).to_numpy()[valid]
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
