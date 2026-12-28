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
    parse_bool_mask,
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


def _parse_csv_tokens(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in str(raw).split(",") if part.strip()]


def _best_binary_target_f1(mask_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """Compute best-cluster binary F1/Precision/Recall/IoU against a binary target mask."""
    tmask = np.asarray(mask_true, dtype=bool)
    pred = np.asarray(y_pred).astype(str)
    n_true = int(tmask.sum())
    clusters = sorted(set(pred.tolist()))
    best: dict[str, object] = {
        "F1": 0.0,
        "Precision": 0.0,
        "Recall": 0.0,
        "IoU": 0.0,
        "support": n_true,
        "predicted_support": 0,
        "tp": 0,
        "fp": 0,
        "fn": n_true,
        "matched_cluster": None,
    }
    best_f1 = -1.0
    for clu in clusters:
        pmask = pred == clu
        tp = int(np.sum(pmask & tmask))
        n_pred = int(pmask.sum())
        fp = n_pred - tp
        fn = n_true - tp
        f1 = float((2.0 * tp) / max(2 * tp + fp + fn, 1))
        if f1 > best_f1:
            best_f1 = f1
            best = {
                "F1": f1,
                "Precision": float(tp / max(n_pred, 1)),
                "Recall": float(tp / max(n_true, 1)),
                "IoU": float(tp / max(tp + fp + fn, 1)),
                "support": n_true,
                "predicted_support": n_pred,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "matched_cluster": clu,
            }
    return best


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
    parser.add_argument(
        "--binary-target-key",
        default=None,
        help=(
            "Optional obs column (or comma-separated columns for union) defining a binary target "
            "structure (e.g., Endothelial/Vessel on P2CRC). Defaults to --label-key when "
            "--binary-target-labels is supplied."
        ),
    )
    parser.add_argument(
        "--binary-target-labels",
        default=None,
        help=(
            "Optional comma-separated label values defining positive observations for binary target "
            "F1 (e.g., 'Endothelial' or 'Endothelial,Vessel')."
        ),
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
    if args.label_key not in adata.obs:
        raise KeyError(f"label_key {args.label_key!r} not found in adata.obs")
    if args.eval_mask_key:
        if args.eval_mask_key not in adata.obs:
            raise KeyError(f"eval_mask_key {args.eval_mask_key!r} not found in adata.obs")
        _ = parse_bool_mask(adata.obs[args.eval_mask_key])

    binary_keys = _parse_csv_tokens(args.binary_target_key)
    binary_labels = _parse_csv_tokens(args.binary_target_labels)
    use_binary_target = bool(binary_keys or binary_labels)
    if use_binary_target:
        if not binary_keys:
            binary_keys = [args.label_key]
        for bkey in binary_keys:
            if bkey not in adata.obs:
                raise KeyError(f"binary_target_key {bkey!r} not found in adata.obs")
        if not binary_labels:
            for bkey in binary_keys:
                _ = parse_bool_mask(adata.obs[bkey])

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
            valid = valid & parse_bool_mask(out.obs[args.eval_mask_key])

        binary_mask_all: np.ndarray | None = None
        if use_binary_target:
            binary_mask_all = np.zeros(int(out.n_obs), dtype=bool)
            if binary_labels:
                for bkey in binary_keys:
                    vals = out.obs[bkey].astype(str).str.strip().to_numpy()
                    binary_mask_all |= np.isin(vals, binary_labels)
            else:
                for bkey in binary_keys:
                    binary_mask_all |= parse_bool_mask(out.obs[bkey])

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
                "binary_target_keys": binary_keys if use_binary_target else None,
                "binary_target_labels": binary_labels if use_binary_target else None,
            }

        y_true = out.obs[args.label_key].astype(str).to_numpy()[valid]
        y_pred_all = out.obs["spatune_domain"].astype(str).to_numpy()
        y_pred = y_pred_all[valid]
        emb_key = "X_spatune_joint" if "X_spatune_joint" in out.obsm else "X_spatune"
        c_res = evaluate_clustering(y_true, y_pred, embedding=out.obsm[emb_key][valid])
        m_res = evaluate_microdomain_segmentation(y_true, y_pred, matching=args.matching)

        bin_res_eval = None
        bin_res_all = None
        if binary_mask_all is not None:
            bin_res_eval = _best_binary_target_f1(binary_mask_all[valid], y_pred)
            bin_res_all = _best_binary_target_f1(binary_mask_all, y_pred_all)

        row_dict: dict[str, object] = {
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
        report_entry: dict[str, object] = {
            "mode": mode,
            "n_total": n_total,
            "n_train": n_train,
            "n_eval": n_eval,
            "clustering": c_res,
            "microdomains": m_res,
            "cluster_info": out.uns.get("spatune_cluster_info", {}),
        }
        if bin_res_eval is not None and bin_res_all is not None:
            row_dict["binary_target_F1"] = bin_res_eval["F1"]
            row_dict["binary_target_F1_all_obs"] = bin_res_all["F1"]
            row_dict["binary_target_cluster"] = bin_res_eval["matched_cluster"]
            report_entry["binary_target"] = {
                "keys": binary_keys,
                "labels": binary_labels,
                "on_eval_mask": bin_res_eval,
                "on_all_obs": bin_res_all,
            }
        rows.append(row_dict)
        full_report[name] = report_entry
        bin_msg = f"  Binary-F1={bin_res_eval['F1']:.4f}" if bin_res_eval is not None else ""
        print(f"[{name:16s}] ARI={c_res['ARI']:.4f}  NMI={c_res['NMI']:.4f}  Macro-F1={m_res['Macro_F1']:.4f}{bin_msg}")

    full_report["_provenance"] = provenance
    full_report.update(provenance)
    pd.DataFrame(rows).to_csv(args.output / "ablation_summary.csv", index=False)
    (args.output / "ablation_metrics.json").write_text(json.dumps(full_report, indent=2) + "\n")


if __name__ == "__main__":
    main()
