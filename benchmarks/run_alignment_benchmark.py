#!/usr/bin/env python3
"""Multi-angle (45 to 270 deg) cross-slice rigid and diffeomorphic alignment benchmark."""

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
from scipy import sparse

from SpaTune import (
    DEFAULT_EXCLUDED_LABELS,
    __version__,
    align_adata_slices,
    build_eval_mask,
    evaluate_alignment,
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


def _sha256_bool_mask(mask: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def _sha256_ids(ids) -> str:
    payload = "\n".join(str(x) for x in ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _rotate(xy: np.ndarray, deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    rot = np.array([[c, s], [-s, c]], dtype=np.float64)
    center = xy.mean(axis=0, keepdims=True)
    return (xy - center) @ rot + center


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 6-angle SpaTune alignment benchmark.")
    parser.add_argument("--moving", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--label-key", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--angles", nargs="+", type=float, default=[45, 90, 135, 180, 225, 270])
    parser.add_argument(
        "--holdout-fraction",
        type=float,
        default=0.25,
        help="Disjoint held-out gene fraction excluded from model and warp fitting (default: 0.25).",
    )
    parser.add_argument("--holdout-seed", type=int, default=42)
    parser.add_argument(
        "--exclude-labels",
        nargs="*",
        default=None,
        help="Optional label values excluded strictly post-alignment during CI evaluation (default: DEFAULT_EXCLUDED_LABELS).",
    )
    parser.add_argument(
        "--eval-mask-key",
        default=None,
        help="Optional boolean obs column restricting post-alignment evaluation spots.",
    )
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--rigid-only", action="store_true")
    parser.add_argument("--no-reflection", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    ad1 = sc.read_h5ad(args.moving)
    ad2 = sc.read_h5ad(args.target)
    common = ad1.var_names.intersection(ad2.var_names, sort=False)
    ad1_c, ad2_c = ad1[:, common].copy(), ad2[:, common].copy()

    s1 = np.asarray(ad1_c.obsm["spatial"][:, :2], dtype=np.float64)
    s2 = np.asarray(ad2_c.obsm["spatial"][:, :2], dtype=np.float64)
    ad2_c.obsm["spatial"] = s2

    exclude_labels = _parse_exclude_labels(args.exclude_labels)
    valid1 = build_eval_mask(ad1.obs[args.label_key], exclude_labels=exclude_labels)
    valid2 = build_eval_mask(ad2.obs[args.label_key], exclude_labels=exclude_labels)
    if args.eval_mask_key:
        if args.eval_mask_key not in ad1.obs:
            raise KeyError(f"eval_mask_key {args.eval_mask_key!r} not found in moving adata.obs")
        if args.eval_mask_key not in ad2.obs:
            raise KeyError(f"eval_mask_key {args.eval_mask_key!r} not found in target adata.obs")
        valid1 = valid1 & parse_bool_mask(ad1.obs[args.eval_mask_key])
        valid2 = valid2 & parse_bool_mask(ad2.obs[args.eval_mask_key])

    y1 = ad1.obs[args.label_key].astype(str).to_numpy()
    y2 = ad2.obs[args.label_key].astype(str).to_numpy()

    n_moving = int(ad1_c.n_obs)
    n_target = int(ad2_c.n_obs)
    n_total = n_moving + n_target
    n_train = n_total  # Zero annotation-based filtering inside training
    n_eval_moving = int(valid1.sum())
    n_eval_target = int(valid2.sum())
    n_eval = n_eval_moving + n_eval_target
    eval_mask_sha256 = _sha256_bool_mask(np.concatenate([valid1, valid2]))
    obs_ids_sha256 = _sha256_ids(list(ad1_c.obs_names.astype(str)) + list(ad2_c.obs_names.astype(str)))

    rows = []
    first_info: dict = {}
    for idx_ang, deg in enumerate(args.angles):
        s1_rot = _rotate(s1, deg)
        rigid_xy, aligned_xy, info = align_adata_slices(
            ad1_c,
            ad2_c,
            coords_moving=s1_rot,
            epochs=args.epochs,
            allow_reflection=not args.no_reflection,
            nonrigid=not args.rigid_only,
            holdout_fraction=args.holdout_fraction,
            holdout_seed=args.holdout_seed,
            device=args.device,
            seed=args.seed,
            verbose=(idx_ang == 0),
            label_key=args.label_key,
            exclude_labels=exclude_labels,
        )
        if idx_ang == 0:
            first_info = info
        rigid_ci = (
            evaluate_alignment(
                rigid_xy[valid1], s2[valid2], y1[valid1], y2[valid2], exclude_labels=exclude_labels
            )["CI"]
            if (np.any(valid1) and np.any(valid2))
            else 0.0
        )
        warped_ci = (
            evaluate_alignment(
                aligned_xy[valid1], s2[valid2], y1[valid1], y2[valid2], exclude_labels=exclude_labels
            )["CI"]
            if (np.any(valid1) and np.any(valid2))
            else 0.0
        )
        all_gene_pcc = float(info["all_gene_pcc"])
        held_out_pcc_val = info.get("held_out_pcc")
        held_out_pcc = float(held_out_pcc_val) if held_out_pcc_val is not None else float("nan")
        min_tissue_jac = float(info["min_tissue_jacobian"])
        min_grid_jac = float(info["min_grid_jacobian"])

        scalar_info = {
            k: v
            for k, v in info.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        row = {
            "angle_deg": deg,
            "rigid_CI": rigid_ci,
            "warped_CI": warped_ci,
            "CI": warped_ci,
            "ci": warped_ci,
            "held_out_PCC": held_out_pcc,
            "held_out_pcc": held_out_pcc,
            "full_gene_PCC": all_gene_pcc,
            "all_gene_pcc": all_gene_pcc,
            "PCC": all_gene_pcc,
            "min_tissue_jacobian": min_tissue_jac,
            "min_grid_jacobian": min_grid_jac,
            "n_total": n_total,
            "n_train": n_train,
            "n_eval": n_eval,
            "eval_mask_sha256": eval_mask_sha256,
            "fit_genes_sha256": info["fit_genes_sha256"],
            "held_out_genes_sha256": info["held_out_genes_sha256"],
            **scalar_info,
        }
        rows.append(row)
        print(
            f"[Angle {deg:5.1f} deg] rigid_CI={rigid_ci:.4f}  warped_CI={warped_ci:.4f}  "
            f"held_out_pcc={held_out_pcc:.4f}  all_gene_pcc={all_gene_pcc:.4f}  "
            f"min_tissue_J={min_tissue_jac:.4f}  min_grid_J={min_grid_jac:.4f}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(args.output / "alignment_rotation_scores.csv", index=False)
    mean_ci = float(df["ci"].mean())
    mean_all_pcc = float(df["all_gene_pcc"].mean())
    mean_held_pcc = float(df["held_out_pcc"].mean()) if not df["held_out_pcc"].isna().all() else None
    summary = {
        "model": "SpaTune",
        "version": __version__,
        "n_total": n_total,
        "n_train": n_train,
        "n_eval": n_eval,
        "n_moving": n_moving,
        "n_target": n_target,
        "n_eval_moving": n_eval_moving,
        "n_eval_target": n_eval_target,
        "excluded_labels": list(exclude_labels),
        "eval_mask_sha256": eval_mask_sha256,
        "obs_ids_sha256": obs_ids_sha256,
        "holdout_fraction": float(args.holdout_fraction),
        "holdout_seed": int(args.holdout_seed),
        "holdout_rule": first_info.get("holdout_rule", "random_permutation_seed"),
        "n_fit_genes": int(df["n_fit_genes"].iloc[0]) if "n_fit_genes" in df else None,
        "n_held_out_genes": int(df["n_held_out_genes"].iloc[0]) if "n_held_out_genes" in df else 0,
        "fit_genes_sha256": first_info.get("fit_genes_sha256"),
        "held_out_genes_sha256": first_info.get("held_out_genes_sha256"),
        "ci": mean_ci,
        "all_gene_pcc": mean_all_pcc,
        "held_out_pcc": mean_held_pcc,
        "mean_rigid_CI": float(df["rigid_CI"].mean()),
        "mean_warped_CI": mean_ci,
        "mean_CI": mean_ci,
        "mean_held_out_PCC": mean_held_pcc,
        "mean_full_gene_PCC": mean_all_pcc,
        "mean_PCC": mean_all_pcc,
        "min_tissue_jacobian": float(df["min_tissue_jacobian"].min()),
        "min_grid_jacobian": float(df["min_grid_jacobian"].min()),
    }
    (args.output / "alignment_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
