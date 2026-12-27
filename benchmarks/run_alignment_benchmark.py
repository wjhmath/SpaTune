#!/usr/bin/env python3
"""Multi-angle (45 to 270 deg) cross-slice rigid and diffeomorphic alignment benchmark."""

from __future__ import annotations

import argparse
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

from SpaTune import align_adata_slices, evaluate_alignment


def _is_count_like(x_mat) -> bool:
    arr = x_mat.data if sparse.issparse(x_mat) else np.asarray(x_mat).ravel()
    if arr.size == 0:
        return True
    sample = arr[: min(len(arr), 50_000)]
    if np.any(sample < 0):
        return False
    return bool(np.nanmax(sample) > 25.0 or np.allclose(sample, np.round(sample), atol=1e-4))


def _valid_label_mask(series: pd.Series) -> np.ndarray:
    not_null = series.notna().to_numpy()
    s_str = series.astype(str).str.strip().str.lower().to_numpy()
    return not_null & (~np.isin(s_str, ["nan", "none", "na", "null", ""]))


def _rotate(xy: np.ndarray, deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    rot = np.array([[c, s], [-s, c]], dtype=np.float64)
    center = xy.mean(axis=0, keepdims=True)
    return (xy - center) @ rot + center


def _prepare_cp1k_log1p(x_mat, is_counts: bool) -> np.ndarray:
    arr = x_mat.toarray().astype(np.float64) if sparse.issparse(x_mat) else np.asarray(x_mat, dtype=np.float64)
    if not is_counts:
        return arr
    sums = arr.sum(axis=1, keepdims=True)
    return np.log1p(arr * 1000.0 / np.maximum(sums, 1.0))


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

    is_counts1 = _is_count_like(ad1_c.X)
    is_counts2 = _is_count_like(ad2_c.X)
    x1_raw = ad1_c.X.tocsr() if sparse.issparse(ad1_c.X) else np.asarray(ad1_c.X, dtype=np.float64)
    x2_raw = ad2_c.X.tocsr() if sparse.issparse(ad2_c.X) else np.asarray(ad2_c.X, dtype=np.float64)

    valid1 = _valid_label_mask(ad1.obs[args.label_key])
    valid2 = _valid_label_mask(ad2.obs[args.label_key])
    y1 = ad1.obs[args.label_key].astype(str).to_numpy()
    y2 = ad2.obs[args.label_key].astype(str).to_numpy()

    rows = []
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
        )
        rigid_ci = (
            evaluate_alignment(rigid_xy[valid1], s2[valid2], y1[valid1], y2[valid2])["CI"]
            if (np.any(valid1) and np.any(valid2))
            else 0.0
        )
        warped_ci = (
            evaluate_alignment(aligned_xy[valid1], s2[valid2], y1[valid1], y2[valid2])["CI"]
            if (np.any(valid1) and np.any(valid2))
            else 0.0
        )
        full_gene_pcc = evaluate_alignment(
            aligned_xy, s2, y1, y2, expr_moving=x1_raw, expr_target=x2_raw
        )["PCC"]

        held_genes = info.get("held_out_genes", [])
        if held_genes:
            held_ix1 = ad1_c.var_names.get_indexer(held_genes)
            held_ix2 = ad2_c.var_names.get_indexer(held_genes)
            xh1 = _prepare_cp1k_log1p(ad1_c.X[:, held_ix1], is_counts=is_counts1)
            xh2 = _prepare_cp1k_log1p(ad2_c.X[:, held_ix2], is_counts=is_counts2)
            held_out_pcc = evaluate_alignment(
                aligned_xy, s2, y1, y2, expr_moving=xh1, expr_target=xh2
            )["PCC"]
        else:
            held_out_pcc = float("nan")

        min_tissue_jac = float(info.get("min_tissue_jacobian", info.get("min_jacobian", 1.0)))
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
            "held_out_PCC": held_out_pcc,
            "full_gene_PCC": full_gene_pcc,
            "PCC": full_gene_pcc,
            "min_tissue_jacobian": min_tissue_jac,
            **scalar_info,
        }
        rows.append(row)
        print(
            f"[Angle {deg:5.1f} deg] rigid_CI={rigid_ci:.4f}  warped_CI={warped_ci:.4f}  "
            f"held_out_PCC={held_out_pcc:.4f}  full_gene_PCC={full_gene_pcc:.4f}  "
            f"min_tissue_J={min_tissue_jac:.4f}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(args.output / "alignment_rotation_scores.csv", index=False)
    summary = {
        "holdout_fraction": float(args.holdout_fraction),
        "n_fit_genes": int(df["n_fit_genes"].iloc[0]) if "n_fit_genes" in df else None,
        "n_held_out_genes": int(df["n_held_out_genes"].iloc[0]) if "n_held_out_genes" in df else 0,
        "mean_rigid_CI": float(df["rigid_CI"].mean()),
        "mean_warped_CI": float(df["warped_CI"].mean()),
        "mean_CI": float(df["CI"].mean()),
        "mean_held_out_PCC": float(df["held_out_PCC"].mean()) if not df["held_out_PCC"].isna().all() else None,
        "mean_full_gene_PCC": float(df["full_gene_PCC"].mean()),
        "mean_PCC": float(df["PCC"].mean()),
        "min_tissue_jacobian": float(df["min_tissue_jacobian"].min()),
    }
    (args.output / "alignment_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
