#!/usr/bin/env python3
"""Multi-angle (45 to 270 deg) cross-slice rigid and diffeomorphic alignment benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

from SpaTune import SpaTune, align_slices, evaluate_alignment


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
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--rigid-only", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    ad1 = sc.read_h5ad(args.moving)
    ad2 = sc.read_h5ad(args.target)
    common = ad1.var_names.intersection(ad2.var_names)
    ad1_c, ad2_c = ad1[:, common].copy(), ad2[:, common].copy()

    s1 = np.asarray(ad1_c.obsm["spatial"][:, :2], dtype=np.float64)
    s2 = np.asarray(ad2_c.obsm["spatial"][:, :2], dtype=np.float64)
    span = max(float(np.ptp(s1)), float(np.ptp(s2)), 1.0)
    ad1_c.obsm["spatial"] = s1
    ad2_c.obsm["spatial"] = s2 + np.array([[span * 20.0, 0.0]])

    comb = ad.concat([ad1_c, ad2_c], index_unique="-")
    comb = SpaTune(comb, epochs=args.epochs, device=args.device, seed=args.seed).train(verbose=True)
    e_joint = comb.obsm["X_spatune_joint"]
    f1, f2 = e_joint[: ad1.n_obs], e_joint[ad1.n_obs :]

    x1 = ad1_c.X.toarray() if sparse.issparse(ad1_c.X) else np.asarray(ad1_c.X)
    x2 = ad2_c.X.toarray() if sparse.issparse(ad2_c.X) else np.asarray(ad2_c.X)
    y1 = ad1.obs[args.label_key].astype(str).to_numpy()
    y2 = ad2.obs[args.label_key].astype(str).to_numpy()

    rows = []
    for deg in args.angles:
        s1_rot = _rotate(s1, deg)
        aligned_xy, info = align_slices(s1_rot, s2, f1, f2, nonrigid=not args.rigid_only)
        scores = evaluate_alignment(aligned_xy, s2, y1, y2, expr_moving=x1, expr_target=x2)
        rows.append({"angle_deg": deg, **scores, **info})
        print(f"[Angle {deg:5.1f} deg] CI={scores['CI']:.4f}  PCC={scores['PCC']:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(args.output / "alignment_rotation_scores.csv", index=False)
    summary = {"mean_CI": float(df["CI"].mean()), "mean_PCC": float(df["PCC"].mean())}
    (args.output / "alignment_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
