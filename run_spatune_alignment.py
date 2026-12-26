#!/usr/bin/env python3
"""Command-line interface for SpaTune cross-slice rigid and non-rigid spatial alignment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import scanpy as sc

from SpaTune import align_adata_slices


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SpaTune cross-slice spatial alignment.")
    parser.add_argument("--moving", type=Path, required=True, help="Moving section .h5ad file.")
    parser.add_argument("--target", type=Path, required=True, help="Reference section .h5ad file.")
    parser.add_argument("--output", type=Path, required=True, help="Aligned moving .h5ad output path.")
    parser.add_argument("--epochs", type=int, default=600, help="Shared SpaTune training epochs.")
    parser.add_argument("--rigid-only", action="store_true", help="Skip diffeomorphic non-rigid refinement.")
    parser.add_argument("--no-reflection", action="store_true", help="Disable mirror reflection candidates in rigid search.")
    parser.add_argument("--device", default="auto", help="PyTorch device.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    args = parser.parse_args()

    ad_mov = sc.read_h5ad(args.moving)
    ad_tgt = sc.read_h5ad(args.target)

    rigid_xy, aligned_xy, info = align_adata_slices(
        ad_mov,
        ad_tgt,
        epochs=args.epochs,
        allow_reflection=not args.no_reflection,
        nonrigid=not args.rigid_only,
        device=args.device,
        seed=args.seed,
        verbose=True,
    )
    ad_mov.obsm["spatial_rigid"] = rigid_xy.astype(np.float32)
    ad_mov.obsm["spatial_aligned"] = aligned_xy.astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ad_mov.write_h5ad(args.output)
    print(f"[SpaTune Alignment] Done ({info}) -> {args.output}")


if __name__ == "__main__":
    main()
