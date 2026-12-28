#!/usr/bin/env python3
"""Command-line interface for SpaTune spatial domain identification and 3D reconstruction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scanpy as sc

from SpaTune import SpaTune


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SpaTune spatial domain identification.")
    parser.add_argument("--input", type=Path, required=True, help="Input .h5ad file with obsm['spatial'].")
    parser.add_argument("--output", type=Path, required=True, help="Output .h5ad file path.")
    parser.add_argument("--n-clusters", type=int, default=None, help="Target number of spatial domains C (omit for Leiden/Louvain auto-partitioning).")
    parser.add_argument("--modality", choices=["transcriptomics", "proteomics"], default="transcriptomics")
    parser.add_argument("--k", type=int, default=None, help="Spatial k-NN degree (default: 6, or 10 for sparse engine).")
    parser.add_argument("--rad-cutoff", type=float, default=None, help="Optional spatial radius cutoff (e.g. 150 for 10x Visium DLPFC).")
    parser.add_argument("--epochs", type=int, default=600, help="Training epochs (default: 600).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate (default: 1e-3).")
    parser.add_argument("--rho-spec", type=float, default=20.0, help="Spectral reconstruction loss weight.")
    parser.add_argument("--z-scale", type=float, default=1.0, help="Z-axis multiplier for 3D stacks.")
    parser.add_argument(
        "--cluster-method",
        choices=["auto", "mclust", "gmm", "minibatch_kmeans", "leiden", "louvain"],
        default="auto",
    )
    parser.add_argument("--no-refine", action="store_true", help="Disable two-stage statistical refinement.")
    parser.add_argument(
        "--ablation",
        choices=["full", "fixed_gate", "no_high", "no_pruned_graph", "no_align_loss", "low_only", "high_only"],
        default=None,
    )
    parser.add_argument(
        "--engine",
        choices=["auto", "spectral", "sparse"],
        default="auto",
        help="Execution engine ('auto' uses spectral for N<=100,000 and sparse GPU for N>100,000).",
    )
    parser.add_argument("--device", default="auto", help="PyTorch device ('auto', 'cpu', 'cuda:0', 'mps').")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    args = parser.parse_args()

    adata = sc.read_h5ad(args.input)
    model = SpaTune(
        adata,
        modality=args.modality,
        k=args.k,
        rad_cutoff=args.rad_cutoff,
        epochs=args.epochs,
        lr=args.lr,
        rho_spec=args.rho_spec,
        z_scale=args.z_scale,
        ablation=args.ablation,
        engine=args.engine,
        device=args.device,
        seed=args.seed,
    )
    adata_out = model.train(verbose=True)
    adata_out = model.cluster(
        adata_out,
        n_clusters=args.n_clusters,
        method=args.cluster_method,
        refine=not args.no_refine,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    adata_out.write_h5ad(args.output)
    print(f"[SpaTune] Saved results to {args.output}")


if __name__ == "__main__":
    main()
