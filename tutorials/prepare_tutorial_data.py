#!/usr/bin/env python3
"""Prepare standardized .h5ad / image tutorial inputs in tutorials/data/ from public archives.

Usage examples:
  # Tutorial 1: Broad Single Cell Portal SCP1830 STARmap PLUS Mouse Olfactory Bulb (well1_5)
  python prepare_tutorial_data.py olfactory_bulb \
      --expr-csv /path/to/well1_5raw_expression_pd.csv \
      --spatial-csv /path/to/well1_5_spatial.csv \
      --out-dir data

  # Tutorial 3: 10x Genomics Visium Adult Mouse Kidney (V1_Mouse_Kidney)
  python prepare_tutorial_data.py kidney \
      --h5 /path/to/V1_Mouse_Kidney_filtered_feature_bc_matrix.h5 \
      --spatial-dir /path/to/spatial \
      --out-dir data

  # Tutorial 2: HuBMAP Dryad 47-protein CODEX human intestine (donor B004 section)
  python prepare_tutorial_data.py codex \
      --csv /path/to/23_09_CODEX_HuBMAP_alldata_Dryad_merged.csv \
      --region "B004_Proximal Jejunum" \
      --out-dir data

  # Tutorial 4a: STARmap PLUS mouse hippocampus S1 & S2 (Zenodo 12215315 CAST demo1.h5ad)
  python prepare_tutorial_data.py hippocampus \
      --demo-h5ad /path/to/demo1.h5ad \
      --out-dir data

  # Tutorial 4b: CNGBdb Flysta3D Drosophila Stereo-seq E14-16h 3D whole embryo
  python prepare_tutorial_data.py flysta3d \
      --raw-h5ad /path/to/E14-16h_a_count_normal_stereoseq.h5ad \
      --out-dir data
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


def prep_olfactory_bulb(expr_csv: Path, spatial_csv: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(spatial_csv, low_memory=False)
    if len(sp) > 0 and str(sp.iloc[0]["NAME"]).strip().upper() == "TYPE":
        sp = sp.iloc[1:].reset_index(drop=True)
    cell_ids = sp["NAME"].astype(str).to_numpy()
    x_coord = pd.to_numeric(sp["X"], errors="raise").to_numpy(dtype=np.float64)
    y_coord = pd.to_numeric(sp["Y"], errors="raise").to_numpy(dtype=np.float64)
    subregion = sp["Sub_molecular_tissue_region"].astype(str).to_numpy()

    ex = pd.read_csv(expr_csv, index_col=0, low_memory=False)
    ex.columns = ex.columns.astype(str)
    if not np.array_equal(ex.columns.to_numpy(), cell_ids):
        ex = ex.loc[:, cell_ids]
    gene_ids = ex.index.astype(str).to_numpy()
    counts = sparse.csr_matrix(ex.to_numpy(dtype=np.int32).T)
    counts.eliminate_zeros()

    obsm = {"spatial": np.column_stack([x_coord, y_coord])}
    if "Z" in sp.columns:
        z_coord = pd.to_numeric(sp["Z"], errors="raise").to_numpy(dtype=np.float64)
        obsm["spatial_xyz"] = np.column_stack([x_coord, y_coord, z_coord])

    adata = ad.AnnData(
        X=counts,
        obs=pd.DataFrame({"subregion": subregion}, index=cell_ids),
        var=pd.DataFrame(index=gene_ids),
        obsm=obsm,
    )
    adata.write_h5ad(out_dir / "STARmap_PLUS_OB_well1_5.h5ad")
    print(f"[OK] Saved STARmap_PLUS_OB_well1_5.h5ad ({adata.shape}) to {out_dir}")


def prep_kidney(h5_path: Path, spatial_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    adata = sc.read_10x_h5(str(h5_path))
    adata.var_names_make_unique()
    pos_csv = spatial_dir / "tissue_positions_list.csv"
    if not pos_csv.exists():
        pos_csv = spatial_dir / "tissue_positions.csv"
    pos = pd.read_csv(pos_csv, header=None if "list" in pos_csv.name else 0, index_col=0)
    pos.columns = ["in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]
    pos = pos.loc[adata.obs_names]
    # SpaceRanger convention: pxl_col = x (horizontal), pxl_row = y (vertical)
    adata.obsm["spatial"] = pos[["pxl_col", "pxl_row"]].to_numpy(dtype=np.float64)
    adata.write_h5ad(out_dir / "Mouse_Kidney_Visium.h5ad")
    shutil.copy2(spatial_dir / "tissue_hires_image.png", out_dir / "Mouse_Kidney_HE.png")
    shutil.copy2(spatial_dir / "scalefactors_json.json", out_dir / "Mouse_Kidney_scalefactors.json")
    print(f"[OK] Saved Mouse_Kidney_Visium.h5ad ({adata.shape}) + H&E + scalefactors to {out_dir}")


def prep_codex(csv_path: Path, region: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path, low_memory=False)
    reg_col = "unique_region" if "unique_region" in df.columns else "region"
    sub = df[df[reg_col].astype(str) == region].copy()
    if sub.empty:
        raise ValueError(f"Region {region!r} not found in {reg_col}; available: {sorted(df[reg_col].unique())[:10]}")
    meta_cols = {
        "x", "y", "X", "Y", "unique_region", "region", "donor", "hubmap_id",
        "Cell Type", "Neighborhood", "Community", "Tissue Unit",
        "community", "tissue_unit", "neighborhood", "cell_type",
    }
    prot_cols = [
        c for c in sub.columns
        if c not in meta_cols and pd.api.types.is_numeric_dtype(sub[c]) and not c.lower().startswith("unnamed")
    ][:47]
    x_col = "x" if "x" in sub.columns else "X"
    y_col = "y" if "y" in sub.columns else "Y"
    comm_col = "Community" if "Community" in sub.columns else "community"
    tu_col = "Tissue Unit" if "Tissue Unit" in sub.columns else "tissue_unit"
    adata = ad.AnnData(
        X=sub[prot_cols].to_numpy(dtype=np.float32),
        obs=pd.DataFrame(
            {
                "community": sub[comm_col].astype(str).to_numpy(),
                "tissue_unit": sub[tu_col].astype(str).to_numpy(),
            },
            index=[f"cell_{i}" for i in range(len(sub))],
        ),
        var=pd.DataFrame(index=prot_cols),
        obsm={"spatial": sub[[x_col, y_col]].to_numpy(dtype=np.float64)},
    )
    adata.write_h5ad(out_dir / "HuBMAP_CODEX_Intestine_B004.h5ad")
    print(f"[OK] Saved HuBMAP_CODEX_Intestine_B004.h5ad ({adata.shape}) to {out_dir}")


def prep_hippocampus(demo_h5ad: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    demo = sc.read_h5ad(demo_h5ad)
    for sample in ("S1", "S2"):
        sub = demo[demo.obs["sample"] == sample].copy()
        if not sparse.issparse(sub.X):
            sub.X = sparse.csr_matrix(sub.X)
        sub.obsm["spatial"] = sub.obs[["x", "y"]].to_numpy(dtype=np.float64)
        sub.write_h5ad(out_dir / f"STARmap_Hippocampus_{sample}.h5ad")
        print(f"[OK] Saved STARmap_Hippocampus_{sample}.h5ad ({sub.shape}) to {out_dir}")


def prep_flysta3d(raw_h5ad: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = sc.read_h5ad(raw_h5ad)
    rc = raw.layers["raw_counts"]
    counts = rc.tocsr() if sparse.issparse(rc) else sparse.csr_matrix(np.asarray(rc))
    counts.eliminate_zeros()
    xyz = raw.obs[["new_x", "new_y", "new_z"]].to_numpy(dtype=np.float64)
    adata = ad.AnnData(
        X=counts.copy(),
        obs=raw.obs[["slice_ID", "new_x", "new_y", "new_z", "annotation"]].copy(),
        var=pd.DataFrame(index=raw.var_names.copy()),
        obsm={"spatial": xyz},
        layers={"raw_counts": counts.copy()},
    )
    adata.write_h5ad(out_dir / "Flysta3D_E14_16h.h5ad")
    print(f"[OK] Saved Flysta3D_E14_16h.h5ad ({adata.shape}) to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare standardized public datasets for SpaTune tutorials.")
    sub = parser.add_subparsers(dest="dataset", required=True)

    p_ob = sub.add_parser("olfactory_bulb", help="Prepare STARmap PLUS Mouse Olfactory Bulb well1_5 (Tutorial 1)")
    p_ob.add_argument("--expr-csv", type=Path, required=True, help="SCP1830 well1_5raw_expression_pd.csv (GENE x cells)")
    p_ob.add_argument("--spatial-csv", type=Path, required=True, help="SCP1830 well1_5_spatial.csv")
    p_ob.add_argument("--out-dir", type=Path, default=Path("data"))

    p_k = sub.add_parser("kidney", help="Prepare 10x Visium Mouse Kidney (Tutorial 3)")
    p_k.add_argument("--h5", type=Path, required=True, help="V1_Mouse_Kidney_filtered_feature_bc_matrix.h5")
    p_k.add_argument("--spatial-dir", type=Path, required=True, help="Extracted SpaceRanger spatial/ directory")
    p_k.add_argument("--out-dir", type=Path, default=Path("data"))

    p_c = sub.add_parser("codex", help="Prepare HuBMAP CODEX Intestine B004 (Tutorial 2)")
    p_c.add_argument("--csv", type=Path, required=True, help="Dryad 23_09_CODEX_HuBMAP_alldata_Dryad_merged.csv")
    p_c.add_argument("--region", type=str, default="B004_Proximal Jejunum")
    p_c.add_argument("--out-dir", type=Path, default=Path("data"))

    p_h = sub.add_parser("hippocampus", help="Prepare STARmap PLUS Hippocampus S1 & S2 (Tutorial 4)")
    p_h.add_argument("--demo-h5ad", type=Path, required=True, help="CAST demo1.h5ad from Zenodo 12215315")
    p_h.add_argument("--out-dir", type=Path, default=Path("data"))

    p_f = sub.add_parser("flysta3d", help="Prepare CNGBdb Flysta3D E14-16h 3D Embryo (Tutorial 4)")
    p_f.add_argument("--raw-h5ad", type=Path, required=True, help="E14-16h_a_count_normal_stereoseq.h5ad")
    p_f.add_argument("--out-dir", type=Path, default=Path("data"))

    args = parser.parse_args()
    if args.dataset == "olfactory_bulb":
        prep_olfactory_bulb(args.expr_csv, args.spatial_csv, args.out_dir)
    elif args.dataset == "kidney":
        prep_kidney(args.h5, args.spatial_dir, args.out_dir)
    elif args.dataset == "codex":
        prep_codex(args.csv, args.region, args.out_dir)
    elif args.dataset == "hippocampus":
        prep_hippocampus(args.demo_h5ad, args.out_dir)
    elif args.dataset == "flysta3d":
        prep_flysta3d(args.raw_h5ad, args.out_dir)


if __name__ == "__main__":
    main()
