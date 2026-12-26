"""Quantitative evaluation metrics for clustering, microdomains, and alignment (Methods 4.11)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def evaluate_clustering(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    embedding: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute global clustering metrics: NMI, ARI, and optional ASW."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    out = {
        "NMI": float(normalized_mutual_info_score(yt, yp, average_method="arithmetic")),
        "ARI": float(adjusted_rand_score(yt, yp)),
    }
    n_uniq = len(np.unique(yp))
    if embedding is not None and 1 < n_uniq < len(yp):
        emb_arr = embedding.toarray() if sparse.issparse(embedding) else np.asarray(embedding)
        out["ASW"] = float(silhouette_score(emb_arr, yp))
    return out


def evaluate_microdomain_segmentation(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    matching: str = "best",
) -> dict[str, object]:
    """Compute per-structure Precision (Purity), Recall, F1, and overall Macro-F1.

    Parameters
    ----------
    y_true
        Ground-truth structure or organ annotations of length ``N``.
    y_pred
        Predicted domain identifiers of length ``N``.
    matching
        ``"best"`` (default, Methods 4.11 best-cluster F1 per target microdomain) or
        ``"hungarian"`` (global 1-to-1 Hungarian IoU matching across all reference structures).
    """
    if matching not in ("best", "hungarian"):
        raise ValueError(f"Unsupported matching {matching!r}. Choose from 'best' or 'hungarian'.")

    yt = np.asarray(y_true).astype(str)
    yp = np.asarray(y_pred).astype(str)
    classes = sorted(set(yt.tolist()))
    pred_clusters = list(dict.fromkeys(yp.tolist()))

    per_class: dict[str, dict[str, object]] = {}
    f1_list: list[float] = []

    if matching == "hungarian":
        iou = np.zeros((len(classes), len(pred_clusters)), dtype=np.float64)
        for i, cls in enumerate(classes):
            tm = yt == cls
            for j, cid in enumerate(pred_clusters):
                cm = yp == cid
                tp = int(np.sum(tm & cm))
                union = int(np.sum(tm | cm))
                iou[i, j] = tp / max(union, 1)
        ri, ci = linear_sum_assignment(-iou)
        match_map = dict(zip(ri.tolist(), ci.tolist()))
        for i, cls in enumerate(classes):
            tm = yt == cls
            col = match_map.get(i)
            if col is None:
                entry: dict[str, object] = {
                    "F1": 0.0,
                    "Precision": 0.0,
                    "Recall": 0.0,
                    "IoU": 0.0,
                    "matched_cluster": None,
                }
            else:
                cid = pred_clusters[col]
                cm = yp == cid
                tp = int(np.sum(tm & cm))
                fp = int(np.sum((~tm) & cm))
                fn = int(np.sum(tm & (~cm)))
                prec = tp / max(tp + fp, 1)
                rec = tp / max(tp + fn, 1)
                f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
                entry = {
                    "F1": float(f1),
                    "Precision": float(prec),
                    "Recall": float(rec),
                    "IoU": float(iou[i, col]),
                    "matched_cluster": str(cid),
                }
            per_class[str(cls)] = entry
            f1_list.append(float(entry["F1"]))
        return {
            "Macro_F1": float(np.mean(f1_list)) if f1_list else 0.0,
            "per_class": per_class,
        }

    for cls in classes:
        tm = yt == cls
        best: dict[str, object] = {"F1": -1.0, "Precision": 0.0, "Recall": 0.0, "matched_cluster": None}
        for cid in pred_clusters:
            cm = yp == cid
            tp = int(np.sum(tm & cm))
            fp = int(np.sum((~tm) & cm))
            fn = int(np.sum(tm & (~cm)))
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
            if f1 > float(best["F1"]):
                best = {
                    "F1": float(f1),
                    "Precision": float(prec),
                    "Recall": float(rec),
                    "matched_cluster": str(cid),
                }
        if float(best["F1"]) < 0.0:
            best["F1"] = 0.0
        per_class[str(cls)] = best
        f1_list.append(float(best["F1"]))

    return {
        "Macro_F1": float(np.mean(f1_list)) if f1_list else 0.0,
        "per_class": per_class,
    }


def evaluate_alignment(
    coords_aligned: np.ndarray,
    coords_target: np.ndarray,
    labels_moving: np.ndarray,
    labels_target: np.ndarray,
    expr_moving: np.ndarray | None = None,
    expr_target: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute cross-slice Cell-type Matching Index (CI) and Gene Expression PCC."""
    _, nn = cKDTree(np.asarray(coords_aligned, dtype=np.float64)).query(
        np.asarray(coords_target, dtype=np.float64)
    )
    s_m = pd.Series(labels_moving)
    s_t = pd.Series(labels_target)
    vm = s_m.notna().to_numpy() & (
        ~np.isin(s_m.astype(str).str.strip().str.lower().to_numpy(), ["nan", "none", "na", "null", ""])
    )
    vt = s_t.notna().to_numpy() & (
        ~np.isin(s_t.astype(str).str.strip().str.lower().to_numpy(), ["nan", "none", "na", "null", ""])
    )
    lm = s_m.astype(str).to_numpy()
    lt = s_t.astype(str).to_numpy()
    valid_pairs = vt & vm[nn]
    out = {"CI": float(np.mean(lm[nn[valid_pairs]] == lt[valid_pairs])) if np.any(valid_pairs) else 0.0}

    if expr_moving is not None and expr_target is not None:
        xm_src = expr_moving.tocsr()[nn].toarray() if sparse.issparse(expr_moving) else np.asarray(expr_moving)[nn]
        xt_src = expr_target.tocsr().toarray() if sparse.issparse(expr_target) else np.asarray(expr_target)
        xm = np.asarray(xm_src, dtype=np.float64)
        xt = np.asarray(xt_src, dtype=np.float64)
        xm = xm - xm.mean(axis=1, keepdims=True)
        xt = xt - xt.mean(axis=1, keepdims=True)
        denom = np.linalg.norm(xm, axis=1) * np.linalg.norm(xt, axis=1)
        valid = denom > 1e-12
        if np.any(valid):
            pcc = np.einsum("ij,ij->i", xm[valid], xt[valid]) / denom[valid]
            out["PCC"] = float(np.mean(pcc))
        else:
            out["PCC"] = 0.0
    return out
