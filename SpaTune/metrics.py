"""Quantitative evaluation metrics for clustering, microdomains, and alignment (Methods 4.11)."""

from __future__ import annotations

import numpy as np
from scipy import sparse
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
    if embedding is not None and len(np.unique(yp)) > 1:
        out["ASW"] = float(silhouette_score(embedding, yp))
    return out


def evaluate_microdomain_segmentation(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, object]:
    """Compute per-structure Precision (Purity), Recall, F1, and overall Macro-F1."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    classes = sorted(set(yt.tolist()))
    pred_clusters = np.unique(yp)

    per_class: dict[str, dict[str, float]] = {}
    f1_list = []
    for cls in classes:
        tm = yt == cls
        best = {"F1": 0.0, "Precision": 0.0, "Recall": 0.0}
        for cid in pred_clusters:
            cm = yp == cid
            tp = int(np.sum(tm & cm))
            fp = int(np.sum((~tm) & cm))
            fn = int(np.sum(tm & (~cm)))
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
            if f1 > best["F1"]:
                best = {"F1": float(f1), "Precision": float(prec), "Recall": float(rec)}
        per_class[str(cls)] = best
        f1_list.append(best["F1"])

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
    lm = np.asarray(labels_moving)
    lt = np.asarray(labels_target)
    out = {"CI": float(np.mean(lm[nn] == lt))}

    if expr_moving is not None and expr_target is not None:
        xm_src = expr_moving[nn].toarray() if sparse.issparse(expr_moving) else np.asarray(expr_moving)[nn]
        xt_src = expr_target.toarray() if sparse.issparse(expr_target) else np.asarray(expr_target)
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
