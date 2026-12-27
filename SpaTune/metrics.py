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


def geometric_nmi(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Normalized Mutual Information with geometric entropy normalization."""
    return float(
        normalized_mutual_info_score(
            np.asarray(y_true),
            np.asarray(y_pred),
            average_method="geometric",
        )
    )


def evaluate_clustering(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    embedding: np.ndarray | None = None,
    nmi_average: str = "arithmetic",
) -> dict[str, float]:
    """Compute global clustering metrics: NMI (arithmetic & geometric), ARI, and optional ASW."""
    if nmi_average not in ("arithmetic", "geometric", "min", "max"):
        raise ValueError(
            f"Unsupported nmi_average {nmi_average!r}. Choose from 'arithmetic', 'geometric', 'min', or 'max'."
        )
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    out = {
        "NMI": float(normalized_mutual_info_score(yt, yp, average_method=nmi_average)),
        "NMI_geometric": float(normalized_mutual_info_score(yt, yp, average_method="geometric")),
        "ARI": float(adjusted_rand_score(yt, yp)),
    }
    n_uniq = len(np.unique(yp))
    if embedding is not None and 1 < n_uniq < len(yp):
        emb_arr = embedding.toarray() if sparse.issparse(embedding) else np.asarray(embedding)
        out["ASW"] = float(silhouette_score(emb_arr, yp))
    return out


def _contingency_tables(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic class-by-cluster contingency, IoU, and pairwise F1 matrices."""
    yt = np.asarray(y_true).astype(str)
    yp = np.asarray(y_pred).astype(str)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true shape {yt.shape} does not match y_pred shape {yp.shape}.")
    classes = sorted(set(yt.tolist()))
    pred_clusters = list(dict.fromkeys(yp.tolist()))
    n_cls, n_clu = len(classes), len(pred_clusters)
    if n_cls == 0 or n_clu == 0:
        empty = np.zeros((n_cls, n_clu), dtype=np.float64)
        return (
            classes,
            pred_clusters,
            np.zeros((n_cls, n_clu), dtype=np.int64),
            np.zeros(n_cls, dtype=np.int64),
            np.zeros(n_clu, dtype=np.int64),
            empty,
            empty.copy(),
        )

    c2i = {c: i for i, c in enumerate(classes)}
    p2j = {p: j for j, p in enumerate(pred_clusters)}
    r_codes = np.fromiter((c2i[x] for x in yt.tolist()), dtype=np.int64, count=len(yt))
    c_codes = np.fromiter((p2j[x] for x in yp.tolist()), dtype=np.int64, count=len(yp))
    counts = np.bincount(r_codes * n_clu + c_codes, minlength=n_cls * n_clu).reshape(n_cls, n_clu)
    true_n = counts.sum(axis=1)
    pred_n = counts.sum(axis=0)
    union = np.maximum(true_n[:, None] + pred_n[None, :] - counts, 1)
    iou_mat = counts / union
    denom_f1 = np.maximum(true_n[:, None] + pred_n[None, :], 1)
    f1_mat = (2.0 * counts) / denom_f1
    return classes, pred_clusters, counts, true_n, pred_n, iou_mat, f1_mat


def _build_entry(
    row: int,
    col: int | None,
    pred_clusters: list[str],
    counts: np.ndarray,
    true_n: np.ndarray,
    pred_n: np.ndarray,
    iou_mat: np.ndarray,
    f1_mat: np.ndarray,
) -> dict[str, object]:
    n_true = int(true_n[row])
    if col is None:
        return {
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
    tp = int(counts[row, col])
    n_pred = int(pred_n[col])
    fp = n_pred - tp
    fn = n_true - tp
    return {
        "F1": float(f1_mat[row, col]),
        "Precision": float(tp / max(n_pred, 1)),
        "Recall": float(tp / max(n_true, 1)),
        "IoU": float(iou_mat[row, col]),
        "support": n_true,
        "predicted_support": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "matched_cluster": str(pred_clusters[col]),
    }


def best_cluster_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """Many-to-one best-cluster F1 per reference structure or microdomain (Methods 4.11)."""
    classes, pred_clusters, counts, true_n, pred_n, iou_mat, f1_mat = _contingency_tables(y_true, y_pred)
    per_class: dict[str, dict[str, object]] = {}
    f1_list: list[float] = []
    for i, cls in enumerate(classes):
        col = int(np.argmax(f1_mat[i])) if len(pred_clusters) > 0 else None
        entry = _build_entry(i, col, pred_clusters, counts, true_n, pred_n, iou_mat, f1_mat)
        per_class[str(cls)] = entry
        f1_list.append(float(entry["F1"]))
    return {
        "Macro_F1": float(np.mean(f1_list)) if f1_list else 0.0,
        "matching": "best",
        "per_class": per_class,
    }


def _hungarian_f1_from_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mode: str,
) -> dict[str, object]:
    classes, pred_clusters, counts, true_n, pred_n, iou_mat, f1_mat = _contingency_tables(y_true, y_pred)
    if len(classes) == 0 or len(pred_clusters) == 0:
        ri_l, ci_l = [], []
    else:
        if mode == "iou_hungarian":
            cost = -iou_mat
        elif mode == "count_hungarian":
            cost = -counts.astype(np.float64)
        elif mode == "f1_hungarian":
            cost = -f1_mat
        else:
            raise ValueError(f"Unknown Hungarian mode: {mode!r}")
        ri, ci = linear_sum_assignment(cost)
        ri_l, ci_l = ri.tolist(), ci.tolist()

    match_map = dict(zip(ri_l, ci_l))
    cluster_to_class = {
        str(pred_clusters[col]): str(classes[row]) for row, col in zip(ri_l, ci_l)
    }
    per_class: dict[str, dict[str, object]] = {}
    f1_list: list[float] = []
    total_tp = 0
    for i, cls in enumerate(classes):
        col = match_map.get(i)
        entry = _build_entry(i, col, pred_clusters, counts, true_n, pred_n, iou_mat, f1_mat)
        total_tp += int(entry["tp"])
        per_class[str(cls)] = entry
        f1_list.append(float(entry["F1"]))

    n_total = len(np.asarray(y_true))
    out: dict[str, object] = {
        "Macro_F1": float(np.mean(f1_list)) if f1_list else 0.0,
        "matching": mode,
        "accuracy_1to1": float(total_tp / max(n_total, 1)),
        "cluster_to_class": cluster_to_class,
        "per_class": per_class,
    }
    return out


def iou_hungarian_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """One-to-one Hungarian matching maximizing total Jaccard IoU across reference structures."""
    return _hungarian_f1_from_cost(y_true, y_pred, mode="iou_hungarian")


def count_hungarian_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """One-to-one Hungarian matching maximizing total contingency overlap count (1-to-1 accuracy)."""
    return _hungarian_f1_from_cost(y_true, y_pred, mode="count_hungarian")


def f1_hungarian_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """One-to-one Hungarian matching directly maximizing macro-averaged F1."""
    return _hungarian_f1_from_cost(y_true, y_pred, mode="f1_hungarian")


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
        ``"best"`` (default, many-to-one best-cluster F1),
        ``"iou_hungarian"`` (or backward-compatible alias ``"hungarian"``),
        ``"count_hungarian"`` (1-to-1 contingency-count Hungarian), or
        ``"f1_hungarian"`` (1-to-1 F1 Hungarian).
    """
    if matching in ("best", "best_cluster"):
        return best_cluster_f1(y_true, y_pred)
    if matching in ("hungarian", "iou_hungarian"):
        return iou_hungarian_f1(y_true, y_pred)
    if matching == "count_hungarian":
        return count_hungarian_f1(y_true, y_pred)
    if matching == "f1_hungarian":
        return f1_hungarian_f1(y_true, y_pred)
    raise ValueError(
        f"Unsupported matching {matching!r}. Choose from 'best', 'iou_hungarian' ('hungarian'), "
        "'count_hungarian', or 'f1_hungarian'."
    )


def organ_f1_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    matching: str = "iou_hungarian",
) -> pd.DataFrame:
    """Return a tidy per-class DataFrame of Precision, Recall, F1, IoU, and matched cluster IDs.

    Note: ``matching="hungarian"`` is preserved as an alias for ``"iou_hungarian"``.
    """
    res = evaluate_microdomain_segmentation(y_true, y_pred, matching=matching)
    rows = []
    per_cls = res["per_class"]
    assert isinstance(per_cls, dict)
    for cls_name, entry in per_cls.items():
        rows.append(
            {
                "domain": cls_name,
                "support": int(entry["support"]),
                "matched_cluster": entry["matched_cluster"],
                "predicted_support": int(entry["predicted_support"]),
                "tp": int(entry["tp"]),
                "fp": int(entry["fp"]),
                "fn": int(entry["fn"]),
                "Precision": float(entry["Precision"]),
                "Recall": float(entry["Recall"]),
                "F1": float(entry["F1"]),
                "IoU": float(entry["IoU"]),
            }
        )
    return pd.DataFrame(rows)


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
