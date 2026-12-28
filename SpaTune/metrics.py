"""Quantitative evaluation metrics for clustering, microdomains, and alignment (Methods 4.11)."""

from __future__ import annotations

from collections.abc import Sequence
import math
import numbers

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

DEFAULT_EXCLUDED_LABELS: tuple[str, ...] = (
    "",
    "nan",
    "none",
    "na",
    "null",
    "unknown",
    "unlabeled",
    "low quality",
    "undetermined",
)


def build_eval_mask(
    labels,
    exclude_labels: Sequence[str] | None = DEFAULT_EXCLUDED_LABELS,
) -> np.ndarray:
    """Build a boolean evaluation mask excluding missing and unannotated/low-quality labels.

    Training always runs on all observations; this mask is applied strictly post-hoc during
    quantitative evaluation (Methods 4.11).
    """
    s = pd.Series(labels)
    if len(s) == 0:
        return np.zeros(0, dtype=bool)
    not_null = s.notna().to_numpy(dtype=bool)
    if exclude_labels is None:
        excluded_norm: set[str] = set()
    else:
        excluded_norm = {str(lbl).strip().lower() for lbl in exclude_labels}
    if not excluded_norm:
        return not_null
    norm_str = s.astype(str).str.strip().str.lower().to_numpy()
    return not_null & (~np.isin(norm_str, list(excluded_norm)))


def parse_bool_mask(values) -> np.ndarray:
    """Strictly parse a 1D boolean evaluation mask from bool, 0/1 numeric, or string inputs.

    Accepts native booleans, numeric ``0``/``1`` values, and case-insensitive strings
    ``"true"``, ``"false"``, ``"1"``, ``"0"``, ``"yes"``, ``"no"``. Raises ``ValueError``
    on missing/non-finite entries or unrecognized strings so ``"False"`` is never silently
    coerced to ``True``.
    """
    if isinstance(values, (str, bytes)):
        raise ValueError(f"Expected a 1D sequence of boolean mask values, got scalar {values!r}.")
    s = pd.Series(values)
    n = len(s)
    if n == 0:
        return np.zeros(0, dtype=bool)

    if pd.api.types.is_bool_dtype(s.dtype):
        if s.isna().any():
            raise ValueError("Boolean mask contains missing (NA/NaN) values.")
        return s.to_numpy(dtype=bool, copy=True)

    if pd.api.types.is_numeric_dtype(s.dtype) and not isinstance(s.dtype, pd.CategoricalDtype):
        arr = s.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Numeric boolean mask contains NaN or infinite values.")
        if not np.all((arr == 0.0) | (arr == 1.0)):
            bad = np.unique(arr[(arr != 0.0) & (arr != 1.0)])[:5].tolist()
            raise ValueError(f"Numeric boolean mask must contain only 0 or 1; got {bad!r}.")
        return (arr == 1.0).astype(bool, copy=False)

    out = np.empty(n, dtype=bool)
    true_tokens = {"true", "1", "yes"}
    false_tokens = {"false", "0", "no"}
    for i, val in enumerate(s.tolist()):
        if isinstance(val, (bool, np.bool_)):
            out[i] = bool(val)
        elif val is None or (isinstance(val, float) and math.isnan(val)):
            raise ValueError(f"Boolean mask contains missing value at index {i}: {val!r}.")
        elif isinstance(val, numbers.Real):
            fv = float(val)
            if not math.isfinite(fv) or fv not in (0.0, 1.0):
                raise ValueError(f"Invalid numeric boolean mask value at index {i}: {val!r}.")
            out[i] = fv == 1.0
        else:
            if pd.isna(val):
                raise ValueError(f"Boolean mask contains missing value at index {i}: {val!r}.")
            tok = (val.decode("utf-8") if isinstance(val, bytes) else str(val)).strip().lower()
            if tok in true_tokens:
                out[i] = True
            elif tok in false_tokens:
                out[i] = False
            else:
                raise ValueError(
                    f"Invalid boolean mask value at index {i}: {val!r}. "
                    "Expected bool, 0/1, or one of 'true', 'false', '1', '0', 'yes', 'no'."
                )
    return out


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


def marker_guided_domain_union_f1(
    pred_labels: np.ndarray,
    target_mask: np.ndarray,
    score_values: np.ndarray,
    threshold: float | None = None,
    top_k: int | None = None,
) -> dict[str, object]:
    """Reference-free marker-guided domain selection or multi-domain union F1 (Methods 4.11).

    Selects predicted domains strictly from unsupervised per-unit ``score_values`` (never
    consulting ``target_mask`` during domain selection), then evaluates the resulting binary
    predicted mask against ``target_mask``.

    Parameters
    ----------
    pred_labels
        1D array of predicted domain identifiers of length ``N``.
    target_mask
        1D boolean ground-truth mask of length ``N`` for the target structure.
    score_values
        1D numeric array of length ``N`` giving an unsupervised marker expression or module score
        (e.g., ``Map2`` for neural tissue union or a 6-gene podocyte score for glomeruli).
    threshold
        If set, take the union of all predicted domains whose mean ``score_values`` strictly
        exceeds ``threshold`` (e.g., MOSTA ``Map2 > 1.20``). Mutually exclusive with ``top_k``.
    top_k
        If set, take the union of the top ``top_k`` predicted domains ranked by descending mean
        ``score_values`` (``top_k=1`` selects the single highest-scoring domain). Defaults to
        ``top_k=1`` when both ``threshold`` and ``top_k`` are ``None``.
    """
    pred = np.asarray(pred_labels).astype(str)
    tmask = np.asarray(target_mask, dtype=bool)
    scores = np.asarray(score_values, dtype=np.float64)
    if pred.ndim != 1 or tmask.ndim != 1 or scores.ndim != 1:
        raise ValueError("pred_labels, target_mask, and score_values must all be 1D arrays.")
    if not (len(pred) == len(tmask) == len(scores)):
        raise ValueError(
            f"Length mismatch: pred_labels={len(pred)}, target_mask={len(tmask)}, "
            f"score_values={len(scores)}."
        )
    if threshold is not None and top_k is not None:
        raise ValueError("Specify at most one of 'threshold' or 'top_k'.")
    if top_k is not None and int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}.")

    domains = sorted(set(pred.tolist()))
    domain_scores: dict[str, float] = {}
    for d in domains:
        vals = scores[pred == d]
        finite_vals = vals[np.isfinite(vals)]
        domain_scores[d] = float(finite_vals.mean()) if finite_vals.size > 0 else float("-inf")

    ranked = sorted(domain_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    if threshold is not None:
        selected = [d for d, s in ranked if s > float(threshold)]
        rule = f"threshold>{float(threshold)}"
    else:
        k_sel = 1 if top_k is None else int(top_k)
        selected = [d for d, _ in ranked[:k_sel]]
        rule = f"top_k={k_sel}"

    pred_mask = np.isin(pred, selected) if selected else np.zeros(len(pred), dtype=bool)
    tp = int(np.sum(pred_mask & tmask))
    fp = int(np.sum(pred_mask & (~tmask)))
    fn = int(np.sum((~pred_mask) & tmask))
    tn = int(np.sum((~pred_mask) & (~tmask)))
    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    f1 = float((2.0 * tp) / max(2 * tp + fp + fn, 1))
    iou = float(tp / max(tp + fp + fn, 1))
    mcc_denom = float(np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))))
    mcc = float(((tp * tn) - (fp * fn)) / mcc_denom) if mcc_denom > 0.0 else 0.0

    return {
        "F1": f1,
        "Precision": precision,
        "Recall": recall,
        "IoU": iou,
        "MCC": mcc,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": int(tmask.sum()),
        "predicted_support": int(pred_mask.sum()),
        "selected_domains": selected,
        "domain_scores": domain_scores,
        "selection_rule": rule,
        "matching": "marker_guided",
    }


def evaluate_alignment(
    coords_aligned: np.ndarray,
    coords_target: np.ndarray,
    labels_moving: np.ndarray,
    labels_target: np.ndarray,
    expr_moving: np.ndarray | None = None,
    expr_target: np.ndarray | None = None,
    exclude_labels: Sequence[str] | None = DEFAULT_EXCLUDED_LABELS,
    ci_protocol: str = "filtered_first",
) -> dict[str, float]:
    """Compute cross-slice Cell-type Matching Index (CI) and Gene Expression PCC.

    Parameters
    ----------
    ci_protocol
        ``"filtered_first"`` (default, matching ``align_adata_slices``): filter valid moving
        and target labels first, then match ``coords_target[vt]`` against ``coords_aligned[vm]``
        for CI while keeping PCC matched over all aligned coordinates.
        ``"all_spots_then_filter"``: query nearest moving spots across all coordinates first,
        then evaluate CI on pairs where both target and matched moving spots pass ``build_eval_mask``.
    """
    if ci_protocol not in ("filtered_first", "all_spots_then_filter"):
        raise ValueError(
            f"Unsupported ci_protocol {ci_protocol!r}. "
            "Choose from 'filtered_first' or 'all_spots_then_filter'."
        )

    xy_m = np.asarray(coords_aligned, dtype=np.float64)
    xy_t = np.asarray(coords_target, dtype=np.float64)
    vm = build_eval_mask(labels_moving, exclude_labels=exclude_labels)
    vt = build_eval_mask(labels_target, exclude_labels=exclude_labels)
    lm = pd.Series(labels_moving).astype(str).to_numpy()
    lt = pd.Series(labels_target).astype(str).to_numpy()

    nn_all: np.ndarray | None = None
    if ci_protocol == "filtered_first":
        if np.any(vm) and np.any(vt):
            _, nn_valid = cKDTree(xy_m[vm]).query(xy_t[vt])
            ci_val = float(np.mean(lm[vm][nn_valid] == lt[vt]))
        else:
            ci_val = 0.0
    else:
        _, nn_all = cKDTree(xy_m).query(xy_t)
        valid_pairs = vt & vm[nn_all]
        ci_val = float(np.mean(lm[nn_all[valid_pairs]] == lt[valid_pairs])) if np.any(valid_pairs) else 0.0

    out = {"CI": ci_val}

    if expr_moving is not None and expr_target is not None:
        if nn_all is None:
            _, nn_all = cKDTree(xy_m).query(xy_t)
        m_is_sp = sparse.issparse(expr_moving)
        t_is_sp = sparse.issparse(expr_target)
        xm_ref = expr_moving.tocsr() if m_is_sp else np.asarray(expr_moving)
        xt_ref = expr_target.tocsr() if t_is_sp else np.asarray(expr_target)
        n_tgt = len(nn_all)
        pcc_sum = 0.0
        n_valid = 0
        chunk = 1024
        for start in range(0, n_tgt, chunk):
            stop = min(start + chunk, n_tgt)
            xm_b = xm_ref[nn_all[start:stop]].toarray() if m_is_sp else xm_ref[nn_all[start:stop]]
            xt_b = xt_ref[start:stop].toarray() if t_is_sp else xt_ref[start:stop]
            xm = np.asarray(xm_b, dtype=np.float64)
            xt = np.asarray(xt_b, dtype=np.float64)
            xm = xm - xm.mean(axis=1, keepdims=True)
            xt = xt - xt.mean(axis=1, keepdims=True)
            denom = np.linalg.norm(xm, axis=1) * np.linalg.norm(xt, axis=1)
            valid = denom > 1e-12
            if np.any(valid):
                pcc_sum += float(np.sum(np.einsum("ij,ij->i", xm[valid], xt[valid]) / denom[valid]))
                n_valid += int(np.sum(valid))
        out["PCC"] = float(pcc_sum / n_valid) if n_valid > 0 else 0.0
    return out
