"""Exact two-stage microdomain-preserving spatial readout (raw, guard, and evidence gate).

Line-by-line aligned with frozen prepared/readout/spatial.py and evidence_gate.py.
"""

from __future__ import annotations

import math
import numbers
import os
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import hypergeom
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture

N_PARTITIONS = 5
MIN_POSITIVE_VOTES = 3
PERTURBATION_SEEDS = (101, 211, 307, 401, 503)

_RSCRIPT_MCLUST_CACHE: dict[str, bool] = {}


def _rscript_has_mclust(rscript: str) -> bool:
    cached = _RSCRIPT_MCLUST_CACHE.get(rscript)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [rscript, "--vanilla", "-e", "quit(status = ifelse(requireNamespace('mclust', quietly=TRUE), 0L, 1L))"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        ok = proc.returncode == 0
    except Exception:
        ok = False
    _RSCRIPT_MCLUST_CACHE[rscript] = ok
    return ok


def _canonical_tie_order(
    xy: np.ndarray,
    observation_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Return canonical permutation breaking Euclidean distance ties deterministically."""
    n = len(xy)
    coord_keys = [np.round(xy[:, d], 12) for d in range(xy.shape[1] - 1, -1, -1)]
    if observation_ids is not None:
        ids = np.asarray(observation_ids).astype(str)
        return np.lexsort((np.arange(n, dtype=np.intp), *coord_keys, ids)).astype(np.intp, copy=False)
    return np.lexsort((np.arange(n, dtype=np.intp), *coord_keys)).astype(np.intp, copy=False)


def neighbor_indices(
    coordinates: np.ndarray,
    observation_ids: np.ndarray | None = None,
    chunk_size: int = 256,
    k_override: int | None = None,
    sections: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Exact spatial neighbor indices with deterministic tie-breaking (optionally within 2D sections).

    When ``sections`` is provided, the neighbor budget is bounded independently per section
    (``k_sec = min(k_target, n_sec - 1)``), padding shorter/singleton sections with ``-1`` so
    a 1-cell section never forces ``k=0`` on larger sections.
    """
    xy = np.asarray(coordinates, dtype=np.float64)
    n = len(xy)
    if n <= 1:
        return np.zeros((n, 0), dtype=np.intp), 0

    if sections is not None:
        sec_arr = np.asarray(sections).astype(str)
        uniq_sec, sec_counts = np.unique(sec_arr, return_counts=True)
        k_target = (
            int(k_override)
            if k_override is not None
            else min(42, int(np.ceil(np.sqrt(n))))
        )
        k_target = max(0, k_target)
        k_max = max((max(0, min(k_target, int(c) - 1)) for c in sec_counts), default=0)
        if k_max == 0:
            return np.zeros((n, 0), dtype=np.intp), 0
        xy_2d = xy[:, : min(2, xy.shape[1])]
        ids_all = None if observation_ids is None else np.asarray(observation_ids).astype(str)
        result = np.full((n, k_max), -1, dtype=np.intp)
        for sec in uniq_sec:
            rows = np.flatnonzero(sec_arr == sec)
            k_sec = max(0, min(k_target, len(rows) - 1))
            if k_sec == 0:
                continue
            local_nbrs, _ = neighbor_indices(
                xy_2d[rows],
                observation_ids=None if ids_all is None else ids_all[rows],
                chunk_size=chunk_size,
                k_override=k_sec,
                sections=None,
            )
            result[rows, :k_sec] = rows[local_nbrs]
        return result, k_max

    k = k_override if k_override is not None else min(42, n - 1, int(np.ceil(np.sqrt(n))))
    k = max(1, min(int(k), n - 1))

    order = _canonical_tie_order(xy, observation_ids)

    if n > 25_000:
        # Memory-safe cKDTree path for 100k-scale atlases with deterministic tie-breaking and 0 self-loops
        tie_rank = np.empty(n, dtype=np.intp)
        tie_rank[order] = np.arange(n, dtype=np.intp)
        workers = min(8, os.cpu_count() or 1)
        tree = cKDTree(xy)
        k_probe = min(n, k + 2)
        dists, idx = tree.query(xy, k=k_probe, workers=workers)
        dists = np.asarray(dists, dtype=np.float64).reshape(n, k_probe)
        idx = np.asarray(idx, dtype=np.intp).reshape(n, k_probe)
        self_ids = np.arange(n, dtype=np.intp)

        if k_probe > k + 1:
            d_k_arr = dists[:, k]
            tol_b = np.maximum(d_k_arr, 1.0) * 1e-11
            boundary_tie = dists[:, k + 1] <= d_k_arr + tol_b
        else:
            boundary_tie = np.zeros(n, dtype=bool)
        need_ball = (idx[:, 0] != self_ids) | boundary_tie

        result = np.empty((n, k), dtype=np.intp)
        clean_rows = np.flatnonzero(~need_ball)
        if clean_rows.size > 0:
            c_idx = idx[clean_rows, 1 : k + 1]
            c_dist = dists[clean_rows, 1 : k + 1]
            if k > 1:
                c_scale = np.where(c_dist[:, -1:] > 0.0, c_dist[:, -1:], 1.0)
                has_int_tie = np.any(np.diff(c_dist, axis=1) <= c_scale * 1e-11, axis=1)
            else:
                has_int_tie = np.zeros(clean_rows.size, dtype=bool)
            no_tie_pos = np.flatnonzero(~has_int_tie)
            if no_tie_pos.size > 0:
                result[clean_rows[no_tie_pos]] = c_idx[no_tie_pos]
            for p in np.flatnonzero(has_int_tie):
                row_cands = c_idx[p]
                row_d = c_dist[p]
                sc_r = float(row_d[-1]) if float(row_d[-1]) > 0.0 else 1.0
                ord_r = np.lexsort((tie_rank[row_cands], np.round(row_d / sc_r, 12)))
                result[clean_rows[p]] = row_cands[ord_r]

        ball_rows = np.flatnonzero(need_ball)
        if ball_rows.size > 0:
            r_k = dists[ball_rows, k]
            radii = r_k + np.maximum(r_k, 1.0) * 1e-10
            cand_lists = tree.query_ball_point(xy[ball_rows], radii, workers=workers)
            for pos_i, row in enumerate(ball_rows):
                cands = np.asarray(cand_lists[pos_i], dtype=np.intp)
                cands = cands[cands != row]
                if cands.size < k:
                    d_all = np.linalg.norm(xy - xy[row], axis=1)
                    d_all[row] = np.inf
                    dk_val = float(np.partition(d_all, k - 1)[k - 1])
                    sc_r = dk_val if (np.isfinite(dk_val) and dk_val > 0.0) else 1.0
                    cands = np.flatnonzero(d_all <= dk_val + sc_r * 1e-10)
                    d_c = d_all[cands]
                else:
                    d_c = np.linalg.norm(xy[cands] - xy[row], axis=1)
                    dk_val = float(np.partition(d_c, k - 1)[k - 1])
                    sc_r = dk_val if (np.isfinite(dk_val) and dk_val > 0.0) else 1.0
                ord_c = np.lexsort((tie_rank[cands], np.round(d_c / sc_r, 12)))
                result[row] = cands[ord_c[:k]]
        return result, k

    result = np.empty((n, k), dtype=np.intp)
    for start in range(0, n, int(chunk_size)):
        stop = min(start + int(chunk_size), n)
        distances = cdist(xy[start:stop], xy)
        distances[np.arange(stop - start), np.arange(start, stop)] = np.inf
        d_ord = distances[:, order]
        d_k = np.partition(d_ord, k - 1, axis=1)[:, k - 1 : k]
        scale = np.where(np.isfinite(d_k) & (d_k > 0.0), d_k, 1.0)
        d_key = np.where(np.isfinite(d_ord), np.round(d_ord / scale, 12), np.inf)
        result[start:stop] = order[np.argsort(d_key, axis=1, kind="stable")[:, :k]]
        del distances, d_ord, d_key
    return result, k


def _vote(labels: np.ndarray, neighbors: np.ndarray) -> np.ndarray:
    if neighbors.shape[1] == 0:
        return labels.copy()
    if np.all(neighbors >= 0):
        votes = labels[neighbors]
        majority = np.array([max(v.tolist(), key=v.tolist().count) for v in votes])
        return np.where((votes == majority[:, None]).mean(axis=1) >= 0.5, majority, labels)

    proposed = labels.copy()
    for i in range(len(labels)):
        row = neighbors[i]
        valid = row[row >= 0]
        if valid.size == 0:
            continue
        v_list = labels[valid].tolist()
        maj = max(v_list, key=v_list.count)
        if v_list.count(maj) / len(v_list) >= 0.5:
            proposed[i] = maj
    return proposed


def _guard(raw: np.ndarray, proposed: np.ndarray, neighbors: np.ndarray, k: int) -> tuple[np.ndarray, dict]:
    """Exact upper-tail hypergeometric homotypic microcluster protection for at-risk domains."""
    n = len(raw)
    if n <= 1 or k <= 0 or neighbors.shape[1] == 0:
        return raw.copy(), {
            "protected": 0,
            "proposed_changes": 0,
            "at_risk_clusters": 0,
            "spatial_neighbors": k,
            "min_support": 3,
            "random_mixing_tail_cutoff": 0.01,
        }
    counts = {label: int(np.sum(raw == label)) for label in np.unique(raw)}
    valid_mask = neighbors >= 0
    k_row = np.sum(valid_mask, axis=1)
    safe_nbrs = np.where(valid_mask, neighbors, 0)
    own = np.sum(valid_mask & (raw[safe_nbrs] == raw[:, None]), axis=1)
    sizes = np.array([counts[label] for label in raw])
    proposed_sizes = np.array([counts.get(label, 0) for label in proposed])
    tail = np.ones(n, dtype=np.float64)
    has_nbrs = k_row > 0
    if np.any(has_nbrs):
        tail[has_nbrs] = hypergeom.sf(
            own[has_nbrs] - 1,
            n - 1,
            np.maximum(sizes[has_nbrs] - 1, 0),
            k_row[has_nbrs],
        )
    retained = {label: int(np.sum((raw == label) & (proposed == label))) for label in counts}
    at_risk = np.array([2 * retained[label] < counts[label] for label in raw])
    protect = (raw != proposed) & at_risk & (sizes < proposed_sizes) & (own >= 3) & (tail <= 0.01)
    return np.where(protect, raw, proposed), {
        "protected": int(protect.sum()),
        "proposed_changes": int(np.sum(raw != proposed)),
        "at_risk_clusters": sum(2 * retained[label] < counts[label] for label in counts),
        "spatial_neighbors": k,
        "min_support": 3,
        "random_mixing_tail_cutoff": 0.01,
    }


def vote_and_guard(
    raw: np.ndarray,
    coordinates: np.ndarray,
    ids: np.ndarray | None = None,
    chunk_size: int = 256,
    k_override: int | None = None,
    sections: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    neighbors, k = neighbor_indices(
        coordinates,
        ids,
        chunk_size=chunk_size,
        k_override=k_override,
        sections=sections,
    )
    raw_str = np.asarray(raw).astype(str)
    proposed = _vote(raw_str, neighbors)
    protected, stats = _guard(raw_str, proposed, neighbors, k)
    return proposed, protected, stats


def _key(label, name: str):
    if isinstance(label, np.generic):
        label = label.item()
    if isinstance(label, (str, bytes)):
        return label
    if isinstance(label, numbers.Real):
        if not math.isfinite(label):
            raise ValueError(f"{name} contains a non-finite label")
        return label
    raise ValueError(f"{name} labels must be finite numeric or string scalars")


def _factorize(labels: np.ndarray, name: str):
    lookup: dict = {}
    representatives = []
    codes = np.empty(len(labels), dtype=np.int64)
    for i, label in enumerate(labels):
        key = _key(label, name)
        if key not in lookup:
            lookup[key] = len(lookup)
            representatives.append(i)
        codes[i] = lookup[key]
    return codes, lookup, np.asarray(representatives, dtype=np.int64)


def apply_gate(raw: np.ndarray, guard: np.ndarray, partitions: np.ndarray) -> tuple[np.ndarray, dict]:
    """Exact v563 5-replicate co-clustering support evidence gate."""
    raw = np.asarray(raw)
    guard = np.asarray(guard)
    partitions = np.asarray(partitions)
    n = raw.size
    n_rep = partitions.shape[0]

    raw_codes, raw_lookup, representatives = _factorize(raw, "raw")
    guard_codes = np.empty(n, dtype=np.int64)
    for i, label in enumerate(guard):
        key = _key(label, "guard")
        guard_codes[i] = raw_lookup[key]

    sizes = np.bincount(raw_codes, minlength=len(raw_lookup))
    source_denominator = sizes[raw_codes] - 1
    source_singleton = source_denominator == 0
    destination_denominator = sizes[guard_codes]
    source_support = np.full((n, n_rep), np.nan, dtype=np.float64)
    destination_support = np.empty((n, n_rep), dtype=np.float64)

    for r in range(n_rep):
        fit_codes, fit_lookup, _ = _factorize(partitions[r], f"partitions[{r}]")
        n_fit = len(fit_lookup)
        counts = np.bincount(
            raw_codes * n_fit + fit_codes,
            minlength=len(raw_lookup) * n_fit,
        ).reshape(len(raw_lookup), n_fit)
        source_numerator = counts[raw_codes, fit_codes] - 1
        destination_numerator = counts[guard_codes, fit_codes]
        np.divide(
            source_numerator,
            source_denominator,
            out=source_support[:, r],
            where=~source_singleton,
        )
        destination_support[:, r] = destination_numerator / destination_denominator

    differences = destination_support - source_support
    positive_votes = np.count_nonzero(differences > 0, axis=1)
    min_votes = (n_rep // 2) + 1
    proposed_change = guard_codes != raw_codes
    accepted = proposed_change & ~source_singleton & (positive_votes >= min_votes)
    prediction = raw.copy()
    prediction[accepted] = raw[representatives[guard_codes[accepted]]]
    return prediction, {
        "support_differences": differences,
        "source_support": source_support,
        "destination_support": destination_support,
        "positive_votes": positive_votes,
        "accepted": accepted,
        "proposed_change": proposed_change,
        "source_singleton": source_singleton,
    }


def _sample_ids(ids: np.ndarray, seed: int, fraction: float = 0.8) -> np.ndarray:
    """Deterministic ID-ordered subsampling without replacement (fit_barseq_pilot protocol)."""
    ids_arr = np.asarray(ids, dtype=str)
    ordered = np.sort(ids_arr, kind="stable")
    n = max(1, min(len(ids_arr) - 1, int(np.floor(fraction * len(ids_arr)))))
    return np.sort(np.random.default_rng(int(seed)).choice(ordered, size=n, replace=False), kind="stable")


def _fit_mclust_volumetric_batch(
    y_arr: np.ndarray,
    obs_ids: np.ndarray | None,
    n_clusters: int,
    seed: int,
    run_subsamples: bool = True,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Single-call Rscript default Mclust EEE readout (initial fit + 5x 80% subsamples) for 3D/multi-slice stacks."""
    rscript = os.environ.get("SPATUNE_RSCRIPT") or shutil.which("Rscript")
    if not rscript or not _rscript_has_mclust(rscript):
        return None
    n_obs = len(y_arr)
    if obs_ids is not None and len(obs_ids) == n_obs and len(set(map(str, obs_ids))) == n_obs:
        ids_arr = np.asarray(obs_ids, dtype=str)
    else:
        ids_arr = np.asarray([f"cell_{i:07d}" for i in range(n_obs)], dtype=str)

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        f_x = td / "input.csv"
        f_idx = td / "indices.csv"
        f_out = td / "fits.csv"
        np.savetxt(f_x, y_arr, delimiter=",", fmt="%.17g")
        if run_subsamples:
            selected = np.column_stack(
                [np.flatnonzero(np.isin(ids_arr, _sample_ids(ids_arr, int(seed) + s, 0.8))) + 1 for s in PERTURBATION_SEEDS]
            )
            np.savetxt(f_idx, selected, delimiter=",", fmt="%d")
            r_code = f"""
suppressPackageStartupMessages(library(mclust))
x <- as.matrix(read.csv('{f_x.as_posix()}', header=FALSE))
resamples <- as.matrix(read.csv('{f_idx.as_posix()}', header=FALSE))
g <- {int(n_clusters)}L
base_seed <- {int(seed)}L
get_fit <- function(mat) {{
  fit <- Mclust(mat, G=g, modelNames='EEE', verbose=FALSE)
  if (is.null(fit) || fit$G != g) stop('Mclust did not return prespecified EEE fit')
  fit
}}
full <- NULL
best_bic <- -Inf
for (off in 0:4) {{
  set.seed(base_seed + off)
  cand <- tryCatch(get_fit(x), error=function(e) NULL)
  if (!is.null(cand) && length(unique(cand$classification)) == g) {{
    b <- as.numeric(cand$bic)[1]
    if (is.finite(b) && b > best_bic) {{
      best_bic <- b
      full <- cand
    }}
  }}
}}
if (is.null(full)) stop('Degenerate cluster count')
set.seed(base_seed)
parts <- sapply(seq_len(ncol(resamples)), function(i) {{
  fit <- get_fit(x[resamples[, i], , drop=FALSE])
  as.integer(predict(fit, newdata=x)$classification) - 1L
}})
write.csv(cbind(initial=as.integer(full$classification) - 1L, parts), '{f_out.as_posix()}', row.names=FALSE)
"""
        else:
            r_code = f"""
suppressPackageStartupMessages(library(mclust))
x <- as.matrix(read.csv('{f_x.as_posix()}', header=FALSE))
g <- {int(n_clusters)}L
base_seed <- {int(seed)}L
full <- NULL
best_bic <- -Inf
for (off in 0:4) {{
  set.seed(base_seed + off)
  cand <- tryCatch(Mclust(x, G=g, modelNames='EEE', verbose=FALSE), error=function(e) NULL)
  if (!is.null(cand) && cand$G == g && length(unique(cand$classification)) == g) {{
    b <- as.numeric(cand$bic)[1]
    if (is.finite(b) && b > best_bic) {{
      best_bic <- b
      full <- cand
    }}
  }}
}}
if (is.null(full)) stop('Degenerate cluster count')
write.csv(data.frame(initial=as.integer(full$classification) - 1L), '{f_out.as_posix()}', row.names=FALSE)
"""
        r_file = td / "fit_volumetric.R"
        r_file.write_text(r_code)
        try:
            subprocess.run(
                [rscript, "--vanilla", str(r_file)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=600,
            )
            import pandas as pd

            fits = pd.read_csv(f_out, dtype=str)
            if len(fits) != n_obs or fits.isna().any().any():
                return None
            raw_pred = fits["initial"].to_numpy(dtype=str)
            if len(np.unique(raw_pred)) != int(n_clusters):
                return None
            if not run_subsamples:
                return raw_pred, None
            parts_mat = fits.iloc[:, 1:].to_numpy(dtype=str).T
            if parts_mat.shape != (len(PERTURBATION_SEEDS), n_obs):
                return None
            return raw_pred, parts_mat
        except Exception:
            return None


def _fit_mclust_rscript(
    y_fit: np.ndarray,
    y_all: np.ndarray,
    n_clusters: int,
    seed: int,
    proteomics_mode: bool = False,
) -> tuple[np.ndarray, float] | None:
    """Invoke R mclust (modelNames='EEE') via Rscript if available."""
    rscript = os.environ.get("SPATUNE_RSCRIPT") or shutil.which("Rscript")
    if not rscript or not _rscript_has_mclust(rscript):
        return None
    same = y_fit.shape[0] == y_all.shape[0] and np.shares_memory(y_fit, y_all)
    use_default_hc = bool(proteomics_mode)
    r_seed = (2020 + int(seed)) if use_default_hc else int(seed)
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        f_fit = td / "fit.csv"
        f_all = td / "all.csv"
        f_out = td / "out.csv"
        np.savetxt(f_fit, y_fit, delimiter=",", fmt="%.17g")
        if not same:
            np.savetxt(f_all, y_all, delimiter=",", fmt="%.17g")
        if use_default_hc:
            r_fit_block = f"""
suppressPackageStartupMessages(library(mclust))
x_fit <- as.matrix(read.csv('{f_fit.as_posix()}', header=FALSE))
set.seed({r_seed})
fit <- Mclust(x_fit, G={int(n_clusters)}, modelNames='EEE', verbose=FALSE)
"""
        else:
            r_fit_block = f"""
suppressPackageStartupMessages(library(mclust))
old_opt <- mclust.options()
on.exit(mclust.options(old_opt), add=TRUE)
mclust.options(hcModelName='EII')
x_fit <- as.matrix(read.csv('{f_fit.as_posix()}', header=FALSE))
set.seed({r_seed})
if (nrow(x_fit) > 2000L) invisible(sample(seq.int(nrow(x_fit)), size=2000L, replace=FALSE))
set.seed({r_seed})
fit <- Mclust(x_fit, G={int(n_clusters)}, modelNames='EEE', prior=priorControl(shrinkage=0), warn=FALSE, verbose=FALSE)
"""
        r_code = r_fit_block + f"""
if (is.null(fit)) stop('Mclust returned NULL')
if ({'TRUE' if same else 'FALSE'}) {{
  cls <- as.integer(fit$classification) - 1L
}} else {{
  x_all <- as.matrix(read.csv('{f_all.as_posix()}', header=FALSE))
  cls <- as.integer(predict(fit, newdata=x_all)$classification) - 1L
}}
if (length(unique(cls)) != {int(n_clusters)}L) stop('Degenerate cluster count')
writeLines(c(sprintf('%.17g', as.numeric(fit$bic)), as.character(cls)), '{f_out.as_posix()}')
"""
        r_file = td / "run_mclust.R"
        r_file.write_text(r_code)
        try:
            subprocess.run(
                [rscript, "--vanilla", str(r_file)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=600,
            )
            lines = f_out.read_text().strip().splitlines()
            bic = float(lines[0])
            pred = np.asarray(lines[1:], dtype=str)
            if len(pred) == len(y_all) and math.isfinite(bic):
                return pred, bic
        except Exception:
            return None
    return None


def _fit_mclust_rpy2(
    y_fit: np.ndarray,
    y_all: np.ndarray,
    n_clusters: int,
    seed: int,
    proteomics_mode: bool = False,
) -> tuple[np.ndarray, float] | None:
    """Invoke R mclust via rpy2 while restoring mclust.options via native R on.exit."""
    try:
        import rpy2.robjects as ro
        from rpy2.robjects import default_converter, numpy2ri
        from rpy2.robjects.conversion import localconverter

        r_seed = (2020 + int(seed)) if proteomics_mode else int(seed)
        same = bool(y_fit.shape[0] == y_all.shape[0] and np.shares_memory(y_fit, y_all))
        r_fn = ro.r(
            """
            function(x_fit, x_all, g_val, r_seed, prot_mode, same_flag) {
                suppressPackageStartupMessages(library(mclust))
                old_opt <- mclust.options()
                on.exit(mclust.options(old_opt), add = TRUE)
                if (!prot_mode) {
                    mclust.options(hcModelName = 'EII')
                }
                set.seed(r_seed)
                if (!prot_mode && nrow(x_fit) > 2000L) {
                    invisible(sample(seq.int(nrow(x_fit)), size = 2000L, replace = FALSE))
                    set.seed(r_seed)
                }
                if (prot_mode) {
                    fit <- Mclust(x_fit, G = g_val, modelNames = 'EEE', verbose = FALSE)
                } else {
                    fit <- Mclust(
                        x_fit,
                        G = g_val,
                        modelNames = 'EEE',
                        prior = priorControl(shrinkage = 0),
                        warn = FALSE,
                        verbose = FALSE
                    )
                }
                if (is.null(fit)) stop('Mclust returned NULL')
                if (same_flag) {
                    cls <- as.integer(fit$classification) - 1L
                } else {
                    cls <- as.integer(predict(fit, newdata = x_all)$classification) - 1L
                }
                if (length(unique(cls)) != g_val) stop('Degenerate cluster count')
                list(bic = as.numeric(fit$bic)[1], cls = cls)
            }
            """
        )
        with localconverter(default_converter + numpy2ri.converter):
            r_fit = ro.r.matrix(y_fit, nrow=y_fit.shape[0], ncol=y_fit.shape[1])
            r_all = r_fit if same else ro.r.matrix(y_all, nrow=y_all.shape[0], ncol=y_all.shape[1])
            res = r_fn(r_fit, r_all, int(n_clusters), int(r_seed), bool(proteomics_mode), same)
            bic = float(np.asarray(res.rx2("bic"))[0])
            pred = np.asarray(res.rx2("cls"), dtype=int)
            if len(pred) == len(y_all) and len(np.unique(pred)) == int(n_clusters) and math.isfinite(bic):
                return pred.astype(str), bic
    except Exception:
        return None
    return None


def _fit_eee_once_with_backend(
    y_fit: np.ndarray,
    y_all: np.ndarray,
    n_clusters: int,
    method: str,
    seed: int,
    proteomics_mode: bool = False,
    warn_on_fallback: bool = True,
) -> tuple[np.ndarray, float, str]:
    """Fit EEE Gaussian mixture (R mclust if requested/available, else tied-covariance GMM) or MiniBatchKMeans."""
    n_fit = len(y_fit)
    if n_fit == 0:
        return np.empty(0, dtype=str), 0.0, "trivial"
    c_fit = max(1, min(int(n_clusters), n_fit))
    if c_fit == 1:
        return np.zeros(len(y_all), dtype=int).astype(str), 0.0, "trivial"
    if c_fit >= n_fit and y_fit.shape[0] == y_all.shape[0] and np.shares_memory(y_fit, y_all):
        return np.arange(len(y_all), dtype=int).astype(str), 0.0, "trivial"

    if method == "minibatch_kmeans":
        z_all = y_all / (np.linalg.norm(y_all, axis=1, keepdims=True) + 1e-8)
        z_fit = y_fit / (np.linalg.norm(y_fit, axis=1, keepdims=True) + 1e-8)
        km = MiniBatchKMeans(
            n_clusters=c_fit,
            random_state=seed,
            batch_size=min(16384, len(z_fit)),
            n_init=12,
            max_iter=300,
        ).fit(z_fit)
        return km.predict(z_all).astype(str), -float(km.inertia_), "sklearn_minibatch_kmeans"

    if method == "mclust":
        r_res = _fit_mclust_rscript(
            y_fit,
            y_all,
            c_fit,
            seed,
            proteomics_mode=proteomics_mode,
        )
        if r_res is not None:
            return r_res[0], r_res[1], "r_mclust_rscript"
        rpy2_res = _fit_mclust_rpy2(
            y_fit,
            y_all,
            c_fit,
            seed,
            proteomics_mode=proteomics_mode,
        )
        if rpy2_res is not None:
            return rpy2_res[0], rpy2_res[1], "r_mclust_rpy2"
        if warn_on_fallback:
            warnings.warn(
                "R 'mclust' is unavailable or failed to converge; falling back to sklearn "
                "GaussianMixture(covariance_type='tied').",
                RuntimeWarning,
                stacklevel=2,
            )

    gm = GaussianMixture(
        n_components=c_fit,
        covariance_type="tied",
        random_state=seed,
        n_init=3,
        max_iter=300,
        reg_covar=1e-5,
    ).fit(y_fit)
    # mclust BIC is 2*loglik - df*log(n) == -sklearn.bic
    return gm.predict(y_all).astype(str), -float(gm.bic(y_fit)), "sklearn_gmm_tied"


def _fit_eee_once(
    y_fit: np.ndarray,
    y_all: np.ndarray,
    n_clusters: int,
    method: str,
    seed: int,
    proteomics_mode: bool = False,
    warn_on_fallback: bool = True,
) -> tuple[np.ndarray, float]:
    pred, score, _ = _fit_eee_once_with_backend(
        y_fit,
        y_all,
        n_clusters=n_clusters,
        method=method,
        seed=seed,
        proteomics_mode=proteomics_mode,
        warn_on_fallback=warn_on_fallback,
    )
    return pred, score


def _community_cluster_initial_with_backend(
    y_arr: np.ndarray,
    resolution: float = 0.8,
    method: str = "leiden",
    seed: int = 0,
) -> tuple[np.ndarray, str]:
    """Unsupervised Leiden/Louvain community clustering on joint representation E (Methods 4.7)."""
    import anndata as ad
    import scanpy as sc

    n = len(y_arr)
    if n <= 2:
        return np.arange(n, dtype=int).astype(str), method

    def _run_leiden(target_adata) -> None:
        try:
            sc.tl.leiden(
                target_adata, resolution=resolution, random_state=seed, flavor="igraph", n_iterations=2, key_added="dom"
            )
        except TypeError:
            sc.tl.leiden(target_adata, resolution=resolution, random_state=seed, key_added="dom")

    work = ad.AnnData(X=np.asarray(y_arr, dtype=np.float32))
    sc.pp.neighbors(work, use_rep="X", n_neighbors=min(15, max(2, n - 1)), random_state=seed)
    if method == "louvain":
        try:
            sc.tl.louvain(work, resolution=resolution, random_state=seed, key_added="dom")
            backend = "louvain"
        except ImportError:
            warnings.warn(
                "Package 'louvain' is unavailable; falling back to Leiden community clustering.",
                RuntimeWarning,
                stacklevel=2,
            )
            _run_leiden(work)
            backend = "leiden"
    else:
        try:
            _run_leiden(work)
            backend = "leiden"
        except (ImportError, ValueError):
            sc.tl.louvain(work, resolution=resolution, random_state=seed, key_added="dom")
            backend = "louvain"
    return work.obs["dom"].astype(str).to_numpy(), backend


def _community_cluster_initial(
    y_arr: np.ndarray,
    resolution: float = 0.8,
    method: str = "leiden",
    seed: int = 0,
) -> np.ndarray:
    lbl, _ = _community_cluster_initial_with_backend(
        y_arr, resolution=resolution, method=method, seed=seed
    )
    return lbl


def _community_subsample_partition(
    y_sub: np.ndarray,
    y_all: np.ndarray,
    resolution: float,
    method: str,
    seed: int,
) -> np.ndarray:
    """Cluster a subsample with Leiden/Louvain and extend labels to all units via nearest neighbor in E."""
    sub_lbl = _community_cluster_initial(y_sub, resolution=resolution, method=method, seed=seed)
    nn_idx = cKDTree(y_sub).query(y_all, k=1)[1]
    return sub_lbl[nn_idx].astype(str)


def run_exact_readout(
    y: np.ndarray,
    coords: np.ndarray,
    obs_ids: np.ndarray | None,
    n_clusters: int | None = None,
    method: str = "auto",
    refine: bool = True,
    k_ref: int | None = None,
    resolution: float = 0.8,
    proteomics_mode: bool = False,
    volumetric_mode: bool = False,
    sections: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, object]:
    """Run initial clustering + guard + 5-seed 80% subsampling evidence gate."""
    y_arr = np.asarray(y, dtype=np.float64)
    n_obs = len(y_arr)
    if n_obs == 0:
        empty = np.empty(0, dtype=str)
        return {"raw": empty, "guard": empty.copy(), "gate": empty.copy(), "backend": "trivial"}
    if n_obs == 1:
        single = np.array(["0"], dtype=str)
        return {"raw": single, "guard": single.copy(), "gate": single.copy(), "backend": "trivial"}

    explicit_mclust = method == "mclust"
    warned_fallback = False
    backend_used = "sklearn_gmm_tied"

    if method in ("leiden", "louvain"):
        raw_lbl, backend_used = _community_cluster_initial_with_backend(
            y_arr, resolution=resolution, method=method, seed=seed
        )
        c_eff = max(1, len(np.unique(raw_lbl)))
        fit_method = method
    elif n_clusters is None:
        raw_lbl, backend_used = _community_cluster_initial_with_backend(
            y_arr, resolution=resolution, method="leiden", seed=seed
        )
        c_eff = max(2, min(n_obs - 1, len(np.unique(raw_lbl))))
        fit_method = ("minibatch_kmeans" if n_obs > 100_000 else "gmm") if method == "auto" else method
    else:
        c_req = int(n_clusters)
        if c_req <= 1:
            raw_lbl = np.zeros(n_obs, dtype=int).astype(str)
            return {"raw": raw_lbl, "guard": raw_lbl.copy(), "gate": raw_lbl.copy(), "backend": "trivial"}
        if c_req >= n_obs:
            raw_lbl = np.arange(n_obs, dtype=int).astype(str)
            if refine:
                warnings.warn(
                    f"Skipping spatial label refinement because n_clusters ({c_req}) >= n_obs ({n_obs}); "
                    "preserving singleton labels.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return {"raw": raw_lbl, "guard": raw_lbl.copy(), "gate": raw_lbl.copy(), "backend": "trivial"}

        c_eff = c_req
        fit_method = ("minibatch_kmeans" if n_obs > 100_000 else "mclust") if method == "auto" else method

        if volumetric_mode and not proteomics_mode and fit_method == "mclust":
            n_sub_vol = min(n_obs - 1, max(c_eff, int(0.8 * n_obs)))
            vol_res = _fit_mclust_volumetric_batch(
                y_arr,
                obs_ids,
                c_eff,
                seed=seed,
                run_subsamples=(refine and n_sub_vol >= 2),
            )
            if vol_res is not None:
                raw_lbl, vol_parts = vol_res
                if not refine:
                    return {
                        "raw": raw_lbl,
                        "guard": raw_lbl.copy(),
                        "gate": raw_lbl.copy(),
                        "backend": "r_mclust_rscript",
                    }
                _, guard_lbl, _ = vote_and_guard(raw_lbl, coords, obs_ids, k_override=k_ref, sections=sections)
                if np.array_equal(raw_lbl, guard_lbl) or c_eff >= n_obs or vol_parts is None:
                    return {
                        "raw": raw_lbl,
                        "guard": guard_lbl,
                        "gate": guard_lbl.copy(),
                        "backend": "r_mclust_rscript",
                    }
                gate_lbl, _ = apply_gate(raw_lbl, guard_lbl, vol_parts)
                return {
                    "raw": raw_lbl,
                    "guard": guard_lbl,
                    "gate": gate_lbl,
                    "backend": "r_mclust_rscript",
                }
            if explicit_mclust:
                warnings.warn(
                    "R 'mclust' is unavailable or failed to converge; falling back to sklearn "
                    "GaussianMixture(covariance_type='tied').",
                    RuntimeWarning,
                    stacklevel=2,
                )
                warned_fallback = True
            raw_lbl, _, backend_used = _fit_eee_once_with_backend(
                y_arr,
                y_arr,
                c_eff,
                "gmm",
                seed=seed,
                proteomics_mode=False,
                warn_on_fallback=False,
            )
            fit_method = "gmm"
        elif fit_method == "minibatch_kmeans":
            raw_lbl, _, backend_used = _fit_eee_once_with_backend(
                y_arr,
                y_arr,
                c_eff,
                fit_method,
                seed=seed,
                proteomics_mode=proteomics_mode,
                warn_on_fallback=explicit_mclust,
            )
        else:
            best_bic = -1e30
            raw_lbl = None
            for s in range(5):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    cand_lbl, bic, cand_backend = _fit_eee_once_with_backend(
                        y_arr,
                        y_arr,
                        c_eff,
                        fit_method,
                        seed=seed + s,
                        proteomics_mode=proteomics_mode,
                        warn_on_fallback=(explicit_mclust and not warned_fallback),
                    )
                for w in caught:
                    warnings.warn(w.message, w.category, stacklevel=2)
                    warned_fallback = True
                if bic > best_bic or raw_lbl is None:
                    best_bic = bic
                    raw_lbl = cand_lbl
                    backend_used = cand_backend

    assert raw_lbl is not None
    if not refine:
        return {"raw": raw_lbl, "guard": raw_lbl.copy(), "gate": raw_lbl.copy(), "backend": backend_used}
    if len(np.unique(raw_lbl)) >= n_obs:
        warnings.warn(
            f"Skipping spatial label refinement because all {n_obs} observations form singleton clusters; "
            "preserving initial labels.",
            RuntimeWarning,
            stacklevel=2,
        )
        return {"raw": raw_lbl, "guard": raw_lbl.copy(), "gate": raw_lbl.copy(), "backend": backend_used}

    _, guard_lbl, _ = vote_and_guard(raw_lbl, coords, obs_ids, k_override=k_ref, sections=sections)
    if np.array_equal(raw_lbl, guard_lbl) or c_eff >= n_obs:
        return {"raw": raw_lbl, "guard": guard_lbl, "gate": guard_lbl.copy(), "backend": backend_used}

    n_sub = min(n_obs - 1, max(c_eff, int(0.8 * n_obs)))
    if n_sub < 2:
        return {"raw": raw_lbl, "guard": guard_lbl, "gate": guard_lbl.copy(), "backend": backend_used}

    parts = []
    for p_seed in PERTURBATION_SEEDS:
        rng = np.random.default_rng(seed + p_seed)
        sub_idx = np.sort(rng.choice(n_obs, size=n_sub, replace=False))
        if fit_method in ("leiden", "louvain"):
            pi_r = _community_subsample_partition(
                y_arr[sub_idx],
                y_arr,
                resolution=resolution,
                method=fit_method,
                seed=seed + p_seed,
            )
        else:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pi_r, _ = _fit_eee_once(
                    y_arr[sub_idx],
                    y_arr,
                    c_eff,
                    fit_method,
                    seed=seed + p_seed,
                    proteomics_mode=proteomics_mode,
                    warn_on_fallback=(explicit_mclust and not warned_fallback),
                )
            for w in caught:
                warnings.warn(w.message, w.category, stacklevel=2)
                warned_fallback = True
        parts.append(pi_r)

    gate_lbl, _ = apply_gate(raw_lbl, guard_lbl, np.asarray(parts))
    return {"raw": raw_lbl, "guard": guard_lbl, "gate": gate_lbl, "backend": backend_used}
