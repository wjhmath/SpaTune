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


def neighbor_indices(
    coordinates: np.ndarray,
    observation_ids: np.ndarray | None = None,
    chunk_size: int = 256,
    k_override: int | None = None,
) -> tuple[np.ndarray, int]:
    """Exact spatial neighbor indices with deterministic ID tie-breaking."""
    xy = np.asarray(coordinates, dtype=np.float64)
    n = len(xy)
    k = k_override if k_override is not None else min(42, n - 1, int(np.ceil(np.sqrt(n))))
    k = max(1, min(k, n - 1))

    if n > 25_000:
        # Memory-safe cKDTree path for 100k-scale atlases
        nbrs = cKDTree(xy).query(xy, k=k + 1)[1][:, 1:]
        return nbrs.astype(np.intp), k

    if observation_ids is None:
        ids = np.array([str(i) for i in range(n)])
    else:
        ids = np.asarray(observation_ids).astype(str)

    order = np.argsort(ids, kind="stable")
    result = np.empty((n, k), dtype=np.intp)
    for start in range(0, n, int(chunk_size)):
        stop = min(start + int(chunk_size), n)
        distances = cdist(xy[start:stop], xy)
        distances[np.arange(stop - start), np.arange(start, stop)] = np.inf
        result[start:stop] = order[np.argsort(distances[:, order], axis=1, kind="stable")[:, :k]]
        del distances
    return result, k


def _vote(labels: np.ndarray, neighbors: np.ndarray) -> np.ndarray:
    votes = labels[neighbors]
    majority = np.array([max(v.tolist(), key=v.tolist().count) for v in votes])
    return np.where((votes == majority[:, None]).mean(axis=1) >= 0.5, majority, labels)


def _guard(raw: np.ndarray, proposed: np.ndarray, neighbors: np.ndarray, k: int) -> tuple[np.ndarray, dict]:
    """Exact upper-tail hypergeometric homotypic microcluster protection for at-risk domains."""
    n = len(raw)
    counts = {label: int(np.sum(raw == label)) for label in np.unique(raw)}
    own = np.sum(raw[neighbors] == raw[:, None], axis=1)
    sizes = np.array([counts[label] for label in raw])
    proposed_sizes = np.array([counts[label] for label in proposed])
    tail = hypergeom.sf(own - 1, n - 1, sizes - 1, k)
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
) -> tuple[np.ndarray, np.ndarray, dict]:
    neighbors, k = neighbor_indices(coordinates, ids, chunk_size=chunk_size, k_override=k_override)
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


def _fit_mclust_rscript(
    y_fit: np.ndarray,
    y_all: np.ndarray,
    n_clusters: int,
    seed: int,
    proteomics_mode: bool = False,
) -> tuple[np.ndarray, float] | None:
    """Invoke R mclust (modelNames='EEE') via Rscript if available."""
    rscript = os.environ.get("SPATUNE_RSCRIPT") or shutil.which("Rscript")
    if not rscript:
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
                timeout=300,
            )
            lines = f_out.read_text().strip().splitlines()
            bic = float(lines[0])
            pred = np.asarray(lines[1:], dtype=str)
            if len(pred) == len(y_all) and math.isfinite(bic):
                return pred, bic
        except Exception:
            return None
    return None


def _fit_eee_once(
    y_fit: np.ndarray,
    y_all: np.ndarray,
    n_clusters: int,
    method: str,
    seed: int,
    proteomics_mode: bool = False,
) -> tuple[np.ndarray, float]:
    """Fit EEE Gaussian mixture (R mclust if requested/available, else tied-covariance GMM) or MiniBatchKMeans."""
    if method == "minibatch_kmeans":
        z_all = y_all / (np.linalg.norm(y_all, axis=1, keepdims=True) + 1e-8)
        z_fit = y_fit / (np.linalg.norm(y_fit, axis=1, keepdims=True) + 1e-8)
        km = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=seed,
            batch_size=min(16384, len(z_fit)),
            n_init=12,
            max_iter=300,
        ).fit(z_fit)
        return km.predict(z_all).astype(str), -float(km.inertia_)

    if method == "mclust":
        r_res = _fit_mclust_rscript(
            y_fit,
            y_all,
            n_clusters,
            seed,
            proteomics_mode=proteomics_mode,
        )
        if r_res is not None:
            return r_res
        try:
            import rpy2.robjects as ro
            from rpy2.robjects import default_converter, numpy2ri
            from rpy2.robjects.conversion import localconverter

            r_seed = (2020 + int(seed)) if proteomics_mode else int(seed)
            with localconverter(default_converter + numpy2ri.converter):
                ro.r("suppressPackageStartupMessages(library(mclust))")
                if not proteomics_mode:
                    ro.r("mclust.options(hcModelName='EII')")
                ro.r(f"set.seed({r_seed})")
                if not proteomics_mode and y_fit.shape[0] > 2000:
                    ro.r(f"invisible(sample(seq.int({int(y_fit.shape[0])}L), size=2000L, replace=FALSE))")
                    ro.r(f"set.seed({r_seed})")
                r_fit = ro.r.matrix(y_fit, nrow=y_fit.shape[0], ncol=y_fit.shape[1])
                kwargs = {"G": int(n_clusters), "modelNames": "EEE", "verbose": False}
                if not proteomics_mode:
                    kwargs["prior"] = ro.r("priorControl(shrinkage=0)")
                res = ro.r["Mclust"](r_fit, **kwargs)
                bic = float(np.asarray(res.rx2("bic"))[0])
                if y_fit.shape[0] == y_all.shape[0] and np.shares_memory(y_fit, y_all):
                    pred = np.asarray(res.rx2("classification"), dtype=int) - 1
                else:
                    r_all = ro.r.matrix(y_all, nrow=y_all.shape[0], ncol=y_all.shape[1])
                    p_obj = ro.r["predict"](res, newdata=r_all)
                    pred = np.asarray(p_obj.rx2("classification"), dtype=int) - 1
                if len(np.unique(pred)) == int(n_clusters) and math.isfinite(bic):
                    return pred.astype(str), bic
        except Exception:
            pass

    gm = GaussianMixture(
        n_components=n_clusters,
        covariance_type="tied",
        random_state=seed,
        n_init=3,
        max_iter=300,
        reg_covar=1e-5,
    ).fit(y_fit)
    # mclust BIC is 2*loglik - df*log(n) == -sklearn.bic
    return gm.predict(y_all).astype(str), -float(gm.bic(y_fit))


def _community_cluster_initial(
    y_arr: np.ndarray,
    resolution: float = 0.8,
    seed: int = 0,
) -> np.ndarray:
    """Unsupervised Leiden/Louvain community clustering on joint representation E when C is unspecified (Methods 4.7)."""
    import anndata as ad
    import scanpy as sc

    work = ad.AnnData(X=np.asarray(y_arr, dtype=np.float32))
    sc.pp.neighbors(work, use_rep="X", n_neighbors=min(15, max(2, len(y_arr) - 1)), random_state=seed)
    try:
        sc.tl.leiden(work, resolution=resolution, random_state=seed, flavor="igraph", n_iterations=2, key_added="dom")
    except (ImportError, TypeError, ValueError):
        sc.tl.louvain(work, resolution=resolution, random_state=seed, key_added="dom")
    return work.obs["dom"].astype(str).to_numpy()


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
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Run 5-seed BIC-selected initial clustering + guard + 5-seed 80% subsampling evidence gate."""
    y_arr = np.asarray(y, dtype=np.float64)
    n_obs = len(y_arr)
    if n_clusters is None:
        raw_lbl = _community_cluster_initial(y_arr, resolution=resolution, seed=seed)
        c_eff = max(2, len(np.unique(raw_lbl)))
        if method == "auto":
            method = "minibatch_kmeans" if n_obs > 100_000 else "gmm"
    else:
        c_eff = int(n_clusters)
        if method == "auto":
            method = "minibatch_kmeans" if n_obs > 100_000 else "mclust"

        if method == "minibatch_kmeans":
            raw_lbl, _ = _fit_eee_once(
                y_arr, y_arr, c_eff, method, seed=seed, proteomics_mode=proteomics_mode
            )
        else:
            best_bic = -1e30
            raw_lbl = None
            for s in range(5):
                cand_lbl, bic = _fit_eee_once(
                    y_arr,
                    y_arr,
                    c_eff,
                    method,
                    seed=seed + s,
                    proteomics_mode=proteomics_mode,
                )
                if bic > best_bic or raw_lbl is None:
                    best_bic = bic
                    raw_lbl = cand_lbl

    assert raw_lbl is not None
    if not refine:
        return {"raw": raw_lbl, "guard": raw_lbl.copy(), "gate": raw_lbl.copy()}

    _, guard_lbl, _ = vote_and_guard(raw_lbl, coords, obs_ids, k_override=k_ref)
    if np.array_equal(raw_lbl, guard_lbl):
        return {"raw": raw_lbl, "guard": guard_lbl, "gate": raw_lbl.copy()}

    n_sub = max(c_eff + 1, int(0.8 * n_obs))
    parts = []
    for p_seed in PERTURBATION_SEEDS:
        rng = np.random.default_rng(seed + p_seed)
        sub_idx = np.sort(rng.choice(n_obs, size=n_sub, replace=False))
        pi_r, _ = _fit_eee_once(
            y_arr[sub_idx],
            y_arr,
            c_eff,
            method,
            seed=seed + p_seed,
            proteomics_mode=proteomics_mode,
        )
        parts.append(pi_r)

    gate_lbl, _ = apply_gate(raw_lbl, guard_lbl, np.asarray(parts))
    return {"raw": raw_lbl, "guard": guard_lbl, "gate": gate_lbl}
