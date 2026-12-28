"""Interface ligand-receptor signaling enrichment across domain-defined TLS-to-tumor zones (Methods 4.12; Fig. 8g).

Computes local spatial ligand-receptor (L-R) interaction activity at each spot using its
immediate k-nearest spatial neighbors:

    s_{i,(L,R)} = sqrt(max(0, 0.5 * (x_{i,L} * mean_{j in N_k(i)} x_{j,R}
                                   + x_{i,R} * mean_{j in N_k(i)} x_{j,L})))

By default, enrichment within domain-defined interface zones (e.g., TLS-to-T and T-to-tumor
domain groups) relative to immune-cold tumor parenchyma background domains is evaluated with
one-sided Mann-Whitney U tests followed by joint Benjamini-Hochberg FDR correction across all
tested (L-R pair x interface zone) hypotheses.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

# Eight canonical CellChatDB L-R pairs evaluated across clinical NPC interfaces (Fig. 8g).
DEFAULT_NPC_LR_PAIRS: list[tuple[str, str]] = [
    ("HLA-DRA", "CD4"),
    ("HLA-A", "CD8A"),
    ("MIF", "CD74"),
    ("MIF", "CD44"),
    ("SPP1", "CD44"),
    ("FN1", "CD44"),
    ("COL1A2", "CD44"),
    ("COL3A1", "CD44"),
]


def _match_domain_labels(domains: np.ndarray, targets: Sequence[int | str]) -> np.ndarray:
    """Return a boolean mask matching domain labels robustly across int and string types."""
    dom_arr = np.asarray(domains)
    target_list = list(targets)
    if len(target_list) == 0:
        return np.zeros(dom_arr.shape[0], dtype=bool)
    if np.issubdtype(dom_arr.dtype, np.number) and all(
        isinstance(t, (int, np.integer)) for t in target_list
    ):
        return np.isin(dom_arr, np.asarray(target_list, dtype=dom_arr.dtype))
    return np.isin(dom_arr.astype(str), np.asarray([str(t) for t in target_list], dtype=str))


def build_domain_interface_zones(
    domains: np.ndarray,
    zone_domains: Mapping[str, Sequence[int | str]],
    background_domains: Sequence[int | str],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Construct boolean masks for domain-defined interface zones and background parenchyma.

    Parameters
    ----------
    domains
        1D array of spatial domain assignments of shape ``(n_spots,)``.
    zone_domains
        Mapping from zone name (e.g., ``{"tls_to_t": [3, 0], "t_to_tumor": [5, 7, 11]}``)
        to the collection of domain labels defining each interface zone.
    background_domains
        Domain labels defining the reference background parenchyma (e.g., immune-cold tumor).

    Returns
    -------
    zone_masks, background_mask
        Dictionary of per-zone boolean masks and the background boolean mask.
    """
    dom_arr = np.asarray(domains)
    if dom_arr.ndim != 1:
        raise ValueError(f"domains must be a 1D array, got shape {dom_arr.shape}.")
    if not zone_domains:
        raise ValueError("zone_domains must define at least one interface zone.")

    zone_masks: dict[str, np.ndarray] = {}
    for zname, labels in zone_domains.items():
        mask = _match_domain_labels(dom_arr, labels)
        if not np.any(mask):
            raise ValueError(f"Interface zone '{zname}' matched 0 spots for labels {list(labels)}.")
        zone_masks[str(zname)] = mask

    bg_mask = _match_domain_labels(dom_arr, background_domains)
    if not np.any(bg_mask):
        raise ValueError(
            f"Background zone matched 0 spots for labels {list(background_domains)}."
        )
    return zone_masks, bg_mask


def build_radial_interface_zones(
    coords_um: np.ndarray,
    tls_core_mask: np.ndarray,
    tls_to_t_max_um: float = 160.0,
    t_to_tumor_max_um: float = 320.0,
    background_min_um: float = 360.0,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Optional helper constructing radial distance-binned interface zones around a TLS core."""
    xy = np.asarray(coords_um, dtype=np.float64)
    core_mask = np.asarray(tls_core_mask, dtype=bool)
    if core_mask.ndim != 1 or core_mask.shape[0] != xy.shape[0]:
        raise ValueError("tls_core_mask must be a 1D boolean array matching coords_um length.")
    if not np.any(core_mask):
        raise ValueError("tls_core_mask must contain at least one True entry.")

    dist_um = cKDTree(xy[core_mask]).query(xy, k=1)[0]
    zone_masks = {
        "tls_to_t": dist_um <= float(tls_to_t_max_um),
        "t_to_tumor": (dist_um > float(tls_to_t_max_um)) & (dist_um <= float(t_to_tumor_max_um)),
    }
    bg_mask = dist_um > float(background_min_um)
    for zname, mask in zone_masks.items():
        if not np.any(mask):
            raise ValueError(f"Radial zone '{zname}' is empty for the provided distance thresholds.")
    if not np.any(bg_mask):
        raise ValueError("Radial background zone is empty for the provided background_min_um.")
    return zone_masks, bg_mask


def compute_local_lr_activity(
    expr_mat: np.ndarray | sparse.spmatrix,
    gene_names: Sequence[str],
    coords: np.ndarray,
    lr_pairs: Sequence[tuple[str, str]] = DEFAULT_NPC_LR_PAIRS,
    k: int = 6,
) -> np.ndarray:
    """Compute per-spot symmetric local ligand-receptor activity across k spatial neighbors.

    Returns
    -------
    scores
        Array of shape ``(n_spots, len(lr_pairs))`` containing per-spot local L-R scores.
    """
    x_dense = (
        expr_mat.toarray().astype(np.float64, copy=False)
        if sparse.issparse(expr_mat)
        else np.asarray(expr_mat, dtype=np.float64)
    )
    xy = np.asarray(coords, dtype=np.float64)
    n_spots = x_dense.shape[0]
    if xy.shape[0] != n_spots:
        raise ValueError(f"coords length ({xy.shape[0]}) does not match expr_mat rows ({n_spots}).")
    if k < 1 or k >= n_spots:
        raise ValueError(f"k must satisfy 1 <= k < n_spots ({n_spots}), got {k}.")

    g2i = {str(g): i for i, g in enumerate(gene_names)}
    missing = [g for pair in lr_pairs for g in pair if g not in g2i]
    if missing:
        raise KeyError(f"Missing genes in gene_names: {sorted(set(missing))}")

    tree = cKDTree(xy)
    dists_q, idx_q = tree.query(xy, k=k + 1)
    idx_q = np.asarray(idx_q, dtype=np.int64).reshape(n_spots, k + 1)
    dists_q = np.asarray(dists_q, dtype=np.float64).reshape(n_spots, k + 1)
    self_ids = np.arange(n_spots, dtype=np.int64)
    nbrs = np.empty((n_spots, k), dtype=np.int64)
    clean_mask = idx_q[:, 0] == self_ids
    nbrs[clean_mask] = idx_q[clean_mask, 1:]
    for row in np.flatnonzero(~clean_mask):
        row_idx = idx_q[row]
        non_self = row_idx[row_idx != row]
        if non_self.size >= k:
            nbrs[row] = non_self[:k]
        else:
            rad = float(dists_q[row, -1]) * (1.0 + 1e-9) + 1e-12
            cands = np.asarray(tree.query_ball_point(xy[row], rad), dtype=np.int64)
            cands = cands[cands != row]
            if cands.size < k:
                all_d = np.linalg.norm(xy - xy[row], axis=1)
                all_d[row] = np.inf
                nbrs[row] = np.argsort(all_d, kind="stable")[:k]
            else:
                d_c = np.linalg.norm(xy[cands] - xy[row], axis=1)
                sc_r = float(np.max(d_c)) if d_c.size > 0 and float(np.max(d_c)) > 0.0 else 1.0
                order_c = np.lexsort((cands, np.round(d_c / sc_r, 12)))
                nbrs[row] = cands[order_c[:k]]
    scores = np.zeros((n_spots, len(lr_pairs)), dtype=np.float64)
    for pi, (lig, rec) in enumerate(lr_pairs):
        lv = x_dense[:, g2i[lig]]
        rv = x_dense[:, g2i[rec]]
        scores[:, pi] = np.sqrt(
            np.maximum(0.0, 0.5 * (lv * rv[nbrs].mean(axis=1) + rv * lv[nbrs].mean(axis=1)))
        )
    return scores


def compute_interface_lr_enrichment(
    expr_mat: np.ndarray | sparse.spmatrix,
    gene_names: Sequence[str],
    coords: np.ndarray,
    lr_pairs: Sequence[tuple[str, str]] = DEFAULT_NPC_LR_PAIRS,
    *,
    zone_masks: Mapping[str, np.ndarray] | None = None,
    background_mask: np.ndarray | None = None,
    domains: np.ndarray | None = None,
    zone_domains: Mapping[str, Sequence[int | str]] | None = None,
    background_domains: Sequence[int | str] | None = None,
    tls_core_mask: np.ndarray | None = None,
    k: int = 6,
    joint_fdr: bool = True,
) -> dict[str, dict[str, float]]:
    """Compute local L-R activity and one-sided Mann-Whitney U enrichment across interface zones.

    Primary mode (matching Fig. 8g and Methods 4.12) uses domain-defined interface zones
    (via ``domains`` + ``zone_domains`` + ``background_domains``, or explicit ``zone_masks`` +
    ``background_mask``) with joint Benjamini-Hochberg FDR correction across all tested
    ``(pair x interface zone)`` hypotheses (e.g., 8 L-R pairs x 2 interfaces = 16 tests).

    For convenience when domain labels are unavailable, ``tls_core_mask`` activates optional
    radial distance-binned zones via :func:`build_radial_interface_zones`.
    """
    n_spots = expr_mat.shape[0]
    if zone_masks is not None:
        if background_mask is None:
            raise ValueError("background_mask must be provided alongside zone_masks.")
        resolved_zones = {str(z): np.asarray(m, dtype=bool) for z, m in zone_masks.items()}
        resolved_bg = np.asarray(background_mask, dtype=bool)
        for zname, zmask in resolved_zones.items():
            if zmask.ndim != 1 or zmask.shape[0] != n_spots or not np.any(zmask):
                raise ValueError(f"zone_masks['{zname}'] must be a non-empty 1D mask of length {n_spots}.")
        if resolved_bg.ndim != 1 or resolved_bg.shape[0] != n_spots or not np.any(resolved_bg):
            raise ValueError(f"background_mask must be a non-empty 1D mask of length {n_spots}.")
    elif domains is not None:
        if zone_domains is None or background_domains is None:
            raise ValueError(
                "zone_domains and background_domains are required when passing domains."
            )
        resolved_zones, resolved_bg = build_domain_interface_zones(
            domains=domains,
            zone_domains=zone_domains,
            background_domains=background_domains,
        )
    elif tls_core_mask is not None:
        resolved_zones, resolved_bg = build_radial_interface_zones(coords, tls_core_mask)
    else:
        raise ValueError(
            "Provide domain-defined zones (domains + zone_domains + background_domains, or "
            "zone_masks + background_mask), or tls_core_mask for optional radial binning."
        )

    pairs = [(str(lig), str(rec)) for lig, rec in lr_pairs]
    zone_names = list(resolved_zones.keys())
    if not pairs:
        return {}

    scores = compute_local_lr_activity(expr_mat, gene_names, coords, lr_pairs=pairs, k=k)
    n_zones = len(zone_names)
    n_pairs = len(pairs)
    means = np.zeros((n_zones, n_pairs), dtype=np.float64)
    pvals = np.ones((n_zones, n_pairs), dtype=np.float64)

    for pi in range(n_pairs):
        lr_v = scores[:, pi]
        bg_vals = lr_v[resolved_bg]
        for zi, zname in enumerate(zone_names):
            z_vals = lr_v[resolved_zones[zname]]
            means[zi, pi] = float(np.log2(z_vals.mean() + 1.0))
            _, pv = mannwhitneyu(z_vals, bg_vals, alternative="greater")
            pvals[zi, pi] = float(pv) if np.isfinite(pv) else 1.0

    if joint_fdr:
        fdrs = multipletests(pvals.ravel(), method="fdr_bh")[1].reshape(pvals.shape)
    else:
        fdrs = np.vstack(
            [multipletests(pvals[zi], method="fdr_bh")[1] for zi in range(n_zones)]
        )
    neglog10_fdr_raw = -np.log10(np.maximum(fdrs, np.finfo(np.float64).tiny))
    neglog10_fdr_plot = np.clip(-np.log10(fdrs + 1e-18), 0.3, 12.0)

    results: dict[str, dict[str, float]] = {}
    for pi, (lig, rec) in enumerate(pairs):
        key = f"{lig}_{rec}"
        entry: dict[str, float] = {}
        for zi, zname in enumerate(zone_names):
            entry[f"{zname}_mean"] = float(means[zi, pi])
            entry[f"{zname}_pval"] = float(pvals[zi, pi])
            entry[f"{zname}_pval_adj"] = float(fdrs[zi, pi])
            entry[f"{zname}_neglog10_fdr_raw"] = float(neglog10_fdr_raw[zi, pi])
            entry[f"{zname}_neglog10_fdr_plot"] = float(neglog10_fdr_plot[zi, pi])
            # Backward-compatible alias for plot-clipped [-log10(FDR + 1e-18)] clipped to [0.3, 12.0]
            entry[f"{zname}_neglog10_fdr"] = float(neglog10_fdr_plot[zi, pi])
        entry["pval_adj"] = float(np.min(fdrs[:, pi]))
        results[key] = entry
    return results


def results_to_dataframe(
    results: Mapping[str, Mapping[str, float]],
    lr_pairs: Sequence[tuple[str, str]] | None = None,
    zone_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Convert enrichment results dictionary to a tidy DataFrame (one row per zone x L-R pair)."""
    if not results:
        return pd.DataFrame(
            columns=[
                "pair",
                "ligand",
                "receptor",
                "zone",
                "mean_log2",
                "pval",
                "pval_adj",
                "neglog10_fdr_raw",
                "neglog10_fdr_plot",
                "neglog10_fdr",
                "significant_fdr_0001",
            ]
        )

    if zone_names is None:
        first_entry = next(iter(results.values()))
        zone_names = [
            k[: -len("_mean")] for k in first_entry.keys() if k.endswith("_mean")
        ]

    pair_items = (
        [(f"{lig}_{rec}", lig, rec) for lig, rec in lr_pairs]
        if lr_pairs is not None
        else [(k, *k.split("_", 1)) for k in results.keys()]
    )

    rows = []
    for zname in zone_names:
        for key, lig, rec in pair_items:
            entry = results[key]
            q_val = float(entry[f"{zname}_pval_adj"])
            raw_nl = float(
                entry.get(
                    f"{zname}_neglog10_fdr_raw",
                    -np.log10(max(q_val, float(np.finfo(np.float64).tiny))),
                )
            )
            plot_nl = float(entry.get(f"{zname}_neglog10_fdr_plot", entry[f"{zname}_neglog10_fdr"]))
            rows.append(
                {
                    "pair": f"{lig} | {rec}",
                    "ligand": lig,
                    "receptor": rec,
                    "zone": zname,
                    "mean_log2": float(entry[f"{zname}_mean"]),
                    "pval": float(entry[f"{zname}_pval"]),
                    "pval_adj": q_val,
                    "neglog10_fdr_raw": raw_nl,
                    "neglog10_fdr_plot": plot_nl,
                    "neglog10_fdr": plot_nl,
                    "significant_fdr_0001": bool(q_val < 0.001),
                }
            )
    return pd.DataFrame(rows)


def _parse_domain_tokens(raw: str) -> list[int | str]:
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    parsed: list[int | str] = []
    for tok in tokens:
        try:
            parsed.append(int(tok))
        except ValueError:
            parsed.append(tok)
    return parsed


def _parse_lr_pairs(raw: str | None) -> list[tuple[str, str]]:
    if not raw:
        return list(DEFAULT_NPC_LR_PAIRS)
    pairs: list[tuple[str, str]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        sep = ":" if ":" in item else "|"
        if sep not in item:
            raise ValueError(f"L-R pair '{item}' must use 'LIGAND:RECEPTOR' or 'LIGAND|RECEPTOR' format.")
        lig, rec = [p.strip() for p in item.split(sep, 1)]
        pairs.append((lig, rec))
    return pairs


def _load_inputs(args: argparse.Namespace) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    in_path: Path = args.input
    if in_path.suffix == ".npz":
        bundle = np.load(in_path, allow_pickle=True)
        expr = bundle[args.expr_key]
        genes = [str(g) for g in bundle[args.genes_key]]
        ckey = args.coords_key
        if ckey not in bundle and ckey == "xy_full" and "spatial" in bundle:
            ckey = "spatial"
        coords = np.asarray(bundle[ckey], dtype=np.float64)
        domains = np.asarray(bundle[args.domain_key])
        return expr, genes, coords, domains

    import anndata as ad

    adata = ad.read_h5ad(in_path)
    expr = adata.layers[args.layer] if args.layer else adata.X
    genes = [str(g) for g in adata.var_names]
    ckey = args.coords_key
    if ckey not in adata.obsm and ckey == "xy_full" and "spatial" in adata.obsm:
        ckey = "spatial"
    coords = np.asarray(adata.obsm[ckey], dtype=np.float64)
    domains = np.asarray(adata.obs[args.domain_key])
    return expr, genes, coords, domains


def _parse_zone_specs(zone_args: Sequence[str] | None) -> dict[str, list[int | str]]:
    zones: dict[str, list[int | str]] = {}
    if not zone_args:
        return zones
    for spec in zone_args:
        if "=" not in spec:
            raise ValueError(f"Zone specification {spec!r} must use 'NAME=d1,d2,...' format.")
        name, dom_str = spec.split("=", 1)
        zname = name.strip()
        tokens = _parse_domain_tokens(dom_str)
        if not zname or not tokens:
            raise ValueError(f"Zone specification {spec!r} requires a non-empty name and domain list.")
        zones[zname] = tokens
    return zones


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute domain-defined interface ligand-receptor signaling enrichment with "
            "one-sided Mann-Whitney U tests and joint Benjamini-Hochberg FDR correction."
        )
    )
    parser.add_argument("--input", type=Path, required=True, help="Input .h5ad or .npz file.")
    parser.add_argument("--domain-key", default="spatune_domain", help="obs/npz key for domain labels.")
    parser.add_argument(
        "--coords-key",
        default="xy_full",
        help="obsm/npz key for float64 2D coordinates (default: 'xy_full', falling back to 'spatial').",
    )
    parser.add_argument("--layer", default=None, help="Optional AnnData layer name (default: adata.X).")
    parser.add_argument("--expr-key", default="marker_amp", help="npz expression matrix key.")
    parser.add_argument("--genes-key", default="marker_names", help="npz gene names key.")
    parser.add_argument(
        "--zone",
        action="append",
        default=None,
        metavar="NAME=DOMAINS",
        help="Repeatable generalized interface zone 'NAME=d1,d2,...' (e.g. --zone tls_to_t=3,0,5,11 --zone myeloid=7).",
    )
    parser.add_argument(
        "--tls-t-domains",
        default=None,
        help="Alias for '--zone tls_to_t=DOMAINS' (comma-separated domain IDs, e.g. '3,0,5,11').",
    )
    parser.add_argument(
        "--t-tumor-domains",
        default=None,
        help="Alias for '--zone t_to_tumor=DOMAINS' (comma-separated domain IDs, e.g. '7').",
    )
    parser.add_argument(
        "--background-domains",
        default=None,
        help="Comma-separated domain IDs defining background parenchyma (e.g. '1,2,9,10').",
    )
    parser.add_argument(
        "--radial-tls-domain",
        default=None,
        help="Optional fallback: TLS core domain ID for radial distance binning (coords must be in um).",
    )
    parser.add_argument(
        "--lr-pairs",
        default=None,
        help="Comma-separated L-R pairs as 'LIG:REC' (default: 8 Fig. 8g CellChatDB pairs).",
    )
    parser.add_argument("--k", type=int, default=6, help="Number of nearest spatial neighbors.")
    parser.add_argument("--output", type=Path, default=None, help="Optional output CSV path.")
    args = parser.parse_args()

    expr, genes, coords, domains = _load_inputs(args)
    lr_pairs = _parse_lr_pairs(args.lr_pairs)

    if args.radial_tls_domain is not None:
        tls_mask = _match_domain_labels(domains, _parse_domain_tokens(args.radial_tls_domain))
        res = compute_interface_lr_enrichment(
            expr,
            genes,
            coords,
            lr_pairs=lr_pairs,
            tls_core_mask=tls_mask,
            k=args.k,
            joint_fdr=True,
        )
    else:
        try:
            zone_domains = _parse_zone_specs(args.zone)
        except ValueError as exc:
            parser.error(str(exc))
        if args.tls_t_domains:
            zone_domains["tls_to_t"] = _parse_domain_tokens(args.tls_t_domains)
        if args.t_tumor_domains:
            zone_domains["t_to_tumor"] = _parse_domain_tokens(args.t_tumor_domains)
        if not zone_domains or not args.background_domains:
            parser.error(
                "Domain-defined mode requires at least one interface zone (--zone NAME=DOMAINS or "
                "--tls-t-domains / --t-tumor-domains) and --background-domains "
                "(or pass --radial-tls-domain for radial binning)."
            )
        res = compute_interface_lr_enrichment(
            expr,
            genes,
            coords,
            lr_pairs=lr_pairs,
            domains=domains,
            zone_domains=zone_domains,
            background_domains=_parse_domain_tokens(args.background_domains),
            k=args.k,
            joint_fdr=True,
        )

    df = results_to_dataframe(res, lr_pairs=lr_pairs)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)
    else:
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
