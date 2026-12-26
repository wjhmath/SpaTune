"""Publication-grade spatial microdomain visualization utilities for SpaTune."""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Polygon
from scipy import sparse
from scipy.optimize import linear_sum_assignment

HEADER_BG = "#DEDEDE"
BORDER_COL = "#555555"

CRIMSON_CMAP = LinearSegmentedColormap.from_list(
    "spatune_crimson",
    ["#FFF5F0", "#FCBBA1", "#FB6A4A", "#CB181D", "#67000D"],
)


def add_publication_card(
    fig: plt.Figure,
    rect: list[float] | tuple[float, float, float, float],
    title: str,
    header_frac: float = 0.115,
    gap_frac: float = 0.020,
    title_size: float = 9.5,
    bold_title: bool = False,
    border_color: str = BORDER_COL,
    border_lw: float = 0.75,
) -> plt.Axes:
    """Create a framed sub-journal card with a light-grey header banner and crisp plot border."""
    x0, y0, w, h = rect
    plot_h = h * (1.0 - header_frac - gap_frac)
    ax = fig.add_axes([x0, y0, w, plot_h])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_color)
        sp.set_linewidth(border_lw)

    hdr_y = y0 + plot_h + h * gap_frac
    hdr_h = h * header_frac
    hdr_ax = fig.add_axes([x0, hdr_y, w, hdr_h])
    hdr_ax.set_xticks([])
    hdr_ax.set_yticks([])
    for sp in hdr_ax.spines.values():
        sp.set_visible(False)
    hdr_ax.set_facecolor(HEADER_BG)
    hdr_ax.text(
        0.5,
        0.48,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        fontweight=("bold" if bold_title else "normal"),
        color="#111111",
        transform=hdr_ax.transAxes,
    )
    return ax


def set_equal_bounds(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    box_aspect_hw: float = 1.0,
    pad_frac: float = 0.038,
    top_extra_frac: float = 0.06,
) -> None:
    """Fit spatial coordinates isotropically into a card without distortion."""
    xmin, xmax = float(np.min(x)), float(np.max(x))
    ymin, ymax = float(np.min(y)), float(np.max(y))
    dx = (xmax - xmin) * (1.0 + 2.0 * pad_frac)
    dy = (ymax - ymin) * (1.0 + 2.0 * pad_frac + top_extra_frac)
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax) + 0.5 * (ymax - ymin) * top_extra_frac
    if dy / max(dx, 1e-9) < box_aspect_hw:
        dy = dx * box_aspect_hw
    else:
        dx = dy / box_aspect_hw
    ax.set_xlim(cx - 0.5 * dx, cx + 0.5 * dx)
    ax.set_ylim(cy - 0.5 * dy, cy + 0.5 * dy)


def hungarian_palette_map(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    true_palette: dict[str, str],
    fallback: list[str] | None = None,
) -> dict[str, str]:
    """Match predicted domain IDs to reference anatomical colors via Hungarian IoU matching."""
    if fallback is None:
        fallback = ["#807DBA", "#8C6D62", "#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854", "#FFD92F"]
    y_t = np.asarray(y_true).astype(str)
    y_p = np.asarray(y_pred).astype(str)
    classes = [c for c in true_palette.keys() if np.any(y_t == c)]
    clusters = sorted(set(y_p), key=lambda z: int(z) if z.lstrip("-").isdigit() else z)
    iou = np.zeros((len(classes), len(clusters)), dtype=np.float64)
    for i, c in enumerate(classes):
        mc = y_t == c
        for j, k in enumerate(clusters):
            mk = y_p == k
            iou[i, j] = np.sum(mc & mk) / max(1, np.sum(mc | mk))
    ri, ci = linear_sum_assignment(-iou)
    cmap: dict[str, str] = {}
    used = set()
    for r, c in zip(ri, ci):
        col = true_palette[classes[r]]
        cmap[clusters[c]] = col
        used.add(col)
    fi = 0
    for k in clusters:
        if k not in cmap:
            while fi < len(fallback) and fallback[fi] in used:
                fi += 1
            cmap[k] = fallback[fi % len(fallback)]
            fi += 1
    return cmap


def best_microdomain_match(y_true: np.ndarray, y_pred: np.ndarray, target: str) -> tuple[str, float, float]:
    """Return (best_cluster_id, F1, precision) for a target anatomical microdomain."""
    mc = np.asarray(y_true).astype(str) == str(target)
    yp = np.asarray(y_pred).astype(str)
    best_k, best_f1, best_prec = "", -1.0, 0.0
    for k in sorted(set(yp)):
        mk = yp == k
        tp = int(np.sum(mc & mk))
        f1 = (2.0 * tp) / max(1, int(mc.sum()) + int(mk.sum()))
        if f1 > best_f1:
            best_f1 = f1
            best_k = k
            best_prec = tp / max(1, int(mk.sum()))
    return best_k, float(best_f1), float(best_prec)


def add_corner_badge(ax: plt.Axes, text: str, color: str = "#111111", bold: bool = True, fontsize: float = 8.2) -> None:
    """Draw a crisp white-halo corner metric badge inside a spatial card."""
    tb = ax.text(
        0.035,
        0.962,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=fontsize,
        fontweight=("bold" if bold else "normal"),
        color=color,
        zorder=8,
    )
    tb.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])


def plot_crimson_dotplot(
    ax: plt.Axes,
    expr_matrix: np.ndarray,
    feature_names: list[str],
    domain_labels: np.ndarray,
    selected_features: list[str],
    domain_order: list[str] | None = None,
    domain_display: dict[str, str] | None = None,
    title: str = "Marker Signature Dotplot",
) -> ScalarMappable:
    """Render a publication-style crimson bubble staircase dotplot across spatial domains."""
    dom_str = np.asarray(domain_labels).astype(str)
    if domain_order is None:
        domain_order = sorted(set(dom_str), key=lambda z: int(z) if z.lstrip("-").isdigit() else z)
    feats = [f for f in selected_features if f in feature_names]
    f_idx = [feature_names.index(f) for f in feats]
    if sparse.issparse(expr_matrix):
        sub = expr_matrix.tocsc()[:, f_idx].toarray().astype(np.float64, copy=False)
    else:
        sub = np.asarray(expr_matrix)[:, f_idx].astype(np.float64, copy=False)

    n_d, n_f = len(domain_order), len(feats)
    means = np.zeros((n_d, n_f), dtype=np.float64)
    fracs = np.zeros((n_d, n_f), dtype=np.float64)
    thresh = np.median(sub, axis=0)

    for i, d in enumerate(domain_order):
        m = dom_str == d
        if np.any(m):
            means[i] = sub[m].mean(axis=0)
            fracs[i] = (sub[m] > thresh[None, :]).mean(axis=0)

    z_means = (means - means.mean(axis=0, keepdims=True)) / (means.std(axis=0, keepdims=True) + 1e-8)
    norm = Normalize(vmin=-1.2, vmax=2.0)

    gx, gy = np.meshgrid(np.arange(n_f), np.arange(n_d))
    sizes = 18.0 + 145.0 * np.clip(fracs, 0.05, 1.0)
    ax.scatter(
        gx.ravel(),
        gy.ravel(),
        s=sizes.ravel(),
        c=CRIMSON_CMAP(norm(np.clip(z_means.ravel(), -1.2, 2.0))),
        edgecolors="#552222",
        linewidths=0.45,
        zorder=3,
    )
    ax.set_xlim(-0.6, n_f - 0.4)
    ax.set_ylim(n_d - 0.4, -0.6)
    ax.set_xticks(range(n_f))
    ax.set_xticklabels(feats, rotation=38, ha="right", fontsize=8.5, style="italic")
    ax.set_yticks(range(n_d))
    ylabs = [domain_display.get(d, f"D{d}") if domain_display else f"D{d}" for d in domain_order]
    ax.set_yticklabels(ylabs, fontsize=8.5)
    ax.grid(True, linestyle=":", linewidth=0.45, color="#DDDDDD", zorder=0)
    ax.set_title(title, fontsize=10.0, fontweight="bold", pad=6)
    for sp in ax.spines.values():
        sp.set_edgecolor(BORDER_COL)
        sp.set_linewidth(0.75)
    return ScalarMappable(norm=norm, cmap=CRIMSON_CMAP)


def white_balance_he(im_arr: np.ndarray) -> np.ndarray:
    """Convert grey glass slide background to crisp brightfield white while preserving H&E staining."""
    im_f = im_arr[:, :, :3].astype(np.float32)
    bg_corners = np.concatenate(
        [im_f[:100, :100].reshape(-1, 3), im_f[-100:, -100:].reshape(-1, 3)],
        axis=0,
    )
    bg_med = np.median(bg_corners, axis=0)
    wb = np.clip(im_f / np.maximum(bg_med, 130.0) * 248.0, 0, 255)
    lum = wb.mean(axis=2)
    chroma = wb[:, :, 0] - wb[:, :, 1]
    wb[(lum > 218.0) & (chroma < 20.0)] = 255.0
    return wb.astype(np.uint8)


def draw_two_plane_3d_slab(
    ax: plt.Axes,
    xy1: np.ndarray,
    col1,
    xy2: np.ndarray,
    col2,
    s_pt: float = 0.65,
) -> None:
    """Draw tilted 3D parallelogram stack slabs for cross-slice alignment visualization."""
    all_x = np.concatenate([xy1[:, 0], xy2[:, 0]])
    all_y = np.concatenate([xy1[:, 1], xy2[:, 1]])
    xmin, xmax = float(all_x.min()), float(all_x.max())
    ymin, ymax = float(all_y.min()), float(all_y.max())
    span_x = max(xmax - xmin, 1e-6)
    span_y = max(ymax - ymin, 1e-6)

    def norm_iso(xy, z_off):
        nx = (xy[:, 0] - xmin) / span_x
        ny = (xy[:, 1] - ymin) / span_y
        return nx + 0.36 * ny, 0.38 * ny + z_off

    def slab_corners(z_off):
        c01 = np.array([[-0.03, -0.03], [1.03, -0.03], [1.03, 1.03], [-0.03, 1.03]])
        return np.column_stack([c01[:, 0] + 0.36 * c01[:, 1], 0.38 * c01[:, 1] + z_off])

    z1, z2 = 0.0, 0.46
    c_bot, c_top = slab_corners(z1), slab_corners(z2)
    for k_c in range(4):
        ax.plot([c_bot[k_c, 0], c_top[k_c, 0]], [c_bot[k_c, 1], c_top[k_c, 1]], color="#B8BFC6", linestyle=":", lw=0.7, zorder=1)

    ax.add_patch(Polygon(c_bot, closed=True, facecolor="#F9FAFB", edgecolor="#666666", lw=0.7, alpha=0.94, zorder=2))
    u1, v1 = norm_iso(xy1, z1)
    ax.scatter(u1, v1, c=col1, s=s_pt, linewidths=0, alpha=0.85, zorder=3, rasterized=True)

    ax.add_patch(Polygon(c_top, closed=True, facecolor="#FFFFFF", edgecolor="#444444", lw=0.75, alpha=0.80, zorder=4))
    u2, v2 = norm_iso(xy2, z2)
    ax.scatter(u2, v2, c=col2, s=s_pt, linewidths=0, alpha=0.88, zorder=5, rasterized=True)

    ax.text(-0.06, z1 + 0.05, "S1", fontsize=8.0, fontweight="bold", color="#1D6FB8", ha="right", va="center")
    ax.text(-0.06, z2 + 0.05, "S2", fontsize=8.0, fontweight="bold", color="#C81D4E", ha="right", va="center")
    ax.set_xlim(-0.22, 1.46)
    ax.set_ylim(-0.08, 0.94)
    ax.axis("off")


def draw_isometric_3d_floor_organ(
    ax: plt.Axes,
    xyz: np.ndarray,
    fg_mask: np.ndarray,
    organ_color: str,
    title: str = "",
    subtitle: str = "",
    highlight_subtitle: bool = False,
    elev_deg: float = 36.0,
    azim_deg: float = -48.0,
    z_scale: float = 1.48,
) -> None:
    """Render an isometric 3D diamond-floor volumetric organ sculpture (Manuscript Fig. 10h style)."""
    xmin, xmax = float(xyz[:, 0].min()) - 2.2, float(xyz[:, 0].max()) + 2.2
    ymin, ymax = float(xyz[:, 1].min()) - 2.2, float(xyz[:, 1].max()) + 2.2
    zmin = float(xyz[:, 2].min()) - 0.6
    zmax = float(xyz[:, 2].max()) + 0.4
    cx0 = 0.5 * (xyz[:, 0].min() + xyz[:, 0].max())
    cy0 = 0.5 * (xyz[:, 1].min() + xyz[:, 1].max())
    z0 = float(xyz[:, 2].min())
    az, el = np.radians(azim_deg), np.radians(elev_deg)

    def proj(pts3):
        p = np.asarray(pts3, dtype=np.float64)
        xc = p[:, 0] - cx0
        yc = p[:, 1] - cy0
        zc = (p[:, 2] - z0) * z_scale
        xr = xc * np.cos(az) - yc * np.sin(az)
        yr = xc * np.sin(az) + yc * np.cos(az)
        u = xr
        v = yr * np.sin(el) + zc * np.cos(el)
        depth = yr * np.cos(el) - zc * np.sin(el)
        return u, v, depth

    fl = [[xmin, ymin, zmin], [xmax, ymin, zmin], [xmax, ymax, zmin], [xmin, ymax, zmin]]
    fu, fv, _ = proj(fl)
    ax.add_patch(Polygon(np.column_stack([fu, fv]), closed=True, facecolor="#F2F4F7", edgecolor="#9AA3AE", lw=0.7, zorder=0))
    for gx in np.linspace(xmin, xmax, 7):
        gu, gv, _ = proj([[gx, ymin, zmin], [gx, ymax, zmin]])
        ax.plot(gu, gv, color="#D5DCE4", lw=0.45, zorder=1)
    for gy in np.linspace(ymin, ymax, 7):
        gu, gv, _ = proj([[xmin, gy, zmin], [xmax, gy, zmin]])
        ax.plot(gu, gv, color="#D5DCE4", lw=0.45, zorder=1)
    bu, bv, _ = proj([[xmin, ymax, zmin], [xmin, ymax, zmax]])
    ax.plot(bu, bv, color="#C2CAD4", linestyle=":", lw=0.6, zorder=1)

    u_all, v_all, d_all = proj(xyz)
    bg = ~fg_mask
    ax.scatter(u_all[bg], v_all[bg], s=1.2, c="#DCE1E7", alpha=0.22, linewidths=0, zorder=2, rasterized=True)

    if np.any(fg_mask):
        uf, vf, df = u_all[fg_mask], v_all[fg_mask], d_all[fg_mask]
        order = np.argsort(df)
        d_norm = (df[order] - df.min()) / max(float(df.max() - df.min()), 1e-6)
        base_rgb = np.array(mcolors.to_rgb(organ_color), dtype=np.float64)
        shaded = np.clip(base_rgb[None, :] * (0.72 + 0.34 * d_norm)[:, None], 0.0, 1.0)
        ax.scatter(uf[order], vf[order], s=5.5, c=shaded, linewidths=0, alpha=0.95, zorder=4, rasterized=True)

    if title:
        ax.set_title(title, fontsize=9.5, fontweight="bold", color=organ_color, pad=3)
    if subtitle:
        ax.text(
            0.5,
            -0.04,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight=("bold" if highlight_subtitle else "normal"),
            color=("#C81D4E" if highlight_subtitle else "#444444"),
        )
    ax.set_aspect("equal")
    ax.axis("off")


# Backward-compatible concise wrappers (accept either AnnData or raw coordinate/value arrays)
def plot_domains(
    adata_or_coords,
    domain_key="spatune_domain",
    spatial_key="spatial",
    ax=None,
    title="SpaTune Domains",
    s=10.0,
):
    if hasattr(adata_or_coords, "obsm") and hasattr(adata_or_coords, "obs"):
        coords = np.asarray(adata_or_coords.obsm[spatial_key])
        labels = adata_or_coords.obs[domain_key].astype(str).to_numpy()
    else:
        coords = np.asarray(adata_or_coords)
        labels = np.asarray(domain_key).astype(str)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    palette = plt.cm.tab20(np.linspace(0, 1, max(len(np.unique(labels)), 1)))
    for i, lab in enumerate(sorted(np.unique(labels))):
        m = labels == lab
        ax.scatter(coords[m, 0], coords[m, 1], s=s, color=palette[i % len(palette)], label=lab, linewidths=0)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def plot_frequency_weights(
    adata_or_coords,
    weight_key="X_spatune_gates",
    spatial_key="spatial",
    s=10.0,
):
    if hasattr(adata_or_coords, "obsm"):
        coords = np.asarray(adata_or_coords.obsm[spatial_key])
        eff_key = weight_key
        if eff_key not in adata_or_coords.obsm and "spatune_freq_weights" in adata_or_coords.obsm:
            eff_key = "spatune_freq_weights"
        w = np.asarray(adata_or_coords.obsm[eff_key])
    else:
        coords = np.asarray(adata_or_coords)
        w = np.asarray(weight_key)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for j, (ttl, cm) in enumerate([("Low-pass Gate", "viridis"), ("High-pass Gate", "magma"), ("Identity Gate", "cividis")]):
        im = axes[j].scatter(coords[:, 0], coords[:, 1], s=s, c=w[:, j], cmap=cm, linewidths=0)
        axes[j].set_title(ttl)
        axes[j].set_aspect("equal")
        axes[j].axis("off")
        plt.colorbar(im, ax=axes[j], fraction=0.045, pad=0.02)
    plt.tight_layout()
    return fig


def plot_alignment(coords_fixed, coords_moving, ax=None, title="Cross-Slice Alignment", s=6.0):
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(coords_fixed[:, 0], coords_fixed[:, 1], s=s, c="#C81D4E", alpha=0.5, label="Fixed", linewidths=0)
    ax.scatter(coords_moving[:, 0], coords_moving[:, 1], s=s, c="#1D6FB8", alpha=0.5, label="Aligned", linewidths=0)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax
