"""SpaTune: Adaptive frequency-tuned graph learning for spatial omics."""

import torch as _torch

if not hasattr(_torch.jit, "script") and hasattr(getattr(_torch.jit, "_script", None), "script"):
    _torch.jit.script = _torch.jit._script.script

from .spatune import SpaTune
from .preprocess import preprocess_transcriptomics, preprocess_proteomics
from .graph import (
    build_spatial_graph,
    build_boundary_pruned_graph,
    build_gene_coexpression_network,
    build_3d_spatial_graphs,
)
from .spectral import compute_graph_fourier_modes, apply_lowpass_gft
from .sparse_model import (
    SparseSpaTuneNet,
    build_dual_spatial_graphs,
    train_sparse_spatune,
)
from .refinement import (
    combine_representations,
    cluster_domains,
    refine_labels,
)
from .alignment import align_adata_slices, align_slices
from .metrics import (
    DEFAULT_EXCLUDED_LABELS,
    best_cluster_f1,
    build_eval_mask,
    count_hungarian_f1,
    evaluate_alignment,
    evaluate_clustering,
    evaluate_microdomain_segmentation,
    f1_hungarian_f1,
    geometric_nmi,
    iou_hungarian_f1,
    marker_guided_domain_union_f1,
    organ_f1_table,
    parse_bool_mask,
)
from .plot import plot_domains, plot_frequency_weights, plot_alignment

__version__ = "1.0.4"

__all__ = [
    "SpaTune",
    "preprocess_transcriptomics",
    "preprocess_proteomics",
    "build_spatial_graph",
    "build_boundary_pruned_graph",
    "build_gene_coexpression_network",
    "build_3d_spatial_graphs",
    "compute_graph_fourier_modes",
    "apply_lowpass_gft",
    "SparseSpaTuneNet",
    "build_dual_spatial_graphs",
    "train_sparse_spatune",
    "combine_representations",
    "cluster_domains",
    "refine_labels",
    "align_slices",
    "align_adata_slices",
    "DEFAULT_EXCLUDED_LABELS",
    "build_eval_mask",
    "parse_bool_mask",
    "evaluate_clustering",
    "geometric_nmi",
    "best_cluster_f1",
    "iou_hungarian_f1",
    "count_hungarian_f1",
    "f1_hungarian_f1",
    "marker_guided_domain_union_f1",
    "organ_f1_table",
    "evaluate_microdomain_segmentation",
    "evaluate_alignment",
    "plot_domains",
    "plot_frequency_weights",
    "plot_alignment",
]
