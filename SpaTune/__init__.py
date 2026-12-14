"""SpaTune: Adaptive frequency-tuned graph learning for spatial omics."""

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
    DualStageSpaTuneNet,
    SparseSpaTuneNet,
    amplify_markers_spatune,
    build_dual_spatial_graphs,
    build_precluster_dual_graphs,
    train_fast_dual_spatune,
    train_sparse_spatune,
)
from .refinement import (
    combine_representations,
    cluster_domains,
    refine_labels,
)
from .alignment import align_adata_slices, align_slices
from .metrics import (
    evaluate_clustering,
    evaluate_microdomain_segmentation,
    evaluate_alignment,
)
from .plot import plot_domains, plot_frequency_weights, plot_alignment

__version__ = "1.0.0"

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
    "DualStageSpaTuneNet",
    "build_dual_spatial_graphs",
    "build_precluster_dual_graphs",
    "train_sparse_spatune",
    "train_fast_dual_spatune",
    "amplify_markers_spatune",
    "combine_representations",
    "cluster_domains",
    "refine_labels",
    "align_slices",
    "align_adata_slices",
    "evaluate_clustering",
    "evaluate_microdomain_segmentation",
    "evaluate_alignment",
    "plot_domains",
    "plot_frequency_weights",
    "plot_alignment",
]
