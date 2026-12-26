Welcome to SpaTune's documentation!
=====================================

**Frequency-adaptive dual-graph learning for multi-scale spatial omics**

**SpaTune** is a Python framework for resolving both macroscopic tissue architecture and fine-scale cellular microdomains across spatial transcriptomics and multiplexed spatial proteomics (10x Visium, Visium HD, STARmap PLUS, 10x Xenium, Slide-seqV2, Stereo-seq, seqFISH, and CODEX). It further supports boundary-preserving expression denoising, large-angle non-rigid cross-slice alignment, and 3D volumetric tissue modeling.

.. toctree::
   :maxdepth: 1
   :caption: Contents

   installation
   notebooks/01_spatial_domains
   notebooks/02_spatial_proteomics
   notebooks/03_enhancement_and_ablation
   notebooks/04_alignment_and_3d
   api

Framework Overview
------------------

.. image:: framework.png
   :alt: SpaTune framework overview
   :width: 100%
   :align: center

Key Capabilities
----------------

* **Dual-graph frequency-adaptive representation**: Combines a full spatial neighborhood graph with an expression-pruned boundary graph, modulating low-pass, high-pass, and identity spectral channels per cell.
* **Cross-modality compatibility**: Handles UMI-count spatial transcriptomics, targeted in situ imaging panels, and single-cell multiplexed spatial proteomics (CODEX) in a unified workflow.
* **Boundary-preserving expression denoising**: Reconstructs denoised expression matrices (``adata.layers["spatune_reconstructed"]``) without blurring sharp anatomical or immune-tumor interfaces.
* **Cross-slice alignment & 3D modeling**: Performs rotation-invariant rigid alignment followed by coarse-to-fine diffeomorphic non-rigid warping (``align_adata_slices`` / ``align_slices``), and natively models stacked 3D tissue volumes.

Links
-----

* **Source Code**: `GitHub Repository <https://github.com/wjhmath/SpaTune>`_
* **Issue Tracker**: `GitHub Issues <https://github.com/wjhmath/SpaTune/issues>`_
