API & CLI Quick Reference
=========================

Python API
----------

Core Model (``SpaTune``)
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import scanpy as sc
   from SpaTune import SpaTune

   adata = sc.read_h5ad("data/STARmap_PLUS_OB_well1_5.h5ad")
   model = SpaTune(
       adata,
       modality="transcriptomics",  # or "proteomics" for CODEX
       epochs=600,
       seed=0,
   )
   adata = model.train(verbose=True)
   adata = model.cluster(adata, n_clusters=8, refine=True)

Key outputs written to ``adata``:

* ``adata.obs["spatune_domain"]``: Final microdomain-preserving refined spatial domain labels.
* ``adata.obsm["X_spatune"]``: Learned frequency-adaptive latent embeddings.
* ``adata.obsm["X_spatune_joint"]``: Fused latent + expression representation used for clustering.
* ``adata.obsm["X_spatune_gates"]``: Per-cell adaptive channel gates ``[alpha_low, alpha_high, alpha_id]`` (also aliased at ``adata.obsm["spatune_freq_weights"]``).
* ``adata.layers["spatune_reconstructed"]``: Boundary-preserving denoised expression matrix (dense ``float32`` or chunked ``scipy.sparse.csr_matrix`` on ``>60M``-entry atlases).

Cross-Slice Alignment (``align_adata_slices`` / ``align_slices``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from SpaTune import align_adata_slices

   rigid_xy, warped_xy, info = align_adata_slices(
       adata_moving,
       adata_target,
       epochs=600,
       holdout_fraction=0.25,
       allow_reflection=True,
       nonrigid=True,
   )

Evaluation Protocols & Post-Hoc Masks (``SpaTune.metrics``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All five evaluation protocols from Methods 4.11 plus standardized post-hoc evaluation masks are exported directly from ``SpaTune`` and ``SpaTune.metrics``:

* ``DEFAULT_EXCLUDED_LABELS`` & ``build_eval_mask(labels, exclude_labels=DEFAULT_EXCLUDED_LABELS)``
* ``best_cluster_f1`` (many-to-one best-cluster F1)
* ``iou_hungarian_f1`` (1-to-1 IoU-Hungarian)
* ``count_hungarian_f1`` (1-to-1 Count-Hungarian)
* ``f1_hungarian_f1`` (1-to-1 F1-Hungarian)
* ``marker_guided_domain_union_f1(pred_labels, target_mask, score_values, threshold=None, top_k=None)`` (reference-free marker-guided domain selection or multi-domain union)

Command-Line Interface
----------------------

Spatial Domain & Microdomain Identification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   python run_spatune.py \
       --input data/STARmap_PLUS_OB_well1_5.h5ad \
       --n-clusters 8 \
       --output results/OB_spatune.h5ad

Cross-Slice Non-Rigid Alignment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   python run_spatune_alignment.py \
       --moving data/STARmap_Hippocampus_S1.h5ad \
       --target data/STARmap_Hippocampus_S2.h5ad \
       --output results/S1_aligned.h5ad
