Installation
============

Environment Requirements
------------------------

* Python >= 3.9 (3.10 recommended)
* PyTorch >= 2.0 (CUDA GPU recommended for large-scale >50k-cell atlases; CPU is also supported)
* Scanpy, AnnData, NumPy, SciPy, scikit-learn

Install from GitHub
-------------------

Create a clean Conda environment and install **SpaTune** in editable or standard mode:

.. code-block:: bash

   conda create -n spatune python=3.10 -y
   conda activate spatune

   git clone https://github.com/wjhmath/SpaTune.git
   cd SpaTune
   pip install -r requirements.txt
   pip install -e .

Lockfiles
---------

* **Modern public installation lockfile** (Python 3.10+, PyTorch >= 2.0): ``requirements-modern-lock.txt`` (also mirrored at ``requirements-lock.txt``).
* **Archived HPC benchmark snapshot** (``gnode11``: NVIDIA RTX A6000, CUDA 11.7, Python 3.10.8, PyTorch 1.13.1+cu117, R 4.2.2, mclust 6.1): ``requirements-hpc-gnode11.txt``.

Verify Installation
-------------------

Run the built-in test suite to verify that core spatial domain identification, spatial proteomics mode, and non-rigid cross-slice alignment work properly:

.. code-block:: bash

   pytest tests/test_spatune.py -v

Expected output:

.. code-block:: text

   tests/test_spatune.py::test_import_does_not_silence_warnings PASSED
   tests/test_spatune.py::test_2d_train_cluster_and_metrics PASSED
   tests/test_spatune.py::test_symmetric_laplacian_psd_and_row_permutation_equivariance PASSED
   tests/test_spatune.py::test_zero_variance_genes_large_n_and_proteomics_no_nans PASSED
   tests/test_spatune.py::test_sparse_inputs_across_public_utilities PASSED
   tests/test_spatune.py::test_sparse_engine_prenormalized_hvg_gates_and_chunked_reconstruction PASSED
   tests/test_spatune.py::test_genuine_neural_frequency_ablations_spectral_and_sparse PASSED
   tests/test_spatune.py::test_within_section_2d_vs_3d_modes_and_small_n_spotnet PASSED
   tests/test_spatune.py::test_nonrigid_alignment_crossatt_grad_and_cli PASSED
   tests/test_spatune.py::test_readout_edge_cases_community_methods_and_plotting PASSED
   tests/test_spatune.py::test_v101_regression_fixes PASSED
