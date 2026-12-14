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

Verify Installation
-------------------

Run the built-in test suite to verify that core spatial domain identification, spatial proteomics mode, and non-rigid cross-slice alignment work properly:

.. code-block:: bash

   pytest tests/test_spatune.py -v

Expected output:

.. code-block:: text

   tests/test_spatune.py::test_2d_train_cluster_and_metrics PASSED
   tests/test_spatune.py::test_proteomics_and_3d_mode PASSED
   tests/test_spatune.py::test_cross_slice_alignment PASSED
   tests/test_spatune.py::test_sparse_large_scale_engine PASSED
   tests/test_spatune.py::test_fast_dual_and_marker_amplification PASSED
   tests/test_spatune.py::test_auto_cluster_count_and_plotting PASSED
