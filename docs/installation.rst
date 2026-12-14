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

   tests/test_spatune.py::test_spatial_transcriptomics_pipeline PASSED
   tests/test_spatune.py::test_spatial_proteomics_pipeline PASSED
   tests/test_spatune.py::test_nonrigid_cross_slice_alignment PASSED
