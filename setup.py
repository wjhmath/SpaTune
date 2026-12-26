from setuptools import find_packages, setup

setup(
    name="SpaTune",
    version="1.0.1",
    description="Adaptive frequency-tuned graph learning for fine-scale spatial omics microdomains",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    license="MIT",
    packages=find_packages(include=["SpaTune", "SpaTune.*"]),
    python_requires=">=3.9",
    install_requires=[
        "anndata>=0.9",
        "kneed>=0.8",
        "matplotlib>=3.6",
        "networkx>=2.8",
        "numpy>=1.22",
        "pandas>=1.5",
        "python-igraph>=0.10",
        "scanpy>=1.10",
        "scikit-learn>=1.2",
        "scikit-misc>=0.3",
        "scipy>=1.10",
        "statsmodels>=0.13",
        "torch>=2.0",
        "torch-geometric>=2.3",
        "umap-learn>=0.5",
    ],
    extras_require={
        "louvain": [
            "louvain>=0.8",
        ],
        "svg": [
            "kneed>=0.8",
        ],
        "analysis": [
            "gseapy>=1.0",
            "hotspotsc>=1.1",
            "kneed>=0.8",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
    ],
)
