"""Sphinx configuration for SpaTune documentation."""

import shutil
from pathlib import Path

project = "SpaTune"
author = "SpaTune Authors"
copyright = "2026, SpaTune Authors"
version = "1.0.4"
release = "1.0.4"

extensions = [
    "myst_nb",
    "sphinx.ext.mathjax",
]

# Use pre-executed notebook outputs (including embedded publication figures)
nb_execution_mode = "off"
myst_enable_extensions = [
    "dollarmath",
    "amsmath",
]

templates_path = []
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_rtd_theme"
html_theme_options = {
    "navigation_depth": 3,
    "collapse_navigation": False,
    "titles_only": False,
}

html_context = {
    "display_github": True,
    "github_user": "wjhmath",
    "github_repo": "SpaTune",
    "github_version": "main",
    "conf_py_path": "/docs/",
}

# Sync tutorials/*.ipynb into docs/notebooks/ at build time so there is a single source of truth
_DOCS_DIR = Path(__file__).resolve().parent
_TUTORIALS_DIR = _DOCS_DIR.parent / "tutorials"
_NB_DIR = _DOCS_DIR / "notebooks"
_NB_DIR.mkdir(exist_ok=True)
for _nb in sorted(_TUTORIALS_DIR.glob("*.ipynb")):
    shutil.copy2(_nb, _NB_DIR / _nb.name)
