# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Sphinx configuration for the semkernels documentation."""
import os
import sys
from importlib.metadata import version as _version

sys.path.insert(0, os.path.abspath(".."))

project = "semkernels"
author = "Nikhil V. Chandran, V. S. Anoop and S. Asharaf"
copyright = "2023-2026, " + author
release = _version("semkernels")
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "myst_parser",
]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]
myst_heading_anchors = 3

autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": True}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
# Heavy optional dependencies are not needed to build the API reference.
autodoc_mock_imports = ["torch", "transformers", "gensim", "yaml"]
autosummary_generate = True
napoleon_numpy_docstring = True
napoleon_google_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
}

html_theme = "furo"
html_title = f"semkernels {release}"
exclude_patterns = ["_build"]
# The project's docstrings use a compact parameter-table style; do not fail on
# docutils formatting nits inside them.
suppress_warnings = ["docutils"]


def _skip_sklearn_generated(app, what, name, obj, skip, options):
    # scikit-learn adds set_*_request methods for metadata routing; they are
    # not part of this library's API.
    if name.startswith("set_") and name.endswith("_request"):
        return True
    return None


def setup(app):
    app.connect("autodoc-skip-member", _skip_sklearn_generated)
