# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""semkernels: kernel methods for semantic text analysis.

One library for the three kernel families of N.V. Chandran, V.S. Anoop and
S. Asharaf:

* Topic String Kernels (TopicStriKer, Results in Engineering 2023):
  :class:`TopicStringKernel`
* Semantic Text Kernels (Eng. Appl. of AI 2026): :class:`SemanticTextKernel`
* Topic-Weighted Kernels: :class:`TopicWeightedKernel`

all presets of one framework, :class:`TextKernel` (an sklearn transformer
with ``fit`` / ``transform`` = K(new, train)), configurable per dataset with
JSON/YAML configs (:mod:`semkernels.config`) and tunable by cross-validated
search (:mod:`semkernels.tuning`),

built on shared pieces: string kernels and similarity coefficients
(:mod:`semkernels.kernels`), LDA and topic sequences
(:mod:`semkernels.topics`), pre-processing (:mod:`semkernels.preprocess`),
embeddings (:mod:`semkernels.embeddings`), classifiers
(:mod:`semkernels.classify`) and kernel combination (:mod:`semkernels.mkl`).
"""
__version__ = "0.2.0"

from .framework import (
    METHODS,
    SemanticTextKernel,
    TextKernel,
    TopicStringKernel,
    TopicWeightedKernel,
    make_kernel,
)
from .kernels import (
    KERNELS,
    compute_kernel,
    cosine_cross,
    cosine_gram,
    cross_kernel,
    linear_gram,
    normalize_gram,
)
from .preprocess import Preprocessor, preprocess

__all__ = ["__version__", "TextKernel", "TopicStringKernel", "SemanticTextKernel",
           "TopicWeightedKernel", "make_kernel", "METHODS", "KERNELS", "compute_kernel",
           "cross_kernel", "cosine_gram", "cosine_cross", "linear_gram", "normalize_gram",
           "Preprocessor", "preprocess", "load_config", "build_pipeline", "evaluate", "tune"]


def __getattr__(name):  # lazy: config / tuning helpers
    if name in ("load_config", "build_pipeline", "evaluate", "tune", "list_configs",
                "save_config", "build_kernel"):
        from . import config, tuning
        return getattr(config, name, None) or getattr(tuning, name)
    raise AttributeError(name)
