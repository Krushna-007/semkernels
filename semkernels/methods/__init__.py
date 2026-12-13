# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""The three methods of the research as presets of :class:`semkernels.TextKernel`:
Topic String Kernels (TopicStriKer), Semantic Text Kernels (STK) and
Topic-Weighted Kernels (TWK), plus the explicit TWK feature-map functions."""
from ..framework import (
                         METHODS,
                         SemanticTextKernel,
                         TextKernel,
                         TopicStringKernel,
                         TopicWeightedKernel,
                         make_kernel,
)
from .topic_weighted import topic_feature_map, twk_cross, twk_features, twk_kernel, twk_kernel_reference

__all__ = ["TextKernel", "TopicStringKernel", "SemanticTextKernel", "TopicWeightedKernel",
           "make_kernel", "METHODS", "topic_feature_map", "twk_features", "twk_kernel",
           "twk_cross", "twk_kernel_reference"]
