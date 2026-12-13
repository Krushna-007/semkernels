# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Set-similarity coefficients on token sets (Harry ``sim_coefficient`` with
binary matching), from the Semantic Text Kernels paper.

With X, Y the token sets of two documents, a = |X & Y|, b = |X - Y|,
c = |Y - X|, and value 1 whenever b = c = 0:

  OC  Otsuka            a / sqrt((a+b)(a+c))
  SC  Simpson           a / min(a+b, a+c)
  JC  Jaccard           a / (a+b+c)
  BBC Braun-Blanquet    a / max(a+b, a+c)
  SDC Soerensen-Dice    2a / (2a+b+c)
  SSC Sokal-Sneath      a / (a + 2(b+c))
  SKC 2nd Kulczynski    (a/(a+b) + a/(a+c)) / 2

Undefined values (0/0 when exactly one document is empty) are set to 0.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .base import linear_gram
from .explicit import word_features

COEFFICIENTS = {"OC": 0, "SC": 1, "JC": 2, "BBC": 3, "SDC": 4, "SSC": 5, "SKC": 6}
COEFFICIENT_NAMES = {
    "OC": "Otsuka Coefficient", "SC": "Simpson Coefficient", "JC": "Jaccard Coefficient",
    "BBC": "Braun-Blanquet Coefficient", "SDC": "Soerensen-Dice Coefficient",
    "SSC": "Sokal-Sneath Coefficient", "SKC": "Second Kulczynski Coefficient",
}


@njit(parallel=True, cache=True)
def _coefficient(A, sizes_r, sizes_c, code, out):
    n, m = A.shape
    for i in prange(n):
        si = sizes_r[i]
        for j in range(m):
            a = np.float64(A[i, j])
            b = si - a
            c = sizes_c[j] - a
            if b == 0 and c == 0:
                out[i, j] = 1.0
                continue
            if code == 0:      # Otsuka
                v = a / np.sqrt((a + b) * (a + c)) if (a + b) * (a + c) > 0 else 0.0
            elif code == 1:    # Simpson
                v = a / min(a + b, a + c) if min(a + b, a + c) > 0 else 0.0
            elif code == 2:    # Jaccard
                v = a / (a + b + c)
            elif code == 3:    # Braun-Blanquet
                v = a / max(a + b, a + c)
            elif code == 4:    # Soerensen-Dice
                v = 2 * a / (2 * a + b + c)
            elif code == 5:    # Sokal-Sneath
                v = a / (a + 2 * (b + c))
            else:              # second Kulczynski
                v = 0.0
                if a + b > 0:
                    v += 0.5 * a / (a + b)
                if a + c > 0:
                    v += 0.5 * a / (a + c)
            out[i, j] = v


def intersection_counts(docs):
    """(A, sizes): A[i, j] = |set(d_i) & set(d_j)|, sizes[i] = |set(d_i)|."""
    B = word_features(docs, weighting="binary")
    sizes = np.asarray(B.sum(axis=1)).ravel().astype(np.float64)
    return linear_gram(B), sizes


def check_coefficient_params(normalize=True, granularity="token") -> None:
    """Coefficients work on word sets and already have a unit diagonal, so
    ``normalize`` changes nothing and only ``granularity="token"`` exists.
    Both are accepted so the same ``kernel_params`` can be used with every
    kernel."""
    if granularity != "token":
        raise ValueError(f"similarity coefficients work on word sets; granularity must be "
                         f"'token', got {granularity!r}")


def coefficient_gram(docs, coefficient: str = "JC", counts=None, normalize: bool = True,
                     granularity: str = "token") -> np.ndarray:
    """Gram matrix of one similarity coefficient.  ``counts`` may pass a
    precomputed :func:`intersection_counts` result to share it between
    several coefficients.  ``normalize`` and ``granularity`` are accepted for
    a uniform interface (see :func:`check_coefficient_params`)."""
    check_coefficient_params(normalize, granularity)
    coefficient = coefficient.upper()
    if coefficient not in COEFFICIENTS:
        raise KeyError(f"unknown coefficient {coefficient!r}; choose from {sorted(COEFFICIENTS)}")
    A, sizes = intersection_counts(docs) if counts is None else counts
    out = np.empty(A.shape, dtype=np.float64)
    _coefficient(A, sizes, sizes, COEFFICIENTS[coefficient], out)
    return out
