# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Topic weights of the Topic-Weighted Kernels (TWK, Algorithm 1, lines 2-25).

* ``C_topic[t] = sum_{w in S_topic[t]} P(w|t)`` over the top-``topn`` words of
  topic t -> :func:`topic_contributions`
* ``w_t = C_topic[t]`` if ``C_topic[t] > 0`` else 1  -> :func:`topic_weights`
* ``FilterTopics(T_doc[d], tau)`` keeps topics with proportion >= tau
  -> :func:`filter_topics`
"""
from __future__ import annotations

import numpy as np


def topic_contributions(lda, topn: int = 10) -> np.ndarray:
    """``C_topic``: total probability mass of the ``topn`` most probable words
    of every topic of a fitted LDA model (any backend)."""
    phi = np.asarray(lda.topic_word_, dtype=np.float64)
    top = -np.sort(-phi, axis=1)[:, :topn]
    return top.sum(axis=1)


def topic_weights(topic_contrib: np.ndarray) -> np.ndarray:
    """``w_t``: the topic's word-level contribution if positive, otherwise 1."""
    topic_contrib = np.asarray(topic_contrib, dtype=np.float64)
    return np.where(topic_contrib > 0, topic_contrib, 1.0)


def filter_topics(theta: np.ndarray, tau: float) -> np.ndarray:
    """Zero every topic proportion below ``tau``."""
    theta = np.asarray(theta, dtype=np.float64)
    return np.where(theta >= tau, theta, 0.0)


def doc_topic_dicts(theta: np.ndarray, tau: float) -> list[dict[int, float]]:
    """Sparse ``T_doc[d]`` dictionaries as in Algorithm 1 (reference code)."""
    return [{int(t): float(p) for t, p in enumerate(row) if p >= tau} for row in theta]
