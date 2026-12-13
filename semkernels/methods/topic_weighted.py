# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Topic-Weighted Kernels (TWK).

For a document pair (i, j) (Algorithms 1-3 of the TWK paper):

    TWK Base      K_ij = sum_{t in Shared(i,j)} T_doc[i][t] * T_doc[j][t] * w_t
    TWK Word2Vec  K_ij = (topic term) + E_doc[i]^T E_doc[j]
    TWK BERT      K_ij = (topic term) + E_doc[i]^T E_doc[j]   (fine-tuned BERT)

with ``w_t = C_topic[t]`` (total probability of the topic's top words) when
positive and 1 otherwise, ``Shared(i, j)`` the topics above ``tau`` in both
documents, and ``E_doc`` L2-normalised document embeddings.  Every TWK is the
linear kernel of the feature map ``phi(d) = [sqrt(w) * T_doc[d], E_doc[d]]``,
hence symmetric positive semi-definite.
"""
from __future__ import annotations

import numpy as np

from ..kernels.base import linear_gram
from ..topics.weights import topic_weights


def topic_feature_map(doc_topics: np.ndarray, topic_contrib: np.ndarray) -> np.ndarray:
    """``sqrt(w_t) * T_doc[d][t]``: phi_i . phi_j is the topic part of the kernel."""
    return np.asarray(doc_topics, dtype=np.float64) * np.sqrt(topic_weights(topic_contrib))[None, :]


def twk_features(doc_topics: np.ndarray, topic_contrib: np.ndarray,
                 doc_emb: np.ndarray | None = None) -> np.ndarray:
    """Explicit feature map whose linear kernel is the TWK (embedding part optional).
    ``doc_topics`` must already be thresholded (:func:`filter_topics`)."""
    phi = topic_feature_map(doc_topics, topic_contrib)
    if doc_emb is not None:
        phi = np.hstack([phi, np.asarray(doc_emb, dtype=np.float64)])
    return phi


def twk_kernel(doc_topics: np.ndarray, topic_contrib: np.ndarray, doc_emb: np.ndarray | None = None,
               block_size: int = 2048, dtype=np.float64) -> np.ndarray:
    """Vectorised TWK: Base if ``doc_emb`` is None, otherwise Word2Vec/BERT TWK."""
    return linear_gram(twk_features(doc_topics, topic_contrib, doc_emb), block_size, dtype)


def twk_kernel_reference(T_doc: list, C_topic, E_doc: np.ndarray | None = None) -> np.ndarray:
    """Literal loop transcription of Algorithms 1-3 (for testing)."""
    n = len(T_doc)
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            k_word = 0.0
            k_topic = 0.0
            for t in T_doc[i].keys() & T_doc[j].keys():
                if C_topic[t] > 0:
                    k_word += T_doc[i][t] * T_doc[j][t] * C_topic[t]
                else:
                    k_topic += T_doc[i][t] * T_doc[j][t]
            K[i, j] = k_word + k_topic
            if E_doc is not None:
                K[i, j] += float(E_doc[i] @ E_doc[j])
            K[j, i] = K[i, j]
    return K


def twk_cross(doc_topics_new, doc_topics_train, topic_contrib, emb_new=None, emb_train=None):
    """K(new, train) of the TWK from thresholded topic proportions (and
    L2-normalised embeddings) of both sets."""
    if (emb_new is None) != (emb_train is None):
        raise ValueError("pass embeddings for both sets or for neither")
    from ..kernels.cross import linear_cross
    return linear_cross(twk_features(doc_topics_new, topic_contrib, emb_new),
                        twk_features(doc_topics_train, topic_contrib, emb_train))
