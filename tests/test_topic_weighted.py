# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Unit tests: the vectorised kernels must equal the literal transcription of Algorithms 1-3."""

import numpy as np
import pytest
import scipy.sparse as sp

from semkernels.kernels.base import l2_normalize_rows, linear_gram
from semkernels.methods import topic_weighted as kernels
from semkernels.topics import doc_topic_dicts, filter_topics


def _random_inputs(n=40, n_topics=12, dim=8, seed=0):
    rng = np.random.default_rng(seed)
    theta = rng.dirichlet(np.full(n_topics, 0.3), size=n)
    contrib = rng.uniform(0.05, 0.6, size=n_topics)
    emb = l2_normalize_rows(rng.standard_normal((n, dim)))
    return theta, contrib, emb


@pytest.mark.parametrize("tau", [0.0, 0.05, 0.2])
def test_base_kernel_matches_algorithm1(tau):
    theta, contrib, _ = _random_inputs()
    K_ref = kernels.twk_kernel_reference(doc_topic_dicts(theta, tau), contrib)
    K = kernels.twk_kernel(filter_topics(theta, tau), contrib, dtype=np.float64)
    np.testing.assert_allclose(K, K_ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("tau", [0.0, 0.1])
def test_embedding_kernel_matches_algorithms_2_and_3(tau):
    theta, contrib, emb = _random_inputs(seed=1)
    K_ref = kernels.twk_kernel_reference(doc_topic_dicts(theta, tau), contrib, emb)
    K = kernels.twk_kernel(filter_topics(theta, tau), contrib, emb, dtype=np.float64)
    np.testing.assert_allclose(K, K_ref, rtol=1e-10, atol=1e-12)


def test_zero_contribution_falls_back_to_topic_product():
    theta, contrib, _ = _random_inputs(seed=2)
    contrib[:4] = 0.0  # C_topic[t] = 0 -> K_topic branch (plain product of proportions)
    K_ref = kernels.twk_kernel_reference(doc_topic_dicts(theta, 0.05), contrib)
    K = kernels.twk_kernel(filter_topics(theta, 0.05), contrib, dtype=np.float64)
    np.testing.assert_allclose(K, K_ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("block", [1, 7, 16, 1000])
def test_upper_triangular_blocks_equal_full_gram(block):
    rng = np.random.default_rng(3)
    X = rng.standard_normal((37, 5))
    np.testing.assert_allclose(linear_gram(X, block_size=block, dtype=np.float64), X @ X.T, atol=1e-12)
    Xs = sp.random(37, 50, density=0.1, random_state=4, format="csr")
    np.testing.assert_allclose(linear_gram(Xs, block_size=block, dtype=np.float64), (Xs @ Xs.T).toarray(), atol=1e-12)


def test_kernel_is_symmetric_psd():
    theta, contrib, emb = _random_inputs(n=60, seed=5)
    K = kernels.twk_kernel(filter_topics(theta, 0.05), contrib, emb, dtype=np.float64)
    assert np.allclose(K, K.T)
    assert np.linalg.eigvalsh(K).min() > -1e-9
