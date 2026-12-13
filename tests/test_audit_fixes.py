# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Regression tests for the pre-release audit fixes."""
import warnings

import numpy as np
import pytest

from semkernels import SemanticTextKernel, TextKernel, TopicWeightedKernel, compute_kernel, cross_kernel
from semkernels.kernels import NON_PSD_KERNELS, clip_spectrum, ssk_gram
from semkernels.kernels.base import encode
from semkernels.kernels.cross import ssk_cross
from semkernels.kernels.ssk import choose_backend, ssk_sparse_bytes


def docs(seed=0, n=40, vocab=30, lo=3, hi=25):
    rng = np.random.default_rng(seed)
    words = [f"w{i}" for i in range(vocab)]
    return [list(rng.choice(words, size=rng.integers(lo, hi))) for _ in range(n)]


def min_eig(K):
    return np.linalg.eigvalsh((K + K.T) / 2).min()


# 1. weights must cover every active component
def test_preset_weights_reject_unweighted_component():
    with pytest.raises(ValueError, match="topic"):
        SemanticTextKernel(topic_weighting=True).component_weights()
    with pytest.raises(ValueError, match="text"):
        TopicWeightedKernel(text_kernel="ssk").component_weights()


def test_explicit_weights_for_added_component():
    k = SemanticTextKernel(topic_weighting=True,
                           weights={"text": 1, "embedding": 1, "topic": 1})
    assert k.component_weights() == {"text": 1.0, "embedding": 1.0, "topic": 1.0}
    # entries for inactive components are allowed (the TWK preset relies on it)
    assert TopicWeightedKernel().component_weights() == {"topic": 1.0}


# 2. non-PSD kernels: warning and spectrum clipping
@pytest.mark.parametrize("name", sorted(NON_PSD_KERNELS))
def test_non_psd_kernels_are_listed_correctly(name):
    assert min_eig(compute_kernel(name, docs())) < -1e-8


def test_clip_spectrum_is_psd_and_close():
    K = compute_kernel("sc", docs())
    C = clip_spectrum(K)
    assert min_eig(C) > -1e-9
    assert np.allclose(C, C.T)
    assert np.abs(C - K).max() < np.abs(K).max()


def test_textkernel_psd_clip_train_test_consistent():
    d = docs()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        k = TextKernel(preprocess=None, text_kernel="sc", psd="clip")
        K = k.fit_transform(d)
    assert min_eig(K) > -1e-9
    assert np.allclose(k.transform(d), K, atol=1e-8)


def test_textkernel_warns_on_non_psd_kernel():
    with pytest.warns(UserWarning, match="positive semi-definite"):
        TextKernel(preprocess=None, text_kernel="skc").fit(docs())


def test_psd_bad_value():
    with pytest.raises(ValueError, match="psd"):
        TextKernel(preprocess=None, text_kernel="jc", psd="abs").fit(docs())


# 3. coefficient kernels accept the shared kernel parameters
def test_coefficients_accept_normalize_and_token_granularity():
    d = docs()
    K = compute_kernel("jc", d)
    assert np.allclose(compute_kernel("jc", d, normalize=True, granularity="token"), K)
    assert np.allclose(cross_kernel("jc", d[:5], d, normalize=True), K[:5])
    k = TextKernel(preprocess=None, text_kernel="jc", kernel_params={"normalize": True})
    assert np.allclose(k.fit_transform(d), K)
    with pytest.raises(ValueError, match="granularity"):
        compute_kernel("jc", d, granularity="char")


# 4. sparse SSK memory guard
def test_auto_avoids_sparse_when_memory_too_large():
    d = docs(vocab=5000, n=30, lo=150, hi=151)
    data, offsets = encode(d, "token")
    need = ssk_sparse_bytes(data, offsets, 3, 0.1)
    assert need > 0
    kw = dict(n_docs=len(d), want=[3], lam=0.1, granularity="token", max_features=300_000)
    assert choose_backend(data, offsets, max_feature_bytes=need * 2, **kw) == "sparse"
    assert choose_backend(data, offsets, max_feature_bytes=need / 2, **kw) == "grid"
    exact = ssk_gram(d, n=3, lam=0.1, granularity="token", backend="grid")
    small = ssk_gram(d, n=3, lam=0.1, granularity="token", max_feature_bytes=need / 2)
    assert np.allclose(small, exact)
    cross = ssk_cross(d[:4], d, n=3, lam=0.1, granularity="token", max_feature_bytes=need / 2)
    assert np.allclose(cross, exact[:4], atol=1e-10)


def test_forced_sparse_warns_when_over_budget():
    d = docs(vocab=5000, n=10, lo=100, hi=101)
    with pytest.warns(ResourceWarning, match="sparse SSK"):
        ssk_gram(d, n=2, lam=0.1, granularity="token", backend="sparse", max_feature_bytes=1)
