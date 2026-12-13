# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Sanity checks for the kernel-combination and statistics helpers."""
import numpy as np

from semkernels.mkl import alignf_weights, combine, easymkl_weights
from semkernels.stats import paired_ttest


def _problem(seed=0, n=120):
    rng = np.random.RandomState(seed)
    y = rng.randint(0, 2, n)
    yy = np.where(y == 1, 1.0, -1.0)
    ideal = np.outer(yy, yy)
    X = rng.randn(n, 5)
    noise = X @ X.T / 5
    return y, ideal, noise


def test_alignf_prefers_ideal_kernel():
    y, ideal, noise = _problem()
    w = alignf_weights([ideal, noise], y)
    assert w[0] > 0.95 and abs(w.sum() - 1) < 1e-9


def test_alignf_scale_compensation():
    # alignf weights compensate for kernel scale: scaling a kernel by c divides its weight's
    # contribution accordingly, so the combined kernel is unchanged up to normalisation.
    y, ideal, noise = _problem(1)
    K1 = 0.5 * ideal + noise
    w_a = alignf_weights([K1, noise], y)
    w_b = alignf_weights([10 * K1, noise], y)
    comb_a = w_a[0] * K1 + w_a[1] * noise
    comb_b = w_b[0] * 10 * K1 + w_b[1] * noise
    comb_a /= np.linalg.norm(comb_a)
    comb_b /= np.linalg.norm(comb_b)
    assert np.allclose(comb_a, comb_b, atol=1e-6)


def test_easymkl_weights_simplex_and_preference():
    y, ideal, noise = _problem(2)
    w = easymkl_weights([ideal + np.eye(len(y)), noise], y)
    assert abs(w.sum() - 1) < 1e-9 and (w >= 0).all() and w[0] > w[1]


def test_paired_ttest_direction():
    base = np.array([0.80, 0.82, 0.81, 0.79, 0.83])
    r = paired_ttest(base, base + np.array([0.02, 0.03, 0.01, 0.025, 0.02]))
    assert r["significant"] and r["delta"] > 0 and r["df"] == 4
    r = paired_ttest(base, base - 0.01 + np.array([0, 0.001, 0, 0.002, 0]))
    assert not r["significant"]



def test_combine_uniform_and_weighted():
    A, B = np.eye(3), np.ones((3, 3))
    assert np.allclose(combine([A, B]), 0.5 * (A + B))
    assert np.allclose(combine([A, B], [0.2, 0.8]), 0.2 * A + 0.8 * B)
