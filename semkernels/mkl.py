# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Kernel combination: fixed weights and multiple kernel learning.

* :func:`combine`: weighted sum of Gram matrices; uniform weights give
  AVG(0.5), the Semantic Text Kernel fusion of a text and an embedding kernel.
* KTA: centered kernel-target alignment weights obtained with the ``alignf``
  procedure of Cortes, Mohri & Rostamizadeh (JMLR 2012):
      v* = argmin_{v >= 0} v' M v - 2 v' a,
      M_kl = <K_k^c, K_l^c>_F,  a_k = <K_k^c, y y'>_F,
  normalised to sum to one, followed by SVC(C=1) on sum_k mu_k K_k.
* EasyMKL (Aiolli & Donini, 2015), ported from MKLpy 0.6 (libsvm solver):
  gamma solves the margin problem on (1 - lambda) sum_k K_k + lambda I via an
  SVC with C = 1e7; kernel weights are (Y gamma)' K_k (Y gamma), normalised;
  the final learner is SVC(C=1) on the weighted sum (the paper's setup:
  lambda = 0.1, SVC C = 1.0).
KTA and EasyMKL handle binary problems only.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls
from sklearn.svm import SVC

EASYMKL_LAMBDA = 0.1
SVM_C = 1.0


def combine(Ks, weights=None) -> np.ndarray:
    """``sum_k w_k K_k``; uniform weights (the average) by default."""
    Ks = list(Ks)
    if weights is None:
        weights = np.full(len(Ks), 1.0 / len(Ks))
    if len(weights) != len(Ks):
        raise ValueError("one weight per kernel")
    out = np.zeros(Ks[0].shape, dtype=np.float64)
    for w, K in zip(weights, Ks):
        out += w * np.asarray(K, dtype=np.float64)
    return out


def _center(K: np.ndarray) -> np.ndarray:
    K = K.astype(np.float64)
    r = K.mean(axis=0)
    return K - r[None, :] - r[:, None] + r.mean()


def alignf_weights(Ks: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    """Centered-alignment (alignf) weights for kernels restricted to training data."""
    yy = np.where(y == np.unique(y)[1], 1.0, -1.0)
    Kc = [_center(K) for K in Ks]
    p = len(Ks)
    M = np.array([[np.vdot(Kc[i], Kc[j]) for j in range(p)] for i in range(p)])
    a = np.array([yy @ Kc[i] @ yy for i in range(p)])
    # v'Mv - 2v'a = ||L'v - L^{-1}a||^2 + const with M = L L'
    L = np.linalg.cholesky(M + 1e-12 * np.trace(M) * np.eye(p))
    v, _ = nnls(L.T, np.linalg.solve(L, a))
    if v.sum() <= 0:
        return np.full(p, 1.0 / p)
    return v / v.sum()


def easymkl_weights(Ks: list[np.ndarray], y: np.ndarray, lam: float = EASYMKL_LAMBDA,
                    tol: float = 1e-6) -> np.ndarray:
    """EasyMKL kernel weights for a binary problem."""
    classes = np.unique(y)
    Y = np.where(y == classes[1], 1.0, -1.0)
    n = len(y)
    Kc = (1.0 - lam) * np.sum([K.astype(np.float64) for K in Ks], axis=0)
    Kc[np.diag_indices(n)] += lam
    svm = SVC(C=1e7, kernel="precomputed", tol=tol).fit(Kc, Y)
    gamma = np.zeros(n)
    gamma[svm.support_] = svm.dual_coef_.ravel()
    pos, neg = gamma > 0, gamma < 0
    gamma[pos] /= gamma[pos].sum()
    gamma[neg] /= gamma[neg].sum()
    yg = gamma * Y
    w = np.array([yg @ K.astype(np.float64) @ yg for K in Ks])
    return w / w.sum()


def fit_predict_weighted(Ks_tr: list[np.ndarray], Ks_te: list[np.ndarray], w: np.ndarray,
                         y_tr: np.ndarray, C: float = SVM_C) -> np.ndarray:
    """Fit an SVM on the weighted sum of training kernels and predict the test kernels."""
    Ktr = sum(wi * K.astype(np.float64) for wi, K in zip(w, Ks_tr))
    Kte = sum(wi * K.astype(np.float64) for wi, K in zip(w, Ks_te))
    return SVC(kernel="precomputed", C=C).fit(Ktr, y_tr).predict(Kte)
