# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Check the token-level kernels and coefficients against a direct Python
port of the corresponding Harry C routine (harry/src/measures/*.c).

Ported from the Semantic Text Kernels code.  Convention of the unified
library: a document with zero self-similarity gets a unit diagonal and zero
off-diagonal entries (Harry: NaN), and two empty documents have SSK 0
(Harry: 1).
"""
import math

import numpy as np
import pytest

from semkernels.kernels import compute_kernel, cosine_cross, cosine_gram, cross_kernel

HARRY_TEXT = dict(spectrum_length=2, subsequence_length=2, subsequence_lambda=0.1,
                  wdegree_degree=2)


# ------------------------------------------------ ports of Harry's C code
def h_spectrum(x, y, n):                    # kern_spectrum.c
    if len(x) < n or len(y) < n:
        return 0.0
    from collections import Counter
    cx = Counter(tuple(x[i:i + n]) for i in range(len(x) - n + 1))
    cy = Counter(tuple(y[i:i + n]) for i in range(len(y) - n + 1))
    return float(sum(v * cy[k] for k, v in cx.items()))


def _wd_weight(L, D):                       # kern_wdegree.c: weight()
    if L <= D:
        return L * (-L * L + 3 * D * L + 3 * D + 1) / (3 * D * (D + 1))
    return (3 * L - D + 1) / 3


def h_wdegree(x, y, D):                     # kern_wdegree.c, shift = 0
    k, start = 0.0, -1
    n = min(len(x), len(y))
    for i in range(n):
        if x[i] == y[i]:
            if start == -1:
                start = i
            continue
        if start == -1:
            continue
        k += _wd_weight(i - start, D)
        start = -1
    if start != -1:
        k += _wd_weight(n - start, D)
    return k


def h_subsequence(x, y, length, lam):       # kern_subsequence.c
    if len(x) == 0 and len(y) == 0:
        return 1.0
    if len(x) == 0 or len(y) == 0:
        return 0.0
    dps = [[lam * lam if x[i] == y[j] else 0.0 for j in range(len(y))] for i in range(len(x))]
    dp = [[0.0] * (len(y) + 1) for _ in range(len(x) + 1)]
    kern = [0.0] * length
    for l in range(length):
        kern[l] = 0.0
        for i in range(len(x)):
            for j in range(len(y)):
                dp[i + 1][j + 1] = dps[i][j] + lam * dp[i][j + 1] + lam * dp[i + 1][j] - lam * lam * dp[i][j]
                if x[i] == y[j]:
                    kern[l] += dps[i][j]
                    dps[i][j] = lam * lam * dp[i][j]
    return kern[length - 1]


def h_levenshtein(x, y):                    # dist_levenshtein.c with unit costs
    prev = list(range(len(y) + 1))
    for i in range(1, len(x) + 1):
        cur = [i] + [0] * len(y)
        for j in range(1, len(y) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x[i - 1] != y[j - 1]))
        prev = cur
    return float(prev[-1])


def h_distance_linear(x, y):                # kern_distance.c, type linear, dist_levenshtein
    d1, d2, d3 = h_levenshtein(x, []), h_levenshtein(y, []), h_levenshtein(x, y)
    return -0.5 * (d3 * d3 - d2 * d2 - d1 * d1)


def h_match(x, y):                          # sim_coefficient.c, binary matching
    X, Y = set(x), set(y)
    return len(X & Y), len(X - Y), len(Y - X)


def _div(a, b):
    return a / b if b != 0 else float("nan")


H_COEFF = {
    "OC": lambda a, b, c: _div(a, math.sqrt((a + b) * (a + c))),
    "SC": lambda a, b, c: _div(a, min(a + b, a + c)),
    "JC": lambda a, b, c: _div(a, a + b + c),
    "BBC": lambda a, b, c: _div(a, max(a + b, a + c)),
    "SDC": lambda a, b, c: _div(2 * a, 2 * a + b + c),
    "SSC": lambda a, b, c: _div(a, a + 2 * (b + c)),
    "SKC": lambda a, b, c: 0.5 * (_div(a, a + b) + _div(a, a + c)),
}


def h_coefficient(name, x, y):
    a, b, c = h_match(x, y)
    if b == 0 and c == 0:
        return 1.0
    return H_COEFF[name](a, b, c)


def h_norm(kfun, x, y):                     # norm.c, KN_L2
    return kfun(x, y) / math.sqrt(kfun(x, x) * kfun(y, y)) if kfun(x, x) * kfun(y, y) > 0 else float("nan")


def compute(name, docs, p):
    """Unified-library call for the Harry parameters ``p``."""
    kw = {"SK": dict(n=p["spectrum_length"]),
          "SSK": dict(n=p["subsequence_length"], lam=p["subsequence_lambda"]),
          "WDK": dict(degree=p["wdegree_degree"]),
          "DSK": {}}.get(name, {})
    return compute_kernel(name, docs, preset="harry-example", **kw)


def reference(name, docs, p):
    fun = {
        "SK": lambda x, y: h_spectrum(x, y, p["spectrum_length"]),
        # unified convention: k(empty, empty) = 0 (Harry: 1)
        "SSK": lambda x, y: (h_subsequence(x, y, p["subsequence_length"], p["subsequence_lambda"])
                             if (x or y) else 0.0),
        "WDK": lambda x, y: h_wdegree(x, y, p["wdegree_degree"]),
        "DSK": h_distance_linear,
    }
    n = len(docs)
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if name in fun:
                v = h_norm(fun[name], docs[i], docs[j])
            else:
                v = h_coefficient(name, docs[i], docs[j])
            if math.isnan(v):                  # zero self-similarity
                v = 1.0 if i == j else 0.0
            K[i, j] = v
    return K


def random_docs(seed, n=40, vocab=12, maxlen=30):
    rng = np.random.RandomState(seed)
    words = [f"w{i}" for i in range(vocab)]
    docs = [list(rng.choice(words, size=rng.randint(0, maxlen))) for _ in range(n)]
    docs += [[], [], ["w1"], ["w1", "w2"], docs[3][:], docs[5] + docs[6]]
    return docs


NAMES = ["SK", "SSK", "DSK", "WDK", "OC", "SC", "JC", "BBC", "SDC", "SSC", "SKC"]


def _check(params, seeds=(0, 1, 2)):
    p = {**HARRY_TEXT, **params}
    for seed in seeds:
        docs = random_docs(seed)
        for name in NAMES:
            got = compute(name, docs, p)
            ref = reference(name, docs, p)
            err = np.abs(got - ref).max()
            assert err < 1e-9, f"{name} seed={seed} max abs err {err}"


def test_harry_text_config():
    _check({})                                   # Harry's text-categorisation example


def test_harry_default_lengths():
    _check({"spectrum_length": 3, "subsequence_length": 3, "wdegree_degree": 3}, seeds=(3,))


@pytest.mark.parametrize("backend", ["grid", "dp", "sparse"])
def test_long_gapped_subsequence(backend):
    rng = np.random.RandomState(7)
    docs = [list(rng.choice(["a", "b", "c", "d", "e", "f"], size=rng.randint(40, 90))) for _ in range(6)]
    for L in (2, 3, 4):
        if backend == "sparse" and L > 3:
            continue
        p = {**HARRY_TEXT, "subsequence_length": L, "subsequence_lambda": 0.5 if backend != "sparse" else 0.1}
        got = compute_kernel("ssk", docs, preset="harry-example", n=L,
                             lam=p["subsequence_lambda"], backend=backend)
        ref = reference("SSK", docs, p)
        assert np.abs(got - ref).max() < 1e-9, (backend, L)


# ------------------------------------------------------ train-test (cross) kernels
# ported from semantictextkernels tests/test_cross.py
def compute_cross(name, new, train, p):
    kw = {"SK": dict(n=p["spectrum_length"]),
          "SSK": dict(n=p["subsequence_length"], lam=p["subsequence_lambda"]),
          "WDK": dict(degree=p["wdegree_degree"]),
          "DSK": {}}.get(name, {})
    return cross_kernel(name, new, train, preset="harry-example", **kw)


@pytest.mark.parametrize("params", [{}, {"spectrum_length": 3, "subsequence_length": 3,
                                         "wdegree_degree": 3, "subsequence_lambda": 0.5}])
@pytest.mark.parametrize("name", NAMES)
def test_cross_matches_harry_reference(name, params):
    p = {**HARRY_TEXT, **params}
    docs = random_docs(5)
    perm = np.random.RandomState(5).permutation(len(docs))
    docs = [docs[i] for i in perm]
    new, train = docs[:13], docs[13:]
    K = compute_cross(name, new, train, p)
    ref = reference(name, new + train, p)[:13, 13:]
    assert np.abs(K - ref).max() < 1e-9


def test_cross_empty_sets_and_unseen_tokens():
    train = [["a", "b"], ["b", "c", "a"]]
    new = [["zzz", "a", "b"], []]
    for name in NAMES:
        assert cross_kernel(name, [], train).shape == (0, 2)
        assert cross_kernel(name, new, []).shape == (2, 0)
    assert cross_kernel("JC", new, train)[0, 0] == pytest.approx(h_coefficient("JC", new[0], train[0]))


def test_cosine_cross():
    rng = np.random.RandomState(0)
    E = rng.randn(9, 5)
    E[2] = 0.0
    assert np.allclose(cosine_cross(E[:4], E[4:]), cosine_gram(E)[:4, 4:])
