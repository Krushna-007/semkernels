# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Kernels with an explicit (sparse) feature map:

* Word Kernel (WK), Eq. (2): k(w, w') = <Phi(w), Phi(w')> over word counts.
  This is what Sally produces with its defaults (word tokens, n-gram length 1,
  "cnt" embedding).
* N-Gram Kernel (NGK) / Spectrum Kernel (SK): counts of contiguous character
  n-grams (k-mers); k(s, t) = sum_u n_u(s) n_u(t).  Lodhi et al.'s NGK and
  Leslie et al.'s spectrum kernel (Harry's ``kern_spectrum``) are the same
  function; the paper uses the first name in Experiment A and the second in
  Experiment B, so both names are kept.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

from .base import as_strings, normalize_gram


def _identity(doc):
    return doc


def word_features(docs, weighting: str = "count"):
    """Sparse bag-of-words matrix (``count``, ``binary`` or ``tfidf`` weighting)."""
    from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
    if not any(len(d) for d in docs):
        return sp.csr_matrix((len(docs), 1))
    X = CountVectorizer(analyzer=_identity, lowercase=False,
                        dtype=np.float64).fit_transform(docs)
    if weighting == "count":
        pass
    elif weighting == "binary":
        X.data[:] = 1.0
    elif weighting == "tfidf":
        X = TfidfTransformer(norm=None, sublinear_tf=True).fit_transform(X)
    else:
        raise ValueError(f"unknown weighting {weighting!r}")
    return X.tocsr()


def char_ngram_features(docs, n: int):
    """Sparse character n-gram count matrix of the joined documents."""
    from sklearn.feature_extraction.text import CountVectorizer
    strings = as_strings(docs)
    try:
        X = CountVectorizer(analyzer="char", ngram_range=(n, n), lowercase=False,
                            dtype=np.float64).fit_transform(strings)
    except ValueError:  # every document shorter than n
        X = sp.csr_matrix((len(strings), 1))
    return X.tocsr()


def token_ngram_features(docs, n: int):
    """Counts of contiguous word n-grams (Harry's spectrum kernel with
    granularity "tokens")."""
    grams = [[" ".join(d[i:i + n]) for i in range(len(d) - n + 1)] for d in docs]
    if not any(grams):
        return sp.csr_matrix((len(docs), 1))
    return word_features(grams)


def explicit_gram(X, max_dense_cols: int = 6000, block: int = 2000) -> np.ndarray:
    """K = X X^T for a sparse matrix.  Frequent columns go through dense BLAS,
    the long tail of rare columns through sparse products (row blocks)."""
    X = sp.csr_matrix(X, dtype=np.float64)
    N = X.shape[0]
    df = np.bincount(X.indices, minlength=X.shape[1])
    thresh = max(50, int(0.01 * N))
    cand = np.flatnonzero(df >= thresh)
    if cand.size > max_dense_cols:
        cand = cand[np.argsort(-df[cand], kind="stable")[:max_dense_cols]]
    dense_mask = np.zeros(X.shape[1], dtype=bool)
    dense_mask[cand] = True
    K = np.zeros((N, N))
    if cand.size:
        Xd = X[:, dense_mask].toarray()
        np.dot(Xd, Xd.T, out=K)
        del Xd
    Xs = X[:, ~dense_mask].tocsr()
    if Xs.nnz:
        XsT = Xs.T.tocsc()
        for b0 in range(0, N, block):
            b1 = min(b0 + block, N)
            K[b0:b1] += (Xs[b0:b1] @ XsT).toarray()
    return K


def word_gram(docs, weighting: str = "count", normalize: bool = True, verbose: bool = False,
              label: str = "wk"):
    """Word kernel Gram matrix."""
    t0 = time.perf_counter()
    K = explicit_gram(word_features(docs, weighting))
    if normalize:
        normalize_gram(K)
    if verbose:
        print(f"    [{label}] done in {time.perf_counter() - t0:.1f}s", flush=True)
    return K


def spectrum_gram(docs, n: int = 3, granularity: str = "char", normalize: bool = True,
                  verbose: bool = False, label: str = "sk"):
    """Spectrum / n-gram kernel Gram matrix at character or token granularity."""
    t0 = time.perf_counter()
    if granularity == "char":
        X = char_ngram_features(docs, n)
    elif granularity == "token":
        X = token_ngram_features(docs, n)
    else:
        raise ValueError(f"granularity must be 'char' or 'token', got {granularity!r}")
    K = explicit_gram(X)
    if normalize:
        normalize_gram(K)
    if verbose:
        print(f"    [{label}] n={n} done in {time.perf_counter() - t0:.1f}s", flush=True)
    return K
