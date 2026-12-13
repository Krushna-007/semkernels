# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Shared helpers for kernel computation."""
from __future__ import annotations

import sys
import time
from typing import List, Sequence, Tuple

import numpy as np

SENTINEL = -1  # padding symbol, never equal to a real symbol


def normalize_gram(K: np.ndarray, diag: np.ndarray | None = None) -> np.ndarray:
    """In-place cosine normalisation k(x,y) / sqrt(k(x,x) k(y,y)) (Harry's
    ``norm = "l2"``).  Rows of objects with k(x,x) <= 0 are set to 0 with a
    unit diagonal."""
    d = np.diag(K).copy() if diag is None else np.asarray(diag, dtype=float)
    bad = ~(d > 0)
    s = np.sqrt(np.where(bad, 1.0, d))
    K /= s[:, None]
    K /= s[None, :]
    if bad.any():
        K[bad, :] = 0.0
        K[:, bad] = 0.0
        idx = np.flatnonzero(bad)
        K[idx, idx] = 1.0
    return K


def encode(docs: Sequence[Sequence[str]], granularity: str = "char"
           ) -> Tuple[np.ndarray, np.ndarray]:
    """Encode documents as one int32 symbol array plus offsets.

    granularity "char":  symbols are the bytes of ``" ".join(tokens)``
                         (Harry's default granularity "bytes").
    granularity "token": symbols are word ids (Harry's "tokens").
    """
    if granularity == "char":
        seqs = [np.frombuffer(" ".join(d).encode("utf-8"), dtype=np.uint8).astype(np.int32)
                for d in docs]
    elif granularity == "token":
        vocab: dict = {}
        seqs = [np.asarray([vocab.setdefault(w, len(vocab)) for w in d], dtype=np.int32)
                for d in docs]
    else:
        raise ValueError(f"granularity must be 'char' or 'token', got {granularity!r}")
    lens = np.array([s.shape[0] for s in seqs], dtype=np.int64)
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    np.cumsum(lens, out=offsets[1:])
    data = np.concatenate(seqs) if seqs else np.zeros(0, dtype=np.int32)
    return data.astype(np.int32, copy=False), offsets


def as_strings(docs: Sequence[Sequence[str]]) -> List[str]:
    """Join each token list with single spaces."""
    return [" ".join(d) for d in docs]


class Progress:
    """Minimal progress/ETA printer for long kernel computations."""

    def __init__(self, total: float, label: str, every: float = 30.0, enabled: bool = True):
        self.total = max(float(total), 1.0)
        self.label = label
        self.every = every
        self.enabled = enabled
        self.done = 0.0
        self.t0 = time.perf_counter()
        self.last = self.t0

    def update(self, amount: float) -> None:
        """Record ``amount`` units of progress and print the ETA at most once every ``every`` seconds."""
        self.done += amount
        now = time.perf_counter()
        if self.enabled and (now - self.last >= self.every):
            frac = self.done / self.total
            el = now - self.t0
            eta = el / max(frac, 1e-9) - el
            print(f"    [{self.label}] {100 * frac:5.1f}%  elapsed {el:7.0f}s  eta {eta:7.0f}s",
                  file=sys.stderr, flush=True)
            self.last = now


# ------------------------------------------------------------ linear kernels
def l2_normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Scale every row to unit L2 norm (zero rows stay zero)."""
    X = np.asarray(X, dtype=np.float64)
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norm, eps)


def linear_gram(X, block_size: int = 2048, dtype=np.float64) -> np.ndarray:
    """Symmetric Gram matrix ``X X^T`` for a dense or sparse matrix.

    Only the upper-triangular row blocks are evaluated and then mirrored,
    i.e. ~N(N+1)/2 entries instead of N^2 (TWK paper, Sec. III-D)."""
    import scipy.sparse as sp

    n = X.shape[0]
    K = np.empty((n, n), dtype=dtype)
    is_sparse = sp.issparse(X)
    if is_sparse:
        X = X.tocsr()
    for i0 in range(0, n, block_size):
        i1 = min(i0 + block_size, n)
        block = X[i0:i1] @ X[i0:].T
        if is_sparse:
            block = block.toarray()
        block = np.asarray(block, dtype=dtype)
        K[i0:i1, i0:] = block
        K[i0:, i0:i1] = block.T
    return K


def cosine_gram(E, block_size: int = 2048, dtype=np.float64) -> np.ndarray:
    """Cosine-similarity kernel of the rows of ``E`` (the Word Embedding / BERT
    kernel of the STK paper, the baseline linear kernel of the TWK paper).
    A zero row (e.g. a document without in-vocabulary words) has similarity 0
    to everything, including itself."""
    import scipy.sparse as sp

    if sp.issparse(E):
        from sklearn.preprocessing import normalize
        return linear_gram(normalize(E.astype(np.float64)), block_size, dtype)
    return linear_gram(l2_normalize_rows(E), block_size, dtype)


def psd_projector(K: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Basis V+ (N x r) of the eigenvectors of the symmetric part of ``K``
    whose eigenvalues exceed ``tol`` times the largest one.

    ``K @ V+ @ V+.T`` is ``K`` with its negative eigenvalues clipped to zero
    (spectrum clipping), and ``K_new @ V+ @ V+.T`` maps a cross kernel
    K(new, train) consistently into the same positive part."""
    S = (np.asarray(K, dtype=np.float64) + np.asarray(K, dtype=np.float64).T) / 2
    w, V = np.linalg.eigh(S)
    keep = w > tol * max(float(w.max()), 0.0) if w.size else np.zeros(0, dtype=bool)
    return V[:, keep]


def clip_spectrum(K: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Nearest positive semi-definite matrix to the symmetric part of ``K``
    (negative eigenvalues set to zero).  Use it on kernels that are not PSD,
    such as the Simpson and second Kulczynski coefficients or the Levenshtein
    distance substitution kernel, before an SVM."""
    P = psd_projector(K, tol)
    S = (np.asarray(K, dtype=np.float64) + np.asarray(K, dtype=np.float64).T) / 2
    out = (S @ P) @ P.T
    return (out + out.T) / 2
