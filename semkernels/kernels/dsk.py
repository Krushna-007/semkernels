# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Distance Substitution Kernel (Haasdonk & Bahlmann 2004) with the
Levenshtein distance (Section 5: "experiments for the distance substitution
kernel are performed with Levenshtein distance").

Substitution types follow Harry's ``kern_distance`` (O = empty string):
    linear: k(x, y) = -1/2 (d(x,y)^2 - d(x,O)^2 - d(y,O)^2)
    poly:   k(x, y) = (1 + gamma * k_lin(x, y))^degree
    neg:    k(x, y) = -d(x,y)^degree
    rbf:    k(x, y) = exp(-gamma d(x,y)^2)
For the Levenshtein distance d(x, O) = |x|.

Levenshtein distances are computed with RapidFuzz (bit-parallel Myers/Hyyroe
algorithm, multi-threaded), block-wise over the upper triangle.
"""
from __future__ import annotations

import time

import numpy as np

from .base import Progress, as_strings, normalize_gram


def levenshtein_matrix(seqs, block: int = 1500, workers: int = -1, verbose: bool = False,
                       label: str = "levenshtein") -> np.ndarray:
    """Pairwise Levenshtein distances, computed in blocks."""
    from rapidfuzz.distance import Levenshtein
    from rapidfuzz.process import cdist

    N = len(seqs)
    D = np.empty((N, N), dtype=np.float64)
    lens = np.array([len(s) for s in seqs], dtype=float)
    blocks = [(b, min(b + block, N)) for b in range(0, N, block)]
    total = sum(lens[a0:a1].sum() * lens[b0:b1].sum()
                for ai, (a0, a1) in enumerate(blocks) for (b0, b1) in blocks[ai:])
    prog = Progress(total, label, enabled=verbose)
    for ai, (a0, a1) in enumerate(blocks):
        for (b0, b1) in blocks[ai:]:
            d = cdist(seqs[a0:a1], seqs[b0:b1], scorer=Levenshtein.distance,
                      dtype=np.int32, workers=workers)
            D[a0:a1, b0:b1] = d
            D[b0:b1, a0:a1] = d.T
            prog.update(lens[a0:a1].sum() * lens[b0:b1].sum())
    return D


def dsk_gram(docs, dist: str = "levenshtein", type: str = "linear", gamma: float = 1.0,
             degree: float = 1.0, granularity: str = "char", normalize: bool = True,
             verbose: bool = False, label: str = "dsk", workers: int = -1):
    """Distance Substitution kernel Gram matrix from Levenshtein distances (linear, poly, neg or rbf)."""
    if dist != "levenshtein":
        raise ValueError("only the Levenshtein distance is implemented")
    if granularity == "char":
        seqs = as_strings(docs)
    elif granularity == "token":
        seqs = [list(d) for d in docs]
    else:
        raise ValueError(granularity)
    t0 = time.perf_counter()
    K = levenshtein_matrix(seqs, verbose=verbose, label=label, workers=workers)
    lens = np.array([len(s) for s in seqs], dtype=float)
    if type in ("linear", "poly"):
        # in place: K <- 0.5 (|x|^2 + |y|^2 - d^2)
        np.square(K, out=K)
        K *= -0.5
        sq = 0.5 * lens ** 2
        K += sq[:, None]
        K += sq[None, :]
        if type == "poly":
            K *= gamma
            K += 1.0
            np.power(K, degree, out=K)
    elif type == "neg":
        np.power(K, degree, out=K)
        K *= -1.0
    elif type == "rbf":
        np.square(K, out=K)
        K *= -gamma
        np.exp(K, out=K)
    else:
        raise ValueError(f"unknown substitution type {type!r}")
    if normalize:
        if type == "neg":
            raise ValueError("l2 normalisation is undefined for the 'neg' substitution "
                             "(k(x,x) = 0); use normalize=False")
        normalize_gram(K)
    if verbose:
        print(f"    [{label}] done in {time.perf_counter() - t0:.1f}s", flush=True)
    return K
