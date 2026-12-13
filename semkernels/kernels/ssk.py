# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""String Subsequence Kernel (SSK) of Lodhi et al. (2002), JMLR 2:419-444.

    K_n(s, t) = sum_{u in A^n} phi_u(s) phi_u(t),
    phi_u(s)  = sum_{i : s[i] = u} lambda^{l(i)},   l(i) = i_n - i_1 + 1.

This is the quantity computed by Harry's ``kern_subsequence`` (K_n for
``length = n``).  Four back-ends are provided (all verified against a
brute-force enumeration in tests/test_kernels.py):

``dp``        Lodhi et al.'s O(n |s| |t|) recursion, evaluated for every pair
              (any n, any alphabet; all lengths 1..n in one pass):
                  K'_0(s, t)   = 1
                  K''_i(sx, tz) = lambda K''_i(sx, t) + [x = z] lambda^2 K'_{i-1}(s, t)
                  K'_i(sx, t)   = lambda K'_i(s, t) + K''_i(sx, t)
                  K_i(s, t)     = lambda^2 sum_{p,q: s_p = t_q} K'_{i-1}(s[:p-1], t[:q-1])

``features``  explicit feature map.  For a small alphabet A (pre-processed
              text has 27 symbols: a-z and space) and small n, phi(s) is a
              dense |A|^n vector computed with the recursion
                  G_k(p) = lambda G_k(p-1) + [s_p = u_k] lambda G_{k-1}(p-1),  G_0 = 1
                  phi_u += [s_p = u_n] lambda G_{n-1}(p-1)
              in O(|s| |A|^{n-1}) per document, and K = Phi Phi^T is one BLAS
              call.  For n = 3 this is orders of magnitude faster than the
              pairwise DP and gives the same values (up to float rounding).

``sparse``    sparse explicit feature map for large alphabets (word tokens,
              n <= 3): every index tuple with weight lambda^span >= 1e-30 is
              enumerated per document; lighter tuples (far below float64
              resolution relative to any self-similarity) are skipped.

``grid``      the exact DP of ``dp`` restricted to positions whose symbol
              occurs in the other sequence (from the Semantic Text Kernels
              code); the fastest exact choice for word tokens, lengths >= 2.

``auto`` (default) uses ``features`` when |A|^n <= max_features and the
feature matrix fits in ``max_feature_bytes``, else ``sparse`` for n <= 3 and
lambda <= 0.2 when its estimated peak memory (:func:`ssk_sparse_bytes`) fits in
``max_feature_bytes``, else ``grid`` for token granularity, else ``dp``.
"""
from __future__ import annotations

import time

import numba
import numpy as np
from numba import njit, prange

from .base import Progress, encode, normalize_gram

_TINY = 1e-250  # flush-to-zero threshold (avoids denormal slow-downs)


# --------------------------------------------------------------------------- DP
@njit(cache=True, fastmath=True)
def ssk_dp_pair(s, t, n, lam, out):
    """out[i] = K_{i+1}(s, t), i < n."""
    L = t.shape[0]
    lam2 = lam * lam
    prev = np.zeros((L + 1, n))
    cur = np.zeros((L + 1, n))
    for b in range(L + 1):
        prev[b, 0] = 1.0
        cur[b, 0] = 1.0
    kpp = np.zeros(n)
    for i in range(n):
        out[i] = 0.0
    for a in range(s.shape[0]):
        x = s[a]
        for i in range(n):
            kpp[i] = 0.0
        for b in range(1, L + 1):
            if t[b - 1] == x:
                for i in range(n):
                    out[i] += lam2 * prev[b - 1, i]
                for i in range(1, n):
                    kv = lam * kpp[i] + lam2 * prev[b - 1, i - 1]
                    kpp[i] = kv
                    cur[b, i] = lam * prev[b, i] + kv
            else:
                for i in range(1, n):
                    kv = lam * kpp[i]
                    if kv < _TINY:
                        kv = 0.0
                    kpp[i] = kv
                    c = lam * prev[b, i] + kv
                    if c < _TINY:
                        c = 0.0
                    cur[b, i] = c
        tmp = prev
        prev = cur
        cur = tmp


@njit(cache=True)
def ssk_pair(s, t, n, lam):
    """K_1..K_n for a single pair of int32 symbol arrays."""
    out = np.empty(n)
    ssk_dp_pair(s, t, n, lam, out)
    return out


@njit(parallel=True, cache=True)
def _ssk_dp_pairs(data, offsets, pi, pj, n, lam, levels, K):
    for k in prange(pi.shape[0]):
        i = pi[k]
        j = pj[k]
        out = np.empty(n)
        ssk_dp_pair(data[offsets[i]:offsets[i + 1]], data[offsets[j]:offsets[j + 1]], n, lam, out)
        for li in range(levels.shape[0]):
            v = out[levels[li] - 1]
            K[li, i, j] = v
            K[li, j, i] = v


def _ssk_dp(data, offsets, want, lam, verbose, label, seed=0):
    """Pairwise DP over all pairs i <= j (shuffled, dynamically scheduled)."""
    N = offsets.shape[0] - 1
    nmax = max(want)
    lens = np.diff(offsets).astype(float)
    pi, pj = np.triu_indices(N)
    perm = np.random.default_rng(seed).permutation(pi.shape[0])
    pi = pi[perm].astype(np.int64)
    pj = pj[perm].astype(np.int64)
    cost = (lens[pi] + 1) * (lens[pj] + 1)
    K = np.zeros((len(want), N, N))
    levels = np.asarray(want, dtype=np.int64)
    n_chunks = int(min(max(1, pi.shape[0] // 4000), 100))
    cuts = np.linspace(0, pi.shape[0], n_chunks + 1).astype(np.int64)
    prog = Progress(cost.sum(), f"{label} dp n={nmax} lambda={lam}", enabled=verbose)
    old = numba.get_parallel_chunksize()
    numba.set_parallel_chunksize(16)
    try:
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            _ssk_dp_pairs(data, offsets, pi[c0:c1], pj[c0:c1], nmax, float(lam), levels, K)
            prog.update(cost[c0:c1].sum())
    finally:
        numba.set_parallel_chunksize(old)
    return {L: K[k] for k, L in enumerate(want)}


# --------------------------------------------------------------- feature map
@njit(cache=True, fastmath=True)
def _ssk_phi_doc(s, A, n, lam, phi):
    """Accumulate the SSK feature vector of one document (symbols 0..A-1)
    into ``phi`` (length A**n, index = u_n * A^{n-1} + index(u_1..u_{n-1}))."""
    # G_k for k = 1..n-1 stored back to back; G_k has A**k entries
    sizes = np.empty(n, dtype=np.int64)
    offs = np.zeros(n + 1, dtype=np.int64)
    sizes[0] = 1
    for k in range(1, n):
        sizes[k] = sizes[k - 1] * A
        offs[k + 1] = offs[k] + sizes[k]
    G = np.zeros(offs[n] + 1)
    An1 = sizes[n - 1]
    for p in range(s.shape[0]):
        c = s[p]
        # phi_u += lambda * G_{n-1}[u'] for u = u' c   (uses G at p-1)
        if n == 1:
            phi[c] += lam
        else:
            base = c * An1
            g0 = offs[n - 1]
            for u in range(An1):
                phi[base + u] += lam * G[g0 + u]
        # G_k(p) = lambda G_k(p-1) + [s_p = u_k] lambda G_{k-1}(p-1), k = n-1..1
        for k in range(n - 1, 0, -1):
            gk = offs[k]
            for u in range(sizes[k]):
                v = lam * G[gk + u]
                if v < _TINY:
                    v = 0.0
                G[gk + u] = v
            if k == 1:
                G[gk + c] += lam
            else:
                gkm1 = offs[k - 1]
                base = gk + c * sizes[k - 1]
                for u in range(sizes[k - 1]):
                    G[base + u] += lam * G[gkm1 + u]


@njit(parallel=True, cache=True)
def _ssk_phi_all(data, offsets, A, n, lam, Phi):
    N = offsets.shape[0] - 1
    for i in prange(N):
        _ssk_phi_doc(data[offsets[i]:offsets[i + 1]], A, n, lam, Phi[i])


def ssk_feature_matrix(data, offsets, A, n, lam):
    """Explicit SSK feature vectors of all documents (alphabet size ``A``, length ``n``, decay ``lam``)."""
    Phi = np.zeros((offsets.shape[0] - 1, A ** n))
    old = numba.get_parallel_chunksize()
    numba.set_parallel_chunksize(4)
    try:
        _ssk_phi_all(data, offsets, A, n, float(lam), Phi)
    finally:
        numba.set_parallel_chunksize(old)
    return Phi


@njit(parallel=True, cache=True)
def _mirror_lower(K):
    """Copy the lower triangle into the upper triangle, in place."""
    N = K.shape[0]
    for i in prange(N):
        for j in range(i + 1, N):
            K[i, j] = K[j, i]


def _gram_from_features(Phi):
    from scipy.linalg.blas import dsyrk
    if Phi.shape[0] < 2000:
        return Phi @ Phi.T
    # Phi.T is Fortran-contiguous, so no copy is made; with trans=1 dsyrk
    # computes Phi Phi^T (half the flops of a GEMM) into the upper triangle of
    # a Fortran array, whose transpose is a C array with a valid lower triangle.
    K = dsyrk(1.0, Phi.T, trans=1).T
    _mirror_lower(K)
    return K


def _ssk_features(data, offsets, want, lam, verbose, label):
    syms, compact = np.unique(data, return_inverse=True)
    A = int(syms.shape[0]) if syms.shape[0] else 1
    compact = compact.astype(np.int64)
    out = {}
    for L in want:
        t0 = time.perf_counter()
        Phi = ssk_feature_matrix(compact, offsets, A, L, lam)
        out[L] = _gram_from_features(Phi)
        del Phi
        if verbose:
            print(f"    [{label}] features n={L} (|A|={A}, {A ** L} dims) "
                  f"{time.perf_counter() - t0:.1f}s", flush=True)
    return out


# ------------------------------------------------- sparse feature map (tokens)
@njit(cache=True)
def _sparse_count(data, offsets, n, span):
    """Number of index tuples of length n with i_n - i_1 + 1 <= span, per document."""
    N = offsets.shape[0] - 1
    cnt = np.zeros(N, dtype=np.int64)
    for d in range(N):
        L = offsets[d + 1] - offsets[d]
        c = 0
        for j in range(L):
            lo = max(0, j - span + 1)
            w = j - lo  # number of possible first indices before j
            if n == 1:
                c += 1
            elif n == 2:
                c += w
            else:  # n == 3: choose first index i in [lo, j), middle in (i, j)
                c += w * (w - 1) // 2
        cnt[d] = c
    return cnt


@njit(parallel=True, cache=True)
def _sparse_fill(data, offsets, n, span, V, pw, starts, keys, vals):
    N = offsets.shape[0] - 1
    for d in prange(N):
        s = data[offsets[d]:offsets[d + 1]]
        c = starts[d]
        for j in range(s.shape[0]):
            lo = max(0, j - span + 1)
            if n == 1:
                keys[c] = s[j]
                vals[c] = pw[1]
                c += 1
            elif n == 2:
                for i in range(lo, j):
                    keys[c] = s[i] * V + s[j]
                    vals[c] = pw[j - i + 1]
                    c += 1
            else:
                for i in range(lo, j):
                    for k in range(i + 1, j):
                        keys[c] = (s[i] * V + s[k]) * V + s[j]
                        vals[c] = pw[j - i + 1]
                        c += 1


@njit(parallel=True, cache=True)
def _sparse_aggregate(starts, keys, vals, out_counts):
    """Sort each document's keys and sum duplicate features in place."""
    N = starts.shape[0] - 1
    for d in prange(N):
        a, b = starts[d], starts[d + 1]
        if b <= a:
            out_counts[d] = 0
            continue
        order = np.argsort(keys[a:b], kind="mergesort")
        k_sorted = keys[a:b][order]
        v_sorted = vals[a:b][order]
        m = 0
        for t in range(b - a):
            if t > 0 and k_sorted[t] == k_sorted[t - 1]:
                v_sorted[m - 1] += v_sorted[t]
            else:
                k_sorted[m] = k_sorted[t]
                v_sorted[m] = v_sorted[t]
                m += 1
        keys[a:a + m] = k_sorted[:m]
        vals[a:a + m] = v_sorted[:m]
        out_counts[d] = m


def ssk_sparse_features(data, offsets, n, lam, cutoff=1e-30):
    """Sparse SSK feature matrix for large alphabets (word tokens).

    Index tuples whose weight lambda^{span} is below ``cutoff`` are skipped;
    for lambda = 0.1 this keeps every tuple spanning at most 30 tokens.  The
    dropped mass is < cutoff per tuple, i.e. far below float64 resolution
    relative to the self-similarities, so the Gram matrix equals the exact one
    to machine precision in practice.
    """
    import scipy.sparse as sp

    if not 1 <= n <= 3:
        raise ValueError("sparse SSK features support n <= 3")
    span = _sparse_span(n, lam, cutoff)
    syms, comp = np.unique(data, return_inverse=True)
    V = np.int64(max(len(syms), 1))
    if float(V) ** n >= 2 ** 62:
        raise ValueError("vocabulary too large for int64 feature keys")
    comp = comp.astype(np.int64)
    pw = lam ** np.arange(span + 2, dtype=np.float64)
    cnt = _sparse_count(comp, offsets, n, span)
    starts = np.zeros(len(cnt) + 1, dtype=np.int64)
    np.cumsum(cnt, out=starts[1:])
    keys = np.empty(starts[-1], dtype=np.int64)
    vals = np.empty(starts[-1], dtype=np.float64)
    _sparse_fill(comp, offsets, n, span, V, pw, starts, keys, vals)
    m = np.empty(len(cnt), dtype=np.int64)
    _sparse_aggregate(starts, keys, vals, m)
    indptr = np.zeros(len(cnt) + 1, dtype=np.int64)
    np.cumsum(m, out=indptr[1:])
    sel = np.concatenate([np.arange(starts[d], starts[d] + m[d]) for d in range(len(cnt))]) \
        if len(cnt) else np.zeros(0, dtype=np.int64)
    keys, vals = keys[sel], vals[sel]
    uniq, cols = np.unique(keys, return_inverse=True)
    return sp.csr_matrix((vals, cols.astype(np.int64), indptr), shape=(len(cnt), max(len(uniq), 1)))


# Peak bytes per enumerated index tuple in ssk_sparse_features (keys, values,
# the selection copy and np.unique's temporaries); measured ~72 B, rounded up.
SPARSE_BYTES_PER_TUPLE = 80


def _sparse_span(n, lam, cutoff=1e-30):
    span = int(np.floor(np.log(cutoff) / np.log(lam))) if 0 < lam < 1 else 10 ** 9
    return max(span, n)


def ssk_sparse_bytes(data, offsets, n, lam, cutoff=1e-30) -> float:
    """Estimated peak memory (bytes) of :func:`ssk_sparse_features`.

    Counts the index tuples the sparse back-end would enumerate (cheap: no
    allocation) and multiplies by :data:`SPARSE_BYTES_PER_TUPLE`."""
    if not 1 <= n <= 3:
        return float("inf")
    if data.size == 0:
        return 0.0
    _, comp = np.unique(data, return_inverse=True)
    tuples = _sparse_count(comp.astype(np.int64), offsets, n, _sparse_span(n, lam, cutoff)).sum()
    return float(tuples) * SPARSE_BYTES_PER_TUPLE


def choose_backend(data, offsets, n_docs, want, lam, granularity, max_features, max_feature_bytes):
    """The back-end ``backend="auto"`` uses (see the module docstring)."""
    A = int(np.unique(data).shape[0]) if data.size else 1
    dims = float(A) ** max(want)
    if dims <= max_features and n_docs * dims * 8 <= max_feature_bytes:
        return "features"
    if max(want) <= 3 and 0 < lam <= 0.2 and \
            max(ssk_sparse_bytes(data, offsets, L, lam) for L in want) <= max_feature_bytes:
        return "sparse"
    if granularity == "token" and min(want) >= 2:
        return "grid"
    return "dp"


def _check_sparse_memory(data, offsets, want, lam, max_feature_bytes):
    import warnings
    need = max(ssk_sparse_bytes(data, offsets, L, lam) for L in want)
    if need > max_feature_bytes:
        warnings.warn(f"sparse SSK needs about {need / 1e9:.1f} GB (more than max_feature_bytes="
                      f"{max_feature_bytes / 1e9:.1f} GB); backend='grid' (tokens) or 'dp' "
                      f"uses far less memory", ResourceWarning, stacklevel=3)


def _ssk_sparse(data, offsets, want, lam, verbose, label):
    from .explicit import explicit_gram

    out = {}
    for L in want:
        t0 = time.perf_counter()
        X = ssk_sparse_features(data, offsets, L, lam)
        out[L] = explicit_gram(X)
        if verbose:
            print(f"    [{label}] sparse features n={L} ({X.shape[1]} dims, nnz={X.nnz}) "
                  f"{time.perf_counter() - t0:.1f}s", flush=True)
    return out


# ------------------------------------------------------------------- grid DP
# Exact DP restricted to the grid of positions whose symbols occur in the other
# sequence (ported from the Semantic Text Kernels re-implementation).  Much
# faster than ``dp`` for token sequences over a large vocabulary; computes one
# length per call.
@njit(cache=True)
def _grid_pair(x, y, mark_x, stamp_y, stamp, length, powl, rows, cols, S_prev, S_cur,
              diag_prev, left):
    """Gap-weighted subsequence kernel of order ``length`` between x and y.

    Runs Lodhi et al.'s dynamic programme on the grid restricted to positions
    whose tokens occur in the other sequence.  Skipping a block of rows or
    columns without matches only multiplies the decayed prefix sums by a
    power of lambda, so the result equals Harry's full O(n |x| |y|)
    recursion exactly.  ``stamp_y`` / ``mark_x`` are scratch vocabulary
    arrays: tokens of y are stamped with ``stamp``; mark_x[t] == 1 iff t in x.
    """
    for t in range(y.shape[0]):
        stamp_y[y[t]] = stamp
    p = 0
    for t in range(x.shape[0]):
        if stamp_y[x[t]] == stamp:
            rows[p] = t
            p += 1
    q = 0
    for t in range(y.shape[0]):
        if mark_x[y[t]] == 1:
            cols[q] = t
            q += 1
    if p < length or q < length:
        return 0.0
    L1 = length - 1                    # number of prefix-sum levels needed
    lam2 = powl[2]
    maxpow = powl.shape[0] - 1
    for m in range(L1):
        for l in range(q):
            S_prev[m, l] = 0.0
    kern = 0.0
    for k in range(p):
        r = rows[k]
        dr = r - rows[k - 1] if k > 0 else maxpow
        alpha = powl[min(dr, maxpow)]
        xr = x[r]
        for m in range(L1):
            # running values for this row: left = S_m(k, l-1), diag = S_m(k-1, l-1)
            diag_prev[m] = 0.0
            left[m] = 0.0
        for l in range(q):
            c = cols[l]
            dc = c - cols[l - 1] if l > 0 else maxpow
            beta = powl[min(dc, maxpow)]
            ab = alpha * beta
            match = xr == y[c]
            for m in range(L1):
                up = S_prev[m, l]
                # D_{m+1}(k,l): level-1 term is lambda^2, higher levels use S_m(k-1,l-1)
                if match:
                    if m == 0:
                        d = lam2
                    else:
                        d = ab * diag_prev[m - 1]
                else:
                    d = 0.0
                s = d + alpha * up + beta * left[m] - ab * diag_prev[m]
                if m == L1 - 1 and match:
                    kern += ab * diag_prev[m]       # D_length(k,l)
                S_cur[m, l] = s
                left[m] = s
            for m in range(L1):
                diag_prev[m] = S_prev[m, l]
        for m in range(L1):
            for l in range(q):
                S_prev[m, l] = S_cur[m, l]
    return kern


@njit(parallel=True, cache=True)
def _grid_symmetric(ids, offsets, length, powl, V, maxlen, out):
    """Full symmetric SSK matrix; rows are processed in balanced pairs (i, n-1-i)."""
    n = offsets.shape[0] - 1
    L1 = max(length - 1, 1)
    half = (n + 1) // 2
    for h in prange(half):
        mark_x = np.zeros(V, dtype=np.int8)
        stamp_y = np.zeros(V, dtype=np.int64)
        rows = np.empty(maxlen + 1, dtype=np.int64)
        cols = np.empty(maxlen + 1, dtype=np.int64)
        S_prev = np.empty((L1, maxlen + 1))
        S_cur = np.empty((L1, maxlen + 1))
        dg = np.empty(L1)
        lf = np.empty(L1)
        stamp = 0
        h0 = np.int64(h)
        for which in range(2):
            i = h0 if which == 0 else np.int64(n - 1) - h0
            if which == 1 and i == h0:
                break
            x = ids[offsets[i]:offsets[i + 1]]
            for t in range(x.shape[0]):
                mark_x[x[t]] = 1
            for j in range(i, n):
                y = ids[offsets[j]:offsets[j + 1]]
                if x.shape[0] == 0 or y.shape[0] == 0:
                    v = 1.0 if (x.shape[0] == 0 and y.shape[0] == 0) else 0.0
                else:
                    stamp += 1
                    v = _grid_pair(x, y, mark_x, stamp_y, stamp, length, powl,
                                  rows, cols, S_prev, S_cur, dg, lf)
                out[i, j] = v
                out[j, i] = v
            for t in range(x.shape[0]):
                mark_x[x[t]] = 0


@njit(parallel=True, cache=True)
def _grid_matrix(ids, offsets, row_idx, col_idx, length, powl, V, maxlen, out):
    """out[a, b] = SSK(doc row_idx[a], doc col_idx[b])."""
    nr = row_idx.shape[0]
    nc = col_idx.shape[0]
    L1 = max(length - 1, 1)
    for a in prange(nr):
        i = row_idx[a]
        x = ids[offsets[i]:offsets[i + 1]]
        mark_x = np.zeros(V, dtype=np.int8)
        for t in range(x.shape[0]):
            mark_x[x[t]] = 1
        stamp_y = np.zeros(V, dtype=np.int64)
        rows = np.empty(maxlen + 1, dtype=np.int64)
        cols = np.empty(maxlen + 1, dtype=np.int64)
        S_prev = np.empty((L1, maxlen + 1))
        S_cur = np.empty((L1, maxlen + 1))
        dg = np.empty(L1)
        lf = np.empty(L1)
        for b in range(nc):
            j = col_idx[b]
            y = ids[offsets[j]:offsets[j + 1]]
            if x.shape[0] == 0 or y.shape[0] == 0:
                out[a, b] = 1.0 if (x.shape[0] == 0 and y.shape[0] == 0) else 0.0
                continue
            out[a, b] = _grid_pair(x, y, mark_x, stamp_y, b + 1, length, powl,
                                  rows, cols, S_prev, S_cur, dg, lf)



def _ssk_grid(data, offsets, want, lam, verbose, label):
    N = offsets.shape[0] - 1
    lens = np.diff(offsets)
    maxlen = int(lens.max()) if N else 0
    V = int(data.max()) + 1 if data.size else 1
    powl = lam ** np.arange(max(maxlen, 2) + 2, dtype=np.float64)
    out = {}
    for L in want:
        if L < 2:
            raise ValueError("the 'grid' backend needs subsequence length >= 2")
        t0 = time.perf_counter()
        K = np.empty((N, N))
        _grid_symmetric(data, offsets, int(L), powl, V, maxlen, K)
        # Harry's convention for two empty strings (k = 1) is not used here:
        # empty documents get k = 0 like in the other back-ends.
        empty = np.flatnonzero(lens == 0)
        K[np.ix_(empty, empty)] = 0.0
        out[L] = K
        if verbose:
            print(f"    [{label}] grid n={L} {time.perf_counter() - t0:.1f}s", flush=True)
    return out


# --------------------------------------------------------------------- driver
def ssk_gram(docs, n: int = 3, lam: float = 0.1, granularity: str = "char",
             normalize: bool = True, lengths=None, backend: str = "auto",
             max_features: int = 300_000, max_feature_bytes: float = 4e9,
             verbose: bool = False, label: str = "ssk"):
    """Gram matrix of the SSK.

    docs     list of token lists (joined with single spaces for "char")
    n        subsequence length (ignored if ``lengths`` is given)
    lengths  optional iterable of lengths; a dict {length: K} is then returned
    backend  "auto" | "dp" | "grid" | "features" | "sparse"
    """
    want = sorted(set(int(x) for x in lengths)) if lengths is not None else [int(n)]
    data, offsets = encode(docs, granularity)
    N = len(docs)
    if backend == "auto":
        backend = choose_backend(data, offsets, N, want, lam, granularity, max_features,
                                 max_feature_bytes)
    elif backend == "sparse":
        _check_sparse_memory(data, offsets, want, lam, max_feature_bytes)
    t0 = time.perf_counter()
    if backend == "features":
        Ks = _ssk_features(data, offsets, want, lam, verbose, label)
    elif backend == "sparse":
        Ks = _ssk_sparse(data, offsets, want, lam, verbose, label)
    elif backend == "grid":
        Ks = _ssk_grid(data, offsets, want, lam, verbose, label)
    elif backend == "dp":
        Ks = _ssk_dp(data, offsets, want, lam, verbose, label)
    else:
        raise ValueError(f"unknown backend {backend!r}")
    if normalize:
        for L in want:
            normalize_gram(Ks[L])
    if verbose:
        print(f"    [{label}] {backend} done in {time.perf_counter() - t0:.1f}s", flush=True)
    return Ks if lengths is not None else Ks[want[0]]
