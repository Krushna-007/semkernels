# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Latent Dirichlet Allocation back-ends with one interface.

* :class:`GibbsLDA` - collapsed Gibbs sampling (Griffiths & Steyvers, 2004),
  Numba implementation, deterministic for a given seed (TopicStriKer: "Gibbs
  sampling converged at 300 iterations").  No extra dependency.
* :class:`GensimLDA` - gensim's online variational Bayes ``LdaMulticore``
  (used by Semantic Text Kernels and Topic-Weighted Kernels).  Needs
  ``pip install semkernels[gensim]``.

Both expose after :meth:`fit`:

  ``doc_topic_``   (D x K) topic proportions theta of the training documents
  ``topic_word_``  (K x V) word distributions phi
  ``vocab_``       list of V words
  ``top_words(n)`` the n most probable words of every topic
  ``transform(docs)`` theta for new documents (topics kept fixed)
"""
from __future__ import annotations

import time
from math import lgamma
from typing import List, Sequence

import numpy as np
from numba import njit


@njit(cache=True)
def _init_counts(doc_idx, word_idx, z, ndk, nwk, nk):
    for i in range(z.shape[0]):
        d = doc_idx[i]
        w = word_idx[i]
        k = z[i]
        ndk[d, k] += 1
        nwk[w, k] += 1
        nk[k] += 1


@njit(cache=True)
def _gibbs_sweep(doc_idx, word_idx, z, ndk, nwk, nk, alpha, beta, vbeta, rnd):
    K = nk.shape[0]
    p = np.empty(K)
    inv = np.empty(K)
    for t in range(K):
        inv[t] = 1.0 / (nk[t] + vbeta)
    for i in range(z.shape[0]):
        d = doc_idx[i]
        w = word_idx[i]
        k = z[i]
        ndk[d, k] -= 1
        nwk[w, k] -= 1
        nk[k] -= 1
        inv[k] = 1.0 / (nk[k] + vbeta)
        cum = 0.0
        for t in range(K):
            cum += (ndk[d, t] + alpha) * (nwk[w, t] + beta) * inv[t]
            p[t] = cum
        u = rnd[i] * cum
        k = 0
        while k < K - 1 and p[k] < u:
            k += 1
        z[i] = k
        ndk[d, k] += 1
        nwk[w, k] += 1
        nk[k] += 1
        inv[k] = 1.0 / (nk[k] + vbeta)


@njit(cache=True)
def _log_likelihood(ndk, nwk, nk, nd, alpha, beta):
    """log p(w, z | alpha, beta) of the current state."""
    D, K = ndk.shape
    V = nwk.shape[0]
    ll = K * (lgamma(V * beta) - V * lgamma(beta))
    lg_beta = lgamma(beta)
    for k in range(K):
        ll -= lgamma(nk[k] + V * beta)
    for w in range(V):
        for k in range(K):
            c = nwk[w, k]
            ll += lgamma(c + beta) if c > 0 else lg_beta
    ll += D * (lgamma(K * alpha) - K * lgamma(alpha))
    lg_alpha = lgamma(alpha)
    for d in range(D):
        ll -= lgamma(nd[d] + K * alpha)
        for k in range(K):
            c = ndk[d, k]
            ll += lgamma(c + alpha) if c > 0 else lg_alpha
    return ll


class GibbsLDA:
    """Collapsed Gibbs sampler for LDA.

    Attributes after :meth:`fit`:
      ``doc_topic_``  (D x K) posterior mean topic proportions theta
      ``topic_word_`` (K x V) posterior mean word distributions phi
      ``vocab_``      list of V words
      ``loglik_``     list of (iteration, log p(w, z))
    """

    def __init__(self, n_topics: int, n_iter: int = 300,
                 alpha: float = 0.1, beta: float = 0.01,
                 seed: int = 0, log_every: int = 10, verbose: bool = False):
        self.n_topics = int(n_topics)
        self.n_iter = int(n_iter)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.seed = int(seed)
        self.log_every = int(log_every)
        self.verbose = verbose

    def fit(self, docs: Sequence[Sequence[str]]) -> "GibbsLDA":
        """Fit the topic model on token lists."""
        t0 = time.perf_counter()
        vocab: dict = {}
        doc_idx, word_idx = [], []
        for d, toks in enumerate(docs):
            for w in toks:
                wid = vocab.setdefault(w, len(vocab))
                doc_idx.append(d)
                word_idx.append(wid)
        D, V, K = len(docs), len(vocab), self.n_topics
        doc_idx = np.asarray(doc_idx, dtype=np.int64)
        word_idx = np.asarray(word_idx, dtype=np.int64)
        rng = np.random.default_rng(self.seed)
        z = rng.integers(0, K, size=word_idx.shape[0]).astype(np.int64)
        ndk = np.zeros((D, K), dtype=np.int64)
        nwk = np.zeros((V, K), dtype=np.int64)
        nk = np.zeros(K, dtype=np.int64)
        _init_counts(doc_idx, word_idx, z, ndk, nwk, nk)
        nd = ndk.sum(axis=1)
        self.loglik_ = []
        for it in range(1, self.n_iter + 1):
            rnd = rng.random(z.shape[0])
            _gibbs_sweep(doc_idx, word_idx, z, ndk, nwk, nk,
                         self.alpha, self.beta, V * self.beta, rnd)
            if self.log_every and (it % self.log_every == 0 or it == self.n_iter):
                ll = _log_likelihood(ndk, nwk, nk, nd, self.alpha, self.beta)
                self.loglik_.append((it, float(ll)))
                if self.verbose:
                    print(f"[lda] iter {it:4d}  log-likelihood {ll:.4e}")
        self.vocab_ = [None] * V
        for w, i in vocab.items():
            self.vocab_[i] = w
        self.word2id_ = vocab
        self.doc_topic_ = (ndk + self.alpha) / (nd[:, None] + K * self.alpha)
        self.topic_word_ = ((nwk + self.beta) / (nk[None, :] + V * self.beta)).T.copy()
        self.n_tokens_ = int(word_idx.shape[0])
        self.fit_time_ = time.perf_counter() - t0
        return self

    def transform(self, docs: Sequence[Sequence[str]], n_iter: int | None = None,
                  burn_in: float = 0.5, seed: int | None = None) -> np.ndarray:
        """Topic proportions of unseen documents by Gibbs sampling with the
        topic-word distributions held fixed ("fold-in"); the fitted model is
        not modified.  Unknown words are ignored (a document without known
        words gets the prior mean 1/K).  theta is averaged over the sweeps
        after ``burn_in * n_iter`` (default ``n_iter``: the fit's).
        Deterministic for a given seed."""
        if not hasattr(self, "topic_word_"):
            raise RuntimeError("call fit() before transform()")
        n_iter = self.n_iter if n_iter is None else int(n_iter)
        seed = self.seed if seed is None else int(seed)
        K = self.n_topics
        doc_idx, word_idx = [], []
        for d, toks in enumerate(docs):
            for w in toks:
                wid = self.word2id_.get(w)
                if wid is not None:
                    doc_idx.append(d)
                    word_idx.append(wid)
        D = len(docs)
        doc_idx = np.asarray(doc_idx, dtype=np.int64)
        word_idx = np.asarray(word_idx, dtype=np.int64)
        rng = np.random.default_rng(seed)
        z = rng.integers(0, K, size=word_idx.shape[0]).astype(np.int64)
        ndk = np.zeros((D, K), dtype=np.int64)
        np.add.at(ndk, (doc_idx, z), 1)
        nd = ndk.sum(axis=1)
        phi = np.ascontiguousarray(self.topic_word_.T)  # V x K
        start = min(int(burn_in * n_iter), max(n_iter - 1, 0))
        acc = np.zeros((D, K))
        n_acc = 0
        for it in range(n_iter):
            _foldin_sweep(doc_idx, word_idx, z, ndk, phi, self.alpha, rng.random(z.shape[0]))
            if it >= start:
                acc += ndk
                n_acc += 1
        mean_counts = acc / n_acc if n_acc else ndk.astype(float)
        return (mean_counts + self.alpha) / (nd[:, None] + K * self.alpha)

    def top_words(self, n_top_words: int) -> List[List[str]]:
        """The ``n_top_words`` most probable words of each topic."""
        return top_words(self, n_top_words)


@njit(cache=True)
def _foldin_sweep(doc_idx, word_idx, z, ndk, phi, alpha, rnd):
    K = phi.shape[1]
    p = np.empty(K)
    for i in range(z.shape[0]):
        d = doc_idx[i]
        w = word_idx[i]
        ndk[d, z[i]] -= 1
        cum = 0.0
        for t in range(K):
            cum += (ndk[d, t] + alpha) * phi[w, t]
            p[t] = cum
        u = rnd[i] * cum
        k = 0
        while k < K - 1 and p[k] < u:
            k += 1
        z[i] = k
        ndk[d, k] += 1


def top_words(lda, n_top_words: int) -> List[List[str]]:
    """The ``n_top_words`` most probable words of every topic of a fitted model."""
    order = np.argsort(-lda.topic_word_, axis=1, kind="stable")[:, :n_top_words]
    return [[lda.vocab_[i] for i in row] for row in order]


class GensimLDA:
    """Wrapper around gensim's ``LdaMulticore`` with the :class:`GibbsLDA`
    interface.  Defaults follow the TWK code (dictionary ``filter_extremes``
    with no_below=2, no_above=0.5); pass ``no_below=1, no_above=1.0`` to keep
    the full vocabulary as the STK code does."""

    def __init__(self, n_topics: int, passes: int = 10, iterations: int = 100,
                 no_below: int = 1, no_above: float = 1.0, chunksize: int = 2000,
                 workers: int | None = None, seed: int = 42):
        self.n_topics = int(n_topics)
        self.passes = passes
        self.iterations = iterations
        self.no_below = no_below
        self.no_above = no_above
        self.chunksize = chunksize
        self.workers = workers
        self.seed = seed

    def fit(self, docs: Sequence[Sequence[str]]) -> "GensimLDA":
        """Fit the topic model on token lists."""
        import os

        from gensim.corpora import Dictionary
        from gensim.models import LdaMulticore

        t0 = time.perf_counter()
        dictionary = Dictionary(docs)
        if self.no_below > 1 or self.no_above < 1.0:
            dictionary.filter_extremes(no_below=self.no_below, no_above=self.no_above, keep_n=None)
        corpus = [dictionary.doc2bow(d) for d in docs]
        workers = self.workers or max(1, (os.cpu_count() or 2) - 1)
        self.model_ = LdaMulticore(corpus=corpus, id2word=dictionary, num_topics=self.n_topics,
                                   passes=self.passes, iterations=self.iterations,
                                   chunksize=self.chunksize, workers=workers,
                                   random_state=self.seed, eval_every=None)
        self.dictionary_ = dictionary
        self.vocab_ = [dictionary[i] for i in range(len(dictionary))]
        self.word2id_ = dict(dictionary.token2id)
        self.topic_word_ = self.model_.get_topics()
        self.doc_topic_ = self._infer(corpus)
        self.fit_time_ = time.perf_counter() - t0
        return self

    def _infer(self, corpus, chunk: int = 2000) -> np.ndarray:
        out = np.zeros((len(corpus), self.n_topics))
        for s in range(0, len(corpus), chunk):
            gamma, _ = self.model_.inference(corpus[s:s + chunk])
            out[s:s + chunk] = gamma / gamma.sum(axis=1, keepdims=True)
        return out

    def transform(self, docs: Sequence[Sequence[str]]) -> np.ndarray:
        """Topic proportions of (possibly unseen) token lists."""
        return self._infer([self.dictionary_.doc2bow(d) for d in docs])

    def top_words(self, n_top_words: int) -> List[List[str]]:
        """The ``n_top_words`` most probable words of each topic."""
        return top_words(self, n_top_words)


def make_lda(n_topics: int, backend: str = "gibbs", **params):
    """``backend``: "gibbs" (:class:`GibbsLDA`) or "gensim" (:class:`GensimLDA`)."""
    if backend == "gibbs":
        return GibbsLDA(n_topics, **params)
    if backend == "gensim":
        return GensimLDA(n_topics, **params)
    raise ValueError(f"unknown LDA backend {backend!r}")
