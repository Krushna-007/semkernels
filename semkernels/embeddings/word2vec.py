# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Word2Vec document embeddings (STK and TWK papers).

A gensim Word2Vec model is trained on the pre-processed corpus (TWK
additionally fine-tunes it for ``finetune_epochs`` more epochs); a document is
the mean of its word vectors (zero vector if no token is in the vocabulary).

Defaults follow the TWK code; the STK paper used ``vector_size=300,
window=5, min_count=1, sg=0, epochs=20, finetune_epochs=0``.
Needs ``pip install semkernels[gensim]``.
"""
from __future__ import annotations

import numpy as np

from .._utils import SEED
from ..kernels.base import l2_normalize_rows


def train_word2vec(token_docs, vector_size: int = 300, window: int = 5, min_count: int = 2,
                   sg: int = 1, epochs: int = 10, finetune_epochs: int = 5, workers: int = 4,
                   seed: int = SEED, init_vectors: str | None = None):
    """Train (or fine-tune from ``init_vectors``) a gensim Word2Vec model on token lists."""
    from gensim.models import Word2Vec

    model = Word2Vec(vector_size=vector_size, window=window, min_count=min_count, sg=sg,
                     workers=workers, seed=seed)
    model.build_vocab(token_docs)
    if init_vectors:
        # seed in-vocabulary words with pre-trained vectors, keep them trainable
        model.wv.vectors_lockf = np.ones(len(model.wv), dtype=np.float32)
        model.wv.intersect_word2vec_format(init_vectors, binary=init_vectors.endswith((".bin", ".bin.gz")),
                                           lockf=1.0)
    model.train(token_docs, total_examples=model.corpus_count, epochs=epochs)
    if finetune_epochs:
        model.train(token_docs, total_examples=model.corpus_count, epochs=finetune_epochs)
    return model


def document_embeddings(model, token_docs, normalize: bool = True) -> np.ndarray:
    """Mean word vector of every document (rows L2-normalised if ``normalize``)."""
    wv = getattr(model, "wv", model)
    E = np.zeros((len(token_docs), wv.vector_size), dtype=np.float64)
    for i, doc in enumerate(token_docs):
        ids = [wv.key_to_index[w] for w in doc if w in wv.key_to_index]
        if ids:
            E[i] = wv.vectors[ids].mean(axis=0)
    return l2_normalize_rows(E) if normalize else E


def word2vec_embeddings(token_docs, normalize: bool = True, **params) -> np.ndarray:
    """Train Word2Vec on ``token_docs`` and return their document embeddings."""
    return document_embeddings(train_word2vec(token_docs, **params), token_docs, normalize)
