# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Topic sequences: reduce each document to the words of its own topics.

This is Algorithm 1 of TopicStriKer and, equivalently, the topic-space
dataset reduction of Semantic Text Kernels (Algorithm 3):

    T   <- LDA(D, T_w, mu, I)
    D_T <- d1t1, d1t2, ... dntn          (topics of each document, theta >= mu)
    for every word w_d of a document:
        if w_d is one of the top-T_w words of one of the document's topics:
            append w_d to the document's topic sequence T_S

i.e. the topic sequence is the document restricted to the words of its own
topics (word order of the document is preserved).  The reduced sequence is
then fed to the string kernels (Algorithm 2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


@dataclass
class TopicSequenceResult:
    """Topic sequences of a corpus with the selected topics, top words and statistics."""
    sequences: List[List[str]]
    doc_topics: List[np.ndarray]       # topics selected for each document
    top_words: List[List[str]]
    stats: dict


def topic_sequences(tokens: Sequence[Sequence[str]], lda, n_top_words: int,
                    mu: float = 0.05, order: str = "document",
                    dedup: bool = False, fallback: str = "original",
                    theta: np.ndarray | None = None) -> TopicSequenceResult:
    """Reduce every document to its topic sequence.

    order    "document": keep the document's word order (paper text, default).
             "topic":    emit the document's topic words in topic-rank order
                         (alternative reading of the pseudo-code).
    dedup    keep only the first occurrence of each word.
    fallback what to do when no word of a document belongs to its topics:
             "original"  keeps the original document (TopicStriKer),
             "top_topic" keeps the words of the document's most probable
                         topic, possibly none (Semantic Text Kernels),
             "empty"     keeps an empty sequence.
    theta    topic proportions of ``tokens`` (default ``lda.doc_topic_``;
             pass ``lda.transform(tokens)`` for documents LDA was not fit on).
    """
    if order not in ("document", "topic"):
        raise ValueError(order)
    if fallback not in ("original", "top_topic", "empty"):
        raise ValueError(fallback)
    top = lda.top_words(n_top_words)
    top_sets = [frozenset(t) for t in top]
    theta = lda.doc_topic_ if theta is None else np.asarray(theta)
    if theta.shape[0] != len(tokens):
        raise ValueError("theta must have one row per document")
    seqs, sel = [], []
    n_empty = 0
    for d, toks in enumerate(tokens):
        topics = np.flatnonzero(theta[d] >= mu)
        topics = topics[np.argsort(-theta[d, topics], kind="stable")]
        sel.append(topics)
        if order == "document":
            allowed = set()
            for t in topics:
                allowed |= top_sets[t]
            seq = [w for w in toks if w in allowed]
        else:
            present = set(toks)
            seq, seen = [], set()
            for t in topics:
                for w in top[t]:
                    if w in present and w not in seen:
                        seq.append(w)
                        seen.add(w)
        if dedup:
            seq = list(dict.fromkeys(seq))
        if not seq:
            n_empty += 1
            if fallback == "original":
                seq = list(toks)
            elif fallback == "top_topic" and len(toks):
                best = top_sets[int(np.argmax(theta[d]))]
                seq = [w for w in toks if w in best]
        seqs.append(seq)
    orig_tok = np.array([len(t) for t in tokens], dtype=float)
    new_tok = np.array([len(s) for s in seqs], dtype=float)
    orig_chr = np.array([len(" ".join(t)) for t in tokens], dtype=float)
    new_chr = np.array([len(" ".join(s)) for s in seqs], dtype=float)
    stats = {
        "mu": mu, "n_top_words": n_top_words, "order": order, "dedup": dedup,
        "mean_topics_per_doc": float(np.mean([len(s) for s in sel])),
        "n_empty_sequences": n_empty,
        "mean_tokens_original": float(orig_tok.mean()),
        "mean_tokens_topic_seq": float(new_tok.mean()),
        "mean_chars_original": float(orig_chr.mean()),
        "mean_chars_topic_seq": float(new_chr.mean()),
        "token_reduction": float(1 - new_tok.sum() / max(orig_tok.sum(), 1)),
        # pairwise DP kernels cost ~ |s||t|: report the reduction of that cost
        "pairwise_cost_reduction": float(1 - (new_chr.sum() ** 2) / max(orig_chr.sum() ** 2, 1)),
    }
    return TopicSequenceResult(seqs, sel, top, stats)
