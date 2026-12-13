# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
import numpy as np

from semkernels.topics import GibbsLDA, topic_sequences


def synthetic_corpus(seed=0, n_docs=60, doc_len=40):
    rng = np.random.default_rng(seed)
    a = [f"a{i}" for i in range(10)]
    b = [f"b{i}" for i in range(10)]
    docs, labels = [], []
    for d in range(n_docs):
        vocab = a if d % 2 == 0 else b
        docs.append(list(rng.choice(vocab, size=doc_len)))
        labels.append(d % 2)
    return docs, np.array(labels)


def test_gibbs_lda_recovers_planted_topics():
    docs, labels = synthetic_corpus()
    lda = GibbsLDA(2, n_iter=100, seed=1).fit(docs)
    dom = lda.doc_topic_.argmax(axis=1)
    agree = max((dom == labels).mean(), (dom != labels).mean())
    assert agree == 1.0
    assert np.allclose(lda.doc_topic_.sum(axis=1), 1.0)
    assert np.allclose(lda.topic_word_.sum(axis=1), 1.0)
    tops = lda.top_words(10)
    assert {w[0] for w in tops[0]} in ({"a"}, {"b"})
    # the joint log likelihood should improve from the random start
    assert lda.loglik_[-1][1] > lda.loglik_[0][1] - 1e-6


def test_gibbs_lda_is_deterministic():
    docs, _ = synthetic_corpus(seed=3)
    a = GibbsLDA(3, n_iter=20, seed=7).fit(docs)
    b = GibbsLDA(3, n_iter=20, seed=7).fit(docs)
    assert np.array_equal(a.doc_topic_, b.doc_topic_)


class FakeLDA:
    """Two topics over a 6 word vocabulary."""
    vocab_ = ["oil", "price", "barrel", "corn", "wheat", "said"]
    topic_word_ = np.array([[0.4, 0.3, 0.2, 0.0, 0.0, 0.1],
                            [0.0, 0.1, 0.0, 0.5, 0.3, 0.1]])
    doc_topic_ = np.array([[0.97, 0.03],   # only topic 0 passes mu = 0.05
                           [0.50, 0.50],   # both topics
                           [0.97, 0.03]])  # topic 0, but no topic word present

    def top_words(self, n):
        order = np.argsort(-self.topic_word_, axis=1, kind="stable")[:, :n]
        return [[self.vocab_[i] for i in row] for row in order]


def test_topic_sequence_algorithm1():
    docs = [["oil", "corn", "price", "rise", "oil"],
            ["corn", "oil", "farm", "wheat"],
            ["farm", "rain"]]
    res = topic_sequences(docs, FakeLDA(), n_top_words=3, mu=0.05)
    # doc 0: topic 0 words {oil, price, barrel}; document order and repeats kept
    assert res.sequences[0] == ["oil", "price", "oil"]
    # doc 1: union of both topics' top-3 words
    assert res.sequences[1] == ["corn", "oil", "wheat"]
    # doc 2: no topic word -> falls back to the original document
    assert res.sequences[2] == ["farm", "rain"]
    assert res.stats["n_empty_sequences"] == 1


def test_topic_sequence_topic_order_and_dedup():
    docs = [["price", "oil", "price", "barrel"]]
    lda = FakeLDA()
    lda.doc_topic_ = np.array([[1.0, 0.0]])
    res = topic_sequences(docs, lda, n_top_words=3, mu=0.05, order="topic")
    assert res.sequences[0] == ["oil", "price", "barrel"]
    res = topic_sequences(docs, lda, n_top_words=3, mu=0.05, dedup=True)
    assert res.sequences[0] == ["price", "oil", "barrel"]
