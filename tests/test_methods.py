# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""The TextKernel framework and the three method presets."""
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

from semkernels import (
    SemanticTextKernel,
    TextKernel,
    TopicStringKernel,
    TopicWeightedKernel,
    compute_kernel,
    cross_kernel,
    make_kernel,
)
from semkernels.classify import KernelXGBClassifier, cv_folds, svm_cv
from semkernels.methods import twk_cross, twk_kernel_reference
from semkernels.topics import GibbsLDA, doc_topic_dicts


def corpus(seed=0, n_docs=60, doc_len=30):
    rng = np.random.default_rng(seed)
    vocabs = [[f"a{i}" for i in range(12)], [f"b{i}" for i in range(12)],
              [f"c{i}" for i in range(12)]]
    shared = [f"s{i}" for i in range(6)]
    docs, y = [], []
    for d in range(n_docs):
        k = d % 3
        docs.append(list(rng.choice(vocabs[k] + shared, size=doc_len)))
        y.append(k)
    return docs, np.array(y)


def _assert_valid_gram(K, n):
    assert K.shape == (n, n)
    assert np.allclose(K, K.T)
    assert np.linalg.eigvalsh(K).min() > -1e-8 * max(1.0, np.abs(K).max())


FAST_LDA = {"n_iter": 60}


@pytest.mark.parametrize("kernel", ["sk", "ssk", "wdk", "wk", "jc", "dsk"])
def test_topic_string_kernel(kernel):
    docs, y = corpus()
    m = TopicStringKernel(text_kernel=kernel, n_topics=3, n_top_words=12, lda_params=FAST_LDA,
                          preprocess=None, seed=1)
    K = m.compute(docs)
    if kernel == "dsk":            # Levenshtein substitution kernels need not be PSD
        assert np.allclose(K, K.T)
    else:
        _assert_valid_gram(K, len(docs))
    assert m.stats_["token_reduction"] > 0.05      # shared filler words dropped
    assert np.allclose(K, compute_kernel(kernel, m.sequences_))
    assert svm_cv(K, y, cv_folds(y, 5))["cva"] > 90


@pytest.mark.parametrize("method,params", [
    ("tsk", dict(text_kernel="ssk", n_topics=3, n_top_words=12)),
    ("tsk", dict(text_kernel="jc", n_topics=3, n_top_words=12)),
    ("twk", dict(n_topics=3)),
    ("custom", dict(text_kernel="sk", embedding="tfidf", topic_weighting=True, n_topics=3,
                    topic_reduction=True, n_top_words=12)),
])
def test_transform_is_block_of_joint_kernel(method, params):
    """K(new, train) from transform equals the cross block computed from the
    fitted models, and fit_transform is that kernel on the training set."""
    docs, y = corpus(seed=1)
    tr, te = docs[:45], docs[45:]
    m = make_kernel(method, preprocess=None, lda_params=FAST_LDA, **params)
    Ktr = m.fit_transform(tr)
    Kte = m.transform(te)
    assert Ktr.shape == (45, 45) and Kte.shape == (15, 45)
    _assert_valid_gram(Ktr, 45)
    # transform(new) equals kernel(new, train) with the fitted models
    if not m.topic_reduction and not m.topic_weighting:
        assert np.allclose(Kte, m.kernel(te, tr))
    # text component: cross kernel on the sequences equals the Gram block on joint sequences
    if m.text_kernel is not None:
        seq_te = m._represent(te)["docs"]
        joint = compute_kernel(m.text_kernel, seq_te + m.train_["docs"])
        assert np.allclose(cross_kernel(m.text_kernel, seq_te, m.train_["docs"]), joint[:15, 15:])


def test_train_only_fitting_and_svm_on_new_documents():
    docs, y = corpus(seed=2, n_docs=90)
    tr, te = np.arange(60), np.arange(60, 90)
    for m in (TopicStringKernel(n_topics=3, n_top_words=12, lda_params=FAST_LDA, preprocess=None),
              TopicWeightedKernel(n_topics=3, lda_params=FAST_LDA, preprocess=None)):
        Ktr = m.fit_transform([docs[i] for i in tr])
        assert m.lda_.doc_topic_.shape[0] == 60           # LDA saw the training docs only
        clf = SVC(kernel="precomputed").fit(Ktr, y[tr])
        acc = (clf.predict(m.transform([docs[i] for i in te])) == y[te]).mean()
        assert acc > 0.9


def test_sklearn_pipeline_clone_and_cross_val():
    docs, y = corpus(seed=3)
    pipe = make_pipeline(TopicWeightedKernel(n_topics=3, lda_params=FAST_LDA, preprocess=None),
                         SVC(kernel="precomputed"))
    scores = cross_val_score(pipe, np.array(docs, dtype=object), y, cv=3)
    assert scores.mean() > 0.9
    k = clone(TopicStringKernel(n_topics=7, text_kernel="sk"))
    assert k.n_topics == 7 and k.topic_reduction is True and k.get_params()["text_kernel"] == "sk"
    pipe = make_pipeline(TextKernel(text_kernel="wk", preprocess=None), KernelXGBClassifier(n_estimators=20))
    assert cross_val_score(pipe, np.array(docs, dtype=object), y, cv=3).mean() > 0.85


def test_raw_text_input_uses_preprocessing():
    pytest.importorskip("nltk")
    texts = ["Stocks rallied as the market rose", "The team won the football match",
             "Bank shares fell in the market", "The coach praised the players"]
    m = TextKernel(text_kernel="wk", preprocess="light")
    K = m.fit_transform(texts)
    assert K.shape == (4, 4) and m.train_["docs"][0][0] == "stocks"
    assert m.transform(["market rose"]).shape == (1, 4)


def test_semantic_text_kernel_average_and_precomputed():
    docs, y = corpus(seed=4)
    rng = np.random.default_rng(0)
    E = rng.normal(size=(len(docs), 8)) + 3 * np.eye(3)[y] @ rng.normal(size=(3, 8))
    m = SemanticTextKernel(text_kernel="ssk", embedding="precomputed", preprocess=None)
    K = m.compute(docs, embeddings=E)
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    assert np.allclose(K, 0.5 * compute_kernel("ssk", docs) + 0.5 * En @ En.T)
    _assert_valid_gram(K, len(docs))
    with pytest.raises(ValueError):
        m.compute(docs, embeddings=E[:5])
    # train / test with embeddings passed explicitly
    m.fit(docs[:40], embeddings=E[:40])
    Kte = m.transform(docs[40:], embeddings=E[40:])
    assert np.allclose(Kte, K[40:, :40])
    # lookup by raw text works inside pipelines
    texts = [" ".join(d) for d in docs]
    look = SemanticTextKernel(text_kernel="ssk", embedding="precomputed",
                              preprocess={"preset": "light", "keep_digits": True},
                              embedding_params={"texts": texts, "vectors": E})
    look.fit(texts[:40])
    assert np.allclose(look.transform(texts[40:]), Kte)


def test_semantic_text_kernel_topic_reduction_gibbs():
    docs, y = corpus(seed=5)
    E = np.random.default_rng(1).normal(size=(len(docs), 4))
    m = SemanticTextKernel(text_kernel="sk", embedding="precomputed", topic_reduction=True,
                           n_topics=3, n_top_words=12, lda_backend="gibbs", lda_params=FAST_LDA,
                           preprocess=None)
    K = m.compute(docs, embeddings=E, fit_idx=np.arange(40))
    assert K.shape == (len(docs), len(docs))
    assert m.stats_["mean_tokens_topic_seq"] < m.stats_["mean_tokens_original"]


def test_semantic_text_kernel_word2vec():
    pytest.importorskip("gensim")
    docs, y = corpus(seed=6)
    m = SemanticTextKernel(text_kernel="jc", preprocess=None,
                           embedding_params={"epochs": 5, "workers": 1, "vector_size": 16,
                                             "min_count": 1, "sg": 0, "finetune_epochs": 0})
    _assert_valid_gram(m.fit_transform(docs[:40]), 40)
    assert m.transform(docs[40:]).shape == (20, 40)


def test_topic_weighted_kernel_matches_reference_and_embeddings():
    docs, y = corpus(seed=7)
    m = TopicWeightedKernel(n_topics=3, tau=0.05, topn=5, lda_params=FAST_LDA, preprocess=None)
    K = m.fit_transform(docs)
    ref = twk_kernel_reference(doc_topic_dicts(m.lda_.doc_topic_, 0.05), m.topic_contrib_)
    assert np.allclose(K, ref)
    theta_new = m.lda_.transform(docs[:5])
    from semkernels.topics import filter_topics
    assert np.allclose(m.transform(docs[:5]),
                       twk_cross(filter_topics(theta_new, 0.05), filter_topics(m.lda_.doc_topic_, 0.05),
                                 m.topic_contrib_))
    E = np.random.default_rng(2).normal(size=(len(docs), 4))
    m2 = TopicWeightedKernel(n_topics=3, tau=0.05, topn=5, lda_params=FAST_LDA, preprocess=None,
                             embedding="precomputed")
    K2 = m2.fit_transform(docs, embeddings=E)
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    assert np.allclose(K2 - K, En @ En.T)
    with pytest.raises(ValueError):
        twk_cross(theta_new, theta_new, m.topic_contrib_, E[:5], None)


def test_topic_weighted_kernel_gensim_word2vec():
    pytest.importorskip("gensim")
    docs, y = corpus(seed=8)
    m = TopicWeightedKernel(n_topics=3, embedding="word2vec", lda_backend="gensim",
                            lda_params={"passes": 5, "workers": 1}, preprocess=None,
                            embedding_params={"epochs": 2, "finetune_epochs": 1, "workers": 1,
                                              "vector_size": 16, "min_count": 1})
    _assert_valid_gram(m.fit_transform(docs[:40]), 40)
    assert m.transform(docs[40:]).shape == (20, 40)


def test_weights_and_validation():
    docs, _ = corpus(seed=9, n_docs=12)
    a = TextKernel(text_kernel="wk", embedding="tfidf", preprocess=None)
    parts = a.fit(docs).components_gram()
    assert np.allclose(a.gram(), 0.5 * parts["text"] + 0.5 * parts["embedding"])
    b = TextKernel(text_kernel="wk", embedding="tfidf", preprocess=None,
                   weights={"text": 2.0, "embedding": 1.0})
    assert np.allclose(b.fit_transform(docs), 2 * parts["text"] + parts["embedding"])
    with pytest.raises(ValueError):
        TextKernel(text_kernel=None, preprocess=None).fit(docs)
    with pytest.raises(ValueError):
        TextKernel(weights={"bogus": 1}, preprocess=None).fit(docs)
    with pytest.raises(ValueError):
        TextKernel(embedding="glove", preprocess=None).fit(docs)
    with pytest.raises(RuntimeError):
        TextKernel().transform(docs)


def test_gibbs_lda_transform_recovers_topics():
    docs, y = corpus(seed=10)
    lda = GibbsLDA(3, n_iter=80, seed=0).fit(docs[:45])
    before = lda.topic_word_.copy()
    theta = lda.transform(docs[45:], n_iter=30)
    assert np.array_equal(before, lda.topic_word_)
    assert np.allclose(theta.sum(axis=1), 1.0)
    fit_dom = lda.doc_topic_.argmax(axis=1)
    mapping = {k: np.bincount(fit_dom[y[:45] == k]).argmax() for k in range(3)}
    pred = theta.argmax(axis=1)
    assert np.mean([mapping[k] == p for k, p in zip(y[45:], pred)]) > 0.9
    assert np.allclose(lda.transform([["zzz"]]), 1 / 3)


def test_gensim_lda_interface():
    pytest.importorskip("gensim")
    from semkernels.topics import GensimLDA
    docs, _ = corpus(seed=11)
    lda = GensimLDA(3, passes=5, workers=1).fit(docs)
    assert lda.doc_topic_.shape == (len(docs), 3)
    assert lda.topic_word_.shape == (3, len(lda.vocab_))
    assert len(lda.top_words(4)[0]) == 4
    assert np.allclose(lda.transform(docs[:3]).sum(axis=1), 1.0)


def test_stk_preset_word2vec_defaults_only_for_word2vec():
    docs, y = corpus(n_docs=30)
    stk = SemanticTextKernel(preprocess=None, text_kernel="jc", embedding="tfidf")
    assert stk._embedding_params() == {}
    K = stk.fit_transform(docs)
    _assert_valid_gram(K, 30)
    w2v = SemanticTextKernel(embedding_params={"epochs": 3})
    p = w2v._embedding_params()
    assert p["vector_size"] == 300 and p["sg"] == 0 and p["epochs"] == 3
    assert clone(w2v).get_params()["embedding_params"] == {"epochs": 3}
