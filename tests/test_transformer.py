# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Transformer embedding path, with a tiny randomly initialised BERT saved locally.

No network access is needed: the model and its word-level vocabulary are built
in a temporary directory.  Skipped when torch / transformers are not installed.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from semkernels import SemanticTextKernel, TextKernel, TopicWeightedKernel  # noqa: E402
from semkernels.embeddings import transformer as tr  # noqa: E402

WORDS = ([f"a{i}" for i in range(10)] + [f"b{i}" for i in range(10)]
         + [f"c{i}" for i in range(10)])


def corpus(n_docs=24, doc_len=12, seed=0):
    rng = np.random.default_rng(seed)
    docs, y = [], []
    for d in range(n_docs):
        k = d % 3
        docs.append(" ".join(rng.choice(WORDS[10 * k:10 * k + 10], size=doc_len)))
        y.append(k)
    return docs, np.array(y)


@pytest.fixture(scope="module")
def tiny_bert(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-bert")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
    (path / "vocab.txt").write_text("\n".join(vocab) + "\n")
    tok = transformers.BertTokenizer(str(path / "vocab.txt"), do_lower_case=True)
    tok.save_pretrained(str(path))
    cfg = transformers.BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                                  num_attention_heads=2, intermediate_size=32,
                                  max_position_embeddings=64)
    torch.manual_seed(0)
    transformers.BertModel(cfg).save_pretrained(str(path))
    return str(path)


@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_pretrained_embeddings_shape(tiny_bert, pooling):
    docs, _ = corpus(n_docs=7)
    E = tr.pretrained_embeddings(tiny_bert, docs, max_length=32, batch_size=3, bf16=False,
                                 pooling=pooling)
    assert E.shape == (7, 16)
    assert np.isfinite(E).all()
    # batching and length sorting must not change a document's vector
    E1 = tr.pretrained_embeddings(tiny_bert, docs[:1], max_length=32, bf16=False, pooling=pooling)
    assert np.allclose(E[0], E1[0], atol=1e-5)


def test_bad_pooling(tiny_bert):
    with pytest.raises(ValueError, match="pooling"):
        tr.pretrained_embeddings(tiny_bert, ["a1 a2"], pooling="max")


def test_frozen_transformer_kernel(tiny_bert):
    docs, y = corpus()
    k = TextKernel(preprocess="light", text_kernel=None, embedding="transformer",
                   embedding_params={"model_name": tiny_bert, "max_length": 32})
    K = k.fit_transform(docs[:18])
    assert K.shape == (18, 18)
    assert np.allclose(K, K.T, atol=1e-6)
    assert np.allclose(np.diag(K), 1.0, atol=1e-5)
    Kx = k.transform(docs[18:])
    assert Kx.shape == (6, 18)
    # K(new, train) rows equal the matching rows of the joint Gram matrix
    k_all = TextKernel(preprocess="light", text_kernel=None, embedding="transformer",
                       embedding_params={"model_name": tiny_bert, "max_length": 32})
    K_all = k_all.fit_transform(docs)
    assert np.allclose(Kx, K_all[18:, :18], atol=1e-5)


def test_stk_with_cls_vectors(tiny_bert):
    docs, y = corpus()
    stk = SemanticTextKernel(preprocess="light", text_kernel="jc", embedding="transformer",
                             embedding_params={"model_name": tiny_bert, "pooling": "cls",
                                               "max_length": 32})
    model = make_pipeline(stk, SVC(kernel="precomputed")).fit(docs[:18], y[:18])
    assert model.predict(docs[18:]).shape == (6,)


def test_finetuned_twk(tiny_bert):
    docs, y = corpus()
    twk = TopicWeightedKernel(preprocess="light", n_topics=3, lda_params={"n_iter": 30},
                              embedding="transformer",
                              embedding_params={"model_name": tiny_bert, "finetune": True,
                                                "epochs": 1, "batch_size": 8, "max_length": 32,
                                                "bf16": False})
    K = twk.fit(docs[:18], y[:18]).gram()
    assert K.shape == (18, 18)
    assert np.linalg.eigvalsh(K).min() > -1e-6
    assert hasattr(twk, "encoder_")
    assert twk.transform(docs[18:]).shape == (6, 18)


def test_finetune_needs_labels(tiny_bert):
    docs, _ = corpus()
    k = TextKernel(preprocess="light", text_kernel=None, embedding="transformer",
                   embedding_params={"model_name": tiny_bert, "finetune": True})
    with pytest.raises(ValueError, match="labels"):
        k.fit(docs)


def test_finetune_config_tag():
    cfg = tr.FinetuneConfig(model_name="bert-base-uncased", epochs=1)
    assert "bert-base-uncased" in cfg.tag()
    assert cfg.to_dict()["epochs"] == 1
