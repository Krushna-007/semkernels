# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
import math
import random
from collections import Counter

import numpy as np
import pytest
import reference as ref

from semkernels.kernels import dsk_gram, spectrum_gram, ssk_gram, wdk_gram, word_gram
from semkernels.kernels.base import encode
from semkernels.kernels.ssk import ssk_pair
from semkernels.kernels.wdk import wdk_pair


def random_docs(n_docs, seed, alphabet="abcde", max_words=4, max_len=4, allow_empty=True):
    rng = random.Random(seed)
    docs = []
    for _ in range(n_docs):
        n_words = rng.randint(0 if allow_empty else 1, max_words)
        docs.append(["".join(rng.choice(alphabet) for _ in range(rng.randint(1, max_len)))
                     for _ in range(n_words)])
    return docs


# --------------------------------------------------------------------------- SSK
@pytest.mark.parametrize("lam", [0.01, 0.1, 0.5, 0.9])
def test_ssk_pair_matches_feature_map(lam):
    rng = random.Random(1)
    for _ in range(25):
        s = "".join(rng.choice("abc ") for _ in range(rng.randint(0, 9)))
        t = "".join(rng.choice("abc ") for _ in range(rng.randint(0, 9)))
        S = np.frombuffer(s.encode(), dtype=np.uint8).astype(np.int32)
        T = np.frombuffer(t.encode(), dtype=np.uint8).astype(np.int32)
        got = ssk_pair(S, T, 5, lam)
        for n in range(1, 6):
            want = ref.ssk_bruteforce(s, t, n, lam)
            assert got[n - 1] == pytest.approx(want, rel=1e-10, abs=1e-300)


def test_ssk_matches_harry_port():
    rng = random.Random(2)
    for _ in range(20):
        s = "".join(rng.choice("abcd ") for _ in range(rng.randint(1, 12)))
        t = "".join(rng.choice("abcd ") for _ in range(rng.randint(1, 12)))
        S = np.frombuffer(s.encode(), dtype=np.uint8).astype(np.int32)
        T = np.frombuffer(t.encode(), dtype=np.uint8).astype(np.int32)
        got = ssk_pair(S, T, 4, 0.3)
        for n in range(1, 5):
            assert got[n - 1] == pytest.approx(ref.ssk_harry(s, t, n, 0.3), rel=1e-9, abs=1e-300)


def test_ssk_lodhi_example():
    # Lodhi et al. (2002), Sec. 2: K_2("cat", "car") = lambda^4 (common "ca")
    lam = 0.37
    S = np.frombuffer(b"cat", dtype=np.uint8).astype(np.int32)
    T = np.frombuffer(b"car", dtype=np.uint8).astype(np.int32)
    assert ssk_pair(S, T, 2, lam)[1] == pytest.approx(lam ** 4)


@pytest.mark.parametrize("backend", ["dp", "features"])
@pytest.mark.parametrize("granularity", ["char", "token"])
def test_ssk_gram_matches_pairwise(granularity, backend):
    docs = random_docs(23, seed=3)
    lengths = [1, 2, 3, 4]
    Ks = ssk_gram(docs, lengths=lengths, lam=0.4, granularity=granularity,
                  normalize=False, backend=backend, verbose=False)
    seqs = [" ".join(d) for d in docs] if granularity == "char" else docs
    for n in lengths:
        for i in range(len(docs)):
            for j in range(len(docs)):
                want = ref.ssk_bruteforce(seqs[i], seqs[j], n, 0.4)
                assert Ks[n][i, j] == pytest.approx(want, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("lam", [0.1, 0.2])
def test_ssk_sparse_backend_matches_bruteforce(n, lam):
    # long token documents so that the span cut-off is actually exercised
    rng = random.Random(14)
    vocab = [f"w{i}" for i in range(9)]
    docs = [[rng.choice(vocab) for _ in range(rng.randint(0, 45))] for _ in range(9)]
    K = ssk_gram(docs, n=n, lam=lam, granularity="token", backend="sparse",
                 normalize=False, verbose=False)
    for i in range(len(docs)):
        for j in range(len(docs)):
            want = ref.ssk_bruteforce(docs[i], docs[j], n, lam) if n < 3 else \
                float(ssk_pair(np.array([vocab.index(w) for w in docs[i]], dtype=np.int32),
                               np.array([vocab.index(w) for w in docs[j]], dtype=np.int32),
                               n, lam)[n - 1])
            assert K[i, j] == pytest.approx(want, rel=1e-12, abs=1e-25)


@pytest.mark.parametrize("lam", [0.01, 0.1, 0.9])
def test_ssk_backends_agree_on_text(lam):
    words = "the oil price rose crude barrel opec said market share corn wheat".split()
    rng = random.Random(12)
    docs = [[rng.choice(words) for _ in range(rng.randint(1, 30))] for _ in range(19)]
    a = ssk_gram(docs, n=3, lam=lam, backend="dp", verbose=False)
    b = ssk_gram(docs, n=3, lam=lam, backend="features", verbose=False)
    assert np.allclose(a, b, rtol=1e-9, atol=1e-12)


def test_ssk_large_gram_path_uses_syrk_correctly():
    from semkernels.kernels.ssk import _gram_from_features
    rng = np.random.default_rng(0)
    Phi = rng.random((2100, 50))  # >= 2000 rows -> dsyrk + in-place mirror
    K = _gram_from_features(Phi)
    assert K.flags.c_contiguous
    assert np.allclose(K, Phi @ Phi.T)
    assert np.array_equal(K, K.T)


@pytest.mark.parametrize("backend", ["dp", "features"])
def test_ssk_gram_normalized(backend):
    docs = random_docs(15, seed=4, allow_empty=False)
    K = ssk_gram(docs, n=3, lam=0.5, normalize=True, backend=backend, verbose=False)
    raw = ssk_gram(docs, n=3, lam=0.5, normalize=False, backend=backend, verbose=False)
    assert (np.diag(raw) == 0).any()  # some documents are shorter than n
    for i in range(len(docs)):
        for j in range(len(docs)):
            # convention: an object with k(x,x) = 0 gets a unit self-similarity
            want = 1.0 if (i == j and raw[i, i] == 0) else ref.normalize(raw[i, j], raw[i, i], raw[j, j])
            assert K[i, j] == pytest.approx(want)
    assert np.allclose(np.diag(K), 1.0)
    assert np.allclose(K, K.T)


# ----------------------------------------------------------------- spectrum / NGK
@pytest.mark.parametrize("n", [1, 3, 5])
def test_spectrum_gram(n):
    docs = random_docs(20, seed=5)
    K = spectrum_gram(docs, n=n, normalize=False, verbose=False)
    s = [" ".join(d) for d in docs]
    for i in range(len(docs)):
        for j in range(len(docs)):
            assert K[i, j] == pytest.approx(ref.spectrum_bruteforce(s[i], s[j], n))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_spectrum_gram_token_granularity(n):
    docs = random_docs(20, seed=13, max_words=7, max_len=2)
    K = spectrum_gram(docs, n=n, granularity="token", normalize=False, verbose=False)
    for i in range(len(docs)):
        for j in range(len(docs)):
            assert K[i, j] == pytest.approx(ref.spectrum_bruteforce(docs[i], docs[j], n))


def test_explicit_gram_dense_and_sparse_paths():
    # many documents so that some features exceed the dense-column threshold
    rng = random.Random(6)
    vocab = [f"w{i}" for i in range(400)]
    docs = [[rng.choice(vocab[:5]) for _ in range(5)] + [rng.choice(vocab) for _ in range(20)]
            for _ in range(300)]
    K = word_gram(docs, normalize=False, verbose=False)
    C = [Counter(d) for d in docs]
    for i in range(0, 300, 37):
        for j in range(0, 300, 23):
            assert K[i, j] == pytest.approx(sum(v * C[j][w] for w, v in C[i].items()))


def test_word_kernel_normalized_cosine():
    docs = random_docs(12, seed=7, allow_empty=False)
    K = word_gram(docs, verbose=False)
    C = [Counter(d) for d in docs]
    for i in range(12):
        for j in range(12):
            dot = sum(v * C[j][w] for w, v in C[i].items())
            nrm = math.sqrt(sum(v * v for v in C[i].values()) * sum(v * v for v in C[j].values()))
            assert K[i, j] == pytest.approx(dot / nrm)


# --------------------------------------------------------------------------- WDK
@pytest.mark.parametrize("degree,shift", [(1, 0), (3, 0), (5, 0), (3, 2)])
def test_wdk_closed_form_matches_definition(degree, shift):
    rng = random.Random(8)
    for _ in range(200):
        x = "".join(rng.choice("ab") for _ in range(rng.randint(0, 15)))
        y = "".join(rng.choice("ab") for _ in range(rng.randint(0, 15)))
        X = np.frombuffer(x.encode(), dtype=np.uint8).astype(np.int32)
        Y = np.frombuffer(y.encode(), dtype=np.uint8).astype(np.int32)
        assert wdk_pair(X, Y, degree, shift) == pytest.approx(ref.wdk_bruteforce(x, y, degree, shift))


def test_wdk_gram():
    docs = random_docs(17, seed=9)
    K = wdk_gram(docs, degree=3, normalize=False, verbose=False)
    s = [" ".join(d) for d in docs]
    for i in range(len(docs)):
        for j in range(len(docs)):
            assert K[i, j] == pytest.approx(ref.wdk_bruteforce(s[i], s[j], 3))


# --------------------------------------------------------------------------- DSK
@pytest.mark.parametrize("granularity", ["char", "token"])
def test_dsk_linear(granularity):
    docs = random_docs(14, seed=10)
    K = dsk_gram(docs, granularity=granularity, normalize=False, verbose=False)
    seqs = [" ".join(d) for d in docs] if granularity == "char" else docs
    for i in range(len(docs)):
        for j in range(len(docs)):
            d = ref.levenshtein(seqs[i], seqs[j])
            want = -0.5 * (d ** 2 - len(seqs[i]) ** 2 - len(seqs[j]) ** 2)
            assert K[i, j] == pytest.approx(want)


def test_dsk_rbf_and_normalisation():
    docs = random_docs(10, seed=11, allow_empty=False)
    s = [" ".join(d) for d in docs]
    K = dsk_gram(docs, type="rbf", gamma=0.01, normalize=False, verbose=False)
    for i in range(10):
        for j in range(10):
            assert K[i, j] == pytest.approx(math.exp(-0.01 * ref.levenshtein(s[i], s[j]) ** 2))
    Kn = dsk_gram(docs, normalize=True, verbose=False)
    assert np.allclose(np.diag(Kn), 1.0)


def test_encode_roundtrip():
    docs = [["ab", "c"], [], ["xyz"]]
    data, off = encode(docs, "char")
    assert bytes(data[off[0]:off[1]].astype(np.uint8)).decode() == "ab c"
    assert off[2] - off[1] == 0
    data, off = encode(docs, "token")
    assert list(data[off[0]:off[1]]) == [0, 1]
