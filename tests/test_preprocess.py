# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""The presets must reproduce the three original pre-processing pipelines
(transcribed below from topicstriker, stk and twk)."""
import re

import pytest

nltk = pytest.importorskip("nltk")
try:
    nltk.corpus.stopwords.words("english")
    nltk.corpus.wordnet.ensure_loaded()
except LookupError:  # pragma: no cover
    pytest.skip("NLTK stopwords/wordnet not downloaded", allow_module_level=True)

from nltk.corpus import stopwords  # noqa: E402
from nltk.stem import PorterStemmer, WordNetLemmatizer  # noqa: E402

from semkernels.preprocess import Preprocessor, preprocess  # noqa: E402

STOP = frozenset(stopwords.words("english"))
LEM = WordNetLemmatizer()
STEM = PorterStemmer()

TEXTS = [
    "The quick brown foxes were jumping over the lazy dogs in 2023!",
    "High-definition TVs aren't cheap; prices rose 5% <b>sharply</b> in Q3.",
    "U.S. oil companies said crude output would fall, analysts said.",
    "I've been running and ran; they're runners who've run marathons.",
    "",
    "a an the of",
]


def ref_topicstriker(text):
    out = []
    for tok in re.findall(r"[a-z]+", text.lower()):
        if len(tok) < 2 or tok in STOP:
            continue
        out.append(STEM.stem(LEM.lemmatize(tok)))
    return out


def ref_stk(text):
    out = []
    for raw in text.lower().split():
        if raw in STOP:
            continue
        w = re.sub(r"[^a-z]+", "", raw)
        if len(w) < 2 or w in STOP:
            continue
        out.append(STEM.stem(w))
    return out


def ref_twk(text):
    text = re.sub(r"[^a-z\s]+", " ", re.sub(r"<[^>]+>", " ", text).lower())
    out = []
    for word in text.split():
        if len(word) < 3 or word in STOP:
            continue
        lemma = LEM.lemmatize(word)
        if lemma in STOP or len(lemma) < 3:
            continue
        out.append(lemma)
    return out


@pytest.mark.parametrize("preset,ref", [("topicstriker", ref_topicstriker), ("stk", ref_stk),
                                        ("twk", ref_twk)])
def test_presets_match_original_pipelines(preset, ref):
    assert preprocess(TEXTS, preset) == [ref(t) for t in TEXTS]


def test_stk_keeps_hyphenated_words_together():
    assert "highdefinit" in Preprocessor.from_preset("stk")("high-definition")


def test_light_and_overrides():
    assert preprocess(["The Cat sat"], "light") == [["the", "cat", "sat"]]
    pre = Preprocessor.from_preset("topicstriker", stem=False, extra_stopwords=["cat"])
    assert pre("The cats sat") == ["cat", "sat"]       # stop words checked before lemmatising
    pre = Preprocessor.from_preset("topicstriker", stem=False, extra_stopwords=["cat"], recheck=True)
    assert pre("The cats sat") == ["sat"]
    with pytest.raises(KeyError):
        Preprocessor.from_preset("nope")
