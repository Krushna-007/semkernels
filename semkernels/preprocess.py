# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Text pre-processing shared by the three methods.

One configurable :class:`Preprocessor` replaces the three pipelines of the
original code; the presets reproduce each of them:

  "topicstriker"  lowercase -> runs of letters are tokens -> drop tokens
                  shorter than 2 and stop words -> WordNet lemma -> Porter stem
  "stk"           lowercase -> split on whitespace -> drop stop words ->
                  delete non-letters inside each token (``high-definition`` ->
                  ``highdefinition``) -> drop short tokens / stop words ->
                  Porter stem
  "twk"           strip HTML tags -> lowercase -> runs of letters are tokens
                  -> drop tokens shorter than 3 and stop words -> WordNet
                  lemma -> drop lemmas that are short or stop words

NLTK's stop-word list and WordNet are needed for stop-word removal and
lemmatisation: ``python -m nltk.downloader stopwords wordnet omw-1.4`` (or
``semkernels download-nltk``).
"""
from __future__ import annotations

import re
from typing import Iterable, List, Sequence

_LETTERS = re.compile(r"[a-z]+")
_ALNUM = re.compile(r"[a-z0-9]+")
_NON_ALPHA = re.compile(r"[^a-z]+")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_HTML_TAG = re.compile(r"<[^>]+>")

PRESETS = {
    "topicstriker": dict(tokenizer="letters", min_len=2, remove_stopwords=True,
                         lemmatize=True, stem=True, strip_html=False, recheck=False),
    "stk": dict(tokenizer="whitespace", min_len=2, remove_stopwords=True,
                lemmatize=False, stem=True, strip_html=False, recheck=False),
    "twk": dict(tokenizer="letters", min_len=3, remove_stopwords=True,
                lemmatize=True, stem=False, strip_html=True, recheck=True),
    "light": dict(tokenizer="letters", min_len=1, remove_stopwords=False,
                  lemmatize=False, stem=False, strip_html=False, recheck=False),
}


class Preprocessor:
    """Configurable tokeniser/normaliser; calling it maps a text to tokens.

    tokenizer         "letters": maximal runs of letters (digits too with
                      ``keep_digits``) are tokens; "whitespace": split on
                      whitespace and delete the remaining non-letters
    min_len           minimum token length (checked before normalisation)
    remove_stopwords  drop NLTK English stop words (plus ``extra_stopwords``)
    lemmatize / stem  WordNet lemmatiser, then Porter stemmer
    strip_html        replace HTML tags by blanks first
    recheck           drop normalised tokens that are stop words or shorter
                      than ``min_len``
    """

    def __init__(self, tokenizer: str = "letters", min_len: int = 2,
                 remove_stopwords: bool = True, lemmatize: bool = True, stem: bool = True,
                 strip_html: bool = False, recheck: bool = False, keep_digits: bool = False,
                 extra_stopwords: Iterable[str] = ()):
        if tokenizer not in ("letters", "whitespace"):
            raise ValueError(f"tokenizer must be 'letters' or 'whitespace', got {tokenizer!r}")
        self.tokenizer = tokenizer
        self.min_len = int(min_len)
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.stem = stem
        self.strip_html = strip_html
        self.recheck = recheck
        self.keep_digits = keep_digits
        self.extra_stopwords = frozenset(extra_stopwords)
        stop = set(self.extra_stopwords)
        if remove_stopwords:
            from nltk.corpus import stopwords
            stop |= set(stopwords.words("english"))
        self._stop = frozenset(stop)
        if lemmatize:
            from nltk.stem import WordNetLemmatizer
            self._lemmatizer = WordNetLemmatizer()
        else:
            self._lemmatizer = None
        if stem:
            from nltk.stem import PorterStemmer
            self._stemmer = PorterStemmer()
        else:
            self._stemmer = None
        self._memo: dict = {}

    @classmethod
    def from_preset(cls, name: str, **overrides) -> "Preprocessor":
        """Build a pre-processor from a named preset, with optional overrides."""
        if name not in PRESETS:
            raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
        return cls(**{**PRESETS[name], **overrides})

    def settings(self) -> dict:
        """The pre-processor's settings as a dict."""
        return {"tokenizer": self.tokenizer, "min_len": self.min_len,
                "remove_stopwords": self.remove_stopwords, "lemmatize": self.lemmatize,
                "stem": self.stem, "strip_html": self.strip_html, "recheck": self.recheck,
                "keep_digits": self.keep_digits,
                "extra_stopwords": sorted(self.extra_stopwords)}

    def _normalize(self, tok: str) -> str:
        out = self._memo.get(tok)
        if out is None:
            out = tok
            if self._lemmatizer is not None:
                out = self._lemmatizer.lemmatize(out)
            if self._stemmer is not None:
                out = self._stemmer.stem(out)
            self._memo[tok] = out
        return out

    def _raw_tokens(self, text: str) -> List[str]:
        if self.tokenizer == "letters":
            return (_ALNUM if self.keep_digits else _LETTERS).findall(text)
        strip = _NON_ALNUM if self.keep_digits else _NON_ALPHA
        out = []
        for raw in text.split():
            if raw in self._stop:
                continue
            out.append(strip.sub("", raw))
        return out

    def __call__(self, text: str) -> List[str]:
        if self.strip_html:
            text = _HTML_TAG.sub(" ", text)
        text = text.lower()
        out = []
        stop = self._stop
        for tok in self._raw_tokens(text):
            if len(tok) < self.min_len or tok in stop:
                continue
            norm = self._normalize(tok)
            if not norm:
                continue
            if self.recheck and (norm in stop or len(norm) < self.min_len):
                continue
            out.append(norm)
        return out

    def batch(self, texts: Sequence[str]) -> List[List[str]]:
        """Pre-process a list of texts."""
        return [self(t) for t in texts]


def preprocess(texts: Sequence[str], preset: str = "topicstriker", **overrides) -> List[List[str]]:
    """Tokenise a list of texts with a preset (see :data:`PRESETS`)."""
    return Preprocessor.from_preset(preset, **overrides).batch(texts)
