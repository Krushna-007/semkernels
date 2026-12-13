# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Classify three 20 Newsgroups categories with each semkernels method.

Run:  python examples/quickstart.py
(The first run downloads the 20 Newsgroups data through scikit-learn.)

This is a usage example, not a benchmark: it uses a small subset so that it
finishes in a minute or two on a laptop.
"""
import time

from sklearn.datasets import fetch_20newsgroups
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

from semkernels import SemanticTextKernel, TopicStringKernel, TopicWeightedKernel

CATEGORIES = ["sci.space", "rec.autos", "talk.politics.guns"]
N_TRAIN, N_TEST = 300, 150


def load(subset, n):
    data = fetch_20newsgroups(subset=subset, categories=CATEGORIES, shuffle=True,
                              random_state=0, remove=("headers", "footers", "quotes"))
    pairs = [(t, y) for t, y in zip(data.data, data.target) if len(t.split()) >= 20][:n]
    return [t for t, _ in pairs], [y for _, y in pairs]


def main():
    X_train, y_train = load("train", N_TRAIN)
    X_test, y_test = load("test", N_TEST)
    # "light" pre-processing needs no NLTK data; use "topicstriker", "stk" or
    # "twk" to reproduce each paper's pipeline (after `semkernels download-nltk`).
    methods = {
        "Topic String Kernel (spectrum kernel on topic sequences)":
            TopicStringKernel(preprocess="light", n_topics=20, text_kernel="sk",
                              kernel_params={"n": 3}),
        "Semantic Text Kernel (Jaccard + TF-IDF cosine)":
            SemanticTextKernel(preprocess="light", text_kernel="jc", embedding="tfidf"),
        "Topic-Weighted Kernel (weighted topic proportions)":
            TopicWeightedKernel(preprocess="light", n_topics=20),
    }
    for name, kernel in methods.items():
        t0 = time.perf_counter()
        model = make_pipeline(kernel, SVC(kernel="precomputed", C=1.0))
        model.fit(X_train, y_train)          # topic models are fitted on X_train only
        pred = model.predict(X_test)         # transform gives K(test, train)
        print(f"{name}\n  accuracy {accuracy_score(y_test, pred):.3f}  "
              f"macro-F1 {f1_score(y_test, pred, average='macro'):.3f}  "
              f"({time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()
