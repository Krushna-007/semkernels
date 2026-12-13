# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
import csv
import json

import numpy as np
import pytest

from semkernels.classify import (
    binary_scores,
    cv_folds,
    landmarks,
    metrics,
    svm_cv,
    svm_grid,
    xgb_cv,
    xgb_fit_predict,
)
from semkernels.cli import main, parse_sets


def toy_problem(seed=0, per_class=30, n_classes=3):
    rng = np.random.default_rng(seed)
    centers = np.eye(n_classes) * 5
    X = np.vstack([c + rng.normal(scale=0.3, size=(per_class, n_classes)) for c in centers])
    y = np.repeat(np.arange(n_classes), per_class)
    return X, y


def test_svm_cv_on_separable_data():
    X, y = toy_problem()
    folds = cv_folds(y, 5, seed=0)
    assert sorted(np.concatenate([te for _, te in folds]).tolist()) == list(range(len(y)))
    res = svm_cv(X @ X.T, y, folds)
    assert res["cva"] == pytest.approx(100.0)
    assert res["fold_acc_std"] == pytest.approx(0.0)


def test_xgb_cv_kernel_and_explicit_features():
    X, y = toy_problem(seed=1)
    folds = cv_folds(y, 3, seed=0)
    assert xgb_cv(y, folds, kernel=X @ X.T, rounds=5)["cva"] > 95
    assert xgb_cv(y, folds, features=X, rounds=5)["cva"] > 95


def test_xgb_landmarks_and_early_stopping():
    X, y = toy_problem(seed=3, per_class=40)
    y = y * 10 + 5                         # arbitrary label values
    idx = np.arange(len(y))
    train, test = idx[idx % 4 != 0], idx[idx % 4 == 0]
    cols = landmarks(y, train, max_landmarks=20)
    assert len(cols) == 20 and set(cols) <= set(train)
    pred = xgb_fit_predict(y, train, test, kernel=X @ X.T, max_landmarks=20, val_size=0.2,
                           params={"n_estimators": 50})
    assert metrics(y[test], pred)["acc"] > 0.95


def test_binary_scores_and_svm_grid():
    X, y = toy_problem(seed=2, n_classes=2)
    idx = np.arange(len(y))
    train, test = idx[idx % 3 != 0], idx[idx % 3 == 0]
    assert binary_scores(X @ X.T, y == 1, train, test) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    res = svm_grid(X @ X.T, y, train, test, C_grid=(0.1, 1.0), cv=3)
    assert (res["y_pred"] == y[test]).all() and res["best_C"] in (0.1, 1.0)


def test_parse_sets():
    assert parse_sets(["kernel=ssk", "n_topics=40", "kernel_params.n=3", "lda_backend=gibbs"]) == {
        "kernel": "ssk", "n_topics": 40, "kernel_params": {"n": 3}, "lda_backend": "gibbs"}


def _write_csv(path, n=40, seed=0):
    rng = np.random.default_rng(seed)
    vocab = {"sport": "match goal team player score win league coach".split(),
             "money": "bank market price stock trade profit share loss".split()}
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        for i in range(n):
            lab = "sport" if i % 2 else "money"
            w.writerow([" ".join(rng.choice(vocab[lab], size=15)), lab])


def test_cli_gram_cv_tune_and_config(tmp_path, capsys):
    path = tmp_path / "data.csv"
    _write_csv(path)
    out = tmp_path / "K.npy"
    main(["gram", str(path), "--preprocess", "light", "--set", "text_kernel=sk", "--out", str(out)])
    K = np.load(out)
    assert K.shape == (40, 40)
    capsys.readouterr()
    main(["cv", str(path), "--method", "tsk", "--preprocess", "light", "--folds", "4",
          "--set", "text_kernel=wk", "--set", "n_topics=2", "--set", "n_top_words=8",
          "--set", "lda_params.n_iter=40"])
    res = json.loads(capsys.readouterr().out)
    assert res["accuracy"] > 0.9 and res["n_docs"] == 40
    cfg_path = tmp_path / "mine.json"
    main(["config", "init", str(cfg_path), "--from", "twk"])
    capsys.readouterr()
    best = tmp_path / "best.json"
    main(["tune", str(path), "--config", str(cfg_path), "--preprocess", "light", "--folds", "3",
          "--grid", '{"kernel__n_topics": [2, 3], "clf__C": [0.1, 1.0]}',
          "--set", "lda_params.n_iter=30", "--save", str(best)])
    text = capsys.readouterr().out
    assert "best:" in text and best.exists()
    saved = json.loads(best.read_text())
    assert saved["kernel"]["method"] == "twk" and saved["kernel"]["n_topics"] in (2, 3)
