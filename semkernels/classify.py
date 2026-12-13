# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Classifiers on precomputed kernels, shared by the three methods.

* SVM: LibSVM C-SVC with a precomputed kernel (scikit-learn ``SVC``), with an
  optional cross-validated grid over C (TWK) and one-vs-rest multi-label mode.
* XGBoost on the empirical kernel map: every document is represented by its
  kernel row against the training documents, or against a class-stratified
  sample of "landmark" training documents for large corpora (STK, TWK);
  optional early stopping on a validation part of the training split (TWK).
* Cross-validation helpers that report LibSVM's "Cross Validation Accuracy"
  (TopicStriKer).

Index arguments (``train``, ``test``) select rows/columns of a full N x N
Gram matrix computed over all documents.
"""
from __future__ import annotations

import time
from typing import Callable, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC

from ._utils import SEED


def _sub(K: np.ndarray, rows, cols) -> np.ndarray:
    return np.ascontiguousarray(K[np.ix_(rows, cols)], dtype=np.float64)


# ------------------------------------------------------------------ metrics
def metrics(y_true, y_pred, multilabel: bool = False) -> dict:
    """Accuracy and F1 scores (micro/macro/weighted, or sample-based for multi-label)."""
    if multilabel:
        return dict(f1_micro=f1_score(y_true, y_pred, average="micro", zero_division=0),
                    f1_macro=f1_score(y_true, y_pred, average="macro", zero_division=0),
                    f1_samples=f1_score(y_true, y_pred, average="samples", zero_division=0),
                    subset_acc=accuracy_score(y_true, y_pred))
    return dict(acc=accuracy_score(y_true, y_pred),
                f1=f1_score(y_true, y_pred, average="weighted", zero_division=0),
                f1_macro=f1_score(y_true, y_pred, average="macro", zero_division=0),
                precision=precision_score(y_true, y_pred, average="weighted", zero_division=0),
                recall=recall_score(y_true, y_pred, average="weighted", zero_division=0))


# ---------------------------------------------------------------------- SVM
def svm_fit_predict(K: np.ndarray, y: np.ndarray, train, test, C: float = 1.0,
                    multilabel: bool = False, return_model: bool = False):
    """Fit ``SVC(kernel="precomputed", C)`` on K[train, train]; predict K[test, train]."""
    base = SVC(kernel="precomputed", C=C)
    clf = OneVsRestClassifier(base, n_jobs=1) if multilabel else base
    clf.fit(_sub(K, train, train), y[train])
    pred = clf.predict(_sub(K, test, train))
    return (pred, clf) if return_model else pred


def svm_grid(K: np.ndarray, y: np.ndarray, train, test, C_grid=(0.1, 1.0, 10.0), cv: int = 5,
             seed: int = SEED, scoring: str = "f1_weighted") -> dict:
    """Choose C by stratified ``cv``-fold CV on the training split, then predict."""
    t0 = time.time()
    C_grid = list(C_grid)
    if len(C_grid) == 1:
        return {"y_pred": svm_fit_predict(K, y, train, test, C_grid[0]), "best_C": float(C_grid[0]),
                "cv_scores": {}, "time_s": time.time() - t0}
    search = GridSearchCV(SVC(kernel="precomputed"), {"C": C_grid},
                          cv=StratifiedKFold(cv, shuffle=True, random_state=seed),
                          scoring=scoring, n_jobs=1).fit(_sub(K, train, train), y[train])
    cv_scores = {str(c): float(s) for c, s in zip(search.cv_results_["param_C"],
                                                  search.cv_results_["mean_test_score"])}
    return {"y_pred": search.best_estimator_.predict(_sub(K, test, train)),
            "best_C": float(search.best_params_["C"]), "cv_scores": cv_scores,
            "time_s": time.time() - t0}


def svm_features(X, y, train, test, C: float = 1.0, multilabel: bool = False):
    """Default RBF ``SVC`` on raw feature vectors (embedding baselines)."""
    base = SVC(C=C)
    clf = OneVsRestClassifier(base) if multilabel else base
    clf.fit(X[train], y[train])
    return clf.predict(X[test])


def binary_scores(K: np.ndarray, y_bin: np.ndarray, train, test, C: float = 1.0) -> dict:
    """Precision / recall / F1 of the positive class (Lodhi et al. setup)."""
    pred = svm_fit_predict(K, y_bin.astype(int), train, test, C)
    p, r, f, _ = precision_recall_fscore_support(y_bin[test].astype(int), pred, average="binary",
                                                 pos_label=1, zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f)}


# ------------------------------------------------------------------ XGBoost
def landmarks(y: np.ndarray, train, max_landmarks: int | None = None, seed: int = SEED) -> np.ndarray:
    """Training documents used as kernel-map features: all of them, or a
    class-stratified sample of ``max_landmarks``."""
    train = np.asarray(train)
    if max_landmarks is None or len(train) <= max_landmarks:
        return np.sort(train)
    counts = np.bincount(y[train])
    strat = y[train] if counts[counts > 0].min() >= 2 else None
    try:
        sel, _ = train_test_split(train, train_size=max_landmarks, random_state=seed, stratify=strat)
    except ValueError:
        sel = np.random.default_rng(seed).choice(train, max_landmarks, replace=False)
    return np.sort(sel)


def xgb_fit_predict(y: np.ndarray, train, test, kernel: np.ndarray | None = None, features=None,
                    params: dict | None = None, max_landmarks: int | None = None,
                    val_size: float | None = None, seed: int = SEED, n_jobs: int = -1):
    """XGBoost on the empirical kernel map (``kernel``) or on explicit ``features``.

    ``params`` are ``XGBClassifier`` arguments (default: 100 trees, library
    defaults otherwise).  With ``val_size`` a stratified part of the training
    split is held out for early stopping (``early_stopping_rounds`` in params,
    default 10).  Labels may be any integers; they are remapped internally."""
    import xgboost as xgb

    train, test = np.asarray(train), np.asarray(test)
    classes = np.unique(y[train])
    remap = np.searchsorted(classes, y[train])
    params = dict(params or {})
    fit_idx, fit_y = train, remap
    eval_set = None
    if val_size:
        params.setdefault("early_stopping_rounds", 10)
        fit_pos, val_pos = train_test_split(np.arange(len(train)), test_size=val_size,
                                            stratify=remap, random_state=seed)
        fit_idx, fit_y = train[fit_pos], remap[fit_pos]
    if kernel is not None:
        cols = landmarks(y, fit_idx, max_landmarks, seed)
        get = lambda rows: _sub(kernel, rows, cols).astype(np.float32)  # noqa: E731
    else:
        get = lambda rows: features[rows]  # noqa: E731
    if val_size:
        eval_set = [(get(train[val_pos]), remap[val_pos])]
    n_cls = len(classes)
    clf = xgb.XGBClassifier(**params, eval_metric="mlogloss" if n_cls > 2 else "logloss",
                            tree_method="hist", n_jobs=n_jobs, random_state=seed)
    clf.fit(get(fit_idx), fit_y, **({"eval_set": eval_set, "verbose": False} if eval_set else {}))
    return classes[np.asarray(clf.predict(get(test))).astype(int)]


# --------------------------------------------------------- cross-validation
def cv_folds(y: np.ndarray, n_folds: int = 10, seed: int = 0) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Stratified, shuffled ``n_folds`` train/test index splits."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in skf.split(np.zeros(len(y)), y)]


def _cv(fit_predict: Callable, y: np.ndarray, folds, label: str = "", verbose: bool = False) -> dict:
    t0 = time.perf_counter()
    pred = np.empty_like(y)
    fold_acc = []
    for k, (tr, te) in enumerate(folds, 1):
        p = fit_predict(tr, te)
        pred[te] = p
        fold_acc.append(float(accuracy_score(y[te], p)))
        if verbose:
            print(f"    [{label}] fold {k}/{len(folds)} acc {100 * fold_acc[-1]:.2f}% "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    return {
        # LibSVM's "Cross Validation Accuracy": correct predictions / all documents
        "cva": float(100.0 * (pred == y).mean()),
        "fold_acc_mean": float(100.0 * np.mean(fold_acc)),
        "fold_acc_std": float(100.0 * np.std(fold_acc)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "time_s": float(time.perf_counter() - t0),
        "y_pred": pred,
    }


def svm_cv(K: np.ndarray, y: np.ndarray, folds, C: float = 1.0, verbose: bool = False) -> dict:
    """Cross-validate an SVM on the precomputed Gram matrix ``K`` over ``folds``."""
    return _cv(lambda tr, te: svm_fit_predict(K, y, tr, te, C), y, folds, "svm", verbose)


def xgb_cv(y: np.ndarray, folds, kernel: np.ndarray | None = None, features=None,
           rounds: int = 20, seed: int = 0, nthread: int = -1, verbose: bool = False,
           **kwargs) -> dict:
    """XGBoost CV on the empirical kernel map (``kernel``) or explicit
    ``features``.  ``rounds`` boosting rounds (TopicStriKer: 20)."""
    params = {"n_estimators": rounds, **kwargs.pop("params", {})}
    return _cv(lambda tr, te: xgb_fit_predict(y, tr, te, kernel=kernel, features=features,
                                              params=params, seed=seed, n_jobs=nthread, **kwargs),
               y, folds, "xgb", verbose)


# ------------------------------------------------------- sklearn estimators
from sklearn.base import BaseEstimator, ClassifierMixin  # noqa: E402


class KernelXGBClassifier(ClassifierMixin, BaseEstimator):
    """XGBoost on the empirical kernel map, for use after a
    :class:`semkernels.TextKernel` in a Pipeline: each document's features
    are its kernel values against the training documents.  Labels may be
    any values (encoded internally)."""

    def __init__(self, n_estimators: int = 100, max_depth: int | None = None,
                 learning_rate: float | None = None, params: dict | None = None,
                 seed: int = SEED, n_jobs: int = -1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.params = params
        self.seed = seed
        self.n_jobs = n_jobs

    def fit(self, K, y):
        """Fit XGBoost on the kernel map ``K`` (rows: samples, columns: landmarks)."""
        import xgboost as xgb

        self.classes_, y_enc = np.unique(np.asarray(y), return_inverse=True)
        p = {k: v for k, v in dict(max_depth=self.max_depth,
                                   learning_rate=self.learning_rate).items() if v is not None}
        p.update(self.params or {})
        self.model_ = xgb.XGBClassifier(n_estimators=self.n_estimators, tree_method="hist",
                                        n_jobs=self.n_jobs, random_state=self.seed, **p)
        self.model_.fit(np.asarray(K, dtype=np.float32), y_enc)
        return self

    def predict(self, K):
        """Predict class labels from the kernel map ``K``."""
        return self.classes_[np.asarray(self.model_.predict(np.asarray(K, dtype=np.float32))).astype(int)]

    def predict_proba(self, K):
        """Predict class probabilities from the kernel map ``K``."""
        return self.model_.predict_proba(np.asarray(K, dtype=np.float32))


def make_classifier(type: str = "svm", **params):
    """``svm``: ``SVC(kernel="precomputed", **params)``; ``xgb``:
    :class:`KernelXGBClassifier`."""
    if type == "svm":
        return SVC(kernel="precomputed", **params)
    if type == "xgb":
        return KernelXGBClassifier(**params)
    raise ValueError(f"unknown classifier type {type!r}; use 'svm' or 'xgb'")
