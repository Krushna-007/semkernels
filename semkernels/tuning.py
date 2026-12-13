# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Leak-free evaluation and hyper-parameter tuning of text kernels.

Both functions run stratified k-fold cross-validation in which every fold
fits the kernel's models (LDA, Word2Vec, TF-IDF, fine-tuned encoder) on its
own training part only.  :func:`tune` computes each kernel setting's
matrices once per fold and reuses them for all classifier settings (e.g. the
C grid), which makes it much cheaper than a plain ``GridSearchCV`` over the
whole Pipeline.
"""
from __future__ import annotations

import copy
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from sklearn.metrics import get_scorer
from sklearn.model_selection import ParameterGrid, StratifiedKFold

from .config import DEFAULT_CV, build_classifier, build_kernel, build_pipeline, load_config


def _folds(y, n_folds, seed):
    return list(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
                .split(np.zeros(len(y)), y))


def _take(X, idx):
    return [X[i] for i in idx]


def _take_emb(E, idx):
    return None if E is None else np.asarray(E)[idx]


def evaluate(X: Sequence, y, cfg="default", folds: int | None = None, seed: int | None = None,
             embeddings=None, verbose: bool = False) -> dict:
    """Cross-validated scores of the configuration ``cfg`` (name, path or
    dict).  ``X``: raw texts or token lists; ``embeddings``: optional vectors
    of ``X`` for ``embedding="precomputed"``.

    Returns mean / std of accuracy, weighted and macro F1, the out-of-fold
    predictions and timings."""
    from sklearn.metrics import accuracy_score, f1_score

    cfg = load_config(cfg)
    cv = {**DEFAULT_CV, **cfg.get("cv", {})}
    y = np.asarray(y)
    X = list(X)
    pred = np.empty(len(y), dtype=y.dtype)
    scores = defaultdict(list)
    t0 = time.perf_counter()
    for k, (tr, te) in enumerate(_folds(y, folds or cv["folds"], cv["seed"] if seed is None else seed)):
        kern = build_kernel(cfg)
        Ktr = kern.fit_transform(_take(X, tr), y[tr], embeddings=_take_emb(embeddings, tr))
        Kte = kern.transform(_take(X, te), embeddings=_take_emb(embeddings, te))
        clf = build_classifier(cfg).fit(Ktr, y[tr])
        p = clf.predict(Kte)
        pred[te] = p
        scores["accuracy"].append(accuracy_score(y[te], p))
        scores["f1_weighted"].append(f1_score(y[te], p, average="weighted", zero_division=0))
        scores["f1_macro"].append(f1_score(y[te], p, average="macro", zero_division=0))
        if verbose:
            print(f"[evaluate] fold {k + 1}: acc {scores['accuracy'][-1]:.4f} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    out = {m: float(np.mean(v)) for m, v in scores.items()}
    out.update({f"{m}_std": float(np.std(v)) for m, v in scores.items()})
    out["folds"] = {m: [float(x) for x in v] for m, v in scores.items()}
    out["y_pred"] = pred
    out["time_s"] = time.perf_counter() - t0
    return out


@dataclass
class TuningResult:
    """Outcome of :func:`tune`: best setting, its config, all results and the refitted pipeline."""
    best_params: dict
    best_score: float
    best_config: dict
    results: list = field(default_factory=list)   # one dict per setting, best first
    best_estimator: object = None                  # Pipeline refit on all data

    def table(self, top: int | None = None) -> str:
        """Markdown table of the settings, best first."""
        rows = self.results[:top] if top else self.results
        lines = ["| rank | score | std | params |", "|---|---|---|---|"]
        for i, r in enumerate(rows, 1):
            params = json.dumps(r["params"], default=str)
            score = "error: " + r["error"] if r.get("error") else f"{r['mean']:.4f}"
            lines.append(f"| {i} | {score} | {r.get('std', float('nan')):.4f} | `{params}` |")
        return "\n".join(lines)


def apply_params(cfg: dict, params: dict) -> dict:
    """Copy of ``cfg`` with ``kernel__x`` / ``clf__x`` values written into
    its kernel / classifier sections.  A ``kernel__method`` that differs from
    the configured one starts a fresh kernel section from that preset's
    defaults (the other kernel settings belong to the old method)."""
    cfg = copy.deepcopy(cfg)
    method = params.get("kernel__method")
    if method is not None and method != cfg.get("kernel", {}).get("method", "custom"):
        cfg["kernel"] = {"method": method}
    for k, v in params.items():
        section, name = ("kernel", k[8:]) if k.startswith("kernel__") else ("classifier", k[5:])
        cfg.setdefault(section, {})[name] = v
    return cfg


def tune(X: Sequence, y, cfg="default", param_grid=None, cv: int | None = None,
         scoring: str | None = None, seed: int | None = None, embeddings=None,
         refit: bool = True, verbose: bool = False) -> TuningResult:
    """Grid search over kernel and classifier settings by stratified CV.

    ``param_grid``: dict (or list of dicts) with ``kernel__<param>`` and
    ``clf__<param>`` keys; defaults to ``cfg["tuning"]["param_grid"]``.
    ``kernel__method`` switches between presets.  ``scoring``: any sklearn
    scorer name (default ``cfg["tuning"]["scoring"]`` or ``accuracy``).
    Settings that raise are recorded with their error and skipped.

    Returns a :class:`TuningResult`; ``best_config`` can be saved with
    :func:`semkernels.config.save_config` and reused for the dataset."""
    cfg = load_config(cfg)
    t = cfg.get("tuning", {})
    cvcfg = {**DEFAULT_CV, **cfg.get("cv", {})}
    grid = param_grid if param_grid is not None else t.get("param_grid", {})
    grids = grid if isinstance(grid, list) else [grid]
    scorer = get_scorer(scoring or t.get("scoring") or cvcfg.get("scoring", "accuracy"))
    y = np.asarray(y)
    X = list(X)
    folds = _folds(y, cv or t.get("cv", 5), cvcfg["seed"] if seed is None else seed)
    results = []
    t0 = time.perf_counter()
    for g in grids:
        kgrid = {k: v for k, v in g.items() if k.startswith("kernel__")}
        cgrid = {k: v for k, v in g.items() if k.startswith("clf__")}
        for kp in ParameterGrid(kgrid):
            kcfg = apply_params(cfg, kp)
            fold_scores = defaultdict(list)
            error = None
            try:
                for tr, te in folds:
                    kern = build_kernel(kcfg)
                    Ktr = kern.fit_transform(_take(X, tr), y[tr], embeddings=_take_emb(embeddings, tr))
                    Kte = kern.transform(_take(X, te), embeddings=_take_emb(embeddings, te))
                    for i, cp in enumerate(ParameterGrid(cgrid)):
                        clf = build_classifier(apply_params(kcfg, cp)).fit(Ktr, y[tr])
                        fold_scores[i].append(float(scorer(clf, Kte, y[te])))
            except Exception as e:  # record and continue with the next setting
                error = f"{type(e).__name__}: {e}"
            for i, cp in enumerate(ParameterGrid(cgrid)):
                row = {"params": {**kp, **cp}}
                if error:
                    row.update(mean=float("nan"), std=float("nan"), error=error)
                else:
                    sc = fold_scores[i]
                    row.update(mean=float(np.mean(sc)), std=float(np.std(sc)), scores=sc)
                results.append(row)
                if verbose:
                    print(f"[tune] {row['params']} -> "
                          f"{error or format(row['mean'], '.4f')} ({time.perf_counter() - t0:.0f}s)",
                          flush=True)
    ok = [r for r in results if not r.get("error")]
    if not ok:
        raise RuntimeError("every setting failed: " + "; ".join({r["error"] for r in results}))
    results.sort(key=lambda r: (r.get("error") is not None, -np.nan_to_num(r["mean"], nan=-np.inf)))
    best = results[0]
    best_cfg = apply_params(cfg, best["params"])
    best_cfg.setdefault("source", {})
    best_cfg["source"] = {"tuned_from": cfg.get("name"), "score": best["mean"],
                          "scoring": scoring or t.get("scoring") or cvcfg.get("scoring", "accuracy"),
                          "cv": len(folds)}
    est = None
    if refit:
        est = build_pipeline(best_cfg)
        est.fit(X, y, **({"kernel__embeddings": embeddings} if embeddings is not None else {}))
    return TuningResult(best["params"], best["mean"], best_cfg, results, est)
