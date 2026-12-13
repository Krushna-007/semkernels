# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
import json

import numpy as np
import pytest

from semkernels import build_pipeline, evaluate, load_config, tune
from semkernels.config import list_configs, save_config, validate_config
from semkernels.tuning import apply_params


def corpus(seed=0, n_docs=48, doc_len=25):
    rng = np.random.default_rng(seed)
    vocabs = [[f"a{i}" for i in range(10)], [f"b{i}" for i in range(10)]]
    shared = [f"s{i}" for i in range(5)]
    docs = [list(rng.choice(vocabs[d % 2] + shared, size=doc_len)) for d in range(n_docs)]
    return docs, np.array(["pos" if d % 2 else "neg" for d in range(n_docs)])


FAST = {"preprocess": None, "lda_params": {"n_iter": 40}}


def test_builtin_configs_load_and_validate():
    names = list_configs()
    assert {"default", "topicstriker-bbc", "stk", "twk"} <= set(names)
    for n in names:
        cfg = load_config(n)
        assert cfg["name"] == n
        validate_config(cfg)
    assert load_config("topicstriker-bbc")["kernel"]["n_topics"] == 40


def test_config_overrides_files_and_errors(tmp_path):
    cfg = load_config("twk", kernel={"n_topics": 7})
    assert cfg["kernel"]["n_topics"] == 7 and cfg["kernel"]["method"] == "twk"
    path = save_config(cfg, tmp_path / "mine.json")
    assert load_config(str(path))["kernel"]["n_topics"] == 7
    with pytest.raises(ValueError):
        load_config({"kernel": {"n_topicz": 3}})
    with pytest.raises(ValueError):
        load_config({"kernel": {}, "tuning": {"param_grid": {"n_topics": [1]}}})
    with pytest.raises(FileNotFoundError):
        load_config("no-such-config")
    yaml = pytest.importorskip("yaml")
    ypath = save_config(cfg, tmp_path / "mine.yaml")
    assert load_config(str(ypath)) == cfg and yaml.safe_load(ypath.read_text())["name"] == "twk"


def test_apply_params_switches_method_cleanly():
    cfg = load_config("default")
    out = apply_params(cfg, {"kernel__method": "twk", "kernel__n_topics": 5, "clf__C": 10.0})
    assert out["kernel"] == {"method": "twk", "n_topics": 5}
    assert out["classifier"]["C"] == 10.0
    assert cfg["kernel"]["method"] == "custom"        # input unchanged


def test_build_pipeline_and_evaluate():
    docs, y = corpus()
    cfg = {"name": "t", "kernel": {"method": "tsk", "n_topics": 2, "n_top_words": 8,
                                   "text_kernel": "sk", **FAST},
           "classifier": {"type": "svm", "C": 1.0}, "cv": {"folds": 4, "seed": 0}}
    pipe = build_pipeline(cfg)
    pipe.fit(docs[:36], y[:36])
    assert (pipe.predict(docs[36:]) == y[36:]).mean() > 0.9
    res = evaluate(docs, y, cfg)
    assert res["accuracy"] > 0.9 and len(res["folds"]["accuracy"]) == 4
    assert set(res["y_pred"]) <= {"pos", "neg"}
    xgb = evaluate(docs, y, {**cfg, "classifier": {"type": "xgb", "n_estimators": 20}}, folds=3)
    assert xgb["accuracy"] > 0.8


def test_tune_grid_reuses_kernels_and_returns_best_config(tmp_path):
    docs, y = corpus(seed=1)
    cfg = {"name": "t", "kernel": {"method": "twk", **FAST}, "classifier": {"type": "svm"},
           "tuning": {"cv": 3, "scoring": "accuracy",
                      "param_grid": {"kernel__n_topics": [2, 4], "kernel__tau": [0.05],
                                     "clf__C": [0.1, 1.0, 10.0]}}}
    res = tune(docs, y, cfg)
    assert len(res.results) == 6
    assert res.best_score == max(r["mean"] for r in res.results)
    assert res.best_config["kernel"]["n_topics"] == res.best_params["kernel__n_topics"]
    assert res.best_config["classifier"]["C"] == res.best_params["clf__C"]
    assert (res.best_estimator.predict(docs) == y).mean() > 0.9
    assert "| 1 |" in res.table(3)
    json.dumps(res.best_config)                       # serialisable
    save_config(res.best_config, tmp_path / "best.json")


def test_tune_across_methods_records_errors():
    docs, y = corpus(seed=2)
    grid = [{"kernel__method": ["tsk"], "kernel__text_kernel": ["sk", "nope"],
             "kernel__n_topics": [2], "kernel__preprocess": [None],
             "kernel__lda_params": [{"n_iter": 30}]},
            {"kernel__method": ["custom"], "kernel__text_kernel": ["wk"],
             "kernel__embedding": ["tfidf"], "kernel__preprocess": [None]}]
    res = tune(docs, y, {"name": "x", "kernel": {}}, param_grid=grid, cv=3, refit=False)
    errors = [r for r in res.results if r.get("error")]
    assert len(errors) == 1 and "nope" in json.dumps(errors[0]["params"])
    assert res.results[-1].get("error")                # failed settings sort last
    assert res.best_estimator is None
