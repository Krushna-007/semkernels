# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""BBC News benchmark of semkernels: 10-fold CV (seed 0), SVM C=1, every
model fitted on the training folds only."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_bbc import load_bbc  # noqa: E402

from semkernels import evaluate, load_config, tune  # noqa: E402

X, y = load_bbc()
print(len(X), "documents", flush=True)
out = {"n_docs": len(X), "runs": []}
TSK = load_config("topicstriker-bbc")
W2V_STK = {"vector_size": 300, "window": 5, "min_count": 1, "sg": 0, "epochs": 20,
           "finetune_epochs": 0, "workers": 4}

def cfg(name, kernel, clf=None):
    return {"name": name, "kernel": kernel, "classifier": clf or {"type": "svm", "C": 1.0},
            "cv": {"folds": 10, "seed": 0}}

runs = []
for k in ["sk", "ssk", "wdk", "dsk", "wk"]:
    runs.append((f"TSK {k.upper()} (with TM)", "tsk-with", k, cfg("t", {**TSK["kernel"], "text_kernel": k})))
    runs.append((f"{k.upper()} (without TM)", "tsk-without", k,
                 cfg("t", {"method": "custom", "preprocess": "topicstriker", "text_kernel": k})))
runs += [
    ("TF-IDF cosine", "baseline", "tfidf", cfg("t", {"method": "custom", "preprocess": "topicstriker",
                                                    "text_kernel": None, "embedding": "tfidf"})),
    ("STK JC + Word2Vec", "stk", "jc", cfg("t", {"method": "stk", "text_kernel": "jc",
                                                  "embedding_params": W2V_STK})),
    ("STK SSK + Word2Vec", "stk", "ssk", cfg("t", {"method": "stk", "text_kernel": "ssk",
                                                    "embedding_params": W2V_STK})),
    ("Word2Vec cosine", "baseline", "w2v", cfg("t", {"method": "stk", "text_kernel": None,
                                                      "embedding_params": W2V_STK})),
    ("TWK Base (40 topics)", "twk", "base", cfg("t", {"method": "twk", "n_topics": 40})),
    ("TWK Word2Vec (40 topics)", "twk", "w2v", cfg("t", {"method": "twk", "n_topics": 40, "embedding": "word2vec",
                                                         "embedding_params": {"workers": 4}})),
    ("Mixed: TSK SSK + TF-IDF + TWK term", "mixed", "mix",
     cfg("t", {"method": "custom", "preprocess": "topicstriker", "topic_reduction": True, "n_topics": 40,
               "n_top_words": 50, "text_kernel": "ssk", "embedding": "tfidf", "topic_weighting": True})),
]
for label, group, key, c in runs:
    t0 = time.time()
    try:
        r = evaluate(X, y, c)
        row = {"label": label, "group": group, "key": key, "accuracy": r["accuracy"],
               "accuracy_std": r["accuracy_std"], "f1_macro": r["f1_macro"], "f1_weighted": r["f1_weighted"],
               "time_s": r["time_s"], "kernel": c["kernel"]}
    except Exception as e:
        row = {"label": label, "group": group, "key": key, "error": repr(e), "time_s": time.time() - t0}
    out["runs"].append(row)
    print(json.dumps({k: v for k, v in row.items() if k != "kernel"}), flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w"), indent=1, default=str)

grid = [
    {"kernel__method": ["custom"], "kernel__preprocess": ["topicstriker"], "kernel__text_kernel": ["sk", "ssk", "jc"],
     "kernel__embedding": [None, "tfidf"], "clf__C": [0.1, 1.0, 10.0]},
    {"kernel__method": ["tsk"], "kernel__n_topics": [20, 40], "kernel__text_kernel": ["sk", "ssk"],
     "clf__C": [0.1, 1.0, 10.0]},
    {"kernel__method": ["twk"], "kernel__n_topics": [20, 50, 100], "kernel__tau": [0.01, 0.05],
     "clf__C": [0.1, 1.0, 10.0]},
]
t0 = time.time()
res = tune(X, y, {"name": "bbc", "kernel": {}}, param_grid=grid, cv=5, scoring="accuracy",
           refit=False, verbose=True)
out["tuning"] = {"best_params": res.best_params, "best_score": res.best_score,
                 "results": res.results, "time_s": time.time() - t0, "table": res.table(15)}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w"), indent=1, default=str)
print(res.table(15), flush=True)
print("done", flush=True)
