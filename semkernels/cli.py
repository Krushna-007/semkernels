# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Command line interface.

    semkernels list                                  # kernels, methods, presets, configs
    semkernels download-nltk                         # stop words + WordNet
    semkernels config show default                   # print a built-in config
    semkernels config init my.json --from twk        # copy it to edit for a dataset
    semkernels gram  data.csv --method tsk --set kernel=ssk --out K.npy
    semkernels cv    data.csv --config my.json       # leak-free k-fold evaluation
    semkernels tune  data.csv --config my.json --save best.json

Input: a CSV/TSV file with a text column (and a label column for ``cv`` and
``tune``), or a plain text file with one document per line.  ``--set``
overrides kernel parameters (``--set n_topics=40 --set kernel_params.n=3``);
with ``--config`` they are applied on top of the file's kernel section.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np


def parse_sets(items) -> dict:
    """["kernel=ssk", "n_topics=40", "kernel_params.n=3"] -> nested dict."""
    out: dict = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--set expects KEY=VALUE, got {it!r}")
        key, val = it.split("=", 1)
        try:
            val = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            pass
        *path, last = key.split(".")
        d = out
        for p in path:
            d = d.setdefault(p, {})
        d[last] = val
    return out


def read_corpus(path: str, text_col: str = "text", label_col: str | None = None):
    """Read texts (and labels) from a CSV/TSV file or a one-document-per-line text file."""
    p = Path(path)
    if p.suffix.lower() in (".csv", ".tsv"):
        with open(p, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t" if p.suffix.lower() == ".tsv" else ","))
        if rows and text_col not in rows[0]:
            raise SystemExit(f"column {text_col!r} not in {list(rows[0])}")
        texts = [r[text_col] for r in rows]
        labels = None
        if label_col:
            if rows and label_col not in rows[0]:
                raise SystemExit(f"column {label_col!r} not in {list(rows[0])}")
            labels = [r[label_col] for r in rows]
        return texts, labels
    with open(p, encoding="utf-8") as f:
        texts = [line.rstrip("\n") for line in f if line.strip()]
    if label_col:
        raise SystemExit("labels need a CSV/TSV input")
    return texts, None


def _config_from_args(args) -> dict:
    from .config import load_config

    cfg = load_config(args.config) if args.config else {"name": "cli", "kernel": {}}
    sets = parse_sets(args.set)
    if "kernel" in sets and isinstance(sets["kernel"], str):   # old spelling: kernel=ssk
        sets["text_kernel"] = sets.pop("kernel")
    kern = dict(cfg.get("kernel", {}))
    if args.method:
        if args.method != kern.get("method"):
            kern = {"method": args.method}
    elif "method" not in kern:
        kern["method"] = "custom"
    if args.preprocess:
        kern["preprocess"] = args.preprocess
    kern.update(sets)
    cfg["kernel"] = kern
    if getattr(args, "classifier", None):
        cfg["classifier"] = {**cfg.get("classifier", {}), "type": args.classifier}
    if getattr(args, "C", None) is not None:
        cfg["classifier"] = {**cfg.get("classifier", {}), "C": args.C}
    return load_config(cfg)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def main(argv=None):
    """Entry point of the ``semkernels`` command."""
    ap = argparse.ArgumentParser(prog="semkernels", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list kernels, methods, presets and built-in configs")
    sub.add_parser("download-nltk", help="download the NLTK stop words and WordNet")

    cf = sub.add_parser("config", help="show or copy a configuration")
    cf.add_argument("action", choices=["show", "init"])
    cf.add_argument("target", help="show: config name or file; init: output file")
    cf.add_argument("--from", dest="source", default="default", help="init: config to copy")

    def common(p):
        """Add the arguments shared by ``gram``, ``cv`` and ``tune``."""
        p.add_argument("input", help="CSV/TSV with a text column, or a text file (one doc per line)")
        p.add_argument("--text-col", default="text")
        p.add_argument("--config", default=None, help="built-in config name or JSON/YAML file")
        p.add_argument("--method", choices=["custom", "tsk", "stk", "twk"], default=None,
                       help="kernel preset (overrides the config's)")
        p.add_argument("--preprocess", default=None,
                       help="pre-processing preset (topicstriker, stk, twk, light)")
        p.add_argument("--set", action="append", metavar="KEY=VALUE",
                       help="kernel parameter, e.g. --set text_kernel=dsk --set n_topics=40")

    g = sub.add_parser("gram", help="compute a Gram matrix on all documents and save it as .npy")
    common(g)
    g.add_argument("--out", required=True)

    for name, hlp in (("cv", "leak-free stratified k-fold evaluation"),
                      ("tune", "cross-validated grid search over the config's tuning grid")):
        c = sub.add_parser(name, help=hlp)
        common(c)
        c.add_argument("--label-col", default="label")
        c.add_argument("--classifier", choices=["svm", "xgb"], default=None)
        c.add_argument("--C", type=float, default=None)
        c.add_argument("--folds", type=int, default=None)
        c.add_argument("--seed", type=int, default=None)
        c.add_argument("--out", default=None, help="write the results as JSON")
        if name == "tune":
            c.add_argument("--grid", default=None,
                           help="JSON param grid (kernel__x / clf__x keys) replacing the config's")
            c.add_argument("--scoring", default=None)
            c.add_argument("--save", default=None, help="write the best configuration here")
            c.add_argument("--top", type=int, default=10, help="settings shown in the table")

    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    if args.cmd == "list":
        from .config import list_configs
        from .kernels import KERNELS, PRESETS
        from .preprocess import PRESETS as PRE
        print("kernels (--set text_kernel=NAME):")
        for k, (name, _) in KERNELS.items():
            print(f"  {k:5s} {name}")
        print("methods: custom (TextKernel), tsk (TopicStringKernel), stk (SemanticTextKernel), "
              "twk (TopicWeightedKernel)")
        print("embeddings: word2vec, tfidf, transformer, precomputed")
        print("kernel presets:", ", ".join(PRESETS))
        print("pre-processing presets:", ", ".join(PRE))
        print("built-in configs:", ", ".join(list_configs()))
        return
    if args.cmd == "download-nltk":
        import nltk
        for res in ("stopwords", "wordnet", "omw-1.4"):
            nltk.download(res, quiet=True)
        return
    if args.cmd == "config":
        from .config import load_config, save_config
        if args.action == "show":
            print(json.dumps(load_config(args.target), indent=2))
        else:
            cfg = load_config(args.source)
            cfg["name"] = Path(args.target).stem
            print(f"wrote {save_config(cfg, args.target)}")
        return

    cfg = _config_from_args(args)
    texts, labels = read_corpus(args.input, args.text_col,
                                args.label_col if args.cmd in ("cv", "tune") else None)
    if args.cmd == "gram":
        from .config import build_kernel
        K = build_kernel(cfg).fit_transform(texts)
        np.save(args.out, K)
        print(f"[semkernels] {len(texts)} documents, Gram matrix {K.shape} "
              f"in {time.perf_counter() - t0:.1f}s", file=sys.stderr)
        return
    y = np.asarray(labels)
    if args.cmd == "cv":
        from .tuning import evaluate
        res = evaluate(texts, y, cfg, folds=args.folds, seed=args.seed)
        res.pop("y_pred")
        res.update(config=cfg, n_docs=len(y))
        print(json.dumps(res, indent=1, default=_json_default))
    else:
        from .config import save_config
        from .tuning import tune
        grid = json.loads(args.grid) if args.grid else None
        res = tune(texts, y, cfg, param_grid=grid, cv=args.folds, scoring=args.scoring,
                   seed=args.seed, refit=False, verbose=True)
        print(res.table(args.top))
        print(f"\nbest: {res.best_score:.4f} with {json.dumps(res.best_params, default=str)}")
        if args.save:
            print(f"best configuration written to {save_config(res.best_config, args.save)}")
        res = {"best_params": res.best_params, "best_score": res.best_score,
               "best_config": res.best_config, "results": res.results}
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, default=_json_default))
    print(f"[semkernels] {args.cmd} finished in {time.perf_counter() - t0:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
