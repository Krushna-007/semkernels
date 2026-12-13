# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Per-dataset configurations.

A configuration is a JSON (or YAML, with PyYAML installed) document:

.. code-block:: json

    {
      "name": "my-dataset",
      "description": "free text",
      "kernel": {"method": "tsk", "n_topics": 40, "text_kernel": "ssk",
                 "kernel_params": {"n": 2}},
      "classifier": {"type": "svm", "C": 1.0},
      "cv": {"folds": 10, "seed": 0, "scoring": "accuracy"},
      "tuning": {"param_grid": {"kernel__n_topics": [20, 40, 80],
                                "kernel__text_kernel": ["sk", "ssk"],
                                "clf__C": [0.1, 1, 10]},
                 "cv": 5, "scoring": "f1_weighted"}
    }

``kernel`` holds :class:`semkernels.TextKernel` parameters plus ``method``
(``custom``, ``tsk``, ``stk``, ``twk``: which preset supplies the defaults).
``classifier`` holds ``type`` (``svm`` or ``xgb``) and its parameters.
Grid keys use scikit-learn's ``kernel__<param>`` / ``clf__<param>`` names.

Built-in configurations (:func:`list_configs`) reproduce the settings of the
three papers and give a general starting point (``default``); load one,
change what you need, and :func:`save_config` it for your dataset.
"""
from __future__ import annotations

import copy
import json
from importlib import resources
from pathlib import Path

DEFAULT_CV = {"folds": 10, "seed": 0, "scoring": "accuracy"}


def list_configs() -> list:
    """Names of the built-in configurations."""
    return sorted(p.name[:-5] for p in resources.files("semkernels.configs").iterdir()
                  if p.name.endswith(".json"))


def _read(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml
        return yaml.safe_load(text)
    return json.loads(text)


def load_config(name_or_path, **overrides) -> dict:
    """A built-in configuration by name, a JSON/YAML file, or a dict (copied).
    ``overrides`` are merged into the top-level sections, e.g.
    ``load_config("default", kernel={"n_topics": 20})``."""
    if isinstance(name_or_path, dict):
        cfg = copy.deepcopy(name_or_path)
    else:
        p = Path(str(name_or_path))
        if p.suffix.lower() in (".json", ".yaml", ".yml") and p.exists():
            cfg = _read(p)
        else:
            res = resources.files("semkernels.configs").joinpath(f"{name_or_path}.json")
            if not res.is_file():
                raise FileNotFoundError(f"no config file or built-in config {name_or_path!r}; "
                                        f"built-ins: {list_configs()}")
            cfg = json.loads(res.read_text(encoding="utf-8"))
    for key, val in overrides.items():
        if isinstance(val, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = {**cfg[key], **val}
        else:
            cfg[key] = val
    validate_config(cfg)
    return cfg


def save_config(cfg: dict, path) -> Path:
    """Write ``cfg`` as JSON (or YAML for a .yaml/.yml path)."""
    validate_config(cfg)
    path = Path(path)
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    else:
        path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return path


def validate_config(cfg: dict) -> None:
    """Raise ``ValueError`` if ``cfg`` has unknown sections, methods or kernel parameters."""
    from .framework import METHODS, TextKernel

    unknown = set(cfg) - {"name", "description", "source", "kernel", "classifier", "cv", "tuning"}
    if unknown:
        raise ValueError(f"unknown config sections {sorted(unknown)}")
    kern = dict(cfg.get("kernel", {}))
    method = kern.pop("method", "custom")
    if method not in METHODS:
        raise ValueError(f"unknown kernel method {method!r}; choose from {sorted(METHODS)}")
    valid = set(TextKernel().get_params())
    bad = set(kern) - valid
    if bad:
        raise ValueError(f"unknown kernel parameters {sorted(bad)}; valid: {sorted(valid)}")
    clf = cfg.get("classifier", {})
    if clf.get("type", "svm") not in ("svm", "xgb"):
        raise ValueError("classifier.type must be 'svm' or 'xgb'")
    grid = cfg.get("tuning", {}).get("param_grid", {})
    grids = grid if isinstance(grid, list) else [grid]
    for g in grids:
        for k in g:
            if not (k.startswith("kernel__") or k.startswith("clf__")):
                raise ValueError(f"tuning key {k!r} must start with 'kernel__' or 'clf__'")
            if k.startswith("kernel__") and k[8:] not in valid | {"method"}:
                raise ValueError(f"tuning key {k!r}: unknown kernel parameter")


def build_kernel(cfg: dict):
    """The :class:`semkernels.TextKernel` described by ``cfg["kernel"]``."""
    from .framework import make_kernel

    kern = dict(cfg.get("kernel", {}))
    return make_kernel(kern.pop("method", "custom"), **kern)


def build_classifier(cfg: dict):
    """Build the classifier described by the config's ``classifier`` section."""
    from .classify import make_classifier

    clf = dict(cfg.get("classifier", {}))
    return make_classifier(clf.pop("type", "svm"), **clf)


def build_pipeline(cfg: dict):
    """``Pipeline([("kernel", TextKernel), ("clf", classifier)])``: fit on
    raw training texts, predict raw new texts."""
    from sklearn.pipeline import Pipeline

    cfg = load_config(cfg)
    return Pipeline([("kernel", build_kernel(cfg)), ("clf", build_classifier(cfg))])
