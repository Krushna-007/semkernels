# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Small shared helpers: seeding, logging and slugs."""
from __future__ import annotations

import logging
import random
import re
import sys

import numpy as np

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Seed Python's, NumPy's and (if installed) PyTorch's random generators."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover - torch is optional
        pass


def get_logger(name: str = "semkernels") -> logging.Logger:
    """Return the package logger, writing timestamped lines to stderr."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s",
                                               "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def slug(text: str) -> str:
    """Lower-case ``text`` and replace runs of non-alphanumerics with ``-``."""
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()
