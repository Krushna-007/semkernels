# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
import csv
import os

import numpy as np


def load_bbc(path=os.environ.get("BBC_CSV", "data/bbc/dataset.csv")):
    csv.field_size_limit(10**9)
    rows = list(csv.reader(open(path, encoding="utf-8", errors="replace")))[1:]
    seen, texts, labels = set(), [], []
    for text, lab in rows:
        key = " ".join(text.split())
        if key in seen:
            continue
        seen.add(key)
        texts.append(text)
        labels.append(lab)
    return texts, np.array(labels)
