# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Paired one-sided t-test used to compare a combined kernel to its base
kernel over repeated splits (STK paper, Section 5.4)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_ttest(base, comb) -> dict:
    """H0: mean(comb - base) <= 0 vs H1: > 0 (paired by split)."""
    base, comb = np.asarray(base, float), np.asarray(comb, float)
    d = comb - base
    if np.allclose(d, d[0]):
        # zero-variance differences: t is undefined (infinite when the mean differs from 0)
        t = np.inf if d.mean() > 0 else (-np.inf if d.mean() < 0 else np.nan)
        p = 0.0 if d.mean() > 0 else 1.0
    else:
        r = stats.ttest_rel(comb, base, alternative="greater")
        t, p = float(r.statistic), float(r.pvalue)
    return dict(base_mean=base.mean(), base_sd=base.std(ddof=1), comb_mean=comb.mean(),
                comb_sd=comb.std(ddof=1), delta=d.mean(), t=t, df=len(d) - 1, p=p,
                significant=bool(p < 0.05))
