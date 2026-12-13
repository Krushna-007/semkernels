# BBC News benchmark

Dataset: BBC News (5 classes), 2,225 articles from the
[suraj-deshmukh mirror](https://github.com/suraj-deshmukh/BBC-Dataset-News-Classification),
deduplicated by whitespace-normalised text to **2,125 documents**.

Protocol: stratified 10-fold CV (seed 0), SVM on the precomputed kernel with C = 1.
Every model (preprocessing vocabulary, LDA, Word2Vec, TF-IDF) is fitted on the
training folds only; test documents are mapped with cross kernels K(test, train).
Hardware: 4-core Intel Xeon, Python 3.13. Time is wall-clock for all 10 folds.

Reproduce: `BBC_CSV=path/to/dataset.csv python benchmarks/bbc/run_bbc.py`
(raw numbers in `results.json`, log in `run.log`).

| Method | Accuracy (%) | Macro-F1 (%) | Time (s) |
|---|---|---|---|
| TSK SK (with TM) | 95.67 ± 0.86 | 95.55 | 96 |
| SK (without TM) | 94.31 ± 1.09 | 94.21 | 25 |
| TSK SSK (with TM) | 95.81 ± 0.82 | 95.69 | 101 |
| SSK (without TM) | 94.45 ± 1.13 | 94.37 | 41 |
| TSK WDK (with TM) | 92.71 ± 1.23 | 92.47 | 89 |
| WDK (without TM) | 67.77 ± 1.75 | 61.07 | 9 |
| TSK DSK (with TM) | 96.00 ± 1.25 | 95.89 | 101 |
| DSK (without TM) | 96.00 ± 1.25 | 95.89 | 76 |
| TSK WK (with TM) | 96.89 ± 0.77 | 96.80 | 90 |
| WK (without TM) | 97.69 ± 0.77 | 97.61 | 10 |
| TF-IDF cosine (baseline) | 97.84 ± 0.87 | 97.75 | 10 |
| Word2Vec cosine (baseline) | 95.72 ± 1.19 | 95.46 | 56 |
| STK JC + Word2Vec | 96.80 ± 0.81 | 96.67 | 62 |
| STK SSK + Word2Vec | 96.66 ± 1.16 | 96.48 | 87 |
| TWK Base (40 topics) | 96.42 ± 1.51 | 96.36 | 89 |
| TWK Word2Vec | 97.08 ± 1.49 | 96.99 | 226 |
| Mixed (TSK SSK + TF-IDF + TWK term) | 97.41 ± 0.93 | 97.33 | 103 |
| **Tuned best: JC + TF-IDF** | **98.31 ± 0.48** | **98.25** | 15 |

## Tuning

`tune()` searched 54 settings (method, kernel, topics, tau, C) with 5-fold CV in 567 s.
Best overall: JC text kernel + TF-IDF embedding (CV accuracy 0.9798), re-scored
above with 10 folds. Best TWK: 50 topics, tau 0.01, C = 10 (0.9699). Best TSK:
40 topics, SSK, C = 1 (0.9605). C = 0.1 underfits every kernel (0.47 to 0.57).

## Comparison with the papers

The papers use different splits, so numbers are indicative, not head-to-head.

- **TopicStriKer** (Results in Eng. 2023), transductive Gram, same protocol and metric as the paper.
  Paper with TM: SK 94.92, SSK 94.96, DSK 96.23, WDK 92.66, WK 96.33.
  semkernels transductive reproduction: SK 95.58, SSK 95.81, DSK 95.72, WDK 92.47, WK 96.94.
  Topic modelling helps SK, SSK and especially WDK (+25 points); it does not help WK on BBC.
- **STK** (EAAI 2026), single 80/20 split on all 2,225 docs: W+JC 0.980, W+SSK 0.978
  accuracy (paper setting reproduced). Under 10-fold CV on the deduplicated set they score 96.8 / 96.7.
- **TWK** (IEEE Access 2025), 1780/445 split, F1: paper TWK Base 0.960, TWK W2V 0.982;
  reproduction TWK Base 0.930, TWK W2V 0.9685, TF-IDF 0.964.

## Caveats

- Peak memory was not measured.
- BBC is easy for lexical baselines: TF-IDF cosine is within 0.5 points of the best kernel.
  Harder datasets (Reuters-10, 20 Newsgroups) are needed for a fuller comparison.
