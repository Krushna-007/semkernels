# semkernels

[![tests](https://github.com/nikhilvc1990/semkernels/actions/workflows/tests.yml/badge.svg)](https://github.com/nikhilvc1990/semkernels/actions/workflows/tests.yml)
[![docs](https://github.com/nikhilvc1990/semkernels/actions/workflows/docs.yml/badge.svg)](https://nikhilvc1990.github.io/semkernels/)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://github.com/nikhilvc1990/semkernels/blob/master/LICENSE)
[![Python 3.10-3.13](https://img.shields.io/badge/python-3.10--3.13-blue.svg)](https://github.com/nikhilvc1990/semkernels/blob/master/pyproject.toml)

Kernel methods for semantic text analysis in one installable Python package.
It brings together the three kernel families from the research of
Nikhil V Chandran, based on his thesis 'Kernel Based Approaches for Semantic Text Analysis':

| Method | Class | Idea |
|---|---|---|
| **Topic String Kernels** (TopicStriKer, *Results in Engineering* 17, 2023) | `TopicStringKernel` | LDA cuts each document down to its *topic sequence*, the words that belong to its own topics. A string kernel (SSK, SK, WDK, DSK, ...) is then computed on those much shorter sequences. |
| **Semantic Text Kernels** (*Eng. Appl. of AI* 166, 2026) | `SemanticTextKernel` | An interpretable text kernel (string kernel or set-similarity coefficient) is averaged with a semantic embedding kernel (cosine similarity of Word2Vec or BERT vectors). Optional topic-space reduction. |
| **Topic-Weighted Kernels** (*IEEE Access* 13, 2025) | `TopicWeightedKernel` | Thresholded LDA topic proportions are weighted by each topic's word mass, optionally with an embedding term added. It is an explicit feature map, so the kernel is always PSD. |

These methods share building blocks, and the package keeps one copy of each:

* `semkernels.kernels`: string kernels and similarity coefficients on token
  sequences, at character or token granularity, checked against ports of Harry's
  C code. Includes the Word, Spectrum/N-gram, String Subsequence (four
  back-ends), Weighted Degree and Distance Substitution kernels, plus Otsuka, Simpson, Jaccard,
  Braun-Blanquet, Sørensen-Dice, Sokal-Sneath and 2nd Kulczynski
  coefficients. There are also the cosine/linear kernels for embeddings.
* `semkernels.topics`: LDA with one interface for two back-ends: a Numba
  collapsed Gibbs sampler with no extra dependency, and gensim's variational LDA.
  Both support `transform` for documents LDA was not fitted on. Also contains topic
  sequences and the TWK topic weights.
* `semkernels.preprocess`: one configurable pre-processor. Its presets
  reproduce each paper's pipeline exactly (`topicstriker`, `stk`, `twk`, `light`).
* `semkernels.embeddings`: Word2Vec document vectors and BERT-family
  fine-tuning or pooled embeddings (`mean` or `cls`).
* `semkernels.classify`: SVM on precomputed kernels (C grid, multi-label) and
  XGBoost on the empirical kernel map (landmarks, early stopping), with CV helpers.
* `semkernels.mkl` / `semkernels.stats`: kernel averaging, KTA (alignf),
  EasyMKL and paired t-tests.
* `semkernels.config` / `semkernels.tuning`: per-dataset JSON/YAML configs,
  leak-free cross-validation and grid search.

## Install

Requires Python 3.10 or newer (Linux, macOS, Windows). Python 3.9 reached end of life in October 2025 and is not supported.

```bash
git clone https://github.com/nikhilvc1990/semkernels.git && cd semkernels
pip install .                    # core: numpy, scipy, scikit-learn, numba, nltk, rapidfuzz, xgboost
pip install ".[gensim]"          # + gensim LDA and Word2Vec
pip install ".[transformers]"    # + torch / transformers for BERT embeddings
pip install ".[yaml]"            # + YAML configs
semkernels download-nltk        # stop words and WordNet for pre-processing
```

On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`.

Once the package is released on PyPI, `pip install semkernels` will work too.

## Documentation

The user guide and API reference are built with Sphinx from `docs/`
(`pip install ".[docs]" && sphinx-build -b html docs docs/_build/html`) and
published at <https://nikhilvc1990.github.io/semkernels/> once GitHub Pages is
enabled. A runnable example is in [`examples/quickstart.py`](https://github.com/nikhilvc1990/semkernels/blob/master/examples/quickstart.py).

## Quick start

```python
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from semkernels import TextKernel, TopicStringKernel, SemanticTextKernel, TopicWeightedKernel

# Any method is an sklearn transformer: fit on training texts,
# fit_transform -> K(train, train), transform -> K(new, train)
model = make_pipeline(TopicStringKernel(n_topics=40, text_kernel="ssk"),
                      SVC(kernel="precomputed"))
model.fit(train_texts, y_train)          # raw strings (or token lists with preprocess=None)
pred = model.predict(test_texts)         # LDA never sees the test documents

# Mix components freely: topic-sequence SSK + TF-IDF embeddings + TWK topic term
k = TextKernel(topic_reduction=True, n_topics=30, text_kernel="ssk",
               embedding="tfidf", topic_weighting=True,
               weights={"text": 0.5, "embedding": 0.3, "topic": 0.2})

# STK with BERT [CLS] vectors computed inside the kernel
stk = SemanticTextKernel(text_kernel="jc", embedding="transformer",
                         embedding_params={"model_name": "bert-base-uncased", "pooling": "cls"})

# TWK BERT: fine-tune the encoder on the training split during fit
twk = TopicWeightedKernel(embedding="transformer",
                          embedding_params={"finetune": True, "epochs": 2})
```

### The framework

`TextKernel` combines up to three components. Each one is learned from the
training documents only:

| Component | Turn on with | What it is |
|---|---|---|
| text | `text_kernel="ssk"` (any of 13 kernels) | A string kernel or set coefficient on the documents. With `topic_reduction=True` it runs on their LDA topic sequences instead |
| embedding | `embedding="word2vec" \| "tfidf" \| "transformer" \| "precomputed"` | Cosine kernel of document vectors |
| topic | `topic_weighting=True` | TWK term: thresholded topic proportions weighted by topic word mass |

`K = w_text K_text + w_embedding K_embedding + w_topic K_topic`. When `weights`
is not set, the active components are averaged.
`TopicStringKernel`, `SemanticTextKernel` and `TopicWeightedKernel` are
`TextKernel` with each paper's defaults. Every parameter stays tunable, so
`GridSearchCV`, `cross_val_score` and `clone` all work.

Single kernels also have train-test forms:
`cross_kernel(name, docs_new, docs_train)` returns the (new, train) block of the joint
Gram matrix without computing the rest.

## Per-dataset configs and tuning

A config is a JSON or YAML file. It sets the pre-processing and kernel
settings, the classifier, the CV protocol and a tuning grid for one dataset:

```json
{
  "name": "my-reviews",
  "kernel": {"method": "tsk", "preprocess": "topicstriker", "n_topics": 40,
             "text_kernel": "ssk", "kernel_params": {"n": 2, "lam": 0.1}},
  "classifier": {"type": "svm", "C": 1.0},
  "cv": {"folds": 10, "seed": 0},
  "tuning": {"cv": 5, "scoring": "f1_weighted",
             "param_grid": {"kernel__n_topics": [20, 40, 80],
                            "kernel__text_kernel": ["sk", "ssk", "jc"],
                            "clf__C": [0.1, 1, 10]}}
}
```

```python
from semkernels import load_config, evaluate, tune, build_pipeline
from semkernels.config import save_config

res = tune(texts, labels, "my-reviews.json")    # leak-free CV grid search
print(res.table(10))
save_config(res.best_config, "my-reviews.best.json")
scores = evaluate(texts, labels, res.best_config)  # 10-fold accuracy / F1
model = res.best_estimator                         # Pipeline refit on all data
```

`tune` computes each kernel setting's matrices once per fold and reuses them
across the whole classifier grid. Use `kernel__method` in a grid to compare
methods; see the built-in `default` config. A setting that fails is recorded
with its error and the search moves on.

Built-in configs (`semkernels list`): `default` is a general starting
point whose grid compares the three methods. `topicstriker-bbc`,
`-reuters10` and `-20ng`, `stk`, `stk-topic`, `twk` and `twk-word2vec` reproduce the papers'
settings. Copy one and edit it for your own data:
`semkernels config init mine.json --from twk`.

## Command line

```bash
semkernels list
semkernels config init mine.json --from default
semkernels tune  data.csv --config mine.json --save best.json
semkernels cv    data.csv --config best.json
semkernels gram  data.csv --method tsk --set text_kernel=dsk --set n_topics=40 --out K.npy
semkernels cv    data.csv --method twk --set n_topics=20 --classifier xgb
```

`data.csv` needs a `text` column, plus a `label` column for `cv` and `tune`
(`--text-col`, `--label-col`). `--set` overrides a kernel parameter, and dotted keys
reach nested ones (`--set kernel_params.n=3`).

## Relation to the reproduction repositories

The experiment drivers, dataset loaders, figures and results of each paper
stay in their own repositories:
[topicstriker](https://github.com/nikhilvc1990/topicstriker),
[semantictextkernels](https://github.com/nikhilvc1990/semantictextkernels),
[topicweightedkernels](https://github.com/nikhilvc1990/topicweightedkernels).
This package holds the reusable method code. Where the three code bases had
duplicate implementations, one was kept:

| Component | Kept from | Notes |
|---|---|---|
| SK, WDK (incl. shift), DSK (linear/poly/neg/rbf), WK | topicstriker | STK's token-only versions dropped; both were tested against the same Harry ports |
| SSK | topicstriker (`dp`, `features`, `sparse`) + STK (`grid`) | `grid` is the exact sparse-grid DP from STK. About 20x faster than `dp` on word tokens. `backend="auto"` picks it for word tokens when `sparse` does not apply or would need more than `max_feature_bytes` of memory |
| Similarity coefficients | STK | |
| Gibbs LDA, topic sequences | topicstriker | + fold-in `transform`, + STK's `top_topic` fallback |
| gensim LDA | STK / TWK | wrapped behind the Gibbs LDA interface |
| Kernel normalisation | topicstriker | a document with zero self-similarity gets a unit diagonal, and two empty documents have SSK 0 (Harry and the STK code use 1 here) |
| Word2Vec | TWK (adds fine-tuning epochs) | `STK_WORD2VEC` holds the STK settings |
| Transformer fine-tuning / embeddings | TWK | + `pooling="cls"` for STK |
| Classifiers | merged | TopicStriKer CVA, STK landmarks, TWK C grid and early stopping |
| MKL, t-test | STK | |
| Train-test (cross) kernels, LDA fold-in | the three repos' train-test PRs | merged into `cross_kernel` and `TextKernel`, + `grid` SSK and coefficient cross kernels |

## Tests

```bash
pip install -e ".[test,gensim,yaml]"
pytest --cov=semkernels
```

The suite brings over the tests of all three repositories, including their train-test
(cross) kernel tests. It covers brute-force
and Harry-port checks for every kernel, the TWK reference transcription, LDA,
topic sequences, MKL and statistics. On top of those are tests for the
pre-processing presets, the `TextKernel` framework (train/test blocks, sklearn
pipelines, weights), configs, tuning, the CLI and the transformer embedding path
(with a tiny randomly initialised BERT, skipped when torch is not installed).
CI runs the suite on Linux (Python 3.10-3.13), macOS and Windows, and reports
coverage with Numba compilation both on and off so that compiled kernels are
measured too.

## Contributing

Bug reports, feature requests and pull requests are welcome; see
[CONTRIBUTING.md](https://github.com/nikhilvc1990/semkernels/blob/master/CONTRIBUTING.md). Everyone taking part is expected to follow
the [code of conduct](https://github.com/nikhilvc1990/semkernels/blob/master/CODE_OF_CONDUCT.md). Changes are listed in
[CHANGELOG.md](https://github.com/nikhilvc1990/semkernels/blob/master/CHANGELOG.md).

## Citing

If you use `semkernels`, please cite the paper(s) of the method(s) you use.
[CITATION.cff](https://github.com/nikhilvc1990/semkernels/blob/master/CITATION.cff) has the details, and GitHub's "Cite this repository"
button gives BibTeX.

* N. V. Chandran, V. S. Anoop, S. Asharaf. TopicStriKer: A topic kernels-powered
  approach for text classification. *Results in Engineering* 17 (2023) 100949.
  [doi:10.1016/j.rineng.2023.100949](https://doi.org/10.1016/j.rineng.2023.100949)
* N. V. Chandran, V. S. Anoop, S. Asharaf. Semantic text kernels: A hybrid
  interpretable framework for deep semantic analysis in textual data.
  *Engineering Applications of Artificial Intelligence* 166 (2026) 113568.
  [doi:10.1016/j.engappai.2025.113568](https://doi.org/10.1016/j.engappai.2025.113568)
* N. V. Chandran, V. S. Anoop, S. Asharaf. Topic-weighted kernels: Text kernels
  integrating topic weights and deep word embeddings for semantic text analytics.
  *IEEE Access* 13 (2025) 77918-77930.
  [doi:10.1109/ACCESS.2025.3565816](https://doi.org/10.1109/ACCESS.2025.3565816)

## License

BSD 3-Clause; see [LICENSE](https://github.com/nikhilvc1990/semkernels/blob/master/LICENSE).
