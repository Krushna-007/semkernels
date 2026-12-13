# Per-dataset configs and tuning

A config is a JSON or YAML file that sets the pre-processing and kernel
settings, the classifier, the cross-validation protocol and a tuning grid for
one dataset:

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
from semkernels import evaluate, tune
from semkernels.config import save_config

res = tune(texts, labels, "my-reviews.json")    # leak-free CV grid search
print(res.table(10))
save_config(res.best_config, "my-reviews.best.json")
scores = evaluate(texts, labels, res.best_config)
model = res.best_estimator                         # Pipeline refit on all data
```

`tune` computes each kernel setting's matrices once per fold and reuses them
across the classifier grid. Put `kernel__method` in a grid to compare methods.
A setting that fails is recorded with its error and the search continues.

## Built-in configs

`semkernels list` shows them. `default` is a general starting point whose grid
compares the three methods. `topicstriker-bbc`, `topicstriker-reuters10`,
`topicstriker-20ng`, `stk`, `stk-topic`, `twk` and `twk-word2vec` hold the
papers' settings. Copy one to start your own:

```bash
semkernels config init mine.json --from twk
```
