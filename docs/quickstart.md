# Quick start

## Classify texts with a precomputed-kernel SVM

Every method is a scikit-learn transformer. `fit_transform` returns the
training Gram matrix K(train, train) and `transform` returns K(new, train).

```python
from sklearn.datasets import fetch_20newsgroups
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from semkernels import TopicStringKernel

cats = ["sci.space", "rec.autos", "talk.politics.guns"]
train = fetch_20newsgroups(subset="train", categories=cats, remove=("headers", "footers", "quotes"))
test = fetch_20newsgroups(subset="test", categories=cats, remove=("headers", "footers", "quotes"))

model = make_pipeline(TopicStringKernel(n_topics=30, text_kernel="sk"),
                      SVC(kernel="precomputed"))
model.fit(train.data[:600], train.target[:600])
print("accuracy:", model.score(test.data[:300], test.target[:300]))
```

A runnable version is in
[`examples/quickstart.py`](https://github.com/nikhilvc1990/semkernels/blob/master/examples/quickstart.py).

## The three methods

```python
from semkernels import TopicStringKernel, SemanticTextKernel, TopicWeightedKernel

tsk = TopicStringKernel(n_topics=40, text_kernel="ssk")       # string kernel on LDA topic sequences
stk = SemanticTextKernel(text_kernel="jc", embedding="tfidf")  # interpretable kernel + embedding kernel
twk = TopicWeightedKernel(n_topics=20, embedding="word2vec")   # weighted topic proportions + embeddings
```

## Mixing components

```python
from semkernels import TextKernel

k = TextKernel(topic_reduction=True, n_topics=30, text_kernel="ssk",
               embedding="tfidf", topic_weighting=True,
               weights={"text": 0.5, "embedding": 0.3, "topic": 0.2})
K_train = k.fit_transform(train_texts)
K_test = k.transform(test_texts)
```

## Tune on your own dataset

```python
from semkernels import tune

res = tune(texts, labels, "default")   # built-in config comparing all three methods
print(res.table(10))
model = res.best_estimator
```

See {doc}`configs` for writing a per-dataset config.
