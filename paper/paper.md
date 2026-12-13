---
title: 'semkernels: A unified Python library of topic, string and semantic kernels for text analysis'
tags:
  - Python
  - kernel methods
  - string kernels
  - topic models
  - natural language processing
  - text classification
authors:
  - name: Nikhil V. Chandran
    corresponding: true
    affiliation: "1, 2"
  - name: V. S. Anoop
    affiliation: 3
  - name: S. Asharaf
    affiliation: 4
affiliations:
  - name: Indian Institute of Information Technology and Management - Kerala, Thiruvananthapuram, India
    index: 1
  - name: Cochin University of Science and Technology, Kochi, India
    index: 2
  - name: AFFILIATION TO CONFIRM
    index: 3
  - name: Kerala University of Digital Sciences, Innovation and Technology, Thiruvananthapuram, India
    index: 4
date: 6 December 2026
bibliography: paper.bib
---

<!-- DRAFT. Items marked TODO need the authors' input before submission:
     ORCIDs, affiliation 3, the research impact evidence and the benchmark
     table (being produced with the library on BBC News and other corpora). -->

# Summary

Kernel methods classify and cluster documents through a similarity function,
the kernel, rather than through explicit feature vectors. Text kernels can be
interpretable, because they compare documents by the substrings, words or
topics they share, and they work with standard kernel machines such as support
vector machines. `semkernels` is a Python library that brings three families
of text kernels, previously published as separate methods, into one
framework: Topic String Kernels [@chandran2023topicstriker], Semantic Text
Kernels [@chandran2026stk] and Topic-Weighted Kernels [@chandran2025twk].
It provides 13 string kernels and set-similarity coefficients, two latent
Dirichlet allocation (LDA) back-ends [@blei2003lda], Word2Vec, TF-IDF and
transformer document embeddings, kernel classifiers, multiple kernel learning,
per-dataset configuration files and cross-validated tuning, all behind the
scikit-learn estimator interface [@pedregosa2011sklearn].

# Statement of need

The three methods address complementary weaknesses of classical string
kernels [@lodhi2002ssk]. Topic String Kernels shorten each document to its
*topic sequence*, the words that belong to its own LDA topics, which reduces
the cost of a string kernel and focuses it on thematic content. Semantic Text
Kernels average an interpretable text kernel with an embedding kernel so that
documents that use different words for the same meaning are still similar.
Topic-Weighted Kernels compare documents through shared topics weighted by
how concentrated each topic is, optionally adding fine-tuned BERT embeddings,
and are positive semi-definite by construction.

Each method was released as research code for its paper. Those code bases
had their own pre-processing, their own LDA implementations, and computed
only transductive Gram matrices over the whole corpus, so test documents were
seen by the topic model and the methods could not be compared on equal terms.
`semkernels` is aimed at NLP and machine learning researchers and
practitioners who want to (i) apply these kernels to their own corpora with
a few lines of code, (ii) compare them, and each against simpler baselines,
under identical pre-processing, topic models, folds and classifiers, and
(iii) build new combinations, such as a string kernel on topic sequences plus
a topic-weighted term plus BERT embeddings, without writing glue code.

# State of the field

General machine learning toolkits such as SHOGUN [@sonnenburg2010shogun] and
scikit-learn accept precomputed kernels but provide no text kernels.
Harry [@rieck2016harry] computes many string similarity measures from the
command line, but has no topic models, embeddings or train/test workflow.
Topic modelling libraries such as gensim [@rehurek2010gensim] and BERTopic
[@grootendorst2022bertopic] produce topic representations but no kernels, and
transformer libraries [@wolf2020transformers] provide embeddings only. No
existing package implements topic sequences, topic-weighted kernels or the
hybrid semantic text kernels. Extending one of these tools was considered,
but each would need the other components added from scratch, so the library
instead builds on them: it wraps gensim and transformers as optional
back-ends, ports and tests against Harry's kernel definitions, and follows
the scikit-learn API so that its estimators work with the existing model
selection tools.

# Software design

The central class, `TextKernel`, is a scikit-learn transformer that combines
up to three components, each fitted on the training documents only:

$$K = w_{\text{text}} K_{\text{text}} + w_{\text{emb}} K_{\text{emb}} + w_{\text{topic}} K_{\text{topic}}.$$

The text component is any of the 13 kernels, applied to the documents or to
their topic sequences; the embedding component is the cosine kernel of
Word2Vec, TF-IDF, transformer or precomputed vectors; the topic component is
the topic-weighted kernel. `fit_transform` returns the training Gram matrix
and `transform` returns the kernel between new and training documents, so the
estimator can be placed in a `Pipeline` before `SVC(kernel="precomputed")` and
used in `GridSearchCV` with no leakage of test documents into LDA, Word2Vec or
a fine-tuned encoder. The three published methods are presets of this class
with their papers' defaults (`TopicStringKernel`, `SemanticTextKernel`,
`TopicWeightedKernel`), and every parameter remains tunable.

Several design choices follow from the methods' cost profile. The string
subsequence kernel has four exact back-ends (dynamic programming, explicit
features, a sparse index and a sparse-grid recursion) selected automatically
by granularity; the inner loops are compiled with Numba [@lam2015numba] and
parallelised. Every kernel has a cross form that computes only the
new-versus-training block. LDA is available as a dependency-free collapsed
Gibbs sampler with fold-in inference for unseen documents, or through gensim.
Heavy dependencies (gensim, PyTorch, transformers) are optional and imported
lazily. Per-dataset JSON or YAML configuration files record pre-processing,
kernel, classifier, cross-validation and tuning settings, and the tuner
computes each kernel setting once per fold and reuses it across the
classifier grid. A command line tool exposes the same functions for users who
do not write Python.

The test suite checks every kernel against brute-force implementations and
ports of Harry's C code, checks that Gram matrices are symmetric and positive
semi-definite where theory says so, checks that cross kernels equal the
corresponding blocks of joint Gram matrices, and reproduces the reference
transcription of the topic-weighted kernel algorithm. Continuous integration
runs the tests on Linux, macOS and Windows and on Python 3.10 to 3.13, and
reports coverage.

# Research impact statement

The library implements the methods of three peer-reviewed articles
[@chandran2023topicstriker; @chandran2026stk; @chandran2025twk] and the
accompanying doctoral thesis, and ships configuration files that reproduce
their experimental settings on BBC News, Reuters and 20 Newsgroups.

TODO (authors): add a head-to-head benchmark of the three methods and
baselines run with this library on shared datasets (accuracy, macro-F1,
run time and memory, on the same hardware and folds), and concrete evidence
of use beyond the original papers (students, collaborators, courses,
follow-up work).

# AI usage disclosure

TODO (authors): confirm and complete. Generative AI (Anthropic's Claude Code,
model Claude Opus 5.5) was used to help port the three research code bases
into the unified package, write tests, documentation and continuous
integration configuration, and draft this paper. The authors designed the
methods, reviewed the code and its tests, checked the results against the
original implementations, and edited and approved the text.

# Acknowledgements

TODO (authors): funding and acknowledgements.

# References
