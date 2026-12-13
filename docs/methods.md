# The three kernel families

This page summarises each method and how it maps onto the library. The full
derivations, proofs and experiments are in the original papers; see
{doc}`citing`.

## Topic String Kernels (TopicStriKer)

Chandran, Anoop and Asharaf, *Results in Engineering* 17 (2023) 100949.

String kernels compare documents by the substrings they share, but their
cost grows with document length. TopicStriKer first fits LDA on the training
documents. For each document $d$ it keeps the topics with proportion
$\theta_{dt} \ge \mu$, and reduces the document to its **topic sequence**: the
words of $d$, in their original order, that are among the top $T_w$ words of one
of those topics. A string kernel $k_s$ is then computed on the much shorter
sequences:

$$
K_{\text{TSK}}(d_i, d_j) = k_s\big(\mathrm{TS}(d_i), \mathrm{TS}(d_j)\big).
$$

In the library: {class}`semkernels.TopicStringKernel`, or
`TextKernel(topic_reduction=True, text_kernel=...)`, with `n_topics`,
`n_top_words` ($T_w$) and `mu` ($\mu$). Any of the 13 kernels can be used for
$k_s$: string subsequence (`ssk`), spectrum (`sk`), n-gram (`ngk`), weighted
degree (`wdk`), distance substitution (`dsk`), word (`wk`) and seven
set-similarity coefficients.

## Semantic Text Kernels (STK)

Chandran, Anoop and Asharaf, *Engineering Applications of Artificial
Intelligence* 166 (2026) 113568.

Interpretable kernels (string kernels, set-similarity coefficients) capture
surface overlap; embedding kernels capture meaning. STK averages the two:

$$
K_{\text{STK}}(d_i, d_j) = \tfrac12\, k_{\text{text}}(d_i, d_j)
  + \tfrac12\, \cos\big(e(d_i), e(d_j)\big),
$$

where $e(\cdot)$ is a Word2Vec or BERT document vector. An optional topic-space
reduction (the TopicStriKer reduction above) shortens the documents first.

In the library: {class}`semkernels.SemanticTextKernel`, or
`TextKernel(text_kernel=..., embedding=...)`. The weights are free
parameters (`weights={"text": a, "embedding": b}`).

## Topic-Weighted Kernels (TWK)

Chandran, Anoop and Asharaf, *IEEE Access* 13 (2025) 77918-77930.

TWK compares documents through the topics they share, weighting each topic by
how concentrated it is. With $C_t$ the total probability of the top `topn`
words of topic $t$, $w_t = C_t$ (or 1 if $C_t = 0$), and topic proportions
below $\tau$ set to zero,

$$
K_{\text{TWK}}(d_i, d_j) = \sum_t w_t\, \theta_{it}\, \theta_{jt}
  + \langle e(d_i), e(d_j) \rangle .
$$

The second term (TWK Word2Vec / TWK BERT) is optional. TWK is the linear
kernel of the explicit feature map
$\phi(d) = [\sqrt{w} \odot \theta_d,\; e(d)]$, so it is always positive
semi-definite.

In the library: {class}`semkernels.TopicWeightedKernel`, or
`TextKernel(topic_weighting=True, ...)` with `tau` and `topn`.

## What unification adds

The three code bases each had their own LDA, pre-processing and kernel
implementations. In `semkernels` they share one copy of each, so:

- the methods can be compared on identical pre-processing, topic models,
  folds and classifiers;
- components can be combined (for example a topic-sequence SSK plus a TWK
  topic term plus BERT embeddings) in one estimator;
- every method gets train/test kernels, per-dataset configs and
  cross-validated tuning from the same framework.
