# semkernels

**Kernel methods for semantic text analysis in one Python library.**

`semkernels` unifies three published families of text kernels behind a single
scikit-learn compatible framework:

- **Topic String Kernels** (TopicStriKer) (Chandran et al., *Results in Engineering*, 2023)
- **Semantic Text Kernels** (STK) (Chandran et al., *Engineering Applications of Artificial Intelligence*, 2026)
- **Topic-Weighted Kernels** (TWK) (Chandran et al., *IEEE Access*, 2025)

All three are presets of one class, {class}`semkernels.TextKernel`, which mixes
a string-kernel component, an embedding component and a topic component. Every
model is fitted on training documents only, so the kernels plug straight into
`SVC(kernel="precomputed")`, `Pipeline`, `GridSearchCV` and cross-validation
without test documents leaking into LDA, Word2Vec or a fine-tuned encoder.

```{toctree}
:maxdepth: 2
:caption: User guide

install
quickstart
methods
framework
configs
cli
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
citing
contributing
changelog
```
