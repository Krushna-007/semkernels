# Installation

`semkernels` needs Python 3.10 or newer and runs on Linux, macOS and Windows.

## From source

Until the first release is on PyPI, install from a clone of the repository:

```bash
git clone https://github.com/nikhilvc1990/semkernels.git
cd semkernels
pip install .
```

Once released, `pip install semkernels` installs the same package.

On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`.

## Optional extras

The core install (NumPy, SciPy, scikit-learn, Numba, NLTK, RapidFuzz,
XGBoost) covers every string kernel, the Gibbs-sampling LDA, TF-IDF
embeddings, the classifiers, MKL and tuning. Extras add back-ends:

| Extra | Adds | Needed for |
|---|---|---|
| `gensim` | gensim | variational LDA (`lda_backend="gensim"`), Word2Vec embeddings |
| `transformers` | torch, transformers | BERT-family embeddings and fine-tuning |
| `yaml` | PyYAML | YAML config files |
| `all` | all of the above | |
| `test` | pytest, pytest-cov | running the test suite |
| `docs` | Sphinx, Furo, MyST | building this documentation |

```bash
pip install ".[gensim,yaml]"
```

### GPUs for the `transformers` extra

`pip install ".[transformers]"` installs whatever torch build pip picks, which
is CPU-only on Windows. For an NVIDIA GPU, install torch from PyTorch's own
index first, then the extra. RTX 50-series (Blackwell) cards need a CUDA 12.8
build, torch 2.7 or newer:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install ".[transformers]"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The extra needs transformers 4.56 or newer.

## NLTK data

The pre-processing presets use NLTK stop words and WordNet. Download them once:

```bash
semkernels download-nltk
```

## Checking the install

```bash
python -c "import semkernels; print(semkernels.__version__)"
semkernels list
pytest            # from a clone, after pip install ".[test,gensim,yaml]"
```
