# Contributing to semkernels

Thanks for your interest in improving `semkernels`. Bug reports, feature
requests, documentation fixes and code are all welcome.

## Reporting a bug or asking for a feature

Open an issue on [GitHub](https://github.com/nikhilvc1990/semkernels/issues)
and pick the matching template. For a bug, include the `semkernels` and Python
versions, your operating system, a minimal code example and the full error
message.

For questions about using the library, open an issue with the "question" label.

## Setting up a development environment

```bash
git clone https://github.com/nikhilvc1990/semkernels.git
cd semkernels
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
semkernels download-nltk
```

## Making a change

1. Create a branch from `main`.
2. Write the change, with a test in `tests/` that fails without it.
3. Run the checks locally:

   ```bash
   ruff check .                       # lint
   pytest --cov=semkernels           # tests with coverage
   sphinx-build -b html docs docs/_build/html   # docs, if you changed them
   ```
4. Add a line under "Unreleased" in `CHANGELOG.md`.
5. Open a pull request. CI runs the tests on Linux, macOS and Windows, the
   linter, the docs build and a packaging check.

## Code guidelines

- Follow the scikit-learn estimator API: parameters are set in `__init__`
  only, learned state ends in `_`, and every model is fitted on training data
  only (`transform` returns K(new, train)).
- New kernels go in `semkernels/kernels/`, with a Gram-matrix function, a
  cross (train/test) function registered in `cross_kernel`, and a test that
  checks them against a brute-force implementation.
- Give every public function and class a docstring.
- Keep heavy dependencies (torch, transformers, gensim) optional and import
  them inside the functions that need them.

## Releasing (maintainers)

1. Update the version in `pyproject.toml`, `semkernels/__init__.py` and
   `CITATION.cff`, and move the "Unreleased" changelog entries under the new
   version.
2. Dry run: in GitHub, open Actions > release > Run workflow. This builds the
   package and uploads it to TestPyPI. Check it with
   `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ semkernels`.
   TestPyPI accepts each version once, so a second dry run of the same version
   fails at the upload step.
3. Tag the commit (`vX.Y.Z`, matching the version) and publish a GitHub
   release. The `release` workflow builds the package and uploads it to PyPI
   through trusted publishing.

## Code of conduct

Everyone taking part in this project is expected to follow the
[code of conduct](https://github.com/nikhilvc1990/semkernels/blob/master/CODE_OF_CONDUCT.md).
