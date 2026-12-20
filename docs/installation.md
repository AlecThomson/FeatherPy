# Installation

FeatherPy is pure Python and needs Python 3.10 or later.

From PyPI:

```bash
pip install featherpy
```

The latest version from GitHub:

```bash
pip install git+https://github.com/AlecThomson/FeatherPy
```

## Optional dependencies

Writing pseudo-visibilities to a Measurement Set needs
[python-casacore](https://github.com/casacore/python-casacore):

```bash
pip install "featherpy[ms]"
```

python-casacore publishes binary wheels for Linux (x86-64) only. Elsewhere, pip
builds it from source, which needs the casacore C++ libraries; conda-forge also
packages it.

## Development

Clone the repository and install it in editable mode with the test dependencies:

```bash
git clone https://github.com/AlecThomson/FeatherPy
cd FeatherPy
pip install -e ".[test,docs]"
```

The checks are run with [nox](https://nox.thea.codes):

```bash
nox -s lint     # pre-commit hooks (ruff, mypy, ...)
nox -s ty       # type checking with ty
nox -s tests    # the test suite
nox -s docs     # build these docs, executing the tutorials
```
