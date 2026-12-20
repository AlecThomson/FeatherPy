# FeatherPy

[![Actions Status][actions-badge]][actions-link]
[![Documentation Status][rtd-badge]][rtd-link]
[![PyPI version][pypi-version]][pypi-link]
[![PyPI platforms][pypi-platforms]][pypi-link]

Combine radio astronomy images in the Fourier domain: feather a single-dish
image with an interferometer image, or turn the single-dish image into
pseudo-visibilities for joint imaging with WSClean.

```bash
pip install featherpy          # feathering
pip install "featherpy[ms]"    # and pseudo-visibility Measurement Sets
```

```bash
featherpy single_dish.fits interferometer.fits feathered.fits -c 35 -s 2
featherpy-pseudovis single_dish.fits sd_pseudo.ms --template-ms interferometer.ms --int-dish-diameter 12
```

**Documentation, tutorials and API reference:
<https://featherpy.readthedocs.io>**

<!-- prettier-ignore-start -->
[actions-badge]:  https://github.com/AlecThomson/FeatherPy/workflows/CI/badge.svg
[actions-link]:   https://github.com/AlecThomson/FeatherPy/actions
[pypi-link]:      https://pypi.org/project/FeatherPy/
[pypi-platforms]: https://img.shields.io/pypi/pyversions/FeatherPy
[pypi-version]:   https://img.shields.io/pypi/v/FeatherPy
[rtd-badge]:      https://readthedocs.org/projects/featherpy/badge/?version=latest
[rtd-link]:       https://featherpy.readthedocs.io/en/latest/
<!-- prettier-ignore-end -->
