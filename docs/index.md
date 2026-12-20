# FeatherPy

FeatherPy combines radio astronomy images of the same sky made at different
resolutions, typically a single-dish image, which has all the large-scale
emission, and an interferometer image, which has the fine detail but is missing
the short spacings.

It offers two ways to do it:

- **Feathering** ({doc}`feathering`): combine the two images in the Fourier
  domain, with complementary weights in the $uv$-plane.
- **Pseudo-visibilities** ({doc}`pseudovis`): turn the single-dish image into
  visibilities, and image them together with the interferometer data, for
  example with [WSClean](https://wsclean.readthedocs.io).

```bash
pip install featherpy          # feathering
pip install "featherpy[ms]"    # and pseudo-visibility Measurement Sets
```

Start with the {doc}`tutorials/feathering` tutorial.

```{toctree}
:maxdepth: 2
:hidden:
:caption: Getting started

installation
tutorials/feathering
tutorials/pseudo_visibilities
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: User guide

feathering
pseudovis
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: Reference

cli
api
```
