# Command line interface

FeatherPy installs two commands.

## `featherpy`

Feather a low resolution (single-dish) and a high resolution (interferometer)
FITS image. See {doc}`feathering`.

```{argparse}
:module: featherpy.cli
:func: get_parser
:prog: featherpy
```

## `featherpy-pseudovis`

Convert a single-dish FITS image into a Measurement Set of pseudo-visibilities.
See {doc}`pseudovis`.

```{argparse}
:module: featherpy.pseudovis_cli
:func: get_parser
:prog: featherpy-pseudovis
```
