# FeatherPy

[![Actions Status][actions-badge]][actions-link]
[![Documentation Status][rtd-badge]][rtd-link]

[![PyPI version][pypi-version]][pypi-link]
[![PyPI platforms][pypi-platforms]][pypi-link]

[![GitHub Discussion][github-discussions-badge]][github-discussions-link]

<!-- SPHINX-START -->

<!-- prettier-ignore-start -->
[actions-badge]:            https://github.com/AlecThomson/FeatherPy/workflows/CI/badge.svg
[actions-link]:             https://github.com/AlecThomson/FeatherPy/actions
[github-discussions-badge]: https://img.shields.io/static/v1?label=Discussions&message=Ask&color=blue&logo=github
[github-discussions-link]:  https://github.com/AlecThomson/FeatherPy/discussions
[pypi-link]:                https://pypi.org/project/FeatherPy/
[pypi-platforms]:           https://img.shields.io/pypi/pyversions/FeatherPy
[pypi-version]:             https://img.shields.io/pypi/v/FeatherPy
[rtd-badge]:                https://readthedocs.org/projects/featherpy/badge/?version=latest
[rtd-link]:                 https://featherpy.readthedocs.io/en/latest/?badge=latest

<!-- prettier-ignore-end -->

Combine images in the Fourier domain.

## Installation

This package is written in pure Python, with all dependencies (including the
Python version) specified in the `pyproject.toml`.

PyPI (stable):

```
pip install featherpy
```

GitHub (latest):

```
pip install git+https://github.com/AlecThomson/FeatherPy
```

## Usage

Command line:

```
$ featherpy -h
usage: featherpy [-h] -c FEATHER_CENTRE -s FEATHER_SIGMA [-u OUTER_UV_CUT]
                 [-lu LOW_RES_UNIT] [-hu HIGH_RES_UNIT] [-f SCALING_FACTOR]
                 [-p] [-o] [-d] [-b BEAM_THRESHOLD] [--padding PADDING]
                 [--high-res-pb HIGH_RES_PB] [--pb-cutoff PB_CUTOFF]
                 low_res_file high_res_file output_file [frequency]

Feather two FITS files

positional arguments:
  low_res_file          Low resolution FITS file
  high_res_file         High resolution FITS file
  output_file           Output feathered FITS file
  frequency             Frequency of the data in Hz. Read from the FITS
                        headers if not given (default: None)

options:
  -h, --help            show this help message and exit
  -c, --feather-centre FEATHER_CENTRE
                        UV centre of the feathering function in meters. Should
                        lie between the interferometer's shortest baseline and
                        the single dish's diameter
  -s, --feather-sigma FEATHER_SIGMA
                        UV width of the feathering function in meters
  -u, --outer-uv-cut OUTER_UV_CUT
                        Outer UV cut in meters (default: None)
  -lu, --low-res-unit LOW_RES_UNIT
                        Unit of the low resolution data. Will try to read from
                        BUNIT if not provided (default: None)
  -hu, --high-res-unit HIGH_RES_UNIT
                        Unit of the high resolution data. Will try to read
                        from BUNIT if not provided (default: None)
  -f, --scaling-factor SCALING_FACTOR
                        Scaling factor for the low resolution data. If not
                        provided, it is fitted in the overlap region, tying
                        the flux scale to the high resolution data; use 1 to
                        keep the low resolution flux scale (default: None)
  -p, --do-feather-plot
                        Make a plot of the feathering (default: False)
  -o, --overwrite       Overwrite the output file if it exists (default:
                        False)
  -d, --skip-deconvolution
                        Skip the deconvolution step (default: False)
  -b, --beam-threshold BEAM_THRESHOLD
                        Smallest low resolution beam response (in the uv-
                        plane) that is deconvolved exactly; the data are
                        rolled off beyond it (default: 0.1)
  --padding PADDING     Padding of each side of the images before the FFT, as
                        a fraction of their size (default: 0.5)
  --high-res-pb HIGH_RES_PB
                        Primary beam image on the high resolution grid. The
                        high resolution image is taken to be primary beam
                        corrected; both images are feathered as apparent sky
                        and the result is primary beam corrected (default:
                        None)
  --pb-cutoff PB_CUTOFF
                        Blank pixels where the primary beam is below this
                        (default: 0.1)
```

Python API:

```python
from featherpy.core import feather_from_fits
```

See the [API docs][rtd-link] for further detail.

## Algorithm

Here I follow the technique outlined by
[Weiss et al. 2001](https://ui.adsabs.harvard.edu/abs/2001A%26A...365..571W/abstract).
For further reading the see the
[CASA Feather documentation and references](https://casadocs.readthedocs.io/en/stable/notebooks/image_combination.html#Feather-&-CASAfeather).

Two input images are required a 'low resolution' image and a 'high resolution'
image. I assume the 'low resolution' is sensitive to all spatial scales, as is
typical for a single-dish radio image, and that the 'high resolution' image is
missing short spacing scales.

Weighting between the two images is done in the $uv$-plane in units of metres. I
assume that:

- There is sufficient $uv$ overlap between the two images
- The images are measured at the same frequency and with the same bandwidth
- The images can be converted to units of Jy/sr (from Jy/beam, Jy/sr or
  brightness temperature)

I weight between the images in the $uv$-plane using a logistic (sigmoid)
function. You must specify both the mid-point of the overlap in $uv$ space and
the 1$\sigma$ overlap (which I approximately convert to the slope of the
logistic function). Choose a centre between the interferometer's shortest
baseline and the single dish's diameter, several $\sigma$ above zero: the low
resolution image should get all the weight at zero spacing (a warning is given
if it gets less than 99%).

Steps:

- Read both images; take the frequency from the headers if not given
- Convert both images to Jy/sr
- Regrid the low resolution image to match the high resolution image
- Optionally (`--high-res-pb`) multiply both images by the interferometer
  primary beam, so that they show the same (apparent) sky
- Pad both images by reflection (`--padding`) to suppress edge effects
- FFT both images
- Deconvolve the low resolution beam where its response is at least
  `--beam-threshold`, rolling off smoothly beyond rather than amplifying noise,
  and reconvolve with the high resolution beam
- Optionally apply an outer $uv$ cut to the low resolution data
- Scale the low resolution data, by `--scaling-factor` or by a least-squares fit
  in the overlap region (which ties the flux scale to the high resolution image)
- Calculate weights in the $uv$-plane and combine the FFTs as a weighted sum
- FFT back to the image domain and remove the padding
- Optionally divide by the primary beam, and blank pixels that were blank in the
  high resolution image (or below `--pb-cutoff`)
- Convert the feathered image to Jy/beam, and write it with the high resolution
  image's header

## Pseudo-visibilities for joint imaging

As an alternative to feathering images, a single-dish image can be converted
into _pseudo-visibilities_ and imaged together with the interferometer data
(joint deconvolution), for example with
[WSClean](https://wsclean.readthedocs.io). This needs the optional
[python-casacore](https://github.com/casacore/python-casacore) dependency to
write Measurement Sets:

```
pip install "featherpy[ms]"
```

Command line:

```
featherpy-pseudovis sd_image.fits sd_pseudo.ms \
    --template-ms interferometer.ms \
    --int-dish-diameter 12 \
    --sd-rms 0.05
wsclean -name joint -size 4096 4096 -scale 2asec -weight briggs 0 \
    -multiscale -niter 100000 -auto-mask 3 -auto-threshold 1 \
    interferometer.ms sd_pseudo.ms
```

Python API:

```python
from featherpy.pseudovis import image_to_pseudo_visibilities, sd_fits_to_ms
```

The method follows the "total power to visibilities" approach of Koda et al.
(2011, ApJS, 193, 19; 2019, PASP, 131, 054505):

- Regrid the single-dish image (converted to Jy/sr; K and Jy/beam are supported)
  onto an orthographic (SIN) grid centred on the phase centre
- Deconvolve the single-dish beam in the $uv$-plane, out to where its response
  falls to `--beam-threshold` (default 0.1), with a smooth roll-off beyond
- Multiply by a Gaussian model of the interferometer primary beam (FWHM
  `--pb-factor` $\times\,\lambda/D$, default $1.13\,\lambda/D$), so that the
  pseudo-visibilities measure the same apparent sky as the interferometer
- Fourier transform, and sample one half of the $uv$-plane on a regular grid out
  to `--uv-max`. By default this is the deconvolution limit less the width of
  the primary beam's Fourier transform, so every sample is fully constrained by
  well-deconvolved single-dish data
- Write the visibilities ($w = 0$) to a single-channel Measurement Set, using
  the Measurement Set sign convention, with Stokes I in both parallel-hand
  correlations

Weights: given the single-dish image noise (`--sd-rms`, in the image's units),
the noise on each pseudo-visibility is
$\sigma = \mathrm{rms}\sqrt{\sum A^2\,\Delta\Omega / \Omega_\mathrm{beam}}$ (the
image rms times the square root of the number of beams in the
primary-beam-weighted field). Neighbouring samples are correlated, so weights
are reduced by the number of samples per independent $uv$ cell, keeping the
total information correct. `--weight-scale` multiplies all weights. Without
`--sd-rms` all weights are equal to `--weight-scale`.

Things to check:

- The phase centre must match the interferometer data: use `--template-ms` (or
  `--phase-centre`)
- The single-dish dish should be larger than the interferometer antennas, so
  that the deconvolved $uv$-range reaches beyond the primary beam's footprint in
  the $uv$-plane and overlaps with the shortest baselines
- The primary beam model is Gaussian and for a single pointing. It is already
  applied to the pseudo-visibilities, so do not ask WSClean to apply a beam to
  them (the pseudo-telescope is unknown to EveryBeam)
- The single-dish image is a single frequency. With `-channels-out` > 1 it
  contributes to one output channel only
