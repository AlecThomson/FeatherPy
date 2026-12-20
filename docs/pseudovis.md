# Pseudo-visibilities

As an alternative to feathering images, FeatherPy can convert a single-dish
image into _pseudo-visibilities_, to be imaged together with the interferometer
data (joint deconvolution), for example with
[WSClean](https://wsclean.readthedocs.io). Writing them to a Measurement Set
needs the optional
[python-casacore](https://github.com/casacore/python-casacore) dependency
(`pip install "featherpy[ms]"`).

The tutorial {doc}`tutorials/pseudo_visibilities` works through an example.

## Usage

```bash
featherpy-pseudovis sd_image.fits sd_pseudo.ms \
    --template-ms interferometer.ms \
    --int-dish-diameter 12 \
    --sd-rms 0.05
wsclean -name joint -size 4096 4096 -scale 2asec -weight briggs 0 \
    -multiscale -niter 100000 -auto-mask 3 -auto-threshold 1 \
    interferometer.ms sd_pseudo.ms
```

From Python, {func}`~featherpy.pseudovis.sd_fits_to_ms` does the same, and
{func}`~featherpy.pseudovis.image_to_pseudo_visibilities` works on an image in
memory.

## Method

The method follows the "total power to visibilities" (TP2VIS) approach of Koda
et al. (2011, ApJS, 193, 19; 2019, PASP, 131, 054505):

1. Regrid the single-dish image, converted to Jy/sr (from K or Jy/beam), onto an
   orthographic (SIN) grid centred on the phase centre.
2. Deconvolve the single-dish beam in the $uv$-plane, out to where its response
   falls to `--beam-threshold` (default 0.1), with a smooth roll-off beyond (see
   {doc}`feathering`).
3. Multiply by a Gaussian model of the interferometer's primary beam, with a
   FWHM of `--pb-factor` $\times\,\lambda/D$ (default $1.13\,\lambda/D$, a
   tapered aperture), so that the pseudo-visibilities measure the same apparent
   sky as the interferometer.
4. Fourier transform, and sample one half of the $uv$-plane on a regular grid,
   out to `--uv-max`. By default this is the deconvolution limit less the width
   of the primary beam's Fourier transform, so that every sample is fully
   constrained by well-deconvolved single-dish data.
5. Write the visibilities, with $w = 0$, to a single-channel Measurement Set.
   They use the Measurement Set sign convention,
   $V(u, v) = \int I(l, m)\, e^{+2\pi i (ul + vm)}\, dl\, dm$, and both
   parallel-hand correlations hold Stokes I.

## Weights

Given the noise of the single-dish image (`--sd-rms`, in the image's units), the
noise on the real or imaginary part of each pseudo-visibility is

$$
\sigma = \mathrm{rms}\,\sqrt{\frac{\sum A^2\,\Delta\Omega}{\Omega_\mathrm{beam}}},
$$

the image noise times the square root of the number of single-dish beams in the
primary-beam-weighted field ($A$ is the primary beam, $\Delta\Omega$ the pixel
solid angle and $\Omega_\mathrm{beam}$ the single-dish beam's solid angle).
Neighbouring samples are correlated, so the weights are divided by the number of
samples per independent $uv$ cell, which keeps the total information correct.
`--weight-scale` multiplies all the weights; without `--sd-rms`, all the weights
are equal to `--weight-scale`.

## Things to check

- The phase centre must match the interferometer data: use `--template-ms` or
  `--phase-centre`. Directions are FK5 (J2000), as in most Measurement Sets.
- The single dish should be larger than the interferometer's antennas, so that
  the deconvolved $uv$-range reaches beyond the primary beam's footprint in the
  $uv$-plane and overlaps the shortest baselines.
- The primary beam model is Gaussian, for a single pointing. It is already
  applied to the pseudo-visibilities, so do not ask WSClean to apply a beam to
  them: the pseudo-telescope is unknown to EveryBeam.
- The single-dish image is at a single frequency. With `-channels-out` > 1 it
  contributes to one output channel only.
