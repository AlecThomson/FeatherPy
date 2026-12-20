# Feathering

Feathering combines two images of the same sky in the Fourier domain. FeatherPy
follows the technique of
[Weiss et al. (2001)](https://ui.adsabs.harvard.edu/abs/2001A%26A...365..571W/abstract);
for further reading, see the
[CASA feather documentation](https://casadocs.readthedocs.io/en/stable/notebooks/image_combination.html#Feather-&-CASAfeather)
and its references.

The tutorial {doc}`tutorials/feathering` works through an example.

## Assumptions

FeatherPy takes a _low resolution_ image, assumed to be sensitive to all spatial
scales as a single-dish image is, and a _high resolution_ image, assumed to be
missing the short spacings as an interferometer image is. It assumes that:

- the two images overlap in the $uv$-plane;
- they were measured at the same frequency, with the same bandwidth;
- they can be converted to Jy/sr: from Jy/beam, Jy/sr or brightness temperature
  (K, which needs the frequency).

## Weighting

The images are weighted in the $uv$-plane, in metres, with a logistic (sigmoid)
function: the high resolution weight rises from 0 to 1 and the low resolution
weight falls from 1 to 0, and they sum to 1 everywhere. You set the mid-point of
the crossover (`feather_centre`, `--feather-centre`) and its 1$\sigma$ width
(`feather_sigma`, `--feather-sigma`), which is converted approximately to the
slope of the sigmoid.

Choose a centre between the interferometer's shortest baseline and the single
dish's diameter, several $\sigma$ above zero: the low resolution image should
get all the weight at zero spacing. FeatherPy warns if it gets less than 99 %.

## Steps

1. Read both images, and take the frequency from the headers if it is not given.
2. Convert both images to Jy/sr.
3. Regrid the low resolution image onto the high resolution grid.
4. Optionally (`--high-res-pb`), multiply both images by the interferometer's
   primary beam, so that they show the same apparent sky.
5. Pad both images by reflection (`--padding`), to suppress edge effects, and
   Fourier transform them.
6. Deconvolve the low resolution beam where its response is at least
   `--beam-threshold`. Beyond that the data are rolled off smoothly rather than
   divided by an ever smaller beam response, which would amplify the noise. Then
   convolve with the high resolution beam.
7. Optionally, apply an outer $uv$ cut (`--outer-uv-cut`) to the low resolution
   data.
8. Scale the low resolution data, by `--scaling-factor` or by a least-squares
   fit in the overlap region, which ties the flux scale to the high resolution
   image.
9. Weight the two transforms and add them.
10. Transform back to an image, and remove the padding.
11. Optionally, divide by the primary beam. Blank the pixels that were blank in
    the high resolution image, or where the primary beam is below `--pb-cutoff`.
12. Convert the result to Jy/beam (of the high resolution beam), and write it
    with the high resolution image's header.

## Deconvolving the low resolution beam

The single-dish beam is assumed to be Gaussian, with the size and position angle
given by `BMAJ`, `BMIN` and `BPA` in the header. Dividing by its Fourier
transform is exact where the beam's response is at least `--beam-threshold`
(default 0.1). Beyond that, the inverse rolls off to zero with a raised cosine,
over a further 20 % in uv-distance, instead of growing without bound.

A real single-dish beam has sidelobes and an error beam that a Gaussian does not
model, so the deconvolution is least accurate near the threshold. Keep the
feathering crossover well inside it, or raise the threshold.
