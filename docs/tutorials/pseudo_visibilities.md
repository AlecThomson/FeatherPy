---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Pseudo-visibilities for joint imaging

Instead of feathering two images, you can turn a single-dish image into
_pseudo-visibilities_ and image them together with the interferometer data
(joint deconvolution), for example with
[WSClean](https://wsclean.readthedocs.io). The deconvolver then sees the short
spacings directly.

This tutorial converts a simulated single-dish image into pseudo-visibilities,
checks them against the visibilities the sky should have, and writes them to a
Measurement Set. Writing Measurement Sets needs the optional `python-casacore`
dependency (`pip install "featherpy[ms]"`).

```{code-cell} ipython3
import tempfile
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from casacore import tables
from radio_beam import Beam

from featherpy.beams import fwhm_to_sigma
from featherpy.logger import setup_logging
from featherpy.pseudovis import (
    image_to_pseudo_visibilities,
    make_sin_wcs,
    phase_centre_from_ms,
    primary_beam_fwhm,
    write_measurement_set,
)

setup_logging()
workdir = Path(tempfile.mkdtemp())
```

## A simulated single-dish image

The sky is two circular Gaussian sources: an extended one at the phase centre
and a compact one 0.25 degrees away. A dish with a 15 arcminute beam observes
it, and the image is in Jy/beam.

```{code-cell} ipython3
frequency = 1.4 * u.GHz
wavelength = frequency.to(u.m, equivalencies=u.spectral())
phase_centre = SkyCoord(150 * u.deg, -30 * u.deg, frame="fk5")

# (flux in Jy, l offset in rad, m offset in rad, sigma in rad)
sources = [
    (2.0, 0.0, 0.0, np.deg2rad(8 / 60)),
    (0.5, np.deg2rad(0.2), np.deg2rad(-0.15), np.deg2rad(0.5 / 60)),
]

sd_beam = Beam(15 * u.arcmin)
n_pix, pix = 256, 3 * u.arcmin
wcs = make_sin_wcs(phase_centre, pix, n_pix)

index = np.arange(n_pix) - (wcs.wcs.crpix[0] - 1)
l_2d, m_2d = np.meshgrid(
    np.deg2rad(wcs.wcs.cdelt[0]) * index, np.deg2rad(wcs.wcs.cdelt[1]) * index
)
beam_var = fwhm_to_sigma(sd_beam.major).to_value(u.rad) ** 2
image_jy_sr = np.zeros_like(l_2d)
for flux, l0, m0, sigma in sources:
    var = sigma**2 + beam_var
    r2 = (l_2d - l0) ** 2 + (m_2d - m0) ** 2
    image_jy_sr += flux / (2 * np.pi * var) * np.exp(-0.5 * r2 / var)
sd_image = (image_jy_sr * u.Jy / u.sr).to(
    u.Jy / u.beam, equivalencies=u.beam_angular_area(sd_beam.sr)
)

fig = plt.figure(figsize=(5, 4))
ax = fig.add_subplot(projection=wcs)
im = ax.imshow(sd_image.value, origin="lower", cmap="inferno")
ax.set_title("Single-dish image (Jy/beam), central 2 degrees")
zoom = 20  # pixels either side of the centre
centre_pix = n_pix // 2
ax.set_xlim(centre_pix - zoom, centre_pix + zoom)
ax.set_ylim(centre_pix - zoom, centre_pix + zoom)
ax.coords[0].set_axislabel("RA")
ax.coords[1].set_axislabel("Dec")
fig.colorbar(im, ax=ax);
```

## Making the pseudo-visibilities

The interferometer has 12 m antennas, so its primary beam is about
$1.13\,\lambda/D$ across. FeatherPy multiplies the deconvolved single-dish image
by a Gaussian model of that primary beam, so the pseudo-visibilities measure the
same apparent sky as the interferometer.

Given the noise of the single-dish image, it also sets each visibility's weight.
Here the image noise is 5 mJy/beam.

```{code-cell} ipython3
pb_fwhm = primary_beam_fwhm(12 * u.m, frequency)
print(f"Primary beam FWHM: {pb_fwhm.to(u.arcmin):.1f}")

pseudo_vis = image_to_pseudo_visibilities(
    sd_data=sd_image,
    sd_beam=sd_beam,
    sd_wcs=wcs,
    frequency=frequency,
    phase_centre=phase_centre,
    pb_fwhm=pb_fwhm,
    sd_rms=5 * u.mJy / u.beam,
)
print(f"{len(pseudo_vis)} visibilities out to {pseudo_vis.uv_max:.1f}")
print(f"Noise per visibility (real or imaginary part): {pseudo_vis.sigma:.4f}")
```

The visibilities lie on a regular grid in one half of the $uv$-plane (the other
half is their complex conjugate), out to the largest uv-distance at which the
single-dish beam can still be deconvolved reliably.

```{code-cell} ipython3
uvw = pseudo_vis.uvw.to_value(u.m)
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(uvw[:, 0], uvw[:, 1], s=4, c=pseudo_vis.weight, cmap="viridis")
ax.set_xlabel("u (m)")
ax.set_ylabel("v (m)")
ax.set_aspect("equal")
ax.set_title("Pseudo-visibility sampling, coloured by weight");
```

## Checking them against the sky

The visibilities of a Gaussian source seen through a Gaussian primary beam are
known analytically: the product of the two Gaussians is again a Gaussian. We
compare those with the pseudo-visibilities, using the Measurement Set sign
convention, $V(u, v) = \int I(l, m)\, e^{+2\pi i (ul + vm)}\, dl\, dm$.

```{code-cell} ipython3
u_l, v_l = uvw[:, 0] / wavelength.to_value(u.m), uvw[:, 1] / wavelength.to_value(u.m)
pb_var = fwhm_to_sigma(pb_fwhm).to_value(u.rad) ** 2

expected = np.zeros(len(pseudo_vis), dtype=complex)
for flux, l0, m0, sigma in sources:
    s2 = sigma**2
    amp = flux * pb_var / (s2 + pb_var) * np.exp(-0.5 * (l0**2 + m0**2) / (s2 + pb_var))
    var = s2 * pb_var / (s2 + pb_var)
    lc, mc = np.array([l0, m0]) * pb_var / (s2 + pb_var)
    expected += (
        amp
        * np.exp(-2 * np.pi**2 * var * (u_l**2 + v_l**2))
        * np.exp(2j * np.pi * (u_l * lc + v_l * mc))
    )

uv_dist = np.hypot(uvw[:, 0], uvw[:, 1])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(uv_dist, np.abs(pseudo_vis.vis), ".", ms=3, label="Pseudo-visibilities")
ax1.plot(uv_dist, np.abs(expected), ".", ms=1, label="Expected")
ax1.set_xlabel("uv-distance (m)")
ax1.set_ylabel("Amplitude (Jy)")
ax1.legend()
ax2.plot(uv_dist, np.abs(pseudo_vis.vis - expected), ".", ms=3)
ax2.set_xlabel("uv-distance (m)")
ax2.set_ylabel("|Pseudo - expected| (Jy)")
fig.tight_layout()

error = np.max(np.abs(pseudo_vis.vis - expected)) / np.abs(expected).max()
print(f"Largest error: {error:.2%} of the peak amplitude")
assert error < 0.02
```

## Writing a Measurement Set

{func}`~featherpy.pseudovis.write_measurement_set` writes the visibilities to a
single-channel Measurement Set with Stokes I in both parallel-hand correlations.
Each visibility is on its own baseline, between fictitious antennas.

```{code-cell} ipython3
ms_path = workdir / "sd_pseudo.ms"
write_measurement_set(pseudo_vis, ms_path, dish_diameter=12 * u.m)

with tables.table(str(ms_path), ack=False) as ms:
    print(f"Rows: {ms.nrows()}")
    print(f"DATA shape: {ms.getcol('DATA').shape}")
print(f"Phase centre: {phase_centre_from_ms(ms_path).to_string('hmsdms')}")
```

## From a FITS image, and imaging with WSClean

For a single-dish FITS image, {func}`~featherpy.pseudovis.sd_fits_to_ms` (or the
`featherpy-pseudovis` command) does all of the above. It reads the unit, beam
and frequency from the header, and with `--template-ms` it takes the phase
centre from the interferometer's Measurement Set:

```bash
featherpy-pseudovis sd_image.fits sd_pseudo.ms \
    --template-ms interferometer.ms \
    --int-dish-diameter 12 \
    --sd-rms 0.05
```

Then image both Measurement Sets together:

```bash
wsclean -name joint -size 4096 4096 -scale 2asec -weight briggs 0 \
    -multiscale -niter 100000 -auto-mask 3 -auto-threshold 1 \
    interferometer.ms sd_pseudo.ms
```

See {doc}`/pseudovis` for how the pseudo-visibilities and their weights are
computed, and the things to check before imaging.
