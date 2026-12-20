---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Feathering a single-dish and an interferometer image

This tutorial feathers two simulated images of the same sky:

- an **interferometer** image, with a 1 arcminute beam, that is missing every
  spacing shorter than 30 m (so it has lost the large-scale emission);
- a **single-dish** image from a 64 m dish, in brightness temperature, which has
  all the large scales but only a ~14 arcminute beam.

Because the sky is simulated, we can check the feathered image against the
truth.

```{code-cell} ipython3
import tempfile
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from radio_beam import Beam
from scipy import fft

from featherpy.beams import fwhm_to_sigma
from featherpy.core import feather_from_fits, feather_weights
from featherpy.logger import setup_logging
from featherpy.pseudovis import make_sin_wcs

setup_logging()  # show FeatherPy's progress messages
workdir = Path(tempfile.mkdtemp())
```

## Simulating the sky

The sky is a sum of circular Gaussian components: two extended ones and a
compact one. We evaluate it on orthographic (SIN) grids, so a Gaussian beam can
be applied analytically.

```{code-cell} ipython3
frequency = 1.4 * u.GHz
wavelength = frequency.to(u.m, equivalencies=u.spectral())
centre = SkyCoord(150 * u.deg, -30 * u.deg, frame="fk5")

# (flux in Jy, l offset in deg, m offset in deg, sigma in arcmin)
components = [
    (3.0, 0.0, 0.0, 15.0),
    (1.0, 0.3, -0.2, 6.0),
    (0.5, -0.4, 0.3, 0.5),
]
total_flux = sum(flux for flux, *_ in components)


def sky(wcs, n_pix, beam=None):
    """The sky (Jy/sr), optionally convolved with a circular Gaussian beam."""
    index = np.arange(n_pix) - (wcs.wcs.crpix[0] - 1)
    l_2d, m_2d = np.meshgrid(
        np.deg2rad(wcs.wcs.cdelt[0]) * index, np.deg2rad(wcs.wcs.cdelt[1]) * index
    )
    beam_var = 0 if beam is None else fwhm_to_sigma(beam.major).to_value(u.rad) ** 2
    image = np.zeros_like(l_2d)
    for flux, l0, m0, sigma in components:
        var = np.deg2rad(sigma / 60) ** 2 + beam_var
        r2 = (l_2d - np.deg2rad(l0)) ** 2 + (m_2d - np.deg2rad(m0)) ** 2
        image += flux / (2 * np.pi * var) * np.exp(-0.5 * r2 / var)
    return image
```

### The interferometer image

We convolve the sky with the interferometer's 60 arcsecond beam, then remove the
spacings shorter than the shortest baseline, 30 m, in the Fourier domain. The
image is in Jy/beam, and it has the degenerate frequency and Stokes axes that
interferometer images usually have.

```{code-cell} ipython3
n_high, pix_high = 512, 30 * u.arcsec
high_beam = Beam(60 * u.arcsec)
wcs_high = make_sin_wcs(centre, pix_high, n_high)
jy_beam_high = u.beam_angular_area(high_beam.sr)

truth = (sky(wcs_high, n_high, high_beam) * u.Jy / u.sr).to_value(
    u.Jy / u.beam, equivalencies=jy_beam_high
)

shortest_baseline = 30 * u.m
freq = fft.fftfreq(n_high, d=pix_high.to_value(u.rad))
uv = np.hypot(*np.meshgrid(freq, freq)) * wavelength.to_value(u.m)
keep = 1 / (1 + np.exp(-(uv - shortest_baseline.to_value(u.m)) / 0.5))
interferometer = np.real(fft.ifft2(fft.fft2(truth) * keep))

header = high_beam.attach_to_header(wcs_high.to_header())
header["BUNIT"] = "Jy/beam"
header["RESTFRQ"] = frequency.to_value(u.Hz)
high_file = workdir / "interferometer.fits"
fits.writeto(high_file, interferometer[None, None].astype(np.float32), header)
```

### The single-dish image

A 64 m dish has a beam of about $1.2\,\lambda/D$. The single-dish image is on a
coarser grid, and in kelvin, as single-dish images often are.

```{code-cell} ipython3
dish_diameter = 64 * u.m
low_beam = Beam((1.2 * wavelength / dish_diameter * u.rad).to(u.arcmin))
n_low, pix_low = 150, 2 * u.arcmin
wcs_low = make_sin_wcs(centre, pix_low, n_low)

single_dish = (sky(wcs_low, n_low, low_beam) * u.Jy / u.sr).to(
    u.Jy / u.beam, equivalencies=u.beam_angular_area(low_beam.sr)
)
single_dish_k = single_dish.to(u.K, equivalencies=low_beam.jtok_equiv(frequency))

header = low_beam.attach_to_header(wcs_low.to_header())
header["BUNIT"] = "K"
low_file = workdir / "single_dish.fits"
fits.writeto(low_file, single_dish_k.value, header)
print(f"Single-dish beam: {low_beam.major.to(u.arcmin):.1f}")
```

```{code-cell} ipython3
fig = plt.figure(figsize=(12, 4))
panels = [
    ("Truth (Jy/beam)", truth, wcs_high),
    ("Interferometer (Jy/beam)", interferometer, wcs_high),
    ("Single dish (K)", single_dish_k.value, wcs_low),
]
for i, (title, image, wcs) in enumerate(panels, start=1):
    ax = fig.add_subplot(1, 3, i, projection=wcs)
    im = ax.imshow(image, origin="lower", cmap="inferno")
    ax.set_title(title)
    ax.coords[0].set_axislabel("RA")
    ax.coords[1].set_axislabel("Dec")
    fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
```

The interferometer image has negative bowls around the extended emission and
almost no total flux; the single-dish image has the flux but no detail.

## Choosing the feathering parameters

Feathering combines the two images in the $uv$-plane with complementary sigmoid
weights. You choose where the weights cross over (`feather_centre`) and how
quickly (`feather_sigma`), both in metres.

- The centre must lie in the overlap: above the interferometer's shortest
  baseline (30 m here), so the interferometer measures the scales it is given,
  and below the dish diameter (64 m), beyond which the single dish has no
  information.
- The single-dish image must get essentially all the weight at zero spacing.
  FeatherPy warns if it gets less than 99 %.
- Beyond the dish's `beam_threshold` (default 0.1 of its peak response), the
  single-dish data are rolled off rather than deconvolved, so keep the crossover
  well inside that.

```{code-cell} ipython3
feather_centre = 35 * u.m
feather_sigma = 2 * u.m

uv_m = np.linspace(0, 80, 400) * u.m
high_w, low_w = feather_weights(uv_m, feather_centre, feather_sigma)

# Response of the single-dish beam in the uv-plane
sigma_beam = fwhm_to_sigma(low_beam.major).to_value(u.rad)
uv_lambda = uv_m.to_value(u.m) / wavelength.to_value(u.m)
sd_response = np.exp(-2 * np.pi**2 * sigma_beam**2 * uv_lambda**2)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(uv_m, low_w, label="Single-dish weight")
ax.plot(uv_m, high_w, label="Interferometer weight")
ax.plot(uv_m, sd_response, "k:", label="Single-dish beam response")
ax.axvline(shortest_baseline.value, color="grey", ls="--", label="Shortest baseline")
ax.axvline(dish_diameter.value, color="grey", ls="-.", label="Dish diameter")
ax.set_xlabel("uv-distance (m)")
ax.set_ylabel("Weight / response")
ax.legend();
```

## Feathering

{func}`~featherpy.core.feather_from_fits` reads both files, takes the units from
`BUNIT` and the frequency from the headers, regrids the single-dish image onto
the interferometer grid, and writes the result with the interferometer image's
header. By default it also fits a scale factor for the single-dish data in the
overlap region, which ties the flux scale to the interferometer. Here both
images have the same flux scale, so we fix it to 1.

```{code-cell} ipython3
output_file = workdir / "feathered.fits"
result = feather_from_fits(
    low_res_file=low_file,
    high_res_file=high_file,
    output_file=output_file,
    feather_centre=feather_centre,
    feather_sigma=feather_sigma,
    low_res_scale_factor=1.0,
    do_feather_plot=True,
)
```

With `do_feather_plot=True` (`-p` on the command line), FeatherPy makes the
diagnostic plot above and saves it next to the output. It shows the amplitudes
of both data sets, their weights, and the weighted and feathered data against
uv-distance: the two data sets should agree in the overlap.

## Checking the result

```{code-cell} ipython3
feathered = fits.getdata(output_file)[0, 0]
pixels_per_beam = (high_beam.sr / pix_high**2).decompose().value

for name, image in [("Interferometer", interferometer), ("Feathered", feathered)]:
    flux = np.nansum(image) / pixels_per_beam
    print(f"{name:>14}: {flux:6.3f} Jy  (truth {total_flux:.3f} Jy)")

residual = feathered - truth
print(f"Largest error: {np.nanmax(np.abs(residual)) / truth.max():.2%} of the peak")
```

```{code-cell} ipython3
fig = plt.figure(figsize=(10, 4))
limit = np.nanmax(np.abs(residual))
for i, (title, image, style) in enumerate(
    [
        ("Feathered (Jy/beam)", feathered, {"cmap": "inferno"}),
        (
            "Feathered - truth (Jy/beam)",
            residual,
            {"cmap": "RdBu_r", "vmin": -limit, "vmax": limit},
        ),
    ],
    start=1,
):
    ax = fig.add_subplot(1, 2, i, projection=wcs_high)
    im = ax.imshow(image, origin="lower", **style)
    ax.set_title(title)
    ax.coords[0].set_axislabel("RA")
    ax.coords[1].set_axislabel("Dec")
    fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
```

The feathered image recovers the total flux and the extended emission, while
keeping the resolution of the interferometer.

## From the command line

The same feathering, from a shell:

```bash
featherpy single_dish.fits interferometer.fits feathered.fits \
    --feather-centre 35 --feather-sigma 2 --scaling-factor 1 --do-feather-plot
```

See {doc}`/cli` for all the options, and {doc}`/feathering` for what each step
does.
