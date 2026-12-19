"""Convert single-dish images into pseudo-visibilities for joint imaging.

The approach follows the 'total power to visibilities' family of methods
(e.g. Koda et al. 2011, ApJS 193, 19; Koda et al. 2019, PASP 131, 054505):

1. Regrid the single-dish image (in Jy/sr) onto an orthographic (SIN) grid
   centred on the interferometer phase centre, so that pixel offsets are
   direction cosines (l, m).
2. Deconvolve the single-dish beam in the Fourier domain. Spatial frequencies
   where the beam response falls below ``beam_threshold`` are discarded rather
   than amplified.
3. Optionally multiply by the interferometer primary beam, so the
   pseudo-visibilities measure the same (apparent) sky as the interferometer.
4. Fourier transform and sample the result on a regular grid inside a disk of
   radius ``uv_max``, keeping one half of the (Hermitian) uv-plane.
5. Assign weights from the single-dish image noise, corrected for the
   correlation between neighbouring pseudo-visibilities.

The visibilities follow the measurement equation

.. math::

    V(u, v) = \\int A(l, m) I(l, m) e^{-2 \\pi i (u l + v m)} \\frac{dl\\,dm}{n},

with :math:`n = \\sqrt{1 - l^2 - m^2}` and :math:`w = 0`. The Fourier transform
is evaluated exactly at the grid points of a discrete Fourier transform, with
an explicit phase term for the position of the reference pixel.

Measurement Sets pair the UVW column with the opposite sign of the exponent,
:math:`V = \\int I e^{+2 \\pi i (u l + v m + w (n - 1))} dl\\,dm / n`, which is
what CASA and WSClean assume when imaging. The visibilities returned by
:func:`image_to_pseudo_visibilities` follow that convention, so they can be
imaged together with real interferometer data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from numpy.typing import NDArray
from radio_beam import Beam
from reproject import reproject_interp
from scipy import fft

from featherpy.exceptions import ShapeError, UnitError
from featherpy.logger import logger

FWHM_TO_SIGMA = 1 / np.sqrt(8 * np.log(2))
"""Conversion factor from Gaussian FWHM to standard deviation."""

DEFAULT_PB_FACTOR = 1.13
"""Default primary-beam FWHM in units of lambda / D (tapered aperture)."""

MAX_GRID_SIZE = 16384
"""Largest grid (per axis, after padding) that will be allocated."""

CORRELATIONS = {
    "linear": ((9, 12), ("X", "Y")),  # XX, YY
    "circular": ((5, 8), ("R", "L")),  # RR, LL
}


@dataclass(frozen=True)
class PseudoVisibilities:
    """Pseudo-visibilities derived from a single-dish image."""

    uvw: u.Quantity
    """ (N, 3) array of baseline coordinates (m). ``w`` is always zero. """
    vis: NDArray[np.complex128]
    """ (N,) complex Stokes I visibilities (Jy), in the Measurement Set sign convention. """
    weight: NDArray[np.float64]
    """ (N,) Stokes I weights (1/Jy^2), i.e. 1/sigma^2 up to ``weight_scale``. """
    frequency: u.Quantity
    """ Frequency of the visibilities. """
    bandwidth: u.Quantity
    """ Bandwidth recorded for the single channel. """
    phase_centre: SkyCoord
    """ Phase centre of the visibilities. """
    uv_max: u.Quantity
    """ Largest uv-distance that was sampled (m). """
    sigma: u.Quantity | None
    """ Theoretical noise per visibility, on the real or imaginary part (Jy), if the image noise was given. """

    def __len__(self) -> int:
        return len(self.vis)


# ---------------------------------------------------------------------------
# Analytic beam models
# ---------------------------------------------------------------------------


def gaussian_beam_ft(
    beam: Beam,
    u_lambda: NDArray[np.float64],
    v_lambda: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Fourier transform of an elliptical Gaussian beam, normalised to 1 at the origin.

    The position angle follows the usual convention: east of north, measured
    from the +m (north) axis towards the +l (east) axis.

    Args:
        beam (Beam): The beam
        u_lambda (NDArray): u coordinates (wavelengths), conjugate to l
        v_lambda (NDArray): v coordinates (wavelengths), conjugate to m

    Returns:
        NDArray: Beam response in the uv-plane
    """
    sigma_major = beam.major.to_value(u.rad) * FWHM_TO_SIGMA
    sigma_minor = beam.minor.to_value(u.rad) * FWHM_TO_SIGMA
    pa = beam.pa.to_value(u.rad)
    # Project (u, v) onto the axes conjugate to the beam's major and minor axes
    u_major = u_lambda * np.sin(pa) + v_lambda * np.cos(pa)
    u_minor = u_lambda * np.cos(pa) - v_lambda * np.sin(pa)
    exponent = (sigma_major * u_major) ** 2 + (sigma_minor * u_minor) ** 2
    response: NDArray[np.float64] = np.exp(-2 * np.pi**2 * exponent)
    return response


def gaussian_primary_beam(
    l_dir: NDArray[np.float64],
    m_dir: NDArray[np.float64],
    fwhm: u.Quantity,
) -> NDArray[np.float64]:
    """Circular Gaussian primary beam evaluated at direction cosines (l, m).

    Args:
        l_dir (NDArray): Direction cosines towards the east
        m_dir (NDArray): Direction cosines towards the north
        fwhm (u.Quantity): Full width at half maximum of the primary beam

    Returns:
        NDArray: Primary beam response (1 at the pointing centre)
    """
    radius = np.arcsin(np.clip(np.hypot(l_dir, m_dir), 0, 1))
    sigma = fwhm.to_value(u.rad) * FWHM_TO_SIGMA
    response: NDArray[np.float64] = np.exp(-0.5 * (radius / sigma) ** 2)
    return response


def primary_beam_fwhm(
    dish_diameter: u.Quantity,
    frequency: u.Quantity,
    factor: float = DEFAULT_PB_FACTOR,
) -> u.Quantity:
    """Primary beam FWHM of a dish, ``factor * lambda / D``.

    Args:
        dish_diameter (u.Quantity): Diameter of the interferometer antennas
        frequency (u.Quantity): Observing frequency
        factor (float, optional): FWHM in units of lambda / D. Defaults to 1.13.

    Returns:
        u.Quantity: FWHM (deg)
    """
    wavelength = frequency.to(u.m, equivalencies=u.spectral())
    return (factor * wavelength / dish_diameter.to(u.m) * u.rad).to(u.deg)


def beam_uv_cutoff(
    beam: Beam,
    wavelength: u.Quantity,
    threshold: float,
) -> u.Quantity:
    """uv-distance at which the beam response falls to ``threshold``.

    The cutoff is computed along the direction in which the response falls
    fastest (conjugate to the beam's major axis), so the response is at least
    ``threshold`` everywhere inside a disk of this radius.

    Args:
        beam (Beam): Single-dish beam
        wavelength (u.Quantity): Observing wavelength
        threshold (float): Fractional beam response (0 < threshold < 1)

    Returns:
        u.Quantity: uv-distance (m)
    """
    if not 0 < threshold < 1:
        msg = f"threshold must be between 0 and 1 (got {threshold})"
        raise ValueError(msg)
    sigma_major = beam.major.to_value(u.rad) * FWHM_TO_SIGMA
    uv_lambda = np.sqrt(-np.log(threshold) / (2 * np.pi**2 * sigma_major**2))
    return uv_lambda * wavelength.to(u.m)


def primary_beam_uv_margin(
    pb_fwhm: u.Quantity,
    wavelength: u.Quantity,
    n_sigma: float = 2.0,
) -> u.Quantity:
    """Half-width of the primary beam's Fourier transform.

    Multiplying the sky by the primary beam convolves its Fourier transform
    with that of the primary beam. A pseudo-visibility at uv-distance ``q``
    therefore depends on the deconvolved single-dish data out to
    ``q + margin``.

    Args:
        pb_fwhm (u.Quantity): Primary beam FWHM
        wavelength (u.Quantity): Observing wavelength
        n_sigma (float, optional): Width in standard deviations. Defaults to 2.

    Returns:
        u.Quantity: uv margin (m)
    """
    sigma_l = pb_fwhm.to_value(u.rad) * FWHM_TO_SIGMA
    sigma_uv = 1 / (2 * np.pi * sigma_l)
    return n_sigma * sigma_uv * wavelength.to(u.m)


# ---------------------------------------------------------------------------
# Gridding helpers
# ---------------------------------------------------------------------------


def make_sin_wcs(
    phase_centre: SkyCoord,
    pixel_scale: u.Quantity,
    n_pix: int,
) -> WCS:
    """Make a square SIN-projected WCS centred on the phase centre.

    The reference pixel is at 0-based index ``n_pix // 2`` on both axes.

    Args:
        phase_centre (SkyCoord): Phase centre
        pixel_scale (u.Quantity): Pixel size
        n_pix (int): Number of pixels per axis

    Returns:
        WCS: The celestial WCS
    """
    centre = phase_centre.fk5
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    wcs.wcs.cunit = ["deg", "deg"]
    wcs.wcs.crval = [centre.ra.deg, centre.dec.deg]
    wcs.wcs.cdelt = [-pixel_scale.to_value(u.deg), pixel_scale.to_value(u.deg)]
    wcs.wcs.crpix = [n_pix // 2 + 1, n_pix // 2 + 1]
    wcs.wcs.radesys = "FK5"
    wcs.wcs.equinox = 2000.0
    wcs.wcs.set()
    return wcs


def _direction_cosines(
    wcs: WCS, n_pix: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """1D direction cosine coordinates of the pixels of a SIN grid."""
    index = np.arange(n_pix) - (wcs.wcs.crpix[0] - 1)
    l_1d = np.deg2rad(wcs.wcs.cdelt[0]) * index
    index = np.arange(n_pix) - (wcs.wcs.crpix[1] - 1)
    m_1d = np.deg2rad(wcs.wcs.cdelt[1]) * index
    return l_1d, m_1d


def _uv_coordinates(
    wcs: WCS, n_pix: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """1D uv coordinates (wavelengths) of the DFT of a SIN grid."""
    u_1d = fft.fftfreq(n_pix, d=np.deg2rad(wcs.wcs.cdelt[0]))
    v_1d = fft.fftfreq(n_pix, d=np.deg2rad(wcs.wcs.cdelt[1]))
    return u_1d, v_1d


def image_to_visibility_grid(
    image: NDArray[np.float64],
    wcs: WCS,
) -> tuple[NDArray[np.complex128], NDArray[np.float64], NDArray[np.float64]]:
    """Fourier transform a SIN-gridded image (Jy/sr) to visibilities (Jy).

    Evaluates :math:`V = \\sum I(l, m) / n \\, \\Delta l \\Delta m \\,
    e^{-2\\pi i (ul + vm)}` exactly at the DFT grid points, with ``l`` and ``m``
    measured from the reference pixel.

    Args:
        image (NDArray): 2D image in Jy/sr, indexed [m, l]
        wcs (WCS): SIN WCS of the image (square grid)

    Returns:
        tuple: visibility grid (Jy) in FFT order, u (wavelengths), v (wavelengths)
    """
    n_pix = image.shape[0]
    l_1d, m_1d = _direction_cosines(wcs, n_pix)
    u_1d, v_1d = _uv_coordinates(wcs, n_pix)
    l_2d, m_2d = np.meshgrid(l_1d, m_1d)
    n_2d = np.sqrt(np.clip(1 - l_2d**2 - m_2d**2, 0, None))
    n_2d[n_2d == 0] = np.inf
    pixel_area = abs(np.deg2rad(wcs.wcs.cdelt[0]) * np.deg2rad(wcs.wcs.cdelt[1]))

    grid = fft.fft2(image / n_2d) * pixel_area
    # FFT assumes the first pixel is at the origin; shift to the reference pixel
    phase = np.exp(-2j * np.pi * (v_1d[:, None] * m_1d[0] + u_1d[None, :] * l_1d[0]))
    return grid * phase, u_1d, v_1d


def _footprint_radius(wcs: WCS, shape: tuple[int, int], centre: SkyCoord) -> u.Quantity:
    """Largest angular distance from ``centre`` to the edge of an image."""
    ny, nx = shape
    edge_x = np.concatenate(
        [np.arange(nx), np.arange(nx), np.zeros(ny), np.full(ny, nx - 1)]
    )
    edge_y = np.concatenate(
        [np.zeros(nx), np.full(nx, ny - 1), np.arange(ny), np.arange(ny)]
    )
    edges = wcs.pixel_to_world(edge_x, edge_y)
    return np.nanmax(centre.separation(edges)).to(u.deg)


def deconvolution_filter(
    beam_ft: NDArray[np.float64],
    threshold: float,
    rolloff: float = 0.2,
) -> NDArray[np.float64]:
    """Regularised inverse of a Gaussian beam response.

    The filter is exactly ``1 / beam_ft`` wherever ``beam_ft >= threshold``.
    Beyond that it rolls off smoothly to zero (a raised cosine over a further
    fraction ``rolloff`` of the uv-distance), which suppresses the ringing a
    sharp cutoff would cause. Only uv-distances inside the exact region are
    ever sampled.

    Args:
        beam_ft (NDArray): Beam response in the uv-plane (1 at the origin)
        threshold (float): Smallest response that is deconvolved exactly
        rolloff (float, optional): Width of the roll-off, as a fraction of the
            cutoff uv-distance. Defaults to 0.2.

    Returns:
        NDArray: Filter to multiply the Fourier transform by
    """
    # For a Gaussian, log(response) is proportional to uv-distance squared, so
    # this is the uv-distance relative to the cutoff, along any direction.
    with np.errstate(divide="ignore"):
        radius = np.sqrt(np.log(beam_ft) / np.log(threshold))
    taper = np.zeros_like(beam_ft)
    taper[radius <= 1] = 1.0
    ramp = (radius > 1) & (radius < 1 + rolloff)
    taper[ramp] = 0.5 * (1 + np.cos(np.pi * (radius[ramp] - 1) / rolloff))
    inverse = np.zeros_like(beam_ft)
    nonzero = taper > 0
    inverse[nonzero] = taper[nonzero] / beam_ft[nonzero]
    return inverse


# ---------------------------------------------------------------------------
# Main algorithm
# ---------------------------------------------------------------------------


def image_to_pseudo_visibilities(
    sd_data: u.Quantity,
    sd_beam: Beam,
    sd_wcs: WCS,
    frequency: u.Quantity,
    phase_centre: SkyCoord | None = None,
    pb_fwhm: u.Quantity | None = None,
    uv_max: u.Quantity | None = None,
    beam_threshold: float = 0.1,
    sd_rms: u.Quantity | None = None,
    weight_scale: float = 1.0,
    padding: float = 2.0,
    pixel_scale: u.Quantity | None = None,
    max_radius: u.Quantity | None = None,
    bandwidth: u.Quantity | None = None,
) -> PseudoVisibilities:
    """Convert a single-dish image into pseudo-visibilities.

    Args:
        sd_data (u.Quantity): Single-dish image, in Jy/sr (or convertible with the beam)
        sd_beam (Beam): Single-dish beam
        sd_wcs (WCS): Celestial WCS of the single-dish image
        frequency (u.Quantity): Frequency of the single-dish image
        phase_centre (SkyCoord | None, optional): Phase centre (and primary beam
            pointing centre). Must match the interferometer data. Defaults to
            the centre of the single-dish image.
        pb_fwhm (u.Quantity | None, optional): FWHM of the interferometer
            primary beam. If given, the deconvolved image is multiplied by a
            Gaussian primary beam centred on the phase centre. Defaults to None.
        uv_max (u.Quantity | None, optional): Largest uv-distance (m) to sample.
            Defaults to the uv-distance where the single-dish beam response falls
            to ``beam_threshold``, less the primary beam margin.
        beam_threshold (float, optional): Smallest single-dish beam response that
            is deconvolved. Defaults to 0.1.
        sd_rms (u.Quantity | None, optional): Noise of the single-dish image
            (Jy/beam, K or Jy/sr), used to set the weights. If None, all
            weights are ``weight_scale``. Defaults to None.
        weight_scale (float, optional): Factor applied to all weights. Defaults to 1.
        padding (float, optional): Zero-padding factor for the Fourier
            transforms. Sets the density of the uv sampling. Defaults to 2.
        pixel_scale (u.Quantity | None, optional): Pixel size of the
            intermediate grid. Defaults to the smaller of the single-dish pixel
            size and a third of the Nyquist interval.
        max_radius (u.Quantity | None, optional): Largest distance from the
            phase centre to include. Defaults to the full single-dish image, or
            ``2 * pb_fwhm + 3 * beam major axis`` if a primary beam is given.
        bandwidth (u.Quantity | None, optional): Channel width to record.
            Defaults to 1 MHz.

    Raises:
        UnitError: If the data cannot be converted to Jy/sr
        ShapeError: If the data are not 2D
        ValueError: If the uv-range or gridding parameters are invalid

    Returns:
        PseudoVisibilities: The pseudo-visibilities
    """
    if sd_data.ndim != 2:
        msg = f"Single-dish data must be 2D (got {sd_data.ndim}D)"
        raise ShapeError(msg)
    try:
        sd_data = sd_data.to(u.Jy / u.sr, equivalencies=u.beam_angular_area(sd_beam.sr))
    except u.UnitConversionError as e:
        msg = f"Single-dish data must be convertible to Jy/sr (got {sd_data.unit})"
        raise UnitError(msg) from e
    if padding < 1:
        msg = f"padding must be >= 1 (got {padding})"
        raise ValueError(msg)

    wavelength = frequency.to(u.m, equivalencies=u.spectral())
    sd_wcs = sd_wcs.celestial

    if phase_centre is None:
        ny, nx = sd_data.shape
        phase_centre = sd_wcs.pixel_to_world((nx - 1) / 2, (ny - 1) / 2)
        logger.info(
            "Using single-dish image centre as phase centre: %s",
            phase_centre.fk5.to_string("hmsdms"),
        )
    phase_centre = phase_centre.fk5

    # uv-range that can be trusted
    uv_cutoff = beam_uv_cutoff(sd_beam, wavelength, beam_threshold)
    margin = 0 * u.m
    if pb_fwhm is not None:
        margin = primary_beam_uv_margin(pb_fwhm, wavelength)
    uv_limit = (uv_cutoff.to_value(u.m) - margin.to_value(u.m)) * u.m
    if uv_max is None:
        if uv_limit <= 0 * u.m:
            msg = (
                f"No usable uv-range: the single-dish beam falls to {beam_threshold} at "
                f"{uv_cutoff:.1f}, but the primary beam spreads each visibility over "
                f"{margin:.1f}. Lower beam_threshold, or set uv_max explicitly."
            )
            raise ValueError(msg)
        uv_max = uv_limit
    elif uv_max > uv_limit:
        logger.warning(
            "uv_max (%.2f m) exceeds the reliable limit (%.2f m); visibilities beyond "
            "it use poorly deconvolved data.",
            uv_max.to_value(u.m),
            uv_limit.to_value(u.m),
        )
    uv_max = uv_max.to(u.m)
    logger.info(
        "Sampling pseudo-visibilities out to %.2f m (beam cutoff %.2f m, primary beam margin %.2f m)",
        uv_max.value,
        uv_cutoff.to_value(u.m),
        margin.to_value(u.m),
    )

    # Intermediate grid
    if pixel_scale is None:
        sd_pix_deg = float(np.min(proj_plane_pixel_scales(sd_wcs)))
        uv_extent_lambda = (uv_cutoff / wavelength).decompose().value
        nyquist_deg = float(np.rad2deg(1 / (2 * uv_extent_lambda)))
        pixel_scale = min(sd_pix_deg, nyquist_deg / 3) * u.deg
    pixel_scale = pixel_scale.to(u.deg)

    radius = _footprint_radius(sd_wcs, sd_data.shape, phase_centre)
    if max_radius is None and pb_fwhm is not None:
        max_radius = 2 * pb_fwhm + 3 * sd_beam.major
    if max_radius is not None:
        radius = min(radius, max_radius.to(u.deg))
    radius = min(radius, 89 * u.deg)

    n_data = 2 * int(np.ceil(np.sin(radius) / np.deg2rad(pixel_scale.value))) + 1
    n_pix = int(fft.next_fast_len(int(np.ceil(n_data * padding))))
    if n_pix > MAX_GRID_SIZE:
        msg = (
            f"Grid of {n_pix} pixels per axis is too large. Increase pixel_scale, "
            f"reduce padding, or set max_radius."
        )
        raise ValueError(msg)
    grid_wcs = make_sin_wcs(phase_centre, pixel_scale, n_pix)
    logger.info(
        "Regridding single-dish image onto %d x %d SIN grid (%.2f arcsec pixels, radius %.3f deg)",
        n_pix,
        n_pix,
        pixel_scale.to_value(u.arcsec),
        radius.to_value(u.deg),
    )

    # Spline interpolation keeps the high spatial frequencies that bilinear
    # interpolation would suppress. Blanked pixels are zeroed first (and
    # tracked separately) so that they do not spread through the spline filter.
    finite = np.isfinite(sd_data.value)
    image, _ = reproject_interp(
        (np.where(finite, sd_data.value, 0.0), sd_wcs),
        grid_wcs,
        shape_out=(n_pix, n_pix),
        order="bicubic",
    )
    finite_rp, _ = reproject_interp(
        (finite.astype(float), sd_wcs),
        grid_wcs,
        shape_out=(n_pix, n_pix),
        order="nearest-neighbor",
    )
    l_1d, m_1d = _direction_cosines(grid_wcs, n_pix)
    l_2d, m_2d = np.meshgrid(l_1d, m_1d)
    inside = np.hypot(l_2d, m_2d) <= np.sin(radius)
    valid = np.isfinite(image) & (np.nan_to_num(finite_rp) > 0.5) & inside
    image = np.where(valid, image, 0.0)
    if not valid.any():
        msg = "Single-dish image does not overlap the requested region"
        raise ValueError(msg)

    # Deconvolve the single-dish beam
    u_1d, v_1d = _uv_coordinates(grid_wcs, n_pix)
    u_2d, v_2d = np.meshgrid(u_1d, v_1d)
    beam_ft = gaussian_beam_ft(sd_beam, u_2d, v_2d)
    inverse = deconvolution_filter(beam_ft, beam_threshold)
    deconvolved = np.real(fft.ifft2(fft.fft2(image) * inverse))

    # Apply the interferometer primary beam
    if pb_fwhm is not None:
        primary_beam = gaussian_primary_beam(l_2d, m_2d, pb_fwhm)
        logger.info(
            "Applying Gaussian primary beam (FWHM %.2f arcmin)",
            pb_fwhm.to_value(u.arcmin),
        )
    else:
        primary_beam = np.ones_like(image)
        logger.warning(
            "No primary beam applied: the pseudo-visibilities represent the full "
            "single-dish field, not the interferometer's apparent sky."
        )
    apparent = deconvolved * primary_beam

    # Fourier transform and select samples
    vis_grid, u_1d, v_1d = image_to_visibility_grid(apparent, grid_wcs)
    u_2d, v_2d = np.meshgrid(u_1d, v_1d)
    uv_dist = np.hypot(u_2d, v_2d) * wavelength.to_value(u.m)
    # One half of the uv-plane: the imager adds the Hermitian conjugate
    half_plane = (v_2d > 0) | ((v_2d == 0) & (u_2d >= 0))
    select = half_plane & (uv_dist <= uv_max.value)

    u_m = u_2d[select] * wavelength.to_value(u.m)
    v_m = v_2d[select] * wavelength.to_value(u.m)
    # The image is real, so conjugating converts to the Measurement Set sign
    # convention, V(u) = sum I exp(+2 pi i (ul + vm)) (see the module docs).
    vis = np.conj(vis_grid[select])
    uvw = np.column_stack([u_m, v_m, np.zeros_like(u_m)]) * u.m

    # Weights
    pixel_area = np.deg2rad(pixel_scale.value) ** 2
    weights_pb = primary_beam * valid
    omega_a2 = np.sum(weights_pb**2) * pixel_area
    omega_a4 = np.sum(weights_pb**4) * pixel_area
    omega_grid = n_pix**2 * pixel_area
    # Number of grid samples per independent uv cell
    n_correlated = omega_grid * omega_a4 / omega_a2**2
    sigma = None
    if sd_rms is not None:
        if sd_rms.unit.is_equivalent(u.K):
            sd_rms = sd_rms.to(
                u.Jy / u.beam, equivalencies=sd_beam.jtok_equiv(frequency)
            )
        rms_jy_beam = sd_rms.to_value(
            u.Jy / u.beam, equivalencies=u.beam_angular_area(sd_beam.sr)
        )
        # Noise smoothed by the beam becomes white once the beam is deconvolved.
        # Per real (or imaginary) component of a visibility, its variance is
        # rms^2 * (sum of A^2 over the map) / (beam solid angle).
        sigma_sq = rms_jy_beam**2 * omega_a2 / sd_beam.sr.to_value(u.sr)
        sigma = np.sqrt(sigma_sq) * u.Jy
        weight = np.full(len(vis), weight_scale / (sigma_sq * n_correlated))
        logger.info(
            "Noise per pseudo-visibility: %.3g Jy (%.1f samples per independent cell)",
            sigma.value,
            n_correlated,
        )
    else:
        weight = np.full(len(vis), float(weight_scale))
        logger.warning(
            "No single-dish noise given: all weights set to %s. Weights relative to "
            "the interferometer data control the combination; consider setting sd_rms.",
            weight_scale,
        )
    # The zero spacing coincides with its own conjugate, so it is gridded twice
    weight[(u_m == 0) & (v_m == 0)] /= 2

    if bandwidth is None:
        bandwidth = 1 * u.MHz

    logger.info("Generated %d pseudo-visibilities", len(vis))
    return PseudoVisibilities(
        uvw=uvw,
        vis=vis,
        weight=weight,
        frequency=frequency.to(u.Hz),
        bandwidth=bandwidth.to(u.Hz),
        phase_centre=phase_centre,
        uv_max=uv_max,
        sigma=sigma,
    )


# ---------------------------------------------------------------------------
# Measurement Set I/O
# ---------------------------------------------------------------------------


def _import_casacore_tables() -> Any:
    """Import casacore.tables, which is an optional dependency."""
    try:
        from casacore import (  # noqa: PLC0415
            tables,
        )
    except ImportError as e:
        msg = (
            "Writing Measurement Sets requires python-casacore. "
            "Install it with `pip install featherpy[ms]`."
        )
        raise ImportError(msg) from e
    return tables


def phase_centre_from_ms(ms_path: Path, field_id: int = 0) -> SkyCoord:
    """Read the phase centre of a field from a Measurement Set.

    Args:
        ms_path (Path): Path to the Measurement Set
        field_id (int, optional): Field to read. Defaults to 0.

    Returns:
        SkyCoord: Phase centre
    """
    tables = _import_casacore_tables()
    with tables.table(f"{ms_path}::FIELD", ack=False) as field:
        phase_dir = field.getcol("PHASE_DIR")[field_id, 0]
    return SkyCoord(phase_dir[0] * u.rad, phase_dir[1] * u.rad, frame="fk5")


def _antenna_pairs(n_rows: int) -> tuple[int, NDArray[np.int32], NDArray[np.int32]]:
    """Enough antennas for every row to have its own baseline."""
    n_ant = int(np.ceil((1 + np.sqrt(1 + 8 * n_rows)) / 2))
    n_ant = max(n_ant, 2)
    ant1, ant2 = np.triu_indices(n_ant, k=1)
    return n_ant, ant1[:n_rows].astype(np.int32), ant2[:n_rows].astype(np.int32)


def write_measurement_set(
    pseudo_vis: PseudoVisibilities,
    ms_path: Path,
    overwrite: bool = False,
    correlations: Literal["linear", "circular"] = "linear",
    telescope_name: str = "FEATHERPY_SD",
    dish_diameter: u.Quantity | None = None,
    obs_time: Time | None = None,
) -> None:
    """Write pseudo-visibilities to a Measurement Set.

    Each visibility gets its own baseline between fictitious antennas, all at a
    single timestamp. Both parallel-hand correlations hold the Stokes I value
    (I = (XX + YY) / 2 = (RR + LL) / 2), and each has half the Stokes I weight.

    Args:
        pseudo_vis (PseudoVisibilities): Pseudo-visibilities to write
        ms_path (Path): Output Measurement Set
        overwrite (bool, optional): Replace an existing Measurement Set. Defaults to False.
        correlations (str, optional): "linear" (XX, YY) or "circular" (RR, LL).
            Defaults to "linear".
        telescope_name (str, optional): Telescope name. Defaults to "FEATHERPY_SD".
        dish_diameter (u.Quantity | None, optional): Antenna diameter to record.
            Defaults to 1 m.
        obs_time (Time | None, optional): Timestamp. Defaults to J2000.

    Raises:
        FileExistsError: If the Measurement Set exists and overwrite is False
    """
    tables = _import_casacore_tables()
    ms_path = Path(ms_path)
    if ms_path.exists():
        if not overwrite:
            msg = f"{ms_path} already exists and overwrite is False"
            raise FileExistsError(msg)
        tables.tabledelete(str(ms_path), ack=False)

    corr_types, receptors = CORRELATIONS[correlations]
    n_corr = len(corr_types)
    n_rows = len(pseudo_vis)
    n_ant, ant1, ant2 = _antenna_pairs(n_rows)
    if obs_time is None:
        obs_time = Time("2000-01-01T12:00:00", scale="utc")
    time_s = obs_time.mjd * 86400.0
    dish = 1.0 if dish_diameter is None else dish_diameter.to_value(u.m)
    freq = pseudo_vis.frequency.to_value(u.Hz)
    bw = pseudo_vis.bandwidth.to_value(u.Hz)
    centre = pseudo_vis.phase_centre.fk5
    direction = np.array([[[centre.ra.rad, centre.dec.rad]]])

    data_desc = tables.makearrcoldesc(
        "DATA", 0j, valuetype="complex", ndim=2, shape=[1, n_corr]
    )
    weight_spec_desc = tables.makearrcoldesc(
        "WEIGHT_SPECTRUM", 0.0, valuetype="float", ndim=2, shape=[1, n_corr]
    )
    main_desc = tables.maketabdesc([data_desc, weight_spec_desc])
    logger.info("Writing %d pseudo-visibilities to %s", n_rows, ms_path)

    with tables.default_ms(str(ms_path), main_desc) as ms:
        ms.addrows(n_rows)
        stokes_weight = pseudo_vis.weight
        corr_weight = (stokes_weight / 2).astype(np.float32)
        data = np.repeat(pseudo_vis.vis[:, None, None], n_corr, axis=2)
        ms.putcol("DATA", data.astype(np.complex64))
        ms.putcol("FLAG", np.zeros((n_rows, 1, n_corr), dtype=bool))
        ms.putcol("FLAG_ROW", np.zeros(n_rows, dtype=bool))
        ms.putcol(
            "WEIGHT_SPECTRUM",
            np.repeat(corr_weight[:, None, None], n_corr, axis=2),
        )
        ms.putcol("WEIGHT", np.repeat(corr_weight[:, None], n_corr, axis=1))
        with np.errstate(divide="ignore"):
            sigma = np.where(corr_weight > 0, 1 / np.sqrt(corr_weight), 0)
        ms.putcol("SIGMA", np.repeat(sigma[:, None], n_corr, axis=1).astype(np.float32))
        ms.putcol("UVW", pseudo_vis.uvw.to_value(u.m))
        ms.putcol("ANTENNA1", ant1)
        ms.putcol("ANTENNA2", ant2)
        ms.putcol("TIME", np.full(n_rows, time_s))
        ms.putcol("TIME_CENTROID", np.full(n_rows, time_s))
        ms.putcol("INTERVAL", np.ones(n_rows))
        ms.putcol("EXPOSURE", np.ones(n_rows))
        for col in (
            "DATA_DESC_ID",
            "FIELD_ID",
            "SCAN_NUMBER",
            "ARRAY_ID",
            "OBSERVATION_ID",
            "PROCESSOR_ID",
            "STATE_ID",
            "FEED1",
            "FEED2",
        ):
            ms.putcol(col, np.zeros(n_rows, dtype=np.int32))
        ms.putcol("SCAN_NUMBER", np.ones(n_rows, dtype=np.int32))

    # Fictitious antennas, 1 m apart on the equator (positions do not
    # determine the stored UVWs)
    earth_radius = 6378137.0
    with tables.table(f"{ms_path}::ANTENNA", readonly=False, ack=False) as ant:
        ant.addrows(n_ant)
        positions = np.zeros((n_ant, 3))
        positions[:, 0] = earth_radius
        positions[:, 1] = np.arange(n_ant, dtype=float)
        ant.putcol("POSITION", positions)
        ant.putcol("OFFSET", np.zeros((n_ant, 3)))
        ant.putcol("NAME", [f"SD{i:04d}" for i in range(n_ant)])
        ant.putcol("STATION", [telescope_name] * n_ant)
        ant.putcol("TYPE", ["GROUND-BASED"] * n_ant)
        ant.putcol("MOUNT", ["ALT-AZ"] * n_ant)
        ant.putcol("DISH_DIAMETER", np.full(n_ant, dish))
        ant.putcol("FLAG_ROW", np.zeros(n_ant, dtype=bool))

    with tables.table(f"{ms_path}::FEED", readonly=False, ack=False) as feed:
        feed.addrows(n_ant)
        feed.putcol("ANTENNA_ID", np.arange(n_ant, dtype=np.int32))
        feed.putcol("FEED_ID", np.zeros(n_ant, dtype=np.int32))
        feed.putcol("SPECTRAL_WINDOW_ID", np.full(n_ant, -1, dtype=np.int32))
        feed.putcol("TIME", np.full(n_ant, time_s))
        feed.putcol("INTERVAL", np.zeros(n_ant))
        feed.putcol("NUM_RECEPTORS", np.full(n_ant, 2, dtype=np.int32))
        feed.putcol("BEAM_ID", np.full(n_ant, -1, dtype=np.int32))
        feed.putcol("BEAM_OFFSET", np.zeros((n_ant, 2, 2)))
        feed.putcol("POLARIZATION_TYPE", np.array([list(receptors)] * n_ant))
        feed.putcol(
            "POL_RESPONSE", np.tile(np.eye(2, dtype=np.complex64), (n_ant, 1, 1))
        )
        feed.putcol("POSITION", np.zeros((n_ant, 3)))
        feed.putcol("RECEPTOR_ANGLE", np.tile([0.0, np.pi / 2], (n_ant, 1)))

    with tables.table(f"{ms_path}::SPECTRAL_WINDOW", readonly=False, ack=False) as spw:
        spw.addrows(1)
        spw.putcol("NUM_CHAN", np.array([1], dtype=np.int32))
        spw.putcol("CHAN_FREQ", np.array([[freq]]))
        spw.putcol("CHAN_WIDTH", np.array([[bw]]))
        spw.putcol("EFFECTIVE_BW", np.array([[bw]]))
        spw.putcol("RESOLUTION", np.array([[bw]]))
        spw.putcol("REF_FREQUENCY", np.array([freq]))
        spw.putcol("TOTAL_BANDWIDTH", np.array([bw]))
        spw.putcol("MEAS_FREQ_REF", np.array([5], dtype=np.int32))  # TOPO
        spw.putcol("NAME", ["SD"])
        spw.putcol("NET_SIDEBAND", np.array([1], dtype=np.int32))
        spw.putcol("FREQ_GROUP_NAME", ["SD"])

    with tables.table(f"{ms_path}::POLARIZATION", readonly=False, ack=False) as pol:
        pol.addrows(1)
        pol.putcol("NUM_CORR", np.array([n_corr], dtype=np.int32))
        pol.putcol("CORR_TYPE", np.array([corr_types], dtype=np.int32))
        pol.putcol("CORR_PRODUCT", np.array([[[0, 0], [1, 1]]], dtype=np.int32))
        pol.putcol("FLAG_ROW", np.array([False]))

    with tables.table(f"{ms_path}::DATA_DESCRIPTION", readonly=False, ack=False) as dd:
        dd.addrows(1)
        dd.putcol("SPECTRAL_WINDOW_ID", np.array([0], dtype=np.int32))
        dd.putcol("POLARIZATION_ID", np.array([0], dtype=np.int32))
        dd.putcol("FLAG_ROW", np.array([False]))

    with tables.table(f"{ms_path}::FIELD", readonly=False, ack=False) as field:
        field.addrows(1)
        for col in ("PHASE_DIR", "DELAY_DIR", "REFERENCE_DIR"):
            field.putcol(col, direction)
        field.putcol("NAME", ["SD_PSEUDO"])
        field.putcol("CODE", [""])
        field.putcol("TIME", np.array([time_s]))
        field.putcol("NUM_POLY", np.array([0], dtype=np.int32))
        field.putcol("SOURCE_ID", np.array([0], dtype=np.int32))

    with tables.table(f"{ms_path}::OBSERVATION", readonly=False, ack=False) as obs:
        obs.addrows(1)
        obs.putcol("TELESCOPE_NAME", [telescope_name])
        obs.putcol("TIME_RANGE", np.array([[time_s, time_s + 1]]))
        obs.putcol("OBSERVER", ["featherpy"])
        obs.putcol("PROJECT", ["pseudo-visibilities"])
        obs.putcol("RELEASE_DATE", np.array([time_s]))
        obs.putcol("SCHEDULE_TYPE", [""])

    with tables.table(f"{ms_path}::STATE", readonly=False, ack=False) as state:
        state.addrows(1)
        state.putcol("OBS_MODE", ["OBSERVE_TARGET#ON_SOURCE"])


# ---------------------------------------------------------------------------
# FITS pipeline
# ---------------------------------------------------------------------------


def parse_bunit(bunit: str) -> u.UnitBase:
    """Parse a FITS BUNIT string, falling back to astropy's generic format.

    Args:
        bunit (str): BUNIT value

    Returns:
        u.UnitBase: The unit
    """
    try:
        return u.Unit(bunit, format="fits")
    except ValueError:
        return u.Unit(bunit)


def frequency_from_header(header: fits.Header) -> u.Quantity | None:
    """Find the observing frequency in a FITS header, if present.

    Looks for a FREQ spectral axis, then the RESTFRQ / RESTFREQ / FREQ keywords.

    Args:
        header (fits.Header): FITS header

    Returns:
        u.Quantity | None: Frequency, or None if not found
    """
    for axis in range(1, header.get("NAXIS", 0) + 1):
        if str(header.get(f"CTYPE{axis}", "")).upper().startswith("FREQ"):
            unit = u.Unit(header.get(f"CUNIT{axis}", "Hz"))
            return (header[f"CRVAL{axis}"] * unit).to(u.Hz)
    for key in ("RESTFRQ", "RESTFREQ", "FREQ"):
        if key in header:
            return header[key] * u.Hz
    return None


def sd_fits_to_ms(
    sd_file: Path,
    ms_path: Path,
    frequency: u.Quantity | None = None,
    phase_centre: SkyCoord | None = None,
    template_ms: Path | None = None,
    int_dish_diameter: u.Quantity | None = None,
    pb_fwhm: u.Quantity | None = None,
    pb_factor: float = DEFAULT_PB_FACTOR,
    uv_max: u.Quantity | None = None,
    beam_threshold: float = 0.1,
    sd_rms: u.Quantity | None = None,
    weight_scale: float = 1.0,
    padding: float = 2.0,
    sd_unit: u.UnitBase | None = None,
    sd_beam: Beam | None = None,
    bandwidth: u.Quantity | None = None,
    correlations: Literal["linear", "circular"] = "linear",
    overwrite: bool = False,
    ext: int = 0,
) -> PseudoVisibilities:
    """Convert a single-dish FITS image into a pseudo-visibility Measurement Set.

    Args:
        sd_file (Path): Single-dish FITS image (Jy/beam, K or Jy/sr)
        ms_path (Path): Output Measurement Set
        frequency (u.Quantity | None, optional): Frequency of the image. Read
            from the header if not given.
        phase_centre (SkyCoord | None, optional): Phase centre. Defaults to the
            phase centre of ``template_ms``, or the image centre.
        template_ms (Path | None, optional): Interferometer Measurement Set to
            take the phase centre from.
        int_dish_diameter (u.Quantity | None, optional): Interferometer antenna
            diameter, used to model the primary beam.
        pb_fwhm (u.Quantity | None, optional): Interferometer primary beam FWHM.
            Overrides ``int_dish_diameter``.
        pb_factor (float, optional): Primary beam FWHM in units of lambda / D.
        uv_max (u.Quantity | None, optional): Largest uv-distance to sample.
        beam_threshold (float, optional): Smallest beam response to deconvolve.
        sd_rms (u.Quantity | None, optional): Single-dish image noise.
        weight_scale (float, optional): Factor applied to all weights.
        padding (float, optional): Zero-padding factor.
        sd_unit (u.UnitBase | None, optional): Unit of the image, if BUNIT is missing or wrong.
        sd_beam (Beam | None, optional): Beam of the image, if not in the header.
        bandwidth (u.Quantity | None, optional): Channel width to record.
        correlations (str, optional): "linear" or "circular".
        overwrite (bool, optional): Replace an existing Measurement Set.
        ext (int, optional): FITS extension. Defaults to 0.

    Returns:
        PseudoVisibilities: The pseudo-visibilities that were written
    """
    if Path(ms_path).exists() and not overwrite:
        msg = f"{ms_path} already exists and overwrite is False"
        raise FileExistsError(msg)

    logger.info("Reading single-dish image from %s", sd_file)
    with fits.open(sd_file) as hdul:
        header = hdul[ext].header.copy()
        data = np.asarray(hdul[ext].data, dtype=float).squeeze()

    if data.ndim != 2:
        msg = f"Single-dish image must be 2D after removing degenerate axes (got {data.ndim}D)"
        raise ShapeError(msg)

    if frequency is None:
        frequency = frequency_from_header(header)
        if frequency is None:
            msg = "No frequency found in the header; please provide one"
            raise ValueError(msg)
        logger.info("Read frequency %.4f MHz from header", frequency.to_value(u.MHz))

    if sd_beam is None:
        sd_beam = Beam.from_fits_header(header)

    if sd_unit is None:
        if "BUNIT" not in header:
            msg = "No unit provided and no BUNIT keyword found in header"
            raise UnitError(msg)
        sd_unit = parse_bunit(header["BUNIT"])

    sd_data = data * sd_unit
    if sd_data.unit.is_equivalent(u.K):
        sd_data = sd_data.to(u.Jy / u.beam, equivalencies=sd_beam.jtok_equiv(frequency))

    if template_ms is not None and phase_centre is None:
        phase_centre = phase_centre_from_ms(template_ms)
        logger.info(
            "Using phase centre of %s: %s",
            template_ms,
            phase_centre.to_string("hmsdms"),
        )

    if pb_fwhm is None and int_dish_diameter is not None:
        pb_fwhm = primary_beam_fwhm(int_dish_diameter, frequency, pb_factor)

    wcs = WCS(header).celestial
    pseudo_vis = image_to_pseudo_visibilities(
        sd_data=sd_data,
        sd_beam=sd_beam,
        sd_wcs=wcs,
        frequency=frequency,
        phase_centre=phase_centre,
        pb_fwhm=pb_fwhm,
        uv_max=uv_max,
        beam_threshold=beam_threshold,
        sd_rms=sd_rms,
        weight_scale=weight_scale,
        padding=padding,
        bandwidth=bandwidth,
    )
    write_measurement_set(
        pseudo_vis,
        ms_path,
        overwrite=overwrite,
        correlations=correlations,
        dish_diameter=int_dish_diameter,
    )
    return pseudo_vis
