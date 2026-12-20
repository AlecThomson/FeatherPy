"""Gaussian beam models in the Fourier domain."""

from __future__ import annotations

import astropy.units as u
import numpy as np
from numpy.typing import NDArray
from radio_beam import Beam


def fwhm_to_sigma(fwhm: u.Quantity) -> u.Quantity:
    """Standard deviation of a Gaussian with the given full width at half maximum.

    Args:
        fwhm (u.Quantity): Full width at half maximum

    Returns:
        u.Quantity: Standard deviation, in the same unit as ``fwhm``
    """
    sigma: u.Quantity = fwhm / np.sqrt(8 * np.log(2))
    return sigma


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
    sigma_major = fwhm_to_sigma(beam.major).to_value(u.rad)
    sigma_minor = fwhm_to_sigma(beam.minor).to_value(u.rad)
    pa = beam.pa.to_value(u.rad)
    # Project (u, v) onto the axes conjugate to the beam's major and minor axes
    u_major = u_lambda * np.sin(pa) + v_lambda * np.cos(pa)
    u_minor = u_lambda * np.cos(pa) - v_lambda * np.sin(pa)
    exponent = (sigma_major * u_major) ** 2 + (sigma_minor * u_minor) ** 2
    response: NDArray[np.float64] = np.exp(-2 * np.pi**2 * exponent)
    return response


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
    sigma_major = fwhm_to_sigma(beam.major).to_value(u.rad)
    uv_lambda = np.sqrt(-np.log(threshold) / (2 * np.pi**2 * sigma_major**2))
    return uv_lambda * wavelength.to(u.m)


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
    # Clip so that numerical responses a hair above 1 (or <= 0) stay finite
    response = np.clip(beam_ft, np.finfo(float).tiny, 1.0)
    radius = np.sqrt(np.log(response) / np.log(threshold))
    taper = np.zeros_like(beam_ft)
    taper[radius <= 1] = 1.0
    ramp = (radius > 1) & (radius < 1 + rolloff)
    taper[ramp] = 0.5 * (1 + np.cos(np.pi * (radius[ramp] - 1) / rolloff))
    inverse = np.zeros_like(beam_ft)
    nonzero = taper > 0
    inverse[nonzero] = taper[nonzero] / beam_ft[nonzero]
    return inverse
