"""Core feathering utilities"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import astropy.units as u
import numpy as np
import reproject as rp
from astropy.io import fits
from astropy.wcs import WCS
from numpy.typing import NDArray
from radio_beam import Beam
from scipy import fft

from featherpy.beams import beam_uv_cutoff, deconvolution_filter
from featherpy.exceptions import ShapeError, UnitError
from featherpy.logger import logger
from featherpy.utils import frequency_from_header, parse_bunit
from featherpy.weighting import sigmoid, sigmoid_slope


class Visibilities(NamedTuple):
    """Data in the Fourier domain."""

    low_res_data_fft_corr: NDArray[Any]
    """ The low resolution data, deconvolved with the low resolution beam and reconvolved with the high resolution beam. """
    high_res_data_fft: NDArray[Any]
    """ The high resolution data. """
    uv_distance_2d: u.Quantity
    """ The 2D array of uv distances. """
    pad_width: tuple[int, int] = (0, 0)
    """ Pixels of padding added to each side of the (y, x) axes before the Fourier transform. """


class FitsData(NamedTuple):
    """Data from a FITS file."""

    data: u.Quantity
    """ The data. """
    beam: Beam
    """ The beam. """
    wcs: WCS
    """ The WCS. """


class FeatheredData(NamedTuple):
    """Feathered data."""

    feathered_image: u.Quantity
    """ The feathered image. """
    feathered_fft: NDArray[Any]
    """ The feathered data in the Fourier domain. """
    low_res_fft_weighted: NDArray[Any]
    """ The low resolution data in the Fourier domain, weighted for feathering. """
    high_res_fft_weighted: NDArray[Any]
    """ The high resolution data in the Fourier domain, weighted for feathering. """
    low_res_weights: NDArray[Any]
    """ The weights for the low resolution data. """
    high_res_weights: NDArray[Any]
    """ The weights for the high resolution data. """


def make_beam_fft(
    beam: Beam,
    data_shape: tuple[int, ...],
    pix_scale: u.Quantity,
) -> NDArray[Any]:
    """Make the FFT of a beam in the same shape as the data

    Args:
        beam (Beam): The beam
        data_shape (tuple[int, ...]): Shape of the data
        pix_scale (u.Quantity): Pixel scale (assumed to be the same in x and y)

    Returns:
        NDArray: Beam FFT array, normalised to 1 at the origin
    """
    beam_image = beam.as_kernel(
        pix_scale, x_size=data_shape[1], y_size=data_shape[0]
    ).array
    beam_image /= beam_image.sum()
    beam_fft: NDArray[Any] = fft.fftshift(fft.fft2(beam_image))
    return beam_fft


def pixel_scale(wcs: WCS) -> u.Quantity:
    """Pixel size of a celestial WCS, which must have square pixels.

    Args:
        wcs (WCS): The WCS

    Raises:
        ValueError: If the pixels are not square

    Returns:
        u.Quantity: Pixel size (deg)
    """
    scale_x, scale_y = (
        scale.to(u.deg) for scale in wcs.celestial.proj_plane_pixel_scales()
    )
    if not np.isclose(scale_x.value, scale_y.value, rtol=1e-6):
        msg = f"Pixels must be square (got {scale_x} x {scale_y})"
        raise ValueError(msg)
    return scale_x


def to_jansky_per_sr(
    data: u.Quantity,
    beam: Beam,
    frequency: u.Quantity | None = None,
    name: str = "data",
) -> u.Quantity:
    """Convert data in Jy/beam, Jy/sr or brightness temperature to Jy/sr.

    Args:
        data (u.Quantity): The data
        beam (Beam): Beam of the data
        frequency (u.Quantity | None, optional): Frequency, needed for temperature units.
        name (str, optional): Name of the data, for error messages.

    Raises:
        UnitError: If the data cannot be converted

    Returns:
        u.Quantity: Data in Jy/sr
    """
    unit = data.unit
    if unit.is_equivalent(u.K):
        if frequency is None:
            msg = f"{name} is in {unit}: a frequency is needed to convert it to Jy/beam"
            raise UnitError(msg)
        data = kelvin_to_jansky_per_beam(data, beam, frequency)
    try:
        return data.to(u.Jy / u.sr, equivalencies=u.beam_angular_area(beam.sr))
    except u.UnitConversionError as e:
        msg = f"{name} must be in (or convertible to) Jy/beam, Jy/sr or K (got {unit})"
        raise UnitError(msg) from e


def fft_data(
    low_res_data: u.Quantity,
    high_res_data: u.Quantity,
    low_res_beam: Beam,
    high_res_beam: Beam,
    wcs: WCS,
    wavelength: u.Quantity,
    outer_uv_cut: u.Quantity | None = None,
    deconvolve_beam: bool = True,
    beam_threshold: float = 0.1,
    padding: float = 0.5,
) -> Visibilities:
    """Apply FFTs and deconvolution to the data

    The inputs are not modified. Blanked (non-finite) pixels are set to zero,
    and both images are padded by reflection before the Fourier transform, to
    suppress edge discontinuities and wrap-around.

    Args:
        low_res_data (u.Quantity): Low resolution data (Jy/sr, or Jy/beam of ``low_res_beam``)
        high_res_data (u.Quantity): High resolution data (Jy/sr, or Jy/beam of ``high_res_beam``)
        low_res_beam (Beam): Low resolution beam
        high_res_beam (Beam): High resolution beam
        wcs (WCS): WCS of the data
        wavelength (u.Quantity): Wavelength of the data
        outer_uv_cut (u.Quantity | None, optional): UV cut to apply to low res data. Defaults to None.
        deconvolve_beam (bool, optional): Deconvolve the low resolution beam. Defaults to True.
        beam_threshold (float, optional): The low resolution beam is deconvolved
            exactly where its response is at least this, and rolled off smoothly
            beyond, rather than amplifying noise without limit. Defaults to 0.1.
        padding (float, optional): Padding added to each side of each axis, as a
            fraction of the image size. Defaults to 0.5.

    Raises:
        UnitError: If the data cannot be converted to Jy/sr
        ShapeError: If the data shapes do not match
        ValueError: If padding is negative, or all the low resolution data are cut

    Returns:
        Visibilities: low_res_data_fft_corr, high_res_data_fft, uv_distance_2d, pad_width
    """
    low_res_data = to_jansky_per_sr(low_res_data, low_res_beam, name="low_res_data")
    high_res_data = to_jansky_per_sr(high_res_data, high_res_beam, name="high_res_data")

    if low_res_data.shape != high_res_data.shape:
        msg = (
            f"Data shapes do not match ({low_res_data.shape=}, {high_res_data.shape=})"
        )
        raise ShapeError(msg)
    if padding < 0:
        msg = f"padding must be non-negative (got {padding})"
        raise ValueError(msg)

    # Blanked values cannot be Fourier transformed. nan_to_num returns copies.
    low_res_values = np.nan_to_num(
        low_res_data.to_value(u.Jy / u.sr), nan=0.0, posinf=0.0, neginf=0.0
    )
    high_res_values = np.nan_to_num(
        high_res_data.to_value(u.Jy / u.sr), nan=0.0, posinf=0.0, neginf=0.0
    )

    pix_scale = pixel_scale(wcs)

    ny, nx = low_res_values.shape
    pad_width = (int(np.ceil(padding * ny)), int(np.ceil(padding * nx)))
    pad = ((pad_width[0], pad_width[0]), (pad_width[1], pad_width[1]))
    low_res_padded = np.pad(low_res_values, pad, mode="reflect")
    high_res_padded = np.pad(high_res_values, pad, mode="reflect")

    # Make the beam FFTs
    low_res_beam_fft = make_beam_fft(low_res_beam, low_res_padded.shape, pix_scale)
    high_res_beam_fft = make_beam_fft(high_res_beam, high_res_padded.shape, pix_scale)

    # FFT the data
    low_res_data_fft = fft.fftshift(fft.fft2(low_res_padded))
    high_res_data_fft = fft.fftshift(fft.fft2(high_res_padded))
    v_size, u_size = low_res_data_fft.shape
    u_array = fft.fftshift(fft.fftfreq(u_size, d=pix_scale.to_value(u.rad)))
    v_array = fft.fftshift(fft.fftfreq(v_size, d=pix_scale.to_value(u.rad)))
    u_2d_array, v_2d_array = np.meshgrid(u_array, v_array)
    uv_distance_2d = np.hypot(u_2d_array, v_2d_array) * wavelength.to(u.m)

    # Deconvolve the low resolution beam
    if deconvolve_beam:
        logger.info(
            "Deconvolving low resolution data (beam response threshold %s)",
            beam_threshold,
        )
        inverse = deconvolution_filter(np.abs(low_res_beam_fft), beam_threshold)
        low_res_data_fft_corr = low_res_data_fft * inverse
    else:
        logger.info("Skipping deconvolution of low resolution data")
        low_res_data_fft_corr = low_res_data_fft.copy()

    # Reconvolve with the high resolution beam
    low_res_data_fft_corr *= np.abs(high_res_beam_fft)

    if outer_uv_cut is not None:
        low_res_data_fft_corr[
            uv_distance_2d.to_value(u.m) > outer_uv_cut.to_value(u.m)
        ] = 0

    if (low_res_data_fft_corr == 0).all():
        msg = f"All low resolution data is zero after deconvolution ({outer_uv_cut=} too aggressive?)"
        raise ValueError(msg)

    return Visibilities(
        low_res_data_fft_corr=low_res_data_fft_corr,
        high_res_data_fft=high_res_data_fft,
        uv_distance_2d=uv_distance_2d,
        pad_width=pad_width,
    )


def feather_weights(
    uv_distance_2d: u.Quantity,
    feather_centre: u.Quantity,
    feather_sigma: u.Quantity,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Weights of the high and low resolution data in the uv-plane.

    Args:
        uv_distance_2d (u.Quantity): uv distances
        feather_centre (u.Quantity): Centre of the feathering function
        feather_sigma (u.Quantity): Width of the feathering function

    Returns:
        tuple[NDArray, NDArray]: high resolution weights, low resolution weights
    """
    uv = uv_distance_2d.to_value(u.m)
    centre = feather_centre.to_value(u.m)
    # Approximately convert 1 sigma to the slope of the sigmoid
    slope = sigmoid_slope(feather_sigma.to_value(u.m))
    high_res_weights = sigmoid(x=uv, x0=centre, k=slope)
    low_res_weights = sigmoid(x=-uv, x0=-centre, k=slope)
    return high_res_weights, low_res_weights


def fit_scale_factor(
    low_res_data_fft_corr: NDArray[Any],
    high_res_data_fft: NDArray[Any],
    uv_distance_2d: u.Quantity,
    feather_centre: u.Quantity,
    feather_sigma: u.Quantity,
) -> float:
    """Scale factor that best matches the low resolution data to the high resolution data.

    A weighted least-squares fit of the complex visibilities, with weights
    (high resolution weight x low resolution weight) that peak at the feather
    centre. Unlike a ratio of amplitudes, this is not biased by noise in the
    high resolution data. Spacings the interferometer did not measure (shorter
    than its shortest baseline) bias the factor low, so the overlap region
    should lie above the shortest baseline.

    Args:
        low_res_data_fft_corr (NDArray): Low resolution data in the Fourier domain
        high_res_data_fft (NDArray): High resolution data in the Fourier domain
        uv_distance_2d (u.Quantity): uv distances
        feather_centre (u.Quantity): Centre of the feathering function
        feather_sigma (u.Quantity): Width of the feathering function

    Raises:
        ValueError: If there is no usable overlap

    Returns:
        float: Factor to multiply the low resolution data by
    """
    high_res_weights, low_res_weights = feather_weights(
        uv_distance_2d, feather_centre, feather_sigma
    )
    overlap = high_res_weights * low_res_weights
    use = (overlap > 0.01) & (np.abs(low_res_data_fft_corr) > 0)
    if not use.any():
        msg = (
            "No overlap between the low and high resolution data to fit a scale factor"
        )
        raise ValueError(msg)
    weights = overlap[use]
    low = low_res_data_fft_corr[use]
    high = high_res_data_fft[use]
    numerator = np.sum(weights * np.real(high * np.conj(low)))
    denominator = np.sum(weights * np.abs(low) ** 2)
    factor = float(numerator / denominator)
    if not 0.5 < factor < 2:
        logger.warning(
            "Fitted low resolution scale factor %.3f is far from 1: check the units, "
            "flux scales and feather parameters",
            factor,
        )
    return factor


def feather(
    low_res_data_fft_corr: NDArray[Any],
    high_res_data_fft: NDArray[Any],
    high_res_beam: Beam,
    uv_distance_2d: u.Quantity,
    feather_centre: u.Quantity,
    feather_sigma: u.Quantity,
    low_res_scale_factor: float | None = None,
    pad_width: tuple[int, int] = (0, 0),
) -> FeatheredData:
    """Feather the data

    The inputs are not modified.

    Args:
        low_res_data_fft_corr (NDArray): A 2D array of the low resolution data in the Fourier domain
        high_res_data_fft (NDArray): A 2D array of the high resolution data in the Fourier domain
        high_res_beam (Beam): The high resolution beam, which is the beam of the feathered image
        uv_distance_2d (u.Quantity): A 2D array of the uv distances
        feather_centre (u.Quantity): The centre of the feathering function (in meters)
        feather_sigma (u.Quantity): The width of the feathering function (in meters)
        low_res_scale_factor (float | None, optional): Scaling factor for the
            low res data. If None, it is fitted in the overlap region, which
            ties the flux scale to the high resolution data; pass 1 to keep the
            low resolution flux scale. Defaults to None.
        pad_width (tuple[int, int], optional): Padding to remove from each side
            of the (y, x) axes of the image, as returned by :func:`fft_data`.
            Defaults to (0, 0).

    Raises:
        ShapeError: If the data shapes do not match
        UnitError: If feather_centre, feather_sigma or uv_distance_2d is not a length
        ValueError: If feather_sigma is not positive or feather_centre is negative

    Returns:
        FeatheredData: feathered_image, feathered_fft, low_res_fft_weighted, high_res_fft_weighted, low_res_weights, high_res_weights
    """
    if low_res_data_fft_corr.shape != high_res_data_fft.shape:
        msg = f"Data shapes do not match ({low_res_data_fft_corr.shape=}, {high_res_data_fft.shape=})"
        raise ShapeError(msg)
    for name, value in (
        ("feather_centre", feather_centre),
        ("feather_sigma", feather_sigma),
        ("uv_distance_2d", uv_distance_2d),
    ):
        if not u.Quantity(value).unit.is_equivalent(u.m):
            msg = f"{name} must be in meters (or convertible to meters)"
            raise UnitError(msg)
    if feather_sigma <= 0 * u.m:
        msg = f"feather_sigma must be positive (got {feather_sigma})"
        raise ValueError(msg)
    if feather_centre < 0 * u.m:
        msg = f"feather_centre must not be negative (got {feather_centre})"
        raise ValueError(msg)

    high_res_weights, low_res_weights = feather_weights(
        uv_distance_2d, feather_centre, feather_sigma
    )
    # The high resolution data have no zero spacing, so any weight it gets
    # there is lost flux
    zero_spacing_weight = float(
        feather_weights(np.zeros(1) * u.m, feather_centre, feather_sigma)[1][0]
    )
    if zero_spacing_weight < 0.99:
        logger.warning(
            "The low resolution weight at zero spacing is only %.3f, so the total "
            "flux will be underestimated. Increase feather_centre relative to "
            "feather_sigma.",
            zero_spacing_weight,
        )

    if low_res_scale_factor is None:
        logger.info("Fitting low resolution scale factor")
        low_res_scale_factor = fit_scale_factor(
            low_res_data_fft_corr,
            high_res_data_fft,
            uv_distance_2d,
            feather_centre,
            feather_sigma,
        )
    logger.info(
        "Feathering with low resolution scale factor: %.4f", low_res_scale_factor
    )
    low_res_scaled = low_res_data_fft_corr * low_res_scale_factor

    high_res_fft_weighted = high_res_data_fft * high_res_weights
    low_res_fft_weighted = low_res_scaled * low_res_weights

    feathered_fft = (high_res_fft_weighted + low_res_fft_weighted) / (
        high_res_weights + low_res_weights
    )

    padded_image = np.real(fft.ifft2(fft.ifftshift(feathered_fft)))
    pad_y, pad_x = pad_width
    ny, nx = padded_image.shape
    feathered_image = padded_image[pad_y : ny - pad_y, pad_x : nx - pad_x] * (
        u.Jy / u.sr
    )
    logger.debug("Feathered image has the high resolution beam: %s", high_res_beam)

    return FeatheredData(
        feathered_image=feathered_image,
        feathered_fft=feathered_fft,
        low_res_fft_weighted=low_res_fft_weighted,
        high_res_fft_weighted=high_res_fft_weighted,
        low_res_weights=low_res_weights,
        high_res_weights=high_res_weights,
    )


def reproject_low_res(
    low_res_data: u.Quantity,
    low_res_wcs: WCS,
    high_res_wcs: WCS,
) -> u.Quantity:
    """Reproject the low resolution data to the high resolution WCS

    Args:
        low_res_data (u.Quantity): Low resolution data
        low_res_wcs (WCS): Low resolution WCS
        high_res_wcs (WCS): High resolution WCS

    Returns:
        u.Quantity: Reprojected low resolution data
    """

    low_res_data_rp, _ = rp.reproject_adaptive(
        (low_res_data.value, low_res_wcs), high_res_wcs
    )

    return low_res_data_rp * low_res_data.unit


def get_data_from_fits(
    file_path: Path,
    unit: u.UnitBase | None = None,
    ext: int = 0,
) -> FitsData:
    """Get data from a FITS file

    Args:
        file_path (Path): Path to the FITS file
        unit (u.UnitBase | None, optional): Units of the data. Defaults to None.
        ext (int, optional): FITS extension to use. Defaults to 0.

    Raises:
        ShapeError: If the data is not 2D
        UnitError: If no unit is provided and no BUNIT keyword is found in the header

    Returns:
        FitsData: data, beam, wcs
    """
    logger.info("Reading data from %s", file_path)
    with fits.open(file_path) as hdul:
        hdu = hdul[ext]
        data = np.asarray(hdu.data, dtype=float).squeeze()
        header = hdu.header.copy()

    if data.ndim != 2:
        msg = f"Data must be 2D (got {data.ndim}D)"
        raise ShapeError(msg)

    wcs = WCS(header).celestial
    beam = Beam.from_fits_header(header)

    if unit is None:
        try:
            bunit = header["BUNIT"]
        except KeyError as e:
            msg = "No unit provided and no BUNIT keyword found in header"
            raise UnitError(msg) from e
        unit = parse_bunit(bunit)

    return FitsData(data=data * unit, beam=beam, wcs=wcs)


def kelvin_to_jansky_per_beam(
    data_kelvin: u.Quantity, beam: Beam, frequency: u.Quantity
) -> u.Quantity:
    """Convert data from Kelvin to Jansky per beam

    Args:
        data_kelvin (u.Quantity): Data in Kelvin (brightness temperature)
        beam (Beam): Beam
        frequency (u.Quantity): Frequency of the data

    Returns:
        u.Quantity: Data in Jansky per beam
    """

    return data_kelvin.to(u.Jy / u.beam, equivalencies=beam.jtok_equiv(frequency))


def jansky_per_beam_to_jansky_per_sr(data_jy: u.Quantity, beam: Beam) -> u.Quantity:
    """Convert data from Jansky per beam to Jansky per steradian

    Args:
        data_jy (u.Quantity): Data in Jansky per beam
        beam (Beam): Beam

    Returns:
        u.Quantity: Data in Jansky per steradian
    """
    return data_jy.to(u.Jy / u.sr, equivalencies=u.beam_angular_area(beam.sr))


def jansky_per_sr_to_jansky_per_beam(data_jy_sr: u.Quantity, beam: Beam) -> u.Quantity:
    """Convert data from Jansky per steradian to Jansky per beam

    Args:
        data_jy_sr (u.Quantity): Data in Jansky per steradian
        beam (Beam): Beam

    Returns:
        u.Quantity: Data in Jansky per beam
    """
    return data_jy_sr.to(u.Jy / u.beam, equivalencies=u.beam_angular_area(beam.sr))


def write_feathered_fits(
    output_file: Path,
    feathered_data: u.Quantity,
    wcs: WCS,
    beam: Beam,
    overwrite: bool = False,
    header: fits.Header | None = None,
) -> None:
    """Write feathered data to a FITS file

    Args:
        output_file (Path): Path to the output FITS file
        feathered_data (u.Quantity): Feathered data (must be in Jy/sr)
        wcs (WCS): WCS of the data
        beam (Beam): Beam of the data
        overwrite (bool, optional): Whether to overwrite. Defaults to False.
        header (fits.Header | None, optional): Header of the high resolution
            image, to keep its other keywords and any degenerate (e.g. frequency
            and Stokes) axes. Defaults to None, in which case only the
            celestial WCS and beam are written.
    """
    logger.info("Writing feathered data to %s", output_file)
    data_jy = jansky_per_sr_to_jansky_per_beam(data_jy_sr=feathered_data, beam=beam)
    if header is None:
        header = wcs.to_header()
        data = data_jy.value
    else:
        header = header.copy()
        shape = tuple(
            int(header[f"NAXIS{axis}"]) for axis in range(header["NAXIS"], 0, -1)
        )
        data = data_jy.value.reshape(shape)
        # The data are written as floats, so drop any integer scaling
        for key in ("BSCALE", "BZERO", "BLANK"):
            header.pop(key, None)
    header = beam.attach_to_header(header)
    header["BUNIT"] = data_jy.unit.to_string(format="fits")
    header["HISTORY"] = "Feathered with FeatherPy"
    fits.writeto(output_file, data.astype(np.float32), header, overwrite=overwrite)


def feather_from_fits(
    low_res_file: Path,
    high_res_file: Path,
    output_file: Path,
    feather_centre: u.Quantity,
    feather_sigma: u.Quantity,
    frequency: u.Quantity | None = None,
    outer_uv_cut: u.Quantity | None = None,
    low_res_unit: u.UnitBase | None = None,
    high_res_unit: u.UnitBase | None = None,
    do_feather_plot: bool = False,
    overwrite: bool = False,
    low_res_scale_factor: float | None = None,
    deconvolve_beam: bool = True,
    beam_threshold: float = 0.1,
    padding: float = 0.5,
    high_res_pb_file: Path | None = None,
    pb_cutoff: float = 0.1,
) -> FeatheredData:
    """Feather two FITS files

    Args:
        low_res_file (Path): Path to the low resolution FITS file
        high_res_file (Path): Path to the high resolution FITS file
        output_file (Path): Path to the output feathered FITS file
        feather_centre (u.Quantity): Overall UV centre of the feathering function
        feather_sigma (u.Quantity): Width of the feathering function
        frequency (u.Quantity | None, optional): Frequency of the data. Read
            from the headers if not given.
        outer_uv_cut (u.Quantity | None, optional): UV cut to apply to low res data. Defaults to None.
        low_res_unit (u.UnitBase | None, optional): Units of low resolution data. Defaults to BUNIT.
        high_res_unit (u.UnitBase | None, optional): Units of high resolution data. Defaults to BUNIT.
        do_feather_plot (bool, optional): Make feather plots. Defaults to False.
        overwrite (bool, optional): Overwrite output data. Defaults to False.
        low_res_scale_factor (float | None, optional): Scaling factor for the
            low res data. Fitted if None. Defaults to None.
        deconvolve_beam (bool, optional): Deconvolve the low resolution beam. Defaults to True.
        beam_threshold (float, optional): Smallest low resolution beam response
            that is deconvolved exactly. Defaults to 0.1.
        padding (float, optional): Padding of each side of each axis before the
            FFT, as a fraction of the image size. Defaults to 0.5.
        high_res_pb_file (Path | None, optional): Primary beam image on the high
            resolution grid. The high resolution image is taken to be primary
            beam corrected: both images are multiplied by the primary beam
            before feathering (so they show the same, apparent, sky), and the
            result is divided by it. Defaults to None.
        pb_cutoff (float, optional): Pixels where the primary beam is below this
            are blanked. Defaults to 0.1.

    Raises:
        FileExistsError: If output file exists and overwrite is False
        ValueError: If the feathering parameters are invalid, or no frequency is found
        UnitError: If the data cannot be converted to Jy/sr
        ShapeError: If the primary beam does not match the high resolution image

    Returns:
        FeatheredData: The feathered data (the image is before primary beam correction and blanking)
    """

    if output_file.exists() and not overwrite:
        msg = f"Output file {output_file} already exists and overwrite is False"
        raise FileExistsError(msg)

    if feather_sigma <= 0 * u.m:
        msg = f"feather_sigma must be positive (got {feather_sigma})"
        raise ValueError(msg)
    if outer_uv_cut is not None:
        if outer_uv_cut < 0 * u.m:
            msg = f"outer_uv_cut must be positive (got {outer_uv_cut})"
            raise ValueError(msg)
        if outer_uv_cut <= feather_centre:
            msg = f"outer_uv_cut ({outer_uv_cut}) must be greater than feather_centre ({feather_centre})"
            raise ValueError(msg)

    low_res = get_data_from_fits(file_path=low_res_file, unit=low_res_unit)
    high_res = get_data_from_fits(file_path=high_res_file, unit=high_res_unit)
    high_res_header = fits.getheader(high_res_file)

    if frequency is None:
        frequency = frequency_from_header(high_res_header)
        if frequency is None:
            frequency = frequency_from_header(fits.getheader(low_res_file))
        if frequency is None:
            msg = "No frequency found in the FITS headers; please provide one"
            raise ValueError(msg)
        logger.info("Read frequency %.4f MHz from header", frequency.to_value(u.MHz))

    low_res_data = to_jansky_per_sr(
        low_res.data, low_res.beam, frequency, name="low_res_data"
    )
    high_res_data = to_jansky_per_sr(
        high_res.data, high_res.beam, frequency, name="high_res_data"
    )
    blank = ~np.isfinite(high_res_data.value)

    low_res_data_rp = reproject_low_res(
        low_res_data=low_res_data,
        low_res_wcs=low_res.wcs,
        high_res_wcs=high_res.wcs,
    )

    primary_beam = None
    if high_res_pb_file is not None:
        pb = np.asarray(fits.getdata(high_res_pb_file), dtype=float).squeeze()
        if pb.shape != high_res_data.shape:
            msg = f"Primary beam shape {pb.shape} does not match the high resolution image {high_res_data.shape}"
            raise ShapeError(msg)
        good_pb = np.isfinite(pb) & (pb >= pb_cutoff)
        blank |= ~good_pb
        primary_beam = np.where(good_pb, pb, 0.0)
        logger.info(
            "Feathering the apparent sky, using primary beam %s", high_res_pb_file
        )
        high_res_data = high_res_data * primary_beam
        low_res_data_rp = low_res_data_rp * primary_beam

    wavelength = frequency.to(u.m, equivalencies=u.spectral())
    if deconvolve_beam:
        cutoff = beam_uv_cutoff(low_res.beam, wavelength, beam_threshold)
        if feather_centre + 2 * feather_sigma > cutoff:
            logger.warning(
                "The feathering region (centre + 2 sigma = %.1f m) extends beyond "
                "%.1f m, where the low resolution beam response falls to %s; the low "
                "resolution data are rolled off there.",
                (feather_centre + 2 * feather_sigma).to_value(u.m),
                cutoff.to_value(u.m),
                beam_threshold,
            )

    visibilities = fft_data(
        low_res_data=low_res_data_rp,
        high_res_data=high_res_data,
        low_res_beam=low_res.beam,
        high_res_beam=high_res.beam,
        wcs=high_res.wcs,
        wavelength=wavelength,
        outer_uv_cut=outer_uv_cut,
        deconvolve_beam=deconvolve_beam,
        beam_threshold=beam_threshold,
        padding=padding,
    )

    feathered_data = feather(
        low_res_data_fft_corr=visibilities.low_res_data_fft_corr,
        high_res_data_fft=visibilities.high_res_data_fft,
        high_res_beam=high_res.beam,
        uv_distance_2d=visibilities.uv_distance_2d,
        feather_centre=feather_centre,
        feather_sigma=feather_sigma,
        low_res_scale_factor=low_res_scale_factor,
        pad_width=visibilities.pad_width,
    )

    image = feathered_data.feathered_image.to_value(u.Jy / u.sr)
    if primary_beam is not None:
        image = image / np.where(primary_beam > 0, primary_beam, 1.0)
    image = np.where(blank, np.nan, image) * u.Jy / u.sr

    if do_feather_plot:
        from featherpy.plotting import plot_feather  # noqa: PLC0415

        fig = plot_feather(
            low_res_vis=visibilities.low_res_data_fft_corr,
            high_res_vis=visibilities.high_res_data_fft,
            uv_distance_2d=visibilities.uv_distance_2d,
            high_res_weighted=feathered_data.high_res_fft_weighted,
            low_res_weighted=feathered_data.low_res_fft_weighted,
            feathered_vis=feathered_data.feathered_fft,
            feather_centre=feather_centre,
            feather_sigma=feather_sigma,
        )
        output_figure = output_file.with_suffix(".png")
        logger.info("Saving feather plot to %s", output_figure)
        fig.savefig(output_figure, bbox_inches="tight", dpi=150)

    write_feathered_fits(
        output_file=output_file,
        feathered_data=image,
        wcs=high_res.wcs,
        beam=high_res.beam,
        overwrite=overwrite,
        header=high_res_header,
    )
    return feathered_data
