from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from numpy.typing import NDArray
from radio_beam import Beam
from scipy import fft

from featherpy import cli
from featherpy.beams import FWHM_TO_SIGMA, gaussian_beam_ft
from featherpy.core import (
    feather,
    feather_from_fits,
    fft_data,
    fit_scale_factor,
    pixel_scale,
    to_jansky_per_sr,
)
from featherpy.exceptions import UnitError
from featherpy.pseudovis import make_sin_wcs
from featherpy.utils import parse_bunit

FREQ = 1.4 * u.GHz
WAVELENGTH = FREQ.to(u.m, equivalencies=u.spectral())
CENTRE = SkyCoord(150 * u.deg, -30 * u.deg, frame="fk5")
HIGH_RES_BEAM = Beam(60 * u.arcsec)
LOW_RES_BEAM = Beam((1.2 * WAVELENGTH / (64 * u.m) * u.rad).to(u.arcmin))
SHORTEST_BASELINE = 30 * u.m
FEATHER_CENTRE = 35 * u.m
FEATHER_SIGMA = 2 * u.m
N_HIGH = 512
PIX_HIGH = 30 * u.arcsec
# (flux Jy, l deg, m deg, sigma arcmin)
COMPONENTS = [
    (3.0, 0.0, 0.0, 15.0),
    (1.0, 0.3, -0.2, 6.0),
    (0.5, -0.4, 0.3, 0.5),
]


def _lm(wcs: WCS, n_pix: int) -> tuple[NDArray[Any], NDArray[Any]]:
    """Direction cosines of the pixels of a SIN grid."""
    index = np.arange(n_pix)
    l_1d = np.deg2rad(wcs.wcs.cdelt[0]) * (index - (wcs.wcs.crpix[0] - 1))
    m_1d = np.deg2rad(wcs.wcs.cdelt[1]) * (index - (wcs.wcs.crpix[1] - 1))
    l_2d, m_2d = np.meshgrid(l_1d, m_1d)
    return l_2d, m_2d


def _sky(wcs: WCS, n_pix: int, beam: Beam | None = None) -> NDArray[Any]:
    """Sky (Jy/sr) on a SIN grid, optionally convolved with a circular beam."""
    l_2d, m_2d = _lm(wcs, n_pix)
    beam_var = (
        0.0 if beam is None else (beam.major.to_value(u.rad) * FWHM_TO_SIGMA) ** 2
    )
    image = np.zeros_like(l_2d)
    for flux, l0, m0, sigma in COMPONENTS:
        var = np.deg2rad(sigma / 60) ** 2 + beam_var
        r2 = (l_2d - np.deg2rad(l0)) ** 2 + (m_2d - np.deg2rad(m0)) ** 2
        image += flux / (2 * np.pi * var) * np.exp(-0.5 * r2 / var)
    return image


def _remove_short_spacings(
    image: NDArray[Any], wcs: WCS, shortest: u.Quantity
) -> NDArray[Any]:
    """Remove spacings shorter than ``shortest`` (with a smooth edge)."""
    n_pix = image.shape[0]
    freq = fft.fftfreq(n_pix, d=np.deg2rad(abs(wcs.wcs.cdelt[0])))
    uv = np.hypot(*np.meshgrid(freq, freq)) * WAVELENGTH.to_value(u.m)
    keep = 1 / (1 + np.exp(-(uv - shortest.to_value(u.m)) / 0.5))
    return np.real(fft.ifft2(fft.fft2(image) * keep))


def _truth() -> tuple[NDArray[Any], WCS]:
    """The sky at the high resolution, in Jy/beam."""
    wcs = make_sin_wcs(CENTRE, PIX_HIGH, N_HIGH)
    truth = (_sky(wcs, N_HIGH, HIGH_RES_BEAM) * u.Jy / u.sr).to_value(
        u.Jy / u.beam, equivalencies=u.beam_angular_area(HIGH_RES_BEAM.sr)
    )
    return truth, wcs


def _write_inputs(
    tmp_path: Path, low_res_scale: float = 1.0
) -> tuple[Path, Path, NDArray[Any]]:
    """Write a single-dish image (K) and an interferometer image (Jy/beam)."""
    truth, wcs_high = _truth()
    high = _remove_short_spacings(truth, wcs_high, SHORTEST_BASELINE)
    high[:20, :20] = np.nan  # some blanked pixels
    header = HIGH_RES_BEAM.attach_to_header(wcs_high.to_header())
    header["BUNIT"] = "Jy/beam"
    header["RESTFRQ"] = FREQ.to_value(u.Hz)
    header["OBJECT"] = "TEST"
    high_file = tmp_path / "high.fits"
    # Degenerate frequency and Stokes axes, as interferometer images usually have
    fits.writeto(high_file, high[None, None].astype(np.float32), header)

    n_low, pix_low = 150, 2 * u.arcmin
    wcs_low = make_sin_wcs(CENTRE, pix_low, n_low)
    low = (_sky(wcs_low, n_low, LOW_RES_BEAM) * low_res_scale * u.Jy / u.sr).to(
        u.Jy / u.beam, equivalencies=u.beam_angular_area(LOW_RES_BEAM.sr)
    )
    low_k = low.to(u.K, equivalencies=LOW_RES_BEAM.jtok_equiv(FREQ))
    header = LOW_RES_BEAM.attach_to_header(wcs_low.to_header())
    header["BUNIT"] = "K"
    low_file = tmp_path / "low.fits"
    fits.writeto(low_file, low_k.value, header)
    return low_file, high_file, truth


def _total_flux(image_jy_beam: NDArray[Any]) -> float:
    pixels_per_beam = (HIGH_RES_BEAM.sr / PIX_HIGH**2).decompose().value
    return float(np.nansum(image_jy_beam) / pixels_per_beam)


def test_feather_from_fits_recovers_sky(tmp_path):
    low_file, high_file, truth = _write_inputs(tmp_path)
    output = tmp_path / "out.fits"
    # Units from BUNIT and frequency from RESTFRQ
    feather_from_fits(
        low_res_file=low_file,
        high_res_file=high_file,
        output_file=output,
        feather_centre=FEATHER_CENTRE,
        feather_sigma=FEATHER_SIGMA,
        low_res_scale_factor=1.0,
    )
    with fits.open(output) as hdul:
        result = hdul[0].data
        header = hdul[0].header
    # Header and degenerate axes of the high resolution image are kept
    assert result.shape == (1, 1, N_HIGH, N_HIGH)
    assert header["OBJECT"] == "TEST"
    assert parse_bunit(header["BUNIT"]) == u.Jy / u.beam
    assert header["BMAJ"] == pytest.approx(HIGH_RES_BEAM.major.to_value(u.deg))
    image = result[0, 0]
    # Blanked pixels stay blank
    assert np.isnan(image[:20, :20]).all()
    assert np.isfinite(image[20:, 20:]).all()

    total = sum(c[0] for c in COMPONENTS)
    interferometer = fits.getdata(high_file)[0, 0]
    assert abs(_total_flux(interferometer)) < 0.2 * total  # short spacings missing
    assert _total_flux(image) == pytest.approx(total, rel=0.02)
    good = np.isfinite(image)
    assert np.max(np.abs(image - truth)[good]) < 0.03 * truth.max()


def test_fitted_scale_factor(tmp_path):
    low_file, high_file, _ = _write_inputs(tmp_path, low_res_scale=0.8)
    data = feather_from_fits(
        low_res_file=low_file,
        high_res_file=high_file,
        output_file=tmp_path / "out.fits",
        feather_centre=FEATHER_CENTRE,
        feather_sigma=FEATHER_SIGMA,
    )
    image = fits.getdata(tmp_path / "out.fits")[0, 0]
    assert _total_flux(image) == pytest.approx(sum(c[0] for c in COMPONENTS), rel=0.03)
    assert np.max(np.abs(data.low_res_weights + data.high_res_weights - 1)) < 1e-12


def test_primary_beam(tmp_path):
    truth, wcs = _truth()
    l_2d, m_2d = _lm(wcs, N_HIGH)
    pb_sigma = np.deg2rad(1.2) * FWHM_TO_SIGMA
    pb = np.exp(-0.5 * (l_2d**2 + m_2d**2) / pb_sigma**2)
    # The interferometer sees the apparent sky; its image is then PB-corrected
    freq = fft.fftfreq(N_HIGH, d=PIX_HIGH.to_value(u.rad))
    beam_ft = gaussian_beam_ft(HIGH_RES_BEAM, *np.meshgrid(freq, freq))
    apparent_jy_sr = np.real(fft.ifft2(fft.fft2(_sky(wcs, N_HIGH) * pb) * beam_ft))
    apparent = (apparent_jy_sr * u.Jy / u.sr).to_value(
        u.Jy / u.beam, equivalencies=u.beam_angular_area(HIGH_RES_BEAM.sr)
    )
    high = _remove_short_spacings(apparent, wcs, SHORTEST_BASELINE) / pb
    header = HIGH_RES_BEAM.attach_to_header(wcs.to_header())
    header["BUNIT"] = "Jy/beam"
    fits.writeto(tmp_path / "high.fits", high, header)
    fits.writeto(tmp_path / "pb.fits", pb, wcs.to_header())
    (tmp_path / "sd").mkdir()
    low_file, _, _ = _write_inputs(tmp_path / "sd")

    errors = {}
    for name, pb_file in (("with", tmp_path / "pb.fits"), ("without", None)):
        feather_from_fits(
            low_res_file=low_file,
            high_res_file=tmp_path / "high.fits",
            output_file=tmp_path / f"{name}.fits",
            feather_centre=FEATHER_CENTRE,
            feather_sigma=FEATHER_SIGMA,
            frequency=FREQ,
            low_res_scale_factor=1.0,
            high_res_pb_file=pb_file,
            pb_cutoff=0.3,
        )
        image = fits.getdata(tmp_path / f"{name}.fits")
        inner = pb > 0.5
        errors[name] = np.max(np.abs(image - truth)[inner]) / truth.max()
        if pb_file is not None:
            assert np.isnan(image[pb < 0.3]).all()
    assert errors["with"] < 0.05
    assert errors["with"] < errors["without"] / 2


def test_inputs_not_modified():
    truth, wcs = _truth()
    low = truth.copy() * u.Jy / u.beam
    low[0, 0] = np.nan * u.Jy / u.beam
    high = low.copy()
    low_before, high_before = low.copy(), high.copy()
    vis = fft_data(low, high, LOW_RES_BEAM, HIGH_RES_BEAM, wcs, WAVELENGTH)
    np.testing.assert_array_equal(low, low_before)
    np.testing.assert_array_equal(high, high_before)

    low_fft_before = vis.low_res_data_fft_corr.copy()
    for _ in range(2):
        feather(
            vis.low_res_data_fft_corr,
            vis.high_res_data_fft,
            HIGH_RES_BEAM,
            vis.uv_distance_2d,
            FEATHER_CENTRE,
            FEATHER_SIGMA,
            low_res_scale_factor=2.0,
            pad_width=vis.pad_width,
        )
    np.testing.assert_array_equal(vis.low_res_data_fft_corr, low_fft_before)


def test_deconvolution_is_bounded():
    rng = np.random.default_rng(3)
    _, wcs = _truth()
    noise = rng.normal(size=(N_HIGH, N_HIGH)) * u.Jy / u.sr
    vis = fft_data(
        noise, noise, LOW_RES_BEAM, HIGH_RES_BEAM, wcs, WAVELENGTH, padding=0
    )
    raw = np.abs(fft.fftshift(fft.fft2(noise.value)))
    # 1 / beam_threshold, times the roll-off's headroom
    assert np.max(np.abs(vis.low_res_data_fft_corr)) < 20 * raw.max()
    assert np.isfinite(vis.low_res_data_fft_corr).all()


def test_fit_scale_factor_is_unbiased():
    rng = np.random.default_rng(4)
    shape = (64, 64)
    uv = np.full(shape, FEATHER_CENTRE.value) * u.m
    low = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    noise = 0.5 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    factor = fit_scale_factor(low, 1.7 * low + noise, uv, FEATHER_CENTRE, FEATHER_SIGMA)
    assert factor == pytest.approx(1.7, rel=0.02)


def test_feather_parameter_validation(caplog):
    truth, wcs = _truth()
    data = truth * u.Jy / u.beam
    vis = fft_data(data, data, LOW_RES_BEAM, HIGH_RES_BEAM, wcs, WAVELENGTH, padding=0)
    args = (
        vis.low_res_data_fft_corr,
        vis.high_res_data_fft,
        HIGH_RES_BEAM,
        vis.uv_distance_2d,
    )
    with pytest.raises(ValueError, match="feather_sigma"):
        feather(*args, FEATHER_CENTRE, 0 * u.m, low_res_scale_factor=1)
    with pytest.raises(ValueError, match="feather_centre"):
        feather(*args, -1 * u.m, FEATHER_SIGMA, low_res_scale_factor=1)
    with pytest.raises(UnitError):
        feather(*args, 1 * u.s, FEATHER_SIGMA, low_res_scale_factor=1)
    # The old command line defaults lose half the zero-spacing flux
    with caplog.at_level(logging.WARNING, logger="featherpy"):
        feather(*args, 0 * u.m, 1 * u.m, low_res_scale_factor=1)
    assert "zero spacing is only 0.500" in caplog.text


def test_to_jansky_per_sr():
    beam = Beam(1 * u.arcmin)
    one_jy_beam = 1 * u.Jy / u.beam
    expected = one_jy_beam.to(u.Jy / u.sr, equivalencies=u.beam_angular_area(beam.sr))
    unit = u.Jy / u.sr
    for value in (
        to_jansky_per_sr(one_jy_beam, beam),
        to_jansky_per_sr(expected, beam),
        to_jansky_per_sr(
            one_jy_beam.to(u.mK, equivalencies=beam.jtok_equiv(FREQ)), beam, FREQ
        ),
    ):
        assert value.to_value(unit) == pytest.approx(expected.to_value(unit))
    in_mk = one_jy_beam.to(u.mK, equivalencies=beam.jtok_equiv(FREQ))
    with pytest.raises(UnitError, match="frequency"):
        to_jansky_per_sr(in_mk, beam)
    with pytest.raises(UnitError, match="convertible"):
        to_jansky_per_sr(1 * u.m, beam)


def test_pixel_scale_requires_square_pixels():
    wcs = make_sin_wcs(CENTRE, 1 * u.arcmin, 10)
    assert pixel_scale(wcs).to_value(u.arcmin) == pytest.approx(1)
    wcs.wcs.cdelt = [-1 / 60, 2 / 60]
    with pytest.raises(ValueError, match="square"):
        pixel_scale(wcs)


def test_frequency_required(tmp_path):
    low_file, high_file, _ = _write_inputs(tmp_path)
    with fits.open(high_file, mode="update") as hdul:
        del hdul[0].header["RESTFRQ"]
    with pytest.raises(ValueError, match="frequency"):
        feather_from_fits(
            low_file, high_file, tmp_path / "out.fits", FEATHER_CENTRE, FEATHER_SIGMA
        )


def test_cli(tmp_path, monkeypatch):
    low_file, high_file, _ = _write_inputs(tmp_path)
    output = tmp_path / "out.fits"
    argv = ["featherpy", str(low_file), str(high_file), str(output)]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit):  # feather centre and sigma are required
        cli.main()
    monkeypatch.setattr("sys.argv", [*argv, "-c", "35", "-s", "2", "-f", "1", "-p"])
    cli.main()
    assert output.exists()
    assert output.with_suffix(".png").exists()
