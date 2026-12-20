from __future__ import annotations

import logging
from dataclasses import dataclass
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
from featherpy.beams import fwhm_to_sigma, gaussian_beam_ft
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


def _lm(wcs: WCS, n_pix: int) -> tuple[NDArray[Any], NDArray[Any]]:
    """Direction cosines of the pixels of a SIN grid."""
    index = np.arange(n_pix)
    l_1d = np.deg2rad(wcs.wcs.cdelt[0]) * (index - (wcs.wcs.crpix[0] - 1))
    m_1d = np.deg2rad(wcs.wcs.cdelt[1]) * (index - (wcs.wcs.crpix[1] - 1))
    l_2d, m_2d = np.meshgrid(l_1d, m_1d)
    return l_2d, m_2d


@dataclass(frozen=True)
class Simulation:
    """A sky of Gaussian components, seen by an interferometer and a single dish."""

    frequency: u.Quantity
    phase_centre: SkyCoord
    high_res_beam: Beam
    low_res_beam: Beam
    shortest_baseline: u.Quantity
    """ Spacings shorter than this are missing from the interferometer image. """
    feather_centre: u.Quantity
    feather_sigma: u.Quantity
    n_pix: int
    """ Pixels per axis of the interferometer image. """
    pix_scale: u.Quantity
    """ Pixel size of the interferometer image. """
    components: tuple[tuple[float, float, float, float], ...]
    """ (flux Jy, l deg, m deg, sigma arcmin) of each component. """

    @property
    def wavelength(self) -> u.Quantity:
        return self.frequency.to(u.m, equivalencies=u.spectral())

    @property
    def total_flux(self) -> float:
        return sum(flux for flux, *_ in self.components)

    @property
    def wcs(self) -> WCS:
        """Grid of the interferometer image."""
        return make_sin_wcs(self.phase_centre, self.pix_scale, self.n_pix)

    def sky(self, wcs: WCS, n_pix: int, beam: Beam | None = None) -> NDArray[Any]:
        """Sky (Jy/sr) on a SIN grid, optionally convolved with a circular beam."""
        l_2d, m_2d = _lm(wcs, n_pix)
        beam_var = (
            0.0 if beam is None else fwhm_to_sigma(beam.major).to_value(u.rad) ** 2
        )
        image = np.zeros_like(l_2d)
        for flux, l0, m0, sigma in self.components:
            var = np.deg2rad(sigma / 60) ** 2 + beam_var
            r2 = (l_2d - np.deg2rad(l0)) ** 2 + (m_2d - np.deg2rad(m0)) ** 2
            image += flux / (2 * np.pi * var) * np.exp(-0.5 * r2 / var)
        return image

    def remove_short_spacings(self, image: NDArray[Any], wcs: WCS) -> NDArray[Any]:
        """Remove spacings shorter than the shortest baseline (with a smooth edge)."""
        n_pix = image.shape[0]
        freq = fft.fftfreq(n_pix, d=np.deg2rad(abs(wcs.wcs.cdelt[0])))
        uv = np.hypot(*np.meshgrid(freq, freq)) * self.wavelength.to_value(u.m)
        keep = 1 / (1 + np.exp(-(uv - self.shortest_baseline.to_value(u.m)) / 0.5))
        return np.real(fft.ifft2(fft.fft2(image) * keep))

    def truth(self) -> NDArray[Any]:
        """The sky at the high resolution, in Jy/beam."""
        sky = self.sky(self.wcs, self.n_pix, self.high_res_beam) * u.Jy / u.sr
        truth: NDArray[Any] = sky.to_value(
            u.Jy / u.beam, equivalencies=u.beam_angular_area(self.high_res_beam.sr)
        )
        return truth

    def write_inputs(
        self, tmp_path: Path, low_res_scale: float = 1.0
    ) -> tuple[Path, Path]:
        """Write a single-dish image (K) and an interferometer image (Jy/beam)."""
        wcs_high = self.wcs
        high = self.remove_short_spacings(self.truth(), wcs_high)
        high[:20, :20] = np.nan  # some blanked pixels
        header = self.high_res_beam.attach_to_header(wcs_high.to_header())
        header["BUNIT"] = "Jy/beam"
        header["RESTFRQ"] = self.frequency.to_value(u.Hz)
        header["OBJECT"] = "TEST"
        high_file = tmp_path / "high.fits"
        # Degenerate frequency and Stokes axes, as interferometer images usually have
        fits.writeto(high_file, high[None, None].astype(np.float32), header)

        n_low, pix_low = 150, 2 * u.arcmin
        wcs_low = make_sin_wcs(self.phase_centre, pix_low, n_low)
        sky = self.sky(wcs_low, n_low, self.low_res_beam) * low_res_scale * u.Jy / u.sr
        low = sky.to(
            u.Jy / u.beam, equivalencies=u.beam_angular_area(self.low_res_beam.sr)
        )
        low_k = low.to(u.K, equivalencies=self.low_res_beam.jtok_equiv(self.frequency))
        header = self.low_res_beam.attach_to_header(wcs_low.to_header())
        header["BUNIT"] = "K"
        low_file = tmp_path / "low.fits"
        fits.writeto(low_file, low_k.value, header)
        return low_file, high_file

    def image_flux(self, image_jy_beam: NDArray[Any]) -> float:
        """Total flux (Jy) of an image on the interferometer grid."""
        pixels_per_beam = (self.high_res_beam.sr / self.pix_scale**2).decompose().value
        return float(np.nansum(image_jy_beam) / pixels_per_beam)


@pytest.fixture
def sim(
    frequency: u.Quantity, wavelength: u.Quantity, phase_centre: SkyCoord
) -> Simulation:
    return Simulation(
        frequency=frequency,
        phase_centre=phase_centre,
        high_res_beam=Beam(60 * u.arcsec),
        # A 64 m single dish
        low_res_beam=Beam((1.2 * wavelength / (64 * u.m) * u.rad).to(u.arcmin)),
        shortest_baseline=30 * u.m,
        feather_centre=35 * u.m,
        feather_sigma=2 * u.m,
        n_pix=512,
        pix_scale=30 * u.arcsec,
        components=(
            (3.0, 0.0, 0.0, 15.0),
            (1.0, 0.3, -0.2, 6.0),
            (0.5, -0.4, 0.3, 0.5),
        ),
    )


def test_feather_from_fits_recovers_sky(tmp_path, sim):
    low_file, high_file = sim.write_inputs(tmp_path)
    output = tmp_path / "out.fits"
    # Units from BUNIT and frequency from RESTFRQ
    feather_from_fits(
        low_res_file=low_file,
        high_res_file=high_file,
        output_file=output,
        feather_centre=sim.feather_centre,
        feather_sigma=sim.feather_sigma,
        low_res_scale_factor=1.0,
    )
    with fits.open(output) as hdul:
        result = hdul[0].data
        header = hdul[0].header
    # Header and degenerate axes of the high resolution image are kept
    assert result.shape == (1, 1, sim.n_pix, sim.n_pix)
    assert header["OBJECT"] == "TEST"
    assert parse_bunit(header["BUNIT"]) == u.Jy / u.beam
    assert header["BMAJ"] == pytest.approx(sim.high_res_beam.major.to_value(u.deg))
    image = result[0, 0]
    # Blanked pixels stay blank
    assert np.isnan(image[:20, :20]).all()
    assert np.isfinite(image[20:, 20:]).all()

    interferometer = fits.getdata(high_file)[0, 0]
    # Short spacings are missing from the interferometer image
    assert abs(sim.image_flux(interferometer)) < 0.2 * sim.total_flux
    assert sim.image_flux(image) == pytest.approx(sim.total_flux, rel=0.02)
    truth = sim.truth()
    good = np.isfinite(image)
    assert np.max(np.abs(image - truth)[good]) < 0.03 * truth.max()


def test_fitted_scale_factor(tmp_path, sim):
    low_file, high_file = sim.write_inputs(tmp_path, low_res_scale=0.8)
    data = feather_from_fits(
        low_res_file=low_file,
        high_res_file=high_file,
        output_file=tmp_path / "out.fits",
        feather_centre=sim.feather_centre,
        feather_sigma=sim.feather_sigma,
    )
    image = fits.getdata(tmp_path / "out.fits")[0, 0]
    assert sim.image_flux(image) == pytest.approx(sim.total_flux, rel=0.03)
    assert np.max(np.abs(data.low_res_weights + data.high_res_weights - 1)) < 1e-12


def test_primary_beam(tmp_path, sim):
    wcs = sim.wcs
    l_2d, m_2d = _lm(wcs, sim.n_pix)
    pb_sigma = fwhm_to_sigma(1.2 * u.deg).to_value(u.rad)
    pb = np.exp(-0.5 * (l_2d**2 + m_2d**2) / pb_sigma**2)
    # The interferometer sees the apparent sky; its image is then PB-corrected
    freq = fft.fftfreq(sim.n_pix, d=sim.pix_scale.to_value(u.rad))
    beam_ft = gaussian_beam_ft(sim.high_res_beam, *np.meshgrid(freq, freq))
    apparent_jy_sr = np.real(
        fft.ifft2(fft.fft2(sim.sky(wcs, sim.n_pix) * pb) * beam_ft)
    )
    apparent = (apparent_jy_sr * u.Jy / u.sr).to_value(
        u.Jy / u.beam, equivalencies=u.beam_angular_area(sim.high_res_beam.sr)
    )
    high = sim.remove_short_spacings(apparent, wcs) / pb
    header = sim.high_res_beam.attach_to_header(wcs.to_header())
    header["BUNIT"] = "Jy/beam"
    fits.writeto(tmp_path / "high.fits", high, header)
    fits.writeto(tmp_path / "pb.fits", pb, wcs.to_header())
    (tmp_path / "sd").mkdir()
    low_file, _ = sim.write_inputs(tmp_path / "sd")

    truth = sim.truth()
    errors = {}
    for name, pb_file in (("with", tmp_path / "pb.fits"), ("without", None)):
        feather_from_fits(
            low_res_file=low_file,
            high_res_file=tmp_path / "high.fits",
            output_file=tmp_path / f"{name}.fits",
            feather_centre=sim.feather_centre,
            feather_sigma=sim.feather_sigma,
            frequency=sim.frequency,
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


def test_inputs_not_modified(sim):
    low = sim.truth() * u.Jy / u.beam
    low[0, 0] = np.nan * u.Jy / u.beam
    high = low.copy()
    low_before, high_before = low.copy(), high.copy()
    vis = fft_data(
        low, high, sim.low_res_beam, sim.high_res_beam, sim.wcs, sim.wavelength
    )
    np.testing.assert_array_equal(low, low_before)
    np.testing.assert_array_equal(high, high_before)

    low_fft_before = vis.low_res_data_fft_corr.copy()
    for _ in range(2):
        feather(
            vis.low_res_data_fft_corr,
            vis.high_res_data_fft,
            sim.high_res_beam,
            vis.uv_distance_2d,
            sim.feather_centre,
            sim.feather_sigma,
            low_res_scale_factor=2.0,
            pad_width=vis.pad_width,
        )
    np.testing.assert_array_equal(vis.low_res_data_fft_corr, low_fft_before)


def test_deconvolution_is_bounded(sim):
    rng = np.random.default_rng(3)
    noise = rng.normal(size=(sim.n_pix, sim.n_pix)) * u.Jy / u.sr
    vis = fft_data(
        noise,
        noise,
        sim.low_res_beam,
        sim.high_res_beam,
        sim.wcs,
        sim.wavelength,
        padding=0,
    )
    raw = np.abs(fft.fftshift(fft.fft2(noise.value)))
    # 1 / beam_threshold, times the roll-off's headroom
    assert np.max(np.abs(vis.low_res_data_fft_corr)) < 20 * raw.max()
    assert np.isfinite(vis.low_res_data_fft_corr).all()


def test_fit_scale_factor_is_unbiased():
    rng = np.random.default_rng(4)
    shape = (64, 64)
    feather_centre, feather_sigma = 35 * u.m, 2 * u.m
    uv = np.full(shape, feather_centre.value) * u.m
    low = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    noise = 0.5 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    factor = fit_scale_factor(low, 1.7 * low + noise, uv, feather_centre, feather_sigma)
    assert factor == pytest.approx(1.7, rel=0.02)


def test_feather_parameter_validation(caplog, sim):
    data = sim.truth() * u.Jy / u.beam
    vis = fft_data(
        data,
        data,
        sim.low_res_beam,
        sim.high_res_beam,
        sim.wcs,
        sim.wavelength,
        padding=0,
    )
    args = (
        vis.low_res_data_fft_corr,
        vis.high_res_data_fft,
        sim.high_res_beam,
        vis.uv_distance_2d,
    )
    with pytest.raises(ValueError, match="feather_sigma"):
        feather(*args, sim.feather_centre, 0 * u.m, low_res_scale_factor=1)
    with pytest.raises(ValueError, match="feather_centre"):
        feather(*args, -1 * u.m, sim.feather_sigma, low_res_scale_factor=1)
    with pytest.raises(UnitError):
        feather(*args, 1 * u.s, sim.feather_sigma, low_res_scale_factor=1)
    # The old command line defaults lose half the zero-spacing flux
    with caplog.at_level(logging.WARNING, logger="featherpy"):
        feather(*args, 0 * u.m, 1 * u.m, low_res_scale_factor=1)
    assert "zero spacing is only 0.500" in caplog.text


def test_to_jansky_per_sr(frequency):
    beam = Beam(1 * u.arcmin)
    one_jy_beam = 1 * u.Jy / u.beam
    expected = one_jy_beam.to(u.Jy / u.sr, equivalencies=u.beam_angular_area(beam.sr))
    in_mk = one_jy_beam.to(u.mK, equivalencies=beam.jtok_equiv(frequency))
    unit = u.Jy / u.sr
    for value in (
        to_jansky_per_sr(one_jy_beam, beam),
        to_jansky_per_sr(expected, beam),
        to_jansky_per_sr(in_mk, beam, frequency),
    ):
        assert value.to_value(unit) == pytest.approx(expected.to_value(unit))
    with pytest.raises(UnitError, match="frequency"):
        to_jansky_per_sr(in_mk, beam)
    with pytest.raises(UnitError, match="convertible"):
        to_jansky_per_sr(1 * u.m, beam)


def test_pixel_scale_requires_square_pixels(phase_centre):
    wcs = make_sin_wcs(phase_centre, 1 * u.arcmin, 10)
    assert pixel_scale(wcs).to_value(u.arcmin) == pytest.approx(1)
    wcs.wcs.cdelt = [-1 / 60, 2 / 60]
    with pytest.raises(ValueError, match="square"):
        pixel_scale(wcs)


def test_frequency_required(tmp_path, sim):
    low_file, high_file = sim.write_inputs(tmp_path)
    with fits.open(high_file, mode="update") as hdul:
        del hdul[0].header["RESTFRQ"]
    with pytest.raises(ValueError, match="frequency"):
        feather_from_fits(
            low_file,
            high_file,
            tmp_path / "out.fits",
            sim.feather_centre,
            sim.feather_sigma,
        )


def test_cli(tmp_path, monkeypatch, sim):
    low_file, high_file = sim.write_inputs(tmp_path)
    output = tmp_path / "out.fits"
    argv = ["featherpy", str(low_file), str(high_file), str(output)]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit):  # feather centre and sigma are required
        cli.main()
    options = [
        "-c",
        str(sim.feather_centre.to_value(u.m)),
        "-s",
        str(sim.feather_sigma.to_value(u.m)),
        "-f",
        "1",
        "-p",
    ]
    monkeypatch.setattr("sys.argv", [*argv, *options])
    cli.main()
    assert output.exists()
    assert output.with_suffix(".png").exists()
