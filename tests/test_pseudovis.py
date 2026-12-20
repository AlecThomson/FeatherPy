from __future__ import annotations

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

from featherpy import beams, pseudovis, pseudovis_cli, utils
from featherpy.beams import gaussian_beam_ft
from featherpy.pseudovis import (
    image_to_pseudo_visibilities,
    image_to_visibility_grid,
    make_sin_wcs,
)


def _lm_grid(wcs: WCS, n_pix: int) -> tuple[NDArray[Any], NDArray[Any]]:
    l_1d, m_1d = pseudovis._direction_cosines(wcs, n_pix)
    l_2d, m_2d = np.meshgrid(l_1d, m_1d)
    return l_2d, m_2d


def _beam_covariance(beam: Beam) -> NDArray[Any]:
    """Covariance matrix (rad^2) of a Gaussian beam in (l, m)."""
    s_maj = beams.fwhm_to_sigma(beam.major).to_value(u.rad)
    s_min = beams.fwhm_to_sigma(beam.minor).to_value(u.rad)
    pa = beam.pa.to_value(u.rad)
    e_maj = np.array([np.sin(pa), np.cos(pa)])
    e_min = np.array([np.cos(pa), -np.sin(pa)])
    cov: NDArray[Any] = s_maj**2 * np.outer(e_maj, e_maj) + s_min**2 * np.outer(
        e_min, e_min
    )
    return cov


def _gaussian_image(
    l_2d: NDArray[Any],
    m_2d: NDArray[Any],
    flux: float,
    centre_lm: tuple[float, float],
    cov: NDArray[Any],
) -> NDArray[Any]:
    """Elliptical Gaussian with total flux ``flux`` (Jy), in Jy/sr."""
    inv = np.linalg.inv(cov)
    dl = l_2d - centre_lm[0]
    dm = m_2d - centre_lm[1]
    q = inv[0, 0] * dl**2 + 2 * inv[0, 1] * dl * dm + inv[1, 1] * dm**2
    image: NDArray[Any] = (
        flux / (2 * np.pi * np.sqrt(np.linalg.det(cov))) * np.exp(-0.5 * q)
    )
    return image


def _sd_image(
    centre: SkyCoord,
    sd_beam: Beam,
    source_sigma: u.Quantity,
    source_lm: tuple[float, float],
    flux: float,
    n_pix: int = 256,
    pix: u.Quantity | None = None,
) -> tuple[u.Quantity, WCS]:
    """Single-dish image (Jy/beam) of a Gaussian source on a SIN grid."""
    if pix is None:
        pix = sd_beam.major / 5
    wcs = make_sin_wcs(centre, pix, n_pix)
    l_2d, m_2d = _lm_grid(wcs, n_pix)
    cov = np.eye(2) * source_sigma.to_value(u.rad) ** 2 + _beam_covariance(sd_beam)
    image = _gaussian_image(l_2d, m_2d, flux, source_lm, cov) * u.Jy / u.sr
    return image.to(u.Jy / u.beam, equivalencies=u.beam_angular_area(sd_beam.sr)), wcs


def test_visibility_grid_matches_direct_dft(phase_centre):
    rng = np.random.default_rng(42)
    n_pix = 16
    wcs = make_sin_wcs(phase_centre, 2 * u.deg, n_pix)
    image = rng.normal(size=(n_pix, n_pix))
    grid, u_1d, v_1d = image_to_visibility_grid(image, wcs)

    l_2d, m_2d = _lm_grid(wcs, n_pix)
    n_2d = np.sqrt(1 - l_2d**2 - m_2d**2)
    area = np.deg2rad(2) ** 2
    for j, i in [(0, 0), (1, 3), (5, 12), (15, 2)]:
        expected = np.sum(
            image
            / n_2d
            * area
            * np.exp(-2j * np.pi * (u_1d[i] * l_2d + v_1d[j] * m_2d))
        )
        assert grid[j, i] == pytest.approx(expected, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("pa", [0, 30, 90, 135])
def test_gaussian_beam_ft_matches_numerical_kernel(pa, phase_centre):
    beam = Beam(major=10 * u.arcmin, minor=4 * u.arcmin, pa=pa * u.deg)
    n_pix = 256
    pix = 0.5 * u.arcmin
    wcs = make_sin_wcs(phase_centre, pix, n_pix)
    l_2d, m_2d = _lm_grid(wcs, n_pix)
    kernel = _gaussian_image(l_2d, m_2d, 1.0, (0, 0), _beam_covariance(beam))
    grid, u_1d, v_1d = image_to_visibility_grid(kernel, wcs)
    u_2d, v_2d = np.meshgrid(u_1d, v_1d)
    analytic = gaussian_beam_ft(beam, u_2d, v_2d)
    np.testing.assert_allclose(grid.real, analytic, atol=1e-6)
    np.testing.assert_allclose(grid.imag, 0, atol=1e-6)

    # The radio_beam kernel is oriented in FITS pixel space (x towards the west,
    # as for CDELT1 < 0), which is also how our grid is indexed.
    rb_kernel = beam.as_kernel(pix, x_size=n_pix, y_size=n_pix).array
    rb_kernel = rb_kernel / rb_kernel.sum()
    rb_ft = np.abs(fft.fft2(fft.ifftshift(rb_kernel)))
    close = analytic > 0.05
    np.testing.assert_allclose(rb_ft[close], analytic[close], rtol=0.02)


def test_point_source_no_primary_beam(frequency, wavelength, phase_centre):
    sd_beam = Beam(major=15 * u.arcmin, minor=11 * u.arcmin, pa=40 * u.deg)
    source_sigma = 1 * u.arcmin
    source_lm = (np.deg2rad(0.3), np.deg2rad(-0.2))
    flux = 2.5
    image, wcs = _sd_image(phase_centre, sd_beam, source_sigma, source_lm, flux)

    pvis = image_to_pseudo_visibilities(
        sd_data=image,
        sd_beam=sd_beam,
        sd_wcs=wcs,
        frequency=frequency,
        phase_centre=phase_centre,
    )
    assert len(pvis) > 50
    assert np.all(pvis.uvw[:, 2] == 0)
    # Half-plane only
    uvw = pvis.uvw.to_value(u.m)
    assert np.all((uvw[:, 1] > 0) | ((uvw[:, 1] == 0) & (uvw[:, 0] >= 0)))
    q = np.hypot(uvw[:, 0], uvw[:, 1])
    assert q.max() <= pvis.uv_max.to_value(u.m) + 1e-9

    u_l = uvw[:, 0] / wavelength.to_value(u.m)
    v_l = uvw[:, 1] / wavelength.to_value(u.m)
    s = source_sigma.to_value(u.rad)
    expected = (
        flux
        * np.exp(-2 * np.pi**2 * s**2 * (u_l**2 + v_l**2))
        * np.exp(2j * np.pi * (u_l * source_lm[0] + v_l * source_lm[1]))
    )
    np.testing.assert_allclose(pvis.vis, expected, atol=0.01 * flux)


def test_galactic_input_and_offset_phase_centre(frequency, wavelength, phase_centre):
    """Regridding from a different frame and centre preserves the visibilities."""
    sd_beam = Beam(major=12 * u.arcmin)
    flux = 1.0
    source = SkyCoord(150.2 * u.deg, -29.9 * u.deg, frame="fk5")
    # Build the image in Galactic coordinates, centred away from the phase centre
    gal_centre = SkyCoord(150.5 * u.deg, -29.5 * u.deg, frame="fk5").galactic
    n_pix = 300
    pix = sd_beam.major / 5
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["GLON-SIN", "GLAT-SIN"]
    wcs.wcs.crval = [gal_centre.l.deg, gal_centre.b.deg]
    wcs.wcs.cdelt = [-pix.to_value(u.deg), pix.to_value(u.deg)]
    wcs.wcs.crpix = [n_pix / 2, n_pix / 2]
    wcs.wcs.cunit = ["deg", "deg"]
    world = wcs.pixel_to_world(*np.meshgrid(np.arange(n_pix), np.arange(n_pix)))
    offset = world.separation(source.galactic).to_value(u.rad)
    cov_sigma = beams.fwhm_to_sigma(sd_beam.major).to_value(u.rad)
    image = flux / (2 * np.pi * cov_sigma**2) * np.exp(-0.5 * (offset / cov_sigma) ** 2)
    image = (image * u.Jy / u.sr).to(
        u.Jy / u.beam, equivalencies=u.beam_angular_area(sd_beam.sr)
    )

    pvis = image_to_pseudo_visibilities(
        sd_data=image,
        sd_beam=sd_beam,
        sd_wcs=wcs,
        frequency=frequency,
        phase_centre=phase_centre,
    )
    src = source.transform_to(phase_centre.skyoffset_frame())
    l0 = np.sin(src.lon.to_value(u.rad)) * np.cos(src.lat.to_value(u.rad))
    m0 = np.sin(src.lat.to_value(u.rad))
    uvw = pvis.uvw.to_value(u.m) / wavelength.to_value(u.m)
    expected = flux * np.exp(2j * np.pi * (uvw[:, 0] * l0 + uvw[:, 1] * m0))
    np.testing.assert_allclose(pvis.vis, expected, atol=0.02 * flux)


def test_primary_beam_attenuation(frequency, wavelength, phase_centre):
    sd_beam = Beam(major=10 * u.arcmin)
    source_sigma = 0.5 * u.arcmin
    pb_fwhm = 60 * u.arcmin
    source_lm = (np.deg2rad(0.4), np.deg2rad(0.1))
    flux = 1.0
    image, wcs = _sd_image(
        phase_centre, sd_beam, source_sigma, source_lm, flux, n_pix=512
    )

    pvis = image_to_pseudo_visibilities(
        sd_data=image,
        sd_beam=sd_beam,
        sd_wcs=wcs,
        frequency=frequency,
        phase_centre=phase_centre,
        pb_fwhm=pb_fwhm,
    )
    # Product of two Gaussians: analytic Fourier transform
    s2 = source_sigma.to_value(u.rad) ** 2
    p2 = beams.fwhm_to_sigma(pb_fwhm).to_value(u.rad) ** 2
    r2 = source_lm[0] ** 2 + source_lm[1] ** 2
    amp = flux * p2 / (s2 + p2) * np.exp(-0.5 * r2 / (s2 + p2))
    sigma_prod2 = s2 * p2 / (s2 + p2)
    centre = np.array(source_lm) * p2 / (s2 + p2)
    uvw = pvis.uvw.to_value(u.m) / wavelength.to_value(u.m)
    expected = (
        amp
        * np.exp(-2 * np.pi**2 * sigma_prod2 * (uvw[:, 0] ** 2 + uvw[:, 1] ** 2))
        * np.exp(2j * np.pi * (uvw[:, 0] * centre[0] + uvw[:, 1] * centre[1]))
    )
    assert amp < 0.75  # the primary beam really attenuates this source
    np.testing.assert_allclose(pvis.vis, expected, atol=0.02 * amp)


@pytest.mark.parametrize("pb_fwhm", [None, 40 * u.arcmin])
def test_noise_weights_match_monte_carlo(pb_fwhm, frequency, phase_centre):
    rng = np.random.default_rng(1)
    sd_beam = Beam(major=8 * u.arcmin)
    n_pix = 128
    pix = sd_beam.major / 4
    wcs = make_sin_wcs(phase_centre, pix, n_pix)
    l_2d, m_2d = _lm_grid(wcs, n_pix)
    kernel = _gaussian_image(l_2d, m_2d, 1.0, (0, 0), _beam_covariance(sd_beam))
    kernel_ft = fft.fft2(fft.ifftshift(kernel / kernel.sum()))

    rms = 0.1 * u.Jy / u.beam
    samples: list[NDArray[Any]] = []
    for _ in range(40):
        noise = np.real(
            fft.ifft2(fft.fft2(rng.normal(size=(n_pix, n_pix))) * kernel_ft)
        )
        noise *= rms.value / noise.std()
        pvis = image_to_pseudo_visibilities(
            sd_data=noise * rms.unit,
            sd_beam=sd_beam,
            sd_wcs=wcs,
            frequency=frequency,
            phase_centre=phase_centre,
            pb_fwhm=pb_fwhm,
            sd_rms=rms,
            beam_threshold=0.05,
            max_radius=0.5 * n_pix * pix,
        )
        not_origin = np.hypot(*pvis.uvw[:, :2].T.value) > 0
        samples.append(pvis.vis[not_origin])
    all_samples = np.concatenate(samples)
    assert pvis.sigma is not None
    measured = np.sqrt(np.mean(all_samples.real**2))
    assert measured == pytest.approx(pvis.sigma.to_value(u.Jy), rel=0.1)
    # Weights are 1 / (sigma^2 * number of correlated samples per cell)
    assert np.all(pvis.weight[not_origin] <= 1 / pvis.sigma.to_value(u.Jy) ** 2)


def test_uv_range_errors(frequency, wavelength, phase_centre):
    sd_beam = Beam(major=15 * u.arcmin)
    image, wcs = _sd_image(phase_centre, sd_beam, 1 * u.arcmin, (0, 0), 1.0)
    # A primary beam as small as the single-dish beam leaves no usable uv-range
    with pytest.raises(ValueError, match="No usable uv-range"):
        image_to_pseudo_visibilities(
            image,
            sd_beam,
            wcs,
            frequency,
            phase_centre=phase_centre,
            pb_fwhm=12 * u.arcmin,
        )
    cutoff = beams.beam_uv_cutoff(sd_beam, wavelength, 0.1)
    pvis = image_to_pseudo_visibilities(
        image, sd_beam, wcs, frequency, phase_centre=phase_centre, uv_max=cutoff / 2
    )
    assert pvis.uv_max == cutoff / 2


def test_frequency_from_header():
    header = fits.Header()
    header["NAXIS"] = 3
    header["CTYPE3"] = "FREQ"
    header["CRVAL3"] = 1.4e3
    header["CUNIT3"] = "MHz"
    assert utils.frequency_from_header(header) == 1.4 * u.GHz
    assert utils.frequency_from_header(fits.Header({"RESTFRQ": 1e9})) == 1 * u.GHz
    assert utils.frequency_from_header(fits.Header()) is None


def test_sd_fits_to_ms_roundtrip(tmp_path, frequency, phase_centre):
    tables = pytest.importorskip("casacore.tables")
    sd_beam = Beam(major=15 * u.arcmin)
    image, wcs = _sd_image(
        phase_centre, sd_beam, 1 * u.arcmin, (0.002, -0.001), 3.0, n_pix=200
    )
    image_k = image.to(u.K, equivalencies=sd_beam.jtok_equiv(frequency))
    header = wcs.to_header()
    header = sd_beam.attach_to_header(header)
    header["BUNIT"] = "K"
    header["RESTFRQ"] = frequency.to_value(u.Hz)
    # Degenerate frequency and Stokes axes, as many FITS images have
    fits_file = tmp_path / "sd.fits"
    fits.writeto(fits_file, image_k.value[None, None], header)
    ms_path = tmp_path / "sd.ms"

    pvis = pseudovis.sd_fits_to_ms(
        sd_file=fits_file,
        ms_path=ms_path,
        phase_centre=phase_centre,
        int_dish_diameter=4 * u.m,
        sd_rms=10 * u.mK,
    )
    with pytest.raises(FileExistsError):
        pseudovis.sd_fits_to_ms(sd_file=fits_file, ms_path=ms_path)

    with tables.table(str(ms_path), ack=False) as ms:
        data = ms.getcol("DATA")
        uvw = ms.getcol("UVW")
        weight = ms.getcol("WEIGHT_SPECTRUM")
        ant1, ant2 = ms.getcol("ANTENNA1"), ms.getcol("ANTENNA2")
    assert data.shape == (len(pvis), 1, 2)
    np.testing.assert_allclose(data[:, 0, 0], pvis.vis, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data[:, 0, 1], pvis.vis, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(uvw, pvis.uvw.to_value(u.m))
    np.testing.assert_allclose(weight[:, 0, 0], pvis.weight / 2, rtol=1e-6)
    # Every row is a distinct baseline
    assert len(set(zip(ant1, ant2, strict=True))) == len(pvis)
    assert np.all(ant1 < ant2)

    with tables.table(f"{ms_path}::SPECTRAL_WINDOW", ack=False) as spw:
        assert spw.getcol("CHAN_FREQ")[0, 0] == pytest.approx(frequency.to_value(u.Hz))
    with tables.table(f"{ms_path}::POLARIZATION", ack=False) as pol:
        assert list(pol.getcol("CORR_TYPE")[0]) == [9, 12]
    centre = pseudovis.phase_centre_from_ms(ms_path)
    assert centre.separation(phase_centre) < 1 * u.mas


def test_parse_phase_centre():
    _parse_phase_centre = pseudovis_cli._parse_phase_centre
    assert _parse_phase_centre(None) is None
    deg = _parse_phase_centre(["187.5", "-45"])
    sexa = _parse_phase_centre(["12h30m00s", "-45d00m00s"])
    colon = _parse_phase_centre(["12:30:00", "-45:00:00"])
    assert deg is not None
    for coord in (sexa, colon):
        assert coord is not None
        assert coord.separation(deg) < 1 * u.mas


def test_cli(tmp_path, monkeypatch, frequency, phase_centre):
    tables = pytest.importorskip("casacore.tables")
    sd_beam = Beam(major=15 * u.arcmin)
    image, wcs = _sd_image(phase_centre, sd_beam, 1 * u.arcmin, (0, 0), 1.0, n_pix=128)
    header = sd_beam.attach_to_header(wcs.to_header())
    header["BUNIT"] = "Jy/beam"
    fits_file = tmp_path / "sd.fits"
    fits.writeto(fits_file, image.value, header)
    ms_path = tmp_path / "out.ms"
    monkeypatch.setattr(
        "sys.argv",
        [
            "featherpy-pseudovis",
            str(fits_file),
            str(ms_path),
            "--frequency",
            str(frequency.to_value(u.Hz)),
            "--phase-centre",
            str(phase_centre.ra.deg),
            str(phase_centre.dec.deg),
            "--pb-fwhm",
            "60",
            "--sd-rms",
            "0.01",
        ],
    )
    pseudovis_cli.main()
    with tables.table(str(ms_path), ack=False) as ms:
        assert ms.nrows() > 0
        weights = ms.getcol("WEIGHT")
    assert np.all(weights > 0)
