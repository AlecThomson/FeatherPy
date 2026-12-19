from __future__ import annotations

import astropy.units as u
import pytest
from astropy.coordinates import SkyCoord


@pytest.fixture
def frequency() -> u.Quantity:
    """Observing frequency of the synthetic data."""
    return 1.4 * u.GHz


@pytest.fixture
def wavelength(frequency: u.Quantity) -> u.Quantity:
    """Observing wavelength of the synthetic data."""
    return frequency.to(u.m, equivalencies=u.spectral())


@pytest.fixture
def phase_centre() -> SkyCoord:
    """Phase centre of the synthetic data."""
    return SkyCoord(150 * u.deg, -30 * u.deg, frame="fk5")
