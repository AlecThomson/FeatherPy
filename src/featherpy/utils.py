"""FITS header utilities."""

from __future__ import annotations

import astropy.units as u
from astropy.io import fits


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
