#!/usr/bin/env python3
"""Command line interface for converting single-dish images to pseudo-visibilities."""

from __future__ import annotations

import argparse
from pathlib import Path

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from radio_beam import Beam

from featherpy.logger import setup_logging
from featherpy.pseudovis import sd_fits_to_ms
from featherpy.utils import parse_bunit


def get_parser() -> argparse.ArgumentParser:
    """Argument parser for the ``featherpy-pseudovis`` command."""
    parser = argparse.ArgumentParser(
        prog="featherpy-pseudovis",
        description=(
            "Convert a single-dish FITS image into a Measurement Set of "
            "pseudo-visibilities for joint imaging (e.g. with WSClean)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("sd_file", type=Path, help="Single-dish FITS image")
    parser.add_argument("output_ms", type=Path, help="Output Measurement Set")
    parser.add_argument(
        "-f",
        "--frequency",
        type=float,
        default=None,
        help="Frequency of the image in Hz. Read from the header if not given",
    )
    centre = parser.add_mutually_exclusive_group()
    centre.add_argument(
        "-t",
        "--template-ms",
        type=Path,
        default=None,
        help="Interferometer Measurement Set to take the phase centre from (recommended)",
    )
    centre.add_argument(
        "-c",
        "--phase-centre",
        type=str,
        nargs=2,
        metavar=("RA", "DEC"),
        default=None,
        help="Phase centre (FK5 J2000), e.g. '12h30m00s -45d00m00s' or '187.5 -45' (degrees)",
    )
    parser.add_argument(
        "-D",
        "--int-dish-diameter",
        type=float,
        default=None,
        help="Interferometer antenna diameter in m, to model its primary beam",
    )
    parser.add_argument(
        "--pb-fwhm",
        type=float,
        default=None,
        help="Interferometer primary beam FWHM in arcmin (overrides --int-dish-diameter)",
    )
    parser.add_argument(
        "--pb-factor",
        type=float,
        default=None,
        help="Primary beam FWHM in units of lambda/D. If unset, 1.13 (a tapered aperture)",
    )
    parser.add_argument(
        "-u",
        "--uv-max",
        type=float,
        default=None,
        help="Largest uv-distance to sample in m. Defaults to the reliable limit",
    )
    parser.add_argument(
        "-b",
        "--beam-threshold",
        type=float,
        default=0.1,
        help="Smallest single-dish beam response (in the uv-plane) to deconvolve",
    )
    parser.add_argument(
        "-r",
        "--sd-rms",
        type=float,
        default=None,
        help="Noise of the single-dish image, in the image's units, used to set the weights",
    )
    parser.add_argument(
        "-w",
        "--weight-scale",
        type=float,
        default=1.0,
        help="Factor applied to all weights",
    )
    parser.add_argument(
        "-p",
        "--padding",
        type=float,
        default=2.0,
        help="Zero-padding factor (sets the density of the uv sampling)",
    )
    parser.add_argument(
        "--unit",
        type=str,
        default=None,
        help="Unit of the image. Read from BUNIT if not given",
    )
    parser.add_argument(
        "--beam",
        type=float,
        default=None,
        help="FWHM of a circular single-dish beam in arcsec, if not in the header",
    )
    parser.add_argument(
        "--bandwidth",
        type=float,
        default=None,
        help="Channel width to record, in Hz (default 1 MHz)",
    )
    parser.add_argument(
        "--correlations",
        choices=["linear", "circular"],
        default="linear",
        help="Correlation products to write (XX/YY or RR/LL)",
    )
    parser.add_argument(
        "-o",
        "--overwrite",
        action="store_true",
        help="Overwrite the output Measurement Set if it exists",
    )
    return parser


def _parse_phase_centre(values: list[str] | None) -> SkyCoord | None:
    if values is None:
        return None
    ra, dec = values
    try:
        return SkyCoord(float(ra) * u.deg, float(dec) * u.deg, frame="fk5")
    except ValueError:
        return SkyCoord(ra, dec, unit=(u.hourangle, u.deg), frame="fk5")


def main() -> None:
    """Command line interface for featherpy-pseudovis."""
    args = get_parser().parse_args()
    setup_logging()

    unit = u.Unit(args.unit) if args.unit is not None else None
    sd_rms = None
    if args.sd_rms is not None:
        if unit is None:
            bunit = fits.getheader(args.sd_file).get("BUNIT")
            if bunit is None:
                msg = (
                    "Cannot interpret --sd-rms: no --unit given and no BUNIT in header"
                )
                raise ValueError(msg)
            rms_unit = parse_bunit(bunit)
        else:
            rms_unit = unit
        sd_rms = args.sd_rms * rms_unit

    sd_fits_to_ms(
        sd_file=args.sd_file,
        ms_path=args.output_ms,
        frequency=args.frequency * u.Hz if args.frequency is not None else None,
        phase_centre=_parse_phase_centre(args.phase_centre),
        template_ms=args.template_ms,
        int_dish_diameter=args.int_dish_diameter * u.m
        if args.int_dish_diameter is not None
        else None,
        pb_fwhm=args.pb_fwhm * u.arcmin if args.pb_fwhm is not None else None,
        pb_factor=args.pb_factor,
        uv_max=args.uv_max * u.m if args.uv_max is not None else None,
        beam_threshold=args.beam_threshold,
        sd_rms=sd_rms,
        weight_scale=args.weight_scale,
        padding=args.padding,
        sd_unit=unit,
        sd_beam=Beam(args.beam * u.arcsec) if args.beam is not None else None,
        bandwidth=args.bandwidth * u.Hz if args.bandwidth is not None else None,
        correlations=args.correlations,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
