#!/usr/bin/env python3
"""Command line interface for featherpy."""

from __future__ import annotations

import argparse
from pathlib import Path

import astropy.units as u

from featherpy.core import feather_from_fits
from featherpy.logger import setup_logging


def get_parser() -> argparse.ArgumentParser:
    """Argument parser for the ``featherpy`` command."""
    parser = argparse.ArgumentParser(
        prog="featherpy",
        description="Feather two FITS files",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("low_res_file", type=Path, help="Low resolution FITS file")
    parser.add_argument("high_res_file", type=Path, help="High resolution FITS file")
    parser.add_argument("output_file", type=Path, help="Output feathered FITS file")
    parser.add_argument(
        "frequency",
        type=float,
        nargs="?",
        default=None,
        help="Frequency of the data in Hz. Read from the FITS headers if not given",
    )
    parser.add_argument(
        "-c",
        "--feather-centre",
        type=float,
        required=True,
        help=(
            "UV centre of the feathering function in meters. Should lie between the "
            "interferometer's shortest baseline and the single dish's diameter"
        ),
    )
    parser.add_argument(
        "-s",
        "--feather-sigma",
        type=float,
        required=True,
        help="UV width of the feathering function in meters",
    )
    parser.add_argument(
        "-u",
        "--outer-uv-cut",
        type=float,
        help="Outer UV cut in meters",
        default=None,
    )
    parser.add_argument(
        "-lu",
        "--low-res-unit",
        type=str,
        help="Unit of the low resolution data. Will try to read from BUNIT if not provided",
        default=None,
    )
    parser.add_argument(
        "-hu",
        "--high-res-unit",
        type=str,
        help="Unit of the high resolution data. Will try to read from BUNIT if not provided",
        default=None,
    )
    parser.add_argument(
        "-f",
        "--scaling-factor",
        type=float,
        help=(
            "Scaling factor for the low resolution data. If not provided, it is fitted "
            "in the overlap region, tying the flux scale to the high resolution data; "
            "use 1 to keep the low resolution flux scale"
        ),
        default=None,
    )
    parser.add_argument(
        "-p",
        "--do-feather-plot",
        action="store_true",
        help="Make a plot of the feathering",
    )
    parser.add_argument(
        "-o",
        "--overwrite",
        action="store_true",
        help="Overwrite the output file if it exists",
    )
    parser.add_argument(
        "-d",
        "--skip-deconvolution",
        action="store_true",
        help="Skip the deconvolution step",
    )

    parser.add_argument(
        "-b",
        "--beam-threshold",
        type=float,
        default=0.1,
        help=(
            "Smallest low resolution beam response (in the uv-plane) that is "
            "deconvolved exactly; the data are rolled off beyond it"
        ),
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=0.5,
        help="Padding of each side of the images before the FFT, as a fraction of their size",
    )
    parser.add_argument(
        "--high-res-pb",
        type=Path,
        default=None,
        help=(
            "Primary beam image on the high resolution grid. The high resolution image "
            "is taken to be primary beam corrected; both images are feathered as "
            "apparent sky and the result is primary beam corrected"
        ),
    )
    parser.add_argument(
        "--pb-cutoff",
        type=float,
        default=0.1,
        help="Blank pixels where the primary beam is below this",
    )
    return parser


def main() -> None:
    """Command line interface for featherpy."""
    args = get_parser().parse_args()
    setup_logging()

    feather_from_fits(
        low_res_file=args.low_res_file,
        high_res_file=args.high_res_file,
        output_file=args.output_file,
        feather_centre=args.feather_centre * u.m,
        feather_sigma=args.feather_sigma * u.m,
        frequency=args.frequency * u.Hz if args.frequency is not None else None,
        outer_uv_cut=args.outer_uv_cut * u.m if args.outer_uv_cut is not None else None,
        low_res_unit=u.Unit(args.low_res_unit)
        if args.low_res_unit is not None
        else None,
        high_res_unit=u.Unit(args.high_res_unit)
        if args.high_res_unit is not None
        else None,
        do_feather_plot=args.do_feather_plot,
        overwrite=args.overwrite,
        low_res_scale_factor=args.scaling_factor,
        deconvolve_beam=not args.skip_deconvolution,
        beam_threshold=args.beam_threshold,
        padding=args.padding,
        high_res_pb_file=args.high_res_pb,
        pb_cutoff=args.pb_cutoff,
    )


if __name__ == "__main__":
    main()
