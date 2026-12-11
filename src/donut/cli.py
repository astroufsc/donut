# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro <tribeiro@ufs.br>
# SPDX-License-Identifier: GPL-2.0-or-later

"""The ``donut`` command: fit the donuts of a SExtractor catalog.

With mpi4py and more than one MPI rank (``mpirun -np N donut ...``) the
sources are scattered over the ranks; otherwise they are fitted in this
process (under mpirun without mpi4py, by rank 0 alone). Rank 0 writes the
same array as `donut.fit_catalog` returns.
"""

import argparse
import logging
import os
import sys

import numpy as np
from astropy.io import fits
from astropy.table import Table

from donut import __version__
from donut.catalog import fit_catalog, load_params

log = logging.getLogger(__name__)


def mpi_comm():
    """Return MPI.COMM_WORLD when running on more than one rank, else None."""
    try:
        from mpi4py import MPI
    except ImportError:
        return None
    comm = MPI.COMM_WORLD
    return comm if comm.size > 1 else None


def launcher_rank():
    """(rank, size) that mpirun gave this process; (0, 1) outside mpirun."""
    for rank, size in (
        ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"),  # Open MPI
        ("PMI_RANK", "PMI_SIZE"),  # MPICH, Intel MPI
    ):
        if rank in os.environ and size in os.environ:
            return int(os.environ[rank]), int(os.environ[size])
    return 0, 1


def build_parser():
    parser = argparse.ArgumentParser(
        prog="donut",
        description=f"Donut version {__version__}. Fit Zernike aberrations to "
        "the defocused stars listed in a SExtractor catalog.",
    )
    parser.add_argument(
        "-i", "--image", required=True, help="FITS image with the donuts to measure."
    )
    parser.add_argument(
        "-c",
        "--catalog",
        required=True,
        help="SExtractor ASCII_HEAD catalog with X_IMAGE and Y_IMAGE.",
    )
    parser.add_argument(
        "-p",
        "--parameters",
        required=True,
        help="Base donut JSON parameters. Position will be overwritten.",
    )
    parser.add_argument("-o", "--output", required=True, help="Output .npy file.")
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="First catalog row to process (default 0).",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help="Catalog row to stop before, as in a Python slice "
        "(default: process to the end).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level on stderr (default INFO).",
    )
    parser.add_argument(
        "-v", "--version", action="version", version=f"Donut version {__version__}"
    )
    return parser


def main(argv=None):
    parser = build_parser()
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        parser.print_help()
        return 2
    args = parser.parse_args(argv)

    comm = mpi_comm()
    rank = comm.rank if comm else 0
    prefix = f"[rank {rank}/{comm.size}] " if comm else ""
    logging.basicConfig(
        level=args.log_level,
        stream=sys.stderr,
        format=f"%(asctime)s [%(levelname)s] {prefix}%(name)s: %(message)s",
    )
    if comm is None and launcher_rank()[1] > 1:
        # no usable mpi4py: every rank would fit all and write the same file
        if launcher_rank()[0] != 0:
            return 0
        log.warning("mpi4py is missing or unusable: rank 0 fits every source")

    try:
        result = run(args, comm)
        if rank == 0:
            np.save(args.output, result)
            log.info(
                "Wrote %i sources (%i fitted) to %s",
                len(result),
                np.count_nonzero(result[:, 0] == 1),
                args.output,
            )
    except Exception:
        log.exception("donut failed")
        if comm:
            comm.Abort(1)
        return 1
    return 0


def run(args, comm=None):
    """Fit the catalog sources; return the result on rank 0, None elsewhere."""
    catalog = Table.read(args.catalog, format="ascii.sextractor")[args.start : args.end]
    params = load_params(args.parameters)
    image = fits.getdata(args.image)

    if comm is None:
        log.info("Fitting %i sources in a single process", len(catalog))
        return fit_catalog(image, catalog, params)

    chunks = None
    if comm.rank == 0:
        log.info("Fitting %i sources on %i MPI ranks", len(catalog), comm.size)
        chunks = np.array_split(np.arange(len(catalog)), comm.size)
    mine = comm.scatter(chunks, root=0)
    part = fit_catalog(image, catalog[mine], params)
    parts = comm.gather(part, root=0)
    return np.concatenate(parts) if comm.rank == 0 else None
