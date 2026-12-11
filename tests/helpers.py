# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro <tribeiro@ufs.br>
# SPDX-License-Identifier: GPL-2.0-or-later

"""Shared parameters and synthetic images for the tests."""

from pathlib import Path

import numpy as np

from donut import Donut

REPO = Path(__file__).resolve().parent.parent

# A 0.82 m telescope with 0.55 arcsec pixels at 0.8 um: 4x rebinning, so the
# model and the cut-outs are 32 x 32 pixels.
PARAMS = {
    "D": 0.82,
    "EPS": 0.322,
    "ALAMBDA": 0.8,
    "PIXEL": 0.55,
    "NGRID": 64,
    "RON": 10.0,
    "EADU": 2.0,
    "THRESH": 0.05,
    "NZER": 8,
    "DATADIR": "./",
    "STATIC": "",
    "RESULT": "donut.dat",
    "PARFILE": "donut.par",
    "IMFILE": "focus.fits",
    "XC": 6869,
    "YC": 4566,
    "EFOC": 1,
}


def make_donut(**overrides):
    don = Donut()
    don.setpar({**PARAMS, **overrides})
    don.init()
    return don


def render_field(shape, sources, flux=2e5, sky=100.0, seed=0):
    """Poisson uint16 image with a model donut per (x, y, z) source.

    Each model is placed so that its central pixel lands on (x, y); returns
    the image and SExtractor-like rows (1-based X_IMAGE, Y_IMAGE).
    """
    don = make_donut()
    half = don.fovpix // 2
    image = np.full(shape, sky)
    rows = []
    for x, y, z in sources:
        model = don.getimage(np.asarray(z, dtype=float))
        y0, x0 = y - half, x - half
        ys = slice(max(y0, 0), min(y0 + don.fovpix, shape[0]))
        xs = slice(max(x0, 0), min(x0 + don.fovpix, shape[1]))
        image[ys, xs] += (
            flux * model[ys.start - y0 : ys.stop - y0, xs.start - x0 : xs.stop - x0]
        )
        rows.append({"X_IMAGE": x + 1.0, "Y_IMAGE": y + 1.0})
    rng = np.random.default_rng(seed)
    return rng.poisson(image).astype(np.uint16), rows


def write_sextractor_catalog(path, rows):
    """Write rows in SExtractor's ASCII_HEAD format."""
    lines = [
        "#   1 NUMBER                 Running object number",
        "#   2 X_IMAGE                Object position along x                    [pixel]",
        "#   3 Y_IMAGE                Object position along y                    [pixel]",
        "#   4 FLAGS                  Extraction flags",
    ]
    for number, row in enumerate(rows, start=1):
        lines.append(
            f"{number:10d} {row['X_IMAGE']:10.3f} {row['Y_IMAGE']:10.3f} {0:3d}"
        )
    Path(path).write_text("\n".join(lines) + "\n")
