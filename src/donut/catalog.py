# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro <tribeiro@ufs.br>
# SPDX-License-Identifier: GPL-2.0-or-later

"""Fit every source of a catalog in the current process."""

import json
import logging
import os

import numpy as np

from donut.don11 import Donut

log = logging.getLogger(__name__)


def load_params(params):
    """Return the donut parameters as a dict with the keys of donut.json.

    ``params`` is that dict, a whole ``{"donpar": [{...}]}`` document, or the
    path of a JSON file holding such a document.
    """
    if isinstance(params, str | os.PathLike):
        with open(params) as fp:
            params = json.load(fp)
    if "donpar" in params:
        params = params["donpar"][0]
    return dict(params)


def fit_catalog(image, catalog, params):
    """Fit a donut at the position of each catalog source.

    :param image: 2-D image as returned by ``astropy.io.fits.getdata``
                  (indexed [y, x]).
    :param catalog: sequence of rows with ``X_IMAGE`` and ``Y_IMAGE``, such as
                    an astropy Table read from a SExtractor catalog or the
                    list of dicts of chimera's ``SExtractor.catalog()``.
    :param params: donut parameters, see `load_params`. XC and YC are taken
                   from the catalog.
    :return: float array of shape (len(catalog), NZER + 3), one row per
             source in catalog order: flag (1 fitted, 0 not; the other
             columns of a row flagged 0 are 0), XC, YC (the catalog position
             truncated to int), then the NZER fitted terms: seeing FWHM in
             arcsec, then Zernike Z2 (tip) to Z_NZER in microns (Noll order:
             Z4 defocus, Z5 and Z6 astigmatism, Z7 and Z8 coma).
    """
    don = Donut()
    don.setpar(load_params(params))
    don.init()

    # Donut.extract indexes images [x, y], as IDL does
    img = np.asarray(image).T
    result = np.zeros((len(catalog), don.nzer + 3))
    for index, source in enumerate(catalog):
        result[index] = _fit_source(don, img, source["X_IMAGE"], source["Y_IMAGE"])
    return result


def _fit_source(don, img, x, y):
    row = np.zeros(don.nzer + 3)
    don.xc = int(x)
    don.yc = int(y)

    try:
        impix = don.extract(img)
        if np.shape(impix) != (don.fovpix, don.fovpix):
            log.warning(
                "Source at (%i, %i) is too close to the border. Skipping...",
                don.xc,
                don.yc,
            )
            return row
        _, _, zer = don.fit(impix.T)
    except Exception:
        log.exception("Fit of the source at (%i, %i) failed.", don.xc, don.yc)
        return row

    zer = zer[: don.nzer]
    if not np.all(np.isfinite(zer)):
        log.warning("Fit of the source at (%i, %i) is not finite.", don.xc, don.yc)
        return row

    row[0] = 1
    row[1] = don.xc
    row[2] = don.yc
    row[3:] = zer
    return row
