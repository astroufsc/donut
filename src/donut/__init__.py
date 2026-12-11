# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro <tribeiro@ufs.br>
# SPDX-License-Identifier: GPL-2.0-or-later

"""Measure low-order aberrations from defocused star images ("donuts").

Python translation of A. Tokovinin's IDL donut code by Tiago Ribeiro.
"""

from importlib.metadata import PackageNotFoundError, version

from donut.catalog import fit_catalog, load_params
from donut.don11 import Donut
from donut.zernmap import ZernMap

try:
    __version__ = version("donut")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0+unknown"

__all__ = ["Donut", "ZernMap", "__version__", "fit_catalog", "load_params"]
