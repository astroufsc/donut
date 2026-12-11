# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro <tribeiro@ufs.br>
# SPDX-License-Identifier: GPL-2.0-or-later

"""Fit Tokovinin's example image code/focus.fits with code/donut.par."""

import json
import re

import numpy as np
import pytest
from astropy.io import fits
from helpers import REPO

from donut import Donut

# Regression values from this port (not from an IDL run): seeing (") and
# Z2..Z21 (um) for focus.fits at XC=466, YC=372. They agree to 0.001 um
# with the 21-term vector Tiago's 2015 script/test.py compared against,
# which looks like IDL output but whose origin is not recorded.
EXPECTED = [
    0.7239, -2.6056, -3.6396, 1.9062, -0.0577, 0.2429, 0.3146,
    -0.1852, -0.1636, 0.0012, -0.1251, -0.0945, -0.0609, -0.0200,
    -0.0290, 0.1839, -0.0836, -0.0096, 0.0789, -0.0013, -0.0148,
]  # fmt: skip


def read_idl_par(path):
    """Parse the IDL structure literal of a donut .par file."""
    text = " ".join(line.split(";")[0] for line in path.read_text().splitlines())
    body = text[text.index("{") + 1 : text.rindex("}")].split(",", 1)[1]
    par = {}
    for key, value in re.findall(r"(\w+)\s*:\s*('[^']*'|[^,]+)", body):
        value = value.strip()
        par[key] = value.strip("'") if value.startswith("'") else float(value)
    return par


def test_donut_json_is_donut_par():
    idl = read_idl_par(REPO / "code" / "donut.par")
    idl["ALAMBDA"] = idl.pop("LAMBDA")  # a Python keyword
    data = json.loads((REPO / "src" / "donut" / "donut.json").read_text())
    assert data["donpar"][0] == idl


@pytest.fixture(scope="module")
def example_fit():
    don = Donut()
    don.readpar(REPO / "src" / "donut" / "donut.json")
    don.init()
    image = fits.getdata(REPO / "code" / "focus.fits")
    impix = don.extract(image.T)
    chi2, model, z = don.fit(impix.T)
    return don, impix.T, chi2, model, z


def test_example_fit_converges(example_fit):
    don, impix, chi2, model, z = example_fit
    assert impix.shape == model.shape == (16, 16)
    # RMS of the model against the image, relative; the moments start at ~50%
    assert chi2 < 0.08
    # fitting again from the result (IDL's "Fit again") barely moves it
    chi2_again, _, z_again = don.find(impix, z, don.nzer)
    assert chi2_again == pytest.approx(chi2, rel=0.01)
    np.testing.assert_allclose(z_again, z, atol=0.01)


def test_example_fit_regression(example_fit):
    *_, z = example_fit
    np.testing.assert_allclose(z, EXPECTED, atol=2e-3)
