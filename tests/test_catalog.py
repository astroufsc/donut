# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro <tribeiro@ufs.br>
# SPDX-License-Identifier: GPL-2.0-or-later

"""donut.fit_catalog, the in-process fit of a catalog."""

import json
import logging

import numpy as np
import pytest
from astropy.table import Table
from helpers import render_field

from donut import fit_catalog

TRUTH = [1.0, 0.0, 0.0, 1.3, 0.10, -0.08, 0.08, -0.10]
SOURCES = [(40, 50, TRUTH), (150, 60, TRUTH), (250, 140, TRUTH), (100, 150, TRUTH)]
# the last one sits on the right edge, so its cut-out is short
SOURCES += [(292, 100, TRUTH)]


@pytest.fixture(scope="module")
def field():
    return render_field((200, 300), SOURCES, seed=1)


def test_fit_catalog_layout_and_values(field, params):
    image, rows = field
    result = fit_catalog(image, rows, params)

    assert result.shape == (len(rows), params["NZER"] + 3)
    np.testing.assert_array_equal(result[:, 0], [1, 1, 1, 1, 0])
    np.testing.assert_array_equal(result[4], 0)
    # XC, YC are the catalog positions truncated to whole pixels
    np.testing.assert_array_equal(result[:4, 1], [int(r["X_IMAGE"]) for r in rows[:4]])
    np.testing.assert_array_equal(result[:4, 2], [int(r["Y_IMAGE"]) for r in rows[:4]])
    # seeing and Z4..Z8; the tilts carry extract()'s 2-pixel window offset
    np.testing.assert_allclose(result[:4, 3], TRUTH[0], atol=0.06)
    np.testing.assert_allclose(result[:4, 6:11], np.tile(TRUTH[3:8], (4, 1)), atol=0.02)


def test_fit_catalog_inputs(field, params, tmp_path):
    image, rows = field
    expected = fit_catalog(image, rows[:2], params)
    table = Table(rows=[(r["X_IMAGE"], r["Y_IMAGE"]) for r in rows[:2]])
    table.rename_columns(["col0", "col1"], ["X_IMAGE", "Y_IMAGE"])
    path = tmp_path / "params.json"
    path.write_text(json.dumps({"donpar": [params]}))

    np.testing.assert_array_equal(fit_catalog(image, table, params), expected)
    np.testing.assert_array_equal(fit_catalog(image, rows[:2], path), expected)
    np.testing.assert_array_equal(fit_catalog(image, rows[:2], str(path)), expected)
    doc = {"donpar": [params]}
    np.testing.assert_array_equal(fit_catalog(image, rows[:2], doc), expected)


def test_fit_catalog_empty(params):
    result = fit_catalog(np.zeros((50, 50)), [], params)
    assert result.shape == (0, params["NZER"] + 3)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_failed_star_logs_its_traceback(params, caplog):
    # an empty patch has no centre of gravity: the fit raises, the row is 0
    image, rows = render_field((120, 200), [(50, 60, TRUTH)], sky=0.0)
    rows.append({"X_IMAGE": 160.0, "Y_IMAGE": 60.0})
    with caplog.at_level(logging.WARNING, logger="donut"):
        result = fit_catalog(image, rows, params)
    np.testing.assert_array_equal(result[:, 0], [1, 0])
    failed = [r for r in caplog.records if r.exc_info]
    assert len(failed) == 1 and "(160, 60)" in failed[0].getMessage()
