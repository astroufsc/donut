# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro <tribeiro@ufs.br>
# SPDX-License-Identifier: GPL-2.0-or-later

"""ZernMap on synthetic fields with known patterns."""

import numpy as np
import pytest
from astropy import units as u

from donut.zernmap import ZernMap, ZernMapException, fitPlaneOptimize

CENTER = [2500, 6270]  # optical axis on the detector, pixels
PIX = 10 * u.micron
CFP = 300 * u.mm


def field(n=600, seed=0):
    """Random positions +-25 mm around CENTER: pixels and mm."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(CENTER[0] - 2500, CENTER[0] + 2500, n)
    y = rng.uniform(CENTER[1] - 2500, CENTER[1] + 2500, n)
    return x, y, (x - CENTER[0]) * 0.01, (y - CENTER[1]) * 0.01, rng


def zmap():
    return ZernMap(cfp=CFP, pix2mm=PIX, center=CENTER)


def test_fit_plane():
    rng = np.random.default_rng(1)
    xyz = rng.uniform(-10, 10, (50, 3))
    xyz[:, 2] = 0.3 * xyz[:, 0] - 0.2 * xyz[:, 1] + 1.5
    np.testing.assert_allclose(fitPlaneOptimize(xyz), [0.3, -0.2, 1.5], atol=1e-8)


def test_constructor_requires_lengths():
    with pytest.raises(TypeError):
        ZernMap(cfp=300, pix2mm=PIX, center=CENTER)
    with pytest.raises(u.UnitsError):
        ZernMap(cfp=300 * u.deg, pix2mm=PIX, center=CENTER)
    m = zmap()
    m.setCFP(0.5 * u.m)
    assert m.getCFP() == 500 * u.mm


@pytest.mark.parametrize("axis", [0, 1])
def test_astigmatism_turns_the_plane_slopes_into_tilts(axis):
    x, y, xmm, ymm, rng = field()
    a, b = 2e-3, -1e-3  # slope per mm along x and y
    z = a * xmm + b * ymm + 0.05 + rng.normal(0, 1e-4, x.size)
    z[:5] += 1.0  # outliers, beyond the 2-sigma clip

    res = zmap().astigmatism(x, y, z, axis)

    # the slopes are read as radians and divided by 10
    ix, iy = a / 10, b / 10
    cfp = CFP.to(u.mm).value
    if axis == 0:
        expected = {"U": -ix, "V": iy, "X": cfp * np.sin(iy), "Y": cfp * np.sin(ix)}
    else:
        expected = {"U": iy, "V": ix, "X": cfp * np.sin(ix), "Y": -cfp * np.sin(iy)}
    assert res["U"].to_value(u.rad) == pytest.approx(expected["U"], rel=1e-3)
    assert res["V"].to_value(u.rad) == pytest.approx(expected["V"], rel=1e-3)
    assert res["X"].to_value(u.mm) == pytest.approx(expected["X"], rel=1e-3)
    assert res["Y"].to_value(u.mm) == pytest.approx(expected["Y"], rel=1e-3)
    zcfp = -cfp * (2 - np.cos(ix) - np.cos(iy))
    assert res["Z"].to_value(u.mm) == pytest.approx(zcfp, rel=1e-2)


def _coma_field(axis, seed=2):
    x, y, xmm, ymm, rng = field(seed=seed)
    pos = (xmm, ymm)[axis]
    z = 0.01 * pos + 0.05 + rng.normal(0, 0.002, x.size)
    inside = (np.abs(xmm) < 10) & (np.abs(ymm) < 10)
    outliers = np.flatnonzero(inside)[:3]
    z[outliers] += 0.5
    return x, y, z, inside, outliers


@pytest.mark.parametrize("axis", [0, 1])
def test_comma_fits_a_line_near_the_center(axis):
    # the call chimera-autoalign makes: positions as a 2 x N array, an axis
    x, y, z, inside, outliers = _coma_field(axis)
    pol, mask = zmap().comma([x, y], z, axis, xrange=10.0, niter=3)
    np.testing.assert_allclose(pol, [0.01, 0.05], atol=1e-3)
    assert not mask[~inside].any()  # only sources within 10 mm on both axes
    assert not mask[outliers].any()


def test_comma_with_one_coordinate():
    # a 1-D position array: the window applies along that coordinate only
    x, y, z, inside, outliers = _coma_field(0)
    pol, mask = zmap().comma(x, z)
    np.testing.assert_allclose(pol, [0.01, 0.05], atol=1e-3)
    assert not mask[outliers].any()
    pol_y, _ = zmap().comma(y, _coma_field(1)[2], axis=1)
    np.testing.assert_allclose(pol_y, [0.01, 0.05], atol=1e-3)


def test_comma_needs_sources_near_the_center():
    x, y, xmm, ymm, _ = field()
    far = (np.abs(xmm) > 12) & (np.abs(ymm) > 12)
    with pytest.raises(ZernMapException):
        zmap().comma([x[far], y[far]], xmm[far], 0)


def test_map_fits_a_plane_with_clipping():
    x, y, xmm, ymm, rng = field()
    z = 0.004 * xmm - 0.002 * ymm + 0.3 + rng.normal(0, 1e-3, x.size)
    z[:4] += 5.0  # beyond 3 sigma, clipped since there are >= 100 sources
    np.testing.assert_allclose(zmap().map(x, y, z), [0.004, -0.002, 0.3], atol=5e-4)
