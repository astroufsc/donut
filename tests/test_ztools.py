# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro <tribeiro@ufs.br>
# SPDX-License-Identifier: GPL-2.0-or-later

"""The Zernike toolbox against closed-form results, independent of the fit."""

import numpy as np
import pytest

from donut import ztools

# Noll (1976) index -> (radial order n, azimuthal frequency m)
NOLL = [(0, 0), (1, 1), (1, 1), (2, 0), (2, 2), (2, 2), (3, 1), (3, 1)]
NOLL += [(3, 3), (3, 3), (4, 0), (4, 2), (4, 2), (4, 4), (4, 4), (5, 1)]


def test_zern_num_follows_noll_ordering():
    assert [ztools.zern_num(j) for j in range(1, 17)] == NOLL
    assert all(isinstance(v, int) for j in range(1, 30) for v in ztools.zern_num(j))


def _noll_closed_form(j, rho, th):
    s8, s6 = np.sqrt(8.0), np.sqrt(6.0)
    return {
        1: np.ones_like(rho),
        2: 2 * rho * np.cos(th),
        3: 2 * rho * np.sin(th),
        4: np.sqrt(3.0) * (2 * rho**2 - 1),
        5: s6 * rho**2 * np.sin(2 * th),
        6: s6 * rho**2 * np.cos(2 * th),
        7: s8 * (3 * rho**3 - 2 * rho) * np.sin(th),
        8: s8 * (3 * rho**3 - 2 * rho) * np.cos(th),
        9: s8 * rho**3 * np.sin(3 * th),
        10: s8 * rho**3 * np.cos(3 * th),
        11: np.sqrt(5.0) * (6 * rho**4 - 6 * rho**2 + 1),
    }[j]


@pytest.mark.parametrize("j", range(1, 12))
def test_zernike_estim_matches_closed_form(j):
    rng = np.random.default_rng(j)
    rho = np.sqrt(rng.uniform(0, 1, 500))
    th = rng.uniform(-np.pi, np.pi, 500)
    got = ztools.zernike_estim(j, np.array([rho, th]))
    np.testing.assert_allclose(got, _noll_closed_form(j, rho, th), atol=1e-12)


def _disk(n=601):
    xs = np.linspace(-1, 1, n)
    x, y = np.meshgrid(xs, xs)  # x varies along axis 1
    rho, th = np.hypot(x, y), np.arctan2(y, x)
    return xs, rho, th


def test_zernike_estim_is_orthonormal_on_the_unit_disk():
    _, rho, th = _disk()
    inside = rho <= 1
    grid = np.array([rho[inside], th[inside]])
    modes = np.array([ztools.zernike_estim(j, grid) for j in range(1, 16)])
    gram = modes @ modes.T / inside.sum()
    np.testing.assert_allclose(gram, np.identity(15), atol=0.02)


def test_cova_zern1_reproduces_noll_covariances():
    c = ztools.cova_zern1(11)
    assert c.shape == (10, 10)
    # Noll (1976) Table IV, in units of (D/r0)^(5/3); c[i, k] is Z(i+2) x Z(k+2)
    expected = {
        (0, 0): 0.448,
        (2, 2): 0.0232,
        (5, 5): 0.00619,
        (0, 6): -0.0141,
        (1, 5): -0.0141,
        (9, 9): 0.00245,  # Z11, the last term, needs the loop to include jmax
        (2, 9): -0.00388,
    }
    for (i, k), value in expected.items():
        assert c[i, k] == pytest.approx(value, rel=0.01), (i, k)
    np.testing.assert_allclose(c, c.T)
    assert c[0, 1] == 0.0  # Z2 and Z3 are uncorrelated


@pytest.mark.parametrize("j", range(2, 12))
def test_zern_deriv_matches_numerical_derivatives(j):
    xs, rho, th = _disk(801)
    grid = np.array([rho.ravel(), th.ravel()])

    def zern(k):
        return ztools.zernike_estim(k, grid).reshape(rho.shape)

    h = xs[1] - xs[0]
    gam = ztools.zern_deriv(j)
    for axis, coeffs in ((1, gam[0]), (0, gam[1])):  # d/dx, then d/dy
        numerical = np.gradient(zern(j), h, axis=axis)
        series = sum(coeffs[k - 1] * zern(k) for k in range(1, j + 1))
        core = rho < 0.9
        scale = max(np.abs(numerical[core]).max(), 1.0)
        assert np.abs(numerical - series)[core].max() < 1e-3 * scale, (j, axis)


def test_svd_invert_inverts_a_general_matrix():
    a = np.random.default_rng(0).normal(size=(6, 6))
    np.testing.assert_allclose(
        ztools.svd_invert(a, 1e-12), np.linalg.inv(a), atol=1e-10
    )


def test_svd_invert_drops_small_singular_values():
    u, _, vh = np.linalg.svd(np.random.default_rng(1).normal(size=(4, 4)))
    a = u @ np.diag([10.0, 5.0, 1.0, 1e-9]) @ vh
    np.testing.assert_allclose(
        ztools.svd_invert(a, 1e-3), np.linalg.pinv(a, rcond=1e-3)
    )


@pytest.mark.parametrize("j", range(1, 12))
def test_getftzer_modulus_matches_fft_of_the_mode(j):
    ngrid, rpix = 128, 20
    x = np.array([np.arange(2 * ngrid) - ngrid] * (2 * ngrid))
    rho, th = np.hypot(x, x.T) / rpix, np.arctan2(x.T, x)
    pupil = np.zeros_like(rho)
    inside = rho <= 1
    pupil[inside] = ztools.zernike_estim(j, np.array([rho[inside], th[inside]]))
    ft = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(pupil))) / (np.pi * rpix**2)

    got = ztools.getftzer(j, ngrid=ngrid, Rpix=rpix)
    core = (slice(ngrid - 20, ngrid + 21),) * 2
    expected = np.abs(ft[core])
    assert np.abs(np.abs(got[core]) - expected).max() < 0.06 * expected.max()


def test_dist_is_idl_dist():
    rows, cols = 5, 8
    i, k = np.indices((rows, cols))
    expected = np.hypot(np.minimum(i, rows - i), np.minimum(k, cols - k))
    np.testing.assert_allclose(ztools.dist((rows, cols)), expected, rtol=1e-6)
    assert ztools.dist(6.0).shape == (6, 6)


def test_shift_and_rebin():
    a = np.arange(12.0).reshape(3, 4)
    # s1 moves along x (axis 1), s2 along y (axis 0), as IDL's shift
    np.testing.assert_array_equal(ztools.shift(a, 1, 0), np.roll(a, 1, axis=1))
    np.testing.assert_array_equal(ztools.shift(a, 0, 2), np.roll(a, 2, axis=0))
    b = np.arange(16.0).reshape(4, 4)
    np.testing.assert_array_equal(ztools.rebin(b, (2, 2)), [[2.5, 4.5], [10.5, 12.5]])


@pytest.mark.parametrize("j", [2, 3, 5, 6, 7, 8, 9, 10])  # m > 0
def test_getftzer_phase_factor_is_the_idl_one(j):
    # IDL: (-1)^(n - m/2) i^m with integer m/2, so modes with odd m come out
    # imaginary and those with even m > 0 real. These phases are the IDL
    # code's; only the modulus is checked against an FFT above.
    _, m = ztools.zern_num(j)
    zz = ztools.getftzer(j, ngrid=32, Rpix=10)
    wrong = zz.real if m % 2 else zz.imag
    assert np.abs(wrong).max() < 1e-12 * np.abs(zz).max()
