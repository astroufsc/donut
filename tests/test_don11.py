# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro <tribeiro@ufs.br>
# SPDX-License-Identifier: GPL-2.0-or-later

"""The Donut model and fit: grid set-up, physical scale, round trip."""

import json
import subprocess
import sys

import numpy as np
import pytest
from helpers import PARAMS, REPO, make_donut, render_field

from donut import Donut

ARCSEC = np.pi / 180 / 3600


def moments(image):
    """Centroid (x, y) and rms radius of an image indexed [y, x]."""
    yy, xx = np.indices(image.shape)
    cx, cy = (image * xx).sum(), (image * yy).sum()
    return cx, cy, np.sqrt((image * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum())


def test_init_follows_the_idl_integer_grid():
    don = make_donut()
    # asperpix = 206265 * 0.8e-6 / 0.82 = 0.2012"; 0.55 / 0.2012 = 2.73 -> 2^2
    assert don.npixperpix == 4 and isinstance(don.npixperpix, int)
    assert don.fovpix == 32 and isinstance(don.fovpix, int)
    assert don.asperpix == pytest.approx(0.55 / 4)
    assert don.Rpix == pytest.approx(64 / (206266 * 0.8e-6 / (0.55 / 4)) * 0.82)
    # the pupil grid samples the annulus between EPS and 1
    assert don.zgrid[0].min() >= 0.322 and don.zgrid[0].max() <= 1.0
    area = np.pi * (1 - 0.322**2) * don.Rpix**2
    assert don.zgrid.shape[1] == pytest.approx(area, rel=0.01)


def test_init_with_the_example_parameters():
    don = Donut()
    don.readpar(REPO / "src" / "donut" / "donut.json")
    don.init()
    # 0.27" pixels on a 3.934 m telescope: 8x rebinning, 16 pixel cut-outs
    assert (don.npixperpix, don.fovpix) == (8, 16)


def test_init_rejects_bad_parameters():
    don = Donut()
    don.setpar({k: v for k, v in PARAMS.items() if k != "D"})
    with pytest.raises(ValueError, match="D"):
        don.init()
    with pytest.raises(ValueError, match="NZER"):
        make_donut(NZER=5)
    with pytest.raises(ValueError, match="PIXEL"):
        make_donut(PIXEL=0.05)


def test_setpar_accepts_the_idl_lambda_key():
    don = Donut()
    don.setpar({**{k: v for k, v in PARAMS.items() if k != "ALAMBDA"}, "LAMBDA": 0.8})
    don.init()
    assert don.alambda == 0.8


@pytest.mark.parametrize("a4", [1.2, 1.5])
def test_donut_size_matches_geometric_optics(a4):
    # Z4 = a4 sqrt(3) (2 rho^2 - 1) bends the pupil edge by 4 sqrt(3) a4 / R
    # radians; a uniform annulus then has an rms radius sqrt((1 + eps^2) / 2)
    # times that, plus the seeing.
    don = make_donut()
    seeing = 0.2
    image = don.getimage(np.array([seeing, 0, 0, a4, 0, 0]))
    edge = 4 * np.sqrt(3) * a4 * 1e-6 / (0.82 / 2) / ARCSEC / 0.55  # pixels
    sigma = seeing / 2.355 / 0.55
    expected = np.sqrt((1 + 0.322**2) / 2 * edge**2 + 2 * sigma**2)
    # diffraction adds a few percent, less as the defocus grows
    assert moments(image)[2] == pytest.approx(expected, rel=0.045)


@pytest.mark.parametrize("term, axis", [(1, 0), (2, 1)])
def test_tilt_moves_the_image_along_its_axis(term, axis):
    # Z2 = 2 rho cos(theta) tilts the wavefront by 2 a / R along x, Z3 along y
    don = make_donut()
    z = np.array([0.8, 0, 0, 1.2, 0, 0])
    before = moments(don.getimage(z))
    z[term] = 0.5
    after = moments(don.getimage(z))
    shift = 2 * 0.5e-6 / (0.82 / 2) / ARCSEC / 0.55
    assert after[axis] - before[axis] == pytest.approx(shift, rel=0.03)
    assert after[1 - axis] == pytest.approx(before[1 - axis], abs=1e-9)


def _noisy(image, seed, flux=2e5, sky=50.0):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(flux * image + sky) - sky
    return counts / counts.sum()


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("efoc", [1, -1], ids=["intra", "extra"])
def test_fit_recovers_known_aberrations(efoc, seed):
    # z[0] seeing ("), then Z2..Z8 (um): tilt, defocus, astigmatism and coma;
    # the defocus sign follows EFOC (+1 intra-focal, -1 extra-focal)
    truth = np.array([1.0, 0.15, -0.10, efoc * 1.3, 0.10, -0.08, 0.08, -0.10])
    don = make_donut(EFOC=efoc)
    impix = _noisy(don.getimage(truth), seed)

    chi2, model, z = make_donut(EFOC=efoc).fit(impix)

    assert chi2 < 0.05
    assert model.shape == impix.shape
    assert z[0] == pytest.approx(truth[0], abs=0.05)
    np.testing.assert_allclose(z[1:3], truth[1:3], atol=0.03)
    np.testing.assert_allclose(z[3:8], truth[3:8], atol=0.02)


def test_fit_stores_the_result_in_zres():
    don = make_donut()
    impix = _noisy(don.getimage(np.array([1.0, 0, 0, 1.3, 0.1, 0, 0, 0])), 3)
    _, _, z = don.fit(impix)
    np.testing.assert_array_equal(don.zres, z)


def test_static_aberrations_file(tmp_path):
    # IDL's savez writes "value term" per line; Python's savez only values
    idl = tmp_path / "static_idl.txt"
    idl.write_text("".join(f"{v:8.3f} {i + 1:2d}\n" for i, v in enumerate([0.5] * 8)))
    don = make_donut(STATIC=str(idl))
    np.testing.assert_allclose(don.readz(), [0.5] * 8)

    own = tmp_path / "static.txt"
    don.savez(np.arange(8.0), own)
    don.static = str(own)
    np.testing.assert_allclose(don.readz(), np.arange(8.0))


def test_writepar_round_trip(tmp_path):
    don = make_donut()
    don.xc, don.yc = np.int64(10), 20
    path = tmp_path / "par.json"
    don.writepar(path)
    data = json.loads(path.read_text())
    assert data["donpar"][0] == {**PARAMS, "XC": 10, "YC": 20}
    again = Donut()
    again.readpar(path)
    again.init()
    assert again.fovpix == don.fovpix


def test_saveres_appends_a_result_line(tmp_path):
    don = make_donut()
    don.xc, don.yc, don.flux = 100, 200, 1234.5
    path = tmp_path / "donut.dat"
    don.saveres(path, [0.8, 0.1, 0.2], 0.05, "frame.fits")
    don.saveres(path, [0.8, 0.1, 0.2], 0.05, "frame.fits")
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert lines[0].split() == ["frame.fits", "100", "200", "1.234e+03", "0.0500"] + [
        "0.800",
        "0.100",
        "0.200",
    ]


STAR = [1.0, 0, 0, 1.3, 0.1, 0, 0, 0]


def test_extract_works_in_float_on_unsigned_images():
    # the 10% quantile background is subtracted; uint16 arithmetic would wrap
    as_uint, _ = render_field((120, 120), [(60, 60, STAR)], sky=1000.0)
    don = make_donut(XC=60, YC=60)
    impix = don.extract(as_uint.T)
    assert impix.shape == (don.fovpix, don.fovpix) and impix.dtype == float
    assert impix.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(impix, don.extract(as_uint.astype(float).T))
    assert impix.min() > -0.01


def test_extract_rejects_a_cut_out_on_the_border():
    # near x = 0 the window just shifts; past the far edges it is cut short
    image, _ = render_field((120, 120), [(106, 60, STAR), (60, 106, STAR)])
    assert make_donut(XC=106, YC=60).extract(image.T) == -1
    assert make_donut(XC=60, YC=106).extract(image.T) == -1
    image, _ = render_field((120, 120), [(60, 60, STAR)])
    assert np.shape(make_donut(XC=60, YC=60).extract(image.T)) == (32, 32)


def test_extract_bounds_y_by_the_image_height():
    # a tall image: y beyond the width must still be reachable
    image, _ = render_field((300, 100), [(50, 250, STAR)])
    impix = make_donut(XC=50, YC=250).extract(image.T)
    assert np.shape(impix) == (32, 32)


def test_exact_seeing_blur_path_runs():
    # sflag = 1 blurs before rebinning; same donut size as the fast path
    don = make_donut()
    z = np.array([0.8, 0, 0, 1.2, 0.1, -0.08, 0.08, -0.1])
    fast = don.getimage(z)
    don.sflag = 1
    slow = don.getimage(z)
    assert slow.sum() == pytest.approx(1.0) and np.all(np.isfinite(slow))
    assert moments(slow)[2] == pytest.approx(moments(fast)[2], rel=0.01)
    assert np.all(np.isfinite(don.newimage(0.1, 1)))


def test_importing_donut_does_not_import_matplotlib():
    code = "import sys, donut, donut.cli; print('matplotlib' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"
