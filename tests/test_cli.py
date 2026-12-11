# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro <tribeiro@ufs.br>
# SPDX-License-Identifier: GPL-2.0-or-later

"""The donut command, in one process and under mpirun."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from helpers import PARAMS, render_field, write_sextractor_catalog

from donut import fit_catalog
from donut.cli import main
from donut.zernmap import ZernMap

CENTER = (145, 90)


def aberrations(x, y):
    # defocus grows along x and astigmatism (Z5) along y, per pixel
    z4 = 1.1 + 0.002 * (x - CENTER[0])
    z5 = 0.05 + 0.001 * (y - CENTER[1])
    return [1.0, 0.0, 0.0, z4, z5, -0.05, 0.04, -0.06]


# 8 donuts plus one on the right edge: 9 sources, not divisible by 2 ranks
POSITIONS = [(x, y) for y in (50, 130) for x in (40, 110, 180, 250)] + [(292, 90)]


def donut_command():
    """The installed console script, or python -m donut."""
    script = Path(sys.executable).with_name("donut")
    return [str(script)] if script.exists() else [sys.executable, "-m", "donut"]


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    path = tmp_path_factory.mktemp("cli")
    sources = [(x, y, aberrations(x, y)) for x, y in POSITIONS]
    image, rows = render_field((180, 300), sources, seed=3)
    fits.writeto(path / "frame.fits", image)
    write_sextractor_catalog(path / "frame.cat", rows)
    (path / "params.json").write_text(json.dumps({"donpar": [PARAMS]}))
    return path


def args(inputs, output):
    return [
        "-i", str(inputs / "frame.fits"),
        "-p", str(inputs / "params.json"),
        "-c", str(inputs / "frame.cat"),
        "-o", str(output),
    ]  # fmt: skip


@pytest.fixture(scope="module")
def single(inputs, tmp_path_factory):
    """Run the console script in one process, in an empty directory."""
    cwd = tmp_path_factory.mktemp("single")
    out = cwd / "zern.npy"
    run = subprocess.run(
        donut_command() + args(inputs, out), cwd=cwd, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    return cwd, run, np.load(out)


def test_single_process_output(single):
    cwd, run, result = single
    assert result.shape == (len(POSITIONS), PARAMS["NZER"] + 3)
    np.testing.assert_array_equal(result[:, 0], [1] * 8 + [0])
    assert "Wrote 9 sources (8 fitted)" in run.stderr
    # logs go to stderr, not to a file
    assert sorted(p.name for p in cwd.iterdir()) == ["zern.npy"]


def test_output_matches_fit_catalog(inputs, single):
    *_, result = single
    image = fits.getdata(inputs / "frame.fits")
    rows = [{"X_IMAGE": x + 1.0, "Y_IMAGE": y + 1.0} for x, y in POSITIONS]
    np.testing.assert_array_equal(result, fit_catalog(image, rows, PARAMS))


def test_start_and_end_select_catalog_rows(inputs, single, tmp_path):
    *_, result = single
    out = tmp_path / "part.npy"
    assert main([*args(inputs, out), "--start", "2", "--end", "5"]) == 0
    np.testing.assert_array_equal(np.load(out), result[2:5])


def test_without_arguments_it_prints_its_version():
    run = subprocess.run(donut_command(), capture_output=True, text=True)
    assert "Donut version" in run.stdout
    assert run.returncode == 2


def test_chimera_autoalign_reading_of_the_output(single):
    # how chimera-autoalign's MkOptics.align reads the .npy, plus a flag cut
    *_, result = single
    rcat = result.T
    cat = np.array([])
    for col in rcat:
        cat = np.append(cat, np.array([col.reshape(-1)]))
    cat = cat.reshape(rcat.shape[0], -1)
    cat = cat[1:, cat[0] == 1]
    id_focus, id_astigx = 5, 6

    zmap = ZernMap(cfp=300 * u.mm, pix2mm=10 * u.micron, center=CENTER)
    focus = zmap.map(cat[0], cat[1], cat[id_focus])
    astig = zmap.map(cat[0], cat[1], cat[id_astigx])

    # per-pixel gradients of aberrations(), in mm at 10 um per pixel
    np.testing.assert_allclose(focus, [0.2, 0.0, 1.1], atol=0.01)
    np.testing.assert_allclose(astig, [0.0, 0.1, 0.05], atol=0.01)


def _mpi_available():
    try:
        import mpi4py  # noqa: F401
    except ImportError:
        return False
    return shutil.which("mpirun") is not None


@pytest.mark.skipif(not _mpi_available(), reason="needs mpi4py and mpirun")
def test_mpirun_matches_the_single_process_run(inputs, single, tmp_path):
    *_, expected = single
    out = tmp_path / "zern.npy"
    mpirun = ["mpirun", "-np", "2"]
    version = subprocess.run(["mpirun", "--version"], capture_output=True, text=True)
    if "Open MPI" in version.stdout + version.stderr:
        mpirun.append("--oversubscribe")  # a 1-core runner still gets 2 ranks
    run = subprocess.run(
        mpirun + donut_command() + args(inputs, out),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert "on 2 MPI ranks" in run.stderr
    np.testing.assert_array_equal(np.load(out), expected)


@pytest.mark.parametrize("rank", [0, 1])
def test_mpirun_without_mpi4py_runs_on_rank_0_only(inputs, monkeypatch, rank, tmp_path):
    # what each process sees when mpirun starts it but mpi4py is unusable
    monkeypatch.setattr("donut.cli.mpi_comm", lambda: None)
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", str(rank))
    out = tmp_path / "zern.npy"
    assert main(args(inputs, out)) == 0
    assert out.exists() == (rank == 0)
