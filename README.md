# donut

Measure low-order optical aberrations from defocused star images
("donuts"). `donut` fits a diffraction model of the pupil, described by
Zernike coefficients plus a seeing term, to the image of a defocused star.
`donut.zernmap` then maps those coefficients over the field to work out
how far, and in which direction, a secondary mirror or camera hexapod is
out of alignment.

## Credits

- **Andrei Tokovinin** wrote the original "donut" method and its IDL code
  (2005-2006). The IDL sources, an example parameter file and an example
  image are kept unchanged in [`code/`](code/), as the reference the Python
  code was translated from. See `code/Readme` and Tokovinin & Heathcote,
  "DONUT: measuring optical aberrations from a single extra-focal image",
  PASP 118, 1165 (2006).
- **Tiago Ribeiro** translated the IDL code to Python (2015) and added the
  catalog runner and the field mapping (`ZernMap`).

## Installation

Requires Python 3.13 or later.

```sh
uv add "donut @ git+https://github.com/astroufsc/donut"
# with MPI support for the command-line runner
uv add "donut[mpi] @ git+https://github.com/astroufsc/donut"
```

`Donut.displ` needs matplotlib (the `plot` extra); nothing else plots.

## Command line

`donut` fits every source of a SExtractor ASCII catalog (`X_IMAGE`,
`Y_IMAGE`) and writes the results to a `.npy` file:

```sh
donut -i frame.fits -p params.json -c sextractor.cat -o frame_zern.npy
# the same, spread over 8 MPI ranks (needs the 'mpi' extra)
mpirun -np 8 donut -i frame.fits -p params.json -c sextractor.cat -o frame_zern.npy
```

`-p` takes a JSON file in the format of `src/donut/donut.json`; `XC` and `YC`
are taken from the catalog. `--start` and `--end` select a slice of the
catalog. Without mpi4py, or on a single rank, every source is fitted in one
process. Logs go to stderr. `python -m donut` runs the same command.

## Python

```python
from astropy.io import fits
from astropy.table import Table
import donut

image = fits.getdata("frame.fits")
catalog = Table.read("sextractor.cat", format="ascii.sextractor")
result = donut.fit_catalog(image, catalog, "params.json")
```

`fit_catalog(image, catalog, params)` returns the array the command writes.
`catalog` can be any sequence of rows with `X_IMAGE` and `Y_IMAGE`, such as
an astropy Table or a list of dicts; `params` is a dict with the keys of
`donut.json`, a whole `{"donpar": [...]}` document, or the path of one.

## Output

One row per catalog source, in catalog order, with `NZER + 3` columns:

| column | content |
| --- | --- |
| 0 | 1 if the fit succeeded, 0 if not (the rest of the row is then 0) |
| 1, 2 | XC, YC: the catalog position, truncated to whole pixels |
| 3 | seeing FWHM, arcsec |
| 4 ... | Zernike terms Z2 to Z_NZER in microns, Noll order: Z2/Z3 tilt, Z4 defocus, Z5/Z6 astigmatism, Z7/Z8 coma, ... |

`donut.zernmap.ZernMap` fits these terms over the field (`astigmatism`,
`comma`, `map`) to give hexapod corrections. Filter on column 0 first.

The `Donut` class keeps the routine names of the IDL code (`readpar`,
`init`, `extract`, `fit`, `find`, `getimage`, ...). Set `EFOC` to +1 for
intra-focal images and -1 for extra-focal ones.

## Development

```sh
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Layout

- `src/donut/don11.py`: the `Donut` class (translation of `code/don11.pro`).
- `src/donut/ztools.py`: the Zernike toolbox (translation of `code/ztools.pro`).
- `src/donut/zernmap.py`: `ZernMap`, field maps of the Zernike terms.
- `src/donut/catalog.py`: `fit_catalog`; `src/donut/cli.py`: the `donut` command.
- `src/donut/donut.json`: the parameters of `code/donut.par`, in JSON.

## License

GPL-2.0-or-later, as declared by the original `setup.py` ("GPL v2").
