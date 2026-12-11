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

## Layout

- `src/donut/don11.py`: the `Donut` class (translation of `code/don11.pro`).
- `src/donut/ztools.py`: the Zernike toolbox (translation of `code/ztools.pro`).
- `src/donut/zernmap.py`: `ZernMap`, field maps of the Zernike terms.
- `src/donut/donut.json`: the parameters of `code/donut.par`, in JSON.
