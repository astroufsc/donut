# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro <tribeiro@ufs.br>
# SPDX-License-Identifier: GPL-2.0-or-later

"""Map Zernike terms over the field into hexapod corrections.

Positions are in pixels; ``center`` is the optical axis on the detector and
``pix2mm`` the physical pixel size. The fitted planes and lines use field
positions in mm from ``center``.
"""

import logging

import numpy as np
from astropy import units
from astropy.coordinates import Angle
from scipy.optimize import leastsq

log = logging.getLogger(__name__)


class ZernMapException(Exception):
    pass


def fitPlaneOptimize(XYZ):
    """Fit z = a*x + b*y + c to the rows (x, y, z) of XYZ; return [a, b, c]."""

    def residiuals(parameter, f, x, y):
        return f - model(parameter, x, y)

    def model(parameter, x, y):
        a, b, c = parameter
        return a * x + b * y + c

    X = XYZ[:, 0]
    Y = XYZ[:, 1]
    Z = XYZ[:, 2]

    p0 = [1.0, 1.0, 1.0]  # initial guess
    result = leastsq(residiuals, p0, args=(Z, X, Y))[0]

    return result


class ZernMap:
    @units.quantity_input(cfp=units.meter, pix2mm=units.meter)
    def __init__(self, cfp, pix2mm, center):
        self._CFP = cfp
        self.pix2mm = pix2mm
        self.center = center
        self.maxreject = 100

    @units.quantity_input(val=units.meter)
    def setCFP(self, val):
        self._CFP = val

    def getCFP(self):
        return self._CFP

    def astigmatism(self, x, y, z, Axis=0):
        """Tilt of the plane fitted to an astigmatism term over the field.

        Axis 0 for the term along x (Z5), 1 for the one along y (Z6).
        Returns a dict with the U and V tilts (Angle) and the X, Y and Z
        moves (mm) that rotate about the coma-free point.
        """
        median = np.median(z)
        std = np.std(z)
        mask = np.abs(z - median) < std * 2
        fitx = (x[mask] - self.center[0]) * self.pix2mm.to(units.mm).value
        fity = (y[mask] - self.center[1]) * self.pix2mm.to(units.mm).value

        plane = fitPlaneOptimize(np.array([fitx, fity, z[mask]]).T)
        ix = Angle(plane[0] * units.rad) / 10.0
        iy = Angle(plane[1] * units.rad) / 10.0
        CFP = self.getCFP().to(units.mm)

        zcfp = -CFP * (2.0 - np.cos(ix.rad) - np.cos(iy.rad))
        xcfp = CFP * np.sin(iy.rad)
        ycfp = CFP * np.sin(ix.rad)

        res = dict([("X", 0), ("Y", 0), ("Z", 0), ("U", 0), ("V", 0)])

        if Axis == 0:
            res["U"] = -ix
            res["V"] = iy
            res["X"] = xcfp
            res["Y"] = ycfp
            res["Z"] = zcfp
        else:
            res["U"] = iy
            res["V"] = ix
            res["X"] = ycfp
            res["Y"] = -xcfp
            res["Z"] = zcfp

        return res

    def comma(self, x, y, axis=None, xrange=10.0, niter=3):
        """Fit a line to a coma term against field position, with clipping.

        x is either a 1-D array of positions along one axis, or a 2 x N
        array of (x, y) positions. For a 1-D x, ``axis`` picks the center
        coordinate to subtract and only sources within ``xrange`` mm along
        that axis are used; for a 2 x N x, ``axis`` picks the coordinate to
        fit against and sources must be within ``xrange`` mm on both axes.
        ``axis`` defaults to 0.

        Returns the np.polyfit coefficients (slope, value at the center) and
        the mask of the sources used.
        """
        axis = 0 if axis is None else axis
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        scale = self.pix2mm.to(units.mm).value

        if x.ndim == 1:
            pos = (x - self.center[axis]) * scale
            mask = (pos > -xrange) & (pos < xrange)
        else:
            both = [(x[i] - self.center[i]) * scale for i in (0, 1)]
            pos = both[axis]
            mask = (
                (both[0] > -xrange)
                & (both[0] < xrange)
                & (both[1] > -xrange)
                & (both[1] < xrange)
            )

        zero_reject = len(mask) - len(mask[mask])
        nreject = len(mask) - len(mask[mask])

        pol = None
        for it in range(niter if niter > 0 else 1):
            if np.count_nonzero(mask) < 2:
                break
            x1, y1 = pos[mask], y[mask]

            pol = np.polyfit(x1, y1, 1)

            fit = np.poly1d(pol)

            yres = y - fit(pos)  # residue
            avg = np.mean(yres[mask])
            std = np.std(yres[mask])
            new_mask = np.sqrt((yres - avg) ** 2.0) < std * 1.5
            mask = np.bitwise_and(mask, new_mask)
            new_nreject = len(mask) - len(mask[mask])

            log.debug(
                "Iter[%i/%i]: Avg = %f Std = %f Used = %i. Rejected %i",
                it,
                niter,
                avg,
                std,
                len(mask[mask]),
                new_nreject,
            )

            if new_nreject - zero_reject > self.maxreject:
                log.debug(
                    "Maximum reject (%i) reached (%i). Breaking.",
                    self.maxreject,
                    new_nreject,
                )
                break
            elif new_nreject == nreject:
                log.debug("Rejected 0 data points. Breaking")
                break
            nreject = new_nreject

        if pol is None:
            raise ZernMapException("Could not get comma values.")

        return pol, mask

    def map(self, x, y, z):
        """Fit a plane to a term over the field (3-sigma clipped).

        Returns [a, b, c] for z = a*x + b*y + c, x and y in mm from center.
        """
        mean = np.mean(z)
        std = np.std(z)
        mask = np.bitwise_and(z < (mean + 3 * std), z > (mean - 3 * std))

        if len(mask[mask]) < 100:
            mask = np.zeros_like(z) == 0

        fitx = (x[mask] - self.center[0]) * self.pix2mm.to(units.mm).value
        fity = (y[mask] - self.center[1]) * self.pix2mm.to(units.mm).value

        plane = fitPlaneOptimize(np.array([fitx, fity, z[mask]]).T)

        return plane
