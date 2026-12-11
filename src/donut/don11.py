# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro <tribeiro@ufs.br>
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Measuring low-order aberrations from defocused images
May 3, 2006
Translation to python Jun, 2015

Translation of A. Tokovinin's IDL code (code/don11.pro) by Tiago Ribeiro.
Images are numpy arrays indexed [y, x], except for the input of extract(),
which is indexed [x, y] like an IDL array (pass ``fits.getdata(...).T``).
"""

import json
import logging

import numpy as np

from donut import ztools

log = logging.getLogger(__name__)

# LAMBDA is a Python keyword, so the parameter is called ALAMBDA here.
_ALIASES = {"LAMBDA": "ALAMBDA"}

# Parameters init() and fit() cannot do without.
_REQUIRED = ("D", "EPS", "ALAMBDA", "PIXEL", "NGRID", "THRESH", "NZER", "EFOC")


class Donut:
    seeingMin = 0.2
    seeingMax = 6.0

    static = ""  # static aberrations file, '' if none

    def __init__(self):
        self._parkeys = []

    def readpar(self, filename, ext=0):
        """Read the parameters from a JSON file like donut.json."""
        with open(filename) as data_file:
            data = json.load(data_file)

        self.setpar(data["donpar"][ext])
        self.data_struct = data

    def setpar(self, donpar):
        """Set the parameters from a mapping with the keys of donut.json."""
        for key, value in donpar.items():
            key = _ALIASES.get(key.upper(), key.upper())
            setattr(self, key.lower(), value)
            if key not in self._parkeys:
                self._parkeys.append(key)

    def init(self):
        """
        ; Pre-compute the parameters and save them in the COMMOM block
        :return:
        """
        missing = [key for key in _REQUIRED if not hasattr(self, key.lower())]
        if missing:
            raise ValueError(f"Missing donut parameters: {', '.join(missing)}")

        self.ngrid = ngrid = int(self.ngrid)
        self.nzer = int(self.nzer)
        if self.nzer < 6:
            raise ValueError(f"NZER must be at least 6, got {self.nzer}")
        d = self.d
        eps = self.eps
        alambda = self.alambda
        pixel = self.pixel
        self.sflag = 0  # fast seeing blur, set to 1 for slow calc.

        # Find reasonable limits on the grid parameters
        asperpix = 206265.0 * (1e-6 * alambda) / d  # maximum fine-pixel size

        ccdpix = float(pixel)
        k = int(np.floor(np.log10(ccdpix / asperpix) / np.log10(2.0))) + 1
        if k < 0:
            raise ValueError(
                f"PIXEL ({ccdpix} arcsec) is smaller than half of lambda/D "
                f"({asperpix:.4f} arcsec)"
            )
        npixperpix = 2**k
        fovpix = 2 * ngrid // npixperpix  # CCD field size
        asperpix = ccdpix / npixperpix
        size = 206266.0 * (1e-6 * alambda) / asperpix
        Rpix = ngrid / size * d

        log.debug("Rebinning factor: %s", npixperpix)
        log.debug("Grid pixel: %s arcsec", asperpix)
        log.debug("Grid size: %s m", size)
        log.debug("CCD pixel:  %s arcsec", ccdpix)
        log.debug("CCD field:  %s arcsec", fovpix * ccdpix)
        log.debug("CCD format: %s", fovpix)

        r = np.roll(
            np.roll(ztools.dist(2 * ngrid), ngrid, axis=0), ngrid, axis=1
        )  # distance from grid center, pixs
        inside = (r <= Rpix) & (r >= Rpix * eps)

        # x = (findgen(2*ngrid) - ngrid) # replicate(1.,2*ngrid)
        x = np.array([np.arange(2 * ngrid) - ngrid] * (2 * ngrid))
        theta = np.arctan2(x.T, x)
        self.zgrid = np.zeros((2, np.count_nonzero(inside)))
        self.zgrid[0] = r[inside] / Rpix
        self.zgrid[1] = theta[inside]
        self.r = r
        self.inside = inside
        self.fovpix = fovpix
        self.asperpix = asperpix
        self.ccdpix = ccdpix
        self.npixperpix = npixperpix
        self.Rpix = Rpix

    def getimage(self, z):
        """

        :param z: the Zernike vector in microns, starting from Z=2 (tip)
                    z[0] is seeing in arcseconds
        :return:
        """
        # COMMON imagedata, uampl, filter2, seeing

        fact = 2.0 * np.pi / self.alambda

        nzer = len(z)
        phase = np.zeros_like(self.zgrid[0])  # empty array for phase

        for j in range(1, nzer):
            phase += fact * z[j] * ztools.zernike_estim(j + 1, self.zgrid)

        uampl = np.zeros((self.ngrid * 2, self.ngrid * 2), dtype=complex)
        uampl[self.inside] = np.cos(phase) + 1j * np.sin(phase)
        self.uampl = uampl

        self.seeing = z[0]

        # ---------  compute the image ----------------------
        imh = (
            np.abs(
                ztools.shift(
                    np.fft.ifft2(ztools.shift(uampl, self.ngrid, self.ngrid)),
                    self.ngrid,
                    self.ngrid,
                )
            )
            ** 2.0
        )

        if self.sflag > 0:  # exact seeing blur
            filter2 = np.exp(
                -2.0
                * np.pi**2
                * (self.seeing / 2.35 / self.asperpix / 2 / self.ngrid) ** 2
                * self.r**2
            )  # unbinned image
            imh = np.abs(
                np.fft.fft2(
                    ztools.shift(np.fft.fft2(imh), self.ngrid, self.ngrid) * filter2
                )
            )
            impix = ztools.rebin(
                imh, (self.fovpix, self.fovpix)
            )  # rebinning into CCD pixels

        else:
            rr = ztools.shift(
                ztools.dist(self.fovpix), self.fovpix // 2, self.fovpix // 2
            )
            filter2 = np.exp(
                -2.0
                * np.pi**2
                * (self.seeing / 2.35 / self.ccdpix / self.fovpix) ** 2
                * rr**2
            )  # binned image
            impix = ztools.rebin(
                imh, (self.fovpix, self.fovpix)
            )  # rebinning into CCD pixels
            impix = np.abs(
                np.fft.fft2(
                    ztools.shift(np.fft.fft2(impix), self.fovpix // 2, self.fovpix // 2)
                    * filter2
                )
            )  # Seeing blur

        self.filter2 = filter2
        return impix / np.sum(impix)

    def newimage(self, a, jzer):
        """
        a is the amplitude change of aberration (micron), Jzer is the Zernike number
        (1=seeing, 4=focus etc.)

        :param a:
        :param jzer:
        :return:
        """

        # COMMON imagedata, uampl, filter2, seeing

        newampl = np.array(self.uampl, copy=True)

        if jzer > 1:  # Change Zernike coefficient
            newphase = (
                2.0 * np.pi / self.alambda * a * ztools.zernike_estim(jzer, self.zgrid)
            )
            newampl[self.inside] *= np.cos(newphase) + 1j * np.sin(newphase)
            filter = self.filter2
        else:  # new seeing
            newseeing = self.seeing + a
            if self.sflag > 0:
                filter = np.exp(
                    -2.0
                    * np.pi**2
                    * (newseeing / 2.35 / self.asperpix / 2 / self.ngrid) ** 2
                    * self.r**2
                )  # unbinned image
            else:
                rr = ztools.shift(
                    ztools.dist(self.fovpix), self.fovpix // 2, self.fovpix // 2
                )
                filter = np.exp(
                    -2.0
                    * np.pi**2
                    * (newseeing / 2.35 / self.ccdpix / self.fovpix) ** 2
                    * rr**2
                )  # binned image

        # ---------  compute the image ----------------------
        imh = (
            np.abs(
                ztools.shift(
                    np.fft.ifft2(ztools.shift(newampl, self.ngrid, self.ngrid)),
                    self.ngrid,
                    self.ngrid,
                )
            )
            ** 2
        )
        if self.sflag > 0:  # exact seing blur
            imh = np.abs(
                np.fft.fft2(
                    ztools.shift(np.fft.fft2(imh), self.ngrid, self.ngrid) * filter
                )
            )
            impix = ztools.rebin(
                imh, (self.fovpix, self.fovpix)
            )  # rebinning into CCD pixels
        else:
            impix = ztools.rebin(
                imh, (self.fovpix, self.fovpix)
            )  # rebinning into CCD pixels
            impix = np.abs(
                np.fft.fft2(
                    ztools.shift(np.fft.fft2(impix), self.fovpix // 2, self.fovpix // 2)
                    * filter
                )
            )  # Seeing blur

        return impix / np.sum(impix)

    def getmom(self, impix1):  # , impix1, zestim
        """

        :param impix1:
        :return: Vector of Zernike aberrations in microns
        """
        n = self.ngrid // self.npixperpix

        xx = np.array([np.arange(n * 2) - n] * (2 * n))  # replicate(1,2*n)
        yy = xx.T

        thresh = np.max(impix1) * self.thresh
        impix = np.where(impix1 < thresh, 0.0, impix1)

        imh0 = np.sum(impix)
        xc = np.sum(xx * impix) / imh0
        yc = np.sum(yy * impix) / imh0
        mxx = np.sum(impix * (xx - xc) ** 2) / imh0
        myy = np.sum(impix * (yy - yc) ** 2) / imh0
        mxy = np.sum(impix * (xx - xc) * (yy - yc)) / imh0

        scale = self.npixperpix / (self.ngrid / self.Rpix)

        a2 = scale * (xc + 0.5) * np.pi * 0.5
        a3 = scale * (yc + 0.5) * np.pi * 0.5

        a4 = scale * np.sqrt((mxx + myy) * 0.5) / 1.102
        a4 = np.sqrt(max(a4**2 - (0.5 / 2.35) ** 2, 0.0))  # subtract 0.5arcsec seeing
        a5 = scale * mxy * (mxx * myy) ** (-0.25) / 1.45
        a6 = scale * (mxx - myy) * 0.5 * (mxx * myy) ** (-0.25) / 1.45
        zestim = (
            np.array([0.0, a2, a3, a4, a5, a6]) * self.alambda / (2.0 * np.pi)
        )  # estimated Zernike aberrations
        zestim[0] = 0.5

        return zestim

    def displ(self, image):
        """Show an image; plotting is optional (the 'plot' extra)."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            msg = "Donut.displ needs matplotlib: install donut[plot]"
            raise ImportError(msg) from exc

        plt.imshow(image, origin="lower", interpolation="nearest")

    def find(self, impix, zres, nzer):
        """
        Nzer is the highest Zernike number, zres is the  result
        :return: chi2, model image and Zernike vector of the best iteration
        """

        nzer = max(nzer, 6)
        n1 = len(zres)
        nzer1 = max(n1, nzer)
        z0 = np.zeros(nzer1)
        z0[:n1] = zres
        # copies, as in IDL, so that a divergent step can be rolled back
        zres = z0.copy()

        impixnorm = impix / np.sum(impix)
        impixmax = np.max(impix)

        xi = np.zeros(nzer)
        for j in range(1, nzer):
            # 0.5/n amplitudes, n being the radial order (IDL integer division)
            n_radial = int(np.sqrt(8 * (j + 1) - 6) - 1) // 2
            xi[j] = self.alambda / (2.0 * np.pi) * 0.5 / n_radial
        xi[0] = 0.1
        indonut = impixnorm > impixmax * self.thresh
        im = impixnorm[indonut]
        n = len(im)
        chi2old = n**2
        chi2norm = np.sum(im**2)

        ncycle = 20
        thresh0 = 0.01  # initial SVD threshold
        thresh = thresh0  # SVD inversion threshold, initial
        lbda = 1.0  # for L-M method

        invmat = np.zeros((nzer, n))
        best = None
        for k in range(ncycle):
            model = self.getimage(z0)
            im0 = model[indonut]
            chi2 = np.sqrt(np.sum((im0 - im) ** 2.0) / chi2norm)
            log.debug("Cycle: %4i   RMS=  %.4f %%", k + 1, chi2 * 100)
            if best is None or chi2 < best[0]:
                best = (chi2, model, z0.copy())

            thresh = thresh * 0.5

            if np.abs(chi2 - chi2old) < 1e-4:
                break
            elif chi2 < 1e-4:
                break
            # do not degrade aberrations
            elif chi2 < chi2old:
                zres = z0.copy()
                lbda = lbda * 0.1
                if (chi2 >= chi2old * 0.99) and (k > 3):
                    break
                chi2old = chi2
            else:
                z0 = zres.copy()
                thresh = thresh0
                lbda = lbda * 10.0
                log.debug("Divergence... Now LM parameter = %.2e", lbda)

            if k % 2 == 0:
                imat = np.zeros((n, nzer))
                for j in range(nzer):
                    nimg = self.newimage(xi[j], j + 1)
                    imat[:, j] = (nimg[indonut] - im0) / xi[j]
                tmat = imat.T @ imat
                tmp = ztools.svd_invert(tmat, thresh)
                invmat = tmp @ imat.T

            dif = im - im0
            dz = invmat @ dif
            z0[:nzer] += 0.7 * dz

            z0[0] = min(max(z0[0], self.seeingMin), self.seeingMax)

        # the lowest-RMS iteration, which is IDL's last accepted zres
        return best

    # -------------------------------------------------------

    def fit(self, impix):
        """
        preliminary and final fitting
        :param impix: image from extract(), indexed [y, x]
        :return: chi2, model image and Zernike vector (z[0] is the seeing)
        """

        self.zres = self.getmom(impix)

        nzer = self.nzer
        z0 = self.readz()

        z0[0:6] = self.zres
        if self.efoc < 0:
            z0[3:6] *= -1
        self.zres = z0

        chi2, immod, zernik = self.find(impix, self.zres, nzer)
        self.zres = zernik
        return chi2, immod, zernik

    def writepar(self, filename):
        """
        Write parameters into a file
        :param filename:
        :return:
        """

        donpar = {key: getattr(self, key.lower()) for key in self._parkeys}
        with open(filename, "w") as fp:
            json.dump({"donpar": [donpar]}, fp, indent=2, default=lambda v: v.item())

        log.info("Parameters are saved in %s", filename)

    def savez(self, z, filename):
        """
        ; Save Zernike vector in ASCII file
        :param z:
        :param filename:
        :return:
        """

        np.savetxt(filename, fmt="%8.3f", X=z)
        log.info("Zernike vector is saved in %s", filename)

    def readz(self):
        if self.static != "":
            # first column; the IDL savez also writes the term number
            return np.loadtxt(self.static, usecols=0, ndmin=1)
        else:
            return np.zeros(self.nzer)

    def saveres(self, resfile, z, chi2, imfile):
        with open(resfile, "a") as fp:
            fmt_str = "%20s %6i %6i %10.3e %8.4f" + len(z) * " %8.3f" + "\n"
            tuple_res = (imfile, self.xc, self.yc, self.flux, chi2) + tuple(z)
            fp.write(fmt_str % tuple_res)

        log.info("Results are saved!")

    def extract(self, img):
        """
        Cut out the donut around (XC, YC) and normalize it to a total of 1.
        :param img: image indexed [x, y], i.e. ``fits.getdata(...).T``
        :return: fovpix x fovpix image indexed [x, y], or -1 if it is cut
                 by the image border
        """

        xc = int(self.xc)
        yc = int(self.yc)
        nccd = self.fovpix

        ix1 = max(xc - nccd, 0)
        ix2 = min(xc + nccd, img.shape[0] - 1)
        iy1 = max(yc - nccd, 0)
        iy2 = min(yc + nccd, img.shape[1] - 1)

        # cut out the required part, in float as IDL does
        img1 = np.array(img[ix1:ix2, iy1:iy2], dtype=float)

        img1 = img1 - np.min(img1)  # subtract background
        itot = np.sum(img1)

        # find the center-of-gravity
        nx = img1.shape[0]
        ny = img1.shape[1]
        # xx = (findgen(nx)-nx/2)#replicate(1,ny)
        xx = np.array([np.arange(nx) - nx // 2] * ny).T

        ix = np.sum(img1 * xx) / itot + 2

        # yy = replicate(1,nx) # (findgen(ny)-ny/2)
        yy = np.array([np.arange(ny) - ny // 2] * nx)

        iy = np.sum(img1 * yy) / itot + 2

        ix = int(np.floor(ix)) + nx // 2
        iy = int(np.floor(iy)) + ny // 2

        ix1 = max(ix - nccd // 2, 0)
        ix2 = min(ix1 + nccd, nx)

        iy1 = max(iy - nccd // 2, 0)
        iy2 = min(iy1 + nccd, ny)

        # IDL slices include their end, so its "< nccd-1" is "< nccd" here
        if (ix2 - ix1 < nccd) or (iy2 - iy1 < nccd):
            log.debug("Image is cut on one side!")
            return -1

        impix = img1[ix1:ix2, iy1:iy2]

        # 10% quantile of pixel distribution
        backgr = np.sort(impix, axis=None)[int(0.1 * self.fovpix**2)]

        impix = impix - backgr
        self.flux = np.sum(impix)
        log.debug("Total flux, ADU: %f", self.flux)
        impix = impix / self.flux
        self.sigpix = (
            np.clip(impix, 0.0, None) * self.flux * self.eadu + self.ron**2
        )  # variance in each pixel

        return impix
