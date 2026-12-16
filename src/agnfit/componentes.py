"""componentes.py — Perfiles de línea (gauss, lorentz), ley de potencia y plantilla de FeII."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .espectro import C_KMS, FWHM_SIGMA


def perfil_gauss(lam, lam0, flujo, fwhm, dv=0.0):
    """Gaussiana de área = `flujo`, FWHM en km/s, desplazada dv km/s de lam0."""
    lc = lam0 * (1.0 + dv / C_KMS)
    sig = lc * fwhm / (C_KMS * FWHM_SIGMA)
    return flujo / (sig * np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * ((lam - lc) / sig) ** 2)


def perfil_lorentz(lam, lam0, flujo, fwhm, dv=0.0):
    """Lorentziana de área = `flujo`, FWHM en km/s."""
    lc = lam0 * (1.0 + dv / C_KMS)
    hwhm = lc * fwhm / (2.0 * C_KMS)
    return flujo * hwhm / (np.pi * ((lam - lc) ** 2 + hwhm ** 2))


PERFILES = {"gauss": perfil_gauss, "lorentz": perfil_lorentz}


def ley_potencia(lam, c0, alpha, lam_ref):
    return c0 * (lam / lam_ref) ** alpha


class PlantillaFeII:
    """Plantilla empírica de FeII (p. ej. Boroson & Green 1992), aportada por el usuario.

    Se normaliza a pico 1; se ensancha con una gaussiana (FWHM libre) y se desplaza en
    velocidad. Debe darse en el marco en reposo, con su FWHM intrínseco (`fwhm_plantilla_kms`).
    """

    PASO_KMS = 30.0

    def __init__(self, lam, flux, fwhm_plantilla_kms=900.0):
        o = np.argsort(lam)
        lam, flux = np.asarray(lam, float)[o], np.asarray(flux, float)[o]
        dln = self.PASO_KMS / C_KMS
        n = int(np.ceil(np.log(lam[-1] / lam[0]) / dln)) + 1
        self.lnl = np.log(lam[0]) + dln * np.arange(n)
        f = np.interp(np.exp(self.lnl), lam, flux)
        self.f = f / np.max(np.abs(f))
        self.lam_min, self.lam_max = float(lam[0]), float(lam[-1])
        self.fwhm_t = float(fwhm_plantilla_kms)

    @classmethod
    def desde_archivo(cls, ruta, fwhm_plantilla_kms=900.0):
        d = np.loadtxt(ruta, usecols=(0, 1))
        return cls(d[:, 0], d[:, 1], fwhm_plantilla_kms)

    def cobertura(self, lam):
        return float(np.mean((lam >= self.lam_min) & (lam <= self.lam_max)))

    def evaluar(self, lam, fwhm, dv=0.0):
        extra = np.sqrt(max(fwhm ** 2 - self.fwhm_t ** 2, 0.0)) / FWHM_SIGMA
        s = extra / self.PASO_KMS
        g = gaussian_filter1d(self.f, s, mode="constant") if s > 0.05 else self.f
        x = np.log(lam) - np.log1p(dv / C_KMS)
        return np.interp(x, self.lnl, g, left=0.0, right=0.0)
