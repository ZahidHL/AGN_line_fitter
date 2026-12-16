import numpy as np

from agnfit.componentes import perfil_gauss, perfil_lorentz
from agnfit.espectro import C_KMS

_trapz = getattr(np, "trapezoid", None) or np.trapz


def _fwhm_kms(lam, y, lam0):
    mitad = y.max() / 2
    idx = np.where(y >= mitad)[0]
    return C_KMS * (lam[idx[-1]] - lam[idx[0]]) / lam0


def test_gauss_area_y_fwhm():
    lam0, flujo, fwhm = 6564.61, 10.0, 2000.0
    lam = np.linspace(lam0 - 80, lam0 + 80, 40001)
    y = perfil_gauss(lam, lam0, flujo, fwhm)
    np.testing.assert_allclose(_trapz(y, lam), flujo, rtol=1e-4)
    np.testing.assert_allclose(_fwhm_kms(lam, y, lam0), fwhm, rtol=2e-3)


def test_lorentz_area_y_fwhm():
    lam0, flujo, fwhm = 4862.683, 5.0, 1500.0
    # las alas decaen como 1/x²: truncar a ±1500 Å pierde ≈ 2·HWHM/(π·1500) ≈ 0.5 % del área
    lam = np.linspace(lam0 - 1500, lam0 + 1500, 600001)
    y = perfil_lorentz(lam, lam0, flujo, fwhm)
    np.testing.assert_allclose(_trapz(y, lam), flujo, rtol=1e-2)
    np.testing.assert_allclose(_fwhm_kms(lam, y, lam0), fwhm, rtol=2e-3)


def test_desplazamiento_en_velocidad():
    lam0, dv = 5008.240, 300.0
    lam = np.linspace(lam0 - 30, lam0 + 30, 60001)
    y = perfil_gauss(lam, lam0, 1.0, 400.0, dv=dv)
    pico = lam[np.argmax(y)]
    np.testing.assert_allclose(C_KMS * (pico / lam0 - 1), dv, rtol=2e-3)
