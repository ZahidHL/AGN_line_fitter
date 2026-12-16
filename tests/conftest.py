"""Espectro sintético de un AGN tipo 1 (Hα + Hβ) para los tests."""
import numpy as np
import pytest
from astropy.io import fits

from agnfit.catalogo import LINEAS, R_NII, R_OIII
from agnfit.componentes import perfil_gauss
from agnfit.espectro import Espectro

Z = 0.05
VERDAD = dict(
    fwhm_n=350.0,          # km/s, delgadas
    fwhm_b=4000.0,         # km/s, ancha (Hα y Hβ)
    F_b_ha=400.0,          # flujo de Hα ancha (unidades del espectro × Å)
    r_b=3.5,               # Hα/Hβ de la ancha
    f_hb_n=15.0,
    r_n=3.0,               # Hα/Hβ de las delgadas
    f_oiii=60.0,
    f_nii=30.0,
    continuo=2.0,
)
SIGMA = 0.12


def _rest_model(lam, v=VERDAD):
    L = LINEAS["vacio"]
    y = np.full_like(lam, v["continuo"])
    y += perfil_gauss(lam, L["hb"], v["f_hb_n"], v["fwhm_n"])
    y += perfil_gauss(lam, L["ha"], v["f_hb_n"] * v["r_n"], v["fwhm_n"])
    y += perfil_gauss(lam, L["oiii5007"], v["f_oiii"], v["fwhm_n"])
    y += perfil_gauss(lam, L["oiii4959"], v["f_oiii"] / R_OIII, v["fwhm_n"])
    y += perfil_gauss(lam, L["nii6584"], v["f_nii"], v["fwhm_n"])
    y += perfil_gauss(lam, L["nii6548"], v["f_nii"] / R_NII, v["fwhm_n"])
    y += perfil_gauss(lam, L["ha"], v["F_b_ha"], v["fwhm_b"])
    y += perfil_gauss(lam, L["hb"], v["F_b_ha"] / v["r_b"], v["fwhm_b"])
    return y


def _espectro_observado(seed=3):
    rng = np.random.default_rng(seed)
    n = int(np.log(7400.0 / 4300.0) / 2.3e-4)          # paso de MaNGA: dlog10(λ) = 1e-4
    lam_rest = 4300.0 * np.exp(2.3e-4 * np.arange(n))
    y_rest = _rest_model(lam_rest) + rng.normal(0.0, SIGMA, n)
    # el pipeline multiplica por (1+z) al pasar a reposo: se parte de f_obs = f_rest / (1+z)
    return lam_rest * (1 + Z), y_rest / (1 + Z), np.full(n, SIGMA / (1 + Z))


@pytest.fixture(scope="session")
def espectro_reposo():
    """Espectro ya en reposo, completo (err, máscara, resolución), listo para ajustar."""
    lam_obs, f_obs, err_obs = _espectro_observado()
    lam = lam_obs / (1 + Z)
    esp = Espectro(lam=lam, flux=f_obs * (1 + Z), err=err_obs * (1 + Z),
                   mask=np.ones(len(lam), bool), z=Z, en_reposo=True, id="sintetico")
    esp.fwhm_inst_kms = np.full(len(lam), 141.3)
    return esp


@pytest.fixture()
def fits_1d(tmp_path):
    """Archivo *_int.fits sintético con el nombre PLATE-IFU de un objeto ficticio."""
    lam_obs, f_obs, err_obs = _espectro_observado()
    cols = [fits.Column(name="WAVE", format="D", array=lam_obs),
            fits.Column(name="FLUX_MEAN", format="D", array=f_obs),
            fits.Column(name="ERR", format="D", array=err_obs)]
    ruta = tmp_path / "9999-1234_int.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(ruta)
    return ruta
