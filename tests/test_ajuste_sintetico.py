"""Recuperar los parámetros de un espectro sintético conocido."""
import numpy as np

from agnfit.ajuste import ajustar_con_plantilla
from agnfit.catalogo import plantilla
from agnfit.derivados import derivar
from agnfit.pipeline import CFG_DEFECTO

from conftest import VERDAD

CFG = {**CFG_DEFECTO, "n_inicios": 2, "n_mc": 20}


def test_recupera_parametros(espectro_reposo):
    m, res, cal = ajustar_con_plantilla(espectro_reposo, plantilla("comun"), CFG)
    v = res.valores
    esc = m.escala

    assert res.chi2red < 1.5
    np.testing.assert_allclose(v["fwhm_b0"], VERDAD["fwhm_b"], rtol=0.08)
    np.testing.assert_allclose(v["fwhm_n"], VERDAD["fwhm_n"], rtol=0.15)
    np.testing.assert_allclose(v["F_b_ha"] * esc, VERDAD["F_b_ha"], rtol=0.10)
    np.testing.assert_allclose(v["r_b"], VERDAD["r_b"], rtol=0.25)
    np.testing.assert_allclose(v["f_oiii"] * esc, VERDAD["f_oiii"], rtol=0.10)
    np.testing.assert_allclose(v["f_nii"] * esc, VERDAD["f_nii"], rtol=0.15)
    assert abs(v["dv_n"]) < 50          # z correcto -> delgadas en reposo


def test_derivados_masa(espectro_reposo):
    m, res, _ = ajustar_con_plantilla(espectro_reposo, plantilla("comun"), CFG)
    der, err = derivar(m, res, espectro_reposo.z, CFG, n_mc=20)
    # la FWHM de Hα ancha (corregida por resolución) debe ser cercana a la verdadera
    np.testing.assert_allclose(der["fwhm_ha_b"], VERDAD["fwhm_b"], rtol=0.10)
    assert 5.0 < der["logM_GH05"] < 10.0
    assert der["DL_Mpc"] > 200          # z = 0.05 -> D_L ~ 230 Mpc
    assert "log_Lbol" in der


def test_ajuste_manual_fijar_y_limites(espectro_reposo):
    ov = dict(fijar={"dv_n": 0.0}, limites={"fwhm_b0": (3000, 5000)})
    m, res, cal = ajustar_con_plantilla(espectro_reposo, plantilla("comun"), CFG, ov=ov)
    assert res.valores["dv_n"] == 0.0
    assert 3000 <= res.valores["fwhm_b0"] <= 5000
    assert any("dv_n" in n for n in cal["notas_manuales"])
