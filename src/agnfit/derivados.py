"""derivados.py — Magnitudes físicas: FWHM, luminosidades, masa del BH, Eddington, etc."""
from __future__ import annotations

import numpy as np

from .catalogo import LINEA_ANCHA
from .espectro import C_KMS
from .ajuste import propagar

# np.trapz se renombró a np.trapezoid en NumPy 2.0
_trapecio = getattr(np, "trapezoid", None) or np.trapz


MPC_CM = 3.0856775814913673e24


def distancia_luminosidad(z, H0=70.0):
    """D_L en Mpc con la expresión de Sulentic et al. (2006) (ec. 1.4 de la tesis)."""
    dc = (C_KMS / H0) * (1.5 * (1 - np.exp(-z / 6.107)) + 0.996 * (1 - np.exp(-z / 1.266)))
    return dc * (1.0 + z)


def fwhm_compuesto(m, v, r, n=6000, ancho=0.06):
    """FWHM [km/s] del perfil compuesto de las componentes anchas de la región r."""
    lam0 = m.L[LINEA_ANCHA[r]]
    lam = np.linspace(lam0 * (1 - ancho), lam0 * (1 + ancho), n)
    y = np.sum(m.perfil_anchas(v, r, lam), axis=0)
    idx = np.where(y >= y.max() / 2.0)[0]
    i0, i1 = idx[0], idx[-1]
    if i0 == 0 or i1 == n - 1:
        return np.nan
    vel = C_KMS * (lam / lam0 - 1.0)
    h = y.max() / 2.0
    vl = vel[i0 - 1] + (h - y[i0 - 1]) * (vel[i0] - vel[i0 - 1]) / (y[i0] - y[i0 - 1])
    vr = vel[i1] + (h - y[i1]) * (vel[i1 + 1] - vel[i1]) / (y[i1 + 1] - y[i1])
    return float(vr - vl)


def corregir_instrumental(fwhm_obs, fwhm_inst):
    return float(np.sqrt(max(fwhm_obs ** 2 - fwhm_inst ** 2, 0.0)))


def fwhm_hb_desde_ha(fwhm_ha, a=1.16e3, b=0.99):
    return a * (fwhm_ha / 1e3) ** b


def log_masa_vp06(fwhm_hb, lamL5100, a=6.91, exp_L=0.50):
    return a + np.log10((fwhm_hb / 1e3) ** 2 * (lamL5100 / 1e44) ** exp_L)


def log_masa_gh05(fwhm_ha, L_ha):
    return np.log10(2.0e6 * (fwhm_ha / 1e3) ** 2.06 * (L_ha / 1e42) ** 0.55)


def correccion_bolometrica_oiii(logL):
    """C([OIII]) por intervalos de log L[OIII] (Lamastra et al. 2009). (*) verificar."""
    if logL < 40:
        return 87.0
    if logL < 41:
        return 142.0
    if logL < 42:
        return 454.0
    return 2000.0


def calcular_derivados(m, v, z, cfg, hb_ancha_visible=True):
    """Devuelve un dict de magnitudes derivadas para el conjunto de valores v."""
    H0 = cfg.get("H0", 70.0)
    unidad = cfg.get("unidad_flujo", 1e-17)   # erg/s/cm²/Å por unidad de flujo del espectro
    exp_L = cfg.get("exp_L_vp06", 0.50)
    Ledd_coef = cfg.get("coef_ledd", 1.5e38)
    DL = distancia_luminosidad(z, H0) * MPC_CM
    f4pi = 4.0 * np.pi * DL ** 2 * m.escala * unidad  # flujo escalado -> luminosidad
    out = {"z": z, "DL_Mpc": DL / MPC_CM, "escala": m.escala}

    def fwhm_real(r):
        lam0 = m.L[LINEA_ANCHA[r]]
        obs = fwhm_compuesto(m, v, r)
        inst = float(np.interp(lam0, m.reg[r].lam, m.reg[r].fwhm_inst))
        return obs, (corregir_instrumental(obs, inst) if np.isfinite(obs) else np.nan)

    if "ha" in m.regs_anchas:
        out["fwhm_ha_b_obs"], out["fwhm_ha_b"] = fwhm_real("ha")
        out["flux_ha_b"] = v["F_b_ha"] * m.escala * unidad
        out["L_ha_b"] = v["F_b_ha"] * f4pi
    if "ha" in m.activas:
        if "f_ha_n" in v:
            out["flux_ha_n"] = v["f_ha_n"] * m.escala * unidad
        if "f_nii" in v:
            out["flux_nii6584"] = v["f_nii"] * m.escala * unidad
        if "f_oi" in v:
            out["flux_oi6300"] = v["f_oi"] * m.escala * unidad
    if "hb" in m.regs_anchas:
        out["flux_hb_b"] = v["F_b_hb"] * m.escala * unidad
        if hb_ancha_visible:
            out["fwhm_hb_b_obs"], out["fwhm_hb_b"] = fwhm_real("hb")
    if "hb" in m.activas:
        if "f_hb_n" in v:
            out["flux_hb_n"] = v["f_hb_n"] * m.escala * unidad
        if "f_oiii" in v:
            ftot = v["f_oiii"] + (v.get("f_oiii_w", 0.0) if m.n_del == 2 else 0.0)
            out["flux_oiii5007"] = ftot * m.escala * unidad
            out["log_L_oiii"] = float(np.log10(max(ftot * f4pi, 1e-300)))
        lam5100 = 5100.0 * (m.reg["hb"].lam.min() <= 5100.0 <= m.reg["hb"].lam.max())
        if lam5100:
            f5100 = float(m.continuo(v, "hb", np.array([5100.0]))[0])
            out["lambdaL5100"] = 5100.0 * f5100 * f4pi
    if "f_ha_n" in v and "f_hb_n" in v and v["f_hb_n"] > 0:
        out["ratio_ha_hb_n"] = v["f_ha_n"] / v["f_hb_n"]
    for r in m.activas:
        k = m.K("fwhm_n", r)
        if k in v:
            lam0 = m.L["oiii5007"] if r == "hb" else m.L["nii6584"]
            inst = float(np.interp(lam0, m.reg[r].lam, m.reg[r].fwhm_inst))
            out[f"fwhm_n_{r}"] = corregir_instrumental(v[k], inst)
    if m.feii is not None:
        lam = np.linspace(4434.0, 4684.0, 400)
        if "hb" in m.regs_feii:
            fe = v["feii_amp_hb"] * m.feii.evaluar(lam, v["feii_fwhm"], v["feii_dv"])
            out["flux_feii_4570"] = float(_trapecio(fe, lam)) * m.escala * unidad

    # --- masas
    fh = out.get("fwhm_ha_b", np.nan)
    if "lambdaL5100" in out and out["lambdaL5100"] > 0:
        if hb_ancha_visible and np.isfinite(out.get("fwhm_hb_b", np.nan)):
            fhb, origen = out["fwhm_hb_b"], "Hβ_medida"
        elif np.isfinite(fh):
            fhb, origen = fwhm_hb_desde_ha(fh), "Hβ_desde_Hα(relación)"
        else:
            fhb, origen = np.nan, None
        if origen:
            out["fwhm_hb_usado"], out["origen_fwhm_hb"] = fhb, origen
            out["logM_VP06"] = float(log_masa_vp06(fhb, out["lambdaL5100"], exp_L=exp_L))
    if "L_ha_b" in out and np.isfinite(fh) and out["L_ha_b"] > 0:
        out["logM_GH05"] = float(log_masa_gh05(fh, out["L_ha_b"]))
    if "log_L_oiii" in out:
        out["log_Lbol"] = out["log_L_oiii"] + np.log10(correccion_bolometrica_oiii(out["log_L_oiii"]))
        for k in ("VP06", "GH05"):
            if f"logM_{k}" in out:
                out[f"logREdd_{k}"] = out["log_Lbol"] - np.log10(Ledd_coef * 10 ** out[f"logM_{k}"])
    return out


def derivar(m, res, z, cfg, n_mc=200, snr_hb=3.0):
    """Derivados con errores (muestreo de la covarianza). Decide si la Hβ ancha es utilizable."""
    visible = True
    if "hb" not in m.regs_anchas:
        visible = False      # no se modeló Hβ ancha (LINEAS_ANCHAS): la masa usa el FWHM deducido de Hα
    else:
        val, sig = propagar(m, res, lambda v: v["F_b_hb"], n=100)
        visible = bool(np.isfinite(sig) and sig > 0 and val / sig >= snr_hb)
        if "ha" in m.regs_anchas and res.valores.get("r_b", 0) >= 0.98 * m.P["ratio_anchas"][1]:
            visible = False  # r_b pegado al máximo: Hβ ancha prácticamente ausente
    base, err = propagar(m, res, lambda v: calcular_derivados(m, v, z, cfg, visible), n=n_mc)
    base["hb_ancha_visible"] = visible
    return base, err
