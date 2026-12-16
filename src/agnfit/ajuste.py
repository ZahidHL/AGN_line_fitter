"""ajuste.py — Iniciales, optimizador (least_squares), calidad del ajuste, ajustes manuales
y la estrategia automática de plantillas."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .catalogo import (REGION_DE_LINEA, ENTRADAS, plantilla, SECUENCIA_AUTO)
from .espectro import C_KMS, FWHM_SIGMA
from .io_fits import estimar_ruido
from .modelo import Modelo
from .preproceso import recortar


# --------------------------------------------------------------------------- #
# Valores iniciales (a partir de los datos)
# --------------------------------------------------------------------------- #
def _pico(reg, lam0, c0, ancho=8.0):
    s = (np.abs(reg.lam - lam0) < ancho) & reg.mask
    return max(float(np.max(reg.flux[s]) - c0), 1e-3) if s.any() else 1e-3


def poner_iniciales(m: Modelo) -> None:
    g, P = m.g, m.P
    c0s, picos = {}, {}
    for r in m.activas:
        reg = m.reg[r]
        c0s[r] = float(np.percentile(reg.flux[reg.mask], 20))
        g.poner(f"c0_{r}", c0s[r])
        if f"alpha_{r}" in g.p:          # solo existe con continuo='potencia'
            g.poner(f"alpha_{r}", 0.0)
    sig350 = lambda lam0: lam0 * 350.0 / (C_KMS * FWHM_SIGMA)
    for l in m.lineas:
        r = REGION_DE_LINEA[l]
        reg = m.reg[r]
        por_param = {}                       # parámetro de flujo -> líneas que lo usan
        for key, p1, p2, fac in ENTRADAS[l]:
            por_param.setdefault((p1, p2), []).append((key, fac))
        for (p1, p2), lineas in por_param.items():
            # se estima con la línea que tenga datos (la de factor 1 si está cubierta)
            def cubierta(k):
                return bool(np.any((np.abs(reg.lam - m.L[k]) < 8.0) & reg.mask))
            key, fac = sorted(lineas, key=lambda kf: (not cubierta(kf[0]), kf[1] != 1.0))[0]
            f0 = (_pico(reg, m.L[key], c0s[r]) * sig350(m.L[key]) * np.sqrt(2 * np.pi)) / fac
            g.poner(p1, f0)
            if p2 is not None:
                g.poner(p2, 0.3 * f0)
    for r in m.regs_anchas:  # anchas: ~30% del pico de la línea, con σ de la 1ª componente
        lam0 = m.L["ha" if r == "ha" else "hb"]
        sig_b = lam0 * P["fwhm_anchas_ini"][0] / (C_KMS * FWHM_SIGMA)
        f_b = 0.3 * _pico(m.reg[r], lam0, c0s[r], ancho=15.0) * sig_b * np.sqrt(2 * np.pi)
        if r == "ha" or (r == "hb" and m.regs_anchas == ["hb"]):
            g.poner(f"F_b_{r}", f_b)
    if "r_n" in g.p:
        g.poner("r_n", P["ratio_delgadas_ini"])
    if m.feii is not None:
        for r in m.regs_feii:
            g.poner(f"feii_amp_{r}", 0.05 * max(c0s[r], 0.1))


# --------------------------------------------------------------------------- #
# Optimizador
# --------------------------------------------------------------------------- #
@dataclass
class Resultado:
    plantilla: str
    x: np.ndarray
    valores: dict
    errores: dict
    cov: np.ndarray | None
    chi2: float
    dof: int
    chi2red: float
    bic: float
    n_pts: int
    exito: bool
    mensaje: str


def _perturbar(x0, lo, hi, rng, frac=0.3):
    x = x0 * (1.0 + frac * rng.standard_normal(len(x0)))
    cero = np.abs(x0) < 1e-12
    x[cero] = lo[cero] + rng.uniform(0, 0.05, cero.sum()) * (hi[cero] - lo[cero])
    return np.clip(x, lo, hi)


def ajustar(m: Modelo, n_inicios: int = 3, semilla: int = 0, max_nfev: int = 3000) -> Resultado:
    g = m.g
    x0, (lo, hi) = g.vector_inicial(), g.limites()
    rng = np.random.default_rng(semilla)
    mejor = None
    for i in range(max(1, n_inicios)):
        xi = x0 if i == 0 else _perturbar(x0, lo, hi, rng)
        try:
            res = least_squares(m.residuales, xi, bounds=(lo, hi), x_scale="jac",
                                max_nfev=max_nfev, xtol=1e-10, ftol=1e-10)
        except Exception as e:  # noqa: BLE001
            continue
        if mejor is None or res.cost < mejor.cost:
            mejor = res
    if mejor is None:
        raise RuntimeError("Ningún inicio convergió.")
    n_pts, k = len(mejor.fun), len(x0)
    chi2 = 2.0 * mejor.cost
    dof = max(n_pts - k, 1)
    chi2red = chi2 / dof
    J = mejor.jac
    try:
        cov = np.linalg.pinv(J.T @ J) * max(chi2red, 1.0)  # escalada si χ²_red > 1 (conservador)
        sig = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        cov, sig = None, np.full(k, np.nan)
    errores = dict(zip(g.libres(), sig))
    return Resultado(m.P["nombre"], mejor.x, g.valores(mejor.x), errores, cov, chi2, dof,
                     chi2red, chi2 + k * np.log(n_pts), n_pts, bool(mejor.success), mejor.message)


def propagar(m: Modelo, res: Resultado, fn, n: int = 200, semilla: int = 1):
    """Valor central y σ de fn(valores) por muestreo de la covarianza. fn puede devolver
    un escalar o un dict de escalares."""
    base = fn(res.valores)
    if res.cov is None:
        return base, ({k: np.nan for k in base} if isinstance(base, dict) else np.nan)
    rng = np.random.default_rng(semilla)
    lo, hi = m.g.limites()
    draws = rng.multivariate_normal(res.x, res.cov, size=n, check_valid="ignore")
    out = []
    for d in draws:
        try:
            out.append(fn(m.g.valores(np.clip(d, lo, hi))))
        except Exception:  # noqa: BLE001
            pass
    if not out:
        return base, ({k: np.nan for k in base} if isinstance(base, dict) else np.nan)
    if isinstance(base, dict):
        def _std(k):
            try:
                a = np.array([float(o.get(k, np.nan)) for o in out])
                return float(np.std(a[np.isfinite(a)])) if np.isfinite(a).sum() > 1 else np.nan
            except (TypeError, ValueError):
                return np.nan  # magnitudes no numéricas (etiquetas)
        return base, {k: _std(k) for k in base}
    a = np.array(out, float)
    return base, (float(np.std(a[np.isfinite(a)])) if np.isfinite(a).sum() > 1 else np.nan)


# --------------------------------------------------------------------------- #
# Calidad
# --------------------------------------------------------------------------- #
AMPLITUDES = ("f_", "F_b", "c0_", "feii_amp")   # parámetros en unidades de flujo
CRITICOS = ("fwhm_n", "dv_n", "fwhm_b", "dv_b", "dfwhm_n2", "dv_n2")
FORMA = ("fwhm", "dv", "dfwhm", "r_", "w_b", "alpha", "a1_", "a2_", "a3_", "feii_fwhm", "feii_dv")


def pegado_a_limite(n, xi, a, b):
    """Mensaje si el parámetro libre `n` está pegado a una cota (o None).
    Formas: a menos del 1% del rango de una cota. Amplitudes: solo si valen ~0."""
    if n.startswith(FORMA):
        if (xi - a) < 0.01 * (b - a) or (b - xi) < 0.01 * (b - a):
            lado = "inferior" if (xi - a) < (b - xi) else "superior"
            return f"{n} pegado al límite {lado} ({xi:.4g}; cotas {a:.4g}–{b:.4g})"
    elif n.startswith(("f_", "F_b", "feii_amp")) and xi <= 1e-6:
        return f"{n} ≈ 0: componente no requerida por los datos"
    return None


def autocorrelacion_residuales(m: Modelo, res: Resultado) -> dict:
    """Autocorrelación de lag 1 de los residuales/σ por región (≈0 si el ajuste es bueno).
    Detecta estructura que el χ² solo no ve (p. ej. falta una componente ancha)."""
    out = {}
    for r in m.activas:
        reg = m.reg[r]
        z = ((reg.flux - m.evaluar_region(res.valores, r)["total"]) / reg.err)[reg.mask]
        out[r] = float(np.corrcoef(z[:-1], z[1:])[0, 1]) if len(z) > 10 else 0.0
    return out


def evaluar_calidad(m: Modelo, res: Resultado, umbral_chi2red: float = 2.0,
                    snr_min_ancha: float = 3.0, umbral_autocorr: float = 0.25) -> dict:
    avisos, criticos = [], []
    if res.chi2red > umbral_chi2red:
        avisos.append(f"chi2red={res.chi2red:.2f} > {umbral_chi2red}")
    lo, hi = m.g.limites()
    for n, xi, a, b in zip(m.g.libres(), res.x, lo, hi):
        msg = pegado_a_limite(n, xi, a, b)
        if msg:
            (criticos if n.startswith(CRITICOS) else avisos).append(msg)
    for r in m.regs_anchas:  # significancia de cada línea ancha
        key = f"F_b_{r}"
        val, sig = propagar(m, res, lambda v, key=key: v[key], n=100)
        if np.isfinite(sig) and sig > 0 and val / sig < snr_min_ancha:
            avisos.append(f"ancha de {'Hα' if r == 'ha' else 'Hβ'} poco significativa "
                          f"(F/σ={val / sig:.1f})")
    cap = m.P.get("fwhm_n2_max")
    if m.n_del == 2 and cap:                    # la 2ª delgada no debe absorber emisión de ancho intermedio
        for r in m.activas:
            nom = m.K("fwhm_n2", r)
            if nom in res.valores and res.valores[nom] >= 0.98 * cap:
                msg = (f"2ª componente delgada en el tope de ancho ({res.valores[nom]:.0f} km/s; tope {cap:.0f}): "
                       "probablemente hay emisión de ancho intermedio que pide una componente ancha")
                if msg not in criticos:
                    criticos.append(msg)
    if abs(res.valores.get("dv_n", 0.0)) > 100:
        avisos.append(f"centroide de las delgadas desplazado {res.valores['dv_n']:.0f} km/s: "
                      "¿z mal introducido?")
    z3 = np.mean(np.abs(m.residuales(res.x)) > 3)
    if z3 > 0.05:
        avisos.append(f"{100 * z3:.1f}% de los píxeles con |residual|>3σ")
    # ¿el error de entrada es realista? Se compara el ruido pixel a pixel del propio espectro
    # (segunda diferencia, que no depende del modelo) con el error que se usa en chi2.
    razon = {}
    for r in m.activas:
        R = m.reg[r]
        sig_in = float(np.median(R.err[R.mask])) if R.mask.any() else 0.0
        sig_emp = float(estimar_ruido(R.flux[R.mask])) if R.mask.sum() > 10 else float("nan")
        if sig_in > 0 and np.isfinite(sig_emp):
            razon[r] = sig_emp / sig_in
    if razon:
        rr = float(np.median(list(razon.values())))
        det = ", ".join(f"{'Hα' if k == 'ha' else 'Hβ'}={v:.1f}" for k, v in razon.items())
        if rr > 1.5:
            avisos.append(f"error de entrada parece subestimado: el ruido pixel a pixel del espectro es ≈{rr:.1f} "
                          f"veces el error ({det}); con el error corregido el chi2red sería ≈{res.chi2red / rr ** 2:.1f}")
        elif rr < 0.6:
            avisos.append(f"error de entrada parece sobreestimado: el ruido pixel a pixel del espectro es ≈{rr:.2f} "
                          f"veces el error ({det}); el chi2red está subestimado")
    if not res.exito:
        avisos.append("el optimizador no reporta convergencia")
    r1 = autocorrelacion_residuales(m, res)
    estructura = max(r1.values()) > umbral_autocorr
    if estructura:
        avisos.append("residuales con estructura (autocorrelación lag-1: "
                      + ", ".join(f"{k}={v:.2f}" for k, v in r1.items()) + ")")
    return {"avisos": avisos, "criticos": criticos, "autocorr": r1, "razon_ruido_error": razon,
            "aceptable": (res.chi2red <= umbral_chi2red) and not criticos and not estructura}


# --------------------------------------------------------------------------- #
# Un ajuste completo con una plantilla + estrategia automática
# --------------------------------------------------------------------------- #
def regiones_para(esp, P, min_cobertura=0.7):
    return {"hb": recortar(esp, P["ventana_hb"], "hb", min_cobertura),
            "ha": recortar(esp, P["ventana_ha"], "ha", min_cobertura)}


def aplicar_mascaras(regs, rangos):
    """Excluye del ajuste rangos [λ1, λ2] (Å, marco en reposo): artefactos, cielo, otras líneas."""
    for reg in regs.values():
        if reg is None:
            continue
        for a, b in (rangos or []):
            reg.mask &= ~((reg.lam >= a) & (reg.lam <= b))
    return regs


def aplicar_ajustes_manuales(m: Modelo, ov: dict, estricto: bool = True) -> list:
    """Aplica las correcciones del usuario sobre el modelo ya construido (antes de ajustar).

    ov['iniciales'] {param: valor}      valores de partida
    ov['limites']   {param: (lo, hi)}   cotas
    ov['fijar']     {param: valor}      parámetro fijo (deja de ser libre)
    ov['atar']      {param: f(v)}       restricción propia: param = f(valores); f recibe el dict
                                        de valores y puede usar cualquier otro parámetro
    estricto=True lanza error si un nombre no existe (modo manual); False lo ignora y lo
    anota (modo auto: no todas las plantillas tienen todos los parámetros).

    Unidades: los parámetros de flujo/continuo (f_*, F_b_*, c0_*, feii_amp_*) se dan en las
    MISMAS unidades del espectro que muestra el reporte (el motor las reescala por dentro).
    Las funciones de 'atar' reciben el dict interno (flujos en unidades escaladas): úsalas
    para parámetros de forma (fwhm_*, dv_*, r_*, w_*).
    """
    g, notas = m.g, []

    def interno(n, x):
        return float(x) / m.escala if n.startswith(AMPLITUDES) else float(x)

    def existe(n, donde):
        if n in g.p:
            return True
        msg = f"'{n}' no existe en la plantilla '{m.P['nombre']}'"
        if estricto:
            raise KeyError(f"{msg} (en '{donde}'). Parámetros editables: {', '.join(sorted(g.p))}. "
                           f"Atados: {', '.join(n2 for n2, _, _ in g.lazos)}")
        notas.append(msg + f" (omitido en '{donde}')")
        return False

    for n, (lo, hi) in (ov.get("limites") or {}).items():
        if existe(n, "limites"):
            g.p[n]["lo"], g.p[n]["hi"] = interno(n, lo), interno(n, hi)
            g.poner(n, g.p[n]["valor"])
            notas.append(f"límites de {n} = ({lo}, {hi})")
    for n, v in (ov.get("iniciales") or {}).items():
        if existe(n, "iniciales"):
            g.poner(n, interno(n, v))
            notas.append(f"inicial de {n} = {v}")
    for n, v in (ov.get("fijar") or {}).items():
        if existe(n, "fijar"):
            g.p[n]["valor"], g.p[n]["libre"] = interno(n, v), False
            notas.append(f"{n} fijo en {v}")
    for n, fn in (ov.get("atar") or {}).items():
        if n in g.p:
            g.p[n]["libre"] = False
        g.atar(n, fn, f"(manual) {n} atado por el usuario")
        notas.append(f"{n} atado por el usuario")
    return notas


def ajustar_con_plantilla(esp, P, cfg, feii=None, ov=None, estricto=True):
    ov = ov or {}
    regs = aplicar_mascaras(regiones_para(esp, P, cfg.get("min_cobertura", 0.7)), ov.get("enmascarar"))
    m = Modelo(P, regs, feii=feii, medio=cfg.get("medio", "vacio"))
    poner_iniciales(m)
    notas = aplicar_ajustes_manuales(m, ov, estricto)
    res = ajustar(m, n_inicios=cfg.get("n_inicios", 3), semilla=cfg.get("semilla", 0))
    cal = evaluar_calidad(m, res, cfg.get("umbral_chi2red", 2.0),
                          umbral_autocorr=cfg.get("umbral_autocorr", 0.25))
    cal["notas_manuales"] = notas
    return m, res, cal


@dataclass
class Intento:
    plantilla: str
    chi2red: float
    bic: float
    aceptable: bool
    avisos: list = field(default_factory=list)


def estrategia_auto(esp, cfg, feii=None, secuencia=None, ov=None):
    """Parte del modelo simple y complica solo si hace falta. Se detiene en el primer ajuste
    aceptable; si ninguno lo es, devuelve el de menor BIC. Heurística: revisar siempre a ojo.

    ov puede traer 'cambios' (se aplican a cada plantilla probada), 'enmascarar', 'iniciales',
    'limites', 'fijar', 'atar' y 'secuencia' (lista de plantillas a probar)."""
    ov = ov or {}
    intentos, resultados = [], []
    for nombre in (secuencia or ov.get("secuencia") or SECUENCIA_AUTO):
        if "feii" in nombre and feii is None:
            intentos.append(Intento(nombre, np.nan, np.nan, False, ["omitida: no hay plantilla de FeII"]))
            continue
        try:
            m, res, cal = ajustar_con_plantilla(esp, plantilla(nombre, **(ov.get("cambios") or {})),
                                                cfg, feii, ov, estricto=False)
        except Exception as e:  # noqa: BLE001
            intentos.append(Intento(nombre, np.nan, np.nan, False, [f"falló: {e}"]))
            continue
        intentos.append(Intento(nombre, res.chi2red, res.bic, cal["aceptable"],
                                cal["avisos"] + cal["criticos"]))
        resultados.append((m, res, cal))
        if cal["aceptable"]:
            return m, res, cal, intentos
    if not resultados:
        raise RuntimeError("Ninguna plantilla pudo ajustarse: " + "; ".join(
            f"{i.plantilla}: {i.avisos}" for i in intentos))
    m, res, cal = min(resultados, key=lambda t: t[1].bic)
    return m, res, cal, intentos
