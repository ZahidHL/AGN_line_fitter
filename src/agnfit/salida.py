"""salida.py — Archivos .json de resultados.

Por objeto se escriben DOS archivos:
    <id>_parametros.json        resumen LEGIBLE: objeto, calidad, parámetros del ajuste y
                                resultados físicos. Cada valor trae su unidad y qué es.
    <id>_detalle_tecnico.json   información técnica para reproducir el ajuste (configuración
                                usada, procedencia de los datos, intentos del modo automático...).
"""
from __future__ import annotations

import json
import math
import re

import numpy as np

from .ajuste import AMPLITUDES, pegado_a_limite

_REGION = {"hb": "Hβ", "ha": "Hα"}


# -----------------------------------------------------------------------------
#  Descripción de los parámetros del ajuste
# -----------------------------------------------------------------------------
_FIJOS = {  # nombre -> (qué es, tipo de unidad)
    "r_n": ("Cociente Hα/Hβ de las líneas delgadas (decremento de Balmer; caso B = 2.86)", "adim"),
    "f_hb_n": ("Flujo de Hβ delgada", "flujo"),
    "f_ha_n": ("Flujo de Hα delgada (no es libre: f_hb_n × r_n)", "flujo"),
    "f_oiii": ("Flujo de [O III] λ5007 (el de λ4959 es este valor / 2.98)", "flujo"),
    "f_nii": ("Flujo de [N II] λ6584 (el de λ6548 es este valor / 3.05)", "flujo"),
    "f_oi": ("Flujo de [O I] λ6300 (el de λ6364 es este valor / 3.05)", "flujo"),
    "f_sii1": ("Flujo de [S II] λ6716", "flujo"),
    "f_sii2": ("Flujo de [S II] λ6731", "flujo"),
    "f_hb_n2": ("Flujo de Hβ de la 2ª componente delgada", "flujo"),
    "f_ha_n2": ("Flujo de Hα de la 2ª componente delgada (no es libre: f_hb_n2 × r_n)", "flujo"),
    "f_oiii_w": ("Flujo de [O III] λ5007 de la 2ª componente delgada", "flujo"),
    "f_nii_w": ("Flujo de [N II] λ6584 de la 2ª componente delgada", "flujo"),
    "F_b_ha": ("Flujo total de Hα ancha (suma de todas las componentes anchas)", "flujo"),
    "F_b_hb": ("Flujo total de Hβ ancha (no es libre: F_b_ha / r_b)", "flujo"),
    "r_b": ("Cociente Hα/Hβ de las líneas anchas", "adim"),
    "feii_dv": ("Desplazamiento en velocidad de la plantilla de FeII", "kms"),
}


def _sufijo(reg):
    return f" (región de {_REGION[reg]})" if reg else ""


def describir_parametro(n: str):
    """Devuelve (qué es, tipo de unidad) de un parámetro del modelo. Nunca falla."""
    if n in _FIJOS:
        return _FIJOS[n]
    patrones = [
        (r"^c0_(hb|ha)$", lambda m: (f"Continuo en la longitud de onda de referencia de la región de "
                                     f"{_REGION[m[1]]}", "dens")),
        (r"^a(\d)_(hb|ha)$", lambda m: (f"Coeficiente de grado {m[1]} del polinomio del continuo, relativo a c0 "
                                         f"(x normalizada de −1 a 1 en la ventana de {_REGION[m[2]]})", "adim")),
        (r"^alpha_(hb|ha)$", lambda m: (f"Pendiente del continuo, f_λ ∝ λ^α (región de {_REGION[m[1]]})", "adim")),
        (r"^fwhm_n(?:_(hb|ha))?$", lambda m: ("FWHM de las líneas delgadas" +
                                              (_sufijo(m[1]) if m[1] else " (común a todas las delgadas)"), "kms")),
        (r"^dv_n(?:_(hb|ha))?$", lambda m: ("Desplazamiento en velocidad de las líneas delgadas respecto a su "
                                            "longitud de onda en reposo (positivo = hacia el rojo)" + _sufijo(m[1]), "kms")),
        (r"^dfwhm_n2(?:_(hb|ha))?$", lambda m: ("Ancho extra de la 2ª componente delgada: "
                                                "FWHM₂ = FWHM₁ + este valor" + _sufijo(m[1]), "kms")),
        (r"^fwhm_n2(?:_(hb|ha))?$", lambda m: ("FWHM de la 2ª componente delgada" + _sufijo(m[1]), "kms")),
        (r"^dv_n2(?:_(hb|ha))?$", lambda m: ("Desplazamiento en velocidad de la 2ª componente delgada" +
                                             _sufijo(m[1]), "kms")),
        (r"^fwhm_b(\d)(?:_(hb|ha))?$", lambda m: (f"FWHM de la componente ancha {m[1]}" + _sufijo(m[2]), "kms")),
        (r"^dv_b(\d)(?:_(hb|ha))?$", lambda m: (f"Desplazamiento en velocidad de la componente ancha {m[1]}" +
                                                _sufijo(m[2]), "kms")),
        (r"^w_b(\d)(?:_(hb|ha))?$", lambda m: (f"Peso relativo de la componente ancha {m[1]} "
                                               "(la 0 vale 1; reparte el flujo total)" + _sufijo(m[2]), "adim")),
        (r"^feii_fwhm$", lambda m: ("FWHM final de la plantilla de FeII", "kms")),
        (r"^feii_amp_(hb|ha)$", lambda m: (f"Amplitud de la plantilla de FeII (región de {_REGION[m[1]]})", "dens")),
    ]
    for pat, f in patrones:
        m = re.match(pat, n)
        if m:
            return f(m)
    return ("Parámetro del modelo", "adim")


def _unidad(tipo, cfg):
    u = f"{cfg.get('unidad_flujo', 1e-17):g}"
    return {"kms": "km/s", "adim": "", "flujo": f"{u} erg/s/cm2",
            "dens": f"{u} erg/s/cm2/Å"}[tipo]


# -----------------------------------------------------------------------------
#  Descripción de los resultados físicos (mismos nombres que las columnas de resultados.csv)
# -----------------------------------------------------------------------------
INFO_DERIVADOS = {  # clave -> (unidad, qué es)
    "z": ("", "Corrimiento al rojo usado"),
    "DL_Mpc": ("Mpc", "Distancia de luminosidad"),
    "fwhm_ha_b_obs": ("km/s", "FWHM del perfil ancho total de Hα, tal como se mide (sin corregir por resolución instrumental)"),
    "fwhm_ha_b": ("km/s", "FWHM del perfil ancho total de Hα, corregido por resolución instrumental"),
    "fwhm_hb_b_obs": ("km/s", "FWHM del perfil ancho total de Hβ, tal como se mide (sin corregir)"),
    "fwhm_hb_b": ("km/s", "FWHM del perfil ancho total de Hβ, corregido por resolución instrumental"),
    "flux_ha_b": ("erg/s/cm2", "Flujo de Hα ancha"),
    "flux_hb_b": ("erg/s/cm2", "Flujo de Hβ ancha"),
    "L_ha_b": ("erg/s", "Luminosidad de Hα ancha"),
    "flux_ha_n": ("erg/s/cm2", "Flujo de Hα delgada"),
    "flux_hb_n": ("erg/s/cm2", "Flujo de Hβ delgada"),
    "flux_nii6584": ("erg/s/cm2", "Flujo de [N II] λ6584"),
    "flux_oi6300": ("erg/s/cm2", "Flujo de [O I] λ6300"),
    "flux_oiii5007": ("erg/s/cm2", "Flujo de [O III] λ5007 (suma de las dos componentes si hay dos delgadas)"),
    "log_L_oiii": ("log10(erg/s)", "Luminosidad de [O III] λ5007"),
    "lambdaL5100": ("erg/s", "Luminosidad del continuo a 5100 Å (λL_λ)"),
    "ratio_ha_hb_n": ("", "Cociente Hα/Hβ de las líneas delgadas"),
    "fwhm_n_hb": ("km/s", "FWHM de las líneas delgadas en la región de Hβ ([O III] λ5007), corregido por resolución"),
    "fwhm_n_ha": ("km/s", "FWHM de las líneas delgadas en la región de Hα ([N II] λ6584), corregido por resolución"),
    "flux_feii_4570": ("erg/s/cm2", "Flujo de FeII integrado entre 4434 y 4684 Å"),
    "fwhm_hb_usado": ("km/s", "FWHM de Hβ que se usó para la masa VP06"),
    "origen_fwhm_hb": ("", "De dónde sale ese FWHM: medido en Hβ o deducido del de Hα"),
    "logM_VP06": ("log10(M/M☉)", "Masa del agujero negro, relación VP06 (usa el FWHM de Hβ y λL5100)"),
    "logM_GH05": ("log10(M/M☉)", "Masa del agujero negro, relación GH05 (usa el FWHM y la luminosidad de Hα)"),
    "log_Lbol": ("log10(erg/s)", "Luminosidad bolométrica estimada a partir de [O III]"),
    "logREdd_VP06": ("log10", "Razón de Eddington (L_bol / L_Edd) con la masa VP06"),
    "logREdd_GH05": ("log10", "Razón de Eddington (L_bol / L_Edd) con la masa GH05"),
    "hb_ancha_visible": ("", "¿La Hβ ancha es significativa? Si no, la masa usa el FWHM deducido de Hα"),
}
_OCULTOS = {"escala"}          # uso interno: va al archivo técnico


# -----------------------------------------------------------------------------
#  Utilidades
# -----------------------------------------------------------------------------
def _py(x):
    """Tipos de Python puros: NaN/inf -> None, arreglos -> listas, funciones -> su texto."""
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, np.ndarray):
        return _py(x.tolist())
    if callable(x):
        return getattr(x, "expr", "(función definida en Python)")
    return x


def _numero(x, sig=7):
    """Número de Python (None si no es finito), redondeado a `sig` cifras significativas."""
    v = _py(x)
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return None
    return float(f"{v:.{sig}g}") if isinstance(v, float) else v


# -----------------------------------------------------------------------------
#  Escritura
# -----------------------------------------------------------------------------
_COMPACTAS = ("parametros_del_ajuste", "resultados_fisicos")


def escribir_json(ruta, obj):
    """Escribe `obj` como JSON legible: secciones con sangría y UNA LÍNEA por parámetro/resultado."""
    L, items = ["{"], list(obj.items())
    for i, (k, v) in enumerate(items):
        coma = "," if i < len(items) - 1 else ""
        if k in _COMPACTAS and isinstance(v, dict) and v:
            L.append(f"  {json.dumps(k)}: {{")
            sub = list(v.items())
            for j, (kk, vv) in enumerate(sub):
                L.append(f"    {json.dumps(kk)}: {json.dumps(vv, ensure_ascii=False)}"
                         + ("," if j < len(sub) - 1 else ""))
            L.append("  }" + coma)
        else:
            bloque = json.dumps(v, indent=2, ensure_ascii=False).replace("\n", "\n  ")
            L.append(f"  {json.dumps(k)}: {bloque}{coma}")
    L.append("}")
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# -----------------------------------------------------------------------------
#  Archivos
# -----------------------------------------------------------------------------
def json_resumen(oid, z, m, res, cal, der, der_err, ov, cfg) -> dict:
    """Resumen legible del ajuste (el que se guarda en <id>_parametros.json)."""
    libres = set(m.g.libres())
    atados = {n for n, _, _ in m.g.lazos}
    u = f"{cfg.get('unidad_flujo', 1e-17):g}"

    parametros = {}
    for n, v in res.valores.items():
        f = m.escala if n.startswith(AMPLITUDES) else 1.0
        desc, tipo = describir_parametro(n)
        e = {"valor": _numero(v * f)}
        if n in libres:
            e["error"] = _numero(res.errores.get(n, np.nan) * f)
            estado = "libre"
            p = m.g.p[n]
            lim = pegado_a_limite(n, v, p["lo"], p["hi"])
            if lim:
                estado += ("; PEGADO A UN LÍMITE" if "límite" in lim else "; ≈ 0")
        elif n in atados:
            estado = "atado a otros parámetros"
        else:
            estado = "fijo"
        e.update(unidad=_unidad(tipo, cfg), estado=estado, que_es=desc)
        parametros[n] = e

    resultados = {}
    for k, v in der.items():
        if k in _OCULTOS:
            continue
        unidad, desc = INFO_DERIVADOS.get(k, ("", "Magnitud derivada"))
        v = _py(v)
        e = {"valor": float(f"{v:.7g}") if isinstance(v, float) else v}
        if k in der_err and _numero(der_err[k]) is not None:
            e["error"] = _numero(der_err[k])
        e.update(unidad=unidad, que_es=desc)
        resultados[k] = e

    avisos = list(cal.get("avisos", [])) + list(cal.get("criticos", []))
    out = {
        "objeto": {"id": oid, "redshift": _numero(z), "plantilla": res.plantilla},
        "calidad": {"aceptable": bool(cal["aceptable"]), "chi2_reducido": _numero(res.chi2red),
                    "grados_de_libertad": int(res.dof), "avisos": avisos},
        "unidades": {
            "flujo_de_linea": f"{u} erg/s/cm2 (los valores de flujo son múltiplos de esta unidad)",
            "continuo": f"{u} erg/s/cm2/Å",
            "anchos_y_velocidades": "km/s",
            "nota": "Los FWHM de 'parametros_del_ajuste' NO están corregidos por resolución "
                    "instrumental; los de 'resultados_fisicos' sí (salvo los terminados en _obs).",
        },
        "parametros_del_ajuste": parametros,
        "resultados_fisicos": resultados,
    }
    if ov:
        out["ajustes_usuario"] = _py(ov)
    return out


def json_detalle(oid, m, res, cal, esp, intentos, cfg) -> dict:
    """Información técnica (se guarda en <id>_detalle_tecnico.json)."""
    return _py({
        "nota": "Información técnica para reproducir el ajuste. No hace falta para interpretar los "
                "resultados: para eso mira <id>_parametros.json.",
        "id": oid,
        "configuracion_usada": cfg,
        "procedencia_de_los_datos": esp.procedencia,
        "avisos_de_entrada": esp.avisos,
        "restricciones_del_modelo": m.g.restricciones(),
        "intentos_modo_automatico": [vars(i) for i in intentos],
        "estadisticos": {"bic": res.bic, "chi2": res.chi2, "autocorrelacion_residuales": cal.get("autocorr")},
        "escala_interna_del_flujo": m.escala,
    })
