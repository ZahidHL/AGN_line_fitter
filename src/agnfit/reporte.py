"""reporte.py — Diagnóstico en texto: tabla de parámetros, avisos y sugerencias ("qué probar")."""
from __future__ import annotations

import numpy as np

from .ajuste import AMPLITUDES, pegado_a_limite


REGLAS = [  # (texto a buscar en los avisos, sugerencia)
    ("estructura", "Residuales con estructura: prueba plantilla 'dos_anchas' (o 'doble_pico' si ves dos "
                   "picos), o cambios=dict(n_anchas=2)."),
    ("dfwhm_n2", "La 2ª delgada se ensancha al máximo: casi seguro falta una componente ANCHA -> "
                 "plantilla 'dos_anchas'."),
    ("dv_n2", "El desplazamiento de la 2ª delgada está al límite: amplía cambios=dict(dv_n2_max=...) "
              "o descarta 'comun_2delgadas'."),
    ("fwhm_n pegado al límite superior", "Las delgadas piden más de lo permitido: amplía "
     "cambios=dict(fwhm_delgadas=(100, 1000)), o prueba 'comun_2delgadas' (viento en [OIII])."),
    ("fwhm_n pegado al límite inferior", "Delgadas más estrechas que la cota: baja el mínimo en "
     "cambios=dict(fwhm_delgadas=(60, 800)) y revisa la resolución instrumental."),
    ("dv_n", "Centroide de las delgadas al límite o desplazado: revisa el redshift manual, o amplía "
             "cambios=dict(dv_delgadas_max=300)."),
    ("z mal", "Las delgadas no caen en su λ de reposo: el z introducido probablemente es incorrecto."),
    ("fwhm_b", "Una FWHM ancha está en su cota: amplía cambios=dict(fwhm_anchas_lim=[(800, 12000)]) "
               "o revisa si el número de componentes es adecuado."),
    ("r_n", "El cociente Hα/Hβ de las delgadas está al límite: amplía cambios=dict(ratio_delgadas=(2.5, 6)) "
            "(extinción) o revisa la ventana de Hβ."),
    ("r_b", "El cociente Hα/Hβ de las anchas está al límite: amplía cambios=dict(ratio_anchas=(2, 20)) "
            "o usa 'irregular' (Hβ ancha casi ausente)."),
    ("ancha de Hβ poco significativa", "Hβ ancha débil: plantilla 'irregular', o deja que la masa use la "
                                       "FWHM de Hα (ya lo hace el código si F/σ < 3)."),
    ("ancha de Hα poco significativa", "Hα ancha no detectada: ¿es realmente un tipo 1 en esta apertura? "
                                       "Revisa tipo_flujo y la ventana."),
    ("|residual|>3σ", "Hay píxeles muy discrepantes: enmascara artefactos con enmascarar=[(λ1, λ2)] "
                      "o revisa que el error (IVAR) sea realista."),
    ("chi2red", "χ²_red alto: revisa errores y máscaras; si los residuales tienen estructura, falta un "
                "componente (ver arriba)."),
    ("no reporta convergencia", "El optimizador no convergió: mejora los iniciales con "
                                "iniciales={'fwhm_b0': 4000, ...} o sube n_inicios en OPCIONES."),
    ("error de entrada parece subestimado", "El chi2 está inflado por un error de entrada demasiado pequeño, no necesariamente por el modelo. "
        "Prueba FACTOR_COVARIANZA = (la razón indicada), o CARPETA_MANGA = ninguno para estimar el error del propio espectro; "
        "y revisa los avisos de los datos de entrada."),
    ("error de entrada parece sobreestimado", "El error de entrada es mayor que el ruido real del espectro: el chi2red sale demasiado bajo. "
        "Revisa FACTOR_COVARIANZA y la escala del cubo."),
    ("2ª componente delgada en el tope", "La 2ª delgada llegó a su ancho máximo: esa emisión es de ancho intermedio. "
        "Prueba plantilla 'dos_anchas' (las anchas la absorben), o usa una sola delgada (N_DELGADAS = 1)."),
    ("alpha_", "La pendiente del continuo está en su cota: si el continuo es muy ruidoso, simplifícalo con "
                "CONTINUO = constante (o cambios=dict(continuo='constante')), o amplía la ventana para tener "
                "más píxeles de continuo."),
    ("a1_", "Un coeficiente del polinomio del continuo está en su cota: baja GRADO_CONTINUO o usa "
              "CONTINUO = constante."),
    ("a2_", "Un coeficiente del polinomio del continuo está en su cota: baja GRADO_CONTINUO o usa "
              "CONTINUO = constante."),
    ("a3_", "Un coeficiente del polinomio del continuo está en su cota: baja GRADO_CONTINUO o usa "
              "CONTINUO = constante."),
    ("≈ 0", "Una amplitud vale 0: ese componente no hace falta; quítalo (menos componentes) o fíjalo."),
]


def _f(n, m):
    return m.escala if n.startswith(AMPLITUDES) else 1.0


def _fmt(x):
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:.5g}"


def texto_parametros(m, res, cal=None) -> str:
    """Tabla de parámetros libres (con error y cotas), fijos y atados."""
    g = m.g
    lo, hi = g.limites()
    L = [f"Plantilla: {res.plantilla}   χ²_red = {res.chi2red:.3f}   gl = {res.dof}   BIC = {res.bic:.1f}",
         f"(flujos y continuo en unidades del espectro; FWHM sin corregir por resolución instrumental)",
         f"{'parámetro':<16}{'valor':>12}{'± error':>12}{'mín':>12}{'máx':>12}   nota",
         "-" * 78]
    for n, x, a, b in zip(g.libres(), res.x, lo, hi):
        fac = _f(n, m)
        nota = ""
        pegado = pegado_a_limite(n, x, a, b)
        if pegado:
            nota = "<-- EN EL LÍMITE" if "límite" in pegado else "<-- ≈ 0"
        hi_txt = "∞" if b >= 1e5 else _fmt(b * fac)
        L.append(f"{n:<16}{_fmt(x * fac):>12}{_fmt(res.errores.get(n, np.nan) * fac):>12}"
                 f"{_fmt(a * fac):>12}{hi_txt:>12}   {nota}")
    fijos = [n for n, q in g.p.items() if not q["libre"]]
    atados = [n for n, _, _ in g.lazos]
    if fijos:
        L.append("fijos : " + ", ".join(f"{n}={_fmt(g.p[n]['valor'] * _f(n, m))}" for n in fijos))
    if atados:
        L.append("atados: " + ", ".join(atados))
    if getattr(m, "ignorados", None):
        L.append("ignorados (no existen en esta plantilla): " + ", ".join(m.ignorados))
    return "\n".join(L)


def sugerencias(cal) -> list:
    """Sugerencias de qué modificar, a partir de los avisos de calidad."""
    texto = " | ".join(cal.get("avisos", []) + cal.get("criticos", []))
    out = []
    for clave, s in REGLAS:
        if clave in texto and s not in out:      # sin sugerencias repetidas
            out.append(s)
    return out


def reporte_completo(m, res, cal, intentos=None) -> str:
    L = [texto_parametros(m, res, cal)]
    if intentos:
        L.append("\nIntentos del modo automático:")
        for i in intentos:
            estado = "ACEPTADO" if i.aceptable else "rechazado"
            L.append(f"  {i.plantilla:<18} χ²_red={i.chi2red:>6.2f}  {estado}")
    if cal.get("notas_manuales"):
        L.append("\nAjustes manuales aplicados: " + "; ".join(cal["notas_manuales"]))
    avisos = cal.get("avisos", []) + cal.get("criticos", [])
    L.append("\nCalidad: " + ("ACEPTABLE" if cal["aceptable"] else "REVISAR"))
    for a in avisos:
        L.append(f"  - {a}")
    sug = sugerencias(cal)
    if sug:
        L.append("\nQué probar:")
        for s in sug:
            L.append(f"  * {s}")
    return "\n".join(L)
