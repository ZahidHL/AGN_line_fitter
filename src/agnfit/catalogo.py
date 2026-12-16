"""catalogo.py — Líneas de emisión, ligaduras de dobletes y PLANTILLAS de modelo.

Aquí se define QUÉ se ajusta: longitudes de onda, cocientes fijos ([OIII], [NII]),
qué parámetro de flujo comparte cada línea, y las plantillas (BASE + cambios).
"""
from __future__ import annotations


# Longitudes de onda en reposo [Å]. Elige el medio según cómo esté calibrado tu espectro
# (los cubos MaNGA usan longitudes de onda en el VACÍO).
LINEAS = {
    "vacio": {"hb": 4862.683, "oiii4959": 4960.295, "oiii5007": 5008.240,
              "nii6548": 6549.86, "ha": 6564.61, "nii6584": 6585.27,
              "sii6716": 6718.29, "sii6731": 6732.67,
              "oi6300": 6302.046, "oi6364": 6365.536},
    "aire": {"hb": 4861.333, "oiii4959": 4958.911, "oiii5007": 5006.843,
             "nii6548": 6548.05, "ha": 6562.80, "nii6584": 6583.45,
             "sii6716": 6716.44, "sii6731": 6730.82,
             "oi6300": 6300.304, "oi6364": 6363.776},
}

# Cocientes fijos de los dobletes: F(5007)/F(4959), F(6584)/F(6548) y F(6300)/F(6364).
R_OIII = 2.98
R_NII = 3.05
R_OI = 3.05

# Grupo de líneas delgadas -> región donde cae
REGION_DE_LINEA = {"hb": "hb", "oiii": "hb", "ha": "ha", "nii": "ha", "sii": "ha", "oi": "ha"}

# (línea, parámetro de flujo comp. 1, parámetro de flujo comp. 2 (viento) o None, factor)
# Un doblete comparte el parámetro: la línea débil = flujo × factor (restricción rígida).
ENTRADAS = {
    "hb": [("hb", "f_hb_n", "f_hb_n2", 1.0)],
    "oiii": [("oiii5007", "f_oiii", "f_oiii_w", 1.0),
             ("oiii4959", "f_oiii", "f_oiii_w", 1.0 / R_OIII)],
    "ha": [("ha", "f_ha_n", "f_ha_n2", 1.0)],
    "nii": [("nii6584", "f_nii", "f_nii_w", 1.0),
            ("nii6548", "f_nii", "f_nii_w", 1.0 / R_NII)],
    "sii": [("sii6716", "f_sii1", "f_sii1_w", 1.0),
            ("sii6731", "f_sii2", "f_sii2_w", 1.0)],
    "oi": [("oi6300", "f_oi", "f_oi_w", 1.0),
           ("oi6364", "f_oi", "f_oi_w", 1.0 / R_OI)],
}

LINEA_ANCHA = {"hb": "hb", "ha": "ha"}

# --------------------------------------------------------------------------- #
# Plantillas. Cada caso es un diccionario: BASE + cambios.
# --------------------------------------------------------------------------- #
BASE = dict(
    nombre="base",
    n_anchas=1,                      # MISMO número de componentes anchas en Hα y Hβ
    perfil_ancha="gauss",            # 'gauss' | 'lorentz'
    perfil_delgadas="gauss",         # 'gauss' | 'lorentz'
    n_delgadas=1,                    # 1 o 2 (2ª = viento / emisión extendida)
    feii=False,
    lineas_delgadas=["hb", "oiii", "ha", "nii", "sii", "oi"],
    lineas_anchas=["hb", "ha"],      # regiones con componente(s) ancha(s); ["ha"] = sin Hβ ancha, [] = ninguna
    compartir_forma=True,            # ancho de delgadas y forma de anchas únicos para Hα y Hβ
    ratio_delgadas=(2.7, 4.5),       # Hα/Hβ delgadas (decremento de Balmer; caso B = 2.86)
    ratio_delgadas_ini=3.1,
    ratio_anchas=(2.0, 10.0),        # Hα/Hβ anchas: rango propio y más amplio
    ratio_anchas_ini=3.5,
    fwhm_delgadas=(100.0, 800.0),    # km/s (la tesis: delgadas < 800 km/s)
    dv_delgadas_max=150.0,           # km/s; 0 => centroides fijos en reposo
    dv_n2_max=800.0,
    fwhm_anchas_lim=[(1000.0, 8000.0), (2000.0, 20000.0), (2000.0, 20000.0)],
    fwhm_anchas_ini=[3000.0, 7000.0, 10000.0],
    dv_anchas_lim=[(-1500.0, 1500.0)] * 3,
    dv_anchas_ini=[0.0, 0.0, 0.0],
    ventana_hb=(4700.0, 5150.0),
    ventana_ha=(6250.0, 6850.0),
    fwhm_n2_max=800.0,               # tope del FWHM de la 2ª delgada (km/s); None = sin tope
    continuo="polinomio",             # 'potencia' | 'constante' | 'polinomio' | 'dos_puntos'
    grado_continuo=1,                # grado del polinomio (0 con dos_puntos, o 1-3 con polinomio)
    puntos_continuo_hb=None,         # (lam1, lam2) en Å para continuo='dos_puntos' (o constante) en Hβ
    puntos_continuo_ha=None,         # (lam1, lam2) en Å para continuo='dos_puntos' (o constante) en Hα
    ancho_anclaje=10.0,              # ancho total [Å] alrededor de cada punto para calcular mediana del flujo
)


def plantilla(base: str = "comun", **cambios) -> dict:
    """Devuelve una plantilla (copia) con cambios opcionales."""
    p = {**BASE, **PLANTILLAS_BASE[base], **cambios}
    p["nombre"] = cambios.get("nombre", base)
    return p


PLANTILLAS_BASE = {
    "comun": {},
    "comun_2delgadas": dict(n_delgadas=2),
    "dos_anchas": dict(n_anchas=2),
    "feii": dict(feii=True, ventana_hb=(4435.0, 5535.0)),
    "feii_dos_anchas": dict(feii=True, ventana_hb=(4435.0, 5535.0), n_anchas=2),
    # Hα/[NII] delgadas ausentes; se usa [SII] para fijar el ancho; Hβ ancha puede ser muy débil
    "irregular": dict(perfil_ancha="lorentz", lineas_delgadas=["hb", "oiii", "sii"],
                      ratio_anchas=(2.0, 50.0)),
    # emisores de doble pico: una componente al azul y otra al rojo
    "doble_pico": dict(n_anchas=2,
                       fwhm_anchas_lim=[(1000.0, 9000.0), (1000.0, 9000.0)],
                       fwhm_anchas_ini=[3000.0, 3000.0],
                       dv_anchas_lim=[(-6000.0, 0.0), (0.0, 6000.0)],
                       dv_anchas_ini=[-1500.0, 1500.0]),
}

# Orden de escalada del modo automático (de lo simple a lo complejo)
SECUENCIA_AUTO = ["comun", "comun_2delgadas", "dos_anchas", "feii", "feii_dos_anchas",
                  "irregular", "doble_pico"]