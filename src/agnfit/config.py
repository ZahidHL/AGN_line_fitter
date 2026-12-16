"""config.py — Valores por defecto del MODO POR LOTES: carpetas, redshifts, opciones generales,
plantilla y AJUSTES POR OBJETO (bloque 4).

No hace falta editar este archivo dentro del paquete. Copia `examples/config_ejemplo.py`, cambia lo que
necesites y pásalo con:   agnfit --config mi_config.py

Solo se leen los nombres en MAYÚSCULAS del archivo de usuario; los que no definas conservan estos valores.
(El modo recomendado es un archivo de control .fit por objeto; no usa REDSHIFTS ni AJUSTES.)
"""
from __future__ import annotations

import importlib.util
import sys


def cargar_usuario(ruta):
    """Sobrescribe estos valores con los nombres en MAYÚSCULAS de un archivo .py del usuario."""
    spec = importlib.util.spec_from_file_location("agnfit_config_usuario", ruta)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"No se pudo cargar la configuración '{ruta}'")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    aqui = sys.modules[__name__]
    cambiados = []
    for nombre in dir(mod):
        if nombre.isupper() and hasattr(aqui, nombre):
            setattr(aqui, nombre, getattr(mod, nombre))
            cambiados.append(nombre)
    return cambiados


#  1) ARCHIVOS Y OBJETOS
CARPETA_1D = 'graf'                 # carpeta con los *_int.fits generados por qcode.py
PATRON_1D = '*_int.fits'
CARPETA_MANGA = '.'                 # carpeta con los LOGCUBE originales
PATRON_LOGCUBE = '*LOGCUBE.fits*'
CARPETA_SALIDA = 'ajustes'

REDSHIFTS = {
    '8615-3701': 0.06179544,
    '8713-9102': 0.03318,
    '8978-6104': 0.04931235,
    '8992-3702': 0.02641581,
    '9000-1901': 0.02068626,
    '11011-1902': 0.03664102,
    '11757-12704': 0.05135348,
    '11833-3702': 0.03103814,
    '11863-3703': 0.04218,
    '11954-1901': 0.02366782,
}

SOLO = []                # p. ej. ['8615-3701']; vacío = todos
MOSTRAR_FIGURAS = False  # True: abre una ventana con cada ajuste (o usa --mostrar)
VERBOSO = False          # True: imprime el diagnóstico de TODOS los objetos, no solo los dudosos

#  2) OPCIONES GENERALES (afectan a todos los objetos)
OPCIONES = dict(
    medio='vacio',             # 'vacio' (los LOGCUBE de MaNGA) | 'aire'
    columna_flujo='flux_mean',  # 'flux_sum' (integrado en la apertura) | 'flux_mean' (promedio)
    flujo_es_componente=True,  # True para QSO/host descompuestos; False si ajustas el espectro total
    radio_spax=3.0,            # radio de la apertura circular si el 1D no trae RADSPAX
    fwhm_inst_defecto=141.3,   # km/s, solo si no hay LSF en el cubo (σ = 60 km/s en MaNGA)
    unidad_flujo=1e-17,        # erg/s/cm²/Å por unidad de flujo del espectro
    H0=70.0,
    exp_L_vp06=0.50,           # exponente de L5100 en VP06 (la tesis imprime 0.55; VP06 publica 0.50)
    umbral_chi2red=2.0,        # un ajuste es "aceptable" si χ²_red <= este valor ...
    umbral_autocorr=0.25,      # ... y la autocorrelación de residuales <= este (súbelo si el ruido
                               #     está correlacionado por el remuestreo del cubo)
    n_inicios=3,               # reinicios aleatorios del optimizador (sube a 8-10 si no converge)
    n_mc=200,                  # muestras para los errores de masa, luminosidad, etc.
    plantilla_feii=None,       # ruta a un archivo de 2 columnas (λ_reposo, flujo) con la plantilla
                               #   de FeII, p. ej. 'feii_BG92.txt'. Sin ella, el modo auto omite FeII.
    fwhm_plantilla_feii=900.0, # FWHM intrínseco de esa plantilla, km/s
    factor_covarianza=1.4,     # >1 para corregir errores de aperturas (spaxels correlacionadas)
)

#  3) PLANTILLA (por defecto para todos)
# 'auto' -> prueba de lo simple a lo complejo y se queda con el primero aceptable.
# O el nombre de una plantilla para forzarla:
#   'comun'            una ancha + delgadas
#   'comun_2delgadas'  añade una 2da delgada (viento / emisión extendida)
#   'dos_anchas'       dos componentes anchas (mismo número en Hα y Hβ)
#   'feii'             añade FeII (requiere plantilla_feii)      'feii_dos_anchas'
#   'irregular'        ancha lorentziana; sin Hα/[NII] delgadas; Hβ ancha puede ser muy débil
#   'doble_pico'       dos anchas, una al azul y otra al rojo
PLANTILLA_DEFECTO = 'auto'
SECUENCIA = None   # orden de prueba del modo auto; p. ej. ['comun', 'dos_anchas', 'doble_pico']

#  4) AJUSTES POR OBJETO <- aquí corriges lo que no salió bien
# Cada entrada es un diccionario; todas las claves son opcionales:
#
#   plantilla  : nombre de plantilla (ver arriba) o 'auto'
#   cambios    : modifica la plantilla. Claves útiles:
#                  n_anchas=2                        nº de componentes anchas (igual en Hα y Hβ)
#                  n_delgadas=2                      2ª componente delgada
#                  perfil_ancha='lorentz'            'gauss' | 'lorentz'
#                  lineas_delgadas=['hb','oiii','sii']   grupos: hb, oiii, ha, nii, sii
#                  ventana_hb=(4700, 5150)           Å en reposo
#                  ventana_ha=(6350, 6850)
#                  fwhm_delgadas=(100, 800)          cotas del ancho de las delgadas, km/s
#                  dv_delgadas_max=150               desplazamiento máximo de las delgadas, km/s
#                  ratio_delgadas=(2.7, 4.5)         cotas de Hα/Hβ delgadas
#                  ratio_anchas=(2.0, 10.0)          cotas de Hα/Hβ anchas
#                  fwhm_anchas_lim=[(1000, 8000), (2000, 20000)]   por componente
#                  dv_anchas_lim=[(-1500, 1500), (-1500, 1500)]
#                  compartir_forma=False             Hα y Hβ con anchos/forma independientes
#   enmascarar : [(λ1, λ2), ...] rangos en Å EN REPOSO que se excluyen del ajuste
#   iniciales  : {'fwhm_b0': 4000, ...}          valores de partida
#   limites    : {'fwhm_n': (150, 500), ...}      cotas de un parámetro
#   fijar      : {'dv_n': 0.0, ...}               parámetro fijo (deja de ser libre)
#   atar       : {'dv_b0': lambda v: v['dv_n']}   restricción propia (v = dict de parámetros)
#   secuencia  : ['comun', 'dos_anchas']          plantillas a probar en el modo auto
#
# Nombres de parámetros (el diagnóstico imprime los de cada ajuste; un nombre inexistente da
# un error que los lista):
#   continuo : c0_hb, alpha_hb, c0_ha, alpha_ha
#   delgadas : fwhm_n, dv_n (ancho y desplazamiento comunes), r_n (Hα/Hβ), f_hb_n, f_oiii,
#              f_nii, f_sii1, f_sii2;   con n_delgadas=2: dfwhm_n2, dv_n2, f_hb_n2, f_oiii_w, f_nii_w
#   anchas   : F_b_ha, r_b (Hα/Hβ), fwhm_b0, dv_b0, fwhm_b1, dv_b1, w_b1 (peso relativo)
#   FeII     : feii_fwhm, feii_dv, feii_amp_hb, feii_amp_ha
# Los flujos (f_*, F_b_*, c0_*, feii_amp_*) se dan en las unidades del espectro, igual que en el
# diagnóstico. FWHM y desplazamientos en km/s; ventanas y máscaras en Å (marco en reposo).
#
# GUÍA RÁPIDA  (síntoma  ->  qué probar)
#   residuales con estructura en las alas de Hα/Hβ ..... plantilla='dos_anchas' (o 'doble_pico')
#   dos picos anchos desplazados ........................ plantilla='doble_pico'
#   alas asimétricas en [OIII] o [NII] .................. plantilla='comun_2delgadas'
#   fwhm_n pegado a su cota superior .................... cambios=dict(fwhm_delgadas=(100, 1000))
#   dv_n pegado / delgadas fuera de su λ de reposo ...... revisar el z de REDSHIFTS
#   Hβ ancha casi inexistente ........................... plantilla='irregular'
#   hay un artefacto o línea de cielo ................... enmascarar=[(λ1, λ2)]
#   el ajuste no converge ............................... iniciales={...} y/o n_inicios más alto
#   FeII contamina Hβ ................................... plantilla_feii=... y plantilla='feii'

AJUSTES = {
    # '8615-3701': dict(
    #     plantilla='dos_anchas',
    #     cambios=dict(ventana_hb=(4750, 5100), fwhm_delgadas=(100, 500)),
    #     enmascarar=[(5020, 5030)],
    #     fijar={'dv_n': 0.0},
    #     limites={'fwhm_b0': (1500, 6000)},
    #     iniciales={'fwhm_b0': 3500, 'fwhm_b1': 8000},
    # ),
    # '8713-9102': dict(plantilla='irregular'),
    # '9000-1901': dict(plantilla='doble_pico', enmascarar=[(6540, 6552)]),
}
