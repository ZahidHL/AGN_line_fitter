"""Ejemplo de configuración del MODO POR LOTES.

    agnfit --config examples/config_ejemplo.py            # todos los objetos de REDSHIFTS
    agnfit --config examples/config_ejemplo.py 8615-3701  # solo uno

Solo se leen nombres en MAYÚSCULAS; lo que no definas conserva el valor por defecto
(ver src/agnfit/config.py, donde cada opción está documentada).
"""

CARPETA_1D = 'graf'            # *_int.fits (ver data/README.md)
PATRON_1D = '*_int.fits'
CARPETA_MANGA = 'data'         # LOGCUBE originales
CARPETA_SALIDA = 'ajustes'

REDSHIFTS = {
    '8615-3701': 0.06179544,
    '11863-3703': 0.04218,
}

OPCIONES = dict(
    medio='vacio',
    columna_flujo='flux_mean',
    flujo_es_componente=True,
    n_inicios=3,
    n_mc=200,
)

PLANTILLA_DEFECTO = 'auto'

AJUSTES = {
    # Correcciones manuales por objeto (todas las claves son opcionales):
    # '8615-3701': dict(
    #     plantilla='dos_anchas',
    #     cambios=dict(ventana_hb=(4750, 5100), fwhm_delgadas=(100, 500)),
    #     enmascarar=[(5020, 5030)],
    #     fijar={'dv_n': 0.0},
    #     limites={'fwhm_b0': (1500, 6000)},
    #     iniciales={'fwhm_b0': 3500, 'fwhm_b1': 8000},
    # ),
}
