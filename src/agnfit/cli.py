"""cli.py — Línea de comandos de agnfit: ajuste de las líneas de emisión Hα y Hβ de AGN tipo 1.

Entrada : espectros 1D integrados `*_int.fits` (generados por un script previo, qcode.py, que NO
          forma parte de este repositorio) + el LOGCUBE original de MaNGA (de él salen el error,
          la máscara y la resolución instrumental).
Salida  : por objeto  <id>_ajuste.png, <id>_parametros.json (resumen legible), <id>_detalle_tecnico.json
          y una tabla  resultados.csv

CÓMO SE USA  (modo recomendado: un archivo de control por objeto, estilo GALFIT)
    agnfit --nuevo 8615-3701        # crea 8615-3701.fit (compacto; --completo lista todas las claves)
    # edita 8615-3701.fit (IFU, REDSHIFT, PLANTILLA, PERFIL_ANCHA, FWHM, PARAM, MASCARA ...)
    agnfit 8615-3701.fit            # ajusta ese objeto con lo que dice el archivo
    agnfit *.fit                    # varios archivos de control a la vez

    El mejor ajuste se guarda como ajustes/<id>_mejor.fit (con los valores ajustados como
    valores iniciales): cópialo y úsalo como siguiente entrada para iterar.

CÓMO SE USA  (modo por lotes, con REDSHIFTS definidos en un archivo de configuración)
    agnfit --config mi_config.py                 # procesa todos los objetos de REDSHIFTS
    agnfit --config mi_config.py 8615-3701       # solo ese objeto (re-ajustes tras corregir AJUSTES)

    # o desde Python / Spyder / Jupyter, probando cambios sin editar ningún archivo:
    from agnfit.cli import ajustar_uno, ajustar_fit
    ajustar_uno('8615-3701', plantilla='dos_anchas', cambios=dict(fwhm_delgadas=(100, 500)))
    ajustar_fit('8615-3701.fit')

SI UN AJUSTE NO ES ADECUADO
    1) Mira la figura y el DIAGNÓSTICO que imprime el programa (parámetros pegados a sus límites,
       estructura en los residuales, etc.). El diagnóstico incluye una sección "Qué probar".
    2) Corrige el archivo .fit del objeto (o, en modo por lotes, el bloque «4) AJUSTES POR OBJETO»
       de tu archivo de configuración).
    3) Vuelve a ejecutar solo ese objeto. resultados.csv conserva las filas de los demás.
    Todo lo que cambies queda guardado en <id>_parametros.json ("ajustes_usuario").

Estructura:  archivos .fit / configuración (lo que se edita)  +  módulos: control, espectro, catalogo,
componentes, preproceso, io_fits, modelo, ajuste, derivados, visual, reporte, pipeline.
Este módulo solo contiene los puntos de entrada.
"""
from __future__ import annotations

import argparse
import glob
import os
import textwrap
import traceback

from . import config as C
from .componentes import PlantillaFeII
from .control import ControlError, escribir_control, leer_control, texto_plantilla
from .io_fits import obtener_plateifu
from .pipeline import CFG_DEFECTO, procesar_objeto, guardar_resultados
from .reporte import reporte_completo


# =============================================================================
#  PUNTOS DE ENTRADA
# =============================================================================
def _cfg():
    cfg = dict(C.OPCIONES)
    cfg.update(carpeta_manga=C.CARPETA_MANGA, patron_logcube=C.PATRON_LOGCUBE,
               plantilla_defecto=C.PLANTILLA_DEFECTO, secuencia_auto=C.SECUENCIA,
               mostrar_figuras=C.MOSTRAR_FIGURAS)
    return {**CFG_DEFECTO, **cfg}


def _feii(cfg):
    if cfg.get('plantilla_feii'):
        return PlantillaFeII.desde_archivo(cfg['plantilla_feii'], cfg.get('fwhm_plantilla_feii', 900.0))
    return None


def _fila(ruta):
    pid = obtener_plateifu(ruta, C.REDSHIFTS)
    if pid is None or pid not in C.REDSHIFTS:
        return None, pid
    return dict(id=pid, ruta_1d=ruta, ruta_cubo='', coords='', z=str(C.REDSHIFTS[pid]),
                ya_en_reposo='', plantilla='', tipo_flujo='', columna_flujo=''), pid


def _listar():
    filas, omitidos = [], []
    for ruta in sorted(glob.glob(os.path.join(C.CARPETA_1D, C.PATRON_1D))):
        fila, pid = _fila(ruta)
        if fila is None:
            omitidos.append((os.path.basename(ruta), pid))
        else:
            filas.append(fila)
    return filas, omitidos


def _avisos_entrada(out, sangria='  '):
    """Imprime los avisos de los datos de entrada (los de leer_1d y completar), que antes solo
    quedaban en el .json: por ejemplo el que compara el flujo del 1D con el del cubo."""
    av = [a for a in str(out.get('avisos_entrada', '') or '').split('; ') if a]
    if av:
        print(f"{sangria}avisos de los datos de entrada:")
        for a in av:
            print(f"{sangria}  - {a}")
            

def _informe(m, res, cal, sangria='      '):
    print(textwrap.indent(reporte_completo(m, res, cal, getattr(m, 'intentos', None)), sangria))


def ajustar_uno(plateifu, plantilla=None, cambios=None, enmascarar=None, iniciales=None,
                limites=None, fijar=None, atar=None, secuencia=None, mostrar=None):
    """Ajusta UN objeto probando correcciones sin editar el archivo.

    Parte de lo que haya en AJUSTES[plateifu]; los argumentos que des aquí sustituyen a esa clave.
    Imprime el diagnóstico, guarda figura/json y actualiza resultados.csv. Devuelve un dict con
    'fila', 'modelo', 'resultado' y 'calidad'."""
    candidatos = [f for f in _listar()[0] if f['id'] == plateifu]
    if not candidatos:
        raise FileNotFoundError(f"No hay un '{C.PATRON_1D}' de {plateifu} en '{C.CARPETA_1D}' con z en "
                                "REDSHIFTS.")
    ajustes = dict(C.AJUSTES.get(plateifu, {}))
    explicitos = dict(plantilla=plantilla, cambios=cambios, enmascarar=enmascarar, iniciales=iniciales,
                      limites=limites, fijar=fijar, atar=atar, secuencia=secuencia)
    ajustes.update({k: v for k, v in explicitos.items() if v is not None})
    cfg = _cfg()
    if mostrar is not None:
        cfg['mostrar_figuras'] = bool(mostrar)
    out, (m, res, cal) = procesar_objeto(candidatos[0], cfg, C.CARPETA_SALIDA, _feii(cfg), ajustes=ajustes)
    guardar_resultados([out], C.CARPETA_SALIDA)
    print(f"{plateifu}: {res.plantilla}  chi2red={out['chi2red']}  "
          f"[{'OK' if out['aceptable'] else 'REVISAR'}]")
    _avisos_entrada(out)
    _informe(m, res, cal, sangria='  ')
    print(f"  figura: {out['figura']}")
    return dict(fila=out, modelo=m, resultado=res, calidad=cal)


def main(ids=None):
    ids = list(ids or C.SOLO or [])
    filas, omitidos = _listar()
    for nombre, pid in omitidos:
        print(f"  (omitido {nombre}: {'sin PLATE-IFU en el nombre' if pid is None else f'falta z de {pid} en REDSHIFTS'})")
    if ids:
        existentes = {f['id'] for f in filas}
        for i in ids:
            if i not in existentes:
                print(f"  (no hay datos para {i}: revisa CARPETA_1D / REDSHIFTS)")
        filas = [f for f in filas if f['id'] in ids]
    if not filas:
        print(f"No hay objetos que procesar en '{C.CARPETA_1D}' ({C.PATRON_1D}).")
        return []

    cfg = _cfg()
    feii = _feii(cfg)
    resultados, fallos = [], []
    print(f"Procesando {len(filas)} objeto(s) -> {C.CARPETA_SALIDA}/\n")
    for i, fila in enumerate(filas, 1):
        pid = fila['id']
        print(f"[{i}/{len(filas)}] {pid}  (z = {fila['z']})")
        try:
            out, (m, res, cal) = procesar_objeto(fila, cfg, C.CARPETA_SALIDA, feii, ajustes=C.AJUSTES.get(pid))
        except Exception as e:  # un objeto con problemas no detiene el lote
            fallos.append((pid, str(e)))
            print(f"   ✘ ERROR: {e}")
            if C.VERBOSO:
                traceback.print_exc()
            continue
        resultados.append(out)
        marca = '✔' if out['aceptable'] else '⚠'
        print(f"   {marca} {res.plantilla}  chi2red={out['chi2red']}  "
              f"[{'OK' if out['aceptable'] else 'REVISAR'}]"
              f"{'  (con ajustes manuales)' if pid in C.AJUSTES else ''}")
        if C.VERBOSO or not out['aceptable']:
            _avisos_entrada(out, sangria='      ')
            _informe(m, res, cal)

    guardar_resultados(resultados, C.CARPETA_SALIDA)
    revisar = [r['id'] for r in resultados if not r['aceptable']]
    print(f"\n{len(resultados)} ajustados, {len(revisar)} por revisar, {len(fallos)} con error."
          f"  Salida: {C.CARPETA_SALIDA}/")
    if revisar:
        print("Por revisar: " + ', '.join(revisar))
        print("  -> edita AJUSTES (bloque 4 de tu config) y repite:  agnfit " + revisar[0])
    for pid, msg in fallos:
        print(f"Error en {pid}: {msg}")
    return resultados


def ajustar_fit(ruta, mostrar=None):
    """Ajusta UN objeto descrito en un archivo de control (<IFU>.fit, estilo GALFIT).

    El archivo manda: no se usan AJUSTES ni REDSHIFTS de la configuración (las opciones generales de
    config.py sirven de valores por defecto). Imprime el diagnóstico, guarda figura/json,
    actualiza resultados.csv y escribe <id>_mejor.fit con el mejor ajuste, listo para usarse
    como siguiente archivo de entrada. Devuelve un dict con 'fila', 'modelo', 'resultado',
    'calidad', 'control' y 'mejor'."""
    ctrl = leer_control(ruta)
    cfg = _cfg()
    cfg.update(ctrl.a_cfg())
    if mostrar is not None:
        cfg['mostrar_figuras'] = bool(mostrar)
    fila = ctrl.a_fila(C.CARPETA_1D, C.PATRON_1D)
    dir_salida = ctrl.datos.get('carpeta_salida') or C.CARPETA_SALIDA
    print(f"{ctrl.ifu}  (z = {ctrl.z})  <-  {ruta}")
    for aviso in ctrl.avisos:
        print(f"  aviso: {aviso}")
    out, (m, res, cal) = procesar_objeto(fila, cfg, dir_salida, _feii(cfg), ajustes=ctrl.a_ajustes())
    guardar_resultados([out], dir_salida)
    print(f"{out['id']}: {res.plantilla}  chi2red={out['chi2red']}  "
          f"[{'OK' if out['aceptable'] else 'REVISAR'}]")
    _avisos_entrada(out)
    _informe(m, res, cal, sangria='  ')
    print(f"  figura: {out['figura']}")
    mejor = os.path.join(dir_salida, f"{ctrl.nombre_salida}_mejor.fit")
    escribir_control(ctrl, mejor, m, res,
                     nota=f"Mejor ajuste de {os.path.basename(ruta)}: plantilla {res.plantilla}, "
                          f"chi2red = {out['chi2red']}.\nLos PARAM traen los valores ajustados como "
                          "valores iniciales:\ncopia este archivo y úsalo como siguiente entrada.")
    print(f"  mejor ajuste como archivo de control: {mejor}")
    return dict(fila=out, modelo=m, resultado=res, calidad=cal, control=ctrl, mejor=mejor)


def nuevo_control(ifu, z=None, forzar=False, completo=False):
    """Crea <ifu>.fit (en la carpeta actual): compacto por defecto, o con todas las claves si completo."""
    ruta = f"{ifu}.fit"
    if os.path.exists(ruta) and not forzar:
        raise FileExistsError(f"'{ruta}' ya existe (usa --forzar para sobrescribirlo).")
    if z is None and ifu in C.REDSHIFTS:
        z = C.REDSHIFTS[ifu]
    with open(ruta, 'w', encoding='utf-8') as f:
        f.write(texto_plantilla(ifu, z, completo))
    return ruta


def _expandir(objetivos):
    """Separa los argumentos en archivos de control (.fit, con comodines) e identificadores."""
    fits_, ids = [], []
    for o in objetivos:
        if any(ch in o for ch in '*?['):
            fits_ += sorted(glob.glob(o))
        elif o.lower().endswith('.fit') or os.path.isfile(o):
            fits_.append(o)
        else:
            ids.append(o)
    return fits_, ids


def cli(argv=None):
    """Punto de entrada de la línea de comandos (`agnfit` o `python -m agnfit`)."""
    ap = argparse.ArgumentParser(
        prog='agnfit',
        description='Ajuste conjunto Hα+Hβ de AGN tipo 1',
        epilog='Ejemplos:  agnfit --nuevo 8615-3701 | agnfit 8615-3701.fit | agnfit *.fit | '
               'agnfit --config mi_config.py 8615-3701')
    ap.add_argument('objetivos', nargs='*',
                    help='archivos de control .fit (admite comodines), o PLATE-IFU para el modo '
                         'por lotes (vacío = todos / SOLO)')
    ap.add_argument('--nuevo', metavar='IFU', help='crea IFU.fit con las opciones que se tocan al afinar un ajuste (todo comentado)')
    ap.add_argument('--z', type=float, help='redshift para --nuevo')
    ap.add_argument('--forzar', action='store_true', help='con --nuevo: sobrescribe si ya existe')
    ap.add_argument('--completo', action='store_true', help='con --nuevo: lista TODAS las opciones (por defecto, solo las que se tocan al afinar)')
    ap.add_argument('--config', metavar='ARCHIVO.py', help='archivo de configuración del modo por lotes '
                    '(REDSHIFTS, carpetas, AJUSTES...); ver examples/config_ejemplo.py')
    ap.add_argument('--mostrar', action='store_true', help='abre una ventana con cada ajuste (además de guardar el PNG)')
    args = ap.parse_args(argv)

    if args.config:
        C.cargar_usuario(args.config)
    if args.mostrar:
        C.MOSTRAR_FIGURAS = True
    if not C.MOSTRAR_FIGURAS:
        import matplotlib
        matplotlib.use('Agg')       # sin ventanas: solo se guardan los PNG

    if args.nuevo:
        try:
            print(f"Creado {nuevo_control(args.nuevo, args.z, args.forzar, args.completo)}  "
                  f"-> edítalo y ejecuta:  agnfit {args.nuevo}.fit")
        except FileExistsError as e:
            print(f"Error: {e}")
        return 0

    fits_, ids = _expandir(args.objetivos)
    malos = []
    if fits_:
        for i, f in enumerate(fits_, 1):
            print(f"\n[{i}/{len(fits_)}] {f}")
            try:
                ajustar_fit(f)
            except Exception as e:      # un archivo con problemas no detiene a los demás
                malos.append((f, e))
                print(f"  ✘ ERROR: {e.args[0] if isinstance(e, KeyError) and e.args else e}")
                if C.VERBOSO:
                    traceback.print_exc()
        if malos:
            print(f"\n{len(malos)} archivo(s) con error de {len(fits_)}: "
                  + ', '.join(f for f, _ in malos))
    if ids or not fits_:
        main(ids)
    return 1 if malos else 0


if __name__ == '__main__':
    raise SystemExit(cli())
