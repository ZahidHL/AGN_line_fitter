"""pipeline.py — Flujo completo de un objeto (leer -> completar -> reposo -> ajustar ->
derivar -> figura/json) y de un lote; guardado de resultados.csv."""
from __future__ import annotations

import csv
import json
import os
import traceback

import numpy as np

from .ajuste import ajustar_con_plantilla, estrategia_auto
from .catalogo import plantilla
from .componentes import PlantillaFeII
from .derivados import derivar
from .io_fits import (LectorCubo, buscar_logcube, completar, coords_circular, leer_1d,
                     obtener_plateifu)
from .preproceso import aplicar_redshift
from .salida import escribir_json, json_detalle, json_resumen
from .visual import graficar


CFG_DEFECTO = dict(
    medio="vacio",            # 'vacio' (MaNGA) | 'aire'
    modo_apertura=None,       # None = deducir de la columna del 1D (flux_sum->suma, flux_mean->promedio)
    columna_flujo=None,       # 'flux_sum' | 'flux_mean' (si el 1D trae ambas; por defecto flux_sum)
    flujo_es_componente=True, # True para QSO/host descompuestos; False para el espectro total
    carpeta_manga=None,       # carpeta donde buscar el LOGCUBE si ruta_cubo está vacía
    patron_logcube="*LOGCUBE.fits*",
    radio_spax=3.0,           # radio [spaxels] de la apertura circular si el 1D no trae RADSPAX
    fwhm_inst_defecto=141.3,  # km/s, si no hay LSF
    unidad_flujo=1e-17,       # erg/s/cm²/Å por unidad de flujo
    H0=70.0,
    exp_L_vp06=0.50,          # (*) la tesis imprime 0.55; VP06 publica 0.50
    coef_ledd=1.5e38,
    plantilla_defecto="auto",   # 'auto' o nombre de plantilla, si la fila no la indica
    secuencia_auto=None,      # lista de plantillas para el modo auto (None = la de catalogo.py)
    mostrar_figuras=False,    # True: plt.show() tras cada ajuste (requiere backend interactivo)
    rango_residuales=None,    # límites del eje Y del panel inferior; None = automático (±5 en sigma)
    residuales="sigma",       # panel inferior: "sigma" = (datos−modelo)/σ ; "flujo" = datos−modelo (como la tesis)
    umbral_chi2red=2.0,
    umbral_autocorr=0.25,     # autocorrelación lag-1 de residuales; súbelo si tu ruido está correlacionado
    n_inicios=3,
    n_mc=200,
    min_cobertura=0.7,
    semilla=0,
    plantilla_feii=None,      # ruta a un archivo de 2 columnas (λ_reposo, flujo)
    fwhm_plantilla_feii=900.0,
    factor_covarianza=1.0,
    bits_malos_mascara=(1 << 0) | (1 << 10),
    escala_flujo_cubo=1.0,
)


def _bool(x):
    return str(x).strip().lower() in ("1", "true", "si", "sí", "yes", "y", "t")


def _coords(txt):
    """'12,13;12,14' -> [(12,13),(12,14)];  'circ:3.0' -> ('circ', 3.0);  '' -> None"""
    txt = str(txt or "").strip()
    if not txt:
        return None
    if txt.lower().startswith("circ"):
        return ("circ", float(txt.split(":")[1]) if ":" in txt else None)
    return [tuple(int(t) for t in par.split(",")) for par in txt.split(";") if par.strip()]


def leer_tabla_objetos(ruta):
    with open(ruta, newline="", encoding="utf-8") as f:
        return [{k: (v or "").strip() for k, v in fila.items()} for fila in csv.DictReader(f)]


def procesar_objeto(fila: dict, cfg: dict, dir_salida: str, feii=None, ajustes=None):
    """Procesa un objeto. Devuelve (fila_resultado, (modelo, resultado, calidad)).

    ajustes: correcciones manuales de este objeto (ver ajuste.aplicar_ajustes_manuales):
        plantilla, cambios, enmascarar, iniciales, limites, fijar, atar, secuencia."""
    cfg = {**CFG_DEFECTO, **cfg}
    oid = fila["id"]
    if not fila.get("z"):
        raise ValueError(f"[{oid}] Falta z: debe introducirse a mano para cada objeto.")
    z = float(fila["z"])

    columna = fila.get("columna_flujo") or cfg["columna_flujo"]
    esp = leer_1d(fila["ruta_1d"], id=oid, columna_flujo=columna)
    if fila.get("ya_en_reposo", "") != "":          # la tabla puede imponerlo; el CSV manda si se rellena
        esp.en_reposo = _bool(fila["ya_en_reposo"])

    # --- LOGCUBE original: ruta explícita o búsqueda por PLATE-IFU (como qcode.py)
    cubo = coords = None
    ruta_cubo = fila.get("ruta_cubo", "")
    if not ruta_cubo and cfg.get("carpeta_manga"):
        plateifu = fila.get("plateifu") or obtener_plateifu(oid) or obtener_plateifu(fila["ruta_1d"])
        ruta_cubo = buscar_logcube(plateifu, cfg["carpeta_manga"], cfg["patron_logcube"])
    if ruta_cubo:
        cubo = LectorCubo(ruta_cubo, bits_malos=cfg["bits_malos_mascara"],
                          escala_flujo=cfg["escala_flujo_cubo"],
                          factor_covarianza=cfg["factor_covarianza"])
        coords = _coords(fila.get("coords"))
        if coords is None or (isinstance(coords, tuple) and coords[0] == "circ"):
            radio = (coords[1] if coords else None) or esp.meta.get("radio_spax") or cfg["radio_spax"]
            coords = coords_circular(*cubo.forma(), radio=float(radio))   # misma apertura que qcode.py
    tipo = (fila.get("tipo_flujo") or "").lower()
    es_comp = (tipo == "componente") if tipo else cfg["flujo_es_componente"]
    try:
        esp = completar(esp, z, cubo, coords, cfg["modo_apertura"], cfg["fwhm_inst_defecto"],
                        flujo_es_componente=es_comp)
    finally:
        if cubo is not None:
            cubo.cerrar()
    if "z_header" in esp.meta and abs(esp.meta["z_header"] - z) > 0.005:
        esp.avisos.append(f"z manual={z} difiere del del encabezado ({esp.meta['z_header']}).")
    esp = aplicar_redshift(esp, z, ya_en_reposo=esp.en_reposo)

    ov = dict(ajustes or {})
    if cfg.get("secuencia_auto") and "secuencia" not in ov:
        ov["secuencia"] = cfg["secuencia_auto"]
    pl = ov.get("plantilla") or fila.get("plantilla") or cfg["plantilla_defecto"]
    intentos = []
    if pl == "auto":
        m, res, cal, intentos = estrategia_auto(esp, cfg, feii, ov=ov)
    else:
        m, res, cal = ajustar_con_plantilla(esp, plantilla(pl, **(ov.get("cambios") or {})),
                                            cfg, feii, ov)

    m.intentos = intentos      # para el reporte del modo automático
    der, der_err = derivar(m, res, z, cfg, n_mc=cfg["n_mc"])

    os.makedirs(dir_salida, exist_ok=True)
    fig = graficar(m, res, os.path.join(dir_salida, f"{oid}_ajuste.png"), titulo=oid,
                   mostrar=cfg["mostrar_figuras"],
                   rango_residuales=(tuple(cfg["rango_residuales"]) if cfg.get("rango_residuales") else None),
                   residuales=cfg.get("residuales", "sigma"))
    escribir_json(os.path.join(dir_salida, f"{oid}_parametros.json"),
                  json_resumen(oid, z, m, res, cal, der, der_err, ov, cfg))
    escribir_json(os.path.join(dir_salida, f"{oid}_detalle_tecnico.json"),
                  json_detalle(oid, m, res, cal, esp, intentos, cfg))

    out = {"id": oid, "z": z, "plantilla": res.plantilla, "chi2red": round(res.chi2red, 3),
           "aceptable": cal["aceptable"], "revisar": "; ".join(cal["avisos"] + cal["criticos"]),
           "snr_hb": m.reg["hb"].snr if "hb" in m.reg else "", "snr_ha": m.reg["ha"].snr if "ha" in m.reg else "",
           "avisos_entrada": "; ".join(esp.avisos),
           "ajustes_manuales": "; ".join(cal.get("notas_manuales", [])), "figura": fig}
    for k, v in der.items():
        out[k] = v
        if k in der_err and np.isfinite(der_err[k]):
            out[k + "_err"] = der_err[k]
    return out, (m, res, cal)


def guardar_resultados(filas, dir_salida):
    """Escribe resultados.csv FUSIONANDO por id: re-ajustar un objeto sustituye su fila y deja
    intactas las de los demás."""
    os.makedirs(dir_salida, exist_ok=True)
    ruta = os.path.join(dir_salida, "resultados.csv")
    previas = {}
    if os.path.exists(ruta):
        with open(ruta, newline="", encoding="utf-8") as f:
            previas = {r["id"]: r for r in csv.DictReader(f)}
    for fila in filas:
        previas[str(fila["id"])] = fila
    if not previas:
        return ruta
    claves = list(dict.fromkeys(k for f in previas.values() for k in f))
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=claves)
        w.writeheader()
        w.writerows(previas.values())
    return ruta


def procesar_lote(ruta_objetos, cfg=None, dir_salida="resultados"):
    cfg = {**CFG_DEFECTO, **(cfg or {})}
    feii = (PlantillaFeII.desde_archivo(cfg["plantilla_feii"], cfg["fwhm_plantilla_feii"])
            if cfg.get("plantilla_feii") else None)
    filas, fallos = [], []
    for fila in leer_tabla_objetos(ruta_objetos):
        try:
            out, _ = procesar_objeto(fila, cfg, dir_salida, feii,
                                     ajustes=(cfg.get("ajustes") or {}).get(fila["id"]))
            filas.append(out)
            print(f"[ok] {fila['id']}: {out['plantilla']} chi2red={out['chi2red']}"
                  f"{'' if out['aceptable'] else '  <-- REVISAR'}")
        except Exception as e:  # noqa: BLE001  (un objeto malo no debe tirar el lote)
            fallos.append({"id": fila.get("id", "?"), "error": str(e)})
            print(f"[ERROR] {fila.get('id', '?')}: {e}")
            traceback.print_exc()
    guardar_resultados(filas, dir_salida)
    if fallos:
        with open(os.path.join(dir_salida, "fallos.json"), "w", encoding="utf-8") as f:
            json.dump(fallos, f, indent=2, ensure_ascii=False)
    return filas, fallos
