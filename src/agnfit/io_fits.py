"""io_fits.py — Lectura del 1D (*_int.fits), del LOGCUBE de MaNGA y completado de
error / máscara / resolución instrumental."""
from __future__ import annotations

import glob
import os
import re

import numpy as np

from .espectro import Espectro, C_KMS, FWHM_SIGMA

try:
    from astropy.io import fits
except ImportError:  # pragma: no cover
    fits = None


def _requiere_astropy():
    if fits is None:
        raise ImportError("Se necesita astropy para leer .fits: pip install astropy")


# Nombres habituales (en mayúsculas) de columnas / extensiones.
NOMBRES = {
    "lam": ["WAVE_OBS", "LAMBDA_OBS", "WAVE", "LAMBDA", "WAVELENGTH", "LAM", "LOGLAM"],
    "lam_rest": ["WAVE_REST", "LAMBDA_REST"],
    "flux": ["FLUX", "FLUJO", "F"],
    "flux_ap": ["FLUX_SUM", "FLUX_MEAN"],     # salida de qcode.py
    "err": ["ERR", "ERROR", "FLUX_ERR", "NOISE", "SIGMA", "STDEV"],
    "ivar": ["IVAR"],
    "mask": ["MASK", "FLAG", "FLAGS"],
    "lsf": ["LSF", "LSFPOST", "LSFPRE", "DISP"],
}

# Claves del encabezado que escribe qcode.py -> clave en Espectro.meta
CLAVES_HEADER = (("z_header", ("Z", "REDSHIFT", "Z_HELIO")), ("n_spax", ("NSPAX",)),
                 ("radio_spax", ("RADSPAX",)), ("archivo_origen", ("ORIGFILE",)))


# --------------------------------------------------------------------------- #
# Identificación de archivos (misma lógica que qcode.py)
# --------------------------------------------------------------------------- #
def obtener_plateifu(nombre, conocidos=None):
    """Extrae 'PLATE-IFU' (p. ej. '8615-3701') de cualquier nombre que lo contenga."""
    candidatos = re.findall(r"\d+-\d+", os.path.basename(str(nombre)))
    for c in candidatos:
        if conocidos and c in conocidos:
            return c
    return candidatos[0] if candidatos else None


def buscar_logcube(plateifu, carpeta=".", patron="*LOGCUBE.fits*"):
    """Busca en `carpeta` el LOGCUBE cuyo nombre contenga exactamente el PLATE-IFU."""
    candidatos = [r for r in glob.glob(os.path.join(carpeta, patron))
                  if plateifu in re.findall(r"\d+-\d+", os.path.basename(r))]
    if not candidatos:
        raise FileNotFoundError(f"No hay ningún '{patron}' con {plateifu} en {carpeta}")
    return sorted(candidatos)[0]


def coords_circular(ny, nx, radio=3.0, centro=None):
    """Spaxels (ix, iy) de la apertura circular de qcode.py: centro (ny//2, nx//2), r <= radio."""
    cy, cx = centro if centro is not None else (ny // 2, nx // 2)
    yy, xx = np.mgrid[0:ny, 0:nx]
    iy, ix = np.nonzero(np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) <= radio)
    return np.column_stack([ix, iy])


# --------------------------------------------------------------------------- #
# Lector del espectro 1D
# --------------------------------------------------------------------------- #
def _lam_desde_wcs(hdr, n, log=None):
    """λ desde las palabras clave WCS lineales (CRVAL1/CRPIX1/CDELT1 o CD1_1)."""
    if "CRVAL1" not in hdr:
        return None
    cdelt = hdr.get("CDELT1", hdr.get("CD1_1"))
    if cdelt is None:
        return None
    crval, crpix = hdr["CRVAL1"], hdr.get("CRPIX1", 1.0)
    x = crval + (np.arange(n) + 1 - crpix) * cdelt
    es_log = log if log is not None else (
        hdr.get("DC-FLAG", 0) == 1 or "LOG" in str(hdr.get("CTYPE1", "")).upper())
    return 10.0 ** x if es_log else x


def _err_desde_ivar(ivar):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ivar > 0, 1.0 / np.sqrt(ivar), np.nan)


def _meta_desde_header(hdr, meta):
    for destino, claves in CLAVES_HEADER:
        if destino in meta:
            continue
        for k in claves:
            if k in hdr:
                meta[destino] = float(hdr[k]) if destino in ("z_header", "radio_spax") else hdr[k]
                break
    if "n_spax" in meta:
        meta["n_spax"] = int(meta["n_spax"])


def _desde_tabla(t, columna_flujo=None):
    cols = {c.upper(): c for c in t.columns.names}

    def col(clave):
        for n in NOMBRES[clave]:
            if n in cols:
                return n, np.asarray(t.data[cols[n]], dtype=float).ravel()
        return None, None

    prov, avisos, meta, en_reposo = {}, [], {}, False

    # --- λ: se prefiere la observada (para aplicar luego el z manual sin ambigüedad)
    nl, lam = col("lam")
    if lam is not None and nl == "LOGLAM":
        lam = 10.0 ** lam
    if lam is None:
        nl, lam = col("lam_rest")
        if lam is not None:
            en_reposo = True
            avisos.append("El archivo solo trae λ en reposo: el flujo NO se reescala por (1+z); "
                          "las luminosidades quedarían subestimadas ~(1+z).")
    prov["lam"] = f"1d:tabla[{nl}]" if lam is not None else None

    # --- flujo
    if columna_flujo:
        cf = str(columna_flujo).upper()
        if cf not in cols:
            raise ValueError(f"No existe la columna {columna_flujo!r}; hay {list(cols)}")
        nf, flux = cf, np.asarray(t.data[cols[cf]], dtype=float).ravel()
    else:
        nf, flux = col("flux")
        if flux is None:
            presentes = [n for n in NOMBRES["flux_ap"] if n in cols]
            if presentes:
                nf, flux = presentes[0], np.asarray(t.data[cols[presentes[0]]], dtype=float).ravel()
                if len(presentes) > 1:
                    avisos.append(f"El archivo trae {presentes}; se usó {presentes[0]}. "
                                  "Elige con columna_flujo (flux_sum = integrado, flux_mean = promedio).")
    if flux is None:
        raise ValueError(f"No encontré columna de flujo en {list(cols)}")
    prov["flux"] = f"1d:tabla[{nf}]"
    if nf.endswith("SUM"):
        meta["modo_apertura"] = "suma"
    elif nf.endswith("MEAN"):
        meta["modo_apertura"] = "promedio"

    ne, err = col("err")
    ni, ivar = col("ivar")
    if err is None and ivar is not None:
        err, ne = _err_desde_ivar(ivar), "IVAR"
    prov["err"] = f"1d:tabla[{ne}]" if err is not None else None
    nm, m = col("mask")
    mask = (m == 0) if m is not None else None
    prov["mask"] = f"1d:tabla[{nm}]" if m is not None else None
    nlsf, lsf = col("lsf")
    prov["lsf"] = f"1d:tabla[{nlsf}]" if lsf is not None else None

    _meta_desde_header(t.header, meta)
    return Espectro(lam=lam, flux=flux, err=err, mask=mask, lsf_sigma_A=lsf,
                    en_reposo=en_reposo, procedencia=prov, avisos=avisos, meta=meta)


def _desde_imagenes(h, ext_flujo, log_lam):
    nombres = {hdu.name.upper(): i for i, hdu in enumerate(h) if hdu.data is not None}
    if ext_flujo is not None:
        i = h.index_of(ext_flujo)
    else:
        i = next((nombres[n] for n in NOMBRES["flux"] if n in nombres), None)
        if i is None:
            i = next((j for j, hdu in enumerate(h) if hdu.data is not None), None)
        if i is None:
            raise ValueError("El archivo FITS no contiene datos.")
    data = np.squeeze(np.asarray(h[i].data, dtype=float))
    if data.ndim != 1:
        raise ValueError(
            f"La extensión {h[i].name!r} tiene forma {data.shape}: no es un espectro 1D "
            "(¿es un cubo?). Indica la extensión correcta con ext_flujo.")
    flux, n = data, len(data)
    prov = {"flux": f"1d:ext[{h[i].name}]"}

    lam = _lam_desde_wcs(h[i].header, n, log_lam)
    if lam is None:
        lam = _lam_desde_wcs(h[0].header, n, log_lam)
    prov["lam"] = "1d:wcs" if lam is not None else None

    def otra(clave):
        for nom in NOMBRES[clave]:
            if nom in nombres and nombres[nom] != i:
                d = np.squeeze(np.asarray(h[nombres[nom]].data, dtype=float))
                if d.ndim == 1 and len(d) == n:
                    return nom, d
        return None, None

    if lam is None:
        nl, l = otra("lam")
        if l is not None:
            lam = 10.0 ** l if nl == "LOGLAM" else l
            prov["lam"] = f"1d:ext[{nl}]"
    ne, err = otra("err")
    if err is None:
        ni, iv = otra("ivar")
        if iv is not None:
            err, ne = _err_desde_ivar(iv), "IVAR"
    prov["err"] = f"1d:ext[{ne}]" if err is not None else None
    nm, m = otra("mask")
    mask = (m == 0) if m is not None else None
    prov["mask"] = f"1d:ext[{nm}]" if m is not None else None
    nlsf, lsf = otra("lsf")
    prov["lsf"] = f"1d:ext[{nlsf}]" if lsf is not None else None
    meta = {}
    _meta_desde_header(h[i].header, meta)
    return Espectro(lam=lam, flux=flux, err=err, mask=mask, lsf_sigma_A=lsf, procedencia=prov, meta=meta)


def leer_1d(ruta, ext_flujo=None, log_lam=None, id="", columna_flujo=None):
    """Lee un espectro 1D .fits (tabla de qcode.py, otra tabla, o imágenes 1D).

    columna_flujo: 'flux_sum' | 'flux_mean' (o cualquier columna) para tablas con varias.
    """
    _requiere_astropy()
    with fits.open(ruta, memmap=True) as h:
        tabla = next((x for x in h if isinstance(x, (fits.BinTableHDU, fits.TableHDU))), None)
        esp = (_desde_tabla(tabla, columna_flujo) if tabla is not None
               else _desde_imagenes(h, ext_flujo, log_lam))
        _meta_desde_header(h[0].header, esp.meta)   # por si Z está en el primario
    esp.id = id or str(ruta)
    esp.procedencia["archivo_1d"] = str(ruta)
    return esp


# --------------------------------------------------------------------------- #
# Lector perezoso del LOGCUBE
# --------------------------------------------------------------------------- #
class LectorCubo:
    """Acceso perezoso a un LOGCUBE de MaNGA (FLUX/IVAR/MASK/WAVE/LSF…).

    Los arreglos 3D tienen forma (n_lam, ny, nx). `coords` son pares (ix, iy) en
    índices 0-based de columna y fila (ver `coords_circular`).

    bits_malos: bits de la máscara que invalidan un píxel. Por defecto NOCOV (bit 0) y
        DONOTUSE (bit 10); verifica contra el datamodel de tu versión del cubo.
    escala_flujo: factor multiplicativo para llevar el cubo a las unidades del 1D.
    factor_covarianza: corrección multiplicativa del error para aperturas (los spaxels
        vecinos están correlacionados y sumar varianzas lo subestima). 1.0 = sin corrección.
    """

    DEFECTO = {"flux": ["FLUX"], "ivar": ["IVAR"], "mask": ["MASK"],
               "wave": ["WAVE"], "lsf": ["LSFPOST", "LSFPRE", "DISP"]}

    def __init__(self, ruta, nombres=None, bits_malos=(1 << 0) | (1 << 10),
                 escala_flujo=1.0, factor_covarianza=1.0):
        _requiere_astropy()
        self.ruta = str(ruta)
        self.h = fits.open(ruta, memmap=True)
        self.nombres = {**self.DEFECTO, **(nombres or {})}
        self.bits_malos, self.escala, self.fcov = int(bits_malos), escala_flujo, factor_covarianza

    def cerrar(self):
        self.h.close()

    def _hdu(self, clave, obligatorio=False):
        presentes = {hdu.name.upper(): hdu for hdu in self.h}
        for n in self.nombres[clave]:
            if n.upper() in presentes:
                return presentes[n.upper()]
        if clave == "flux" and len(self.h) > 1:   # como en tu código: FLUX = hdul[1]
            return self.h[1]
        if obligatorio:
            raise KeyError(f"El cubo no tiene extensión para '{clave}' (busqué {self.nombres[clave]}).")
        return None

    def forma(self):
        """(ny, nx) del cubo."""
        return tuple(self._hdu("flux", obligatorio=True).data.shape[1:])

    def extraer(self, coords, modo="suma"):
        """Extrae λ, flujo, error, máscara y LSF de una o varias spaxels.

        modo='suma' suma flujos (apertura integrada, como flux_sum); 'promedio' promedia
        (flux_mean). Debe coincidir con la columna del 1D que se vaya a ajustar.
        Si en algún λ hay spaxels inválidas, la varianza se reescala suponiendo que las
        inválidas tendrían la varianza media de las válidas.
        """
        coords = np.atleast_2d(np.asarray(coords, dtype=int))
        xs, ys = coords[:, 0], coords[:, 1]
        N = len(xs)
        hf = self._hdu("flux", obligatorio=True)
        ny, nx = hf.data.shape[1:]
        if xs.min() < 0 or ys.min() < 0 or xs.max() >= nx or ys.max() >= ny:
            raise ValueError(f"Coordenadas fuera del cubo (nx={nx}, ny={ny}).")
        flux = np.asarray(hf.data[:, ys, xs], dtype=float) * self.escala
        hi = self._hdu("ivar", obligatorio=True)
        ivar = np.asarray(hi.data[:, ys, xs], dtype=float) / self.escala ** 2
        bueno = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
        hm = self._hdu("mask")
        if hm is not None:
            m = np.asarray(hm.data[:, ys, xs]).astype(np.int64)
            bueno &= (m & self.bits_malos) == 0
        n_b = bueno.sum(axis=1)
        nn = np.maximum(n_b, 1)
        f = np.where(bueno, flux, 0.0)
        var_i = np.where(bueno, 1.0 / np.where(ivar > 0, ivar, 1.0), 0.0)
        if modo == "suma":
            f1, var = f.sum(axis=1), var_i.sum(axis=1) * (N / nn)
        elif modo == "promedio":
            f1, var = f.sum(axis=1) / nn, var_i.sum(axis=1) / nn ** 2
        else:
            raise ValueError("modo debe ser 'suma' o 'promedio'.")
        out = {"lam": np.asarray(self._hdu("wave", obligatorio=True).data, dtype=float),
               "flux": f1, "err": np.sqrt(var) * self.fcov, "mask": n_b > 0,
               "n_spaxels": N, "n_buenos": n_b}
        hl = self._hdu("lsf")
        out["lsf_sigma_A"] = (np.nanmean(np.asarray(hl.data[:, ys, xs], dtype=float), axis=1)
                              if hl is not None else None)
        return out


# --------------------------------------------------------------------------- #
# Completador
# --------------------------------------------------------------------------- #
def estimar_ruido(flux):
    """σ por píxel a partir de la segunda diferencia (var(Δ²) = 6σ² para ruido blanco)."""
    f = flux[np.isfinite(flux)]
    d = np.diff(f, 2)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(6.0)


def completar(esp, z, cubo=None, coords=None, modo=None, fwhm_inst_defecto=141.3,
              tol_lam=0.5, tol_flujo=0.05, flujo_es_componente=False):
    """Completa un Espectro mínimo con la info del cubo (si hay) o con respaldos.

    modo: 'suma' | 'promedio'. Por defecto se deduce de la columna del 1D (flux_sum/flux_mean).
    flujo_es_componente: True si el 1D es un componente descompuesto (QSO/host): su flujo
        debe ser <= el del cubo original, y el error del IVAR es solo una aproximación.
    fwhm_inst_defecto: FWHM instrumental [km/s] si no hay LSF en 1D ni en cubo
        (141.3 km/s ≈ σ=60 km/s, valor de MaNGA citado en la tesis).
    """
    esp = esp.copia()
    modo = modo or esp.meta.get("modo_apertura", "suma")
    ext = cubo.extraer(coords, modo) if (cubo is not None and coords is not None) else None
    if cubo is not None and coords is None:
        esp.avisos.append("Se dio un cubo pero no coordenadas: no se extrae nada del cubo.")
    prov = esp.procedencia
    prov["modo_apertura"] = modo

    # --- longitud de onda
    if esp.lam is None:
        if ext is None:
            raise ValueError("El 1D no trae λ y no hay cubo+coordenadas para tomarla.")
        esp.lam, prov["lam"] = ext["lam"], "cubo:WAVE"
    n = len(esp.lam)
    if len(esp.flux) != n:
        raise ValueError(f"flujo ({len(esp.flux)}) y λ ({n}) no coinciden.")
    if ext is not None:
        if len(ext["lam"]) != n:
            raise ValueError("El 1D y el cubo no tienen el mismo muestreo espectral "
                             f"({n} vs {len(ext['lam'])} píxeles).")
        lam_cmp = esp.lam * (1.0 + z) if esp.en_reposo else esp.lam  # comparar en el marco observado
        dl = np.nanmax(np.abs(ext["lam"] - lam_cmp))
        if dl > tol_lam:
            esp.avisos.append(f"λ del 1D y del cubo difieren hasta {dl:.2f} Å.")
        n_meta = esp.meta.get("n_spax")
        if n_meta is not None and int(n_meta) != ext["n_spaxels"]:
            esp.avisos.append(f"El 1D integró {n_meta} spaxels (NSPAX) y las coordenadas dan "
                              f"{ext['n_spaxels']}: la apertura no coincide.")
        ok = ext["mask"] & np.isfinite(esp.flux) & (np.abs(ext["flux"]) > 0)
        if ok.sum() > 10:
            r = float(np.median(esp.flux[ok] / ext["flux"][ok]))
            if flujo_es_componente:
                if r > 1 + tol_flujo or r < 0:
                    esp.avisos.append(f"Flujo 1D/cubo = {r:.3f}: un componente no debería superar "
                                      f"al total. ¿Coordenadas o modo ('{modo}') distintos?")
            elif abs(r - 1) > tol_flujo:
                esp.avisos.append(f"El flujo 1D/cubo vale {r:.3f}: ¿coordenadas o modo "
                                  f"('{modo}') distintos a los usados al extraer el 1D?")
        buenos = ext["n_buenos"][ext["mask"]]
        if buenos.size and np.median(buenos) < 0.95 * ext["n_spaxels"]:
            esp.avisos.append(f"Mediana de {np.median(buenos):.0f}/{ext['n_spaxels']} spaxels válidas "
                              "por píxel espectral: error reescalado, flujo posiblemente sesgado.")

    # --- error
    if esp.err is None:
        if ext is not None:
            esp.err, prov["err"] = ext["err"], f"cubo:IVAR(modo={modo})"
            if flujo_es_componente:
                esp.avisos.append("Error tomado del IVAR del cubo ORIGINAL (ruido del espectro total) "
                                  "y aplicado al componente descompuesto: es una aproximación.")
        else:
            esp.err = np.full(n, estimar_ruido(esp.flux))
            prov["err"] = "estimado:segunda_diferencia"
            esp.avisos.append("Error ESTIMADO del propio flujo (no hay IVAR): χ² aproximado.")

    # --- máscara
    if esp.mask is None:
        if ext is not None:
            esp.mask, prov["mask"] = ext["mask"].copy(), "cubo:MASK"
        else:
            esp.mask, prov["mask"] = np.ones(n, bool), "respaldo:isfinite"
    esp.mask = np.asarray(esp.mask, bool) & np.isfinite(esp.flux) & np.isfinite(esp.err) & (esp.err > 0)

    # --- resolución instrumental
    lsf = esp.lsf_sigma_A
    if lsf is None and ext is not None and ext["lsf_sigma_A"] is not None:
        lsf, prov["lsf"] = ext["lsf_sigma_A"], "cubo:LSF"
    lam_obs = esp.lam * (1.0 + z) if esp.en_reposo else esp.lam
    if lsf is not None and len(lsf) == n and np.any(np.isfinite(lsf)):
        esp.fwhm_inst_kms = C_KMS * FWHM_SIGMA * np.asarray(lsf, float) / lam_obs
        bad = ~np.isfinite(esp.fwhm_inst_kms)
        esp.fwhm_inst_kms[bad] = np.nanmedian(esp.fwhm_inst_kms)
    else:
        esp.fwhm_inst_kms = np.full(n, float(fwhm_inst_defecto))
        prov["lsf"] = f"defecto:{fwhm_inst_defecto} km/s"
        esp.avisos.append(f"Resolución instrumental por defecto ({fwhm_inst_defecto} km/s).")
    esp.validar()
    return esp
