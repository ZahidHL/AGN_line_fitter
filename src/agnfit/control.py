"""control.py — Archivo de control por objeto.

Cada objeto se describe en un archivo de texto (<IFU>.fit) con:
    * DATOS    : IFU, REDSHIFT, archivos de entrada, apertura ...
    * MODELO   : PLANTILLA, perfiles (gauss | lorentz), componentes, ventanas, anchos ...
    * AJUSTE   : opciones numéricas y de calidad (n_inicios, umbrales, FeII ...)
    * PARAM    : valor inicial / límites / fijo / atado de cada parámetro
    * MASCARA  : intervalos excluidos del ajuste

Este módulo lee y valida ese archivo (con mensajes de error que indican la línea), lo convierte
en lo que ya entiende el programa (fila, opciones y ajustes del objeto) y puede escribir el
mejor ajuste como un nuevo archivo de control, para iterar como en GALFIT.
"""
from __future__ import annotations

import ast
import difflib
import glob
import math
import operator
import os
import re
import unicodedata
from dataclasses import dataclass, field

from .ajuste import AMPLITUDES
from .catalogo import BASE, PLANTILLAS_BASE
from .componentes import PERFILES
from .pipeline import CFG_DEFECTO


class ControlError(ValueError):
    """Error en un archivo de control (el mensaje indica archivo y línea)."""


# -----------------------------------------------------------------------------
#  Claves reconocidas
# -----------------------------------------------------------------------------
GRUPOS_DELGADAS = ("hb", "oiii", "ha", "nii", "sii", "oi")

# claves de DATOS: nombre -> descripción corta
DATOS = {
    "ifu": "identificador del objeto (PLATE-IFU)",
    "id": "nombre de los archivos de salida (por defecto = IFU)",
    "redshift": "corrimiento al rojo (obligatorio)",
    "espectro": "archivo *_int.fits (por defecto se busca por IFU)",
    "logcube": "archivo LOGCUBE (por defecto se busca por IFU)",
    "columna_flujo": "flux_sum | flux_mean",
    "tipo_flujo": "componente | total",
    "ya_en_reposo": "si/no: el 1D ya está en reposo",
    "spaxels": "apertura: circ:3.0  o  lista 12,13;12,14",
    "carpeta_salida": "carpeta donde se guardan los resultados",
}
ALIAS = {"z": "redshift", "cubo": "logcube", "espectro_1d": "espectro", "apertura": "spaxels"}

# opciones numéricas / de calidad: las de CFG_DEFECTO salvo las que se tratan aparte
_EXCLUIR_CFG = {"plantilla_defecto", "secuencia_auto", "columna_flujo"}
OPCIONES_CFG = {k.lower(): k for k in CFG_DEFECTO if k not in _EXCLUIR_CFG}

MODELO_BASE = [k for k in BASE if k != "nombre"]            # claves de plantilla modificables
CLAVES_MODELO = set(MODELO_BASE) | {"plantilla", "secuencia"}
DIRECTIVAS = {"param", "mascara"}

_TODAS = (set(DATOS) | set(ALIAS) | CLAVES_MODELO | set(OPCIONES_CFG) | DIRECTIVAS)

_SI = {"si", "s", "yes", "y", "true", "t", "1", "on"}
_NO = {"no", "n", "false", "f", "0", "off"}


def _sin_acentos(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def _fmt(x) -> str:
    if isinstance(x, bool):
        return "si" if x else "no"
    if isinstance(x, float):
        return f"{x:.10g}"
    return str(x)


# -----------------------------------------------------------------------------
#  Conversión de valores
# -----------------------------------------------------------------------------
def _bool(txt: str) -> bool:
    t = _sin_acentos(txt.strip().lower())
    if t in _SI:
        return True
    if t in _NO:
        return False
    raise ValueError(f"se esperaba si/no y se leyó '{txt.strip()}'")


def _nums(txt: str, n: int | None = None) -> list:
    partes = [p for p in re.split(r"[,\s]+", txt.strip()) if p]
    try:
        vals = [float(p) for p in partes]
    except ValueError:
        raise ValueError(f"se esperaban números y se leyó '{txt.strip()}'")
    if n is not None and len(vals) != n:
        raise ValueError(f"se esperaban {n} números y se leyeron {len(vals)} ('{txt.strip()}')")
    return vals


def _convertir(txt: str, ejemplo):
    """Convierte el texto al tipo del valor por defecto (`ejemplo`)."""
    t = txt.strip()
    if isinstance(ejemplo, bool):
        return _bool(t)
    if isinstance(ejemplo, int):
        v = _nums(t, 1)[0]
        if v != int(v):
            raise ValueError(f"se esperaba un entero y se leyó '{t}'")
        return int(v)
    if isinstance(ejemplo, float):
        return _nums(t, 1)[0]
    if isinstance(ejemplo, tuple):
        return tuple(_nums(t, len(ejemplo)))
    if isinstance(ejemplo, list):
        if ejemplo and isinstance(ejemplo[0], tuple):
            grupos = [g for g in t.split(";") if g.strip()]
            return [tuple(_nums(g, len(ejemplo[0]))) for g in grupos]
        if ejemplo and isinstance(ejemplo[0], str):
            return [p for p in re.split(r"[,\s]+", t) if p]
        return _nums(t)
    if t.lower() in ("none", "ninguno", "ninguna", "-", ""):
        return None
    return t


# -----------------------------------------------------------------------------
#  Expresiones para 'atar' (evaluador seguro, sin eval)
# -----------------------------------------------------------------------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow}
_FUNCS = {"abs": abs, "min": min, "max": max, "sqrt": math.sqrt}


def _validar_nodo(n):
    if isinstance(n, ast.Expression):
        return _validar_nodo(n.body)
    if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
        _validar_nodo(n.left), _validar_nodo(n.right)
    elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
        _validar_nodo(n.operand)
    elif isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        pass
    elif isinstance(n, ast.Name):
        pass
    elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
        for a in n.args:
            _validar_nodo(a)
    else:
        raise ValueError("solo se permiten números, nombres de parámetros, + - * / ** y "
                         f"{', '.join(_FUNCS)}()")


def _evaluar(n, v):
    if isinstance(n, ast.Expression):
        return _evaluar(n.body, v)
    if isinstance(n, ast.BinOp):
        return _OPS[type(n.op)](_evaluar(n.left, v), _evaluar(n.right, v))
    if isinstance(n, ast.UnaryOp):
        x = _evaluar(n.operand, v)
        return x if isinstance(n.op, ast.UAdd) else -x
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, ast.Name):
        if n.id not in v:
            raise KeyError(f"la expresión usa el parámetro '{n.id}', que no existe en este modelo")
        return v[n.id]
    if isinstance(n, ast.Call):
        return _FUNCS[n.func.id](*[_evaluar(a, v) for a in n.args])
    raise ValueError("expresión no válida")


def compilar_expresion(txt: str):
    """Convierte 'dv_n+50' en una función f(v) (v = dict de parámetros) para 'atar'."""
    try:
        arbol = ast.parse(txt.strip(), mode="eval")
    except SyntaxError:
        raise ValueError(f"expresión no válida: '{txt}'")
    _validar_nodo(arbol)

    def f(v):
        return _evaluar(arbol, v)
    f.expr = txt.strip()
    return f


# -----------------------------------------------------------------------------
#  Estructura leída
# -----------------------------------------------------------------------------
@dataclass
class Control:
    ruta: str = ""
    ifu: str = ""
    id: str = ""
    z: float = 0.0
    datos: dict = field(default_factory=dict)       # espectro, logcube, columna_flujo, ...
    cambios: dict = field(default_factory=dict)     # claves de plantilla (BASE)
    cfg: dict = field(default_factory=dict)         # opciones numéricas / de calidad
    plantilla: str = "auto"
    secuencia: list | None = None
    params: dict = field(default_factory=dict)      # nombre -> {inicial,min,max,fijo,atar}
    mascaras: list = field(default_factory=list)    # [(lam1, lam2), ...]
    avisos: list = field(default_factory=list)

    @property
    def base_dir(self):
        return os.path.dirname(os.path.abspath(self.ruta)) if self.ruta else os.getcwd()

    @property
    def nombre_salida(self):
        return self.id or self.ifu

    # -- rutas ------------------------------------------------------------------
    def _resolver(self, txt):
        if not txt or os.path.exists(txt):
            return txt
        alt = os.path.join(self.base_dir, txt)
        return alt if os.path.exists(alt) else txt

    # -- conversión a lo que entiende el programa ---------------------------------
    def a_fila(self, carpeta_1d, patron_1d):
        ruta_1d = self._resolver(self.datos.get("espectro", ""))
        if not ruta_1d:
            ruta_1d = buscar_1d(self.ifu, carpeta_1d, patron_1d)
        if not os.path.isfile(ruta_1d):
            raise FileNotFoundError(f"[{self.ifu}] no existe el espectro 1D '{ruta_1d}'. "
                                    "Revisa ESPECTRO en el archivo de control.")
        reposo = self.datos.get("ya_en_reposo")
        return dict(id=self.nombre_salida, plateifu=self.ifu, z=repr(self.z), ruta_1d=ruta_1d,
                    ruta_cubo=self._resolver(self.datos.get("logcube", "")),
                    coords=self.datos.get("spaxels", ""),
                    ya_en_reposo="" if reposo is None else ("true" if reposo else "false"),
                    tipo_flujo=self.datos.get("tipo_flujo", ""),
                    columna_flujo=self.datos.get("columna_flujo", ""), plantilla="")

    def a_cfg(self):
        cfg = dict(self.cfg)
        for k in ("plantilla_feii", "carpeta_manga"):
            if cfg.get(k):
                cfg[k] = self._resolver(cfg[k])
        return cfg

    def a_ajustes(self):
        ov = dict(plantilla=self.plantilla)
        cambios = dict(self.cambios)
        if self.ifu:
            cambios["ifu"] = self.ifu
        if cambios:
            ov["cambios"] = cambios
        if self.secuencia:
            ov["secuencia"] = list(self.secuencia)
        if self.mascaras:
            ov["enmascarar"] = list(self.mascaras)
        ini, lim, fij, atar = {}, {}, {}, {}
        for n, p in self.params.items():
            if "inicial" in p:
                ini[n] = p["inicial"]
            if "min" in p:
                lim[n] = (p["min"], p["max"])
            if "fijo" in p:
                fij[n] = p["fijo"]
            if "atar" in p:
                atar[n] = _atar_con_mensaje(n, p["atar"])
        for clave, d in (("iniciales", ini), ("limites", lim), ("fijar", fij), ("atar", atar)):
            if d:
                ov[clave] = d
        return ov


def _atar_con_mensaje(nombre, expr):
    f = compilar_expresion(expr)

    def g(v):
        try:
            return f(v)
        except KeyError as e:
            raise KeyError(f"atar de '{nombre}' = {expr}: {e.args[0]}") from None
    g.expr = f.expr
    return g


def buscar_1d(ifu, carpeta, patron):
    """Busca en `carpeta` el 1D (según `patron`) cuyo nombre contenga exactamente ese IFU."""
    cand = [r for r in sorted(glob.glob(os.path.join(carpeta, patron)))
            if ifu in re.findall(r"\d+-\d+", os.path.basename(r))]
    if not cand:
        raise FileNotFoundError(f"[{ifu}] no hay ningún '{patron}' con ese IFU en '{carpeta}'. "
                                "Indica la ruta con ESPECTRO en el archivo de control.")
    return cand[0]


# -----------------------------------------------------------------------------
#  Lectura
# -----------------------------------------------------------------------------
_LINEA_CLAVE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_NOMBRE_PARAM = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _sugerir(clave):
    cerca = difflib.get_close_matches(clave, sorted(_TODAS), n=3, cutoff=0.6)
    return f" ¿Quisiste decir: {', '.join(c.upper() for c in cerca)}?" if cerca else ""


def leer_control(ruta: str) -> Control:
    """Lee y valida un archivo de control. Lanza ControlError con TODOS los problemas hallados."""
    if not os.path.isfile(ruta):
        raise FileNotFoundError(f"No existe el archivo de control '{ruta}'")
    with open(ruta, encoding="utf-8-sig") as f:
        lineas = f.read().splitlines()

    c, errores = Control(ruta=ruta), []
    vistos, lin_de, fallidas = set(), {}, set()

    def err(n, msg):
        errores.append((n, f"línea {n}: {msg}" if n else msg))

    for n, bruta in enumerate(lineas, 1):
        txt = bruta.split("#", 1)[0].strip()
        if not txt:
            continue
        m = _LINEA_CLAVE.match(txt)
        if m:
            clave, valor = m.group(1).lower(), m.group(2)
            clave = ALIAS.get(clave, clave)
            if clave == "mascara":
                _leer_mascara(c, valor, n, err)
                continue
            if clave in DIRECTIVAS:
                err(n, f"'{clave.upper()}' se escribe sin '=' (por ejemplo: PARAM fwhm_n inicial=350)")
                continue
            if clave not in _TODAS:
                err(n, f"clave desconocida '{m.group(1)}'.{_sugerir(clave)}")
                continue
            if clave in vistos:
                err(n, f"'{clave.upper()}' aparece más de una vez (primera vez en la línea {lin_de[clave]})")
                continue
            vistos.add(clave)
            lin_de[clave] = n
            try:
                _asignar(c, clave, valor)
            except ValueError as e:
                fallidas.add(clave)
                err(n, f"{clave.upper()}: {e}")
            continue
        palabra, _, resto = txt.partition(" ")
        palabra = palabra.lower()
        if palabra == "param":
            _leer_param(c, resto, n, err)
        elif palabra == "mascara":
            _leer_mascara(c, resto, n, err)
        else:
            err(n, f"no se entiende '{txt}'. Usa 'CLAVE = valor', 'PARAM ...' o 'MASCARA ...'.{_sugerir(palabra)}")

    _validar(c, vistos - fallidas, lin_de, err)
    if errores:
        errores.sort(key=lambda e: e[0])
        raise ControlError(f"Errores en '{ruta}':\n  " + "\n  ".join(m for _, m in errores))
    return c


def _asignar(c: Control, clave: str, valor: str):
    if clave in DATOS:
        t = valor.strip()
        if clave == "ifu":
            if not t or " " in t:
                raise ValueError("escribe el identificador sin espacios (por ejemplo 8615-3701)")
            c.ifu = t
        elif clave == "id":
            if not t or re.search(r'[\s/\\]', t):
                raise ValueError("escribe un nombre sin espacios ni barras")
            c.id = t
        elif clave == "redshift":
            c.z = _nums(t, 1)[0]
        elif clave == "ya_en_reposo":
            c.datos[clave] = _bool(t)
        elif clave in ("columna_flujo", "tipo_flujo"):
            c.datos[clave] = _sin_acentos(t.lower())
        elif t:
            c.datos[clave] = t
    elif clave == "plantilla":
        c.plantilla = _sin_acentos(valor.strip().lower())
    elif clave == "secuencia":
        c.secuencia = [p.lower() for p in re.split(r"[,\s]+", valor.strip()) if p]
    elif clave in BASE:
        t_low = valor.strip().lower()
        if clave == "fwhm_n2_max" and t_low in ("none", "ninguno", "ninguna", "-"):
            c.cambios[clave] = None                 # sin tope
        elif clave == "lineas_anchas" and t_low in ("none", "ninguno", "ninguna", "-", ""):
            c.cambios[clave] = []                   # sin componentes anchas
        elif clave in ("puntos_continuo_hb", "puntos_continuo_ha"):
            c.cambios[clave] = None if t_low in ("none", "ninguno", "ninguna", "-", "") else tuple(_nums(valor, 2))
        else:
            c.cambios[clave] = _convertir(valor, BASE[clave])
    elif clave in OPCIONES_CFG:
        orig = OPCIONES_CFG[clave]
        if orig == "rango_residuales":                       # dos números, o 'auto'
            t = valor.strip().lower()
            c.cfg[orig] = None if t in ("auto", "automatico", "automático", "none", "ninguno", "-", "") \
                else tuple(_nums(valor, 2))
            return
        v = _convertir(valor, CFG_DEFECTO[orig])
        if isinstance(v, str):
            v = _sin_acentos(v) if orig in ("medio", "modo_apertura", "residuales") else v
            v = v.lower() if orig in ("medio", "modo_apertura", "residuales") else v
        c.cfg[orig] = v


def _leer_mascara(c, valor, n, err):
    try:
        a, b = _nums(valor, 2)
    except ValueError as e:
        return err(n, f"MASCARA: {e}")
    if a >= b:
        return err(n, f"MASCARA: el primer valor ({_fmt(a)}) debe ser menor que el segundo ({_fmt(b)})")
    c.mascaras.append((a, b))


def _leer_param(c, resto, n, err):
    import shlex
    try:
        tok = shlex.split(resto)
    except ValueError as e:
        return err(n, f"PARAM: comillas sin cerrar ({e})")
    if not tok:
        return err(n, "PARAM: falta el nombre del parámetro (PARAM nombre inicial=… min=… max=…)")
    nombre, p, errores_antes = tok[0], {}, [0]
    _err_original = err

    def err(n_, msg):                      # cuenta los errores de esta línea
        errores_antes[0] += 1
        _err_original(n_, msg)
    if not _NOMBRE_PARAM.match(nombre):
        return err(n, f"PARAM: '{nombre}' no es un nombre de parámetro válido")
    if nombre in c.params:
        return err(n, f"PARAM: '{nombre}' ya se definió antes; junta todo en una sola línea")
    claves_ok = ("inicial", "ini", "min", "max", "lim", "fijo", "atar")
    for i, t in enumerate(tok[1:]):
        if "=" not in t:
            if i == 0:                       # primer valor sin nombre = valor inicial
                try:
                    p["inicial"] = _nums(t, 1)[0]
                except ValueError as e:
                    err(n, f"PARAM {nombre}: {e}")
                continue
            err(n, f"PARAM {nombre}: no se entiende '{t}' (usa clave=valor)")
            continue
        k, _, v = t.partition("=")
        k = k.lower()
        if k not in claves_ok:
            cerca = difflib.get_close_matches(k, claves_ok, n=1)
            err(n, f"PARAM {nombre}: opción desconocida '{k}'."
                   f"{' ¿Quisiste decir ' + cerca[0] + '?' if cerca else ''} "
                   f"Opciones: {', '.join(claves_ok)}")
            continue
        try:
            if k == "atar":
                compilar_expresion(v)
                p["atar"] = v.strip()
            elif k == "lim":
                p["min"], p["max"] = _nums(v, 2)
            elif k in ("inicial", "ini"):
                p["inicial"] = _nums(v, 1)[0]
            else:
                p[k] = _nums(v, 1)[0]
        except ValueError as e:
            err(n, f"PARAM {nombre}: {k}: {e}")
    if ("min" in p) != ("max" in p):
        err(n, f"PARAM {nombre}: da min y max juntos (o ninguno)")
    elif "min" in p and p["min"] >= p["max"]:
        err(n, f"PARAM {nombre}: min ({_fmt(p['min'])}) debe ser menor que max ({_fmt(p['max'])})")
    if "fijo" in p and "atar" in p:
        err(n, f"PARAM {nombre}: no puede ser 'fijo' y 'atar' a la vez")
    if "min" in p and "max" in p:
        for k in ("inicial", "fijo"):
            if k in p and not (p["min"] <= p[k] <= p["max"]):
                err(n, f"PARAM {nombre}: {k}={_fmt(p[k])} está fuera de [{_fmt(p['min'])}, {_fmt(p['max'])}]")
    if not p and errores_antes[0] == 0:
        err(n, f"PARAM {nombre}: no dice qué cambiar (inicial=, min=, max=, fijo= o atar=)")
    c.params[nombre] = p


def _validar(c: Control, vistos, lin_de, err):
    def donde(k):
        return lin_de.get(k, 0)

    if not c.ifu:
        err(0, "falta IFU (identificador del objeto)")
    if "redshift" not in vistos and "redshift" not in lin_de:
        err(0, "falta REDSHIFT (es obligatorio y se escribe a mano para cada objeto)")
    elif "redshift" in vistos and not (0.0 < c.z < 5.0):
        err(donde("redshift"), f"REDSHIFT = {_fmt(c.z)} no es válido (se espera 0 < z < 5)")

    if c.plantilla != "auto" and c.plantilla not in PLANTILLAS_BASE:
        err(donde("plantilla"), f"PLANTILLA '{c.plantilla}' no existe. Opciones: auto, "
                                f"{', '.join(PLANTILLAS_BASE)}")
    for nom in c.secuencia or []:
        if nom not in PLANTILLAS_BASE:
            err(donde("secuencia"), f"SECUENCIA: '{nom}' no es una plantilla. "
                                    f"Opciones: {', '.join(PLANTILLAS_BASE)}")
    if c.cambios.get("fwhm_n2_max") is not None and "fwhm_n2_max" in c.cambios and c.cambios["fwhm_n2_max"] <= 0:
        err(donde("fwhm_n2_max"), "FWHM_N2_MAX debe ser positivo (o ninguno para quitar el tope)")
    if "lineas_anchas" in c.cambios:
        malas = [g for g in c.cambios["lineas_anchas"] if g not in ("hb", "ha")]
        if malas:
            err(donde("lineas_anchas"), f"LINEAS_ANCHAS: {malas} no es válido. Opciones: hb ha (o ninguna)")

    if "continuo" in c.cambios:
        c.cambios["continuo"] = _sin_acentos(str(c.cambios["continuo"]).lower())
        if c.cambios["continuo"] not in ("potencia", "constante", "polinomio", "dos_puntos"):
            err(donde("continuo"), "CONTINUO debe ser potencia, constante, polinomio o dos_puntos")

    tipo_cont = c.cambios.get("continuo", "polinomio")
    if "grado_continuo" in c.cambios:
        g_cont = c.cambios["grado_continuo"]
        if tipo_cont == "dos_puntos" and g_cont not in (0, 1):
            err(donde("grado_continuo"), "GRADO_CONTINUO debe ser 0 (constante) o 1 (recta) con CONTINUO = dos_puntos")
        elif tipo_cont != "dos_puntos" and g_cont not in (1, 2, 3):
            err(donde("grado_continuo"), "GRADO_CONTINUO debe ser 1, 2 o 3")

    if "ancho_anclaje" in c.cambios and c.cambios["ancho_anclaje"] <= 0:
        err(donde("ancho_anclaje"), "ANCHO_ANCLAJE debe ser un valor positivo en Å")

    for k in ("puntos_continuo_hb", "puntos_continuo_ha"):
        if c.cambios.get(k) is not None and c.cambios[k][0] == c.cambios[k][1]:
            err(donde(k), f"{k.upper()}: las dos longitudes de onda deben ser distintas")

    if tipo_cont == "dos_puntos":
        if c.cambios.get("puntos_continuo_hb") is None and c.cambios.get("puntos_continuo_ha") is None:
            err(donde("continuo"), "CONTINUO = dos_puntos requiere definir PUNTOS_CONTINUO_HB y/o PUNTOS_CONTINUO_HA")

    for k in ("perfil_ancha", "perfil_delgadas"):
        if k in c.cambios:
            c.cambios[k] = _sin_acentos(str(c.cambios[k]).lower())
            if c.cambios[k] not in PERFILES:
                err(donde(k), f"{k.upper()} debe ser {' o '.join(PERFILES)}")
    if "n_anchas" in c.cambios and c.cambios["n_anchas"] not in (1, 2, 3):
        err(donde("n_anchas"), "N_ANCHAS debe ser 1, 2 o 3")
    if "n_delgadas" in c.cambios and c.cambios["n_delgadas"] not in (1, 2):
        err(donde("n_delgadas"), "N_DELGADAS debe ser 1 o 2")
    if "lineas_delgadas" in c.cambios:
        malas = [g for g in c.cambios["lineas_delgadas"] if g not in GRUPOS_DELGADAS]
        if malas:
            err(donde("lineas_delgadas"), f"LINEAS_DELGADAS: grupo(s) desconocido(s) {malas}. "
                                          f"Opciones: {' '.join(GRUPOS_DELGADAS)}")
        elif not c.cambios["lineas_delgadas"]:
            err(donde("lineas_delgadas"), "LINEAS_DELGADAS no puede quedar vacía")
    for k in ("ventana_hb", "ventana_ha", "fwhm_delgadas", "ratio_delgadas", "ratio_anchas"):
        if k in c.cambios and c.cambios[k][0] >= c.cambios[k][1]:
            err(donde(k), f"{k.upper()}: el primer valor debe ser menor que el segundo")
    for k in ("fwhm_anchas_lim", "dv_anchas_lim"):
        for par in c.cambios.get(k, []):
            if par[0] >= par[1]:
                err(donde(k), f"{k.upper()}: en cada par el primer valor debe ser menor que el segundo")
    if c.cfg.get("medio") not in (None, "vacio", "aire"):
        err(donde("medio"), "MEDIO debe ser vacio o aire")
    if c.cfg.get("modo_apertura") not in (None, "suma", "promedio"):
        err(donde("modo_apertura"), "MODO_APERTURA debe ser suma, promedio o ninguno")
    if c.datos.get("tipo_flujo") not in (None, "", "componente", "total"):
        err(donde("tipo_flujo"), "TIPO_FLUJO debe ser componente o total")
    if c.cfg.get("residuales") not in (None, "sigma", "flujo"):
        err(donde("residuales"), "RESIDUALES debe ser sigma o flujo")
    if c.cfg.get("rango_residuales") and c.cfg["rango_residuales"][0] >= c.cfg["rango_residuales"][1]:
        err(donde("rango_residuales"), "RANGO_RESIDUALES: el primer valor debe ser menor que el segundo")
    for k in ("n_inicios", "n_mc"):
        if k in c.cfg and c.cfg[k] < 1:
            err(donde(k), f"{k.upper()} debe ser al menos 1")

    # avisos (no son errores)
    if "grado_continuo" in c.cambios and tipo_cont not in ("polinomio", "dos_puntos"):
        c.avisos.append("GRADO_CONTINUO solo se usa con CONTINUO = polinomio o dos_puntos.")
    if c.plantilla != "auto" and c.secuencia:
        c.avisos.append("SECUENCIA se ignora porque PLANTILLA no es 'auto'.")
    if c.plantilla == "auto" and c.cambios:
        c.avisos.append("Con PLANTILLA = auto, las claves del modelo (" + ", ".join(k.upper() for k in c.cambios)
                        + ") se aplican a TODAS las plantillas que se prueban.")
    if c.plantilla == "auto" and c.params:
        c.avisos.append("Con PLANTILLA = auto, los PARAM de parámetros que una plantilla no tiene se "
                        "ignoran en esa plantilla (se anota en el reporte).")


# -----------------------------------------------------------------------------
#  Escritura (mejor ajuste -> nuevo archivo de control)
# -----------------------------------------------------------------------------
def _txt_valor(v) -> str:
    if v is None:
        return "ninguno"
    if isinstance(v, (list, tuple)) and v and all(isinstance(e, (list, tuple)) for e in v):
        return " ; ".join(" ".join(_fmt(x) for x in par) for par in v)
    if isinstance(v, (list, tuple)):
        return " ".join(_fmt(x) for x in v)
    return _fmt(v)


def _fmt6(x) -> str:
    return f"{x:.6g}"


def _linea_param(nombre, p, comentario=""):
    partes = [f"PARAM  {nombre:<14}"]
    if "inicial" in p:
        partes.append(f"inicial={_fmt6(p['inicial'])}")
    if "min" in p:
        partes.append(f"min={_fmt(p['min'])}  max={_fmt(p['max'])}")
    if "fijo" in p:
        partes.append(f"fijo={_fmt(p['fijo'])}")
    if "atar" in p:
        e = p["atar"]
        partes.append(f'atar="{e}"' if " " in e else f"atar={e}")
    s = "  ".join(partes)
    return f"{s:<64}  # {comentario}" if comentario else s


def texto_control(c: Control, m=None, res=None, nota: str = "") -> str:
    """Devuelve el texto de un archivo de control. Con (m, res) lo rellena con el mejor ajuste:
    PLANTILLA = la elegida y un PARAM con el valor ajustado de cada parámetro libre."""
    L = ["# " + "=" * 70, f"#  Archivo de control: {c.ifu}"]
    if nota:
        L += ["#  " + ln for ln in nota.splitlines()]
    L += ["# " + "=" * 70, "", "# ---------- DATOS ----------", f"IFU            = {c.ifu}"]
    if c.id and c.id != c.ifu:
        L.append(f"ID             = {c.id}")
    L.append(f"REDSHIFT       = {_fmt(c.z)}")
    for k in ("espectro", "logcube", "columna_flujo", "tipo_flujo", "ya_en_reposo", "spaxels",
              "carpeta_salida"):
        if k in c.datos:
            L.append(f"{k.upper():<14} = {_txt_valor(c.datos[k])}")

    L += ["", "# ---------- MODELO ----------"]
    plant = res.plantilla if res is not None else c.plantilla
    L.append(f"PLANTILLA      = {plant}")
    if c.secuencia and plant == "auto":
        L.append(f"SECUENCIA      = {' '.join(c.secuencia)}")
    for k in MODELO_BASE:
        if k in c.cambios:
            L.append(f"{k.upper():<14} = {_txt_valor(c.cambios[k])}")

    if c.cfg:
        L += ["", "# ---------- AJUSTE ----------"]
        for k, v in c.cfg.items():
            L.append(f"{k.upper():<14} = {'auto' if (k == 'rango_residuales' and v is None) else _txt_valor(v)}")

    L += ["", "# ---------- PARAMETROS ----------"]
    if m is not None and res is not None:
        libres = list(m.g.libres())
        lazos = {n for n, _, _ in m.g.lazos}
        esc = lambda n: m.escala if n.startswith(AMPLITUDES) else 1.0
        for n in libres:
            p = {k: v for k, v in c.params.get(n, {}).items() if k in ("min", "max")}
            p["inicial"] = float(res.valores[n]) * esc(n)
            err = res.errores.get(n)
            com = f"ajustado ± {_fmt6(float(err) * esc(n))}" if err is not None else "ajustado"
            L.append(_linea_param(n, p, com))
        omitidos = []
        for n, p in c.params.items():
            if n in libres:
                continue
            if n in m.g.p or n in lazos:
                q = {k: v for k, v in p.items() if k in ("fijo", "atar")}
                if q:
                    L.append(_linea_param(n, q))
            else:
                omitidos.append(n)
        if omitidos:
            L.append(f"# omitidos (no existen en la plantilla '{plant}'): {', '.join(omitidos)}")
    else:
        for n, p in c.params.items():
            L.append(_linea_param(n, p))
    for a, b in c.mascaras:
        L.append(f"MASCARA        {_fmt(a)} {_fmt(b)}")
    return "\n".join(L) + "\n"


def escribir_control(c: Control, ruta: str, m=None, res=None, nota: str = "") -> str:
    os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        f.write(texto_control(c, m, res, nota))
    return ruta


# -----------------------------------------------------------------------------
#  Plantilla para empezar (agnfit --nuevo IFU)
# -----------------------------------------------------------------------------
AYUDA_MODELO = {
    "n_anchas": "componentes anchas (1-3); igual en Hα y Hβ",
    "perfil_ancha": "gauss | lorentz",
    "perfil_delgadas": "gauss | lorentz",
    "n_delgadas": "1 o 2 (la 2ª = viento / emisión extendida)",
    "feii": "si/no: incluye FeII (requiere PLANTILLA_FEII)",
    "lineas_delgadas": "grupos de delgadas: hb oiii ha nii sii oi",
    "lineas_anchas": "regiones con componente ancha: hb ha | solo ha | solo hb | ninguna",
    "compartir_forma": "si: un solo ancho/forma para Hα y Hβ; no: independientes",
    "ratio_delgadas": "cotas de Hα/Hβ de las delgadas (caso B = 2.86)",
    "ratio_delgadas_ini": "valor inicial de ese cociente",
    "ratio_anchas": "cotas de Hα/Hβ de las anchas",
    "ratio_anchas_ini": "valor inicial de ese cociente",
    "fwhm_delgadas": "cotas del FWHM de las delgadas (km/s)",
    "dv_delgadas_max": "desplazamiento máximo de las delgadas (km/s); 0 = fijas en reposo",
    "dv_n2_max": "desplazamiento máximo de la 2ª delgada (km/s)",
    "fwhm_anchas_lim": "cotas del FWHM de cada ancha (km/s); un par por componente, separados por ;",
    "fwhm_anchas_ini": "FWHM inicial de cada ancha (km/s)",
    "dv_anchas_lim": "cotas del desplazamiento de cada ancha (km/s); un par por componente",
    "dv_anchas_ini": "desplazamiento inicial de cada ancha (km/s)",
    "ventana_hb": "intervalo ajustado alrededor de Hβ (Å, reposo)",
    "ventana_ha": "intervalo ajustado alrededor de Hα (Å, reposo)",
    "fwhm_n2_max": "tope del FWHM de la 2ª delgada (km/s); la tesis: delgadas < 800 (ninguno = sin tope)",
    "continuo": "potencia | constante | polinomio | dos_puntos",
    "grado_continuo": "0 (constante) o 1 (recta) con dos_puntos; 1-3 con polinomio",
    "puntos_continuo_hb": "dos longitudes de onda (Å) para anclar el continuo en Hβ",
    "puntos_continuo_ha": "dos longitudes de onda (Å) para anclar el continuo en Hα",
    "ancho_anclaje": "ancho (Å) alrededor de cada punto para calcular mediana del flujo",
}
AYUDA_CFG = {
    "medio": "vacio | aire",
    "modo_apertura": "suma | promedio | ninguno (se deduce de la columna de flujo)",
    "flujo_es_componente": "si: el 1D es un componente (QSO/anfitriona); no: espectro total",
    "carpeta_manga": "carpeta de los LOGCUBE",
    "patron_logcube": "patrón de nombre de los LOGCUBE",
    "radio_spax": "radio de la apertura (spaxels) si el 1D no trae RADSPAX",
    "fwhm_inst_defecto": "FWHM instrumental (km/s) si el cubo no trae la LSF",
    "unidad_flujo": "factor del flujo del espectro a erg/s/cm2/Å",
    "H0": "constante de Hubble (km/s/Mpc)",
    "exp_L_vp06": "exponente de L5100 en la masa VP06",
    "coef_ledd": "L_Edd = coef_ledd × M/Msun (erg/s)",
    "mostrar_figuras": "si/no: abrir una ventana con la figura",
    "rango_residuales": "límites del eje Y del panel inferior (dos números) o 'auto' (±5 en sigma)",
    "mostrar_enmascarados": "si/no: dibujar los píxeles enmascarados (cruces grises) en la figura",
    "residuales": "panel inferior: sigma = (datos-modelo)/sigma | flujo = datos-modelo, como la tesis",
    "umbral_chi2red": "chi2 reducido máximo para dar el ajuste por aceptable",
    "umbral_autocorr": "autocorrelación máxima de los residuales",
    "n_inicios": "reinicios aleatorios del optimizador",
    "n_mc": "muestras Monte Carlo para los errores de masa, luminosidad ...",
    "min_cobertura": "fracción mínima de la ventana que debe cubrir el espectro",
    "semilla": "semilla de los reinicios aleatorios",
    "plantilla_feii": "archivo de la plantilla de FeII (2 columnas: λ reposo, flujo)",
    "fwhm_plantilla_feii": "FWHM intrínseco de la plantilla de FeII (km/s)",
    "factor_covarianza": "factor que multiplica el error (spaxels correlacionadas)",
    "bits_malos_mascara": "bits de la máscara del cubo que invalidan un píxel",
    "escala_flujo_cubo": "factor para llevar el cubo a las unidades del 1D",
}


# Lo que de verdad se toca al afinar un ajuste. El resto (constante de Hubble, unidades, bits de
# máscara, ...) se acepta igual si se escribe, pero no se ofrece en la plantilla compacta.
ESENCIAL_DATOS = ("id", "columna_flujo", "carpeta_salida")
ESENCIAL_MODELO = ("perfil_ancha", "perfil_delgadas", "n_anchas", "n_delgadas", "feii", "compartir_forma",
                   "ratio_delgadas", "ratio_delgadas_ini", "ratio_anchas", "ratio_anchas_ini", 
                   "lineas_delgadas", "lineas_anchas", "fwhm_delgadas", "dv_delgadas_max", "dv_n2_max",
                   "dv_anchas_lim", "dv_anchas_ini", "fwhm_n2_max", "ventana_hb", "ventana_ha",
                   "continuo", "grado_continuo", "puntos_continuo_hb", "puntos_continuo_ha", "ancho_anclaje")
ESENCIAL_CFG = ("modo_apertura", "n_inicios", "umbral_chi2red", "factor_covarianza",
                "plantilla_feii", "fwhm_plantilla_feii", "residuales", "rango_residuales")

_DATOS_TXT = {
    "id": "# ID             = nombre-de-salida       # por defecto = IFU (útil para guardar varias pruebas)",
    "espectro": "# ESPECTRO       = graf/archivo_int.fits  # por defecto se busca en CARPETA_1D por IFU",
    "logcube": "# LOGCUBE        = archivo-LOGCUBE.fits   # por defecto se busca por IFU",
    "columna_flujo": "# COLUMNA_FLUJO  = flux_sum               # flux_sum | flux_mean",
    "tipo_flujo": "# TIPO_FLUJO     = componente             # componente | total",
    "ya_en_reposo": "# YA_EN_REPOSO   = no",
    "spaxels": "# SPAXELS        = circ:3.0               # o lista:  12,13;12,14",
    "carpeta_salida": "# CARPETA_SALIDA = ajustes",
}


def texto_plantilla(ifu: str, z: float | None = None, completo: bool = False) -> str:
    """Archivo de control para empezar. Por defecto es COMPACTO: solo lo que se toca al afinar un
    ajuste (todo comentado, con su valor por defecto). Con completo=True lista todas las claves."""
    zt = _fmt(z) if z else "0.0      # <-- ESCRIBE AQUÍ EL REDSHIFT (obligatorio)"
    L = [
        f"#  Archivo de control del ajuste Hα + Hβ — objeto {ifu}",
        "#  Reglas:",
        "#    · Todo lo que sigue a '#' es un comentario.",
        "#    · Ejecuta con:  agnfit " + f"{ifu}.fit",
        "",
        "# ---------- DATOS ----------",
        f"IFU            = {ifu}",
        f"REDSHIFT       = {zt}",
    ]
    L += [t for k, t in _DATOS_TXT.items() if completo or k in ESENCIAL_DATOS]
    L += [
        "",
        "# ---------- MODELO ----------",
        "# PLANTILLA: auto | " + " | ".join(PLANTILLAS_BASE),
        "PLANTILLA      = auto",
        "# SECUENCIA      = comun dos_anchas doble_pico   # solo con PLANTILLA = auto",
    ]
    for k in MODELO_BASE:
        if completo or k in ESENCIAL_MODELO:
            L.append(f"# {k.upper():<18} = {_txt_valor(BASE[k]):<32} # {AYUDA_MODELO.get(k, '')}")
    L += ["", "# ---------- AJUSTE Y FIGURA ----------"]
    for k, orig in OPCIONES_CFG.items():
        if orig == "carpeta_manga" and not completo:
            continue
        if not completo and orig not in ESENCIAL_CFG:
            continue
        val = "auto" if orig == "rango_residuales" else _txt_valor(CFG_DEFECTO[orig])
        L.append(f"# {orig.upper():<18} = {val:<32} # {AYUDA_CFG.get(orig, '')}")
    L += [
        "",
        "# ---------- PARAMETROS ----------",
        "# PARAM nombre  inicial=<valor>  min=<valor> max=<valor>  fijo=<valor>  atar=<expresión>",
        "#   (min y max siempre juntos; fijo y atar no se combinan; el primer número sin nombre = inicial)",
        "# Los flujos (f_*, F_b_*, c0_*, feii_amp_*) van en las unidades del espectro.",
        "#",
        "# PARAM  fwhm_n    inicial=350   min=100  max=800",
        "# PARAM  fwhm_b0   inicial=3500  min=1500 max=6000",
        "# PARAM  dv_n      fijo=0",
        "# PARAM  dv_b0     atar=dv_n",
        "# PARAM  fwhm_b1   atar=2*fwhm_b0",
        "",
        "# MASCARA lam1 lam2     (Å, reposo; una línea por intervalo)",
        "# MASCARA 6540 6552",
        "",
    ]
    return "\n".join(L)