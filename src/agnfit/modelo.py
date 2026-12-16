"""modelo.py — GestorParametros (valores, cotas, fijos, atados) y Modelo conjunto Hβ+Hα."""
from __future__ import annotations

import numpy as np

from .catalogo import LINEAS, REGION_DE_LINEA, ENTRADAS, LINEA_ANCHA
from .componentes import PERFILES, perfil_gauss, ley_potencia


class GestorParametros:
    """Única fuente de verdad de los parámetros: valor, límites, libre/fijo y atados."""

    def __init__(self):
        self.p: dict[str, dict] = {}
        self.lazos: list[tuple] = []  # (nombre, función(dict valores) -> valor, descripción)

    def add(self, nombre, valor, lo, hi, libre=True):
        if nombre in self.p:
            return
        self.p[nombre] = dict(valor=float(valor), lo=float(lo), hi=float(hi), libre=bool(libre))

    def atar(self, nombre, fn, descripcion=""):
        self.lazos.append((nombre, fn, descripcion))

    def poner(self, nombre, valor):
        """Fija el valor inicial (recortado a los límites) de un parámetro existente."""
        if nombre in self.p:
            q = self.p[nombre]
            q["valor"] = float(np.clip(valor, q["lo"], q["hi"]))

    def libres(self):
        return [n for n, q in self.p.items() if q["libre"]]

    def vector_inicial(self):
        return np.array([self.p[n]["valor"] for n in self.libres()])

    def limites(self):
        L = self.libres()
        return (np.array([self.p[n]["lo"] for n in L]), np.array([self.p[n]["hi"] for n in L]))

    def valores(self, x):
        v = {n: q["valor"] for n, q in self.p.items()}
        for n, xi in zip(self.libres(), x):
            v[n] = float(xi)
        for nombre, fn, _ in self.lazos:
            v[nombre] = fn(v)
        return v

    def restricciones(self):
        return [d for _, _, d in self.lazos if d]


class Modelo:
    """Modelo conjunto de las regiones de Hβ y Hα (las que haya cubiertas por los datos)."""

    def __init__(self, P: dict, regiones: dict, feii=None, medio: str = "vacio"):
        self.P, self.medio, self.L = P, medio, LINEAS[medio]
        self.activas = [r for r in ("hb", "ha") if regiones.get(r) is not None]
        if not self.activas:
            raise ValueError("Ninguna región (Hβ/Hα) tiene datos suficientes.")
        buenos = np.concatenate([regiones[r].flux[regiones[r].mask] for r in self.activas])
        self.escala = float(np.median(np.abs(buenos))) or 1.0
        self.reg = {r: regiones[r].escalada(self.escala) for r in self.activas}
        self.g = GestorParametros()
        self.compartido = P.get("compartir_forma", True)
        self.lam_ref = {r: float(np.mean(self.reg[r].lam)) for r in self.activas}
        self.lam_semi = {r: 0.5 * float(np.ptp(self.reg[r].lam)) or 1.0 for r in self.activas}
        self.tipo_cont = P.get("continuo", "potencia")
        self.grado_cont = int(P.get("grado_continuo", 1))
        if self.tipo_cont not in ("potencia", "constante", "polinomio", "dos_puntos"):
            raise ValueError(
                f"continuo='{self.tipo_cont}' no existe. Opciones: potencia, constante, polinomio, dos_puntos."
            )
        if self.tipo_cont == "polinomio" and not 1 <= self.grado_cont <= 3:
            raise ValueError("grado_continuo debe ser 1, 2 o 3 cuando continuo='polinomio'.")
        if self.tipo_cont == "dos_puntos" and self.grado_cont not in (0, 1):
            raise ValueError("grado_continuo debe ser 0 (constante) o 1 (recta) cuando continuo='dos_puntos'.")

        # Precalcular anclajes (l1, y1, l2, y2) si se especificaron dos puntos para alguna región
        self.anclajes_cont = {}
        dw = 0.5 * float(P.get("ancho_anclaje", 10.0))
        for r in self.activas:
            pts = P.get(f"puntos_continuo_{r}")
            if self.tipo_cont == "dos_puntos" and (not pts or len(pts) != 2):
                raise ValueError(f"continuo='dos_puntos' requiere definir puntos_continuo_{r} = (lam1, lam2).")
            if pts is not None and len(pts) == 2:
                l1, l2 = float(pts[0]), float(pts[1])
                if np.isclose(l1, l2):
                    raise ValueError(f"Los dos puntos en puntos_continuo_{r} deben ser distintos.")
                reg = self.reg[r]
                m1 = (reg.lam >= l1 - dw) & (reg.lam <= l1 + dw) & reg.mask
                m2 = (reg.lam >= l2 - dw) & (reg.lam <= l2 + dw) & reg.mask
                # Si no hay píxeles válidos en el rango dw, toma el píxel más cercano
                y1 = float(np.nanmedian(reg.flux[m1])) if np.any(m1) else float(reg.flux[np.argmin(np.abs(reg.lam - l1))])
                y2 = float(np.nanmedian(reg.flux[m2])) if np.any(m2) else float(reg.flux[np.argmin(np.abs(reg.lam - l2))])
                self.anclajes_cont[r] = (l1, y1, l2, y2)

        self.n_del = P.get("n_delgadas", 1)
        self.nb = P.get("n_anchas", 1)
        self.regs_anchas = [r for r in self.activas if r in P.get("lineas_anchas", ["hb", "ha"])]
        self.perfil = PERFILES[P.get("perfil_ancha", "gauss")]
        self.perfil_n = PERFILES[P.get("perfil_delgadas", "gauss")]
        self.lineas = [l for l in P["lineas_delgadas"] if REGION_DE_LINEA[l] in self.activas]
        self._feii_arg = feii
        self.regs_feii = []
        self._construir()

    # -- nombres -------------------------------------------------------------
    def K(self, base, r):
        """Nombre de parámetro 'de forma' (único o por región)."""
        return base if self.compartido else f"{base}_{r}"

    def KB(self, base, k, r):
        return f"{base}_b{k}" if self.compartido else f"{base}_b{k}_{r}"

    # -- construcción ----------------------------------------------------------
    def _construir(self):
        P, g, act = self.P, self.g, self.activas
        BIG = 1e5

        for r in act:  # continuo por región: ley de potencia, constante, polinomio o dos_puntos
            if self.tipo_cont == "dos_puntos":
                continue  # el continuo queda fijado por anclajes_cont[r] sin parámetros libres
            if self.tipo_cont == "constante" and r in self.anclajes_cont:
                continue  # constante fijada al promedio de los dos puntos
            g.add(f"c0_{r}", 1.0, -10.0, 1e3)
            if self.tipo_cont == "potencia":
                g.add(f"alpha_{r}", 0.0, -4.0, 4.0)
            elif self.tipo_cont == "polinomio":      # c0 · (1 + a1·x + a2·x² + ...), x en [-1, 1]
                for k in range(1, self.grado_cont + 1):
                    g.add(f"a{k}_{r}", 0.0, -3.0, 3.0)

        # ---- líneas delgadas
        lo, hi = P["fwhm_delgadas"]
        dvmax = P["dv_delgadas_max"]
        regs_n = {REGION_DE_LINEA[l] for l in self.lineas}
        for r in regs_n:
            g.add(self.K("fwhm_n", r), 350.0, lo, hi)
            g.add(self.K("dv_n", r), 0.0, -dvmax, dvmax, libre=dvmax > 0)
        tie_ha = all(x in self.lineas for x in ("ha", "hb")) and set(act) == {"hb", "ha"}
        if tie_ha:
            g.add("r_n", P["ratio_delgadas_ini"], *P["ratio_delgadas"])
            g.atar("f_ha_n", lambda v: v["f_hb_n"] * v["r_n"], "F(Hα_n) = r_n · F(Hβ_n)")
        for l in self.lineas:
            for _, p1, _, _ in ENTRADAS[l]:
                if not (tie_ha and p1 == "f_ha_n"):
                    g.add(p1, 1.0, 0.0, BIG)
        if self.n_del == 2:
            dmax = P["dv_n2_max"]
            cap = P.get("fwhm_n2_max")           # tope del ancho de la 2ª delgada (la tesis: delgadas < 800 km/s)
            dhi = 1500.0 if not cap else max(60.0, float(cap) - float(P["fwhm_delgadas"][0]))
            for r in {REGION_DE_LINEA[l] for l in self.lineas}:
                g.add(self.K("dfwhm_n2", r), min(300.0, 0.5 * dhi), 50.0, dhi)
                g.add(self.K("dv_n2", r), -100.0, -dmax, dmax)
                g.atar(self.K("fwhm_n2", r),
                       lambda v, a=self.K("fwhm_n", r), b=self.K("dfwhm_n2", r), c=cap:
                       (min(v[a] + v[b], c) if c else v[a] + v[b]),
                       "FWHM(2ª delgada) = FWHM(delgada) + Δ, con tope fwhm_n2_max "
                       "(Δ>0 evita intercambio de componentes)" if cap else
                       "FWHM(2ª delgada) = FWHM(delgada) + Δ  (Δ>0 evita intercambio de componentes)")
            for l in self.lineas:
                for _, _, p2, _ in ENTRADAS[l]:
                    if p2 is None:
                        continue
                    if tie_ha and p2 == "f_ha_n2":
                        g.atar("f_ha_n2", lambda v: v["f_hb_n2"] * v["r_n"], "F(Hα_n2) = r_n · F(Hβ_n2)")
                    else:
                        g.add(p2, 0.3, 0.0, BIG)

        # ---- líneas anchas (mismo número en ambas regiones); solo en las regiones de lineas_anchas
        for r in self.regs_anchas:
            for k in range(self.nb):
                g.add(self.KB("fwhm", k, r), P["fwhm_anchas_ini"][k], *P["fwhm_anchas_lim"][k])
                g.add(self.KB("dv", k, r), P["dv_anchas_ini"][k], *P["dv_anchas_lim"][k])
                g.add(self.KB("w", k, r), 1.0 if k == 0 else 0.5, 0.01 if k else 1.0,
                      20.0 if k else 1.0, libre=(k > 0))  # w_0 = 1 fija: la escala la da F_b
        if set(self.regs_anchas) == {"hb", "ha"}:
            g.add("F_b_ha", 1.0, 0.0, BIG)
            g.add("r_b", P["ratio_anchas_ini"], *P["ratio_anchas"])
            g.atar("F_b_hb", lambda v: v["F_b_ha"] / v["r_b"], "F(Hβ_b) = F(Hα_b) / r_b")
        elif len(self.regs_anchas) == 1:
            g.add(f"F_b_{self.regs_anchas[0]}", 1.0, 0.0, BIG)

        # ---- FeII (opcional)
        self.feii = self._feii_arg if P.get("feii") else None
        if self.feii is not None:
            regs = [r for r in act if self.feii.cobertura(self.reg[r].lam) >= 0.5]
            if not regs:
                self.feii = None
            else:
                g.add("feii_fwhm", 2000.0, max(self.feii.fwhm_t, 500.0), 12000.0)
                g.add("feii_dv", 0.0, -1500.0, 1500.0)
                for r in regs:
                    g.add(f"feii_amp_{r}", 0.05, 0.0, 100.0)
                self.regs_feii = regs

    # -- evaluación -------------------------------------------------------------
    def delgadas(self, v, r, lam):
        out = np.zeros_like(lam)
        for l in self.lineas:
            if REGION_DE_LINEA[l] != r:
                continue
            for key, p1, p2, fac in ENTRADAS[l]:
                out += self.perfil_n(lam, self.L[key], v[p1] * fac,
                                     v[self.K("fwhm_n", r)], v[self.K("dv_n", r)])
                if self.n_del == 2 and p2 is not None:
                    out += self.perfil_n(lam, self.L[key], v[p2] * fac,
                                         v[self.K("fwhm_n2", r)], v[self.K("dv_n2", r)])
        return out

    def delgadas_por_linea(self, v, r, lam):
        """{clave: perfil} de cada línea y componente delgada de la región r por separado.

        Solo se usa para graficar: `delgadas()` (que usa el ajuste) no se toca, para que los
        resultados del optimizador sean exactamente los mismos.
        """
        out = {}
        for l in self.lineas:
            if REGION_DE_LINEA[l] != r:
                continue
            for key, p1, p2, fac in ENTRADAS[l]:
                out[key] = self.perfil_n(lam, self.L[key], v[p1] * fac,
                                         v[self.K("fwhm_n", r)], v[self.K("dv_n", r)])
                if self.n_del == 2 and p2 is not None:
                    out[f"{key}_n2"] = self.perfil_n(lam, self.L[key], v[p2] * fac,
                                                     v[self.K("fwhm_n2", r)], v[self.K("dv_n2", r)])
        return out

    def perfil_anchas(self, v, r, lam):
        """Lista con cada componente ancha (flujo total F_b repartido según pesos)."""
        if r not in self.regs_anchas:
            return []                                   # esta región no tiene componente ancha
        lam0 = self.L[LINEA_ANCHA[r]]
        pesos = np.array([v[self.KB("w", k, r)] for k in range(self.nb)])
        s = pesos.sum()
        return [self.perfil(lam, lam0, v[f"F_b_{r}"] * pesos[k] / s,
                            v[self.KB("fwhm", k, r)], v[self.KB("dv", k, r)])
                for k in range(self.nb)]

    def continuo(self, v, r, lam):
        lam_arr = np.asarray(lam, dtype=float)
        if self.tipo_cont == "dos_puntos":
            l1, y1, l2, y2 = self.anclajes_cont[r]
            if self.grado_cont == 0:
                return np.full(lam_arr.shape, 0.5 * (y1 + y2))
            m = (y2 - y1) / (l2 - l1)
            return y1 + m * (lam_arr - l1)

        if self.tipo_cont == "constante" and r in self.anclajes_cont:
            _, y1, _, y2 = self.anclajes_cont[r]
            return np.full(lam_arr.shape, 0.5 * (y1 + y2))

        c0 = v[f"c0_{r}"]
        if self.tipo_cont == "potencia":
            return ley_potencia(lam_arr, c0, v[f"alpha_{r}"], self.lam_ref[r])
        if self.tipo_cont == "constante":
            return c0 * np.ones(lam_arr.shape)
        x = (lam_arr - self.lam_ref[r]) / self.lam_semi[r]
        return c0 * (1.0 + sum(v[f"a{k}_{r}"] * x ** k for k in range(1, self.grado_cont + 1)))

    def feii_flux(self, v, r, lam):
        if self.feii is None or r not in self.regs_feii:
            return np.zeros_like(lam)
        return v[f"feii_amp_{r}"] * self.feii.evaluar(lam, v["feii_fwhm"], v["feii_dv"])

    def evaluar_region(self, v, r, lam=None):
        lam = self.reg[r].lam if lam is None else lam
        comp = {"continuo": self.continuo(v, r, lam), "delgadas": self.delgadas(v, r, lam),
                "feii": self.feii_flux(v, r, lam)}
        anchas = self.perfil_anchas(v, r, lam)
        for k, a in enumerate(anchas):
            comp[f"ancha{k}"] = a
        comp["anchas"] = np.sum(anchas, axis=0) if anchas else np.zeros(np.shape(lam))
        comp["total"] = comp["continuo"] + comp["delgadas"] + comp["anchas"] + comp["feii"]
        return comp

    def residuales(self, x):
        v = self.g.valores(x)
        out = []
        for r in self.activas:
            reg = self.reg[r]
            tot = self.evaluar_region(v, r)["total"]
            out.append(((reg.flux - tot) / reg.err)[reg.mask])
        return np.concatenate(out)