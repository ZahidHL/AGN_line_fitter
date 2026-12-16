"""visual.py — Figura del ajuste (datos, componentes y residuales)."""
from __future__ import annotations

import os
import re
import matplotlib.pyplot as plt
import numpy as np


def graficar(m, res, ruta, titulo="", mostrar=False, rango_residuales=None, residuales="sigma",
             mostrar_enmascarados=True):
    # Paleta Okabe-Ito (alto contraste y apta para daltonismo)
    PALETA = {
        "datos":     "#000000",
        "ajuste":    "#0072B2",
        "continuo":  "#7F7F7F",
        "delgada1":  "#009E73",
        "delgada2":  "#56B4E9",
        "anchas":    "#D55E00",
        "feii":      "#CC79A7",
    }

    v = res.valores
    n = len(m.activas)
    fig = plt.figure(figsize=(6.5 * n, 6.0))
    gs = fig.add_gridspec(2, n, height_ratios=[8, 1], hspace=0.0, wspace=0.0)
    nombres = {"hb": r"H$\beta$", "ha": r"H$\alpha$"}
    tick_size = 7

    for j, r in enumerate(m.activas):
        reg = m.reg[r]
        e = m.escala
        ventana_clave = f"ventana_{r}"
        if ventana_clave in m.P:
            lam_min, lam_max = m.P[ventana_clave]
        else:
            lam_min, lam_max = reg.lam.min(), reg.lam.max()
        lam = np.linspace(lam_min, lam_max, 3000)
        comp = m.evaluar_region(v, r, lam)
        tot_pix = m.evaluar_region(v, r)["total"]
        ax = fig.add_subplot(gs[0, j])
        ax.plot(reg.lam[reg.mask], reg.flux[reg.mask] * e, color=PALETA["datos"],
                linestyle="-", lw=0.5, label="datos")
        #if (~reg.mask).any():
        #   ax.plot(reg.lam[~reg.mask], reg.flux[~reg.mask] * e, "x", color="0.7", ms=3)

        primera_n1 = True
        primera_n2 = True
        hay_n2 = getattr(m, "n_del", 1) == 2
        for key, perfil in m.delgadas_por_linea(v, r, lam).items():
            pico = np.max(np.abs(perfil))
            if pico <= 0:
                continue
            y = np.where(np.abs(perfil) > 0.005 * pico, comp["continuo"] + perfil, np.nan)
            if key.endswith("_n2"):
                ax.plot(lam, y * e, color=PALETA["delgada2"], linestyle="-.", lw=0.9,
                        label="delgada 2" if primera_n2 else None)
                primera_n2 = False
            else:
                etiq = "delgada 1" if hay_n2 else "delgadas"
                ax.plot(lam, y * e, color=PALETA["delgada1"], linestyle="-", lw=0.9,
                        label=etiq if primera_n1 else None)
                primera_n1 = False

        for k in range(m.nb):
            if f"ancha{k}" not in comp:
                break
            ax.plot(lam, (comp["continuo"] + comp[f"ancha{k}"]) * e, color=PALETA["anchas"],
                    linestyle="-", lw=0.9, label="anchas" if k == 0 else None)
        if m.feii is not None and r in m.regs_feii:
            ax.plot(lam, (comp["continuo"] + comp["feii"]) * e, color=PALETA["feii"],
                    linestyle="-", lw=0.7, label="FeII")
        ax.plot(lam, comp["total"] * e, color=PALETA["ajuste"], linestyle="-", lw=1.0, label="ajuste")
        ax.plot(lam, comp["continuo"] * e, color=PALETA["continuo"], linestyle="--", lw=0.8)
        ax.set_title(f"{nombres[r]}", fontsize=10)
        ax.set_xlim(lam_min, lam_max)

        # Modificación 5: Ticks principales y secundarios hacia adentro en los cuatro lados
        ax.minorticks_on()
        ax.tick_params(axis="both", which="both", direction="in", top=True, right=True, labelsize=tick_size)
        ax.tick_params(labelbottom=False)

        # Panel izquierdo (j == 0)
        if j == 0:
            ax.set_ylabel(r'Flux ($10^{-17}$ erg s$^{-1}$ cm$^{-2}$ $\mathrm{\AA}^{-1}$)')
            ax.legend(fontsize=8, frameon=False, loc="upper left")
        # Panel derecho (j == n - 1)
        elif j == n - 1:
            ax.yaxis.tick_right()
            ax.yaxis.set_label_position("right")
        else:
            ax.tick_params(labelleft=False)

        # Modificación 4: Caja informativa discreta con el IFU en el panel derecho
        if j == n - 1:
            ifu = m.P.get("ifu") or m.P.get("IFU")
            if not ifu and ruta:
                m_ifu = re.search(r"(\d{4,5}-\d{4,5})", os.path.basename(str(ruta)))
                if m_ifu:
                    ifu = m_ifu.group(1)
            if ifu:
                ax.text(0.97, 0.94, f"MaNGA-{ifu}", transform=ax.transAxes,
                        ha="right", va="top", fontsize=8, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                                  edgecolor="0.8", alpha=0.85))

        # Panel inferior (residuales)
        axr = fig.add_subplot(gs[1, j], sharex=ax)

        # Selección de residuales: flujo vs sigma
        if residuales == "flujo":
            resid = ((reg.flux - tot_pix) * e)[reg.mask]
        else:
            resid = ((reg.flux - tot_pix) / reg.err)[reg.mask]

        # Modificación 3: Banda de ±1σ y líneas de referencia ±3σ en residuales
        if residuales != "flujo":
            axr.axhspan(-1.0, 1.0, color="0.85", alpha=0.55, zorder=0)
            axr.axhline(3.0, color="0.6", linestyle=":", lw=0.6, zorder=1)
            axr.axhline(-3.0, color="0.6", linestyle=":", lw=0.6, zorder=1)

        # Mantiene la línea continua original de visual.py
        axr.plot(reg.lam[reg.mask], resid, color=PALETA["datos"], linestyle="-", lw=0.6, zorder=3)
        axr.axhline(0, color=PALETA["ajuste"], lw=0.8, zorder=2)

        # Control del rango Y
        if rango_residuales is not None:
            axr.set_ylim(*rango_residuales)
        elif residuales == "flujo":
            lim = 1.2 * float(np.nanpercentile(np.abs(resid), 99)) if resid.size else 1.0
            axr.set_ylim(-lim, lim)
        else:
            axr.set_ylim(-5.0, 5.0)

        axr.set_xlim(lam_min, lam_max)
        axr.set_xlabel(r"Rest wavelength [$\mathrm{\AA}$]")

        # Modificación 5: Ticks hacia adentro en el panel de residuales
        axr.minorticks_on()
        axr.tick_params(axis="both", which="both", direction="in", top=True, right=True, labelsize=tick_size)

        if j == 0:
            axr.set_ylabel("datos − modelo" if residuales == "flujo" else r"residual/$\sigma$", fontsize=8)
        elif j == n - 1:
            # Panel inferior derecho: graduaciones y etiqueta a la derecha
            axr.yaxis.tick_right()
            axr.yaxis.set_label_position("right")
        else:
            axr.tick_params(labelleft=False)

    fig.savefig(ruta, dpi=130, bbox_inches="tight")
    if mostrar:
        plt.show()
    plt.close(fig)
    return ruta