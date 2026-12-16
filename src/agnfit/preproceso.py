"""preproceso.py — Región de ajuste, paso a reposo (z) y recorte de ventanas."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .espectro import Espectro


@dataclass
class Region:
    nombre: str            # 'hb' o 'ha'
    lam: np.ndarray        # Å, marco en reposo
    flux: np.ndarray
    err: np.ndarray
    mask: np.ndarray       # True = píxel bueno
    fwhm_inst: np.ndarray  # km/s
    snr: float
    ventana: tuple

    def escalada(self, s: float) -> "Region":
        return Region(self.nombre, self.lam, self.flux / s, self.err / s, self.mask,
                      self.fwhm_inst, self.snr, self.ventana)


def aplicar_redshift(esp: Espectro, z: float | None, ya_en_reposo: bool = False) -> Espectro:
    """Lleva el espectro al marco en reposo con el z introducido a mano.

    Se usa f_rest = f_obs·(1+z): así el flujo integrado de una línea medido en reposo
    coincide con el observado, y L_λ = 4π D_L² f_rest.
    Si ya_en_reposo=True (p. ej. salida de Starlight) NO se vuelve a corregir.
    """
    if z is None or not np.isfinite(z):
        raise ValueError("Falta el redshift: debe introducirse manualmente para cada objeto.")
    if z < 0:
        raise ValueError(f"z negativo ({z}).")
    out = esp.copia()
    out.z = float(z)
    out.procedencia["z"] = "manual"
    if ya_en_reposo or out.en_reposo:
        out.en_reposo = True
        out.procedencia["marco"] = "ya_en_reposo (no se corrigió)"
        return out
    out.lam = out.lam / (1.0 + z)
    out.flux = out.flux * (1.0 + z)
    out.err = out.err * (1.0 + z)
    out.en_reposo = True
    out.procedencia["marco"] = f"corregido_con_z={z}"
    return out


def recortar(esp: Espectro, ventana: tuple, nombre: str, min_cobertura: float = 0.7,
             min_buenos: float = 0.5) -> Region | None:
    """Recorta una ventana [λ0, λ1] (Å, reposo). Devuelve None si no hay datos suficientes."""
    w0, w1 = ventana
    cobertura = (min(esp.lam[-1], w1) - max(esp.lam[0], w0)) / (w1 - w0)
    if cobertura < min_cobertura:
        return None
    sel = (esp.lam >= w0) & (esp.lam <= w1)
    if sel.sum() < 20:
        return None
    buenos = esp.mask & np.isfinite(esp.flux) & np.isfinite(esp.err) & (esp.err > 0)
    if buenos[sel].mean() < min_buenos:
        return None
    mk = buenos[sel]
    snr = float(np.median(esp.flux[sel][mk] / esp.err[sel][mk]))
    return Region(nombre, esp.lam[sel], np.where(mk, esp.flux[sel], 0.0),
                  np.where(mk, esp.err[sel], 1.0), mk, esp.fwhm_inst_kms[sel], snr, ventana)
