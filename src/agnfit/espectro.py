"""espectro.py — Contenedor `Espectro` y constantes físicas."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np


C_KMS = 299792.458
FWHM_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))  # ~2.3548


@dataclass
class Espectro:
    lam: np.ndarray | None                 # Å (observado, o en reposo si en_reposo=True)
    flux: np.ndarray
    err: np.ndarray | None = None
    mask: np.ndarray | None = None         # True = píxel bueno
    lsf_sigma_A: np.ndarray | None = None  # σ instrumental [Å], marco observado
    fwhm_inst_kms: np.ndarray | None = None  # FWHM instrumental [km/s] (se calcula al completar)
    z: float | None = None
    en_reposo: bool = False
    id: str = ""
    procedencia: dict = field(default_factory=dict)  # de dónde salió cada dato
    avisos: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def copia(self) -> "Espectro":
        return copy.deepcopy(self)

    def validar(self) -> None:
        if self.lam is None:
            raise ValueError("El espectro no tiene longitud de onda.")
        n = len(self.lam)
        for nombre in ("flux", "err", "mask", "fwhm_inst_kms"):
            a = getattr(self, nombre)
            if a is not None and len(a) != n:
                raise ValueError(f"'{nombre}' tiene {len(a)} elementos y lam {n}.")
        if not np.all(np.isfinite(self.lam)):
            raise ValueError("Hay valores no finitos en la longitud de onda.")
        if np.any(np.diff(self.lam) <= 0):
            raise ValueError("La longitud de onda no es estrictamente creciente.")
