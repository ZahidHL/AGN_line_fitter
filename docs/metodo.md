# Método

Descripción de lo que hace `agnfit`, tal como está implementado en `src/agnfit/`.

## 1. Preparación del espectro

1. Se lee el 1D (`io_fits.leer_1d`) y se completa con error, máscara y resolución instrumental del LOGCUBE
   (`io_fits.completar`). Se avisa si el flujo del 1D no concuerda con el del cubo en la misma apertura.
2. Se lleva al marco en reposo con el **redshift que da el usuario** (`preproceso.aplicar_redshift`):
   `λ_rest = λ_obs/(1+z)`, `f_rest = f_obs·(1+z)`.
3. Se recortan dos ventanas, alrededor de Hβ (por defecto 4700–5150 Å) y de Hα (6250–6850 Å).

## 2. Modelo (`modelo.py`, `catalogo.py`)

Ajuste **conjunto** de Hβ y Hα por mínimos cuadrados (`scipy.optimize.least_squares`, con varios reinicios).

- **Continuo**: polinomio (por defecto grado 1), ley de potencia, constante o anclado en dos puntos.
- **Líneas delgadas** ($H\beta$, $[O III] \lambda\lambda 4959, 5007$, $H\alpha$, $[N II] \lambda\lambda 6548,6584$, $[S II] \lambda\lambda 6716,6731$, $[O I] \lambda\lambda 6300,6364$): un FWHM y un desplazamiento en velocidad comunes. Cocientes de dobletes fijos: $[O III] 5007/4959 = 2.98$, $[N II] 6584/6548 = 3.05$, $[O I] 6300/6364 = 3.05$. ${H\alpha} / {H\beta}$ delgadas libre entre $2.7$ y $4.5$ (caso $B = 2.86$). Opcionalmente una 2da componente delgada (viento / emisión extendida), con FWHM mayor que la 1ra y tope de $800 \text{km/s}$.
- **Líneas anchas**: 1–3 componentes (gaussianas o lorentzianas), **el mismo número en $H\alpha$ y $H\beta$**; ${H\alpha} / {H\beta}$ ancha libre entre $2$ y $10$, con `$F({H\beta}_b) = F({H\alpha}_b)/r_b`.
- **FeII** (opcional): plantilla empírica del usuario, ensanchada con una gaussiana y desplazada en velocidad.

Plantillas disponibles como punto de partida: `comun`, `comun_2delgadas`, `dos_anchas`, `feii`, `feii_dos_anchas`, `irregular` (ancha lorentziana, sin $H\alpha/[N II]$ delgadas) y `doble_pico`. Con `PLANTILLA = auto` se prueban de la más simple a la más compleja y se acepta la que cumple los criterios de calidad; si ninguna, se devuelve la de menor BIC.

## 3. Calidad (`ajuste.evaluar_calidad`)

Un ajuste es *aceptable* si ${\chi}^2_{red} \leq 2$, no hay parámetros críticos (FWHM, desplazamientos) pegados a sus cotas y la autocorrelación lag-1 de los residuales es $\leq 0.25$. Además se avisa de: píxeles con |residual| $> 3 \sigma$, error de entrada subestimado o sobreestimado (comparando con el ruido pixel a pixel), anchas poco significativas $(F/\sigma < 3)$ y falta de convergencia. `reporte.py` traduce estos avisos en sugerencias de «qué probar».

Los errores de los parámetros salen de la covarianza del ajuste (escalada por ${\chi}^2_{red}$ si es $> 1$); los de las magnitudes derivadas, de un muestreo Monte Carlo de esa covarianza.

## 4. Magnitudes derivadas (`derivados.py`)

| Magnitud | Cómo se obtiene |
|---|---|
| FWHM ancha de $H\alpha / H\beta$ | FWHM del perfil compuesto de las anchas, corregido en cuadratura por la resolución instrumental |
| Distancia de luminosidad | aproximación analítica (Sulentic et al. 2006), `H0 = 70` |
| $\lambda L_{5100}$ | continuo ajustado a $5100 \AA$ |
| Masa del agujero negro (VP06) | Vestergaard & Peterson (2006): $`log M = 6.91 + log[(FWHM_{H\beta} \times 10^{-3})^2 (\lambda L_{5100} \times 10^{-44})^{0.5}]`$ |
| Masa del agujero negro (GH05) | Greene & Ho (2005), con la FWHM y la luminosidad de $H\alpha$ |
| FWHM de $H\beta$ si la $H\beta$ ancha no es significativa | relación empírica con la FWHM de $H\alpha$ (`derivados.fwhm_hb_desde_ha`) |
| $L_{bol}$ | a partir de $L[O III]$ con una corrección bolométrica por intervalos |
| Razón de Eddington | $`L_{bol} / (1.5 \times 10^{38} M)`$ |

## 5. Puntos por verificar

Estas relaciones se marcaron en el código como pendientes de contrastar con su fuente original; revísalas antes de usar los resultados en una publicación:

- La **corrección bolométrica de [O III]** por intervalos de luminosidad (atribuida a Lamastra et al. 2009; `derivados.correccion_bolometrica_oiii`).
- Los **coeficientes de la relación FWHM($H\beta$)–FWHM($H\alpha$)** ($`a = 1.16 \times 10^3`$, $`b = 0.99`$).
- El **exponente de $\lambda L_{5100}$ en VP06** (`exp_L_vp06`): VP06 publica 0.50; el valor es configurable.
- La corrección por **covarianza entre spaxels** (`factor_covarianza`) es un factor global, no una propagación rigurosa de la covarianza del cubo.

## 6. Limitaciones

- Perfiles analíticos (gaussiana/lorentziana); no hay perfiles asimétricos ni Gauss-Hermite.
- La plantilla de FeII la aporta el usuario y se ajusta con pocos parámetros libres.
- El redshift se introduce a mano; no se estima a partir de los datos.
- La heurística del modo automático **no sustituye a la inspección visual** del ajuste.
