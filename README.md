# Ajuste de Lineas de emision de AGN

**Ajuste conjunto de $H\alpha$ + $H\beta$ en AGN tipo 1 (MaNGA) y estimación de la masa del agujero negro.**

*Joint $H\alpha$ + $H\beta$ emission-line fitting of type-1 AGN in MaNGA spectra, with black-hole mass and Eddington-ratio estimates.*

A partir de un espectro 1D integrado de la región nuclear y del LOGCUBE original de [SDSS-IV MaNGA](https://www.sdss4.org/surveys/manga/), `agnfit` ajusta las líneas anchas y delgadas de $H\alpha$ y $H\beta$ a la vez, evalúa automáticamente la calidad del ajuste (y dice qué probar si no es bueno) y calcula FWHM, luminosidades, masa del agujero negro y razón de Eddington con sus errores.

![Ejemplo de ajuste (datos sintéticos)](docs/images/ejemplo_ajuste_sintetico.png)

<sub>Figura de ejemplo con un **espectro sintético** generado en los tests (no es un objeto real): datos en negro, componentes delgadas en verde, ancha en naranja, ajuste total en azul y residuales/σ debajo.</sub>

## Qué hace

- **Modelo físico con ligaduras**: dobletes de [O III], [N II] y [O I] con cociente fijo; ancho común de las delgadas; $H\alpha/H\beta$ delgadas y anchas con rangos propios; 1–3 componentes anchas (gauss o lorentz); 2da delgada (viento); FeII opcional.
- **Modo automático**: prueba plantillas de la más simple a la más compleja y se queda con la primera aceptable.
- **Diagnóstico**: parámetros pegados a sus cotas, residuales con estructura, error de entrada mal estimado, etc., con una sección «Qué probar».
- **Flujo de trabajo iterativo**: un archivo `<IFU>.fit` por objeto; el mejor ajuste se guarda como un nuevo `.fit` que sirve de punto de partida para el siguiente intento.
- **Salidas**: figura PNG, `*_parametros.json` (legible, con unidades), `*_detalle_tecnico.json` (reproducibilidad) y `resultados.csv` (una fila por objeto).

## Instalación

```bash
git clone https://github.com/<tu-usuario>/AGN_line_fitter.git
cd agnfit
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e .            # añade ".[dev]" si quieres correr los tests
```

Requiere Python ≥ 3.9 (numpy, scipy, matplotlib, astropy).

## Datos

Los FITS no se incluyen. Qué formato esperan y de dónde bajar los LOGCUBE de MaNGA: [`data/README.md`](data/README.md).

> Los `*_int.fits` los genera un script previo (`qcode.py`) que **no forma parte de este repositorio**; sirve cualquier
> tabla FITS que cumpla el formato descrito en `data/README.md`.

## Uso

### Modo recomendado: un archivo de control por objeto

```bash
agnfit --nuevo 8615-3701 --z 0.06179544     # crea 8615-3701.fit (todo comentado salvo IFU y REDSHIFT)
# edita el archivo: PLANTILLA, FWHM_DELGADAS, VENTANA_HB, PARAM ..., MASCARA ...
agnfit 8615-3701.fit                        # ajusta; escribe ajustes/8615-3701_mejor.fit
agnfit *.fit                                # varios objetos
```

Ejemplo de archivo en [`examples/8615-3701.fit`](examples/8615-3701.fit). Fragmento:

```
IFU       = 8615-3701
REDSHIFT  = 0.06179544
PLANTILLA = dos_anchas
PARAM  fwhm_b0  inicial=3500  min=1500  max=6000
PARAM  dv_n     fijo=0
MASCARA 5020 5030
```

Cada error de sintaxis se reporta con su número de línea y una sugerencia (`¿Quisiste decir: FWHM_DELGADAS?`).

### Modo por lotes

Define los redshifts y las carpetas en un archivo de configuración ([`examples/config_ejemplo.py`](examples/config_ejemplo.py)):

```bash
agnfit --config mi_config.py                # todos los objetos de REDSHIFTS
agnfit --config mi_config.py 8615-3701      # solo uno
```

### Desde Python / Jupyter

```python
from agnfit.cli import ajustar_uno, ajustar_fit
ajustar_uno('8615-3701', plantilla='dos_anchas', cambios=dict(fwhm_delgadas=(100, 500)))
ajustar_fit('8615-3701.fit')
```

Opciones comunes: `--mostrar` abre una ventana con cada figura (por defecto solo se guardan los PNG).
También funciona `python -m agnfit ...`.

## Estructura del repositorio

```
src/agnfit/
├── espectro.py       contenedor Espectro y constantes
├── io_fits.py        lectura del 1D y del LOGCUBE; completa error/máscara/LSF
├── preproceso.py     paso a reposo, ventanas
├── catalogo.py       líneas, dobletes y plantillas de modelo
├── componentes.py    perfiles (gauss, lorentz), ley de potencia, FeII
├── modelo.py         parámetros (libres/fijos/atados) y modelo conjunto Hβ+Hα
├── ajuste.py         optimizador, calidad, ajustes manuales, modo automático
├── derivados.py      FWHM, luminosidades, masa del BH, Eddington
├── reporte.py        diagnóstico y sugerencias
├── salida.py         JSON de resultados
├── visual.py         figura del ajuste
├── control.py        archivos de control .fit
├── pipeline.py       flujo completo de un objeto / de un lote
├── config.py         valores por defecto del modo por lotes
└── cli.py            línea de comandos y funciones de entrada
tests/                espectros sintéticos con parámetros conocidos
examples/             archivo de control, configuración y salida de ejemplo
docs/metodo.md        descripción del modelo y de las relaciones usadas
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Los tests generan un espectro sintético (continuo + delgadas + ancha, con ruido) y comprueban que el ajuste recupera FWHM y flujos conocidos, que la masa derivada es coherente, y que funcionan el lector de archivos de control, el pipeline completo y la línea de comandos.

## Limitaciones

Perfiles analíticos simétricos, redshift introducido a mano, plantilla de FeII aportada por el usuario, y varias relaciones empíricas (corrección bolométrica, FWHM Hβ–Hα) que conviene verificar antes de publicar. Detalles y referencias en [`docs/metodo.md`](docs/metodo.md). El modo automático es una heurística: **revisa siempre el ajuste a ojo**.

## Referencias

<sub>Comprueba volumen y páginas contra la fuente original antes de citarlas.</sub>

- Vestergaard & Peterson 2006, ApJ, 641, 689 — masa del BH con Hβ y λL₅₁₀₀
- Greene & Ho 2005, ApJ, 630, 122 — masa del BH con Hα
- Sulentic et al. 2006, A&A, 456, 929 — distancia de luminosidad (aproximación analítica)
- Boroson & Green 1992, ApJS, 80, 109 — plantilla de FeII
- Bundy et al. 2015, ApJ, 798, 7 — MaNGA

## Licencia

MIT — ver [`LICENSE`](LICENSE).
