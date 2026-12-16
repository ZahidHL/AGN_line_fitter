# Datos de entrada

Los archivos FITS **no se versionan** (ver `.gitignore`): pesan decenas o cientos de MB. Colócalos donde indiques
en el archivo de control (`ESPECTRO`, `LOGCUBE`) o en las carpetas de la configuración (`CARPETA_1D`, `CARPETA_MANGA`).

## 1. Espectros 1D integrados: `<PLATE>-<IFU>_int.fits`

Tabla FITS (BinTable) con el espectro integrado en una apertura del cubo. `agnfit` reconoce, sin distinguir
mayúsculas, estas columnas:

| Qué | Nombres aceptados |
|---|---|
| longitud de onda observada | `WAVE_OBS`, `LAMBDA_OBS`, `WAVE`, `LAMBDA`, `WAVELENGTH`, `LAM`, `LOGLAM` |
| flujo | `FLUX_SUM` (apertura integrada), `FLUX_MEAN` (promedio), `FLUX`, `FLUJO`, `F` |
| error / varianza inversa | `ERR`, `ERROR`, `FLUX_ERR`, `NOISE`, `SIGMA`, `STDEV` / `IVAR` |
| máscara (0 = bueno) | `MASK`, `FLAG`, `FLAGS` |
| resolución instrumental | `LSF`, `LSFPOST`, `LSFPRE`, `DISP` |

Si faltan error, máscara o LSF, se toman del LOGCUBE; si tampoco hay cubo, el error se estima del propio espectro
(segunda diferencia) y se avisa de ello. Palabras clave opcionales del encabezado: `Z`, `NSPAX`, `RADSPAX`, `ORIGFILE`.

> Estos `*_int.fits` los genera un script previo (`qcode.py`) que **no forma parte de este repositorio**. Si tienes
> espectros de otra procedencia, basta con que cumplan la tabla anterior.

## 2. LOGCUBE original de MaNGA

Opcional pero recomendable: de él salen el error (IVAR), la máscara y la LSF. Descarga el `LOGCUBE` de cada objeto de
SDSS DR17:

```
https://data.sdss.org/sas/dr17/manga/spectro/redux/v3_1_1/<PLATE>/stack/manga-<PLATE>-<IFU>-LOGCUBE.fits.gz
```

El nombre debe contener el `PLATE-IFU` (por ejemplo `manga-8615-3701-LOGCUBE.fits.gz`); `agnfit` lo busca por ese
identificador. Las longitudes de onda de MaNGA están en el **vacío** (`medio='vacio'`, el valor por defecto).

## 3. Plantilla de FeII (opcional)

Para las plantillas `feii` y `feii_dos_anchas` hace falta un archivo de texto de **dos columnas**: longitud de onda en
reposo [Å, escala lineal] y flujo. Se indica con `PLANTILLA_FEII = ruta` y `FWHM_PLANTILLA_FEII` (FWHM intrínseco de la
plantilla, km/s). La plantilla empírica de Boroson & Green (1992) no se incluye aquí: consulta su licencia y descárgala
de la fuente original. Sin plantilla, el modo automático omite las plantillas con FeII.
