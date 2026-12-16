"""Flujo completo con un 1D sintético: pipeline y línea de comandos."""
import csv
import json

from agnfit.cli import cli
from agnfit.pipeline import CFG_DEFECTO, guardar_resultados, procesar_objeto


def test_procesar_objeto(fits_1d, tmp_path):
    cfg = {**CFG_DEFECTO, "plantilla_defecto": "comun", "n_inicios": 2, "n_mc": 20,
           "mostrar_figuras": False, "flujo_es_componente": False}
    fila = dict(id="9999-1234", ruta_1d=str(fits_1d), ruta_cubo="", coords="", z="0.05",
                ya_en_reposo="", plantilla="", tipo_flujo="", columna_flujo="")
    out, _ = procesar_objeto(fila, cfg, str(tmp_path / "salida"))
    guardar_resultados([out], str(tmp_path / "salida"))

    sal = tmp_path / "salida"
    assert (sal / "9999-1234_ajuste.png").stat().st_size > 10_000
    resumen = json.loads((sal / "9999-1234_parametros.json").read_text(encoding="utf-8"))
    assert resumen["objeto"]["plantilla"] == "comun"
    assert "logM_GH05" in resumen["resultados_fisicos"]
    assert (sal / "9999-1234_detalle_tecnico.json").exists()
    with open(sal / "resultados.csv", newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    assert filas[0]["id"] == "9999-1234"


def test_cli_con_archivo_de_control(fits_1d, tmp_path, capsys):
    salida = tmp_path / "ajustes"
    ctrl = tmp_path / "9999-1234.fit"
    ctrl.write_text(
        f"IFU = 9999-1234\nREDSHIFT = 0.05\nESPECTRO = {fits_1d}\n"
        f"CARPETA_SALIDA = {salida}\nPLANTILLA = comun\nN_INICIOS = 2\nN_MC = 20\n"
        "TIPO_FLUJO = total\nCARPETA_MANGA = ninguno\n", encoding="utf-8")
    assert cli([str(ctrl)]) == 0
    assert (salida / "9999-1234_ajuste.png").exists()
    assert (salida / "9999-1234_mejor.fit").exists()      # listo para reutilizar como entrada
    assert "9999-1234" in capsys.readouterr().out


def test_cli_nuevo_crea_archivo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli(["--nuevo", "1234-5678", "--z", "0.04"]) == 0
    assert (tmp_path / "1234-5678.fit").exists()
