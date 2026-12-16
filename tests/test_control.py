import pytest

from agnfit.control import ControlError, leer_control, texto_plantilla


def test_plantilla_compacta_y_completa_se_leen(tmp_path):
    for completo in (False, True):
        ruta = tmp_path / f"obj_{completo}.fit"
        ruta.write_text(texto_plantilla("8615-3701", 0.06179544, completo), encoding="utf-8")
        c = leer_control(str(ruta))
        assert c.ifu == "8615-3701"
        assert abs(c.z - 0.06179544) < 1e-12
        assert c.plantilla == "auto"


def test_parametros_y_mascaras(tmp_path):
    ruta = tmp_path / "obj.fit"
    ruta.write_text("IFU = 1111-2222\nREDSHIFT = 0.03\nPLANTILLA = dos_anchas\n"
                    "PARAM fwhm_b0 inicial=3500 min=1500 max=6000\n"
                    "PARAM dv_n fijo=0\nMASCARA 6540 6552\n", encoding="utf-8")
    c = leer_control(str(ruta))
    ov = c.a_ajustes()
    assert ov["plantilla"] == "dos_anchas"
    assert ov["iniciales"]["fwhm_b0"] == 3500
    assert ov["limites"]["fwhm_b0"] == (1500, 6000)
    assert ov["fijar"]["dv_n"] == 0
    assert ov["enmascarar"] == [(6540.0, 6552.0)]


def test_clave_desconocida_da_error_con_sugerencia(tmp_path):
    ruta = tmp_path / "mal.fit"
    ruta.write_text("IFU = 1111-2222\nREDSHIFT = 0.03\nFWHM_DELGADA = 100 800\n", encoding="utf-8")
    with pytest.raises(ControlError) as e:
        leer_control(str(ruta))
    assert "línea 3" in str(e.value)
