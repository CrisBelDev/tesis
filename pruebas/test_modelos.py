"""Los modelos de modelos_32_tesis/ cargan, reproducen sus predicciones de control y coinciden en sus dos formatos."""

import json

import numpy as np
import pytest

from conftest import RAIZ

MODELOS = RAIZ / "modelos_32_tesis"
CARPETAS = sorted(d for d in MODELOS.iterdir() if (d / "pesos.npz").exists()) if MODELOS.exists() else []


def test_hay_modelos_y_oficial():
    assert CARPETAS, "No hay modelos: instala unos con importar_modelos.ps1"
    oficial = json.loads((MODELOS / "oficial.json").read_text(encoding="utf-8"))
    for casilla in ("lstm", "st_gcn"):
        assert (MODELOS / oficial[casilla] / "pesos.npz").exists(), f"oficial.json → {casilla}: {oficial[casilla]} no existe"


@pytest.mark.parametrize("carpeta", CARPETAS, ids=lambda d: d.name)
def test_pesos_verificados(carpeta):
    from sirsenas import config as C
    from sirsenas.catalogo import ModeloEntrenado
    m = ModeloEntrenado(carpeta)
    assert m.verificacion["verificado"] and m.verificacion["misma_clase"] == 1.0
    # Las palabras del modelo son las primeras de datos/referencia (que puede tener ya palabras
    # nuevas preparadas para el próximo entrenamiento) y las mismas en todos los modelos instalados
    assert C.clases()[:len(m.clases)] == m.clases
    oficial = json.loads((MODELOS / json.loads((MODELOS / "oficial.json").read_text(encoding="utf-8"))["lstm"] / "ficha.json").read_text(encoding="utf-8"))
    assert m.clases == oficial["clases"]


@pytest.mark.parametrize("carpeta", CARPETAS, ids=lambda d: d.name)
def test_keras_estandar_igual_a_pesos(carpeta):
    import keras
    import sirsenas.modelos  # noqa: F401  (registra las capas propias)
    modelo = keras.models.load_model(carpeta / "modelo.keras")
    d = np.load(carpeta / "pesos.npz")
    x = [d[f"control_x{i}"] for i in range(int(d["n_control"]))]
    p = modelo.predict(x if len(x) > 1 else x[0], verbose=0)
    assert np.abs(p - d["control_p"]).max() < 1e-4


def test_ficha_con_metricas():
    for d in CARPETAS:
        f = json.loads((d / "ficha.json").read_text(encoding="utf-8"))
        prueba = f.get("prueba") or f.get("prueba_ciega")
        assert prueba and 0 < prueba["exactitud_video"] <= 1 and prueba["videos"] > 200
