"""El prototipo responde y reconoce videos del conjunto de prueba con los modelos instalados."""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from conftest import RAIZ


@pytest.fixture(scope="module")
def cliente():
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_salud(cliente):
    r = cliente.get("/salud").json()
    assert r["estado"] == "operativo" and r["lstm_disponible"] and r["st_gcn_disponible"]


def test_metadatos_32_palabras(cliente):
    from api.config import VOCABULARIO_DEFECTO
    r = cliente.get("/metadatos")
    assert r.status_code == 200
    v = r.json()["vocabularios"][VOCABULARIO_DEFECTO]
    assert v["exactitud_por_video"]["lstm"] > 0.8
    assert len(v["clases"]) == int(VOCABULARIO_DEFECTO) >= 32


def test_interfaz(cliente):
    r = cliente.get("/")
    assert r.status_code == 200 and "SIRSEÑAS" in r.text


def test_sesion_camara(cliente):
    r = cliente.post("/camara/iniciar", json={"modelo": "lstm", "aspecto": 4 / 3})
    assert r.status_code == 200
    s = r.json()
    from api.config import VOCABULARIO_DEFECTO
    assert len(s["clases"]) == int(VOCABULARIO_DEFECTO)
    fin = cliente.post("/camara/finalizar", params={"id_sesion": s["id_sesion"]})
    assert fin.status_code == 200


@pytest.mark.lento
def test_transcribe_videos_de_prueba(cliente):
    """Un video del conjunto de prueba por palabra (las 30 del corpus): la LSTM oficial (84 % por
    video) debe acertar la gran mayoría."""
    man = pd.read_csv(RAIZ / "datos/corpus/manifiesto.csv")
    prueba = man[man.particion == "test"].groupby("clase").head(1)
    aciertos = 0
    for r in prueba.itertuples():
        with open(RAIZ / "datos/corpus" / r.video, "rb") as f:
            resp = cliente.post("/transcribir_video", params={"modelo": "lstm"}, files={"video": (r.video, f, "video/mp4")})
        assert resp.status_code == 200, resp.text
        aciertos += resp.json().get("palabra_predicha") == r.clase
    assert aciertos >= 0.7 * len(prueba), f"solo {aciertos}/{len(prueba)} aciertos"
