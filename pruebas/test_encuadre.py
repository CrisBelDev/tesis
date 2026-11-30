"""Filtro de encuadre de la cámara: con el celular muy cerca (sin cuerpo a la vista) no se traduce
una mano suelta, y con la persona bien encuadrada la traducción no cambia."""

import numpy as np
import pandas as pd
import pytest

from conftest import RAIZ

FPS = 30.0


@pytest.fixture(scope="module")
def secuencias():
    from sirsenas.deteccion import extraer_video
    man = pd.read_csv(RAIZ / "datos/corpus/manifiesto.csv")
    prueba = man[man.particion == "test"].groupby("clase").head(1).head(4)
    return [(r.clase, extraer_video(RAIZ / "datos/corpus" / r.video)) for r in prueba.itertuples()]


def transmitir(sec, alterar_pose=None, alterar_mano=None, aspecto=None):
    """Envía la secuencia cuadro a cuadro a una sesión de cámara, como el navegador."""
    from api.servicios.tiempo_real import SesionCamara
    X, M, H, P, a = sec
    from api.config import VOCABULARIO_DEFECTO
    s = SesionCamara("lstm", VOCABULARIO_DEFECTO, 0.70, True, aspecto or a)
    encuadres = set()
    for t in range(len(M)):
        izq = H[t, 0].copy() if M[t, 0] else None
        der = H[t, 1].copy() if M[t, 1] else None
        pose = P[t].copy()
        if alterar_pose:
            pose = alterar_pose(pose)
        if alterar_mano:
            izq, der = alterar_mano(izq), alterar_mano(der)
        r = s.procesar_manos(izq, der, t * 1000.0 / FPS, pose=pose)
        encuadres.add(r.get("encuadre"))
    # medio segundo sin manos para que se cierre la última seña
    for k in range(15):
        s.procesar_manos(None, None, (len(M) + k) * 1000.0 / FPS, pose=P[-1])
    palabras = [o["palabra"] for o in s.transcripcion()["lstm"]]
    return palabras, encuadres


@pytest.mark.lento
def test_persona_encuadrada_traduce_igual(secuencias, monkeypatch):
    import api.servicios.tiempo_real as tr
    traducidas = 0
    for clase, sec in secuencias:
        con_filtro, encuadres = transmitir(sec)
        traducidas += bool(con_filtro)
        monkeypatch.setattr(tr.SesionCamara, "_revisar_encuadre", lambda self, i, d, p: (i, d, None))
        sin_filtro, _ = transmitir(sec)
        monkeypatch.undo()
        assert con_filtro == sin_filtro, f"{clase}: el filtro cambió la traducción ({sin_filtro} → {con_filtro})"
        assert encuadres <= {None}, f"{clase}: avisó {encuadres} con la persona bien encuadrada"
    assert traducidas >= 1, "ningún video produjo palabras: la comparación no prueba nada"


@pytest.mark.lento
def test_sin_hombros_no_traduce(secuencias):
    def ocultar_hombros(p):
        p[[7, 8], 3] = 0.05          # hombros fuera del encuadre (celular muy cerca)
        return p
    for clase, sec in secuencias:
        palabras, encuadres = transmitir(sec, alterar_pose=ocultar_hombros)
        assert palabras == [], f"{clase}: tradujo {palabras} sin hombros a la vista"
        assert "sin_cuerpo" in encuadres


@pytest.mark.lento
def test_mano_gigante_se_descarta(secuencias):
    def agrandar(h):
        if h is None:
            return None
        c = h.mean(axis=0)
        return (h - c) * 6 + c       # una mano 6 veces más grande, como pegada a la cámara
    clase, sec = secuencias[0]
    palabras, encuadres = transmitir(sec, alterar_mano=agrandar)
    assert palabras == [] and "muy_cerca" in encuadres
