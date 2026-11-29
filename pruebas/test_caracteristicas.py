"""Detección (MediaPipe Tasks) y características: formas y valores válidos sobre un video real del corpus."""

import numpy as np
import pandas as pd
import pytest

from conftest import RAIZ


@pytest.fixture(scope="module")
def secuencia():
    from sirsenas.deteccion import extraer_video
    man = pd.read_csv(RAIZ / "datos/corpus/manifiesto.csv")
    video = RAIZ / "datos/corpus" / man[(man.particion == "test") & (man.clase == "hola")].video.iloc[0]
    return extraer_video(video)


def test_deteccion(secuencia):
    X, M, H, P, aspecto = secuencia
    n = len(X)
    assert n >= 30 and X.shape == (n, 126) and M.shape == (n, 2) and H.shape == (n, 2, 21, 3) and P.shape == (n, 11, 4)
    assert 0.5 < aspecto < 2.5
    assert M.any(axis=1).mean() > 0.2, "casi no se detectaron manos"


@pytest.mark.parametrize("exp,dim", [("lstm_manos", 126), ("lstm", 173), ("lstm_mejorada", 173), ("stgcn", 53 * 5 + 53)])
def test_dimensiones(secuencia, exp, dim):
    from sirsenas.catalogo import caracteristicas_por_cuadro
    X, M, H, P, aspecto = secuencia
    F = caracteristicas_por_cuadro(exp, X, H, M, P, aspecto)
    assert F.shape == (len(X), dim) and np.isfinite(F).all()


def test_estirar_videos_cortos():
    from sirsenas.caracteristicas import estirar
    a = np.arange(12).reshape(12, 1)
    (b,) = estirar(a, T=30)
    assert len(b) == 30 and b[0, 0] == 0 and b[-1, 0] == 11
