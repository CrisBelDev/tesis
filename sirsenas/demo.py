"""
Uso de un modelo entrenado sobre un video cualquiera (una seña por video).

    from sirsenas.demo import predecir_video
    predecir_video("ruta/al/video.mp4", "modelos/lstm")

Pasos: MediaPipe Tasks (manos + pose) → características del modelo → ventanas de 30 cuadros
(stride 5, ≥ 40 % de cuadros con mano) → promedio de probabilidades (votación suave), igual que en
la evaluación del corpus.
"""

from pathlib import Path

import numpy as np

from sirsenas import config as C
from sirsenas.caracteristicas import estirar
from sirsenas.catalogo import ModeloEntrenado
from sirsenas.deteccion import extraer_video

_cache = {}


def cargar(carpeta) -> ModeloEntrenado:
    carpeta = str(Path(carpeta).resolve())
    if carpeta not in _cache:
        _cache[carpeta] = ModeloEntrenado(Path(carpeta))
    return _cache[carpeta]


def extraer(ruta_video):
    """Secuencia (X, M, H, P, aspecto) del video; los videos de menos de 30 cuadros se estiran."""
    X, M, H, P, aspecto = extraer_video(ruta_video)
    if len(M) < C.T:
        X, M, H, P = estirar(X, M, H, P, T=C.T)
    return X, M, H, P, aspecto


def predecir_secuencia(secuencia, carpeta_modelo, top: int = 3, stride: int = 5):
    """[(palabra, probabilidad), ...] de mayor a menor para una secuencia ya extraída."""
    X, M, H, P, aspecto = secuencia
    m = cargar(carpeta_modelo)
    F = m.caracteristicas(X, H, M, P, aspecto)
    inicios = [i for i in range(0, len(M) - C.T + 1, stride)
               if (M[i:i + C.T, 0] | M[i:i + C.T, 1]).mean() >= C.UMBRAL_ACTIVIDAD]
    if not inicios:
        return []
    prob = m.predecir(np.stack([F[i:i + C.T] for i in inicios])).mean(axis=0)
    orden = np.argsort(prob)[::-1][:top]
    return [(m.clases[i], float(prob[i])) for i in orden]


def predecir_video(ruta_video, carpeta_modelo, top: int = 3, stride: int = 5):
    return predecir_secuencia(extraer(ruta_video), carpeta_modelo, top, stride)
