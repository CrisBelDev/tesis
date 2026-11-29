"""Detección de manos y pose en el servidor con MediaPipe Tasks (sirsenas.deteccion).

Misma API y mismos modelos .task que el navegador y que la extracción del corpus en Colab.
"""

import threading
import time
from functools import lru_cache
from typing import Optional, Tuple

import numpy as np

from sirsenas.deteccion import INDICES_POSE, NOMBRES_POSE, NUM_PUNTOS_POSE, Detector  # noqa: F401


def crear_detector() -> Detector:
    """Detector nuevo (guarda estado entre cuadros y no es thread-safe: uno por sesión o video)."""
    return Detector(pose=True)


_bloqueo_detector = threading.Lock()


@lru_cache(maxsize=1)
def obtener_detector() -> Detector:
    return crear_detector()


def detectar_manos_en_cuadro(cuadro_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Detección serializada de un cuadro suelto (sin sesión)."""
    with _bloqueo_detector:
        izq, der, _ = obtener_detector().procesar(cuadro_bgr, time.time() * 1000)
        return izq, der
