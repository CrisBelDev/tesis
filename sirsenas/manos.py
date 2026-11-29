"""Normalización geométrica de las manos (126 valores por cuadro), idéntica a la tesis."""

from typing import Optional, Tuple
import numpy as np


def normalizar_mano_lstm(puntos_crudos: Optional[np.ndarray]) -> np.ndarray:
    """Normaliza una mano: muñeca centrada en cámara, dedos relativos a la muñeca y escalados."""
    if puntos_crudos is None:
        return np.zeros(63, dtype=np.float32)

    muneca = puntos_crudos[0].copy()
    muneca_global = np.array([muneca[0] - 0.5, muneca[1] - 0.5, muneca[2]], dtype=np.float32)

    dedos_relativos = puntos_crudos[1:] - muneca
    distancias = np.linalg.norm(dedos_relativos, axis=1)
    escala = np.max(distancias) if len(distancias) > 0 else 0.0

    if escala > 1e-6:
        dedos_norm = dedos_relativos / escala
    else:
        dedos_norm = np.zeros_like(dedos_relativos)

    return np.concatenate([muneca_global, dedos_norm.flatten()]).astype(np.float32)


def preprocesar_para_lstm(
    puntos_izq: Optional[np.ndarray],
    puntos_der: Optional[np.ndarray],
) -> np.ndarray:
    """Vector (126,): [0:63] mano izquierda, [63:126] mano derecha."""
    vec_izq = normalizar_mano_lstm(puntos_izq)
    vec_der = normalizar_mano_lstm(puntos_der)
    return np.concatenate([vec_izq, vec_der]).astype(np.float32)


normalizar_mano_v2 = normalizar_mano_lstm


def normalizar_puntos_grafo_mano(puntos_crudos: Optional[np.ndarray]) -> np.ndarray:
    """Normaliza los 21 nodos articulares de una mano a forma (21, 3)."""
    nodos_mano = np.zeros((21, 3), dtype=np.float32)
    if puntos_crudos is None:
        return nodos_mano

    muneca = puntos_crudos[0].copy()
    nodos_mano[0] = np.array([muneca[0] - 0.5, muneca[1] - 0.5, muneca[2]], dtype=np.float32)

    dedos_relativos = puntos_crudos[1:] - muneca
    distancias = np.linalg.norm(dedos_relativos, axis=1)
    escala = np.max(distancias) if len(distancias) > 0 else 0.0

    if escala > 1e-6:
        nodos_mano[1:] = (dedos_relativos / escala).astype(np.float32)

    return nodos_mano


def preprocesar_para_stgcn(
    puntos_izq: Optional[np.ndarray],
    puntos_der: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Devuelve nodos (42, 3) y máscara binaria (42, 1) por presencia de cada mano."""
    nodos = np.zeros((42, 3), dtype=np.float32)
    mascara = np.zeros((42, 1), dtype=np.float32)

    if puntos_izq is not None:
        nodos[:21, :] = normalizar_puntos_grafo_mano(puntos_izq)
        mascara[:21, 0] = 1.0

    if puntos_der is not None:
        nodos[21:, :] = normalizar_puntos_grafo_mano(puntos_der)
        mascara[21:, 0] = 1.0

    return nodos, mascara
