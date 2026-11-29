"""
Características v5: manos (126, idénticas a la v4 y al prototipo) + referencia corporal (47).

Bloque de manos [0:126]: preprocesar_para_lstm (muñeca en coordenadas de cámara, dedos relativos
a la muñeca y escalados). Así el modelo 5a (solo manos) es directamente comparable con la v4.

Bloque corporal [126:173] — todo en un sistema centrado en el punto medio de los hombros y
escalado por el ancho de hombros, con x corregida por la relación de aspecto del video
(las coordenadas de MediaPipe están normalizadas por ancho y alto por separado):
  [126:148] 11 puntos de pose (nariz, ojos, orejas, comisuras, hombros, codos) en (x, y)    22
  [148:164] por mano: muñeca y puntas de pulgar, índice y medio respecto al cuerpo           16
  [164:170] por mano: distancia de la punta del índice a nariz, boca y ojos                 6
  [170:172] presencia de la mano izquierda / derecha                                       2
  [172]     el video tiene referencia corporal (1) o no (0)                                 1

La referencia (centro y escala) es la mediana del video/segmento: el cuerpo casi no se mueve
mientras las manos sí, y la mediana resiste cuadros en los que la mano tapa un hombro. Los puntos
de pose con visibilidad < 0,5 se rellenan por interpolación temporal.
Las mismas funciones sirven para el prototipo en vivo (sobre los cuadros de un segmento).
"""

from typing import Optional

import numpy as np

DIM_MANOS = 126
DIM_CUERPO = 47
DIM_TOTAL = DIM_MANOS + DIM_CUERPO
VIS_MIN = 0.5
# Índices dentro de los 11 puntos guardados (api.inferencia.detector.INDICES_POSE)
NARIZ, OJO_I, OJO_D, OREJA_I, OREJA_D, BOCA_I, BOCA_D, HOMBRO_I, HOMBRO_D = range(9)
PUNTAS = (0, 4, 8, 12)   # muñeca, pulgar, índice, medio


def _interpolar(serie: np.ndarray, valido: np.ndarray) -> Optional[np.ndarray]:
    """Rellena (T, 2) donde no es válido por interpolación lineal; None si nunca es válido."""
    if not valido.any():
        return None
    t = np.arange(len(serie))
    out = np.empty_like(serie)
    for d in range(serie.shape[1]):
        out[:, d] = np.interp(t, t[valido], serie[valido, d])
    return out


def referencia(P: np.ndarray, aspecto: float):
    """Centro (2,) y escala del cuerpo a partir de P (T, 11, 4); None si no hay hombros ni orejas."""
    xy = P[..., :2] * np.array([aspecto, 1.0], np.float32)
    vis = np.nan_to_num(P[..., 3], nan=0.0) >= VIS_MIN
    ok = vis[:, HOMBRO_I] & vis[:, HOMBRO_D]
    if ok.sum() >= 3:
        centro = np.median((xy[ok, HOMBRO_I] + xy[ok, HOMBRO_D]) / 2, axis=0)
        escala = float(np.median(np.linalg.norm(xy[ok, HOMBRO_I] - xy[ok, HOMBRO_D], axis=1)))
        if escala > 1e-3:
            return centro, escala
    ok = vis[:, OREJA_I] & vis[:, OREJA_D] & vis[:, NARIZ]
    if ok.sum() >= 3:   # primer plano sin hombros: el ancho de hombros ≈ 2,2 veces el de la cabeza
        cabeza = float(np.median(np.linalg.norm(xy[ok, OREJA_I] - xy[ok, OREJA_D], axis=1)))
        if cabeza > 1e-3:
            escala = 2.2 * cabeza
            # el punto medio de los hombros queda ≈ 1,5 anchos de cabeza por debajo de la nariz
            centro = np.median(xy[ok, NARIZ], axis=0) + np.array([0.0, 1.5 * cabeza], np.float32)
            return centro, escala
    return None


def caracteristicas_cuerpo(H: np.ndarray, M: np.ndarray, P: Optional[np.ndarray], aspecto: float) -> np.ndarray:
    """H (T, 2, 21, 3) crudos (NaN si falta), M (T, 2), P (T, 11, 4) o None → (T, 47)."""
    T = len(M)
    out = np.zeros((T, DIM_CUERPO), np.float32)
    out[:, 44] = M[:, 0]
    out[:, 45] = M[:, 1]
    if P is None or not np.isfinite(P).any():
        return out
    ref = referencia(P, aspecto)
    if ref is None:
        return out
    centro, escala = ref
    asp = np.array([aspecto, 1.0], np.float32)
    vis = np.nan_to_num(P[..., 3], nan=0.0) >= VIS_MIN
    puntos = np.zeros((T, 11, 2), np.float32)
    for j in range(11):
        s = _interpolar(np.nan_to_num(P[:, j, :2]) * asp, vis[:, j])
        if s is not None:
            puntos[:, j] = (s - centro) / escala
    out[:, 0:22] = puntos.reshape(T, 22)
    nariz = puntos[:, NARIZ]
    boca = (puntos[:, BOCA_I] + puntos[:, BOCA_D]) / 2
    ojos = (puntos[:, OJO_I] + puntos[:, OJO_D]) / 2
    for m in (0, 1):
        presente = M[:, m].astype(bool)
        if not presente.any():
            continue
        rel = (np.nan_to_num(H[:, m, PUNTAS, :2]) * asp - centro) / escala      # (T, 4, 2)
        rel[~presente] = 0.0
        out[:, 22 + 8 * m: 30 + 8 * m] = rel.reshape(T, 8)
        indice = rel[:, 2]
        for k, ref_cara in enumerate((nariz, boca, ojos)):
            d = np.linalg.norm(indice - ref_cara, axis=1)
            d[~presente] = 0.0
            out[:, 38 + 3 * m + k] = d
    out[:, 46] = 1.0
    return np.clip(out, -6.0, 6.0)


def caracteristicas_v5(X: np.ndarray, H: np.ndarray, M: np.ndarray, P: Optional[np.ndarray], aspecto: float) -> np.ndarray:
    return np.concatenate([X.astype(np.float32), caracteristicas_cuerpo(H, M, P, aspecto)], axis=1)


def h_desde_x(X: np.ndarray, M: np.ndarray, escala_mano: float) -> np.ndarray:
    """Reconstruye H aproximado (muñeca exacta; dedos con una escala típica) cuando la muestra
    se guardó antes de que existiera H (solo X/M)."""
    T = len(X)
    H = np.full((T, 2, 21, 3), np.nan, np.float32)
    for m in (0, 1):
        v = X[:, 63 * m: 63 * m + 63]
        muneca = v[:, :3] + np.array([0.5, 0.5, 0.0], np.float32)
        dedos = v[:, 3:].reshape(T, 20, 3) * escala_mano + muneca[:, None, :]
        ok = M[:, m].astype(bool)
        H[ok, m, 0] = muneca[ok]
        H[ok, m, 1:] = dedos[ok]
    return H


def escala_mano(H: np.ndarray, M: np.ndarray) -> Optional[float]:
    """Mediana de la distancia máxima muñeca→dedo (la escala que usa preprocesar_para_lstm)."""
    vals = []
    for m in (0, 1):
        ok = M[:, m].astype(bool)
        if ok.any():
            rel = H[ok, m, 1:] - H[ok, m, :1]
            vals.append(np.linalg.norm(rel, axis=2).max(1))
    return float(np.median(np.concatenate(vals))) if vals else None


# ----------------------------------------------------------------------------- grafo (ST-GCN v5)
V_GRAFO = 53          # 0–20 mano en la posición 0 de X, 21–41 mano en la posición 1, 42–52 cuerpo
CANALES_GRAFO = 5     # (x, y, z) como en la tesis + (x, y) respecto al cuerpo


def grafo_v5(X: np.ndarray, H: np.ndarray, M: np.ndarray, P: Optional[np.ndarray], aspecto: float):
    """Nodos (T, 53, 5) y máscara (T, 53) para la ST-GCN v5.

    Canales 0–2: los mismos de la ST-GCN de la tesis para las manos (muñeca en coordenadas de cámara,
    dedos relativos a la muñeca y escalados); 0 en los nodos del cuerpo.
    Canales 3–4: posición (x, y) de cada nodo en el sistema del cuerpo (centro y ancho de hombros),
    para manos y cuerpo; 0 si el video no tiene referencia corporal.
    """
    T = len(M)
    G = np.zeros((T, V_GRAFO, CANALES_GRAFO), np.float32)
    G[:, :42, :3] = X.reshape(T, 42, 3)
    mascara = np.zeros((T, V_GRAFO), np.float32)
    mascara[:, :21] = M[:, :1]
    mascara[:, 21:42] = M[:, 1:2]
    if P is None or not np.isfinite(P).any():
        return G, mascara
    ref = referencia(P, aspecto)
    if ref is None:
        return G, mascara
    centro, escala = ref
    asp = np.array([aspecto, 1.0], np.float32)
    vis = np.nan_to_num(P[..., 3], nan=0.0) >= VIS_MIN
    hay = False
    for j in range(11):
        s = _interpolar(np.nan_to_num(P[:, j, :2]) * asp, vis[:, j])
        if s is not None:
            G[:, 42 + j, 3:5] = (s - centro) / escala
            mascara[:, 42 + j] = 1.0
            hay = True
    if not hay:
        return G, mascara
    for m in (0, 1):
        ok = M[:, m].astype(bool)
        rel = (np.nan_to_num(H[:, m, :, :2]) * asp - centro) / escala      # (T, 21, 2)
        rel[~ok] = 0.0
        G[:, 21 * m: 21 * m + 21, 3:5] = rel
    return np.clip(G, -6.0, 6.0), mascara


def estirar(*arrs, T: int = 30):
    """Secuencias de menos de T cuadros: se repiten cuadros hasta T (como en el entrenamiento v5)."""
    n = len(arrs[0])
    if n >= T or n == 0:
        return arrs
    idx = np.round(np.linspace(0, n - 1, T)).astype(int)
    return tuple(a[idx] if a is not None else None for a in arrs)
