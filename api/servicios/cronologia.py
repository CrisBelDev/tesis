"""Segmentación temporal y suavizado de predicciones por ventana."""

from typing import Any, Dict, List, Tuple

import numpy as np

from api.config import FPS_CANONICO, LONGITUD_SECUENCIA, UMBRAL_ACTIVIDAD_MINIMA


def construir_ventanas(
    caracteristicas: np.ndarray,
    mascaras: np.ndarray,
    salto: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Corta el video en ventanas de 30 cuadros.

    Retorna:
        inicios (W,), ventanas (W, 30, 126), mascaras (W, 30, 2), activas (W,) bool.
        Una ventana es activa si al menos el 40 % de sus cuadros tiene una mano,
        el mismo filtro aplicado al dataset de entrenamiento.
    """
    n = len(caracteristicas)
    inicios = np.arange(0, max(0, n - LONGITUD_SECUENCIA) + 1, max(1, salto)) if n >= LONGITUD_SECUENCIA else np.zeros(0, int)
    if len(inicios) == 0:
        return (inicios, np.zeros((0, LONGITUD_SECUENCIA, caracteristicas.shape[1] if caracteristicas.ndim == 2 else 126), np.float32),
                np.zeros((0, LONGITUD_SECUENCIA, 2), bool), np.zeros(0, bool))

    idx = inicios[:, None] + np.arange(LONGITUD_SECUENCIA)[None, :]
    ventanas = caracteristicas[idx]
    vent_masc = mascaras[idx]
    actividad = (vent_masc[:, :, 0] | vent_masc[:, :, 1]).mean(axis=1)
    activas = actividad >= UMBRAL_ACTIVIDAD_MINIMA
    return inicios, ventanas, vent_masc, activas


def _tramos_activos(activas: np.ndarray) -> List[Tuple[int, int]]:
    """Intervalos [a, b) de ventanas activas consecutivas."""
    tramos, inicio = [], None
    for i, a in enumerate(activas):
        if a and inicio is None:
            inicio = i
        elif not a and inicio is not None:
            tramos.append((inicio, i))
            inicio = None
    if inicio is not None:
        tramos.append((inicio, len(activas)))
    return tramos


def suavizar_probabilidades(probs: np.ndarray, activas: np.ndarray, ventana: int) -> np.ndarray:
    """Promedio móvil centrado de tamaño `ventana`, sin cruzar tramos inactivos."""
    suav = np.array(probs, dtype=np.float32, copy=True)
    if ventana <= 1:
        return suav
    radio = ventana // 2
    for a, b in _tramos_activos(activas):
        for i in range(a, b):
            lo, hi = max(a, i - radio), min(b, i + radio + 1)
            suav[i] = probs[lo:hi].mean(axis=0)
    return suav


def segmentar_ocurrencias(
    probs: np.ndarray,
    activas: np.ndarray,
    inicios: np.ndarray,
    clases: List[str],
    confianza_minima: float,
    suavizado: int,
    min_ventanas: int,
    max_hueco: int,
) -> List[Dict[str, Any]]:
    """
    Convierte las probabilidades por ventana en una lista cronológica de ocurrencias.

    probs: (W, C) probabilidades; las filas de ventanas inactivas se ignoran.
    """
    W = len(inicios)
    if W == 0:
        return []

    suav = suavizar_probabilidades(probs, activas, suavizado)
    etiquetas = np.full(W, -1, dtype=int)
    for i in range(W):
        if activas[i]:
            c = int(np.argmax(suav[i]))
            if suav[i, c] >= confianza_minima:
                etiquetas[i] = c

    # Grupos de ventanas consecutivas con la misma etiqueta
    grupos: List[List[int]] = []  # [etiqueta, primera, ultima]
    for i in range(W):
        e = etiquetas[i]
        if e < 0:
            continue
        if grupos and grupos[-1][0] == e and grupos[-1][2] == i - 1:
            grupos[-1][2] = i
        else:
            grupos.append([e, i, i])

    # Se descartan los grupos cortos (transiciones), salvo que el grupo abarque todo un
    # tramo de actividad: un clip corto de una sola seña puede tener solo 1 ventana.
    tramo_de = np.full(W, -1, dtype=int)
    limites_tramo = _tramos_activos(activas)
    for t, (a, b) in enumerate(limites_tramo):
        tramo_de[a:b] = t

    def conservar(g):
        if (g[2] - g[1] + 1) >= max(1, min_ventanas):
            return True
        a, b = limites_tramo[tramo_de[g[1]]]
        return g[1] == a and g[2] == b - 1

    grupos = [g for g in grupos if conservar(g)]

    fusionados: List[List[int]] = []
    for g in grupos:
        if fusionados and fusionados[-1][0] == g[0] and (g[1] - fusionados[-1][2] - 1) <= max_hueco:
            fusionados[-1][2] = g[2]
        else:
            fusionados.append(list(g))

    ocurrencias = []
    for e, a, b in fusionados:
        idx = [i for i in range(a, b + 1) if activas[i]]
        conf_suav = suav[idx, e]
        conf_cruda = probs[idx, e]
        media_segmento = suav[idx].mean(axis=0)
        top = np.argsort(media_segmento)[::-1][:3]
        ocurrencias.append({
            "palabra": clases[e],
            "indice": int(e),
            "confianza_promedio": round(float(conf_suav.mean()), 4),
            "confianza_maxima": round(float(conf_cruda.max()), 4),
            "tiempo_inicio": round(float(inicios[a]) / FPS_CANONICO, 2),
            "tiempo_fin": round(float(inicios[b] + LONGITUD_SECUENCIA) / FPS_CANONICO, 2),
            "ventanas_coincidentes": len(idx),
            # Las 3 palabras más probables dentro de este segmento (la primera es la detectada)
            "candidatas": [
                {"indice": int(c), "etiqueta": clases[int(c)], "confianza": round(float(media_segmento[c]), 4)}
                for c in top
            ],
        })
    return ocurrencias


def resumir_ocurrencias(ocurrencias: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Agrupa las ocurrencias por palabra, ordenadas por número de apariciones."""
    conteo: Dict[str, Dict[str, Any]] = {}
    for o in ocurrencias:
        d = conteo.setdefault(o["palabra"], {"apariciones": 0, "confianza_maxima": 0.0, "suma": 0.0})
        d["apariciones"] += 1
        d["confianza_maxima"] = max(d["confianza_maxima"], o["confianza_maxima"])
        d["suma"] += o["confianza_promedio"]
    return {
        palabra: {
            "apariciones": d["apariciones"],
            "confianza_maxima": round(d["confianza_maxima"], 4),
            "confianza_promedio": round(d["suma"] / d["apariciones"], 4),
        }
        for palabra, d in sorted(conteo.items(), key=lambda x: (-x[1]["apariciones"], -x[1]["suma"]))
    }
