"""Extracción de manos y pose de un video completo (MediaPipe Tasks), a 30 FPS y en tramos paralelos."""

import multiprocessing as mp
import os
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from api.config import (
    ANCHO_MAXIMO_PROCESAMIENTO,
    FPS_CANONICO,
    LONGITUD_SECUENCIA,
    PROCESOS_EXTRACCION,
    SEGUNDOS_POR_TRAMO,
)

CUADROS_CALENTAMIENTO = 15  # cuadros canónicos previos al tramo para estabilizar seguimiento


@dataclass
class CaracteristicasVideo:
    caracteristicas: np.ndarray      # X (T, 126) manos normalizadas
    mascaras: np.ndarray             # M (T, 2)
    fps_original: float
    cuadros_originales: int
    manos: np.ndarray = None         # H (T, 2, 21, 3) manos crudas (NaN si falta)
    pose: np.ndarray = None          # P (T, 11, 4) rostro, hombros y codos (NaN si falta)
    aspecto: float = 4 / 3           # ancho / alto

    @property
    def total_cuadros(self) -> int:
        return int(len(self.caracteristicas))

    @property
    def duracion_segundos(self) -> float:
        return self.total_cuadros / FPS_CANONICO


def _redimensionar(cuadro: np.ndarray) -> np.ndarray:
    alto, ancho = cuadro.shape[:2]
    if ancho <= ANCHO_MAXIMO_PROCESAMIENTO:
        return cuadro
    nuevo_alto = max(1, int(round(alto * ANCHO_MAXIMO_PROCESAMIENTO / ancho)))
    return cv2.resize(cuadro, (ANCHO_MAXIMO_PROCESAMIENTO, nuevo_alto), interpolation=cv2.INTER_AREA)


def _procesar_tramo(
    args,
    progreso_local: Optional[Callable[[float], None]] = None,
    total_canonico: int = 0,
    al_avanzar_bloque: Optional[Callable[..., None]] = None,
    cuadros_bloque: int = 300,
):
    from api.inferencia.detector import crear_detector
    from api.inferencia.preprocesamiento import preprocesar_para_lstm

    ruta, paso, k_inicio, k_fin, k_calentamiento = args
    k = k_calentamiento
    indice = int(round(k * paso))

    captura = cv2.VideoCapture(ruta)
    if indice > 0:
        captura.set(cv2.CAP_PROP_POS_FRAMES, indice)
    detector = crear_detector()
    caracteristicas, mascaras, manos, poses = [], [], [], []
    emitidos = 0
    try:
        while k_fin is None or k < k_fin:
            ok, cuadro = captura.read()
            if not ok:
                break
            copias = 0
            while int(round(k * paso)) == indice and (k_fin is None or k < k_fin):
                copias += 1
                k += 1
            if copias:
                izq, der, pose = detector.procesar(_redimensionar(cuadro), (k - copias) * 1000.0 / FPS_CANONICO)
                vector = preprocesar_para_lstm(izq, der)
                mascara = np.array([izq is not None, der is not None], dtype=bool)
                h = np.full((2, 21, 3), np.nan, np.float32)
                if izq is not None:
                    h[0] = izq
                if der is not None:
                    h[1] = der
                p = pose if pose is not None else np.full((11, 4), np.nan, np.float32)
                for j in range(copias):
                    if k - copias + j >= k_inicio:
                        caracteristicas.append(vector)
                        mascaras.append(mascara)
                        manos.append(h)
                        poses.append(p)
                if total_canonico > 0:
                    frac = min(0.99, len(caracteristicas) / total_canonico)
                    if progreso_local and len(caracteristicas) % 15 < copias:
                        progreso_local(frac)
                    if al_avanzar_bloque and len(caracteristicas) - emitidos >= cuadros_bloque:
                        al_avanzar_bloque(*_apilar(caracteristicas[emitidos:], mascaras[emitidos:], manos[emitidos:], poses[emitidos:]), frac)
                        emitidos = len(caracteristicas)
            indice += 1
    finally:
        captura.release()
        detector.cerrar()

    X, M, H, P = _apilar(caracteristicas, mascaras, manos, poses)
    if al_avanzar_bloque and len(X) > emitidos:
        al_avanzar_bloque(X[emitidos:], M[emitidos:], H[emitidos:], P[emitidos:], 1.0)
    return X, M, H, P, indice


def _apilar(caracteristicas, mascaras, manos, poses):
    return (np.asarray(caracteristicas, dtype=np.float32).reshape(-1, 126), np.asarray(mascaras, dtype=bool).reshape(-1, 2),
            np.asarray(manos, dtype=np.float32).reshape(-1, 2, 21, 3), np.asarray(poses, dtype=np.float32).reshape(-1, 11, 4))


def _procesar_tramo_indexado(args):
    indice, tramo = args
    return indice, _procesar_tramo(tramo)


def _propiedades(ruta_video: str) -> Tuple[float, int, float]:
    captura = cv2.VideoCapture(ruta_video)
    if not captura.isOpened():
        raise ValueError("No se pudo abrir el archivo de video especificado.")
    fps = float(captura.get(cv2.CAP_PROP_FPS) or 0.0)
    total = int(captura.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ancho, alto = captura.get(cv2.CAP_PROP_FRAME_WIDTH), captura.get(cv2.CAP_PROP_FRAME_HEIGHT)
    captura.release()
    if fps <= 0 or np.isnan(fps) or fps > 240:
        fps = FPS_CANONICO
    return fps, total, (ancho / alto if ancho and alto else 4 / 3)


def extraer_caracteristicas_video(
    ruta_video: str,
    progreso: Optional[Callable[[float], None]] = None,
    procesos: Optional[int] = None,
    al_completar_tramo: Optional[Callable[..., None]] = None,
) -> CaracteristicasVideo:
    """Lee el video, detecta manos y pose y devuelve la secuencia a 30 FPS.
    `al_completar_tramo(X, M, H, P, fraccion)` recibe los cuadros nuevos a medida que avanzan."""
    fps, total_original, aspecto = _propiedades(ruta_video)
    paso = fps / FPS_CANONICO
    procesos = PROCESOS_EXTRACCION if procesos is None else procesos
    total_canonico = int(round(total_original / paso)) if total_original > 0 else 0

    segundos_tramo = min(SEGUNDOS_POR_TRAMO, 10.0) if al_completar_tramo else SEGUNDOS_POR_TRAMO
    cuadros_tramo = int(segundos_tramo * FPS_CANONICO)

    if procesos <= 1 or total_canonico < 2 * cuadros_tramo:
        tramos = [(ruta_video, paso, 0, None, 0)]
    else:
        limites = list(range(0, total_canonico, cuadros_tramo))
        tramos = []
        for i, a in enumerate(limites):
            b = limites[i + 1] if i + 1 < len(limites) else None
            tramos.append((ruta_video, paso, a, b, max(0, a - CUADROS_CALENTAMIENTO)))

    partes: List[tuple] = []
    if len(tramos) == 1:
        partes.append(
            _procesar_tramo(
                tramos[0],
                progreso_local=progreso,
                total_canonico=total_canonico,
                al_avanzar_bloque=al_completar_tramo,
                cuadros_bloque=int(10.0 * FPS_CANONICO),
            )
        )
    else:
        contexto = mp.get_context("spawn")
        resultados = [None] * len(tramos)
        siguiente_emitir = 0
        with contexto.Pool(min(procesos, len(tramos))) as pool:
            for completados, (i, parte) in enumerate(
                pool.imap_unordered(_procesar_tramo_indexado, list(enumerate(tramos))),
                start=1,
            ):
                resultados[i] = parte
                frac = completados / len(tramos)
                if progreso:
                    progreso(frac)
                if al_completar_tramo:
                    while siguiente_emitir < len(tramos) and resultados[siguiente_emitir] is not None:
                        X_t, M_t, H_t, P_t, _ = resultados[siguiente_emitir]
                        al_completar_tramo(X_t, M_t, H_t, P_t, frac)
                        siguiente_emitir += 1
        partes.extend(resultados)
    if progreso:
        progreso(1.0)

    if partes:
        X, M, H, P = (np.concatenate([p[i] for p in partes]) for i in range(4))
    else:
        X, M, H, P = _apilar([], [], [], [])
    cuadros_leidos = max((p[4] for p in partes), default=0)

    if 0 < len(X) < LONGITUD_SECUENCIA:
        idx = np.round(np.linspace(0, len(X) - 1, LONGITUD_SECUENCIA)).astype(int)
        X, M, H, P = X[idx], M[idx], H[idx], P[idx]

    return CaracteristicasVideo(
        caracteristicas=X,
        mascaras=M,
        fps_original=fps,
        cuadros_originales=max(cuadros_leidos, total_original),
        manos=H,
        pose=P,
        aspecto=aspecto,
    )
