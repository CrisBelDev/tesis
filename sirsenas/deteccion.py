"""
Detección de manos y pose con MediaPipe Tasks (HandLandmarker + PoseLandmarker, modo video).

Es la MISMA API y los mismos modelos .task que usa el navegador en la cámara en vivo, así el
corpus (extraído en Colab), la cámara del navegador y la detección del servidor ven los puntos
de la misma forma. (MediaPipe ≥ 1.0 ya no trae la API antigua mp.solutions de la tesis.)

Convención de manos (igual que la tesis y el navegador): la posición 0 («izquierda») es la mano
que MediaPipe Tasks etiqueta «Right» y la posición 1 («derecha») la que etiqueta «Left».
"""

from typing import Optional, Tuple

import numpy as np

from sirsenas import config as C

# Puntos de BlazePose que se guardan: nariz, ojos, orejas, comisuras de la boca, hombros y codos
INDICES_POSE = (0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14)
NOMBRES_POSE = ("nariz", "ojo_izq", "ojo_der", "oreja_izq", "oreja_der", "boca_izq", "boca_der",
                "hombro_izq", "hombro_der", "codo_izq", "codo_der")
NUM_PUNTOS_POSE = len(INDICES_POSE)
CONFIANZA = 0.5


class Detector:
    """Manos + pose para una secuencia de cuadros (un detector por video o sesión: guarda estado)."""

    def __init__(self, pose: bool = True):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        self._mp = mp
        modo = vision.RunningMode.VIDEO
        self.manos = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(C.MODELO_MANOS)), running_mode=modo, num_hands=2,
            min_hand_detection_confidence=CONFIANZA, min_hand_presence_confidence=CONFIANZA,
            min_tracking_confidence=CONFIANZA))
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(C.MODELO_POSE)), running_mode=modo, num_poses=1,
            min_pose_detection_confidence=CONFIANZA, min_pose_presence_confidence=CONFIANZA,
            min_tracking_confidence=CONFIANZA)) if pose else None
        self.t_ultimo = -1

    def procesar(self, cuadro_bgr: np.ndarray, t_ms: float) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """(izquierda (21,3) | None, derecha (21,3) | None, pose (11,4) | None) de un cuadro BGR."""
        import cv2
        t = int(t_ms)
        if t <= self.t_ultimo:          # MediaPipe exige marcas de tiempo crecientes
            t = self.t_ultimo + 1
        self.t_ultimo = t
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(cuadro_bgr, cv2.COLOR_BGR2RGB)))
        r = self.manos.detect_for_video(img, t)
        izq = der = None
        for lm, lado in zip(r.hand_landmarks or [], r.handedness or []):
            puntos = np.array([[q.x, q.y, q.z] for q in lm], np.float32)
            nombre = lado[0].category_name if lado else ""
            if nombre == "Right" and izq is None:
                izq = puntos
            elif nombre == "Left" and der is None:
                der = puntos
        pose = None
        if self.pose is not None:
            rp = self.pose.detect_for_video(img, t)
            if rp.pose_landmarks:
                lm = rp.pose_landmarks[0]
                pose = np.array([[lm[i].x, lm[i].y, lm[i].z, lm[i].visibility if lm[i].visibility is not None else 0.0]
                                 for i in INDICES_POSE], np.float32)
        return izq, der, pose

    def cerrar(self):
        for d in (self.manos, self.pose):
            if d is not None:
                d.close()


def leer_cuadros(ruta, fps_salida: float = C.FPS):
    """Cuadros BGR remuestreados a 30 FPS (se repite o salta el cuadro más cercano, como la tesis).
    Genera (cuadro, copias, ancho, alto, índice del primer cuadro canónico)."""
    import cv2
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir {ruta}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0 or np.isnan(fps) or fps > 240:
        fps = fps_salida
    paso = fps / fps_salida
    ancho, alto = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    k = indice = 0
    try:
        while True:
            ok, cuadro = cap.read()
            if not ok:
                break
            k0, copias = k, 0
            while int(round(k * paso)) == indice:
                copias += 1
                k += 1
            if copias:
                yield cuadro, copias, ancho, alto, k0
            indice += 1
    finally:
        cap.release()


def extraer_video(ruta, pose: bool = True):
    """Secuencia a 30 FPS de un video: X (T,126), M (T,2), H (T,2,21,3), P (T,11,4), aspecto."""
    from sirsenas.manos import preprocesar_para_lstm
    det = Detector(pose=pose)
    X, M, H, P = [], [], [], []
    aspecto = None
    try:
        for cuadro, copias, ancho, alto, k0 in leer_cuadros(ruta):
            aspecto = aspecto or (ancho / alto if alto else 1.0)
            izq, der, p = det.procesar(cuadro, k0 * 1000.0 / C.FPS)
            x = preprocesar_para_lstm(izq, der)
            m = np.array([izq is not None, der is not None])
            h = np.full((2, 21, 3), np.nan, np.float32)
            if izq is not None:
                h[0] = izq
            if der is not None:
                h[1] = der
            p = p if p is not None else np.full((NUM_PUNTOS_POSE, 4), np.nan, np.float32)
            for _ in range(copias):
                X.append(x); M.append(m); H.append(h); P.append(p)
    finally:
        det.cerrar()
    X = np.asarray(X, np.float32).reshape(-1, 126)
    M = np.asarray(M, bool).reshape(-1, 2)
    H = np.asarray(H, np.float32).reshape(-1, 2, 21, 3)
    P = np.asarray(P, np.float32).reshape(-1, NUM_PUNTOS_POSE, 4)
    return X, M, H, P, float(aspecto or 1.0)
