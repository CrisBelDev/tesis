"""Reconocimiento en tiempo real con la cámara web.

Aplica a la transmisión de la cámara la misma canalización que al video subido
(sección 3.7 y 3.10.3 de la tesis):

1. Detección de manos y pose con MediaPipe Tasks (en el navegador o, si se elige, en el servidor).
2. Características de cada modelo (manos + rostro y hombros) calculadas como al entrenar.
3. Remuestreo a 30 FPS según la marca de tiempo de cada cuadro: si la cámara entrega
   menos cuadros por segundo, el cuadro más cercano se repite, igual que con un video
   de baja frecuencia.
4. Ventanas de 30 cuadros con salto de 10 y filtro de actividad del 40 %.
5. Cronología (suavizado de 3 ventanas, confianza mínima 0,70, mínimo 2 ventanas
   y fusión de huecos de 1 ventana) sobre el historial de la sesión.

Además se registran, sin usarlos en la predicción actual, los landmarks crudos de las manos y
11 puntos de referencia del cuerpo (rostro, hombros y codos de MediaPipe Pose). Se guardan en
las muestras de retroalimentación para entrenar un modelo que mida la mano respecto al rostro.
"""

import logging
import threading
import time
import uuid
from collections import deque
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import HTTPException

from api.config import (
    ANCHO_MAXIMO_PROCESAMIENTO,
    ASPECTO_CAMARA_DEFECTO,
    CONFIANZA_MINIMA,
    FPS_CANONICO,
    LONGITUD_SECUENCIA,
    MAX_HUECO_VENTANAS,
    MIN_VENTANAS_OCURRENCIA,
    SALTO_VENTANA_VIDEO,
    SUAVIZADO_VENTANAS,
    TIEMPO_VIDA_SESION_SEGUNDOS,
    UMBRAL_ACTIVIDAD_MINIMA,
)
from api.inferencia.detector import INDICES_POSE, NUM_PUNTOS_POSE, crear_detector
from sirsenas.caracteristicas import estirar
from api.inferencia.preprocesamiento import preprocesar_para_lstm
from api.inferencia.selector_modelo import normalizar_modalidad_camara, obtener_predictor
from api.inferencia.vocabularios import normalizar_vocabulario
from api.servicios.cronologia import _tramos_activos, construir_ventanas, segmentar_ocurrencias

logger = logging.getLogger(__name__)

PERIODO_CANONICO_MS = 1000.0 / FPS_CANONICO
# Si no llegan cuadros durante este tiempo (pestaña oculta, cámara detenida) se corta
# la secuencia en lugar de repetir el último cuadro durante segundos.
HUECO_MAXIMO_MS = 500.0
# Historial de ventanas que se conserva para la cronología (3 ventanas por segundo).
MAX_VENTANAS_HISTORIAL = 1800   # 10 minutos
VENTANAS_A_RECORTAR = 600
MAX_SESIONES = 8
# Cuadros canónicos que se conservan para extraer muestras de retroalimentación (~9 MB).
MAX_CUADROS_HISTORIAL = int(FPS_CANONICO * 600)   # 10 minutos
MARGEN_MUESTRA_CUADROS = 10                       # 1/3 s antes y después del tramo de la seña

# Segmentación por presencia de manos (modo evaluación): una seña empieza en el primer cuadro con
# al menos una mano y termina cuando no se ve ninguna durante FIN_SEGMENTO_SIN_MANOS cuadros. La
# seña completa se clasifica promediando sus ventanas (votación suave, como en la evaluación por
# video de la tesis), sin depender de la cronología en vivo.
FIN_SEGMENTO_SIN_MANOS = 12          # 0,4 s sin manos cierran la seña
MIN_CUADROS_CON_MANOS = 8            # menos de ~0,25 s con manos se considera ruido
MAX_CUADROS_SEGMENTO = int(FPS_CANONICO * 10)
SALTO_VENTANA_SEGMENTO = 5           # mismo salto que las ventanas de entrenamiento
# Modelo v5 (manos + rostro y hombros): la referencia del cuerpo (centro y ancho de hombros) es la
# mediana de varios cuadros; en la traducción continua se toman los últimos 3 s.
CONTEXTO_CUERPO_CUADROS = int(FPS_CANONICO * 3)

# Encuadre: una mano solo cuenta si se ve a la persona y su tamaño es razonable, como en los datos
# de entrenamiento. En los cuadros con mano, los dos hombros son visibles en el 100 % del corpus y
# en el 99,1 % de las muestras de cámara, y la mano mide como máximo 0,99 veces el ancho de los
# hombros. Así, con el celular muy cerca (sin cuerpo a la vista) no se traduce una mano suelta.
VISIBILIDAD_MIN_HOMBROS = 0.5
MAX_MANO_SOBRE_HOMBROS = 1.6
MAX_MANO_SOBRE_IMAGEN = 0.75          # respaldo si el navegador no envía la pose
HOMBROS = (7, 8)                      # hombro izquierdo y derecho dentro de los 11 puntos de pose


class SesionCamara:
    """Estado de una transmisión de cámara: detector, búfer a 30 FPS e historial de ventanas."""

    def __init__(self, modalidad: str, vocabulario: str, confianza_minima: float, una_sena_por_pausa: bool = True,
                 aspecto: Optional[float] = None):
        self.id = uuid.uuid4().hex
        # Relación ancho/alto del video: las coordenadas de MediaPipe se normalizan por ancho y alto
        # por separado y el modelo v5 mide distancias en el plano (x corregida por el aspecto).
        self.aspecto = float(aspecto) if aspecto and 0.2 < aspecto < 5 else ASPECTO_CAMARA_DEFECTO
        self.modalidad = modalidad
        self.vocabulario = vocabulario
        self.confianza_minima = confianza_minima
        # Modo "una seña por pausa": en cada tramo de actividad (entre dos pausas con las manos
        # abajo) se reporta solo la palabra con más evidencia, y se confirma al terminar el tramo.
        # Evita que el movimiento de bajar las manos se traduzca como otra palabra.
        self.una_sena_por_pausa = una_sena_por_pausa
        # Captura de palabras nuevas: se delimitan y guardan las señas sin que el modelo prediga.
        self.solo_captura = False
        self.modelos = ["lstm", "st_gcn"] if modalidad == "comparacion" else [modalidad]
        self.clases = obtener_predictor(self.modelos[0], vocabulario).nombres_clases
        # La primera llamada compila el grafo (~1 s): se hace aquí para que no congele la cámara.
        for m in self.modelos:
            p = obtener_predictor(m, vocabulario)
            p.predecir_rapido(np.zeros((1, LONGITUD_SECUENCIA, p.dimension), np.float32),
                              np.zeros((1, LONGITUD_SECUENCIA, 2), bool))

        self.bloqueo = threading.Lock()
        # El detector de MediaPipe del servidor se crea al recibir la primera imagen; si el
        # navegador detecta las manos y envía los landmarks, no hace falta.
        self.detector = None
        self.ultimo_acceso = time.time()

        # Remuestreo
        self.t_origen: Optional[float] = None     # ms del primer cuadro
        self.t_ultimo: Optional[float] = None     # ms del último cuadro recibido
        self.k_siguiente = 0                      # próximo índice de cuadro canónico (30 FPS)
        self.ultimo_vector = np.zeros(126, np.float32)
        self.ultima_mascara = np.zeros(2, bool)
        self.ultimo_crudo = (None, None, None)    # (mano izq. (21,3), mano der. (21,3), pose (11,4))
        self.pose_recibida = False                # si llega pose, se exige ver los hombros
        self.encuadre: Optional[str] = None       # None, "sin_cuerpo" o "muy_cerca" (último cuadro)
        self.vectores: deque = deque(maxlen=LONGITUD_SECUENCIA)
        self.mascaras: deque = deque(maxlen=LONGITUD_SECUENCIA)
        self.cuadros_desde_evaluacion = 0
        # (índice canónico, vector de 126, máscara, crudos) de cada cuadro a 30 FPS, para guardar muestras
        self.historial_cuadros: deque = deque(maxlen=MAX_CUADROS_HISTORIAL)

        # Segmentos (señas delimitadas por la presencia de manos)
        self.seg_inicio: Optional[int] = None
        self.seg_ultimo_con_manos: Optional[int] = None
        self.seg_cuadros_con_manos = 0
        self.segmentos: List[Dict[str, Any]] = []

        # Historial de ventanas (para la cronología)
        self.inicios: List[int] = []
        self.activas: List[bool] = []
        self.probs: Dict[str, List[np.ndarray]] = {m: [] for m in self.modelos}
        self.ocurrencias_cerradas: Dict[str, List[Dict[str, Any]]] = {m: [] for m in self.modelos}
        self.ultima_ventana: Dict[str, Any] = {}

        # Estadísticas
        self.cuadros_recibidos = 0
        self.cuadros_descartados = 0
        self.fps_recepcion = 0.0

    def cerrar(self):
        try:
            if self.detector is not None:
                self.detector.cerrar()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Remuestreo a 30 FPS
    # ------------------------------------------------------------------

    def _agregar_canonico(self, vector: np.ndarray, mascara: np.ndarray, crudo=(None, None, None)) -> bool:
        """Agrega un cuadro canónico; devuelve True si corresponde evaluar una ventana."""
        self.vectores.append(vector)
        self.mascaras.append(mascara)
        self.historial_cuadros.append((self.k_siguiente, vector, mascara, crudo))
        self._seguir_segmento(self.k_siguiente, bool(mascara.any()))
        self.k_siguiente += 1
        self.cuadros_desde_evaluacion += 1
        if len(self.vectores) == LONGITUD_SECUENCIA and self.cuadros_desde_evaluacion >= SALTO_VENTANA_VIDEO:
            self.cuadros_desde_evaluacion = 0
            return True
        return False

    def _cortar_secuencia(self, t_rel: float):
        """Tras un hueco largo se vacía el búfer y se marca una ventana inactiva."""
        self.vectores.clear()
        self.mascaras.clear()
        self.cuadros_desde_evaluacion = 0
        if self.seg_inicio is not None:
            self._cerrar_segmento()
        self.k_siguiente = int(np.floor(t_rel / PERIODO_CANONICO_MS))
        if self.activas and self.activas[-1]:
            # Más ventanas inactivas que el hueco que se fusiona: la seña de antes y la de después
            # de la pausa (p. ej. la misma palabra repetida) no se unen en una sola ocurrencia.
            for _ in range(MAX_HUECO_VENTANAS + 1):
                self.inicios.append(self.inicios[-1] + SALTO_VENTANA_VIDEO)
                self.activas.append(False)
                for m in self.modelos:
                    self.probs[m].append(np.zeros(len(self.clases), np.float32))

    # ------------------------------------------------------------------
    # Segmentos: una seña = desde que aparece una mano hasta que no se ve ninguna
    # ------------------------------------------------------------------

    def _seguir_segmento(self, k: int, hay_manos: bool):
        if hay_manos:
            if self.seg_inicio is None:
                self.seg_inicio = k
                self.seg_cuadros_con_manos = 0
            self.seg_ultimo_con_manos = k
            self.seg_cuadros_con_manos += 1
            if k - self.seg_inicio + 1 >= MAX_CUADROS_SEGMENTO:
                self._cerrar_segmento()
        elif self.seg_inicio is not None and k - self.seg_ultimo_con_manos >= FIN_SEGMENTO_SIN_MANOS:
            self._cerrar_segmento()

    def _cuadros(self, k0: int, k1: int):
        """X, M, H, P de los cuadros canónicos con índice en [k0, k1)."""
        # El historial está ordenado por k: se recorre desde el final y se corta al pasar k0, en vez de
        # revisar los hasta 10 minutos de cuadros guardados en cada ventana.
        seleccion = []
        for k, v, m, c in reversed(self.historial_cuadros):
            if k < k0:
                break
            if k < k1:
                seleccion.append((v, m, c))
        seleccion.reverse()
        X = np.asarray([v for v, _, _ in seleccion], dtype=np.float32).reshape(-1, 126)
        M = np.asarray([m for _, m, _ in seleccion], dtype=bool).reshape(-1, 2)
        H = np.full((len(seleccion), 2, 21, 3), np.nan, np.float32)
        P = np.full((len(seleccion), NUM_PUNTOS_POSE, 4), np.nan, np.float32)
        for i, (_, _, (izq, der, pose)) in enumerate(seleccion):
            if izq is not None:
                H[i, 0] = izq
            if der is not None:
                H[i, 1] = der
            if pose is not None:
                P[i] = pose
        return X, M, H, P

    def _cerrar_segmento(self):
        k_ini, k_fin = self.seg_inicio, self.seg_ultimo_con_manos + 1
        con_manos = self.seg_cuadros_con_manos
        self.seg_inicio = self.seg_ultimo_con_manos = None
        self.seg_cuadros_con_manos = 0
        if con_manos < MIN_CUADROS_CON_MANOS:
            return
        k0, k1 = k_ini - MARGEN_MUESTRA_CUADROS, k_fin + MARGEN_MUESTRA_CUADROS
        X, M, H, P = self._cuadros(k0, k1)
        # Igual que las muestras de cámara al entrenar: se estira a 30 cuadros si es corta y la
        # referencia del cuerpo es la mediana del segmento. Cada modelo calcula sus características.
        X5, M5, H5, P5 = estirar(X, M, H, P, T=LONGITUD_SECUENCIA)
        entradas = {}
        for m in self.modelos:
            pred = obtener_predictor(m, self.vocabulario)
            entradas[m] = construir_ventanas(pred.caracteristicas(X5, H5, M5, P5, self.aspecto), M5, SALTO_VENTANA_SEGMENTO)[1:]
        if len(X) < LONGITUD_SECUENCIA:   # seña corta: se completa con cuadros sin manos
            falta = LONGITUD_SECUENCIA - len(X)
            X = np.vstack([X, np.zeros((falta, 126), np.float32)])
            M = np.vstack([M, np.zeros((falta, 2), bool)])
        _, ventanas, mascaras, activas = construir_ventanas(X, M, SALTO_VENTANA_SEGMENTO)
        segmento = {
            "id": len(self.segmentos) + 1,
            "tiempo_inicio": round(k_ini / FPS_CANONICO, 2),
            "tiempo_fin": round(k_fin / FPS_CANONICO, 2),
            "segundos": round((k_fin - k_ini) / FPS_CANONICO, 2),
            "ventanas": int(activas.sum()),
            "modelos": {},
            "_k": (k0, k1),
        }
        for m in self.modelos:
            pred = obtener_predictor(m, self.vocabulario)
            ven, mas, act = entradas[m]
            if not act.any() or self.solo_captura:
                segmento["modelos"][m] = None
                continue
            probs = pred.predecir_rapido(ven[act], mas[act]).mean(axis=0)
            top = np.argsort(probs)[::-1][:3]
            segmento["modelos"][m] = {
                "palabra": self.clases[int(top[0])],
                "confianza": round(float(probs[top[0]]), 4),
                "candidatas": [{"etiqueta": self.clases[int(i)], "confianza": round(float(probs[i]), 4)} for i in top],
            }
        self.segmentos.append(segmento)
        if len(self.segmentos) > 500:
            self.segmentos = self.segmentos[-500:]

    def estado_segmento(self) -> Dict[str, Any]:
        ultimo = self.segmentos[-1] if self.segmentos else None
        return {
            "abierto": self.seg_inicio is not None,
            "segundos_abierto": 0.0 if self.seg_inicio is None else round((self.k_siguiente - self.seg_inicio) / FPS_CANONICO, 2),
            "ultimo": None if ultimo is None else {k: v for k, v in ultimo.items() if not k.startswith("_")},
        }

    def extraer_segmento(self, id_segmento: int):
        seg = next((x for x in self.segmentos if x["id"] == id_segmento), None)
        if seg is None:
            raise HTTPException(status_code=404, detail="Esa seña ya no está en el historial de la sesión.")
        return self._cuadros(*seg["_k"])

    # ------------------------------------------------------------------
    # Inferencia por ventana y cronología
    # ------------------------------------------------------------------

    def _evaluar_ventana(self):
        X = np.asarray(self.vectores, dtype=np.float32)[None]          # (1, 30, 126)
        M = np.asarray(self.mascaras, dtype=bool)[None]               # (1, 30, 2)
        actividad = float((M[0, :, 0] | M[0, :, 1]).mean())
        activa = actividad >= UMBRAL_ACTIVIDAD_MINIMA

        self.inicios.append(self.k_siguiente - LONGITUD_SECUENCIA)
        self.activas.append(activa)
        resultado = {"actividad": round(actividad, 3), "activa": activa, "modelos": {}}
        for m in self.modelos:
            if activa and not self.solo_captura:
                pred = obtener_predictor(m, self.vocabulario)
                p = pred.predecir_rapido(self._entrada(pred), M)[0]
                top = np.argsort(p)[::-1][:3]
                resultado["modelos"][m] = {
                    "etiqueta": self.clases[int(top[0])],
                    "confianza": round(float(p[top[0]]), 4),
                    "candidatas": [
                        {"etiqueta": self.clases[int(i)], "confianza": round(float(p[i]), 4)} for i in top
                    ],
                }
            else:
                p = np.zeros(len(self.clases), np.float32)
            self.probs[m].append(np.asarray(p, dtype=np.float32))
        self.ultima_ventana = resultado

        if len(self.inicios) > MAX_VENTANAS_HISTORIAL:
            self._recortar_historial()

    def _entrada(self, pred) -> np.ndarray:
        """Ventana actual (1, 30, D) con las características del modelo; la referencia del cuerpo se
        calcula sobre los últimos CONTEXTO_CUERPO_CUADROS cuadros."""
        X, M, H, P = self._cuadros(self.k_siguiente - CONTEXTO_CUERPO_CUADROS, self.k_siguiente)
        return pred.caracteristicas(X, H, M, P, self.aspecto)[-LONGITUD_SECUENCIA:][None]

    def _ocurrencias(self, modelo: str) -> List[Dict[str, Any]]:
        if not self.inicios:
            return []
        return segmentar_ocurrencias(
            np.asarray(self.probs[modelo], dtype=np.float32),
            np.asarray(self.activas, dtype=bool),
            np.asarray(self.inicios, dtype=int),
            self.clases,
            confianza_minima=self.confianza_minima,
            suavizado=SUAVIZADO_VENTANAS,
            min_ventanas=MIN_VENTANAS_OCURRENCIA,
            max_hueco=MAX_HUECO_VENTANAS,
        )

    def _una_por_tramo(self, ocurrencias: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Deja una sola palabra por tramo de actividad: la de mayor evidencia
        (ventanas coincidentes × confianza promedio). `tramo_abierto` indica si el
        tramo sigue en curso (las manos aún no bajaron)."""
        if not ocurrencias:
            return []
        activas = np.asarray(self.activas, dtype=bool)
        salida = []
        for a, b in _tramos_activos(activas):
            # Los tiempos de las ocurrencias vienen redondeados a 2 decimales.
            t_ini = self.inicios[a] / FPS_CANONICO - 0.006
            t_fin = (self.inicios[b - 1] + LONGITUD_SECUENCIA) / FPS_CANONICO - 0.006
            dentro = [o for o in ocurrencias if t_ini <= o["tiempo_inicio"] < t_fin]
            if not dentro:
                continue
            mejor = dict(max(dentro, key=lambda o: o["ventanas_coincidentes"] * o["confianza_promedio"]))
            mejor["tramo_abierto"] = b == len(activas)
            salida.append(mejor)
        return salida

    def _ocurrencias_vigentes(self, modelo: str) -> List[Dict[str, Any]]:
        ocurrencias = self._ocurrencias(modelo)
        return self._una_por_tramo(ocurrencias) if self.una_sena_por_pausa else ocurrencias

    def extraer_muestra(self, tiempo_inicio: Optional[float], tiempo_fin: Optional[float]):
        """Secuencia a 30 FPS del tramo de actividad de una seña: X (T, 126) y M (T, 2) como en el
        entrenamiento, más H (T, 2, 21, 3) con las manos crudas y P (T, 11, 4) con los puntos del
        cuerpo (NaN donde no se detectaron).

        Con tiempos (los de una palabra de la transcripción) se toma el tramo entre pausas que
        la contiene; sin tiempos (seña no reconocida) se toma el último tramo con manos.
        """
        activas = np.asarray(self.activas, dtype=bool)
        tramos = _tramos_activos(activas) if len(activas) else []
        limites = None
        if tiempo_inicio is not None:
            for a, b in tramos:
                k0, k1 = self.inicios[a], self.inicios[b - 1] + LONGITUD_SECUENCIA
                if k0 / FPS_CANONICO - 0.01 <= tiempo_inicio < k1 / FPS_CANONICO:
                    limites = (k0, k1)
                    break
            if limites is None:
                limites = (int(tiempo_inicio * FPS_CANONICO), int(round((tiempo_fin or tiempo_inicio) * FPS_CANONICO)))
        elif tramos:
            a, b = tramos[-1]
            limites = (self.inicios[a], self.inicios[b - 1] + LONGITUD_SECUENCIA)
        else:
            limites = (self.k_siguiente - 3 * int(FPS_CANONICO), self.k_siguiente)

        k0, k1 = limites[0] - MARGEN_MUESTRA_CUADROS, limites[1] + MARGEN_MUESTRA_CUADROS
        return self._cuadros(k0, k1)

    def _recortar_historial(self):
        """Conserva las ocurrencias ya cerradas y descarta las ventanas más antiguas."""
        limite_s = self.inicios[VENTANAS_A_RECORTAR] / FPS_CANONICO
        for m in self.modelos:
            for o in self._ocurrencias_vigentes(m):
                if o["tiempo_fin"] <= limite_s:
                    self.ocurrencias_cerradas[m].append(o)
            self.probs[m] = self.probs[m][VENTANAS_A_RECORTAR:]
        self.inicios = self.inicios[VENTANAS_A_RECORTAR:]
        self.activas = self.activas[VENTANAS_A_RECORTAR:]

    def transcripcion(self) -> Dict[str, List[Dict[str, Any]]]:
        """Palabras reconocidas por modelo, en orden. Las del final pueden cambiar todavía."""
        if self.inicios:
            # Una ocurrencia es provisional si la siguiente ventana aún podría extenderla o
            # anularla (suavizado centrado y fusión de huecos).
            fin_seguro = (self.inicios[-1] + LONGITUD_SECUENCIA - (MAX_HUECO_VENTANAS + 1) * SALTO_VENTANA_VIDEO) / FPS_CANONICO
            sigue_activa = self.activas[-1]
        salida = {}
        for m in self.modelos:
            lista = []
            for o in self.ocurrencias_cerradas[m] + self._ocurrencias_vigentes(m):
                if self.una_sena_por_pausa:
                    provisional = bool(o.get("tramo_abierto"))
                else:
                    provisional = bool(self.inicios) and sigue_activa and o["tiempo_fin"] > fin_seguro
                lista.append({
                    "palabra": o["palabra"],
                    "confianza": o["confianza_promedio"],
                    "tiempo_inicio": o["tiempo_inicio"],
                    "tiempo_fin": o["tiempo_fin"],
                    "provisional": provisional,
                })
            salida[m] = lista
        return salida

    # ------------------------------------------------------------------
    # Procesamiento de un cuadro
    # ------------------------------------------------------------------

    def _revisar_encuadre(self, izq: Optional[np.ndarray], der: Optional[np.ndarray],
                          pose: Optional[np.ndarray]):
        """Descarta las manos que no corresponden a una persona encuadrada (ver VISIBILIDAD_MIN_HOMBROS).
        Devuelve (izq, der, motivo): motivo es None, "sin_cuerpo" o "muy_cerca"."""
        if pose is not None:
            self.pose_recibida = True
        if izq is None and der is None:
            return izq, der, None
        a = self.aspecto
        if pose is not None:
            vis = np.nan_to_num(pose[list(HOMBROS), 3], nan=0.0)
            if not (vis >= VISIBILIDAD_MIN_HOMBROS).all():
                return None, None, "sin_cuerpo"
            hi, hd = pose[HOMBROS[0]], pose[HOMBROS[1]]
            limite = MAX_MANO_SOBRE_HOMBROS * float(np.hypot((hi[0] - hd[0]) * a, hi[1] - hd[1]))
        elif self.pose_recibida:
            return None, None, "sin_cuerpo"          # hay pose en la sesión, pero no en este cuadro
        else:
            limite = MAX_MANO_SOBRE_IMAGEN           # sin pose: solo el tamaño respecto a la imagen

        def tamano(h):
            return max((h[:, 0].max() - h[:, 0].min()) * a, h[:, 1].max() - h[:, 1].min())

        filtradas = [m if m is None or tamano(m) <= limite else None for m in (izq, der)]
        cerca = any(m is not None and f is None for m, f in zip((izq, der), filtradas))
        return filtradas[0], filtradas[1], "muy_cerca" if cerca else None

    def procesar_cuadro(self, cuadro_bgr: np.ndarray, t_ms: float) -> Dict[str, Any]:
        """Detección en el servidor: MediaPipe Hands (la misma configuración del entrenamiento)."""
        inicio = time.perf_counter()
        if self.t_ultimo is not None and t_ms <= self.t_ultimo:
            self.cuadros_descartados += 1
            return {"estado": "descartado"}

        alto, ancho = cuadro_bgr.shape[:2]
        if alto:
            self.aspecto = ancho / alto
        if ancho > ANCHO_MAXIMO_PROCESAMIENTO:
            nuevo_alto = max(1, int(round(alto * ANCHO_MAXIMO_PROCESAMIENTO / ancho)))
            cuadro_bgr = cv2.resize(cuadro_bgr, (ANCHO_MAXIMO_PROCESAMIENTO, nuevo_alto), interpolation=cv2.INTER_AREA)

        if self.detector is None:
            self.detector = crear_detector()
        izq, der, pose = self.detector.procesar(cuadro_bgr, t_ms)
        return self.procesar_manos(izq, der, t_ms, inicio, pose)

    def procesar_manos(self, izq: Optional[np.ndarray], der: Optional[np.ndarray], t_ms: float,
                       inicio: Optional[float] = None, pose: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Remuestreo, ventanas y cronología a partir de los landmarks (21, 3) de cada mano,
        vengan del detector del servidor o del navegador."""
        inicio = time.perf_counter() if inicio is None else inicio
        if self.t_ultimo is not None and t_ms <= self.t_ultimo:
            self.cuadros_descartados += 1
            return {"estado": "descartado"}

        izq, der, self.encuadre = self._revisar_encuadre(izq, der, pose)
        vector = preprocesar_para_lstm(izq, der)
        mascara = np.array([izq is not None, der is not None], dtype=bool)
        crudo = (izq, der, pose)

        if self.t_origen is None:
            self.t_origen = t_ms
        t_rel = t_ms - self.t_origen
        if self.t_ultimo is not None:
            dt = t_ms - self.t_ultimo
            self.fps_recepcion = 1000.0 / dt if self.fps_recepcion == 0 else 0.9 * self.fps_recepcion + 0.1 * (1000.0 / max(dt, 1.0))
            if dt > HUECO_MAXIMO_MS:
                self._cortar_secuencia(t_rel)
        t_prev_rel = None if self.t_ultimo is None else self.t_ultimo - self.t_origen

        # Cada cuadro canónico (k / 30 s) toma el cuadro recibido más cercano en el tiempo.
        evaluar = False
        while self.k_siguiente * PERIODO_CANONICO_MS <= t_rel:
            t_k = self.k_siguiente * PERIODO_CANONICO_MS
            if t_prev_rel is not None and (t_k - t_prev_rel) < (t_rel - t_k):
                v, msk, c = self.ultimo_vector, self.ultima_mascara, self.ultimo_crudo
            else:
                v, msk, c = vector, mascara, crudo
            if self._agregar_canonico(v, msk, c):
                self._evaluar_ventana()
                evaluar = True

        self.ultimo_vector, self.ultima_mascara, self.ultimo_crudo = vector, mascara, crudo
        self.t_ultimo = t_ms
        self.cuadros_recibidos += 1

        respuesta: Dict[str, Any] = {
            "estado": "recopilando" if len(self.vectores) < LONGITUD_SECUENCIA else (
                "senando" if self.ultima_ventana.get("activa") else "reposo"),
            "cuadros_en_bufer": len(self.vectores),
            "manos": {"izquierda": izq is not None, "derecha": der is not None},
            "cuerpo": pose is not None,
            "puntos": {
                "izquierda": None if izq is None else np.round(izq[:, :2], 4).tolist(),
                "derecha": None if der is None else np.round(der[:, :2], 4).tolist(),
                "pose": None if pose is None else np.round(pose[:, [0, 1, 3]], 4).tolist(),
            },
            "fps_recepcion": round(self.fps_recepcion, 1),
            "encuadre": self.encuadre,
            "nueva_ventana": evaluar,
            "segmento": self.estado_segmento(),
        }
        if evaluar:
            respuesta["ventana"] = self.ultima_ventana
            respuesta["transcripcion"] = self.transcripcion()
            respuesta["ventanas_evaluadas"] = len(self.inicios)
        respuesta["latencia_servidor_ms"] = round((time.perf_counter() - inicio) * 1000, 1)
        return respuesta


# ---------------------------------------------------------------------------
# Registro de sesiones
# ---------------------------------------------------------------------------

_bloqueo_registro = threading.Lock()
_sesiones: Dict[str, SesionCamara] = {}


def _limpiar_inactivas():
    ahora = time.time()
    for sid in [s for s, ses in _sesiones.items() if ahora - ses.ultimo_acceso > TIEMPO_VIDA_SESION_SEGUNDOS]:
        _sesiones.pop(sid).cerrar()


def iniciar_sesion(modelo: Optional[str], vocabulario: Optional[str], confianza_minima: Optional[float],
                   una_sena_por_pausa: bool = True, aspecto: Optional[float] = None) -> Dict[str, Any]:
    sesion = SesionCamara(
        normalizar_modalidad_camara(modelo),
        normalizar_vocabulario(vocabulario),
        CONFIANZA_MINIMA if confianza_minima is None else float(confianza_minima),
        una_sena_por_pausa,
        aspecto,
    )
    with _bloqueo_registro:
        _limpiar_inactivas()
        while len(_sesiones) >= MAX_SESIONES:
            mas_antigua = min(_sesiones.values(), key=lambda s: s.ultimo_acceso)
            _sesiones.pop(mas_antigua.id).cerrar()
        _sesiones[sesion.id] = sesion
    logger.info("Sesión de cámara %s iniciada (modalidad %s).", sesion.id[:8], sesion.modalidad)
    return {
        "id_sesion": sesion.id,
        "modalidad": sesion.modalidad,
        "modelos": sesion.modelos,
        "vocabulario": sesion.vocabulario,
        "numero_clases": len(sesion.clases),
        "clases": sesion.clases,
        "aspecto": round(sesion.aspecto, 4),
        "parametros": {
            "fps_canonico": FPS_CANONICO,
            "longitud_secuencia": LONGITUD_SECUENCIA,
            "salto_ventana": SALTO_VENTANA_VIDEO,
            "umbral_actividad": UMBRAL_ACTIVIDAD_MINIMA,
            "confianza_minima": sesion.confianza_minima,
            "suavizado_ventanas": SUAVIZADO_VENTANAS,
            "min_ventanas_ocurrencia": MIN_VENTANAS_OCURRENCIA,
            "max_hueco_ventanas": MAX_HUECO_VENTANAS,
            "una_sena_por_pausa": sesion.una_sena_por_pausa,
        },
    }


def configurar_sesion(id_sesion: str, una_sena_por_pausa: Optional[bool] = None,
                      solo_captura: Optional[bool] = None) -> Dict[str, Any]:
    """Cambia el modo de segmentación (la traducción se recalcula sobre todo el historial) o activa
    la captura de palabras nuevas, en la que el modelo no predice."""
    sesion = _obtener(id_sesion)
    with sesion.bloqueo:
        if una_sena_por_pausa is not None:
            sesion.una_sena_por_pausa = una_sena_por_pausa
        if solo_captura is not None:
            sesion.solo_captura = solo_captura
        return {"una_sena_por_pausa": sesion.una_sena_por_pausa, "solo_captura": sesion.solo_captura,
                "transcripcion": sesion.transcripcion()}


def _obtener(id_sesion: str) -> SesionCamara:
    with _bloqueo_registro:
        sesion = _sesiones.get(id_sesion)
    if sesion is None:
        raise HTTPException(status_code=404, detail="La sesión de cámara no existe o expiró. Vuelva a iniciar la cámara.")
    sesion.ultimo_acceso = time.time()
    return sesion


def procesar_cuadro_camara(id_sesion: str, bytes_jpeg: bytes, t_ms: float) -> Dict[str, Any]:
    sesion = _obtener(id_sesion)
    cuadro = cv2.imdecode(np.frombuffer(bytes_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if cuadro is None:
        raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen enviada.")
    with sesion.bloqueo:   # MediaPipe guarda estado entre cuadros: un cuadro a la vez por sesión
        return sesion.procesar_cuadro(cuadro, t_ms)


def _validar_mano(puntos: Optional[List[List[float]]]) -> Optional[np.ndarray]:
    if puntos is None:
        return None
    arreglo = np.asarray(puntos, dtype=np.float32)
    if arreglo.shape != (21, 3) or not np.isfinite(arreglo).all():
        raise HTTPException(status_code=400, detail="Cada mano debe tener 21 puntos con coordenadas (x, y, z).")
    return arreglo


def _validar_pose(puntos: Optional[List[List[float]]]) -> Optional[np.ndarray]:
    """Acepta los 33 puntos de BlazePose o solo los 11 de INDICES_POSE, con (x, y, z, visibilidad)."""
    if puntos is None:
        return None
    arreglo = np.asarray(puntos, dtype=np.float32)
    if arreglo.ndim != 2 or arreglo.shape[1] != 4 or arreglo.shape[0] not in (33, NUM_PUNTOS_POSE) \
            or not np.isfinite(arreglo).all():
        raise HTTPException(status_code=400, detail="La pose debe tener 11 o 33 puntos con (x, y, z, visibilidad).")
    return arreglo[list(INDICES_POSE)] if arreglo.shape[0] == 33 else arreglo


def procesar_landmarks_camara(id_sesion: str, izquierda: Optional[List[List[float]]],
                              derecha: Optional[List[List[float]]], t_ms: float,
                              pose: Optional[List[List[float]]] = None) -> Dict[str, Any]:
    """Landmarks detectados en el navegador (MediaPipe Tasks, misma convención izquierda/derecha
    que el detector del entrenamiento). Siguen el mismo camino que los del servidor."""
    sesion = _obtener(id_sesion)
    izq, der, cuerpo = _validar_mano(izquierda), _validar_mano(derecha), _validar_pose(pose)
    with sesion.bloqueo:
        return sesion.procesar_manos(izq, der, t_ms, pose=cuerpo)


def guardar_muestra_camara(id_sesion: str, tiempo_inicio: Optional[float], tiempo_fin: Optional[float],
                           id_segmento: Optional[int] = None, **datos: Any) -> Dict[str, Any]:
    """Extrae los landmarks del tramo de la seña evaluada y los guarda para retroalimentación."""
    from api.servicios.retroalimentacion import guardar_muestra

    sesion = _obtener(id_sesion)
    with sesion.bloqueo:
        if id_segmento is not None:
            X, M, H, P = sesion.extraer_segmento(int(id_segmento))
        else:
            X, M, H, P = sesion.extraer_muestra(tiempo_inicio, tiempo_fin)
    return guardar_muestra(X, M, H=H, P=P, id_sesion=id_sesion, aspecto=sesion.aspecto, **datos)


def guardar_palabra_nueva(id_sesion: str, palabra: str, id_segmento: Optional[int], firmante: str,
                          video: Optional[bytes], extension_video: str, detector: str = "") -> Dict[str, Any]:
    """Guarda en datos/palabras_nuevas/<palabra>/ la seña delimitada por la presencia de manos
    (o, sin id_segmento, el último tramo con manos), sin predicción del modelo."""
    from api.config import RUTA_PALABRAS_NUEVAS
    from api.servicios.retroalimentacion import guardar_muestra

    sesion = _obtener(id_sesion)
    if palabra in sesion.clases:
        raise HTTPException(status_code=409, detail=f"«{palabra}» ya está en el vocabulario: usa el modo evaluación para retroalimentarla.")
    with sesion.bloqueo:
        X, M, H, P = sesion.extraer_segmento(int(id_segmento)) if id_segmento is not None else sesion.extraer_muestra(None, None)
    return guardar_muestra(X, M, H=H, P=P, id_sesion=id_sesion, sena_realizada=palabra, en_vocabulario=False,
                           prediccion=None, confianza=None, modelo="captura", detector=detector, firmante=firmante,
                           video=video, extension_video=extension_video, raiz=RUTA_PALABRAS_NUEVAS,
                           aspecto=sesion.aspecto)


def finalizar_sesion(id_sesion: str) -> Dict[str, Any]:
    with _bloqueo_registro:
        sesion = _sesiones.pop(id_sesion, None)
    if sesion is None:
        return {"estado": "inexistente", "id_sesion": id_sesion}
    with sesion.bloqueo:
        resultado = {
            "estado": "finalizada",
            "id_sesion": id_sesion,
            "modalidad": sesion.modalidad,
            "cuadros_recibidos": sesion.cuadros_recibidos,
            "ventanas_evaluadas": len(sesion.inicios),
            "transcripcion": sesion.transcripcion(),
        }
        for lista in resultado["transcripcion"].values():
            for o in lista:
                o["provisional"] = False
        sesion.cerrar()
    return resultado
