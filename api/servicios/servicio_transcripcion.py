"""Servicio de transcripción de video (SIRSEÑAS: manos + rostro y hombros).

Cada modelo calcula sus características a partir de las manos crudas y la pose de TODO el video
(la referencia del cuerpo es la mediana del video, como al entrenar) y luego se corta en ventanas.
"""

import base64
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, Field

from api.config import (
    CONFIANZA_MINIMA,
    FPS_CANONICO,
    LONGITUD_SECUENCIA,
    MAX_HUECO_VENTANAS,
    MIN_VENTANAS_OCURRENCIA,
    SALTO_VENTANA_VIDEO,
    SUAVIZADO_VENTANAS,
    TAMANO_LOTE_INFERENCIA,
    TIEMPO_VIDA_SESION_SEGUNDOS,
    UMBRAL_ACTIVIDAD_MINIMA,
)
from api.inferencia.extraccion_video import extraer_caracteristicas_video
from api.inferencia.selector_modelo import normalizar_modalidad, obtener_ambos_predictores, obtener_predictor
from api.inferencia.vocabularios import datos_vocabulario, normalizar_vocabulario
from api.servicios.cronologia import construir_ventanas, resumir_ocurrencias, segmentar_ocurrencias

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Modelos Pydantic para la API
# ---------------------------------------------------------------------------

class DetallePrediccion(BaseModel):
    indice: int
    etiqueta: str
    confianza: float

# Alias de compatibilidad
Prediccion = DetallePrediccion


class OcurrenciaPalabra(BaseModel):
    palabra: str
    confianza_maxima: float = Field(..., description="Probabilidad máxima del modelo para la palabra en el segmento")
    confianza_promedio: float = Field(..., description="Probabilidad promedio (suavizada) del modelo en el segmento")
    tiempo_inicio: float
    tiempo_fin: float
    ventanas_coincidentes: int
    candidatas: List["DetallePrediccion"] = Field(default_factory=list, description="Las 3 palabras más probables en el segmento")


class ResultadoModelo(BaseModel):
    modelo: str
    palabra_predicha: str = Field(..., description="Seña dominante del video completo (votación suave). Útil para clips de una sola seña.")
    confianza: float
    candidatas: List[DetallePrediccion]
    ocurrencias: List[OcurrenciaPalabra]
    resumen: Dict[str, Any]
    ventanas_activas: int = 0
    tiempo_inferencia_ms: float = 0.0


class ResultadoComparacion(BaseModel):
    coinciden: bool
    diferencia_confianza: float
    mensaje: str
    palabra_lstm: str
    confianza_lstm: float
    palabra_st_gcn: str
    confianza_st_gcn: float
    acuerdo_ventanas: float = Field(0.0, description="Fracción de ventanas activas en que ambos modelos predicen la misma palabra")
    palabras_comunes: List[str] = []
    solo_lstm: List[str] = []
    solo_st_gcn: List[str] = []


class RespuestaTranscripcion(BaseModel):
    modalidad: str
    vocabulario: str = "30"          # '30' (definitivo) o '20' (versión anterior)
    estado_vocabulario: str = "definitivo"
    total_cuadros: int
    duracion_segundos: float
    fps: float
    fps_original: float = 0.0
    ventanas_evaluadas: int
    ventanas_activas: int = 0
    tiempo_procesamiento_ms: float
    tiempo_extraccion_ms: float = 0.0
    parametros: Dict[str, Any] = {}
    # Resultados modo individual (compatibilidad directa)
    modelo_utilizado: Optional[str] = None
    palabra_predicha: Optional[str] = None
    confianza: Optional[float] = None
    candidatas: Optional[List[DetallePrediccion]] = None
    ocurrencias: Optional[List[OcurrenciaPalabra]] = None
    resumen: Optional[Dict[str, Any]] = None
    # Resultados modo comparativo
    lstm: Optional[ResultadoModelo] = None
    st_gcn: Optional[ResultadoModelo] = None
    comparacion: Optional[ResultadoComparacion] = None


class PeticionCuadro(BaseModel):
    id_sesion: str = Field(..., description="Identificador único de la sesión")
    imagen_base64: str = Field(..., description="Fotograma en Base64")
    modelo: Optional[str] = Field("lstm", description="Modalidad: 'lstm', 'st_gcn' o 'comparacion'")
    mejores_k: int = Field(3, ge=1, le=20)
    confianza_minima: float = Field(0.0, ge=0.0, le=1.0)


class RespuestaCuadro(BaseModel):
    estado: str
    cuadros_en_bufer: int
    cuadros_faltantes: int
    modalidad: str
    # En modo individual:
    prediccion: Optional[Dict[str, Any]] = None
    # En modo comparacion:
    prediccion_lstm: Optional[Dict[str, Any]] = None
    prediccion_st_gcn: Optional[Dict[str, Any]] = None
    comparacion: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Gestión de sesiones para transmisión cuadro a cuadro
# ---------------------------------------------------------------------------

_bloqueo_sesiones = threading.Lock()
_sesiones_activas: Dict[str, Dict[str, Any]] = {}


def _limpiar_sesiones_inactivas(tiempo_actual: float):
    expiradas = [
        sid for sid, datos in _sesiones_activas.items()
        if tiempo_actual - datos["ultimo_acceso"] > TIEMPO_VIDA_SESION_SEGUNDOS
    ]
    for sid in expiradas:
        _sesiones_activas.pop(sid, None)


# ---------------------------------------------------------------------------
# Evaluación de un modelo sobre las ventanas de un video
# ---------------------------------------------------------------------------

def _evaluar_modelo_video(
    tipo_modelo: str,
    inicios: np.ndarray,
    ventanas: np.ndarray,
    mascaras: np.ndarray,
    activas: np.ndarray,
    confianza_minima: float,
    mejores_k: int,
    vocabulario: str = None,
    probs_precargadas: Optional[np.ndarray] = None,
    ms_precargado: float = 0.0,
) -> Tuple[ResultadoModelo, np.ndarray]:
    predictor = obtener_predictor(tipo_modelo, vocabulario)
    clases = predictor.nombres_clases

    t0 = time.time()
    if probs_precargadas is not None and len(probs_precargadas) == len(inicios):
        probs = probs_precargadas
    else:
        probs = np.zeros((len(inicios), len(clases)), dtype=np.float32)
        if activas.any():
            probs[activas] = predictor.predecir_lote(ventanas[activas], mascaras[activas], tamano_lote=TAMANO_LOTE_INFERENCIA)
    # Con probabilidades calculadas durante la extracción se suma el tiempo que tomó calcularlas.
    ms_inferencia = round((time.time() - t0) * 1000 + (ms_precargado if probs_precargadas is not None else 0.0), 1)

    ocurrencias = segmentar_ocurrencias(
        probs, activas, inicios, clases,
        confianza_minima=confianza_minima,
        suavizado=SUAVIZADO_VENTANAS,
        min_ventanas=MIN_VENTANAS_OCURRENCIA,
        max_hueco=MAX_HUECO_VENTANAS,
    )
    resumen = resumir_ocurrencias(ocurrencias)

    if activas.any():
        probs_globales = probs[activas].mean(axis=0)
        idx = int(np.argmax(probs_globales))
        palabra, confianza = clases[idx], float(probs_globales[idx])
        candidatas = [
            DetallePrediccion(indice=int(i), etiqueta=clases[int(i)], confianza=round(float(probs_globales[i]), 4))
            for i in np.argsort(probs_globales)[-mejores_k:][::-1]
        ]
    else:
        palabra, confianza, candidatas = "Sin detección (reposo)", 0.0, []

    resultado = ResultadoModelo(
        modelo=tipo_modelo,
        palabra_predicha=palabra,
        confianza=round(confianza, 4),
        candidatas=candidatas,
        ocurrencias=[
            OcurrenciaPalabra(
                **{k: v for k, v in o.items() if k not in ("indice", "candidatas")},
                candidatas=[DetallePrediccion(**c) for c in o["candidatas"]],
            )
            for o in ocurrencias
        ],
        resumen=resumen,
        ventanas_activas=int(activas.sum()),
        tiempo_inferencia_ms=ms_inferencia,
    )
    return resultado, probs


def _palabras(n: int) -> str:
    return "1 palabra" if n == 1 else f"{n} palabras"


def _mensaje_comparacion(n_comunes: int, n_solo_lstm: int, n_solo_gcn: int, acuerdo: float) -> str:
    """Resumen en lenguaje natural de cuánto coinciden los dos modelos."""
    if n_comunes + n_solo_lstm + n_solo_gcn == 0:
        return "Ningún modelo reconoció palabras con la confianza mínima elegida."

    if n_comunes == 0:
        partes = ["Los modelos no reconocieron ninguna palabra en común."]
    elif n_comunes == 1:
        partes = ["Ambos modelos reconocieron la misma palabra."]
    else:
        partes = [f"Ambos modelos reconocieron las mismas {n_comunes} palabras."]

    if n_solo_lstm == 0 and n_solo_gcn == 0:
        partes.append("Ninguno detectó una palabra que el otro no haya detectado.")
    else:
        extras = []
        if n_solo_lstm:
            extras.append(f"el LSTM detectó {_palabras(n_solo_lstm)} que el ST-GCN no detectó")
        if n_solo_gcn:
            extras.append(f"el ST-GCN detectó {_palabras(n_solo_gcn)} que el LSTM no detectó")
        texto = " y ".join(extras)
        partes.append(texto[0].upper() + texto[1:] + ".")

    partes.append(f"En el {round(acuerdo * 100)} % de las ventanas con manos ambos predicen la misma palabra.")
    return " ".join(partes)


def _comparar(res_l: ResultadoModelo, res_g: ResultadoModelo, probs_l, probs_g, activas) -> ResultadoComparacion:
    coinciden = res_l.palabra_predicha == res_g.palabra_predicha
    dif = round(abs(res_l.confianza - res_g.confianza), 4)
    acuerdo = float((probs_l[activas].argmax(1) == probs_g[activas].argmax(1)).mean()) if activas.any() else 0.0
    pal_l, pal_g = set(res_l.resumen), set(res_g.resumen)
    comunes = sorted(pal_l & pal_g)
    mensaje = _mensaje_comparacion(len(comunes), len(pal_l - pal_g), len(pal_g - pal_l), acuerdo)
    return ResultadoComparacion(
        coinciden=coinciden,
        diferencia_confianza=dif,
        mensaje=mensaje,
        palabra_lstm=res_l.palabra_predicha,
        confianza_lstm=res_l.confianza,
        palabra_st_gcn=res_g.palabra_predicha,
        confianza_st_gcn=res_g.confianza,
        acuerdo_ventanas=round(acuerdo, 4),
        palabras_comunes=comunes,
        solo_lstm=sorted(pal_l - pal_g),
        solo_st_gcn=sorted(pal_g - pal_l),
    )


# ---------------------------------------------------------------------------
# Transcripción completa de video
# ---------------------------------------------------------------------------

def transcribir_video_completo(
    ruta_video: str,
    modalidad: Optional[str] = "lstm",
    confianza_minima: float = CONFIANZA_MINIMA,
    mejores_k: int = 3,
    salto_ventana: int = SALTO_VENTANA_VIDEO,
    vocabulario: Optional[str] = None,
    progreso: Optional[Callable[[str, float], None]] = None,
    al_avanzar: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> RespuestaTranscripcion:
    """Transcribe un video completo, opcionalmente emitiendo palabras parciales por tramo."""
    inicio_tiempo = time.time()
    mod = normalizar_modalidad(modalidad)
    vocab = normalizar_vocabulario(vocabulario)
    salto = max(1, min(salto_ventana, LONGITUD_SECUENCIA))
    modelos_activos = ["lstm", "st_gcn"] if mod == "comparacion" else [mod]

    def informar(etapa: str, fraccion: float):
        if progreso:
            progreso(etapa, fraccion)

    chunks_x: List[np.ndarray] = []
    chunks_m: List[np.ndarray] = []
    chunks_h: List[np.ndarray] = []
    chunks_p: List[np.ndarray] = []
    cache_probs: Dict[str, List[np.ndarray]] = {m: [] for m in modelos_activos}
    ventanas_evaluadas_cache: Dict[str, int] = {m: 0 for m in modelos_activos}
    ms_cache: Dict[str, float] = {m: 0.0 for m in modelos_activos}

    def procesar_tramo_parcial(X_t: np.ndarray, M_t: np.ndarray, H_t: np.ndarray, P_t: np.ndarray, _frac: float):
        """Vista previa mientras se extrae (la referencia del cuerpo es la del video hasta ese punto)."""
        if not al_avanzar or len(X_t) == 0:
            return
        chunks_x.append(X_t)
        chunks_m.append(M_t)
        chunks_h.append(H_t)
        chunks_p.append(P_t)
        X_acum = np.concatenate(chunks_x, axis=0)
        M_acum = np.concatenate(chunks_m, axis=0)
        if len(X_acum) < LONGITUD_SECUENCIA:
            return
        H_acum, P_acum = np.concatenate(chunks_h, axis=0), np.concatenate(chunks_p, axis=0)

        parcial_modelos: Dict[str, List[Dict[str, Any]]] = {}
        activas = np.zeros(0, bool)
        for m in modelos_activos:
            predictor = obtener_predictor(m, vocab)
            clases = predictor.nombres_clases
            F = predictor.caracteristicas(X_acum, H_acum, M_acum, P_acum, aspecto_parcial[0])
            inicios, ventanas, mascaras, activas = construir_ventanas(F, M_acum, salto)
            if len(inicios) == 0:
                return
            prev = ventanas_evaluadas_cache[m]
            if len(inicios) > prev:
                nuevas_activas = activas[prev:]
                nuevas_probs = np.zeros((len(inicios) - prev, len(clases)), dtype=np.float32)
                if nuevas_activas.any():
                    t_inf = time.time()
                    nuevas_probs[nuevas_activas] = predictor.predecir_lote(
                        ventanas[prev:][nuevas_activas],
                        mascaras[prev:][nuevas_activas],
                        tamano_lote=TAMANO_LOTE_INFERENCIA,
                    )
                    ms_cache[m] += (time.time() - t_inf) * 1000
                cache_probs[m].append(nuevas_probs)
                ventanas_evaluadas_cache[m] = len(inicios)

            probs_m = np.concatenate(cache_probs[m], axis=0) if cache_probs[m] else np.zeros((0, len(clases)), dtype=np.float32)
            oc = segmentar_ocurrencias(
                probs_m, activas, inicios, clases,
                confianza_minima=confianza_minima,
                suavizado=SUAVIZADO_VENTANAS,
                min_ventanas=MIN_VENTANAS_OCURRENCIA,
                max_hueco=MAX_HUECO_VENTANAS,
            )
            res_m = resumir_ocurrencias(oc)
            parcial_modelos[m] = [
                {"palabra": p, "confianza": round(float(datos_p["confianza_promedio"]), 4)}
                for p, datos_p in res_m.items()
            ]

        al_avanzar({
            "palabras_parciales": parcial_modelos,
            "ventanas_activas_parciales": int(activas.sum()),
        })

    from api.inferencia.extraccion_video import _propiedades
    try:
        aspecto_parcial = [_propiedades(ruta_video)[2]]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        car = extraer_caracteristicas_video(
            ruta_video,
            progreso=lambda f: informar("extraccion", f),
            al_completar_tramo=procesar_tramo_parcial if al_avanzar else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    ms_extraccion = round((time.time() - inicio_tiempo) * 1000, 1)

    if car.total_cuadros < LONGITUD_SECUENCIA:
        raise HTTPException(
            status_code=400,
            detail="El video no contiene cuadros legibles o es demasiado corto para evaluar una seña.",
        )

    # Ventanas por modelo, con la referencia del cuerpo calculada sobre todo el video
    por_modelo = {}
    for m in modelos_activos:
        F = obtener_predictor(m, vocab).caracteristicas(car.caracteristicas, car.manos, car.mascaras, car.pose, car.aspecto)
        por_modelo[m] = construir_ventanas(F, car.mascaras, salto)
    inicios, _, _, activas = por_modelo[modelos_activos[0]]
    informar("inferencia", 0.0)

    def evaluar(m: str):
        ini, ven, mas, act = por_modelo[m]
        return _evaluar_modelo_video(m, ini, ven, mas, act, confianza_minima, mejores_k, vocab)

    base = dict(
        vocabulario=vocab,
        estado_vocabulario=datos_vocabulario(vocab)["estado"],
        total_cuadros=car.total_cuadros,
        duracion_segundos=round(car.duracion_segundos, 2),
        fps=FPS_CANONICO,
        fps_original=round(car.fps_original, 2),
        ventanas_evaluadas=len(inicios),
        ventanas_activas=int(activas.sum()),
        tiempo_extraccion_ms=ms_extraccion,
        parametros={
            "confianza_minima": confianza_minima,
            "salto_ventana": salto,
            "suavizado_ventanas": SUAVIZADO_VENTANAS,
            "min_ventanas_ocurrencia": MIN_VENTANAS_OCURRENCIA,
            "max_hueco_ventanas": MAX_HUECO_VENTANAS,
            "umbral_actividad": UMBRAL_ACTIVIDAD_MINIMA,
        },
    )

    if mod == "comparacion":
        res_l, probs_l = evaluar("lstm")
        informar("inferencia", 0.3)
        res_g, probs_g = evaluar("st_gcn")
        informar("inferencia", 1.0)
        comp = _comparar(res_l, res_g, probs_l, probs_g, activas)
        return RespuestaTranscripcion(
            modalidad="comparacion",
            tiempo_procesamiento_ms=round((time.time() - inicio_tiempo) * 1000, 1),
            **base,
            modelo_utilizado="comparacion",
            palabra_predicha=res_l.palabra_predicha,
            confianza=res_l.confianza,
            candidatas=res_l.candidatas,
            ocurrencias=res_l.ocurrencias,
            resumen=res_l.resumen,
            lstm=res_l,
            st_gcn=res_g,
            comparacion=comp,
        )

    res, _ = evaluar(mod)
    informar("inferencia", 1.0)
    return RespuestaTranscripcion(
        modalidad=mod,
        tiempo_procesamiento_ms=round((time.time() - inicio_tiempo) * 1000, 1),
        **base,
        modelo_utilizado=mod,
        palabra_predicha=res.palabra_predicha,
        confianza=res.confianza,
        candidatas=res.candidatas,
        ocurrencias=res.ocurrencias,
        resumen=res.resumen,
    )


# ---------------------------------------------------------------------------
# Predicción cuadro a cuadro para streaming de cámara web
# ---------------------------------------------------------------------------

def predecir_cuadro_sesion(peticion: PeticionCuadro) -> RespuestaCuadro:
    """Endpoint antiguo de la tesis (un cuadro base64 por petición). En SIRSEÑAS los modelos
    necesitan la pose y la referencia del cuerpo de una secuencia: use /camara/iniciar y /camara/*."""
    raise HTTPException(status_code=410, detail="Este endpoint ya no se usa: la cámara funciona con /camara/iniciar, /camara/landmarks y /camara/cuadro.")


def reiniciar_sesion_cliente(id_sesion: str) -> Dict[str, str]:
    """Limpia el búfer rodante de fotogramas acumulados para la sesión especificada."""
    with _bloqueo_sesiones:
        _sesiones_activas.pop(id_sesion, None)
    return {"estado": "ok", "id_sesion": id_sesion}
