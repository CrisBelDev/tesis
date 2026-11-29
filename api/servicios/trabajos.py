"""Cola en memoria para procesar videos largos en segundo plano."""

import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional

from fastapi import HTTPException

from api.config import TIEMPO_VIDA_TRABAJO_SEGUNDOS
from api.servicios.servicio_transcripcion import transcribir_video_completo

logger = logging.getLogger(__name__)

_ejecutor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="transcripcion")
_bloqueo = threading.Lock()
_trabajos: Dict[str, Dict[str, Any]] = {}

# Peso de cada etapa en la barra de progreso global
_PESO_ETAPA = {"en_cola": (0.0, 0.0), "extraccion": (0.0, 0.85), "inferencia": (0.85, 0.15)}


def _limpiar_antiguos():
    ahora = time.time()
    for tid in [t for t, d in _trabajos.items() if ahora - d["creado"] > TIEMPO_VIDA_TRABAJO_SEGUNDOS and d["estado"] in ("completado", "error")]:
        _trabajos.pop(tid, None)


def _ejecutar(id_trabajo: str, ruta_video: str, parametros: Dict[str, Any]):
    def progreso(etapa: str, fraccion: float):
        base, peso = _PESO_ETAPA.get(etapa, (0.0, 1.0))
        with _bloqueo:
            t = _trabajos[id_trabajo]
            t["etapa"] = etapa
            t["progreso"] = round(min(1.0, base + peso * fraccion), 4)

    def actualizar_parcial(datos_parciales: Dict[str, Any]):
        with _bloqueo:
            _trabajos[id_trabajo].update(datos_parciales)

    with _bloqueo:
        _trabajos[id_trabajo]["estado"] = "procesando"
        _trabajos[id_trabajo]["etapa"] = "extraccion"
        _trabajos[id_trabajo]["iniciado"] = time.time()
    try:
        resultado = transcribir_video_completo(
            ruta_video=ruta_video,
            progreso=progreso,
            al_avanzar=actualizar_parcial,
            **parametros,
        )
        with _bloqueo:
            t = _trabajos[id_trabajo]
            t.update(estado="completado", etapa="completado", progreso=1.0, resultado=resultado.model_dump() if hasattr(resultado, "model_dump") else resultado.dict())
    except HTTPException as exc:
        with _bloqueo:
            _trabajos[id_trabajo].update(estado="error", error=str(exc.detail))
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error procesando el trabajo %s", id_trabajo)
        with _bloqueo:
            _trabajos[id_trabajo].update(estado="error", error=f"Error interno: {exc}")
    finally:
        with _bloqueo:
            _trabajos[id_trabajo]["finalizado"] = time.time()
        try:
            os.unlink(ruta_video)
        except OSError:
            pass


def crear_trabajo(ruta_video: str, nombre_archivo: str, parametros: Dict[str, Any]) -> Dict[str, Any]:
    """Registra el trabajo y lo encola. El archivo temporal se elimina al terminar."""
    id_trabajo = uuid.uuid4().hex
    with _bloqueo:
        _limpiar_antiguos()
        en_cola = sum(1 for d in _trabajos.values() if d["estado"] in ("en_cola", "procesando"))
        _trabajos[id_trabajo] = {
            "id_trabajo": id_trabajo,
            "archivo": nombre_archivo,
            "modalidad": parametros.get("modalidad"),
            "estado": "en_cola",
            "etapa": "en_cola",
            "progreso": 0.0,
            "creado": time.time(),
            "posicion_cola": en_cola,
        }
    _ejecutor.submit(_ejecutar, id_trabajo, ruta_video, parametros)
    return consultar_trabajo(id_trabajo)


def consultar_trabajo(id_trabajo: str) -> Dict[str, Any]:
    with _bloqueo:
        t = _trabajos.get(id_trabajo)
        if t is None:
            raise HTTPException(status_code=404, detail="Trabajo no encontrado o expirado.")
        datos = dict(t)
    ahora = time.time()
    inicio = datos.get("iniciado")
    if inicio:
        transcurrido = (datos.get("finalizado") or ahora) - inicio
        datos["segundos_transcurridos"] = round(transcurrido, 1)
        if datos["estado"] == "procesando" and datos["progreso"] > 0.03:
            datos["segundos_restantes_estimados"] = round(transcurrido * (1 - datos["progreso"]) / datos["progreso"], 0)
    for clave in ("creado", "iniciado", "finalizado"):
        datos.pop(clave, None)
    return datos
