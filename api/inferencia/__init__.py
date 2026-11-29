"""Inferencia del prototipo SIRSEÑAS (importaciones diferidas: los procesos de extracción no cargan TensorFlow)."""

import importlib

_EXPORTACIONES = {
    "crear_detector": "api.inferencia.detector",
    "detectar_manos_en_cuadro": "api.inferencia.detector",
    "preprocesar_para_lstm": "api.inferencia.preprocesamiento",
    "extraer_caracteristicas_video": "api.inferencia.extraccion_video",
    "PredictorSirsenas": "api.inferencia.predictor",
    "obtener_predictor": "api.inferencia.selector_modelo",
}

__all__ = list(_EXPORTACIONES)


def __getattr__(nombre):
    if nombre in _EXPORTACIONES:
        return getattr(importlib.import_module(_EXPORTACIONES[nombre]), nombre)
    raise AttributeError(f"module 'api.inferencia' has no attribute {nombre!r}")
