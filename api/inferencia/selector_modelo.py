"""Selector de predictores ('lstm', 'st_gcn', 'comparacion') a partir de modelos/oficial.json.

Las casillas de la interfaz son las mismas del prototipo de la tesis: «lstm» y «st_gcn». Qué
experimento ocupa cada una lo decide oficial.json (lo escribe p5_exportar.py en Colab). También se
puede pedir un experimento por su nombre (p. ej. 'lstm_manos', 'lstm_mejorada') si está en modelos/.
"""

import json
import threading
from typing import Dict, Optional, Tuple

from fastapi import HTTPException

from api.config import DIRECTORIO_MODELOS, MODELO_DEFECTO, RUTA_OFICIAL
from api.inferencia.predictor import PredictorSirsenas

_instancias: Dict[str, PredictorSirsenas] = {}
_bloqueo = threading.Lock()
MODALIDADES_VALIDAS = {"lstm", "st_gcn", "comparacion"}


def oficial() -> Dict[str, Optional[str]]:
    try:
        return json.loads(RUTA_OFICIAL.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def experimentos_disponibles():
    return sorted(p.name for p in DIRECTORIO_MODELOS.glob("*") if (p / "pesos.npz").exists() and (p / "ficha.json").exists())


def normalizar_modalidad(modalidad: Optional[str]) -> str:
    if not modalidad:
        return MODELO_DEFECTO or "lstm"
    mod = modalidad.lower().strip()
    if mod in ("st_gcn", "stgcn", "gcn", "grafo"):
        return "st_gcn"
    if mod in ("comparacion", "ambos", "compare", "comparativo"):
        return "comparacion"
    if mod != "lstm" and mod in experimentos_disponibles():
        return mod
    return "lstm"


normalizar_modalidad_camara = normalizar_modalidad


def obtener_predictor(tipo_modelo: Optional[str] = None, vocabulario: Optional[str] = None) -> PredictorSirsenas:
    casilla = normalizar_modalidad(tipo_modelo)
    if casilla == "comparacion":
        casilla = "lstm"
    exp = oficial().get(casilla) if casilla in ("lstm", "st_gcn") else casilla
    if not exp or not (DIRECTORIO_MODELOS / exp / "pesos.npz").exists():
        raise HTTPException(status_code=503, detail=(
            f"No hay modelo para «{casilla}». Descomprime modelos_sirsenas.zip (descargado de Colab) en {DIRECTORIO_MODELOS}."))
    with _bloqueo:
        if casilla not in _instancias or _instancias[casilla].experimento != exp:
            _instancias[casilla] = PredictorSirsenas(DIRECTORIO_MODELOS / exp, casilla)
        return _instancias[casilla]


def obtener_ambos_predictores(vocabulario: Optional[str] = None) -> Tuple[PredictorSirsenas, PredictorSirsenas]:
    return obtener_predictor("lstm"), obtener_predictor("st_gcn")
