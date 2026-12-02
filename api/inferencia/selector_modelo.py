"""Selector de predictores ('lstm', 'st_gcn', 'comparacion') por vocabulario.

Cada vocabulario (32 palabras, estable, en modelos_32_tesis/; 35 palabras, en modelos_35_experimento/) trae su
oficial.json, que dice qué experimento ocupa la casilla «lstm» y cuál la «st_gcn». También se puede
pedir un experimento por el nombre de su carpeta (p. ej. 'lstm_solo_manos', 'lstm_3capas_atencion').
"""

import json
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

from fastapi import HTTPException

from api.config import MODELO_DEFECTO, VOCABULARIO_DEFECTO, VOCABULARIOS
from api.inferencia.predictor import PredictorSirsenas
from sirsenas.catalogo import tiene_modelo

_instancias: Dict[Tuple[str, str], PredictorSirsenas] = {}
_bloqueo = threading.Lock()
MODALIDADES_VALIDAS = {"lstm", "st_gcn", "comparacion"}


def _vocab(vocabulario: Optional[str]) -> str:
    v = str(vocabulario or "").strip().lower().replace("palabras", "").strip()
    return v if v in VOCABULARIOS else VOCABULARIO_DEFECTO


def directorio(vocabulario: Optional[str] = None) -> Path:
    return Path(VOCABULARIOS[_vocab(vocabulario)]["directorio"])


def oficial(vocabulario: Optional[str] = None) -> Dict[str, Optional[str]]:
    try:
        return json.loads((directorio(vocabulario) / "oficial.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def experimentos_disponibles(vocabulario: Optional[str] = None):
    return sorted(p.name for p in directorio(vocabulario).glob("*") if tiene_modelo(p))


def normalizar_modalidad(modalidad: Optional[str], vocabulario: Optional[str] = None) -> str:
    if not modalidad:
        return MODELO_DEFECTO or "lstm"
    mod = modalidad.lower().strip()
    if mod in ("st_gcn", "stgcn", "gcn", "grafo", "gnn"):
        return "st_gcn"
    if mod in ("comparacion", "ambos", "compare", "comparativo"):
        return "comparacion"
    if mod != "lstm" and mod in experimentos_disponibles(vocabulario):
        return mod
    return "lstm"


normalizar_modalidad_camara = normalizar_modalidad


def obtener_predictor(tipo_modelo: Optional[str] = None, vocabulario: Optional[str] = None) -> PredictorSirsenas:
    vocab = _vocab(vocabulario)
    casilla = normalizar_modalidad(tipo_modelo, vocab)
    if casilla == "comparacion":
        casilla = "lstm"
    exp = oficial(vocab).get(casilla) if casilla in ("lstm", "st_gcn") else casilla
    carpeta = directorio(vocab)
    if not exp or not tiene_modelo(carpeta / exp):
        raise HTTPException(status_code=503, detail=f"No hay modelo para «{casilla}» en {carpeta}.")
    with _bloqueo:
        clave = (vocab, casilla)
        # Se compara por carpeta: el nombre de la carpeta (p. ej. lstm_definitivo) no es la clave interna
        # del experimento que trae ficha.json (p. ej. lstm). Comparar con esa clave recargaba el modelo
        # en cada llamada y volvía lenta la traducción en vivo.
        if clave not in _instancias or _instancias[clave].carpeta != (carpeta / exp).resolve():
            _instancias[clave] = PredictorSirsenas(carpeta / exp, casilla)
        return _instancias[clave]


def obtener_ambos_predictores(vocabulario: Optional[str] = None) -> Tuple[PredictorSirsenas, PredictorSirsenas]:
    return obtener_predictor("lstm", vocabulario), obtener_predictor("st_gcn", vocabulario)
