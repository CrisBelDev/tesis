"""Predictor del prototipo: un modelo entrenado en Colab (sirsenas.catalogo.ModeloEntrenado).

Todos los modelos de SIRSEÑAS reciben las características calculadas a partir de las manos
crudas y la pose (rostro y hombros), con la referencia del cuerpo (centro y ancho de hombros)
tomada de la mediana de la secuencia, igual que al entrenar:
    F = predictor.caracteristicas(X, H, M, P, aspecto)     # (T, D) por cuadro
    probs = predictor.predecir_lote(ventanas_de_F)         # (W, C)
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from sirsenas.catalogo import ModeloEntrenado

logger = logging.getLogger(__name__)


class PredictorSirsenas:
    def __init__(self, carpeta: Path, casilla: str):
        self.m = ModeloEntrenado(carpeta)
        self.carpeta = Path(carpeta).resolve()
        self.casilla = casilla                      # 'lstm' o 'st_gcn' en la interfaz
        self.tipo_modelo = casilla
        self.experimento = self.m.experimento
        self.nombres_clases = self.m.clases
        self.descripcion = self.m.ficha.get("descripcion", self.experimento)
        self.ficha = self.m.ficha
        v = self.m.verificacion
        logger.info("Modelo %s (%s) cargado desde %s | verificación de pesos: %s", casilla, self.experimento, carpeta,
                    "OK" if v.get("verificado") else v)

    def caracteristicas(self, X: np.ndarray, H: np.ndarray, M: np.ndarray, P: Optional[np.ndarray], aspecto: float) -> np.ndarray:
        return self.m.caracteristicas(X, H, M, P, aspecto)

    @property
    def dimension(self) -> int:
        return int(self.caracteristicas(np.zeros((1, 126), np.float32), np.full((1, 2, 21, 3), np.nan, np.float32),
                                        np.zeros((1, 2), bool), None, 4 / 3).shape[1])

    def predecir_rapido(self, ventanas: np.ndarray, mascaras: np.ndarray = None) -> np.ndarray:
        return self.m.predecir(np.asarray(ventanas, np.float32))

    def predecir_lote(self, ventanas: np.ndarray, mascaras: np.ndarray = None, tamano_lote: int = 256) -> np.ndarray:
        return self.m.predecir(np.asarray(ventanas, np.float32), lote=tamano_lote)
