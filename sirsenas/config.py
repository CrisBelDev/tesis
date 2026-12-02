"""
Configuración común de SIRSEÑAS (la usan el entrenamiento en Colab y el prototipo local).

Carpetas (todas se pueden cambiar con variables de entorno; en Colab las fija el cuaderno):
  SIRSENAS_DATOS     datos de entrada: videos del corpus, coordenadas de la cámara, referencia
  SIRSENAS_TRABAJO   resultados intermedios que conviene conservar (landmarks extraídos, modelos
                     entrenados, registros e informe). En Colab: Google Drive (persiste).
  SIRSENAS_TENSORES  ventanas de entrenamiento (se regeneran en minutos). En Colab: disco local.
  SIRSENAS_MODELOS   modelos que consume el prototipo (lo que se descarga de Colab).
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def _ruta(var, defecto):
    return Path(os.getenv(var) or defecto)


DATOS = _ruta("SIRSENAS_DATOS", RAIZ / "datos")
TRABAJO = _ruta("SIRSENAS_TRABAJO", RAIZ / "trabajo")
TENSORES = _ruta("SIRSENAS_TENSORES", TRABAJO / "tensores")
MODELOS = _ruta("SIRSENAS_MODELOS", RAIZ / "modelos_32_tesis")

D_LANDMARKS = TRABAJO / "landmarks"          # un .npz por video del corpus
D_ENTRENADOS = TRABAJO / "modelos"           # pesos durante el entrenamiento
D_LOG = TRABAJO / "registros"
D_RES = TRABAJO / "resultados"

CORPUS = DATOS / "corpus"
CAMARA = DATOS / "camara"
REFERENCIA = DATOS / "referencia"
MEDIAPIPE = DATOS / "mediapipe"
MODELO_MANOS = MEDIAPIPE / "hand_landmarker.task"
MODELO_POSE = MEDIAPIPE / "pose_landmarker_full.task"

# Representación (igual que la tesis y la v5)
T = 30
FPS = 30.0
STRIDE = {"train": 5, "validation": 10, "test": 10}
STRIDE_RETRO = 10            # la retroalimentación (720 muestras) no debe dominar al corpus
STRIDE_CAMARA_EVAL = 5       # evaluación de muestras de cámara (como el modo por segmentos)
UMBRAL_ACTIVIDAD = 0.40
SEMILLA = 42


def clases():
    return json.loads((REFERENCIA / "clases.json").read_text(encoding="utf-8"))


def crear_carpetas():
    for d in (D_LANDMARKS, D_ENTRENADOS, D_LOG, D_RES, TENSORES):
        d.mkdir(parents=True, exist_ok=True)


def registro(nombre: str) -> logging.Logger:
    crear_carpetas()
    lg = logging.getLogger(nombre)
    if lg.handlers:
        return lg
    lg.setLevel(logging.INFO)
    lg.propagate = False
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(D_LOG / f"{nombre}.log", encoding="utf-8")):
        h.setFormatter(fmt)
        lg.addHandler(h)
    return lg


def _json_default(o):
    import numpy as np
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def guardar_json(obj, ruta: Path):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(ruta.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_json_default), encoding="utf-8")
    tmp.replace(ruta)


def leer_json(ruta: Path, defecto=None):
    try:
        return json.loads(Path(ruta).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return defecto


def fijar_semillas(semilla: int = SEMILLA):
    import random
    import numpy as np
    os.environ["PYTHONHASHSEED"] = str(semilla)
    random.seed(semilla)
    np.random.seed(semilla)
    try:
        import tensorflow as tf
        tf.random.set_seed(semilla)
        if os.environ.get("SIRSENAS_DETERMINISTA") == "1":     # misma salida en cada corrida (más lento)
            tf.config.experimental.enable_op_determinism()
    except ImportError:
        pass


class Cronometro:
    def __init__(self):
        self.t0 = time.time()

    def segundos(self):
        return time.time() - self.t0

    def __str__(self):
        s = int(self.segundos())
        return f"{s // 3600}h {s % 3600 // 60:02d}m {s % 60:02d}s"
