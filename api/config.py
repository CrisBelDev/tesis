"""Configuración del prototipo SIRSEÑAS (modelos entrenados en Colab)."""

import json
import os
from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent          # F:\simulacion3

# Modelos entrenados en Colab (modelos_sirsenas.zip descomprimido en simulacion3/modelos/):
#   oficial.json dice qué experimento ocupa la casilla «lstm» y cuál la «st_gcn» del prototipo.
DIRECTORIO_MODELOS = Path(os.getenv("SIRSENAS_MODELOS", str(RAIZ_PROYECTO / "modelos")))
RUTA_OFICIAL = DIRECTORIO_MODELOS / "oficial.json"


def _ruta_clases() -> Path:
    """Las palabras las define el modelo instalado (ficha de la LSTM oficial), así el prototipo
    sigue al modelo cuando cambia el vocabulario; si no hay modelos, la lista de datos/referencia."""
    try:
        exp = json.loads(RUTA_OFICIAL.read_text(encoding="utf-8")).get("lstm")
        ficha = DIRECTORIO_MODELOS / str(exp) / "ficha.json"
        if exp and ficha.exists():
            return ficha
    except (OSError, ValueError):
        pass
    return RAIZ_PROYECTO / "datos" / "referencia" / "clases.json"


def _num_clases(ruta: Path) -> int:
    try:
        d = json.loads(ruta.read_text(encoding="utf-8"))
        return len(d.get("clases") or d.get("nombres_clases") or []) if isinstance(d, dict) else len(d)
    except (OSError, ValueError):
        return 0


RUTA_CLASES = _ruta_clases()
# MediaPipe Tasks (los mismos .task en el navegador, el servidor y el entrenamiento en Colab)
RUTA_MODELO_MANOS_WEB = RAIZ_PROYECTO / "datos" / "mediapipe" / "hand_landmarker.task"
RUTA_MODELO_POSE_WEB = RAIZ_PROYECTO / "datos" / "mediapipe" / "pose_landmarker_full.task"

# Un solo vocabulario: el del modelo instalado. Su clave es el número de palabras ("32", "35"…).
VOCABULARIO_DEFECTO = str(_num_clases(RUTA_CLASES) or 32)
VOCABULARIOS = {
    VOCABULARIO_DEFECTO: {
        "nombre": f"{VOCABULARIO_DEFECTO} palabras",
        "estado": "SIRSEÑAS (entrenado en Colab)",
        "clases": RUTA_CLASES,
    },
}
# Relación ancho/alto por defecto de la cámara si el navegador no la envía (640×480)
ASPECTO_CAMARA_DEFECTO = 4 / 3

# Muestras de retroalimentación del modo evaluación de la cámara (landmarks y video).
# Se guardan en simulacion3/capturas/ (aparte de los datos que se suben a Colab); contienen videos de personas.
RUTA_RETROALIMENTACION = Path(os.getenv("RUTA_RETROALIMENTACION", str(RAIZ_PROYECTO / "capturas" / "retroalimentacion")))
# Señas que no están en el vocabulario, capturadas sin predicción para entrenar palabras nuevas
RUTA_PALABRAS_NUEVAS = Path(os.getenv("RUTA_PALABRAS_NUEVAS", str(RAIZ_PROYECTO / "capturas" / "palabras_nuevas")))

DIRECTORIO_VISTAS = RAIZ_PROYECTO / "api" / "vistas"
DIRECTORIO_ESTATICOS = RAIZ_PROYECTO / "api" / "estaticos"

# Representación de entrada (igual al entrenamiento)
LONGITUD_SECUENCIA = 30
FPS_CANONICO = 30.0

# Procesamiento de video
SALTO_VENTANA_VIDEO = int(os.getenv("SALTO_VENTANA_VIDEO", "10"))
UMBRAL_ACTIVIDAD_MINIMA = float(os.getenv("UMBRAL_ACTIVIDAD_MINIMA", "0.40"))
ANCHO_MAXIMO_PROCESAMIENTO = int(os.getenv("ANCHO_MAXIMO_PROCESAMIENTO", "640"))
TAMANO_LOTE_INFERENCIA = int(os.getenv("TAMANO_LOTE_INFERENCIA", "64"))
PROCESOS_EXTRACCION = int(os.getenv("PROCESOS_EXTRACCION", str(max(1, (os.cpu_count() or 2) - 1))))
SEGUNDOS_POR_TRAMO = float(os.getenv("SEGUNDOS_POR_TRAMO", "30"))

# Parámetros de cronología (ajustados sobre validación; ver api/herramientas/evaluar_cronologia.py)
CONFIANZA_MINIMA = float(os.getenv("CONFIANZA_MINIMA", "0.70"))
SUAVIZADO_VENTANAS = int(os.getenv("SUAVIZADO_VENTANAS", "3"))
MIN_VENTANAS_OCURRENCIA = int(os.getenv("MIN_VENTANAS_OCURRENCIA", "2"))
MAX_HUECO_VENTANAS = int(os.getenv("MAX_HUECO_VENTANAS", "1"))

TIEMPO_VIDA_SESION_SEGUNDOS = 5 * 60
TIEMPO_VIDA_TRABAJO_SEGUNDOS = 60 * 60
TAMANO_MAXIMO_VIDEO_MB = int(os.getenv("TAMANO_MAXIMO_VIDEO_MB", "1024"))

MODELO_DEFECTO = os.getenv("MODELO_DEFECTO", "lstm").lower()
FORMATOS_VIDEO_PERMITIDOS = {".mp4", ".webm", ".mov", ".avi", ".mkv", ".m4v"}
