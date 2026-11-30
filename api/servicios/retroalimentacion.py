"""Muestras de retroalimentación capturadas en el modo evaluación de la cámara.

Cada seña evaluada se guarda en datos/retroalimentacion/<seña realizada>/ con:
- <nombre>.npz: X (T, 126) y M (T, 2) a 30 FPS, fps y cuadros; el mismo formato que
  experimentos/v4_30_palabras/salidas/landmarks_por_video/, para usarlo en nuevos entrenamientos.
  Desde el 2026-11-28 incluye además H (T, 2, 21, 3), las manos sin normalizar (izq., der.), y
  P (T, 11, 4), los puntos de referencia del cuerpo (x, y, z, visibilidad) en el orden de
  pose_nombres; NaN donde no se detectaron. Las muestras anteriores no tienen H ni P.
- <nombre>.webm (opcional): el video de la seña, para volver a extraer los landmarks si cambia
  el extractor (por ejemplo, con el detector del servidor o agregando puntos del cuerpo).
y una fila en datos/retroalimentacion/manifiesto.csv con la etiqueta y la predicción.

Estas muestras no forman parte del corpus de la tesis: un reentrenamiento con ellas es un
experimento nuevo y no debe mezclarlas con el conjunto de prueba.
"""

import csv
import re
import threading
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from fastapi import HTTPException

from api.config import FPS_CANONICO, RUTA_RETROALIMENTACION
from api.inferencia.detector import INDICES_POSE, NOMBRES_POSE

COLUMNAS_MANIFIESTO = [
    "fecha", "archivo_npz", "archivo_video", "sena_realizada", "en_vocabulario", "prediccion",
    "confianza", "acierto", "modelo", "detector", "firmante", "cuadros", "segundos",
    "cuadros_con_manos_pct", "id_sesion", "cuadros_con_cuerpo_pct",
]
MAX_VIDEO_MB = 50
_bloqueo_manifiesto = threading.Lock()


def _nombre_carpeta(texto: str) -> str:
    """Nombre de carpeta seguro: sin tildes ni símbolos (las clases del vocabulario no cambian)."""
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")
    limpio = re.sub(r"[^a-zA-Z0-9 _-]", "", sin_tildes).strip().lower()
    return re.sub(r"\s+", " ", limpio)[:40] or "sin_nombre"


def _migrar_manifiesto(manifiesto: Path):
    """Si el manifiesto tiene columnas antiguas, lo reescribe con las actuales (las nuevas quedan vacías)."""
    if not manifiesto.exists():
        return
    with manifiesto.open(encoding="utf-8-sig", newline="") as f:
        lector = csv.DictReader(f, delimiter=";")
        if lector.fieldnames == COLUMNAS_MANIFIESTO:
            return
        filas = list(lector)
    with manifiesto.open("w", encoding="utf-8-sig", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUMNAS_MANIFIESTO, delimiter=";", extrasaction="ignore")
        escritor.writeheader()
        for fila in filas:
            escritor.writerow({c: fila.get(c, "") for c in COLUMNAS_MANIFIESTO})


def guardar_muestra(
    X: np.ndarray,
    M: np.ndarray,
    id_sesion: str,
    sena_realizada: str,
    en_vocabulario: bool,
    prediccion: Optional[str],
    confianza: Optional[float],
    modelo: str,
    detector: str,
    firmante: str = "",
    video: Optional[bytes] = None,
    extension_video: str = ".webm",
    H: Optional[np.ndarray] = None,
    P: Optional[np.ndarray] = None,
    raiz: Optional[Path] = None,
    aspecto: Optional[float] = None,
) -> Dict[str, Any]:
    """Guarda la muestra en raiz (por defecto datos/retroalimentacion/). Con otra raiz (palabras
    nuevas) cada palabra va en su carpeta, sin la subcarpeta _fuera_del_vocabulario."""
    raiz = raiz or RUTA_RETROALIMENTACION
    if len(X) == 0:
        raise HTTPException(status_code=409, detail="No hay cuadros registrados para esa seña; no se guardó la muestra.")
    if video is not None and len(video) > MAX_VIDEO_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"El video supera los {MAX_VIDEO_MB} MB.")

    carpeta_clase = _nombre_carpeta(sena_realizada)
    carpeta = raiz / (carpeta_clase if en_vocabulario or raiz != RUTA_RETROALIMENTACION
                      else Path("_fuera_del_vocabulario") / carpeta_clase)
    carpeta.mkdir(parents=True, exist_ok=True)

    ahora = datetime.now()
    base = f"{ahora:%Y%m%d_%H%M%S}_{_nombre_carpeta(firmante) + '_' if firmante else ''}{uuid.uuid4().hex[:6]}"
    ruta_npz = carpeta / f"{base}.npz"
    extras = {}
    if H is not None:
        extras["H"] = H.astype(np.float32)
    if P is not None:
        extras["P"] = P.astype(np.float32)
        extras["pose_indices"] = np.asarray(INDICES_POSE, dtype=np.int16)
        extras["pose_nombres"] = np.asarray(NOMBRES_POSE)
    if aspecto:
        extras["aspecto"] = np.float32(aspecto)   # ancho/alto de la cámara: el modelo mide el cuerpo con él
    np.savez_compressed(ruta_npz, X=X.astype(np.float32), M=M.astype(bool), fps=FPS_CANONICO, cuadros=len(X), **extras)

    ruta_video = None
    if video:
        ruta_video = carpeta / f"{base}{extension_video}"
        ruta_video.write_bytes(video)

    acierto = prediccion is not None and prediccion == sena_realizada
    fila = {
        "fecha": ahora.isoformat(timespec="seconds"),
        "archivo_npz": ruta_npz.relative_to(raiz).as_posix(),
        "archivo_video": ruta_video.relative_to(raiz).as_posix() if ruta_video else "",
        "sena_realizada": sena_realizada,
        "en_vocabulario": "si" if en_vocabulario else "no",
        "prediccion": "(sin predicción)" if modelo == "captura" else (prediccion or "no detectada"),
        "confianza": "" if confianza is None else round(float(confianza), 4),
        "acierto": "" if modelo == "captura" else ("si" if acierto else "no"),
        "modelo": modelo,
        "detector": detector,
        "firmante": firmante,
        "cuadros": len(X),
        "segundos": round(len(X) / FPS_CANONICO, 2),
        "cuadros_con_manos_pct": round(float((M[:, 0] | M[:, 1]).mean()) * 100, 1),
        "id_sesion": id_sesion,
        "cuadros_con_cuerpo_pct": "" if P is None else round(float(np.isfinite(P[:, 0, 0]).mean()) * 100, 1),
    }
    manifiesto = raiz / "manifiesto.csv"
    with _bloqueo_manifiesto:
        _migrar_manifiesto(manifiesto)
        nuevo = not manifiesto.exists()
        with manifiesto.open("a", newline="", encoding="utf-8-sig" if nuevo else "utf-8") as f:
            escritor = csv.DictWriter(f, fieldnames=COLUMNAS_MANIFIESTO, delimiter=";")
            if nuevo:
                escritor.writeheader()
            escritor.writerow(fila)

    return {
        "guardado": True,
        "archivo_npz": fila["archivo_npz"],
        "archivo_video": fila["archivo_video"] or None,
        "cuadros": len(X),
        "segundos": fila["segundos"],
        "carpeta": str(raiz),
    }


def resumen_retroalimentacion(raiz: Optional[Path] = None) -> Dict[str, Any]:
    """Cuántas muestras hay guardadas por seña y por firmante (para mostrarlo en la interfaz)."""
    raiz = raiz or RUTA_RETROALIMENTACION
    manifiesto = raiz / "manifiesto.csv"
    conteo: Dict[str, Dict[str, int]] = {}
    por_firmante: Dict[str, Dict[str, Dict[str, int]]] = {}
    if manifiesto.exists():
        with manifiesto.open(encoding="utf-8-sig") as f:
            for fila in csv.DictReader(f, delimiter=";"):
                error = fila["acierto"] == "no"
                for d in (conteo.setdefault(fila["sena_realizada"], {"muestras": 0, "errores": 0}),
                          por_firmante.setdefault(fila.get("firmante", ""), {})
                          .setdefault(fila["sena_realizada"], {"muestras": 0, "errores": 0})):
                    d["muestras"] += 1
                    d["errores"] += error
    return {"carpeta": str(raiz), "total": sum(d["muestras"] for d in conteo.values()),
            "por_sena": conteo, "por_firmante": por_firmante}


def descartar_muestra(archivo_npz: str, raiz: Optional[Path] = None) -> Dict[str, Any]:
    """Quita una muestra del manifiesto y mueve sus archivos a _descartadas/ (no se borran)."""
    raiz = raiz or RUTA_RETROALIMENTACION
    manifiesto = raiz / "manifiesto.csv"
    with _bloqueo_manifiesto:
        _migrar_manifiesto(manifiesto)
        if not manifiesto.exists():
            raise HTTPException(status_code=404, detail="No hay muestras guardadas.")
        with manifiesto.open(encoding="utf-8-sig", newline="") as f:
            filas = list(csv.DictReader(f, delimiter=";"))
        elegida = next((fila for fila in filas if fila["archivo_npz"] == archivo_npz), None)
        if elegida is None:
            raise HTTPException(status_code=404, detail="Esa muestra no está en el manifiesto.")
        destino_base = raiz / "_descartadas"
        for relativo in (elegida["archivo_npz"], elegida["archivo_video"]):
            if not relativo:
                continue
            origen = (raiz / relativo).resolve()
            if raiz.resolve() not in origen.parents or not origen.exists():
                continue
            destino = destino_base / relativo
            destino.parent.mkdir(parents=True, exist_ok=True)
            origen.replace(destino)
        with manifiesto.open("w", encoding="utf-8-sig", newline="") as f:
            escritor = csv.DictWriter(f, fieldnames=COLUMNAS_MANIFIESTO, delimiter=";", extrasaction="ignore")
            escritor.writeheader()
            for fila in filas:
                if fila is not elegida:
                    escritor.writerow(fila)
        registro = destino_base / "descartadas.csv"
        nuevo = not registro.exists()
        with registro.open("a", encoding="utf-8-sig" if nuevo else "utf-8", newline="") as f:
            escritor = csv.DictWriter(f, fieldnames=COLUMNAS_MANIFIESTO, delimiter=";", extrasaction="ignore")
            if nuevo:
                escritor.writeheader()
            escritor.writerow(elegida)
    return {"descartada": True, "archivo_npz": archivo_npz, "sena_realizada": elegida["sena_realizada"]}
