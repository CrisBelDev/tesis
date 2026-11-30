"""
Prepara F:\\simulacion3\\datos a partir del proyecto actual (F:\\simulacion), sin modificarlo.

    python herramientas\\preparar_datos.py [--origen F:\\simulacion]

Copia:
  datos/corpus/videos/<clase>/<archivo>     los 1.837 videos del corpus (≈0,83 GB)
  datos/corpus/manifiesto.csv               clase, partición (la MISMA de la tesis) y sha256
  datos/camara/<fuente>/<clase>/*.npz       muestras de la cámara: SOLO coordenadas (sin video):
                                            X, M, H (si existe), P (pose; de la muestra o extraída
                                            antes de su .webm) y aspecto (ancho/alto del video)
  datos/camara/muestras.csv                 una fila por muestra con su destino (entrenamiento,
                                            reserva = evaluación en vivo, calidad, persona_nueva)
  datos/referencia/                         clases (las 32 de la v5 + las palabras nuevas de capturas/),
                                            predicciones por video de la v4 (McNemar)
  datos/mediapipe/                          modelos .task de manos y pose (los del navegador)

Las pruebas que hizo una persona nueva que no sabe señas (29-11, modelo lstm_v5) se guardan
como firmante3 en el conjunto «persona_nueva»: solo se usan para evaluar, nunca para entrenar.

También se toman las muestras grabadas con este prototipo (simulacion3/capturas/: retroalimentación
y palabras nuevas). Las de los firmantes de SOLO_EVALUACION van a «persona_nueva» (nunca se entrena
con ellas); las demás, a entrenamiento. Se omiten las filas cuyo archivo ya no existe (descartadas).
Reanudable: lo que ya existe con el mismo tamaño no se vuelve a copiar.
"""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

DESTINO = Path(__file__).resolve().parents[1] / "datos"
PRUEBAS_PERSONA_NUEVA = ("2026-11-29", "lstm_v5")   # fecha y modelo de las pruebas de la persona nueva
CAPTURAS = Path(__file__).resolve().parents[1] / "capturas"
# Firmantes reservados para evaluar como persona nueva (no se entrena con ninguna de sus muestras)
SOLO_EVALUACION = {"leo"}


def aspecto_video(ruta: Path, defecto=4 / 3):
    import cv2
    if not ruta or not ruta.exists():
        return defecto
    c = cv2.VideoCapture(str(ruta))
    w, h = c.get(cv2.CAP_PROP_FRAME_WIDTH), c.get(cv2.CAP_PROP_FRAME_HEIGHT)
    c.release()
    return w / h if w and h else defecto


def copiar(src: Path, dst: Path):
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def corpus(origen: Path):
    import pandas as pd
    m = pd.read_csv(origen / "experimentos/v4_30_palabras/salidas/manifiestos/manifiesto_30.csv")
    filas, copiados = [], 0
    for r in m.itertuples():
        rel = f"videos/{r.clase}/{r.archivo}"
        copiados += copiar(Path(r.ruta), DESTINO / "corpus" / rel)
        filas.append({"video": rel, "clase": r.clase, "particion": r.split, "sha256": r.sha256, "bytes": r.bytes})
    pd.DataFrame(filas).to_csv(DESTINO / "corpus" / "manifiesto.csv", index=False)
    print(f"corpus: {len(filas)} videos ({copiados} copiados ahora)")


def camara(origen: Path):
    pose_webm = origen / "experimentos/v5_pose/salidas/pose_retro"
    filas = []
    for fuente in ("retroalimentacion", "palabras_nuevas"):
        raiz = origen / "datos" / fuente
        man = list(csv.DictReader(open(raiz / "manifiesto.csv", encoding="utf-8-sig"), delimiter=";"))
        sel = {f["archivo_npz"]: f for f in csv.DictReader(open(raiz / "seleccion_entrenamiento.csv", encoding="utf-8-sig"), delimiter=";")}
        for f in man:
            npz = f["archivo_npz"]
            if npz in sel:
                destino, firmante = sel[npz]["destino"], f["firmante"]
                destino = {"entrenamiento": "entrenamiento", "reserva": "reserva", "calidad": "calidad"}.get(destino, destino)
            elif f["fecha"].startswith(PRUEBAS_PERSONA_NUEVA[0]) and f["modelo"] == PRUEBAS_PERSONA_NUEVA[1]:
                destino, firmante = "persona_nueva", "firmante3"
            else:
                continue                      # no seleccionada (descartes, duplicados, etc.)
            d = np.load(raiz / npz)
            arr = {k: d[k] for k in d.files}
            video = raiz / f["archivo_video"] if f.get("archivo_video") else None
            if "P" in arr:
                origen_pose = "navegador"
            elif (pose_webm / (Path(npz).stem + ".npz")).exists():
                e = np.load(pose_webm / (Path(npz).stem + ".npz"))
                arr["P"], origen_pose = e["P"], "webm"
                arr["aspecto"] = e["aspecto"]
            else:
                origen_pose = "sin_pose"
            if "aspecto" not in arr:
                arr["aspecto"] = np.float32(aspecto_video(video))
            dst = DESTINO / "camara" / fuente / npz
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst, **arr)
            filas.append({"muestra": f"{fuente}/{npz}", "fuente": fuente, "clase": f["sena_realizada"],
                          "firmante": firmante, "destino": destino, "fecha": f["fecha"],
                          "origen_pose": origen_pose, "aspecto": round(float(arr["aspecto"]), 4)})
    return filas


def capturas_prototipo():
    """Muestras grabadas con este prototipo (capturas/). Las .npz no traen el aspecto: se lee del .webm."""
    filas = []
    for fuente in ("retroalimentacion", "palabras_nuevas"):
        raiz = CAPTURAS / fuente
        if not (raiz / "manifiesto.csv").exists():
            continue
        for f in csv.DictReader(open(raiz / "manifiesto.csv", encoding="utf-8-sig"), delimiter=";"):
            npz = f["archivo_npz"]
            if not (raiz / npz).exists() or npz.startswith("_descartadas"):
                continue                      # descartada (archivo borrado o movido)
            d = np.load(raiz / npz)
            arr = {k: d[k] for k in d.files if k not in ("pose_indices", "pose_nombres")}
            if "aspecto" not in arr:
                video = raiz / f["archivo_video"] if f.get("archivo_video") else None
                arr["aspecto"] = np.float32(aspecto_video(video))
            firmante = f["firmante"].strip().lower()
            destino = "persona_nueva" if firmante in SOLO_EVALUACION else "entrenamiento"
            dst = DESTINO / "camara" / fuente / npz
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst, **arr)
            filas.append({"muestra": f"{fuente}/{npz}", "fuente": fuente, "clase": f["sena_realizada"],
                          "firmante": firmante, "destino": destino, "fecha": f["fecha"],
                          "origen_pose": "navegador" if "P" in arr else "sin_pose", "aspecto": round(float(arr["aspecto"]), 4)})
    return filas


def escribir_muestras(filas):
    with open(DESTINO / "camara" / "muestras.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    from collections import Counter
    print("cámara:", dict(Counter((r["fuente"], r["destino"]) for r in filas)))
    print("firmantes:", dict(Counter(r["firmante"] for r in filas)))


def referencia(origen: Path):
    ref = DESTINO / "referencia"
    ref.mkdir(parents=True, exist_ok=True)
    clases = json.loads((origen / "experimentos/v5_pose/salidas/datasets/clases.json").read_text(encoding="utf-8"))
    # Palabras nuevas grabadas con este prototipo: se agregan al final (el orden de las anteriores no cambia)
    man = CAPTURAS / "palabras_nuevas" / "manifiesto.csv"
    if man.exists():
        nuevas = sorted({f["sena_realizada"] for f in csv.DictReader(open(man, encoding="utf-8-sig"), delimiter=";")
                         if (man.parent / f["archivo_npz"]).exists()} - set(clases))
        clases += nuevas
    (ref / "clases.json").write_text(json.dumps(clases, ensure_ascii=False, indent=1), encoding="utf-8")
    copiar(origen / "experimentos/v4_30_palabras/salidas/resultados/predicciones_video.csv", ref / "v4_predicciones_video.csv")
    for f in ("hand_landmarker.task", "pose_landmarker_full.task"):
        copiar(origen / "modelado/modelos/mediapipe" / f, DESTINO / "mediapipe" / f)
    print("referencia:", len(clases), "clases")


def sumas():
    """Huella de cada archivo para comprobar en Colab que la subida a Drive llegó completa."""
    out = {}
    for p in sorted(DESTINO.rglob("*")):
        if p.is_file() and p.name != "huellas.json":
            h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            out[p.relative_to(DESTINO).as_posix()] = h
    (DESTINO / "huellas.json").write_text(json.dumps(out, indent=0), encoding="utf-8")
    print("huellas:", len(out), "archivos")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--origen", default=r"F:\simulacion")
    a = ap.parse_args()
    o = Path(a.origen)
    corpus(o)
    escribir_muestras(camara(o) + capturas_prototipo())
    referencia(o)
    sumas()
