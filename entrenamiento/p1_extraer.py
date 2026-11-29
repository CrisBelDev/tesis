"""
Paso 1 – Extrae manos y pose de los 1.837 videos del corpus (MediaPipe Tasks, CPU).

    python entrenamiento/p1_extraer.py [--procesos N] [--limite N]

Guarda por video TRABAJO/landmarks/<sha256[:16]>.npz con X (T,126), M (T,2), H (T,2,21,3),
P (T,11,4) y aspecto. Reanudable: lo ya extraído se omite (en Colab queda en Drive).
Las muestras de la cámara ya vienen como coordenadas (datos/camara): no se extraen.
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sirsenas import config as C  # noqa: E402

os.environ.setdefault("GLOG_minloglevel", "2")


def _uno(args):
    ruta, destino = args
    import numpy as np
    from sirsenas.deteccion import extraer_video
    try:
        X, M, H, P, asp = extraer_video(ruta)
        if 0 < len(X) < C.T:      # videos muy cortos: se estiran a 30 cuadros, como en la tesis
            idx = np.round(np.linspace(0, len(X) - 1, C.T)).astype(int)
            X, M, H, P = X[idx], M[idx], H[idx], P[idx]
        tmp = destino.with_name(destino.stem + ".tmp.npz")
        np.savez_compressed(tmp, X=X, M=M, H=H, P=P, aspecto=np.float32(asp))
        os.replace(tmp, destino)
        return str(ruta), len(X), None
    except Exception as exc:  # noqa: BLE001
        return str(ruta), 0, f"{type(exc).__name__}: {exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--limite", type=int, default=0, help="solo los N primeros pendientes (pruebas)")
    a = ap.parse_args()
    import pandas as pd
    log = C.registro("p1_extraer")
    man = pd.read_csv(C.CORPUS / "manifiesto.csv")
    tareas = [(C.CORPUS / r.video, C.D_LANDMARKS / f"{r.sha256[:16]}.npz") for r in man.itertuples()]
    pendientes = [t for t in tareas if not t[1].exists()]
    if a.limite:
        pendientes = pendientes[:a.limite]
    log.info("Videos: %d | ya extraídos: %d | pendientes: %d | procesos: %d",
             len(tareas), len(tareas) - len([t for t in tareas if not t[1].exists()]), len(pendientes), a.procesos)
    reloj, hechos, errores = C.Cronometro(), 0, []
    with ProcessPoolExecutor(a.procesos) as ex:
        futuros = [ex.submit(_uno, t) for t in pendientes]
        for f in as_completed(futuros):
            ruta, n, err = f.result()
            hechos += 1
            if err:
                errores.append((ruta, err))
                log.warning("Error en %s: %s", ruta, err)
            if hechos % 50 == 0 or hechos == len(pendientes):
                ritmo = reloj.segundos() / hechos
                log.info("extraídos %d/%d (%.1f s por video, faltan ≈ %.0f min)", hechos, len(pendientes),
                         ritmo, ritmo * (len(pendientes) - hechos) / 60)
    C.guardar_json({"videos": len(tareas), "extraidos_ahora": hechos, "errores": errores, "duracion": str(reloj)},
                   C.D_RES / "p1_extraer.json")
    log.info("Extracción terminada en %s con %d errores", reloj, len(errores))
    if errores:
        sys.exit(1)


if __name__ == "__main__":
    main()
