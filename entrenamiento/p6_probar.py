"""
Paso 6 – Demostración: usa los modelos exportados (TRABAJO/exportar) para reconocer videos.

    python entrenamiento/p6_probar.py                 # 5 videos al azar del conjunto de prueba
    python entrenamiento/p6_probar.py video.mp4 ...   # tus propios videos (una seña por video)

Cada video pasa por el mismo camino que en el prototipo: MediaPipe Tasks → características →
ventanas de 30 cuadros → promedio de probabilidades (sirsenas/demo.py).
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sirsenas import config as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sirsenas.demo import extraer, predecir_secuencia  # noqa: E402


def main():
    exportar = C.TRABAJO / "exportar"
    modelos = [d for d in sorted(exportar.iterdir()) if (d / "pesos.npz").exists()] if exportar.exists() else []
    if not modelos:
        sys.exit("No hay modelos exportados: ejecuta antes p3_entrenar.py, p4_evaluar.py y p5_exportar.py")
    if len(sys.argv) > 1:
        videos = [(Path(v), None) for v in sys.argv[1:]]
    else:
        man = pd.read_csv(C.CORPUS / "manifiesto.csv")
        prueba = man[man.particion == "test"].sample(5, random_state=int(np.random.default_rng().integers(1 << 31)))
        videos = [(C.CORPUS / r.video, r.clase) for r in prueba.itertuples()]
    for ruta, real in videos:
        print(f"\n▶ {ruta.name}" + (f"   (palabra real: {real})" if real else ""))
        secuencia = extraer(ruta)                     # MediaPipe una sola vez por video
        for d in modelos:
            top = predecir_secuencia(secuencia, d)
            if not top:
                print(f"   {d.name:<14} no se detectaron manos suficientes")
                continue
            marca = "" if real is None else ("  ✔" if top[0][0] == real else "  ✘")
            print(f"   {d.name:<14} " + " · ".join(f"{p} {100 * q:.0f} %" for p, q in top) + marca)


if __name__ == "__main__":
    main()
