"""Compara la extracción nueva (MediaPipe Tasks 1.2.3) con la de la v5 (mp.solutions 0.10.8) en
videos del corpus: detección de manos, asignación izquierda/derecha y diferencia de puntos."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sirsenas import config as C  # noqa: E402
from sirsenas.deteccion import extraer_video  # noqa: E402

VIEJO = Path(r"F:\simulacion\experimentos\v5_pose\salidas\landmarks_corpus")
m = pd.read_csv(C.CORPUS / "manifiesto.csv").sample(int(sys.argv[1]) if len(sys.argv) > 1 else 20, random_state=1)
filas = []
for r in m.itertuples():
    X, M, H, P, asp = extraer_video(C.CORPUS / r.video)
    d = np.load(VIEJO / f"{r.sha256[:16]}.npz")
    Mv, Hv, Pv = d["M"], d["H"], d["P"]
    n = min(len(M), len(Mv))
    ambos = M[:n] & Mv[:n]
    # misma mano en la misma posición: muñeca a < 0,05 de la del detector viejo
    d_mun = np.linalg.norm(H[:n, :, 0, :2] - Hv[:n, :, 0, :2], axis=-1)
    cruz = np.linalg.norm(H[:n, :, 0, :2] - Hv[:n, ::-1, 0, :2], axis=-1)
    vis = (P[:n, :, 3] > .5) & (Pv[:n, :, 3] > .5)
    filas.append({"video": r.video, "cuadros": len(M), "cuadros_v5": len(Mv),
                  "manos_nuevo": M.any(1).mean(), "manos_v5": Mv.any(1).mean(),
                  "misma_posicion": float(np.nanmean(d_mun[ambos] < 0.05)) if ambos.any() else np.nan,
                  "posicion_cruzada": float(np.nanmean(cruz[ambos] < 0.05)) if ambos.any() else np.nan,
                  "dif_pose": float(np.nanmean(np.linalg.norm(P[:n, :, :2] - Pv[:n, :, :2], axis=-1)[vis])) if vis.any() else np.nan,
                  "aspecto": round(asp, 3), "aspecto_v5": round(float(d["aspecto"]), 3)})
df = pd.DataFrame(filas)
pd.set_option("display.width", 200)
print(df.drop(columns="video").round(3).to_string())
print("\nmedias:", df.drop(columns="video").mean(numeric_only=True).round(3).to_dict())
