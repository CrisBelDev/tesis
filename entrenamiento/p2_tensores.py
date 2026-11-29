"""
Paso 2 – Ventanas de 30 cuadros para entrenar y evaluar.

    python entrenamiento/p2_tensores.py

Conjuntos (en TENSORES: X_<c>.npy (N,30,173), G_<c>.npy (N,30,53,5) float16, MG_<c>.npy (N,30,53),
y_<c>.npy, procedencia_<c>.csv):
  train          corpus «train» (stride 5) + retroalimentación «entrenamiento» (stride 10)
                 + palabras nuevas (70 % más antiguo por firmante y palabra, stride 5)
  validation     corpus «validation» (stride 10) + palabras nuevas (15 % siguiente)
  test           conjunto de prueba del corpus: los MISMOS videos de la tesis (stride 10)
  en_vivo        muestras de cámara que el modelo no ve: reserva de retroalimentación + 15 % más
                 reciente de las palabras nuevas (stride 5)
  persona_nueva  pruebas de una persona que no está en el entrenamiento (firmante3, stride 5)
Filtro de actividad: ≥ 40 % de los cuadros de la ventana con al menos una mano.
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sirsenas import config as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sirsenas.caracteristicas import CANALES_GRAFO, DIM_TOTAL, V_GRAFO, caracteristicas_v5, escala_mano, grafo_v5, h_desde_x, estirar  # noqa: E402

CONJUNTOS = ("train", "validation", "test", "en_vivo", "persona_nueva")


def ventanas(M, stride):
    out = []
    for ini in range(0, len(M) - C.T + 1, stride):
        m = M[ini:ini + C.T]
        if (m[:, 0] | m[:, 1]).mean() >= C.UMBRAL_ACTIVIDAD:
            out.append(ini)
    return out


def main():
    log = C.registro("p2_tensores")
    reloj = C.Cronometro()
    nombres = C.clases()
    idx = {c: i for i, c in enumerate(nombres)}
    conj = {k: {"X": [], "G": [], "MG": [], "y": [], "p": []} for k in CONJUNTOS}

    def agregar(nombre, X, H, M, P, asp, stride, clase, info):
        F = caracteristicas_v5(X, H, M, P, asp)
        G, MG = grafo_v5(X, H, M, P, asp)
        for ini in ventanas(M, stride):
            d = conj[nombre]
            d["X"].append(F[ini:ini + C.T]); d["G"].append(G[ini:ini + C.T].astype(np.float16))
            d["MG"].append(MG[ini:ini + C.T] > 0.5); d["y"].append(idx[clase])
            d["p"].append({**info, "clase": clase, "ventana_inicio": ini})
        return bool(F[:, -1].any())

    # 1) Corpus (misma partición que la tesis)
    man = pd.read_csv(C.CORPUS / "manifiesto.csv")
    faltan, con_cuerpo = 0, defaultdict(int)
    for r in man.itertuples():
        ruta = C.D_LANDMARKS / f"{r.sha256[:16]}.npz"
        if not ruta.exists():
            faltan += 1
            continue
        d = np.load(ruta)
        c = agregar(r.particion, d["X"], d["H"], d["M"], d["P"], float(d["aspecto"]), C.STRIDE[r.particion], r.clase,
                    {"grupo": r.sha256, "video": r.video, "fuente": "corpus", "firmante": ""})
        con_cuerpo[(r.particion, c)] += 1
    if faltan:
        log.warning("%d videos sin extraer (ejecuta p1_extraer.py)", faltan)

    # 2) Cámara (solo coordenadas)
    muestras = list(csv.DictReader(open(C.CAMARA / "muestras.csv", encoding="utf-8")))
    escalas = defaultdict(list)
    for s in muestras:
        d = np.load(C.CAMARA / s["muestra"])
        if "H" in d.files:
            e = escala_mano(d["H"], d["M"].astype(bool))
            if e:
                escalas[s["firmante"]].append(e)
    esc = {k: float(np.median(v)) for k, v in escalas.items()}
    esc["_global"] = float(np.median(np.concatenate([np.array(v) for v in escalas.values()])))
    # palabras nuevas: partición cronológica 70/15/15 por firmante y palabra
    destino_nuevas, grupos = {}, defaultdict(list)
    for s in muestras:
        if s["fuente"] == "palabras_nuevas" and s["destino"] in ("entrenamiento", "reserva"):
            grupos[(s["firmante"], s["clase"])].append(s)
    for lista in grupos.values():
        lista.sort(key=lambda s: s["fecha"])
        n = len(lista)
        n_te, n_va = max(1, int(round(n * 0.15))), max(1, int(round(n * 0.15)))
        for i, s in enumerate(lista):
            destino_nuevas[s["muestra"]] = "train" if i < n - n_va - n_te else "validation" if i < n - n_te else "en_vivo"
    cuenta = defaultdict(int)
    for s in muestras:
        if s["destino"] == "calidad":
            continue
        if s["destino"] == "persona_nueva":
            dest = "persona_nueva"
        elif s["fuente"] == "palabras_nuevas":
            dest = destino_nuevas[s["muestra"]]
        else:
            dest = "train" if s["destino"] == "entrenamiento" else "en_vivo"
        d = np.load(C.CAMARA / s["muestra"])
        X, M = d["X"].astype(np.float32), d["M"].astype(bool)
        H = d["H"] if "H" in d.files else h_desde_x(X, M, esc.get(s["firmante"], esc["_global"]))
        P = d["P"] if "P" in d.files else None
        X, M, H, P = estirar(X, M, H, P, T=C.T)
        if dest in ("en_vivo", "persona_nueva"):
            stride = C.STRIDE_CAMARA_EVAL
        elif dest == "validation":
            stride = C.STRIDE["validation"]
        else:
            stride = C.STRIDE["train"] if s["fuente"] == "palabras_nuevas" else C.STRIDE_RETRO
        agregar(dest, X, H, M, P, float(d["aspecto"]), stride, s["clase"],
                {"grupo": s["muestra"], "video": "", "fuente": s["fuente"], "firmante": s["firmante"]})
        cuenta[(dest, s["fuente"])] += 1

    resumen = {"clases": nombres, "corpus_con_cuerpo": {f"{a}/{b}": n for (a, b), n in con_cuerpo.items()},
               "muestras_camara": {f"{a}/{b}": n for (a, b), n in sorted(cuenta.items())}}
    for nombre, d in conj.items():
        X = np.asarray(d["X"], np.float32).reshape(-1, C.T, DIM_TOTAL)
        assert np.isfinite(X).all(), f"NaN/inf en {nombre}"
        np.save(C.TENSORES / f"X_{nombre}.npy", X)
        np.save(C.TENSORES / f"G_{nombre}.npy", np.asarray(d["G"], np.float16).reshape(-1, C.T, V_GRAFO, CANALES_GRAFO))
        np.save(C.TENSORES / f"MG_{nombre}.npy", np.asarray(d["MG"], bool).reshape(-1, C.T, V_GRAFO))
        np.save(C.TENSORES / f"y_{nombre}.npy", np.asarray(d["y"], np.int64))
        P = pd.DataFrame(d["p"])
        P.to_csv(C.TENSORES / f"procedencia_{nombre}.csv", index=False)
        resumen[nombre] = {"ventanas": int(len(X)), "grupos": int(P.grupo.nunique()) if len(P) else 0,
                           "por_fuente": P.fuente.value_counts().to_dict() if len(P) else {}}
        log.info("%-13s ventanas=%6d grupos=%4d %s", nombre, len(X), resumen[nombre]["grupos"], resumen[nombre]["por_fuente"])
    resumen["duracion"] = str(reloj)
    C.guardar_json(resumen, C.D_RES / "p2_tensores.json")
    (C.TENSORES / "clases.json").write_text(json.dumps(nombres, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
