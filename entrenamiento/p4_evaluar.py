"""
Paso 4 – Evaluación de los modelos entrenados e informe (TRABAJO/resultados/resumen.md).

1. Conjunto de prueba del corpus: los MISMOS videos de la tesis. Exactitud por ventana y por video
   (votación suave), F1 macro, binomial > 80 % y McNemar emparejado contra la v4 de la tesis
   (sus predicciones oficiales por video, datos/referencia/v4_predicciones_video.csv).
2. En vivo: muestras de cámara no usadas al entrenar (mismos firmantes que la retroalimentación:
   estimación optimista).
3. Persona nueva: firmante que no está en el entrenamiento (firmante3) → generalización.
4. Pares difíciles: mamá/papá, esposo/esposa, claro/oscuro, papá/hola, mamá/hola.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sirsenas import config as C  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402
from scipy.stats import binomtest, chi2  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402

from sirsenas import pesos  # noqa: E402
from sirsenas.catalogo import EXPERIMENTOS, construir  # noqa: E402

PARES = [("mama", "papa"), ("esposo", "esposa"), ("claro", "oscuro"), ("papa", "hola"), ("mama", "hola")]
CAMARA = ("en_vivo", "persona_nueva")


def mcnemar(a, b):
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    est = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if n01 + n10 else 0.0
    return {"solo_v4": n01, "solo_nuevo": n10, "p": float(chi2.sf(est, 1)) if n01 + n10 else 1.0}


def por_grupo(prob, P):
    df = pd.DataFrame(prob)
    df["grupo"] = P.grupo.values
    g = df.groupby("grupo", sort=False).mean()
    return g.values, P.groupby("grupo", sort=False).first().loc[g.index]


def pares(y_txt, p_txt):
    out = {}
    for a, b in PARES:
        ma, mb = y_txt == a, y_txt == b
        out[f"{a}/{b}"] = [int((p_txt[ma] == b).sum()), int(ma.sum()), int((p_txt[mb] == a).sum()), int(mb.sum())]
    return out


def matriz(y, p, nombres, titulo, ruta):
    cm = confusion_matrix(y, p, labels=range(len(nombres)))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(nombres))); ax.set_xticklabels(nombres, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(nombres))); ax.set_yticklabels(nombres, fontsize=8)
    for i in range(len(nombres)):
        for j in range(len(nombres)):
            if cmn[i, j] >= 0.05:
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicción"); ax.set_ylabel("Real"); ax.set_title(titulo)
    fig.colorbar(im, ax=ax, fraction=0.03)
    plt.tight_layout(); plt.savefig(ruta, dpi=140); plt.close(fig)


def evaluar_camara(prob, P, nombres):
    """Exactitud por muestra (votación suave de sus ventanas), por firmante, por palabra y en las
    palabras que no están en el corpus (las que siguen a las 30 primeras de la lista de clases)."""
    pv, info = por_grupo(prob, P)
    pred = np.array([nombres[i] for i in pv.argmax(1)])
    real, conf = info.clase.values, pv.max(1)
    ok = pred == real
    r = {"exactitud": float(ok.mean()), "aciertos": int(ok.sum()), "muestras": int(len(ok)),
         "exactitud_balanceada": float(np.mean([ok[real == c].mean() for c in np.unique(real)])),
         "aciertos_con_confianza_70": float((ok & (conf >= 0.70)).mean())}
    for f in sorted(info.firmante.dropna().unique()):
        mk = (info.firmante == f).values
        r[f"exactitud_{f}"] = float(ok[mk].mean())
    r["firmantes"] = {f: [int(ok[(info.firmante == f).values].sum()), int((info.firmante == f).sum())]
                      for f in sorted(info.firmante.dropna().unique())}
    r["por_palabra"] = {c: [int(ok[real == c].sum()), int((real == c).sum())] for c in sorted(np.unique(real))}
    nuevas = info.clase.isin(nombres[30:]).values
    if nuevas.any():
        r["palabras_nuevas"] = [int(ok[nuevas].sum()), int(nuevas.sum())]
    r["pares"] = pares(real, pred)
    filas = [{"muestra": g, "real": a, "prediccion": b, "confianza": round(float(c), 3)} for g, a, b, c in zip(info.index, real, pred, conf)]
    return r, filas


def main():
    log = C.registro("p4_evaluar")
    nombres = C.clases()
    nombres_corpus = nombres[:30]
    conjuntos = ("test",) + CAMARA
    Y = {k: np.load(C.TENSORES / f"y_{k}.npy") for k in conjuntos}
    P = {k: pd.read_csv(C.TENSORES / f"procedencia_{k}.csv") for k in conjuntos}
    v4 = pd.read_csv(C.REFERENCIA / "v4_predicciones_video.csv").set_index("sha256")
    res = {"v4_tesis": {"exactitud_video": float(v4.acierto_lstm.mean()), "videos": int(len(v4))}, "modelos": {}}
    filas_camara = []
    for exp, cfg in EXPERIMENTOS.items():
        ruta = C.D_ENTRENADOS / f"{exp}_pesos.npz"
        if not ruta.exists():
            continue
        m = construir(exp, len(nombres))
        log.info("%s: pesos %s", exp, pesos.importar(m, ruta))

        def entrada(k):
            if cfg["tipo"] == "grafo":
                return [np.load(C.TENSORES / f"G_{k}.npy").astype(np.float32), np.load(C.TENSORES / f"MG_{k}.npy").astype(np.float32)[..., None]]
            return np.load(C.TENSORES / f"X_{k}.npy")[..., :cfg["dim"]]
        r = {}
        prob = m.predict(entrada("test"), batch_size=256, verbose=0)
        pv, info = por_grupo(prob, P["test"])
        yv = info.clase.map({c: i for i, c in enumerate(nombres)}).values
        pred = pv.argmax(1)
        ok = pred == yv
        b = binomtest(int(ok.sum()), len(ok), 0.8, alternative="greater")
        t = {"exactitud_ventana": float(accuracy_score(Y["test"], prob.argmax(1))), "exactitud_video": float(ok.mean()),
             "aciertos": int(ok.sum()), "videos": int(len(ok)),
             "f1_macro_video": float(f1_score(yv, pred, labels=range(30), average="macro", zero_division=0)),
             "p_binomial_80": float(b.pvalue), "cota_inferior_95": float(b.proportion_ci(0.95, "exact").low),
             "predice_palabra_nueva": int((pred >= 30).sum())}
        comunes = [g for g in info.index if g in v4.index]
        if comunes:
            t["mcnemar_vs_v4"] = mcnemar(v4.loc[comunes, "acierto_lstm"].values.astype(bool), pd.Series(ok, index=info.index).loc[comunes].values)
        t["pares"] = pares(np.array([nombres[i] for i in yv]), np.array([nombres[i] for i in pred]))
        t["f1_por_clase"] = dict(zip(nombres_corpus, np.round(f1_score(yv, pred, labels=range(30), average=None, zero_division=0), 3)))
        r["test"] = t
        matriz(yv, pred, nombres, f"Matriz de confusión – {cfg['descripcion']} (conjunto de prueba)", C.D_RES / f"matriz_test_{exp}.png")
        for k in CAMARA:
            if len(Y[k]):
                r[k], filas = evaluar_camara(m.predict(entrada(k), batch_size=256, verbose=0), P[k], nombres)
                filas_camara += [{"modelo": exp, "conjunto": k, **f} for f in filas]
        ent = C.leer_json(C.D_RES / f"entrenamiento_{exp}.json", {})
        r["entrenamiento"] = {k: ent.get(k) for k in ("mejor_epoca", "mejor_val_accuracy", "parametros", "duracion", "tf", "gpu")}
        res["modelos"][exp] = r
        log.info("%-14s test %.2f %% (%d/%d) | en vivo %s | persona nueva %s", exp, 100 * t["exactitud_video"], t["aciertos"], t["videos"],
                 f"{100 * r['en_vivo']['exactitud']:.1f} %" if "en_vivo" in r else "—",
                 f"{100 * r['persona_nueva']['exactitud']:.1f} %" if "persona_nueva" in r else "—")
        tf.keras.backend.clear_session()
    pd.DataFrame(filas_camara).to_csv(C.D_RES / "predicciones_camara.csv", index=False)
    res["entorno"] = entorno()
    C.guardar_json(res, C.D_RES / "resumen.json")
    escribir_md(res)
    log.info("Informe: %s", C.D_RES / "resumen.md")


def entorno():
    import platform
    import keras
    import mediapipe
    import sklearn
    paquete = C.leer_json(C.DATOS.parent / "paquete.json", {}) or {}
    return {"fecha": pd.Timestamp.now().isoformat(timespec="seconds"), "python": platform.python_version(),
            "tensorflow": tf.__version__, "keras": keras.__version__, "mediapipe": mediapipe.__version__,
            "numpy": np.__version__, "scikit_learn": sklearn.__version__,
            "gpu": [d.name for d in tf.config.list_physical_devices("GPU")] or ["CPU"],
            "determinista": os.environ.get("SIRSENAS_DETERMINISTA") == "1", "semilla": C.SEMILLA,
            "paquete_creado": paquete.get("creado")}


def escribir_md(res):
    pc = lambda x: "—" if x is None else f"{100 * x:.2f} %"
    desc = {e: c["descripcion"] for e, c in EXPERIMENTOS.items()}
    nombres = C.clases()
    L = [f"# SIRSEÑAS – resultados ({len(nombres)} palabras)", "",
         f"Palabras que no están en el corpus (solo muestras de cámara): {', '.join(nombres[30:]) or '—'}.", "",
         f"Referencia: LSTM de la tesis (v4, solo manos, 30 palabras) = {pc(res['v4_tesis']['exactitud_video'])} por video.", "",
         "## Conjunto de prueba (videos del corpus, la misma partición de la tesis)", "",
         "| Modelo | Por video | Por ventana | F1 macro | p (> 80 %) | Cota inf. 95 % | McNemar vs v4 (solo v4 / solo nuevo / p) | Mejor época |",
         "|---|---|---|---|---|---|---|---|"]
    for e, m in res["modelos"].items():
        t, mc = m["test"], m["test"].get("mcnemar_vs_v4")
        L.append(f"| {desc[e]} | {pc(t['exactitud_video'])} ({t['aciertos']}/{t['videos']}) | {pc(t['exactitud_ventana'])} | {pc(t['f1_macro_video'])} | "
                 f"{t['p_binomial_80']:.4f} | {pc(t['cota_inferior_95'])} | " + (f"{mc['solo_v4']} / {mc['solo_nuevo']} / {mc['p']:.3f}" if mc else "—")
                 + f" | {m['entrenamiento'].get('mejor_epoca')} |")
    for k, titulo, nota in (("en_vivo", "En vivo (cámara, muestras no vistas al entrenar)",
                             "Mismos firmantes que la retroalimentación de entrenamiento: estimación optimista."),
                            ("persona_nueva", "Personas nuevas (no están en el entrenamiento)",
                             "Firmantes reservados solo para evaluar: la medida más honesta de generalización a personas nuevas.")):
        filas = [(e, m[k]) for e, m in res["modelos"].items() if k in m]
        if not filas:
            continue
        firmantes = sorted({f for _, v in filas for f in v.get("firmantes", {})})
        L += ["", f"## {titulo}", "", nota, "",
              "| Modelo | Exactitud | Balanceada | Con confianza ≥ 70 % | Palabras nuevas | " + " | ".join(firmantes) + " |",
              "|---|---|---|---|---|" + "---|" * len(firmantes)]
        for e, v in filas:
            pn = v.get("palabras_nuevas")
            por_f = [f"{v['firmantes'][f][0]}/{v['firmantes'][f][1]}" if f in v.get("firmantes", {}) else "—" for f in firmantes]
            L.append(f"| {desc[e]} | {pc(v['exactitud'])} ({v['aciertos']}/{v['muestras']}) | {pc(v['exactitud_balanceada'])} | "
                     f"{pc(v['aciertos_con_confianza_70'])} | " + (f"{pn[0]}/{pn[1]}" if pn else "—") + " | " + " | ".join(por_f) + " |")
        if nombres[30:]:
            L += ["", f"Palabras nuevas en «{k}» (aciertos/muestras por modelo):", ""]
            for e, v in filas:
                pp = v.get("por_palabra", {})
                L.append(f"- **{desc[e]}**: " + "; ".join(f"{c} {pp[c][0]}/{pp[c][1]}" for c in nombres[30:] if c in pp))
    L += ["", "## Pares difíciles en el conjunto de prueba (a→b de a, b→a de b)", ""]
    for e, m in res["modelos"].items():
        L.append(f"- **{desc[e]}**: " + "; ".join(f"{p}: {d[0]}/{d[1]} y {d[2]}/{d[3]}" for p, d in m["test"]["pares"].items()))
    e = res.get("entorno", {})
    if e:
        L += ["", "## Entorno de ejecución", "",
              f"{e['fecha']} · Python {e['python']} · TensorFlow {e['tensorflow']} · Keras {e['keras']} · MediaPipe {e['mediapipe']} · "
              f"NumPy {e['numpy']} · scikit-learn {e['scikit_learn']} · {', '.join(e['gpu'])} · semilla {e['semilla']} · "
              f"determinista: {'sí' if e['determinista'] else 'no'} · paquete de datos del {e['paquete_creado']}"]
    (C.D_RES / "resumen.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
