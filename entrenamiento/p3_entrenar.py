"""
Paso 3 – Entrenamiento reanudable (pensado para la GPU de Colab; también corre en CPU).

    python entrenamiento/p3_entrenar.py                    # los 4 modelos del catálogo
    python entrenamiento/p3_entrenar.py lstm stgcn         # algunos

Igual que la v5: máximo 100 épocas (EPOCAS), selección por val_accuracy con paciencia 25,
ReduceLROnPlateau (×0,5, paciencia 10, mínimo 1e-5), pesos de clase balanceados, semilla 42.
lstm_mejorada y stgcn usan aumento temporal (±20 % de velocidad, ±2 cuadros).
Se guardan solo pesos (TRABAJO/modelos/<nombre>_pesos.npz) y el estado en JSON; BackupAndRestore
permite reanudar la época en curso si Colab se desconecta.
"""

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sirsenas import config as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

from sirsenas import pesos  # noqa: E402
from sirsenas.catalogo import EXPERIMENTOS, construir  # noqa: E402

EPOCAS = int(os.getenv("EPOCAS", "100"))
PACIENCIA = int(os.getenv("PACIENCIA", "25"))


def cargar_entradas(exp, conjunto):
    if EXPERIMENTOS[exp]["tipo"] == "grafo":
        g = np.load(C.TENSORES / f"G_{conjunto}.npy").astype(np.float32)
        mg = np.load(C.TENSORES / f"MG_{conjunto}.npy").astype(np.float32)[..., None]
        return [g, mg]
    x = np.load(C.TENSORES / f"X_{conjunto}.npy", mmap_mode="r")[..., :EXPERIMENTOS[exp]["dim"]]
    return np.ascontiguousarray(x)


class Lotes(tf.keras.utils.Sequence):
    """Lotes barajados en cada época; con aumento, cada ventana se estira o comprime en el tiempo."""

    def __init__(self, X, Y, lote, aumento, semilla=C.SEMILLA):
        super().__init__()
        self.lista = isinstance(X, (list, tuple))
        self.X = list(X) if self.lista else [X]
        self.Y, self.lote, self.aumento = Y, lote, aumento
        self.rng = np.random.default_rng(semilla)
        self.orden = self.rng.permutation(len(Y))

    def __len__(self):
        return int(np.ceil(len(self.Y) / self.lote))

    def __getitem__(self, i):
        sel = np.sort(self.orden[i * self.lote:(i + 1) * self.lote])
        xs = [a[sel].copy() for a in self.X]
        if self.aumento:
            base = np.arange(C.T) - (C.T - 1) / 2
            for j in range(len(sel)):
                if self.rng.random() < 0.6:
                    f = self.rng.uniform(0.8, 1.2)
                    idx = np.clip(np.round(base * f + (C.T - 1) / 2 + self.rng.uniform(-2, 2)), 0, C.T - 1).astype(int)
                    for a in xs:
                        a[j] = a[j][idx]
        return (tuple(xs) if self.lista else xs[0]), self.Y[sel]

    def on_epoch_end(self):
        self.orden = self.rng.permutation(len(self.Y))


def huella_datos(nombres) -> str:
    """Identifica las palabras y los datos de entrenamiento y validación: si cambian (p. ej. se
    agregan palabras o muestras), los modelos ya entrenados no sirven y se entrena desde cero."""
    h = hashlib.sha256(json.dumps(list(nombres), ensure_ascii=False).encode("utf-8"))
    for c in ("train", "validation"):
        h.update(np.load(C.TENSORES / f"y_{c}.npy").astype(np.int64).tobytes())
    return h.hexdigest()[:16]


class PuntoControl(tf.keras.callbacks.Callback):
    def __init__(self, nombre, log, huella):
        super().__init__()
        self.nombre, self.log, self.huella = nombre, log, huella
        self.ruta_pesos = C.D_ENTRENADOS / f"{nombre}_pesos.npz"
        self.ruta_estado = C.D_ENTRENADOS / f"{nombre}_estado.json"

    def on_train_begin(self, logs=None):
        self.estado = C.leer_json(self.ruta_estado, {"mejor_val_accuracy": -1.0, "mejor_epoca": 0, "terminado": False})
        self.estado["huella"] = self.huella

    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        ep, va = epoch + 1, float(logs.get("val_accuracy", 0.0))
        mejora = va > self.estado["mejor_val_accuracy"]
        if mejora:
            pesos.exportar(self.model, self.ruta_pesos)
            self.estado.update(mejor_val_accuracy=va, mejor_epoca=ep)
        self.estado["ultima_epoca"] = ep
        C.guardar_json(self.estado, self.ruta_estado)
        self.log.info("[%s] época %d: acc=%.4f val_acc=%.4f loss=%.4f val_loss=%.4f lr=%.1e %s(%.0f s)", self.nombre, ep,
                      logs.get("accuracy", 0), va, logs.get("loss", 0), logs.get("val_loss", 0),
                      float(np.asarray(self.model.optimizer.learning_rate)), "* mejor * " if mejora else "", time.time() - self.t0)
        if ep - self.estado["mejor_epoca"] >= PACIENCIA:
            self.log.info("[%s] parada temprana: %d épocas sin mejorar desde la %d", self.nombre, PACIENCIA, self.estado["mejor_epoca"])
            self.model.stop_training = True

    def on_train_end(self, logs=None):
        self.estado["terminado"] = True
        C.guardar_json(self.estado, self.ruta_estado)


def entrenar(exp):
    cfg = EXPERIMENTOS[exp]
    log = C.registro(f"p3_entrenar_{exp}")
    C.fijar_semillas()
    nombres = C.clases()
    nc = len(nombres)
    huella = huella_datos(nombres)
    estado = C.leer_json(C.D_ENTRENADOS / f"{exp}_estado.json", {})
    if estado and estado.get("huella") != huella:
        # Otras palabras u otros datos: lo entrenado antes (incluido un entrenamiento a medias) no sirve
        log.info("[%s] cambiaron las palabras o los datos (%d palabras): se entrena desde cero", exp, nc)
        for f in (f"{exp}_estado.json", f"{exp}_pesos.npz"):
            (C.D_ENTRENADOS / f).unlink(missing_ok=True)
        (C.D_LOG / f"{exp}_epocas.csv").unlink(missing_ok=True)
        shutil.rmtree(C.D_ENTRENADOS / f"respaldo_{exp}", ignore_errors=True)
        estado = {}
    if estado.get("terminado") and (C.D_ENTRENADOS / f"{exp}_pesos.npz").exists():
        log.info("[%s] ya entrenado con estos datos (mejor época %s); se omite", exp, estado.get("mejor_epoca"))
        return
    xtr, xva = cargar_entradas(exp, "train"), cargar_entradas(exp, "validation")
    ytr_i, yva_i = np.load(C.TENSORES / "y_train.npy"), np.load(C.TENSORES / "y_validation.npy")
    ytr, yva = np.eye(nc, dtype=np.float32)[ytr_i], np.eye(nc, dtype=np.float32)[yva_i]
    cl = np.unique(ytr_i)
    pesos_clase = {int(c): float(w) for c, w in zip(cl, compute_class_weight("balanced", classes=cl, y=ytr_i))}
    gpu = bool(tf.config.list_physical_devices("GPU"))
    forma = [a.shape for a in xtr] if isinstance(xtr, list) else xtr.shape
    log.info("[%s] TF %s | %s | train %s | val %d | clases %d | GPU %s", exp, tf.__version__, cfg["descripcion"], forma, len(yva), nc, gpu)
    modelo = construir(exp, nc, xtr if cfg.get("arq") == "mejorada" else None)
    log.info("[%s] parámetros: %d", exp, modelo.count_params())
    callbacks = [
        tf.keras.callbacks.BackupAndRestore(str(C.D_ENTRENADOS / f"respaldo_{exp}")),
        PuntoControl(exp, log, huella),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-5),
        tf.keras.callbacks.CSVLogger(str(C.D_LOG / f"{exp}_epocas.csv"), append=True),
    ]
    reloj = C.Cronometro()
    val = (tuple(xva), yva) if isinstance(xva, list) else (xva, yva)
    modelo.fit(Lotes(xtr, ytr, cfg["lote"], cfg["aumento"]), validation_data=val, epochs=EPOCAS,
               class_weight=pesos_clase, callbacks=callbacks, verbose=0)
    pesos.importar(modelo, C.D_ENTRENADOS / f"{exp}_pesos.npz")      # pesos de la mejor época
    control = [a[:200] for a in xva] if isinstance(xva, list) else xva[:200]
    pesos.exportar(modelo, C.D_ENTRENADOS / f"{exp}_pesos.npz", control,
                   extra={"tf": tf.__version__, "experimento": exp, "clases": np.array(nombres)})
    estado = C.leer_json(C.D_ENTRENADOS / f"{exp}_estado.json", {})
    estado.update(duracion=str(reloj), parametros=int(modelo.count_params()), tf=tf.__version__, gpu=gpu)
    try:
        estado["historial"] = pd.read_csv(C.D_LOG / f"{exp}_epocas.csv").drop_duplicates("epoch", keep="last").to_dict(orient="list")
    except Exception:  # noqa: BLE001
        pass
    C.guardar_json(estado, C.D_RES / f"entrenamiento_{exp}.json")
    log.info("[%s] terminado: mejor val_accuracy %.4f en la época %s (%s)", exp,
             estado.get("mejor_val_accuracy", 0), estado.get("mejor_epoca"), reloj)
    tf.keras.backend.clear_session()


if __name__ == "__main__":
    for e in sys.argv[1:] or list(EXPERIMENTOS):
        if e not in EXPERIMENTOS:
            sys.exit(f"Modelo desconocido: {e}. Opciones: {', '.join(EXPERIMENTOS)}")
        entrenar(e)
