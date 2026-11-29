"""
Traspaso de pesos entre TensorFlow 2.10 / Keras 2 (tu equipo y la API) y TF ≥ 2.16 / Keras 3 (Colab).

Los archivos .keras/.h5 completos no son portables entre Keras 2 y 3, pero los pesos sí: se
guardan como una lista ordenada de arreglos (model.get_weights()) en un .npz, y del otro lado
se reconstruye la MISMA arquitectura con el mismo código y se cargan con set_weights().
Se verifican las formas una por una y, si se adjuntan, las predicciones de control.

Orden canónico: por cada capa de primer nivel (mismo orden en ambas versiones), primero sus pesos
entrenables y luego los no entrenables. Es necesario porque model.get_weights() no ordena igual
en Keras 2 y Keras 3 dentro de las capas compuestas (p. ej. las medias móviles de BatchNorm
dentro de un bloque ST-GCN).

    exportar(modelo, "pesos.npz", x_control=X[:200])   # guarda pesos + predicciones de control
    importar(modelo, "pesos.npz")                       # carga y comprueba que predice igual
"""

from pathlib import Path

import numpy as np


def variables(modelo):
    out = []
    for capa in modelo.layers:
        out += list(capa.trainable_weights) + list(capa.non_trainable_weights)
    return out


def _nombre(v):
    return str(getattr(v, "path", None) or v.name)


def exportar(modelo, ruta, x_control=None, extra=None):
    vs = variables(modelo)
    w = [np.asarray(v.numpy()) for v in vs]
    datos = {f"w{i:04d}": a for i, a in enumerate(w)}
    datos["n_pesos"] = np.int64(len(w))
    datos["nombres"] = np.array([_nombre(v) for v in vs])
    if x_control is not None:
        entradas = x_control if isinstance(x_control, (list, tuple)) else [x_control]
        for i, e in enumerate(entradas):
            datos[f"control_x{i}"] = np.asarray(e)
        datos["n_control"] = np.int64(len(entradas))
        datos["control_p"] = modelo.predict(list(entradas) if len(entradas) > 1 else entradas[0], verbose=0)
    for k, v in (extra or {}).items():
        datos[f"extra_{k}"] = np.asarray(v)
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta, **datos)
    return len(w)


def importar(modelo, ruta, tolerancia=1e-4):
    d = np.load(ruta, allow_pickle=False)
    w = [d[f"w{i:04d}"] for i in range(int(d["n_pesos"]))]
    destino = variables(modelo)
    if len(w) != len(destino):
        raise ValueError(f"Número de pesos distinto: archivo {len(w)}, modelo {len(destino)}")
    for i, (a, v) in enumerate(zip(w, destino)):
        if tuple(a.shape) != tuple(v.shape):
            raise ValueError(f"Forma distinta en el peso {i} ({d['nombres'][i]} → {_nombre(v)}): archivo {a.shape}, modelo {tuple(v.shape)}")
    for a, v in zip(w, destino):
        v.assign(a)
    # Capas con estado precalculado (Normalization guarda media y varianza ya transformadas):
    # sin esto seguirían usando los valores anteriores aunque las variables cambiaran.
    for capa in modelo.layers:
        if hasattr(capa, "finalize_state"):
            try:
                capa.finalize_state()
            except Exception:  # noqa: BLE001 — capas sin estado que finalizar
                pass
    informe = {"pesos": len(w)}
    if "control_p" in d.files:
        entradas = [d[f"control_x{i}"] for i in range(int(d["n_control"]))]
        p = modelo.predict(entradas if len(entradas) > 1 else entradas[0], verbose=0)
        dif = float(np.abs(p - d["control_p"]).max())
        informe.update(max_diferencia=dif, misma_clase=float((p.argmax(1) == d["control_p"].argmax(1)).mean()),
                       verificado=dif < tolerancia)
        if dif >= tolerancia:
            raise ValueError(f"Las predicciones de control no coinciden (max |Δp| = {dif:.2e})")
    return informe
