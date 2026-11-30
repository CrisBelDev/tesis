"""
Catálogo de modelos de SIRSEÑAS: arquitecturas, entradas y carga de un modelo entrenado.

El mismo código construye el modelo al entrenar (Colab, TF 2.21 / Keras 3), al evaluar y en el
prototipo local. Un modelo entrenado viaja como una carpeta:
    <nombre>/pesos.npz    pesos en orden canónico + predicciones de control (sirsenas.pesos)
    <nombre>/ficha.json   experimento, clases y métricas
y se carga reconstruyendo la arquitectura y verificando que reproduce las predicciones de control,
así no depende de la versión de Keras con que se guardó.
"""

import json
from pathlib import Path

import numpy as np

from sirsenas import config as C
from sirsenas.caracteristicas import CANALES_GRAFO, V_GRAFO, caracteristicas_v5, grafo_v5

EXPERIMENTOS = {
    # LSTM Bidireccional de la tesis, solo manos (126): referencia para medir lo que aporta el cuerpo
    "lstm_manos": {"tipo": "lstm", "dim": 126, "arq": "original", "lote": 16, "aumento": False,
                   "descripcion": "LSTM Bidireccional, solo manos"},
    # LSTM de la tesis con manos + rostro y hombros (173): la 5b de la v5 (84,44 % en el conjunto de prueba)
    "lstm": {"tipo": "lstm", "dim": 173, "arq": "original", "lote": 16, "aumento": False,
             "descripcion": "LSTM Bidireccional, manos + rostro y hombros"},
    # LSTM mejorada: 3 capas, atención, normalización y aumento temporal
    "lstm_mejorada": {"tipo": "lstm", "dim": 173, "arq": "mejorada", "lote": 32, "aumento": True,
                      "descripcion": "LSTM mejorada (3 capas + atención), manos + rostro y hombros"},
    # ST-GCN de 53 nodos (42 de manos + 11 del cuerpo), 5 canales
    "stgcn": {"tipo": "grafo", "lote": 64, "aumento": True,
              "descripcion": "ST-GCN, grafo de 53 nodos (manos + rostro y hombros)"},
}
DIM_GRAFO = V_GRAFO * CANALES_GRAFO + V_GRAFO     # nodos aplanados + máscara, por cuadro


def construir(exp, nc, x_adaptar=None):
    from sirsenas import modelos
    cfg = EXPERIMENTOS[exp]
    if cfg["tipo"] == "grafo":
        from sirsenas.grafo import A53
        return modelos.stgcn(A53, nc)
    if cfg["arq"] == "original":
        return modelos.original(C.T, cfg["dim"], nc)
    return modelos.mejorada(C.T, cfg["dim"], nc, x_adaptar)


def caracteristicas_por_cuadro(exp, X, H, M, P, aspecto) -> np.ndarray:
    """(T, D) por cuadro: D = 126 o 173 (LSTM) o 53·5 + 53 (grafo aplanado + máscara)."""
    if EXPERIMENTOS[exp]["tipo"] == "grafo":
        G, MG = grafo_v5(X, H, M, P, aspecto)
        return np.concatenate([G.reshape(len(G), -1), MG], axis=1).astype(np.float32)
    return caracteristicas_v5(X, H, M, P, aspecto)[:, :EXPERIMENTOS[exp]["dim"]]


def a_entradas(exp, ventanas: np.ndarray):
    """Ventanas (W, 30, D) de caracteristicas_por_cuadro → entradas del modelo."""
    if EXPERIMENTOS[exp]["tipo"] == "grafo":
        W = len(ventanas)
        g = ventanas[..., :V_GRAFO * CANALES_GRAFO].reshape(W, C.T, V_GRAFO, CANALES_GRAFO)
        return [g.astype(np.float32), ventanas[..., V_GRAFO * CANALES_GRAFO:, None].astype(np.float32)]
    return np.asarray(ventanas, np.float32)


def tiene_modelo(carpeta: Path) -> bool:
    """La carpeta trae un modelo utilizable: ficha.json y pesos.npz o modelo.keras."""
    carpeta = Path(carpeta)
    return (carpeta / "ficha.json").exists() and ((carpeta / "pesos.npz").exists() or (carpeta / "modelo.keras").exists())


class ModeloEntrenado:
    """Un modelo exportado (carpeta con ficha.json y pesos.npz o modelo.keras), listo para predecir.

    Se prefiere pesos.npz: reconstruye la arquitectura y verifica las predicciones de control. Si
    solo está modelo.keras (formato estándar de Keras), se abre con keras.models.load_model.
    """

    def __init__(self, carpeta: Path):
        import tensorflow as tf
        from sirsenas import pesos
        self.carpeta = Path(carpeta)
        self.ficha = json.loads((self.carpeta / "ficha.json").read_text(encoding="utf-8"))
        self.experimento = self.ficha["experimento"]
        self.clases = self.ficha["clases"]
        self.tipo = EXPERIMENTOS[self.experimento]["tipo"]
        if (self.carpeta / "pesos.npz").exists():
            self.formato = "pesos.npz"
            self.modelo = construir(self.experimento, len(self.clases))
            self.verificacion = pesos.importar(self.modelo, self.carpeta / "pesos.npz")
        else:
            import keras
            from sirsenas import modelos  # noqa: F401  (registra las capas propias)
            self.formato = "modelo.keras"
            self.modelo = keras.models.load_model(self.carpeta / "modelo.keras")
            self.verificacion = {"formato": "modelo.keras", "verificado": None}
        if self.tipo == "grafo":
            firma = [tf.TensorSpec([None, C.T, V_GRAFO, CANALES_GRAFO], tf.float32), tf.TensorSpec([None, C.T, V_GRAFO, 1], tf.float32)]
            self._llamar = tf.function(lambda g, m: self.modelo([g, m], training=False), input_signature=firma)
        else:
            firma = [tf.TensorSpec([None, C.T, EXPERIMENTOS[self.experimento]["dim"]], tf.float32)]
            self._llamar = tf.function(lambda x: self.modelo(x, training=False), input_signature=firma)

    def caracteristicas(self, X, H, M, P, aspecto):
        return caracteristicas_por_cuadro(self.experimento, X, H, M, P, aspecto)

    def predecir(self, ventanas: np.ndarray, lote: int = 256) -> np.ndarray:
        """Probabilidades (W, C) para ventanas (W, 30, D)."""
        if len(ventanas) == 0:
            return np.zeros((0, len(self.clases)), np.float32)
        salida = []
        for i in range(0, len(ventanas), lote):
            e = a_entradas(self.experimento, ventanas[i:i + lote])
            salida.append((self._llamar(*e) if isinstance(e, list) else self._llamar(e)).numpy())
        return np.concatenate(salida)


def exportar_keras(carpeta: Path, tolerancia: float = 1e-5) -> dict:
    """Guarda <carpeta>/modelo.keras (formato estándar de Keras) a partir de pesos.npz y comprueba
    que, al volver a abrirlo con keras.models.load_model, da las mismas predicciones de control.

    Para abrirlo en otro programa (misma versión de Keras):
        import keras, sirsenas.modelos            # registra las capas propias
        modelo = keras.models.load_model("modelo.keras")
    """
    import keras
    from sirsenas import modelos  # noqa: F401  (registra las capas propias)
    carpeta = Path(carpeta)
    m = ModeloEntrenado(carpeta)
    ruta = carpeta / "modelo.keras"
    # se guarda sin compilar (sin optimizador): es un modelo para usar, no para seguir entrenando
    limpio = keras.Model(m.modelo.inputs, m.modelo.outputs, name=m.experimento)   # mismas capas, sin compilar
    limpio.save(ruta)
    abierto = keras.models.load_model(ruta)
    d = np.load(carpeta / "pesos.npz", allow_pickle=False)
    entradas = [d[f"control_x{i}"] for i in range(int(d["n_control"]))]
    x = entradas if len(entradas) > 1 else entradas[0]
    dif = float(np.abs(abierto.predict(x, verbose=0) - d["control_p"]).max())
    if dif >= tolerancia:
        ruta.unlink()
        raise ValueError(f"{carpeta.name}: el .keras no reproduce las predicciones de control (max |Δp| = {dif:.2e})")
    return {"archivo": ruta.name, "mb": round(ruta.stat().st_size / 1e6, 1), "max_diferencia": dif, "verificado": True}
