"""
Arquitecturas del experimento v5, escritas para funcionar IGUAL en TensorFlow 2.10 / Keras 2
(tu equipo y la API) y en TensorFlow 2.21 / Keras 3 (Colab). Reglas que lo permiten:
  * solo capas estándar o capas propias sencillas (sin Lambda, sin argumentos «mask=» en capas
    propias: Keras 3 los trata de forma especial); la máscara de la ST-GCN entra como tensor;
  * los pesos se pasan de una versión a otra con pesos.py (orden canónico + control);
  * las capas propias están registradas («sirsenas»): tras «import sirsenas.modelos», un .keras
    guardado con la misma versión de Keras se abre con keras.models.load_model().

LSTM
* original: la LSTM Bidireccional de la tesis sin cambios (BiLSTM 128 → BiLSTM 64 → Dense 128).
* mejorada (5c): Normalization adaptada, proyección Dense + LayerNorm, 3 BiLSTM (128, 128 con
  residual, 64), agrupación por atención temporal + promedio, GaussianNoise, dropout 0,3,
  suavizado de etiquetas 0,1 y recorte de gradiente.

ST-GCN
* stgcn(): mismo bloque que la tesis (GCN con partición espacial K=3 + convolución temporal 9×1 +
  residual) con dos opciones nuevas: canales configurables y salto temporal (stride) por bloque.
  La v5 usa 53 nodos (42 manos + 11 cuerpo), 5 canales y bloques (64, 64/2, 128/2): el salto
  temporal reduce 30 → 15 → 8 cuadros y el cómputo cae unas 4 veces frente a la tesis.
  Con canales (64, 64, 128, 256), sin saltos, 42 nodos y 3 canales reproduce la de la tesis
  y puede cargar sus pesos.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers


# ----------------------------------------------------------------------------- LSTM
def original(T, F, C, lr=1e-3):
    m = tf.keras.Sequential([
        layers.Input(shape=(T, F)),
        layers.Bidirectional(layers.LSTM(128, return_sequences=True)),
        layers.BatchNormalization(), layers.Dropout(0.35),
        layers.Bidirectional(layers.LSTM(64)),
        layers.BatchNormalization(), layers.Dropout(0.35),
        layers.Dense(128, activation="relu"), layers.Dropout(0.25),
        layers.Dense(C, activation="softmax"),
    ], name="LSTM_Bidireccional_tesis")
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="categorical_crossentropy", metrics=["accuracy"])
    return m


@tf.keras.utils.register_keras_serializable(package="sirsenas")
class AtencionTemporal(layers.Layer):
    """Suma ponderada en el tiempo: w_t = softmax(v·tanh(W·h_t))."""

    def __init__(self, unidades=64, **kw):
        super().__init__(**kw)
        self.unidades = unidades
        self.W = layers.Dense(unidades, activation="tanh", name="proyeccion")
        self.v = layers.Dense(1, name="puntaje")

    def build(self, s):
        # Construcción explícita: Keras 3 no ejecuta call() al armar el modelo si existe
        # compute_output_shape, y las subcapas quedarían sin pesos.
        self.W.build(s)
        self.v.build(tuple(s[:-1]) + (self.unidades,))
        super().build(s)

    def call(self, h):
        w = tf.nn.softmax(self.v(self.W(h)), axis=1)
        return tf.reduce_sum(w * h, axis=1)

    def compute_output_shape(self, s):
        return (s[0], s[-1])

    def get_config(self):
        return {**super().get_config(), "unidades": self.unidades}


def mejorada(T, F, C, x_adaptar=None, lr=1e-3):
    """x_adaptar: datos de entrenamiento para calcular media/desviación (None si luego se cargan pesos)."""
    norm = layers.Normalization(axis=-1, name="normalizacion")
    if x_adaptar is not None:
        norm.adapt(np.asarray(x_adaptar).reshape(-1, F))
    else:
        norm.build((None, T, F))
    ent = layers.Input(shape=(T, F))
    x = norm(ent)
    x = layers.GaussianNoise(0.05)(x)
    x = layers.Dense(192)(x)
    x = layers.LayerNormalization()(x)
    x = layers.Activation("gelu")(x)
    x = layers.Dropout(0.2)(x)
    h1 = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    h1 = layers.LayerNormalization()(layers.Dropout(0.3)(h1))
    h2 = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(h1)
    h2 = layers.LayerNormalization()(layers.Add()([h1, layers.Dropout(0.3)(h2)]))
    h3 = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(h2)
    h3 = layers.LayerNormalization()(layers.Dropout(0.3)(h3))
    z = layers.Concatenate()([AtencionTemporal(64)(h3), layers.GlobalAveragePooling1D()(h3)])
    z = layers.Dense(128, activation="gelu")(z)
    z = layers.Dropout(0.3)(z)
    sal = layers.Dense(C, activation="softmax")(z)
    m = tf.keras.Model(ent, sal, name="LSTM_Bidireccional_v5_mejorada")
    m.compile(optimizer=tf.keras.optimizers.Adam(lr, clipnorm=1.0),
              loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1), metrics=["accuracy"])
    return m


# ----------------------------------------------------------------------------- ST-GCN
@tf.keras.utils.register_keras_serializable(package="sirsenas")
class ConvGrafo(layers.Layer):
    """Convolución espacial de grafo con partición K=3 e importancia de aristas aprendible."""

    def __init__(self, canales_salida, matrices_adyacencia, **kw):
        super().__init__(**kw)
        self.canales_salida = int(canales_salida)
        self.A = np.asarray(matrices_adyacencia, np.float32)
        self.K, self.V = int(self.A.shape[0]), int(self.A.shape[1])

    def build(self, input_shape):
        c_in = int(input_shape[-1])
        self.kernel = self.add_weight(name="kernel", shape=(self.K, c_in, self.canales_salida), initializer="glorot_uniform")
        self.edge_importance = self.add_weight(name="edge_importance", shape=(self.K, self.V, self.V), initializer="ones")
        super().build(input_shape)

    def call(self, x):
        a = tf.constant(self.A) * self.edge_importance
        h = tf.einsum("btvc,kcd->kbtvd", x, self.kernel)
        return tf.reduce_sum(tf.einsum("kvu,kbtuc->kbtvc", a, h), axis=0)

    def compute_output_shape(self, s):
        return tuple(s[:-1]) + (self.canales_salida,)

    def get_config(self):
        return {**super().get_config(), "canales_salida": self.canales_salida, "matrices_adyacencia": self.A.tolist()}


@tf.keras.utils.register_keras_serializable(package="sirsenas")
class BloqueSTGCN(layers.Layer):
    """GCN → BN → ReLU → conv. temporal (kt×1, salto s) → BN → Dropout, + residual; entradas [x, máscara].
    Mismas subcapas y en el mismo orden que el bloque de la tesis (para poder cargar sus pesos)."""

    def __init__(self, canales_salida, matrices_adyacencia, t_kernel_size=9, dropout_rate=0.25, salto=1, **kw):
        super().__init__(**kw)
        self.canales_salida = int(canales_salida)
        self.matrices_adyacencia = np.asarray(matrices_adyacencia, np.float32)
        self.t_kernel_size, self.dropout_rate, self.salto = int(t_kernel_size), float(dropout_rate), int(salto)

    def build(self, input_shape):
        xs = tuple(input_shape[0])
        c_in = int(xs[-1])
        self.gcn = ConvGrafo(self.canales_salida, self.matrices_adyacencia)
        self.bn_spatial = layers.BatchNormalization()
        self.tcn = layers.Conv2D(self.canales_salida, (self.t_kernel_size, 1), strides=(self.salto, 1), padding="same", use_bias=False)
        self.bn_temporal = layers.BatchNormalization()
        self.dropout = layers.Dropout(self.dropout_rate)
        if c_in != self.canales_salida or self.salto > 1:
            self.residual_conv = layers.Conv2D(self.canales_salida, (1, 1), strides=(self.salto, 1), padding="same", use_bias=False)
            self.residual_bn = layers.BatchNormalization()
        else:
            self.residual_conv = self.residual_bn = None
        self.relu = layers.ReLU()
        # Construcción explícita de las subcapas (necesaria en Keras 3; inocua en Keras 2)
        t2 = None if xs[1] is None else -(-int(xs[1]) // self.salto)
        sal = xs[:3] + (self.canales_salida,)
        self.gcn.build(xs)
        self.bn_spatial.build(sal)
        self.tcn.build(sal)
        self.bn_temporal.build((xs[0], t2, xs[2], self.canales_salida))
        if self.residual_conv is not None:
            self.residual_conv.build(xs)
            self.residual_bn.build((xs[0], t2, xs[2], self.canales_salida))
        super().build(input_shape)

    def call(self, entradas, training=None):
        x, m = entradas
        ms = m[:, ::self.salto] if self.salto > 1 else m
        res = self.residual_bn(self.residual_conv(x), training=training) if self.residual_conv is not None else x
        res = res * ms
        h = self.relu(self.bn_spatial(self.gcn(x), training=training) * m)
        h = self.dropout(self.bn_temporal(self.tcn(h), training=training), training=training) * ms
        return self.relu(h + res) * ms

    def compute_output_shape(self, s):
        xs = s[0]
        t = None if xs[1] is None else -(-int(xs[1]) // self.salto)
        return (xs[0], t, xs[2], self.canales_salida)

    def get_config(self):
        return {**super().get_config(), "canales_salida": self.canales_salida, "matrices_adyacencia": self.matrices_adyacencia.tolist(),
                "t_kernel_size": self.t_kernel_size, "dropout_rate": self.dropout_rate, "salto": self.salto}


@tf.keras.utils.register_keras_serializable(package="sirsenas")
class SubmuestreoMascara(layers.Layer):
    def __init__(self, salto=1, **kw):
        super().__init__(**kw)
        self.salto = int(salto)

    def call(self, m):
        return m[:, ::self.salto] if self.salto > 1 else m

    def compute_output_shape(self, s):
        return (s[0], None if s[1] is None else -(-int(s[1]) // self.salto)) + tuple(s[2:])

    def get_config(self):
        return {**super().get_config(), "salto": self.salto}


@tf.keras.utils.register_keras_serializable(package="sirsenas")
class PromedioEnmascarado(layers.Layer):
    """Promedio global sobre tiempo y nodos, solo de los nodos presentes. Entradas [x, máscara]."""

    def call(self, entradas):
        x, m = entradas
        return tf.reduce_sum(x * m, axis=[1, 2]) / tf.maximum(tf.reduce_sum(m, axis=[1, 2]), 1.0)

    def compute_output_shape(self, s):
        return (s[0][0], s[0][-1])


def stgcn(A, C, T=30, V=53, canales_entrada=5, bloques=((64, 1), (64, 2), (128, 2)), dropout=0.25, lr=1e-3,
          suavizado=0.1, nombre="ST_GCN_v5"):
    x_in = layers.Input(shape=(T, V, canales_entrada), name="entrada_esqueleto")
    m_in = layers.Input(shape=(T, V, 1), name="entrada_mascara")
    x = layers.BatchNormalization(name="bn_entrada")(x_in)
    x = layers.Multiply(name="mask_entrada")([x, m_in])
    m = m_in
    for i, (c, s) in enumerate(bloques, start=1):
        x = BloqueSTGCN(c, A, 9, dropout, s, name=f"bloque_stgcn_{i}_{c}ch")([x, m])
        if s > 1:
            m = SubmuestreoMascara(s, name=f"mascara_{i}")(m)
    x = PromedioEnmascarado(name="masked_gap")([x, m])
    x = layers.Dropout(0.35, name="dropout_clasif_1")(x)
    x = layers.Dense(128, activation="relu", name="dense_128")(x)
    x = layers.Dropout(0.25, name="dropout_clasif_2")(x)
    sal = layers.Dense(C, activation="softmax", name="salida_softmax")(x)
    mod = tf.keras.Model([x_in, m_in], sal, name=nombre)
    perdida = tf.keras.losses.CategoricalCrossentropy(label_smoothing=suavizado) if suavizado else "categorical_crossentropy"
    mod.compile(optimizer=tf.keras.optimizers.Adam(lr, clipnorm=1.0), loss=perdida, metrics=["accuracy"])
    return mod


def stgcn_tesis(A42, C=30):
    """La ST-GCN de la tesis (42 nodos, 3 canales, 64-64-128-256, sin saltos), para cargar sus pesos."""
    return stgcn(A42, C, 30, 42, 3, ((64, 1), (64, 1), (128, 1), (256, 1)), 0.25, suavizado=0, nombre="ST_GCN_LSB_V3")


OBJETOS = {"AtencionTemporal": AtencionTemporal, "ConvGrafo": ConvGrafo, "BloqueSTGCN": BloqueSTGCN,
           "SubmuestreoMascara": SubmuestreoMascara, "PromedioEnmascarado": PromedioEnmascarado}
