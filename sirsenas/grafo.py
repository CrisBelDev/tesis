"""
Grafo de 53 nodos de la ST-GCN v5: las dos manos (42, igual que la tesis) + 11 puntos del cuerpo.

Aristas: las 21 de cada mano (HAND_CONNECTIONS de MediaPipe); en el cuerpo nariz–ojos–orejas,
nariz–comisuras, comisura–comisura, nariz–hombros (cuello aproximado), hombro–hombro y
hombro–codo; y codo–muñeca. MediaPipe Hands etiqueta las manos como si la imagen estuviera
espejada: la mano de la posición 0 de X («izquierda») está junto al codo DERECHO de la persona
en el 98 % de los videos del corpus revisados, así que se une la muñeca 0 con el codo derecho y
la muñeca 21 con el izquierdo.

Partición espacial K = 3 (Yan et al., 2018), con la nariz como raíz: identidad (y vecinos a la
misma distancia), centrípetos (más cerca de la raíz) y centrífugos (más lejos); cada matriz se
normaliza por filas, Â_k = D_k⁻¹ A_k, como en la tesis.
"""

from collections import deque

import numpy as np

MANO = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
NARIZ, OJO_I, OJO_D, OREJA_I, OREJA_D, BOCA_I, BOCA_D, HOMBRO_I, HOMBRO_D, CODO_I, CODO_D = range(42, 53)
CUERPO = [(NARIZ, OJO_I), (OJO_I, OREJA_I), (NARIZ, OJO_D), (OJO_D, OREJA_D), (BOCA_I, BOCA_D), (NARIZ, BOCA_I),
          (NARIZ, BOCA_D), (NARIZ, HOMBRO_I), (NARIZ, HOMBRO_D), (HOMBRO_I, HOMBRO_D), (HOMBRO_I, CODO_I), (HOMBRO_D, CODO_D)]
UNIONES = [(CODO_D, 0), (CODO_I, 21)]
ARISTAS = MANO + [(a + 21, b + 21) for a, b in MANO] + CUERPO + UNIONES
V = 53


def construir(raiz=NARIZ):
    ady = [[] for _ in range(V)]
    for a, b in ARISTAS:
        ady[a].append(b); ady[b].append(a)
    dist = np.full(V, -1); dist[raiz] = 0
    cola = deque([raiz])
    while cola:
        u = cola.popleft()
        for w in ady[u]:
            if dist[w] < 0:
                dist[w] = dist[u] + 1; cola.append(w)
    assert (dist >= 0).all(), "grafo no conexo"
    A = np.zeros((3, V, V), np.float32)
    for i in range(V):
        A[0, i, i] = 1.0
        for j in ady[i]:
            A[0 if dist[j] == dist[i] else 1 if dist[j] < dist[i] else 2, i, j] = 1.0
    for k in range(3):
        g = A[k].sum(1, keepdims=True)
        A[k] = np.divide(A[k], g, out=np.zeros_like(A[k]), where=g > 0)
    return A, dist


A53, DISTANCIA_A_RAIZ = construir()
