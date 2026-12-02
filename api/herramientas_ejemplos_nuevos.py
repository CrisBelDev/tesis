"""
Agrega al diccionario de señas (api/estaticos/ejemplos/) las palabras que no están en el corpus:
gracias y lejos (vocabulario de 32 palabras) y cómo estás, estoy bien y más o menos (35 palabras).
Usa grabaciones del propio autor (código «abel») hechas con la cámara del prototipo, en .webm.
Marca en ejemplos.json a qué vocabularios pertenece cada palabra.

Uso: .venv\\Scripts\\python.exe api\\herramientas_ejemplos_nuevos.py
"""

import csv
import json
import shutil
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
EJ = RAIZ / "api" / "estaticos" / "ejemplos"
CAPT = RAIZ / "capturas"
NUEVAS = [  # (índice, palabra, carpeta de capturas, vocabularios)
    (30, "gracias", "retroalimentacion", ["32", "35"]),
    (31, "lejos", "retroalimentacion", ["32", "35"]),
    (32, "como estas", "palabras_nuevas", ["35"]),
    (33, "estoy bien", "palabras_nuevas", ["35"]),
    (34, "mas o menos", "palabras_nuevas", ["35"]),
]


def filas(carpeta):
    with open(CAPT / carpeta / "manifiesto.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";"))


datos = json.loads((EJ / "ejemplos.json").read_text(encoding="utf-8"))
ejemplos = [e for e in datos["ejemplos"] if e["indice"] < 30]
for e in ejemplos:
    e["vocabularios"] = ["32", "35"]
    e["origen"] = "corpus"
for indice, palabra, carpeta, vocabs in NUEVAS:
    candidatas = [f for f in filas(carpeta) if f["sena_realizada"] == palabra and f["firmante"] == "abel"
                  and (CAPT / carpeta / f["archivo_video"]).exists()]
    candidatas.sort(key=lambda f: float(f["segundos"] or 0))
    elegida = candidatas[len(candidatas) // 2]          # la de duración mediana
    destino = f"{indice:02d}_{palabra.replace(' ', '_')}.webm"
    shutil.copy2(CAPT / carpeta / elegida["archivo_video"], EJ / destino)
    ejemplos.append({"indice": indice, "palabra": palabra, "archivo": destino,
                     "archivo_original": Path(elegida["archivo_video"]).name, "grabacion_local": True,
                     "duracion_segundos": round(float(elegida["segundos"] or 0), 2), "vocabularios": vocabs,
                     "origen": "camara"})
    print(f"{palabra}: {destino} ({len(candidatas)} candidatas)")
datos["ejemplos"] = ejemplos
datos["criterio_nuevas"] = ("Palabras fuera del corpus: grabación del autor con la cámara del prototipo (.webm), "
                            "la de duración mediana entre sus muestras.")
(EJ / "ejemplos.json").write_text(json.dumps(datos, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(len(ejemplos), "ejemplos")
