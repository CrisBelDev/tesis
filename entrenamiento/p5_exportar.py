"""
Paso 5 – Empaqueta los modelos entrenados para el prototipo local: TRABAJO/modelos_sirsenas.zip

    python entrenamiento/p5_exportar.py

Contenido (se descomprime en simulacion3/modelos/):
  <experimento>/pesos.npz     pesos + predicciones de control (se verifican al cargar; lo usa el prototipo)
  <experimento>/modelo.keras  el mismo modelo en formato estándar de Keras (keras.models.load_model,
                              tras «import sirsenas.modelos»); verificado contra las predicciones de control
  <experimento>/ficha.json    descripción, clases, métricas del conjunto de prueba, en vivo y persona nueva
  oficial.json                qué modelo usa el prototipo en cada casilla:
                                "lstm"   → la mejor LSTM con cuerpo según VALIDACIÓN (no la prueba)
                                "st_gcn" → la ST-GCN
  informe/                    resumen.md, resumen.json, matrices de confusión y registros
"""

import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sirsenas import config as C  # noqa: E402
from sirsenas.catalogo import EXPERIMENTOS, exportar_keras  # noqa: E402


def main():
    log = C.registro("p5_exportar")
    salida = C.TRABAJO / "exportar"
    shutil.rmtree(salida, ignore_errors=True)
    salida.mkdir(parents=True)
    resumen = C.leer_json(C.D_RES / "resumen.json", {"modelos": {}})
    nombres = C.clases()
    hechos = {}
    for exp, cfg in EXPERIMENTOS.items():
        pes = C.D_ENTRENADOS / f"{exp}_pesos.npz"
        if not pes.exists():
            continue
        ent = C.leer_json(C.D_RES / f"entrenamiento_{exp}.json", {})
        d = salida / exp
        d.mkdir()
        shutil.copy2(pes, d / "pesos.npz")
        ev = resumen["modelos"].get(exp, {})
        C.guardar_json({"experimento": exp, "descripcion": cfg["descripcion"], "tipo": cfg["tipo"], "clases": nombres,
                        "entrenamiento": {k: ent.get(k) for k in ("mejor_epoca", "mejor_val_accuracy", "parametros", "duracion", "tf", "gpu")},
                        "prueba": {k: ev.get("test", {}).get(k) for k in ("exactitud_video", "aciertos", "videos", "f1_macro_video", "p_binomial_80")},
                        "en_vivo": {k: ev.get("en_vivo", {}).get(k) for k in ("exactitud", "aciertos", "muestras")},
                        "persona_nueva": {k: ev.get("persona_nueva", {}).get(k) for k in ("exactitud", "aciertos", "muestras")},
                        "exportado": datetime.now().isoformat(timespec="seconds")}, d / "ficha.json")
        hechos[exp] = ent.get("mejor_val_accuracy") or 0.0
        log.info("%s: .keras %s", exp, exportar_keras(d))
    lstm = max((e for e in ("lstm", "lstm_mejorada") if e in hechos), key=lambda e: hechos[e], default=None)
    oficial = {"lstm": lstm, "st_gcn": "stgcn" if "stgcn" in hechos else None,
               "criterio": "mejor val_accuracy (validación), nunca el conjunto de prueba", "val_accuracy": hechos}
    C.guardar_json(oficial, salida / "oficial.json")
    inf = salida / "informe"
    inf.mkdir()
    for patron in ("resumen.md", "resumen.json", "matriz_test_*.png", "predicciones_camara.csv", "entrenamiento_*.json", "p1_extraer.json", "p2_tensores.json"):
        for f in C.D_RES.glob(patron):
            shutil.copy2(f, inf / f.name)
    zp = C.TRABAJO / "modelos_sirsenas.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(salida.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(salida))
    log.info("Modelos exportados: %s | oficial: lstm=%s, st_gcn=%s | %s (%.1f MB)", list(hechos), lstm, oficial["st_gcn"], zp, zp.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
