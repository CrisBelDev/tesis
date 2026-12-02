r"""
Instala en modelos_importados\ los modelos que salen de un entrenamiento (Colab o local): modelos_sirsenas.zip.
No toca modelos_32_tesis\ (modelo de la tesis) ni modelos_35_experimento\; para usar los nuevos en la API,
apunta SIRSENAS_MODELOS a esa carpeta o pásala con --destino.

    .venv\Scripts\python.exe herramientas\importar_modelos.py ruta\a\modelos_sirsenas.zip

Pasos:
1. Descomprime el zip en una carpeta temporal.
2. Comprueba cada modelo: reconstruye la arquitectura, carga pesos.npz y verifica que reproduce sus
   predicciones de control. Si alguno falla, no se instala nada.
3. Vuelve a generar modelo.keras con la versión de Keras de este equipo (y lo verifica).
4. Si el destino ya tiene modelos, los mueve a modelos_respaldo\<fecha>\ y deja los nuevos en el destino.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from sirsenas import config as C  # noqa: E402
from sirsenas.catalogo import EXPERIMENTOS, ModeloEntrenado, exportar_keras  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", type=Path, help="modelos_sirsenas.zip descargado de Colab o generado por entrenar_local.ps1")
    ap.add_argument("--destino", type=Path, default=RAIZ / "modelos_importados")
    a = ap.parse_args()
    if not a.zip.exists():
        sys.exit(f"No existe {a.zip}")

    with tempfile.TemporaryDirectory(prefix="sirsenas_") as tmp:
        nuevo = Path(tmp) / "modelos"
        with zipfile.ZipFile(a.zip) as z:
            for n in z.namelist():                      # nada fuera de la carpeta temporal
                if n.startswith("/") or ".." in Path(n).parts:
                    sys.exit(f"Ruta no válida dentro del zip: {n}")
            z.extractall(nuevo)
        oficial = json.loads((nuevo / "oficial.json").read_text(encoding="utf-8"))
        carpetas = [d for d in sorted(nuevo.iterdir()) if (d / "pesos.npz").exists()]
        if not carpetas:
            sys.exit("El zip no trae modelos (carpetas con pesos.npz)")
        clases = C.clases()
        print(f"Modelos en {a.zip.name}: {[d.name for d in carpetas]}  |  oficial: LSTM={oficial.get('lstm')}, ST-GCN={oficial.get('st_gcn')}")
        for d in carpetas:
            if d.name not in EXPERIMENTOS:
                sys.exit(f"{d.name}: experimento desconocido")
            m = ModeloEntrenado(d)
            if m.clases != clases:
                sys.exit(f"{d.name}: sus clases no coinciden con datos/referencia/clases.json")
            if not m.verificacion.get("verificado"):
                sys.exit(f"{d.name}: no reproduce sus predicciones de control → no se instala nada")
            k = exportar_keras(d)
            prueba = m.ficha.get("prueba") or m.ficha.get("prueba_ciega") or {}
            print(f"  ✔ {d.name:<14} pesos verificados (|Δp| ≤ {m.verificacion['max_diferencia']:.1e}) · modelo.keras {k['mb']} MB · "
                  f"conjunto de prueba {100 * (prueba.get('exactitud_video') or 0):.2f} %")
        for c in ("lstm", "st_gcn"):
            if oficial.get(c) and not (nuevo / oficial[c] / "pesos.npz").exists():
                sys.exit(f"oficial.json apunta a {oficial[c]}, que no viene en el zip")

        destino = a.destino
        if destino.exists() and any(destino.iterdir()):
            respaldo = RAIZ / "modelos_respaldo" / datetime.now().strftime("%Y%m%d_%H%M%S")
            respaldo.parent.mkdir(exist_ok=True)
            shutil.move(str(destino), str(respaldo))
            print(f"Modelos anteriores guardados en {respaldo}")
        shutil.copytree(nuevo, destino, dirs_exist_ok=True)
        (destino / "origen.json").write_text(json.dumps({"zip": a.zip.name, "importado": datetime.now().isoformat(timespec="seconds")},
                                                       indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Listo: modelos instalados en {destino}. Reinicia el prototipo para usarlos.")


if __name__ == "__main__":
    main()
