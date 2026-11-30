r"""
Arma lo que se sube a Colab, en colab\paquete\:
    sirsenas_colab.zip     código (sirsenas/, entrenamiento/) + datos/ (videos del corpus y coordenadas)
    sirsenas_colab.ipynb   el cuaderno (entregable: documenta y reproduce todo el entrenamiento)

    .venv\Scripts\python.exe colab\armar_paquete.py [--solo-cuaderno]

(Ejecuta antes herramientas\preparar_datos.py si cambiaron los datos.)
"""

import csv
import json
import zipfile
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "colab" / "paquete"
CARPETA_DRIVE = "sirsenas"
INCLUIR = ["sirsenas", "entrenamiento", "datos"]
ARCHIVOS_RAIZ = ["requisitos_colab.txt", "LEEME.md"]
REQUISITOS = {l.split("==")[0]: l.split("==")[1] for l in (RAIZ / "requisitos_colab.txt").read_text(encoding="utf-8").split()
              if "==" in l and not l.startswith("#")}
MEDIAPIPE = f"mediapipe=={REQUISITOS['mediapipe']}"

TITULO = "Modelo inteligente para el reconocimiento de palabras de la Lengua de Señas Boliviana LSB"
AUTOR = "Cristian Abel Mamani Mamani"
TUTOR = "Ph.D. Moisés Martín Silva Choque"
TUTOR_MET = "M.Sc. Grover Alex Rodríguez Ramírez"


def celdas(clases):
    md = lambda *t: {"cell_type": "markdown", "metadata": {}, "source": "\n".join(t)}
    py = lambda *t: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": "\n".join(t)}
    return [
        md("# SIRSEÑAS · Entrenamiento reproducible en Google Colab",
           "",
           f"**Tesis de grado:** *{TITULO}*  ",
           f"**Postulante:** {AUTOR}  ",
           f"**Tutor:** {TUTOR} · **Tutor metodológico:** {TUTOR_MET}  ",
           "**Universidad Mayor de San Andrés** · Facultad de Ciencias Puras y Naturales · Carrera de Informática · La Paz, Bolivia, 2026",
           "",
           "---",
           "",
           "Este cuaderno reproduce **de principio a fin** el entrenamiento del reconocedor de palabras de la Lengua de",
           "Señas Boliviana (LSB) del prototipo SIRSEÑAS: parte de los videos, extrae los puntos de las manos y del",
           "cuerpo con MediaPipe, entrena cuatro redes neuronales, las evalúa y entrega los modelos listos para el",
           "prototipo.",
           "",
           "**Relación con el documento de tesis.** El modelo reportado en la tesis es la **LSTM Bidireccional de 30",
           "palabras (solo manos)**, con 81,48 % de exactitud por video en el conjunto de prueba (220 de 270 videos).",
           "Este cuaderno es la continuación de ese trabajo:",
           "",
           f"- amplía el vocabulario a **{len(clases)} palabras**, al sumar " + ", ".join(f"*{c}*" for c in clases[30:]) + " (grabadas con la cámara del prototipo);",
           "- agrega puntos de **rostro y hombros**;",
           "- usa **MediaPipe Tasks**, igual que el navegador del prototipo.",
           "",
           "Sus resultados **complementan, no reemplazan**, los del documento.",
           "",
           "### Contenido",
           "0. Preparación: datos, versiones y GPU",
           "1. Extracción de manos y pose",
           "2. Ventanas de entrenamiento y evaluación",
           "3. Entrenamiento de las LSTM",
           "4. Entrenamiento de la ST-GCN",
           "5. Evaluación e informe",
           "6. Demostración con videos",
           "7. Descarga de los modelos",
           "8. Reproducibilidad, limitaciones y cómo citar"),
        md("## Antes de empezar",
           "",
           "1. **Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU**.",
           "   Si Colab no te da GPU por sus límites de uso, puedes usar CPU cuando los modelos ya están entrenados en",
           "   `trabajo/`: el cuaderno se salta la extracción y el entrenamiento, y evalúa y exporta en CPU.",
           f"2. En Google Drive, crea la carpeta **Mi unidad/{CARPETA_DRIVE}/** y sube `sirsenas_colab.zip`.",
           "3. Ejecuta las celdas en orden.",
           "",
           f"Todo lo importante se guarda en **Mi unidad/{CARPETA_DRIVE}/trabajo**: los puntos extraídos, los modelos y el informe.",
           "Si Colab se desconecta, vuelve a ejecutar desde la primera celda: cada paso **continúa donde quedó**.",
           "",
           "| Paso | Qué hace | Tiempo aprox. (T4) |",
           "|---|---|---|",
           "| 1 | Extrae manos y pose de los 1.837 videos (MediaPipe, CPU) | 2–3 h (solo la primera vez) |",
           "| 2 | Arma las ventanas de 30 cuadros | 2–5 min |",
           "| 3 | Entrena las 3 LSTM | ≈ 55 min |",
           "| 4 | Entrena la ST-GCN | ≈ 35 min |",
           "| 5–7 | Evalúa, prueba con videos y empaqueta | 5 min |"),
        md("## 0. Preparación",
           "",
           "### 0.1 Datos",
           "",
           "| Conjunto | Contenido |",
           "|---|---|",
           "| Corpus | 1.837 videos de 30 palabras, con la **misma partición** de la tesis (entrenamiento / validación / prueba). |",
           "| Cámara | Muestras grabadas con el prototipo. |",
           "",
           "- Las muestras de cámara incluyen las palabras que no están en el corpus: " + ", ".join(f"*{c}*" for c in clases[30:]) + ".",
           "- Algunas personas se reservan **solo para evaluar** (persona nueva): nunca se entrena con sus muestras.",
           "- Se distribuyen **solo como coordenadas** de manos y cuerpo, sin imágenes ni rostros.",
           "",
           "La celda descomprime el paquete en el disco de Colab.",
           "Después comprueba con la huella SHA-256 de cada archivo que la subida llegó completa."),
        py("from google.colab import drive",
           "drive.mount('/content/drive')",
           "import os, sys, zipfile, pathlib, json, hashlib, subprocess",
           f"BASE = pathlib.Path('/content/drive/MyDrive/{CARPETA_DRIVE}')",
           "ZIP = BASE / 'sirsenas_colab.zip'",
           f"assert ZIP.exists(), f'No encuentro {{ZIP}}: sube sirsenas_colab.zip a Mi unidad/{CARPETA_DRIVE}/'",
           "import shutil",
           "LOCAL = pathlib.Path('/content/sirsenas')       # disco local de Colab (rápido)",
           "# Se vuelve a descomprimir si el zip de Drive cambió (por ejemplo, al subir una versión nueva del paquete)",
           "firma = f'{ZIP.stat().st_size}-{int(ZIP.stat().st_mtime)}'",
           "marca = LOCAL / 'listo'",
           "if not marca.exists() or marca.read_text() != firma:",
           "    shutil.rmtree(LOCAL, ignore_errors=True)",
           "    with zipfile.ZipFile(ZIP) as z: z.extractall(LOCAL)",
           "    huellas = json.loads((LOCAL / 'datos' / 'huellas.json').read_text())",
           "    malos = [f for f, h in huellas.items() if hashlib.sha256((LOCAL / 'datos' / f).read_bytes()).hexdigest()[:16] != h]",
           "    assert not malos, f'Archivos dañados en la subida: {malos[:5]}'",
           "    shutil.rmtree('/content/tensores', ignore_errors=True)   # las ventanas se rehacen con el código nuevo",
           "    marca.write_text(firma)",
           "paquete = json.loads((LOCAL / 'paquete.json').read_text())",
           "clases = json.loads((LOCAL / 'datos' / 'referencia' / 'clases.json').read_text(encoding='utf-8'))",
           "print(f\"Paquete del {paquete['creado']} | {paquete['videos_corpus']} videos | {paquete['muestras_camara']} muestras de cámara | integridad OK\")",
           "print(f'{len(clases)} palabras:', ', '.join(clases))"),
        md("### 0.2 Versiones fijas y GPU",
           "",
           "Se instalan las mismas versiones con las que se desarrolló el proyecto (`requisitos_colab.txt`):",
           f"TensorFlow {REQUISITOS['tensorflow']}, Keras {REQUISITOS['keras']}, MediaPipe {REQUISITOS['mediapipe']}, "
           f"NumPy {REQUISITOS['numpy']}, pandas {REQUISITOS['pandas']} y scikit-learn {REQUISITOS['scikit-learn']}. "
           "Requieren Python 3.12 o posterior, que es el que trae Colab.",
           "Así el cuaderno da los mismos resultados aunque Colab actualice sus paquetes.",
           "",
           "Cada paso corre en un proceso aparte. Las versiones se comprueban en ese mismo proceso.",
           "",
           "`DETERMINISTA = True` hace que dos corridas den exactamente el mismo modelo, pero entrena más lento.",
           "Con `False`, la exactitud puede variar alrededor de ±1 punto entre corridas por el paralelismo de la GPU."),
        py("DETERMINISTA = False",
           "",
           "assert sys.version_info >= (3, 12), f'Este cuaderno necesita Python 3.12 o posterior (Colab trae {sys.version.split()[0]})'",
           "!pip install -q -r /content/sirsenas/requisitos_colab.txt",
           "TRABAJO = BASE / 'trabajo'; TRABAJO.mkdir(exist_ok=True)",
           "env = dict(os.environ, SIRSENAS_DATOS=str(LOCAL / 'datos'), SIRSENAS_TRABAJO=str(TRABAJO),",
           "           SIRSENAS_TENSORES='/content/tensores', SIRSENAS_DETERMINISTA='1' if DETERMINISTA else '0',",
           "           TF_CPP_MIN_LOG_LEVEL='2', GLOG_minloglevel='2', PYTHONUNBUFFERED='1')",
           "",
           "import re",
           "RUIDO = re.compile(r'^([IWE]\\d{4} |INFO: |WARNING: |WARNING:tensorflow:|WARNING:absl:)')   # mensajes internos de MediaPipe/TF",
           "",
           "def ejecutar(script, *args, todo=False):",
           "    \"\"\"Ejecuta un paso de entrenamiento/ en un proceso aparte y muestra su avance.\"\"\"",
           "    p = subprocess.Popen([sys.executable, str(LOCAL / 'entrenamiento' / script), *args], env=env, cwd=str(LOCAL),",
           "                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')",
           "    for linea in p.stdout:",
           "        if (todo and not RUIDO.match(linea)) or any(k in linea for k in ('[INFO]', '[WARNING]', 'Error', 'Traceback')):",
           "            print(linea, end='')",
           "    assert p.wait() == 0, f'falló {script} (ver mensajes arriba)'",
           "",
           "COMPROBAR = '''",
           "import sys, tensorflow as tf, keras, mediapipe as mp, numpy as np",
           "print('Python', sys.version.split()[0], '| TensorFlow', tf.__version__, '| Keras', keras.__version__,",
           "      '| MediaPipe', mp.__version__, '| NumPy', np.__version__)",
           "gpu = tf.config.list_physical_devices('GPU'); print('GPU:', gpu)",
           f"sys.exit(4 if (tf.__version__, keras.__version__) != ('{REQUISITOS['tensorflow']}', '{REQUISITOS['keras']}') else 0 if gpu else 3)",
           "'''",
           "r = subprocess.run([sys.executable, '-c', COMPROBAR], env=env, capture_output=True, text=True)",
           "print(r.stdout or r.stderr[-2000:])",
           "assert r.returncode != 4, 'No quedaron instaladas las versiones fijas: Entorno de ejecución → Reiniciar sesión y vuelve a ejecutar'",
           "if r.returncode == 3:",
           "    print('⚠ Sin GPU. Si los modelos ya están entrenados en trabajo/, los pasos 1–7 se saltan el entrenamiento y',",
           "          'funcionan en CPU. Para ENTRENAR modelos nuevos activa la GPU (Entorno de ejecución → T4 GPU).')",
           "else:",
           "    assert r.returncode == 0, 'No se pudo comprobar el entorno (ver mensajes arriba)'"),
        md("## 1. Extracción de manos y pose",
           "",
           "Cada video se remuestrea a **30 cuadros por segundo** (`sirsenas/deteccion.py`).",
           "En cada cuadro, MediaPipe Tasks detecta:",
           "",
           "- **2 manos** × 21 puntos;",
           "- **11 puntos del cuerpo**: nariz, ojos, orejas, boca y hombros.",
           "",
           "Son los mismos modelos `.task` que usa el navegador del prototipo. Así, el entrenamiento y el uso real ven",
           "los puntos de la misma forma.",
           "",
           "Se guarda un archivo por video en Drive. Si el paso se corta, al volver a ejecutarlo solo procesa los que faltan."),
        py("ejecutar('p1_extraer.py')"),
        md("## 2. Ventanas de entrenamiento y evaluación",
           "",
           "Cada secuencia se corta en **ventanas de 30 cuadros** (1 s). Se descartan las ventanas en las que hay",
           "una mano en menos del 40 % de los cuadros. Por cuadro se calculan:",
           "",
           "- **173 características para las LSTM**: 126 de las manos (normalizadas a la muñeca) y 47 del cuerpo",
           "  (posición de las manos respecto al rostro y los hombros);",
           "- **un grafo de 53 nodos × 5 canales para la ST-GCN**: 42 nodos de las manos y 11 del cuerpo.",
           "",
           "| Conjunto | Origen | Uso |",
           "|---|---|---|",
           "| `train` | Corpus de entrenamiento + muestras de cámara de entrenamiento | Entrenar |",
           "| `validation` | Corpus de validación | Elegir la mejor época y el modelo oficial |",
           "| `test` | Los **mismos 270 videos** de prueba de la tesis | Medir (nunca se usa para decidir nada) |",
           "| `en_vivo` | Muestras de cámara reservadas, de los mismos firmantes | Medir en condiciones de cámara |",
           "| `persona_nueva` | Una persona que no está en el entrenamiento | Medir la generalización |",
           "",
           "Las ventanas viven en el disco local de Colab: se rehacen en cada sesión."),
        py("if not pathlib.Path('/content/tensores/y_train.npy').exists():",
           "    ejecutar('p2_tensores.py')",
           "else:",
           "    print('Ventanas ya listas')"),
        md("## 3. Entrenamiento de las LSTM",
           "",
           "Se entrenan tres variantes. Así se puede **atribuir** cada mejora a su causa:",
           "",
           "| Modelo | Qué es | Para qué |",
           "|---|---|---|",
           "| `lstm_manos` | La LSTM Bidireccional de la tesis, solo manos (126) | **Control.** Mide el efecto de cambiar la extracción, sin otros cambios. |",
           "| `lstm` | La misma arquitectura, con manos + rostro y hombros (173) | Mide lo que aporta el cuerpo. |",
           "| `lstm_mejorada` | 3 BiLSTM + atención + aumento temporal (173) | Mide lo que aporta la arquitectura. |",
           "",
           "Las tres usan:",
           "",
           "- semilla fija (42);",
           "- parada temprana por `val_accuracy`;",
           "- y se quedan con los pesos de la mejor época.",
           "",
           "Si el paso se corta, al volver a ejecutarlo se omiten los modelos ya entrenados **con estos mismos datos**.",
           "Si cambian las palabras o las muestras, cada modelo se entrena de nuevo desde cero."),
        py("ejecutar('p3_entrenar.py', 'lstm_manos', 'lstm', 'lstm_mejorada')"),
        md("## 4. Entrenamiento de la ST-GCN",
           "",
           "Es una red convolucional espaciotemporal de grafos. El grafo tiene 53 nodos:",
           "",
           "- las 21 articulaciones de cada mano, unidas por sus huesos;",
           "- 11 puntos del rostro y los hombros.",
           "",
           "Las muñecas se conectan con los hombros. Cada nodo lleva 5 canales: posición relativa, velocidad y",
           "presencia."),
        py("ejecutar('p3_entrenar.py', 'stgcn')"),
        md("## 5. Evaluación e informe",
           "",
           "**Conjunto de prueba.** Se mide la exactitud por video: el promedio de probabilidades de sus ventanas",
           "(votación suave). Se informan además:",
           "",
           "- el **F1 macro**;",
           "- la prueba **binomial** contra el 80 %;",
           "- la prueba de **McNemar** emparejada contra la LSTM de la tesis, con sus predicciones oficiales por video.",
           "",
           "**En vivo y persona nueva.** Se mide la exactitud por muestra de cámara.",
           "",
           "**Modelo oficial.** El prototipo usa la LSTM con cuerpo que mejor resultado da en **validación**.",
           "El conjunto de prueba no interviene en esa elección (`oficial.json`)."),
        py("ejecutar('p4_evaluar.py')",
           "ejecutar('p5_exportar.py')",
           "from IPython.display import Markdown, Image, display",
           "display(Markdown((TRABAJO / 'resultados' / 'resumen.md').read_text(encoding='utf-8')))",
           "oficial = json.loads((TRABAJO / 'exportar' / 'oficial.json').read_text(encoding='utf-8'))",
           "print(f\"Modelos del prototipo → casilla LSTM: {oficial['lstm']} · casilla ST-GCN: {oficial['st_gcn']} ({oficial['criterio']})\")"),
        md("### Matrices de confusión (conjunto de prueba)"),
        py("for f in sorted((TRABAJO / 'resultados').glob('matriz_test_*.png')):",
           "    print(f.stem.replace('matriz_test_', '')); display(Image(str(f), width=700))"),
        md("## 6. Demostración con videos",
           "",
           "Los modelos exportados reconocen videos por el mismo camino que el prototipo (`sirsenas/demo.py`).",
           "",
           "- Sin argumentos, toma 5 videos al azar del conjunto de prueba.",
           "- Para probar videos propios, súbelos a Drive y pasa su ruta. El video debe mostrar **una seña** y la",
           "  persona debe verse de frente, con las manos visibles.",
           "",
           "```python",
           f"ejecutar('p6_probar.py', '/content/drive/MyDrive/{CARPETA_DRIVE}/mi_video.mp4', todo=True)",
           "```"),
        py("ejecutar('p6_probar.py', todo=True)"),
        md("## 7. Descarga de los modelos",
           "",
           "`modelos_sirsenas.zip` contiene:",
           "",
           "- los 4 modelos, cada uno con:",
           "  - `modelo.keras`, el formato estándar de Keras;",
           "  - `pesos.npz`, el que usa el prototipo y que se verifica al cargar;",
           "  - `ficha.json`, con la descripción, las clases y las métricas;",
           "- `oficial.json`;",
           "- el informe completo.",
           "",
           "En tu equipo, instálalo con `.\\importar_modelos.ps1 modelos_sirsenas.zip`:",
           "verifica cada modelo, guarda una copia de los anteriores y lo deja en `simulacion3/modelos/`.",
           "",
           f"Para abrir un `modelo.keras` en otro programa, usa la misma versión de Keras ({REQUISITOS['keras']}):",
           "",
           "```python",
           "import keras, sirsenas.modelos      # registra las capas propias (atención, ST-GCN)",
           "modelo = keras.models.load_model('lstm/modelo.keras')",
           "# entrada: ventanas de 30 cuadros × 173 características (sirsenas.catalogo.caracteristicas_por_cuadro)",
           "```",
           "",
           "Al cargarse, cada modelo comprueba que reproduce sus predicciones de control.",
           f"También queda guardado en **Mi unidad/{CARPETA_DRIVE}/trabajo/**."),
        py("from google.colab import files",
           "files.download(str(TRABAJO / 'modelos_sirsenas.zip'))"),
        md("## 8. Reproducibilidad, limitaciones y cómo citar",
           "",
           "**Reproducibilidad**",
           "",
           "- **Versiones fijas:** las de `requisitos_colab.txt`.",
           "- **Datos:** cada archivo se verifica con su huella SHA-256.",
           "- **Partición:** es la misma de la tesis.",
           "- **Semilla:** fija, 42.",
           "- **Determinismo:** opcional, con `DETERMINISTA`.",
           "- **Entorno:** el informe anota la fecha, las versiones y la GPU usadas.",
           "",
           "**Limitaciones**",
           "",
           "- **En vivo** usa a los mismos firmantes de la retroalimentación, así que su resultado es optimista.",
           "- **Persona nueva** tiene una sola persona y pocas repeticiones por palabra. Es evidencia preliminar de",
           "  generalización, no una medida concluyente.",
           "- El reconocedor trabaja con **palabras aisladas** (una seña por ventana), no con oraciones de la LSB.",
           "",
           "**Código del paquete**",
           "",
           "| Carpeta | Contenido |",
           "|---|---|",
           "| `sirsenas/` | Detección, características, arquitecturas, pesos y demostración |",
           "| `entrenamiento/` | Los pasos `p1` a `p6` |",
           "| `datos/` | Corpus, coordenadas de cámara y referencia de la tesis |",
           "",
           "**Cómo citar**",
           "",
           f"> Mamani Mamani, C. A. (2026). *{TITULO}* [Tesis de licenciatura, Universidad Mayor de San Andrés]. "
           "Carrera de Informática, Facultad de Ciencias Puras y Naturales, La Paz, Bolivia."),
    ]


def main(solo_cuaderno=False):
    """solo_cuaderno=True rehace solo el .ipynb (el zip no cambia: no hace falta volver a subirlo)."""
    SALIDA.mkdir(exist_ok=True)
    videos = sum(1 for _ in open(RAIZ / "datos/corpus/manifiesto.csv", encoding="utf-8")) - 1
    muestras = sum(1 for _ in csv.DictReader(open(RAIZ / "datos/camara/muestras.csv", encoding="utf-8")))
    clases = json.loads((RAIZ / "datos/referencia/clases.json").read_text(encoding="utf-8"))
    info = {"creado": datetime.now().isoformat(timespec="seconds"), "videos_corpus": videos, "muestras_camara": muestras,
            "palabras": len(clases), "mediapipe": MEDIAPIPE}
    zp = SALIDA / "sirsenas_colab.zip"
    n = 0
    with (zipfile.ZipFile(zp, "w") if not solo_cuaderno else _Nada()) as z:
        archivos = [] if solo_cuaderno else [RAIZ / a for a in ARCHIVOS_RAIZ]
        for carpeta in ([] if solo_cuaderno else INCLUIR):
            archivos += sorted((RAIZ / carpeta).rglob("*"))
        for f in archivos:
            if f.is_file() and "__pycache__" not in f.parts:
                # los videos ya están comprimidos: se guardan tal cual (más rápido)
                modo = zipfile.ZIP_STORED if f.suffix.lower() in (".mp4", ".webm", ".mov", ".avi", ".npz", ".task") else zipfile.ZIP_DEFLATED
                z.write(f, f.relative_to(RAIZ).as_posix(), compress_type=modo)
                n += 1
        if not solo_cuaderno:
            z.writestr("paquete.json", json.dumps(info, indent=1, ensure_ascii=False))
    nb = {"cells": celdas(clases), "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "name": "sirsenas_colab.ipynb"},
                                                "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    (SALIDA / "sirsenas_colab.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Listo: {zp} ({zp.stat().st_size / 1e6:.0f} MB, {n} archivos) y {SALIDA / 'sirsenas_colab.ipynb'}")


class _Nada:
    def __enter__(self): return None
    def __exit__(self, *a): return False


if __name__ == "__main__":
    import sys
    main(solo_cuaderno="--solo-cuaderno" in sys.argv)
