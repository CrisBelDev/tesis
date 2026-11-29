"""El entorno instalado es el que fija requisitos_colab.txt (el mismo que usa Colab)."""

import sys
from importlib.metadata import version

from conftest import RAIZ


def fijadas():
    return {l.split("==")[0]: l.split("==")[1] for l in (RAIZ / "requisitos_colab.txt").read_text(encoding="utf-8").split()
            if "==" in l and not l.startswith("#")}


def test_python_312_o_posterior():
    assert sys.version_info >= (3, 12)


def test_versiones_iguales_a_colab():
    distintas = {p: (v, version(p)) for p, v in fijadas().items() if version(p) != v}
    assert not distintas, f"Versiones distintas a requisitos_colab.txt (fijada, instalada): {distintas}"


def test_datos_presentes():
    assert (RAIZ / "datos/referencia/clases.json").exists()
    assert (RAIZ / "datos/mediapipe/hand_landmarker.task").exists()
    assert (RAIZ / "datos/mediapipe/pose_landmarker_full.task").exists()
    assert len(list((RAIZ / "datos/corpus/videos").rglob("*.mp4"))) == 1837
