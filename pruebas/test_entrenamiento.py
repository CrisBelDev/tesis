"""El entrenamiento local funciona de punta a punta (p1 → p6) con pocos videos y 1 época, en una
carpeta temporal (no toca trabajo/ ni modelos/)."""

import os
import subprocess
import sys

import pytest

from conftest import RAIZ


@pytest.mark.lento
def test_entrenamiento_completo(tmp_path):
    env = dict(os.environ, SIRSENAS_TRABAJO=str(tmp_path / "trabajo"), EPOCAS="1", PYTHONIOENCODING="utf-8",
               TF_CPP_MIN_LOG_LEVEL="3")

    def paso(script, *args):
        r = subprocess.run([sys.executable, str(RAIZ / "entrenamiento" / script), *args], env=env, cwd=str(RAIZ),
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert r.returncode == 0, f"{script} falló:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
        return r.stdout + r.stderr

    paso("p1_extraer.py", "--limite", "30", "--procesos", "3")
    paso("p2_tensores.py")
    paso("p3_entrenar.py", "lstm", "stgcn")
    paso("p4_evaluar.py")
    paso("p5_exportar.py")
    zp = tmp_path / "trabajo" / "modelos_sirsenas.zip"
    assert zp.exists()
    salida = subprocess.run([sys.executable, str(RAIZ / "herramientas/importar_modelos.py"), str(zp), "--destino", str(tmp_path / "modelos")],
                            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert salida.returncode == 0, salida.stdout + salida.stderr
    assert (tmp_path / "modelos" / "lstm" / "modelo.keras").exists()
    assert "Conjunto de prueba" in (tmp_path / "trabajo" / "resultados" / "resumen.md").read_text(encoding="utf-8")
