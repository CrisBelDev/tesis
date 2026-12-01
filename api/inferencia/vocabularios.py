"""Vocabulario del prototipo SIRSEÑAS (el del modelo instalado)."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from api.config import VOCABULARIO_DEFECTO, VOCABULARIOS


def normalizar_vocabulario(vocabulario: Optional[str]) -> str:
    v = str(vocabulario or "").strip().lower().replace("palabras", "").strip()
    return v if v in VOCABULARIOS else VOCABULARIO_DEFECTO


def datos_vocabulario(vocabulario: Optional[str]) -> Dict[str, Any]:
    return VOCABULARIOS[normalizar_vocabulario(vocabulario)]


@lru_cache(maxsize=None)
def cargar_clases(ruta: Path) -> List[str]:
    datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
    if isinstance(datos, dict):              # ficha.json del modelo o formato antiguo
        return datos.get("clases") or datos.get("nombres_clases") or []
    return datos


def resumen_vocabularios() -> Dict[str, Any]:
    """Descripción pública (para /metadatos): vocabulario y modelos de cada casilla con sus métricas."""
    from api.inferencia.selector_modelo import experimentos_disponibles, oficial
    salida = {}
    for clave, v in VOCABULARIOS.items():
        of = oficial(clave)
        DIRECTORIO_MODELOS = Path(v["directorio"])
        modelos = {}
        for casilla in ("lstm", "st_gcn"):
            exp = of.get(casilla)
            ficha = {}
            if exp and (DIRECTORIO_MODELOS / exp / "ficha.json").exists():
                ficha = json.loads((DIRECTORIO_MODELOS / exp / "ficha.json").read_text(encoding="utf-8"))
            modelos[casilla] = {"experimento": exp, "descripcion": ficha.get("descripcion"),
                                "prueba": ficha.get("prueba") or ficha.get("prueba_ciega"), "persona_nueva": ficha.get("persona_nueva")}
        salida[clave] = {
            "nombre": v["nombre"],
            "estado": v["estado"],
            "exactitud_por_video": {c: (m["prueba"] or {}).get("exactitud_video") for c, m in modelos.items()},
            "videos_prueba": next(((m["prueba"] or {}).get("videos") for m in modelos.values() if m["prueba"]), None),
            "modelos": modelos,
            "experimentos_disponibles": experimentos_disponibles(clave),
            "disponible": {c: m["experimento"] is not None for c, m in modelos.items()},
            "clases": cargar_clases(v["clases"]) if Path(v["clases"]).exists() else [],
        }
    return salida
