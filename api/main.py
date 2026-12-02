"""Servidor FastAPI de SIRSEÑAS: reconocimiento de palabras de la LSB con modelos entrenados en Colab."""

import logging
import mimetypes
import os
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional, Tuple

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from api.config import (
    CONFIANZA_MINIMA,
    DIRECTORIO_ESTATICOS,
    DIRECTORIO_VISTAS,
    FORMATOS_VIDEO_PERMITIDOS,
    MODELO_DEFECTO,
    VOCABULARIO_DEFECTO,
    VOCABULARIOS,
    DIRECTORIO_MODELOS,
    RUTA_CLASES,
    RUTA_OFICIAL,
    RUTA_MODELO_MANOS_WEB,
    RUTA_MODELO_POSE_WEB,
    RUTA_PALABRAS_NUEVAS,
    SALTO_VENTANA_VIDEO,
    TAMANO_MAXIMO_VIDEO_MB,
)
from api.inferencia.selector_modelo import (experimentos_disponibles, normalizar_modalidad, obtener_ambos_predictores,
                                            obtener_predictor, oficial, tiene_modelo)
from api.inferencia.vocabularios import normalizar_vocabulario, resumen_vocabularios
from api.servicios.servicio_transcripcion import (
    PeticionCuadro,
    RespuestaCuadro,
    RespuestaTranscripcion,
    predecir_cuadro_sesion,
    reiniciar_sesion_cliente,
    transcribir_video_completo,
)
from api.servicios.tiempo_real import (
    configurar_sesion,
    finalizar_sesion,
    guardar_muestra_camara,
    guardar_palabra_nueva,
    iniciar_sesion,
    procesar_cuadro_camara,
    procesar_landmarks_camara,
)
from api.servicios.retroalimentacion import descartar_muestra, resumen_retroalimentacion
from api.servicios.trabajos import consultar_trabajo, crear_trabajo

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("api_lsb")

# Windows no siempre registra estos tipos; el navegador exige JavaScript para .mjs y wasm para .wasm.
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")


@asynccontextmanager
async def ciclo_vida(app: FastAPI):
    logger.info("Iniciando SIRSEÑAS (modelos en %s)...", DIRECTORIO_MODELOS)
    try:
        p_lstm, p_stgcn = obtener_ambos_predictores(VOCABULARIO_DEFECTO)
        logger.info("Modelos precargados: lstm = %s, st_gcn = %s (%d clases).",
                    p_lstm.experimento, p_stgcn.experimento, len(p_lstm.nombres_clases))
    except Exception as error:
        logger.warning("Carga inicial de modelos diferida: %s", getattr(error, "detail", error))

    # Los demás vocabularios (p. ej. el de 35 palabras) se cargan en segundo plano: así, al elegirlos,
    # la cámara no espera los ~20 s de construir y verificar sus modelos.
    def precargar_resto():
        for v in VOCABULARIOS:
            if v != VOCABULARIO_DEFECTO:
                try:
                    obtener_ambos_predictores(v)
                    logger.info("Vocabulario %s precargado.", v)
                except Exception as error:
                    logger.warning("No se pudo precargar el vocabulario %s: %s", v, getattr(error, "detail", error))
    threading.Thread(target=precargar_resto, name="precarga_vocabularios", daemon=True).start()
    yield
    logger.info("Servicio API detenido.")


app = FastAPI(
    title="API de Reconocimiento de Lengua de Señas Boliviana (LSB)",
    description=(
        "Sistema unificado de reconocimiento de señas dinámicas en video. "
        "Admite las modalidades: 'lstm' (oficial por defecto), 'st_gcn' (grafo espaciotemporal) "
        "y 'comparacion' (evaluación dual independiente sin mezcla de probabilidades)."
    ),
    version="5.0.0 (versión final)",
    lifespan=ciclo_vida,
)

origenes_permitidos = os.getenv("ORIGENES_PERMITIDOS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origenes_permitidos,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if DIRECTORIO_ESTATICOS.exists():
    app.mount("/estaticos", StaticFiles(directory=str(DIRECTORIO_ESTATICOS)), name="estaticos")

@app.get("/", summary="Interfaz web de usuario")
async def inicio():
    """Retorna la página web principal interactiva."""
    archivo_index = DIRECTORIO_VISTAS / "index.html"
    if archivo_index.exists():
        return FileResponse(archivo_index)
    return JSONResponse({
        "mensaje": "API de Lengua de Señas Boliviana en ejecución.",
        "docs": "/docs",
        "salud": "/salud",
    })


@app.get("/salud", summary="Estado y salud del servicio")
async def salud():
    """Verifica la operatividad física de los modelos y archivos de soporte."""
    return {
        "estado": "operativo",
        "modalidad_defecto": MODELO_DEFECTO,
        "modalidades_disponibles": ["lstm", "st_gcn", "comparacion"] + [e for e in experimentos_disponibles() if e not in ("lstm", "stgcn")],
        "lstm_disponible": bool(oficial().get("lstm")) and tiene_modelo(DIRECTORIO_MODELOS / str(oficial().get("lstm"))),
        "st_gcn_disponible": bool(oficial().get("st_gcn")) and tiene_modelo(DIRECTORIO_MODELOS / str(oficial().get("st_gcn"))),
        "modelos_oficiales": {k: oficial().get(k) for k in ("lstm", "st_gcn")},
        "experimentos_disponibles": experimentos_disponibles(),
        "clases_disponibles": RUTA_CLASES.exists(),
    }


@app.get("/metadatos", summary="Metadatos y configuración del sistema")
async def metadatos():
    """Catálogo de clases (vocabulario por defecto), vocabularios disponibles (20 y 30 palabras) y parámetros."""
    try:
        predictor = obtener_predictor("lstm")
        clases = predictor.nombres_clases
    except Exception:
        clases = []

    return {
        "numero_clases": len(clases),
        "clases": clases,
        "vocabulario_defecto": VOCABULARIO_DEFECTO,
        "vocabularios": resumen_vocabularios(),
        "modalidad_defecto": MODELO_DEFECTO,
        "modalidades_disponibles": {
            "lstm": f"LSTM con manos + rostro y hombros ({VOCABULARIO_DEFECTO} palabras; el experimento lo fija modelos_32_tesis/oficial.json)",
            "st_gcn": f"ST-GCN, grafo de 53 nodos (manos + rostro y hombros, {VOCABULARIO_DEFECTO} palabras)",
            "comparacion": "Ejecución dual e independiente de ambos modelos con reporte comparativo",
        },
        "parametros": {
            "longitud_secuencia_cuadros": 30,
            "fps_canonico": 30,
            "confianza_minima_defecto": CONFIANZA_MINIMA,
            "salto_ventana_defecto": SALTO_VENTANA_VIDEO,
        },
    }


async def _guardar_subida(video: Optional[UploadFile], archivo: Optional[UploadFile]) -> Tuple[str, str]:
    """Valida y guarda el video subido en un archivo temporal. Retorna (ruta, nombre)."""
    fichero = video or archivo
    if fichero is None:
        raise HTTPException(
            status_code=400,
            detail="Debe subir un archivo de video mediante el campo de formulario 'video' o 'archivo'.",
        )
    extension = Path(fichero.filename or "").suffix.lower()
    if extension not in FORMATOS_VIDEO_PERMITIDOS:
        raise HTTPException(
            status_code=400,
            detail=f"Formato no permitido ({extension}). Formatos soportados: {', '.join(sorted(FORMATOS_VIDEO_PERMITIDOS))}",
        )
    limite = TAMANO_MAXIMO_VIDEO_MB * 1024 * 1024
    escritos = 0
    with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as archivo_temporal:
        ruta_temporal = archivo_temporal.name
        while contenido := await fichero.read(1024 * 1024):
            escritos += len(contenido)
            if escritos > limite:
                archivo_temporal.close()
                os.unlink(ruta_temporal)
                raise HTTPException(status_code=413, detail=f"El video supera el límite de {TAMANO_MAXIMO_VIDEO_MB} MB.")
            archivo_temporal.write(contenido)
    return ruta_temporal, fichero.filename


@app.post("/trabajos", summary="Subir un video para procesarlo en segundo plano")
async def crear_trabajo_endpoint(
    video: Optional[UploadFile] = File(None, description="Archivo de video en campo 'video'"),
    archivo: Optional[UploadFile] = File(None, description="Archivo de video en campo alternativo 'archivo'"),
    modelo: str = Query("lstm", description="Modalidad de evaluación: 'lstm', 'st_gcn' o 'comparacion'"),
    confianza_minima: float = Query(CONFIANZA_MINIMA, ge=0.0, le=1.0, description="Probabilidad mínima del modelo"),
    mejores_k: int = Query(3, ge=1, le=20, description="Cantidad de clases candidatas a reportar"),
    salto_ventana: int = Query(SALTO_VENTANA_VIDEO, ge=1, le=30, description="Avance en cuadros entre ventanas"),
    vocabulario: str = Query(VOCABULARIO_DEFECTO, description="Vocabulario (número de palabras del modelo instalado)"),
):
    """
    Recomendado para videos largos (p. ej. 10 minutos). Devuelve inmediatamente un
    `id_trabajo`; el progreso y el resultado se consultan en `GET /trabajos/{id_trabajo}`.
    """
    ruta, nombre = await _guardar_subida(video, archivo)
    return crear_trabajo(ruta, nombre, {
        "modalidad": normalizar_modalidad(modelo),
        "confianza_minima": confianza_minima,
        "mejores_k": mejores_k,
        "salto_ventana": salto_ventana,
        "vocabulario": normalizar_vocabulario(vocabulario),
    })


@app.get("/trabajos/{id_trabajo}", summary="Estado y resultado de un trabajo")
def consultar_trabajo_endpoint(id_trabajo: str):
    """Estados: en_cola, procesando (etapa extraccion/inferencia), completado (incluye `resultado`) o error."""
    return consultar_trabajo(id_trabajo)


@app.post(
    "/transcribir_video",
    response_model=RespuestaTranscripcion,
    summary="Transcripción síncrona de video (videos cortos)",
)
async def transcribir_video_endpoint(
    video: Optional[UploadFile] = File(None, description="Archivo de video en campo 'video'"),
    archivo: Optional[UploadFile] = File(None, description="Archivo de video en campo alternativo 'archivo'"),
    modelo: str = Query("lstm", description="Modalidad de evaluación: 'lstm', 'st_gcn' o 'comparacion'"),
    confianza_minima: float = Query(CONFIANZA_MINIMA, ge=0.0, le=1.0, description="Probabilidad mínima del modelo"),
    mejores_k: int = Query(3, ge=1, le=20, description="Cantidad de clases candidatas a reportar"),
    salto_ventana: int = Query(SALTO_VENTANA_VIDEO, ge=1, le=30, description="Avance en cuadros entre ventanas"),
    vocabulario: str = Query(VOCABULARIO_DEFECTO, description="Vocabulario (número de palabras del modelo instalado)"),
):
    """
    Procesa el video y responde al terminar. El trabajo pesado corre en un hilo aparte,
    así que el servidor sigue atendiendo otras peticiones mientras tanto.
    """
    ruta, _ = await _guardar_subida(video, archivo)
    try:
        return await run_in_threadpool(
            transcribir_video_completo,
            ruta_video=ruta,
            modalidad=modelo,
            confianza_minima=confianza_minima,
            mejores_k=mejores_k,
            salto_ventana=salto_ventana,
            vocabulario=vocabulario,
        )
    finally:
        if os.path.exists(ruta):
            os.unlink(ruta)


@app.post(
    "/predecir_cuadro",
    response_model=RespuestaCuadro,
    summary="Inferencia cuadro a cuadro para streaming",
)
def predecir_cuadro_endpoint(peticion: PeticionCuadro):
    """
    Recibe un fotograma en Base64 de una sesión de cliente y evalúa la ventana temporal
    con la modalidad especificada en la petición ('lstm', 'st_gcn' o 'comparacion').
    """
    return predecir_cuadro_sesion(peticion)


@app.post("/reiniciar_sesion", summary="Reiniciar sesión interactiva")
async def reiniciar_sesion_endpoint(
    id_sesion: str = Query(..., description="Identificador único de la sesión a limpiar"),
):
    """Limpia el búfer temporal de fotogramas de la sesión interactiva."""
    return reiniciar_sesion_cliente(id_sesion)


# ---------------------------------------------------------------------------
# Cámara en tiempo real
# ---------------------------------------------------------------------------

@app.post("/camara/iniciar", summary="Iniciar una sesión de reconocimiento con la cámara")
async def camara_iniciar(
    modelo: str = Body("lstm", embed=True, description="'lstm', 'st_gcn', 'comparacion' o la carpeta de un experimento (lstm_solo_manos, lstm_mejorada…)"),
    vocabulario: Optional[str] = Body(None, embed=True),
    confianza_minima: Optional[float] = Body(None, embed=True, ge=0.0, le=1.0),
    una_sena_por_pausa: bool = Body(True, embed=True, description="Una sola palabra por tramo entre pausas"),
    aspecto: Optional[float] = Body(None, embed=True, description="Ancho/alto del video de la cámara (modelo v5)"),
):
    """Crea un detector MediaPipe propio y un búfer a 30 FPS para la transmisión de la cámara."""
    return await run_in_threadpool(iniciar_sesion, modelo, vocabulario, confianza_minima, una_sena_por_pausa, aspecto)


@app.post("/camara/configurar", summary="Cambiar el modo de segmentación de la sesión de cámara")
async def camara_configurar(
    id_sesion: str = Query(...),
    una_sena_por_pausa: Optional[bool] = Query(None, description="true: una palabra por tramo entre pausas; false: cronología de video"),
    solo_captura: Optional[bool] = Query(None, description="true: captura de palabras nuevas, el modelo no predice"),
):
    """Recalcula la traducción de toda la sesión con el modo elegido."""
    return await run_in_threadpool(configurar_sesion, id_sesion, una_sena_por_pausa, solo_captura)


@app.post("/camara/cuadro", summary="Enviar un cuadro de la cámara (JPEG en el cuerpo)")
async def camara_cuadro(
    request: Request,
    id_sesion: str = Query(..., description="Identificador devuelto por /camara/iniciar"),
    t: float = Query(..., description="Marca de tiempo de captura del cuadro, en milisegundos"),
):
    """
    El cuerpo de la petición es la imagen JPEG del cuadro. El servidor detecta las manos,
    remuestrea a 30 FPS según `t` y, cada 10 cuadros canónicos, evalúa una ventana de 30 y
    actualiza la transcripción con la misma cronología que el análisis de video.
    """
    contenido = await request.body()
    if not contenido:
        raise HTTPException(status_code=400, detail="El cuerpo de la petición debe contener la imagen JPEG.")
    if len(contenido) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="El cuadro supera los 5 MB.")
    return await run_in_threadpool(procesar_cuadro_camara, id_sesion, contenido, t)


@app.post("/camara/landmarks", summary="Enviar los landmarks de las manos detectados en el navegador")
async def camara_landmarks(
    id_sesion: str = Query(..., description="Identificador devuelto por /camara/iniciar"),
    t: float = Body(..., embed=True, description="Marca de tiempo de captura del cuadro, en milisegundos"),
    izquierda: Optional[List[List[float]]] = Body(None, embed=True, description="21 puntos (x, y, z) o null"),
    derecha: Optional[List[List[float]]] = Body(None, embed=True, description="21 puntos (x, y, z) o null"),
    pose: Optional[List[List[float]]] = Body(None, embed=True, description="Puntos de referencia del cuerpo "
                                             "(x, y, z, visibilidad): los 11 de INDICES_POSE o los 33 de BlazePose; o null"),
):
    """
    Alternativa a /camara/cuadro: el navegador detecta las manos con MediaPipe (WebGL) y envía
    solo los landmarks, con la misma convención izquierda/derecha del entrenamiento. El servidor
    aplica la misma normalización, remuestreo a 30 FPS, ventanas y cronología.
    """
    return await run_in_threadpool(procesar_landmarks_camara, id_sesion, izquierda, derecha, t, pose)


@app.get("/modelos/hand_landmarker.task", summary="Modelo de MediaPipe para detectar las manos en el navegador")
async def modelo_manos_web():
    if not RUTA_MODELO_MANOS_WEB.exists():
        raise HTTPException(status_code=404, detail="No se encontró modelado/modelos/mediapipe/hand_landmarker.task")
    return FileResponse(RUTA_MODELO_MANOS_WEB, media_type="application/octet-stream")


@app.get("/modelos/pose_landmarker_full.task", summary="Modelo de MediaPipe para detectar rostro y hombros en el navegador")
async def modelo_pose_web():
    if not RUTA_MODELO_POSE_WEB.exists():
        raise HTTPException(status_code=404, detail="No se encontró modelado/modelos/mediapipe/pose_landmarker_full.task")
    return FileResponse(RUTA_MODELO_POSE_WEB, media_type="application/octet-stream")


@app.post("/camara/muestra", summary="Guardar una seña evaluada para retroalimentación (landmarks y video)")
async def camara_muestra(
    id_sesion: str = Form(...),
    sena_realizada: str = Form(..., min_length=1, max_length=60, description="Seña que el usuario dice haber realizado"),
    en_vocabulario: bool = Form(...),
    modelo: str = Form("lstm"),
    detector: str = Form(""),
    prediccion: Optional[str] = Form(None, description="Palabra predicha (vacío si no se detectó)"),
    confianza: Optional[float] = Form(None),
    tiempo_inicio: Optional[float] = Form(None, description="Inicio de la palabra en la sesión (s); vacío si no se detectó"),
    tiempo_fin: Optional[float] = Form(None),
    id_segmento: Optional[int] = Form(None, description="Seña delimitada por la presencia de manos (modo evaluación)"),
    firmante: str = Form("", max_length=40),
    video: Optional[UploadFile] = File(None, description="Clip .webm de la seña (opcional)"),
):
    """
    Guarda en datos/retroalimentacion/<seña>/ los landmarks del tramo de la seña (mismo formato
    .npz que el entrenamiento) y, si se envía, su video; agrega una fila a manifiesto.csv.
    """
    contenido = await video.read() if video is not None else None
    extension = Path(video.filename or "").suffix.lower() if video is not None else ""
    return await run_in_threadpool(
        guardar_muestra_camara, id_sesion, tiempo_inicio, tiempo_fin,
        id_segmento=id_segmento,
        sena_realizada=sena_realizada.strip().lower(), en_vocabulario=en_vocabulario,
        prediccion=prediccion or None, confianza=confianza, modelo=modelo, detector=detector,
        firmante=firmante.strip(), video=contenido or None,
        extension_video=extension if extension in (".webm", ".mp4") else ".webm",
    )


@app.get("/retroalimentacion/resumen", summary="Muestras de retroalimentación guardadas por seña")
async def retroalimentacion_resumen():
    return await run_in_threadpool(resumen_retroalimentacion)


@app.post("/retroalimentacion/descartar", summary="Descartar una muestra mal hecha (se mueve a _descartadas/)")
async def retroalimentacion_descartar(archivo_npz: str = Form(..., max_length=200)):
    return await run_in_threadpool(descartar_muestra, archivo_npz)


# ---------------------------------------------------------------------------
# Palabras nuevas: señas fuera del vocabulario capturadas sin predicción, para entrenar un modelo
# con más palabras (experimento aparte; el modelo desplegado no cambia).
# ---------------------------------------------------------------------------

@app.post("/palabras_nuevas/muestra", summary="Guardar una seña de una palabra nueva (sin predicción del modelo)")
async def palabras_nuevas_muestra(
    id_sesion: str = Form(...),
    palabra: str = Form(..., min_length=1, max_length=40, description="Palabra nueva, fuera del vocabulario"),
    id_segmento: Optional[int] = Form(None, description="Seña delimitada por la presencia de manos"),
    firmante: str = Form("", max_length=40),
    detector: str = Form(""),
    video: Optional[UploadFile] = File(None, description="Clip .webm de la seña (opcional)"),
):
    """Guarda landmarks (manos, rostro y hombros) y video en datos/palabras_nuevas/<palabra>/."""
    contenido = await video.read() if video is not None else None
    extension = Path(video.filename or "").suffix.lower() if video is not None else ""
    return await run_in_threadpool(
        guardar_palabra_nueva, id_sesion, palabra.strip().lower(), id_segmento, firmante.strip(),
        contenido or None, extension if extension in (".webm", ".mp4") else ".webm", detector,
    )


@app.get("/palabras_nuevas/resumen", summary="Muestras de palabras nuevas por palabra y firmante")
async def palabras_nuevas_resumen():
    return await run_in_threadpool(resumen_retroalimentacion, RUTA_PALABRAS_NUEVAS)


@app.post("/palabras_nuevas/descartar", summary="Descartar una muestra de palabra nueva (se mueve a _descartadas/)")
async def palabras_nuevas_descartar(archivo_npz: str = Form(..., max_length=200)):
    return await run_in_threadpool(descartar_muestra, archivo_npz, RUTA_PALABRAS_NUEVAS)


@app.post("/camara/finalizar", summary="Finalizar la sesión de cámara y obtener la transcripción")
async def camara_finalizar(id_sesion: str = Query(...)):
    return await run_in_threadpool(finalizar_sesion, id_sesion)


if __name__ == "__main__":
    import uvicorn
    # Sin reload: el recargador reinicia el servidor y cortaría los trabajos en curso.
    uvicorn.run("api.main:app", host="0.0.0.0", port=8050, reload=False)
