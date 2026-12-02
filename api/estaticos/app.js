// Interfaz web del reconocedor de señas LSB

const entradaVideo = document.getElementById("entradaVideo");
const vistaPrevia = document.getElementById("vistaPrevia");
const botonAnalizar = document.getElementById("botonAnalizar");
const botonLimpiar = document.getElementById("botonLimpiar");
const zonaArrastre = document.getElementById("zonaArrastre");
const selectorModelo = document.getElementById("selectorModelo");

const seccionResultado = document.getElementById("seccionResultado");
const indicadorEstado = document.getElementById("indicadorEstado");
const seccionProgreso = document.getElementById("seccionProgreso");
const rellenoProgreso = document.getElementById("rellenoProgreso");
const textoEtapa = document.getElementById("textoEtapa");
const textoPorcentaje = document.getElementById("textoPorcentaje");
const palabrasEnVivo = document.getElementById("palabrasEnVivo");
const estadisticasVideo = document.getElementById("estadisticasVideo");
const bannerComparacion = document.getElementById("bannerComparacion");
const columnasResultados = document.getElementById("columnasResultados");
const notaConfianza = document.getElementById("notaConfianza");
const cajaError = document.getElementById("cajaError");
const botonExportar = document.getElementById("botonExportar");

// La cronología (lista de cada detección con su minuto y segundo) está implementada pero
// oculta. Para volver a mostrarla en la interfaz, cambiar a true.
const MOSTRAR_CRONOLOGIA = false;

const NOMBRES_MODELO = { lstm: "LSTM Bidireccional", st_gcn: "ST-GCN (grafo)" };
const ETAPAS = {
  subiendo: "Subiendo video",
  en_cola: "En cola",
  extraccion: "Detectando manos con MediaPipe",
  inferencia: "Reconociendo señas",
  completado: "Completado",
};

let archivoSeleccionado = null;
let trabajoActual = null;
let resultadoActual = null;      // último resultado mostrado (para exportar)
let calificaciones = {};         // { modelo: { palabra: "si" | "no" } }
let clasesVocabulario = [];

let vocabularioDefecto = "32";
let vocabularios = {
  "32": { nombre: "32 palabras", estado: "SIRSEÑAS", videos_prueba: null, exactitud_por_video: { lstm: null, st_gcn: null } },
};
const pct1 = (v) => `${((v ?? 0) * 100).toFixed(1).replace(".", ",")} %`;

// Vocabulario elegido en la barra superior (se recuerda entre visitas); por defecto, el de la tesis.
function vocabularioSeleccionado() {
  const v = localStorage.getItem("vocabulario");
  return v === "32" || v === "35" ? v : vocabularioDefecto;
}
window.vocabularioSeleccionado = vocabularioSeleccionado;
document.getElementById("selectorVocabulario")?.addEventListener("change", (ev) => {
  localStorage.setItem("vocabulario", ev.target.value);
  location.reload();
});

// Texto que explica de dónde salen las exactitudes de la cabecera.
function textoOrigenCifras(clave, v) {
  const m = v?.modelos ?? {};
  const linea = (c, nombre) => {
    const p = m[c]?.prueba;
    return p ? `${nombre}: ${p.aciertos} de ${p.videos} videos (${pct1(p.exactitud_video)})` : `${nombre}: sin datos`;
  };
  const base = `Son la exactitud por video en el conjunto de prueba: ${v?.videos_prueba ?? 269} videos de las 30 palabras del ` +
    `corpus que nunca se usaron para entrenar. Cada video cuenta como acierto si el modelo reconoce su palabra. ` +
    `${linea("lstm", "LSTM")}; ${linea("st_gcn", "GNN (ST-GCN)")}. `;
  return clave === "35"
    ? base + "Es el experimento posterior de 35 palabras: la LSTM de esta casilla (3 capas + atención) se eligió después " +
      "de ver el conjunto de prueba, por eso no se usa para la hipótesis. Detalle en modelos_35_experimento/LEEME.md."
    : base + "Es el modelo de la tesis: con 227 aciertos de 269, la prueba binomial confirma que su exactitud supera el 80 % " +
      "(p = 0,0395). Detalle en modelos_32_tesis/LEEME.md y en la tesis (sección 4.8).";
}

fetch("/metadatos")
  .then((r) => r.json())
  .then((d) => {
    clasesVocabulario = d.clases ?? [];
    if (d.vocabularios) vocabularios = d.vocabularios;
    if (d.vocabulario_defecto) vocabularioDefecto = d.vocabulario_defecto;
    // Fichas de la cabecera: exactitud en el conjunto de prueba de los modelos del vocabulario elegido
    const clave = vocabularioSeleccionado();
    const v = vocabularios[clave];
    const sel = document.getElementById("selectorVocabulario");
    if (sel) {
      [...sel.options].forEach((o) => { o.disabled = !vocabularios[o.value]; });
      sel.value = clave;
    }
    clasesVocabulario = v?.clases?.length ? v.clases : clasesVocabulario;
    document.querySelectorAll("[data-origen-cifras]").forEach((el) => { el.textContent = textoOrigenCifras(clave, v); });
    document.querySelectorAll("[data-exactitud]").forEach((el) => {
      const x = v?.exactitud_por_video?.[el.dataset.exactitud];
      el.textContent = x == null ? "—" : pct1(x);
    });
    document.querySelectorAll(".num-palabras").forEach((el) => { el.textContent = String(clasesVocabulario.length || 32); });
  })
  .catch(() => {});

// Nombre para mostrar de cada palabra (con tildes y espacios); la etiqueta del modelo no cambia.
const NOMBRES_VISIBLES = { "buenos dias": "buenos días", mama: "mamá", papa: "papá", porfavor: "por favor", si: "sí",
  "como estas": "cómo estás", "mas o menos": "más o menos" };
const nombreVisible = (p) => NOMBRES_VISIBLES[p] ?? p;

function escaparTexto(cadena) {
  return String(cadena ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function cambiarEstado(texto, clase) {
  indicadorEstado.textContent = texto;
  indicadorEstado.className = `etiqueta-estado ${clase}`;
}

function formatearSegundos(segundos) {
  const minutos = Math.floor(segundos / 60).toString().padStart(2, "0");
  const segs = (segundos % 60).toFixed(1).padStart(4, "0");
  return `${minutos}:${segs}`;
}

function formatearDuracion(segundos) {
  if (segundos == null) return "";
  const s = Math.max(0, Math.round(segundos));
  return s >= 60 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${s} s`;
}

let confianzaMinimaActual = 0.70; // la envía el servidor en cada resultado

function clasePorCerteza(confianza) {
  if (confianza >= 0.85) return "alto";
  if (confianza >= confianzaMinimaActual) return "medio";
  return "bajo";
}

const pct = (v) => `${Math.round((v ?? 0) * 100)}%`;

entradaVideo.addEventListener("change", () => {
  const archivo = entradaVideo.files?.[0];
  if (!archivo) {
    limpiarInterfaz();
    return;
  }
  archivoSeleccionado = archivo;
  vistaPrevia.src = URL.createObjectURL(archivo);
  botonAnalizar.disabled = false;
  seccionResultado.hidden = true;
});

zonaArrastre.addEventListener("dragover", (evento) => {
  evento.preventDefault();
  zonaArrastre.classList.add("activa");
});
zonaArrastre.addEventListener("dragleave", () => zonaArrastre.classList.remove("activa"));
zonaArrastre.addEventListener("drop", (evento) => {
  evento.preventDefault();
  zonaArrastre.classList.remove("activa");
  if (!evento.dataTransfer?.files?.[0]) return;
  entradaVideo.files = evento.dataTransfer.files;
  entradaVideo.dispatchEvent(new Event("change"));
});

function ocultarResultados() {
  estadisticasVideo.hidden = true;
  bannerComparacion.hidden = true;
  columnasResultados.innerHTML = "";
  notaConfianza.hidden = true;
  cajaError.hidden = true;
  botonExportar.hidden = true;
  palabrasEnVivo.hidden = true;
  palabrasEnVivo.innerHTML = "";
  resultadoActual = null;
  calificaciones = {};
}

function limpiarInterfaz() {
  trabajoActual = null;
  archivoSeleccionado = null;
  entradaVideo.value = "";
  vistaPrevia.removeAttribute("src");
  vistaPrevia.load();
  botonAnalizar.disabled = true;
  seccionResultado.hidden = true;
  seccionProgreso.hidden = true;
  ocultarResultados();
  cambiarEstado("Esperando", "en-espera");
}
botonLimpiar.addEventListener("click", limpiarInterfaz);
botonExportar.addEventListener("click", () => exportarEvaluacion());

function mostrarProgreso(fraccion, etapa, restantes, palabrasParciales) {
  seccionProgreso.hidden = false;
  rellenoProgreso.style.width = `${Math.round(fraccion * 100)}%`;
  textoPorcentaje.textContent = `${Math.round(fraccion * 100)}%`;
  let texto = ETAPAS[etapa] ?? etapa;
  if (restantes != null) texto += ` · faltan ~${formatearDuracion(restantes)}`;
  textoEtapa.textContent = `${texto}...`;

  if (palabrasParciales && Object.keys(palabrasParciales).length > 0) {
    const bloques = Object.entries(palabrasParciales).map(([mod, lista]) => {
      const etiqueta = NOMBRES_MODELO[mod] ?? mod;
      const contenido = lista.length
        ? lista.map((item) => `<span class="chip">${escaparTexto(nombreVisible(item.palabra))} <strong>${pct(item.confianza)}</strong></span>`).join("")
        : '<span class="texto-vacio-vivo">Sin palabras confirmadas aún...</span>';
      return `<div class="grupo-vivo"><span class="etiqueta-vivo">${escaparTexto(etiqueta)}:</span> ${contenido}</div>`;
    }).join("");
    palabrasEnVivo.innerHTML = `<div class="titulo-vivo">Palabras encontradas sobre la marcha</div>${bloques}`;
    palabrasEnVivo.hidden = false;
  }
}

// Clic: verificar una palabra (✓/✗) o saltar al momento del video de una detección
columnasResultados.addEventListener("click", (evento) => {
  const boton = evento.target.closest(".boton-cal");
  if (boton) {
    const item = boton.closest(".item-palabra");
    verificarPalabra(item.dataset.modelo, Number(item.dataset.indice), boton.dataset.veredicto);
    return;
  }
  const item = evento.target.closest("[data-tiempo]");
  if (!item || !vistaPrevia.src) return;
  vistaPrevia.currentTime = Number(item.dataset.tiempo);
  vistaPrevia.play().catch(() => {});
  vistaPrevia.scrollIntoView({ behavior: "smooth", block: "center" });
});

// ---------------------------------------------------------------------------
// Verificación humana por palabra: ¿la palabra detectada apareció realmente?
// ---------------------------------------------------------------------------

function resumenDe(modelo) {
  if (!resultadoActual) return {};
  if (resultadoActual.modalidad === "comparacion") return resultadoActual[modelo]?.resumen ?? {};
  return resultadoActual.resumen ?? {};
}

function calificacionesDe(modelo) {
  calificaciones[modelo] ??= {};
  return calificaciones[modelo];
}

function verificarPalabra(modelo, indice, veredicto) {
  const cal = calificacionesDe(modelo);
  const palabra = Object.keys(resumenDe(modelo))[indice];
  if (cal[palabra] === veredicto) delete cal[palabra];   // segundo clic: deshacer
  else cal[palabra] = veredicto;

  const item = columnasResultados.querySelector(`.item-palabra[data-modelo="${modelo}"][data-indice="${indice}"]`);
  item.classList.toggle("calificada-ok", cal[palabra] === "si");
  item.classList.toggle("calificada-error", cal[palabra] === "no");
  actualizarPanel(modelo);
}

function metricasEvaluacion(modelo) {
  const palabras = Object.keys(resumenDe(modelo));
  const cal = calificacionesDe(modelo);
  const correctas = palabras.filter((p) => cal[p] === "si");
  const incorrectas = palabras.filter((p) => cal[p] === "no");
  const verificadas = correctas.length + incorrectas.length;
  return {
    total: palabras.length,
    verificadas,
    correctas: correctas.length,
    incorrectas,
    aciertos: verificadas ? correctas.length / verificadas : null,
  };
}

function claseNivel(valor) {
  if (valor == null) return "";
  return valor >= 0.85 ? "alto" : valor >= 0.70 ? "medio" : "bajo";
}

function actualizarPanel(modelo) {
  const panel = columnasResultados.querySelector(`.panel-evaluacion[data-modelo="${modelo}"]`);
  if (!panel) return;
  const m = metricasEvaluacion(modelo);
  const valor = panel.querySelector('[data-m="aciertos"]');
  valor.textContent = m.aciertos == null ? "—" : pct(m.aciertos);
  valor.className = `valor ${claseNivel(m.aciertos)}`;
  panel.querySelector('[data-m="detalle"]').textContent = m.verificadas
    ? `${m.correctas} de ${m.verificadas} palabras verificadas son correctas`
    : "Aún no verificas ninguna palabra";
  panel.querySelector('[data-m="progreso"]').textContent =
    `Verificadas: ${m.verificadas} de ${m.total}${m.total && m.verificadas === m.total ? " ✔" : ""}`;
  panel.querySelector(".fondo-barra .relleno-barra").style.width = m.total ? `${Math.round((m.verificadas / m.total) * 100)}%` : "0%";

  const reforzar = panel.querySelector('[data-m="reforzar"]');
  reforzar.hidden = m.incorrectas.length === 0;
  reforzar.innerHTML = `<span>Palabras a reforzar (detectadas sin haber aparecido):</span>
    ${m.incorrectas.map((p) => `<span class="chip error">${escaparTexto(nombreVisible(p))}</span>`).join("")}`;
}

function panelEvaluacion(res, marcar) {
  const resumen = res?.resumen ?? {};
  const palabras = Object.keys(resumen);
  if (palabras.length === 0) {
    return '<p class="texto-vacio">No se identificaron palabras con la confianza mínima.</p>';
  }
  const items = palabras.map((palabra, i) => {
    const e = resumen[palabra];
    return `
          <li class="item-palabra${marcar(palabra)}" data-modelo="${res.modelo}" data-indice="${i}">
            <div>
              <span class="palabra-titulo">${escaparTexto(nombreVisible(palabra))}</span>
              <small><span class="metricas-certeza ${clasePorCerteza(e.confianza_promedio)}">Confianza ${pct(e.confianza_promedio)}</span></small>
            </div>
            <div class="calificar">
              <button type="button" class="boton-cal ok" data-veredicto="si" title="Esta palabra sí aparece en el video">✓ Sí</button>
              <button type="button" class="boton-cal error" data-veredicto="no" title="Esta palabra no aparece en el video">✗ No</button>
            </div>
          </li>`;
  }).join("");

  return `
      <div class="panel-evaluacion" data-modelo="${res.modelo}">
        <div class="cabecera-eval">
          <div>
            <h3>Palabras detectadas (${palabras.length})</h3>
            <p class="ayuda">Revisa el video e indica si cada palabra realmente aparece.</p>
          </div>
          <div class="resultado-eval" title="Porcentaje de las palabras verificadas que sí aparecen en el video">
            <span class="etiqueta-metrica">Aciertos</span>
            <span class="valor" data-m="aciertos">—</span>
          </div>
        </div>
        <ul class="lista-palabras">${items}</ul>
        <div class="fondo-barra"><div class="relleno-barra"></div></div>
        <div class="fila-eval">
          <small data-m="detalle"></small>
          <small data-m="progreso"></small>
        </div>
        <div class="chips reforzar" data-m="reforzar" hidden></div>
      </div>`;
}

function exportarEvaluacion() {
  if (!resultadoActual) return;
  const modelos = resultadoActual.modalidad === "comparacion" ? ["lstm", "st_gcn"] : [resultadoActual.modalidad];
  const celda = (v) => `"${String(v ?? "").replaceAll('"', '""')}"`;
  const num = (v) => (v === "" || v == null ? "" : String(v).replace(".", ","));   // coma decimal (Excel en español)
  const nombre = archivoSeleccionado?.name ?? "video";
  const vocab = resultadoActual.vocabulario ?? "32";
  const filas = [["video", "vocabulario", "modelo", "palabra", "confianza_pct", "aparecio"]];
  const resumen = [["vocabulario", "modelo", "palabras_detectadas", "verificadas", "correctas", "incorrectas", "aciertos_pct", "palabras_a_reforzar"]];
  for (const modelo of modelos) {
    const cal = calificacionesDe(modelo);
    const res = resumenDe(modelo);
    for (const [palabra, e] of Object.entries(res)) {
      const v = cal[palabra];
      filas.push([nombre, vocab, modelo, palabra, Math.round(e.confianza_promedio * 100),
        v === "si" ? "sí" : v === "no" ? "no" : "sin verificar"]);
    }
    const m = metricasEvaluacion(modelo);
    resumen.push([vocab, modelo, m.total, m.verificadas, m.correctas, m.incorrectas.length,
      m.aciertos == null ? "" : num(Math.round(m.aciertos * 1000) / 10), m.incorrectas.join(", ")]);
  }
  // Separador ";" y BOM para que Excel en español lo abra correctamente
  const texto = [...filas, [], ["RESUMEN"], ...resumen].map((f) => f.map(celda).join(";")).join("\r\n");
  const blob = new Blob(["﻿" + texto], { type: "text/csv;charset=utf-8" });
  const enlace = document.createElement("a");
  enlace.href = URL.createObjectURL(blob);
  enlace.download = `evaluacion_${nombre.replace(/\.[^.]+$/, "")}.csv`;
  document.body.appendChild(enlace);
  enlace.click();
  enlace.remove();
  setTimeout(() => URL.revokeObjectURL(enlace.href), 1000);
}

function renderizarColumna(nombreModelo, res, palabrasComunes, confianzaMinima) {
  const ocurrencias = res?.ocurrencias ?? [];
  const resumen = res?.resumen ?? {};
  const palabras = Object.keys(resumen);
  const comunes = new Set(palabrasComunes ?? []);
  const marcar = (p) => (palabrasComunes && comunes.has(p) ? " comun" : "");

  // La tarjeta principal usa SIEMPRE los mismos números que la lista y la cronología.
  const filaCandidata = (c) => `
          <div class="candidata-item"><span class="cand-nombre">${escaparTexto(nombreVisible(c.etiqueta))}</span><strong>${pct(c.confianza)}</strong></div>`;
  let destacado;
  if (ocurrencias.length === 0) {
    // Ninguna seña superó el umbral: se muestra la más probable solo como referencia.
    const mejor = res?.candidatas?.[0];
    destacado = `
      <div class="tarjeta-destacada sin-deteccion">
        <span class="subtitulo-destacado">Ninguna seña superó la confianza mínima (${pct(confianzaMinima)})</span>
        ${mejor ? `<div class="confianza-destacada">${mejor.confianza >= (confianzaMinima ?? 0.7)
          ? `El modelo se inclinó por <strong>${escaparTexto(nombreVisible(mejor.etiqueta))}</strong>, pero solo en fragmentos sueltos y demasiado breves para confirmarla.`
          : `La opción más probable fue <strong>${escaparTexto(nombreVisible(mejor.etiqueta))}</strong> con ${pct(mejor.confianza)}, por debajo del mínimo; no se da por reconocida.`}</div>` : ""}
      </div>`;
  } else if (palabras.length === 1) {
    // Una sola palabra: misma confianza que en la lista; alternativas de su detección más confiable
    const o = ocurrencias.reduce((a, b) => (b.confianza_promedio > a.confianza_promedio ? b : a));
    const otras = (o.candidatas ?? []).slice(1).filter(c => c.confianza >= 0.01);
    destacado = `
      <div class="tarjeta-destacada">
        <span class="subtitulo-destacado">Seña reconocida</span>
        <div class="palabra-destacada">${escaparTexto(nombreVisible(o.palabra))}</div>
        <div class="confianza-destacada">Confianza: <strong>${pct(resumen[o.palabra]?.confianza_promedio ?? o.confianza_promedio)}</strong></div>
        ${otras.length ? `<div class="candidatas-comp"><span>Otras posibilidades que consideró el modelo:</span>${otras.map(filaCandidata).join("")}</div>` : ""}
      </div>`;
  } else {
    destacado = `
      <div class="tarjeta-destacada">
        <span class="subtitulo-destacado">Palabras reconocidas en el video</span>
        <div class="palabra-destacada">${palabras.length}</div>
      </div>`;
  }

  const cronologia = ocurrencias.length === 0
    ? '<li class="texto-vacio">Sin detecciones en el video analizado.</li>'
    : ocurrencias.map((o, i) => `
        <li class="elemento-cronologia${marcar(o.palabra)}" data-tiempo="${o.tiempo_inicio}" title="Clic para ver este momento del video">
          <div class="numero-orden">${i + 1}</div>
          <div>
            <div class="palabra-detectada">${escaparTexto(nombreVisible(o.palabra))}</div>
            <div class="tiempo-meta">${formatearSegundos(o.tiempo_inicio)} – ${formatearSegundos(o.tiempo_fin)}</div>
          </div>
          <div class="porcentaje-acierto ${clasePorCerteza(o.confianza_promedio)}" title="Confianza promedio del modelo">${pct(o.confianza_promedio)}</div>
        </li>`).join("");

  return `
    <div class="columna-modelo">
      <div class="cabecera-card-comp">
        <span class="badge-comp ${res?.modelo === "st_gcn" ? "stgcn" : "lstm"}">${escaparTexto(nombreModelo)}</span>
        <span class="badge-tipo">${res?.ventanas_activas ?? 0} ventanas con manos · ${Math.round(res?.tiempo_inferencia_ms ?? 0)} ms</span>
      </div>
      ${destacado}
      ${panelEvaluacion(res, marcar)}
      ${MOSTRAR_CRONOLOGIA ? `
      <h3>Cronología</h3>
      <p class="ayuda">Clic en una detección para ver ese momento del video.</p>
      <ol class="lista-cronologia">${cronologia}</ol>` : ""}
    </div>`;
}

function mostrarResultados(datos) {
  resultadoActual = datos;
  calificaciones = {};
  confianzaMinimaActual = datos.parametros?.confianza_minima ?? 0.70;
  seccionProgreso.hidden = true;
  estadisticasVideo.innerHTML = `
    <span>Duración: <strong>${formatearDuracion(datos.duracion_segundos)}</strong></span>
    <span>FPS original: <strong>${(datos.fps_original || datos.fps).toFixed(1)}</strong> → 30</span>
    <span>Ventanas: <strong>${datos.ventanas_activas}</strong> con manos / ${datos.ventanas_evaluadas}</span>
    <span>Procesamiento: <strong>${formatearDuracion(datos.tiempo_procesamiento_ms / 1000)}</strong></span>
    <span>Confianza mínima: <strong>${pct(datos.parametros?.confianza_minima)}</strong></span>
    <span>Vocabulario: <strong>${datos.vocabulario ?? "32"} palabras</strong>${datos.estado_vocabulario === "anterior"
      ? ' <span class="chip-experimental">versión anterior</span>' : ""}</span>
  `;
  const v = vocabularios[datos.vocabulario ?? "32"];
  if (v) {
    document.getElementById("exactitudNota").textContent =
      `Exactitud medida en el conjunto de prueba del vocabulario de ${v.nombre} (${v.videos_prueba} videos que no se usaron ` +
      `en el entrenamiento): LSTM ${pct1(v.exactitud_por_video.lstm)} y ST-GCN ${pct1(v.exactitud_por_video.st_gcn)} por video.`;
  }
  estadisticasVideo.hidden = false;

  if (datos.modalidad === "comparacion" && datos.comparacion) {
    const c = datos.comparacion;
    bannerComparacion.hidden = false;
    bannerComparacion.className = "banner-comparacion coinciden";
    bannerComparacion.innerHTML = `
      <strong>Comparación:</strong> ${escaparTexto(c.mensaje)}
      ${c.palabras_comunes.length ? `<div class="chips">Detectadas por ambos modelos: ${c.palabras_comunes.map(p => `<span class="chip comun">${escaparTexto(nombreVisible(p))}</span>`).join("")}</div>` : ""}
      ${c.solo_lstm.length ? `<div class="chips">Solo las detectó el LSTM: ${c.solo_lstm.map(p => `<span class="chip">${escaparTexto(nombreVisible(p))}</span>`).join("")}</div>` : ""}
      ${c.solo_st_gcn.length ? `<div class="chips">Solo las detectó el ST-GCN: ${c.solo_st_gcn.map(p => `<span class="chip">${escaparTexto(nombreVisible(p))}</span>`).join("")}</div>` : ""}
    `;
    columnasResultados.className = "columnas-resultados dos";
    columnasResultados.innerHTML =
      renderizarColumna(NOMBRES_MODELO.lstm, datos.lstm, c.palabras_comunes, datos.parametros?.confianza_minima) +
      renderizarColumna(NOMBRES_MODELO.st_gcn, datos.st_gcn, c.palabras_comunes, datos.parametros?.confianza_minima);
  } else {
    bannerComparacion.hidden = true;
    columnasResultados.className = "columnas-resultados";
    columnasResultados.innerHTML = renderizarColumna(NOMBRES_MODELO[datos.modalidad] ?? datos.modalidad, {
      modelo: datos.modalidad,
      palabra_predicha: datos.palabra_predicha,
      confianza: datos.confianza,
      candidatas: datos.candidatas,
      ocurrencias: datos.ocurrencias,
      resumen: datos.resumen,
      ventanas_activas: datos.ventanas_activas,
      tiempo_inferencia_ms: datos.tiempo_procesamiento_ms - datos.tiempo_extraccion_ms,
    }, null, datos.parametros?.confianza_minima);
  }
  columnasResultados.querySelectorAll(".panel-evaluacion").forEach((p) => actualizarPanel(p.dataset.modelo));
  botonExportar.hidden = false;
  notaConfianza.hidden = false;
}

function mostrarError(mensaje) {
  seccionProgreso.hidden = true;
  cajaError.textContent = `Error: ${mensaje}`;
  cajaError.hidden = false;
  cambiarEstado("Error", "error");
}

// Subida con progreso real (fetch no informa el avance de la subida)
function subirVideo(url, formulario) {
  return new Promise((resolver, rechazar) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) {
        rellenoProgreso.style.width = `${Math.round((e.loaded / e.total) * 100)}%`;
        textoPorcentaje.textContent = `${Math.round((e.loaded / e.total) * 100)}%`;
      }
    };
    xhr.onload = () => (xhr.status >= 200 && xhr.status < 300)
      ? resolver(xhr.response)
      : rechazar(new Error(xhr.response?.detail ?? `HTTP ${xhr.status}`));
    xhr.onerror = () => rechazar(new Error("No se pudo conectar con el servidor."));
    xhr.send(formulario);
  });
}

const esperar = (ms) => new Promise((r) => setTimeout(r, ms));

botonAnalizar.addEventListener("click", async () => {
  if (!archivoSeleccionado) return;

  const modelo = selectorModelo.value;
  const vocabulario = vocabularioSeleccionado();
  const formulario = new FormData();
  formulario.append("video", archivoSeleccionado);

  seccionResultado.hidden = false;
  ocultarResultados();
  botonAnalizar.disabled = true;
  cambiarEstado(`Analizando con ${modelo === "comparacion" ? "ambos modelos" : NOMBRES_MODELO[modelo]}`, "procesando");
  mostrarProgreso(0, "subiendo");

  try {
    const url = `/trabajos?modelo=${encodeURIComponent(modelo)}&vocabulario=${vocabulario}&mejores_k=3`;
    let trabajo = await subirVideo(url, formulario);
    const id = trabajo.id_trabajo;
    trabajoActual = id;

    while (trabajoActual === id) {
      if (trabajo.estado === "completado") {
        mostrarResultados(trabajo.resultado);
        cambiarEstado("Completado", "completado");
        break;
      }
      if (trabajo.estado === "error") throw new Error(trabajo.error);
      mostrarProgreso(trabajo.progreso, trabajo.etapa, trabajo.segundos_restantes_estimados, trabajo.palabras_parciales);
      await esperar(800);
      const r = await fetch(`/trabajos/${id}`);
      trabajo = await r.json();
      if (!r.ok) throw new Error(trabajo?.detail ?? "Error al consultar el trabajo");
    }
  } catch (error) {
    mostrarError(error.message);
  } finally {
    botonAnalizar.disabled = !archivoSeleccionado;
  }
});

// ---------------------------------------------------------------------------
// Tema de color: claro (por defecto) u oscuro, recordado en el navegador
// ---------------------------------------------------------------------------
(function configurarTema() {
  const raiz = document.documentElement;
  const boton = document.getElementById("botonTema");
  if (!boton) return;

  function pintarBoton() {
    const oscuro = raiz.dataset.tema === "oscuro";
    boton.querySelector(".icono-tema").textContent = oscuro ? "☀️" : "🌙";
    boton.querySelector(".texto-tema").textContent = oscuro ? "Modo claro" : "Modo oscuro";
    boton.title = oscuro ? "Cambiar al tema claro" : "Cambiar al tema oscuro";
    // Color de la barra de estado del celular, igual a la barra de la aplicación
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.content = oscuro ? "#0a1418" : "#0b3b47";
  }

  boton.addEventListener("click", () => {
    const oscuro = raiz.dataset.tema !== "oscuro";
    if (oscuro) raiz.dataset.tema = "oscuro";
    else delete raiz.dataset.tema;
    try { localStorage.setItem("tema", oscuro ? "oscuro" : "claro"); } catch (e) { /* sin almacenamiento */ }
    pintarBoton();
  });

  pintarBoton();
})();
