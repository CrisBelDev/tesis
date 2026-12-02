// Reconocimiento de señas en tiempo real con la cámara web.
//
// El navegador captura cuadros de la cámara y los envía al servidor (POST /camara/cuadro)
// con su marca de tiempo. El servidor detecta las manos con MediaPipe, remuestrea a 30 FPS,
// evalúa una ventana de 30 cuadros cada 10 y devuelve la traducción acumulada.

(function () {
  const pestanas = document.querySelectorAll(".pestana");
  const modoVideo = document.getElementById("modoVideo");
  const modoCamara = document.getElementById("modoCamara");

  const video = document.getElementById("videoCamara");
  const lienzo = document.getElementById("lienzoPuntos");
  const aviso = document.getElementById("avisoCamara");
  const estadoVivo = document.getElementById("estadoVivo");
  const selector = document.getElementById("selectorModeloCamara");
  const botonCamara = document.getElementById("botonCamara");
  const botonLimpiar = document.getElementById("botonLimpiarCamara");
  const indicador = document.getElementById("indicadorCamara");
  const columnas = document.getElementById("columnasCamara");
  const cajaError = document.getElementById("errorCamara");
  const indManos = document.getElementById("indManos");
  const indCuerpo = document.getElementById("indCuerpo");
  const indFps = document.getElementById("indFps");
  const indLatencia = document.getElementById("indLatencia");
  const indVentanas = document.getElementById("indVentanas");
  const indFpsCamara = document.getElementById("indFpsCamara");
  const indOmitidos = document.getElementById("indOmitidos");
  const diagnosticoFps = document.getElementById("diagnosticoFps");

  const NOMBRES = { lstm: "LSTM Bidireccional", st_gcn: "ST-GCN (grafo)", lstm_v5: "LSTM v5 · manos + rostro y hombros" };
  const ANCHO_ENVIO = 640;          // igual al ancho máximo de procesamiento del servidor
  const CALIDAD_JPEG = 0.8;
  const INTERVALO_MS = 1000 / 30;   // se intenta capturar a 30 cuadros por segundo
  const MAX_EN_VUELO = 2;           // cuadros enviados sin respuesta; si se supera, se omite la captura

  // Conexiones del esqueleto de la mano de MediaPipe (21 puntos)
  const CONEXIONES = [
    [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
  ];

  const lienzoCaptura = document.createElement("canvas");
  const ctxCaptura = lienzoCaptura.getContext("2d");
  const ctxPuntos = lienzo.getContext("2d");

  let flujo = null;
  let sesion = null;          // respuesta de /camara/iniciar
  let activo = false;
  let enVuelo = 0;
  let temporizador = null;
  let latencias = [];
  let estado = {};            // por modelo: { ventana, transcripcion }
  let palabrasVistas = {};    // para animar solo las palabras nuevas
  let confianzaMinima = 0.70;

  const pct = (v) => `${Math.round((v ?? 0) * 100)}%`;
  const escapar = (s) => String(s ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
  // Nombre para mostrar (con tildes y espacios); la etiqueta interna del modelo no cambia.
  const visible = (p) => (typeof PRONUNCIACION !== "undefined" && PRONUNCIACION[p]) || p;
  const nivel = (c) => (c >= 0.85 ? "alto" : c >= confianzaMinima ? "medio" : "bajo");

  // ---------------------------------------------------------------------
  // Pestañas
  // ---------------------------------------------------------------------
  // «Palabras nuevas» usa el módulo de la cámara con la captura sin predicción activada.
  pestanas.forEach((p) => p.addEventListener("click", () => {
    const camara = p.dataset.modo === "camara" || p.dataset.modo === "palabras";
    pestanas.forEach((q) => {
      q.classList.toggle("activa", q === p);
      q.setAttribute("aria-selected", q === p ? "true" : "false");
    });
    modoCamara.hidden = !camara;
    modoVideo.hidden = camara;
    document.querySelectorAll(".titulo-modulo").forEach((t) => { t.hidden = t.dataset.modo !== p.dataset.modo; });
    if (!camara && activo) detener();
    if (camara && !columnas.innerHTML) renderizar();
  }));

  // Estado del sistema en la barra superior (servidor y modelos cargados)
  (function consultarEstado() {
    const marca = document.getElementById("estadoSistema");
    if (!marca) return;
    const pintar = (clase, texto) => {
      marca.className = `estado-sistema ${clase}`;
      marca.querySelector(".texto-estado").textContent = texto;
    };
    fetch("/salud")
      .then((r) => r.json())
      .then((d) => (d.lstm_disponible && d.st_gcn_disponible
        ? pintar("listo", "Modelos listos")
        : pintar("aviso", "Modelos incompletos")))
      .catch(() => pintar("error", "Sin conexión"));
  })();

  // ---------------------------------------------------------------------
  // Interfaz
  // ---------------------------------------------------------------------
  function cambiarIndicador(texto, clase) {
    indicador.textContent = texto;
    indicador.className = `etiqueta-estado ${clase}`;
  }

  function mostrarError(mensaje) {
    cajaError.textContent = `Error: ${mensaje}`;
    cajaError.hidden = false;
  }

  function modelosSeleccionados() {
    const v = sesion?.modalidad ?? selector.value;
    return v === "comparacion" ? ["lstm", "st_gcn"] : [v];
  }

  // En el modo "una seña por pausa" el recuadro grande muestra la palabra del tramo actual
  // (o la última confirmada) y no cambia con cada ventana, por ejemplo al bajar las manos.
  function htmlSenaPorPausa(m, ventana) {
    const lista = estado[m]?.transcripcion ?? [];
    const ultima = lista[lista.length - 1];
    const r = ventana.activa ? ventana.modelos[m] : null;
    const lineaVentana = r
      ? `<div class="ventana-cruda">Último segundo: ${escapar(visible(r.etiqueta))} (${pct(r.confianza)})</div>`
      : "";
    if (ventana.activa && !(ultima?.provisional)) {
      return `<div class="sena-actual"><div class="palabra-destacada tenue">Señando…</div>
        <div class="confianza-destacada">La palabra aparecerá cuando supere la confianza mínima</div>${lineaVentana}</div>`;
    }
    if (!ultima) {
      return `<div class="sena-actual"><div class="palabra-destacada tenue">Esperando una seña</div>
        <div class="confianza-destacada">Levanta las manos y realiza una seña</div></div>`;
    }
    const estadoTexto = ultima.provisional
      ? "Se confirmará cuando bajes las manos"
      : "Confirmada · baja las manos y haz la siguiente seña";
    return `
      <div class="sena-actual">
        <div class="palabra-destacada${ultima.provisional ? " provisional" : ""}">${escapar(visible(ultima.palabra))}</div>
        <div class="confianza-destacada">Confianza: <strong>${pct(ultima.confianza)}</strong> · ${estadoTexto}</div>
        <div class="fondo-barra barra-confianza ${nivel(ultima.confianza)}"><div class="relleno-barra" style="width:${pct(ultima.confianza)}"></div></div>
        ${lineaVentana}
      </div>`;
  }

  // Modo evaluación: la seña se graba mientras haya manos en el encuadre; al bajarlas se valida
  // y el recuadro vuelve a quedar listo para la siguiente repetición.
  function htmlSenaEvaluacion(m) {
    if (modoCaptura()) {
      const palabra = escapar(palabraNuevaActual());
      if (segEstado?.abierto) {
        return `<div class="sena-actual"><div class="palabra-destacada provisional">Grabando «${palabra}»…</div>
          <div class="confianza-destacada">Baja las manos cuando termines · el modelo no predice en este modo</div></div>`;
      }
      return `<div class="sena-actual"><div class="palabra-destacada tenue">${capturasSesion ? "Listo · repite" : "Haz la seña"} «${palabra}»</div>
        <div class="confianza-destacada">${escapar(progresoCaptura.textContent || "Captura de palabra nueva")}</div></div>`;
    }
    if (segEstado?.abierto) {
      return `<div class="sena-actual"><div class="palabra-destacada provisional">Grabando tu seña…</div>
        <div class="confianza-destacada">Baja las manos cuando termines</div></div>`;
    }
    const u = ultimoResultado;
    const linea = u
      ? `<div class="ventana-cruda">Última: ${escapar(visible(u.realizada ?? ""))} → el modelo dijo «${u.palabra ? escapar(visible(u.palabra)) : "nada"}»` +
        `${u.confianza != null ? " (" + pct(u.confianza) + ")" : ""} ${u.acierto ? "✓" : "✕"}</div>`
      : "";
    return `<div class="sena-actual"><div class="palabra-destacada tenue">${u ? "Listo · haz la siguiente seña" : "Haz la seña"}</div>
      <div class="confianza-destacada">Empieza a grabar cuando aparece una mano y se valida al bajarlas</div>${linea}</div>`;
  }

  function htmlSenaActual(m) {
    const ventana = estado[m]?.ventana;
    if (!activo && !ventana) {
      return `<div class="sena-actual"><div class="palabra-destacada tenue">—</div></div>`;
    }
    if (!ventana) {
      return `<div class="sena-actual"><div class="palabra-destacada tenue">Preparando…</div>
        <div class="confianza-destacada">Reuniendo el primer segundo de cuadros</div></div>`;
    }
    if (interruptorEvaluacion.checked) return htmlSenaEvaluacion(m);
    if (interruptorPausa.checked) return htmlSenaPorPausa(m, ventana);
    if (!ventana.activa) {
      return `<div class="sena-actual"><div class="palabra-destacada tenue">Sin seña</div>
        <div class="confianza-destacada">No hay manos en al menos el 40&nbsp;% del último segundo</div></div>`;
    }
    const r = ventana.modelos[m];
    const supera = r.confianza >= confianzaMinima;
    const otras = r.candidatas.slice(1).map((c) =>
      `<div class="candidata-item"><span class="cand-nombre">${escapar(visible(c.etiqueta))}</span><strong>${pct(c.confianza)}</strong></div>`).join("");
    return `
      <div class="sena-actual">
        <div class="palabra-destacada${supera ? "" : " tenue"}">${escapar(visible(r.etiqueta))}</div>
        <div class="confianza-destacada">Confianza: <strong>${pct(r.confianza)}</strong>${supera ? "" : " (por debajo del mínimo)"}</div>
        <div class="fondo-barra barra-confianza ${nivel(r.confianza)}"><div class="relleno-barra" style="width:${pct(r.confianza)}"></div></div>
        ${otras ? `<div class="candidatas-comp"><span>Otras posibilidades:</span>${otras}</div>` : ""}
      </div>`;
  }

  // ---------------------------------------------------------------------
  // Lectura en voz alta (síntesis de voz del navegador, sin conexión a internet)
  // ---------------------------------------------------------------------
  const interruptorVoz = document.getElementById("interruptorVoz");
  const VOZ_DISPONIBLE = "speechSynthesis" in window;
  // Pronunciación correcta de las etiquetas del vocabulario (las clases no llevan tildes).
  const PRONUNCIACION = {
    "buenos dias": "buenos días", mama: "mamá", papa: "papá", porfavor: "por favor", si: "sí",
    "como estas": "cómo estás", "mas o menos": "más o menos",
  };
  let vozEspanol = null;
  let palabrasLeidas = new Set();

  function elegirVoz() {
    const voces = speechSynthesis.getVoices().filter((v) => v.lang?.toLowerCase().startsWith("es"));
    const preferencia = ["es-bo", "es-419", "es-us", "es-mx", "es-es"];
    vozEspanol = preferencia.map((p) => voces.find((v) => v.lang.toLowerCase() === p)).find(Boolean) ?? voces[0] ?? null;
  }

  if (VOZ_DISPONIBLE) {
    elegirVoz();
    speechSynthesis.addEventListener?.("voiceschanged", elegirVoz);
    try { interruptorVoz.checked = localStorage.getItem("leerEnVozAlta") === "si"; } catch (e) { /* sin almacenamiento */ }
  } else {
    interruptorVoz.disabled = true;
    interruptorVoz.closest("label").classList.add("no-disponible");
    interruptorVoz.closest("label").title = "Este navegador no permite la síntesis de voz";
  }

  let segEstado = null;          // estado del segmento (seña) que informa el servidor
  let segUltimoId = 0;           // último segmento recibido
  let colaSegmentos = [];        // señas terminadas pendientes de validar o guardar
  let ultimoResultado = null;    // última seña validada (se muestra en «Seña actual»)
  const claveOcurrencia = (o) => `${o.palabra}@${o.tiempo_inicio}`;

  // Se marcan como ya leídas las palabras confirmadas hasta ahora (al activar la voz o al
  // cambiar de sesión), para leer solo las que se confirmen a partir de este momento.
  function marcarLeidas() {
    palabrasLeidas = new Set();
    const m = modelosSeleccionados()[0];
    for (const o of estado[m]?.transcripcion ?? []) if (!o.provisional) palabrasLeidas.add(claveOcurrencia(o));
  }

  function decir(texto) {
    const enunciado = new SpeechSynthesisUtterance(texto);
    enunciado.lang = vozEspanol?.lang ?? "es-419";
    if (vozEspanol) enunciado.voice = vozEspanol;
    enunciado.rate = 1.0;
    speechSynthesis.speak(enunciado);
  }

  // En el modo de comparación se lee la traducción de la LSTM (modelo por defecto del prototipo).
  function leerNuevas() {
    if (!VOZ_DISPONIBLE || !interruptorVoz.checked) return;
    const m = modelosSeleccionados()[0];
    for (const o of estado[m]?.transcripcion ?? []) {
      const clave = claveOcurrencia(o);
      if (o.provisional || palabrasLeidas.has(clave)) continue;
      palabrasLeidas.add(clave);
      decir(PRONUNCIACION[o.palabra] ?? o.palabra);
    }
  }

  interruptorVoz.addEventListener("change", () => {
    try { localStorage.setItem("leerEnVozAlta", interruptorVoz.checked ? "si" : "no"); } catch (e) { /* sin almacenamiento */ }
    if (interruptorVoz.checked) {
      marcarLeidas();
      decir("Lectura en voz alta activada");
    } else {
      speechSynthesis.cancel();
    }
  });

  // ---------------------------------------------------------------------
  // Modo "una seña por pausa"
  // ---------------------------------------------------------------------
  // Siempre activo: el control ya no se muestra en la interfaz (se ignora lo guardado antes).
  const interruptorPausa = document.getElementById("interruptorPausa");
  interruptorPausa.checked = true;

  interruptorPausa.addEventListener("change", async () => {
    try { localStorage.setItem("unaSenaPorPausa", interruptorPausa.checked ? "si" : "no"); } catch (e) { /* sin almacenamiento */ }
    if (!activo || !sesion?.id_sesion) { renderizar(); return; }
    try {
      // El servidor recalcula la traducción de toda la sesión con el modo elegido.
      const resp = await fetch(`/camara/configurar?id_sesion=${sesion.id_sesion}&una_sena_por_pausa=${interruptorPausa.checked}`, { method: "POST" });
      const datos = await resp.json();
      if (!resp.ok) throw new Error(datos?.detail ?? `HTTP ${resp.status}`);
      for (const m of Object.keys(datos.transcripcion)) {
        estado[m] = { ventana: estado[m]?.ventana, transcripcion: datos.transcripcion[m] };
      }
      marcarLeidas();   // no volver a leer en voz alta las palabras ya mostradas
      renderizar();
    } catch (error) {
      mostrarError(error.message);
    }
  });

  function htmlTranscripcion(m) {
    const lista = estado[m]?.transcripcion ?? [];
    if (lista.length === 0) {
      return '<div class="transcripcion-vivo"><span class="texto-vacio-vivo">Aún no se reconoció ninguna palabra.</span></div>';
    }
    palabrasVistas[m] ??= new Set();
    const chips = lista.map((o) => {
      const clave = `${o.palabra}@${o.tiempo_inicio}`;
      const nueva = !palabrasVistas[m].has(clave);
      palabrasVistas[m].add(clave);
      return `<span data-palabra="${escapar(o.palabra)}" class="chip${o.provisional ? " provisional" : ""}${nueva ? " nueva" : ""}"
        title="${o.provisional ? "Provisional: puede cambiar con la siguiente ventana" : "Confirmada"}">${escapar(visible(o.palabra))}<small>${pct(o.confianza)}</small></span>`;
    }).join("");
    return `<div class="transcripcion-vivo">${chips}</div>`;
  }

  // Subtítulos sobre la cámara: las últimas palabras traducidas, para no tener que bajar a la
  // tarjeta de la traducción (sobre todo en el celular). La más reciente va grande.
  // Se desvanecen unos segundos después de la última palabra y vuelven con la siguiente.
  const subtitulos = document.getElementById("subtitulosCamara");
  const DURACION_SUBTITULO_MS = 5000;
  let ultimaClaveSubtitulo = null;
  let temporizadorSubtitulo = null;

  function pintarSubtitulos(m) {
    if (!subtitulos) return;
    const lista = m ? (estado[m]?.transcripcion ?? []) : [];
    if (!lista.length) {
      clearTimeout(temporizadorSubtitulo);
      subtitulos.hidden = true;
      subtitulos.innerHTML = "";
      subtitulos.classList.remove("desvanecido");
      ultimaClaveSubtitulo = null;
      return;
    }
    const ultimas = lista.slice(-4);
    const ultima = ultimas[ultimas.length - 1];
    const clave = claveOcurrencia(ultima) + (ultima.provisional ? "?" : "");
    const anteriores = ultimas.slice(0, -1).filter((o) => !o.provisional)
      .map((o) => `<span class="sub-anterior">${escapar(visible(o.palabra))}</span>`).join("");
    subtitulos.innerHTML = `${anteriores}<span class="sub-actual${ultima.provisional ? " provisional" : ""}` +
      `${clave !== ultimaClaveSubtitulo ? " nueva" : ""}">${escapar(visible(ultima.palabra))}` +
      `<small>${pct(ultima.confianza)}</small></span>`;
    if (clave !== ultimaClaveSubtitulo) {
      // Palabra nueva (o confirmada): se muestra y empieza de nuevo la cuenta para desvanecerse
      clearTimeout(temporizadorSubtitulo);
      subtitulos.classList.remove("desvanecido");
      temporizadorSubtitulo = setTimeout(() => subtitulos.classList.add("desvanecido"), DURACION_SUBTITULO_MS);
    }
    ultimaClaveSubtitulo = clave;
    subtitulos.hidden = false;
  }

  function renderizar() {
    if (document.body.classList.contains("modo-palabras")) {
      pintarSubtitulos(null);
      // Captura de palabras nuevas: solo el estado de la seña, sin modelos ni traducción
      columnas.className = "columnas-resultados";
      columnas.innerHTML = `<div class="columna-modelo"><div class="tarjeta-destacada">
        <span class="subtitulo-destacado">Seña en captura</span>${htmlSenaActual(modelosSeleccionados()[0])}</div></div>`;
      return;
    }
    const modelos = modelosSeleccionados();
    columnas.className = `columnas-resultados${modelos.length > 1 ? " dos" : ""}`;
    columnas.innerHTML = modelos.map((m) => `
      <div class="columna-modelo">
        <div class="cabecera-card-comp">
          <span class="badge-comp ${m === "st_gcn" ? "stgcn" : "lstm"}">${NOMBRES[m]}</span>
        </div>
        <div class="tarjeta-destacada">
          <span class="subtitulo-destacado">${interruptorPausa.checked ? "Seña actual" : "Seña en el último segundo"}</span>
          ${htmlSenaActual(m)}
        </div>
        <h3>Traducción</h3>
        ${htmlTranscripcion(m)}
      </div>`).join("");
    pintarSubtitulos(modelos[0]);
  }

  function dibujarPuntos(puntos) {
    const w = video.videoWidth || 640;
    const h = video.videoHeight || 480;
    if (lienzo.width !== w || lienzo.height !== h) {
      lienzo.width = w;
      lienzo.height = h;
    }
    ctxPuntos.clearRect(0, 0, w, h);
    if (!puntos) return;
    const pose = puntos.pose;
    if (pose) {
      const visible = (q) => (q[2] ?? 1) >= 0.5;
      ctxPuntos.strokeStyle = "rgba(201, 162, 39, 0.9)";
      ctxPuntos.fillStyle = "#C9A227";
      ctxPuntos.lineWidth = Math.max(1.5, w / 360);
      ctxPuntos.beginPath();
      for (const [a, b] of CONEXIONES_POSE) {
        if (!visible(pose[a]) || !visible(pose[b])) continue;
        ctxPuntos.moveTo(pose[a][0] * w, pose[a][1] * h);
        ctxPuntos.lineTo(pose[b][0] * w, pose[b][1] * h);
      }
      ctxPuntos.stroke();
      for (const q of pose) {
        if (!visible(q)) continue;
        ctxPuntos.beginPath();
        ctxPuntos.arc(q[0] * w, q[1] * h, Math.max(2, w / 240), 0, Math.PI * 2);
        ctxPuntos.fill();
      }
    }
    for (const [lado, color] of [["izquierda", "#22c55e"], ["derecha", "#6366f1"]]) {
      const p = puntos[lado];
      if (!p) continue;
      ctxPuntos.strokeStyle = color;
      ctxPuntos.fillStyle = color;
      ctxPuntos.lineWidth = Math.max(2, w / 260);
      ctxPuntos.beginPath();
      for (const [a, b] of CONEXIONES) {
        ctxPuntos.moveTo(p[a][0] * w, p[a][1] * h);
        ctxPuntos.lineTo(p[b][0] * w, p[b][1] * h);
      }
      ctxPuntos.stroke();
      for (const [x, y] of p) {
        ctxPuntos.beginPath();
        ctxPuntos.arc(x * w, y * h, Math.max(2.5, w / 200), 0, Math.PI * 2);
        ctxPuntos.fill();
      }
    }
  }

  function mostrarManos(izquierda, derecha, cuerpo) {
    const n = (izquierda ? 1 : 0) + (derecha ? 1 : 0);
    indManos.textContent = n === 0 ? "ninguna" : n === 1 ? "1" : "2";
    if (indCuerpo) indCuerpo.textContent = cuerpo ? "sí" : "no";
  }

  function actualizar(r) {
    if (!activo || r.estado === "descartado") return;
    // Con detección en el navegador el esqueleto ya se dibujó al instante, sin esperar al servidor.
    if (!detectaNavegador()) {
      mostrarManos(r.manos.izquierda, r.manos.derecha, r.cuerpo);
      dibujarPuntos(r.puntos);
    }

    const textos = {
      recopilando: `Recopilando cuadros (${r.cuadros_en_bufer}/30)`,
      reposo: "Esperando una seña",
      senando: "Señando",
    };
    estadoVivo.hidden = false;
    estadoVivo.textContent = textos[r.estado] ?? r.estado;
    estadoVivo.className = `estado-vivo ${r.estado}`;
    // El servidor ignora las manos si no se ve a la persona (p. ej. el celular demasiado cerca)
    const avisosEncuadre = {
      sin_cuerpo: "Aléjate: deben verse los hombros",
      muy_cerca: "Muy cerca · aléjate un poco",
    };
    if (avisosEncuadre[r.encuadre]) {
      estadoVivo.textContent = avisosEncuadre[r.encuadre];
      estadoVivo.className = "estado-vivo encuadre";
    }

    if (r.segmento) {
      const abiertoAntes = segEstado?.abierto;
      segEstado = r.segmento;
      const u = r.segmento.ultimo;
      if (u && u.id > segUltimoId) {
        segUltimoId = u.id;
        if (interruptorEvaluacion.checked) colaSegmentos.push(u);
      }
      if (interruptorEvaluacion.checked && (abiertoAntes !== r.segmento.abierto || colaSegmentos.length)) renderizar();
      revisarEvaluacion();
    }

    if (r.nueva_ventana) {
      for (const m of modelosSeleccionados()) {
        estado[m] = { ventana: r.ventana, transcripcion: r.transcripcion?.[m] ?? [] };
      }
      indVentanas.textContent = r.ventanas_evaluadas ?? 0;
      renderizar();
      leerNuevas();
      revisarEvaluacion();
    }
    vigilarGrabacion(r.estado);
  }

  // ---------------------------------------------------------------------
  // Captura y envío
  // ---------------------------------------------------------------------
  // Si el navegador lo permite, se envía cada cuadro nuevo de la cámara exactamente una vez
  // (requestVideoFrameCallback). Si no, se muestrea el video a 30 Hz con un temporizador.
  const USAR_RVFC = "requestVideoFrameCallback" in HTMLVideoElement.prototype;

  function procesarCuadroActual() {
    if (pendiente) return;   // cámara en pausa mientras se evalúa una seña
    if (detectaNavegador()) detectarEnNavegador();
    else enviarCuadro();
  }

  function alCuadroNuevo() {
    if (!activo) return;
    video.requestVideoFrameCallback(alCuadroNuevo);
    contadores.camara++;
    procesarCuadroActual();
  }

  function capturar() {
    if (!activo) return;
    if (USAR_RVFC) {
      video.requestVideoFrameCallback(alCuadroNuevo);
      return;
    }
    temporizador = setTimeout(capturar, INTERVALO_MS);
    procesarCuadroActual();
  }

  // ---------------------------------------------------------------------
  // Detección de manos en el navegador (MediaPipe Tasks con WebGL)
  //
  // Se evaluó con los 273 videos de prueba: a 30 cuadros/s la exactitud por video fue 80,6 %
  // frente a 81,7 % del detector del servidor (McNemar p = 0,51, sin diferencia significativa).
  // Esta versión de MediaPipe nombra las manos al revés que la del entrenamiento: su "Left"
  // corresponde a la mano "Right" del entrenamiento, por eso se intercambian.
  // ---------------------------------------------------------------------
  const selectorDeteccion = document.getElementById("selectorDeteccion");
  const indDetector = document.getElementById("indDetector");
  const MAX_EN_VUELO_LANDMARKS = 4;   // los landmarks pesan ~3 KB: se permiten más envíos en curso
  let landmarker = null;
  let poseLandmarker = null;          // rostro y hombros (BlazePose full); opcional
  let cargaLandmarker = null;
  // Puntos de BlazePose que se envían (mismo orden que INDICES_POSE del servidor): nariz, ojos,
  // orejas, comisuras de la boca, hombros y codos.
  const INDICES_POSE = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14];
  const CONEXIONES_POSE = [[3, 1], [1, 0], [0, 2], [2, 4], [5, 6], [7, 8], [7, 9], [8, 10]];
  let delegadoNavegador = null;       // "GPU" o "CPU"
  let ultimoTsDeteccion = 0;

  // Detección en el navegador por defecto (el selector ya no se muestra); si no se puede cargar
  // MediaPipe web, prepararDeteccion() pasa sola al servidor.
  selectorDeteccion.value = "navegador";

  const detectaNavegador = () => selectorDeteccion.value === "navegador" && landmarker !== null;

  function pintarDetector() {
    indDetector.textContent = detectaNavegador() ? `navegador (${delegadoNavegador})` : "servidor";
  }

  function cargarLandmarker() {
    if (landmarker) return Promise.resolve(landmarker);
    cargaLandmarker ??= (async () => {
      const { FilesetResolver, HandLandmarker, PoseLandmarker } = await import("/estaticos/mediapipe/vision_bundle.mjs");
      const archivos = await FilesetResolver.forVisionTasks("/estaticos/mediapipe/wasm");
      // Mismos umbrales que el detector del entrenamiento (0,5).
      const opciones = (delegate) => ({
        baseOptions: { modelAssetPath: "/modelos/hand_landmarker.task", delegate },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      try {
        landmarker = await HandLandmarker.createFromOptions(archivos, opciones("GPU"));
        delegadoNavegador = "GPU";
      } catch (errorGpu) {
        console.warn("MediaPipe en GPU no disponible; se usa la CPU del navegador.", errorGpu);
        landmarker = await HandLandmarker.createFromOptions(archivos, opciones("CPU"));
        delegadoNavegador = "CPU";
      }
      // Rostro y hombros: no se usan en la predicción actual; se guardan en las muestras.
      const opcionesPose = (delegate) => ({
        baseOptions: { modelAssetPath: "/modelos/pose_landmarker_full.task", delegate },
        runningMode: "VIDEO",
        numPoses: 1,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      try {
        poseLandmarker = await PoseLandmarker.createFromOptions(archivos, opcionesPose(delegadoNavegador));
      } catch (errorPose) {
        console.warn("No se pudo cargar MediaPipe Pose; se registran solo las manos.", errorPose);
        poseLandmarker = null;
      }
      return landmarker;
    })().catch((error) => {
      cargaLandmarker = null;
      throw error;
    });
    return cargaLandmarker;
  }

  // Si se elige el navegador y no se puede cargar MediaPipe web, se vuelve al servidor.
  async function prepararDeteccion() {
    if (selectorDeteccion.value !== "navegador") { pintarDetector(); return; }
    indDetector.textContent = "cargando…";
    try {
      await cargarLandmarker();
    } catch (error) {
      console.error(error);
      selectorDeteccion.value = "servidor";
      mostrarError("No se pudo cargar MediaPipe en el navegador; se usa la detección en el servidor. " + (error?.message ?? ""));
    }
    pintarDetector();
  }

  selectorDeteccion.addEventListener("change", async () => {
    try { localStorage.setItem("deteccionManos", selectorDeteccion.value); } catch (e) { /* sin almacenamiento */ }
    await prepararDeteccion();
    reiniciarDiagnostico();
    if (activo) temporizadorFps = setInterval(actualizarDiagnostico, 1000);
  });

  function detectarEnNavegador() {
    if (video.readyState < 2 || !video.videoWidth) return;
    let t = performance.now();
    if (t <= ultimoTsDeteccion) t = ultimoTsDeteccion + 0.1;   // MediaPipe exige tiempos crecientes
    ultimoTsDeteccion = t;

    const r = landmarker.detectForVideo(video, t);
    let izquierda = null, derecha = null;
    const lados = r.handedness ?? r.handednesses ?? [];
    (r.landmarks ?? []).forEach((lm, i) => {
      const nombre = lados[i]?.[0]?.categoryName;
      const puntos = lm.map((q) => [q.x, q.y, q.z]);
      if (nombre === "Right" && !izquierda) izquierda = puntos;       // convención del entrenamiento
      else if (nombre === "Left" && !derecha) derecha = puntos;
    });
    let pose = null;
    if (poseLandmarker) {
      const rp = poseLandmarker.detectForVideo(video, t);
      const lm = rp.landmarks?.[0];
      if (lm) pose = INDICES_POSE.map((i) => [lm[i].x, lm[i].y, lm[i].z, lm[i].visibility ?? 0]);
    }
    contadores.procesados++;
    mostrarManos(izquierda, derecha, pose !== null);
    dibujarPuntos({ izquierda, derecha, pose: pose && pose.map((q) => [q[0], q[1], q[3]]) });

    contadores.intentos++;
    if (enVuelo >= MAX_EN_VUELO_LANDMARKS) { contadores.omitidos++; return; }
    const idSesion = sesion.id_sesion;
    const inicio = performance.now();
    enVuelo++;
    fetch(`/camara/landmarks?id_sesion=${idSesion}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ t: Number(t.toFixed(1)), izquierda, derecha, pose }),
    })
      .then(async (resp) => {
        const datos = await resp.json();
        if (!resp.ok) throw new Error(datos?.detail ?? `HTTP ${resp.status}`);
        if (sesion?.id_sesion !== idSesion) return;
        latencias.push(performance.now() - inicio);
        if (latencias.length > 30) latencias.shift();
        indLatencia.textContent = `${Math.round(latencias.reduce((a, b) => a + b, 0) / latencias.length)} ms`;
        actualizar(datos);
      })
      .catch((error) => {
        if (activo && sesion?.id_sesion === idSesion) {
          mostrarError(error.message);
          detener();
        }
      })
      .finally(() => { enVuelo--; });
  }

  // ---------------------------------------------------------------------
  // Diagnóstico de cuadros por segundo: ¿el límite es la cámara o el servidor?
  // ---------------------------------------------------------------------
  let contadores = { camara: 0, intentos: 0, omitidos: 0, procesados: 0 };
  let historialFps = [];       // últimos segundos: { camara, procesados, intentos, omitidos }
  let temporizadorFps = null;

  function fpsConfiguradoCamara() {
    return flujo?.getVideoTracks()[0]?.getSettings?.().frameRate ?? null;
  }

  function actualizarDiagnostico() {
    historialFps.push(contadores);
    contadores = { camara: 0, intentos: 0, omitidos: 0, procesados: 0 };
    if (historialFps.length > 5) historialFps.shift();
    const suma = (k) => historialFps.reduce((a, s) => a + s[k], 0);
    const seg = historialFps.length;
    const camara = USAR_RVFC ? suma("camara") / seg : fpsConfiguradoCamara();
    const procesados = suma("procesados") / seg;
    const intentos = suma("intentos");
    const omitidos = intentos ? suma("omitidos") / intentos : 0;

    indFpsCamara.textContent = camara ? camara.toFixed(0) : "—";
    indFps.textContent = procesados.toFixed(0);
    indOmitidos.textContent = `${Math.round(omitidos * 100)} %`;

    if (seg < 3 || !camara) return;     // se espera a tener unos segundos de medición
    const configurado = fpsConfiguradoCamara();
    let texto, clase = "aviso";
    if (camara < 20) {
      texto = `El límite es la cámara: entrega solo ${camara.toFixed(0)} cuadros/s` +
        (configurado ? ` (pedidos: ${Math.round(configurado)})` : "") +
        ". Suele deberse a poca luz: ilumina tu rostro y tus manos.";
    } else if (detectaNavegador() && procesados < camara * 0.8) {
      texto = `El límite es el navegador: la cámara da ${camara.toFixed(0)} cuadros/s y MediaPipe (${delegadoNavegador}) ` +
        `procesa ${procesados.toFixed(0)}.` + (procesados < 25
          ? " Por debajo de ~25 cuadros/s la detección en el navegador reconoce peor; prueba la detección en el servidor."
          : "");
      clase = procesados >= 25 ? "ok" : "aviso";
    } else if (detectaNavegador()) {
      texto = `Sin pérdidas: la cámara y MediaPipe en el navegador (${delegadoNavegador}) van a ${procesados.toFixed(0)} cuadros/s.`;
      clase = "ok";
    } else if (procesados < camara * 0.8 && procesados >= 15) {
      // Caso normal en CPU: MediaPipe tarda ~50 ms por cuadro. No afecta el reconocimiento.
      texto = `Funcionando bien: la cámara da ${camara.toFixed(0)} cuadros/s y se procesan ${procesados.toFixed(0)} ` +
        "(la detección de manos en CPU tarda unos 50 ms por cuadro). Es suficiente: el servidor remuestrea a 30 cuadros/s, " +
        "igual que con los videos del corpus de 15 a 25 cuadros/s.";
      clase = "ok";
    } else if (procesados < camara * 0.8) {
      texto = `El límite es el servidor: la cámara da ${camara.toFixed(0)} cuadros/s, pero solo se procesan ` +
        `${procesados.toFixed(0)}` + (sesion?.modalidad === "comparacion"
          ? ". Comparar ambos modelos usa más CPU; prueba solo con LSTM."
          : ". Cierra otros programas que usen mucha CPU.");
    } else {
      texto = `Sin pérdidas: la cámara y el servidor van a ${procesados.toFixed(0)} cuadros/s.`;
      clase = "ok";
    }
    if (clase === "aviso") texto += " El reconocimiento sigue funcionando: el servidor remuestrea a 30 cuadros/s.";
    diagnosticoFps.textContent = texto;
    diagnosticoFps.className = `diagnostico-fps ${clase}`;
    diagnosticoFps.hidden = false;
  }

  function reiniciarDiagnostico() {
    clearInterval(temporizadorFps);
    contadores = { camara: 0, intentos: 0, omitidos: 0, procesados: 0 };
    historialFps = [];
    diagnosticoFps.hidden = true;
    indFpsCamara.textContent = "—";
    indOmitidos.textContent = "0 %";
  }

  function enviarCuadro() {
    if (video.readyState < 2 || !video.videoWidth) return;
    contadores.intentos++;
    if (enVuelo >= MAX_EN_VUELO) {
      contadores.omitidos++;
      return;
    }

    const escala = Math.min(1, ANCHO_ENVIO / video.videoWidth);
    lienzoCaptura.width = Math.round(video.videoWidth * escala);
    lienzoCaptura.height = Math.round(video.videoHeight * escala);
    const t = performance.now();
    ctxCaptura.drawImage(video, 0, 0, lienzoCaptura.width, lienzoCaptura.height);
    const idSesion = sesion.id_sesion;
    enVuelo++;

    lienzoCaptura.toBlob(async (blob) => {
      const inicio = performance.now();
      try {
        if (!blob || !activo || sesion?.id_sesion !== idSesion) return;
        const resp = await fetch(`/camara/cuadro?id_sesion=${idSesion}&t=${t.toFixed(1)}`, {
          method: "POST",
          headers: { "Content-Type": "image/jpeg" },
          body: blob,
        });
        const datos = await resp.json();
        if (!resp.ok) throw new Error(datos?.detail ?? `HTTP ${resp.status}`);
        if (sesion?.id_sesion !== idSesion) return;
        latencias.push(performance.now() - inicio);
        if (latencias.length > 30) latencias.shift();
        indLatencia.textContent = `${Math.round(latencias.reduce((a, b) => a + b, 0) / latencias.length)} ms`;
        if (datos.estado !== "descartado") contadores.procesados++;
        actualizar(datos);
      } catch (error) {
        if (activo && sesion?.id_sesion === idSesion) {
          mostrarError(error.message);
          detener();
        }
      } finally {
        enVuelo--;
      }
    }, "image/jpeg", CALIDAD_JPEG);
  }

  async function nuevaSesion() {
    const resp = await fetch("/camara/iniciar", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      // El modelo v5 mide la mano respecto al rostro y los hombros: necesita la relación ancho/alto
      body: JSON.stringify({ modelo: selector.value, una_sena_por_pausa: interruptorPausa.checked,
                             vocabulario: window.vocabularioSeleccionado?.() ?? null,
                             aspecto: video.videoWidth && video.videoHeight ? video.videoWidth / video.videoHeight : null }),
    });
    const datos = await resp.json();
    if (!resp.ok) throw new Error(datos?.detail ?? `HTTP ${resp.status}`);
    sesion = datos;
    // Cada modelo tiene su vocabulario (la v5 suma «gracias» y «lejos»): la evaluación usa el de la sesión.
    if (datos.clases?.length) {
      clasesEvaluacion = datos.clases;
      listaSenasObjetivo.innerHTML = clasesEvaluacion.map((c) => `<option value="${escapar(nombreVisible(c))}"></option>`).join("");
    }
    evaluadas = new Set();
    segEstado = null;
    segUltimoId = 0;
    colaSegmentos = [];
    ultimoResultado = null;
    confianzaMinima = datos.parametros?.confianza_minima ?? 0.70;
    estado = {};
    palabrasVistas = {};
    palabrasLeidas = new Set();
    latencias = [];
    indVentanas.textContent = "0";
  }

  async function iniciar() {
    cajaError.hidden = true;
    if (!navigator.mediaDevices?.getUserMedia) {
      mostrarError("Este navegador no permite usar la cámara. Abre la página desde http://localhost:8050 en Chrome, Edge o Firefox.");
      return;
    }
    botonCamara.disabled = true;
    cambiarIndicador("Encendiendo cámara…", "procesando");
    try {
      flujo = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 },
                 facingMode: { ideal: camaraTrasera ? "environment" : "user" } },
        audio: false,
      });
      video.srcObject = flujo;
      pintarOrientacion();
      revisarVariasCamaras();
      await video.play();
      await prepararDeteccion();
      await nuevaSesion();
      await refrescarConteos();
      capturasSesion = 0;
      await sincronizarCaptura();
      aviso.hidden = true;
      activo = true;
      botonCamara.textContent = "Detener cámara";
      cambiarIndicador(`En vivo · ${selector.value === "comparacion" ? "ambos modelos" : NOMBRES[selector.value]}`, "completado");
      renderizar();
      reiniciarDiagnostico();
      temporizadorFps = setInterval(actualizarDiagnostico, 1000);
      capturar();
      iniciarGrabacion();
    } catch (error) {
      const mensaje = error.name === "NotAllowedError"
        ? "Se denegó el permiso para usar la cámara. Habilítalo en la barra de direcciones del navegador."
        : error.name === "NotFoundError" ? "No se encontró ninguna cámara conectada." : error.message;
      mostrarError(mensaje);
      apagarCamara();
      cambiarIndicador("Cámara apagada", "en-espera");
    } finally {
      botonCamara.disabled = false;
    }
  }

  function apagarCamara() {
    flujo?.getTracks().forEach((t) => t.stop());
    flujo = null;
    video.srcObject = null;
    aviso.hidden = false;
    estadoVivo.hidden = true;
    ctxPuntos.clearRect(0, 0, lienzo.width, lienzo.height);
  }

  async function detener() {
    activo = false;
    if (pendiente) reanudar();   // cierra la evaluación abierta (sin registrarla)
    cortarClip();
    clearTimeout(temporizador);
    clearInterval(temporizadorFps);
    apagarCamara();
    botonCamara.textContent = "Iniciar cámara";
    cambiarIndicador("Cámara apagada", "en-espera");
    indManos.textContent = "—";
    indFps.textContent = "—";
    indFpsCamara.textContent = "—";
    indLatencia.textContent = "—";
    diagnosticoFps.hidden = true;
    const id = sesion?.id_sesion;
    if (!id) return;
    try {
      // La transcripción final confirma las palabras que quedaban provisionales.
      const resp = await fetch(`/camara/finalizar?id_sesion=${id}`, { method: "POST" });
      const datos = await resp.json();
      if (datos.transcripcion) {
        for (const m of Object.keys(datos.transcripcion)) {
          estado[m] = { ventana: estado[m]?.ventana, transcripcion: datos.transcripcion[m] };
        }
      }
    } catch (e) { /* el servidor libera la sesión por inactividad */ }
    renderizar();
    leerNuevas();   // palabras que quedaban provisionales y se confirmaron al detener
  }

  botonCamara.addEventListener("click", () => (activo ? detener() : iniciar()));

  // ---------------------------------------------------------------------
  // Cámara frontal o trasera
  // ---------------------------------------------------------------------
  // Con la trasera, quien oye apunta el celular a la persona que hace las señas. El modelo
  // recibe siempre la imagen original de la cámara (sin espejo), así que reconoce igual con las
  // dos; solo la vista de la frontal se muestra en espejo, que es más natural para uno mismo.
  const botonVoltear = document.getElementById("botonVoltearCamara");
  const marcoCamara = video.closest(".marco-camara");
  let camaraTrasera = false;
  try { camaraTrasera = localStorage.getItem("camaraTrasera") === "si"; } catch (e) { /* sin almacenamiento */ }

  function pintarOrientacion() {
    marcoCamara.classList.toggle("camara-trasera", camaraTrasera);
    const destino = camaraTrasera ? "la cámara frontal" : "la cámara trasera";
    botonVoltear.title = `Cambiar a ${destino}`;
    botonVoltear.setAttribute("aria-label", `Cambiar a ${destino}`);
    botonVoltear.querySelector(".texto-voltear").textContent = camaraTrasera ? "Trasera" : "Frontal";
  }

  // El botón aparece si el equipo tiene más de una cámara (o es táctil: antes de dar permiso
  // el navegador puede no decir cuántas cámaras hay).
  async function revisarVariasCamaras() {
    let varias = matchMedia("(pointer: coarse)").matches;
    try {
      const dispositivos = await navigator.mediaDevices?.enumerateDevices?.() ?? [];
      if (dispositivos.filter((d) => d.kind === "videoinput").length > 1) varias = true;
    } catch (e) { /* sin acceso a la lista de cámaras */ }
    botonVoltear.hidden = !varias;
  }

  botonVoltear.addEventListener("click", async () => {
    camaraTrasera = !camaraTrasera;
    try { localStorage.setItem("camaraTrasera", camaraTrasera ? "si" : "no"); } catch (e) { /* sin almacenamiento */ }
    pintarOrientacion();
    if (!activo) return;
    // Se reinicia con la otra cámara: nueva sesión, porque puede cambiar la proporción de la imagen.
    botonVoltear.disabled = true;
    try {
      await detener();
      await iniciar();
    } finally {
      botonVoltear.disabled = false;
    }
  });

  pintarOrientacion();
  revisarVariasCamaras();

  botonLimpiar.addEventListener("click", async () => {
    cajaError.hidden = true;
    const anterior = sesion?.id_sesion;
    if (activo) {
      try { await nuevaSesion(); } catch (error) { mostrarError(error.message); }
    } else {
      sesion = null;
      estado = {};
      palabrasVistas = {};
      palabrasLeidas = new Set();
      indVentanas.textContent = "0";
    }
    if (anterior && anterior !== sesion?.id_sesion) {
      fetch(`/camara/finalizar?id_sesion=${anterior}`, { method: "POST" }).catch(() => {});
    }
    renderizar();
  });

  // Cambiar de modelo con la cámara encendida inicia una sesión nueva con ese modelo.
  selector.addEventListener("change", async () => {
    if (!activo) {
      sesion = null;
      estado = {};
      renderizar();
      return;
    }
    const anterior = sesion?.id_sesion;
    try {
      await nuevaSesion();
      cambiarIndicador(`En vivo · ${selector.value === "comparacion" ? "ambos modelos" : NOMBRES[selector.value]}`, "completado");
    } catch (error) {
      mostrarError(error.message);
    }
    if (anterior) fetch(`/camara/finalizar?id_sesion=${anterior}`, { method: "POST" }).catch(() => {});
    renderizar();
  });

  window.addEventListener("beforeunload", () => {
    if (sesion?.id_sesion) navigator.sendBeacon(`/camara/finalizar?id_sesion=${sesion.id_sesion}`);
  });

  // ---------------------------------------------------------------------
  // Diccionario de señas: un video de ejemplo del corpus por palabra
  // ---------------------------------------------------------------------
  const botonesSenas = document.getElementById("botonesSenas");
  const buscadorSenas = document.getElementById("buscadorSenas");
  const videoEjemplo = document.getElementById("videoEjemplo");
  const avisoEjemplo = document.getElementById("avisoEjemplo");
  const tituloEjemplo = document.getElementById("tituloEjemplo");
  const detalleEjemplo = document.getElementById("detalleEjemplo");
  const contadorDiccionario = document.getElementById("contadorDiccionario");
  const RUTA_EJEMPLOS = "/estaticos/ejemplos/";
  let ejemplos = [];
  let velocidad = 1;

  const sinTildes = (s) => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();

  function pintarBotones() {
    const filtro = sinTildes(buscadorSenas.value.trim());
    const visibles = ejemplos.filter((e) => !filtro || sinTildes(e.palabra).includes(filtro)
      || sinTildes(PRONUNCIACION[e.palabra] ?? "").includes(filtro));
    botonesSenas.innerHTML = visibles.length
      ? visibles.map((e) => `<button type="button" class="boton-sena${e.palabra === tituloEjemplo.dataset.palabra ? " activa" : ""}"
          data-palabra="${escapar(e.palabra)}">${escapar(PRONUNCIACION[e.palabra] ?? e.palabra)}</button>`).join("")
      : '<span class="texto-vacio-vivo">Ninguna palabra coincide.</span>';
  }

  function mostrarEjemplo(palabra, desplazar = false) {
    const e = ejemplos.find((x) => x.palabra === palabra);
    if (!e) return;
    tituloEjemplo.textContent = PRONUNCIACION[e.palabra] ?? e.palabra;
    tituloEjemplo.dataset.palabra = e.palabra;
    detalleEjemplo.textContent = `${e.origen === "camara" ? "Grabación del autor con la cámara del prototipo" : "Ejemplo del corpus de entrenamiento"}` +
      ` · ${e.duracion_segundos.toFixed(1).replace(".", ",")} s`;
    avisoEjemplo.hidden = true;
    videoEjemplo.src = RUTA_EJEMPLOS + encodeURIComponent(e.archivo);
    videoEjemplo.playbackRate = velocidad;
    videoEjemplo.play().catch(() => {});
    pintarBotones();
    if (desplazar) document.getElementById("seccionDiccionario").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  botonesSenas.addEventListener("click", (ev) => {
    const b = ev.target.closest(".boton-sena");
    if (b) mostrarEjemplo(b.dataset.palabra);
  });
  buscadorSenas.addEventListener("input", pintarBotones);
  buscadorSenas.addEventListener("keydown", (ev) => {
    if (ev.key !== "Enter") return;
    const primero = botonesSenas.querySelector(".boton-sena");
    if (primero) mostrarEjemplo(primero.dataset.palabra);
  });

  // Clic en una palabra de la traducción: muestra cómo se hace esa seña.
  columnas.addEventListener("click", (ev) => {
    const chip = ev.target.closest(".transcripcion-vivo .chip[data-palabra]");
    if (chip) mostrarEjemplo(chip.dataset.palabra, true);
  });

  document.querySelectorAll(".velocidad").forEach((b) => b.addEventListener("click", () => {
    velocidad = Number(b.dataset.velocidad);
    videoEjemplo.playbackRate = velocidad;
    document.querySelectorAll(".velocidad").forEach((x) => x.classList.toggle("activa", x === b));
  }));

  videoEjemplo.addEventListener("error", () => {
    avisoEjemplo.hidden = false;
    avisoEjemplo.textContent = "No se pudo reproducir este ejemplo en el navegador.";
  });

  fetch(RUTA_EJEMPLOS + "ejemplos.json", { cache: "no-cache" })
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
    .then((d) => {
      // Solo las palabras del vocabulario elegido (32 de la tesis o 35 del experimento)
      const vocab = window.vocabularioSeleccionado?.() ?? "32";
      ejemplos = (d.ejemplos ?? []).filter((e) => !e.vocabularios || e.vocabularios.includes(vocab));
      contadorDiccionario.textContent = `${ejemplos.length} palabras`;
      pintarBotones();
    })
    .catch(() => {
      botonesSenas.innerHTML = '<span class="texto-vacio-vivo">No se encontraron los videos de ejemplo. Ejecuta: python -m api.herramientas.seleccionar_ejemplos</span>';
      contadorDiccionario.textContent = "Sin ejemplos";
    });

  // ---------------------------------------------------------------------
  // Modo evaluación: al confirmarse cada seña la cámara se pausa y el usuario indica si el
  // modelo acertó (o qué seña hizo). Los resultados se acumulan como en el modo de video.
  // ---------------------------------------------------------------------
  const interruptorEvaluacion = document.getElementById("interruptorEvaluacion");
  const panelEvaluacionVivo = document.getElementById("panelEvaluacionVivo");
  const seccionEvaluacionVivo = document.getElementById("seccionEvaluacionVivo");
  const avisoPausa = document.getElementById("avisoPausa");
  const metricasEvaluacionVivo = document.getElementById("metricasEvaluacionVivo");
  const retroalimentacionVivo = document.getElementById("retroalimentacionVivo");
  const cuerpoEvaluacionVivo = document.getElementById("cuerpoEvaluacionVivo");
  const contadorEvaluaciones = document.getElementById("contadorEvaluaciones");
  const CLAVE_ALMACEN = "evaluacionCamara";
  const NO_DETECTADA = "(no detectada)";

  let clasesEvaluacion = [];
  let evaluaciones = [];
  let evaluadas = new Set();      // ocurrencias ya evaluadas u omitidas en la sesión actual
  let pendiente = null;           // evaluación en curso (cámara en pausa)

  fetch("/metadatos").then((r) => r.json()).then((d) => {
    const vocab = window.vocabularioSeleccionado?.() ?? d.vocabulario_defecto;
    clasesEvaluacion = d.vocabularios?.[vocab]?.clases ?? d.clases ?? [];
    listaSenasObjetivo.innerHTML = clasesEvaluacion.map((c) => `<option value="${escapar(nombreVisible(c))}"></option>`).join("");
    actualizarProgreso();
  }).catch(() => {});
  try {
    evaluaciones = JSON.parse(localStorage.getItem(CLAVE_ALMACEN) ?? "[]");
    interruptorEvaluacion.checked = localStorage.getItem("modoEvaluacion") === "si";
  } catch (e) { evaluaciones = []; }

  const nombreVisible = (p) => PRONUNCIACION[p] ?? p;
  const guardarEvaluaciones = () => {
    try { localStorage.setItem(CLAVE_ALMACEN, JSON.stringify(evaluaciones)); } catch (e) { /* sin almacenamiento */ }
  };

  // Convierte lo escrito por el usuario en la etiqueta del vocabulario (sin importar tildes ni espacios).
  function normalizarRespuesta(texto) {
    const limpio = sinTildes(texto.trim()).replace(/\s+/g, " ");
    if (!limpio) return null;
    const compacto = limpio.replace(/ /g, "");
    const clase = clasesEvaluacion.find((c) => {
      const a = sinTildes(c), b = sinTildes(nombreVisible(c));
      return a === limpio || b === limpio || a.replace(/ /g, "") === compacto || b.replace(/ /g, "") === compacto;
    });
    return { palabra: clase ?? limpio, enVocabulario: Boolean(clase) };
  }

  function modeloPrincipal() { return modelosSeleccionados()[0]; }

  // Predicción de cada modelo para el tramo de la ocurrencia del modelo principal.
  function prediccionesDe(ocurrencia) {
    const salida = {};
    for (const m of modelosSeleccionados()) {
      if (!ocurrencia) { salida[m] = null; continue; }
      const o = (estado[m]?.transcripcion ?? []).find((x) => !x.provisional
        && x.tiempo_inicio < ocurrencia.tiempo_fin && x.tiempo_fin > ocurrencia.tiempo_inicio);
      salida[m] = o ? { palabra: o.palabra, confianza: o.confianza } : null;
    }
    return salida;
  }

  function marcarEvaluadasActuales() {
    colaSegmentos = [];   // las señas hechas antes de activar la evaluación no se evalúan
    evaluadas = new Set();
    for (const o of estado[modeloPrincipal()]?.transcripcion ?? []) if (!o.provisional) evaluadas.add(claveOcurrencia(o));
  }

  // En el modo evaluación cada seña es un segmento: empieza cuando aparece al menos una mano y
  // termina cuando no se ve ninguna; el servidor la clasifica completa y aquí se valida.
  function prediccionesSegmento(segmento) {
    const salida = {};
    for (const m of modelosSeleccionados()) {
      const q = segmento?.modelos?.[m];
      salida[m] = q ? { palabra: q.palabra, confianza: q.confianza } : null;
    }
    return salida;
  }

  function revisarEvaluacion() {
    if (!interruptorEvaluacion.checked || !activo || pendiente) return;
    while (colaSegmentos.length && !pendiente) {
      const segmento = colaSegmentos.shift();
      if (modoCaptura()) guardarCaptura(segmento);
      else if (modoGuiado()) guardarGuiada(segmento);
      else pausarParaEvaluar(segmento);
    }
  }

  function pausarParaEvaluar(segmento) {
    pendiente = { segmento, ocurrencia: null, predicciones: prediccionesSegmento(segmento), clip: clipParaEvaluacion(false) };
    video.pause();
    avisoPausa.hidden = false;
    pintarPregunta();
  }

  function reanudar() {
    const estabaSegmento = Boolean(pendiente?.segmento);
    pendiente = null;
    panelEvaluacionVivo.hidden = true;
    panelEvaluacionVivo.innerHTML = "";
    avisoPausa.hidden = true;
    if (activo) video.play().catch(() => {});
    iniciarGrabacion();
    if (estabaSegmento) renderizar();   // «Seña actual» vuelve a quedar lista para la siguiente
    revisarEvaluacion();   // por si se confirmó otra palabra mientras tanto
  }

  function pintarPregunta() {
    const principal = modeloPrincipal();
    const p = pendiente.predicciones[principal];
    const otros = modelosSeleccionados().slice(1).map((m) => {
      const q = pendiente.predicciones[m];
      return `<span class="otro-modelo">${NOMBRES[m]}: <strong>${q ? escapar(nombreVisible(q.palabra)) + " " + pct(q.confianza) : "no detectó"}</strong></span>`;
    }).join("");
    const opciones = clasesEvaluacion.map((c) => `<option value="${escapar(nombreVisible(c))}"></option>`).join("");
    const correccion = (visible) => `
         <div class="correccion-vivo"${visible ? "" : " hidden"}>
           <label for="respuestaSena">¿Qué seña hiciste?</label>
           <div class="fila-correccion">
             <input id="respuestaSena" list="listaSenasEval" placeholder="Escribe la palabra (sin tildes también vale)" autocomplete="off" />
             <button type="button" class="boton-primario" data-accion="no">Guardar</button>
           </div>
           <datalist id="listaSenasEval">${opciones}</datalist>
           <small>Las palabras fuera del vocabulario también se registran.</small>
         </div>`;
    panelEvaluacionVivo.innerHTML = p
      ? `<div class="cabecera-pregunta">
           <span class="etiqueta-paso">Evaluación de la seña</span>
           <button type="button" class="enlace-omitir" data-accion="omitir">Omitir (Esc)</button>
         </div>
         <div class="prediccion-vivo">
           <span class="pregunta">${NOMBRES[principal]} reconoció</span>
           <span class="palabra-destacada">${escapar(nombreVisible(p.palabra))}</span>
           <span class="confianza-chip">${pct(p.confianza)}</span>${otros}
         </div>
         <div class="decision-vivo" role="group" aria-label="¿El modelo acertó?">
           <button type="button" class="boton-decision acierto" data-accion="si">
             <span class="icono-decision" aria-hidden="true">✓</span>
             <span><strong>Acertó</strong><small>Hice esa seña · tecla S</small></span>
           </button>
           <button type="button" class="boton-decision fallo" data-accion="corregir">
             <span class="icono-decision" aria-hidden="true">✕</span>
             <span><strong>No acertó</strong><small>Hice otra seña · tecla N</small></span>
           </button>
         </div>
         ${correccion(false)}`
      : `<div class="cabecera-pregunta">
           <span class="etiqueta-paso">Seña no reconocida</span>
           <button type="button" class="enlace-omitir" data-accion="omitir">Cancelar (Esc)</button>
         </div>
         <div class="pregunta">El modelo no reconoció ninguna palabra.</div>
         ${correccion(true)}`;
    panelEvaluacionVivo.hidden = false;
    panelEvaluacionVivo.scrollIntoView({ behavior: "smooth", block: "nearest" });
    if (!p) panelEvaluacionVivo.querySelector("#respuestaSena").focus();
  }

  function mostrarCorreccion() {
    panelEvaluacionVivo.querySelector(".boton-decision.fallo")?.classList.add("elegida");
    const bloque = panelEvaluacionVivo.querySelector(".correccion-vivo");
    bloque.hidden = false;
    bloque.querySelector("input").focus();
  }

  function registrar(realizada, enVocabulario, evaluacion = pendiente) {
    const registro = {
      n: evaluaciones.length + 1,
      fecha: new Date().toISOString(),
      realizada,
      en_vocabulario: enVocabulario,
      principal: modeloPrincipal(),
      firmante: codigoFirmante.value.trim(),
      modelos: { ...evaluacion.predicciones },
      detector: detectaNavegador() ? `navegador (${delegadoNavegador})` : "servidor",
      una_sena_por_pausa: interruptorPausa.checked,
    };
    evaluaciones.push(registro);
    const pred = registro.modelos[registro.principal];
    evaluacion.resultado = { realizada, acierto: pred?.palabra === realizada, confianza: pred?.confianza };
    ultimoResultado = { ...evaluacion.resultado, palabra: pred?.palabra };
    guardarEvaluaciones();
    pintarResumen();
    enviarMuestra(registro, evaluacion, sesion?.id_sesion);
    return registro;
  }

  function responder(accion) {
    if (!pendiente) return;
    if (accion === "corregir") { mostrarCorreccion(); return; }
    if (accion === "si") {
      registrar(pendiente.predicciones[modeloPrincipal()].palabra, true);
    } else if (accion === "no") {
      const entrada = panelEvaluacionVivo.querySelector("#respuestaSena");
      const r = normalizarRespuesta(entrada?.value ?? "");
      if (!r) {
        entrada?.setAttribute("placeholder", "Escribe la seña que hiciste para guardar");
        entrada?.focus();
        return;
      }
      registrar(r.palabra, r.enVocabulario);
    }
    if (pendiente.ocurrencia) evaluadas.add(claveOcurrencia(pendiente.ocurrencia));
    reanudar();
  }

  panelEvaluacionVivo.addEventListener("click", (ev) => {
    const b = ev.target.closest("[data-accion]");
    if (b) responder(b.dataset.accion);
  });
  panelEvaluacionVivo.addEventListener("keydown", (ev) => {
    if (ev.target.id === "respuestaSena" && ev.key === "Enter") { ev.preventDefault(); responder("no"); }
  });
  document.addEventListener("keydown", (ev) => {
    if (!pendiente) return;
    if (ev.key === "Escape") { ev.preventDefault(); responder("omitir"); return; }
    if (ev.target.tagName === "INPUT") return;
    if ((ev.key === "s" || ev.key === "S") && pendiente.predicciones[modeloPrincipal()]) { ev.preventDefault(); responder("si"); }
    if (ev.key === "n" || ev.key === "N") { ev.preventDefault(); mostrarCorreccion(); }
  });

  // El usuario hizo una seña y el modelo no la reconoció: se pausa y se registra.
  document.getElementById("botonNoReconocio").addEventListener("click", () => {
    if (!activo) { mostrarError("Enciende la cámara para evaluar."); return; }
    if (pendiente) return;
    if (modoCaptura()) { guardarCaptura(null); return; }
    if (modoGuiado()) {
      const evaluacion = { ocurrencia: null, predicciones: prediccionesDe(null), clip: clipParaEvaluacion(true) };
      iniciarGrabacion();
      registrar(objetivoGuiado().palabra, true, evaluacion);
      avisarGuiado(false, null);
      return;
    }
    pendiente = { ocurrencia: null, predicciones: prediccionesDe(null), clip: clipParaEvaluacion(true) };
    video.pause();
    avisoPausa.hidden = false;
    pintarPregunta();
  });

  const acierta = (e, m) => e.modelos[m]?.palabra === e.realizada;

  function pintarResumen() {
    const total = evaluaciones.length;
    contadorEvaluaciones.textContent = total === 1 ? "1 seña" : `${total} señas`;
    const modelos = [...new Set(evaluaciones.flatMap((e) => Object.keys(e.modelos)))];
    const tarjetas = [`<div class="metrica-vivo"><span>Señas evaluadas</span><strong>${total}</strong></div>`];
    for (const m of (modelos.length ? modelos : [modeloPrincipal()])) {
      const conM = evaluaciones.filter((e) => m in e.modelos);
      const ok = conM.filter((e) => acierta(e, m)).length;
      const tasa = conM.length ? ok / conM.length : null;
      const clase = tasa == null ? "" : tasa >= 0.85 ? "alto" : tasa >= 0.70 ? "medio" : "bajo";
      tarjetas.push(`<div class="metrica-vivo"><span>Aciertos ${NOMBRES[m]}</span>
        <strong class="${clase}">${tasa == null ? "—" : pct(tasa)}</strong><span>${ok} de ${conM.length}</span></div>`);
    }
    const noDet = evaluaciones.filter((e) => !e.modelos[e.principal]).length;
    tarjetas.push(`<div class="metrica-vivo"><span>No detectadas</span><strong>${noDet}</strong></div>`);
    metricasEvaluacionVivo.innerHTML = tarjetas.join("");

    // Palabras a retroalimentar: señas del vocabulario que el modelo principal no reconoció bien.
    const fallos = {};
    const fuera = new Set();
    for (const e of evaluaciones) {
      if (acierta(e, e.principal)) continue;
      if (!e.en_vocabulario) { fuera.add(e.realizada); continue; }
      const f = (fallos[e.realizada] ??= { veces: 0, confusiones: {} });
      f.veces++;
      const pred = e.modelos[e.principal]?.palabra ?? NO_DETECTADA;
      f.confusiones[pred] = (f.confusiones[pred] ?? 0) + 1;
    }
    const orden = Object.entries(fallos).sort((a, b) => b[1].veces - a[1].veces);
    const chips = orden.map(([p, f]) => {
      const conf = Object.entries(f.confusiones)
        .map(([c, n]) => escapar(c === NO_DETECTADA ? "no detectada" : nombreVisible(c)) + (n > 1 ? ` ×${n}` : ""))
        .join(", ");
      return `<span class="chip error" title="Veces que falló">${escapar(nombreVisible(p))} ×${f.veces}<small>confundida con: ${conf}</small></span>`;
    }).join("");
    retroalimentacionVivo.innerHTML = orden.length || fuera.size
      ? `<h3>Palabras a retroalimentar</h3><div class="chips">${chips}</div>` +
        (fuera.size ? `<p class="ayuda">Fuera del vocabulario (para retroalimentarlas habría que agregarlas como clase nueva): ${[...fuera].map(escapar).join(", ")}</p>` : "")
      : (total ? '<p class="ayuda">Sin errores hasta ahora.</p>' : "");

    const varios = modelos.length > 1;
    document.getElementById("cabeceraPrediccion").textContent = varios ? "Predicciones" : "Predicción";
    cuerpoEvaluacionVivo.innerHTML = evaluaciones.slice().reverse().map((e) => {
      const celdaPred = Object.entries(e.modelos).map(([m, q]) =>
        (varios ? `${m === "st_gcn" ? "ST-GCN" : m === "lstm_v5" ? "LSTM v5" : "LSTM"}: ` : "") +
        (q ? `${escapar(nombreVisible(q.palabra))} ${pct(q.confianza)}` : "—")).join("<br>");
      const res = !e.modelos[e.principal] ? '<span class="nd">No detectada</span>'
        : acierta(e, e.principal) ? '<span class="ok">✓ Acierto</span>' : '<span class="error">✗ Error</span>';
      const marca = e.muestra
        ? ` <span class="guardada" title="Muestra guardada: ${escapar(e.muestra)}${e.video ? " (con video)" : ""}">💾${e.video ? "🎥" : ""}</span>` : "";
      return `<tr><td>${e.n}${marca}</td><td>${escapar(nombreVisible(e.realizada))}${e.en_vocabulario ? "" : " <small>(fuera)</small>"}</td><td>${celdaPred}</td><td>${res}</td></tr>`;
    }).join("") || '<tr><td colspan="4" class="ayuda">Aún no evaluaste ninguna seña.</td></tr>';
  }

  function exportarEvaluacionVivo() {
    if (!evaluaciones.length) { mostrarError("Aún no hay señas evaluadas para exportar."); return; }
    const celda = (v) => `"${String(v ?? "").replaceAll('"', '""')}"`;
    const num = (v) => (v == null ? "" : String(Math.round(v * 1000) / 10).replace(".", ","));
    const filas = [["n", "fecha_hora", "sena_realizada", "en_vocabulario", "modelo_principal",
      "prediccion_lstm", "confianza_lstm_pct", "acierto_lstm", "prediccion_st_gcn", "confianza_st_gcn_pct", "acierto_st_gcn",
      "prediccion_lstm_v5", "confianza_lstm_v5_pct", "acierto_lstm_v5",
      "detector", "una_sena_por_pausa"]];
    for (const e of evaluaciones) {
      const col = (m) => (m in e.modelos
        ? [e.modelos[m]?.palabra ?? "no detectada", num(e.modelos[m]?.confianza), acierta(e, m) ? "si" : "no"]
        : ["", "", ""]);
      filas.push([e.n, e.fecha, e.realizada, e.en_vocabulario ? "si" : "no", e.principal, ...col("lstm"), ...col("st_gcn"), ...col("lstm_v5"),
        e.detector, e.una_sena_por_pausa ? "si" : "no"]);
    }
    // Separador ";" y BOM para que Excel en español lo abra correctamente (igual que en el modo de video)
    const texto = filas.map((f) => f.map(celda).join(";")).join("\r\n");
    const blob = new Blob(["﻿" + texto], { type: "text/csv;charset=utf-8" });
    const enlace = document.createElement("a");
    enlace.href = URL.createObjectURL(blob);
    enlace.download = `evaluacion_camara_${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.csv`;
    document.body.appendChild(enlace);
    enlace.click();
    enlace.remove();
    setTimeout(() => URL.revokeObjectURL(enlace.href), 1000);
  }

  document.getElementById("botonExportarVivo").addEventListener("click", exportarEvaluacionVivo);
  document.getElementById("botonReiniciarVivo").addEventListener("click", () => {
    if (!evaluaciones.length) return;
    if (!confirm(`¿Borrar las ${evaluaciones.length} señas evaluadas? Descarga antes el CSV si quieres conservarlas.`)) return;
    evaluaciones = [];
    guardarEvaluaciones();
    pintarResumen();
  });


  // ---------------------------------------------------------------------
  // Muestras de retroalimentación: landmarks (servidor) y video de cada seña evaluada.
  // El video se graba en el navegador con MediaRecorder; la grabación se reinicia después de
  // cada evaluación y tras unos segundos en reposo, para que cada clip contenga una sola seña.
  // ---------------------------------------------------------------------
  const interruptorGuardarMuestras = document.getElementById("interruptorGuardarMuestras");
  const interruptorGuardarVideo = document.getElementById("interruptorGuardarVideo");
  const codigoFirmante = document.getElementById("codigoFirmante");
  const estadoMuestras = document.getElementById("estadoMuestras");
  const REPOSO_PARA_REINICIAR_MS = 4000;
  const DURACION_MINIMA_CLIP_MS = 1500;

  let grabador = null;
  // Cada grabación guarda sus trozos en su propio arreglo: si la siguiente empieza antes de que la
  // anterior termine de entregar su último trozo, ese trozo no se mezcla con el clip nuevo (de lo
  // contrario el .webm nuevo empieza sin cabecera y no se puede reproducir).
  let inicioGrabacion = 0;
  let clipAnterior = null;
  let inicioReposo = null;

  try {
    codigoFirmante.value = localStorage.getItem("codigoFirmante") ?? "";
    const g = localStorage.getItem("guardarMuestras");
    if (g) interruptorGuardarMuestras.checked = g === "si";
    const v = localStorage.getItem("guardarVideo");
    if (v) interruptorGuardarVideo.checked = v === "si";
  } catch (e) { /* sin almacenamiento */ }
  codigoFirmante.addEventListener("change", () => {
    try { localStorage.setItem("codigoFirmante", codigoFirmante.value.trim()); } catch (e) { /* sin almacenamiento */ }
  });
  interruptorGuardarMuestras.addEventListener("change", () => {
    try { localStorage.setItem("guardarMuestras", interruptorGuardarMuestras.checked ? "si" : "no"); } catch (e) { /* sin almacenamiento */ }
    interruptorGuardarVideo.disabled = !interruptorGuardarMuestras.checked;
    reiniciarGrabacion();
  });
  interruptorGuardarVideo.addEventListener("change", () => {
    try { localStorage.setItem("guardarVideo", interruptorGuardarVideo.checked ? "si" : "no"); } catch (e) { /* sin almacenamiento */ }
    reiniciarGrabacion();
  });
  interruptorGuardarVideo.disabled = !interruptorGuardarMuestras.checked;

  const grabarVideo = () => ((interruptorEvaluacion.checked && interruptorGuardarMuestras.checked) || modoCaptura())
    && interruptorGuardarVideo.checked && typeof MediaRecorder !== "undefined";

  function tipoVideo() {
    return ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"]
      .find((t) => MediaRecorder.isTypeSupported?.(t)) ?? "";
  }

  // Detiene la grabación actual y devuelve su video (o null).
  function cortarClip() {
    return new Promise((resolver) => {
      if (!grabador || grabador.state === "inactive") { resolver(null); return; }
      const g = grabador, partes = g.partes;
      grabador = null;
      g.onstop = () => resolver(partes.length ? new Blob(partes, { type: g.mimeType || "video/webm" }) : null);
      try { g.stop(); } catch (e) { resolver(null); }
    });
  }

  function iniciarGrabacion() {
    if (!activo || !flujo || !grabarVideo() || (grabador && grabador.state !== "inactive")) return;
    try {
      const partes = [];
      grabador = new MediaRecorder(flujo, { mimeType: tipoVideo(), videoBitsPerSecond: 1_200_000 });
      grabador.partes = partes;
      grabador.ondataavailable = (ev) => { if (ev.data?.size) partes.push(ev.data); };
      grabador.start(500);
      inicioGrabacion = performance.now();
      inicioReposo = null;
    } catch (error) {
      console.warn("No se pudo grabar el video de la cámara:", error);
      grabador = null;
    }
  }

  function reiniciarGrabacion() {
    cortarClip().then((clip) => { if (clip) clipAnterior = clip; });
    iniciarGrabacion();
  }

  // Llamada en cada respuesta del servidor: tras varios segundos en reposo se empieza un clip
  // nuevo, así el video de la siguiente seña no arrastra el tiempo de espera.
  function vigilarGrabacion(estadoActual) {
    if (!grabarVideo() || pendiente) return;
    const ahora = performance.now();
    if (estadoActual !== "reposo") { inicioReposo = null; return; }
    inicioReposo ??= ahora;
    if (ahora - inicioReposo > REPOSO_PARA_REINICIAR_MS && ahora - inicioGrabacion > REPOSO_PARA_REINICIAR_MS + 2000) {
      reiniciarGrabacion();
    }
  }

  // Video de la seña recién evaluada: para "No reconoció mi seña" pulsado justo después de
  // reiniciar la grabación se usa el clip anterior, que contiene la seña.
  function clipParaEvaluacion(manual) {
    if (manual && performance.now() - inicioGrabacion < DURACION_MINIMA_CLIP_MS && clipAnterior) {
      const clip = clipAnterior;
      cortarClip();
      return Promise.resolve(clip);
    }
    return cortarClip();
  }

  function mostrarEstadoMuestras(texto, clase) {
    estadoMuestras.textContent = texto;
    estadoMuestras.className = `estado-muestras ${clase}`;
    estadoMuestras.hidden = false;
  }

  async function enviarMuestra(registro, evaluacion, idSesion) {
    if (!interruptorGuardarMuestras.checked || !idSesion) return;
    const datos = new FormData();
    datos.append("id_sesion", idSesion);
    datos.append("sena_realizada", registro.realizada);
    datos.append("en_vocabulario", registro.en_vocabulario ? "true" : "false");
    datos.append("modelo", registro.principal);
    datos.append("detector", registro.detector);
    datos.append("firmante", codigoFirmante.value.trim());
    const pred = registro.modelos[registro.principal];
    if (pred) {
      datos.append("prediccion", pred.palabra);
      datos.append("confianza", String(pred.confianza));
    }
    if (evaluacion.segmento) {
      datos.append("id_segmento", String(evaluacion.segmento.id));
      datos.append("tiempo_inicio", String(evaluacion.segmento.tiempo_inicio));
      datos.append("tiempo_fin", String(evaluacion.segmento.tiempo_fin));
    } else if (evaluacion.ocurrencia) {
      datos.append("tiempo_inicio", String(evaluacion.ocurrencia.tiempo_inicio));
      datos.append("tiempo_fin", String(evaluacion.ocurrencia.tiempo_fin));
    }
    const clip = await (evaluacion.clip ?? Promise.resolve(null));
    if (clip && interruptorGuardarVideo.checked) datos.append("video", clip, "sena.webm");
    try {
      const resp = await fetch("/camara/muestra", { method: "POST", body: datos });
      const r = await resp.json();
      if (!resp.ok) throw new Error(r?.detail ?? `HTTP ${resp.status}`);
      registro.muestra = r.archivo_npz;
      registro.video = r.archivo_video;
      ultimaGuardada = registro;
      botonDescartarUltima.disabled = false;
      guardarEvaluaciones();
      pintarResumen();
      actualizarProgreso();
      mostrarEstadoMuestras(`Muestra n.º ${registro.n} guardada (${r.segundos.toFixed(1).replace(".", ",")} s${r.archivo_video ? ", con video" : ""}): ` +
        `datos/retroalimentacion/${r.archivo_npz}`, "ok");
    } catch (error) {
      mostrarEstadoMuestras(`No se guardó la muestra n.º ${registro.n}: ${error.message}`, "error");
    }
  }

  // ---------------------------------------------------------------------
  // Grabación guiada: se elige la seña que se va a repetir y cada seña confirmada se guarda
  // con esa etiqueta sin pausar la cámara (acierto o error según lo que predijo el modelo).
  // Un sonido corto confirma cada muestra; «Descartar la última» quita una repetición mal hecha.
  // ---------------------------------------------------------------------
  const interruptorGuiado = document.getElementById("interruptorGuiado");
  const senaObjetivo = document.getElementById("senaObjetivo");
  const metaRepeticiones = document.getElementById("metaRepeticiones");
  const botonDescartarUltima = document.getElementById("botonDescartarUltima");
  const progresoGuiado = document.getElementById("progresoGuiado");
  const chipGuiado = document.getElementById("chipGuiado");
  const listaSenasObjetivo = document.getElementById("listaSenasObjetivo");
  let ultimaGuardada = null;
  let audio = null;

  try {
    interruptorGuiado.checked = localStorage.getItem("grabacionGuiada") === "si";
    senaObjetivo.value = localStorage.getItem("senaObjetivo") ?? "";
    metaRepeticiones.value = localStorage.getItem("metaRepeticiones") ?? "20";
  } catch (e) { /* sin almacenamiento */ }

  function objetivoGuiado() {
    const r = normalizarRespuesta(senaObjetivo.value ?? "");
    return r && r.enVocabulario ? r : null;
  }
  function modoGuiado() { return interruptorEvaluacion.checked && interruptorGuiado.checked && objetivoGuiado() !== null; }

  function pitido(frecuencias) {
    try {
      audio ??= new (window.AudioContext || window.webkitAudioContext)();
      let t = audio.currentTime;
      for (const f of frecuencias) {
        const o = audio.createOscillator(), g = audio.createGain();
        o.frequency.value = f;
        g.gain.setValueAtTime(0.12, t);
        g.gain.exponentialRampToValueAtTime(0.001, t + 0.15);
        o.connect(g).connect(audio.destination);
        o.start(t);
        o.stop(t + 0.16);
        t += 0.18;
      }
    } catch (e) { /* sin audio */ }
  }

  function guardarGuiada(segmento) {
    const objetivo = objetivoGuiado();
    const firmante = codigoFirmante.value.trim();
    if (metaCumplida("retro", firmante, objetivo.palabra)) {   // estricto: no se guarda más de la meta
      rechazarPorMeta("retro", objetivo.palabra);
      return;
    }
    sumarConteo("retro", firmante, objetivo.palabra, 1);
    const evaluacion = { segmento, ocurrencia: null, predicciones: prediccionesSegmento(segmento), clip: clipParaEvaluacion(false) };
    iniciarGrabacion();   // la siguiente repetición empieza en un clip nuevo
    registrar(objetivo.palabra, true, evaluacion);
    if (metaCumplida("retro", firmante, objetivo.palabra)) mostrarTurno("retro", objetivo.palabra);
    const p = evaluacion.predicciones[modeloPrincipal()];
    avisarGuiado(p?.palabra === objetivo.palabra, p);
    renderizar();
  }

  function avisarGuiado(acierto, prediccion) {
    pitido(acierto ? [880] : [440]);
    const objetivo = objetivoGuiado();
    const texto = acierto
      ? `✓ ${nombreVisible(objetivo.palabra)} guardada (el modelo acertó)`
      : `✕ ${nombreVisible(objetivo.palabra)} guardada como error (el modelo dijo «${prediccion ? nombreVisible(prediccion.palabra) : "nada"}»)`;
    chipGuiado.textContent = texto;
    chipGuiado.className = `etiqueta-estado ${acierto ? "completado" : "error"}`;
    chipGuiado.hidden = false;
  }

  async function actualizarProgreso() {
    const objetivo = objetivoGuiado();
    const firmante = codigoFirmante.value.trim();
    if (!interruptorGuiado.checked) { progresoGuiado.hidden = true; chipGuiado.hidden = true; return; }
    if (!objetivo) {
      progresoGuiado.hidden = false;
      progresoGuiado.className = "estado-muestras error";
      progresoGuiado.textContent = "Escribe una seña del vocabulario en «Seña a grabar».";
      return;
    }
    if (!firmante) {
      progresoGuiado.hidden = false;
      progresoGuiado.className = "estado-muestras error";
      progresoGuiado.textContent = "Escribe tu código de firmante para contar tus muestras.";
      return;
    }
    try {
      const r = await (await fetch("/retroalimentacion/resumen")).json();
      const d = r.por_firmante?.[firmante]?.[objetivo.palabra] ?? { muestras: 0, errores: 0 };
      const meta = Math.max(1, Number(metaRepeticiones.value) || 20);
      const listo = d.muestras >= meta;
      progresoGuiado.hidden = false;
      progresoGuiado.className = `estado-muestras ${listo ? "ok" : ""}`;
      progresoGuiado.textContent = `${firmante} · ${nombreVisible(objetivo.palabra)}: ${d.muestras} de ${meta} muestras` +
        ` (${d.muestras - d.errores} aciertos, ${d.errores} errores)` + (listo ? " · ¡Meta cumplida! Elige la siguiente seña." : "");
      if (listo && chipGuiado.dataset.completada !== `${firmante}|${objetivo.palabra}`) {
        chipGuiado.dataset.completada = `${firmante}|${objetivo.palabra}`;
        if (activo) pitido([660, 880, 1100]);
      }
    } catch (e) { /* el progreso es informativo */ }
  }

  botonDescartarUltima.addEventListener("click", async () => {
    if (!ultimaGuardada?.muestra) return;
    const registro = ultimaGuardada;
    const datos = new FormData();
    datos.append("archivo_npz", registro.muestra);
    const ruta = registro.tipo === "captura" ? "/palabras_nuevas/descartar" : "/retroalimentacion/descartar";
    try {
      const resp = await fetch(ruta, { method: "POST", body: datos });
      const r = await resp.json();
      if (!resp.ok) throw new Error(r?.detail ?? `HTTP ${resp.status}`);
      evaluaciones = evaluaciones.filter((e) => e !== registro);
      sumarConteo(registro.tipo === "captura" ? "nuevas" : "retro", registro.firmante ?? codigoFirmante.value.trim(), registro.realizada, -1);
      ultimaGuardada = null;
      botonDescartarUltima.disabled = true;
      guardarEvaluaciones();
      pintarResumen();
      mostrarEstadoMuestras(registro.tipo === "captura"
        ? `Muestra de «${registro.realizada}» descartada (movida a datos/palabras_nuevas/_descartadas/).`
        : `Muestra n.º ${registro.n} descartada (movida a datos/retroalimentacion/_descartadas/).`, "ok");
      if (registro.tipo === "captura") { capturasSesion = Math.max(0, capturasSesion - 1); actualizarProgresoCaptura(); }
      chipGuiado.textContent = "↩ Última muestra descartada";
      chipGuiado.className = "etiqueta-estado en-espera";
      actualizarProgreso();
    } catch (error) {
      mostrarEstadoMuestras(`No se pudo descartar: ${error.message}`, "error");
    }
  });

  for (const [el, clave] of [[interruptorGuiado, "grabacionGuiada"], [senaObjetivo, "senaObjetivo"], [metaRepeticiones, "metaRepeticiones"]]) {
    el.addEventListener("change", () => {
      try { localStorage.setItem(clave, el.type === "checkbox" ? (el.checked ? "si" : "no") : el.value.trim()); } catch (e) { /* sin almacenamiento */ }
      chipGuiado.hidden = true;
      actualizarProgreso();
    });
  }
  codigoFirmante.addEventListener("change", actualizarProgreso);
  document.addEventListener("keydown", (ev) => {
    if (ev.target.tagName === "INPUT" || pendiente) return;
    if ((ev.key === "d" || ev.key === "D") && (modoGuiado() || modoCaptura()) && !botonDescartarUltima.disabled) { ev.preventDefault(); botonDescartarUltima.click(); }
  });

  // ---------------------------------------------------------------------
  // Captura de palabras nuevas (fuera del vocabulario): el servidor no predice; cada seña,
  // delimitada por la presencia de manos, se guarda en datos/palabras_nuevas/<palabra>/.
  // ---------------------------------------------------------------------
  const interruptorCaptura = document.getElementById("interruptorCaptura");
  const palabraNueva = document.getElementById("palabraNueva");
  const metaCaptura = document.getElementById("metaCaptura");
  const progresoCaptura = document.getElementById("progresoCaptura");
  let capturasSesion = 0;

  try {
    interruptorCaptura.checked = localStorage.getItem("capturaPalabraNueva") === "si";
    palabraNueva.value = localStorage.getItem("palabraNueva") ?? "";
    metaCaptura.value = localStorage.getItem("metaCaptura") ?? "40";
  } catch (e) { /* sin almacenamiento */ }

  function palabraNuevaActual() { return sinTildes(palabraNueva.value.trim()).replace(/\s+/g, " "); }
  function palabraNuevaValida() {
    const w = palabraNuevaActual();
    return Boolean(w) && !normalizarRespuesta(w)?.enVocabulario;
  }
  // La captura solo funciona en la pestaña «Palabras nuevas»; en «Traducción en vivo» el modelo siempre predice.
  function modoCaptura() {
    return document.body.classList.contains("modo-palabras") && interruptorEvaluacion.checked
      && interruptorCaptura.checked && palabraNuevaValida();
  }

  async function sincronizarCaptura() {
    if (!sesion?.id_sesion) return;
    try {
      await fetch(`/camara/configurar?id_sesion=${sesion.id_sesion}&solo_captura=${modoCaptura()}`, { method: "POST" });
    } catch (e) { /* se reintenta al cambiar de modo */ }
    renderizar();
  }

  async function guardarCaptura(segmento) {
    const palabra = palabraNuevaActual();
    const firmante = codigoFirmante.value.trim();
    if (metaCumplida("nuevas", firmante, palabra)) {   // estricto: no se guarda más de la meta
      rechazarPorMeta("nuevas", palabra);
      return;
    }
    sumarConteo("nuevas", firmante, palabra, 1);
    const clip = clipParaEvaluacion(segmento === null);
    iniciarGrabacion();
    const idSesion = sesion?.id_sesion;
    const datos = new FormData();
    datos.append("id_sesion", idSesion);
    datos.append("palabra", palabra);
    if (segmento) datos.append("id_segmento", String(segmento.id));
    datos.append("firmante", codigoFirmante.value.trim());
    datos.append("detector", detectaNavegador() ? `navegador (${delegadoNavegador})` : "servidor");
    const video = await clip;
    if (video && interruptorGuardarVideo.checked) datos.append("video", video, "sena.webm");
    try {
      const resp = await fetch("/palabras_nuevas/muestra", { method: "POST", body: datos });
      const r = await resp.json();
      if (!resp.ok) throw new Error(r?.detail ?? `HTTP ${resp.status}`);
      capturasSesion++;
      ultimaGuardada = { tipo: "captura", muestra: r.archivo_npz, realizada: palabra, firmante };
      botonDescartarUltima.disabled = false;
      pitido([880]);
      chipGuiado.textContent = `📼 «${palabra}» guardada (${r.segundos.toFixed(1).replace(".", ",")} s)`;
      chipGuiado.className = "etiqueta-estado completado";
      chipGuiado.hidden = false;
      mostrarEstadoMuestras(`Muestra de «${palabra}» guardada: datos/palabras_nuevas/${r.archivo_npz}`, "ok");
      if (metaCumplida("nuevas", firmante, palabra)) mostrarTurno("nuevas", palabra);
    } catch (error) {
      sumarConteo("nuevas", firmante, palabra, -1);
      pitido([300, 300]);
      mostrarEstadoMuestras(`No se guardó la muestra de «${palabra}»: ${error.message}`, "error");
    }
    await actualizarProgresoCaptura();
    renderizar();
  }

  async function actualizarProgresoCaptura() {
    if (!interruptorCaptura.checked) { progresoCaptura.hidden = true; return; }
    progresoCaptura.hidden = false;
    const palabra = palabraNuevaActual();
    const firmante = codigoFirmante.value.trim();
    if (!palabra || !palabraNuevaValida()) {
      progresoCaptura.className = "estado-muestras error";
      progresoCaptura.textContent = palabra
        ? `«${palabra}» ya está en el vocabulario: usa la grabación guiada para retroalimentarla.`
        : "Escribe la palabra nueva que vas a grabar.";
      return;
    }
    if (!firmante) {
      progresoCaptura.className = "estado-muestras error";
      progresoCaptura.textContent = "Escribe tu código de firmante para contar tus muestras.";
      return;
    }
    try {
      const r = await (await fetch("/palabras_nuevas/resumen")).json();
      const n = r.por_firmante?.[firmante]?.[palabra]?.muestras ?? 0;
      const total = r.por_sena?.[palabra]?.muestras ?? 0;
      const meta = Math.max(1, Number(metaCaptura.value) || 40);
      progresoCaptura.className = `estado-muestras ${n >= meta ? "ok" : ""}`;
      progresoCaptura.textContent = `${firmante} · «${palabra}»: ${n} de ${meta} muestras (todas las personas: ${total})` +
        (n >= meta ? " · ¡Meta cumplida!" : "");
    } catch (e) { /* informativo */ }
  }

  for (const [el, clave] of [[interruptorCaptura, "capturaPalabraNueva"], [palabraNueva, "palabraNueva"], [metaCaptura, "metaCaptura"]]) {
    el.addEventListener("change", () => {
      try { localStorage.setItem(clave, el.type === "checkbox" ? (el.checked ? "si" : "no") : el.value.trim()); } catch (e) { /* sin almacenamiento */ }
      capturasSesion = 0;
      chipGuiado.hidden = true;
      actualizarProgresoCaptura();
      sincronizarCaptura();
    });
  }
  codigoFirmante.addEventListener("change", actualizarProgresoCaptura);

  // ---------------------------------------------------------------------
  // Metas estrictas y turnos de firmantes: al cumplir la meta de una seña ya no se guardan más
  // muestras de esa persona; se avisa a quién le toca y, si todos terminaron, la siguiente seña
  // del plan de retroalimentación.
  // ---------------------------------------------------------------------
  const PLAN_RETRO = [
    ["mama", 20], ["papa", 20], ["esposo", 20], ["esposa", 20], ["cerca", 20], ["ir", 20], ["puedo", 20],
    ["ayudar", 20], ["lo siento", 20], ["hospital", 20], ["hola", 20],
    ["claro", 12], ["nombre", 12], ["verdad", 12], ["buenas tardes", 12], ["cocinar", 12], ["comprar", 12],
    ["practicar", 12], ["porfavor", 12],
    ["buenos dias", 8], ["chau", 8], ["comer", 8], ["dormir", 8], ["escribir", 8], ["falso", 8], ["familia", 8],
    ["no", 8], ["oscuro", 8], ["si", 8], ["te amo", 8],
  ];
  const listaFirmantes = document.getElementById("listaFirmantes");
  const dialogoTurno = document.getElementById("dialogoTurno");
  const botonTurnoSi = document.getElementById("botonTurnoSi");
  let conteos = { retro: {}, nuevas: {} };   // por firmante y palabra (servidor + muestras en curso)
  let turnoPropuesto = null;

  try { listaFirmantes.value = localStorage.getItem("listaFirmantes") ?? ""; } catch (e) { /* sin almacenamiento */ }

  function firmantesTurno() {
    const lista = listaFirmantes.value.split(/[,;]+/).map((x) => x.trim()).filter(Boolean);
    const actual = codigoFirmante.value.trim();
    if (actual && !lista.includes(actual)) lista.unshift(actual);
    return lista;
  }
  const cuenta = (tipo, f, w) => conteos[tipo]?.[f]?.[w]?.muestras ?? 0;
  function sumarConteo(tipo, f, w, delta) {
    const d = ((conteos[tipo][f] ??= {})[w] ??= { muestras: 0, errores: 0 });
    d.muestras = Math.max(0, d.muestras + delta);
  }
  function metaDe(tipo) {
    return tipo === "nuevas" ? Math.max(1, Number(metaCaptura.value) || 40) : Math.max(1, Number(metaRepeticiones.value) || 20);
  }
  const metaCumplida = (tipo, f, w) => Boolean(f) && cuenta(tipo, f, w) >= metaDe(tipo);

  async function refrescarConteos() {
    try {
      const [r, n] = await Promise.all([
        fetch("/retroalimentacion/resumen").then((x) => x.json()),
        fetch("/palabras_nuevas/resumen").then((x) => x.json()),
      ]);
      conteos = { retro: r.por_firmante ?? {}, nuevas: n.por_firmante ?? {} };
    } catch (e) { /* se reintenta en el próximo cambio */ }
  }

  function siguienteTurno(tipo, palabra) {
    const meta = metaDe(tipo);
    const f = firmantesTurno().find((x) => cuenta(tipo, x, palabra) < meta);
    if (f) return { firmante: f, palabra, meta, falta: meta - cuenta(tipo, f, palabra) };
    if (tipo !== "retro") return null;
    for (const [w, m] of PLAN_RETRO) {
      const f2 = firmantesTurno().find((x) => cuenta("retro", x, w) < m);
      if (f2) return { firmante: f2, palabra: w, meta: m, falta: m - cuenta("retro", f2, w), cambiaSena: true };
    }
    return null;
  }

  function mostrarTurno(tipo, palabra) {
    const firmante = codigoFirmante.value.trim();
    const visibleP = nombreVisible(palabra);
    const sig = siguienteTurno(tipo, palabra);
    turnoPropuesto = sig;
    pitido([660, 880, 1100]);
    document.getElementById("tituloTurno").textContent =
      `✅ ${firmante} completó «${visibleP}» (${cuenta(tipo, firmante, palabra)} de ${metaDe(tipo)})`;
    let texto;
    if (!sig) {
      texto = tipo === "nuevas"
        ? `Todos los firmantes del turno completaron «${visibleP}». Agrega otra persona en «Turno de firmantes» o escribe otra palabra nueva.`
        : "Todos los firmantes del turno completaron todas las señas del plan. ¡Retroalimentación terminada!";
    } else if (!sig.cambiaSena) {
      texto = `Ya no se guardarán más muestras de ${firmante} para «${visibleP}». Ahora le toca a ${sig.firmante}: le faltan ${sig.falta} de ${sig.meta}.`;
    } else {
      texto = `Todos los firmantes del turno completaron «${visibleP}». Siguiente seña del plan: «${nombreVisible(sig.palabra)}», ` +
        `empezando por ${sig.firmante} (le faltan ${sig.falta} de ${sig.meta}).`;
    }
    document.getElementById("textoTurno").textContent = texto;
    botonTurnoSi.hidden = !sig;
    if (sig) botonTurnoSi.textContent = sig.cambiaSena ? `Pasar a «${nombreVisible(sig.palabra)}» con ${sig.firmante}` : `Cambiar a ${sig.firmante}`;
    dialogoTurno.hidden = false;
    (sig ? botonTurnoSi : document.getElementById("botonTurnoNo")).focus();
  }

  // Seña hecha con la meta ya cumplida: no se guarda; el clip se corta para que el siguiente empiece limpio.
  function rechazarPorMeta(tipo, palabra) {
    clipParaEvaluacion(false);
    iniciarGrabacion();
    pitido([300]);
    chipGuiado.textContent = `⛔ No se guardó: ${codigoFirmante.value.trim()} ya cumplió la meta de «${nombreVisible(palabra)}»`;
    chipGuiado.className = "etiqueta-estado error";
    chipGuiado.hidden = false;
    if (dialogoTurno.hidden) mostrarTurno(tipo, palabra);
  }

  function cambiarValor(el, valor) {
    el.value = valor;
    el.dispatchEvent(new Event("change"));
  }
  botonTurnoSi.addEventListener("click", () => {
    const sig = turnoPropuesto;
    dialogoTurno.hidden = true;
    if (!sig) return;
    cambiarValor(codigoFirmante, sig.firmante);
    if (sig.cambiaSena) {
      cambiarValor(metaRepeticiones, String(sig.meta));
      cambiarValor(senaObjetivo, nombreVisible(sig.palabra));
    }
    mostrarEstadoMuestras(`Turno de ${sig.firmante}: «${nombreVisible(sig.palabra)}», faltan ${sig.falta}.`, "ok");
  });
  document.getElementById("botonTurnoNo").addEventListener("click", () => { dialogoTurno.hidden = true; });
  document.addEventListener("keydown", (ev) => {
    if (!dialogoTurno.hidden && ev.key === "Escape") { ev.preventDefault(); dialogoTurno.hidden = true; }
  });

  listaFirmantes.addEventListener("change", () => {
    try { localStorage.setItem("listaFirmantes", listaFirmantes.value.trim()); } catch (e) { /* sin almacenamiento */ }
  });
  // Al elegir firmante, seña o meta se recargan los conteos; si ya está cumplida, se avisa de inmediato.
  for (const el of [codigoFirmante, senaObjetivo, metaRepeticiones, palabraNueva, metaCaptura]) {
    el.addEventListener("change", async () => {
      await refrescarConteos();
      const f = codigoFirmante.value.trim();
      if (modoCaptura() && metaCumplida("nuevas", f, palabraNuevaActual())) mostrarTurno("nuevas", palabraNuevaActual());
      else if (modoGuiado() && !document.body.classList.contains("modo-palabras") && metaCumplida("retro", f, objetivoGuiado().palabra)) {
        mostrarTurno("retro", objetivoGuiado().palabra);
      }
    });
  }
  refrescarConteos();

  // Pestaña «Palabras nuevas»: activa el modo evaluación y la captura, y lleva a sus controles.
  function modoPalabras(activo) {
    document.body.classList.toggle("modo-palabras", activo);
    document.getElementById("tituloTraduccion").textContent = activo ? "Seña en captura" : "Traducción en tiempo real";
    document.getElementById("tituloEvaluacion").textContent = activo ? "Registrar palabra nueva" : "Evaluación en vivo";
    if (activo) interruptorGuardarVideo.disabled = false;
    else interruptorGuardarVideo.disabled = !interruptorGuardarMuestras.checked;
    renderizar();
  }

  function abrirPalabrasNuevas() {
    modoPalabras(true);
    if (!interruptorEvaluacion.checked) {
      interruptorEvaluacion.checked = true;
      interruptorEvaluacion.dispatchEvent(new Event("change"));
    }
    if (!interruptorCaptura.checked) {
      interruptorCaptura.checked = true;
      interruptorCaptura.dispatchEvent(new Event("change"));
    }
    if (location.hash !== "#palabras-nuevas") history.replaceState(null, "", "#palabras-nuevas");
    document.getElementById("bloqueCaptura").scrollIntoView({ behavior: "smooth", block: "center" });
    if (!palabraNueva.value.trim()) palabraNueva.focus();
    else if (!codigoFirmante.value.trim()) codigoFirmante.focus();
  }
  const pestanaPalabras = document.querySelector('.pestana[data-modo="palabras"]');
  pestanaPalabras.addEventListener("click", abrirPalabrasNuevas);
  document.querySelectorAll('.pestana:not([data-modo="palabras"])').forEach((q) => q.addEventListener("click", () => {
    if (location.hash === "#palabras-nuevas") history.replaceState(null, "", location.pathname);
    modoPalabras(false);
    if (interruptorCaptura.checked) {   // al volver a la traducción, el modelo vuelve a predecir
      interruptorCaptura.checked = false;
      interruptorCaptura.dispatchEvent(new Event("change"));
    }
  }));
  if (location.hash === "#palabras-nuevas") setTimeout(() => pestanaPalabras.click(), 0);

  function aplicarModoEvaluacion() {
    const on = interruptorEvaluacion.checked;
    seccionEvaluacionVivo.hidden = !on;
    if (on && !interruptorPausa.checked) {
      // La evaluación necesita una palabra por seña: se activa "Una seña por pausa".
      interruptorPausa.checked = true;
      interruptorPausa.dispatchEvent(new Event("change"));
    }
    if (on) { marcarEvaluadasActuales(); pintarResumen(); iniciarGrabacion(); actualizarProgresoCaptura(); }
    else { if (pendiente) reanudar(); cortarClip(); }
    sincronizarCaptura();
  }

  interruptorEvaluacion.addEventListener("change", () => {
    try { localStorage.setItem("modoEvaluacion", interruptorEvaluacion.checked ? "si" : "no"); } catch (e) { /* sin almacenamiento */ }
    aplicarModoEvaluacion();
  });
  aplicarModoEvaluacion();
})();
