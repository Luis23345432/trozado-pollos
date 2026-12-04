"use strict";

// ---------- Configuración ----------
const COLORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"];
const TINTA_SOBRE = ["#ffffff", "#ffffff", "#ffffff", "#0b0b0b", "#ffffff"];
const NOMBRES = { pierna: "Pierna", encuentro: "Encuentro", media_pechuga: "Media pechuga", ala: "Ala", pierna_entera: "Pierna entera" };
const AVISO = "#191919";   // fondo de la etiqueta de una posible pieza sin anotar
const CONF_SOSPECHA = 0.4;   // igual que en servidor.py
const IOU_CUBIERTA = 0.3;    // una detección "ya está anotada" si se solapa al menos esto con un recuadro tuyo
const ASA = 7;               // radio (px) para agarrar una esquina

// ---------- Estado ----------
const st = {
  clases: [], lista: [], filtro: "sospechosa", vista: [], idx: -1,
  d: null, anot: [], hist: [], sel: null, clase: 0,
  verModelo: true, verOriginal: false, sucio: false,
  img: null, escala: 1, arrastre: null,
};

const $ = (id) => document.getElementById(id);
const lienzo = $("lienzo");
const ctx = lienzo.getContext("2d");

// ---------- Utilidades ----------
function iou(a, b) {
  const x0 = Math.max(a[0], b[0]), y0 = Math.max(a[1], b[1]);
  const x1 = Math.min(a[2], b[2]), y1 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}
const caja = (a) => a.slice(1, 5);                       // anotación  [c, x0, y0, x1, y1]
const cajaDet = (d) => d.slice(2, 6);                    // detección  [c, conf, x0, y0, x1, y1]
const nombreClase = (i) => NOMBRES[st.clases[i]] || st.clases[i];
const limitar = (v) => Math.min(1, Math.max(0, v));

function sospechas() {
  if (!st.d) return [];
  return st.d.detecciones
    .map((d, i) => ({ d, i }))
    .filter(({ d }) => d[1] >= CONF_SOSPECHA &&
      Math.max(0, ...st.anot.map((a) => iou(cajaDet(d), caja(a)))) < IOU_CUBIERTA);
}

function marcarSucio(v = true) {
  st.sucio = v;
  $("estado-guardado").textContent = v ? "Cambios sin guardar" : "";
}

function guardarHistorial() {
  st.hist.push(JSON.stringify(st.anot));
  if (st.hist.length > 100) st.hist.shift();
}

// ---------- Datos ----------
async function api(ruta, cuerpo) {
  const r = await fetch(ruta, cuerpo ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(cuerpo),
  } : undefined);
  if (!r.ok) throw new Error((await r.json()).error || r.statusText);
  return r.json();
}

async function iniciar() {
  const datos = await api("/api/lista");
  st.clases = datos.clases;
  st.lista = datos.imagenes;
  pintarClases();
  // ?imagen=<nombre> abre directamente esa imagen
  const pedida = new URLSearchParams(location.search).get("imagen");
  const fila = st.lista.find((f) => f.imagen === pedida);
  if (fila) {
    st.vista = st.lista.filter((f) => f.grupo === fila.grupo);
    st.idx = st.vista.indexOf(fila);
    aplicarFiltro(fila.grupo);
  } else aplicarFiltro(st.filtro, true);
}

function aplicarFiltro(filtro, inicial = false) {
  const actual = st.vista[st.idx]?.imagen;
  st.filtro = filtro;
  st.vista = filtro === "todas" ? st.lista : st.lista.filter((f) => f.grupo === filtro);
  document.querySelectorAll(".filtro").forEach((b) => b.classList.toggle("activo", b.dataset.filtro === filtro));
  pintarLista();
  const i = st.vista.findIndex((f) => f.imagen === actual);
  if (i >= 0) {
    st.idx = i;
    if (st.d?.imagen !== actual) cargar(i, true); else pintarLista();
  }
  else if (st.vista.length) cargar(inicial ? Math.max(0, st.vista.findIndex((f) => !f.estado)) : 0, true);
}

async function cargar(i, forzar = false) {
  if (i < 0 || i >= st.vista.length) return;
  if (!forzar && st.sucio && !confirm("Hay cambios sin guardar en esta imagen. ¿Descartarlos?")) return;
  st.idx = i;
  const nombre = st.vista[i].imagen;
  st.d = await api("/api/imagen?nombre=" + encodeURIComponent(nombre));
  st.anot = st.d.anotaciones.map((a) => a.slice());
  st.hist = [];
  st.sel = null;
  $("nota").value = st.d.nota || "";
  marcarSucio(false);
  if (st.d.estado === "revisada") $("estado-guardado").textContent = "Revisada ✓";
  if (st.d.estado === "excluida") $("estado-guardado").textContent = "Excluida del dataset";
  st.img = await new Promise((ok, mal) => {
    const im = new Image();
    im.onload = () => ok(im);
    im.onerror = mal;
    im.src = "/img/" + encodeURIComponent(nombre);
  });
  pintarLista();
  ajustarLienzo();
  pintarTodo();
  document.querySelector(".item.actual")?.scrollIntoView({ block: "nearest" });
}

let guardando = false;
async function guardar() {
  if (!st.d || guardando) return;
  guardando = true;
  let res;
  try {
    res = await api("/api/guardar", { imagen: st.d.imagen, anotaciones: st.anot, nota: $("nota").value });
  } catch (err) {
    $("estado-guardado").textContent = "No se pudo guardar: " + err.message;
    return;
  } finally {
    guardando = false;
  }
  const fila = st.lista.find((f) => f.imagen === st.d.imagen);
  fila.estado = "revisada";
  fila.revisadas_piezas = res.piezas;
  marcarSucio(false);
  pintarLista();
  if (st.idx + 1 < st.vista.length) cargar(st.idx + 1, true);
  else $("estado-guardado").textContent = "Guardada ✓ · fin de la lista";
}

async function excluir() {
  if (!st.d) return;
  let motivo = $("nota").value.trim();
  if (!motivo) motivo = prompt("¿Por qué se excluye esta imagen? (p. ej. «es un dibujo», «piezas fuera de nuestras clases»)", "") ?? "";
  if (!motivo.trim()) return;
  await api("/api/excluir", { imagen: st.d.imagen, motivo });
  st.lista.find((f) => f.imagen === st.d.imagen).estado = "excluida";
  marcarSucio(false);
  pintarLista();
  if (st.idx + 1 < st.vista.length) cargar(st.idx + 1, true);
  else { st.d.estado = "excluida"; pintarTodo(); $("estado-guardado").textContent = "Excluida · fin de la lista"; }
}

async function restaurar() {
  if (!st.d) return;
  if (!confirm("¿Volver a la anotación original del dataset? Se borra tu corrección o exclusión de esta imagen.")) return;
  st.d = await api("/api/restaurar", { imagen: st.d.imagen });
  st.anot = st.d.anotaciones.map((a) => a.slice());
  st.hist = [];
  st.sel = null;
  $("nota").value = "";
  const fila = st.lista.find((f) => f.imagen === st.d.imagen);
  fila.estado = null;
  marcarSucio(false);
  pintarLista();
  pintarTodo();
}

// ---------- Panel: lista ----------
function pintarLista() {
  const cuenta = (g) => st.lista.filter((f) => g === "todas" || f.grupo === g).length;
  for (const g of ["sospechosa", "diferencia", "todas"]) $("cuenta-" + g).textContent = cuenta(g);

  const ol = $("items");
  ol.innerHTML = "";
  st.vista.forEach((f, i) => {
    const li = document.createElement("li");
    li.className = "item" + (i === st.idx ? " actual" : "");
    const [fuente, num] = f.imagen.replace(/\.[^.]+$/, "").split(/_(?=\d+$)/);
    const cifras = f.estado === "excluida" ? `<span title="Se quita del dataset">excluida</span>`
      : f.estado === "revisada" ? `<span title="Piezas después de tu revisión">${f.revisadas_piezas} piezas</span>`
      : `<span title="Anotadas → detectadas por el modelo">${f.anotadas} → ${f.modelo}</span>` +
        (f.sospechas ? ` · <b title="Posibles piezas sin anotar">+${f.sospechas}</b>` : "");
    li.innerHTML = `
      <span class="punto ${f.estado || ""}"></span>
      <span><div class="item-nombre">#${num}</div><div class="item-fuente">${fuente.split("-")[0]}</div></span>
      <span class="item-cifras">${cifras}</span>`;
    li.onclick = () => cargar(i);
    ol.appendChild(li);
  });

  const hechas = st.vista.filter((f) => f.estado).length;
  $("progreso-relleno").style.width = st.vista.length ? `${(100 * hechas) / st.vista.length}%` : "0";
  $("progreso-texto").textContent = `${hechas} de ${st.vista.length} revisadas`;
  if (st.d) {
    $("nombre-imagen").textContent = st.d.imagen;
    $("posicion").textContent = `${st.idx + 1} de ${st.vista.length}`;
  }
}

// ---------- Panel derecho ----------
function pintarClases() {
  const cont = $("clases");
  cont.innerHTML = "";
  st.clases.forEach((c, i) => {
    const b = document.createElement("button");
    b.className = "clase" + (i === st.clase ? " activa" : "");
    b.innerHTML = `<i style="background:${COLORES[i]}"></i><span>${nombreClase(i)}</span><kbd>${i + 1}</kbd>`;
    b.onclick = () => elegirClase(i);
    cont.appendChild(b);
  });
}

function pintarPanel() {
  if (!st.d) return;
  const n = st.clases.length;
  const contar = (arr, idx) => Array.from({ length: n }, (_, k) => arr.filter((x) => x[idx] === k).length);
  const orig = contar(st.d.original, 0), mod = contar(st.d.detecciones, 0), tu = contar(st.anot, 0);
  const suma = (a) => a.reduce((s, v) => s + v, 0);
  $("conteo").innerHTML = st.clases.map((c, k) => `
    <tr>
      <td><i style="background:${COLORES[k]}"></i>${nombreClase(k)}</td>
      <td>${orig[k]}</td><td>${mod[k]}</td>
      <td class="tu ${tu[k] !== orig[k] ? "cambio" : ""}">${tu[k]}</td>
    </tr>`).join("");
  $("conteo-total").innerHTML = `<tr><td>Total</td><td>${suma(orig)}</td><td>${suma(mod)}</td>
    <td class="tu ${suma(tu) !== suma(orig) ? "cambio" : ""}">${suma(tu)}</td></tr>`;

  const sos = sospechas();
  const ul = $("sospechas");
  ul.innerHTML = "";
  sos.forEach(({ d, i }) => {
    const li = document.createElement("li");
    li.className = "sospecha" + (st.sel?.tipo === "det" && st.sel.i === i ? " seleccionada" : "");
    li.innerHTML = `<i style="background:${COLORES[d[0]]}"></i><span>${nombreClase(d[0])}</span>
      <span class="conf">${Math.round(d[1] * 100)}%</span><button class="boton-mini">Agregar</button>`;
    li.onclick = (e) => {
      if (e.target.tagName === "BUTTON") agregarDeteccion(i);
      else { st.sel = { tipo: "det", i }; pintarTodo(); }
    };
    ul.appendChild(li);
  });
  $("sin-sospechas").classList.toggle("oculto", sos.length > 0);
  $("agregar-todas").classList.toggle("oculto", sos.length < 2);
  $("ayuda-clase").textContent = st.sel?.tipo === "anot"
    ? "Recuadro seleccionado: elige una clase para cambiarla, o Supr para borrarlo."
    : "Elige con 1–5. Con un recuadro seleccionado, le cambia la clase.";
}

// ---------- Acciones ----------
function elegirClase(k) {
  st.clase = k;
  if (st.sel?.tipo === "anot") {
    guardarHistorial();
    st.anot[st.sel.i][0] = k;
    marcarSucio();
  }
  pintarClases();
  pintarTodo();
}

function agregarDeteccion(i) {
  const d = st.d.detecciones[i];
  guardarHistorial();
  st.anot.push([d[0], ...cajaDet(d)]);
  st.sel = { tipo: "anot", i: st.anot.length - 1 };
  marcarSucio();
  pintarTodo();
}

function agregarTodas() {
  const sos = sospechas();
  if (!sos.length) return;
  guardarHistorial();
  sos.forEach(({ d }) => st.anot.push([d[0], ...cajaDet(d)]));
  st.sel = null;
  marcarSucio();
  pintarTodo();
}

function borrarSeleccion() {
  if (st.sel?.tipo !== "anot") return;
  guardarHistorial();
  st.anot.splice(st.sel.i, 1);
  st.sel = null;
  marcarSucio();
  pintarTodo();
}

function deshacer() {
  if (!st.hist.length) return;
  st.anot = JSON.parse(st.hist.pop());
  st.sel = null;
  marcarSucio(true);
  pintarTodo();
}

// ---------- Lienzo ----------
function ajustarLienzo() {
  if (!st.img) return;
  const marco = $("marco");
  const w = marco.clientWidth - 24, h = marco.clientHeight - 24;
  st.escala = Math.min(w / st.img.naturalWidth, h / st.img.naturalHeight);
  const cw = Math.round(st.img.naturalWidth * st.escala), ch = Math.round(st.img.naturalHeight * st.escala);
  const dpr = window.devicePixelRatio || 1;
  lienzo.style.width = cw + "px";
  lienzo.style.height = ch + "px";
  lienzo.width = cw * dpr;
  lienzo.height = ch * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

const W = () => lienzo.clientWidth, H = () => lienzo.clientHeight;
const aPx = (b) => [b[0] * W(), b[1] * H(), b[2] * W(), b[3] * H()];

function etiqueta(texto, x, y, fondo, tinta) {
  ctx.font = "600 12px system-ui, -apple-system, sans-serif";
  const ancho = ctx.measureText(texto).width + 10, alto = 18;
  const ty = y - alto < 0 ? y : y - alto;
  const tx = Math.min(x, W() - ancho);
  ctx.fillStyle = fondo;
  ctx.beginPath();
  ctx.roundRect(tx, ty, ancho, alto, 4);
  ctx.fill();
  ctx.fillStyle = tinta;
  ctx.fillText(texto, tx + 5, ty + 13);
}

function pintarTodo() {
  pintarPanel();
  if (!st.img) return;
  ctx.clearRect(0, 0, W(), H());
  ctx.drawImage(st.img, 0, 0, W(), H());
  if (st.d.estado === "excluida") {
    ctx.fillStyle = "rgba(255,255,255,.72)";
    ctx.fillRect(0, 0, W(), H());
    etiqueta(`Excluida: ${st.d.nota || "sin motivo"}`, 10, 30, "#191919", "#fff");
    posicionarFlotante();
    return;
  }

  // Anotación original (referencia)
  if (st.verOriginal) {
    ctx.setLineDash([2, 3]);
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "rgba(255,255,255,.95)";
    st.d.original.forEach((a) => { const [x0, y0, x1, y1] = aPx(caja(a)); ctx.strokeRect(x0, y0, x1 - x0, y1 - y0); });
    ctx.setLineDash([]);
  }

  // Detecciones del modelo que no tienen recuadro tuyo
  if (st.verModelo) {
    for (const { d, i } of sospechas()) {
      const [x0, y0, x1, y1] = aPx(cajaDet(d));
      const sel = st.sel?.tipo === "det" && st.sel.i === i;
      // Neutro (negro + blanco) para no confundirse con ningún color de clase
      ctx.fillStyle = sel ? "rgba(255,255,255,.28)" : "rgba(255,255,255,.10)";
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.lineWidth = sel ? 5 : 4;
      ctx.strokeStyle = "rgba(20,20,20,.85)";
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.setLineDash([7, 5]);
      ctx.lineWidth = sel ? 2.5 : 2;
      ctx.strokeStyle = "#ffffff";
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.setLineDash([]);
      etiqueta(`¿${nombreClase(d[0])}? ${Math.round(d[1] * 100)}%`, x0, y0, AVISO, "#fff");
    }
  }

  // Tus anotaciones
  st.anot.forEach((a, i) => {
    const [x0, y0, x1, y1] = aPx(caja(a));
    const sel = st.sel?.tipo === "anot" && st.sel.i === i;
    ctx.fillStyle = COLORES[a[0]] + (sel ? "33" : "14");
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    ctx.lineWidth = sel ? 3 : 2;
    ctx.strokeStyle = COLORES[a[0]];
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    etiqueta(nombreClase(a[0]), x0, y0, COLORES[a[0]], TINTA_SOBRE[a[0]]);
    if (sel) {
      for (const [hx, hy] of [[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) {
        ctx.fillStyle = "#fff";
        ctx.strokeStyle = COLORES[a[0]];
        ctx.lineWidth = 2;
        ctx.fillRect(hx - 5, hy - 5, 10, 10);
        ctx.strokeRect(hx - 5, hy - 5, 10, 10);
      }
    }
  });

  // Recuadro que se está dibujando
  const ar = st.arrastre;
  if (ar?.modo === "dibujar") {
    const [x0, y0, x1, y1] = aPx(ordenar(ar.caja));
    ctx.setLineDash([5, 3]);
    ctx.lineWidth = 2;
    ctx.strokeStyle = COLORES[st.clase];
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.setLineDash([]);
  }

  posicionarFlotante();
}

function posicionarFlotante() {
  const f = $("flotante");
  if (st.sel?.tipo !== "det" || !st.verModelo || st.arrastre) { f.classList.add("oculto"); return; }
  const d = st.d.detecciones[st.sel.i];
  const [x0, y0, x1] = aPx(cajaDet(d));
  const r = lienzo.getBoundingClientRect(), m = $("marco").getBoundingClientRect();
  f.style.left = `${r.left - m.left + (x0 + x1) / 2}px`;
  f.style.top = `${Math.max(48, r.top - m.top + y0)}px`;
  $("flotante-texto").textContent = `¿Falta un recuadro de ${nombreClase(d[0]).toLowerCase()}?`;
  f.classList.remove("oculto");
}

// ---------- Interacción con el ratón ----------
function puntoNorm(e) {
  const r = lienzo.getBoundingClientRect();
  return [limitar((e.clientX - r.left) / r.width), limitar((e.clientY - r.top) / r.height)];
}

function ordenar(b) {
  return [Math.min(b[0], b[2]), Math.min(b[1], b[3]), Math.max(b[0], b[2]), Math.max(b[1], b[3])];
}

function dentro(p, b) { return p[0] >= b[0] && p[0] <= b[2] && p[1] >= b[1] && p[1] <= b[3]; }
const area = (b) => (b[2] - b[0]) * (b[3] - b[1]);

function esquinaBajo(p) {
  if (st.sel?.tipo !== "anot") return -1;
  const b = caja(st.anot[st.sel.i]);
  const esquinas = [[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]];
  return esquinas.findIndex(([x, y]) => Math.abs((x - p[0]) * W()) <= ASA && Math.abs((y - p[1]) * H()) <= ASA);
}

function anotBajo(p) {
  let mejor = -1;
  st.anot.forEach((a, i) => { if (dentro(p, caja(a)) && (mejor < 0 || area(caja(a)) < area(caja(st.anot[mejor])))) mejor = i; });
  return mejor;
}

function detBajo(p) {
  if (!st.verModelo) return -1;
  let mejor = -1, menor = Infinity;
  for (const { d, i } of sospechas()) {
    if (dentro(p, cajaDet(d)) && area(cajaDet(d)) < menor) { mejor = i; menor = area(cajaDet(d)); }
  }
  return mejor;
}

lienzo.addEventListener("pointerdown", (e) => {
  if (!st.d) return;
  lienzo.setPointerCapture(e.pointerId);
  const p = puntoNorm(e);
  const esq = esquinaBajo(p);
  if (esq >= 0) {
    guardarHistorial();
    st.arrastre = { modo: "redim", esq, movido: false };
    return;
  }
  const ia = anotBajo(p);
  if (ia >= 0) {
    st.sel = { tipo: "anot", i: ia };
    st.clase = st.anot[ia][0];
    pintarClases();
    st.arrastre = { modo: "mover", p0: p, caja0: caja(st.anot[ia]), movido: false };
    pintarTodo();
    return;
  }
  st.arrastre = { modo: "pendiente", p0: p, det: detBajo(p), px0: [e.clientX, e.clientY] };
});

lienzo.addEventListener("pointermove", (e) => {
  const p = puntoNorm(e);
  const ar = st.arrastre;
  if (!ar) {
    const esq = esquinaBajo(p);
    lienzo.style.cursor = esq >= 0 ? (esq === 0 || esq === 3 ? "nwse-resize" : "nesw-resize")
      : anotBajo(p) >= 0 ? "move" : detBajo(p) >= 0 ? "pointer" : "crosshair";
    return;
  }
  if (ar.modo === "pendiente") {
    if (Math.hypot(e.clientX - ar.px0[0], e.clientY - ar.px0[1]) > 4) {
      st.arrastre = { modo: "dibujar", caja: [ar.p0[0], ar.p0[1], p[0], p[1]] };
      st.sel = null;
    }
  } else if (ar.modo === "dibujar") {
    ar.caja[2] = p[0];
    ar.caja[3] = p[1];
  } else if (ar.modo === "mover") {
    if (!ar.movido) { guardarHistorial(); ar.movido = true; }
    const [x0, y0, x1, y1] = ar.caja0;
    const dx = Math.min(Math.max(p[0] - ar.p0[0], -x0), 1 - x1);
    const dy = Math.min(Math.max(p[1] - ar.p0[1], -y0), 1 - y1);
    st.anot[st.sel.i].splice(1, 4, x0 + dx, y0 + dy, x1 + dx, y1 + dy);
    marcarSucio();
  } else if (ar.modo === "redim") {
    const a = st.anot[st.sel.i];
    const ix = ar.esq % 2 === 0 ? 1 : 3, iy = ar.esq < 2 ? 2 : 4;
    a[ix] = p[0];
    a[iy] = p[1];
    ar.movido = true;
    marcarSucio();
  }
  pintarTodo();
});

lienzo.addEventListener("pointerup", () => {
  const ar = st.arrastre;
  st.arrastre = null;
  if (!ar) return;
  if (ar.modo === "pendiente") {
    st.sel = ar.det >= 0 ? { tipo: "det", i: ar.det } : null;
  } else if (ar.modo === "dibujar") {
    const b = ordenar(ar.caja);
    if ((b[2] - b[0]) * W() > 6 && (b[3] - b[1]) * H() > 6) {
      guardarHistorial();
      st.anot.push([st.clase, ...b]);
      st.sel = { tipo: "anot", i: st.anot.length - 1 };
      marcarSucio();
    }
  } else if (ar.modo === "redim") {
    const a = st.anot[st.sel.i];
    a.splice(1, 4, ...ordenar(caja(a)));
    if (!ar.movido) st.hist.pop();
  }
  pintarTodo();
});

// ---------- Controles ----------
document.querySelectorAll(".filtro").forEach((b) => (b.onclick = () => aplicarFiltro(b.dataset.filtro)));
$("ver-modelo").onchange = (e) => { st.verModelo = e.target.checked; if (!st.verModelo && st.sel?.tipo === "det") st.sel = null; pintarTodo(); };
$("ver-original").onchange = (e) => { st.verOriginal = e.target.checked; pintarTodo(); };
$("btn-guardar").onclick = guardar;
$("btn-restaurar").onclick = restaurar;
$("btn-excluir").onclick = excluir;
$("agregar-todas").onclick = agregarTodas;
$("flotante-agregar").onclick = () => st.sel?.tipo === "det" && agregarDeteccion(st.sel.i);
$("nota").oninput = () => marcarSucio();
$("btn-ayuda").onclick = () => $("modal-ayuda").classList.remove("oculto");
$("cerrar-ayuda").onclick = () => $("modal-ayuda").classList.add("oculto");
$("modal-ayuda").onclick = (e) => { if (e.target.id === "modal-ayuda") $("modal-ayuda").classList.add("oculto"); };

// Los botones pierden el foco al usarlos, así Enter no los vuelve a activar.
document.addEventListener("click", (e) => e.target.closest("button")?.blur());

function alternar(id) { const c = $(id); c.checked = !c.checked; c.onchange({ target: c }); }

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "TEXTAREA") {
    if (e.key === "Escape") e.target.blur();
    return;
  }
  const modal = !$("modal-ayuda").classList.contains("oculto");
  if (e.key === "Escape") {
    if (modal) $("modal-ayuda").classList.add("oculto");
    else { st.sel = null; pintarTodo(); }
    return;
  }
  if (modal) return;
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") { e.preventDefault(); deshacer(); return; }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const n = parseInt(e.key, 10);
  if (n >= 1 && n <= st.clases.length) elegirClase(n - 1);
  else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); borrarSeleccion(); }
  else if (e.key === "Enter") { e.preventDefault(); guardar(); }
  else if (e.key === "ArrowRight") cargar(st.idx + 1);
  else if (e.key === "ArrowLeft") cargar(st.idx - 1);
  else if (e.key.toLowerCase() === "a" && st.sel?.tipo === "det") agregarDeteccion(st.sel.i);
  else if (e.key.toLowerCase() === "x") excluir();
  else if (e.key.toLowerCase() === "m") alternar("ver-modelo");
  else if (e.key.toLowerCase() === "o") alternar("ver-original");
  else if (e.key === "?") $("modal-ayuda").classList.remove("oculto");
});

window.addEventListener("resize", () => { ajustarLienzo(); pintarTodo(); });
window.addEventListener("beforeunload", (e) => { if (st.sucio) { e.preventDefault(); e.returnValue = ""; } });

iniciar().catch((err) => alert("No se pudo cargar: " + err.message));
