"""Revisor de etiquetas: interfaz web local para revisar y corregir las anotaciones del conjunto de prueba.

Uso:
    python revisor/servidor.py
    python revisor/servidor.py --dataset data/trozado_pollo_piezas --evaluacion resultados/v1/evaluacion.json --puerto 8765

Abre http://localhost:8765 en el navegador. Muestra cada imagen de prueba con sus anotaciones
originales y las detecciones del modelo, y deja dibujar, mover, cambiar o borrar recuadros.

Las correcciones NO modifican el dataset. Se guardan aparte:
    data/revision/labels/test/<imagen>.txt   anotaciones corregidas, formato YOLO
    data/revision/revision.json              estado de cada imagen: "revisada" (con conteo y nota)
                                             o "excluida" (con el motivo)

Solo usa la biblioteca estándar de Python.
"""
import argparse
import hashlib
import json
import mimetypes
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

RAIZ_REPO = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"
ARCHIVOS_WEB = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js", "/estilos.css": "estilos.css"}
SPLIT = "test"
CONF_SOSPECHA = 0.4      # detección con esta confianza o más...
IOU_SOSPECHA = 0.3       # ...y sin anotación que se solape más que esto = posible pieza sin anotar
MAX_CUERPO = 1_000_000


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def leer_yolo(ruta: Path):
    """Devuelve [[clase, x0, y0, x1, y1], ...] normalizado, o None si el archivo no existe."""
    if not ruta.exists():
        return None
    cajas = []
    for linea in ruta.read_text().splitlines():
        p = linea.split()
        if len(p) >= 5:
            c, x, y, w, h = int(p[0]), *map(float, p[1:5])
            cajas.append([c, round(x - w / 2, 5), round(y - h / 2, 5), round(x + w / 2, 5), round(y + h / 2, 5)])
    return cajas


class Estado:
    def __init__(self, dataset: Path, evaluacion: Path, salida: Path):
        self.dir_img = dataset / "images" / SPLIT
        self.dir_lbl = dataset / "labels" / SPLIT
        self.dir_corr = salida / "labels" / SPLIT
        self.ruta_revision = salida / "revision.json"
        ev = json.loads(evaluacion.read_text())
        self.clases = ev["clases"]
        self.umbral = ev["umbral"]
        self.detecciones = {i["imagen"]: i["detecciones"] for i in ev["imagenes_test"]}
        self.revision = json.loads(self.ruta_revision.read_text()) if self.ruta_revision.exists() else {}

    def originales(self, nombre):
        return leer_yolo(self.dir_lbl / (Path(nombre).stem + ".txt")) or []

    def sospechas(self, nombre, anotaciones):
        return [d for d in self.detecciones[nombre]
                if d[1] >= CONF_SOSPECHA and max((iou(d[2:], a[1:]) for a in anotaciones), default=0) < IOU_SOSPECHA]

    def lista(self):
        filas = []
        for nombre, dets in self.detecciones.items():
            orig = self.originales(nombre)
            sos = len(self.sospechas(nombre, orig))
            dif = len(dets) - len(orig)
            rev = self.revision.get(nombre, {})
            filas.append({
                "imagen": nombre, "anotadas": len(orig), "modelo": len(dets), "sospechas": sos,
                "grupo": "sospechosa" if sos else ("diferencia" if dif else "ok"),
                "estado": rev.get("estado"), "revisadas_piezas": rev.get("piezas"),
            })
        orden = {"sospechosa": 0, "diferencia": 1, "ok": 2}
        filas.sort(key=lambda f: (orden[f["grupo"]], -f["sospechas"], -abs(f["modelo"] - f["anotadas"]), f["imagen"]))
        return filas

    def detalle(self, nombre):
        orig = self.originales(nombre)
        corr = leer_yolo(self.dir_corr / (Path(nombre).stem + ".txt"))
        rev = self.revision.get(nombre, {})
        return {"imagen": nombre, "clases": self.clases, "umbral": self.umbral,
                "original": orig, "anotaciones": corr if corr is not None else orig,
                "corregida": corr is not None, "detecciones": self.detecciones[nombre],
                "estado": rev.get("estado"), "nota": rev.get("nota", rev.get("motivo", ""))}

    def guardar(self, nombre, anotaciones, nota):
        limpias = []
        for a in anotaciones:
            c = int(a[0])
            x0, y0, x1, y1 = (min(max(float(v), 0.0), 1.0) for v in a[1:5])
            x0, x1 = sorted((x0, x1))
            y0, y1 = sorted((y0, y1))
            if 0 <= c < len(self.clases) and x1 - x0 > 0.003 and y1 - y0 > 0.003:
                limpias.append((c, x0, y0, x1, y1))
        self.dir_corr.mkdir(parents=True, exist_ok=True)
        (self.dir_corr / (Path(nombre).stem + ".txt")).write_text("".join(
            f"{c} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}\n" for c, x0, y0, x1, y1 in limpias))
        por_clase = {k: sum(1 for c, *_ in limpias if c == i) for i, k in enumerate(self.clases)}
        self.revision[nombre] = {
            "estado": "revisada",
            "md5": hashlib.md5((self.dir_img / nombre).read_bytes()).hexdigest(),
            "piezas": len(limpias), "por_clase": por_clase,
            "piezas_originales": len(self.originales(nombre)),
            "nota": str(nota)[:2000], "fecha": datetime.now().isoformat(timespec="seconds"),
        }
        self._escribir_revision()
        return self.revision[nombre]

    def excluir(self, nombre, motivo):
        """Marca la imagen para quitarla del dataset y de la evaluación (p. ej. un dibujo, o piezas fuera de las 5 clases)."""
        (self.dir_corr / (Path(nombre).stem + ".txt")).unlink(missing_ok=True)
        self.revision[nombre] = {
            "estado": "excluida",
            "md5": hashlib.md5((self.dir_img / nombre).read_bytes()).hexdigest(),
            "motivo": str(motivo)[:2000], "fecha": datetime.now().isoformat(timespec="seconds"),
        }
        self._escribir_revision()
        return self.revision[nombre]

    def restaurar(self, nombre):
        (self.dir_corr / (Path(nombre).stem + ".txt")).unlink(missing_ok=True)
        self.revision.pop(nombre, None)
        self._escribir_revision()

    def _escribir_revision(self):
        self.ruta_revision.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ruta_revision.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.revision, indent=1, ensure_ascii=False, sort_keys=True))
        tmp.replace(self.ruta_revision)


def crear_manejador(estado: Estado):
    class Manejador(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _responder(self, codigo, cuerpo, tipo="application/json; charset=utf-8"):
            datos = json.dumps(cuerpo, ensure_ascii=False).encode() if tipo.startswith("application/json") else cuerpo
            self.send_response(codigo)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(datos)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(datos)

        def _nombre_valido(self, nombre):
            return nombre in estado.detecciones

        def do_GET(self):
            url = urlparse(self.path)
            if url.path in ARCHIVOS_WEB:
                ruta = WEB / ARCHIVOS_WEB[url.path]
                return self._responder(200, ruta.read_bytes(), mimetypes.guess_type(ruta.name)[0] + "; charset=utf-8")
            if url.path == "/api/lista":
                return self._responder(200, {"clases": estado.clases, "imagenes": estado.lista()})
            if url.path == "/api/imagen":
                nombre = parse_qs(url.query).get("nombre", [""])[0]
                if not self._nombre_valido(nombre):
                    return self._responder(404, {"error": "imagen desconocida"})
                return self._responder(200, estado.detalle(nombre))
            if url.path.startswith("/img/"):
                nombre = unquote(url.path[len("/img/"):])
                if not self._nombre_valido(nombre):
                    return self._responder(404, {"error": "imagen desconocida"})
                ruta = estado.dir_img / nombre
                return self._responder(200, ruta.read_bytes(), mimetypes.guess_type(ruta.name)[0] or "image/jpeg")
            self._responder(404, {"error": "no encontrado"})

        def do_POST(self):
            largo = int(self.headers.get("Content-Length", 0))
            if largo > MAX_CUERPO:
                return self._responder(413, {"error": "demasiado grande"})
            try:
                datos = json.loads(self.rfile.read(largo) or b"{}")
            except json.JSONDecodeError:
                return self._responder(400, {"error": "JSON inválido"})
            nombre = datos.get("imagen", "")
            if not self._nombre_valido(nombre):
                return self._responder(404, {"error": "imagen desconocida"})
            if self.path == "/api/guardar":
                return self._responder(200, estado.guardar(nombre, datos.get("anotaciones", []), datos.get("nota", "")))
            if self.path == "/api/excluir":
                return self._responder(200, estado.excluir(nombre, datos.get("motivo", "")))
            if self.path == "/api/restaurar":
                estado.restaurar(nombre)
                return self._responder(200, estado.detalle(nombre))
            self._responder(404, {"error": "no encontrado"})

    return Manejador


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default=RAIZ_REPO / "data" / "trozado_pollo_piezas", type=Path)
    ap.add_argument("--evaluacion", default=RAIZ_REPO / "resultados" / "v1" / "evaluacion.json", type=Path)
    ap.add_argument("--salida", default=RAIZ_REPO / "data" / "revision", type=Path)
    ap.add_argument("--puerto", default=8765, type=int)
    ap.add_argument("--no-abrir", action="store_true", help="no abrir el navegador automáticamente")
    args = ap.parse_args()

    if not (args.dataset / "images" / SPLIT).exists():
        raise SystemExit(f"No encuentro {args.dataset / 'images' / SPLIT}. Genera el dataset con scripts/preparar_dataset.py")
    if not args.evaluacion.exists():
        raise SystemExit(f"No encuentro {args.evaluacion}. Genéralo con scripts/evaluar_modelo.py")

    estado = Estado(args.dataset, args.evaluacion, args.salida)
    servidor = ThreadingHTTPServer(("127.0.0.1", args.puerto), crear_manejador(estado))
    url = f"http://localhost:{args.puerto}"
    print(f"Revisor de etiquetas en {url}  (Ctrl+C para salir)")
    print(f"Correcciones en {args.salida}")
    if not args.no_abrir:
        webbrowser.open(url)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nListo.")


if __name__ == "__main__":
    main()
