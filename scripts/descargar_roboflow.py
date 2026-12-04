"""Descarga desde Roboflow Universe los datasets públicos que usa el proyecto.

Uso:
    python descargar_roboflow.py <carpeta_destino>

La API key de Roboflow se lee de la variable de entorno ROBOFLOW_API_KEY o, si no
existe, del archivo ~/.roboflow_key. Nunca se escribe en el repositorio.

Cada dataset se descarga en formato YOLOv8 en su propia carpeta:
    <destino>/<workspace>__<proyecto>_v<version>/
"""
import io
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

DATASETS = [
    ("dilo/chicken-parts", 1),
    ("learndetect/chicken-meat", 3),
]


def leer_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        ruta = Path.home() / ".roboflow_key"
        if not ruta.exists():
            sys.exit("Falta la API key: define ROBOFLOW_API_KEY o crea ~/.roboflow_key")
        key = ruta.read_text().strip()
    return key


def descargar(proyecto: str, version: int, destino: Path, key: str) -> None:
    carpeta = destino / f"{proyecto.replace('/', '__')}_v{version}"
    carpeta.mkdir(parents=True, exist_ok=True)
    url = f"https://api.roboflow.com/{proyecto}/{version}/yolov8?api_key={key}"
    with urllib.request.urlopen(url, timeout=120) as r:
        enlace = json.load(r).get("export", {}).get("link")
    if not enlace:
        raise RuntimeError(f"Roboflow no devolvió enlace de descarga para {proyecto} v{version}")
    with urllib.request.urlopen(enlace, timeout=600) as r:
        zf = zipfile.ZipFile(io.BytesIO(r.read()))
    for nombre in zf.namelist():
        if nombre.startswith("/") or ".." in nombre.split("/"):
            raise ValueError(f"Ruta no segura dentro del zip: {nombre}")
    zf.extractall(carpeta)
    print(f"OK {proyecto} v{version} -> {carpeta}")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    destino = Path(sys.argv[1])
    key = leer_key()
    for proyecto, version in DATASETS:
        try:
            descargar(proyecto, version, destino, key)
        except Exception as e:  # el mensaje nunca incluye la key
            print(f"ERROR {proyecto} v{version}: {type(e).__name__}: {str(e).replace(key, '***')}")


if __name__ == "__main__":
    main()
