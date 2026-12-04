"""Unifica datasets públicos de Roboflow en un dataset YOLO de 5 clases de trozado.

Uso:
    python preparar_dataset.py <carpeta_descargas_roboflow> <carpeta_salida>

Fuentes (exportadas en formato YOLOv8, licencia CC BY 4.0):
    dilo/chicken-parts v1        (prioridad 1)
    learndetect/chicken-meat v3  (prioridad 2)

Pasos:
    1. Traduce las clases de cada fuente a las 5 clases del proyecto.
    2. Agrupa imágenes casi iguales (copias aumentadas de una misma foto y
       fotogramas cercanos de un mismo video) para que un grupo quede entero en
       train, val o test, sin fugas.
    3. Quita duplicados entre fuentes con hash perceptual: si la misma foto está
       en las dos, queda la de la fuente con mayor prioridad.
    4. Divide por grupos 80/10/10 y escribe data.yaml y un resumen.
"""
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
import yaml
from PIL import Image

CLASES = ["pierna", "encuentro", "media_pechuga", "ala", "pierna_entera"]

FUENTES = [
    dict(nombre="dilo-chicken-parts", carpeta="dilo__chicken-parts_v1",
         mapa={"baget": "pierna", "but": "pierna_entera", "gogus": "media_pechuga",
               "kanat": "ala", "incik": None}),
    dict(nombre="learndetect-chicken-meat", carpeta="learndetect__chicken-meat_v3",
         mapa={"leg": "pierna", "thigh": "encuentro", "breast": "media_pechuga",
               "wing": "ala", "quater": "pierna_entera"}),
]

PROPORCION = (0.8, 0.1, 0.1)
SEMILLA = 42
DIST_DUPLICADO = 6          # distancia de Hamming máxima entre hashes perceptuales
BLOQUE_FOTOGRAMAS = 1000    # fotogramas de video a menos de esta distancia van al mismo grupo
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def tallo_original(nombre: str) -> str:
    """Nombre de la foto original, sin el sufijo .rf.<hash> que agrega Roboflow."""
    s = Path(nombre).stem.split(".rf.")[0]
    return re.sub(r"_(jpg|jpeg|png|bmp|webp)$", "", s, flags=re.I)


def clave_grupo(tallo: str) -> str:
    m = re.match(r"^(.*?)[_-]?(\d+)$", tallo)
    if m and int(m.group(2)) >= BLOQUE_FOTOGRAMAS:
        return f"{m.group(1)}#{int(m.group(2)) // BLOQUE_FOTOGRAMAS}"
    return tallo


def poli_a_caja(v):
    xs, ys = v[0::2], v[1::2]
    x0, x1 = max(min(xs), 0.0), min(max(xs), 1.0)
    y0, y1 = max(min(ys), 0.0), min(max(ys), 1.0)
    return [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]


def leer_fuente(base: Path, f: dict, prioridad: int):
    ruta = base / f["carpeta"]
    nombres = yaml.safe_load(open(ruta / "data.yaml"))["names"]
    nombres = list(nombres.values()) if isinstance(nombres, dict) else list(nombres)
    registros, sin_mapa = [], Counter()
    for split in ("train", "valid", "test"):
        dimg = ruta / split / "images"
        if not dimg.exists():
            continue
        for img in sorted(dimg.iterdir()):
            if img.suffix.lower() not in EXT:
                continue
            lbl = ruta / split / "labels" / (img.stem + ".txt")
            cajas = []
            for linea in (lbl.read_text().splitlines() if lbl.exists() else []):
                p = linea.split()
                if len(p) < 5:
                    continue
                origen = nombres[int(p[0])]
                if origen not in f["mapa"]:
                    sin_mapa[origen] += 1
                    continue
                destino = f["mapa"][origen]
                if destino is None:
                    continue
                v = list(map(float, p[1:]))
                caja = v if len(v) == 4 else poli_a_caja(v)
                if caja[2] > 0.002 and caja[3] > 0.002:
                    cajas.append((CLASES.index(destino), *caja))
            tallo = tallo_original(img.name)
            registros.append(dict(img=img, cajas=cajas, fuente=f["nombre"], prioridad=prioridad,
                                  grupo=f"{f['nombre']}/{clave_grupo(tallo)}"))
    return registros, sin_mapa


def dividir_estratificado(registros):
    """Asigna grupos completos a train/val/test buscando que cada clase quede cerca de PROPORCION.

    Los grupos se recorren empezando por los que contienen la clase más escasa; cada uno va
    al split al que más le falta (relativo a su meta) de las clases que contiene.
    """
    por_grupo = defaultdict(Counter)
    for r in registros:
        por_grupo[r["grupo"]]["_img"] += 1
        for c, *_ in r["cajas"]:
            por_grupo[r["grupo"]][c] += 1
    total = Counter()
    for cnt in por_grupo.values():
        total.update(cnt)
    splits = ("train", "val", "test")
    meta = {s: {k: total[k] * p for k in total} for s, p in zip(splits, PROPORCION)}
    actual = {s: Counter() for s in splits}

    grupos = list(por_grupo)
    random.Random(SEMILLA).shuffle(grupos)

    def rareza(g):
        clases = [k for k in por_grupo[g] if k != "_img"]
        return min((total[k] for k in clases), default=float("inf"))

    grupos.sort(key=rareza)
    asignacion = {}
    for g in grupos:
        cnt = por_grupo[g]
        claves = [k for k in cnt if k != "_img"] or ["_img"]

        def deficit(s):
            return sum((meta[s][k] - actual[s][k]) / max(total[k], 1) for k in claves)

        destino = max(splits, key=deficit)
        asignacion[g] = destino
        actual[destino].update(cnt)
    return asignacion


def main(base: Path, salida: Path):
    registros = []
    for i, f in enumerate(FUENTES):
        r, sin_mapa = leer_fuente(base, f, i)
        print(f"{f['nombre']}: {len(r)} imágenes", f"| clases sin mapear: {dict(sin_mapa)}" if sin_mapa else "")
        registros += r

    # Duplicados entre fuentes (dentro de una misma fuente las copias ya están agrupadas).
    registros.sort(key=lambda r: r["prioridad"])
    hashes = [imagehash.phash(Image.open(r["img"]).convert("L")) for r in registros]
    bits = np.array([h.hash.flatten() for h in hashes], dtype=bool)
    quedan, vistos_por_fuente = [], defaultdict(list)
    eliminados = 0
    for i, r in enumerate(registros):
        otras = [j for fuente, idx in vistos_por_fuente.items() if fuente != r["fuente"] for j in idx]
        if otras and (bits[otras] != bits[i]).sum(1).min() <= DIST_DUPLICADO:
            eliminados += 1
            continue
        vistos_por_fuente[r["fuente"]].append(i)
        quedan.append(r)
    print(f"Duplicados entre fuentes eliminados: {eliminados}  ->  quedan {len(quedan)} imágenes")

    asignacion = dividir_estratificado(quedan)
    n = len(asignacion)

    if salida.exists():
        shutil.rmtree(salida)
    for s in ("train", "val", "test"):
        (salida / "images" / s).mkdir(parents=True)
        (salida / "labels" / s).mkdir(parents=True)

    conteo = defaultdict(Counter)
    for k, r in enumerate(quedan):
        s = asignacion[r["grupo"]]
        nombre = f"{r['fuente']}_{k:05d}"
        shutil.copy(r["img"], salida / "images" / s / (nombre + r["img"].suffix.lower()))
        (salida / "labels" / s / (nombre + ".txt")).write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in r["cajas"]))
        conteo[s]["_imagenes"] += 1
        conteo[s][f"_fuente:{r['fuente']}"] += 1
        for c, *_ in r["cajas"]:
            conteo[s][CLASES[c]] += 1

    yaml.safe_dump({"path": ".", "train": "images/train", "val": "images/val", "test": "images/test",
                    "names": {i: c for i, c in enumerate(CLASES)}},
                   open(salida / "data.yaml", "w"), sort_keys=False, allow_unicode=True)
    resumen = {s: dict(conteo[s]) for s in ("train", "val", "test")}
    resumen["grupos"] = n
    json.dump(resumen, open(salida / "resumen.json", "w"), indent=1, ensure_ascii=False)

    claves = ["_imagenes"] + CLASES + sorted({k for s in conteo.values() for k in s if k.startswith("_fuente")})
    print(f"\n{'':32s}{'train':>8s}{'val':>8s}{'test':>8s}")
    for c in claves:
        print(f"{c:32s}" + "".join(f"{conteo[s][c]:8d}" for s in ("train", "val", "test")))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
