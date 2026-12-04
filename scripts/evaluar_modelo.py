"""Evalúa un modelo entrenado: detección por clase y precisión del conteo.

Uso:
    python scripts/evaluar_modelo.py <pesos.pt> <carpeta_dataset> <carpeta_salida> [--revision <carpeta>]

Ejemplos:
    python scripts/evaluar_modelo.py resultados/v1/best.pt data/trozado_pollo_piezas resultados/v1
    python scripts/evaluar_modelo.py resultados/v1/best.pt data/trozado_pollo_piezas resultados/v1 --revision data/revision

Con --revision usa las etiquetas corregidas a mano con el revisor (revisor/servidor.py) y deja fuera
las imágenes excluidas. El resultado se guarda en evaluacion_revisada.json en vez de evaluacion.json.

Corre en CPU (tarda unos minutos) y escribe <carpeta_salida>/evaluacion.json con:
    deteccion_test   mAP50 y mAP50-95 por clase, y precisión y exhaustividad por clase
                     con el umbral elegido
    matriz_confusion qué clase real terminó como qué clase predicha (o no detectada)
    umbral           el umbral de confianza elegido en validación
    barrido_val      error de conteo para cada umbral probado en validación
    conteo_test      error de conteo en prueba con el umbral elegido
    imagenes_test    por imagen: piezas reales, detecciones y diferencia de conteo

graficas_resultados.py lee ese archivo para dibujar las gráficas del README.
"""
import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO

CLASES = ["pierna", "encuentro", "media_pechuga", "ala", "pierna_entera"]
IMGSZ = 640
CONF_MIN = 0.05                                         # se predice una vez con este mínimo
UMBRALES = np.round(np.arange(0.05, 0.80, 0.05), 2)     # y luego se filtra con cada umbral
IOU_COINCIDE = 0.5                                      # una detección "acierta" si se solapa >= 50%
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def leer_etiquetas(lbl: Path):
    """Devuelve (clases, cajas xyxy normalizadas) de un archivo de etiquetas YOLO."""
    filas = [l.split() for l in lbl.read_text().splitlines() if l.strip()] if lbl.exists() else []
    cls = np.array([int(f[0]) for f in filas], dtype=int)
    xywh = np.array([[float(v) for v in f[1:5]] for f in filas]).reshape(-1, 4)
    xyxy = np.c_[xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2]
    return cls, xyxy


def predecir_split(model, raiz: Path, split: str):
    """Corre el modelo imagen por imagen y guarda etiquetas reales y detecciones."""
    datos = []
    for img in sorted((raiz / "images" / split).iterdir()):
        if img.suffix.lower() not in EXT:
            continue
        cls_r, cajas_r = leer_etiquetas(raiz / "labels" / split / (img.stem + ".txt"))
        r = model.predict(str(img), conf=CONF_MIN, imgsz=IMGSZ, device="cpu", verbose=False)[0]
        datos.append(dict(
            imagen=img.name, cls_real=cls_r, cajas_real=cajas_r,
            cls_pred=r.boxes.cls.numpy().astype(int), conf_pred=r.boxes.conf.numpy(),
            cajas_pred=r.boxes.xyxyn.numpy()))
    return datos


def error_conteo(datos, conf):
    """Compara, imagen por imagen, cuántas piezas hay y cuántas cuenta el modelo."""
    err_total, exactas = [], 0
    err_clase = {c: [] for c in CLASES}
    real_c, pred_c = Counter(), Counter()
    for d in datos:
        real = Counter(d["cls_real"].tolist())
        pred = Counter(d["cls_pred"][d["conf_pred"] >= conf].tolist())
        n_real, n_pred = sum(real.values()), sum(pred.values())
        err_total.append(abs(n_pred - n_real))
        exactas += n_pred == n_real
        real_c.update(real)
        pred_c.update(pred)
        for i, c in enumerate(CLASES):
            err_clase[c].append(abs(pred[i] - real[i]))
    total_real, total_pred = sum(real_c.values()), sum(pred_c.values())
    return {
        "umbral": float(conf),
        "imagenes": len(datos),
        "imagenes_con_conteo_exacto_%": round(100 * exactas / len(datos), 1),
        "error_medio_por_imagen": round(float(np.mean(err_total)), 3),
        "piezas_reales": total_real,
        "piezas_contadas": total_pred,
        "diferencia_global_%": round(100 * (total_pred - total_real) / max(total_real, 1), 1),
        "por_clase": {c: {"reales": real_c[i], "contadas": pred_c[i],
                          "error_medio_por_imagen": round(float(np.mean(err_clase[c])), 3)}
                      for i, c in enumerate(CLASES)},
    }


def iou(a, b):
    """IoU entre cada caja de a (N,4) y cada caja de b (M,4), en formato xyxy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda c: (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def matriz_confusion(datos, conf):
    """Empareja detecciones con piezas reales (IoU >= 0.5, sin mirar la clase).

    Filas: clase real, más una fila "ninguna" para detecciones sin pieza real debajo.
    Columnas: clase predicha, más una columna "no_detectada" para piezas que el modelo no vio.
    """
    n = len(CLASES)
    m = np.zeros((n + 1, n + 1), dtype=int)
    for d in datos:
        keep = d["conf_pred"] >= conf
        cls_p, cajas_p, conf_p = d["cls_pred"][keep], d["cajas_pred"][keep], d["conf_pred"][keep]
        orden = np.argsort(-conf_p)
        cls_p, cajas_p = cls_p[orden], cajas_p[orden]
        ious = iou(cajas_p, d["cajas_real"])
        usada = np.zeros(len(d["cls_real"]), dtype=bool)
        for i in range(len(cls_p)):
            candidatos = np.where(~usada & (ious[i] >= IOU_COINCIDE))[0] if ious.size else []
            if len(candidatos):
                j = candidatos[np.argmax(ious[i, candidatos])]
                usada[j] = True
                m[d["cls_real"][j], cls_p[i]] += 1
            else:
                m[n, cls_p[i]] += 1                      # detección de más
        for j in np.where(~usada)[0]:
            m[d["cls_real"][j], n] += 1                  # pieza no detectada
    return m


def vista_revisada(raiz: Path, revision: Path, destino: Path):
    """Arma en <destino> una copia del dataset con las correcciones aplicadas.

    revision.json dice, por imagen de prueba, si fue "revisada" (sus etiquetas están en
    <revision>/labels/test/) o "excluida" (no entra a la evaluación).
    """
    estado = json.loads((revision / "revision.json").read_text())
    cuenta = {"corregidas": 0, "excluidas": 0}
    for split in ("train", "val", "test"):
        (destino / "labels" / split).mkdir(parents=True)
        (destino / "images" / split).mkdir(parents=True)
        for img in (raiz / "images" / split).iterdir():
            info = estado.get(img.name, {}) if split == "test" else {}
            if info.get("estado") == "excluida":
                cuenta["excluidas"] += 1
                continue
            corregida = revision / "labels" / split / (img.stem + ".txt")
            origen = corregida if info.get("estado") == "revisada" and corregida.exists() else \
                raiz / "labels" / split / (img.stem + ".txt")
            cuenta["corregidas"] += origen == corregida
            # Prueba y validación se copian (así Ultralytics no sigue el enlace hasta las etiquetas
            # originales); entrenamiento no se evalúa y basta con un enlace.
            if split == "train":
                os.symlink(img.resolve(), destino / "images" / split / img.name)
            else:
                shutil.copy(img, destino / "images" / split / img.name)
            if origen.exists():
                (destino / "labels" / split / origen.name).write_text(origen.read_text())
    cfg = yaml.safe_load(open(raiz / "data.yaml"))
    yaml.safe_dump(cfg, open(destino / "data.yaml", "w"))
    return cuenta


def main(pesos: str, raiz: Path, salida: Path, revision: Path = None):
    if revision:
        tmp_rev = tempfile.TemporaryDirectory()
        cuenta = vista_revisada(raiz, revision, Path(tmp_rev.name))
        print(f"Revisión aplicada: {cuenta['corregidas']} imágenes con etiquetas corregidas, "
              f"{cuenta['excluidas']} excluidas")
        raiz = Path(tmp_rev.name)
    model = YOLO(pesos)

    # 1. mAP en prueba, con la evaluación estándar de Ultralytics.
    with tempfile.TemporaryDirectory() as tmp:
        cfg = yaml.safe_load(open(raiz / "data.yaml"))
        cfg["path"] = str(raiz.resolve())
        ruta_cfg = Path(tmp) / "data.yaml"
        yaml.safe_dump(cfg, open(ruta_cfg, "w"))
        met = model.val(data=str(ruta_cfg), split="test", imgsz=IMGSZ, device="cpu",
                        plots=False, verbose=False, project=tmp, name="val")
    ap50 = dict(zip(met.box.ap_class_index.tolist(), met.box.ap50.tolist()))
    ap = dict(zip(met.box.ap_class_index.tolist(), met.box.ap.tolist()))

    # 2. Predicciones guardadas para probar umbrales sin volver a correr el modelo.
    print("Prediciendo validación...")
    val = predecir_split(model, raiz, "val")
    print("Prediciendo prueba...")
    test = predecir_split(model, raiz, "test")

    # 3. Umbral: el de menor error de conteo en validación (en empate, el más alto).
    barrido = [error_conteo(val, c) for c in UMBRALES]
    mejor = min(barrido, key=lambda b: (b["error_medio_por_imagen"], -b["umbral"]))
    umbral = mejor["umbral"]

    # 4. Conteo y detección en prueba con ese umbral.
    conteo = error_conteo(test, umbral)
    m = matriz_confusion(test, umbral)
    n = len(CLASES)
    deteccion = {"mAP50": round(float(met.box.map50), 3), "mAP50-95": round(float(met.box.map), 3),
                 "por_clase": {}}
    for i, c in enumerate(CLASES):
        aciertos = int(m[i, i])
        deteccion["por_clase"][c] = {
            "AP50": round(ap50.get(i, 0.0), 3),
            "AP50-95": round(ap.get(i, 0.0), 3),
            "exhaustividad": round(aciertos / max(m[i, :].sum(), 1), 3),   # de las reales, cuántas encontró bien
            "precision": round(aciertos / max(m[:, i].sum(), 1), 3),       # de las marcadas, cuántas eran correctas
        }

    imagenes = []
    for d in test:
        keep = d["conf_pred"] >= umbral
        imagenes.append({
            "imagen": d["imagen"],
            "reales": [[int(c), *map(lambda v: round(float(v), 4), b)] for c, b in zip(d["cls_real"], d["cajas_real"])],
            "detecciones": [[int(c), round(float(s), 3), *map(lambda v: round(float(v), 4), b)]
                            for c, s, b in zip(d["cls_pred"][keep], d["conf_pred"][keep], d["cajas_pred"][keep])],
            "diferencia": int(keep.sum()) - len(d["cls_real"]),
        })

    resultado = {
        "modelo": str(pesos),
        "clases": CLASES,
        "umbral": umbral,
        "deteccion_test": deteccion,
        "matriz_confusion": {"filas_real": CLASES + ["ninguna"], "columnas_predicha": CLASES + ["no_detectada"],
                             "valores": m.tolist()},
        "conteo_test": conteo,
        "barrido_val": barrido,
        "imagenes_test": imagenes,
    }
    if revision:
        resultado["revision"] = {"carpeta": str(revision), **cuenta}
    salida.mkdir(parents=True, exist_ok=True)
    archivo = salida / ("evaluacion_revisada.json" if revision else "evaluacion.json")
    archivo.write_text(json.dumps(resultado, indent=1, ensure_ascii=False))

    print(f"\nUmbral elegido en validación: {umbral}")
    print(f"Prueba: mAP50 {deteccion['mAP50']}  mAP50-95 {deteccion['mAP50-95']}")
    print(f"Conteo exacto en {conteo['imagenes_con_conteo_exacto_%']}% de las imágenes, "
          f"error medio {conteo['error_medio_por_imagen']} piezas por imagen, "
          f"{conteo['piezas_contadas']} contadas vs {conteo['piezas_reales']} reales "
          f"({conteo['diferencia_global_%']:+}%)")
    print(f"Guardado en {archivo}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pesos")
    ap.add_argument("dataset", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--revision", type=Path, help="carpeta del revisor (data/revision)")
    a = ap.parse_args()
    main(a.pesos, a.dataset, a.salida, a.revision)
