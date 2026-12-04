"""Dibuja las gráficas que explican los resultados de un modelo (las del README).

Uso:
    python scripts/graficas_resultados.py <carpeta_resultados> <carpeta_dataset> <carpeta_salida>

Ejemplo:
    python scripts/graficas_resultados.py resultados/v1 data/trozado_pollo_piezas docs/img

Lee:
    <carpeta_resultados>/evaluacion.json             salida de evaluar_modelo.py
    <carpeta_resultados>/entrenamiento/results.csv   métricas por época que deja Ultralytics
    <carpeta_dataset>/resumen.json                   salida de preparar_dataset.py
    <carpeta_dataset>/images/test/                   solo para las figuras de ejemplos (opcional)
    <carpeta_resultados>/evaluacion_revisada.json    si existe, compara con las etiquetas corregidas
"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from PIL import Image

CLASES = ["pierna", "encuentro", "media_pechuga", "ala", "pierna_entera"]
NOMBRE = {"pierna": "Pierna", "encuentro": "Encuentro", "media_pechuga": "Media pechuga",
          "ala": "Ala", "pierna_entera": "Pierna entera"}

# Paleta: un color por clase (orden fijo, validado para daltonismo) y tintas neutras.
COLOR_CLASE = {"pierna": "#257de0", "encuentro": "#f47230", "media_pechuga": "#00b894",
               "ala": "#f2a600", "pierna_entera": "#ee7fac"}
AZUL, NARANJA = "#257de0", "#f47230"
GRIS = "#b4b4b4"
TINTA, TINTA_2 = "#191919", "#666666"
REJILLA, EJE = "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 11, "text.color": TINTA,
    "axes.edgecolor": EJE, "axes.labelcolor": TINTA_2, "axes.titlesize": 14,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 26,
    "xtick.color": TINTA_2, "ytick.color": TINTA_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 160,
    "legend.frameon": False,
})


def subtitulo(ax, texto):
    ax.text(0, 1.02, texto, transform=ax.transAxes, color=TINTA_2, fontsize=10.5, va="bottom")


def rejilla(ax, eje="y"):
    ax.grid(axis=eje, color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)


def guardar(fig, ruta):
    fig.tight_layout()
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    print("OK", ruta)


def grafica_dataset(resumen, salida):
    piezas = {c: sum(resumen[s].get(c, 0) for s in ("train", "val", "test")) for c in CLASES}
    orden = sorted(CLASES, key=lambda c: piezas[c])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = range(len(orden))
    ax.barh(y, [piezas[c] for c in orden], height=0.62, color=AZUL)
    for i, c in enumerate(orden):
        ax.text(piezas[c] + 40, i, f"{piezas[c]:,}".replace(",", " "), va="center", color=TINTA)
    ax.set_yticks(list(y), [NOMBRE[c] for c in orden])
    ax.set_xlabel("Piezas anotadas (entrenamiento + validación + prueba)")
    ax.set_xlim(0, max(piezas.values()) * 1.12)
    ax.tick_params(axis="y", length=0)
    rejilla(ax, "x")
    n_img = sum(resumen[s]["_imagenes"] for s in ("train", "val", "test"))
    ax.set_title("¿Con cuántas piezas aprendió el modelo?")
    subtitulo(ax, f"{n_img:,} imágenes públicas. Encuentro tiene 5 veces menos ejemplos que pierna.".replace(",", " "))
    guardar(fig, salida / "01_datos_por_clase.png")


def grafica_entrenamiento(csv_path, salida):
    filas = list(csv.DictReader(open(csv_path)))
    ep = [int(f["epoch"]) for f in filas]
    m50 = [float(f["metrics/mAP50(B)"]) for f in filas]
    m5095 = [float(f["metrics/mAP50-95(B)"]) for f in filas]
    # Ultralytics guarda como best.pt la época de mayor "fitness" (mAP50-95 en validación).
    mejor = max(range(len(ep)), key=lambda i: m5095[i])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(ep, m50, color=AZUL, linewidth=2, label="mAP50: encuentra y clasifica la pieza")
    ax.plot(ep, m5095, color=NARANJA, linewidth=2, label="mAP50-95: además, la caja queda bien ajustada")
    ax.axvline(ep[mejor], color=EJE, linewidth=1)
    ax.annotate(f"Mejor época: {ep[mejor]}\n(modelo guardado)", (ep[mejor], 0.5), xytext=(-8, 0),
                textcoords="offset points", ha="right", va="center", color=TINTA_2, fontsize=10)
    for serie, col in ((m50, AZUL), (m5095, NARANJA)):
        ax.text(ep[-1] + 1.5, serie[-1], f"{serie[-1]:.2f}", color=TINTA, va="center", fontsize=10)
    ax.set_xlim(0, ep[-1] + 8)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Época (pasada completa por las imágenes de entrenamiento)")
    ax.set_ylabel("Puntaje en validación (0 a 1)")
    rejilla(ax)
    ax.legend(loc="lower right")
    ax.set_title("Cómo aprendió el modelo")
    subtitulo(ax, "Sube rápido en las primeras 20 épocas y después mejora poco. Más alto es mejor.")
    guardar(fig, salida / "02_entrenamiento.png")


def grafica_deteccion(ev, salida):
    pc = ev["deteccion_test"]["por_clase"]
    orden = sorted(CLASES, key=lambda c: pc[c]["exhaustividad"])
    fig, ax = plt.subplots(figsize=(8, 4.6))
    alto = 0.36
    for k, (clave, color, etiqueta) in enumerate((
            ("exhaustividad", AZUL, "Exhaustividad: de las piezas reales, cuántas encontró y clasificó bien"),
            ("precision", NARANJA, "Precisión: de lo que marcó, cuánto era correcto"))):
        ys = [i + (0.5 - k) * (alto + 0.04) for i in range(len(orden))]
        vals = [100 * pc[c][clave] for c in orden]
        ax.barh(ys, vals, height=alto, color=color, label=etiqueta)
        for yv, v in zip(ys, vals):
            ax.text(v + 0.8, yv, f"{v:.0f}%", va="center", fontsize=9.5, color=TINTA)
    ax.set_yticks(range(len(orden)), [NOMBRE[c] for c in orden])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 108)
    ax.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    rejilla(ax, "x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=1, fontsize=10)
    ax.set_title("¿Qué tan bien reconoce cada tipo de pieza?")
    subtitulo(ax, f"Imágenes de prueba, que el modelo nunca vio. Umbral de confianza {ev['umbral']}.")
    guardar(fig, salida / "03_deteccion_por_clase.png")


def grafica_conteo(ev, salida):
    pc = ev["conteo_test"]["por_clase"]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ancho = 0.38
    xs = range(len(CLASES))
    reales = [pc[c]["reales"] for c in CLASES]
    contadas = [pc[c]["contadas"] for c in CLASES]
    ax.bar([x - ancho / 2 - 0.01 for x in xs], reales, width=ancho, color=GRIS, label="Piezas reales")
    ax.bar([x + ancho / 2 + 0.01 for x in xs], contadas, width=ancho, color=AZUL, label="Contadas por el modelo")
    for x, r, c in zip(xs, reales, contadas):
        ax.text(x - ancho / 2, r + 5, str(r), ha="center", fontsize=9.5, color=TINTA_2)
        ax.text(x + ancho / 2, c + 5, str(c), ha="center", fontsize=9.5, color=TINTA)
        d = c - r
        ax.text(x, max(r, c) + 26, f"{d:+d}".replace("-", "−"), ha="center", fontsize=10.5, fontweight="bold", color=TINTA)
    ax.set_xticks(list(xs), [NOMBRE[c] for c in CLASES])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, max(contadas + reales) * 1.18)
    ax.set_ylabel("Piezas")
    rejilla(ax)
    ax.legend(loc="upper right")
    ct = ev["conteo_test"]
    ax.set_title("Conteo por tipo de pieza: real vs. modelo")
    subtitulo(ax, f"{ct['imagenes']} imágenes de prueba. En total: {ct['piezas_reales']} reales, "
                  f"{ct['piezas_contadas']} contadas ({ct['diferencia_global_%']:+.1f}%).")
    guardar(fig, salida / "04_conteo_por_clase.png")


def grafica_error_imagen(ev, salida):
    difs = Counter(i["diferencia"] for i in ev["imagenes_test"])
    n = sum(difs.values())
    xs = list(range(min(difs), max(difs) + 1))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cols = [AZUL if x == 0 else GRIS for x in xs]
    vals = [100 * difs.get(x, 0) / n for x in xs]
    ax.bar(xs, vals, width=0.7, color=cols)
    for x, v in zip(xs, vals):
        if difs.get(x, 0):
            ax.annotate(f"{v:.0f}%" if v >= 1 else f"{v:.1f}%", (x, v), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=10, color=TINTA, fontweight="bold" if x == 0 else "normal")
            ax.annotate(f"{difs[x]} img.", (x, v), xytext=(0, 17), textcoords="offset points",
                        ha="center", fontsize=8.5, color=TINTA_2)
    ax.set_xticks(xs, [f"{x:+d}".replace("-", "−") if x else "0\n(exacto)" for x in xs])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.set_xlabel("Piezas contadas de más (+) o de menos (−) en la imagen")
    ax.set_ylabel("% de imágenes de prueba")
    rejilla(ax)
    ct = ev["conteo_test"]
    ax.set_title("¿Cuánto se equivoca el conteo en cada imagen?")
    subtitulo(ax, f"En el {ct['imagenes_con_conteo_exacto_%']:.0f}% de las imágenes el total es exacto. "
                  f"Error medio: {ct['error_medio_por_imagen']:.2f} piezas por imagen.")
    guardar(fig, salida / "05_error_por_imagen.png")


def grafica_umbral(ev, salida):
    b = ev["barrido_val"]
    us = [x["umbral"] for x in b]
    ex = [x["imagenes_con_conteo_exacto_%"] for x in b]
    dg = [x["diferencia_global_%"] for x in b]
    i = us.index(ev["umbral"])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax.plot(us, ex, color=AZUL, linewidth=2, marker="o", markersize=5)
    ax.plot(us[i], ex[i], marker="o", markersize=10, color=AZUL, markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"Elegido: {us[i]}\n{ex[i]:.0f}% exactas", (us[i], ex[i]), xytext=(12, 4),
                textcoords="offset points", fontsize=10, color=TINTA)
    ax.set_ylim(min(ex) - 8, 100)
    ax.set_ylabel("% de imágenes con conteo exacto")
    ax.set_title("Conteo exacto según el umbral")
    subtitulo(ax, "Validación. Más alto es mejor.")
    ax2.axhline(0, color=EJE, linewidth=1)
    ax2.plot(us, dg, color=AZUL, linewidth=2, marker="o", markersize=5)
    ax2.plot(us[i], dg[i], marker="o", markersize=10, color=AZUL, markeredgecolor="white", markeredgewidth=2)
    ax2.text(us[-1], 0.6, "cuenta de más", ha="right", fontsize=9, color=TINTA_2)
    ax2.text(us[-1], -0.6, "cuenta de menos", ha="right", va="top", fontsize=9, color=TINTA_2)
    ax2.set_ylabel("Piezas contadas vs. reales (%)")
    ax2.set_title("Sesgo del conteo según el umbral")
    subtitulo(ax2, "Validación. Lo ideal es 0%.")
    for a in (ax, ax2):
        a.set_xlabel("Umbral de confianza (mínimo para contar una detección)")
        rejilla(a)
    guardar(fig, salida / "06_umbral_confianza.png")


def grafica_confusion(ev, salida):
    mc = ev["matriz_confusion"]
    m = mc["valores"]
    filas = [NOMBRE[c] for c in CLASES] + ["Sin pieza real\n(detección de más)"]
    cols = [NOMBRE[c] for c in CLASES] + ["No detectada"]
    azules = plt.get_cmap("Blues")
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for i, fila in enumerate(m):
        total = sum(fila)
        for j, v in enumerate(fila):
            if i < len(CLASES):
                frac = v / total if total else 0
                fondo = azules(0.12 + 0.78 * frac) if v else "#f7f7f7"
                texto = f"{v}\n{100 * frac:.0f}%" if v else "·"
                tinta = "white" if frac > 0.5 else TINTA
            else:
                fondo = "#f4f4f4" if v else "white"
                texto, tinta = (str(v) if v else "·"), TINTA
            ax.add_patch(Rectangle((j, i), 0.96, 0.96, color=fondo))
            ax.text(j + 0.48, i + 0.48, texto, ha="center", va="center", fontsize=9.5, color=tinta)
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(filas), 0)
    ax.set_xticks([j + 0.48 for j in range(len(cols))], cols, rotation=20, ha="right")
    ax.set_yticks([i + 0.48 for i in range(len(filas))], filas)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Lo que dijo el modelo")
    ax.set_ylabel("Lo que era en realidad")
    ax.set_title("¿Con qué confunde cada pieza?")
    subtitulo(ax, "Prueba. Cada fila suma las piezas reales de esa clase; la diagonal son los aciertos.")
    guardar(fig, salida / "07_confusion.png")


def figura_ejemplos(ev, carpeta_img, salida, n=8, semilla=7):
    if not carpeta_img.exists():
        print("Sin imágenes de prueba: se omite la figura de ejemplos")
        return
    rnd = random.Random(semilla)
    imgs = [i for i in ev["imagenes_test"] if len(i["reales"]) >= 2]
    rnd.shuffle(imgs)
    exactas = [i for i in imgs if i["diferencia"] == 0]
    # Dos ejemplos con error (uno de más y uno de menos), para no mostrar solo aciertos.
    elegidas = [next(i for i in imgs if i["diferencia"] == 1), next(i for i in imgs if i["diferencia"] == -1)]
    # Al menos un acierto que contenga cada clase.
    for k in range(len(CLASES)):
        elegidas.append(next(i for i in exactas if i not in elegidas and any(r[0] == k for r in i["reales"])))
    elegidas += [i for i in exactas if i not in elegidas][:n - len(elegidas)]
    elegidas = sorted(elegidas, key=lambda i: i["diferencia"] != 0)
    fig, axs = plt.subplots(2, n // 2, figsize=(4 * n // 2, 9.4))
    for ax, info in zip(axs.flat, elegidas):
        im = Image.open(carpeta_img / info["imagen"]).convert("RGB")
        w, h = im.size
        ax.imshow(im)
        for c, _, x0, y0, x1, y1 in info["detecciones"]:
            ax.add_patch(Rectangle((x0 * w, y0 * h), (x1 - x0) * w, (y1 - y0) * h, fill=False,
                                   edgecolor=COLOR_CLASE[CLASES[c]], linewidth=2.5))
        d = info["diferencia"]
        estado = "exacto" if d == 0 else f"{d:+d}".replace("-", "−")
        ax.set_title(f"Reales {len(info['reales'])} · Contadas {len(info['detecciones'])} ({estado})",
                     fontsize=11.5, loc="center", pad=6, fontweight="bold" if d == 0 else "normal")
        ax.axis("off")
    fig.legend(handles=[Patch(facecolor=COLOR_CLASE[c], label=NOMBRE[c]) for c in CLASES],
               loc="lower center", ncol=5, fontsize=11, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Ejemplos del conjunto de prueba: cajas dibujadas por el modelo", x=0.01, ha="left",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97), h_pad=2.5)
    fig.savefig(salida / "08_ejemplos_prueba.jpg", dpi=110, bbox_inches="tight", pil_kwargs={"quality": 85})
    plt.close(fig)
    print("OK", salida / "08_ejemplos_prueba.jpg")


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# Casos revisados a mano: el modelo encuentra piezas reales que el dataset no anotó.
# (Se dejan fuera las copias de un dibujo de piernas, que también salen como "sin anotar".)
CASOS_SIN_ANOTAR = ["learndetect-chicken-meat_01084.jpg", "learndetect-chicken-meat_02224.jpg"]


def figura_sin_anotar(ev, carpeta_img, salida, conf_min=0.4, iou_max=0.3):
    """Imágenes donde el modelo ve piezas con confianza >= conf_min y sin ninguna anotación debajo."""
    if not carpeta_img.exists():
        print("Sin imágenes de prueba: se omite la figura de piezas sin anotar")
        return
    casos = []
    for info in ev["imagenes_test"]:
        reales = [r[1:] for r in info["reales"]]
        sos = [d for d in info["detecciones"] if d[1] >= conf_min and max((_iou(d[2:], g) for g in reales), default=0) < iou_max]
        if sos and reales:
            casos.append((max(d[1] for d in sos), info, sos))
    elegidos = [c for c in casos if c[1]["imagen"] in CASOS_SIN_ANOTAR] or sorted(casos, key=lambda c: -c[0])
    casos = [c[1:] for c in elegidos[:3]]
    fig, axs = plt.subplots(1, len(casos), figsize=(5.2 * len(casos), 6.1))
    for ax, (info, sos) in zip(axs, casos):
        im = Image.open(carpeta_img / info["imagen"]).convert("RGB")
        w, h = im.size
        ax.imshow(im)
        for c, x0, y0, x1, y1 in info["reales"]:
            ax.add_patch(Rectangle((x0 * w, y0 * h), (x1 - x0) * w, (y1 - y0) * h, fill=False,
                                   edgecolor=COLOR_CLASE[CLASES[c]], linewidth=2.5))
        for c, s, x0, y0, x1, y1 in sos:
            r = dict(xy=(x0 * w, y0 * h), width=(x1 - x0) * w, height=(y1 - y0) * h, fill=False)
            ax.add_patch(Rectangle(**r, edgecolor="#191919", linewidth=4.5))
            ax.add_patch(Rectangle(**r, edgecolor="white", linewidth=2.2, linestyle=(0, (4, 3))))
            ax.text(x0 * w + 3, y0 * h + 3, f"¿{NOMBRE[CLASES[c]].lower()}? {s:.0%}", color="white", fontsize=10,
                    va="top", bbox=dict(facecolor="#191919", edgecolor="none", pad=2))
        ax.set_title(f"Anotadas: {len(info['reales'])} · el modelo ve {len(sos)} más", fontsize=12, loc="left")
        ax.axis("off")
    fig.legend(handles=[Patch(facecolor="none", edgecolor=TINTA_2, linewidth=2, label="Anotación original del dataset (color = clase)"),
                        Patch(facecolor="#191919", edgecolor="white", linestyle="--", label="Detección del modelo sin anotación debajo")],
               loc="lower center", ncol=2, fontsize=11.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Piezas que el modelo encuentra y que el dataset no anotó", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(salida / "09_piezas_sin_anotar.jpg", dpi=100, bbox_inches="tight", pil_kwargs={"quality": 85})
    plt.close(fig)
    print("OK", salida / "09_piezas_sin_anotar.jpg")


def grafica_antes_despues(ev, ev_rev, salida):
    """Las mismas predicciones del modelo, medidas contra las etiquetas originales y contra las corregidas."""
    a, d = ev["conteo_test"], ev_rev["conteo_test"]
    paneles = [
        ("Imágenes con conteo exacto", "imagenes_con_conteo_exacto_%", lambda v: f"{v:.0f}%", "más alto es mejor"),
        ("Error medio por imagen", "error_medio_por_imagen", lambda v: f"{v:.2f}", "piezas; más bajo es mejor"),
        ("Contadas de más en total", "diferencia_global_%", lambda v: f"{v:+.1f}%".replace("-", "−"), "lo ideal es 0%"),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.4))
    for ax, (titulo, clave, fmt, nota) in zip(axs, paneles):
        vals = [a[clave], d[clave]]
        ax.bar([0, 1], vals, width=0.62, color=[GRIS, AZUL])
        tope = max(abs(v) for v in vals)
        for x, v in zip([0, 1], vals):
            ax.text(x, v + tope * 0.03, fmt(v), ha="center", fontsize=12, fontweight="bold" if x else "normal")
        ax.set_xticks([0, 1], ["Etiquetas\noriginales", "Etiquetas\ncorregidas"])
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, tope * 1.2)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(titulo, fontsize=12.5, pad=22)
        ax.text(0, 1.03, nota, transform=ax.transAxes, color=TINTA_2, fontsize=10)
    r = ev_rev.get("revision", {})
    fig.suptitle("Mismo modelo v1, medido con las etiquetas originales y con las corregidas a mano",
                 x=0.01, y=0.98, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, 0.905, f"Prueba: {a['imagenes']} imágenes originales; {d['imagenes']} después de quitar "
             f"{r.get('excluidas', a['imagenes'] - d['imagenes'])} (dibujos y piezas fuera de las 5 clases).",
             color=TINTA_2, fontsize=10.5)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.68, bottom=0.16, wspace=0.18)
    fig.savefig(salida / "10_etiquetas_corregidas.png", bbox_inches="tight")
    plt.close(fig)
    print("OK", salida / "10_etiquetas_corregidas.png")


def main(resultados: Path, dataset: Path, salida: Path):
    salida.mkdir(parents=True, exist_ok=True)
    ev = json.loads((resultados / "evaluacion.json").read_text())
    grafica_dataset(json.loads((dataset / "resumen.json").read_text()), salida)
    grafica_entrenamiento(resultados / "entrenamiento" / "results.csv", salida)
    grafica_deteccion(ev, salida)
    grafica_conteo(ev, salida)
    grafica_error_imagen(ev, salida)
    grafica_umbral(ev, salida)
    grafica_confusion(ev, salida)
    figura_ejemplos(ev, dataset / "images" / "test", salida)
    figura_sin_anotar(ev, dataset / "images" / "test", salida)
    revisada = resultados / "evaluacion_revisada.json"
    if revisada.exists():
        grafica_antes_despues(ev, json.loads(revisada.read_text()), salida)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
