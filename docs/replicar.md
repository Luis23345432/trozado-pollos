# Cómo replicar el proyecto paso a paso

Esta guía lleva de cero a un modelo entrenado y evaluado, con las mismas gráficas de [`resultados.md`](resultados.md). Si solo quieres **usar** el modelo ya entrenado, ve directo a la sección [Usar el modelo sin entrenar](#usar-el-modelo-sin-entrenar).

## Resumen del flujo

```
 Roboflow Universe                 tu computadora                         Kaggle (GPU gratis)
┌──────────────────┐   1    ┌──────────────────────────┐   3     ┌──────────────────────────────┐
│ dilo/chicken-    │ ─────▶ │ descargar_roboflow.py    │         │ dataset privado              │
│   parts v1       │        │          │               │ ──────▶ │ trozado-pollo-piezas         │
│ learndetect/     │        │          ▼  2            │         │          │                   │
│   chicken-meat v3│        │ preparar_dataset.py      │         │          ▼  4                │
└──────────────────┘        │  (5 clases, sin          │         │ notebook trozado_pollo_conteo│
                            │   duplicados, 80/10/10)  │         │  entrena YOLO26s (~75 min)   │
                            │                          │   5     │          │                   │
                            │ resultados/vN/ ◀──────── │ ◀────── │ best.pt, curvas, métricas    │
                            │          │               │         └──────────────────────────────┘
                            │          ▼  6            │
                            │ evaluar_modelo.py        │  conteo, precisión, confusión
                            │ graficas_resultados.py   │  gráficas en docs/img/
                            │          │  7            │
                            │          ▼               │
                            │ GitHub Release vN        │  best.pt y best.onnx
                            └──────────────────────────┘
```

El entrenamiento corre en Kaggle para no depender de una GPU propia ni de los límites de Colab. Kaggle da unas 30 horas semanales de GPU gratis.

## 0. Requisitos

| Qué | Para qué | Cómo conseguirlo |
|---|---|---|
| Python 3.10 o superior | Correr los scripts | python.org o el gestor de paquetes del sistema |
| Cuenta de Roboflow y su API key | Descargar los datasets públicos | Gratis en roboflow.com. La key está en *Settings → API Keys*. |
| Cuenta de Kaggle **con el teléfono verificado** | Entrenar con GPU. Sin verificar no se habilitan GPU ni Internet. | kaggle.com → *Settings → Phone verification* |
| GitHub CLI (`gh`), opcional | Descargar o publicar los pesos del release | cli.github.com |

Clona el repo y crea un entorno virtual:

```bash
git clone <url-del-repo>
cd <carpeta-del-repo>
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Descargar los datasets de Roboflow

Guarda tu API key de Roboflow en un archivo que **no** esté dentro del repo, o en una variable de entorno:

```bash
echo "TU_API_KEY" > ~/.roboflow_key && chmod 600 ~/.roboflow_key
# o bien: export ROBOFLOW_API_KEY="TU_API_KEY"
```

```bash
python scripts/descargar_roboflow.py data/descargas_roboflow
```

Descarga `dilo/chicken-parts` v1 y `learndetect/chicken-meat` v3 en formato YOLOv8, unos 200 MB en total:

```
data/descargas_roboflow/
├── dilo__chicken-parts_v1/
└── learndetect__chicken-meat_v3/
```

Para usar otros datasets o versiones, edita la lista `DATASETS` del script y el diccionario `FUENTES` de `preparar_dataset.py`.

## 2. Preparar el dataset

```bash
python scripts/preparar_dataset.py data/descargas_roboflow data/trozado_pollo_piezas
```

Traduce las clases a las 5 del proyecto, agrupa las copias de una misma foto, quita los duplicados entre los dos datasets y divide 80/10/10. Tarda unos minutos. Al final imprime una tabla que debe coincidir con esta:

```
                                   train     val    test
_imagenes                           2786     375     337
pierna                              2663     330     337
encuentro                            529      68      64
media_pechuga                        809      62      63
ala                                 1104     122     131
pierna_entera                       1488     188     184
```

El detalle de cada paso está en [`datos.md`](datos.md).

## 3. Subir el dataset a Kaggle

Primero conecta la CLI de Kaggle con tu cuenta. Las versiones recientes usan inicio de sesión por navegador:

```bash
kaggle auth login
```

Con versiones antiguas, descarga `kaggle.json` desde *Settings → API → Create New Token* y guárdalo en `~/.kaggle/kaggle.json`.

Abre `data/trozado_pollo_piezas/dataset-metadata.json` y cambia el `id` por `<tu_usuario_kaggle>/trozado-pollo-piezas`. Luego:

```bash
# Primera vez
kaggle datasets create -p data/trozado_pollo_piezas --dir-mode zip
# Cuando cambie el dataset
kaggle datasets version -p data/trozado_pollo_piezas -m "qué cambió" --dir-mode zip
```

El dataset queda **privado**. `--dir-mode zip` sube las carpetas `images/` y `labels/` comprimidas y Kaggle las descomprime.

## 4. Entrenar en Kaggle

Abre `notebooks/kernel-metadata.json` y cambia los dos usuarios por el tuyo:

```json
"id": "<tu_usuario_kaggle>/trozado-pollo-conteo",
"dataset_sources": ["<tu_usuario_kaggle>/trozado-pollo-piezas"],
```

El archivo ya pide GPU (`"machine_shape": "NvidiaTeslaT4"`) e Internet, que el notebook necesita para instalar Ultralytics y descargar el modelo base. Sube y lanza el notebook:

```bash
kaggle kernels push -p notebooks/
kaggle kernels status <tu_usuario_kaggle>/trozado-pollo-conteo   # queued → running → complete
```

**Si se queda mucho tiempo en `queued`:** cancélalo en la web (kaggle.com → *Code* → el notebook → *Cancel*). Después ábrelo en el editor y lánzalo con **Save Version → Save & Run All (Commit)**. Antes revisa en *Session options* que estén *GPU T4 x2*, *Internet on* y el dataset `trozado-pollo-piezas` en *Input*.

El entrenamiento dura unos 75 minutos y el notebook completo, unos 90. Qué hace cada sección está explicado en [`notebook_conteo.md`](notebook_conteo.md).

## 5. Descargar los resultados

```bash
kaggle kernels output <tu_usuario_kaggle>/trozado-pollo-conteo -p /tmp/salida_kaggle
```

Ordénalos en una carpeta nueva por versión, por ejemplo `resultados/v2/`, con la misma estructura que `v1`:

```bash
V=resultados/v2
mkdir -p $V/entrenamiento $V/prueba
cp /tmp/salida_kaggle/best.pt /tmp/salida_kaggle/best.onnx $V/
cp /tmp/salida_kaggle/runs/pollo_v1/{results.csv,results.png,args.yaml} $V/entrenamiento/
cp /tmp/salida_kaggle/runs/pollo_v1/confusion_matrix_normalized.png $V/entrenamiento/matriz_confusion_val.png
cp /tmp/salida_kaggle/runs/pollo_v1/BoxPR_curve.png $V/entrenamiento/curva_precision_exhaustividad_val.png
cp /tmp/salida_kaggle/runs/pollo_v1_test/confusion_matrix_normalized.png $V/prueba/matriz_confusion.png
cp /tmp/salida_kaggle/runs/pollo_v1_test/BoxPR_curve.png $V/prueba/curva_precision_exhaustividad.png
```

Los nombres `pollo_v1` y `pollo_v1_test` vienen de la sección 3 del notebook (`name='pollo_v1'`). Si los cambias allí, cámbialos también aquí.

## 6. Evaluar el conteo y dibujar las gráficas

Estos dos scripts corren en tu computadora, en CPU, sin GPU:

```bash
# 3 a 5 minutos: predice val y test, elige el umbral y mide el conteo
python scripts/evaluar_modelo.py resultados/v2/best.pt data/trozado_pollo_piezas resultados/v2

# Segundos: dibuja las 8 figuras de resultados.md
python scripts/graficas_resultados.py resultados/v2 data/trozado_pollo_piezas docs/img
```

`evaluar_modelo.py` escribe `resultados/v2/evaluacion.json` con todas las métricas. Con el modelo v1 debe imprimir:

```
Umbral elegido en validación: 0.15
Prueba: mAP50 0.94  mAP50-95 0.689
Conteo exacto en 81.6% de las imágenes, error medio 0.243 piezas por imagen, 817 contadas vs 779 reales (+4.9%)
```

Después actualiza los números de [`resultados.md`](resultados.md) y del README.

## 7. Publicar los pesos como release

Los pesos (`.pt`, `.onnx`) no se guardan en git: pesan decenas de MB y cada versión quedaría para siempre en el historial. Se publican como archivos adjuntos de un **release** de GitHub:

```bash
git tag v2 && git push origin v2
gh release create v2 resultados/v2/best.pt resultados/v2/best.onnx \
  --title "Modelo v2" --notes "Qué cambió y métricas principales"
```

---

## Usar el modelo sin entrenar

Descarga los pesos del release `v1`, desde la página *Releases* del repo o con la CLI:

```bash
gh release download v1 --pattern "best.pt" --dir resultados/v1
```

**Contar piezas en una imagen:**

```python
from collections import Counter
from ultralytics import YOLO

model = YOLO("resultados/v1/best.pt")
r = model.predict("foto.jpg", conf=0.15)[0]          # 0.15 = umbral elegido en validación
por_pieza = Counter(model.names[int(c)] for c in r.boxes.cls)
print("Total:", sum(por_pieza.values()), dict(por_pieza))
r.save("foto_con_cajas.jpg")
```

**Contar piezas en un video de la faja:** usa la función `contar_video()` de la sección 7 del notebook. Sigue cada pieza con ByteTrack y la cuenta una sola vez, cuando cruza una línea virtual. Está explicada en [`notebook_conteo.md`](notebook_conteo.md#7-conteo-en-video-de-la-faja).

**Sin PyTorch:** `best.onnx` funciona con ONNX Runtime o con `YOLO("best.onnx")`, y sirve para desplegar en un equipo junto a la faja.
