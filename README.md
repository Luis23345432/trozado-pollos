# Conteo de piezas de pollo trozado con visión computacional

Detector de objetos (YOLO) que **cuenta piezas de pollo crudo** en una imagen o un video: el total y cuántas hay de cada tipo. Está pensado para una cámara cenital sobre la faja de trozado de una planta de procesamiento.

![Ejemplos del modelo sobre imágenes de prueba](docs/img/08_ejemplos_prueba.jpg)

| Clase | Pieza |
|---|---|
| `pierna` | Pierna (drumstick) |
| `encuentro` | Encuentro (muslo) |
| `media_pechuga` | Mitad de pechuga |
| `ala` | Ala entera |
| `pierna_entera` | Pierna y encuentro sin separar |

**Estado:** el primer modelo (v1) está entrenado solo con imágenes públicas. El siguiente paso es grabar video de la faja real, anotarlo y reentrenar. La clasificación por tamaño y la estimación de peso quedan para una etapa posterior.

**Proyecto relacionado:** la aplicación web que usa este modelo en la faja (video en vivo, conteo por batch, histórico y envío a SAP) está en **[trozado-pollos-plataforma](https://github.com/Luis23345432/trozado-pollos-plataforma)**, un repositorio privado. Este repo cubre solo los datos, el entrenamiento y la evaluación del modelo.

## Resultados del modelo v1

Medidos en imágenes de prueba que el modelo nunca vio. La segunda columna usa las etiquetas **corregidas a mano** con el [revisor](docs/revisor.md): se agregaron piezas que el dataset no había anotado y se quitaron dibujos e imágenes con piezas fuera de las 5 clases.

| | Etiquetas originales<br>(337 imágenes) | Etiquetas corregidas<br>(306 imágenes) |
|---|---|---|
| Imágenes con el **total exacto** | 82% | **86%** |
| Error medio por imagen | 0.24 piezas | **0.16 piezas** |
| Total contado vs. real | 817 vs. 779 (+4.9%) | **790 vs. 785 (+0.6%)** |
| mAP50 / mAP50-95 | 0.940 / 0.689 | **0.961 / 0.700** |

<p>
  <img src="docs/img/05_error_por_imagen.png" width="49%" alt="Error de conteo por imagen">
  <img src="docs/img/04_conteo_por_clase.png" width="49%" alt="Conteo real vs. modelo por clase">
</p>

- Cuando se equivoca, casi siempre es por **una pieza**.
- **Casi todo el "conteo de más" era culpa de las etiquetas, no del modelo:** con las etiquetas corregidas baja de +4.9% a +0.6%.
- Entre clases casi no confunde: el error está en ver piezas de más o dejar alguna sin ver.
- `media_pechuga` y `ala` son las más fáciles. `encuentro` es la más difícil: tiene pocos ejemplos y casi todos son de fotos de stock.

**Ninguna imagen es de la planta.** Estos números sirven para comparar versiones del modelo, no para predecir el desempeño en la faja.

Todas las gráficas, explicadas una por una: **[docs/resultados.md](docs/resultados.md)**

## Descargar el modelo

Los pesos están en la sección **[Releases](../../releases)** del repo, no en el código:

| Archivo | Para qué |
|---|---|
| `best.pt` (20 MB) | Usarlo con Python y Ultralytics, o reentrenar a partir de él |
| `best.onnx` (38 MB) | Desplegarlo sin PyTorch: ONNX Runtime, equipos industriales |

```bash
gh release download v1 --pattern "best.pt" --dir resultados/v1
```

```python
from collections import Counter
from ultralytics import YOLO

model = YOLO("resultados/v1/best.pt")
r = model.predict("foto.jpg", conf=0.15)[0]
print(Counter(model.names[int(c)] for c in r.boxes.cls))
# por ejemplo: Counter({'pierna': 3, 'ala': 2})
```

## Cómo funciona

```mermaid
flowchart LR
    A["Roboflow Universe<br/>2 datasets públicos"] --> B["descargar_roboflow.py"]
    B --> C["preparar_dataset.py<br/>5 clases, 80/10/10"]
    C --> D["Kaggle, GPU T4<br/>entrena YOLO26s"]
    D --> E["evaluar_modelo.py<br/>mide el conteo"]
    E --> F["graficas_resultados.py<br/>gráficas en docs/img"]
    D --> G["GitHub Release<br/>best.pt y best.onnx"]
```

1. **Datos:** dos datasets públicos de Roboflow Universe se unifican en 5 clases, sin duplicados ni fugas entre entrenamiento y prueba. → [docs/datos.md](docs/datos.md)
2. **Entrenamiento:** un notebook en Kaggle (GPU T4 gratuita) ajusta YOLO26s durante 100 épocas, unos 75 minutos. → [docs/notebook_conteo.md](docs/notebook_conteo.md)
3. **Evaluación:** se elige el umbral de confianza en validación y se mide el conteo en prueba. → [docs/resultados.md](docs/resultados.md)
4. **Video:** para la faja, cada pieza se sigue con ByteTrack y se cuenta una vez al cruzar una línea virtual. Está en el notebook y en el servicio de visión de la plataforma, probado con una faja simulada; falta probarlo con video real.

Paso a paso para replicarlo todo desde cero: **[docs/replicar.md](docs/replicar.md)**

## Datos usados

| Dataset | Imágenes | Licencia |
|---|---|---|
| [`dilo/chicken-parts`](https://universe.roboflow.com/dilo/chicken-parts) v1 | 907 | CC BY 4.0 |
| [`learndetect/chicken-meat`](https://universe.roboflow.com/learndetect/chicken-meat) v3 | 3,218 | CC BY 4.0 |

Después de unificar las clases y quitar 627 duplicados quedan **3,498 imágenes**: 2,786 de entrenamiento, 375 de validación y 337 de prueba. Las imágenes **no están en este repo**: se descargan con `scripts/descargar_roboflow.py` y se procesan con `scripts/preparar_dataset.py`.

## Estructura del repositorio

```
.
├── README.md
├── LICENSE                        Licencia MIT del código
├── requirements.txt
├── docs/
│   ├── replicar.md                Paso a paso para reproducir todo
│   ├── datos.md                   Datasets, traducción de clases y división
│   ├── notebook_conteo.md         Qué hace cada sección del notebook
│   ├── resultados.md              Resultados explicados con gráficas
│   ├── revisor.md                 Cómo usar el revisor de etiquetas
│   └── img/                       Gráficas (generadas por graficas_resultados.py)
├── scripts/
│   ├── descargar_roboflow.py      1. Descarga los datasets públicos
│   ├── preparar_dataset.py        2. Unifica clases, quita duplicados y divide
│   ├── evaluar_modelo.py          3. Mide detección y conteo de un modelo entrenado
│   └── graficas_resultados.py     4. Dibuja las gráficas de resultados
├── revisor/                       Interfaz web local para revisar y corregir etiquetas
├── notebooks/
│   ├── trozado_pollo_conteo.ipynb Entrenamiento y evaluación en Kaggle; conteo en video
│   └── kernel-metadata.json       Configuración del notebook en Kaggle (GPU, dataset)
├── data/
│   ├── trozado_pollo_piezas/      data.yaml, resumen.json y dataset-metadata.json (las imágenes no se suben)
│   └── revision/                  Correcciones hechas a mano con el revisor: revision.json y labels/ corregidas
└── resultados/
    └── v1/
        ├── evaluacion.json        Todas las métricas del modelo v1 con las etiquetas originales
        ├── evaluacion_revisada.json  Las mismas métricas con las etiquetas corregidas
        ├── entrenamiento/         Métricas por época y gráficas de Ultralytics
        └── prueba/                Evaluación de Ultralytics en el conjunto de prueba
```

## Limitaciones

- **Ninguna imagen es de la planta.** Las fotos públicas son de mesas, tablas y bandejas, con buena luz y pocas piezas. En la faja habrá piezas amontonadas, manos de operarios y otra iluminación.
- **`encuentro` es la clase más débil:** sus ejemplos son muslos deshuesados de fotos de stock.
- **Las etiquetas públicas tienen errores:** piezas sin anotar, cajas poco precisas e incluso dibujos ([ver ejemplos](docs/revisor.md#por-qué-hace-falta)). Las del conjunto de prueba ya se revisaron a mano con el **[revisor de etiquetas](docs/revisor.md)** (`python revisor/servidor.py`). Las de entrenamiento y validación siguen sin revisar.
- **El conteo en video aún no se probó** porque no hay video de la faja.
- **El modelo detecta cajas, no contornos.** Para clasificar por tamaño o estimar peso hará falta segmentación.

## Próximos pasos

1. Grabar video cenital de la faja y tomar fotos para anotar.
2. Anotar entre 1,500 y 3,000 fotogramas propios, con autoanotación (SAM 2) y corrección manual, y reentrenar partiendo de este modelo.
3. Validar el conteo en video contra conteos manuales.
4. Más adelante: segmentación para clasificar por tamaño o calibre y evaluar la estimación de peso.

## Licencia

El código y la documentación están bajo la licencia [MIT](LICENSE). Las imágenes de los datasets conservan su propia licencia, CC BY 4.0, con los créditos de abajo.

## Créditos de los datos

Imágenes de *chicken-parts* (por **dilo**) y *chicken-meat* (por **learndetect**), publicadas en Roboflow Universe bajo la licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
