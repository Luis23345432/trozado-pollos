# Datos

Este documento explica de dónde salen las imágenes, cómo se convierten a las 5 clases del proyecto y cómo se dividen para entrenar y evaluar.

> Las imágenes **no están en este repositorio**. Se descargan de Roboflow Universe y se procesan con los scripts de `scripts/`. En el repo solo quedan la configuración (`data.yaml`) y el resumen (`resumen.json`).

## Datasets usados

Son dos datasets públicos de [Roboflow Universe](https://universe.roboflow.com), los dos con licencia **CC BY 4.0**: se pueden usar y modificar citando la fuente.

| Dataset | Versión | Imágenes | Qué contiene |
|---|---|---|---|
| [`dilo/chicken-parts`](https://universe.roboflow.com/dilo/chicken-parts) | 1 | 907 | Piezas crudas sobre una mesa oscura, fotografiadas desde arriba. Etiquetas en turco. |
| [`learndetect/chicken-meat`](https://universe.roboflow.com/learndetect/chicken-meat) | 3 | 3,218 | Fotos variadas: de stock, de tiendas, sobre tablas y bandejas. Unas 1,272 son originales y el resto son copias aumentadas por Roboflow. Incluye fotos de `dilo`. |

**Por qué estos dos:** de los datasets públicos revisados, son los que mejor se ajustan al problema: piezas sueltas de pollo crudo, vistas desde arriba en su mayoría, con una clase distinta para cada tipo de corte. Ninguno es de una faja industrial; por eso el siguiente paso del proyecto es anotar imágenes propias.

## De sus clases a las 5 del proyecto

Cada dataset usa sus propios nombres. `scripts/preparar_dataset.py` los traduce así:

| Clase del proyecto | `dilo/chicken-parts` | `learndetect/chicken-meat` |
|---|---|---|
| `pierna` (drumstick) | `baget` | `leg` |
| `encuentro` (muslo) | (no tiene) | `thigh` |
| `media_pechuga` | `gogus` | `breast` |
| `ala` | `kanat` | `wing` |
| `pierna_entera` (pierna y encuentro sin separar) | `but` | `quater` |
| se descarta | `incik` | (no tiene) |

- `incik` se descarta porque no corresponde a ninguna de las 5 piezas del proyecto. Además, desde la versión actual del script se **quitan las 56 imágenes que tienen algún `incik`**: 30 tienen solo `incik` y 26 lo tienen junto a otras piezas. Si se dejaran, el `incik` se vería en la foto sin etiqueta y el modelo aprendería a ignorar una pieza visible. Una clase `otro` para piezas fuera de las 5 queda para cuando haya imágenes de la planta y se sepa qué más pasa por la faja.
- Los ejemplos de `encuentro` vienen solo de `learndetect` y son, en su mayoría, muslos deshuesados de fotos de stock. Por eso es la clase con menos ejemplos y la que peor se reconoce.

## Qué hace `scripts/preparar_dataset.py`

```bash
python scripts/preparar_dataset.py data/descargas_roboflow data/trozado_pollo_piezas
```

1. **Traduce las clases** con la tabla de arriba. Si alguna etiqueta viene como polígono, la convierte en caja.
2. **Agrupa las imágenes casi iguales** para evitar fugas entre entrenamiento y prueba:
   - Roboflow agrega a cada copia aumentada un sufijo `.rf.<hash>`. Todas las copias de una misma foto original forman un grupo.
   - Los fotogramas numerados de un mismo video, en bloques de 1,000, también forman un grupo.
   - Un grupo siempre queda entero en `train`, `val` o `test`. Si una copia de una foto quedara en entrenamiento y otra en prueba, el modelo "ya habría visto" la imagen de prueba y los resultados saldrían inflados.
3. **Quita duplicados entre los dos datasets** con un hash perceptual: una huella de la imagen que se mantiene aunque cambie el tamaño o la compresión. Si dos imágenes de fuentes distintas tienen huellas casi iguales (distancia de Hamming ≤ 6), queda solo la de `dilo`. Así se eliminaron **627 imágenes** repetidas.
4. **Divide 80 / 10 / 10 de forma estratificada.** Asigna grupos completos empezando por los que tienen la clase más escasa (`encuentro`), y cada grupo va al split al que más le falta para llegar a su proporción. Así cada clase tiene suficientes ejemplos en validación y prueba.
5. **Escribe** las imágenes y etiquetas en formato YOLO, el `data.yaml` y un `resumen.json` con los conteos.

## Resultado

**3,498 imágenes** en 887 grupos, con 8,142 piezas anotadas:

| | Entrenamiento | Validación | Prueba |
|---|---|---|---|
| Imágenes | 2,786 | 375 | 337 |
| de `dilo` | 661 | 125 | 121 |
| de `learndetect` | 2,125 | 250 | 216 |
| `pierna` | 2,663 | 330 | 337 |
| `encuentro` | 529 | 68 | 64 |
| `media_pechuga` | 809 | 62 | 63 |
| `ala` | 1,104 | 122 | 131 |
| `pierna_entera` | 1,488 | 188 | 184 |

![Piezas por clase](img/01_datos_por_clase.png)

- **Entrenamiento:** el modelo aprende con estas imágenes.
- **Validación:** se usa durante el entrenamiento para elegir la mejor época y, después, el umbral de confianza.
- **Prueba:** el modelo nunca la ve ni se ajusta nada con ella. Los resultados que se reportan salen de aquí.

Las cifras de arriba son las del dataset con el que se entrenó el **modelo v1**. En ese dataset, 28 imágenes de prueba y 2 de entrenamiento no tenían ninguna pieza de las 5 clases, porque solo tenían `incik`. Al generar el dataset con la versión actual del script y la opción `--revision data/revision` (ver [revisor.md](revisor.md)), salen las imágenes con `incik` y las excluidas a mano, y se aplican las etiquetas corregidas. Quedan unas 2,758 imágenes de entrenamiento, 375 de validación y 306 de prueba.

## Formato

Formato YOLO estándar: por cada imagen hay un `.txt` con una línea por pieza:

```
<clase> <x_centro> <y_centro> <ancho> <alto>
```

Las coordenadas van normalizadas entre 0 y 1. Las clases son `0 pierna`, `1 encuentro`, `2 media_pechuga`, `3 ala`, `4 pierna_entera`.

```
data/trozado_pollo_piezas/
├── data.yaml            Rutas y nombres de clase
├── resumen.json         Conteo de imágenes y piezas por split y por fuente
├── dataset-metadata.json  Configuración para subirlo como dataset privado a Kaggle
├── images/{train,val,test}/   (no se suben a git)
└── labels/{train,val,test}/   (no se suben a git)
```

## Atribución

- *chicken-parts* por **dilo**, Roboflow Universe, CC BY 4.0. https://universe.roboflow.com/dilo/chicken-parts
- *chicken-meat* por **learndetect**, Roboflow Universe, CC BY 4.0. https://universe.roboflow.com/learndetect/chicken-meat

Las imágenes de ejemplo en `docs/img/08_ejemplos_prueba.jpg` salen del conjunto de prueba de estos datasets.
