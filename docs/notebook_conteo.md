# Notebook `trozado_pollo_conteo.ipynb`: explicación por secciones

Este documento explica qué hace cada parte de [`notebooks/trozado_pollo_conteo.ipynb`](../notebooks/trozado_pollo_conteo.ipynb), por qué está hecha así y qué resultados deja.

El notebook entrena un detector de objetos (YOLO) que reconoce 5 tipos de pieza de pollo crudo y mide qué tan bien **cuenta** piezas, tanto en total como por tipo. Está pensado para correr en **Kaggle con GPU**, de principio a fin y sin intervención (*Save & Run All*).

---

## Clases

| Índice | Clase | Qué es |
|---|---|---|
| 0 | `pierna` | Pierna (drumstick) |
| 1 | `encuentro` | Encuentro (muslo) |
| 2 | `media_pechuga` | Mitad de pechuga |
| 3 | `ala` | Ala entera |
| 4 | `pierna_entera` | Pierna y encuentro sin separar. Sirve para detectar piezas mal cortadas y evita que el modelo dude entre `pierna` y `encuentro`. |

- **Conteo general** = número total de detecciones en la imagen.
- **Conteo por pieza** = número de detecciones de cada clase.

---

## 1. Entorno

```python
!nvidia-smi -L
!pip install -q -U ultralytics
```

- `nvidia-smi -L` muestra la GPU asignada. Si no aparece, la sesión corre en CPU y el entrenamiento sería muchísimo más lento. En ese caso hay que revisar el acelerador en *Session options*.
- Instala la última versión de **Ultralytics**, la librería de YOLO. Para eso la sesión necesita **Internet activado**.
- `ultralytics.checks()` imprime las versiones de Python, PyTorch y CUDA, útil para reproducir resultados.

## 2. Datos

1. Busca el `data.yaml` dentro de `/kaggle/input`, donde Kaggle monta el dataset privado `trozado-pollo-piezas`. Lo busca recursivamente, así funciona aunque cambie el nombre de la carpeta montada.
2. Imprime cuántas imágenes hay en `train`, `val` y `test`.
3. **Escribe un `data.yaml` nuevo en `/kaggle/working` con la ruta absoluta del dataset.** La carpeta de entrada es de solo lectura y YOLO necesita la ruta completa para encontrar imágenes y etiquetas.
4. Muestra `resumen.json`: conteo de imágenes y piezas por clase y por fuente en cada split.

**Origen del dataset.** Lo genera `scripts/preparar_dataset.py` a partir de dos datasets públicos de Roboflow Universe (CC BY 4.0):

| Fuente | Traducción de clases |
|---|---|
| `dilo/chicken-parts` v1 | baget → pierna, but → pierna_entera, gogus → media_pechuga, kanat → ala, incik → se descarta |
| `learndetect/chicken-meat` v3 | leg → pierna, thigh → encuentro, breast → media_pechuga, wing → ala, quater → pierna_entera |

El script además:
- **Quita duplicados entre fuentes** con hash perceptual, porque `learndetect` incluye fotos de `dilo`.
- **Agrupa fotos casi iguales** (copias aumentadas de una misma foto y fotogramas cercanos de un mismo video) para que cada grupo quede entero en un solo split. Así no hay fuga entre entrenamiento y prueba.
- **Divide 80/10/10 de forma estratificada** por clase, para que `encuentro`, la clase más escasa, tenga suficientes ejemplos en validación y prueba.

Resultado: 3,498 imágenes (2,786 / 375 / 337).

## 3. Entrenar

```python
MODELO_BASE = 'yolo26s.pt'
EPOCAS = 100
IMGSZ = 640
```

- **Modelo base:** `yolo26s`, la versión *small* de YOLO26 preentrenada en COCO. Es un buen equilibrio entre precisión y velocidad para correr en tiempo real sobre la faja.
- **Épocas:** hasta 100, con `patience=25`. Si el mAP de validación no mejora en 25 épocas seguidas, el entrenamiento se detiene solo.
- **`batch=-1`:** Ultralytics elige el tamaño de lote que cabe en la memoria de la GPU.
- **Aumentos de datos**, para simular variaciones de la faja:

| Parámetro | Valor | Para qué |
|---|---|---|
| `degrees` | 20 | Piezas rotadas: en la faja caen en cualquier orientación |
| `fliplr`, `flipud` | 0.5 | Volteos horizontales y verticales: la vista es cenital, no hay "arriba" |
| `hsv_h` | 0.01 | Cambio de tono **muy leve**: el color de la carne es informativo y no conviene alterarlo mucho |
| `hsv_s`, `hsv_v` | 0.5, 0.4 | Saturación y brillo: distintas luminarias y reflejos |
| `mosaic` | 1.0 | Combina 4 imágenes en una: más piezas por imagen y escenas más densas |
| `close_mosaic` | 10 | Desactiva el mosaico en las últimas 10 épocas para afinar con imágenes reales |

- **`seed=42`:** fija la semilla para que el resultado sea reproducible.
- El mejor modelo, según el mAP de validación, queda en `runs/pollo_v1/weights/best.pt`.

## 4. Detección en el conjunto de prueba (mAP)

Evalúa `best.pt` sobre el split `test`, que el modelo nunca vio, y guarda:

- **mAP50:** precisión media con un solapamiento mínimo del 50% entre la caja predicha y la real. Mide si el modelo encuentra y clasifica bien las piezas.
- **mAP50-95:** el mismo promedio con exigencias de solapamiento del 50% al 95%. Mide además qué tan ajustadas son las cajas.
- **AP50 por clase:** muestra qué piezas reconoce peor. Se espera que `encuentro` sea la más débil, porque sus ejemplos son muslos deshuesados de fotos de stock.

La matriz de confusión normalizada muestra qué clases se confunden entre sí, por ejemplo `pierna` con `pierna_entera`.

## 5. Precisión del conteo

El mAP mide detección, pero el objetivo del proyecto es **contar**. Esta sección mide eso directamente.

**Cómo funciona:**
1. `conteos_reales(split)` lee las etiquetas y cuenta cuántas piezas de cada clase hay en cada imagen.
2. `predecir(split)` corre el modelo una sola vez sobre cada imagen, con confianza mínima 0.05, y guarda clase y confianza de cada detección. Así se pueden probar muchos umbrales sin volver a predecir. Predice **imagen por imagen**: si se le pasa la lista completa, Ultralytics la procesa como un solo lote y la GPU se queda sin memoria.
3. `error_conteo(reales, preds, conf)` filtra las detecciones por el umbral `conf` y compara contra lo real.

**Métricas:**

| Métrica | Significado |
|---|---|
| `error_medio_por_imagen_total` | En promedio, cuántas piezas de más o de menos cuenta por imagen (en valor absoluto) |
| `imagenes_con_conteo_exacto_%` | % de imágenes donde el total contado coincide exactamente con el real |
| `piezas_reales` / `piezas_contadas` | Totales sumados en todo el split |
| `diferencia_global_%` | Sesgo global: positivo = cuenta de más, negativo = cuenta de menos |
| `error_medio_por_imagen_por_clase` | Lo mismo, pero separado por tipo de pieza |

**Elección del umbral de confianza:**
- Se prueban umbrales de 0.05 a 0.75 en pasos de 0.05 sobre **validación**.
- Se elige el que da el menor error de conteo total (`CONF`).
- Se reporta el resultado con ese umbral sobre **prueba**. Elegirlo en validación y medirlo en prueba evita resultados optimistas.

**Limitación:** el error por imagen sale de fotos sueltas, no de video. En la faja real, el tracking (sección 7) también influye: piezas que entran y salen del cuadro, oclusiones, manos de operarios.

## 6. Ejemplos de prueba

Dibuja 12 imágenes de prueba al azar con las detecciones del modelo, usando el umbral elegido. El título de cada una muestra `real N | contado M`. Se guarda como `ejemplos_test.jpg`.

Sirve para revisar a ojo los errores típicos: piezas no detectadas, cajas duplicadas sobre una misma pieza o clases confundidas.

## 7. Conteo en video de la faja

Todavía no hay video de la planta, así que esta sección **solo corre si se agrega un video** como entrada del notebook (`.mp4`, `.mov`, `.avi` o `.mkv`).

**Cómo cuenta `contar_video()`:**
1. **Detección y tracking:** `model.track(..., tracker='bytetrack.yaml')` detecta las piezas en cada fotograma y les asigna un **ID persistente** con ByteTrack, que sigue a la misma pieza mientras avanza.
2. **Línea virtual:** se define una línea perpendicular al avance de la faja.
   - `linea=0.5` la ubica a la mitad de la imagen.
   - `eje='y'` si la faja avanza de arriba hacia abajo en la imagen, `eje='x'` si avanza de lado a lado.
3. **Cruce:** una pieza se cuenta **una sola vez**, cuando el centro de su caja pasa de un lado de la línea al otro. Contar solo en el cruce evita contar varias veces la misma pieza en fotogramas consecutivos, y que una pieza que se queda quieta o retrocede sume de nuevo.
4. **Clase final:** mientras la pieza está a la vista, el modelo le puede asignar distintas clases en distintos fotogramas. Se queda con la **más frecuente** (voto por mayoría), que es más estable que usar un solo fotograma.
5. **Salida:**
   - Un diccionario `{'total': N, 'por_pieza': {...}}`.
   - Si se pasa `salida`, un video anotado con las cajas, la línea amarilla y el conteo acumulado en pantalla.

**Al tener video, hay que ajustar:**
- `linea`: ubicarla donde las piezas ya estén separadas, antes de la zona donde se amontonan al cambiar de faja.
- `eje`: según la orientación de la cámara.
- `conf`: por defecto usa el umbral elegido en la sección 5.

## 8. Guardar resultados

Deja en `/kaggle/working`, que Kaggle guarda como salida de la versión:

| Archivo | Contenido |
|---|---|
| `best.pt` | Pesos del mejor modelo (PyTorch / Ultralytics) |
| `best.onnx` | El mismo modelo exportado a ONNX, para desplegarlo sin PyTorch (por ejemplo en un equipo industrial junto a la faja) |
| `resultados.json` | mAP por clase, métricas de conteo en prueba y el barrido de umbrales en validación |
| `results.png`, `results.csv` | Curvas de pérdida y métricas por época |
| `confusion_matrix_normalized.png` | Matriz de confusión entre clases |
| `ejemplos_test.jpg` | Ejemplos visuales de la sección 6 |

Para descargarlos desde la terminal:

```bash
kaggle kernels output <usuario_kaggle>/trozado-pollo-conteo -p /tmp/salida_kaggle
```

Cómo ordenarlos dentro de `resultados/vN/` está en el [paso 5 de `replicar.md`](replicar.md#5-descargar-los-resultados).

---

## Cómo volver a correrlo

Los pasos completos, desde descargar los datos hasta publicar los pesos, están en [`replicar.md`](replicar.md). En resumen:

1. Si cambió el dataset: `python scripts/preparar_dataset.py <descargas> data/trozado_pollo_piezas` y luego `kaggle datasets version -p data/trozado_pollo_piezas -m "descripción" --dir-mode zip`.
2. Subir el notebook: `kaggle kernels push -p notebooks/`.
3. Si se queda mucho tiempo en cola, cancelarlo en la web y lanzarlo con **Save Version → Save & Run All (Commit)**. Hay que revisar en *Session options*: GPU T4 x2, Internet activado y el dataset `trozado-pollo-piezas` como entrada.
4. Al terminar, descargar los resultados y correr `scripts/evaluar_modelo.py` y `scripts/graficas_resultados.py` para obtener las métricas y las gráficas de [`resultados.md`](resultados.md).

## Relación con `scripts/evaluar_modelo.py`

Las secciones 4 y 5 del notebook y `scripts/evaluar_modelo.py` miden lo mismo: mAP en prueba, umbral elegido en validación y error de conteo en prueba. El script además calcula precisión y exhaustividad por clase y la matriz de confusión, guarda las detecciones de cada imagen y corre en CPU, sin Kaggle. Los resultados publicados del modelo v1 salen del script: en esa corrida la sección 5 del notebook falló por falta de memoria de GPU, un error que ya está corregido.

## Limitaciones conocidas

- **Todas las imágenes son públicas, ninguna es de la planta.** Las métricas sirven para comparar versiones del modelo, no para predecir el desempeño en la faja.
- **`encuentro` es la clase más débil.** Sus ejemplos son muslos deshuesados de fotos de stock, no encuentros con hueso como los de la planta.
- **Las cajas de `learndetect` son poco precisas**, con algunas duplicadas o demasiado grandes. Eso limita el mAP50-95.
- **El modelo solo predice cajas, no máscaras.** Para estimar tamaño o peso más adelante hará falta segmentación.
