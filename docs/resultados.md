# Resultados del modelo v1

Modelo **YOLO26s** entrenado 100 épocas en Kaggle (GPU T4, unos 73 minutos) con las 2,786 imágenes de entrenamiento descritas en [`datos.md`](datos.md).

> **Importante:** todas las imágenes son públicas y ninguna es de la planta. Estos números sirven para comparar versiones del modelo entre sí, no para predecir cuánto acertará en la faja. Para eso hacen falta video e imágenes propias.

Todas las cifras salen del **conjunto de prueba**: 337 imágenes con 779 piezas que el modelo nunca vio y con las que no se ajustó nada.

## En resumen

| Pregunta | Respuesta |
|---|---|
| ¿En cuántas imágenes acierta el total exacto de piezas? | **82%** (275 de 337) |
| ¿Cuánto se equivoca, en promedio, por imagen? | **0.24 piezas** |
| ¿Cuenta de más o de menos en total? | De más: **817 contadas vs. 779 reales (+4.9%)** |
| ¿Qué pieza reconoce mejor? | `media_pechuga`: encontró las 63 |
| ¿Cuál reconoce peor? | `encuentro` y `pierna_entera`: deja de ver o confunde 1 de cada 8 |
| mAP50 / mAP50-95 (métricas estándar de detección) | **0.940 / 0.689** |

Estos números se miden contra las **etiquetas originales** del dataset público, que tienen errores. Con las etiquetas de prueba **corregidas a mano**, el mismo modelo sale mejor: 86% de imágenes exactas y apenas +0.6% de conteo de más. El detalle está en la [sección 8](#8-con-las-etiquetas-corregidas-a-mano).

---

## 1. Cómo aprendió

![Curvas de entrenamiento](img/02_entrenamiento.png)

En cada **época** el modelo pasa una vez por todas las imágenes de entrenamiento y después se mide con las de validación.

- **mAP50** (azul): mide si el modelo encuentra cada pieza y le pone la clase correcta. Basta con que su caja se solape al menos un 50% con la caja real. Va de 0 a 1.
- **mAP50-95** (naranja): lo mismo, pero exigiendo solapamientos cada vez mayores, del 50% al 95%. Mide además qué tan ajustada queda la caja. Siempre es más bajo.

**Cómo se lee:** el modelo aprende casi todo en las primeras 20 a 30 épocas. Desde la época 60 las curvas están planas: entrenar más no lo habría mejorado de forma notable. Se guarda la época con mejor mAP50-95 en validación, la **80**.

## 2. Qué tan bien reconoce cada pieza

![Detección por clase](img/03_deteccion_por_clase.png)

Para cada tipo de pieza hay dos preguntas distintas:

- **Exhaustividad** (*recall*), barra azul: de todas las piezas reales de esa clase, ¿cuántas encontró y clasificó bien? Si es baja, el modelo **deja piezas sin contar**.
- **Precisión**, barra naranja: de todo lo que el modelo marcó con esa clase, ¿cuánto era de verdad esa pieza? Si es baja, el modelo **cuenta cosas de más**.

| Clase | Exhaustividad | Precisión | AP50 | AP50-95 |
|---|---|---|---|---|
| `pierna` | 95% | 88% | 0.965 | 0.792 |
| `encuentro` | 88% | 81% | 0.862 | 0.498 |
| `media_pechuga` | 100% | 91% | 1.000 | 0.872 |
| `ala` | 92% | 98% | 0.967 | 0.678 |
| `pierna_entera` | 88% | 85% | 0.907 | 0.605 |
| **Todas** | | | **0.940** | **0.689** |

**Cómo se lee:**
- `media_pechuga` es la más fácil: es grande y tiene una forma muy distinta al resto.
- `ala` casi nunca se marca por error (98% de precisión), pero a veces no se ve: 8% de las alas reales quedan sin detectar.
- `encuentro` es la más difícil. Tiene 5 veces menos ejemplos que `pierna` y casi todos son muslos deshuesados de fotos de stock, distintos a los encuentros con hueso de la planta.

Exhaustividad y precisión se calculan con el umbral de confianza elegido (0.15, ver sección 5). AP50 y AP50-95 resumen todos los umbrales a la vez.

## 3. Conteo por tipo de pieza

![Conteo por clase](img/04_conteo_por_clase.png)

Suma de todas las imágenes de prueba: cuántas piezas había de cada tipo (gris) y cuántas contó el modelo (azul).

**Cómo se lee:** el total queda cerca del real en todas las clases, salvo `pierna`, donde cuenta 29 de más (+9%). En `ala` cuenta 8 de menos: son las alas que no detecta, como se ve en la sección 2.

Que el total por clase se parezca al real no garantiza que cada imagen esté bien: un error de más en una imagen puede compensar uno de menos en otra. Por eso la siguiente gráfica mira imagen por imagen.

## 4. Error de conteo en cada imagen

![Error por imagen](img/05_error_por_imagen.png)

Para cada imagen se resta: piezas contadas − piezas reales. `0` significa que el total es exacto.

**Cómo se lee:**
- En **275 de 337 imágenes (82%)** el total es exacto.
- Cuando se equivoca, casi siempre es por **una sola pieza**: 29 imágenes con una de más y 20 con una de menos.
- Hay más errores "de más" que "de menos". Por eso el total global sale +4.9%.
- Los errores grandes (+4, +5) son 3 copias de una misma imagen: un **dibujo** de piernas, no una foto, que vino en el dataset público.
- Las imágenes de `dilo` (fotos cenitales con etiquetas limpias) salen exactas en el **93%** de los casos (113 de 121). Las de `learndetect` (fotos de stock variadas), en el **75%** (162 de 216). El tipo de imagen y la calidad de las etiquetas influyen mucho.

## 5. Elección del umbral de confianza

![Umbral de confianza](img/06_umbral_confianza.png)

Cada detección viene con una **confianza** entre 0 y 1: qué tan seguro está el modelo de que ahí hay una pieza. El **umbral** es el mínimo de confianza para contarla.

- Umbral **bajo**: cuenta casi todo, incluidas detecciones dudosas. Cuenta de más.
- Umbral **alto**: solo cuenta lo que está muy claro. Deja piezas sin contar.

Se probaron umbrales de 0.05 a 0.75 sobre **validación**, no sobre prueba, y se eligió el que da el menor error de conteo por imagen: **0.15**. Con ese umbral, en validación el 91% de las imágenes salen exactas y el total queda +3% sobre lo real. Elegirlo en validación y medirlo en prueba evita que los resultados salgan optimistas.

**Cómo se lee:** entre 0.10 y 0.25 el resultado casi no cambia. En la gráfica de la derecha, el umbral 0.25 deja el total global en 0% de sesgo, aunque con un error por imagen apenas mayor. Con video de la planta este umbral se debe volver a ajustar.

## 6. Con qué confunde cada pieza

![Matriz de confusión](img/07_confusion.png)

Cada fila es lo que la pieza **era en realidad** y cada columna es lo que **dijo el modelo**. Una detección "coincide" con una pieza real si sus cajas se solapan al menos un 50%.

- **Diagonal** (azul oscuro): aciertos.
- **Columna "No detectada"**: piezas reales que el modelo no vio.
- **Fila "Sin pieza real"**: detecciones que no coinciden con ninguna pieza anotada. Son las que hacen que cuente de más.

**Cómo se lee:**
- **Entre clases casi no hay confusión.** La única es `pierna_entera` → `pierna` (8 casos, 4%). Tiene sentido: una pierna entera incluye una pierna.
- **El problema no es confundir piezas, sino verlas de más o de menos.** Hay 88 detecciones sin pieza real debajo (37 de `pierna` y 29 de `pierna_entera`) y 50 piezas que no se detectaron.
- **Parte de esas detecciones "de más" no son errores del modelo.** En `learndetect` hay fotos con piezas sin anotar: el modelo las encuentra y la evaluación lo cuenta como error. También hay cajas poco precisas.

![Piezas que el modelo encuentra y que el dataset no anotó](img/09_piezas_sin_anotar.jpg)

Para saber cuántos de estos errores son reales, las imágenes se pueden revisar y corregir a mano con el [revisor de etiquetas](revisor.md).

## 7. Ejemplos

![Ejemplos del conjunto de prueba](img/08_ejemplos_prueba.jpg)

Seis aciertos, con al menos uno de cada clase, y dos errores. La proporción de errores es parecida a la real, cerca de 1 de cada 5. En el ejemplo de abajo a la derecha hay tres alas superpuestas y el modelo cuenta dos: es el tipo de caso que más se va a repetir en la faja cuando las piezas se amontonan.

## 8. Con las etiquetas corregidas a mano

Todo lo anterior compara al modelo con las etiquetas del dataset público. Esas etiquetas tienen errores, así que las 337 imágenes de prueba se revisaron a mano con el [revisor de etiquetas](revisor.md):

- **9 imágenes con piezas reales sin anotar:** se agregaron las 12 piezas que faltaban. Por ejemplo, medias pechugas junto a piernas enteras, o un quinto encuentro en un plato.
- **12 imágenes sin cambios:** ahí la etiqueta estaba bien y el que se equivocaba era el modelo.
- **3 imágenes quitadas:** son un dibujo de piernas, no una foto.
- **28 imágenes quitadas:** solo tenían `incik`, una pieza que no entra en las 5 clases.

Con las **mismas predicciones del modelo v1**, sin reentrenar nada, medidas contra las etiquetas corregidas:

![Antes y después de corregir las etiquetas](img/10_etiquetas_corregidas.png)

| | Etiquetas originales | Etiquetas corregidas |
|---|---|---|
| Imágenes de prueba | 337 | 306 |
| Piezas reales | 779 | 785 |
| Imágenes con conteo exacto | 82% | **86%** |
| Error medio por imagen | 0.24 piezas | **0.16 piezas** |
| Total contado vs. real | 817 vs. 779 (+4.9%) | **790 vs. 785 (+0.6%)** |
| Detecciones sin pieza real debajo | 88 | **49** |
| mAP50 / mAP50-95 | 0.940 / 0.689 | **0.961 / 0.700** |

| Clase | Reales | Contadas | Precisión antes → después |
|---|---|---|---|
| `pierna` | 334 | 347 (+13) | 88% → **93%** |
| `encuentro` | 67 | 69 (+2) | 81% → **86%** |
| `media_pechuga` | 69 | 69 (0) | 91% → **100%** |
| `ala` | 131 | 123 (−8) | 98% → 98% |
| `pierna_entera` | 184 | 182 (−2) | 85% → **89%** |

**Cómo se lee:**
- **Casi todo el "conteo de más" era culpa de las etiquetas.** El modelo ya contaba esas piezas bien; la evaluación lo marcaba como error porque nadie las había anotado.
- Lo que queda son errores reales del modelo: `pierna` todavía cuenta 13 de más y `ala` deja 8 sin ver. Esos son los puntos a mejorar.
- El umbral sigue siendo 0.15. Se eligió en validación, cuyas etiquetas todavía no se revisaron.
- Solo se corrigió el conjunto de **prueba**. Entrenamiento y validación tienen el mismo tipo de errores, y corregirlos debería mejorar el próximo modelo.

El cálculo está en [`resultados/v1/evaluacion_revisada.json`](../resultados/v1/evaluacion_revisada.json):

```bash
python scripts/evaluar_modelo.py resultados/v1/best.pt data/trozado_pollo_piezas resultados/v1 --revision data/revision
```

---

## De dónde salen estos números

| Archivo | Qué es |
|---|---|
| [`resultados/v1/evaluacion.json`](../resultados/v1/evaluacion.json) | Todas las métricas de este documento, el barrido de umbrales y las detecciones en cada imagen de prueba. Lo genera `scripts/evaluar_modelo.py`. |
| [`resultados/v1/evaluacion_revisada.json`](../resultados/v1/evaluacion_revisada.json) | Lo mismo, pero medido con las etiquetas corregidas a mano (sección 8). |
| [`data/revision/`](../data/revision) | Las correcciones hechas con el revisor: etiquetas corregidas y lista de imágenes excluidas con su motivo. |
| [`resultados/v1/entrenamiento/`](../resultados/v1/entrenamiento) | Lo que deja Ultralytics al entrenar: métricas por época (`results.csv`), sus gráficas, la configuración (`args.yaml`) y la matriz de confusión en validación. |
| [`resultados/v1/prueba/`](../resultados/v1/prueba) | Evaluación estándar de Ultralytics en prueba: matriz de confusión, curva precisión-exhaustividad y un lote de imágenes con etiquetas reales y predicciones. |
| `docs/img/` | Las gráficas y figuras de este documento. Las dibuja `scripts/graficas_resultados.py` a partir de `evaluacion.json`. |
| Release `v1` | Los pesos del modelo: `best.pt` (PyTorch) y `best.onnx`. |

El entrenamiento corrió en Kaggle con [`notebooks/trozado_pollo_conteo.ipynb`](../notebooks/trozado_pollo_conteo.ipynb). En esa corrida la sección 5 del notebook se quedó sin memoria de GPU: le pasaba todas las imágenes como un solo lote. El entrenamiento y la evaluación de mAP ya habían terminado. El notebook ya está corregido y ahora predice imagen por imagen. Las métricas de conteo de este documento se calcularon después con `scripts/evaluar_modelo.py`, en CPU, sobre el mismo `best.pt`. Ese script también recalcula el mAP, que coincide con el de Kaggle (0.940 / 0.689).
