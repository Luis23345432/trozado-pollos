# Revisor de etiquetas

Una interfaz web local para **revisar y corregir a mano** las anotaciones del conjunto de prueba: contar las piezas, agregar recuadros que faltan, ajustar los que están mal y borrar los que sobran.

## Por qué hace falta

Los datasets públicos tienen errores de anotación. En varias imágenes el modelo encuentra piezas reales que nadie anotó, y la evaluación lo cuenta como "conteo de más" aunque el modelo tenga razón:

![Piezas que el modelo encuentra y que el dataset no anotó](img/09_piezas_sin_anotar.jpg)

- **Izquierda:** solo están anotadas las dos piernas enteras (rosado). El modelo encuentra además las dos medias pechugas.
- **Derecha:** hay cinco encuentros en el plato y solo cuatro están anotados.

Mientras estas etiquetas no se corrijan, las métricas de conteo castigan al modelo por aciertos.

## Cómo abrirlo

Necesita el dataset preparado (`data/trozado_pollo_piezas/`) y `resultados/v1/evaluacion.json`. Solo usa la biblioteca estándar de Python, sin instalar nada:

```bash
python revisor/servidor.py
```

Se abre el navegador en `http://localhost:8765`. El servidor solo escucha en tu propia computadora. Para cerrarlo, usa `Ctrl+C` en la terminal.

Opciones: `--puerto 8800`, `--evaluacion resultados/v2/evaluacion.json` para revisar con las detecciones de otro modelo, y `--no-abrir` para no abrir el navegador.

## La pantalla

| Zona | Qué muestra |
|---|---|
| **Izquierda** | La lista de imágenes, con tres filtros: **Faltantes** (el modelo ve piezas donde no hay anotación, 29 imágenes), **Diferencia** (el conteo del modelo no coincide con las anotaciones, 34) y **Todas** (337). Cada fila dice `anotadas → detectadas por el modelo` y, en naranja, cuántas posibles piezas faltan. Las revisadas llevan un ✓ verde. |
| **Centro** | La imagen. Los recuadros de color son **tus anotaciones**, que empiezan siendo las del dataset. Los recuadros punteados en blanco y negro son **detecciones del modelo sin anotación debajo**, con la clase y la confianza. |
| **Derecha** | La **clase activa**, la tabla de **conteo** (dataset, modelo y tu revisión, por clase), la lista de **posibles faltantes** con botón para agregarlos, una **nota** opcional y el botón **Guardar y siguiente**. |

## Cómo revisar una imagen

1. **Cuenta las piezas** que ves en la foto y compáralas con la columna *Tú* de la tabla de conteo.
2. **Si falta una pieza y el modelo la marcó:** haz clic en el recuadro punteado y pulsa **Agregar** (o la tecla `A`). Para agregar todas a la vez, usa **Agregar todas**.
3. **Si falta una pieza y el modelo no la vio:** elige la clase con `1`–`5` y **arrastra** sobre la imagen para dibujar el recuadro.
4. **Si un recuadro está mal:** haz clic en él. Arrástralo para moverlo, tira de una esquina para cambiar su tamaño, pulsa `1`–`5` para cambiarle la clase o `Supr` para borrarlo.
5. **Si la detección del modelo es un error,** no hagas nada: al guardar se ignora.
6. **Si la imagen no sirve,** por ejemplo un dibujo o solo piezas que no son de nuestras 5 clases, escribe el motivo en la nota y pulsa **Excluir imagen** (o `X`). Sale del dataset y de la evaluación.
7. Pulsa **Enter** (Guardar y siguiente).

Si te equivocas, `⌘Z` o `Ctrl+Z` deshace. **Restaurar original** borra tu corrección o exclusión de esa imagen.

| Tecla | Acción |
|---|---|
| Arrastrar | Dibujar un recuadro con la clase activa |
| Clic | Seleccionar un recuadro |
| `1`–`5` | Clase activa, o cambiar la clase del recuadro seleccionado |
| `Supr` / `⌫` | Borrar el recuadro seleccionado |
| `A` | Agregar la detección del modelo seleccionada |
| `M` / `O` | Mostrar u ocultar las detecciones del modelo / la anotación original |
| `⌘Z` / `Ctrl+Z` | Deshacer |
| `Enter` | Guardar y pasar a la siguiente |
| `X` | Excluir la imagen (usa la nota como motivo) |
| `←` / `→` | Imagen anterior / siguiente |
| `?` | Ver los atajos |

Clases: `1` pierna · `2` encuentro · `3` media pechuga · `4` ala · `5` pierna entera.

## Dónde se guardan las correcciones

El dataset original **no se modifica**. Las correcciones van aparte:

```
data/revision/
├── labels/test/<imagen>.txt   Anotaciones corregidas, en formato YOLO (igual que el dataset)
└── revision.json              Por imagen: "revisada" (piezas por clase, nota) o "excluida" (motivo), con fecha y huella MD5
```

Las correcciones se usan en dos lugares:

```bash
# Medir el modelo contra las etiquetas corregidas → resultados/v1/evaluacion_revisada.json
python scripts/evaluar_modelo.py resultados/v1/best.pt data/trozado_pollo_piezas resultados/v1 --revision data/revision

# Generar el dataset para el próximo entrenamiento con las correcciones aplicadas
python scripts/preparar_dataset.py data/descargas_roboflow data/trozado_pollo_piezas --revision data/revision
```

Las imágenes se reconocen por su huella MD5, así que las correcciones siguen valiendo aunque el dataset se regenere. La división en entrenamiento, validación y prueba no cambia: solo desaparecen las imágenes excluidas.

## Qué se revisa

Por ahora, solo el **conjunto de prueba** (337 imágenes), que es con el que se miden los resultados. Las detecciones que se muestran son las del modelo v1 con el umbral de 0.15, tomadas de `resultados/v1/evaluacion.json`. Se marca como posible faltante una detección con confianza de al menos 40% que no se solapa más de un 30% con ningún recuadro tuyo.
