<!--en:b3547dfe-->
# Funciones y clases de utilidad

<!--en:716ee7e7-->
Esta sección contiene las implementaciones de las funciones y clases de utilidad empleadas en este libro. Toda celda marcada con `#@save` se copia al paquete `d2l`, de modo que cualquier sección puede llamar a sus funciones como `d2l.plot`, `d2l.set_figsize`, etc.

<!--en:d31c7403-->
## Utilidades para hiperparámetros

<!--en:2152a294-->
## Progreso y representación gráfica

<!--en:b4b4870b-->
La mayoría de los gráficos de este libro proceden de `d2l.plot`, que traza una o más curvas en un mismo conjunto de ejes. La primera celda configura el formato y el tamaño de una figura (`use_svg_display`, `set_figsize`), así como las etiquetas, los intervalos y las escalas de sus ejes (`set_axes`). En un eje logarítmico, `set_log_ticks` etiqueta todas las marcas principales con un mismo formato.

<!--en:eecf68ce-->
La mayor parte del código de `plot` adapta sus entradas a la forma de una lista de curvas.

<!--en:99808721-->
La clase `ProgressBoard` de la :numref:`sec_oo-design` dibuja en el hilo que la invoca. El método `show` representa todas las curvas en una figura nueva y reemplaza el fotograma anterior del mismo panel en la salida del cuaderno. En la compilación del libro sin interfaz gráfica solo se dibuja en la llamada final, por lo que un cuaderno ejecutado conserva una única figura por panel. Las pérdidas se sitúan en el eje izquierdo y las exactitudes en un segundo eje a la derecha; en ese caso, la leyenda se desplaza por encima del gráfico para no tapar ninguno de los dos conjuntos de curvas. Los valores de validación, así como cualquier curva con un solo punto, se marcan con puntos para que una ejecución de una sola época siga siendo visible.

<!--en:f857136c-->
`show_trace_2d` traza los iterados de una regla de actualización bidimensional, tal como los devuelve `d2l.train_2d` de la :numref:`sec_gd`, sobre las curvas de nivel de la función objetivo `f`. La ventana abarca el punto inicial $(-5, -2)$ y el mínimo en el origen, y se amplía para dar cabida a la trayectoria. Ambos ejes comparten la misma escala, salvo que la trayectoria haya divergido a lo largo de uno de ellos.

<!--en:5d93bf09-->
`plot_intervals` representa estimaciones junto con sus intervalos, como exactitudes con barras de bootstrap. `series` asocia cada etiqueta con tres secuencias de la misma longitud que `x`: las estimaciones y los extremos inferior y superior de sus intervalos; un `nan` omite el punto correspondiente. Con `kind='errorbar'`, cada estimación aparece como un marcador con una barra, y las series se disponen una junto a otra en cada `x` para que ninguna barra oculte a otra; con `kind='band'`, cada serie es una línea con una banda sombreada. `x` contiene números o nombres de categorías. `reference` traza una línea horizontal discontinua, como la exactitud por azar o el cero, y `xscale` admite `'linear'`, `'log'` o `'log2'`. La serie $i$ se dibuja con el color `Ci` y la función devuelve los ejes para que quien la invoque pueda añadir líneas acordes. `marks` agrega más puntos a las series, como un segundo estimador: asocia un nombre a un formato de matplotlib (`'--'`, `'D'`) y, para cada etiqueta de serie, a los puntos `(xs, ys)`, que se dibujan con el color de la serie y figuran una sola vez en la leyenda, en negro.

<!--en:8c7c700c-->
## Utilidades de aprendizaje por refuerzo

<!--en:699fc9ea-->
`run_seeds` ejecuta un generador de entrenamiento una vez por semilla y apila las curvas que produce en un único array de forma (semilla, paso, ...), la entrada que espera `plot_curves`. Los agentes off-policy informan una vez por episodio y cada semilla completa un número distinto de episodios; `on_grid` traslada esos registros por episodio a una cuadrícula común de pasos de interacción con el entorno, de modo que también puedan apilarse y representarse.

<!--en:896c846c-->
Las implementaciones en JAX de los agentes de aprendizaje por refuerzo actúan sobre un estado a la vez y se actualizan con lotes cuya longitud varía de un lote a otro. El código compilado se indexa por la estructura de la red, la forma de sus entradas y el optimizador, por lo que tres funciones auxiliares mantienen reducido el número de compilaciones. `forward_np` compila una pasada hacia adelante por cada estructura de red y lee los parámetros actuales de la red en cada llamada, de modo que los pasos del optimizador no requieren recompilación. `_pad` y `_bucket` rellenan un lote hasta la siguiente potencia de dos (al menos 64 filas), lo que permite reutilizar una actualización compilada en lotes de distintas longitudes; `padded` rellena conjuntamente varios arrays de un mismo lote y añade una máscara que señala las filas reales, para que una actualización pueda excluir el relleno (en inglés, padding) de sus medias. `shared_adam` mantiene un único `optax.adam` por tasa de aprendizaje, de modo que los agentes creados con la misma tasa de aprendizaje comparten sus actualizaciones compiladas, y `plain_sgd` hace lo mismo para el SGD básico, que algunos experimentos emplean en lugar de Adam.

<!--en:5c6c9a8f-->
## Redes de características para puntuaciones de imágenes

<!--en:614c641d-->
Los capítulos sobre modelos generativos puntúan las imágenes en el espacio de características de un pequeño clasificador de CIFAR-10 (:numref:`sec_dcgan`). `load_cifar10_arrays` devuelve las imágenes de entrenamiento y de prueba de CIFAR-10, escaladas a $[-1, 1]$, junto con sus etiquetas. `FeatureCNN` es un clasificador de tres bloques convolucionales, cada uno con normalización por lotes, ReLU y max pooling de $2 \times 2$, seguidos de global average pooling y un cabezal lineal; su método `features` devuelve las características tras el pooling, y su argumento `resolution` fija el tamaño al que redimensiona primero las entradas, aplicando un filtro de paso bajo cuando las reduce. `train_feature_cnn` lo entrena con Adam bajo una programación de la tasa de aprendizaje de un ciclo con volteos horizontales aleatorios y, opcionalmente, desplazamientos aleatorios.

<!--en:65ea0bc6-->
## Utilidades de entrenamiento

<!--en:5cefc575-->
Las siguientes funciones auxiliares heredadas se conservan por compatibilidad con versiones anteriores:

<!--en:6d02b03e-->
`show_heatmaps` representa matrices como cuadrículas de celdas coloreadas, con un panel por matriz. Su argumento tiene la forma (filas de paneles, columnas de paneles, altura, anchura). De manera predeterminada, todos los paneles comparten una misma escala de colores y una única barra de color; `cbar='each'` asigna a cada panel su propia escala y barra de color, y `cbar=False` no dibuja ninguna. Las marcas señalan filas y columnas enteras, mientras que `xticklabels` y `yticklabels` les dan nombre, por ejemplo, por token. Esta función muestra la matriz de confusión de la :numref:`sec_softmax_scratch` y los pesos de atención del :numref:`chap_attention`.

<!--en:8ef60936-->
## Utilidades de secuencias y atención

<!--en:d129838e-->
### Gradientes de embeddings para vocabularios pequeños

<!--en:1ef3045b-->
El gradiente de una consulta de embeddings suma el gradiente de cada posición a la fila del token de esa posición, y XLA ejecuta esas sumas mediante operaciones atómicas. En un minilote de texto, miles de posiciones contienen los mismos pocos tokens frecuentes, como los bytes del espacio y de `e`. Sus sumas sobre la misma fila deben esperarse entre sí, y en una GPU el cálculo puede tardar decenas de veces más que con tokens aleatorios. Para vocabularios de hasta 1024 tokens, `Embed` calcula esa misma suma como un único producto matricial entre las filas one-hot de los tokens y los gradientes. En los demás aspectos equivale a `nnx.Embed`, y los modelos en JAX del libro lo emplean para sus tablas de tokens.

<!--en:d06b6a5e-->
## Nota sobre la cobertura de frameworks

<!--en:f2d42956-->
Las funciones auxiliares heredadas de esta sección (`train_ch6`, `train_seq2seq`, `predict_seq2seq`, `MaskedSoftmaxCELoss`) se mantienen por paridad con la implementación original de D2L, anterior a la clase unificada `d2l.Trainer` introducida en esta edición. No se incluyen para JAX. Si consulta la pestaña de JAX, los capítulos correspondientes emplean `d2l.Trainer.fit(model, data)` de extremo a extremo; la lógica por lote equivalente está implementada en `Trainer.fit_epoch` y en las extensiones `@d2l.add_to_class` definidas junto a ella. `evaluate_accuracy` existe en los cuatro frameworks: PyTorch y JAX definen `evaluate_accuracy(model, batches)` en la :numref:`sec_test_models`, mientras que las pestañas de MXNet y TensorFlow conservan la versión heredada `evaluate_accuracy(net, data_iter)` mostrada arriba.

<!--en:756f8ff0-->
[Discusiones](https://d2l.discourse.group/t/36849)

<!--en:7d8a4697-->
Funciones y clases de utilidad: la arquitectura interna del paquete `d2l`<br>**HyperParameters · plot y ProgressBoard · bandas de incertidumbre · agregación de semillas de RL y agrupamiento JIT en JAX · FeatureCNN · Embed con custom_vjp**

<!--en:ac41e0bf-->
::: {.slide title="Por qué existe la biblioteca d2l y cómo se construye"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:ec2b78d6-->
- **Sin magia oculta:** Cada función auxiliar de `d2l` (`plot`, `ProgressBoard`, `Trainer`, `FeatureCNN`, `Embed`) se define en una celda ejecutable de cuaderno marcada con `#@save`.

<!--en:12f8cbb3-->
- **Extracción automática (`make lib`):** Genera `d2l/torch.py`, `d2l/jax.py`, `d2l/tensorflow.py` y `d2l/mxnet.py` directamente a partir de las fuentes de los capítulos.

<!--en:b8f09b09-->
- **Funciones auxiliares activas frente a heredadas:** §{sec_utils} reúne las utilidades principales de gráficos, RL y visión para PyTorch/JAX junto con bucles heredados de MXNet/TF (`train_ch6`).

<!--en:5b76091b-->
::: {.slide title="Introspección automática del constructor: HyperParameters"}

<!--en:c834f204-->
[Mecánica de la clase base]{.kicker}

<!--en:ba9c4cc4-->
Todo `d2l.Module`, `d2l.DataModule` y `d2l.Trainer` hereda de `d2l.HyperParameters` para que las subclases vinculen los argumentos del constructor sin código repetitivo del tipo `self.x = x`:

<!--en:82a4415a-->
- **Inspección del marco de ejecución (`inspect.currentframe().f_back`):**
  - Lee el diccionario de variables locales del `__init__` que lo invoca mediante `inspect.getargvalues(frame)`.
  - Excluye `'self'`, los nombres privados que comienzan por `'_'` y cualquier nombre incluido en `ignore`.
  - Guarda el diccionario depurado en `self.hparams` y vincula cada clave como atributo de instancia mediante `setattr(self, k, v)`.

<!--en:229da384-->
::: {.slide title="Gráficos para publicación: d2l.plot y formato de ejes logarítmicos"}

<!--en:d365bbe0-->
[Primitivas de visualización]{.kicker}

<!--en:e38d1696-->
- **Normalización flexible de curvas (`d2l.plot`):** Aplica broadcasting de un `X` compartido a varias curvas `Y`, deduce ejes de índices cuando `Y is None` y amplía automáticamente los 4 formatos de línea predeterminados en `C0`-`C9` para 5 o más curvas.

<!--en:8da75a69-->
- **Marcas logarítmicas en intervalos estrechos (`set_log_ticks`):** Coloca marcas principales en **$1, 2, 5$ por década** siempre que $\text{hi} < 100 \cdot \text{lo}$, para que los ejes logarítmicos estrechos nunca queden reducidos a una sola etiqueta.

<!--en:5a8c1cba-->
::: {.slide title="Curvas en tiempo real: ProgressBoard.show y _plot"}

<!--en:df56dac6-->
[Telemetría de entrenamiento]{.kicker}

<!--en:f7e294a5-->
- **Pérdida y exactitud en doble eje (`_plot`):** Representa las pérdidas en el eje izquierdo (`ax`) y cualquier serie terminada en `'acc'` en un eje secundario derecho (`ax.twinx()`) con una leyenda superior compartida.

<!--en:b2003c72-->
- **Marcadores de punto único y control en compilación (`show`):** Dibuja `marker='o'` en series de 1 punto o `val_*`, y omite redibujados intermedios cuando `D2L_NB_CAPTURE=1` para que la compilación del libro guarde solo el fotograma final.

<!--en:1143ae47-->
::: {.slide title="Trayectorias de optimización 2D y cuadrículas de imágenes y mapas de calor" only="pytorch,jax"}

<!--en:e3a4d4a8-->
[Visualización espacial]{.kicker}

<!--en:2f14ccf6-->
- **`show_trace_2d(f, results)`:** Evalúa `f` en una cuadrícula de curvas de nivel de $100 \times 100$ con ampliación automática y relación de aspecto unitaria (`set_aspect('equal')`), de modo que los gradientes se vean ortogonales a los conjuntos de nivel.

<!--en:f7f0b5bd-->
- **`show_images` y `show_heatmaps`:** Convierten tensores mediante `d2l.numpy` y fijan las cuadrículas de mapas de calor 4D `(rows, cols, H, W)` a una **escala de colores compartida `Normalize(min, max)`** con una única barra de color (`cbar=True`).

<!--en:c6e3e1d3-->
::: {.slide title="Gráficos de incertidumbre estadística: plot_intervals" only="pytorch"}

<!--en:23d58a44-->
[Barras y bandas de confianza]{.kicker}

<!--en:77b9e6e4-->
- **Comprobación de contención y dos modos (`kind`):** Verifica $\text{lo} \le \text{mean} \le \text{hi}$; dibuja envolventes translúcidas con `fill_between` (`kind='band'`) o barras de error desplazadas horizontalmente en escala lineal o logarítmica (`kind='errorbar'`).

<!--en:c44b361c-->
- **Niveles de referencia y estimadores secundarios:** Admite líneas discontinuas `reference`, etiquetas categóricas rotadas automáticamente en el eje x y superposiciones secundarias con `marks`.

<!--en:1b576db0-->
::: {.slide title="Visualización en RL y agregación con múltiples semillas" only="pytorch,jax"}

<!--en:53350ec9-->
[Utilidades de los capítulos de RL]{.kicker}

<!--en:f17039da-->
- **Pipeline multisemilla (`run_seeds` $\to$ `on_grid` $\to$ `plot_curves`):** Lanza $K$ ejecuciones con semilla, interpola episodios de longitud variable sobre una cuadrícula común de pasos con suavizado causal y representa la **mediana entre semillas** con bandas de **IQR (25-75 %)** o de **mínimo-máximo**.

<!--en:6dab85d5-->
- **Distribuciones y mundos de cuadrícula:** `plot_hist` superpone histogramas de retornos y `show_grid` genera mapas de calor de $V(s)$ con flechas para las acciones voraces $\pi(s)$.

<!--en:160241a2-->
::: {.slide title="Cómo evitar recompilaciones masivas de XLA en RL con JAX" only="jax"}

<!--en:9626b84e-->
[Ingeniería JIT en JAX]{.kicker}

<!--en:2b0f28ac-->
- **Inferencia con NumPy sin recompilación (`forward_np`):** Divide `nnx.Module` en `(graph, tree)` una sola vez y lee las hojas actuales mediante `get_raw_value()` en cada paso.

<!--en:393009bd-->
- **Agrupamiento de lotes en potencias de dos (`_bucket`, `padded`):** Rellena con ceros los lotes de episodios de longitud variable hasta $\{64, 128, 256, 512, 1024\}$ junto con una `mask` binaria en float32, de modo que **como máximo 5 kernels de XLA** cubren todas las longitudes de lote $1\dots 1{,}024$.

<!--en:0280ddcc-->
::: {.slide title="FeatureCNN: puntuación perceptual de imágenes en CIFAR-10" only="pytorch,jax"}

<!--en:c4160b29-->
[Evaluación de modelos generativos]{.kicker}

<!--en:870baa3f-->
- **Conjunto de datos verificado en GPU (`load_cifar10_arrays`):** Comprueba las sumas de verificación SHA-1, escala los píxeles a $[-1, 1]$ y sitúa CIFAR-10 directamente en la GPU con la disposición de imagen nativa del framework.

<!--en:331fb100-->
- **Características perceptuales de 128 dimensiones (`FeatureCNN`):** Redimensiona las entradas a $32 \times 32$, las pasa por 3 bloques Conv-BN-ReLU-MaxPool ($[32, 64, 128]$) y entrena durante 15 épocas con Adam de un ciclo usando flujos PRNG locales aislados.

<!--en:f3935fd8-->
::: {.slide title="Gradientes de embeddings con VJP personalizado para vocabularios pequeños" only="jax"}

<!--en:7b6efe39-->
[Solución a la contención en kernels de GPU]{.kicker}

<!--en:2b8f960b-->
- **El cuello de botella del scatter-add atómico:** En modelos de bytes o caracteres ($V \le 1{,}024$), miles de tokens `' '` o `'e'` compiten de forma atómica por la misma fila de embeddings durante `backward()`, lo que ralentiza los gradientes $10\text{--}50\times$.

<!--en:02a0f8cf-->
- **VJP personalizado mediante GEMM one-hot (`d2l.Embed`):** Para $V \le 1{,}024$, reemplaza los scatter-add atómicos por una contracción densa en paralelo en los Tensor Core (`einsum`), y recurre a `nnx.Embed` cuando $V > 1{,}024$.

<!--en:243bd110-->
::: {.slide title="Caché de datos, enmascaramiento de secuencias y paridad heredada"}

<!--en:d4ed1d1e-->
[E/S y cobertura de frameworks]{.kicker}

<!--en:bd9e0394-->
- **Caché atómica de conjuntos de datos con SHA-1 (`download_extract`):** Descarga en flujo hacia `tempfile.mkstemp`, verifica bloques SHA-1 de 1 MB frente a `DATA_HUB`, intercambia el archivo de forma atómica con `os.replace` y escribe una marca `.extracted`.

<!--en:9a0bc8f2-->
- **Enmascaramiento y bucles heredados:** `sequence_mask` y `MaskedSoftmaxCELoss` anulan los tokens de relleno, mientras que las funciones auxiliares heredadas (`train_ch6`, `train_seq2seq`) mantienen la compatibilidad con las pestañas anteriores de MXNet/TF.

<!--en:5e0c30b8-->
::: {.slide title="Repaso de conceptos: funcionamiento interno de las utilidades de d2l" only="jax"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:c15f1f46-->
Comprobar la comprensión de los mecanismos numéricos y de sistemas de `d2l`:

<!--en:0c2f1323-->
1. En `d2l.ProgressBoard.show()`, ¿por qué el método comprueba `os.environ.get('D2L_NB_CAPTURE') == '1'` y omite el dibujado siempre que `final=False`?

<!--en:7a4580ad-->
2. En aprendizaje por refuerzo con JAX, un agente llama a `d2l.padded(states, actions, rewards)` sobre tres lotes consecutivos de episodios de longitudes $n = 19$, $n = 47$ y $n = 58$. ¿Cuántas formas distintas de arrays rellenados se producen y por qué debe pasarse la `mask` devuelta a la función de pérdida?

<!--en:d0f6a0a6-->
3. ¿Por qué `d2l.Embed` vuelve del producto matricial one-hot al scatter-add estándar de `nnx.Embed` cuando el tamaño del vocabulario supera $1{,}024$?

<!--en:034be31e-->
::: {.slide title="Repaso de conceptos: funcionamiento interno de las utilidades de d2l (cont.)" only="jax"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:80b52324-->
1. Durante las ejecuciones interactivas del cuaderno, `show(final=False)` actualiza la figura SVG en vivo cada pocos minilotes. Durante la compilación automática del libro (`D2L_NB_CAPTURE=1`), omitir los redibujados intermedios evita ejecutar matplotlib cientos de veces por época y garantiza que la salida guardada del cuaderno conserve solo **una figura final limpia por panel**.

<!--en:b4e1bc19-->
2. **Solo 1 forma (`size = 64`).** Como `_bucket(n) = 1 << max(6, (n - 1).bit_length())` redondea todo $n \in [1, 64]$ a $64$, XLA compila el paso de actualización **una sola vez**. La `mask` binaria (1 para las filas reales $0 \dots n-1$, 0 para las filas de relleno $n \dots 63$) garantiza que las filas ficticias rellenadas con ceros no alteren la media del lote ni la pérdida TD.

<!--en:3fc327ed-->
3. Materializar un tensor one-hot $\mathbf{O}$ de forma `(B, T, V)` cuesta $O(BTV)$ de memoria y $O(BTVd)$ operaciones de punto flotante: resulta barato con $V = 256\text{--}1024$ (donde la contención atómica es mayor), pero prohibitivo con $V = 32{,}000\text{--}128{,}000$ (donde las frecuencias de los tokens también se reparten más entre las filas).

<!--en:6d3f6571-->
::: {.slide title="Repaso de conceptos: funcionamiento interno de las utilidades de d2l" except="jax"}

<!--en:929b7671-3-->
[Comprobación de lo aprendido]{.kicker}

<!--en:c15f1f46-2-->
Comprobar la comprensión de los mecanismos numéricos y de sistemas de `d2l`:

<!--en:ea8bb0fd-->
En `d2l.ProgressBoard.show()`, ¿por qué el método comprueba `os.environ.get('D2L_NB_CAPTURE') == '1'` y omite el dibujado siempre que `final=False`?

<!--en:b09bdd3e-->
**Respuesta:** Durante las ejecuciones interactivas del cuaderno, `show(final=False)` actualiza la figura SVG en vivo cada pocos minilotes. Durante la compilación automática del libro (`D2L_NB_CAPTURE=1`), omitir los redibujados intermedios evita ejecutar matplotlib cientos de veces por época y garantiza que la salida guardada del cuaderno conserve solo **una figura final limpia por panel**.

<!--en:9bf3fd5a-->
::: {.slide title="Resumen: utilidades principales de la sección §{num:sec_utils}"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:14d9315f-->
| Categoría | Símbolos clave (`d2l.*`) | Mecanismo principal de ingeniería |

<!--en:292e2397-->
| **Introspección** | `HyperParameters.save_hyperparameters` | Inspecciona el marco de ejecución `f_back` de la llamada para vincular los argumentos de `__init__` en `self.hparams` |

<!--en:e830811c-->
| **Gráficos y ejes** | `plot`, `set_axes`, `set_log_ticks`, `ProgressBoard` | Salida SVG, marcas logarítmicas $1,2,5$ en décadas estrechas, doble eje de pérdida y exactitud, control de fotogramas en compilación |

<!--en:e3cb32ee-->
| **Espacial e intervalos** | `show_trace_2d`, `show_images`, `show_heatmaps`, `plot_intervals` | Escalas de color compartidas en mapas de calor, cuadrículas adaptativas de curvas de nivel, barras de error contiguas y bandas en escala logarítmica/lineal |

<!--en:7c6a2c5d-->
| **RL y JAX JIT** | `run_seeds`, `on_grid`, `plot_curves`, `show_grid`, `forward_np`, `padded` | Mediana y bandas IQR entre semillas, flechas de política en mundos de cuadrícula, agrupamiento de lotes en potencias de dos para reutilizar XLA |

<!--en:c6bbed7a-->
| **Visión y PLN** | `FeatureCNN`, `Embed`, `sequence_mask`, `download_extract` | Características perceptuales de CIFAR-10, pasada hacia atrás de embeddings one-hot con `@jax.custom_vjp`, caché atómica SHA-1 |
