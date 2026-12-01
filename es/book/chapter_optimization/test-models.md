<!--en:dde63904-->
# Dos modelos de prueba

<!--en:c7ed911c-->
Los modelos analíticos, como el valle cuadrático bidimensional, explican cómo la curvatura y el ruido del gradiente determinan el comportamiento de reglas de actualización sencillas. Sin embargo, para evaluar los optimizadores modernos necesitamos mediciones empíricas en redes neuronales reales. ¿Por qué AdamW supera por un amplio margen al descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD) en los Transformers, mientras que en las redes convolucionales su ventaja es mucho menor? Para responder a estas preguntas, necesitamos entrenar modelos reales con un protocolo experimental controlado.

<!--en:520d4aa5-->
Las ejecuciones de entrenamiento estocástico varían con la inicialización aleatoria y el muestreo de los minilotes (en inglés, minibatches). Por tanto, una diferencia entre dos configuraciones de optimizadores solo es significativa si supera la variación entre ejecuciones con una misma configuración. En esta sección presentamos las arquitecturas de los dos benchmarks con redes neuronales que usaremos en el resto del capítulo. La primera es el Transformer `TinyLM`, un modelo de lenguaje que opera con bytes ($470{,}784$ parámetros). La segunda es el clasificador convolucional `FashionCNN` ($421{,}642$ parámetros). También describimos el bucle de entrenamiento común, el sistema para el barrido de valores de la tasa de aprendizaje, las mediciones de referencia con SGD y los umbrales de significación.

<!--en:4bfce7ff-->
## El modelo de lenguaje TinyLM

<!--en:92b2a721-->
`TinyLM` es un modelo de lenguaje autorregresivo que predice el siguiente byte UTF-8 ($V = 256$) a partir de una ventana de contexto de $64$ bytes consecutivos (véase la :numref:`sec_text-sequence`). Una ejecución estándar de $2{,}000$ pasos con minilotes de $64$ ventanas procesa $2{,}000 \times 64 \times 64 \approx 8.2 \times 10^6$ bytes objetivo. Para reducir la repetición de ejemplos de entrenamiento y evitar confundir la velocidad de optimización con la memorización, entrenamos el modelo con el primer fragmento de WikiText-103 :cite:`Merity.Xiong.Bradbury.ea.2016` ($\sim 2.7 \times 10^8$ bytes UTF-8 de artículos de Wikipedia). Para cada minilote de entrenamiento, extraemos $64$ ventanas con posiciones iniciales elegidas al azar entre los bytes del corpus. Así, una ejecución de $2{,}000$ pasos procesa un volumen equivalente al $\sim 3\%$ del corpus. En cada paso se extrae un nuevo minilote. Medimos la perplejidad de validación en ventanas consecutivas sin solapamiento sobre los $1.1 \times 10^6$ bytes de la partición de validación.

<!--en:85b3351e-->
Al crear una instancia con `WikiText103(batch_size=64, num_steps=64)`, descargamos los fragmentos de entrenamiento y validación. A continuación, decodificamos los primeros $300$ bytes del corpus:

<!--en:82de5a9a-->
### Arquitectura y grupos de parámetros

<!--en:0e93031e-->
`TinyLM` es un Transformer de solo decodificador con dos bloques (véase el :numref:`chap_transformers`). La anchura de los embeddings es $d_{\text{model}} = 128$. Cada bloque tiene $2$ cabezas de atención causal y un perceptrón multicapa (en inglés, multilayer perceptron, MLP) de dos capas con activación GELU y una capa oculta de anchura $4 d_{\text{model}} = 512$. Antes de cada subcapa se aplica LayerNorm (véase la :numref:`subsec_layer-normalization-in-bn`). La conexión residual suma la salida de cada subcapa a la entrada sin normalizar. Tras el último bloque se aplica una LayerNorm final. Un cabezal de salida lineal proyecta el resultado a $256$ logits, uno por cada valor posible del byte. Inicializamos las filas de las tablas de embeddings con muestras de $\mathcal{N}(0, 1)$. Para todos los pesos y sesgos de las capas lineales, extraemos valores de la distribución uniforme en $[-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}}]$.

<!--en:1577e145-->
Desde el punto de vista del optimizador, los $470{,}784$ parámetros de `TinyLM` se dividen en tres grupos según su estructura. En secciones posteriores daremos un tratamiento distinto a cada grupo, por ejemplo, al aplicar el decaimiento desacoplado de pesos (en inglés, decoupled weight decay) en la :numref:`sec_adamw` y la ortogonalización de matrices en la :numref:`sec_muon`:

<!--en:aea00d9d-->
* **Embeddings ($9\%$):** Tablas de consulta (`token_emb`, `pos_emb`). El gradiente de la tabla de tokens es disperso por filas si el minilote solo contiene parte del vocabulario. Cada aparición de un token aporta una contribución al gradiente de su fila.

<!--en:f8920a74-->
* **Matrices de pesos ($90\%$):** Matrices de proyección densas de dos dimensiones (`qkv`, `proj`, las dos capas del MLP de cada bloque y `head`).

<!--en:ab5bee45-->
* **Vectores 1D ($<1\%$):** Sesgos de las capas lineales y vectores de escala y desplazamiento de LayerNorm.

<!--en:db57fa92-->
## El clasificador de imágenes FashionCNN

<!--en:7a6b8dd0-->
El orden de los optimizadores según su rendimiento cambia considerablemente al pasar de los Transformers a las redes convolucionales. Por eso, en el segundo benchmark usamos `FashionCNN`, un clasificador de imágenes de $28 \times 28$ de Fashion-MNIST (véase la :numref:`sec_fashion_mnist`). Cada una de las dos etapas aplica una convolución de $3 \times 3$, una activación ReLU y max pooling de $2 \times 2$. Estas etapas, con $32$ y $64$ canales respectivamente, reducen la resolución espacial y producen un tensor de $64 \times 7 \times 7$. A continuación se aplican dos capas lineales ($3{,}136 \to 128 \to 10$). Todas las capas usan una inicialización uniforme con límites $\pm 1/\sqrt{\text{fan-in}}$. En total, el modelo tiene $421{,}642$ parámetros.

<!--en:3108b759-->
Comprobamos con `d2l.num_params` que `FashionCNN` tiene $421{,}642$ parámetros entrenables:

<!--en:a1705428-->
Si fijamos el tamaño del lote (en inglés, batch size) en $256$, una ejecución de $2{,}000$ pasos equivale a $\sim 8.5$ pasadas por las $60{,}000$ imágenes de entrenamiento de Fashion-MNIST. Por eso, además de la pérdida de entrenamiento, presentamos la exactitud en el conjunto de prueba reservado, que calculamos con `evaluate_accuracy`:

<!--en:b1886d7f-->
## Sistema de entrenamiento y funciones auxiliares de evaluación

<!--en:022079bf-->
Ambos modelos transforman cada minilote en logits. Durante el entrenamiento minimizamos la media de la pérdida de entropía cruzada con un presupuesto fijo de pasos. La :numref:`tab_test-models-helpers` resume el bucle de entrenamiento y las funciones de evaluación que se guardan en `d2l`.

<!--en:0088b011-->
:Funciones de entrenamiento y evaluación comunes a ambos modelos, guardadas en `d2l`.

<!--en:ef8bc5c6-->
| Función | Propósito |

<!--en:5b24ab20-->
| `train_steps` | Entrenamiento durante `num_steps` pasos (o hasta que se cumpla `stop(step)`) y devolución de la pérdida de entropía cruzada de cada paso |

<!--en:0ef63dc5-->
| `lm_perplexity` | Cálculo de la perplejidad por token $\exp(\text{mean cross-entropy})$ en los lotes de un iterador (véase la :numref:`sec_language-model`) |

<!--en:6b82c432-->
| `evaluate_accuracy` | Cálculo de la exactitud de clasificación en los lotes de un iterador |

<!--en:bee000c7-->
| `final_loss` | Media de las pérdidas de los últimos $k=100$ pasos (`inf` si el entrenamiento diverge) |

<!--en:45cbf257-->
| `smooth` | Media de cada bloque consecutivo de $k=25$ pérdidas para trazar la curva |

<!--en:ac7179ca-->
| `steps_to_reach` | Primer paso en que la pérdida suavizada en bloques de $25$ pasos es menor o igual que `target` (`None` si nunca se cumple la condición) |

<!--en:f3b83a5f-->
| `lr_sweep` | Entrenamiento con cada tasa de aprendizaje de una lista a partir de los mismos pesos iniciales, con las curvas de pérdida y las puntuaciones de evaluación como valores devueltos |

<!--en:13fddbea-->
Primero implementamos `train_steps`, que minimiza la entropía cruzada media durante `num_steps` minilotes sin tener en cuenta la etiqueta de relleno (en inglés, padding) `-100`. El entrenamiento termina antes si se cumple el predicado opcional `stop(step)`:

<!--en:040ec40d-->
A continuación, `lm_perplexity` evalúa un modelo de lenguaje en modo de inferencia sobre los minilotes de un iterador y devuelve la perplejidad por token, $\exp(\text{mean cross-entropy})$:

<!--en:e22848ec-->
Para resumir y representar la pérdida por paso en presencia de ruido, `final_loss` promedia las pérdidas de los últimos $k = 100$ pasos y `smooth` calcula las medias de bloques de $25$ pasos. La función `steps_to_reach` identifica el primer paso en que la pérdida suavizada es menor o igual que el umbral `target`:

<!--en:c563d9f3-->
Por último, `lr_sweep` entrena un modelo nuevo a partir de la misma semilla aleatoria `seed` para cada tasa de aprendizaje de `lrs`. Si se solicita una evaluación, ejecuta `evaluate(model)` cada `every` pasos:

<!--en:9c701936-->
## Ejecuciones de referencia del SGD con minilotes y protocolo experimental

<!--en:259b797c-->
Establecemos ahora los resultados de referencia con SGD con minilotes a una tasa de aprendizaje constante ($2{,}000$ pasos, sin momentum ni decaimiento de pesos). Antes del entrenamiento, la pérdida de `TinyLM` supera ligeramente la entropía cruzada de la distribución uniforme, de $\ln 256 \approx 5.55$ nats por byte. La varianza inicial de los logits eleva la pérdida a $\sim 5.71$ nats por byte (ejercicio :exref:`ex_test-models-initial-loss`). En WikiText-103 contamos con otros dos valores de referencia de la pérdida. Una tabla de unigramas basada en la frecuencia de cada byte alcanza $\sim 3.2$ nats por byte. Una tabla de bigramas basada en recuentos de pares de bytes consecutivos alcanza $\sim 2.5$ nats por byte (ejercicio :exref:`ex_test-models-landmarks`). La :numref:`fig_opt_loss_landmarks` sitúa estos valores en una escala común que sirve para interpretar todas las pérdidas de este capítulo.

<!--en:78c7f4d1-->
![Valores de referencia de la pérdida para el modelado del lenguaje por bytes en WikiText-103. En gris, `TinyLM` sin entrenar y la predicción uniforme. En azul, las tablas de unigramas y bigramas de bytes. En naranja, las pérdidas de `TinyLM` tras $2{,}000$ pasos de SGD, medida a continuación, y al final de las ejecuciones con los mejores resultados tras el ajuste que se describe más adelante en el capítulo.](../img/mdl-opt-loss-landmarks.svg)

<!--en:494e346f-->
Primero definimos las funciones de creación del modelo y del optimizador SGD básico, `make_lm` y `sgd`, junto con `new_seed`, que genera una semilla aleatoria:

<!--en:8eabc941-->
Ejecutamos `lr_sweep` con `TinyLM` para $\eta \in \{0.1, 0.5, 2.5\}$ y representamos la pérdida de cada paso junto con el nivel de referencia de la predicción uniforme, $\ln 256$. Así se distinguen tres regímenes característicos de la tasa de aprendizaje:

<!--en:6d311fc4-->
* **Demasiado alta ($\eta = 2.5$):** La tasa supera el umbral de estabilidad local $2/L$ después del primer paso y la pérdida diverge a `inf` en los primeros diez pasos.

<!--en:181111b7-->
* **Demasiado baja ($\eta = 0.1$):** La pérdida desciende de forma suave pero lenta y apenas llega a $\sim 2.5$ nats/byte (el nivel de los bigramas) en el paso $2{,}000$.

<!--en:82af186b-->
* **Bien ajustada ($\eta = 0.5$):** La pérdida presenta picos breves al principio, cuando la red atraviesa regiones de alta curvatura. Después vuelve a descender hasta unos $2.1$ nats/byte.

<!--en:36867443-->
En `FashionCNN`, el SGD básico con $\eta = 0.3$ alcanza una pérdida de entrenamiento de $\sim 0.22$ y una exactitud de $\sim 90\%$ en el conjunto de prueba reservado:

<!--en:1853090e-->
### Protocolo de comparación y umbrales de significación

<!--en:6343c31a-->
Para comparar dos optimizadores de forma equitativa, seguimos la recomendación del Deep Learning Tuning Playbook :cite:`Godbole.Dahl.Gilmer.ea.2023` y tratamos la tasa de aprendizaje $\eta$ como un **hiperparámetro auxiliar** (en inglés, nuisance hyperparameter). Para cada optimizador hacemos un barrido independiente con `lr_sweep` en una cuadrícula de tasas equiespaciadas en escala logarítmica. En todos los ensayos partimos de los mismos pesos iniciales. Así evitamos comparar los optimizadores a una tasa común elegida arbitrariamente :cite:`Schmidt.Schneider.Hennig.2021`. Para cada optimizador registramos la pérdida mínima y el **intervalo de tasas de aprendizaje utilizables**. El intervalo abarca las tasas probadas cuya pérdida final queda como máximo $0.15$ nats por encima del mínimo.

<!--en:30e270a5-->
Con $5$ semillas aleatorias independientes y una tasa de aprendizaje bien ajustada, comparamos la pérdida media de entrenamiento de los últimos $100$ pasos (`final_loss`) y la pérdida de validación de `TinyLM`. Para ambas, la diferencia entre el máximo y el mínimo es de $\sim 0.01\text{--}0.015$ nats. En `FashionCNN`, la variación es de $\sim 0.02$ en la pérdida de entrenamiento y de $\sim 1\%$ en la exactitud de prueba. Como margen conservador, tomamos $3\times$ la amplitud observada. Cuando comparamos una sola ejecución por configuración, consideramos que la diferencia es estadísticamente significativa solo si supera **$0.05$ nats** en `TinyLM` o **$0.06$ en la pérdida de entrenamiento ($3\%$ en la exactitud de prueba)** en `FashionCNN`. Consideramos que las diferencias menores son empates, salvo que se confirmen con varias semillas.

<!--en:30ac03ff-->
## Resumen

<!--en:470421c0-->
En las comparaciones empíricas usamos dos benchmarks complementarios con redes neuronales. `TinyLM` tiene $470{,}784$ parámetros ($90\%$ en matrices de proyección 2D, $9\%$ en embeddings y $<1\%$ en vectores 1D). Lo entrenamos en una sola pasada con un flujo de ventanas aleatorias de $64$ bytes de WikiText-103. Así, durante una ejecución de $2{,}000$ pasos, el modelo evalúa texto nuevo en cada paso. `FashionCNN` tiene $421{,}642$ parámetros. Lo entrenamos durante $\sim 8.5$ épocas con minilotes de $256$ imágenes de Fashion-MNIST. Medimos tanto la pérdida de entrenamiento como la exactitud en el conjunto de prueba reservado. Antes de entrenar `TinyLM`, calculamos en forma cerrada las entropías por byte de la predicción uniforme y de los modelos de unigramas y bigramas. Estos valores sirven de referencia para la escala de la pérdida. Para distinguir las mejoras debidas al algoritmo de los efectos de los hiperparámetros y las semillas, en cada comparación hacemos un barrido de valores de la tasa de aprendizaje $\eta$ por separado para cada optimizador. Partimos siempre de los mismos pesos iniciales. Presentamos tanto la pérdida óptima como el intervalo de tasas de aprendizaje utilizables. Para interpretar las diferencias, usamos un umbral de significación obtenido con varias semillas, de $0.05$ nats en `TinyLM` ($0.06$ en la pérdida o $3\%$ en la exactitud en `FashionCNN`).

<!--en:2294243a-->
## Ejercicios

<!--en:2ba63d7a-->
1. **Pérdida inicial antes del entrenamiento.**
   :exlabel:`ex_test-models-initial-loss`
    1. Suponga que los logits $z_1, \ldots, z_V$ son independientes e idénticamente distribuidos según $\mathcal{N}(0, s^2)$ y que son independientes del valor objetivo. Use $\sum_{i=1}^V e^{z_i} \approx V \mathbb{E}[e^{z_i}] = V e^{s^2/2}$ para demostrar que la entropía cruzada inicial esperada es aproximadamente $\ln V + s^2 / 2$.
    1. Suponga que las salidas de LayerNorm tienen media $0$ y varianza $1$ y que los pesos y sesgos del cabezal de salida se extraen de $\mathcal{U}(-1/\sqrt{128}, 1/\sqrt{128})$. Demuestre que $s^2 = 129/384 \approx 1/3$ y que la entropía cruzada inicial esperada es de $\ln 256 + 1/6 \approx 5.71$ nats. Este valor concuerda con la pérdida del paso $1$ de `TinyLM`. ¿Cuál es la pérdida inicial si los pesos y el sesgo del cabezal se inicializan en cero?

<!--en:b5b43baf-->
1. [code] **Diagnóstico de las curvas de pérdida de `FashionCNN`.** Entrene `FashionCNN` con SGD básico para cada tasa de aprendizaje $\eta \in \{0.003, 0.03, 0.3, 1.0\}$. Represente la pérdida de cada paso con el eje de pasos en escala logarítmica e incluya como nivel de referencia la pérdida de la predicción uniforme, $\ln 10 \approx 2.3026$. Para explicar por qué se desvanecen los gradientes en la ejecución que se estanca cerca de $\ln 10$, examine la fracción de activaciones nulas de ReLU en un minilote.
   :exlabel:`ex_test-models-diagnosis`

<!--en:055aec60-->
1. [code] **El umbral de divergencia en `TinyLM`.** Haga un barrido de valores de la tasa de aprendizaje con SGD básico en `TinyLM`. Pruebe los valores $\eta \in \{0.7, 1.0, 1.4, 2.0\}$ con $5$ semillas (`lr_sweep(..., verbose=False)`). Registre la proporción de ejecuciones que terminan sin divergir y la menor pérdida entre ellas. Para cada ejecución divergente, registre el paso en que falla.
   :exlabel:`ex_test-models-edge`

<!--en:f4f8c6ab-->
1. [code] **Dispersión entre semillas y error estándar.** ● Use $20$ semillas para entrenar `TinyLM` con AdamW (véase la :numref:`sec_adam`) a una tasa de aprendizaje $\eta = 3 \times 10^{-3}$ (`weight_decay=0`). Compare la desviación estándar muestral $\sigma$ de `final_loss` con el estimador de la desviación estándar $\text{range}/3.7$, que usa la diferencia entre el máximo y el mínimo bajo el supuesto de normalidad. Calcule cuántas semillas $k$ se necesitan para detectar una diferencia de $0.005$ nats con un umbral de dos errores estándar (el error estándar de la diferencia es $\sigma\sqrt{2/k}$).
   :exlabel:`ex_test-models-range`

<!--en:1ba2a463-->
1. [code] **Pérdida de entrenamiento frente a pérdida de validación y sobreajuste en corpus pequeños.**
   :exlabel:`ex_test-models-held-out`
    1. Explique por qué `final_loss`, la pérdida media de los últimos $100$ pasos de entrenamiento, supera ligeramente (en $0.02\text{--}0.03$ nats) la pérdida de validación de `TinyLM` después del paso $2000$. Para comprobarlo, evalúe el checkpoint final en ventanas reservadas del corpus de entrenamiento.
    1. Limite el corpus a $100{,}000$ bytes con `WikiText103(batch_size=64, num_steps=64, num_train=100000)` ($\sim 80$ épocas en $2{,}000$ pasos) y represente en una misma gráfica la pérdida de entrenamiento y la de validación cada $250$ pasos (`every=250`).

<!--en:e0b83862-->
1. [code] **Valores de referencia de la pérdida con $n$-gramas basados en recuentos.** Calcule la entropía empírica de los unigramas de bytes ($\sim 3.2$ nats) y las entropías cruzadas de los bigramas ($\sim 2.5$ nats) y los trigramas. Para los bigramas y trigramas, aplique suavizado por adición de uno. Obtenga los recuentos a partir de los primeros $10^7$ bytes de entrenamiento de `WikiText103` y evalúe los modelos en la partición de validación. Compare los resultados con las pérdidas que alcanza `TinyLM` tras $2{,}000$ pasos con SGD (unos $2.1$ nats) y con AdamW ($1.59$ nats, véase la :numref:`sec_adam`).
   :exlabel:`ex_test-models-landmarks`

<!--en:700b0975-->
[Discusiones](https://d2l.discourse.group/t/36884)

<!--en:220a2215-->
Dos modelos de prueba: TinyLM y FashionCNN<br>**Transformer por bytes · clasificador convolucional · valores de referencia de la pérdida basados en recuentos · protocolo de barrido de tasas de aprendizaje · umbrales de significación a partir de varias semillas**

<!--en:c4792d67-->
::: {.slide title="De las funciones cuadráticas con solución analítica a los benchmarks con redes neuronales"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:f31c97d2-->
- **Por qué no bastan las funciones cuadráticas:** La agudeza $\lambda_{\max}(\mathbf{x}_t)$ cambia durante el entrenamiento. Las magnitudes de los gradientes pueden diferir por un factor de $40\times$ entre capas y los resultados varían con la semilla aleatoria.

<!--en:3c69060d-->
- **Tres elementos del experimento:**
  1. **Dos modelos complementarios:** `TinyLM` (Transformer por bytes de una sola pasada) y `FashionCNN` (CNN para imágenes que se entrena durante varias épocas).
  2. **Valores de referencia de la pérdida antes del entrenamiento:** Entropías de bytes en forma cerrada para la distribución uniforme y los modelos de unigramas y bigramas.
  3. **Protocolo de ajuste equitativo:** Barrido independiente de tasas de aprendizaje para cada método, con la misma semilla inicial. Los umbrales de significación se fijan en $3\times$ la variación entre semillas.

<!--en:dc37875f-->
::: {.slide title="Benchmark 1: TinyLM en una sola pasada por los bytes de WikiText-103"}

<!--en:a94e4287-->
[Benchmark de modelado del lenguaje]{.kicker}

<!--en:758186fe-->
- **Predicción autorregresiva de bytes ($V = 256$):** El modelo predice el siguiente byte UTF-8 a partir de una ventana de contexto de $64$ bytes consecutivos.

<!--en:1228b174-->
- **Procesamiento en flujo de una sola pasada:**
  - Corpus: primer fragmento de WikiText-103 ($\sim 2.7 \times 10^8$ bytes de artículos de Wikipedia en UTF-8)
  - Minilote: $b = 64$ ventanas de $64$ bytes ($4{,}096$ bytes objetivo por paso) con posiciones iniciales elegidas al azar en el flujo de bytes
  - Una ejecución de $2{,}000$ pasos procesa $8.2 \times 10^6$ bytes (un volumen equivalente al $\sim 3\%$ del corpus). En cada paso se vuelve a muestrear el texto para limitar la repetición de ejemplos y la memorización.

<!--en:6785d680-->
::: {.slide title="Arquitectura interna de TinyLM: un Transformer de solo decodificador"}

<!--en:e2318e9f-->
[Estructura del Transformer]{.kicker}

<!--en:12d364fc-->
- **Embeddings:** $\mathbf{H}_0 = \mathbf{E}_{\text{tok}}(\mathbf{X}) + \mathbf{E}_{\text{pos}}(0..63) \in \mathbb{R}^{B \times 64 \times 128}$. Los embeddings de token y de posición se inicializan a partir de $\mathcal{N}(\mathbf{0}, \mathbf{I})$.

<!--en:12fc287a-->
- **Dos bloques residuales con normalización previa ($d_{\text{model}} = 128, 2\text{ heads}$):**
  $$\mathbf{H} \leftarrow \mathbf{H} + \text{CausalMHA}(\text{LN}_1(\mathbf{H}))$$
  $$\mathbf{H} \leftarrow \mathbf{H} + \text{MLP}_{\text{GELU}}(\text{LN}_2(\mathbf{H}))$$

<!--en:ba0680d6-->
- **Cabezal de salida:** $\text{Linear}_{128 \to 256}(\text{LN}(\mathbf{H}))$, con pesos y sesgos inicializados a partir de $\mathcal{U}(-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}})$.

<!--en:b988fbac-->
::: {.slide title="Recuento de parámetros de TinyLM: tres grupos estructurales"}

<!--en:02b290ea-->
[Distribución de los parámetros]{.kicker}

<!--en:ee465477-->
Para el optimizador, los parámetros de `TinyLM` ($470{,}784$ en total) se dividen en tres grupos según su estructura:

<!--en:162a45a9-->
- **1. Matrices densas de pesos 2D ($425{,}984$ parámetros, $90.5\%$):** Cuatro matrices por bloque (`qkv` $128 \to 384$, `proj` $128 \to 128$, `mlp` $128 \to 512 \to 128$), más la del cabezal de salida `head` ($128 \to 256$). AdamW aplica decaimiento de pesos a estas matrices (§{sec_adam}). Muon ortogonaliza las actualizaciones de las matrices internas (§{sec_muon}).

<!--en:c23d8e09-->
- **2. Tablas de consulta de embeddings ($40{,}960$ parámetros, $8.7\%$):** `token_emb` ($256 \times 128$) y `pos_emb` ($64 \times 128$). El gradiente de la tabla de tokens es disperso por filas si el minilote solo contiene parte del vocabulario. Cada aparición de un byte aporta una contribución al gradiente de su fila.

<!--en:841fe259-->
- **3. Vectores 1D ($3{,}840$ parámetros, $0.8\%$):** Sesgos de las capas lineales y parámetros de escala y desplazamiento de LayerNorm.

<!--en:7629fbcb-->
::: {.slide title="Recuento de parámetros de TinyLM: tres grupos estructurales (cont.)" layout="tall-output"}

<!--en:02b290ea-2-->
[Distribución de los parámetros]{.kicker}

<!--en:a3cf562e-->
El recuento muestra la forma y el tamaño de cada tensor de parámetros y, al final, el total de cada uno de los tres grupos:

<!--en:7ae2af0e-->
::: {.slide title="Benchmark 2: FashionCNN con imágenes de Fashion-MNIST"}

<!--en:8958999d-->
[Clasificador convolucional]{.kicker}

<!--en:beb410b2-->
- **¿Por qué una segunda arquitectura?** Las grandes diferencias de rendimiento entre optimizadores que se observan en los Transformers suelen reducirse en las redes convolucionales.

<!--en:d5aa8d00-->
- **Arquitectura ($421{,}642$ parámetros):**
  - `conv1` ($1 \to 32$, convolución de $3 \times 3$, ReLU, max pooling de $2 \times 2$ $\to 32 \times 14 \times 14$): $320$ parámetros.
  - `conv2` ($32 \to 64$, convolución de $3 \times 3$, ReLU, max pooling de $2 \times 2$ $\to 64 \times 7 \times 7$): $18{,}496$ parámetros.
  - `fc1` ($3{,}136 \to 128$, ReLU): $401{,}536$ parámetros (**$95\%$ del total**).
  - `fc2` ($128 \to 10$ logits): $1{,}290$ parámetros.

<!--en:7dad6f1f-->
::: {.slide title="Comparación de los dos benchmarks con redes neuronales"}

<!--en:fdeedfc1-->
[Regímenes complementarios]{.kicker}

<!--en:1d5a9879-->
- **Exposición a los datos en una sola pasada o en varias épocas ($2{,}000$ pasos):**
  - `TinyLM` procesa el equivalente a $0.03$ épocas ($3\%$ de $270\text{M}$ bytes). Se muestrean ventanas en cada paso para limitar la repetición de ejemplos y la memorización.
  - `FashionCNN` procesa el equivalente a $8.5$ épocas ($512\text{K}$ evaluaciones sobre $60\text{K}$ imágenes). Para detectar el sobreajuste, se mide la exactitud en el conjunto de prueba reservado.

<!--en:c1da6721-->
- **Geometrías complementarias de los parámetros:**
  - `TinyLM` distribuye el $90.5\%$ de sus parámetros entre $9$ matrices del Transformer y cuenta además con embeddings. Los gradientes de los embeddings de tokens son dispersos por filas cuando solo aparece una parte del vocabulario. `FashionCNN` concentra el $95\%$ de sus parámetros en `fc1`.

<!--en:69e4e941-->
::: {.slide title="Sistema de entrenamiento y funciones de evaluación compartidos"}

<!--en:f3b6b203-->
[Infraestructura experimental]{.kicker}

<!--en:4713b686-->
- **Barrido de valores y bucle de entrenamiento controlados (`lr_sweep`, `train_steps`):** Se recorre una cuadrícula de valores de $\eta$ equiespaciados en escala logarítmica. Para cada valor se parte de la misma inicialización aleatoria y se procesan $T = 2{,}000$ minilotes.

<!--en:366e23cb-->
- **Métricas de la trayectoria suavizada (`final_loss`, `steps_to_reach`):** Se promedian las pérdidas de los últimos $k = 100$ pasos y se identifica el primer bloque de $25$ pasos cuya pérdida media es menor o igual que el umbral.

<!--en:2f8bb849-->
- **Evaluación con datos reservados (`lm_perplexity`, `evaluate_accuracy`):** En modo de evaluación, se calcula la perplejidad sobre $1.1\text{M}$ bytes de validación o la exactitud sobre $10{,}000$ imágenes de prueba.

<!--en:04419847-->
::: {.slide title="Valores de referencia de la teoría de la información antes del entrenamiento"}

<!--en:897bf9d4-->
[Calibración de la escala de pérdida]{.kicker}

<!--en:2a46ed1d-->
- **Paso 1, antes del entrenamiento ($\approx 5.71$ nats):** Los logits aleatorios del cabezal $z_i \sim \mathcal{N}(0, s^2)$ tienen varianza $s^2 \approx 1/3$. Esta varianza eleva la pérdida en $s^2/2 \approx 0.17$ nats respecto a la predicción uniforme.

<!--en:18a5a3ee-->
- **Predicción aleatoria uniforme ($5.55$ nats):** $\ln 256$ ($\ln 10 \approx 2.30$ en `FashionCNN`).

<!--en:5e0ace5b-->
- **Frecuencia de bytes en el modelo de unigramas ($\approx 3.18$ nats):** Recuentos marginales de bytes UTF-8 sin contexto.

<!--en:99b50ddd-->
- **Tabla de bigramas ($\approx 2.50$ nats):** Usa la probabilidad condicional $p(b_t \mid b_{t-1})$. Una pérdida inferior a $2.50$ nats indica que el modelo aprende a usar un contexto de varios bytes.

<!--en:36fd5241-->
::: {.slide title="SGD con minilotes en TinyLM: resultados de referencia con tres tasas de aprendizaje"}

<!--en:72836ade-->
[Tres regímenes característicos]{.kicker}

<!--en:d89bfaad-->
- El barrido de tasas del SGD básico con minilotes (sin momentum ni decaimiento de pesos, $2{,}000$ pasos) para $\eta \in \{0.1, 0.5, 2.5\}$ parte de pesos iniciales idénticos y revela tres trayectorias de la pérdida:
  - **$\eta = 0.1$ (azul):** El descenso es suave y monótono. La pérdida final de **unos $2.5$ nats** apenas alcanza el nivel de la tabla de bigramas ($2.5$).
  - **$\eta = 0.5$ (naranja):** La pérdida sube $>1$ nat en los primeros $30$ pasos y luego vuelve a bajar hasta **unos $2.1$ nats**.
  - **$\eta = 2.5$ (verde):** La pérdida baja en el paso 1, se dispara por encima de $6$ nats en el paso 2 y diverge a **`inf`** en los primeros $10$ pasos.

<!--en:03a3bafa-->
::: {.slide title="Diagnóstico de problemas con la tasa de aprendizaje a partir de las curvas de pérdida"}

<!--en:b6ed3036-->
[Lectura de los registros de entrenamiento]{.kicker}

<!--en:f7919ea4-->
- **$\eta = 0.1$ (presupuesto de recorrido insuficiente):** La pérdida desciende suavemente y sigue bajando en el paso $2{,}000$. El presupuesto de recorrido acumulado $B_T = \eta T = 200$ es insuficiente $\to$ **aumentar $\eta$**.

<!--en:4e0effa8-->
- **$\eta = 0.5$ (cerca del límite de estabilidad $2/L$ que fija la agudeza inicial):** La pérdida sube $>1$ nat en los pasos $1\text{--}30$ y luego baja con rapidez hasta unos $2.1$ nats $\to$ **añadir calentamiento (§{sec_scheduler}) o recorte de gradientes (§{sec_practice})**.

<!--en:4dfe1837-->
- **$\eta = 2.5$ (supera $2/\lambda_{\max}$):** El paso 1 es demasiado largo y lleva a una cuenca de mayor pendiente. La pérdida diverge a `inf` $\to$ **reducir $\eta$**.

<!--en:9f254e8b-->
::: {.slide title="SGD con minilotes en FashionCNN: resultados de referencia"}

<!--en:97e37b0e-->
[Resultados de referencia para la clasificación]{.kicker}

<!--en:c1318232-->
- Para obtener los resultados de referencia en clasificación de imágenes, se ejecuta el mismo bucle de $2{,}000$ pasos de `train_steps` en `FashionCNN` ($b = 256$ imágenes) con SGD básico y $\eta = 0.3$:
  - **Pérdida final de entrenamiento:** $\approx 0.22\text{--}0.23$ nats (por debajo de la pérdida uniforme $\ln 10 \approx 2.30$).
  - **Exactitud en el conjunto de prueba reservado:** $\approx 89.5\%\text{--}90.5\%$.

<!--en:4db63b4c-->
- Los resultados de **`TinyLM` (unos $2.1$ nats con SGD básico)** y **`FashionCNN` (pérdida de $0.22$ y exactitud de prueba del $90\%$)** sirven de referencia desde §{sec_momentum} hasta §{sec_practice}.

<!--en:9ff6b5fc-->
::: {.slide title="Comparación equitativa de optimizadores: protocolo de ajuste del hiperparámetro auxiliar"}

<!--en:0663da23-->
[Diseño experimental]{.kicker}

<!--en:48de5ec1-->
- **Por qué falla la comparación con $\eta$ fija:** El SGD básico multiplica los gradientes sin normalizar por la tasa de aprendizaje ($\eta^\star \approx 0.5$), mientras que AdamW normaliza la longitud de los pasos ($\eta^\star \approx 3 \times 10^{-3}$).

<!--en:4f06b001-->
- **Ajuste del hiperparámetro auxiliar (Godbole et al., 2023):** Hacer un barrido de valores de $\eta$ por separado para cada optimizador, con una cuadrícula de valores equiespaciados en escala logarítmica y los mismos pesos iniciales.

<!--en:00643857-->
- **Presentar el mejor resultado y la amplitud del intervalo:** Obtener la puntuación en $\eta^\star$ *y* el intervalo de tasas de aprendizaje utilizables. El intervalo abarca las tasas cuya pérdida final queda dentro del margen de $+0.15$ nats respecto a la pérdida en $\eta^\star$.

<!--en:344a5c0f-->
::: {.slide title="Rendimiento óptimo e intervalo de tasas de aprendizaje utilizables"}

<!--en:83d1b931-->
[Robustez frente a puntuación óptima]{.kicker}

<!--en:b9a56cf1-->
Al evaluar con `lr_sweep` un barrido de tasas de aprendizaje en una cuadrícula con espaciado logarítmico (p. ej., con un factor de $\sim 3\times$ entre valores sucesivos), se obtienen dos métricas para cada optimizador:

<!--en:665eaf1a-->
- **1. Puntuación con la mejor tasa probada $\eta^\star$:** El menor valor de `final_loss` (o de la pérdida de validación) entre las tasas probadas con los mismos pesos iniciales.

<!--en:c28894b8-->
- **2. Intervalo de tasas de aprendizaje utilizables:** Abarca las tasas probadas cuya pérdida final queda a lo sumo **$+0.15$ nats** por encima del mínimo ($>10\times$ la dispersión entre semillas).
  - *Ejemplo con `TinyLM`:* Con SGD básico y tasas de $\{0.1, 0.5, 2.5\}$, solo una tasa cumple el criterio ($\eta = 0.5$, con unos $2.1$ nats). Con $\eta = 0.1$ la pérdida es unos $0.35$ nats mayor y con $\eta = 2.5$ diverge a `inf`.
  - Como se verá en §{sec_adam}–§{sec_muon}, los optimizadores adaptativos y los que ortogonalizan las actualizaciones amplían este intervalo hasta abarcar un orden de magnitud (de $10^{-3}$ a $10^{-2}$ o a $3 \times 10^{-2}$).

<!--en:afa251ce-->
::: {.slide title="Dispersión entre semillas y umbral de significación de 3× esa dispersión"}

<!--en:cc684e1e-->
[Rigor estadístico]{.kicker}

<!--en:bce57f3d-->
- **Variación entre ejecuciones con distintas semillas:** Al variar los pesos iniciales y los minilotes muestreados con 5 semillas, la diferencia entre el máximo y el mínimo es de $0.010\text{--}0.015$ nats en `TinyLM` y de $0.8\%\text{--}1.0\%$ en la exactitud de `FashionCNN`.

<!--en:c6f0da15-->
- **Umbral de decisión para una ejecución por configuración ($3\times$ la amplitud entre semillas):**
  - **`TinyLM`:** Exigir una reducción de **$\ge 0.05$ nats/byte** en la pérdida.
  - **`FashionCNN`:** Exigir una reducción **$\ge 0.06$ en la pérdida** o un aumento **$\ge 3.0\%$ en la exactitud**.

<!--en:557db4b6-->
- Las diferencias menores se consideran **empates estadísticos** cuando se compara una ejecución por configuración, salvo que se confirmen al promediar los resultados de varias semillas.

<!--en:07bfd2db-->
::: {.slide title="Repaso de conceptos: valores de referencia de la pérdida, diagnóstico de curvas y semillas"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:8a74d102-->
Aplicar el protocolo experimental de esta sección para responder a tres preguntas concretas:

<!--en:be732bd0-->
1. **Cabezal inicializado en cero:** En el ejercicio 1, los pesos aleatorios predeterminados del cabezal de `TinyLM` dan una varianza de los logits de $s^2 \approx 1/3$. Sin entrenar, el modelo parte de una pérdida de $\ln 256 + s^2/2 \approx 5.71$ nats. ¿Cuál es la pérdida en el paso 1 si todos los pesos y sesgos del cabezal de salida se inicializan exactamente en cero?

<!--en:88ea756d-->
2. **¿Hay un ganador o un empate estadístico?** En una sola ejecución de $2{,}000$ pasos por optimizador, ambos parten de los mismos pesos iniciales. El optimizador A termina con una pérdida de $1.57$ nats en `TinyLM` y una exactitud del $90.4\%$ en `FashionCNN`. El optimizador B termina con $1.59$ nats y una exactitud del $89.6\%$. ¿Qué optimizador gana?

<!--en:525fd026-->
3. **Pérdida de entrenamiento y pérdida de validación en `TinyLM`:** ¿Por qué la pérdida de validación de `TinyLM` después del paso $2{,}000$ suele ser $0.02\text{--}0.03$ nats *menor* que `final_loss`?

<!--en:6fe2cdb5-->
::: {.slide title="Repaso de conceptos: valores de referencia de la pérdida, diagnóstico de curvas y semillas (respuestas)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:055c1cea-->
1. Si los pesos y los sesgos del cabezal valen cero, todos los logits valen cero ($\mathbf{z} = \mathbf{0}$). La distribución es exactamente uniforme, con $p_i = 1/256$, y la pérdida inicial es de **$\ln 256 \approx 5.545$ nats** ($0.17$ nats menos que en el paso 1 con la inicialización predeterminada).

<!--en:4bb73f1f-->
2. **Hay empate en ambos modelos.** En `TinyLM`, la diferencia es de $|1.57 - 1.59| = 0.02 < 0.05$ nats. En `FashionCNN`, es de $|90.4\% - 89.6\%| = 0.8\% < 3.0\%$. Para determinar si una diferencia de $0.02$ nats es significativa, hay que promediar los resultados de varias semillas.

<!--en:dab91ca2-->
3. `TinyLM` recibe un nuevo muestreo de texto en cada paso, lo que ayuda a limitar el sobreajuste. El modelo sigue mejorando entre los pasos $1{,}900$ y $2{,}000$. `final_loss` promedia las pérdidas de los pasos $1{,}901\text{--}2{,}000$, mientras que la pérdida de validación se calcula con los pesos finales del paso $2{,}000$.

<!--en:92bbb21b-->
::: {.slide title="Resumen: modelos de prueba, valores de referencia de la pérdida y protocolo de ajuste"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:346214f9-->
| Componente | Especificación | Cifras clave | Función didáctica |

<!--en:744a2a8b-->
| **`TinyLM` en WikiText-103** | Transformer de 2 bloques, $d=128$, $2$ cabezas de atención, lotes de $64 \times 64$ bytes | $470{,}784$ parámetros ($90\%$ en matrices, $9\%$ en embeddings y $1\%$ en vectores). Volumen equivalente al $3\%$ del corpus en $2{,}000$ pasos | Benchmark de preentrenamiento en una sola pasada con muestreo de ventanas para limitar la memorización |

<!--en:1a782340-->
| **`FashionCNN` en Fashion-MNIST** | 2 etapas de convolución, ReLU y max pooling + 2 capas totalmente conectadas, con $b = 256$ imágenes por minilote | $421{,}642$ parámetros ($95\%$ en `fc1`) y $8.5$ épocas en $2{,}000$ pasos | Benchmark de clasificación con varias épocas y medición de la exactitud en el conjunto de prueba reservado |

<!--en:54410060-->
| **Valores de referencia de la pérdida antes del entrenamiento** | Predictores de bytes en forma cerrada o basados en recuentos | Sin entrenar $5.71 \to$ uniforme $5.55 \to$ unigramas $3.2 \to$ bigramas $2.5$ nats | Permiten interpretar una pérdida en nats por byte por comparación con predictores conocidos |

<!--en:8dd29da3-->
| **Resultados de referencia con SGD básico** | $2{,}000$ pasos con una tasa $\eta$ constante, elegida mediante un barrido de valores en una cuadrícula | `TinyLM` con $\eta=0.5$ (**$\approx 2.1$ nats**) y `FashionCNN` con $\eta=0.3$ (**pérdida de $0.22$ y exactitud de prueba del $90\%$**) | Resultados que deben superar el método de momentum, AdamW y Muon |

<!--en:845f8f4b-->
| **Comparación y significación estadística** | Barrido independiente de valores de la tasa de aprendizaje para cada optimizador a partir de la misma semilla | Umbrales para una sola ejecución por optimizador: **$0.05$ nats** (`TinyLM`) y **$0.06$ en pérdida / $3\%$ en exactitud** (`FashionCNN`) | Distinción entre las mejoras debidas al algoritmo y los efectos del ajuste del hiperparámetro auxiliar y de la variación entre semillas |
