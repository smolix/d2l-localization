<!--en:37fbf7fc-->
# Modelos de secuencias

<!--en:1940ee51-->
Tras dedicar dos capítulos a las imágenes, cerramos esta parte del libro con los datos secuenciales. Hasta ahora construimos modelos que esperan una entrada de forma fija, como un vector de atributos de una tabla o una cuadrícula de $28 \times 28$ píxeles. Cada modelo procesa los ejemplos por separado. Con una oración, una grabación de audio, un video o un flujo de mediciones de un sensor, la situación cambia. La longitud varía de un ejemplo a otro y los elementos dependen en gran medida unos de otros y del orden en que llegan. Consideremos la primera oración de *The Time Machine*, la novela corta de H. G. Wells que usaremos como conjunto de datos a lo largo del capítulo: «El Viajero del Tiempo (pues así convendrá que nos refiramos a él) estaba exponiendo un asunto muy recóndito ante nosotros». Para adivinar la última palabra hay que leer en orden las diecinueve anteriores. ¿Cómo puede un solo modelo hacer esa predicción si el texto anterior puede tener una longitud arbitraria?

<!--en:7115d391-->
Claude Shannon planteó esta pregunta como un juego de adivinanzas :cite:`Shannon.1951`. Para estimar hasta qué punto era predecible el inglés impreso, pidió a un grupo de lectores que adivinaran un pasaje carácter por carácter. Un *modelo de lenguaje* (en inglés, language model) juega al mismo juego. A partir de los tokens anteriores, asigna una probabilidad al siguiente *token*, ya sea un carácter, una subpalabra o una palabra entera. Puede generar texto nuevo si usa cada token elegido como entrada en el paso siguiente.

<!--en:82f17362-->
El contexto ya leído crece a cada paso. Si solo tenemos en cuenta una ventana fija de tokens recientes, descartamos todo lo anterior. Una *red neuronal recurrente* (en inglés, recurrent neural network, RNN) mantiene un *estado oculto* (en inglés, hidden state) de tamaño fijo que resume la secuencia leída hasta ese momento. Tras cada token, la red actualiza ese estado con los mismos parámetros. Las técnicas centrales de este capítulo se aplican sin cambios incluso cuando los modelos de lenguaje de gran tamaño actuales sustituyen la recurrencia por la atención (véase el :numref:`chap_attention`) o por modelos estructurados de espacio de estados (véase el :numref:`chap_modern_rnn`). Entre ellas están la tokenización de subpalabras, la evaluación mediante la perplejidad y los bits por byte, y la decodificación autorregresiva.

<!--en:72abfdcf-->
Primero formulamos la predicción autorregresiva de secuencias y vemos por qué las predicciones iteradas a varios pasos se deterioran mucho más rápido que las predicciones a un paso (véase la :numref:`sec_sequence`). A continuación, convertimos texto sin procesar en secuencias de tokens de subpalabras mediante la codificación por pares de bytes (en inglés, byte pair encoding, BPE) aplicada a los bytes del texto (véase la :numref:`sec_text-sequence`). Construimos modelos de lenguaje de $n$-gramas basados en recuentos y presentamos dos métricas, la perplejidad y los bits por byte (véase la :numref:`sec_language-model`). Luego formulamos modelos de lenguaje con RNN y los implementamos desde cero y con API de alto nivel (véase la :numref:`sec_rnn`). Estabilizamos el entrenamiento con el recorte de gradientes (en inglés, gradient clipping) y comparamos las representaciones aprendidas con los $n$-gramas de Kneser–Ney. Por último, en la :numref:`sec_bptt` deducimos la retropropagación a través del tiempo (en inglés, backpropagation through time, BPTT) para explicar por qué los gradientes de las RNN básicas se desvanecen o explotan. En la :numref:`sec_decoding` estudiamos la búsqueda voraz (en inglés, greedy search), la búsqueda en haz (en inglés, beam search) y los métodos de muestreo truncado para generar texto.

<!--en:a013cd3a-->
Modelos de secuencias y redes neuronales recurrentes<br>**autorregresión · tokenización de subpalabras con BPE · modelos de lenguaje · perplejidad y bits por byte · RNN · BPTT · decodificación**

<!--en:15ff545e-->
::: {.slide title="Por qué fallan en secuencias los modelos de propagación hacia adelante con entrada de forma fija"}

<!--en:25d9aa8a-->
[Motivación y problema central]{.kicker}

<!--en:25f13b36-->
- **Contexto causal no acotado:** Para completar la oración de 20 palabras que abre *The Time Machine*, de H. G. Wells, hay que tener en cuenta las diecinueve palabras anteriores en el orden exacto en que aparecen.

<!--en:80079357-->
- **Explosión combinatoria del contexto:** Con 20 tokens de un vocabulario de 1024 tokens hay $1024^{20} \approx 10^{60}$ contextos posibles. Incluso para los trigramas de palabras ($n = 3$), el $87\%$ de los trigramas reservados para la evaluación nunca aparece en el entrenamiento.

<!--en:c4c68f58-->
- **Compresión con un estado de tamaño acotado:** Un modelo de secuencias debe comprimir un prefijo de longitud arbitraria $x_{<t} = (x_1, \ldots, x_{t-1})$ en una representación de tamaño fijo, con un número constante de parámetros y un costo de cálculo de $O(1)$ por paso.

<!--en:281e28aa-->
::: {.slide title="Recorrido del capítulo §{num:chap_rnn}: de las series temporales a la decodificación"}

<!--en:b514d0e1-->
[Evolución de las arquitecturas]{.kicker}

<!--en:4701a887-->
- **Datos y representación (§§{sec_sequence}–§{num:sec_text-sequence}):** Formular la autorregresión con la regla de la cadena de la probabilidad (ventanas de $m$ pasos frente a un estado latente $\mathbf{h}_t$) y convertir cadenas UTF-8 sin procesar en identificadores de tokens de subpalabras mediante la codificación por pares de bytes (BPE) con pretokenización.

<!--en:829fa6e4-->
- **Evaluación probabilística y RNN (§§{sec_language-model}–§{num:sec_rnn}):** Evaluar los $n$-gramas con suavizado de Kneser–Ney en bits por byte ($\textrm{bpb}$), una unidad independiente del tokenizador. Sustituir después las tablas de recuentos por una celda recurrente con activación $\tanh$ y pesos compartidos, y estabilizar el entrenamiento con el recorte de gradientes por norma global.

<!--en:ce722e62-->
- **Asignación de crédito y decodificación (§§{sec_bptt}–§{num:sec_decoding}):** Deducir la retropropagación a través del tiempo (BPTT) para explicar por qué los gradientes se desvanecen o explotan, y comparar la búsqueda en haz con los métodos de muestreo truncado ($\text{top-}k$, $\text{top-}p$, $\text{min-}p$).

<!--en:a94c4ee8-->
::: {.slide title="Evaluación cuantitativa de extremo a extremo con la novela corta de Wells"}

<!--en:4ed205ed-->
[Resultados de referencia]{.kicker}

<!--en:de6cf1d0-->
- **Desviación en la predicción iterada y compresión con subpalabras (§§{sec_sequence}–§{num:sec_text-sequence}):** El modelo lineal AR($4$) obtiene un error cuadrático medio de $0.05$ en la predicción a un paso de una onda sinusoidal con ruido. Con la predicción iterada a 64 pasos, el error aumenta por un factor de $5\times$ y llega a $0.25$. BPE-1024 comprime *The Time Machine* a $2.72$ bytes por token sin ningún token fuera del vocabulario.

<!--en:ae1ca8a4-->
- **Modelos de lenguaje basados en recuentos frente a modelos neuronales (§§{sec_language-model}–§{num:sec_rnn}):** El suavizado de Kneser–Ney reduce la perplejidad de los modelos de trigramas de palabras ($2{,}481 \to 300$). Con texto convertido a minúsculas y tokenizado con BPE-1024, el modelo con suavizado de Kneser–Ney obtiene $1.90$ bpb. En el texto sin procesar, `RNNLMScratch` con recorte de gradientes (estado de $512$ bytes y $89\%$ de los parámetros en las capas asociadas al vocabulario) alcanza $2.12$ bpb, prácticamente el mismo resultado que el modelo de trigramas con suavizado de Kneser–Ney ($2.09$).

<!--en:fc45e067-->
- **Horizonte del gradiente y generación (§§{sec_bptt}–§{num:sec_decoding}):** Pese a que $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$, la contracción debida a $\tanh'$ ($\approx 0.27$) reduce los gradientes por debajo del $1\%$ en un máximo de $8$ pasos. Con el muestreo truncado se recupera un valor de `distinct-3` $\approx 0.99$.

<!--en:d709b8c3-->
::: {.slide title="Repaso de conceptos: diseño de un modelo de lenguaje de extremo a extremo"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:8c949491-->
Antes de pasar a §{sec_sequence}, comprobar cómo interactúan los componentes del pipeline de modelado de secuencias:

<!--en:1974da16-->
1. **Tokenizador y perplejidad:** El modelo A usa un vocabulario de 27 caracteres y obtiene una perplejidad de $\textrm{PPL} = 6.5$ en el conjunto de prueba. El modelo B usa un vocabulario BPE de 1024 tokens ($2.78$ bytes/token) y alcanza $\textrm{PPL} = 60.0$. ¿Qué modelo comprime el texto de prueba con menos bits por byte?

<!--en:d54e0235-->
2. **Memoria del estado y longitud de la secuencia:** ¿Cuántos bytes necesita para el estado oculto una RNN de una sola capa con valores `float32` y $h = 128$ unidades al procesar una ventana de 32 tokens? ¿Y al procesar un libro de 1 000 000 de tokens?

<!--en:37fb2086-->
3. **Desajuste entre entrenamiento e inferencia:** ¿Por qué puede un modelo autorregresivo obtener una pérdida de entropía cruzada baja en la predicción a un paso durante el entrenamiento con teacher forcing y, aun así, producir texto repetitivo o ajeno al tema durante la generación libre?

<!--en:557b98b6-->
**Respuestas:**

<!--en:a024acd9-->
1. **El modelo B comprime mejor:** El modelo A, que trabaja con caracteres (1 byte por carácter), requiere $\log_2(6.5) / 1.0 \approx 2.70$ bits por byte. El modelo B, que usa BPE, requiere $\log_2(60.0) / 2.78 \approx 5.91 / 2.78 \approx 2.13$ bits por byte. Los valores de perplejidad no se pueden comparar directamente cuando los tokens tienen distinta granularidad.

<!--en:d70b9865-->
2. **La misma memoria ($512$ bytes):** Se necesitan $128 \times 4\text{ bytes} = 512\text{ bytes}$ por secuencia, sea cual sea su longitud $T$, porque en cada paso $\mathbf{h}_t$ sobrescribe $\mathbf{h}_{t-1}$ en la misma zona de memoria.

<!--en:41617665-->
3. **Sesgo de exposición y acumulación de errores en la predicción iterada:** Con teacher forcing, el modelo siempre recibe como entrada los prefijos de referencia $x_{<t}$. Durante la generación, los tokens $\hat{x}_t$ que muestrea el propio modelo se usan como entrada en el paso siguiente. Basta un token de baja probabilidad de la cola de la distribución o un ciclo determinista para que el estado $\mathbf{h}_t$ quede fuera de la distribución de entrenamiento.

<!--en:e6e88fe1-->
::: {.slide title="Puntos clave: el pipeline de modelado de secuencias"}

<!--en:1038e504-->
[Síntesis del capítulo]{.kicker}

<!--en:91bc384f-->
- **Subpalabras universales y evaluación independiente de la tokenización (§§{sec_text-sequence}–§{num:sec_language-model}):** La BPE aplicada a los bytes con pretokenización elimina los tokens `<unk>` y reserva para los tokens especiales identificadores por encima de $|\mathcal{V}_{\textrm{BPE}}|$. La métrica de bits por byte ($\textrm{bpb}$) permite comparar cualquier tokenización en una escala común de compresión sin pérdida.

<!--en:8f4729de-->
- **Recurrencia con memoria constante y BPTT (§§{sec_rnn}–§{num:sec_bptt}):** En cada paso se actualiza un estado de tamaño fijo $\mathbf{H}_t \in \mathbb{R}^{b \times h}$ con pesos compartidos y un costo de $O(1)$. La BPTT truncada limita el uso de memoria a $O(T_0 bh)$ y el recorte de gradientes por norma global evita que la explosión del gradiente provoque actualizaciones excesivas.

<!--en:c62b15e0-->
- **Decodificación autorregresiva controlada (§{sec_decoding}):** La búsqueda en haz con puntuaciones normalizadas por longitud sirve para tareas restringidas. En la generación abierta, combinar el escalado por temperatura con el truncamiento de la cola mediante $\text{top-}p / \text{min-}p$ elimina los bucles de repetición.
