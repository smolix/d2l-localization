<!--en:e79c11de-->
# Modelos de espacio de estados

<!--en:392d9d59-->
Las redes recurrentes del :numref:`chap_rnn` leen el texto token a token y conservan lo leído en un *estado* de tamaño fijo. Por tanto, generar el millonésimo token cuesta lo mismo que generar el décimo. En cambio, los Transformers del :numref:`chap_transformers` conservan todos los tokens. Para responder a una pregunta sobre un informe extenso, almacenan una clave y un valor por cada token del informe (:numref:`sec_kv-cache`). Por eso, tanto la memoria necesaria como el trabajo por token aumentan con la longitud del contexto. Sin embargo, en la :numref:`sec_gpt` vimos que una red recurrente simple del mismo tamaño que el modelo GPT quedó rezagada tras los primeros bytes de contexto y nunca llegó a igualarlo. ¿Puede una red recurrente mejor cerrar esa brecha? ¿A partir de qué longitud del contexto empieza a importar el costo creciente de la atención?

<!--en:3f113345-->
Hay dos obstáculos. Las redes recurrentes clásicas actualizan su estado de forma no lineal. Esto obliga a entrenarlas paso a paso y deja sin usar gran parte de la capacidad de la GPU. Además, un estado de tamaño fijo tiene que olvidar información y, por tanto, debe elegir qué conservar. Las respuestas proceden de tres ideas. La primera son las puertas (en inglés, gates) de la década de 1990 :cite:`Hochreiter.Schmidhuber.1997,Gers.Schmidhuber.Cummins.2000`. La segunda son los sistemas dinámicos lineales de la teoría de control :cite:`Kalman.1960`, que se incorporaron al aprendizaje profundo como capas entrenables :cite:`Gu.Dao.Ermon.ea.2020,Gu.Goel.Re.2022`. La tercera es la atención sin la función softmax :cite:`Katharopoulos.Vyas.Pappas.ea.2020`. Las tres confluyen en capas recurrentes que se entrenan en paralelo y calculan una forma de atención lineal. Cada capa recurrente de este capítulo tiene un estado, una *actualización* que incorpora cada token y una *lectura* (en inglés, readout) que calcula la salida. En ingeniería de control, un sistema de este tipo se denomina *modelo de espacio de estados* (en inglés, state space model, SSM). El título del capítulo usa el término en este sentido amplio. En la :numref:`sec_ssm` lo usamos en el sentido más restringido de sistema lineal en tiempo continuo.

<!--en:f74c7bba-->
Comenzamos con las puertas, que permiten a la red aprender qué conservar. Después estudiamos el codificador-decodificador de 2014. Su único vector de estado crea un cuello de botella (en inglés, bottleneck) que podemos medir. A continuación introducimos tres cambios para actualizar el estado con rapidez y de forma selectiva. El primero es una actualización lineal que podemos calcular en paralelo en todas las posiciones. Comparamos su tiempo de ejecución con el de la atención (:numref:`subsec_linear-recurrence-cost`). El segundo consiste en obtener factores de decaimiento con varias escalas temporales al discretizar la dinámica en tiempo continuo. El tercero introduce tamaños de paso dependientes de la entrada para que cada token determine cuánto se escribe en el estado y cuánto se olvida. Al pasar de un vector a una matriz, el estado se convierte en una memoria asociativa de pares clave-valor. Podemos calcular su capacidad y perfeccionar su regla de escritura mediante la regla delta. Por último, intercalar unas pocas capas de atención completa restablece la recuperación exacta de información, una capacidad de la que carecen los estados de tamaño fijo. Varios modelos de lenguaje en producción han adoptado esta arquitectura híbrida :cite:`Lieber.Lenz.Bata.ea.2024,Qwen.Team.2025`.

<!--en:dfa95979-->
En una primera lectura, podemos dejar para más adelante la :numref:`sec_seq2seq`, la deducción en tiempo continuo de la :numref:`sec_ssm` y los algoritmos de cálculo por segmentos de la :numref:`sec_matrix-state` y la :numref:`sec_deltanet`. Ponemos a prueba los mecanismos con pequeñas tareas sintéticas, cada una diseñada para aislar una capacidad concreta de la memoria. Con el benchmark de texto byte a byte de la :numref:`sec_gpt` evaluamos el rendimiento de cada mezclador de secuencias (en inglés, sequence mixer) en el modelado del lenguaje.

<!--en:23491531-->
Modelos de espacio de estados y arquitecturas recurrentes modernas<br>**recurrencias con compuertas · barridos asociativos paralelos · SSM estructurados y selectivos · memorias matriciales · regla delta · modelos híbridos**

<!--en:6c404a39-->
::: {.slide title="El dilema del contexto largo: caché KV frente a estado de tamaño fijo"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:083abb07-->
- **Atención causal (caché KV de tamaño $O(T)$):** Almacena 4 KB por token ($8$ cabezas de claves y valores $\times 128$ en fp16). La caché alcanza **$512\text{ MB}$ por capa** con $T = 128\text{K}$ y el cálculo de las puntuaciones requiere $O(T^2 d)$ operaciones de punto flotante.

<!--en:c82e955b-->
- **Estado recurrente (memoria $O(1)$):** Comprime el historial en un estado de tamaño fijo de **$2\text{ MB}$** (Mamba-2 con $d=4{,}096$). La caché KV alcanza ese tamaño con $T = 512$ tokens.

<!--en:89f54574-->
- **Pregunta central:** ¿Se puede entrenar en paralelo en las GPU una red con un estado de tamaño $O(1)$ e igualar la capacidad de recuperación de información de un Transformer?

<!--en:3e921c00-->
::: {.slide title="Dos obstáculos para modernizar las redes recurrentes"}

<!--en:c93f079a-->
[Retos principales]{.kicker}

<!--en:7a0f3109-->
- **Obstáculo 1 (profundidad secuencial $O(T)$):** La no linealidad de $\tanh(\mathbf{W}_{\textrm{hh}}\mathbf{h}_{t-1})$ impide paralelizar los pasos en la GPU. Las transiciones afines (§{sec_linear-recurrence}–§{num:sec_mamba}) se calculan en $O(\log_2 T)$ rondas de barrido paralelo.

<!--en:d6715935-->
- **Obstáculo 2 (decaimiento en un vector de tamaño fijo):** En un estado 1D $\mathbf{h}_t \in \mathbb{R}^d$ se desdibuja la distinción entre datos almacenados. El uso de $\Delta_t$ con varias escalas temporales amplía los plazos de retención. Los estados matriciales $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ permiten acceder a los valores por clave y la regla delta mejora su escritura (§{sec_ssm}–§{num:sec_deltanet}).

<!--en:3508a84f-->
- **El espacio de estados como marco común:** Cada mezclador tiene un **estado**, una **actualización de escritura** y una **lectura**.

<!--en:ae20dcc7-->
::: {.slide title="Evolución de las arquitecturas a lo largo del capítulo §{num:chap_modern_rnn}"}

<!--en:99e0030a-->
[Recorrido del capítulo]{.kicker}

<!--en:11633585-->
- **De las puertas a los barridos lineales (§{sec_lstm}–§{num:sec_mamba}):** De las puertas de las LSTM y las GRU, que operan en secuencia, y de los cuellos de botella de Seq2Seq se pasa a los barridos paralelos de `minGRU`, a `S4D` con varias escalas temporales y al modelo selectivo `Mamba`.

<!--en:2157051e-->
- **De los vectores a las memorias matriciales (§{sec_matrix-state}–§{num:sec_deltanet}):** El estado pasa a ser una matriz que almacena pares clave-valor mediante productos exteriores (`GLA`). En `GatedDeltaNet`, se lee primero el valor asociado a la clave y se usa el error de lectura para corregir la escritura en línea.

<!--en:be69c8fa-->
- **Modelos híbridos con capas de atención espaciadas (§{sec_hybrids}):** Se intercala 1 capa de atención completa por cada 3 capas recurrentes para superar el límite que impone la cota de Welch sobre el solapamiento entre claves.

<!--en:08af958d-->
::: {.slide title="Pruebas de estrés sintéticas y benchmark de modelado del lenguaje"}

<!--en:48261854-->
[Metodología empírica]{.kicker}

<!--en:37e19683-->
- **Cinco pruebas de capacidades específicas:** Recuerdo diferido (horizonte dado por la semivida), inversión de cadenas (capacidad en bits por número de punto flotante), copia selectiva ($\Delta_t$ dependiente del token), recuperación asociativa (límite que impone el rango según la cota de Welch) y reasignación de claves (borrado mediante la regla delta).

<!--en:d775306c-->
- **Benchmark común de modelado del lenguaje (`SeqLM`):** Todos los mezcladores de secuencias se evalúan en la misma pila de 4 bloques residuales con normalización previa, sobre WikiText-103 tokenizado byte a byte.

<!--en:5d26d31c-->
::: {.slide title="Itinerario de lectura del capítulo §{num:chap_modern_rnn}"}

<!--en:123f19cf-->
[Guía de estudio]{.kicker}

<!--en:778f6c8d-->
- **Recorrido principal por las arquitecturas:** Seguir **§{sec_lstm} (puertas)** $\to$ **§{sec_linear-recurrence} (recurrencias lineales y barridos paralelos)** $\to$ **§{sec_mamba} (SSM selectivos / Mamba)** $\to$ **§{sec_matrix-state}–§{num:sec_deltanet} (memorias matriciales y DeltaNet)** $\to$ **§{sec_hybrids} (arquitecturas híbridas)**.

<!--en:09476881-->
- **Fundamentos históricos y de teoría de la información (§{sec_seq2seq}):** Se retoman el codificador-decodificador de 2014 y las métricas de traducción (`chrF`, `BLEU`) para medir con qué rapidez se satura un único vector de estado al aumentar la longitud de la entrada.

<!--en:303c4c1a-->
- **Desarrollos matemáticos que pueden esperar en una primera lectura:** Discretización de la dinámica en tiempo continuo mediante retención de orden cero en **§{sec_ssm}** y algoritmos de cálculo por segmentos con estructura semiseparable por bloques en **§{sec_matrix-state}–§{num:sec_deltanet}**.

<!--en:8560637e-->
- **Comparaciones controladas en el código:** Todos los mezcladores se integran en la misma arquitectura base residual `SeqLM`, con normalización previa e inicialización de LeCun. Así, las diferencias se deben únicamente al mezclador de secuencias.

<!--en:8f6fc707-->
**A continuación (§{sec_lstm} Redes recurrentes con puertas):** Cómo las puertas con activación sigmoide permiten aprender cuánto decae cada elemento del estado y por qué la inicialización del sesgo de las puertas determina si la red aprende a retener información a largo plazo.
