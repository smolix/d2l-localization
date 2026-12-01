<!--en:6fe17d03-->
# Aprendizaje de secuencia a secuencia

<!--en:58851b82-->
Los modelos de lenguaje de los capítulos anteriores prolongan una sola secuencia. Leen texto y predicen el siguiente token. En muchas tareas se transforma una secuencia en otra de distinta longitud, sin que las posiciones se correspondan una a una. Por ejemplo, un traductor lee una oración en inglés y escribe otra en francés, o un sistema de reconocimiento del habla transcribe un fragmento de audio en palabras. En 2014, la traducción fue el benchmark en el que las redes neuronales rivalizaron por primera vez con los sistemas estadísticos basados en segmentos :cite:`Sutskever.Vinyals.Le.2014,Cho.Van-Merrienboer.Gulcehre.ea.2014`. La arquitectura de estas redes era sencilla. Una red recurrente lee la secuencia de origen y transmite un único vector de estado de anchura fija a una segunda red recurrente, que escribe la secuencia de destino.

<!--en:2f5fea8f-->
Ya vimos las dos propuestas que surgieron para evitar el cuello de botella (en inglés, bottleneck) de ese único vector. La primera es la atención cruzada (en inglés, cross-attention), que vimos en el :numref:`chap_attention`. La segunda es el codificador-decodificador Transformer, que vimos en la :numref:`sec_transformer`. ¿Por qué volvemos aquí al diseño de 2014? Porque ese cuello de botella es el tema central del capítulo. Cada modelo recurrente de las secciones siguientes comprime su historial en un estado de tamaño fijo. Aquí presentamos la abstracción del codificador-decodificador y las métricas léxicas habituales para evaluar traducciones (`chrF` y `BLEU`). Después medimos directamente, con un benchmark de inversión de cadenas, cuánta información puede transmitir un único vector de estado de tamaño fijo a medida que crece la secuencia de entrada.

<!--en:1ba44304-->
## La abstracción del codificador-decodificador

<!--en:5eab12a7-->
La tarea de transformar una secuencia en otra de longitud variable se conoce como *aprendizaje de secuencia a secuencia* (en inglés, sequence-to-sequence learning) o *transducción de secuencias*. La tarea se divide de forma natural entre dos módulos (véase la :numref:`fig_encoder_decoder`). Un *codificador* (en inglés, encoder) lee la secuencia de origen y la resume en un estado. Un *decodificador* (en inglés, decoder) recibe ese estado y genera la secuencia de destino token a token. Todo lo que el decodificador aprende sobre la secuencia de origen debe pasar por ese estado.

<!--en:1e283721-->
![En la arquitectura codificador-decodificador, el codificador lee la secuencia de origen y la resume en un estado. El decodificador genera la secuencia de destino a partir de ese estado.](../img/mdl-modernrnn-encoder-decoder.svg)

<!--en:8a81b761-->
Dadas una secuencia de origen $x_1, \ldots, x_T$ y una secuencia de destino $y_1, \ldots, y_{T'}$ (donde $T'$ puede diferir de $T$), el decodificador factoriza la probabilidad condicional de forma autorregresiva, como un modelo de lenguaje (véase la :numref:`sec_language-model`). La diferencia es que cada factor está condicionado al estado del codificador $\mathbf{c}$:

<!--en:ade5b45d-->
En el lado derecho de la ecuación desaparece la secuencia de origen y solo queda $\mathbf{c}$. La igualdad se cumple solo si $\mathbf{c}$ conserva toda la información de origen que necesitará el decodificador. Durante el entrenamiento, minimizamos la entropía cruzada de la predicción del siguiente token con teacher forcing (véase la :numref:`subsec_teacher-forcing`). Para ello, damos al decodificador los tokens anteriores de la secuencia de destino de referencia. Durante la inferencia, el decodificador vuelve a usar como entrada los tokens que emite hasta producir un token de fin de secuencia.

<!--en:4f6adba9-->
Dos grupos presentaron este diseño recurrente en 2014. :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` usaron un codificador-decodificador con GRU (véase la :numref:`sec_gru`) para puntuar pares de segmentos en un sistema de traducción estadística. Por su parte, :citet:`Sutskever.Vinyals.Le.2014` tradujeron del inglés al francés de extremo a extremo con redes LSTM profundas conectadas mediante un único vector. Una particularidad del diseño de Sutskever et al. fue dar al codificador la oración de origen *en orden inverso*. Así, solo unos pocos pasos recurrentes separaban las primeras palabras de la traducción de sus correspondientes palabras de origen. Esto acortó el camino del gradiente sin cambiar la cantidad total de información que debía conservar el estado.

<!--en:428a8be0-->
Más adelante, la abstracción del codificador-decodificador perduró en arquitecturas basadas en Transformers. Dos ejemplos son Whisper para el reconocimiento del habla :cite:`radford2023whisper` y los modelos de visión y lenguaje que generan descripciones de imágenes. Como vimos en la :numref:`sec_transformer`, con este cambio el decodificador pasó a recibir una secuencia con un vector por token de origen. En el diseño de 2014 recibía un solo vector para toda la secuencia de origen. Aquí conservamos ese estado de un único vector porque queremos medir precisamente su límite de capacidad.

<!--en:fdb729d2-->
## Puntuación de las traducciones

<!--en:cfad23db-->
La evaluación humana es demasiado lenta para usarla en un bucle de entrenamiento. Por eso, los modelos de traducción automática se puntúan según la coincidencia léxica de $n$-gramas entre la traducción generada y una traducción de referencia. Los artículos de 2014 presentaron resultados con BLEU. Los benchmarks de evaluación actuales recomiendan en su lugar chrF, que compara caracteres :cite:`Popovic.2015,Kocmi.Federmann.Grundkiewicz.ea.2021`. Aquí implementamos ambas métricas y volvemos a usarlas en la :numref:`sec_lm_scoring`.

<!--en:555b3daa-->
**chrF** elimina los espacios y compara $n$-gramas de caracteres de órdenes $n = 1, \ldots, 6$. Así evita depender de la tokenización y concede una puntuación parcial cuando dos palabras comparten la raíz o sus formas flexionadas casi coinciden. Para cada orden $n$, la precisión es la fracción de $n$-gramas de la traducción candidata que aparecen en la de referencia. La exhaustividad (en inglés, recall) es la fracción de $n$-gramas de la referencia que aparecen en la candidata. Se usa la intersección de multiconjuntos `p & r` para limitar las coincidencias de los $n$-gramas repetidos al número de veces que aparecen en la referencia. Tras promediar por separado la precisión y la exhaustividad de los seis órdenes para obtener $P$ y $R$, chrF calcula la puntuación $F_\beta$:

<!--en:861b7ddb-->
Con $\beta = 2$, la exhaustividad tiene más peso que la precisión.

<!--en:59397f27-->
**BLEU** :cite:`Papineni.Roukos.Ward.ea.2002` mide la precisión de los $n$-gramas de palabras con recuentos limitados por la referencia. Multiplica la media geométrica ponderada de esas precisiones $p_n$ ($n = 1, \ldots, k$) por una *penalización por brevedad* (en inglés, brevity penalty) para evitar que los fragmentos cortos con alta precisión obtengan una puntuación artificialmente alta:

<!--en:881910e8-->
Como se trata de un producto, basta con que la precisión sea nula ($p_n = 0$) en cualquier orden $n \le k$ para que BLEU por oración dé $0$. (La versión estándar de BLEU para corpus asigna a todos los órdenes $n \le 4$ el mismo peso de $1/4$ y suma los recuentos de todo el conjunto de prueba, donde es raro obtener un recuento nulo).

<!--en:71b3c80a-->
Para ver cómo difieren las dos métricas al evaluar una sola oración, puntuamos una copia exacta, una versión casi correcta con un error de flexión en la tercera de sus seis palabras y una paráfrasis válida. En una oración de seis palabras, todos los 4-gramas de palabras incluyen la tercera palabra, por lo que la versión casi correcta tiene $p_4 = 0$. Así, BLEU con $k = 4$ da cero, mientras que en chrF solo se pierden las coincidencias de los $n$-gramas de caracteres afectados por la *s* sobrante.

<!--en:ee3269c5-->
La versión casi correcta obtiene 0.91 en chrF y 0.00 en BLEU, mientras que la paráfrasis que conserva el significado obtiene 0.67 en chrF y 0.00 en BLEU. Como ambas métricas cuentan coincidencias en la forma del texto sin tener en cuenta su significado, en las evaluaciones actuales se combina chrF (o sacreBLEU para corpus :cite:`Post.2018` en comparaciones históricas) con evaluadores neuronales entrenados, como COMET :cite:`Rei.Stewart.Farinha.ea.2020` o los LLM que actúan como jueces.

<!--en:ae313e6e-->
## El cuello de botella del estado de tamaño fijo

<!--en:80e94f5f-->
¿Cuánta información de una secuencia de entrada puede transmitir un solo vector de estado? En el lenguaje natural se confunden los efectos de la longitud y los de las construcciones sintácticas poco frecuentes. Para aislar la capacidad del estado, usamos el benchmark sintético de inversión de cadenas de la :numref:`subsec_reversal-task`. La tarea consiste en invertir una cadena aleatoria de $T$ letras independientes extraídas de un alfabeto de 16 símbolos con la misma probabilidad para cada símbolo. Como las letras son independientes, las ya decodificadas no aportan información sobre la siguiente. Por tanto, cada letra debe pasar por el estado final del codificador $\mathbf{c}$. Además, al invertir la cadena, el último token que lee el codificador es el primero que debe generar el decodificador, igual que con el orden de entrada invertido de Sutskever et al.

<!--en:614c9d24-->
Para cada minilote (en inglés, minibatch) se generan nuevas cadenas aleatorias. `Reversal` reúne la cadena de origen y la cadena invertida en un solo tensor `X` para `d2l.train_steps`. La cadena invertida se desplaza una posición a la derecha para anteponerle el token de inicio `V`.

<!--en:8dca99f6-->
Si contamos los bits, cada una de las 16 letras equiprobables aporta $\log_2 16 = 4$ bits. Por tanto, una cadena de longitud $T$ contiene $4T$ bits (32 bits para $T = 8$ y 256 bits para $T = 64$). En principio, 64 números de punto flotante de precisión simple ocupan 2048 bits, espacio suficiente para 512 letras. ¿Cuántas letras puede codificar y recuperar en la práctica una GRU entrenada si su estado contiene 64 o 256 números de punto flotante?

<!--en:1ed9d7eb-->
La :numref:`fig_seq2seq_details` muestra el diseño de :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` que seguimos aquí. Usamos el estado final $\mathbf{c}$ del codificador GRU para inicializar el decodificador GRU ($\mathbf{s}_0 = \mathbf{c}$) y lo concatenamos con el embedding de entrada en cada paso de decodificación:

<!--en:a152926a-->
![Codificador-decodificador GRU desenrollado para la inversión de cadenas. El codificador lee la cadena de origen. Su estado final $\mathbf{c}$ inicializa el decodificador y forma parte de la entrada en cada paso de decodificación. El decodificador recibe la cadena invertida y desplazada a la derecha, con un token de inicio en la primera posición, y predice la cadena invertida.](../img/mdl-modernrnn-seq2seq.svg)

<!--en:a4ba1544-->
Entrenamos cada modelo durante 1000 pasos con minilotes de 128 cadenas nuevas. Usamos AdamW con un decaimiento cosenoidal de la tasa de aprendizaje desde $3 \times 10^{-3}$ hasta cero (`d2l.LMOptimizer` y `d2l.train_steps`), como en la :numref:`sec_transformer`. Evaluamos la exactitud por letra en 1000 cadenas nuevas con teacher forcing. Como las letras son independientes, usar los tokens anteriores correctos como entrada no revela nada sobre la siguiente letra objetivo y evita que los primeros errores de decodificación distorsionen la medición de la capacidad del estado.

<!--en:b890c9bd-->
Ejecutamos el experimento con dos semillas aleatorias para cada combinación de anchura del estado (64 o 256) y longitud de la cadena ($T \in \{8, 16, 32, 64\}$). Si se predice al azar, la exactitud esperada es $1/16 \approx 0.06$.

<!--en:e7fbab9a-->
Con una anchura de 64, la exactitud pasa de 0.99 para $T = 8$ a alrededor de 0.73 para $T = 16$ y cae a valores entre 0.26 y 0.27 para $T = 64$. Al cuadruplicar la anchura del estado hasta 256, la exactitud se mantiene en 0.99 hasta $T = 16$ y se recupera aproximadamente la mitad de las letras para $T = 64$. Aun así, la capacidad efectiva es una pequeña fracción del total de bits de la representación en punto flotante. Para $T = 16$, la cadena solo contiene 64 bits (1 bit por número de punto flotante con una anchura de 64) y, sin embargo, se pierde una cuarta parte de las letras. Además, incluso al aumentar la anchura del estado en proporción a la longitud de la secuencia, la exactitud disminuye. Para $T = 8$ y una anchura de 64 alcanza 0.99, mientras que para $T = 32$ y una anchura de 256 llega a unos 0.80. Esto se debe a que la red también debe propagar las primeras letras a través de una cadena más larga de actualizaciones recurrentes no lineales.

<!--en:0cca73db-->
La traducción automática neuronal se encontró con este mismo cuello de botella en 2014 :cite:`Cho.Van-Merrienboer.Bahdanau.ea.2014`. Por ello, :citet:`Bahdanau.Cho.Bengio.2014` introdujeron la atención cruzada para que el decodificador pudiera volver a consultar cada uno de los estados del codificador (véanse la :numref:`sec_attention-scoring-functions` y la :numref:`sec_transformer`). En la tarea de inversión, con atención cruzada se aprende a invertir sin errores cadenas de longitud 12 en un máximo de 300 pasos, a costa de una caché que crece linealmente con la longitud de la entrada. En el resto del capítulo exploraremos una vía complementaria. Conservaremos un estado de tamaño fijo y haremos posible el cálculo en paralelo durante el entrenamiento. Luego ampliaremos el estado de un vector a una memoria matricial de pares clave-valor y, por último, lo combinaremos con una pequeña proporción de capas de atención.

<!--en:30ac03ff-->
## Resumen

<!--en:57460646-->
La arquitectura codificador-decodificador transforma una secuencia de origen de longitud variable en una secuencia de destino también de longitud variable. El codificador resume la secuencia de origen en un estado $\mathbf{c}$. El decodificador autorregresivo usa $\mathbf{c}$ como contexto para generar la secuencia de destino. La calidad de traducción suele medirse mediante la coincidencia de $n$-gramas de caracteres (chrF) o la precisión de los $n$-gramas de palabras con una penalización por brevedad (BLEU). Estas medidas se complementan con métricas semánticas aprendidas. En la tarea sintética de inversión de cadenas, la exactitud de una GRU con un único vector de estado de anchura fija cae rápidamente al aumentar la longitud de la secuencia. El estado almacena bastante menos de un bit efectivo por coordenada. Esta limitación motiva el uso de mecanismos de atención y el desarrollo de los estados recurrentes estructurados de mayor capacidad que veremos en el resto del capítulo.

<!--en:2294243a-->
## Ejercicios

<!--en:f2ca1f07-->
1. **BLEU frente a chrF.** Puntúe la versión casi correcta y la paráfrasis con `bleu` para $k = 1, 2, 3, 4$. Explique cada valor a partir de los recuentos de $n$-gramas. Luego construya una traducción candidata para la que las puntuaciones de chrF y BLEU difieran lo máximo posible, en cualquiera de los dos sentidos. Explique qué propiedad de cada métrica aprovecha la traducción candidata.

<!--en:7eaba032-->
1. **Bits que pasan por el estado.** Según el argumento de recuento de esta sección, un estado formado por $N$ números de $b$ bits cada uno puede tomar como máximo $2^{Nb}$ valores.
    1. Demuestre que, para invertir sin error todas las cadenas de $T$ letras de un alfabeto de 16 letras, se requiere $Nb \ge 4T$.
    1. Sea $p$ la exactitud por letra del decodificador, medida como en esta sección, con las letras anteriores correctas como entrada. Use la desigualdad de Fano (véase la :numref:`subsec_mdl-fano`) y la regla de la cadena de la información mutua. Demuestre con ellas que al menos $T\,(4 - H_\textrm{b}(1 - p) - (1 - p)\log_2 15)$ bits de información sobre la cadena pasaron por $\mathbf{c}$, donde $H_\textrm{b}$ es la entropía binaria en bits.
    1. Calcule esta cota para cada celda de resultados de la tabla y compárela con $32N$. ¿Cuántos bits por número usa el codificador entrenado? ¿Depende esa cantidad de $T$?
    1. Para cada longitud, cuadruplique la duración del entrenamiento del modelo de anchura 64. ¿Para qué longitudes mejora más la exactitud? ¿Desaparece la caída de la exactitud al aumentar la longitud? Según sus resultados, ¿qué impone el límite, el estado o el entrenamiento?

<!--en:37702c16-->
1. **Cómo deshacer el truco de Sutskever.** En la tarea de inversión de cadenas, el orden ya es el que obtuvieron Sutskever et al. al invertir la secuencia de origen. La primera letra que debe escribir el decodificador es la última que leyó el codificador. Para deshacer ese efecto, dé al codificador la secuencia de origen en orden inverso. Así, el decodificador tendrá que copiar la cadena en el orden en que la leyó el codificador.
    1. Para cada letra, cuente los pasos que transcurren entre su lectura y su escritura, tanto en la inversión como en la copia. ¿En qué tarea son más cortas las dependencias en promedio? ¿En cuál aparece la dependencia individual más corta?
    1. Para cada tarea, entrene un modelo de anchura 64 con $T = 16$. Mida la exactitud global y la exactitud en cada posición de salida. ¿Qué tarea es más fácil de aprender? ¿Concuerda la respuesta con el argumento de :citet:`Sutskever.Vinyals.Le.2014` a favor de invertir la secuencia de origen?

<!--en:220d0aa1-->
1. **Contexto en cada paso.** Pase el contexto $\mathbf{c}$ al decodificador solo como estado inicial, como hicieron Sutskever et al., sin incluirlo en la entrada de cada paso. ¿Cómo cambia la exactitud para cada longitud? ¿Por qué podría ayudar a un modelo pequeño repetir el contexto?

<!--en:b9b75206-->
[Discusiones](https://d2l.discourse.group/t/1062)

<!--en:28d28eff-->
[Discusiones](https://d2l.discourse.group/t/18022)

<!--en:8a96e8a4-->
Aprendizaje de secuencia a secuencia y cuello de botella del estado de tamaño fijo<br>**abstracción del codificador-decodificador · evaluación con chrF y BLEU · inversión de cadenas · capacidad efectiva en bits**

<!--en:3b0ea163-->
::: {.slide title="De la predicción en una sola secuencia a la transducción de secuencias"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:1069d597-->
- **Transducción sin alineación uno a uno:** En tareas como la traducción, el reconocimiento del habla y la generación de resúmenes, se puede transformar la secuencia de origen $x_{1:T}$ en una secuencia de destino $y_{1:T'}$ con $T' \neq T$ y un reordenamiento no monótono.

<!--en:a3f0445e-->
- **El cuello de botella del diseño de 2014:** Una RNN codificadora comprime $x_{1:T}$ en un único vector de dimensión fija $\mathbf{c} \in \mathbb{R}^d$, a partir del cual una RNN decodificadora genera $y_{1:T'}$.

<!--en:45b4a084-->
- **Motivo de la medición:** Cuantificar exactamente cuántos bits puede transmitir un único vector de estado recurrente.

<!--en:fe6d59cb-->
::: {.slide title="La arquitectura codificador-decodificador"}

<!--en:a44094ec-->
[Abstracción de la arquitectura]{.kicker}

<!--en:0859368c-->
- **Módulo codificador:** Lee la secuencia de tokens de origen $x_1, \ldots, x_T$, de longitud arbitraria $T$, y la resume en un estado de dimensión fija $\mathbf{c}$.

<!--en:e9bede1f-->
- **Módulo decodificador:** Recibe $\mathbf{c}$ y genera los tokens de destino $y_1, \ldots, y_{T'}$, uno por paso, hasta emitir un token de fin de secuencia.

<!--en:09099778-->
**Invariante del cuello de botella:** Toda la información sobre la secuencia de origen que recibe el decodificador debe pasar por el estado $\mathbf{c}$.

<!--en:453e60b0-->
::: {.slide title="El decodificador como modelo autorregresivo condicionado"}

<!--en:8ce8ef8f-->
[Formulación probabilística]{.kicker}

<!--en:fa83f982-->
- **Supuesto de estadístico suficiente:** La igualdad se cumple solo si $\mathbf{c}$ conserva toda la información de origen necesaria para generar $y_{1:T'}$.

<!--en:d5d63c30-->
- **Entrenamiento e inferencia:** Se entrena en paralelo mediante **teacher forcing** con los prefijos de la secuencia de referencia. En la inferencia, se decodifica de forma autorregresiva hasta emitir `<eos>`.

<!--en:739a7c01-->
::: {.slide title="El avance de 2014 en traducción automática neuronal"}

<!--en:589b5289-->
[Contexto histórico]{.kicker}

<!--en:6f509bf6-->
- **Cho et al. y Sutskever et al. (2014):** Introdujeron la puntuación de pares de segmentos con GRU y la traducción inglés $\to$ francés con redes LSTM de 4 capas. Ambos diseños transmitían la información mediante un único vector $\mathbf{c}$.

<!--en:a32e041f-->
- **Inversión de la secuencia de origen:** Con la entrada $x_T, \ldots, x_1$, el token $x_1$ quedaba junto a $y_1$. Así, la distancia inicial se reducía de $T+1$ a $2$ pasos.

<!--en:e89313f7-->
- **La barrera de las 20 palabras:** Aun así, la calidad caía en picado al superar las $20$-$30$ palabras por oración.

<!--en:e6ac03a7-->
::: {.slide title="Evaluación léxica: puntuación F de n-gramas de caracteres (chrF)"}

<!--en:7802915d-->
[Métricas de traducción]{.kicker}

<!--en:5e5aaf70-->
- **N-gramas de caracteres de órdenes $1\ldots 6$:** Se eliminan los espacios y se cuentan las subcadenas de caracteres. Así se da crédito parcial por las raíces compartidas sin depender del tokenizador.

<!--en:6541414b-->
- **Mayor peso de la exhaustividad ($\beta = 2$):** Cada recuento de la traducción candidata se limita al recuento correspondiente en la referencia (`p & r`). La exhaustividad recibe $4\times$ el peso de la precisión.

<!--en:2a44d986-->
::: {.slide title="Precisión de n-gramas de palabras y penalización por brevedad (BLEU)"}

<!--en:7802915d-2-->
[Métricas de traducción]{.kicker}

<!--en:8df5a05b-->
- **Penalización por brevedad (BP):** Penaliza exponencialmente las traducciones candidatas demasiado cortas que inflan artificialmente la precisión de los 1-gramas.

<!--en:b871abac-->
- **Sensibilidad a la falta de coincidencias:** Basta con que en algún orden se cumpla $p_n = 0$ para que BLEU por oración dé $0$.

<!--en:31a6cb4f-->
::: {.slide title="Una limitación de BLEU por oración: paráfrasis con puntuación cero"}

<!--en:0096d524-->
[Limitaciones de las métricas]{.kicker}

<!--en:3663512c-->
Comparación de `chrF` y `BLEU` por oración ($k = 4$) con la referencia de 6 palabras `'we will visit our grandparents tomorrow'`:

<!--en:8df77fa6-->
- **Versión casi correcta (`'visits'` en la posición 3):** En una oración de 6 palabras solo hay tres 4-gramas de palabras (`1..4`, `2..5`, `3..6`) y *todos sin excepción* contienen la palabra 3. Por eso, $p_4 = 0$ reduce BLEU a **$0.00$**, mientras que `chrF` aún da **$0.91$**.

<!--en:c6a4c725-->
- **Paráfrasis que conserva el significado (`'are going to see'`):** Obtiene **$0.00$** en BLEU y **$0.67$** en `chrF`. En chrF puntúa por debajo de la versión casi correcta con el error gramatical.

<!--en:31a4b1ae-->
Combinar `chrF` por caracteres (o `sacreBLEU` para corpus) con evaluadores semánticos entrenados, como COMET o los LLM que actúan como jueces.

<!--en:95cfadfa-->
::: {.slide title="Medición aislada de la capacidad del estado mediante la inversión de cadenas aleatorias"}

<!--en:da06fac8-->
[Experimento sobre el cuello de botella]{.kicker}

<!--en:5a780f3c-->
- **Cadenas de letras independientes con la misma distribución uniforme ($V = 16$):** Para invertir $T$ letras aleatorias ($4\text{ bits/letter}$), los $4T$ bits deben pasar por $\mathbf{c} \in \mathbb{R}^d$.

<!--en:90b7eff0-->
- **Sin atajos para el modelo de lenguaje:** La información mutua entre las letras ya decodificadas $y_{<t'}$ y la siguiente letra $y_{t'}$ es cero.

<!--en:aca19258-->
- **Orden inicial óptimo:** La última entrada $x_T$ se emite primero ($y_1 = x_T$), mientras que $x_1$ debe conservarse durante $2T$ pasos.

<!--en:1fd21ff3-->
::: {.slide title="Codificador-decodificador GRU desenrollado para la inversión de cadenas"}

<!--en:1201dc49-->
[Arquitectura del modelo]{.kicker}

<!--en:a0c915d1-->
- Como en Cho et al. (2014), el estado final del codificador $\mathbf{c} \in \mathbb{R}^d$ inicializa el decodificador GRU ($\mathbf{s}_0 = \mathbf{c}$) y se concatena con el embedding del token en cada paso de decodificación $t'$. Así, el decodificador nunca necesita dedicar parte de la capacidad de su estado a recordar $\mathbf{c}$.

<!--en:fd2a4ffc-->
::: {.slide title="Capacidad según la teoría de la información frente a almacenamiento aprendido"}

<!--en:a8009656-->
[Análisis por recuento de bits]{.kicker}

<!--en:cbb7359d-->
- **Bits del hardware frente a entropía de la cadena:** Un vector de dimensión $d = 64$ con elementos de tipo `float32` ocupa $2{,}048$ bits, mientras que las cadenas de $T \in \{8, 16, 64\}$ letras requieren solo $32, 64, 256$ bits, respectivamente (de $0.5$ a $4.0$ bits por número de punto flotante).

<!--en:73cd036c-->
- **Medición con teacher forcing:** Mide cuántos bits logra almacenar el descenso de gradiente en $\mathbf{c}$ sin que se acumulen los errores de decodificación.

<!--en:28518481-->
::: {.slide title="Capacidad empírica del estado según la longitud de la cadena y la anchura del estado"}

<!--en:51ab32f2-->
[Resultados del benchmark de inversión de cadenas]{.kicker}

<!--en:ed030305-->
Exactitud por letra con teacher forcing en $1{,}000$ cadenas nuevas tras $1{,}000$ pasos de AdamW (tamaño del lote $128$, dos semillas por celda, exactitud al azar $= 1/16 \approx 0.06$):

<!--en:55e06ecb-->
::: {.slide title="Por qué los estados recurrentes entrenados almacenan menos de 1 bit por número de punto flotante"}

<!--en:bc40f265-->
[Interpretación del cuello de botella]{.kicker}

<!--en:8773da3c-->
En la tabla de capacidad del estado para la inversión de cadenas destacan tres resultados cuantitativos:

<!--en:ab86072d-->
- **Caída brusca por encima de 0.5 bits por número de punto flotante:** Con una anchura de $d = 64$, la exactitud pasa de **$0.99$** con $T = 8$ ($0.5\text{ bits/float}$) a **$0.72\text{--}0.74$** con $T = 16$ ($1\text{ bit/float}$) y cae a **$0.26\text{--}0.27$** con $T = 64$ ($4\text{ bits/float}$).

<!--en:9cb80a0d-->
- **Un estado más ancho desplaza la curva hacia la derecha:** Al cuadruplicar la anchura del estado hasta $d = 256$, se mantiene una exactitud de **$0.99$** con $T = 16$ y se recupera aproximadamente la mitad de las letras ($0.50$-$0.51$) con $T = 64$.

<!--en:87372511-->
- **La exactitud cae incluso al aumentar la anchura en proporción a la longitud:** Con un número constante de letras por número de punto flotante del estado ($T/d = 1/8$), la exactitud para $T = 8$ y $d = 64$ alcanza $0.99$. Para $T = 32$ y $d = 256$, cae a $\sim 0.80$ porque los primeros caracteres deben conservarse a lo largo de $4\times$ el número de transiciones no lineales de la GRU.

<!--en:1742d396-->
::: {.slide title="Dos vías para superar el cuello de botella de un único vector"}

<!--en:b55f05af-->
[Alternativas de arquitectura]{.kicker}

<!--en:4dd601f2-->
- **Vía 1. Atención cruzada (cap. §{num:chap_transformers}):** Conserva los $T$ estados del codificador $[\mathbf{h}_1, \ldots, \mathbf{h}_T]$ y permite consultarlos de forma dinámica y exacta con un costo de memoria de $O(T)$.

<!--en:4d4d8d7b-->
- **Vía 2. Estados estructurados y matriciales (§§{sec_linear-recurrence}–§{num:sec_hybrids}):** Mantiene un estado de tamaño $O(1)$ durante la inferencia mediante barridos lineales paralelos, matrices clave-valor de $d_v \times d_k$ construidas con productos exteriores, borrado mediante la regla delta y arquitecturas híbridas con capas recurrentes y de atención en proporción 3:1.

<!--en:1d07be5f-->
::: {.slide title="Repaso de conceptos: métricas de n-gramas y presupuesto de bits del estado"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:d3534d8c-->
Responder estas tres preguntas para comprobar lo aprendido:

<!--en:eaae61c9-->
1. ¿Por qué BLEU por oración con $k = 4$ asigna exactamente $0.0$ a la versión casi correcta de seis palabras *we will visits our grandparents tomorrow*, aunque cinco de sus seis palabras son correctas?

<!--en:0786d398-->
2. ¿Por qué se evalúa con teacher forcing la exactitud al invertir cadenas cuando se mide la capacidad del estado $\mathbf{c}$ del codificador?

<!--en:465ff839-->
3. Si un codificador de anchura $64$ alcanza una exactitud del $100\%$ al invertir cadenas aleatorias de longitud $T = 8$ con un alfabeto de $16$ letras, ¿cuántos bits efectivos transmite por coordenada del estado?

<!--en:557b98b6-->
**Respuestas:**

<!--en:a282c88f-->
1. En una oración de seis palabras, todos los 4-gramas de palabras incluyen la palabra 3. Con la forma incorrecta *visits*, ningún 4-grama coincide con la referencia, por lo que $p_4 = 0$ y el producto se anula.

<!--en:3a57eec0-->
2. Cuando el decodificador usa sus propias predicciones como entrada, un solo token incorrecto en el paso $t'=1$ altera su trayectoria recurrente y distorsiona los pasos posteriores. Como las letras aleatorias son independientes, el teacher forcing no revela información sobre $y_{t'}$ y permite medir por separado lo que contiene $\mathbf{c}$.

<!--en:93f8978d-->
3. Cada letra aporta $\log_2 16 = 4$ bits, así que $8$ letras aportan $32$ bits repartidos entre $64$ números de punto flotante. Esto equivale a **$0.5\text{ effective bits per float}$** (de los $32$ bits que ocupa cada número).

<!--en:67fc34a4-->
::: {.slide title="Resumen: aprendizaje de secuencia a secuencia y capacidad del estado"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:48b1e2c3-->
| Componente o concepto | Forma matemática | Propiedad o limitación principal |

<!--en:b6e62c2c-->
| **Codificador** | $\mathbf{c} = f_{\text{enc}}(x_1, \ldots, x_T) \in \mathbb{R}^d$ | Comprime la secuencia de origen de longitud variable en un vector de tamaño fijo $\mathbf{c}$ |

<!--en:7e20f4e1-->
| **Decodificador autorregresivo** | $\prod_{t'=1}^{T'} P(y_{t'} \mid y_{<t'}, \mathbf{c})$ | Supone que $\mathbf{c}$ conserva toda la información de origen necesaria para generar la secuencia de destino |

<!--en:9188f53d-->
| **Métrica chrF** | $F_2 = \frac{5PR}{4P + R}$ para n-gramas de caracteres de órdenes $1\ldots 6$ | Robustez ante las variaciones flexivas y la tokenización, con puntuación parcial por coincidencias entre raíces |

<!--en:9b9ab70b-->
| **Métrica BLEU** | $\exp(\min(0, 1 - \ell_{\text{ref}}/\ell_{\text{cand}})) \prod_{n=1}^k p_n^{w_n}$ | Producto geométrico igual a $0$ por oración si algún orden cumple $p_n = 0$ |

<!--en:f9a6bfdb-->
| **Cuello de botella del vector de tamaño fijo** | $4T$ bits de una cadena aleatoria en $d$ números de punto flotante | La GRU entrenada almacena $< 1\text{ bit/float}$ (caída de exactitud $0.99 \to 0.26$ al aumentar la longitud, $T=8 \to 64$, con $d=64$) |

<!--en:9bd260f2-->
| **Soluciones arquitectónicas** | Atención cruzada (caché de tamaño $O(T)$) frente a estado matricial ($O(1)$) | La atención almacena todos los tokens. En §{sec_linear-recurrence}–§{num:sec_hybrids} se construyen estados de gran capacidad que se calculan con rapidez |
