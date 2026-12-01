<!--en:d7b95771-->
# Codificadores, decodificadores y atención cruzada

<!--en:f37e8b4d-->
Hasta aquí, cada pila de bloques Transformer que construimos funcionó como **decodificador causal** (véase la :numref:`sec_gpt`). Una máscara triangular limita la atención del token $i$ a las posiciones $j \le i$ del prefijo. Así obtenemos $T$ predicciones del siguiente token en paralelo en una sola pasada hacia adelante. El enmascaramiento causal es esencial al generar tokens uno a uno, porque los tokens futuros aún no existen en el momento de la inferencia. En otras tareas ya disponemos de la secuencia de entrada *completa*. Así ocurre al calcular el embedding de un documento para recuperarlo, clasificar tokens, codificar una oración de origen para traducirla o codificar una cuadrícula de parches de imagen (véase la :numref:`sec_vision-transformer`). En esos casos, impedir que la posición $i$ lea las posiciones $j > i$ descarta, en promedio, la mitad del contexto que la rodea.

<!--en:6c96e267-->
La configuración depende de qué tokens están disponibles al inicio del cálculo y de si la entrada y la salida pertenecen a la misma secuencia. Un mismo `TransformerBlock` (véase la :numref:`sec_transformer-block`) admite las tres configuraciones canónicas que muestra la :numref:`fig_three-wirings`:

<!--en:bff9b4da-->
1. **Solo codificador (autoatención bidireccional):** Cada token atiende a todos los tokens (`is_causal=False`). Así se obtiene en una sola pasada una representación contextual de toda la secuencia de entrada (BERT :cite:`Devlin.Chang.Lee.ea.2018`, RoBERTa :cite:`Liu.Ott.Goyal.ea.2019`, ViT :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`).

<!--en:cf4590ca-->
2. **Solo decodificador (autoatención causal):** Cada token atiende solo a sí mismo y a las posiciones anteriores (`is_causal=True`). De este modo, una sola pila homogénea de bloques permite tanto leer el prompt como generar tokens de forma autorregresiva (GPT, Llama 3, Qwen3).

<!--en:5eacca8b-->
3. **Codificador-decodificador (codificador bidireccional + decodificador causal con atención cruzada):** Un codificador bidireccional transforma la secuencia de origen $\mathbf{X}_{\textrm{src}}$ en representaciones contextuales $\mathbf{H}_{\textrm{enc}}$. Un decodificador causal genera la secuencia de destino $\mathbf{Y}_{\textrm{tgt}}$ token a token y consulta $\mathbf{H}_{\textrm{enc}}$ mediante **atención cruzada** (el Transformer original de 2017 :cite:`Vaswani.Shazeer.Parmar.ea.2017`, T5 :cite:`raffel2020exploring`, Whisper :cite:`radford2023whisper`).

<!--en:222e20ca-->
## Arquitecturas de solo codificador, de solo decodificador y de codificador-decodificador

<!--en:62475b2c-->
![Las tres configuraciones y sus patrones de atención. Las posiciones de consulta aumentan hacia abajo y las de clave hacia la derecha. Una celda coloreada indica que la consulta puede atender a esa clave. En la arquitectura de solo codificador, cada token atiende a todos los tokens. En la de solo decodificador, cada token atiende solo a sí mismo y a los tokens anteriores. En la de codificador-decodificador, los tokens de origen se atienden entre sí en ambos sentidos. Cada token de destino atiende a toda la secuencia de origen mediante atención cruzada (celdas claras) y a su propio pasado mediante atención causal. El tercer panel omite un detalle de la estructura. Las filas de origen y las de destino pertenecen a dos pilas distintas y cada bloque del decodificador lee la salida del último bloque del codificador.](../img/mdl-transformers-three-wirings.svg)

<!--en:7f349cdc-->
## Contexto bidireccional y predicción de tokens enmascarados

<!--en:523f954c-->
### Un codificador bidireccional

<!--en:07f8da1a-->
Al quitar la máscara causal de `d2l.TransformerBlock`, convertimos una pila causal en un **codificador del Transformer con autoatención bidireccional** (`TransformerEncoder`). Este recibe un lote (en inglés, batch) de identificadores de tokens y, opcionalmente, una máscara de relleno (en inglés, padding mask). A partir de esa entrada produce representaciones contextuales de forma $(B, n, d)$:

<!--en:9ad2ca11-->
### Función objetivo del modelado de lenguaje enmascarado (MLM)

<!--en:949e9a85-->
¿Por qué no podemos entrenar una pila bidireccional con la función objetivo para la predicción del siguiente token de la :numref:`sec_gpt`? El valor objetivo de la posición $t$ es el token $x_{t+1}$, que también es la entrada en la posición $t+1$. Sin máscara, basta un solo bloque para que la posición $t$ atienda a la posición $t+1$ y lea allí su propio valor objetivo, como muestra la :numref:`fig_mdl-transformers-leakage`. Así, predecir el siguiente token se reduce a copiarlo.

<!--en:c1768a8b-->
![Predicción del siguiente token en un solo bloque. Sin máscara, la posición 3 atiende a todas las entradas, incluido el token $x_4$, que es su propio valor objetivo. Con la máscara causal, solo lee las posiciones de la 1 a la 3.](../img/mdl-transformers-leakage.svg)

<!--en:4d28580d-->
El **modelado de lenguaje enmascarado** (en inglés, masked language modeling, MLM) se introdujo en **BERT** :cite:`Devlin.Chang.Lee.ea.2018` y sustituye la predicción del siguiente token por una tarea de completar huecos. Seleccionamos al azar un subconjunto de posiciones $M \subset \{1, \dots, n\}$ (por lo general, una fracción $p = 15\%$ de los tokens). Sustituimos cada $x_i$ ($i \in M$) por el identificador del token especial `<mask>` en la entrada alterada $\tilde{\mathbf{x}}$. Minimizamos la entropía cruzada al reconstruir los tokens originales *solo en las posiciones enmascaradas* $i \in M$:

<!--en:d0503cbc-->
Entrenamos un `MaskedLM` de 4 bloques que opera byte a byte ($d = 128, H = 4, L = 4$) con el mismo flujo de bytes de WikiText-103 que usamos en la :numref:`sec_gpt`. Reservamos el identificador de token `MASK = len(data.vocab)` ($256$) para `<mask>`:

<!--en:d6e9ceb4-->
### Pérdida según el contexto disponible

<!--en:df35f2b8-->
En la :numref:`subsec_gpt-rnn-baseline`, la pérdida de validación por posición de un modelo de lenguaje causal disminuía de forma monótona de izquierda ($t = 0$, un byte de contexto) a derecha ($t = T - 1$, todo el prefijo como contexto). ¿Qué forma tiene la curva `loss_by_position` de un `MaskedLM` bidireccional cuando evaluamos la pérdida de reconstrucción en cada posición de la ventana $t \in \{0, \dots, n-1\}$?

<!--en:45be31d4-->
La pérdida del codificador bidireccional describe una **curva de bañera (en forma de U)** simétrica. En cada posición interior hay contexto tanto a la izquierda como a la derecha, y la pérdida se sitúa aproximadamente entre 1.5 y 1.6 nats/byte. La pérdida solo aumenta en los dos extremos de la ventana ($t \approx 0$ y $t \approx n-1$, unos 2.4 nats/byte), donde el límite de la ventana deja fuera el contexto de uno de los lados. Al evaluar `model` en una oración con bytes enmascarados, vemos cómo el contexto de la derecha resuelve la ambigüedad sobre los bytes que faltan en el interior de la oración:

<!--en:6be38e71-->
## Atención cruzada en un codificador-decodificador

<!--en:dcb7753f-->
### Una tarea de secuencia a secuencia con alineación conocida

<!--en:2fed3239-->
Para estudiar un **codificador-decodificador** (véase el panel derecho de la :numref:`fig_three-wirings`) en un problema sencillo de alineación de secuencia a secuencia, lo entrenamos para invertir cadenas. Usamos un alfabeto de $V = 16$ letras (de `a` a `p`) y cadenas de longitud $T = 12$. Dada la cadena de origen $\mathbf{x} = (x_1, \dots, x_T)$, el decodificador recibe $\textrm{dec\_in} = (\texttt{<bos>}, x_T, x_{T-1}, \dots, x_2)$ y predice la cadena invertida $\mathbf{y} = (x_T, x_{T-1}, \dots, x_1)$:

<!--en:f7ac59b4-->
### El bloque del decodificador y `EncoderDecoder`

<!--en:d933bcc4-->
Un `DecoderBlock` intercala una subcapa de **atención cruzada** (`d2l.MultiHeadAttention`) entre la autoatención causal y la red prealimentada (FFN) con SwiGLU. En la atención cruzada, **las consultas proceden del decodificador** ($\mathbf{Q} = \textrm{Norm}(\mathbf{Y})\mathbf{W}_q \in \mathbb{R}^{B \times T_{\textrm{dec}} \times d}$), mientras que **las claves y los valores proceden de la salida del último bloque del codificador** ($\mathbf{K} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_k \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$, $\mathbf{V} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_v \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$). Como la secuencia de origen codificada $\mathbf{H}_{\textrm{enc}}$ ya está disponible en su totalidad antes de empezar la decodificación, la atención cruzada **no usa máscara causal**:

<!--en:6f59ba51-->
`EncoderDecoder` combina un `TransformerEncoder` con una pila de capas `DecoderBlock` y un cabezal de salida lineal. La llamada `decode(dec_in, enc)` recibe la salida del codificador, `enc`, ya calculada. Así, durante la generación autorregresiva, el codificador procesa la secuencia de origen **una sola vez** y se llama a `decode` en cada paso para predecir el siguiente token de destino:

<!--en:8c8eda23-->
### Entrenamiento y decodificación autorregresiva

<!--en:bc142ac2-->
Entrenamos `EncoderDecoder` durante 300 pasos con lotes aleatorios de 128 cadenas. Con la decodificación autorregresiva voraz (en inglés, greedy autoregressive decoding) de `reverse`, el modelo invierte sin errores casi todas las cadenas:

<!--en:baf87237-->
Durante la inferencia, `reverse(model, src)` codifica la secuencia de origen una sola vez y, a partir de `<bos>`, elige en cada paso el token de destino más probable. La predicción coincide exactamente con la cadena invertida en casi todas las $1{,}000$ cadenas aleatorias reservadas para la prueba:

<!--en:46139c86-->
### Interpretación de la alineación en la atención cruzada

<!--en:2d8e016e-->
Al invertir una cadena, en el paso $t$ de la decodificación se emite el token de origen que ocupa la posición $T - 1 - t$. ¿Deben entonces concentrarse los pesos de atención cruzada en la antidiagonal $(t, T - 1 - t)$ de la matriz? Comparemos el `EncoderDecoder` entrenado, con un bloque en el codificador y otro en el decodificador (`with` indica que el codificador tiene autoatención), con un modelo que difiere solo en el codificador. En ese segundo modelo, el codificador tiene únicamente embeddings (`without`), de modo que la posición $j$ solo puede contener información sobre el token de origen en la posición $j$:

<!--en:194e930b-->
Usamos seis semillas independientes para cada variante, tanto con autoatención en el codificador (`with`) como sin ella (`without`). De cada grupo mostramos el mapa de calor de los pesos de atención cruzada de la ejecución con menor alineación con la antidiagonal. Así comparamos la consulta directa por posición con el enrutamiento de la información a través de varias capas:

<!--en:2537faaf-->
Cuando el codificador carece de autoatención (`without`), la atención cruzada *debe* consultar directamente la antidiagonal $(t, T - 1 - t)$ para recuperar el token de origen de la posición $T - 1 - t$. Con autoatención bidireccional (`with`), las capas del codificador ya pueden redistribuir la información de origen entre posiciones antes de que la atención cruzada lea $\mathbf{H}_{\textrm{enc}}$. Esto ilustra un resultado conocido: en una red multicapa, los pesos de atención reflejan el enrutamiento de la información entre capas y son insuficientes por sí solos para atribuir directamente un token de salida a uno de entrada :cite:`Jain.Wallace.2019`.

<!--en:3877c146-->
## La atención cruzada como interfaz: cuellos de botella latentes de tamaño fijo

<!--en:a503eba4-->
La atención cruzada solo requiere que las consultas $\mathbf{Q} \in \mathbb{R}^{B \times M \times d}$ y los pares clave-valor $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{B \times N \times d}$ tengan la misma anchura $d$ en el eje de características. Por eso, la longitud $M$ de la secuencia que se procesa internamente puede ser independiente de la longitud $N$ de la entrada original (:numref:`fig_latent-bottleneck`).

<!--en:ba788cf6-->
![Cuello de botella latente con una entrada de longitud $N$, $M$ vectores latentes aprendidos, una anchura $d$ y $L$ bloques que procesan los vectores latentes. Cada vector latente lee toda la entrada (franja sombreada). Se muestra la lectura completa de uno de los vectores. El costo de mezclar la información es $O(MNd)$ para una lectura por atención cruzada y $O(M^2d)$ para cada capa posterior de autoatención entre vectores latentes. El costo total de la pila de bloques latentes es $O(LM^2d)$. Estas expresiones mantienen fijos el tamaño del lote, el número de cabezas y la anchura, y excluyen el costo de las proyecciones y las FFN.](../img/mdl-transformers-latent-bottleneck.svg)

<!--en:4a3c302e-->
En **Perceiver** :cite:`Jaegle.Gimeno.Brock.ea.2021` y en los remuestreadores multimodales de visión y lenguaje :cite:`alayrac2022flamingo`, un array de $M \ll N$ vectores latentes aprendidos $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ aporta las consultas para leer mediante atención cruzada una entrada de $N$ tokens $\mathbf{X} \in \mathbb{R}^{B \times N \times d}$. Esta lectura cuesta $O(M N d)$ operaciones. Después, $L$ bloques de autoatención procesan el array latente compacto de longitud $M$ en $O(L M^2 d)$ operaciones en lugar de $O(L N^2 d)$:

<!--en:8f2fe29d-->
## Elección entre las tres configuraciones

<!--en:6c2d164e-->
* La arquitectura de **solo codificador (`is_causal=False`)** da a cada token acceso a todo el contexto bidireccional en una sola pasada. Es la configuración habitual de las redes troncales para generar embeddings densos de texto, reordenar resultados por relevancia y clasificar por token. También es habitual en las redes troncales de visión no autorregresivas (:numref:`sec_vision-transformer`).

<!--en:0c7e1bbf-->
* La arquitectura de **solo decodificador (`is_causal=True`)** se entrena con el $100\%$ de los tokens de la secuencia mediante la predicción del siguiente token (frente al $15\%$ en el MLM). Usa la misma pila de capas, con los mismos parámetros y la misma caché KV, para procesar los prompts y las continuaciones generadas (:numref:`sec_kv-cache`). Por estas razones, es la arquitectura predominante en los modelos de lenguaje de propósito general.

<!--en:b699e535-->
* La arquitectura de **codificador-decodificador (con atención cruzada)** resulta especialmente útil cuando la entrada y la salida difieren en modalidad o longitud. Por ejemplo, Whisper convierte espectrogramas de voz en texto :cite:`radford2023whisper`. Otro ejemplo es la compresión de arrays de alta resolución de imágenes o de datos de sensores mediante una interfaz latente de tamaño fijo con atención cruzada (:numref:`fig_latent-bottleneck`).

<!--en:30ac03ff-->
## Resumen

<!--en:aca49938-->
El mismo `TransformerBlock` se puede configurar como **codificador bidireccional** (`is_causal=False`), **decodificador causal** (`is_causal=True`) o **codificador-decodificador con atención cruzada** (:numref:`fig_three-wirings`). Con la autoatención sin máscara, cada posición puede acceder al token que debe predecir. Por eso, los codificadores bidireccionales se entrenan mediante **modelado de lenguaje enmascarado (MLM)** (:eqref:`eq_mlm`). En el experimento, la curva `loss_by_position` resultante es simétrica y tiene forma de U a lo largo de la ventana. En un **codificador-decodificador**, cada `DecoderBlock` aplica autoatención causal a la secuencia de destino, seguida de **atención cruzada** (las consultas del decodificador atienden a las claves y los valores del codificador) y de una FFN que actúa por posición. Así, el codificador procesa la secuencia de origen una sola vez y el decodificador genera la secuencia de destino de forma autorregresiva. En términos más generales, la atención cruzada con $M \ll N$ vectores latentes de consulta aprendidos (`PerceiverEncoder`) comprime una entrada de $N$ tokens en un cuello de botella de $M$ tokens latentes. El costo de mezclar la información, incluida la autoatención posterior en los bloques latentes, es $O(M N d + L M^2 d)$ (:numref:`fig_latent-bottleneck`).

<!--en:2294243a-->
## Ejercicios

<!--en:2415ae1a-->
1. **Regla de enmascaramiento 80 / 10 / 10 de BERT.** `mask_tokens` sustituye el byte de cada posición seleccionada (el $15\%$ de los bytes) por `<mask>`. Como `<mask>` nunca aparece durante el ajuste fino ni durante la inferencia, :citet:`Devlin.Chang.Lee.ea.2018` sustituyen el token seleccionado por `<mask>` en el $80\%$ de los casos. En otro $10\%$ de los casos lo sustituyen por un token del vocabulario elegido mediante muestreo uniforme. En el $10\%$ restante conservan el token original. Implemente esta regla 80 / 10 / 10 en `mask_tokens`. Explique por qué conservar el $10\%$ de los tokens seleccionados sin enmascarar y sustituir otro $10\%$ por tokens aleatorios obliga al codificador a mantener representaciones fieles tanto para los tokens *sin enmascarar* como para los tokens `<mask>`.
   :exlabel:`ex_encdec-masking-recipe`

<!--en:bf5e822e-->
2. **Máscaras de relleno en lotes de secuencia a secuencia con longitudes variables.** Cuando un lote contiene cadenas de origen de longitudes $(s_1, \dots, s_B) \le S$ y cadenas de destino de longitudes $(t_1, \dots, t_B) \le T_{\textrm{dec}}$, se necesitan tres máscaras booleanas. Son (a) una máscara de relleno de forma $(B, 1, S, S)$ para el codificador, (b) una máscara de forma $(B, 1, T_{\textrm{dec}}, T_{\textrm{dec}})$ que combine la máscara causal y la de relleno del decodificador y (c) una máscara rectangular de forma $(B, 1, T_{\textrm{dec}}, S)$ que oculte el relleno de la secuencia de origen en la atención cruzada. Escriba una función auxiliar `make_seq2seq_masks(src_len, tgt_len, S, T_dec)` que construya las tres máscaras. Compruebe que añadir tokens de relleno al final de `src` en `EncoderDecoder` deja intactos los logits del decodificador en las posiciones sin relleno.
   :exlabel:`ex_encdec-padding`

<!--en:546c2212-->
3. **Variación de la fracción de enmascaramiento $p$ en el MLM.** Entrene `MaskedLM` durante 2000 pasos con cada una de las fracciones de enmascaramiento $p \in \{0.05, 0.15, 0.30, 0.50\}$. Evalúe los cuatro modelos con el mismo conjunto de validación, con $p = 0.15$, mediante `masked.val_dataloader()`. ¿Cómo afecta $p$ al equilibrio entre el número de señales de gradiente que aporta la supervisión en cada lote y la cantidad de contexto intacto disponible alrededor de cada posición enmascarada?

<!--en:694750dc-->
4. **Sentido directo e inverso del tiempo en modelos causales y bidireccionales.** Un modelo de lenguaje causal procesa el texto de izquierda a derecha ($x_1 \to x_n$). Invierta el orden de los bytes de cada ventana de `WikiText103` para que un modelo causal prediga de derecha a izquierda ($x_n \to x_1$). Entrénelo durante 1000 pasos y compare su pérdida de validación media por byte y su curva `loss_by_position` con las del modelo causal de izquierda a derecha y las del `MaskedLM` bidireccional. ¿Por qué la log-verosimilitud conjunta total $\sum_{t=1}^n \log P(x_t \mid \textrm{past})$ es, en teoría, invariante al invertir el orden temporal de la factorización? ¿De dónde proviene la ventaja del modelo bidireccional frente a los modelos que procesan el texto en un solo sentido?
   :exlabel:`ex_encdec-times-arrow`

<!--en:3b90a346-->
5. **Comparación de la alineación por contenido y por posición en la atención cruzada.** En el experimento de inversión de cadenas, cualquier letra de una cadena aleatoria puede repetirse, por lo que se necesita la posición para distinguir las apariciones de una misma letra. Modifique `sample_batch` para que cada cadena de longitud 12 sea una permutación aleatoria de 12 letras *distintas*. Elimine el término posicional de la pasada hacia adelante del codificador y entrene `EncoderDecoder`. ¿Por qué un codificador de 1 capa sin embeddings posicionales falla al invertir cadenas incluso cuando las 12 letras son distintas? ¿Por qué, en cambio, sí se puede resolver la tarea de ordenar las letras de entrada alfabéticamente (`a..p`) sin embeddings posicionales en el codificador?
   :exlabel:`ex_encdec-depth-heads`

<!--en:a50359ab-->
6. **Inversión de cadenas con Perceiver IO en una tarea de secuencia a secuencia.** Perceiver IO :cite:`Jaegle.Borgeaud.Alayrac.ea.2022` combina un `PerceiverEncoder` ($M$ consultas latentes aprendidas que atienden a la entrada de $N$ tokens) con un **decodificador** de atención cruzada. En el decodificador, los $N_{\textrm{out}}$ embeddings posicionales de destino $\mathbf{Q}_{\textrm{out}} \in \mathbb{R}^{N_{\textrm{out}} \times d}$ sirven de consultas para leer mediante atención cruzada los $M$ vectores latentes $\mathbf{Z}^{(L)} \in \mathbb{R}^{B \times M \times d}$. Implemente un `PerceiverAutoencoder` que codifique una cadena de 12 letras en $M \in \{2, 4, 8, 12\}$ vectores latentes ($d = 128$) y decodifique la cadena invertida en una sola pasada de lectura en paralelo mediante atención cruzada. ¿Cómo varía la exactitud de la inversión de cadenas con el tamaño $M$ del cuello de botella?
   :exlabel:`ex_encdec-perceiver-reversal`

<!--en:34839f7f-->
[Discusiones](https://d2l.discourse.group/t/36777)

<!--en:6048b93f-->
Codificadores bidireccionales, arquitecturas codificador-decodificador y atención cruzada<br>**tres configuraciones de bloques · modelado de lenguaje enmascarado · atención cruzada de secuencia a secuencia · cuellos de botella latentes de Perceiver**

<!--en:8cdd20b6-->
::: {.slide title="Por qué perjudica el enmascaramiento causal cuando se dispone de toda la entrada"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:4999b5af-->
- **Desambiguación al completar un hueco:** En `Homarus gammarus, known as _he European lobster`, el prefijo `known as ` admite cientos de continuaciones. Con el contexto de la derecha `he European`, `t` es, con diferencia, el candidato más probable para el byte que falta (probabilidad del $96\text{--}97\%$).

<!--en:37481860-->
- **Ventaja del contexto a ambos lados:** En las ventanas de bytes de WikiText-103, la pérdida al reconstruir un byte enmascarado baja de **$\sim 2.4\text{ nats}$** en los extremos, con contexto a un solo lado, a **$\approx 1.55\text{ nats}$** en el interior, con contexto a ambos lados.

<!--en:9dbc3829-->
::: {.slide title="Un bloque Transformer, tres configuraciones canónicas"}

<!--en:161e9166-->
[Clasificación de las arquitecturas]{.kicker}

<!--en:e2a20ee6-->
- **1. Solo codificador (`is_causal=False`):** En una sola pasada bidireccional, cada token atiende a todos los tokens en cada una de las $L$ capas (BERT, RoBERTa, ViT).

<!--en:38126379-->
- **2. Solo decodificador (`is_causal=True`):** Cada token atiende solo a las posiciones $j \le i$. Una misma pila homogénea de bloques se encarga de leer el prompt y de generar tokens (GPT, Llama 3, Qwen3).

<!--en:afac055b-->
- **3. Codificador-decodificador:** Un codificador bidireccional transforma la secuencia de origen según $\mathbf{X}_{\text{src}} \to \mathbf{H}_{\text{enc}}$. Un decodificador causal genera $\mathbf{Y}_{\text{tgt}}$ mientras lee $\mathbf{H}_{\text{enc}}$ mediante **atención cruzada** (Transformer de 2017, T5, Whisper).

<!--en:e4c10e20-->
::: {.slide title="Un codificador bidireccional sin máscara causal" only="pytorch"}

<!--en:0cc5f3e5-->
[Implementación del codificador]{.kicker}

<!--en:5f2336b2-->
Al quitar la máscara triangular de `d2l.TransformerBlock`, se convierte una pila causal en un codificador bidireccional, `TransformerEncoder`. Este recibe un lote de identificadores de tokens de forma $(B, n)$ y produce representaciones contextuales bidireccionales en $\mathbb{R}^{B \times n \times d}$:

<!--en:97508c8c-->
Cada vector de salida $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ resume toda la secuencia desde la perspectiva de la posición $i$. Para obtener un único embedding de dimensión fija por documento, se aplica pooling por media o se toma el vector de índice 0.

<!--en:0f63717e-->
::: {.slide title="Un codificador bidireccional sin máscara causal" only="jax"}

<!--en:0cc5f3e5-2-->
[Implementación del codificador]{.kicker}

<!--en:5f2336b2-2-->
Al quitar la máscara triangular de `d2l.TransformerBlock`, se convierte una pila causal en un codificador bidireccional, `TransformerEncoder`. Este recibe un lote de identificadores de tokens de forma $(B, n)$ y produce representaciones contextuales bidireccionales en $\mathbb{R}^{B \times n \times d}$:

<!--en:97508c8c-2-->
Cada vector de salida $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ resume toda la secuencia desde la perspectiva de la posición $i$. Para obtener un único embedding de dimensión fija por documento, se aplica pooling por media o se toma el vector de índice 0.

<!--en:caa34b13-->
::: {.slide title="Por qué falla la predicción del siguiente token al entrenar un codificador bidireccional"}

<!--en:121d0f94-->
[Riesgo de fuga de información]{.kicker}

<!--en:1c3bfe33-->
- **Fuga directa en la capa 1:** La consulta $t$ atiende directamente a la clave $t+1$ y copia el embedding del token objetivo $\mathbf{e}_{x_{t+1}}$ en $\mathbf{h}_t^{(1)}$.

<!--en:d918912f-->
- **Fuga en varios saltos en la capa 2:** Aunque se enmascarara $(t, t+1)$, la consulta $t$ de la capa 2 podría atender a la posición $t+2$ (o $t-1$), que ya leyó $x_{t+1}$ en la capa 1.

<!--en:ba91b82b-->
- **Regla:** En la entrada, cada token objetivo $x_i$ ($i \in \mathcal{M}$) debe sustituirse por `<mask>` antes de la capa 1.

<!--en:938f758a-->
::: {.slide title="Modelado de lenguaje enmascarado (MLM)"}

<!--en:270c247e-->
[Preentrenamiento bidireccional]{.kicker}

<!--en:ad1ada60-->
En **BERT** (Devlin et al., 2018) se introdujo el **modelado de lenguaje enmascarado**. Se selecciona al azar un subconjunto de posiciones $\mathcal{M} \subset \{1, \dots, n\}$ (cada posición se elige con probabilidad $p = 0.15$). Se sustituye cada $x_i$ ($i \in \mathcal{M}$) por el identificador del token especial `<mask>` en $\tilde{\mathbf{x}}$ y se calcula la entropía cruzada *solo* en el subconjunto enmascarado $\mathcal{M}$:

<!--en:89fea7c4-->
- **Enmascaramiento de etiquetas (`-100`):** Las posiciones sin enmascarar ($i \notin \mathcal{M}$, el $85\%$ de los tokens) reciben la etiqueta objetivo `-100`. Así aportan contexto sin añadir a la pérdida términos que se resolverían con una simple copia.

<!--en:8d8f3462-->
- **Compromiso en la eficiencia muestral:** En cada ventana de entrenamiento, solo el $15\%$ de los tokens aporta supervisión (unos $10$ bytes de $64$), frente al $100\%$ en un GPT causal.

<!--en:ac3a6af9-->
::: {.slide title="Curva de pérdida en forma de U según la posición en la ventana"}

<!--en:68ad9631-->
[Ventaja del contexto a ambos lados]{.kicker}

<!--en:0eebc105-->
Al evaluar el `MaskedLM` de 4 bloques entrenado byte a byte en cada posición $t \in \{0, \dots, 63\}$ de la ventana, se obtiene una curva muy distinta de la curva monótonamente decreciente de un modelo causal:

<!--en:0b203097-->
- **Perfil simétrico de bañera (en forma de U):** Las posiciones interiores ($t \in [16, 47]$) tienen contexto a ambos lados. La pérdida media se mantiene en **$\approx 1.55\text{ nats/byte}$** (exactitud por byte de $\approx 53\%$).

<!--en:f174e77c-->
- **Aumento de la pérdida en los extremos $t = 0$ y $t = 63$:** En ambos extremos de la ventana se pierde el contexto de un lado y la pérdida sube a **$2.36\text{--}2.44\text{ nats/byte}$**. Disponer de contexto a ambos lados reduce la pérdida en $\sim 0.85\text{-nat}$.

<!--en:3426b424-->
::: {.slide title="Cómo aclara el contexto de la derecha qué byte falta"}

<!--en:4c18e4bc-->
[Prueba cualitativa]{.kicker}

<!--en:c0941cc5-->
- Al enmascarar bytes individuales en `'Homarus gammarus , known as the European lobster'`, se observa cómo la atención bidireccional combina las restricciones ortográficas que impone el contexto a ambos lados:

<!--en:44b657f1-->
- En la posición 28 (`known as _he European`), el codificador asigna una probabilidad del $96\text{--}97\%$ a `'t'`. En la posición 22 (`kno_n as`), asigna una probabilidad del $47\text{--}66\%$ a `'w'`.

<!--en:2fbf75f5-->
::: {.slide title="Cómo aclara el contexto de la derecha qué byte falta (cont.)"}

<!--en:4c18e4bc-2-->
[Prueba cualitativa]{.kicker}

<!--en:e74d86d3-->
La prueba enmascara un byte cada vez y muestra los tres candidatos que el codificador considera más probables:

<!--en:d1b9c804-->
::: {.slide title="Alineación de secuencia a secuencia: inversión de cadenas"}

<!--en:c119ee6c-->
[Benchmark del codificador-decodificador]{.kicker}

<!--en:943ce95e-->
- **Entrada del decodificador con teacher forcing (`dec_in`):** Se antepone `<bos>` (`id = 16`) y se desplaza la cadena objetivo invertida una posición a la derecha. Con la entrada `dec_in` $= (\texttt{<bos>}, x_T, \dots, x_2)$, el decodificador predice `tgt` $= (x_T, \dots, x_1)$.

<!--en:b08140a8-->
- **Alineación exacta de referencia:** Para generar el token de destino en la posición $t$, el decodificador necesita la información del token de origen en la posición $T - 1 - t$ (es decir, $x_{T - t}$). Esta correspondencia sigue la **antidiagonal** $(t, T - 1 - t)$.

<!--en:a3291564-->
::: {.slide title="Alineación de secuencia a secuencia: inversión de cadenas (cont.)"}

<!--en:c119ee6c-2-->
[Benchmark del codificador-decodificador]{.kicker}

<!--en:954cf6d9-->
Al muestrear un lote, se generan las cadenas de origen, sus versiones invertidas como cadenas objetivo y la entrada desplazada del decodificador:

<!--en:7733238a-->
::: {.slide title="El bloque del decodificador con una subcapa de atención cruzada"}

<!--en:f48e9797-->
[Estructura del bloque del decodificador]{.kicker}

<!--en:3d11f1ea-->
- Cada `DecoderBlock` contiene **tres** subcapas residuales con normalización previa que procesan el flujo de destino $\mathbf{X} \in \mathbb{R}^{B \times T_{\text{dec}} \times d}$. La subcapa de atención cruzada recibe además la secuencia de origen codificada $\mathbf{H}_{\text{enc}} \in \mathbb{R}^{B \times T_{\text{src}} \times d}$:
  $$\mathbf{U} = \mathbf{X} + \mathrm{SelfAttn}_{\mathrm{causal}}(\mathrm{Norm}_1(\mathbf{X}))$$
  $$\mathbf{V} = \mathbf{U} + \mathrm{CrossAttn}(\mathrm{Norm}_2(\mathbf{U}), \mathbf{H}_{\mathrm{enc}}, \mathbf{H}_{\mathrm{enc}})$$
  $$\mathbf{Y} = \mathbf{V} + \mathrm{FFN}(\mathrm{Norm}_3(\mathbf{V}))$$

<!--en:d1eac44d-->
::: {.slide title="Implementación de DecoderBlock" only="pytorch"}

<!--en:ce0f4436-->
[Implementación]{.kicker}

<!--en:89cbcf40-->
`self_attention` usa una máscara causal para limitar la atención al prefijo de destino. `cross_attention` atiende a toda la secuencia de origen codificada `enc` y solo admite como restricción la máscara de relleno opcional de origen `cross_mask`:

<!--en:801e2e2d-->
Durante la inferencia autorregresiva, tanto `enc = self.encoder(src)` como sus proyecciones de claves y valores para la atención cruzada dependen solo de la secuencia de origen. Por tanto, se pueden calcular **una vez por prompt** y almacenar en caché. Por simplicidad, `reverse` recalcula las proyecciones en cada paso. Solo el codificador se ejecuta una vez.

<!--en:cbcbbb49-->
::: {.slide title="Implementación de DecoderBlock" only="jax"}

<!--en:ce0f4436-2-->
[Implementación]{.kicker}

<!--en:89cbcf40-2-->
`self_attention` usa una máscara causal para limitar la atención al prefijo de destino. `cross_attention` atiende a toda la secuencia de origen codificada `enc` y solo admite como restricción la máscara de relleno opcional de origen `cross_mask`:

<!--en:801e2e2d-2-->
Durante la inferencia autorregresiva, tanto `enc = self.encoder(src)` como sus proyecciones de claves y valores para la atención cruzada dependen solo de la secuencia de origen. Por tanto, se pueden calcular **una vez por prompt** y almacenar en caché. Por simplicidad, `reverse` recalcula las proyecciones en cada paso. Solo el codificador se ejecuta una vez.

<!--en:c4cc0fbc-->
::: {.slide title="Entrenamiento y decodificación voraz para invertir cadenas"}

<!--en:7c2cac5e-->
[Modelo de secuencia a secuencia de extremo a extremo]{.kicker}

<!--en:01bb59df-->
Al entrenar `EncoderDecoder` con 1 bloque y un nuevo lote aleatorio de $128$ cadenas en cada paso, la entropía cruzada baja de $\ln 16 \approx 2.77\text{ nats}$ a $0.002\text{ nats}$ en $300$ pasos. El modelo alcanza un $100\%$ de coincidencias exactas en $1{,}000$ cadenas reservadas para la prueba:

<!--en:0b5b3852-->
::: {.slide title="Composición de máscaras en las tres capas de atención"}

<!--en:1c82926c-->
[Reglas de enmascaramiento]{.kicker}

<!--en:ba807f98-->
- **1. Autoatención del codificador $(S \times S)$:** Máscara de relleno de la secuencia de origen ($j < s_b$)

<!--en:ca4a7f7f-->
- **2. Autoatención del decodificador $(T_{\text{dec}} \times T_{\text{dec}})$:** Máscara causal triangular inferior $\land$ máscara de relleno de la secuencia de destino

<!--en:88ab4966-->
- **3. Atención cruzada $(T_{\text{dec}} \times S)$:** Se usa **solo** la máscara de relleno de origen. Nunca se aplica una máscara causal, porque el token de destino en $t = 0$ debe poder leer de inmediato el último token de origen. Si la secuencia ocupa toda la ventana, ese token está en la posición $S - 1$.

<!--en:47901212-->
::: {.slide title="¿Los pesos de atención cruzada indican a qué tokens se atribuye la salida?"}

<!--en:9b60c60d-->
[Riesgo de interpretación errónea]{.kicker}

<!--en:1168a659-->
- **Sin autoatención en el codificador (`without`, mapa de calor de la derecha):** La posición $j$ del codificador solo contiene información del token $x_j$. Por eso, el peso máximo de la atención cruzada cae exactamente en la antidiagonal $(t, T-1-t)$ en el $100\%$ de las filas.

<!--en:8289abf2-->
- **Con autoatención en el codificador (`with`, mapa de calor de la izquierda):** Ambas variantes alcanzan una exactitud del $99.9\text{--}100\%$ al invertir cadenas. En la variante con autoatención, el peso máximo puede caer en la antidiagonal en apenas un $15\%\text{--}17\%$ de las filas, porque la capa de autoatención del codificador ya puede reordenar o combinar la información de los tokens entre posiciones.

<!--en:8baa5017-->
::: {.slide title="La atención cruzada como cuello de botella latente de tamaño fijo"}

<!--en:05922e76-->
[Arquitectura de Perceiver]{.kicker}

<!--en:44e68c32-->
- **Longitud de salida independiente de la longitud de entrada $N$:** En `CrossAttn`, el número de **consultas $M$** determina la longitud de la secuencia de salida, sea cual sea el número de **pares clave-valor $N$**.

<!--en:15e90338-->
- **Perceiver (Jaegle et al., 2021):** Usa $M \ll N$ vectores de consulta latentes aprendidos $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ para leer una entrada de $N$ tokens mediante atención cruzada en tiempo **$O(M N d)$**. Después aplica $L$ bloques de autoatención al array latente corto en tiempo **$O(L M^2 d)$**. Así elimina el cuello de botella de $O(L N^2 d)$.

<!--en:ffd2b380-->
::: {.slide title="Implementación de PerceiverEncoder en diez líneas" only="pytorch"}

<!--en:cdeef85c-->
[Código del cuello de botella latente]{.kicker}

<!--en:c99ec4e2-->
::: {.slide title="Implementación de PerceiverEncoder en diez líneas" only="jax"}

<!--en:cdeef85c-2-->
[Código del cuello de botella latente]{.kicker}

<!--en:9290867c-->
::: {.slide title="Elección entre las tres configuraciones en sistemas actuales"}

<!--en:79da16e4-->
[Guía para elegir la arquitectura]{.kicker}

<!--en:1208c7fa-->
- **Solo codificador:** Contexto completo a ambos lados en una sola pasada paralela (embeddings, modelos de reordenamiento, ViT)

<!--en:57efd542-->
- **Solo decodificador:** Calcula puntuaciones para el $100\%$ de los tokens en cada pasada con una pila unificada y una caché KV.

<!--en:7a411dc2-->
- **Codificador-decodificador:** Codifica una señal de origen larga una sola vez y decodifica secuencias de destino compactas mediante atención cruzada (transcripción de voz con Whisper, remuestreadores Perceiver).

<!--en:089fe715-->
::: {.slide title="Repaso de conceptos: enmascaramiento, complejidad y elección de configuración"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:6d48d68f-->
Responder a estas tres preguntas sobre las arquitecturas:

<!--en:64f43024-->
1. **Recuento de puntuaciones en Perceiver:** Un array de audio o de imagen contiene $N = 8{,}192$ tokens. Un `PerceiverEncoder` usa $M = 64$ vectores latentes aprendidos y $L = 6$ bloques de autoatención entre esos vectores. ¿Cuántos pares de consulta y clave se puntúan por cabeza en Perceiver y cuántos en un codificador de 6 capas con autoatención completa?

<!--en:2c2052fc-->
2. **Almacenamiento en caché en la atención cruzada:** Al decodificar de forma autorregresiva $T_{\text{dec}} = 100$ tokens de destino a partir de una secuencia de origen ya codificada de longitud $T_{\text{src}} = 1{,}000$, ¿cuántas veces se calculan las proyecciones de claves y valores de la atención cruzada $\mathbf{H}_{\text{enc}}\mathbf{W}_k, \mathbf{H}_{\text{enc}}\mathbf{W}_v$?

<!--en:8ef5f784-->
3. **Elección de arquitectura:** Se necesita representar $50\text{ million}$ descripciones de productos mediante vectores de dimensión $768$ para buscar los vecinos más cercanos. ¿Qué arquitectura conviene elegir y por qué?

<!--en:557b98b6-->
**Respuestas:**

<!--en:2fc3049d-->
1. **Codificador con autoatención completa:** $6 \times 8192^2 \approx \mathbf{4.03 \times 10^8}$ pares de consulta y clave por cabeza. **Perceiver:** $64 \times 8192 + 6 \times 64^2 = 524{,}288 + 24{,}576 \approx \mathbf{5.49 \times 10^5}$ pares por cabeza (**$734\times$ menos**).

<!--en:8dadebd0-->
2. **Una sola vez** si las proyecciones se almacenan en caché justo al terminar la codificación, porque $\mathbf{H}_{\text{enc}}$ permanece constante mientras se generan los tokens de destino (un bucle directo como el de `reverse` vuelve a calcular las proyecciones en cada paso).

<!--en:cad42121-->
3. **Solo codificador:** Cada token dispone de todo el contexto bidireccional. El embedding de cada descripción se obtiene en una sola pasada hacia adelante en paralelo, sin bucle de decodificación autorregresiva.

<!--en:80e112eb-->
::: {.slide title="Resumen: codificadores, decodificadores y atención cruzada"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:d63ef6ea-->
- **Codificador bidireccional + MLM:** La autoatención sin máscara lee todo el contexto a la izquierda y a la derecha. Sustituir el $15\%$ de los tokens por `<mask>` evita la fuga de información del valor objetivo.

<!--en:5ec3ebfa-->
- **Atención cruzada:** Conecta dos pilas separadas, la de origen y la de destino ($\mathbf{Q}$ proviene de la pila de destino y $\mathbf{K}, \mathbf{V}$ provienen de $\mathbf{H}_{\text{enc}}$).

<!--en:7a591657-->
- **Cuello de botella latente de Perceiver:** $M \ll N$ consultas aprendidas reducen el costo de la atención de $O(L N^2 d)$ a $O(M N d + L M^2 d)$.
