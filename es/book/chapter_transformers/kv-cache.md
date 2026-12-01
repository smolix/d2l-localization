<!--en:4ebbe344-->
# La caché KV y la reducción de su tamaño

<!--en:a53c9ef7-->
Veamos en detalle qué hace `GPT.generate` (véase la :numref:`subsec_gpt-sampling`) en el paso de decodificación $t$. Para muestrear el token $t+1$, ejecuta una pasada hacia adelante (en inglés, forward pass) completa sobre todo el prefijo $x_{1:t}$ de longitud $t$. Lee solo el último vector de logits $\mathbf{z}_t \in \mathbb{R}^V$ y añade $x_{t+1}$ al prefijo. En el paso $t+1$, vuelve a pasar $x_{1:t+1}$ por los $L$ bloques. Como la matriz de atención causal es triangular inferior, en cada capa la representación de la posición $s \le t$ depende solo de los tokens $1, \dots, s$. Por tanto, al volver a calcular las claves y los valores de las posiciones $1, \dots, t-1$ en el paso $t$, obtenemos exactamente los mismos tensores que en el paso $t-1$. Al generar $T$ tokens, este cálculo redundante hace pasar $O(T^2)$ tokens por las matrices de pesos cuando bastaría con $T$.

<!--en:c3194b5d-->
Al guardar las claves y los valores de los tokens anteriores en una **caché KV** (en inglés, key-value cache), eliminamos esta redundancia (véase la :numref:`fig_kv-cache`). En el paso $t$, cada capa proyecta solo el nuevo token $x_t$ para obtener $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$. Después escribe $(\mathbf{k}_t, \mathbf{v}_t)$ en la casilla $t$ de un búfer reservado de antemano y calcula la atención de la consulta $\mathbf{q}_t$ sobre el prefijo almacenado en caché $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$.

<!--en:1062e509-->
Sin embargo, al eliminar las operaciones de punto flotante redundantes (en inglés, floating-point operations, FLOPs), quedan al descubierto las dos limitaciones del hardware que forman el cuello de botella, **la capacidad de memoria y el ancho de banda de memoria**. Durante la decodificación de un token por paso, generar cada token exige leer de la memoria de alto ancho de banda (HBM) de la GPU tanto los pesos del modelo como toda la caché KV para calcular unos pocos productos matriz-vector. Con contextos largos o lotes (en inglés, batches) grandes, la caché KV llega a ocupar decenas de gigabytes y limita el throughput de la decodificación. En la primera mitad de esta sección implementamos la pasada hacia adelante con caché y usamos el modelo roofline del hardware para analizar el **prefill**, la **decodificación** y el **procesamiento por lotes** (en inglés, batching). En la segunda mitad (véase la :numref:`sec_kv-cache-reduction`) comprimimos la caché KV en sus tres dimensiones. Reducimos el número de cabezas con **GQA/MQA**, la anchura de los canales con **proyecciones de rango bajo de claves y valores** y la longitud de secuencia con **ventanas deslizantes con sumideros de atención** (en inglés, attention sinks).

<!--en:f6154d1c-->
## Del cálculo repetido al almacenamiento en caché

<!--en:27b3595e-->
![Un paso de decodificación en la posición $t$. La generación directa vuelve a calcular todas las claves, todos los valores y todas las filas de puntuaciones del prefijo, pero luego solo usa la última fila. Con una caché KV, en cada paso se leen de memoria las claves y los valores anteriores y solo se calculan una clave, un valor y una fila de puntuaciones nuevos.](../img/mdl-transformers-kv-cache.svg)

<!--en:91a2b96a-->
### La pasada hacia adelante con caché

<!--en:f1eb1560-->
¿Por qué guardamos en caché las claves y los valores $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ de cada bloque en vez de las consultas $\mathbf{Q}_{1:t}$ o los estados residuales $\mathbf{H}_{1:t}$? Con el enmascaramiento causal, la consulta $\mathbf{q}_s$ ($s < t$) se usa solo al emitir el token $s+1$ y nunca se vuelve a usar. Además, guardamos en caché las claves $\mathbf{k}_s$ *tras aplicar RoPE* y los valores $\mathbf{v}_s$, ambos de forma $(B, H_{\textrm{kv}}, 1, d_h)$. Así nunca tenemos que volver a proyectar los tokens anteriores con $\mathbf{W}_k, \mathbf{W}_v$ ni a aplicar la rotación de RoPE a sus claves.

<!--en:d56be464-->
`init_cache` reserva de antemano la memoria para los búferes de claves y valores `ks, vs`, de forma $(B, H_{\textrm{kv}}, T_{\max}, d_h)$, para cada uno de los $L$ bloques y los inicializa en cero. La :numref:`fig_mdl-transformers-kv-buffer` muestra uno de estos búferes durante la generación. Las casillas anteriores a la posición $t$ ya están ocupadas. En el paso actual se escribe en la casilla $t$. Las restantes siguen en cero y la máscara las oculta.

<!--en:a47f30bc-->
![Búfer de la caché de un bloque durante el paso correspondiente a la posición $t$ (una secuencia, una cabeza de claves y valores). Las casillas $0, \dots, t-1$ contienen las claves y los valores de los pasos anteriores. En este paso se escriben $\mathbf{k}_t$ y $\mathbf{v}_t$ en la casilla $t$. Las casillas posteriores a $t$ siguen en cero y la máscara las oculta, por lo que la consulta $t$ atiende a las casillas $0, \dots, t$.](../img/mdl-transformers-kv-buffer.svg)

<!--en:718cb812-->
`forward_cached(model, X, ks, vs, t)` procesa una rebanada `X` de $n$ tokens nuevos a partir de la posición `t` (pasa `offset=t` a RoPE o selecciona `pos_emb[t:t+n]`). Escribe las claves y los valores de esos tokens en `[:, :, t:t+n, :]` y calcula la atención sobre `[:, :, :t+n, :]`:

<!--en:b5e297bb-->
Con `forward_cached`, `generate_cached` divide la generación en dos etapas. (1) El **prefill** procesa todo el prompt de longitud $T_p$ en paralelo en una sola llamada (`t = 0, n = T_p`). (2) La **decodificación** procesa un token recién muestreado por paso (`n = 1` con desplazamiento `t = T_p, T_p+1, ...`):

<!--en:3cc1ed95-->
### Comprobación de la equivalencia exacta

<!--en:55fda0b8-->
Antes de medir el tiempo de ejecución de `generate_cached`, comprobamos que procesar el prompt en la etapa de prefill y avanzar después un token por paso con la caché produce **exactamente los mismos logits** (salvo por el redondeo de punto flotante, $\sim 10^{-6}$) que ejecutar `model(X)` sobre la secuencia completa de una sola vez. Lo comprobamos tanto con `pos='rope'` como con `pos='learned'`:

<!--en:a5cbd2bb-->
Creamos un `GPT` de 3 bloques para cada uno de los dos tipos de embeddings posicionales, rotatorios (`pos='rope'`) y absolutos aprendidos (`pos='learned'`). En la etapa de prefill procesamos los primeros $16$ tokens de una secuencia de $48$ tokens en una sola llamada. Recorremos las $32$ posiciones restantes un token por paso y medimos la diferencia absoluta máxima respecto a la pasada hacia adelante completa sin caché `model(x)`:

<!--en:5be1fa40-->
### Medición de la aceleración al pasar de un costo cuadrático a uno lineal

<!--en:ec74c8d8-->
En un modelo de 12 capas del tamaño de GPT-2 ($d = 768, H = 12, L = 12$), comparamos el tiempo transcurrido en dos operaciones. La primera es una pasada hacia adelante sin caché sobre $n$ tokens (`time_forward`), que la decodificación directa repite en *cada* paso. La segunda es un paso de decodificación con caché para una longitud del contexto de $n$ tokens (`time_decode`). La comparación muestra por qué la caché es imprescindible para generar texto con contextos largos:

<!--en:5833f957-->
A continuación, definimos dos funciones auxiliares para medir tiempos con `d2l.Benchmark`. La función `time_forward(model, n)` mide cuánto tarda el código compilado en ejecutar una pasada hacia adelante sobre el prefijo completo de $n$ tokens. La función `time_decode(model, batch_size, n)` calcula el tiempo medio transcurrido por paso a lo largo de $32$ pasos de decodificación con caché, con un token por paso y una longitud inicial del contexto de $n$ tokens:

<!--en:e5763145-->
Variamos la longitud del contexto $n$ desde $256$ hasta $4{,}032$ tokens. Duplicamos la longitud en cada medición salvo en la última. La latencia de cada paso sin caché crece linealmente, mientras que la de un paso de decodificación con caché se mantiene casi constante:

<!--en:4b5ab363-->
Al representar las dos curvas de latencia por token con ambos ejes en escala logarítmica, vemos que el costo de un paso de decodificación directa crece en proporción a la longitud del contexto $n$. Con la caché, la curva es casi plana. Todavía se calcula la puntuación de la nueva consulta para cada una de las $n$ claves almacenadas en caché, pero la constante de proporcionalidad de ese costo es pequeña:

<!--en:dfc965db-->
Medimos el tiempo transcurrido de principio a fin al generar $256$ tokens nuevos tras un prompt de $3{,}584$ tokens. Al sustituir `model.generate` por `model.generate_cached`, la generación se acelera en más de un orden de magnitud:

<!--en:cd91e1c8-->
## Capacidad de memoria y modelo roofline del hardware

<!--en:5f90fd33-->
Consideremos un modelo con $L$ bloques, un tamaño del lote de $B$, una longitud de secuencia de $n$ tokens y $H_{\textrm{kv}}$ cabezas de claves y valores de anchura $d_h$. Cada número ocupa $b$ bytes ($b = 4$ para FP32, $2$ para BF16/FP16 y $1$ para FP8). Cada bloque almacena dos tensores ($\mathbf{K}$ y $\mathbf{V}$) de forma $(B, H_{\textrm{kv}}, n, d_h)$. Por tanto, la memoria total que ocupa la caché KV es

<!--en:f6881c86-->
Evaluamos `kv_cache_bytes` en el modelo de 124 millones de parámetros en FP32 con $n = 4{,}096$ tokens. Comprobamos que los búferes reservados para la caché ocupan la memoria que predice la :eqref:`eq_kv-cache-bytes` ($288\textrm{ MiB}$). Esta cantidad ya supera la mitad de los $471\textrm{ MiB}$ que ocupan los pesos del modelo:

<!--en:a97d9621-->
### Prefill frente a decodificación en el modelo roofline

<!--en:a6320d44-->
¿Por qué una llamada de prefill con 2048 tokens tardó un tiempo del mismo orden de magnitud que unos quince pasos de decodificación de un token cada uno? El **modelo roofline** (véase la :numref:`fig_kv-cache-roofline`) explica esta diferencia mediante la **intensidad aritmética**, el número de operaciones de punto flotante por byte transferido entre la HBM y las unidades de cómputo:

<!--en:765b16fe-->
- **Prefill ($n = 2048$ tokens en paralelo, limitado por cómputo):** Se lee cada matriz de pesos $\mathbf{W}$ de la HBM una sola vez y se multiplica por $B n$ vectores de tokens. Esto supone $2 B n N_{\textrm{params}}$ operaciones de punto flotante por $b_w N_{\textrm{params}}$ bytes de pesos. La intensidad aritmética resultante, $\sim 2 B n / b_w \gg 80\textrm{ FLOPs/byte}$, supera ampliamente el punto de transición de la GPU y satura los Tensor Core.

<!--en:40694422-->
- **Decodificación de una sola secuencia ($B = 1, n = 1$ token por paso, limitada por el ancho de banda de memoria):** En cada paso, los productos matriz-vector requieren solo $2 N_{\textrm{params}}$ operaciones de punto flotante, pero se leen de la HBM **todos** los $b_w N_{\textrm{params}}$ bytes de los pesos más $M_{\textrm{KV}}(n, 1)$ bytes de la caché. La intensidad aritmética es $\le 2 / b_w \approx 0.5\textrm{ FLOPs/byte}$ en FP32, o $1.0\textrm{ FLOP/byte}$ en BF16. Con esa intensidad, el throughput queda más de $100\times$ por debajo del límite de cómputo.

<!--en:4c39b888-->
![Modelo roofline de una RTX 4090 en FP32. El throughput alcanzable es el menor de dos valores. El primero es el límite de cómputo, de unos 83 TFLOP/s. El segundo es el producto de la intensidad aritmética por el ancho de banda de memoria, de aproximadamente 1 TB/s. Ambos coinciden en el punto de transición, a unas 82 operaciones de punto flotante por byte. Con un contexto de 2048 tokens, un paso de decodificación de un modelo del tamaño de GPT-2 requiere 0.38 operaciones de punto flotante por byte y se sitúa en la parte baja del tramo limitado por el ancho de banda. Un prefill de 2048 tokens alcanza unas 780 operaciones de punto flotante por byte si solo se cuentan los bytes de los pesos y de la caché, y se sitúa bajo el límite de cómputo.](../img/mdl-transformers-roofline.svg)

<!--en:dcb9f087-->
Comparamos los valores medidos de throughput en tokens por segundo y de intensidad aritmética con los límites que impone un ancho de banda de la HBM de $1\textrm{ TB/s}$. Así vemos por qué la decodificación de una sola secuencia se acerca al límite que impone el ancho de banda de memoria, mientras que el prefill de $2{,}048$ tokens alcanza un throughput más de $100\times$ mayor:

<!--en:c463d52e-->
### Decodificación por lotes

<!--en:684fbc1b-->
En un paso de decodificación de una sola secuencia ($B = 1$), la mayor parte del tiempo se dedica a leer de la HBM los $M_{\textrm{weights}} = b_w N_{\textrm{params}}$ bytes de los pesos del modelo. Por eso, al decodificar simultáneamente un lote de $B$ secuencias, cada peso que leemos sirve para los $B$ tokens del paso. Aun así, hay que leer $B$ cachés KV distintas ($B \, M_{\textrm{KV}}(n, 1)$ bytes). Si el ancho de banda de memoria es $\mathcal{B}_{\textrm{HBM}}$ (bytes/s), el throughput de decodificación (tokens/s) que permite ese ancho de banda es

<!--en:d03e0ba6-->
Con lotes pequeños ($B \, M_{\textrm{KV}} \ll M_{\textrm{weights}}$), el throughput crece de forma casi lineal con $B$ («procesamiento por lotes sin costo adicional»). Cuando $B$ o $n$ alcanzan valores grandes ($B \, M_{\textrm{KV}} \gg M_{\textrm{weights}}$), predominan las lecturas de la caché KV en el tráfico de la HBM y el throughput se satura en el **límite de throughput por el ancho de banda de la caché KV**, $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$:

<!--en:26ac2e35-->
## Reducción de la caché KV

<!--en:aee8b43c-->
Tanto el número de secuencias que caben en memoria (:eqref:`eq_kv-cache-bytes`) como el límite de throughput de decodificación con lotes grandes (:eqref:`eq_kv-cache-batch-throughput`) dependen del tamaño de la caché por secuencia, $M_{\textrm{KV}}(n, 1) = 2 b L n H_{\textrm{kv}} d_h$. Por eso, las arquitecturas Transformer modernas reducen el producto $n \cdot H_{\textrm{kv}} \cdot d_h$ a lo largo de tres ejes ortogonales:

<!--en:e2d3d42e-->
1. **Menos cabezas de claves y valores ($H_{\textrm{kv}} < H$):** En la atención de consultas agrupadas (en inglés, grouped-query attention, GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` y en la atención de consulta múltiple (en inglés, multi-query attention, MQA) :cite:`Shazeer.2019`, cada cabeza de claves y valores se comparte entre $G = H / H_{\textrm{kv}}$ cabezas de consulta (véase la :numref:`fig_gqa`).

<!--en:7db8b26d-->
2. **Representaciones de menor dimensión por token ($2 H_{\textrm{kv}} d_h \to r$):** Las proyecciones de rango bajo de claves y valores y la atención latente multicabeza (en inglés, multi-head latent attention, MLA) :cite:`Liu.Feng.Xue.ea.2024` comprimen las claves y los valores de todas las cabezas en un vector latente de dimensión reducida (véase la :numref:`subsec_kv-cache-low-rank`).

<!--en:16b2dd8a-->
3. **Contexto más corto en la caché ($n \to w + s$):** La atención con ventana deslizante retira de la caché los tokens que quedan fuera de la ventana de tamaño $w$. Conserva $s \ge 1$ tokens iniciales que actúan como **sumideros de atención** (en inglés, attention sinks) :cite:`Xiao.Tian.Chen.ea.2024` para estabilizar el denominador de la función softmax (véase la :numref:`subsec_kv-cache-sinks`).

<!--en:42bbda8c-->
![Cabezas de consulta y cabezas de claves y valores que consulta cada una. En la atención multicabeza, cada cabeza de consulta tiene su propia cabeza de claves y valores. En la atención de consultas agrupadas, se comparte una cabeza de claves y valores por grupo de cabezas de consulta. En la atención de consulta múltiple, todas las cabezas de consulta comparten una sola. El tamaño de la caché es proporcional al número de cabezas de claves y valores.](../img/mdl-transformers-gqa.svg)

<!--en:3ba8b913-->
### Eje 1: atención de consultas agrupadas y entrenamiento adicional de checkpoints

<!--en:098f4fcb-->
La clase `CausalAttention` (véase la :numref:`sec_gpt`) ya admite `num_kv_heads`. Al fijar $H_{\textrm{kv}} = H / G$, se reduce el tamaño de $\mathbf{W}_{qkv}$ y se divide $M_{\textrm{KV}}$ por $G = H / H_{\textrm{kv}}$. Además, :citet:`Ainslie.Lee-Thorp.Jong.ea.2023` mostraron cómo convertir un checkpoint de atención multicabeza ($H_{\textrm{kv}} = H$) en un modelo GQA o MQA. Primero se **promedian** (en inglés, mean-pooling) por separado las proyecciones de claves y las de valores dentro de cada grupo de $G$ cabezas (`pool_heads`). Luego se dedica una pequeña fracción ($\sim 5\text{--}10\%$) del presupuesto de entrenamiento original al **entrenamiento adicional** (en inglés, uptraining).

<!--en:e5952525-->
En dos ejecuciones comparamos el entrenamiento desde cero con la conversión de un checkpoint. Entrenamos desde cero el `GPT` de 6 bloques que modela el lenguaje byte a byte ($H = 8$) durante 1000 pasos con $H_{\textrm{kv}} \in \{8, 2\}$. También lo entrenamos desde cero con $H_{\textrm{kv}} = 2$ durante solo 50 pasos. Para convertir el checkpoint entrenado con $H_{\textrm{kv}} = 8$ en un modelo con $H_{\textrm{kv}} = 2$, promediamos las cabezas de cada grupo o conservamos solo la primera. Evaluamos ambas conversiones sin entrenamiento adicional (0 pasos) y después de 50 y 100 pasos de entrenamiento adicional (100 pasos equivalen al $10\%$ del presupuesto original):

<!--en:d61a3099-->
Entrenamos el `GPT` de 6 bloques que modela el lenguaje byte a byte en `WikiText103` con $H_{\textrm{kv}} \in \{8, 2\}$. Evaluamos las dos opciones de `pool_heads`, `'mean'` y `'first'`, con $0$, $50$ y $100$ pasos de entrenamiento adicional:

<!--en:8a3f1ad0-->
Al entrenar desde cero, compartir las claves y los valores entre 4 cabezas de consulta ($H_{\textrm{kv}} = 2$, con una caché KV de un cuarto del tamaño original, una reducción de $4\times$) mantiene la pérdida de validación entre 1.34 y 1.35 nats por byte, frente a los 1.34 nats por byte del modelo de referencia. Justo después de la conversión por grupos de cabezas, la pérdida ronda los 2.8 nats por byte. En el modelo convertido al promediar las cabezas, 100 pasos de entrenamiento adicional reducen la pérdida a unos 1.47 nats por byte y cierran cerca del 90 % de la diferencia con el nivel de referencia. Con 50 pasos desde cero, la pérdida solo baja a unos 2.7 nats por byte. Tras el entrenamiento adicional, la pérdida es mayor si se conserva la primera cabeza de cada grupo que si se promedian las cabezas.

<!--en:5303cab8-->
### Eje 2: proyecciones de rango bajo de claves y valores

<!--en:34edc0b3-->
¿Podemos reducir el tamaño de la caché manteniendo el número de cabezas $H_{\textrm{kv}}$? En cada token, las claves y los valores se concatenan en un vector de dimensión $2 d$, $[\mathbf{k}_t; \mathbf{v}_t] \in \mathbb{R}^{2d}$. En la capa $i$, probamos a comprimir ese vector mediante una proyección sobre un subespacio de dimensión $r$ ($r \ll 2d$). Lo probamos directamente con **GPT-2 Small** preentrenado (`124M`, con $d = 768$ y $2d = 1536$) en un pasaje de $T = 1024$ tokens de The Time Machine:

<!--en:b25809ca-->
Para interceptar y transformar las claves y los valores de cada capa sin reescribir `GPT`, definimos `forward_blocks(model, X, attn_fn)`. Esta función delega el cálculo de la atención del bloque $i$ en la función de devolución de llamada `attn_fn(q, k, v, i)`. Comprobamos que, con la atención causal estándar, los logits coinciden con los de `gpt2(x)` dentro de una tolerancia de $10^{-5}$. A la vez, calculamos la pérdida de referencia con `tail_loss` en el tramo que abarca las posiciones $512 \dots 1023$:

<!--en:4138db14-->
Con los siguientes 1024 tokens del libro (`calib`), ajustamos una base empírica $\mathbf{U}_i \in \mathbb{R}^{2d \times r}$ para cada capa mediante análisis de componentes principales (PCA) con descomposición en valores singulares (SVD). Aplicamos la SVD a las filas que concatenan las claves y los valores, sin centrarlas (`fit_bases`). Proyectamos las claves y los valores del pasaje evaluado `x` sobre las primeras $r \in \{512, 256, 128\}$ direcciones de esa base (`projected`). Así medimos cuánto se puede comprimir la caché KV de GPT-2 sin volver a entrenar el modelo:

<!--en:5e43661f-->
Cada bloque calcula las $2d$ componentes de sus claves y valores a partir de una sola entrada de dimensión $d$, con una matriz y un sesgo. Por eso, el vector resultante pertenece a un subespacio afín de solo $d = 768$ dimensiones. A eso se refiere «of 768» en la salida. Incluso una proyección lineal posterior al entrenamiento comprime los vectores KV de GPT-2 en un factor de $6\times$ ($r = 256$ de $2d = 1536$) sin una merma de calidad medible (3.61 frente a 3.58 nats). En cambio, con $r = 128$ la pérdida aumenta en más de medio nat. Cuando se entrena de extremo a extremo el cuello de botella de rango bajo, como en la **atención latente multicabeza (MLA)** de DeepSeek-V2/V3 :cite:`Liu.Feng.Xue.ea.2024`, un solo vector latente de dimensión 512 sustituye a las claves y los valores de todas las cabezas, con un factor de compresión de $>16\times$.

<!--en:69f7ea47-->
### Eje 3: ventanas deslizantes y sumideros de atención

<!--en:215527fd-->
En el tercer eje, limitamos la longitud de secuencia $n$ en la caché con una ventana deslizante que conserva los $w$ tokens más recientes (véase la :numref:`sec_windowed-linear-attention`). Sin embargo, al evaluar GPT-2 preentrenado en un pasaje de 1024 tokens con solo una ventana deslizante ($w = 256$), la entropía cruzada en el tramo final ($t \ge 512$) salta de unos $\sim 3.6$ nats a más de $8$ nats.

<!--en:b58bef88-->
Para entender por qué, usamos `sink_mass` en cada una de las 12 capas de GPT-2. Esta función mide la probabilidad media de atención que las consultas de las posiciones $t \ge 64$ asignan al **token 0** (el primer token de la secuencia):

<!--en:9cb64c07-->
En las capas intermedias y superiores de GPT-2, las consultas **asignan al token 0 entre el 30 % y casi el 60 % de su peso total de atención**, sea cual sea la palabra que ocupa la posición 0. Las probabilidades de la función softmax deben sumar $1$. Cuando ningún token cercano resulta pertinente, las cabezas de atención asignan parte del peso a los primeros tokens, que actúan como **sumideros de atención** por defecto :cite:`Xiao.Tian.Chen.ea.2024`. La posición 0 es la única visible para *todas* las consultas causales. Con solo una ventana deslizante, el token 0 deja de contribuir al denominador de la función softmax cuando la ventana rebasa esa posición ($t \ge w$). Ese $30\text{--}60\%$ de la masa de probabilidad se redistribuye entre los tokens que quedan en la ventana y altera el flujo residual (en inglés, residual stream).

<!--en:b46ea181-->
Basta con mantener fijos al principio de la caché $s \in \{1, 4\}$ tokens sumidero iniciales y conservar además los $w = 256$ tokens más recientes ($w + s$ tokens en caché en total). Así, la pérdida de validación de GPT-2 vuelve casi al nivel de referencia que se obtiene con el contexto completo:

<!--en:4304831a-->
## Comparación de métodos de reducción de la caché

<!--en:434460fc-->
:Resumen de los mecanismos de reducción de la caché KV según cuál de los tres factores de $M_{\textrm{KV}} = 2 b B L n H_{\textrm{kv}} d_h$ se reduce.

<!--en:7fa37808-->
| Método | Factor que se reduce | Números almacenados por secuencia | ¿Requiere entrenamiento? |

<!--en:726b8869-->
| **Cabezas de claves y valores compartidas (GQA, MQA)** :cite:`Shazeer.2019,Ainslie.Lee-Thorp.Jong.ea.2023` | Número de cabezas $H_{\textrm{kv}} < H$ | $2 L n H_{\textrm{kv}} d_h$ | Sí, entrenamiento desde cero o entrenamiento adicional ($\sim 5\text{--}10\%$) |

<!--en:68887846-->
| **Representación latente de rango bajo (MLA)** :cite:`Liu.Feng.Xue.ea.2024` | Anchura $2 H_{\textrm{kv}} d_h \to r$ | $\approx L n r$ (más una clave rotatoria de dimensión pequeña) | Sí para MLA. Una base obtenida a posteriori mediante SVD permite una compresión de hasta $\sim 6\times$ |

<!--en:54c1e51d-->
| **Ventana deslizante con sumideros** :cite:`Xiao.Tian.Chen.ea.2024` | Longitud $n \to w + s$ | $2 L (w + s) H_{\textrm{kv}} d_h$ | Funciona sin entrenamiento adicional en modelos preentrenados cuando $s \ge 1$ |

<!--en:30ac03ff-->
## Resumen

<!--en:6614a6e0-->
El **almacenamiento en caché KV** guarda las claves de los tokens anteriores tras aplicarles RoPE, junto con los valores correspondientes. Así, en cada paso de decodificación solo se proyecta el token nuevo (`n = 1`) y se obtienen los mismos logits que sin caché. Al generar $T$ tokens, las proyecciones pasan de evaluar $O(T^2)$ tokens a evaluar $O(T)$ y el costo de calcular las puntuaciones de atención pasa de $O(T^3)$ a $O(T^2)$. En el modelo roofline del hardware (véase la :numref:`fig_kv-cache-roofline`) se distinguen dos fases de la atención de solicitudes de inferencia. El **prefill** está limitado por cómputo y procesa en paralelo los $n = T_p$ tokens del prompt con alta intensidad aritmética. La **decodificación** está limitada por el ancho de banda de la memoria y procesa $n = 1$ token por paso con baja intensidad aritmética. La **decodificación por lotes** reparte el costo de leer los pesos entre $B$ secuencias simultáneas (véase la :eqref:`eq_kv-cache-batch-throughput`). El throughput crece linealmente con $B$ hasta que predomina el tráfico de la caché KV y se satura en $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$. Para aumentar el número de secuencias que caben en memoria y el throughput con lotes grandes, las arquitecturas modernas reducen el tamaño de la caché, $M_{\textrm{KV}} = 2 b L n H_{\textrm{kv}} d_h$ (véase la :eqref:`eq_kv-cache-bytes`). La reducción se puede aplicar en tres ejes ortogonales (véase la :numref:`tab_kv-cache-reduction`). Estos son el número de cabezas (**GQA/MQA**), la anchura de los canales (**proyecciones de rango bajo de claves y valores / MLA**) y la longitud de secuencia almacenada en caché (**ventanas deslizantes con sumideros de atención**).

<!--en:2294243a-->
## Ejercicios

<!--en:3ef60c5b-->
1. **Memoria de la caché y tamaño máximo del lote de un modelo 70B.** Llama 3.1 70B tiene $L = 80$ capas, dimensión oculta $d = 8192$, $H = 64$ cabezas de consulta ($d_h = 128$) y $H_{\textrm{kv}} = 8$ cabezas de claves y valores. Las claves y los valores se almacenan en BF16 ($b = 2$ bytes).
   1. Use la :eqref:`eq_kv-cache-bytes` para calcular el tamaño de la caché KV $M_{\textrm{KV}}(n, 1)$ de una sola secuencia con la longitud máxima del contexto, $n = 131{,}072$ ($128\textrm{K}$). Compárelo con la memoria que ocuparía la caché con MHA estándar ($H_{\textrm{kv}} = 64$).
   2. Un nodo de 8 GPU dispone de $8 \times 80 = 640\textrm{ GB}$ de HBM en total, de los cuales los pesos del modelo en BF16 ocupan $140\textrm{ GB}$. ¿Cuál es el tamaño máximo del lote $B$ para que las secuencias de $128\textrm{K}$ tokens quepan en los $500\textrm{ GB}$ restantes con GQA ($H_{\textrm{kv}} = 8$) y con MHA ($H_{\textrm{kv}} = 64$)?
   :exlabel:`ex_kv-cache-70b`

<!--en:b7661909-->
2. **Decodificación por lotes y límite de throughput por el ancho de banda de la caché KV.** Atienda solicitudes de inferencia con el modelo 70B del :exref:`ex_kv-cache-70b` con una longitud del contexto de $n = 32{,}768$. Use un sistema con un ancho de banda total de HBM de $\mathcal{B}_{\textrm{HBM}} = 24\textrm{ TB/s}$ y con $M_{\textrm{weights}} = 140\textrm{ GB}$.
   1. Evalúe la cota superior que impone el ancho de banda según la :eqref:`eq_kv-cache-batch-throughput` para los tamaños del lote $B \in \{1, 8, 32, 128, 512\}$, tanto con GQA ($H_{\textrm{kv}} = 8$) como con MHA ($H_{\textrm{kv}} = 64$).
   2. ¿Con qué tamaño del lote $B_{1/2}$ alcanza cada configuración la mitad de su límite asintótico $\lim_{B \to \infty} \textrm{Throughput}(B, n) = \mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$?
   :exlabel:`ex_kv-cache-70b-batch`

<!--en:6df49ae2-->
3. **Prefijo compartido entre $K$ continuaciones.** Suponga que $K = 16$ secuencias de un lote comparten un prompt del sistema de $n_{\textrm{shared}} = 4096$ tokens y que cada una ha generado $n_{\textrm{unique}} = 256$ tokens propios. Modifique el denominador de la :eqref:`eq_kv-cache-batch-throughput` para el caso en que se guarda una sola copia de la caché KV del prefijo compartido y se lee **una sola vez** por paso para las $K$ secuencias. Calcule el factor de aumento del throughput con $K = 16$ para el modelo 70B con GQA.
   :exlabel:`ex_kv-cache-shared-reads`

<!--en:84ebd5d7-->
4. **Cuantización de la caché KV en INT8 / FP8.** Almacene en caché las claves y los valores de GPT-2 en `forward_blocks` mediante cuantización simétrica por token con enteros de 8 bits. Para el vector de cada token $\mathbf{u} \in \mathbb{R}^d$, calcule el factor de escala $s = \max_j |u_j| / 127$, obtenga el vector cuantizado $\tilde{\mathbf{u}} = s \cdot \textrm{round}(\mathbf{u} / s)$ y use $\tilde{\mathbf{u}}$ en el cálculo de la atención. Mida cuánto cambia `tail_loss` en `x` al cuantizar las claves y los valores a 8 bits (la memoria que ocupa la caché se reduce por un factor de $4\times$ respecto a FP32 y de $2\times$ respecto a BF16). Compare el resultado con el de la cuantización a 4 bits (`max / 7`, con factores de reducción de $8\times$ y $4\times$, respectivamente).
   :exlabel:`ex_kv-cache-quantization`

<!--en:0bdb69b2-->
5. **Sumideros de atención y logit de un sumidero virtual ($\textrm{softmax}_1$).** :citet:`Xiao.Tian.Chen.ea.2024` y gpt-oss (véase la :numref:`tab_modern-recipe`) señalan que una cabeza necesita un sumidero de atención porque la función softmax estándar obliga a que los pesos de atención sumen $1$.
   1. Sustituya la función softmax de `forward_blocks` por $\textrm{softmax}_1(\mathbf{s})_j = \frac{e^{s_j}}{e^{b} + \sum_{m} e^{s_m}}$. Incluya en el denominador la contribución de un logit de sumidero $b = 5.0$ que no corresponde a ningún token, sin añadir ningún vector de valor.
   2. Evalúe GPT-2 con una ventana deslizante sin conservar tokens sumidero ($w = 256, s = 0$) y con $b = 5.0$. ¿Qué parte del aumento brusco de la pérdida observado con $s = 0$ elimina el logit virtual del denominador?
   :exlabel:`ex_kv-cache-sink-logit`

<!--en:08408049-->
6. **Absorción en $\mathbf{W}_q$ y $\mathbf{W}_o$ de las reconstrucciones de rango bajo de claves y valores.** Suponga que la capa $\ell$ comprime cada token $j$ en un único vector latente $\mathbf{c}_j \in \mathbb{R}^r$ ($r \ll d_h H$). A partir de ese vector se reconstruyen la clave y el valor de la cabeza $m$ mediante $\mathbf{k}_{j,m} = \mathbf{c}_j \mathbf{B}_{k,m}$ y $\mathbf{v}_{j,m} = \mathbf{c}_j \mathbf{B}_{v,m}$ ($\mathbf{B}_{k,m}, \mathbf{B}_{v,m} \in \mathbb{R}^{r \times d_h}$).
   1. Demuestre que $\mathbf{q}_{t,m}\mathbf{k}_{j,m}^\top = (\mathbf{x}_t \mathbf{W}_{q,m} \mathbf{B}_{k,m}^\top)\mathbf{c}_j^\top$ y que $\bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{v}_{j,m}\bigr)\mathbf{W}_{o,m} = \bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{c}_j\bigr)(\mathbf{B}_{v,m}\mathbf{W}_{o,m})$.
   2. Explique por qué absorber $\mathbf{B}_{k,m}^\top$ en $\mathbf{W}_{q,m}$ y $\mathbf{B}_{v,m}$ en $\mathbf{W}_{o,m}$ durante la decodificación evita materializar en HBM las claves completas $\mathbf{k}_{j,m}$ o los valores completos $\mathbf{v}_{j,m}$. Explique también por qué DeepSeek-V2/V3 aplica RoPE a una clave desacoplada de dimensión reducida $\mathbf{k}_j^{\textrm{RoPE}}$ y prescinde de la rotación de $\mathbf{c}_j \mathbf{B}_{k,m}$.
   :exlabel:`ex_kv-cache-absorbed`

<!--en:a3c66b42-->
7. **Implementación de una caché con búfer circular de tamaño fijo para generación continua.** Escriba una variante `StreamingCache` de `init_cache` y `forward_cached` que reserve de antemano solo $s + w$ casillas para tokens por capa. Conserve las primeras $s = 4$ posiciones sumidero en las casillas $0 \dots s-1$ y sobrescriba la casilla $s + ((t - s) \bmod w)$ del búfer circular para cada $t \ge s$. Verifique que la variante genera 2048 tokens con un consumo de memoria de caché constante de $O(s + w)$. `gpt2` solo tiene 1024 posiciones aprendidas. Para superar ese límite, use un modelo con embeddings posicionales rotatorios (`pos='rope'`), cuyo índice de posición puede crecer sin límite, o asigne a cada token de `gpt2` la posición de su casilla en la caché, como hacen :citet:`Xiao.Tian.Chen.ea.2024`.
   :exlabel:`ex_kv-cache-streaming`

<!--en:9f984824-->
[Discusiones](https://d2l.discourse.group/t/36776)

<!--en:003eaccb-->
La caché KV, el modelo roofline del hardware y la reducción del tamaño de la caché<br>**Almacenamiento en caché KV · prefill frente a decodificación · intensidad aritmética · throughput por lotes · GQA y entrenamiento adicional · MLA de rango bajo · sumideros de atención**

<!--en:e58995e3-->
::: {.slide title="Generación directa: 250× el trabajo de la generación con caché"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:b40bd735-->
- **Generación directa con `GPT.generate` (trabajo de orden $O(T^2)$):** Se vuelve a procesar el prefijo completo para cada token generado ($3{,}584, 3{,}585, \dots, 3{,}839$ tokens de prefijo y $950{,}144$ evaluaciones de tokens en total).

<!--en:8f8de9a3-->
- **Por qué es redundante repetir los cálculos de pasos anteriores:** Con una máscara causal, el par $(\mathbf{k}_s, \mathbf{v}_s)$ de la posición $s < t$ nunca cambia al llegar el token $t$.

<!--en:8f1123af-->
- **Generación con caché (trabajo de orden $O(T)$):** Se procesa el prompt una sola vez y cada token nuevo una sola vez ($3{,}840$ evaluaciones, **$250\times$ menos trabajo**).

<!--en:0e978d61-->
::: {.slide title="La causalidad mantiene fijas las claves y los valores anteriores"}

<!--en:e49b26ee-->
[Fundamento del almacenamiento en caché]{.kicker}

<!--en:af8f48dd-->
- **Qué guardar en caché en cada bloque:** La consulta $\mathbf{q}_s$ ($s < t$) solo se usa al generar el token $s+1$ y nunca vuelve a necesitarse. En los pasos siguientes solo se leen las claves $\mathbf{K}_{1:t}$ ya rotadas con RoPE y los valores $\mathbf{V}_{1:t}$.

<!--en:845101a4-->
- **Etapa 1. Prefill ($n = T_p$ tokens):** Se procesa todo el prompt en paralelo en una sola pasada hacia adelante (`offset = 0`) y se llenan las casillas $0, \dots, T_p - 1$ de la caché.

<!--en:5dce16dd-->
- **Etapa 2. Decodificación ($n = 1$ token por paso):** Se proyecta solo el token más reciente $x_t$ para obtener $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$. Se guardan la clave y el valor en la casilla $t$ y se calcula la atención de $\mathbf{q}_t$ sobre el prefijo en caché $(\mathbf{K}_{0:t}, \mathbf{V}_{0:t})$.

<!--en:d9855c47-->
::: {.slide title="Reserva previa de búferes estáticos y desplazamientos de posición"}

<!--en:a67ece75-->
[Estructura del búfer]{.kicker}

<!--en:5675e9a5-->
- **Reserva de búferes de forma fija (`init_cache`):** Antes de iniciar la generación, se reservan para cada bloque los tensores `ks[i], vs[i]` de forma $(B, H_{\text{kv}}, T_{\max}, d_h)$ y se inicializan en cero.

<!--en:6a6ecab7-->
- **Desplazamiento de posición `t` y máscara booleana:** Se rotan las consultas y las claves con el desplazamiento $t$ y se enmascaran las casillas $> t$ aún vacías (`arange(T_max) <= pos[:, None]`). La forma fija de los tensores permite compilar el paso de decodificación **una sola vez**.

<!--en:796ed340-->
::: {.slide title="Paso con caché: escritura en una casilla y lectura del prefijo" only="pytorch"}

<!--en:ce0f4436-->
[Implementación]{.kicker}

<!--en:d1dc40ac-->
En `forward_cached`, cada bloque con normalización previa proyecta solo los tokens nuevos `X`, actualiza el búfer en la misma zona de memoria al escribir `k, v` en las casillas `pos = t + arange(T)` y calcula la atención sobre todo el búfer:

<!--en:5c86a123-->
Al marcar los tensores de la caché con `torch._dynamo.mark_static_address(u)`, `torch.compile` con `triton.cudagraphs=True` puede volver a ejecutar el paso completo de decodificación con un costo adicional casi nulo por el lanzamiento de operaciones desde Python.

<!--en:cfef7cd4-->
::: {.slide title="Paso con caché: escritura en una casilla y lectura del prefijo" only="jax"}

<!--en:ce0f4436-2-->
[Implementación]{.kicker}

<!--en:7b6f6602-->
En `forward_cached`, cada bloque con normalización previa proyecta solo los tokens nuevos `X`, actualiza la rebanada que empieza en `(0, t, 0, 0)` en los búferes `ks[i], vs[i]` y calcula la atención sobre todo el búfer:

<!--en:311d0222-->
Al pasar `donate_argnames=('ks', 'vs')` a `@jax.jit` en la función que contiene `jax.lax.fori_loop`, XLA puede modificar los búferes donados de la caché KV en la misma zona de memoria sin reservar espacio para copias.

<!--en:05debd3e-->
::: {.slide title="Verificación de la equivalencia exacta de los logits"}

<!--en:8cd49386-->
[Comprobación de los logits]{.kicker}

<!--en:f630b905-->
La caché KV es **exacta**. Procesar $16$ tokens en el prefill y luego $32$ uno por uno da los **mismos logits** que una sola pasada sin caché sobre los $48$ tokens (salvo el redondeo, $\sim 10^{-6}$), tanto con embeddings posicionales rotatorios como con embeddings posicionales aprendidos:

<!--en:bd7b7215-->
::: {.slide title="Aceleración medida: más de 20× con 4000 tokens"}

<!--en:974e8e9e-->
[Medición del tiempo transcurrido]{.kicker}

<!--en:e58adc22-->
- **El tiempo por paso sin caché crece linealmente con la longitud del contexto $n$:** En un modelo de 124 millones de parámetros, recalcular todo el prefijo lleva $33\text{--}53\text{ ms/token}$ cuando $n = 4{,}032$. Por eso, generar una continuación de 256 tokens lleva más de $8\text{ seconds}$.

<!--en:1fa95fb7-->
- **El tiempo por paso con caché se mantiene casi constante ($\sim 1\text{ ms/token}$):** Proyectar un solo token lleva $0.8\text{--}1.3\text{ ms}$ en todo el intervalo evaluado, hasta $4{,}096$ tokens.

<!--en:ae501d39-->
::: {.slide title="Fórmula de la memoria que ocupa la caché KV"}

<!--en:55c7ed9c-->
[Cálculo del consumo de memoria]{.kicker}

<!--en:10482bf3-->
- Para almacenar $\mathbf{K}$ y $\mathbf{V}$ en $L$ bloques, con tamaño del lote $B$, longitud de secuencia $n$ y $H_{\text{kv}}$ cabezas de anchura $d_h$, a razón de $b$ bytes por elemento, se necesita esta cantidad de memoria:
  $$M_{\mathrm{KV}}(n, B) = 2 \, b \, B \, L \, n \, H_{\mathrm{kv}} \, d_h \;\;\text{bytes}$$

<!--en:c93815c9-->
- En GPT-2 Small (FP32, $72\text{ KiB/token}$), con $n = 4{,}096$ la caché ocupa $288\text{ MiB}$ para $B = 1$ y **$4.5\text{ GiB}$ para $B = 16$** ($10\times$ la memoria que ocupan los pesos).

<!--en:2c081b7b-->
::: {.slide title="Por qué el ancho de banda de memoria limita la decodificación de un token por paso"}

<!--en:463ae47f-->
[Tiempo mínimo de transferencia]{.kicker}

<!--en:e7761e84-->
- **Cómputo frente a transferencia de memoria:** En GPT-2 Small ($B = 1$), ejecutar $2N \approx 2.5 \times 10^8\text{ FLOPs}$ lleva $0.003\text{ ms}$ a $83\text{ TFLOP/s}$. Sin embargo, leer $498\text{ MB}$ de pesos en FP32 a través de una HBM con un ancho de banda de $1\text{ TB/s}$ requiere como mínimo **$0.50\text{ ms/token}$**.

<!--en:6de07444-->
- **Latencia medida ($0.8\text{--}1.3\text{ ms/token}$):** Equivale aproximadamente a $1.6\text{--}2.6\times$ el tiempo mínimo de lectura de los pesos. Con contextos largos, el factor es menor si se incluyen los bytes de la caché.

<!--en:efcc2cae-->
::: {.slide title="Prefill frente a decodificación en el modelo roofline del hardware"}

<!--en:eacee862-->
[Modelo roofline]{.kicker}

<!--en:ef22d533-->
- **Intensidad aritmética ($I = \text{FLOPs} / \text{Bytes}$):** El cociente entre el rendimiento máximo de cómputo ($83\text{ TFLOP/s}$) y el ancho de banda de la HBM ($1\text{ TB/s}$) sitúa el **punto de transición** del hardware en $I^* \approx 82\text{ FLOPs/byte}$.

<!--en:09c131c4-->
- **Decodificación ($n = 1, B = 1$):** Se ejecutan $2N$ operaciones de punto flotante y se leen $4N + M_{\text{KV}}$ bytes. La intensidad aritmética ($I \approx 0.38\text{ FLOPs/byte}$ con un contexto de $2{,}048$ tokens) es $200\times$ menor que en el punto de transición. La decodificación queda **limitada por el ancho de banda**.

<!--en:e0900634-->
- **Prefill ($n = 2{,}048$ en paralelo):** Cada peso se lee una vez y se reutiliza para los $2{,}048$ tokens. La intensidad aritmética ($I \approx 780\text{ FLOPs/byte}$) supera ampliamente la del punto de transición. El prefill queda **limitado por cómputo**.

<!--en:e0184ea1-->
::: {.slide title="Medición del throughput de prefill frente al de decodificación"}

<!--en:d66f3092-->
[Verificación del modelo roofline]{.kicker}

<!--en:a1ad9234-->
- Al comparar un prefill de 2048 tokens con un paso de decodificación de un solo token en un contexto de $2{,}048$ tokens, se confirma la diferencia de throughput de $100\times$ entre estos dos regímenes de atención de solicitudes de inferencia:

<!--en:0939a94e-->
- El tiempo hasta el primer token (**TTFT**) depende del prefill, limitado por cómputo. La latencia entre tokens (**ITL**) depende de la decodificación, limitada por el ancho de banda de memoria.

<!--en:674445eb-->
::: {.slide title="Decodificación por lotes y límite de throughput por el ancho de banda de la caché KV"}

<!--en:e5656e41-->
[Amortización del costo de leer los pesos]{.kicker}

<!--en:d490a647-->
Al decodificar $B$ secuencias a la vez, se leen los pesos del modelo $M_{\text{weights}}$ **una sola vez** por paso para los $B$ tokens, pero aún hay que leer $B$ cachés KV distintas ($B \cdot M_{\text{KV}}(n, 1)$ bytes):

<!--en:c8d0e459-->
- **Régimen de lotes pequeños ($B \, M_{\text{KV}} \ll M_{\text{weights}}$):** La lectura de los pesos domina el tráfico de la HBM, por lo que el throughput total crece de forma casi lineal con $B$ («procesamiento por lotes sin costo adicional»).

<!--en:868a4297-->
- **Tamaño del lote a media saturación ($B_{1/2} = M_{\text{weights}} / M_{\text{KV}}(n, 1)$):** Con este tamaño de lote, las cachés KV ocupan en total tantos bytes como los pesos del modelo ($B_{1/2} \approx 53$ para $n = 128$, pero $B_{1/2} \approx 6.6$ para $n = 1{,}024$).

<!--en:e12c7117-->
::: {.slide title="Throughput medido de decodificación según el tamaño del lote"}

<!--en:e5656e41-2-->
[Amortización del costo de leer los pesos]{.kicker}

<!--en:aa7aa3d9-->
::: {.slide title="Tres ejes ortogonales para reducir la caché KV"}

<!--en:4a87d871-->
[Panorama de la compresión de la caché]{.kicker}

<!--en:cba7b250-->
- Tanto el número de secuencias que caben en la VRAM como el límite de throughput con lotes grandes $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n, 1)$ son inversamente proporcionales a $M_{\text{KV}}(n, 1) = 2 b L n H_{\text{kv}} d_h$. Por eso, los LLM modernos reducen los tres factores:
  1. **Número de cabezas ($H_{\text{kv}}$):** GQA y MQA ($4\text{--}8\times$).
  2. **Anchura del vector de características ($2 H_{\text{kv}} d_h$):** SVD de rango bajo o MLA ($6\text{--}16\times$).
  3. **Longitud de secuencia ($n$):** Ventana deslizante de tamaño $w$ + $s$ sumideros de atención.

<!--en:e87cb65e-->
::: {.slide title="Eje 1: atención de consultas agrupadas (GQA) y atención de consulta múltiple"}

<!--en:7f410f60-->
[Cabezas de claves y valores compartidas]{.kicker}

<!--en:7c95c119-->
- **Atención multicabeza (MHA, $H_{\text{kv}} = H$):** Cada cabeza de consulta tiene su propia cabeza de claves y valores.

<!--en:c768d884-->
- **Atención de consulta múltiple (MQA, $H_{\text{kv}} = 1$, Shazeer 2019):** Las $H$ cabezas de consulta comparten una sola cabeza de claves y valores, lo que reduce el tamaño de la caché en un factor de $H\times$.

<!--en:0cfd992d-->
- **Atención de consultas agrupadas (GQA, $1 < H_{\text{kv}} < H$, Ainslie et al. 2023):** Las $H$ cabezas de consulta se distribuyen en $H_{\text{kv}}$ grupos de tamaño $G = H / H_{\text{kv}}$. Así se reduce el tamaño de la caché en un factor de $G\times$ y se mantiene la calidad de la MHA. Llama 3 y Qwen3 usan GQA.

<!--en:e1735094-->
::: {.slide title="Conversión de checkpoints de MHA a GQA con entrenamiento adicional"}

<!--en:933f125e-->
[Entrenamiento adicional de checkpoints]{.kicker}

<!--en:dc081b09-->
¿Se puede convertir el checkpoint de un modelo multicabeza ya entrenado ($H_{\text{kv}} = H$) en un modelo GQA ($H_{\text{kv}} = H/G$) sin volver a entrenarlo desde cero?

<!--en:cffe9aaf-->
- **Entrenamiento desde cero:** GQA ($H_{\text{kv}} = 2$, caché $4\times$ más pequeña) iguala la pérdida de MHA ($H_{\text{kv}} = 8$) en **$1.34\text{ nats/byte}$**.

<!--en:9c3e11f6-->
- **Promedio de cabezas y $5\text{--}10\%$ de entrenamiento adicional:** Sin entrenamiento adicional, la conversión da una pérdida de unos $2.8\text{ nats}$. Bastan $100$ pasos ($10\%$ del presupuesto original) para bajarla a **$1.47\text{--}1.48\text{ nats}$**, muy por debajo de la pérdida al conservar solo la primera cabeza (`first`) o al entrenar desde cero durante 50 pasos ($2.7\text{ nats}$).

<!--en:a28cf49e-->
::: {.slide title="Eje 2: subespacios KV de rango bajo y atención latente multicabeza (MLA)"}

<!--en:24d8b5d1-->
[Compresión de rango bajo de la caché KV]{.kicker}

<!--en:daa261e7-->
- **Proyección por SVD tras el entrenamiento ($6\times$):** Al proyectar el vector de $1{,}536$ dimensiones $[\mathbf{k}_t; \mathbf{v}_t]$ de GPT-2 sobre el subespacio que generan los primeros $r = 256$ vectores singulares, la perplejidad apenas cambia ($37$ frente a $36$).

<!--en:5f36d824-->
- **Atención latente multicabeza (MLA, DeepSeek-V2/V3):** Se guarda en caché un vector latente compartido $\mathbf{c}_t \in \mathbb{R}^{r}$ ($r = 512$). Durante la decodificación, las proyecciones de expansión de claves y valores se absorben en $\mathbf{W}_q$ y $\mathbf{W}_o$, respectivamente.

<!--en:d090ebf8-->
::: {.slide title="Eje 3: las ventanas deslizantes fallan sin sumideros de atención"}

<!--en:b249eb03-->
[El fenómeno de los sumideros de atención]{.kicker}

<!--en:6a3f98f2-->
- En GPT-2 preentrenado, usar solo una ventana deslizante ($w = 256, s = 0$) dispara la perplejidad en el tramo final de la secuencia **de $36$ a $\approx 3{,}840$**.

<!--en:7f9ea3c9-->
- **¿Por qué?** Como los pesos de la función softmax deben sumar $1$, las cabezas que no encuentran un token local relevante asignan un $30\%\text{--}57\%$ de su peso al **token 0**. Cuando $t \ge w$, expulsar el token 0 de la caché altera el flujo residual.

<!--en:f8b4fed1-->
::: {.slide title="Recuperación de la perplejidad de referencia con ventana deslizante y tokens sumidero"}

<!--en:c1175535-->
[StreamingLLM y los sumideros de atención]{.kicker}

<!--en:835ccf30-->
Basta con mantener fijos $s \in \{1, 4\}$ tokens iniciales que actúan como **sumideros de atención** en las casillas $0 \dots s-1$ de la caché, junto a las $w = 256$ casillas de la ventana deslizante ($w + s$ tokens en caché en total, Xiao et al. 2024). Así se revierte en gran medida el aumento de la perplejidad sin entrenamiento adicional:

<!--en:722b1ecc-->
Conservar un solo token sumidero ($s = 1$) reduce la perplejidad de $\approx 3{,}840$ a $47$ (con $s = 4$ baja a $43$, frente a $36$ con atención completa sobre los $1{,}024$ tokens). En arquitecturas modernas como `gpt-oss`, cada cabeza de atención tiene además un sesgo entrenable que actúa como sumidero virtual en el denominador de la función softmax.

<!--en:89811416-->
::: {.slide title="Repaso de conceptos: modelo roofline y cálculo del tamaño de la caché KV"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:c216c9f9-->
Hacer estos tres cálculos sobre la atención de solicitudes de inferencia:

<!--en:34afe91d-->
1. **Memoria de la caché de un modelo 70B con GQA:** Llama 3.1 70B tiene $L = 80$ capas, $H = 64$ cabezas de consulta y $H_{\text{kv}} = 8$ cabezas de claves y valores de anchura $d_h = 128$. Tanto los pesos ($140\text{ GB}$) como la caché ($b = 2\text{ B}$ por elemento) se almacenan en BF16. ¿Cuántos kibibytes por token ocupa la caché KV? ¿Con qué longitud del contexto $n$ iguala la caché de una secuencia los $140\text{ GB}$ de los pesos en cada caso, con GQA y con MHA?

<!--en:5b77ce44-->
2. **Tamaño del lote a media saturación:** Para GPT-2 Small en FP32 ($M_{\text{weights}} \approx 498\text{ MB}$, $72\text{ KiB/token}$), ¿con qué tamaño del lote $B_{1/2}$ se leen tantos bytes de la caché KV como de los pesos cuando la longitud del contexto es $n = 4{,}096$? ¿Cuál es el límite asintótico del throughput de decodificación con un ancho de banda de $1\text{ TB/s}$?

<!--en:579607ca-->
3. **Memoria de la ventana y los sumideros:** ¿Cuánta memoria ocupa una caché de generación continua con una ventana deslizante de tamaño $w = 256$ y $s = 4$ sumideros de atención al generar $100{,}000$ tokens con GPT-2 Small (FP32)?

<!--en:46176696-->
::: {.slide title="Repaso de conceptos: modelo roofline y cálculo del tamaño de la caché KV (respuestas)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:e81fb346-->
1. **$2 \times 2 \times 80 \times 8 \times 128 = 327{,}680\text{ B} = 320\text{ KiB/token}$** con GQA ($8\times$ menos memoria que los $2.5\text{ MiB/token}$ de MHA). La caché de una secuencia ocupa los mismos $140\text{ GB}$ que los pesos al llegar a **$n \approx 427\text{K}$ tokens** con GQA, frente a solo **$53\text{K}$ tokens** con MHA.

<!--en:841e163f-->
2. Con $n = 4{,}096$, la caché de una secuencia ocupa $302\text{ MB}$, por lo que **$B_{1/2} = 498 / 302 \approx 1.6$ secuencias**. Para cualquier tamaño del lote, el throughput está limitado a un máximo de $10^{12} / (3.02 \times 10^8) \approx \mathbf{3{,}310\text{ tokens/s}}$.

<!--en:86430f96-->
3. **El consumo se mantiene constante en $(256 + 4) \times 72\text{ KiB} = 18.3\text{ MiB}$** para cualquier longitud de secuencia (frente a $6.9\text{ GiB}$ para una caché sin ventana de $100\text{K}$ tokens).

<!--en:8ae0b12a-->
::: {.slide title="Resumen: regímenes de atención de solicitudes de inferencia y compresión de la caché KV"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:043ae25d-->
| Concepto o método | Relación matemática o regla | Consecuencias para el sistema y la arquitectura |

<!--en:c5e28c2c-->
| **Decodificación con caché** | Guardar en caché el par $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ tras aplicar RoPE a las claves y usar $n = 1$ en cada paso | Al generar $T$ tokens, las operaciones de punto flotante con los pesos pasan de $O(T^2)$ a $O(T)$ y se obtienen logits idénticos |

<!--en:e033a9e7-->
| **Memoria que ocupa la caché KV** | $M_{\text{KV}}(n, B) = 2 b B L n H_{\text{kv}} d_h$ | Crece linealmente con el tamaño del lote $B$ y la longitud del contexto $n$ ($288\text{ MiB}$ con $n = 4096$ en GPT-2) |

<!--en:87d891f9-->
| **Prefill frente a decodificación** | $I_{\text{prefill}} \approx \frac{2Bn}{b_w} \gg I^*$, $I_{\text{decode}} \le \frac{2}{b_w} \ll I^*$ | El prefill está **limitado por cómputo** ($>10^5\text{ tok/s}$) y la decodificación está **limitada por el ancho de banda** ($\sim 10^3\text{ tok/s}$) |

<!--en:8574c720-->
| **Decodificación por lotes** | $\text{Throughput}(B,n) \le \frac{B \mathcal{B}_{\text{HBM}}}{M_{\text{weights}} + B M_{\text{KV}}(n,1)}$ | El throughput crece linealmente para $B \ll B_{1/2}$ y se satura en $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n,1)$ |

<!--en:755966f5-->
| **GQA / MQA** | Compartir 1 cabeza de claves y valores entre $G = H / H_{\text{kv}}$ cabezas de consulta | La caché se reduce en un factor de $G\times$. Para convertir un checkpoint de MHA, se promedian por separado las proyecciones de claves y las de valores de cada grupo y se dedica al entrenamiento adicional el $5\text{--}10\%$ del presupuesto de entrenamiento original |

<!--en:f4776996-->
| **Rango bajo / MLA y sumideros de atención** | Representación latente de rango $r$ dada por $\mathbf{c}_t \in \mathbb{R}^r$. Ventana y sumideros con $w + s$ tokens en total | La compresión reduce la anchura en un factor de $6\text{--}16\times$. Conservar $s \ge 1$ tokens sumidero evita la degradación causada por la redistribución de los pesos de atención en la ventana deslizante |
