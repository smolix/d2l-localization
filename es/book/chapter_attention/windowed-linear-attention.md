<!--en:2665d492-->
# Atención con ventana y atención lineal

<!--en:41521434-->
Los kernels fusionados (véase la :numref:`sec_attention-at-scale`) evitan materializar la matriz intermedia de puntuaciones de tamaño $O(n^2)$. Aun así, tanto el recuento de operaciones de punto flotante, $\Theta(n^2 d)$, como la caché de claves y valores (en inglés, key–value cache) siguen creciendo con la longitud de la secuencia $n$. En un documento de 100 000 tokens, la mayoría de los tokens dependen principalmente del contexto local. Solo algunas búsquedas requieren recuperar información a larga distancia.

<!--en:db30ddfc-->
Dos estrategias principales de diseño reducen el costo computacional de la atención a $O(n)$:

<!--en:be450e5b-->
1. La **atención con ventana deslizante** (en inglés, sliding-window attention) :cite:`child2019generating,beltagy2020longformer` limita cada consulta a las $w$ claves más recientes. Así reduce el trabajo por capa a $O(nw)$ y limita la caché de claves y valores a $w$ tokens.

<!--en:44fd3ece-->
2. La **atención lineal** :cite:`Katharopoulos.Vyas.Pappas.ea.2020` sustituye la función núcleo (en inglés, kernel) de la atención softmax $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ por una función núcleo factorizada $\phi(\mathbf{q})^\top \phi(\mathbf{k})$. Así se pueden acumular las claves y los valores en una matriz de estado recurrente de dimensiones fijas $d_h \times d_v$.

<!--en:535cd64b-->
Ambos métodos calculan una función distinta de la atención softmax densa. En esta sección analizamos cómo las ventanas deslizantes limitan el alcance en un solo salto y permiten omitir bloques enteros gracias a la dispersidad por bloques (en inglés, tile sparsity). Deducimos las formas paralela, recurrente y por bloques de la atención lineal. También mostramos por qué, con los mapas de características de la factorización, el cambio de temperatura no permite concentrar los pesos como en la función softmax.

<!--en:bb9568e1-->
## Atención con ventana deslizante

<!--en:f7acf14d-->
### Máscara en banda

<!--en:095cd014-->
En la *atención con ventana deslizante* causal de anchura $w$, la consulta $i$ atiende a la clave $j$ solo si $j \le i$ e $i - j < w$. Al combinar causalidad y localidad, sustituimos el triángulo inferior de $n(n+1)/2$ pares activos por una banda diagonal con a lo sumo $nw$ pares:

<!--en:f90d5f37-->
### Crecimiento del campo receptivo con la profundidad

<!--en:32100ae2-->
Al apilar convoluciones, el campo receptivo (en inglés, receptive field) crece con la profundidad (véase el :numref:`chap_cnn`). De igual modo, al apilar $L$ capas con ventana deslizante de anchura $w$, cada capa amplía el alcance hasta $w - 1$ posiciones anteriores. Así obtenemos un campo receptivo teórico de

<!--en:1878f4e7-->
tokens. Por ejemplo, Mistral 7B v0.1 :cite:`Jiang.Sablayrolles.Mensch.ea.2023` usó ventanas de anchura $w = 4{,}096$ en $L = 32$ capas, con un alcance teórico de hasta $131{,}041$ tokens. Sin embargo, el alcance teórico difiere de la recuperación directa. La autoatención completa conecta dos tokens cualesquiera en un solo salto, mientras que una pila de capas con ventana necesita $\lceil \Delta / (w - 1) \rceil$ saltos sucesivos entre capas para transmitir un dato a una distancia $\Delta$. Además, la contribución de ese dato se atenúa en cada salto. La :numref:`fig_window-receptive-field` muestra el caso más pequeño. Si en cada ventana se calcula la media con pesos uniformes ($w = 4$, $L = 4$), un token situado en el límite, a distancia $\Delta = 12$, llega a la salida por un único camino de cuatro saltos con peso $(1/4)^4 = 1/256$, frente a $1/13$ en una sola capa global.

<!--en:ed7cdccc-->
![Capas con ventana apiladas frente a una sola capa global. A la izquierda, con cuatro capas con ventana de anchura $w = 4$, la salida de la esquina superior derecha depende de un cono de posiciones anteriores. La entrada situada $\Delta = 12$ posiciones más atrás llega a esa salida por un único camino de cuatro saltos (en azul), con peso $(1/4)^4 = 1/256$ si los pesos de atención son uniformes. A la derecha, una sola capa global conecta las mismas dos posiciones en un salto, con peso $1/13$.](../img/mdl-attention-window-receptive-field.svg)

<!--en:82b6aa27-->
### Capas globales

<!--en:a67aff3c-->
Las arquitecturas modernas de contexto largo intercalan una capa de atención completa (*global*) por cada $r$ capas con ventana. Así conservan tanto la recuperación a larga distancia en un solo salto como la mayor parte del ahorro de memoria y de cálculo de las ventanas locales. Por ejemplo, Gemma 3 usa $r = 5$ capas con ventana ($w = 1{,}024$) por cada capa global :cite:`Gemma.Team.2025`. Durante la generación, una capa con ventana solo almacena en caché los últimos $\min(n, w)$ pares clave-valor (véase la :numref:`sec_kv-cache`). Por tanto, al intercalar las capas, el tamaño total de la caché KV se reduce a la fracción

<!--en:36f18588-->
del tamaño que tendría con una pila de capas exclusivamente globales ($\approx 27\%$ para $n = 8{,}192$ y $1/6$ en el límite para $r = 5, w = 1{,}024$).

<!--en:93d6aeee-->
### Bloques de cálculo en un kernel fusionado

<!--en:6f238f9d-->
Aunque apliquemos `window_mask` en una multiplicación densa de matrices de $n \times n$, seguimos calculando las $n^2$ puntuaciones. Para que tanto el tiempo como la memoria sean $O(nw)$, la implementación debe evaluar solo la banda activa. Por ejemplo, podemos agrupar las consultas en bloques de tamaño $w$ y hacer que cada bloque atienda solo al bloque de claves correspondiente y al inmediatamente anterior ($2nw$ puntuaciones en total):

<!--en:5d535bd9-->
En un kernel de GPU que trabaja por bloques, como FlashAttention o FlexAttention :cite:`Dong.Feng.Guessous.ea.2025`, el cálculo se organiza en bloques de $b \times b$ ($b = 128$ de forma predeterminada en FlexAttention). El kernel omite un bloque solo si la máscara excluye *todos* sus $b^2$ elementos. Con $n = 2{,}048$ y $b = w = 128$, el kernel con máscara causal visita $T(T+1)/2$ de los $T^2$ bloques (el $53.1\%$ para $T = n/b = 16$). Con la ventana deslizante, solo visita el bloque diagonal y, cuando existe, su vecino inmediato a la izquierda ($2T - 1 = 31$ bloques, el $12.1\%$), como muestra la :numref:`fig_window-tiles`:

<!--en:3abe58c9-->
![Bloques que visita un kernel fusionado con $T = 16$ filas de bloques. Los elementos de color intenso representan las puntuaciones permitidas. Si el resto del cuadrado aparece en un tono tenue, la máscara excluye parte del bloque, pero el kernel debe visitarlo. Con la máscara causal (izquierda), el kernel visita $T(T+1)/2 = 136$ bloques y la máscara solo afecta parcialmente a los $16$ de la diagonal. Con la ventana de anchura $w = b$ (derecha), el kernel visita el bloque diagonal de cada fila y, cuando existe, su vecino inmediato a la izquierda. En total se visitan $2T - 1 = 31$ bloques, todos con elementos enmascarados.](../img/mdl-attention-window-tiles.svg)

<!--en:520c915c-->
Tanto `windowed_attention` como el kernel fusionado de ventana deslizante del framework reproducen el resultado de la atención densa con máscara, salvo por los errores de redondeo en float32:

<!--en:c89c427d-->
El kernel fusionado es `flex_attention` con `create_block_mask`.

<!--en:b1dc7d9b-->
El kernel fusionado es `dot_product_attention` con `local_window_size=(w - 1, 0)`.

<!--en:10b9afdb-->
### Comparación entre kernels de ventana deslizante y kernels densos

<!--en:75e43f39-->
Con $T = n / 128$ filas de bloques, el cociente entre el número de bloques activos con la máscara causal y el número de bloques activos con la ventana deslizante ($w = b = 128$) es $T(T + 1) / (2(2T - 1)) \approx T/4$. Esto predice una reducción teórica de $64\times$ en el número de bloques para $n = 32{,}768$ ($T =
256$). Medimos el tiempo de ejecución de ambas máscaras en el mismo kernel fusionado en bfloat16 para $n \in [512, 32{,}768]$ ($H = 32$ cabezas de atención, $d_h = 64$):

<!--en:d5394fd5-->
Por encima de $n \approx 2{,}048$, el tiempo de ejecución de la atención causal densa crece de forma cuadrática y el de la atención con ventana crece de forma lineal. La aceleración alcanza un factor de $> 30\times$ para $n =
32{,}768$. Esto supone entre la mitad y las tres cuartas partes del factor de $64\times$ que predice el recuento de bloques. El recuento atribuye el mismo trabajo a cada bloque visitado, por lo que solo da una cota superior de la aceleración, sin estimar su valor real.

<!--en:0005a3d1-->
En FlexAttention, el límite de la máscara corta todos los bloques visitados en una banda de anchura $b$ (véase la :numref:`fig_window-tiles`). El kernel aplica enmascaramiento elemento a elemento en cada uno de esos bloques. En cambio, procesa sin máscara los bloques interiores del triángulo causal.

<!--en:e92c71e0-->
La documentación de cuDNN no especifica cómo se divide la matriz de puntuaciones en bloques, por lo que aquí suponemos que $b = 128$.

<!--en:245ed4f7-->
## Atención lineal

<!--en:5dddedf6-->
### Cálculo de la puntuación mediante una función núcleo

<!--en:837adff3-->
En lugar de restringir los pares para los que se calcula una puntuación, la *atención lineal* :cite:`Katharopoulos.Vyas.Pappas.ea.2020` sustituye la similitud exponencial $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ por una función núcleo de similitud factorizada $K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$. Esta función usa un mapa de características no negativo $\phi: \mathbb{R}^{d_h} \to
\mathbb{R}_+^{d_h}$ que se aplica elemento a elemento. Por la asociatividad de la multiplicación de matrices,

<!--en:90221679-->
lo que evita formar la matriz de $n \times n$ dada por $\phi(\mathbf{Q})\phi(\mathbf{K})^\top$ y permite usar una matriz de $d_h \times d_v$ que resume las claves y los valores. Con una máscara causal ($s \le t$), al extraer $\phi(\mathbf{q}_t)^\top$ como factor común de las sumas del numerador y del denominador, obtenemos

<!--en:ca86aed8-->
Como en el trabajo de :citet:`Katharopoulos.Vyas.Pappas.ea.2020`, elegimos $\phi(x) =
\mathrm{elu}(x) + 1 > 0$ y aplicamos esta función elemento a elemento. Sumamos una pequeña constante $\epsilon = 10^{-6}$ al denominador para evitar el subdesbordamiento (en inglés, underflow) en float32. Las sumas acumuladas (en inglés, prefix sums) $(\mathbf{S}_t,
\mathbf{z}_t)$ satisfacen la recurrencia lineal

<!--en:715e1249-->
que convierte la atención causal en una red neuronal recurrente (en inglés, recurrent neural network, RNN). Su estado oculto incluye una matriz de memoria asociativa de $d_h \times d_v$ que se actualiza mediante productos exteriores (en inglés, outer products). Se trata de un *programador de pesos rápidos* (en inglés, fast weight programmer) :cite:`Schlag.Irie.Schmidhuber.2021`. Podemos evaluar la :eqref:`eq_linear-attn` en paralelo mediante sumas acumuladas (`cumsum`) o de forma recurrente, paso a paso, en cuyo caso se usa $O(d_h d_v)$ de memoria:

<!--en:5dbd7fcc-->
### Cálculo por bloques

<!--en:077f177e-->
Durante el entrenamiento en GPU, materializar las $n$ matrices intermedias $\mathbf{S}_t \in \mathbb{R}^{d_h \times d_v}$ en `linear_attention_parallel` requiere $O(n d_h d_v)$ de memoria (256 MiB por cabeza para $n = 16{,}384, d_h = d_v
= 64$). Por su parte, `linear_attention_recurrent` ejecuta $n$ pasos vectoriales secuenciales que aprovechan poco los núcleos matriciales de la GPU. Combinamos ambos métodos al dividir la secuencia en bloques de longitud $c$ :cite:`Yang.Wang.Shen.ea.2024`. Para un bloque que comienza en $t_0$ con el estado previo $(\mathbf{S}, \mathbf{z})$, obtenemos

<!--en:1ffb2719-->
de modo que tanto la atención dentro de cada bloque ($c \times c$) como la propagación del estado entre bloques se calculan mediante multiplicaciones de matrices densas. En total se necesitan $O(nc(d_h + d_v) + n d_h d_v)$ operaciones de punto flotante y solo se almacenan $n/c$ estados, uno por bloque:

<!--en:b56ce3a6-->
Las tres formas producen exactamente las mismas salidas, salvo por los errores de redondeo en float32. El estado recurrente ocupa unos 16 KiB por cabeza ($64 \times 64 + 64$ números de punto flotante), sea cual sea la longitud de la secuencia:

<!--en:15de51ec-->
### Capacidad y concentración de los pesos

<!--en:546a03e8-->
Comprimir un número arbitrario de pares clave-valor en una matriz de estado de $d_h \times d_v$ tiene dos costos fundamentales:

<!--en:7f2398c8-->
1. **Capacidad asociativa finita:** Como $\phi(\mathbf{k}_s) \in
   \mathbb{R}_+^{d_h}$ tiene componentes no negativos, una consulta puede aislar un valor almacenado sin interferencia solo si los vectores de características de las claves son casi ortogonales (sus soportes son casi disjuntos). Esto limita la recuperación exacta a un máximo de $d_h$ claves.

<!--en:d4398c65-->
2. **La temperatura no concentra los pesos:** En la atención softmax, al multiplicar una consulta por $\beta > 1$, el cociente entre dos pesos queda dado por la exponencial de la diferencia de puntuaciones escalada ($e^{\beta \Delta}$). Así, la distribución de pesos tiende a un vector one-hot cuando $\beta \to \infty$. En la atención lineal con $\phi(x) = \mathrm{elu}(x) + 1$, al multiplicar $\mathbf{q}$ por un valor grande de $\beta$ obtenemos $\phi(\beta \mathbf{q}) \approx \beta\,
   \mathrm{relu}(\mathbf{q})$. Por tanto, el factor de escala $\beta$ se cancela entre el numerador y el denominador (ejercicio :exref:`ex_attention-at-scale-feature-map`):

<!--en:29ab3538-->
### Tasa de recuperación de cada mecanismo

<!--en:e6db1d18-->
Ambos límites, junto con el de la ventana, aparecen en la búsqueda más sencilla que podemos plantear. Almacenamos $N$ pares clave-valor aleatorios de anchura $d_h = 64$ y usamos una de las claves almacenadas como consulta. Contamos un acierto si el producto interno de la salida con el valor correcto supera al producto interno con cualquier otro valor almacenado. Comparamos cuatro mecanismos. El primero es la atención softmax densa. El segundo usa una ventana que solo abarca los últimos $w = 16$ pares. El tercero usa atención lineal con el mapa de características elu+1. El cuarto consulta el *estado de productos exteriores* mediante $\mathbf{q}^\top \sum_i \mathbf{k}_i \mathbf{v}_i^\top$. Equivale a la atención lineal con la identidad como mapa de características y sin factor de normalización. Así se mide por separado la capacidad de un estado de $d_h
\times d_v$:

<!--en:f41101d4-->
La atención softmax encuentra el par para todos los valores de $N$ del experimento. La ventana solo lo encuentra si está entre los últimos $w$ pares. Por tanto, su tasa de recuperación es de aproximadamente $w/N$. Recupera el par en todos los ensayos para $N = 16$, en una cuarta parte para $N = 64$ y en un pequeño porcentaje para $N = 1{,}024$. Más llamativo es que la atención lineal con elu+1 falle incluso para $N = 16$, cuando el número de filas del estado cuadruplica el de pares que debe almacenar. Sus pesos no pueden concentrarse, de modo que la salida se aproxima a la media de todos los valores almacenados y el valor correcto apenas se distingue.

<!--en:39c07a5c-->
El estado de productos exteriores da resultados mucho mejores y muestra con claridad el límite de capacidad. Para la consulta $\mathbf{q} = \mathbf{k}_j$, la salida es $\|\mathbf{k}_j\|^2\, \mathbf{v}_j \approx d_h \mathbf{v}_j$ más la interferencia $\sum_{i \ne j} (\mathbf{k}_j^\top \mathbf{k}_i)\, \mathbf{v}_i$ de los demás pares. La magnitud típica de cada coeficiente de interferencia es de aproximadamente $\sqrt{d_h}$, por lo que la magnitud del ruido en relación con la señal es de aproximadamente $\sqrt{(N - 1)/d_h}$. La tasa de recuperación es casi perfecta hasta $N \approx d_h$, cae a unos dos tercios para $N = 4 d_h$ y es ya muy baja para $N = 16 d_h$. La atención softmax conserva los $N$ pares y recupera el valor correcto para cada $N$ del experimento. Un estado de tamaño fijo solo lo recupera de forma fiable mientras $N$ no supere por mucho su anchura.

<!--en:e1c036ad-->
## Elección de un mecanismo

<!--en:06b82224-->
* La **atención exacta con un kernel fusionado** es la opción predeterminada para contextos cortos o de longitud media. Permite la recuperación exacta en un solo salto con $O(n)$ de memoria de trabajo.

<!--en:0d13a5f4-->
* La **alternancia de capas con ventana deslizante y capas globales** es la práctica habitual en los Transformers de contexto largo, como Gemma 3. Las capas locales reducen la memoria que ocupa la caché KV y el número de operaciones de punto flotante necesarias para procesar los bloques. Las capas globales, intercaladas a intervalos regulares, permiten transmitir información entre dos posiciones cualesquiera en un solo salto.

<!--en:a42e3a7f-->
* La **atención lineal** necesita puertas de decaimiento dependientes de los datos para poder olvidar los elementos antiguos (véanse el ejercicio :exref:`ex_attention-at-scale-decaying-state` y el :numref:`chap_modern_rnn`). Para lograr una recuperación asociativa exacta, también necesita una arquitectura híbrida que intercale capas de atención completa con la función softmax (como en MiniMax-01, :cite:`MiniMax.2025`) :cite:`Arora.Eyuboglu.Zhang.ea.2024,Yang.Wang.Shen.ea.2024`.

<!--en:30ac03ff-->
## Resumen

<!--en:1bd57f3e-->
La atención con ventana deslizante limita cada consulta a las $w$ claves más recientes. Así reduce el número de operaciones aritméticas a $O(nw)$ y la memoria de la caché a $O(w)$. El campo receptivo teórico alcanza $1 + L(w - 1)$ tokens al apilar $L$ capas. Los modelos modernos de contexto largo intercalan capas de atención global a intervalos regulares entre estas capas locales para conservar la recuperación en un solo salto. En las GPU, los kernels que procesan la matriz de puntuaciones por bloques logran esta aceleración al omitir los bloques de $b \times b$ que la máscara excluye por completo. El enmascaramiento parcial en los límites de la banda supone un costo adicional. La atención lineal sigue un enfoque algebraico. Sustituye la puntuación exponencial por una función núcleo de similitud factorizada $\phi(\mathbf{q})^\top \phi(\mathbf{k})$. Así expresa la atención causal como una recurrencia de costo $O(n)$ con una matriz de estado de tamaño fijo $d_h \times d_v$. Esta forma permite entrenar la atención lineal por bloques en paralelo. Con un estado de tamaño fijo y características no negativas, cambiar la escala de las consultas no permite concentrar los pesos. Tampoco se pueden almacenar más de $O(d_h)$ claves ortogonales sin interferencia. Por eso, las arquitecturas de atención lineal que se usan en la práctica incorporan puertas de decaimiento dependientes de los datos e intercalan capas con la función softmax.

<!--en:2294243a-->
## Ejercicios

<!--en:5486f914-->
1. [code] **Bloques de un kernel fusionado.** Un kernel fusionado procesa bloques de $b \times b$ puntuaciones y omite un bloque solo si la máscara excluye todos sus elementos. Sea $T = n/b$.
    1. Demuestre que una máscara causal conserva $T(T+1)/2$ de los $T^2$ bloques. Suponga que cada bloque tiene más de un elemento por lado. Demuestre que una ventana de anchura $w = kb$, para un entero positivo $k < T$, conserva $T(k + 1) - k(k + 1)/2$ bloques. Compruebe ambos recuentos con `tiles_visited`. ¿Cómo cambia el recuento cuando $w$ no es múltiplo de $b$?
    1. Se empaquetan varios documentos en una sola secuencia de $n = 2048$ tokens. La máscara combina la causalidad con la condición de «pertenecer al mismo documento», como en las máscaras de la :numref:`sec_attention-scoring-functions`. Utilice `tiles_visited` con $b = 128$ para comparar cuatro documentos de 512 tokens cada uno con cuatro documentos de 1000, 600, 300 y 148 tokens. Explique por qué se procesan más bloques cuando los límites de los documentos no coinciden con los de los bloques.

<!--en:371f2083-->
1. [code] **El mapa de características.** El mapa de características $\phi(x) =
   \mathrm{elu}(x) + 1$ que implementa `phi` es una de muchas opciones. Compárelo con $\phi(x) = \mathrm{relu}(x)$ y $\phi(x) = \exp(x)$ en $n = 512$ consultas y claves aleatorias de anchura `d_h`. Aplique los mapas elemento a elemento.
    1. Para cada mapa, calcule la matriz de pesos de la atención lineal causal cuyos elementos son
       $$\frac{\phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_s)}{\sum_{s' \leq t} \phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_{s'})}, \qquad s \leq t,$$
       y mida la diferencia absoluta máxima respecto a la matriz de pesos que se obtiene al aplicar la función softmax con la máscara causal `d2l.masked_softmax(Q @ K.T / math.sqrt(d_h),
       d2l.causal_mask(n))`. Mida también la entropía media de las filas de la matriz de atención lineal.
    1. ¿Qué condición deben cumplir $\mathbf{q}_t$ y las claves $\mathbf{k}_1, \ldots, \mathbf{k}_t$ para que el mapa ReLU produzca una fila indefinida? Deduzca la probabilidad de que esto ocurra en la fila $t$ cuando todos los elementos son independientes y siguen la distribución normal estándar. Evalúe esa probabilidad para $t = 1$ con anchura $64$ y con anchura $4$.
    1. En esta sección multiplicamos las consultas por $\beta \in \{1, 4, 16\}$ y observamos el peso máximo. Repita el experimento con los mapas ReLU y exponencial, pero mida la entropía media de las filas. Para cada uno de los tres mapas, deduzca el límite de los pesos normalizados cuando $\beta \to \infty$. Explique por qué, en los casos en que los pesos de la atención softmax convergen a un vector one-hot, los de estos mapas en general no lo hacen.
   :exlabel:`ex_attention-at-scale-feature-map`

<!--en:ffa857b6-->
1. **Un mapa de características exacto.** ● La función núcleo de la atención softmax $K(\mathbf{q},
   \mathbf{k}) = \exp(\mathbf{q}^\top \mathbf{k} / \sqrt{d_h})$ también admite una factorización, pero solo con infinitas características.
    1. Desarrolle $K$ en serie de Taylor. Demuestre que el término de grado $p$ es igual a $\phi_p(\mathbf{q})^\top \phi_p(\mathbf{k})$ para un mapa de características $\phi_p$ de dimensión $d_h^p$ construido a partir del producto tensorial de $p$ copias de su argumento.
    1. Trunque la serie después del término de grado $2$. Demuestre que la función núcleo truncada es positiva para todo par de vectores $\mathbf{q}$ y $\mathbf{k}$, de modo que el factor de normalización de la :eqref:`eq_linear-attn` no puede anularse. Indique la dimensión del mapa de características que concatena $\phi_0$, $\phi_1$ y $\phi_2$. Para $d_h = 64$ y vectores de valor de dimensión $64$, calcule cuánta memoria ocupa el estado $(\mathbf{S}, \mathbf{z})$ en precisión simple y a partir de qué longitud $n$ la caché de claves y valores de una cabeza que usa la función softmax ocupa al menos la misma memoria. El mapa de características de Based corresponde a un truncamiento de este tipo :cite:`Arora.Eyuboglu.Zhang.ea.2024`.
    1. Dé por supuesto que la matriz de $n \times n$ cuyos elementos son $K(\mathbf{x}_i, \mathbf{x}_j)$ es definida positiva si los vectores $\mathbf{x}_1, \ldots, \mathbf{x}_n$ son distintos entre sí. Demuestre que ningún mapa de características de dimensión $D < n$ reproduce $K$ exactamente en esos puntos cuando las consultas y las claves coinciden.

<!--en:e3fd15be-->
1. [code] **Un estado con decaimiento.** ● Aplique al estado de la :eqref:`eq_linear-attn-recurrence` un factor de decaimiento escalar $\gamma \in (0, 1)$ de modo que
   $$\mathbf{S}_t = \gamma\, \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top, \qquad \mathbf{z}_t = \gamma\, \mathbf{z}_{t-1} + \phi(\mathbf{k}_t).$$
    1. Demuestre que la forma paralela pondera ahora la contribución de la posición $s$ a la salida en $t$ con el factor $\gamma^{t-s}$. Implemente esta forma mediante un cambio de escala de las sumas acumuladas de `linear_attention_parallel` con potencias de $\gamma$.
    1. Añada el decaimiento a `linear_attention_recurrent` y compruebe que las dos formas dan el mismo resultado para $n = 512$ y $\gamma = 0.99$.
    1. El cambio de escala multiplica el término de la posición $s$ por $\gamma^{-s}$ antes de calcular la suma acumulada. ¿A partir de qué longitud $n$ se produce un desbordamiento en precisión simple para $\gamma = 0.9$ y para $\gamma = 0.5$?
    1. Añada el decaimiento a `linear_attention_chunked`. Cambie la escala del término de cada posición respecto al inicio de su bloque. Propague el estado de un bloque al siguiente con la recurrencia que incorpora el decaimiento. Demuestre que no aparece ningún factor mayor que $\gamma^{-c}$. Ejecute la implementación con $\gamma = 0.5$, $n = 512$ y $c = 64$, y compare el resultado con el de la forma recurrente.
    1. Calcule a partir de qué distancia entre posiciones el peso $\gamma^{t-s}$ cae por debajo de $0.01$ para $\gamma = 0.99$. Una tarea exige recuperar un token situado $2000$ posiciones atrás. Los tokens intermedios son irrelevantes para la tarea. Explique por qué ningún valor fijo de $\gamma$ permite conservar ese token y descartar a la vez los tokens intermedios. ¿Qué se podría lograr si el factor de decaimiento se calculara a partir de la entrada de cada token?
   :exlabel:`ex_attention-at-scale-decaying-state`

<!--en:d968aeda-->
[Discusiones](https://d2l.discourse.group/t/36882)

<!--en:5c10d5ce-->
Atención con ventana, dispersa y lineal<br>**máscaras de ventana deslizante · campos receptivos de varios saltos · dispersidad por bloques · atención lineal con funciones núcleo · formas recurrente y por bloques**

<!--en:d039d0df-->
::: {.slide title="Por qué la atención exacta con un kernel fusionado sigue requiriendo tiempo O(n²)"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:d9617a11-->
- FlashAttention evita materializar en HBM la matriz de puntuaciones de tamaño $O(n^2)$. Para $n = 32{,}768$ ($T = 256$ filas de bloques de lado $b = 128$), el kernel aún visita $T(T+1)/2 = \mathbf{32{,}896}$ bloques. La atención completa conserva en caché las claves y los valores de los $32{,}768$ tokens.

<!--en:2069a223-->
- Para reducir el número de operaciones por debajo de $\Theta(n^2 d)$ y acotar la memoria durante la generación, hay que **puntuar menos pares** ($511$ bloques con ventanas) o **factorizar la función núcleo de similitud** (estado de $d_h \times d_v$ en la atención lineal).

<!--en:c512d92b-->
::: {.slide title="Dos estrategias de diseño para la atención de costo O(n)"}

<!--en:5d233c39-->
[Compromisos de diseño]{.kicker}

<!--en:c4f28ad4-->
- **Estrategia 1, atención con ventana deslizante:** Limita cada consulta $i$ a las $w$ claves más recientes ($i - w < j \le i$). Dentro de la ventana, la función softmax conserva su capacidad de concentrar los pesos, con un costo de $O(nw)$.

<!--en:9d141887-->
- **Estrategia 2, atención lineal:** Sustituye $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ por el producto $\phi(\mathbf{q})^\top\phi(\mathbf{k})$ de dos vectores de características no negativos. Así resume todas las claves y los valores anteriores en una matriz de estado de dimensiones fijas $d_h \times d_v$.

<!--en:4013534e-->
::: {.slide title="Atención con ventana deslizante: la máscara causal en banda"}

<!--en:b0d9df37-->
[Atención local]{.kicker}

<!--en:2edb9e62-->
Una ventana deslizante causal de anchura $w$ permite que la consulta $i$ atienda a la clave $j$ si y solo si $j \le i$ (causalidad) e $i - j < w$ (localidad):

<!--en:2e3195dd-->
- **Conjunción booleana:** `window_mask(n, w)` combina mediante un Y lógico (`&`) la máscara `d2l.causal_mask(n)` y la restricción sobre el desplazamiento `i[:, None] - i[None, :] < w`.

<!--en:3838cff9-->
- **Recuento lineal de pares:** El triángulo causal conserva $n(n+1)/2$ pares activos y la banda deslizante conserva a lo sumo $nw$ pares ($\approx 4.2 \times 10^6$ en la banda frente a $5.4 \times 10^8$ en el triángulo para $n = 32{,}768, w = 128$).

<!--en:27a1a8a5-->
::: {.slide title="Crecimiento del campo receptivo al apilar capas con ventana deslizante"}

<!--en:74d84392-->
[Propagación en varios saltos entre capas]{.kicker}

<!--en:44a7314d-->
- Al apilar $L$ capas con ventana deslizante de anchura $w$, el campo receptivo se extiende hasta $w - 1$ posiciones hacia atrás por capa:
  $$\textrm{Receptive Field}(L, w) = 1 + L(w - 1)$$

<!--en:5fa10706-->
- **Alcance teórico y atenuación por salto:** Alcanzar una distancia $\Delta$ requiere $\lceil \Delta / (w - 1) \rceil$ saltos entre capas. Con pesos uniformes en cada ventana ($w = 4, L = 4$), el token situado en el límite, a distancia $\Delta = 12$, contribuye a la salida con un peso de $(1/4)^4 = 1/256$.

<!--en:19fbeaa7-->
::: {.slide title="Intercalación de capas de atención con ventana y capas globales"}

<!--en:e878e77c-->
[Arquitecturas híbridas de contexto largo]{.kicker}

<!--en:ac07ac06-->
- Los Transformers modernos de contexto largo intercalan $r$ capas con ventana por cada $1$ capa de atención global completa:
  $$\frac{\textrm{Hybrid Cache}}{\textrm{All-Global Cache}} = \frac{r \min(n, w) + n}{(r + 1)\,n} \;\xrightarrow{\;n \gg w\;}\; \frac{1}{r + 1}$$

<!--en:5f253d61-->
- **Gemma 3 ($r = 5, w = 1{,}024$):** Reduce la caché KV al **$17.3\%$** de la que usarían solo capas globales para $n = 128\text{K}$ y garantiza un camino de atención global de un solo salto cada seis capas.

<!--en:8bb505fb-->
::: {.slide title="Evaluación de la banda por bloques con costo O(nw)"}

<!--en:bc1cb38c-->
[Implementación por bloques]{.kicker}

<!--en:d4e67c74-->
Aunque se aplique `window_mask(n, w)` en el cálculo denso de un producto matricial de $n \times n$, se calculan las $n^2$ puntuaciones. Para que tanto el tiempo como la memoria sean $O(nw)$, `windowed_attention` agrupa las consultas en bloques de $w$ y calcula las puntuaciones de cada bloque solo respecto a dos bloques de claves, el correspondiente y el anterior ($2nw$ puntuaciones):

<!--en:0f2239b1-->
::: {.slide title="Cómo aprovechan los kernels fusionados la dispersidad por bloques de la máscara"}

<!--en:507b5f02-->
[Omisión de bloques en el kernel de GPU]{.kicker}

<!--en:acca214e-->
- Los kernels de GPU que trabajan por bloques (FlashAttention, los kernels de tipo FlexAttention y los de cuDNN) dividen la matriz de puntuaciones de $n \times n$ en bloques de $b \times b$ (por lo general, $b = 128$). Omiten un bloque **solo si la máscara excluye todos sus $b^2$ elementos**.

<!--en:03709e14-->
- Para $n = 2{,}048$ y $b = w = 128$ ($T = n/b = 16$ filas de bloques):
  - **Máscara causal:** Se visitan $T(T+1)/2 = 136$ de los $256$ bloques (**$53.1\%$**).
  - **Ventana deslizante ($w = 128$):** Se visita el bloque diagonal de cada fila y, a partir de la segunda fila, su vecino inmediato a la izquierda. En total se visitan $2T - 1 = 31$ bloques (**$12.1\%$**).

<!--en:07b4d257-->
::: {.slide title="Comparación de tiempos entre kernels causales con ventana y densos" layout="tight"}

<!--en:56da99b6-->
[Crecimiento del tiempo de ejecución hasta 32K tokens]{.kicker}

<!--en:2dc398dd-->
- Se mide el tiempo de la atención causal densa y de la atención con ventana deslizante ($w = 128$) en el mismo kernel fusionado y compilado, con cálculos en `bfloat16` ($H = 32, d_h = 64$), desde $n = 512$ hasta $n = 32{,}768$:

<!--en:d7ba6423-->
- **Crecimiento lineal frente a cuadrático:** Por encima de $n = 2{,}048$, cada vez que se duplica $n$, el tiempo de la atención densa se cuadruplica. Con ventana, el tiempo crece linealmente ($2\times$ por cada duplicación).

<!--en:37e4d4b6-->
- **Aceleración de $> 30\times$ con $32\text{K}$ tokens:** Entre la mitad y las tres cuartas partes del cociente de $64.4\times$ entre los recuentos de bloques. El recuento atribuye el mismo trabajo a cada bloque visitado, por lo que da una cota superior de la aceleración.

<!--en:6a9ac9a5-->
::: {.slide title="Atención lineal: factorización de la función núcleo de similitud"}

<!--en:eb42d192-->
[Funciones núcleo factorizadas]{.kicker}

<!--en:10813951-->
- La **atención lineal** (Katharopoulos et al., 2020) sustituye $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ por $K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$, donde $\phi(x) = \mathrm{elu}(x) + 1 > 0$:
  $$\bigl(\phi(\mathbf{Q})\,\phi(\mathbf{K})^\top\bigr)\,\mathbf{V} \;=\; \phi(\mathbf{Q})\,\bigl(\phi(\mathbf{K})^\top \mathbf{V}\bigr)$$

<!--en:2e7187ec-->
- **Propiedad asociativa:** Calcular primero $\phi(\mathbf{K})^\top \mathbf{V} \in \mathbb{R}^{d_h \times d_v}$ reduce el costo de $\Theta(n^2 d_h)$ a **$\Theta(n d_h d_v)$** sin formar una matriz de $n \times n$.

<!--en:632b15be-->
::: {.slide title="La atención lineal causal como RNN de pesos rápidos"}

<!--en:6cf6f5bb-->
[Estado recurrente matricial]{.kicker}

<!--en:e39a46e9-->
- Con una máscara causal ($s \le t$), al extraer $\phi(\mathbf{q}_t)^\top$ como factor común de las sumas, la atención lineal causal se expresa mediante una recurrencia exacta:
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}, \qquad \mathbf{S}_t = \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top$$

<!--en:818751a9-->
- **Estado de tamaño constante durante la generación:** $(\mathbf{S}_t, \mathbf{z}_t)$ tiene un tamaño fijo de $d_h d_v + d_h$ elementos ($16.25\text{ KiB}$ en `float32` con $d_h = d_v = 64$) para cualquier longitud de secuencia $n$.

<!--en:ebf61ddf-->
::: {.slide title="Implementación paralela y recurrente de la atención lineal"}

<!--en:3e003ea9-->
[Dos formas de cálculo equivalentes]{.kicker}

<!--en:70efb962-->
Como el estado recurrente $\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$ es una suma acumulada, se puede calcular en paralelo con `cumsum` o paso a paso de forma secuencial. Forma paralela para el entrenamiento:

<!--en:f1f2d486-->
::: {.slide title="Implementación paralela y recurrente de la atención lineal (cont.)"}

<!--en:3e003ea9-2-->
[Dos formas de cálculo equivalentes]{.kicker}

<!--en:d9e27076-->
La forma recurrente para la generación mantiene un estado de forma $(d_h, d_v)$ y lo actualiza token a token:

<!--en:47f458fd-->
::: {.slide title="Atención lineal por bloques: entrenamiento que aprovecha el hardware"}

<!--en:2be2e366-->
[Forma paralela por bloques]{.kicker}

<!--en:dc37a9db-->
- **Descomposición por bloques (Yang et al., 2024):** Dividir la secuencia en $n/c$ bloques de longitud $c$ ($c = 64$). Para un bloque que empieza en $t_0$ con estado previo $(\mathbf{S}, \mathbf{z})$, la salida es
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S} + \sum_{t_0 \le s \le t} \big(\phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s)\big)\,\mathbf{v}_s^\top}{\phi(\mathbf{q}_t)^\top \mathbf{z} + \sum_{t_0 \le s \le t} \phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s) + \epsilon}$$

<!--en:11ae8593-->
- Los términos entre bloques ($\mathbf{Q}_p \mathbf{S}$) y dentro de cada bloque ($\mathrm{tril}(\mathbf{Q}_p \mathbf{K}_p^\top)\mathbf{V}_c$) se calculan mediante multiplicaciones de matrices densas (GEMM) en los Tensor Core. Solo se almacenan $n/c$ estados, uno por bloque.

<!--en:78c1bba5-->
::: {.slide title="Implementación y verificación de la atención lineal por bloques"}

<!--en:7c74fdb6-->
[Código por bloques y equivalencia]{.kicker}

<!--en:0cab97ec-->
`linear_attention_chunked` da los mismos resultados que las otras dos formas, salvo por el redondeo en `float32` ($\sim 10^{-7}$):

<!--en:9b0ee779-->
::: {.slide title="Comparación de tres modos de ejecución de la atención lineal"}

<!--en:eb93d8b3-->
[Comparación de sistemas]{.kicker}

<!--en:86d14685-->
- **Forma paralela (`cumsum`):** Materializa las $n$ matrices de estado ($256\text{ MiB}$ para $n = 16\text{K}$). Solo resulta útil para depurar con secuencias cortas.

<!--en:f301ba9f-->
- **Bucle recurrente:** El estado ocupa unos $16\text{ KiB}$ independientemente de la longitud de la secuencia ($O(1)$ por paso). Es ideal para generar token por token.

<!--en:ad504271-->
- **Forma por bloques ($c = 64$):** Usa operaciones GEMM en los Tensor Core y reduce la memoria para los estados en un factor de $64\times$. Así acelera el entrenamiento paralelo y el prefill.

<!--en:c822fc80-->
::: {.slide title="Límites de la atención lineal: capacidad y concentración de los pesos"}

<!--en:beae4b52-->
[Límites fundamentales]{.kicker}

<!--en:a260c2f9-->
Comprimir un historial ilimitado de pares clave-valor en una matriz de dimensiones fijas $d_h \times d_v$ mediante un mapa de características $\phi$ de dimensión finita impone dos límites fundamentales a la recuperación:

<!--en:a2443622-->
- **1. Capacidad finita para claves ortogonales ($\le d_h$ claves):** La matriz $\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$ es una suma de productos exteriores en $\mathbb{R}^{d_h \times d_v}$. Por eso, recuperar $\mathbf{v}_s$ sin interferencia exige que $\phi(\mathbf{q}_t)$ sea ortogonal a $\phi(\mathbf{k}_{s'})$ para todo $s' \neq s$. Esto solo es posible para un máximo de $d_h$ claves.

<!--en:da78c2d3-->
- **2. La temperatura no concentra los pesos:** En la función softmax, el cambio de escala $\mathbf{q} \mapsto \beta \mathbf{q}$ hace que el cociente entre el peso mayor y cualquier peso menor crezca exponencialmente ($e^{\beta\Delta} \to \infty$). Así, los pesos convergen a un vector one-hot. Para $\phi(x) = \mathrm{elu}(x) + 1$, con $\beta$ grande se obtiene $\phi(\beta \mathbf{q}) \approx \beta\,\mathrm{relu}(\mathbf{q})$ y el factor $\beta$ **se cancela entre el numerador y el denominador**.

<!--en:aa1a6cf0-->
::: {.slide title="Guía práctica para elegir un mecanismo de atención"}

<!--en:79da16e4-->
[Guía para elegir la arquitectura]{.kicker}

<!--en:611485e1-->
- **Contextos cortos o medianos ($n \le 32\text{K}$):** FlashAttention calcula la atención exacta con un kernel fusionado (tiempo $\Theta(n^2 d)$, recuperación completa en un solo salto).

<!--en:9aa817bd-->
- **Contextos largos ($n = 128\text{K}\text{--}1\text{M}$):** Se intercala una capa global cada cierto número de capas de ventana deslizante (p. ej., la proporción $5{:}1$ de Gemma 3 reduce la caché KV al $17\%$ de la que requieren las capas exclusivamente globales).

<!--en:10dee32b-->
- **Procesamiento en flujo con estado de tamaño constante:** Atención lineal con puertas o RNN modernas, con puertas de decaimiento $\gamma_t$ dependientes de la entrada, combinadas con capas de atención softmax en una arquitectura híbrida.

<!--en:0ace03ab-->
::: {.slide title="Repaso de conceptos: bloques, cachés y funciones núcleo lineales"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:e2f7e05b-->
1. **Ventana más estrecha que un bloque:** En un kernel fusionado con bloques de lado $b = 128$ y una secuencia de longitud $n = 2{,}048$ ($T = 16$ filas de bloques), una ventana causal de anchura $w = 128$ visita $2T - 1 = 31$ bloques. ¿Cuántos bloques de $128 \times 128$ visita el kernel si se reduce la anchura a $w = 32$?

<!--en:dacbd070-->
2. **Cambio de escala con el mapa de características ReLU:** En la atención lineal se usa $\phi(x) = \mathrm{relu}(x)$ y se multiplica un vector de consulta $\mathbf{q}_t$ por $\beta = 16$. Si $\phi(\mathbf{q}_t)^\top \mathbf{z}_t > 0$, ¿cuánto cambian los pesos de atención?

<!--en:d80f2efd-->
3. **Mapa de características de Taylor de grado 2 (Based):** El desarrollo $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h}) \approx 1 + \frac{\mathbf{q}^\top\mathbf{k}}{\sqrt{d_h}} + \frac{(\mathbf{q}^\top\mathbf{k})^2}{2d_h}$ admite una factorización mediante un mapa de características de dimensión $D = 1 + d_h + d_h^2$. Para $d_h = 64$, ¿cuánta memoria ocupa el estado $\mathbf{S}_t \in \mathbb{R}^{D \times d_v}$ ($d_v = 64$)? ¿A partir de qué longitud de secuencia $n$ ocupa más memoria la caché KV de la atención softmax?

<!--en:07dcea37-->
::: {.slide title="Repaso de conceptos: bloques, cachés y funciones núcleo lineales (respuestas)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:bc4d5998-->
1. **Siguen siendo $31$ bloques.** El kernel solo omite los bloques de $128 \times 128$ que están completamente vacíos. Con cualquier anchura $2 \le w \le 128$, la ventana alcanza el bloque vecino de la izquierda en todas las filas de bloques a partir de la segunda. El kernel visita exactamente los mismos $2T - 1 = 31$ bloques.

<!--en:31cbd9c5-->
2. **Ningún cambio en los pesos normalizados.** La igualdad $\mathrm{relu}(16x) = 16\,\mathrm{relu}(x)$ se cumple porque ReLU es positivamente homogénea de grado 1. En la normalización sin constante de estabilización, el factor $16$ se cancela exactamente entre el numerador y el denominador.

<!--en:356a13ac-->
3. **$D = 1 + 64 + 4{,}096 = 4{,}161$**, por lo que $\mathbf{S}_t$ almacena $4{,}161 \times 64$ números de punto flotante ($1.02\text{ MiB}$ en fp32). La caché KV de la atención softmax ($2 \times 64$ números de punto flotante por token) supera ese tamaño por primera vez con **$n = 2{,}081$ tokens**.

<!--en:7da8e1ec-->
::: {.slide title="Resumen: atención con ventana y atención lineal"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:51cbf751-->
| Concepto o variante | Regla matemática | Costo en tiempo y memoria | Compromiso principal o criterio práctico |

<!--en:dd7faa32-->
| **Ventana deslizante causal** | $j \le i$ e $i - j < w$ | $\Theta(nwd)$ operaciones de punto flotante y $O(wd)$ de memoria caché | Con $L$ capas se alcanzan $1 + L(w-1)$ tokens mediante saltos sucesivos entre capas |

<!--en:bd018e26-->
| **Atención híbrida con ventanas y capas globales** | $r$ capas con ventana por cada $1$ capa global | Fracción de la caché $\to \dfrac{1}{r+1}$ para $n \gg w$ | Conserva la recuperación a larga distancia en un solo salto con una fracción de la caché KV |

<!--en:2a9e9fbf-->
| **Dispersidad por bloques** | Se omite un bloque de $b \times b$ si y solo si sus $b^2$ elementos valen `False` | La ventana de anchura $w=b$ visita $2T-1$ bloques frente a $T(T+1)/2$ con la máscara causal densa | Aceleración de $> 30\times$ para $n=32\text{K}$. Elegir $w$ como múltiplo del tamaño de bloque y alinear los límites de los documentos empaquetados con los de los bloques de lado $b$ |

<!--en:b76af88d-->
| **Atención lineal** | $\mathbf{o}_t^\top = \dfrac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}$ | $\Theta(n d_h d_v)$ operaciones de punto flotante y **estado de tamaño $O(d_h d_v)$** | La asociatividad $(\phi(\mathbf{Q})\phi(\mathbf{K})^\top)\mathbf{V} = \phi(\mathbf{Q})(\phi(\mathbf{K})^\top\mathbf{V})$ elimina el factor $n^2$ |

<!--en:1ed986e8-->
| **Forma lineal por bloques** | Atención de $c \times c$ dentro de cada bloque y producto $\mathbf{Q}_p\mathbf{S}$ entre bloques | $\Theta(nc d_h + n d_h d_v)$ operaciones de punto flotante | Se ejecuta en los Tensor Core de la GPU sin almacenar las $n$ matrices de estado completas |

<!--en:42af3a35-->
| **Capacidad y concentración de los pesos** | $\operatorname{rank}(\mathbf{S}_t) \le d_h$. El factor $\beta$ se cancela con $\mathrm{elu}+1$ | Almacena como máximo $d_h$ claves ortogonales | Requiere puertas de decaimiento $\gamma_t$ dependientes de los datos y capas de atención softmax en la arquitectura híbrida |
