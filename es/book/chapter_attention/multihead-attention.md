<!--en:400213f5-->
# Autoatención y múltiples cabezas

<!--en:cc5898f1-->
En los ejemplos de la :numref:`sec_attention-scoring-functions`, las consultas (en inglés, queries) procedían de una secuencia y las claves (en inglés, keys) y los valores, de otra. Un modelo de lenguaje que solo tiene decodificador trabaja con una única secuencia. Para contextualizar cada token, las consultas, las claves y los valores deben obtenerse de esa misma secuencia.

<!--en:8d797dd7-->
Consideremos la oración *«Alice gave Bob the book»*. Para interpretar *gave*, hay que identificar a quien da (*Alice*), a quien recibe (*Bob*) y el objeto que se entrega (*book*). En la *autoatención* (en inglés, self-attention) :cite:`Cheng.Dong.Lapata.2016,Lin.Feng.Santos.ea.2017,Vaswani.Shazeer.Parmar.ea.2017`, cada token proyecta su representación en una consulta, una clave y un valor. Así, *gave* puede consultar las demás palabras de la oración y combinar sus valores.

<!--en:1a0dcb62-->
Sin embargo, una búsqueda por atención produce *una sola* distribución de probabilidad por consulta y devuelve un único vector que combina los valores. ¿Cómo puede un token recuperar varios argumentos distintos sin reducirlos a una sola media? Primero veremos paso a paso cómo funciona una sola cabeza de atención en la oración de cinco palabras. Luego demostraremos una cota inferior, mediante un argumento de teoría de la información, que explica por qué una cabeza no puede recuperar dos valores independientes. Por último, construiremos la *atención multicabeza* (en inglés, multi-head attention) y la *atención de consultas agrupadas* (en inglés, grouped-query attention, GQA).

<!--en:0c2e5121-->
## Autoatención

<!--en:3f14d969-->
En la autoatención, el vector $\mathbf{x}_i \in \mathbb{R}^d$ que representa cada token (la fila $i$ de la matriz $\mathbf{X} \in \mathbb{R}^{n \times d}$) desempeña tres funciones mediante las proyecciones lineales aprendidas $\mathbf{W}_q, \mathbf{W}_k \in
\mathbb{R}^{d \times d_h}$ y $\mathbf{W}_v \in \mathbb{R}^{d \times d_v}$. La *consulta* $\mathbf{x}_i\mathbf{W}_q$ indica qué busca el token. La *clave* $\mathbf{x}_i\mathbf{W}_k$ indica qué ofrece a otras consultas. El *valor* $\mathbf{x}_i\mathbf{W}_v$ indica qué contenido se devuelve al seleccionar el token. Al aplicar la atención de producto escalar escalado (en inglés, scaled dot-product attention), obtenemos una *cabeza* de anchura $d_h$:

<!--en:2f2a914f-->
### Una cabeza aplicada a una oración

<!--en:e3e04557-->
Para ver paso a paso cómo se calcula la :eqref:`eq_self-attention`, representemos cada palabra de *«Alice gave Bob the book»* mediante un vector de 9 dimensiones. Concatenamos un vector one-hot de 4 dimensiones para la función gramatical (persona, acción, cosa o palabra funcional) y otro de 5 dimensiones para la identidad de la palabra. Fijemos $\mathbf{W}_q$ y $\mathbf{W}_k$ para que proyecten solo el vector de función gramatical de 4 dimensiones en $d_h = 2$ dimensiones. Fijemos $\mathbf{W}_v$ para que extraiga el vector de 5 dimensiones que identifica la palabra:

<!--en:23607dad-->
| función | consulta | clave |

<!--en:18adebdb-->
| persona (Alice, Bob) | $(1, -1)$ | $(1, 1)$ |

<!--en:1081ffe0-->
| acción (*gave*) | $(1, 1)$ | $(1, -1)$ |

<!--en:e4a3936a-->
| cosa (book) | $(1, -1)$ | $(1, 1)$ |

<!--en:d3658a0d-->
| palabra funcional («the») | $(0, 0)$ | $(0, 0)$ |

<!--en:a236f130-->
Para *gave*, el producto escalar de la consulta $(1, 1)$ con la clave de cada sustantivo vale $2$, pues cada una de esas claves es $(1, 1)$. Con las claves de *gave* y *«the»*, el producto vale $0$. Al dividir por $\sqrt{2}$, obtenemos una puntuación escalada de $1.41$ para cada sustantivo y de $0$ para las demás palabras. La función softmax convierte estas puntuaciones en pesos de $e^{1.41}/(3e^{1.41} + 2) \approx 0.29$ para cada sustantivo y de $0.07$ tanto para *gave* como para *«the»* (véase la :numref:`fig_self-attention`).

<!--en:53fe71d5-->
![Una cabeza de autoatención aplicada a «Alice gave Bob the book», con las proyecciones fijadas a mano en el código anterior ($d_h = 2$). Cada token produce una consulta, una clave y un valor. La puntuación de la consulta de *gave*, $(1, 1)$, frente a cada clave se calcula con $\mathbf{q} \cdot \mathbf{k}/\sqrt{2}$. La función softmax convierte las puntuaciones $1.41$ y $0$ en los pesos $0.29$ y $0.07$. La salida de *gave* es la suma ponderada de los valores que identifican las cinco palabras.](../img/mdl-attention-self-attention.svg)

<!--en:a840f332-->
En cambio, la consulta $(1, -1)$ de cada sustantivo da una puntuación de $1.41$ a *gave* (peso $0.51$) y de $0$ a las demás palabras. La consulta de *«the»* es el vector cero, por lo que asigna el mismo peso a las cinco palabras ($0.20$ a cada una). Al aplicar una máscara causal, *gave* solo puede atender a *Alice* y a sí mismo. Al aplicar la función softmax a las puntuaciones $(1.41, 0)$ de esas dos posiciones, obtenemos los pesos $(0.80, 0.20)$.

<!--en:17631875-->
### Proyecciones distintas para consultas y claves

<!--en:2c869620-->
¿Por qué usamos matrices distintas $\mathbf{W}_q$ y $\mathbf{W}_k$? Si una sola proyección $\mathbf{u}_i = \mathbf{x}_i\mathbf{W}$ sirviera a la vez de consulta y de clave, la matriz de puntuaciones $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ sería simétrica y semidefinida positiva. Por la desigualdad de Cauchy-Schwarz, se cumpliría $s_{ij} \le
\sqrt{s_{ii}\, s_{jj}} \le \max(s_{ii}, s_{jj})$. Dos cosas serían entonces imposibles. Un verbo no podría asignar a un sustantivo una puntuación mayor que la que el sustantivo asigna al verbo, ya que $s_{ij} = s_{ji}$. Tampoco podrían dos tokens asignarse mutuamente puntuaciones mayores que las que cada uno se asigna a sí mismo. Un verbo solo puede dar a un sustantivo una puntuación mayor que la que se da a sí mismo si el sustantivo tiene una norma mayor. En ese caso, el sustantivo se da a sí mismo una puntuación mayor que la que da al verbo. Usar proyecciones distintas para consultas, claves y valores permite determinar por separado *quién busca*, *a quién se encuentra* y *qué contenido se transmite*.

<!--en:99a0ff66-->
## Límites de una sola cabeza

<!--en:07b351d6-->
En la oración de cinco palabras, *gave* combinó *Alice*, *Bob* y *book* en una sola media ponderada. Para cuantificar el cuello de botella que supone tener una sola distribución de atención por consulta, consideremos la *tarea de copiar ambos valores* (en inglés, copy-both task). Dos posiciones de origen contienen los vectores de valores $\mathbf{v}_1,
\mathbf{v}_2 \in \mathbb{R}^{d_v}$, gaussianos estándar e independientes. Sus claves son fijas y dependen solo de la posición. Una sola consulta debe producir mediante una lectura lineal (en inglés, linear readout) la concatenación $\mathbf{t} = [\mathbf{v}_1;
\mathbf{v}_2] \in \mathbb{R}^{2d_v}$.

<!--en:37b9ab15-->
Como las claves dependen solo de la posición, una sola cabeza asigna pesos fijos $(\alpha_1, \alpha_2)$ mediante la función softmax, con $\alpha_1 + \alpha_2 = 1$, y entrega a la lectura lineal una sola mezcla $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2
\in \mathbb{R}^{d_v}$.

<!--en:859946c7-->
**Proposición.** Consideremos una cabeza de atención con dos claves fijas que dependen solo de la posición, valores gaussianos estándar independientes $\mathbf{v}_1, \mathbf{v}_2 \in
\mathbb{R}^{d_v}$ y una lectura lineal. En la tarea de copiar ambos valores, el mínimo error cuadrático relativo que se puede alcanzar es $1/2$ para cualquier par de pesos $(\alpha_1, \alpha_2)$ de la función softmax.

<!--en:ece735db-->
**Demostración.** Dada la mezcla $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$, el estimador de $\mathbf{v}_1$ que minimiza el error cuadrático medio es la esperanza condicional $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] =
\tfrac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\, \mathbf{m}$. Este estimador es lineal en $\mathbf{m}$ y deja una varianza residual de $1 - \tfrac{\alpha_1^2}{\alpha_1^2

<!--en:50fc153a-->
+ \alpha_2^2} = \tfrac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$ por coordenada. Por simetría, al estimar $\mathbf{v}_2$ queda una varianza residual de $\tfrac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$ por coordenada. Para cada par de coordenadas correspondientes de los dos vectores, las varianzas residuales suman $1$ y las varianzas de los valores objetivo suman $2$. Por tanto, el error cuadrático relativo es $1/2$ para cualquier par $(\alpha_1, \alpha_2)$. $\blacksquare$

<!--en:f7b1f6f6-->
Para resolver la tarea de copiar ambos valores se necesitan (1) al menos dos *vectores de pesos* de atención linealmente independientes sobre las claves y (2) una *dimensión de salida* suficiente para dar cabida a las $2d_v$ coordenadas recuperadas (ejercicio :exref:`ex_multihead-what-the-bound-counts`). Comprobamos que $\sqrt{1/2}
\approx 0.707$ es la cota inferior para la raíz cuadrada del error cuadrático medio relativo de una sola cabeza. También mostramos que dos cabezas pueden repartir el peso entre ambas claves con vectores distintos, como $(0.88, 0.12)$ y $(0.12, 0.88)$. A partir de sus salidas, una lectura lineal puede invertir la matriz de mezcla de $2 \times 2$ con precisión de punto flotante (véase la :numref:`fig_one-head-averages`).

<!--en:2f2c9c93-->
![Un vector de pesos por consulta frente a dos. En la tarea de copiar ambos valores, una sola cabeza usa un único vector de pesos calculado con la función softmax, por lo que su salida mezcla los dos valores solicitados. Dos cabezas con vectores de pesos distintos producen dos mezclas a partir de las cuales una lectura lineal recupera ambos valores.](../img/mdl-attention-one-head-averages.svg)

<!--en:ebcc7705-->
## Atención multicabeza

<!--en:da5595ab-->
### Proyecciones de cada cabeza

<!--en:2d09fb9b-->
La *atención multicabeza* (en inglés, multi-head attention) :cite:`Vaswani.Shazeer.Parmar.ea.2017` ejecuta en paralelo $H$ cabezas independientes, cada una con sus propias proyecciones de consultas, claves y valores $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)}
\in \mathbb{R}^{d \times d_h}$:

<!--en:212ce8a9-->
y concatena las salidas de las cabezas antes de aplicar una proyección lineal final $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$ (:numref:`fig_multi-head-attention`):

<!--en:498d5312-->
![Atención multicabeza. Cada cabeza recibe las mismas consultas, claves y valores, proyecta los tres en su propio subespacio y calcula allí la atención. Las salidas de las cabezas se concatenan y se recombinan mediante una única proyección de salida.](../img/mdl-attention-multi-head.svg)

<!--en:4a9bfc4f-->
### Recuento de parámetros y operaciones de punto flotante

<!--en:60cddb2b-->
Si fijamos la anchura de cada cabeza en $d_h = d/H$, la dimensión total de las cabezas se mantiene en $H d_h = d$. Al colocar una junto a otra las $H$ matrices de proyección de las consultas, obtenemos una sola matriz de $d \times d$. Las matrices de proyección de claves, de valores y de salida tienen ese mismo tamaño. Si contamos cada operación de multiplicación y suma como $2$ operaciones de punto flotante (FLOPs), una capa de autoatención multicabeza que procesa $n$ tokens requiere

<!--en:8eea6b05-->
Para una capa de GPT-2 small ($d = 768$, $n = 1{,}024$), esto supone $4.8$ GFLOPs para las proyecciones, $3.2$ GFLOPs para calcular las puntuaciones y combinar los valores, y $2.4 \times 10^6$ parámetros. Tanto el número de parámetros como el recuento principal de operaciones de punto flotante son independientes del número de cabezas $H$. Al repartir las $d$ dimensiones entre $H$ cabezas, el costo de cada producto interno se multiplica por $1/H$ y se calculan $H$ productos. Solo el costo adicional de la función softmax, de orden $O(Hn^2)$, aumenta con $H$. Hay un límite práctico a cuánto podemos reducir $d_h$. Cuando $d_h = 1$, las puntuaciones escalares $q k_j$ son monótonas en $k_j$. Por tanto, una consulta solo puede concentrar el peso en las claves de uno de los extremos (ejercicio :exref:`ex_multihead-narrow-heads`). En la práctica, lo habitual es usar $d_h \in \{64, 128\}$.

<!--en:518a9550-->
### Comparación con la convolución y la recurrencia

<!--en:87722c23-->
La :numref:`fig_cnn-rnn-self-attention` y la :numref:`tab_cnn-rnn-attn` comparan la convolución 1D (:numref:`chap_cnn`), la recurrencia (:numref:`sec_rnn`) y la autoatención como capas de secuencia a secuencia que procesan $n$ tokens de dimensión $d$.

<!--en:7facde17-->
![Conectividad de las capas para secuencias de cinco tokens. Las aristas resaltadas muestran cómo llegan las entradas a la tercera salida en una sola capa. Una convolución con un núcleo de tamaño $k = 3$ toma información de las posiciones vecinas, una recurrencia transmite la información paso a paso a lo largo de la cadena y la autoatención conecta directamente cada posición con todas las demás. Debajo de cada panel se indica la longitud del camino entre tokens distantes y si las salidas se calculan en paralelo.](../img/mdl-attention-cnn-rnn-self-attention.svg)

<!--en:59403698-->
:Costo por capa de transformar $n$ tokens de dimensión $d$ en $n$ tokens de dimensión $d$.

<!--en:83a8eff7-->
| Tipo de capa | Complejidad | Operaciones secuenciales | Longitud máxima del camino |

<!--en:9e063211-->
| Convolución (núcleo de tamaño $k$) | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |

<!--en:dc1110ce-->
| Recurrencia | $O(nd^2)$ | $O(n)$ | $O(n)$ |

<!--en:30537b51-->
| Autoatención | $O(nd^2+n^2d)$ | $O(1)$ | $O(1)$ |

<!--en:9dbc3cf4-->
La autoatención requiere $O(1)$ pasos secuenciales, lo que permite el paralelismo completo durante el entrenamiento. La longitud máxima del camino entre dos tokens cualesquiera es de $O(1)$. Así se elimina la cadena recurrente de $O(n)$ pasos que debe recorrer el gradiente (:numref:`sec_bptt`). La contrapartida es el término cuadrático $4n^2 d$ del cálculo de las puntuaciones y la combinación de los valores. Este término supera el costo de las proyecciones, $8nd^2$, cuando $n > 2d$ ($n > 1{,}536$ para GPT-2 small).

<!--en:869d223f-->
### Implementación

<!--en:a10417bb-->
En `MultiHeadAttention`, una capa lineal para cada tipo de proyección calcula a la vez las proyecciones de las $H$ cabezas. La función `split_heads` cambia la forma del tensor de `(batch, length, H * d_h)` a `(batch, H, length, d_h)` para que `DotProductAttention` calcule la atención de todas las cabezas en una sola operación por lotes (:numref:`fig_head-split`). De forma predeterminada, las proyecciones omiten los sesgos aditivos (`bias=False`), como es habitual en los Transformers modernos. El parámetro `num_kv_heads` permite compartir cabezas de claves y valores (:numref:`subsec_kv-head-sharing`).

<!--en:c0a58c1c-->
![Cada cabeza corresponde a una rebanada de una misma proyección. Las consultas proyectadas de los $n$ tokens se dividen en $H$ rebanadas de columnas, cada una de anchura $d_h = d/H$. Estas rebanadas forman un eje de cabezas independiente. Cada cabeza calcula la atención por separado y las salidas vuelven a colocarse una al lado de otra antes de aplicar la proyección de salida $\mathbf{W}_o$. Las claves y los valores se dividen de la misma manera.](../img/mdl-attention-head-split.svg)

<!--en:fd005a61-->
Las funciones auxiliares `split_heads` y `merge_heads` (:numref:`fig_head-split`) combinan cambios de forma y transposiciones. Antes de calcular la atención, la primera descompone la última dimensión, de tamaño $H d_h$, para obtener un tensor con un eje explícito de cabezas y forma `(batch, num_heads, length, width)`. Después, la segunda vuelve a concatenar las salidas de las $H$ cabezas:

<!--en:5e388f4e-->
### Cabezas entrenadas en la tarea de copiar ambos valores

<!--en:3f1d9e60-->
Probamos ahora `MultiHeadAttention` con una anchura de $d = 16$ en la tarea de copiar ambos valores. Los vectores de valores tienen anchura $d_v = 8$ y se rellenan con ceros hasta alcanzar la anchura $16$. Las claves son $\mathbf{e}_1,
\mathbf{e}_2$ y la consulta es $\mathbf{e}_3$.

<!--en:31a7ba14-->
Para cada número de cabezas $H \in \{1, 2, 4\}$, entrenamos el modelo con dos semillas aleatorias. Todas las configuraciones tienen la misma anchura total, $d = 16$, y el mismo número de parámetros, $1{,}024$. Comparamos el error de reconstrucción relativo y el peso de atención $\alpha_1$ que cada cabeza asigna al primer vector de valores $\mathbf{v}_1$:

<!--en:d114c806-->
Todas las configuraciones tienen $4 \times 16^2 = 1{,}024$ parámetros. Tal como predice la proposición, con $H = 1$ el error se estanca en la cota $\sqrt{1/2} \approx 0.71$. Con $H \in \{2, 4\}$, las cabezas aprenden vectores de pesos distintos y el error se reduce a $\sim 10^{-7}$.

<!--en:beca7c1b-->
### Claves y valores compartidos

<!--en:464dc5de-->
Durante la generación autorregresiva, almacenamos en caché las claves y los valores de las posiciones anteriores. Así, cada nuevo token puede atender a todas esas posiciones sin volver a calcular sus proyecciones (:numref:`sec_kv-cache`). La *atención de consultas agrupadas* (en inglés, grouped-query attention, GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` divide el tamaño de esta caché por $H / H_\textrm{kv}$. Cada grupo de $H /
H_\textrm{kv}$ cabezas de consulta comparte una cabeza de claves y valores. Si fijamos $H_\textrm{kv} = 1$, obtenemos la *atención de consulta múltiple* (en inglés, multi-query attention, MQA) :cite:`Shazeer.2019`.

<!--en:bd0eb6e6-->
En la tarea de copiar ambos valores, las cabezas de valores compartidas abarcan como máximo $H_\textrm{kv}
d_h$ coordenadas por valor. Por tanto, para recuperar un valor de dimensión $d_v$ se requiere que $H_\textrm{kv} d_h \ge d_v$ (ejercicio :exref:`ex_multihead-sharing-keys-and-values`). Con $d = 16$ y $d_v = 8$, las configuraciones $(H, H_\textrm{kv}) = (2, 1)$ y $(4, 2)$ cumplen $H_\textrm{kv} d_h =
8$ y resuelven la tarea con precisión de máquina en fp32. En la configuración $(4, 1)$, en cambio, $H_\textrm{kv}
d_h = 4$ y el error vuelve a estancarse en $0.71$, aunque las cuatro cabezas de consulta aprenden vectores de pesos distintos:

<!--en:b43e5cd7-->
## Atención cruzada

<!--en:55b15d40-->
La autoatención usa la misma secuencia $\mathbf{X}$ para las consultas, las claves y los valores (`attention(X, X, X)`). En cambio, la *atención cruzada* (en inglés, cross-attention) toma las consultas de una secuencia de destino $\mathbf{A}$ y las claves y los valores de una secuencia de origen $\mathbf{B}$ (`attention(A, B, B)`). La salida tiene una fila por cada token de $\mathbf{A}$. Los Transformers con arquitectura codificador-decodificador usan la atención cruzada para leer la oración de origen codificada durante la traducción. Los modelos multimodales la usan para que los tokens de texto consulten las características visuales :cite:`alayrac2022flamingo`.

<!--en:69f61a19-->
Incluso con varias cabezas, la autoatención sin máscara ni información posicional sigue sin distinguir el orden de las palabras. Si intercambiamos *Alice* y *Bob* en *«Alice gave Bob the book»*, la salida en la posición de *gave* sigue siendo la misma. En la :numref:`sec_positional-information` veremos cómo incorporar información posicional para distinguir el orden de la secuencia.

<!--en:30ac03ff-->
## Resumen

<!--en:656c96ac-->
La autoatención proyecta cada token de una secuencia en una consulta, una clave y un valor. Así conecta cada par de posiciones en $O(1)$ pasos secuenciales, con un camino de longitud $O(1)$ y un costo total de $O(nd^2 + n^2d)$ operaciones de punto flotante. Como una sola cabeza forma una única combinación convexa de valores por consulta, su error cuadrático relativo es de al menos $1/2$ cuando debe recuperar dos valores independientes a la vez. La atención multicabeza supera este cuello de botella. Ejecuta en paralelo $H$ cabezas de anchura $d_h = d/H$, cada una en su propio subespacio, y combina sus salidas mediante $\mathbf{W}_o$. El número de parámetros es $4d^2$ y el recuento principal de operaciones de punto flotante es $8nd^2 + 4n^2d$. Ambos son independientes de $H$. En la atención de consultas agrupadas y en la atención de consulta múltiple, las cabezas de consulta se agrupan para compartir $H_\textrm{kv} < H$ cabezas de claves y valores. Así, el tamaño de la caché KV durante la generación se divide por $H/H_\textrm{kv}$. Se conserva la capacidad de recuperación siempre que la anchura total de los valores compartidos, $H_\textrm{kv} d_h$, baste para representar las características recuperadas.

<!--en:2294243a-->
## Ejercicios

<!--en:f62bba76-->
1. [code] **Cabezas estrechas.** Con $d_h = d/H$, el recuento principal de operaciones de punto flotante de la :eqref:`eq_multihead-flops` no depende de $H$. Por tanto, parece que se puede aumentar el número de cabezas hasta $H = d$ sin costo adicional. Considere una cabeza sin máscara con puntuaciones $\mathbf{q}^\top \mathbf{k}_j / \sqrt{d_h}$ para las claves $\mathbf{k}_1,
   \ldots, \mathbf{k}_m \in \mathbb{R}^{d_h}$. Diremos que una consulta se concentra en la clave $j$ si el peso asignado a $\mathbf{k}_j$ tiende a uno al multiplicar la consulta por un factor que crece sin límite.
    1. Para $d_h = 1$ y claves escalares distintas, demuestre que los pesos de cualquier consulta son monótonos en función de $k_j$. Deduzca que las consultas de una cabeza de este tipo solo pueden concentrarse en la clave mayor o en la menor.
    1. Demuestre que, para $d_h = 2$ y cualquier asignación de consultas a claves, es posible elegir las claves y las consultas de modo que cada una de las $n$ consultas se concentre en la clave que le corresponde.
    1. A partir de estos dos resultados, indique qué patrones de atención deja de poder representar una capa a medida que $H$ se acerca a $d$.
    1. Mida el tiempo de la pasada hacia adelante de `MultiHeadAttention` con dropout 0 al calcular la autoatención con $d = 256$ y $n = 512$ en un minilote de $8$ secuencias para cada $H \in \{1, 2, 4, 8, 16, 32, 64\}$. Haga primero una llamada de calentamiento. En la medición, espere a obtener el resultado antes de detener el cronómetro. Indique el cociente entre el tiempo de la configuración más lenta y el de la más rápida. Identifique el costo que crece con $H$ y que la :eqref:`eq_multihead-flops` omite. Compruebe que explica la tendencia observada.
   :exlabel:`ex_multihead-narrow-heads`

<!--en:2bd25bf1-->
1. [code] **Las cabezas como rebanadas.** `MultiHeadAttention` calcula tres proyecciones de anchura $d$, una para las consultas, otra para las claves y otra para los valores. Con `split_heads` divide cada proyección en cabezas.
    1. A la cabeza $i$ le corresponde una rebanada de las características de salida de `W_q`, `W_k` y `W_v`. Determine qué características de entrada de `W_o` reciben la salida de esa cabeza. Implemente una pasada hacia adelante que recorra las cabezas en un bucle. Para cada cabeza, aplique las rebanadas correspondientes de las proyecciones y llame una sola vez a `d2l.DotProductAttention`. Compruebe con entradas aleatorias y una máscara de relleno que obtiene la misma salida que `MultiHeadAttention` con dropout 0. Amplíe el bucle al caso `num_kv_heads < num_heads`.
    1. Sustituya el cuerpo de `split_heads` por `X.reshape(X.shape[0], num_heads, X.shape[1], -1)`, que devuelve un tensor de la misma forma. Describa qué números contiene ahora cada «cabeza». Muestre con entradas aleatorias que la salida cambia y explique por qué ninguna comprobación de la forma puede detectar el error. ¿Hay alguna combinación de longitud y anchura de la entrada para la que coincidan las dos versiones?

<!--en:88289fc0-->
1. **Permutación de la secuencia de origen.** En la atención cruzada, las consultas proceden de $\mathbf{A} \in \mathbb{R}^{n \times d}$ y las claves y los valores, de $\mathbf{B} \in \mathbb{R}^{m \times d}$. Ninguna de las dos secuencias contiene información posicional. Sea $\boldsymbol{\Pi}$ una matriz de permutación de $m \times m$.
    1. Demuestre que, en ausencia de máscara, sustituir $\mathbf{B}$ por $\boldsymbol{\Pi}\mathbf{B}$ tanto en el argumento de las claves como en el de los valores conserva la salida de `MultiHeadAttention`. Demuestre que, si la sustitución se hace solo en el argumento de las claves, la salida cambia en general.
    1. Suponga ahora que una máscara de relleno marca como válidas solo las primeras $\ell$ filas de $\mathbf{B}$. ¿Qué permutaciones conservan la salida si la máscara se mantiene fija?
   :exlabel:`ex_multihead-permuting-the-source`

<!--en:eb00465c-->
1. [code] **Cabezas casi idénticas.** ● Dos cabezas con pesos $(0.5 + \epsilon, 0.5 - \epsilon)$ y $(0.5 - \epsilon, 0.5 +
   \epsilon)$ producen dos mezclas distintas. Por tanto, la lectura lineal recupera exactamente los dos valores originales para todo $\epsilon > 0$.
    1. Escriba la matriz de mezcla de $2 \times 2$, calcule sus valores propios y vectores propios y exprese su número de condición en función de $\epsilon$.
    1. Añada a las dos mezclas ruido gaussiano independiente con desviación estándar $\sigma = 0.01$. Mida el error con `readout_error` para $\epsilon \in \{0.4, 0.1, 0.03, 0.01, 0.003, 0.001\}$. Represente el error en función de $\epsilon$ con ambos ejes en escala logarítmica. Lea en la gráfica la pendiente del tramo recto y explíquela a partir del número de condición del apartado (a).
    1. En una capa recién inicializada, el vector de pesos que cada cabeza asigna a las dos posiciones de la tarea de copiar ambos valores es cercano a $(0.5, 0.5)$. Modifique `train_copy_both` para que registre cada 20 pasos el error relativo y los pesos de cada cabeza. Represente ambas magnitudes para $H = 2$. Explique la forma de la curva de error durante los primeros cientos de pasos a partir del condicionamiento de la matriz de mezcla. Repita el experimento para $H = 8$. Al final del entrenamiento, distinga las cabezas con un vector de pesos casi one-hot, las que reparten el peso entre las dos posiciones con vectores distintos entre sí y las que tienen un vector casi idéntico al de otra cabeza.
   :exlabel:`ex_multihead-nearly-identical-heads`

<!--en:9c826093-->
1. **La cota y el número de dimensiones.** ● La proposición de la :numref:`subsec_one-mixture-bottleneck` fija los pesos de la función softmax. Para obtener la cota del error basta una condición más débil. La lectura recibe un único vector $\mathbf{m} \in \mathbb{R}^{d_v}$ y debe producir el valor objetivo $\mathbf{t} \in \mathbb{R}^{2d_v}$.
    1. Sea $\mathbf{m} \in \mathbb{R}^{d_v}$ una función cualquiera de $\mathbf{v}_1$ y $\mathbf{v}_2$, que puede ser incluso una mezcla cuyos pesos dependan de los valores. Sea $\mathbf{W}_o \in \mathbb{R}^{d_v
       \times 2d_v}$ una matriz cualquiera. Demuestre que
       $$\mathbb{E}\,\|\mathbf{m}\mathbf{W}_o - \mathbf{t}\|^2 \geq \tfrac{1}{2}\, \mathbb{E}\,\|\mathbf{t}\|^2.$$
       Deduzca que la cota sigue siendo válida si se usan claves que dependen del contenido, más capas o una conexión residual, siempre que la lectura sea lineal y reciba $d_v$ números.
    1. Una capa de anchura $d$ con dos cabezas de anchura $d_h = d/2$ recibe los valores $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d/2}$ con relleno de ceros hasta la anchura $d$. Especifique los pesos de atención de cada cabeza, las proyecciones de valores $\mathbf{W}_i^{(v)}$ y una proyección de salida $\mathbf{W}_o$ que resuelvan la tarea de forma exacta. Compare los pesos que eligió con los que se imprimen en la :numref:`subsec_copy-both-learned`.
    1. Generalice la proposición a $k$ posiciones de origen con valores gaussianos estándar independientes $\mathbf{v}_1, \ldots, \mathbf{v}_k \in
       \mathbb{R}^{d_v}$ y valor objetivo $[\mathbf{v}_1; \ldots;
       \mathbf{v}_k]$. Cada una de las $H$ cabezas aplica pesos fijos a los valores. Los pesos de la cabeza $i$ forman la fila $i$ de una matriz $\mathbf{A} \in \mathbb{R}^{H \times k}$ y una lectura lineal recibe las $H$ mezclas. Demuestre que el error cuadrático relativo mínimo es
       $$1 - \frac{\operatorname{rank}(\mathbf{A})}{k},$$
       y que con los pesos de la función softmax, cuyos elementos son todos positivos, se puede alcanzar $\operatorname{rank}(\mathbf{A}) = \min(H, k)$.
   :exlabel:`ex_multihead-what-the-bound-counts`

<!--en:a3a272ee-->
1. [code] **Claves y valores compartidos en la tarea de copiar ambos valores.** ● Considere una capa de anchura $d$ con $H$ cabezas de consulta de anchura $d_h = d/H$ y $H_\textrm{kv} < H$ cabezas de claves y valores.
    1. Use el recuento de dimensiones del ejercicio :exref:`ex_multihead-what-the-bound-counts` para demostrar que la capa puede resolver la tarea solo si $H_\textrm{kv} d_h \ge d_v$. Demuestre también que esta condición es suficiente.
    1. Entrene con `train_copy_both(2, 1)` una capa en la que dos cabezas de consulta compartan una cabeza de claves y valores. Identifique qué parámetros difieren entre las dos cabezas de consulta y cuáles comparten. Explique por qué la tarea de copiar ambos valores exige que difieran precisamente esos parámetros.
   :exlabel:`ex_multihead-sharing-keys-and-values`

<!--en:8c0660d6-->
[Discusiones](https://d2l.discourse.group/t/36770)

<!--en:fb0a1644-->
Autoatención, atención multicabeza y uso compartido de claves y valores<br>**autoatención · cuello de botella de una sola mezcla · cabezas en paralelo en distintos subespacios · recuento de operaciones de punto flotante y parámetros · GQA y MQA**

<!--en:629dbed1-->
::: {.slide title="Por qué una secuencia debe consultarse a sí misma de varias maneras"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:913159b7-->
- **Varios argumentos sintácticos:** En *«Alice gave Bob the book»*, interpretar el verbo *gave* exige identificar a quien da (*Alice*), a quien recibe (*Bob*) y el objeto (*book*).

<!--en:b1a1ec0c-->
- **Cuello de botella de una sola cabeza:** Una cabeza de atención calcula *una sola* distribución de probabilidad por consulta y devuelve un único vector ($64$ números de punto flotante en GPT-2 small) con la media ponderada de los valores de los argumentos a los que atiende.

<!--en:289c384d-->
- **Cabezas en paralelo en distintos subespacios:** Con $H$ búsquedas independientes en paralelo, un token puede recuperar varios argumentos distintos a la vez.

<!--en:23178c32-->
::: {.slide title="Autoatención: tres proyecciones aprendidas por token"}

<!--en:bbfaf4b0-->
[Formulación de la autoatención]{.kicker}

<!--en:860561a9-->
- **Tres funciones distintas a partir de una sola entrada $\mathbf{X} \in \mathbb{R}^{n \times d}$:**
  $$\textrm{SelfAttention}(\mathbf{X}) = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_q)(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$$

<!--en:99dc0daf-->
- **Consulta ($\mathbf{q}_i = \mathbf{x}_i \mathbf{W}_q$):** Indica qué características del contexto busca la posición $i$.

<!--en:1ea92cb9-->
- **Clave ($\mathbf{k}_j = \mathbf{x}_j \mathbf{W}_k$) y valor ($\mathbf{v}_j = \mathbf{x}_j \mathbf{W}_v$):** La clave indica qué ofrece la posición $j$. El valor es el vector de contenido que se devuelve al seleccionar esa posición.

<!--en:8852c9e9-->
::: {.slide title="Por qué las consultas y las claves requieren matrices distintas"}

<!--en:ecf8bbbc-->
[Asimetría de la búsqueda]{.kicker}

<!--en:75e169c3-->
- **Restricción de simetría y semidefinitud positiva ($\mathbf{W}_q = \mathbf{W}_k = \mathbf{W}$):** Si se define $\mathbf{u}_i = \mathbf{x}_i \mathbf{W}$, la matriz de puntuaciones $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ resulta simétrica y semidefinida positiva.

<!--en:cd99b9cb-->
- **Cota de Cauchy-Schwarz a partir de las puntuaciones de cada token consigo mismo:**
  $$s_{ij} \le \sqrt{s_{ii}\,s_{jj}}$$

<!--en:2cc5405c-->
- **Limitación lingüística:** Las puntuaciones son simétricas ($s_{ij} = s_{ji}$). Como $s_{ij} \le \max(s_{ii}, s_{jj})$, es imposible que, entre un verbo y un sustantivo, *cada uno* prefiera al otro antes que a sí mismo. Usar matrices distintas ($\mathbf{W}_q \neq \mathbf{W}_k$) elimina ambas limitaciones.

<!--en:28f93a01-->
::: {.slide title="Ejemplo resuelto: una cabeza de atención en una oración de cinco palabras"}

<!--en:97c38671-->
[Autoatención paso a paso]{.kicker}

<!--en:02917136-->
Representar cada palabra de *«Alice gave Bob the book»* con un vector de $9\text{D}$ que concatena dos vectores one-hot: uno de $4\text{D}$ para la función gramatical y otro de $5\text{D}$ para la identidad de la palabra. Usar una cabeza de anchura $d_h = 2$:

<!--en:861bbde8-->
| Tokens | Función gramatical | Consulta $\mathbf{x}_i\mathbf{W}_q$ | Clave $\mathbf{x}_i\mathbf{W}_k$ |

<!--en:8f58c532-->
| *Alice, Bob* | Persona | $(1, -1)$ | $(1, 1)$ |

<!--en:a78be9d0-->
| *gave* | Acción (verbo) | $(1, 1)$ | $(1, -1)$ |

<!--en:a27ce4fd-->
| *book* | Cosa | $(1, -1)$ | $(1, 1)$ |

<!--en:cbe2064b-->
| *the* | Palabra funcional | $(0, 0)$ | $(0, 0)$ |

<!--en:f527de4c-->
- **Puntuaciones de *gave*:** Con la consulta $(1, 1)$, se obtiene un producto escalar de $2$ con la clave $(1, 1)$ de cada sustantivo y de $0$ con las claves de *gave* y *the*.

<!--en:3b0018f6-->
- **Cambio de escala y función softmax:** Al dividir por $\sqrt{2}$, se obtienen puntuaciones de $1.41$ para los tres sustantivos y de $0$ para las demás palabras. La función softmax asigna un peso de $e^{1.41}/(3e^{1.41}+2) \approx \mathbf{0.29}$ a cada sustantivo y de $\mathbf{0.07}$ tanto a *gave* como a *the*.

<!--en:ea20b190-->
::: {.slide title="Visualización de la autoatención con una cabeza en «Alice gave Bob the book»"}

<!--en:064c597f-->
[Geometría y enmascaramiento causal]{.kicker}

<!--en:aba99a9a-->
![Una cabeza de autoatención calcula la puntuación de «gave» frente a cada una de las cinco palabras.](../img/mdl-attention-self-attention.svg){.nostretch width=90%}

<!--en:e9abe0bc-->
::: {.slide title="Cálculo de la autoatención con una cabeza en «Alice gave Bob the book»"}

<!--en:064c597f-2-->
[Geometría y enmascaramiento causal]{.kicker}

<!--en:92f06108-->
::: {.slide title="El cuello de botella de una sola cabeza: la tarea de copiar ambos valores"}

<!--en:b8e68af2-->
[Límite según la teoría de la información]{.kicker}

<!--en:cb15d985-->
En la mezcla que recibió *gave*, los tres sustantivos tienen el mismo peso. Su contribución es $0.29\,\mathbf{v}_{\textrm{Alice}} + 0.29\,\mathbf{v}_{\textrm{Bob}} + 0.29\,\mathbf{v}_{\textrm{book}}$. Para cuantificar la limitación que impide a una sola cabeza separar varios argumentos, se define la **tarea de copiar ambos valores**:

<!--en:bb10351d-->
- **Planteamiento:** Dos posiciones de origen contienen valores gaussianos independientes $\mathbf{v}_1, \mathbf{v}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_v})$ y tienen claves fijas que solo dependen de la posición. Una sola consulta debe producir $\mathbf{t} = [\mathbf{v}_1; \mathbf{v}_2] \in \mathbb{R}^{2d_v}$ mediante una lectura lineal.

<!--en:141693ee-->
- **Cuello de botella de una sola mezcla:** Como las claves son fijas, una sola cabeza asigna pesos fijos $(\alpha_1, \alpha_2)$ y entrega a la lectura lineal un *único* vector de dimensión $d_v$ dado por $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$.

<!--en:3cb86014-->
![Una cabeza produce una sola mezcla. Dos cabezas producen dos mezclas con vectores de pesos linealmente independientes.](../img/mdl-attention-one-head-averages.svg){.nostretch width=100%}

<!--en:71066c75-->
::: {.slide title="Teorema: cualquier cabeza por sí sola pierde la mitad de la varianza"}

<!--en:4967cfe6-->
[Demostración de la cota inferior]{.kicker}

<!--en:48151b9e-->
- **Estimador óptimo de Bayes:** Dada la mezcla $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$, el estimador de $\mathbf{v}_1$ que minimiza el error cuadrático medio (MSE) es $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] = \frac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\,\mathbf{m}$. La varianza residual por coordenada es $\frac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$.

<!--en:878adbad-->
- **Conservación del error:** Al estimar $\mathbf{v}_2$, la varianza residual por coordenada es $\frac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$. Para cada par de coordenadas correspondientes, las varianzas residuales suman $1$ y las varianzas de los valores objetivo suman $2$. El MSE relativo es **$1/2$** (su raíz cuadrada es $\sqrt{1/2} \approx 0.707$) para *todo* par $(\alpha_1, \alpha_2)$.

<!--en:1c8e1201-->
- **Inversión exacta con dos cabezas:** Dos vectores de pesos distintos forman una matriz de mezcla invertible de $2 \times 2$.

<!--en:6d32d664-->
::: {.slide title="Inversión de la mezcla mediante dos cabezas, con precisión de máquina"}

<!--en:63718f6d-->
[Comprobación empírica]{.kicker}

<!--en:4b35ed12-->
Dos cabezas con vectores de pesos distintos producen mezclas con una matriz de mezcla invertible, incluso si ambas reparten el peso entre los dos valores como en $(0.88, 0.12)$ y $(0.12, 0.88)$. A partir del par de mezclas $[\mathbf{m}_1; \mathbf{m}_2] \in \mathbb{R}^{2d_v}$, una lectura lineal recupera los valores originales con precisión `float32`:

<!--en:867609d4-->
Para recuperar $k$ valores independientes de dimensión $d_v$ se necesitan simultáneamente (1) **al menos $k$ vectores de pesos de atención linealmente independientes** ($\operatorname{rank}(\mathbf{A}) = k$) y (2) **al menos $k\,d_v$ coordenadas de salida en total** (espacio para todos los valores).

<!--en:35d1c339-->
::: {.slide title="Atención multicabeza: búsquedas en paralelo en distintos subespacios"}

<!--en:63cf87bb-->
[Arquitectura multicabeza]{.kicker}

<!--en:72ec7b7c-->
- **Proyecciones en subespacios ($i = 1, \ldots, H$):** Cada cabeza $i$ proyecta $\mathbf{X} \in \mathbb{R}^{n \times d}$ en representaciones de anchura $d_h = d/H$ mediante las matrices $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)} \in \mathbb{R}^{d \times d_h}$:
  $$\mathbf{Z}_i = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_i^{(q)})(\mathbf{X}\mathbf{W}_i^{(k)})^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_i^{(v)}$$

<!--en:f5f4b316-->
- **Concatenación y proyección de salida:** Concatenar las salidas de las $H$ cabezas en una matriz de $n \times H d_h$ y combinar la información de las distintas cabezas mediante $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$:
  $$\textrm{MHA}(\mathbf{X}) = [\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\,\mathbf{W}_o \in \mathbb{R}^{n \times d}$$

<!--en:097d2bc0-->
![La atención multicabeza ejecuta H búsquedas en paralelo, cada una en su propio subespacio, y proyecta las salidas concatenadas.](../img/mdl-attention-multi-head.svg){.nostretch width=100%}

<!--en:2ae790b2-->
::: {.slide title="El número de parámetros y el recuento principal de operaciones de punto flotante son independientes de H"}

<!--en:0b56ca18-->
[Complejidad computacional]{.kicker}

<!--en:f70d4a42-->
- **Términos principales de la complejidad (con $d_h = d / H$):**
  $$\textrm{Params} = 4d^2, \qquad \textrm{FLOPs} = 8nd^2 + 4n^2 d$$

<!--en:652f4034-->
- **Una capa de GPT-2 small ($d = 768, n = 1{,}024$):** $2.36\text{M}$ parámetros, $4.83\text{ GFLOPs}$ para las proyecciones y $3.22\text{ GFLOPs}$ para calcular las puntuaciones y combinar los valores. Las cifras son idénticas con $H = 1$ y con $H = 12$.

<!--en:b6e0d5c7-->
- **¿Por qué no usar $H = d$ ($d_h = 1$)?** Con $d_h = 1$, las puntuaciones escalares $q_i k_j$ son monótonas respecto a $k_j$, por lo que las consultas solo pueden concentrarse en las claves escalares de los extremos.

<!--en:08ed6180-->
::: {.slide title="Comparación entre convolución, recurrencia y atención"}

<!--en:4bd45711-->
[Clasificación de las capas para secuencias]{.kicker}

<!--en:3ab708a0-->
| Tipo de capa | Complejidad en operaciones de punto flotante | Pasos secuenciales | Longitud máxima del camino |

<!--en:425f27f4-->
| **Convolución 1D (núcleo de tamaño $k$)** | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |

<!--en:638c75be-->
| **Recurrencia (RNN)** | $O(nd^2)$ | $O(n)$ | $O(n)$ |

<!--en:93ee534e-->
| **Autoatención** | $O(nd^2 + n^2d)$ | **$O(1)$** | **$O(1)$** |

<!--en:5aed5527-->
- La autoatención requiere $O(1)$ pasos secuenciales durante el entrenamiento en paralelo y conecta directamente cada par de tokens mediante un camino de longitud $O(1)$. El término $4n^2d$ solo supera a $8nd^2$ cuando $n > 2d$.

<!--en:370a67c4-->
![Conectividad, longitud del camino y paralelismo de la convolución, la recurrencia y la autoatención.](../img/mdl-attention-cnn-rnn-self-attention.svg){.nostretch width=100%}

<!--en:fa2722e1-->
::: {.slide title="Vectorización de las cabezas mediante cambios de forma y transposición de tensores"}

<!--en:db66b284-->
[El eje de cabezas como eje de lote]{.kicker}

<!--en:ddaf6310-->
- En lugar de ejecutar $H$ multiplicaciones de matrices por separado en un bucle de Python, se calculan a la vez las proyecciones de todas las cabezas en un tensor de forma `(batch, n, H * d_h)`.

<!--en:55afb9a1-->
- **`split_heads`:** Divide el eje de características en dos para obtener la forma `(batch, n, H, d_h)` e intercambia los ejes `1` y `2`. Con la forma resultante `(batch, H, n, d_h)`, `H` actúa como eje de lote.

<!--en:334952a6-->
- **`merge_heads`:** Vuelve a intercambiar los ejes `1` y `2` y aplana `(H, d_h)` en un solo eje de tamaño `H * d_h` antes de aplicar la proyección $\mathbf{W}_o$.

<!--en:6af436e6-->
![División de un tensor proyectado de forma (n, d) en H cabezas de anchura d_h = d/H.](../img/mdl-attention-head-split.svg){.nostretch width=100%}

<!--en:ce33121d-->
::: {.slide title="Implementación de MultiHeadAttention"}

<!--en:f18ec381-->
[Implementación del módulo]{.kicker}

<!--en:ca0b4701-->
Un mismo módulo implementa la atención multicabeza (`num_kv_heads = num_heads`) y la atención de consultas agrupadas (`num_kv_heads < num_heads`). El constructor fija las dimensiones de las proyecciones de claves y valores según `num_kv_heads`:

<!--en:df85fa8b-->
::: {.slide title="Implementación de MultiHeadAttention (cont.)"}

<!--en:f18ec381-2-->
[Implementación del módulo]{.kicker}

<!--en:03e5b86b-->
La pasada hacia adelante separa las cabezas, repite cada cabeza de claves y valores para cada cabeza de consulta de su grupo y calcula la atención:

<!--en:9c538dbd-->
::: {.slide title="Error al cambiar directamente a la forma (B, H, n, d_h)"}

<!--en:8d193ffc-->
[Error silencioso en el tensor]{.kicker}

<!--en:9095a8ae-->
- **Procedimiento correcto (cambiar la forma y luego intercambiar los ejes 1 y 2):** Se divide el vector de dimensión $d$ de cada token en $H$ bloques de anchura $d_h$.

<!--en:97d83595-->
- **Procedimiento incorrecto (`X.reshape(B, H, n, d_h)`):** Los datos se almacenan por filas en el orden del eje de secuencia $n$. El cambio directo de forma coloca en la «cabeza 0» un bloque contiguo que empieza en el primer token y equivale a $n/H$ *tokens*.

<!--en:8c07284f-->
- **La misma forma oculta el error:** Ambos procedimientos devuelven `(B, H, n, d_h)`, por lo que comprobar la forma no revela el error.

<!--en:cd3e01aa-->
::: {.slide title="Capas de atención multicabeza entrenadas en la tarea de copiar ambos valores"}

<!--en:63718f6d-2-->
[Comprobación empírica]{.kicker}

<!--en:34c1f832-->
Se entrena `MultiHeadAttention` ($d = 16$, valores de dimensión $d_v = 8$ con relleno de ceros hasta la dimensión $16$, $4 \times 16^2 = 1{,}024$ parámetros en todos los modelos) durante $2{,}000$ pasos de Adam en la tarea de copiar ambos valores:

<!--en:b7a9f3b2-->
- **Una sola cabeza ($H = 1$):** El error relativo se estanca en $0.71 \approx \sqrt{1/2}$, con pesos de atención cercanos a $(0.50, 0.50)$, tal como predice el teorema.

<!--en:c5aa7129-->
- **$H \in \{2, 4\}$ cabezas:** Las cabezas se especializan automáticamente. Una asigna un peso $> 0.80$ a $\mathbf{v}_1$ y otra asigna un peso $< 0.20$ a $\mathbf{v}_1$. Así, el error relativo baja al orden del error de redondeo de `float32` ($\sim 10^{-7}$).

<!--en:6e99c590-->
::: {.slide title="Atención de consultas agrupadas (GQA) y atención de consulta múltiple (MQA)"}

<!--en:88e40e22-->
[Cabezas de claves y valores compartidas]{.kicker}

<!--en:6067d522-->
- **Cuello de botella de la generación:** La decodificación autorregresiva almacena en caché las claves y los valores anteriores en la memoria de la GPU ($2 \cdot H \cdot d_h$ números de punto flotante por token y por capa).

<!--en:5e53a177-->
- **GQA ($H_{\textrm{kv}} < H$) y MQA ($H_{\textrm{kv}} = 1$):** Cada grupo de $H / H_{\textrm{kv}}$ cabezas de consulta comparte una cabeza de claves y valores. Así, el tamaño de la caché KV se divide por $H / H_{\textrm{kv}}$ (p. ej., $36\text{ KiB} \to 12\text{ KiB}$ por token en GPT-2 small de 16 bits con el cambio $12 \to 4$ en el número de cabezas de claves y valores).

<!--en:e79e3c2e-->
- **Condición de capacidad del subespacio:** Las cabezas de valores compartidas abarcan $H_{\textrm{kv}} d_h$ coordenadas por token. Por tanto, para copiar valores de dimensión $d_v$ se requiere $H_{\textrm{kv}} d_h \ge d_v$:

<!--en:11758bf4-->
![Distribución de las cabezas de claves y valores entre las cabezas de consulta en MHA, GQA y MQA.](../img/mdl-transformers-gqa.svg){.nostretch width=100%}

<!--en:eb302660-->
::: {.slide title="Evaluación de la compartición de cabezas de claves y valores en la tarea de copiar ambos valores"}

<!--en:63a4df4c-->
[Experimentos con GQA y MQA]{.kicker}

<!--en:3d36885e-->
Al evaluar las configuraciones $(H, H_{\textrm{kv}}) \in \{(2, 1), (4, 2), (4, 1)\}$ con $d = 16$ y $d_v = 8$, se comprueba el umbral de capacidad del subespacio $H_{\textrm{kv}} d_h \ge d_v$:

<!--en:656fed8b-->
- **Anchura suficiente para los valores ($(2, 1)$ y $(4, 2)$):** En ambos casos se cumple $H_{\textrm{kv}} d_h = 8 = d_v$. Las dos configuraciones resuelven la tarea de copiar ambos valores con precisión de máquina ($\sim 10^{-7}$) y solo $768$ parámetros, frente a los $1{,}024$ de la atención multicabeza.

<!--en:17410334-->
- **Cuello de botella en los valores ($(4, 1)$):** Cada una de las cuatro cabezas de consulta tiene un vector de pesos distinto. Entre todas disponen de solo $H_{\textrm{kv}} d_h = 1 \times 4 = 4 < 8$ coordenadas de valores compartidas. Por eso, el error vuelve a la cota de $0.71$.

<!--en:cf220479-->
::: {.slide title="Autoatención frente a atención cruzada"}

<!--en:0bb26711-->
[Origen de las consultas, claves y valores]{.kicker}

<!--en:2bb81190-->
- **Autoatención (`attention(X, X, X)`):** Las consultas, las claves y los valores proceden de la misma secuencia $\mathbf{X} \in \mathbb{R}^{n \times d}$. La matriz de puntuaciones es de $n \times n$.

<!--en:1a3e9b40-->
- **Atención cruzada (`attention(A, B, B)`):** Las consultas proceden de la secuencia de destino $\mathbf{A} \in \mathbb{R}^{n \times d}$ y las claves y los valores, de la secuencia de origen $\mathbf{B} \in \mathbb{R}^{m \times d}$. La matriz de puntuaciones es de $n \times m$.

<!--en:2d72d086-->
- **Invariancia ante permutaciones de la secuencia de origen:** En la atención cruzada sin máscara, permutar las filas de la secuencia de origen ($\mathbf{B} \mapsto \boldsymbol{\Pi}\mathbf{B}$) conserva la salida de cada consulta de $\mathbf{A}$.

<!--en:21aa31d3-->
::: {.slide title="Repaso de conceptos: cabezas, operaciones de punto flotante y capacidad de la GQA"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:805ea78e-->
Comprobar cómo cambia el costo con el número de cabezas y qué cotas de capacidad se aplican:

<!--en:5f1d915c-->
1. **Punto de cruce de los recuentos de operaciones de punto flotante:** En una capa oculta de anchura $d = 4{,}096$ con $H = 32$ cabezas ($d_h = 128$), ¿a qué longitud de secuencia $n$ se igualan el recuento cuadrático del cálculo de las puntuaciones y la combinación de los valores ($4n^2 d$) y el recuento lineal de las proyecciones QKVO ($8nd^2$)? ¿Cambia el punto de cruce al aumentar $H$ a $64$?

<!--en:ef42c541-->
2. **Cota general para la copia de $k$ valores:** Si una sola consulta usa $H$ cabezas con una matriz fija de pesos de atención $\mathbf{A} \in \mathbb{R}^{H \times k}$ para recuperar $k$ valores gaussianos independientes $[\mathbf{v}_1; \ldots; \mathbf{v}_k]$, ¿cuál es el error cuadrático relativo mínimo?

<!--en:9fe3f06f-->
3. **Invariancia ante cambios en el orden de las palabras:** Si se intercambian *Alice* y *Bob* para formar *«Bob gave Alice the book»*, ¿cambia la salida de la autoatención sin máscara en *gave* con $H = 12$ cabezas?

<!--en:557b98b6-->
**Respuestas:**

<!--en:95eb8e22-->
1. **$n = 2d = 8{,}192$ tokens** ($4n^2d = 8nd^2 \iff n = 2d$). Al aumentar $H$ a $64$, se conservan los dos recuentos principales de operaciones de punto flotante y el punto de cruce.

<!--en:205a0e31-->
2. **$1 - \operatorname{rank}(\mathbf{A}) / k$** (siempre que la salida tenga espacio suficiente, $H d_h \ge k d_v$). Para $H = 1$ y $k = 2$, el rango $\operatorname{rank}(\mathbf{A}) = 1$ da un error de $1 - 1/2 = 1/2$.

<!--en:abe3e9d3-->
3. **No.** Al intercambiar dos tokens, sus claves y valores se permutan juntos en cada cabeza. Por tanto, la suma ponderada en *gave* sigue siendo la misma. De ahí el uso de codificaciones posicionales (§{sec_positional-information}).

<!--en:0492d443-->
::: {.slide title="Resumen: autoatención y múltiples cabezas"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:f1d94201-->
| Concepto o variante | Forma matemática o dimensión | Parámetros y operaciones de punto flotante | Capacidad principal o cuello de botella |

<!--en:b08a16e8-->
| **Una sola cabeza ($H=1$)** | $\mathrm{softmax}\!\left(\frac{\mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$ | $3d d_h$ parámetros, $O(nd d_h + n^2 d_h)$ operaciones de punto flotante | 1 combinación por consulta, MSE relativo $\ge 1/2$ al copiar 2 valores |

<!--en:9bf608b4-->
| **Matrices distintas $\mathbf{W}_q \neq \mathbf{W}_k$** | Matriz de puntuaciones $\mathbf{Q}\mathbf{K}^\top$ que puede ser asimétrica | Subespacios de consultas y claves desacoplados | Deja de estar garantizada la cota $s_{ij} \le \sqrt{s_{ii}s_{jj}}$ que se deduce de la semidefinitud positiva con una proyección compartida |

<!--en:cdfc0045-->
| **Atención multicabeza (MHA)** | $[\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\mathbf{W}_o$, $d_h = d/H$ | **$4d^2$ parámetros y $8nd^2 + 4n^2d$ operaciones de punto flotante en el recuento principal** | $H$ combinaciones distintas por consulta con un costo dominante independiente de $H$ |

<!--en:3d0b6926-->
| **Atención de consultas agrupadas (GQA)** | $H$ cabezas de consulta comparten $H_{\textrm{kv}}$ cabezas de claves y valores | $(2 + 2 H_{\textrm{kv}}/H)d^2$ parámetros | Reduce el tamaño de la caché KV durante la generación por un factor de $H/H_{\textrm{kv}}$. Para copiar ambos valores se requiere $H_{\textrm{kv}}d_h \ge d_v$ |

<!--en:a1ea2100-->
| **Atención de consulta múltiple (MQA)** | Las $H$ cabezas de consulta comparten una sola cabeza de claves y valores ($H_{\textrm{kv}} = 1$) | $(2 + 2/H)d^2$ parámetros | Reducción máxima de la caché KV ($H\times$) |

<!--en:a2172bd7-->
| **Atención cruzada** | `attention(A, B, B)` ($n$ consultas, $m$ claves) | $O((n+m)d^2 + nmd)$ operaciones de punto flotante | Transmite información de la secuencia de origen $\mathbf{B}$ a la secuencia de destino $\mathbf{A}$ |
