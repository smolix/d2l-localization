<!--en:07a5ff2e-->
# Circuitos de atención

<!--en:8fb72da2-->
Como vimos en la :numref:`sec_queries-keys-values`, un mapa de calor de los pesos de atención (en inglés, attention heatmap) solo permite formular una hipótesis sobre lo que calcula una capa. El mapa muestra a qué posiciones atiende una cabeza de atención (en inglés, attention head), lo que revela solo la mitad del cálculo. El vector que la cabeza aporta a la salida depende de sus proyecciones de valores y de salida. Una cabeza que concentra la atención en un token puede copiar su identidad, extraer una sola característica de un subespacio o aportar un vector de magnitud insignificante.

<!--en:5483a8f3-->
Para entender qué calculan las cabezas una vez entrenadas, aplicamos la formulación mecanicista de circuitos de :citet:`Elhage.Nanda.Olsson.ea.2021` al modelo de lenguaje `TinyCharLM`, que solo usa atención (véase la :numref:`sec_positional-information`). El cálculo de cada cabeza se descompone en dos operadores de rango a lo sumo $d_h$ que actúan sobre el *flujo residual* (en inglés, residual stream). El *circuito consulta-clave* (en inglés, QK circuit) es bilineal y determina a qué posiciones atiende la cabeza. El *circuito valor-salida* (en inglés, OV circuit) es lineal y determina cómo los vectores de esas posiciones modifican los logits de salida. Con esta descomposición mostramos por qué un modelo de una capa puede representar bigramas y trigramas con saltos (en inglés, skip-trigrams), incluida la copia de un solo token. Para completar patrones en contexto a partir del contenido ($[\mathrm{A}][\mathrm{B}] \ldots
[\mathrm{A}] \to [\mathrm{B}]$), un modelo de dos capas puede combinar una *cabeza del token anterior* (en inglés, previous-token head) con una *cabeza de búsqueda de coincidencias y copia* (en inglés, match-and-copy head) para formar una *cabeza de inducción* (en inglés, induction head) :cite:`Olsson.Elhage.Nanda.ea.2022`. Una sola capa carece de esa posibilidad. Por último, ponemos a prueba la hipótesis sobre el circuito mediante la inspección de los pesos y la ablación de cabezas (en inglés, head ablation) para evaluar su efecto causal.

<!--en:a0d5299d-->
## Los circuitos y el flujo residual

<!--en:97dde2ec-->
### Circuitos consulta-clave y valor-salida

<!--en:6520a2c0-->
En `TinyCharLM` (véase la :numref:`subsec_tinycharlm`), los embeddings de los tokens $\mathbf{e}_{x_i} \in \mathbb{R}^d$ ($d = 128$) pasan por $N$ bloques residuales. Cada bloque consta de $H = 4$ cabezas de atención causal de anchura $d_h =
d/H = 32$, sin MLP, normalización ni términos de sesgo. Tras el último bloque se aplica una proyección al vocabulario (en inglés, unembedding) que comparte la matriz de pesos $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ con los embeddings.

<!--en:fc500027-->
Escribimos los vectores de los tokens como vectores columna $\mathbf{h}_j \in \mathbb{R}^d$. Cada cabeza proyecta $\mathbf{h}_j$ mediante $\mathbf{W}_v \in \mathbb{R}^{d_h \times d}$ y calcula la suma ponderada $\sum_{j \le i} \alpha_{ij} \mathbf{W}_v
\mathbf{h}_j$. Si dividimos la matriz de salida del bloque en $H$ rebanadas de columnas $\mathbf{W}_o \in \mathbb{R}^{d \times d_h}$ (una por cabeza), podemos expresar la concatenación y la posterior proyección como una suma de contribuciones independientes, una por cabeza:

<!--en:a0c5bf54-->
De igual modo, antes de aplicar la función softmax, la puntuación entre la posición de consulta $i$ y la posición de clave $j$ es $(\mathbf{W}_q \mathbf{h}_i)^\top (\mathbf{W}_k \mathbf{h}_j) /
\sqrt{d_h}$, con $\mathbf{W}_q, \mathbf{W}_k \in \mathbb{R}^{d_h \times d}$. Por tanto, dos matrices de $d \times d$, cada una de rango como máximo $d_h$, caracterizan por completo cada cabeza :cite:`Elhage.Nanda.Olsson.ea.2021`:

<!--en:0ad8fe51-->
* El **circuito consulta-clave** $\mathbf{W}_{\mathrm{QK}}$ (o $\mathbf{W}_q^\top
  \mathbf{R}_{j-i} \mathbf{W}_k$ cuando se usa RoPE, véase la :numref:`subsec_pos-rope`)
  determina *dónde* se dirige la atención de la cabeza.

<!--en:b1ec01dc-->
* El **circuito valor-salida** $\mathbf{W}_{\mathrm{OV}}$ determina *qué* vector escribe la cabeza en la posición de destino cuando atiende a una posición de origen.

<!--en:884a1a25-->
Al estudiar los productos $\mathbf{W}_{\mathrm{QK}}$ y $\mathbf{W}_{\mathrm{OV}}$ en lugar de los factores individuales, eliminamos la libertad de calibre (en inglés, gauge freedom). En efecto, $\mathbf{W}_o \mathbf{G}^{-1}$ y $\mathbf{G}\mathbf{W}_v$ dan exactamente el mismo producto $\mathbf{W}_{\mathrm{OV}}$ para cualquier matriz invertible $\mathbf{G} \in \mathbb{R}^{d_h \times d_h}$. Así también queda explícito el cuello de botella que impone un subespacio de dimensión a lo sumo $d_h$.

<!--en:7e9f97de-->
### Representaciones residuales a lo largo de las capas

<!--en:9dc74be1-->
Si tomamos $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$, el bloque $\ell \in \{1, \ldots,
N\}$ actualiza de forma aditiva la representación en la posición $i$:

<!--en:0f0d95f2-->
y el cabezal de salida, que comparte los pesos con los embeddings, produce los logits $\mathbf{z}_i = \mathbf{E}\,
\mathbf{h}_i^{(N)}$. La sucesión $\mathbf{h}_i^{(0)}, \ldots,
\mathbf{h}_i^{(N)}$ constituye el *flujo residual* en la posición $i$ (véase la :numref:`fig_residual-stream`). Es un canal de comunicación compartido del que cada cabeza lee información y al que suma su contribución.

<!--en:e75097b9-->
![El flujo residual. Cada posición mantiene un vector desde el embedding del token hasta los logits de salida. El circuito consulta-clave determina los pesos de atención $\alpha_{3j}$ y el circuito valor-salida determina qué contribución hace cada vector atendido al flujo de destino.](../img/mdl-attention-residual-stream.svg)

<!--en:8f2af948-->
### Bigramas, trigramas con saltos y límites de una sola capa

<!--en:47f2be2d-->
Al desarrollar la :eqref:`eq_stream-update` capa por capa, vemos qué funciones pueden expresar $N$ capas de atención:

<!--en:30bdff45-->
* **Cero bloques ($N = 0$):** $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$. El modelo solo produce logits para bigramas de tokens, sujetos a las restricciones que impone la matriz de Gram $\mathbf{E}\mathbf{E}^\top$, simétrica y semidefinida positiva (ejercicio :exref:`ex_what-attention-computes-tied-bigrams`).

<!--en:510045ab-->
* **Un bloque ($N = 1$):**

  $$
  \mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^{H} \sum_{j \leq i} \alpha_{ij}^{m}\; \mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^{m}\,\mathbf{e}_{x_j}.
  $$
  :eqlabel:`eq_one-layer-paths`

  El término de cada cabeza implementa una regla de *trigrama con saltos* de la forma $x_j \ldots
  x_i \to x_{\textrm{next}}$. Por ejemplo, desde *«in»*, la cabeza puede atender a una aparición anterior de *«keep»* y aumentar el logit de *«mind»*. También puede *copiar* el propio token $x_j$ al aumentar su logit.

<!--en:da2791f3-->
* **Dos bloques ($N = 2$) y la cabeza de inducción:** Supongamos que el contexto contiene $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ y que el modelo debe predecir $[\mathrm{B}]$ mediante una búsqueda en el contexto (en inglés, in-context lookup). Un modelo de un bloque no puede hacerlo mediante coincidencias de contenido. Para copiar $[\mathrm{B}]$ de la posición $j$, una cabeza debe atender a la posición $j$. Sin embargo, en la :eqref:`eq_one-layer-paths`, la clave de la posición $j$ depende solo de $\mathbf{e}_{x_j} = \mathbf{e}_{[\mathrm{B}]}$ y no contiene información sobre el token anterior $x_{j-1} = [\mathrm{A}]$.

  Dos bloques resuelven el problema mediante la *composición por claves* (en inglés, K-composition). Véanse la :numref:`fig_induction-circuit` y el ejercicio :exref:`ex_what-attention-computes-paths`. En el bloque 1, una *cabeza del token anterior* atiende a la posición con desplazamiento $-1$ y escribe $x_{j-1} =
  [\mathrm{A}]$ en el flujo residual $\mathbf{h}_j^{(1)}$ de la posición $j$. En el bloque 2, una *cabeza de inducción* detecta la coincidencia entre su consulta $[\mathrm{A}]$ y esa característica de la clave en $\mathbf{h}_j^{(1)}$. Su circuito valor-salida copia $x_j = [\mathrm{B}]$ en los logits de la predicción.

<!--en:ec65f413-->
![El circuito de inducción abarca dos capas. En la capa 1, una cabeza del token anterior escribe el token precedente en el flujo residual de cada posición. Así, la clave en la posición de B puede indicar «sigue a A». En la capa 2, el circuito consulta-clave de la cabeza de inducción detecta la coincidencia entre el token A actual y esa indicación. El circuito valor-salida copia B en la predicción.](../img/mdl-attention-induction-circuit.svg)

<!--en:988058d1-->
## Copia e inducción

<!--en:dadd9db6-->
### Una tarea de predicción con patrones repetidos

<!--en:fd2b32de-->
Para comprobar si el descenso de gradiente descubre este circuito de dos capas, entrenamos el modelo con secuencias sintéticas de *tokens aleatorios que se repiten*. Para cada secuencia, formamos un patrón aleatorio de longitud $L \in [L_{\min}, L_{\max}]$ con tokens que extraemos de manera uniforme de un vocabulario de tamaño $64$. Repetimos el patrón hasta alcanzar una longitud de $64$ tokens. Como generamos un patrón nuevo para cada secuencia, la primera copia ($t < L$) es impredecible (la entropía cruzada al nivel del azar es de $\log 64
\approx 4.16$ nats). También es impredecible el token en la posición $t = L$, donde vuelve a comenzar el patrón. El patrón aún no ha vuelto a empezar en el contexto y el modelo no puede conocer $L$. Por tanto, incluimos en la primera copia los valores objetivo de las posiciones $t \le L$. En las copias posteriores ($t > L$), podemos predecir los tokens mediante una búsqueda en el contexto.

<!--en:e7df75f3-->
`eval_copy` mide la entropía cruzada en la primera copia ($t \le L$), la entropía cruzada en las copias posteriores ($t > L$) y la exactitud de la predicción más probable (top-1) en estas últimas:

<!--en:af51fdbb-->
### Una solución con desplazamiento fijo

<!--en:3fc218c8-->
Antes de probar con períodos variables, supongamos que el período del patrón se mantiene fijo en $L = 32$. Un modelo *de un solo bloque* (`num_blks=1, bias=True`) alcanza con facilidad una exactitud del $100\%$ en la segunda copia:

<!--en:b3b2bfad-->
¿Cómo puede una sola capa copiar el token sucesor si, según nuestro análisis del circuito, la inducción por contenido requiere dos capas? Cuando el período es constante, $L = 32$, el token objetivo en la posición $i + 1$ siempre coincide con el token situado a un desplazamiento fijo, en la posición $j = i - 31$. Con RoPE, una sola cabeza cuyas consultas y claves sean constantes gracias a los sesgos puede atender exclusivamente al desplazamiento relativo $-31$, sin comparar el contenido (ejercicio :exref:`ex_what-attention-computes-shortcut-bias`). Al evaluar `model_shortcut` con patrones de período $L = 24$ (con el token objetivo en el desplazamiento $-23$), el atajo se hace evidente de inmediato. La atención sigue fija en el desplazamiento $-31$ y la exactitud cae al nivel del azar ($1/64 \approx 0.02$):

<!--en:a3bd48f8-->
### Un circuito de inducción de dos bloques

<!--en:19b936d7-->
Si elegimos el período del patrón por muestreo uniforme entre los valores $L \in \{16, \ldots, 32\}$, eliminamos cualquier atajo basado en un desplazamiento fijo. Entrenamos tres modelos independientes de dos bloques y un modelo de control de un bloque (todos con `bias=False`) durante $5{,}000$ pasos:

<!--en:dad9bbc2-->
En las tres ejecuciones de entrenamiento con dos bloques, la exactitud en las copias posteriores supera el $90\%$ y la pérdida se sitúa aproximadamente entre $0.2$ y $0.4$ nats. En cambio, la pérdida del modelo de un bloque se estanca por encima de $3$ nats ($\sim 10\%$ de exactitud). Este modelo solo aumenta los logits de los tokens presentes en el contexto, considerados como unigramas. En cada ejecución, la pérdida en la primera copia termina ligeramente *por encima* del valor correspondiente al azar, $\log 64$. Los cuatro modelos aprendieron a favorecer los tokens que ya aparecieron en el contexto. En el primer período, esa confianza es infundada. Cuando un token se repite allí por azar, un modelo de dos bloques predice el token que siguió a su aparición anterior. Además, tras una meseta inicial, la curva de entrenamiento muestra una transición de fase abrupta:

<!--en:74cb450f-->
## Pruebas a favor del circuito

<!--en:75d397ff-->
Para comprobar si `model_two` implementa el circuito de inducción en dos pasos que muestra la :numref:`fig_induction-circuit`, examinamos (1) los mapas de atención, (2) las matrices de copia de los circuitos valor-salida y (3) los resultados de la ablación de cabezas.

<!--en:7d300a69-->
### Patrones de atención de las cabezas tras el entrenamiento

<!--en:a3111dc1-->
Para una secuencia de prueba de período $L = 24$, el circuito predice dos patrones. Al menos una cabeza del bloque 1 debería atender a la posición inmediatamente anterior ($j = i - 1$). Las cabezas del bloque 2 deberían atender a la posición objetivo de la inducción $j = i + 1 - L = i - 23$ una vez que $i \ge
24$:

<!--en:a5a6cfd6-->
Para cuantificar ambas funciones con patrones de distintas longitudes $L \in \{16, \ldots,
32\}$ en las tres ejecuciones de entrenamiento, `head_scores` calcula el peso de atención medio que cada cabeza asigna al token anterior ($j = i - 1$) y el que asigna a la posición objetivo de la inducción ($j = i + 1 - L$ para $i \ge L$):

<!--en:8d20f638-->
En cada ejecución, entre una y tres cabezas del bloque 1 se especializan como cabezas del token anterior, mientras que las del bloque 2 concentran la atención en la posición objetivo de la inducción $j = i + 1

<!--en:f21f8c94-->
- L$.

<!--en:1c548db7-->
### La matriz de copia

<!--en:3b1569b2-->
Atender a la posición $j$ permite predecir $x_j$ solo si el circuito valor-salida del bloque 2 aumenta el logit del token $x_j$. Denotemos por

<!--en:ed1a3e57-->
el aumento del logit del token $b$ cuando la suma de los circuitos valor-salida de un bloque actúa sobre el vector medio del flujo residual $\bar{\mathbf{h}}_a$ en las posiciones que contienen el token $a$ (o sobre el embedding original $\mathbf{e}_a$). Si el circuito valor-salida copia tokens, el máximo se encuentra en la diagonal ($b = a$) en casi todas las $64$ filas (por azar, la proporción sería $1/64 \approx 0.02$):

<!--en:5c509a52-->
Calculamos `diagonal_share(copy_matrix(...))` para cada una de las tres ejecuciones de entrenamiento con dos bloques. En cada caso usamos tanto el vector medio del flujo residual del bloque 1, $\bar{\mathbf{h}}_a$, como los embeddings originales de los tokens, $\mathbf{e}_a$. También evaluamos el modelo de control de un bloque. Los resultados muestran que el circuito valor-salida forma una matriz de copia casi diagonal:

<!--en:81054cb5-->
Observemos dos detalles. (1) El modelo de control de un bloque *también* aprende una matriz de copia diagonal en su circuito valor-salida. Esto muestra que, sin composición por claves en el circuito consulta-clave, la copia por sí sola no permite recuperar los sucesores en el contexto (véase el ejercicio :exref:`ex_what-attention-computes-k-composition`). (2) El bloque 2 copia con mayor fiabilidad a partir del flujo del bloque 1, $\bar{\mathbf{h}}_a$, que cuando solo dispone de los embeddings originales $\mathbf{e}_a$. En este último caso, la proporción de filas con el máximo en la diagonal varía mucho de una ejecución a otra.

<!--en:ae39b506-->
### Ablación de cabezas

<!--en:44e946a9-->
Para comprobar qué cabezas son necesarias para la recuperación, `ablate` pone a cero la rebanada $\mathbf{W}_o^m$ de la proyección de salida que corresponde a cada cabeza seleccionada en un bloque. Comparamos tres intervenciones. En el bloque 1, eliminamos las cabezas del token anterior (puntuación $> 0.2$) o bien todas las demás. En el bloque 2, eliminamos de forma acumulativa las cabezas de inducción, de mayor a menor puntuación:

<!--en:2f113c13-->
Aplicamos `ablate` a los tres modelos entrenados de dos bloques. En las copias posteriores, medimos cuánto aumenta la entropía cruzada y cuánto disminuye la exactitud de la copia. Así comparamos el efecto de eliminar las cabezas del token anterior del bloque 1 con el de eliminar las cabezas de inducción de mayor puntuación del bloque 2:

<!--en:b721adcb-->
Al eliminar las cabezas del token anterior del bloque 1, la exactitud en las copias posteriores cae por debajo de $0.2$, el nivel del modelo de un bloque. Esto confirma que esas cabezas son necesarias. Al eliminar las *demás* cabezas del bloque 1, también falla la recuperación. El bloque 2 depende asimismo de esas cabezas porque `copy_matrix` se basaba en el flujo que transforma el bloque 1. Además, en una red sin normalización, la ablación por puesta a cero altera las normas de los vectores del flujo (véase el ejercicio :exref:`ex_what-attention-computes-circuit-ablation` sobre la ablación por sustitución con la media). En el bloque 2, las cuatro cabezas se reparten la tarea de inducción de forma redundante, por lo que es necesario eliminar varias para que la exactitud caiga al nivel del azar.

<!--en:6a9930c4-->
## Aprendizaje en contexto

<!--en:c68500e1-->
### Generalización a patrones no vistos

<!--en:8684f784-->
Como hay $64^{16} \approx 8 \times 10^{28}$ patrones posibles, cada secuencia de prueba es nueva. Además, todos los pares de tokens son igual de probables en la distribución de entrenamiento. Al procesar la secuencia, al circuito de inducción le basta con observar una vez cada par en la ventana de contexto para asociar cada token con su sucesor. Este es un ejemplo mínimo de *aprendizaje en contexto* (en inglés, in-context learning):

<!--en:52f1826f-->
En la primera copia, la exactitud es de $1/64$. Se mantiene en ese nivel en el punto de reinicio $t = 24$, cuando el modelo aún no dispone del primer token de la segunda copia para buscar una coincidencia por contenido. La exactitud sube a cerca de $0.8$ en la posición $25$ y supera $0.9$ unas posiciones después.

<!--en:efbdf9fd-->
¿A qué se debe el error que persiste después del reinicio? Si un token aparece $K > 1$ veces en el patrón de $L$ tokens y tiene distintos sucesores, buscar coincidencias solo por el token actual resulta ambiguo. Si elegimos con igual probabilidad entre las $K$ apariciones, acertamos con probabilidad $1/K$. Para $L = 24$ y $p = 1/64$, la probabilidad de que un token se repita en el patrón es $1 - (63/64)^{23} \approx 0.30$. Si elegimos de manera uniforme entre las coincidencias de un solo token, la exactitud global prevista es de

<!--en:ba2e09f9-->
y de $\approx 0.47$ si solo consideramos los tokens repetidos. Agrupamos las posiciones de prueba según si el token actual aparece una sola vez en el patrón ($K = 1$) o se repite ($K > 1$). En las tres ejecuciones, la exactitud alcanza $0.97$ o más para los tokens que aparecen una sola vez. Para los repetidos se sitúa aproximadamente entre $0.7$ y $0.9$, muy por encima del nivel de referencia de $0.47$ de la búsqueda de coincidencias con un solo token. Una explicación plausible, que no comprobamos aquí, es que el modelo también busque coincidencias con $n$-gramas más largos del contexto y prefiera ciertos desplazamientos de RoPE (ejercicio :exref:`ex_what-attention-computes-paths`):

<!--en:b32a8533-->
### Cabezas de inducción en modelos de mayor tamaño

<!--en:0c8550c3-->
:citet:`Olsson.Elhage.Nanda.ea.2022` demostraron que, en modelos de lenguaje de distintos tamaños, las cabezas de inducción se forman durante una transición de fase abrupta. Su formación coincide con la aparición de una capacidad general de aprendizaje en contexto (ejercicio :exref:`ex_what-attention-computes-text`). Además de copiar y completar patrones a partir de coincidencias aproximadas, las capas de atención pueden dar pasos de gradiente en contexto en tareas de regresión (ejercicio :exref:`ex_what-attention-computes-in-context-regression`, :cite:`Oswald.Niklasson.Randazzo.ea.2023`). Sin embargo, sigue en debate si los modelos de lenguaje preentrenados aprenden de esta manera en contexto :cite:`Shen.Mishra.Khashabi.2024`.

<!--en:9f19e80d-->
Para el análisis usamos un modelo sin normalización ni MLP. Un bloque Transformer real incluye ambos componentes (véase el :numref:`chap_transformers`). Cada uno modifica el método de análisis, aunque la idea sigue siendo la misma. La normalización por capas ajusta la escala del flujo residual según su propia norma. Por tanto, la función que lleva el flujo a los logits solo es lineal si se mantiene fija esa escala. En el análisis de circuitos se fija la escala en su valor observado y se trata el resto como antes. Los MLP añaden caminos que no pasan por ningún patrón de atención. Además, un MLP puede reescribir la salida de una cabeza antes de que otra cabeza la lea en una capa posterior. Por último, las cabezas de inducción de los modelos de lenguaje entrenados admiten coincidencias aproximadas. Completan patrones de la forma $[\mathrm{A}^*][\mathrm{B}^*] \ldots [\mathrm{A}] \to [\mathrm{B}]$ incluso cuando los tokens solo se parecen a los que aparecieron antes.

<!--en:2c4350f5-->
## Los pesos de atención como explicación

<!--en:7f9ed73a-->
Los experimentos muestran por qué los mapas de calor de los pesos de atención no bastan por sí solos para explicar el mecanismo:

<!--en:1c4952b0-->
* **Las cabezas importantes pueden pasar inadvertidas en los mapas:** En los mapas de calor, las cabezas del bloque 1 que no se especializaron en el token anterior parecían inactivas. Sin embargo, al eliminarlas, el bloque 2 dejó de recuperar el token buscado.

<!--en:74426518-->
* **La atención muy concentrada puede tener un efecto insignificante:** En los modelos de lenguaje preentrenados, las cabezas inactivas suelen asignar la mayor parte de su peso de atención al primer token. Ese token actúa como *sumidero de atención* (en inglés, attention sink). El vector que produce el circuito valor-salida para ese token tiene una norma cercana a cero :cite:`Xiao.Tian.Chen.ea.2024,Gu.Pang.Du.ea.2025`.

<!--en:c4d031e1-->
La :numref:`tab_induction-evidence` resume la jerarquía de pruebas que usamos para validar el circuito de inducción.

<!--en:53e70893-->
:Niveles de prueba que respaldan la identificación de las cabezas de inducción.

<!--en:513c843a-->
| comprobación en esta sección | nivel de prueba | conclusión que respalda | limitación que persiste |

<!--en:7bd7c8ae-->
| pérdida en las copias posteriores | comportamiento | dos bloques resuelven la tarea de tokens repetidos, pero uno solo no la resuelve | no identifica ningún componente |

<!--en:dc1997fb-->
| cambio de período | intervención en la entrada | el modelo de período fijo se guía solo por la posición, sin comparar el contenido | cambia tanto la tarea como la entrada |

<!--en:43077ecc-->
| puntuaciones de las cabezas | activación | las cabezas atienden a posiciones con los desplazamientos previstos | omite la transformación de los valores |

<!--en:3bf5165d-->
| matriz de copia | pesos y activaciones medias | los circuitos valor-salida del bloque 2 copian tokens | la matriz de copia también aparece en un modelo incapaz de recuperar el sucesor en el contexto |

<!--en:1bce30ca-->
| ablación de cabezas | intervención en los componentes | la predicción en las copias posteriores requiere el bloque 1 completo, incluidas las cabezas del token anterior, y las cabezas de inducción del bloque 2 | al anular la salida de las cabezas, el flujo residual queda fuera de su distribución de entrenamiento |

<!--en:30ac03ff-->
## Resumen

<!--en:063b2e90-->
Cada cabeza de atención actúa sobre el flujo residual mediante dos matrices de rango a lo sumo $d_h$. El **circuito consulta-clave** $\mathbf{W}_q^\top \mathbf{W}_k$ determina a qué posiciones atiende la cabeza. El **circuito valor-salida** $\mathbf{W}_o \mathbf{W}_v$ determina qué vector escribe en la posición de destino. Una sola capa de atención puede representar bigramas y trigramas con saltos, incluida la copia de un solo token. Completar patrones nuevos en contexto, como $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$, requiere al menos dos capas. Así, una **cabeza del token anterior** y una **cabeza de inducción** que busca coincidencias y copia pueden componerse a través del flujo residual. Al entrenar un modelo de dos bloques con patrones aleatorios que se repiten con un periodo variable, se observa una transición de fase abrupta tras la cual la exactitud en contexto supera el $90\%$. Con un periodo fijo, un modelo de un bloque puede aprovechar un atajo posicional frágil. Para determinar qué calcula una cabeza en la práctica, se combinan pruebas de los patrones de atención, la inspección de los pesos del circuito valor-salida y la ablación de cabezas para medir su efecto causal.

<!--en:2294243a-->
## Ejercicios

<!--en:b68fb3bc-->
1. **Bigramas con pesos compartidos.** Con cero bloques, el logit del token $b$ después del token $a$ es $\mathbf{e}_b^\top \mathbf{e}_a$. Por tanto, la geometría de los embeddings determina por sí sola qué sucesor prefiere el modelo. Llame a $b$ el *sucesor más probable* de $a$ cuando $\mathbf{e}_b^\top \mathbf{e}_a$ sea el mayor logit de esa fila. Suponga que no hay empates.
    1. Demuestre que, si todos los embeddings tienen la misma norma, el sucesor más probable de cada token es el propio token.
    1. Prescinda del supuesto de igualdad de normas. Demuestre que un token $b \neq a$ puede ser el sucesor más probable de $a$ solo si $\|\mathbf{e}_b\| >
       \|\mathbf{e}_a\|$. Deduzca que los sucesores más probables no pueden formar un ciclo $a_1 \to a_2 \to \cdots \to a_k \to a_1$ con $k \geq 2$.
    1. Suponga que, en un corpus, el sucesor más frecuente del carácter `t` es `h`, el de `h` es `e`, el de `e` es el espacio y el del espacio es `t`. Demuestre que ningún modelo de cero bloques reproduce los cuatro como sucesores más probables, por mucho tiempo que se entrene.
    1. En un modelo de un bloque, la consulta de la primera posición de cada cabeza solo puede atender a esa misma posición. Exprese los logits de esa posición como $\mathbf{E}\mathbf{M}
       \mathbf{e}_{x_0}$ para una matriz $\mathbf{M}$ construida a partir de los circuitos valor-salida. Explique por qué ninguna de las dos restricciones de los apartados anteriores se aplica a $\mathbf{E}\mathbf{M}\mathbf{E}^\top$.
   :exlabel:`ex_what-attention-computes-tied-bigrams`

<!--en:40336399-->
1. **Caminos a través de dos bloques.** Fije los patrones de atención de un modelo de $N$ bloques de $H$ cabezas cada uno para una secuencia de $T$ tokens. Denote por $\mathbf{A}^{\ell m}$ la matriz de $T \times T$ cuyos elementos son $\alpha_{ij}^{\ell m}$.
    1. Desarrolle los logits de la :eqref:`eq_stream-update` para $N = 2$ como una suma de términos, uno por cada camino. Demuestre que el camino que pasa por la cabeza $m$ del bloque 1 y la cabeza $m'$ del bloque 2 actúa como una sola cabeza con patrón $\mathbf{A}^{2m'}\mathbf{A}^{1m}$ y circuito valor-salida $\mathbf{W}_{\mathrm{OV}}^{2m'}\mathbf{W}_{\mathrm{OV}}^{1m}$. Acote el rango de ese circuito.
    1. Cuente los términos de la suma para $N$ bloques y evalúe el recuento para `model_two`.
    1. En un modelo entrenado, los patrones del bloque 2 dependen de $\mathbf{h}^{(1)}$. El circuito consulta-clave del bloque 2 determina esa dependencia. Sustituya $\mathbf{h}_i^{(1)}$ y $\mathbf{h}_j^{(1)}$ en la expresión de la puntuación de la :eqref:`eq_qkov`. Clasifique los términos según dónde aparezca la salida de una cabeza del bloque 1: en la consulta, en la clave o en ambas. Estos términos corresponden a la *composición por consultas* y a la *composición por claves*. El camino del primer apartado corresponde a la *composición por valores* :cite:`Elhage.Nanda.Olsson.ea.2021`. ¿De qué tipo de término depende el circuito de inducción de la :numref:`fig_induction-circuit`?
    1. Demuestre que dos bloques pueden encontrar coincidencias del prefijo de dos tokens $(x_{i-1}, x_i)$ cuando el bloque 1 contiene cabezas que atienden a los desplazamientos $-1$ y $-2$. Indique qué término de composición aporta cada mitad de la coincidencia.
   :exlabel:`ex_what-attention-computes-paths`

<!--en:4af21001-->
1. [code] **El atajo sin sesgos.** Las proyecciones del modelo de desplazamiento fijo de la :numref:`subsec_fixed-offset-shortcut` tienen sesgos.
    1. Suponga que, antes de la rotación, la consulta y la clave de una cabeza son, respectivamente, los vectores $\mathbf{q}$ y $\mathbf{k}$, constantes en todas las posiciones. Use la igualdad $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ para demostrar que la puntuación depende solo del desplazamiento $j - i$. Explique cómo elegir $\mathbf{q}$ y $\mathbf{k}$ para que la puntuación sea máxima en el desplazamiento $-31$.
    1. Sin sesgos, todas las consultas y claves son funciones lineales del flujo residual. ¿Qué deben contener los embeddings de los tokens para que una cabeza produzca consultas y claves casi constantes?
    1. Entrene tres veces el modelo de un bloque del texto con `bias=False`. Indique la exactitud en la segunda copia y el peso de atención que cada cabeza asigna a la posición situada 31 pasos atrás. ¿Con qué regularidad se forma el atajo sin sesgos? ¿Sigue funcionando en la prueba con periodo 24?
   :exlabel:`ex_what-attention-computes-shortcut-bias`

<!--en:3fe27ab2-->
1. **Pesos que no cambian nada.** La salida de una cabeza para la consulta $i$ es $\mathbf{W}_{\mathrm{OV}} \sum_j \alpha_{ij}\, \mathbf{h}_j$, según la :eqref:`eq_stream-update`. La función softmax hace que el peso $\alpha_{ij}$ de cada clave sin enmascarar sea positivo. :citet:`Jain.Wallace.2019` observaron que, en clasificadores de texto entrenados, distribuciones de atención muy distintas a menudo producen la misma predicción. Concluyeron que los pesos de atención no explican las predicciones.
    1. Considere el conjunto de distribuciones de atención sobre $n$ claves que producen la misma salida de la cabeza que $\boldsymbol{\alpha}_i$. Demuestre que, alrededor de $\boldsymbol{\alpha}_i$, ese conjunto contiene una porción de un subespacio afín de dimensión al menos $n - 1 - d_h$. Evalúe la cota para la última consulta de una entrada de 63 tokens que recibe `model_two`.
    1. Las distribuciones alternativas del primer apartado se construyen para cada entrada por separado, al igual que las de :citet:`Jain.Wallace.2019`. :citet:`Wiegreffe.Pinter.2019` sostuvieron que una alternativa solo pone en entredicho una explicación si un mismo modelo entrenado produce alternativas de ese tipo para cada entrada y mantiene predicciones casi idénticas. Explique por qué el cálculo de la dimensión del primer apartado no permite determinar si existe tal modelo. Describa un experimento que permita resolver esta cuestión para `model_two`.

<!--en:e95788ec-->
1. [code] **Ablación por puesta a cero y por sustitución con la media.** Las ablaciones de la :numref:`subsec_head-ablation` ponen a cero la salida de una cabeza.
    1. Explique por qué poner a cero las columnas de `proj` que corresponden a una cabeza elimina exactamente la contribución de esa cabeza al flujo residual. Al eliminar una cabeza del bloque 1, ¿qué patrones de atención se mantienen y cuáles pueden cambiar?
    1. Durante el entrenamiento, la salida de una cabeza nunca es cero. Ponerla a cero lleva el flujo residual a estados que el modelo nunca ha visto. La *ablación por sustitución con la media* sustituye la salida $\mathbf{o}_m$ de la cabeza $m$ por su media $\bar{\mathbf{o}}_m$ sobre las posiciones y las secuencias. Implemente esta ablación. Cree un modelo `TinyCharLM` con `bias=True`, copie en él los pesos de `model_two` y ponga a cero los sesgos de `qkv`. Ponga a cero las columnas de la cabeza $m$ en `proj` y fije el sesgo de `proj` en el producto de la matriz formada por esas columnas, tal como eran antes de ponerlas a cero, por $\bar{\mathbf{o}}_m$. Repita las ablaciones del texto. Si conserva las cabezas del token anterior y elimina todas las demás cabezas del bloque 1, ¿sigue fallando la recuperación? ¿Cuál de las dos interpretaciones de la :numref:`subsec_head-ablation` respalda el resultado?
    1. Elimine solo la cabeza de inducción con la segunda puntuación más alta del bloque 2. Sume los dos aumentos de la pérdida en las copias posteriores que se observan al eliminar cada cabeza por separado. Compare la suma con el aumento que se observa al eliminar ambas a la vez. ¿Qué revela esta comparación sobre cómo se reparten el trabajo las cabezas?
    1. De las limitaciones que recoge la :numref:`tab_induction-evidence`, ¿cuáles resuelve la ablación por sustitución con la media y cuáles persisten?
   :exlabel:`ex_what-attention-computes-circuit-ablation`

<!--en:88d071d9-->
1. [code] **Composición por claves en los pesos.** ● La cabeza de inducción encuentra la coincidencia porque el circuito consulta-clave del bloque 2 lee lo que el circuito valor-salida del bloque 1 escribió en el flujo residual.
    1. Para cada par formado por una cabeza $m$ del bloque 1 y una cabeza $m'$ del bloque 2 de `model_two`, calcule la matriz de $64 \times 64$
       $$\mathbf{E}\, \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{W}_{\mathrm{OV}}^{1m}\, \mathbf{E}^\top,$$
       cuyo elemento $(a, b)$ da la puntuación del token de consulta $a$ frente a la clave de una posición cuyo token anterior era $b$. Mida la fracción de filas con el máximo en la diagonal, como en la prueba de copia de la :eqref:`eq_copy-matrix`.
    1. Compare el resultado con el del camino directo $\mathbf{E}\,
       \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{E}^\top$ de las mismas cabezas del bloque 2. ¿Qué pares de cabezas detectan la coincidencia? ¿Concuerda el resultado con las puntuaciones que calcula `head_scores` a partir de la atención?
    1. El cálculo omite la rotación que aplica RoPE dentro del circuito consulta-clave. Incluya la rotación relativa $\mathbf{R}_{j-i}$ para un desplazamiento fijo y compruebe si, al incluirla para el desplazamiento $-23$, cambia la ordenación de los pares.
   :exlabel:`ex_what-attention-computes-k-composition`

<!--en:d7c763f0-->
1. [code] **Una cabeza que da un paso de descenso de gradiente.** ● Las cabezas de inducción aprenden del contexto mediante la copia. Un modelo también puede inferir una regla a partir de ejemplos etiquetados en el contexto. Considere una secuencia de pares $(\mathbf{x}_i,
   y_i)$, con $i = 1, \ldots, n$. Los vectores $\mathbf{x}_i \in
   \mathbb{R}^p$ siguen una distribución normal estándar. Las etiquetas cumplen $y_i = \mathbf{w}^\top \mathbf{x}_i$, donde se extrae al azar un nuevo vector $\mathbf{w}$ para cada secuencia. Tras los pares aparece una consulta $\mathbf{x}_q$ cuya etiqueta se debe predecir.
    1. Demuestre que un paso de descenso de gradiente aplicado a $\frac{1}{2}\sum_i (y_i -
       \mathbf{w}^\top \mathbf{x}_i)^2$, a partir de $\mathbf{w} =
       \mathbf{0}$ y con tasa de aprendizaje $\eta$, da la predicción $\hat{y}_q = \eta
       \sum_i y_i\, \mathbf{x}_i^\top \mathbf{x}_q$. Interprete esta expresión como atención sin la función softmax. ¿Qué términos corresponden a la consulta, las claves y los valores? Compárela con la atención lineal de la :numref:`sec_windowed-linear-attention` con el mapa de características $\phi(\mathbf{x}) = \mathbf{x}$.
    1. Asigne a cada ejemplo el token $\mathbf{z}_i = [\mathbf{x}_i; y_i] \in
       \mathbb{R}^{p+1}$ y a la consulta el token $\mathbf{z}_q =
       [\mathbf{x}_q; 0]$. Elija las proyecciones de consulta, clave y valor de una cabeza sin la función softmax de modo que la salida en el token de consulta sea $\hat{y}_q$. ¿Por qué no influye en el resultado que el token de consulta también atienda a su propia posición? Implemente la cabeza y compruebe que su salida coincide con la predicción del paso de descenso de gradiente. ¿Dependen los pesos de la cabeza de $\mathbf{w}$?
    1. Con $\eta = 1/n$, demuestre que tras el paso se obtiene $\mathbf{w}_1 =
       \big(\frac{1}{n}\sum_i \mathbf{x}_i \mathbf{x}_i^\top\big)
       \mathbf{w}$ y que $\mathbb{E}\,\|\mathbf{w}_1 - \mathbf{w}\|^2 =
       \frac{p+1}{n}\|\mathbf{w}\|^2$. Como pista, para un vector $\mathbf{x}$ con distribución normal estándar, use la identidad $\mathbb{E}[(\mathbf{x}^\top \mathbf{w})^2
       \|\mathbf{x}\|^2] = (p+2)\|\mathbf{w}\|^2$. Deduzca que el error cuadrático esperado de $\hat{y}_q$ dividido por la varianza de $y_q$ es $(p+1)/n$.
    1. Para $p = 8$, mida el error relativo en 500 secuencias para $n =
       10$, 100 y 1000, y compárelo con la predicción $9/n$. Para $n =
       10$, ¿cómo se compara el error de la cabeza con el de predecir siempre cero?
   :exlabel:`ex_what-attention-computes-in-context-regression`

<!--en:dabe3f69-->
1. [extended] **Cabezas de inducción en el texto.** ●●
   :citet:`Olsson.Elhage.Nanda.ea.2022` relacionan la formación de cabezas de inducción en los modelos de lenguaje con una mejora abrupta en el aprendizaje en contexto. Miden esa mejora por la disminución de la pérdida entre las primeras y las últimas posiciones del contexto. Compruebe esta relación con el modelo que opera sobre bytes de la :numref:`subsec_pos-experiment`.
    1. Entrene `d2l.TinyCharLM` con `pos='rope'` sobre los bytes de WikiText-103 de la :numref:`subsec_pos-experiment` en 30 rondas de 100 pasos con `d2l.train_steps`. Después de cada ronda, registre dos cantidades. La primera es la mayor puntuación que alcanza una cabeza del bloque 2 en la posición objetivo de la inducción. Calcúlela con `head_scores` en secuencias formadas por la repetición de un patrón aleatorio de entre 16 y 32 tokens del vocabulario del texto. La segunda es la ganancia en contexto. Para obtenerla, reste a la pérdida de validación en las posiciones objetivo de 0 a 15 la pérdida de validación en las posiciones de 96 a 127.
    1. Represente ambas cantidades en función del paso de entrenamiento. ¿Aumentan la puntuación de inducción y la ganancia en contexto en el mismo intervalo de pasos?
    1. Después del entrenamiento, elimine con `ablate` las cabezas del bloque 2 con las puntuaciones de inducción más altas y vuelva a medir la ganancia en contexto y la pérdida de validación. ¿Qué parte de la ganancia se debe a estas cabezas?
    1. La única estructura de las secuencias aleatorias repetidas es la repetición del patrón. En el texto, en cambio, las palabras y las frases se repiten a distancias irregulares. Si el texto no contuviera palabras repetidas, ¿cuáles de sus resultados cambiarían y por qué?
   :exlabel:`ex_what-attention-computes-text`

<!--en:03980222-->
[Discusiones](https://d2l.discourse.group/t/36773)

<!--en:9e19b826-->
Circuitos de atención: flujo residual, descomposición en circuitos QK y OV y cabezas de inducción<br>**flujo residual · circuitos consulta-clave y valor-salida · trigramas con saltos · cabezas de inducción en circuitos de dos capas · ablación causal de cabezas · aprendizaje en contexto**

<!--en:1bfbdb4d-->
::: {.slide title="Por qué los mapas de calor de los pesos de atención no bastan para explicar qué calcula una cabeza"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:fb9908ea-->
- **Un atajo posicional puede imitar la recuperación:** Un modelo de 1 bloque entrenado con secuencias de 64 tokens que repiten un patrón aleatorio de 32 tokens alcanza **una exactitud del $100\%$** en la segunda copia al atender al token situado $31$ posiciones atrás.

<!--en:10bc21cc-->
- **La prueba con período 24 revela el atajo:** Con patrones de 24 tokens, la exactitud cae al **$1.6\%$ (nivel del azar)** porque las cabezas siguen atendiendo a la posición con desplazamiento $-31$ sin tener en cuenta el contenido.

<!--en:52559156-->
::: {.slide title="Salida multicabeza como suma de contribuciones por cabeza"}

<!--en:04d93862-->
[Descomposición aditiva por cabezas]{.kicker}

<!--en:fb205b2d-->
- Al dividir $\mathbf{W}_o \in \mathbb{R}^{d \times H d_h}$ en $H$ rebanadas de columnas $\mathbf{W}_o^m \in \mathbb{R}^{d \times d_h}$, la atención multicabeza se expresa como la suma de $H$ actualizaciones independientes:
  $$\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m = \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\big(\mathbf{W}_o^m \mathbf{W}_v^m\big)\,\mathbf{h}_j$$

<!--en:fe47a2e6-->
- **Solo importa el producto $\mathbf{W}_o^m \mathbf{W}_v^m$:** La proyección de valores $\mathbf{W}_v^m$ y la rebanada de la matriz de salida $\mathbf{W}_o^m$ intervienen únicamente a través de su producto, de rango a lo sumo $d_h$.

<!--en:2cc4a47a-->
::: {.slide title="Dos matrices de rango a lo sumo d_h por cabeza: QK y OV"}

<!--en:8475a0cd-->
[Circuitos consulta-clave y valor-salida]{.kicker}

<!--en:4a6019dd-->
- Cada cabeza de atención de anchura $d_h$ queda completamente definida por dos matrices de $d \times d$ de rango $\le d_h$ (Elhage et al., 2021):
  $$\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k, \qquad \mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$$

<!--en:5eeec445-->
- **Circuito consulta-clave ($\mathbf{W}_{\mathrm{QK}}$):** Forma bilineal que determina *a qué posiciones* presta atención la cabeza ($\alpha_{ij}$).

<!--en:8c094dee-->
- **Circuito valor-salida ($\mathbf{W}_{\mathrm{OV}}$):** Operador lineal que determina *qué* vector $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ se suma en la posición de destino $i$.

<!--en:f02695e8-->
::: {.slide title="El flujo residual como bus de comunicación compartido"}

<!--en:50f47a36-->
[El flujo residual]{.kicker}

<!--en:40e02f78-->
- El vector se inicializa con el embedding del token $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$. Cada bloque $\ell = 1, \ldots, N$ suma las salidas de sus cabezas directamente al vector acumulado en la posición $i$:
  $$\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^{\ell m}\,\mathbf{W}_{\mathrm{OV}}^{\ell m}\,\mathbf{h}_j^{(\ell-1)}$$

<!--en:27aba8c1-->
- **Canal compartido de lectura y escritura:** Cada cabeza lee subespacios de $\mathbf{h}^{(\ell-1)}$ mediante sus circuitos consulta-clave y valor-salida y suma su resultado al flujo $\mathbf{h}^{(\ell)}$. Al final, la proyección de salida comparte pesos con los embeddings y produce los logits $\mathbf{z}_i = \mathbf{E}\,\mathbf{h}_i^{(N)}$.

<!--en:19d34c3d-->
![Cada cabeza usa su circuito consulta-clave para determinar de qué flujos residuales anteriores lee y su circuito valor-salida para determinar qué contribución suma al flujo de destino.](../img/mdl-attention-residual-stream.svg){.nostretch width=100%}

<!--en:d2c382f2-->
::: {.slide title="Capacidad expresiva con 0 o 1 capas de atención"}

<!--en:f7765c9c-->
[Capacidad expresiva según la profundidad]{.kicker}

<!--en:9453bd78-->
- Al desarrollar el flujo residual para $N = 1$, se distinguen el término de bigramas que ya existe con 0 capas y los términos de trigramas con saltos que se añaden con 1 capa:
  $$\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$$

<!--en:16e7e78b-->
- **Cero bloques ($N = 0$):** La tabla simétrica $\mathbf{E}\mathbf{E}^\top$ no puede expresar ciclos asimétricos.

<!--en:059fe3a8-->
- **Un bloque ($N = 1$):** El modelo expresa trigramas con saltos $x_j \ldots x_i \to x_{\textrm{next}}$, pero **no puede** completar patrones nuevos $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$ porque la clave de $[\mathrm{B}]$ no contiene información sobre su predecesor $[\mathrm{A}]$.

<!--en:cf3141ad-->
::: {.slide title="Formación de una cabeza de inducción en dos capas mediante composición por claves"}

<!--en:b7379725-->
[Circuito de inducción de dos capas]{.kicker}

<!--en:d1b9888c-->
- Para completar el patrón $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ a partir del contenido se necesitan **dos capas conectadas mediante composición por claves**:

<!--en:cae5455d-->
- **Capa 1 (cabeza del token anterior):** Con RoPE, la cabeza da preferencia a la posición situada $1$ paso atrás ($j - 1$) y escribe $\mathbf{W}_{\mathrm{OV}}^{1}\,\mathbf{e}_{[\mathrm{A}]}$ en el flujo residual $\mathbf{h}_j^{(1)}$ del token $[\mathrm{B}]$ en la posición $j$.

<!--en:e2490500-->
- **Capa 2 (cabeza de inducción):** Su circuito consulta-clave detecta la coincidencia entre la consulta actual $\mathbf{e}_{[\mathrm{A}]}$ y la característica de la clave escrita en $\mathbf{h}_j^{(1)}$ ($\mathbf{e}_{[\mathrm{A}]}^\top \mathbf{W}_{\mathrm{QK}}^{2}\mathbf{W}_{\mathrm{OV}}^{1}\mathbf{e}_{[\mathrm{A}]}$). Su circuito valor-salida copia $x_j = [\mathrm{B}]$ en los logits de salida.

<!--en:aa649f97-->
![Un circuito de inducción de dos capas combina una cabeza del token anterior de la capa 1 con una cabeza de búsqueda de coincidencias y copia de la capa 2.](../img/mdl-attention-induction-circuit.svg){.nostretch width=100%}

<!--en:5331eb5f-->
::: {.slide title="Benchmark sintético con repetición de patrones aleatorios de tokens"}

<!--en:49023aac-->
[Estudio aislado de la recuperación en contexto]{.kicker}

<!--en:2a268c83-->
¿Encuentra este circuito el descenso de gradiente? En cada secuencia se repite un patrón aleatorio de longitud $L \in [L_{\min}, L_{\max}]$ hasta completar $64$ tokens:

<!--en:9f9025b6-->
- **Primera copia impredecible ($t \le L$):** Cada patrón es nuevo. Por eso, en el primer período, la predicción se mantiene al nivel del azar (entropía cruzada de $\log 64 \approx 4.16\text{ nats}$ y exactitud de $1/64 \approx 1.6\%$). Lo mismo ocurre con el token que reinicia el patrón en $t = L$, pues el patrón aún no se ha repetido en el contexto.

<!--en:2fcd1fab-->
- **Copias posteriores predecibles ($t > L$):** Una vez que el patrón se repite, se puede predecir cada token buscando en el contexto la aparición anterior del token actual y copiando su sucesor.

<!--en:8bda1cd7-->
::: {.slide title="El riesgo del atajo posicional de desplazamiento fijo"}

<!--en:03853197-->
[Por qué los períodos fijos inducen a error]{.kicker}

<!--en:cf794029-->
¿Qué ocurre si se entrena un modelo **de un bloque** (`num_blks=1, bias=True`) con secuencias en las que el patrón tiene un período *fijo* de $L = 32$?

<!--en:0f4800bc-->
**Riesgo al interpretar el mecanismo:** Con $L = 32$, el modelo de 1 bloque alcanza una exactitud de $1.00$ (pérdida de unos $0.1\text{ nats}$). Con RoPE, usa consultas y claves constantes determinadas por los sesgos para atender solo a la posición con desplazamiento fijo $j - i = -31$. En la prueba con período $L = 24$ (token objetivo en el desplazamiento $-23$), las cabezas aún concentran más de $0.9$ de su masa de atención en la posición con desplazamiento $-31$ y la exactitud cae a $0.02$, el nivel del azar.

<!--en:3fc4e0a1-->
::: {.slide title="Períodos variables para forzar la inducción por contenido"}

<!--en:6b1f0238-->
[Experimento con 1 bloque frente a 2 bloques]{.kicker}

<!--en:83be1b7a-->
Al elegir el período de cada secuencia de manera uniforme entre los valores $L \in \{16, \ldots, 32\}$, se elimina cualquier atajo de desplazamiento fijo. Se entrenan tres modelos de 2 bloques y un modelo de control de 1 bloque (`bias=False`) durante $5{,}000$ pasos de Adam:

<!--en:cb4da30b-->
- **Dos bloques resuelven la tarea de recuperación:** Con cada una de las tres semillas, la pérdida del modelo de 2 bloques cae por debajo de $1\text{ nat}$ entre los pasos $1{,}000$ y $3{,}000$. En las copias posteriores, la pérdida termina en torno a $0.2$-$0.4\text{ nats}$ y la exactitud supera el $90\%$.

<!--en:ab685f42-->
- **Un bloque no resuelve la tarea:** La pérdida del modelo de control de 1 bloque se estanca por encima de $3.5\text{ nats}$ (exactitud de alrededor del $10\%$). El modelo solo puede aumentar los logits de los tokens que aparecen en cualquier posición del prefijo, considerados como unigramas.

<!--en:035588c3-->
::: {.slide title="Transición de fase durante la formación de las cabezas de inducción"}

<!--en:e7406901-->
[Dinámica de entrenamiento]{.kicker}

<!--en:3476cd74-->
- **Caída brusca de la pérdida:** Durante bastante más de mil pasos, la pérdida del modelo de 2 bloques se mantiene en una meseta cercana a $4\text{ nats}$, apenas por debajo del nivel del azar. Cuando la salida del circuito valor-salida del bloque 1 se alinea con el circuito consulta-clave del bloque 2, la pérdida en las copias posteriores cae más de $3\text{ nats}$.

<!--en:3fccc64c-->
- **Efecto secundario en la primera copia:** Justo en la transición de fase, la pérdida en la primera copia *sube* hasta situarse ligeramente por encima de $\log 64 \approx 4.16$. Una vez que se activa la inducción, si un token se repite por azar dentro del primer período, el modelo predice el token que lo siguió en su aparición anterior.

<!--en:d6b70a45-->
::: {.slide title="Nivel de prueba 1: inspección de los mapas de calor de los pesos de atención"}

<!--en:a33ee4fe-->
[Patrones de activación]{.kicker}

<!--en:c2c76712-->
- Al evaluar `model_two` con una secuencia de prueba de período $L = 24$, se observa un patrón geométrico distinto en cada bloque:

<!--en:7ece2c6d-->
- **Bloque 1 (fila superior):** Varias cabezas forman una franja en la subdiagonal $j = i - 1$ (**cabezas del token anterior**).

<!--en:92758ec7-->
- **Bloque 2 (fila inferior):** En la segunda copia, cuando $i \ge 24$, las cuatro cabezas forman una franja paralela a la diagonal en $j = i + 1 - L = i - 23$ (**cabezas de inducción**).

<!--en:4e7cc7bd-->
::: {.slide title="Cálculo de las puntuaciones de las cabezas del token anterior y de inducción" layout="tall-output"}

<!--en:d8f4914a-->
[Métricas de atención agregadas]{.kicker}

<!--en:0db6a195-->
`head_scores` calcula, para cada cabeza, el peso medio de atención al token anterior ($j = i - 1$) y a la posición objetivo de la inducción, que varía con el período ($j = i + 1 - L$ para $i \ge L$). Las medias se calculan sobre $256$ secuencias con $L \in \{16, \ldots, 32\}$:

<!--en:88a56f13-->
- **Funciones bien diferenciadas:** En cada ejecución, el bloque 1 tiene $1$-$3$ cabezas del token anterior (con puntuaciones de aproximadamente $0.3$ a $0.99$) y una puntuación de inducción de como máximo $0.02$. Las cabezas del bloque 2 asignan hasta $\approx 0.6$ de su masa de atención a la posición objetivo variable $i + 1 - L$ (frente a $\approx 0.025$ con pesos de atención uniformes).

<!--en:5d95262c-->
::: {.slide title="Nivel de prueba 2: interpretación de la matriz de copia del circuito valor-salida"}

<!--en:2c4e4ec6-->
[Análisis del circuito en el espacio de los pesos]{.kicker}

<!--en:c01b2198-->
- Al atender a la posición $j$, solo se predice el token $x_j$ si el circuito valor-salida del bloque 2 aumenta el logit de $x_j$:
  $$C_{ab} \stackrel{\textrm{def}}{=} \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\,\bar{\mathbf{h}}_a$$

<!--en:e96216e6-->
- **Cómo reconocer la copia:** Si el circuito valor-salida copia la identidad del token, el mayor elemento de la fila $a$ está en la diagonal ($b = a$). Esto ocurre en casi el $100\%$ de los $64$ tokens (frente a una proporción de $1/64 \approx 0.02$ con inicialización aleatoria).

<!--en:586f71ce-->
::: {.slide title="Resultados de la matriz de copia del circuito valor-salida y dos matices clave" layout="tight"}

<!--en:d10a7fc2-->
[Resultados de la inspección de los pesos]{.kicker}

<!--en:f9c0b043-->
- **Matiz 1 (flujo frente a embeddings):** La matriz valor-salida del bloque 2 copia casi a la perfección (entre $0.9$ y $1.0$ de las filas tienen el máximo en la diagonal) cuando lee el flujo del bloque 1, $\bar{\mathbf{h}}_a$. La copia es menos fiable (la proporción varía de $0.3$ a casi $1.0$) cuando lee los embeddings originales $\mathbf{e}_a$. El bloque 2 también lee características que transformaron los circuitos valor-salida del bloque 1 (**composición por valores**).

<!--en:56a41d84-->
- **Matiz 2 (copia $\neq$ recuperación):** En el modelo de 1 bloque, la matriz de copia valor-salida *también* tiene el máximo en la diagonal en casi todas las filas (proporción $\approx 1.00$). Aun así, el modelo solo alcanza una exactitud del $10\%$ porque su circuito consulta-clave no puede localizar el token objetivo.

<!--en:11ee6dbd-->
::: {.slide title="Nivel de prueba 3: ablación de cabezas para medir su efecto causal"}

<!--en:698dec90-->
[Intervenciones sobre los componentes]{.kicker}

<!--en:550489bb-->
Las correlaciones en los mapas o en los pesos de atención no demuestran causalidad. Para comprobar qué cabezas son necesarias para la recuperación, `ablate` pone a cero la rebanada $\mathbf{W}_o^m$ de la proyección de salida de cada cabeza seleccionada:

<!--en:dbe88289-->
- **Eliminación exacta de una contribución aditiva:** El bloque $\ell$ suma $\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m$ al flujo residual. Por tanto, poner a cero $\mathbf{W}_o^m$ elimina la contribución de la cabeza $m$ y conserva intactas las de las demás cabezas.

<!--en:1bf71c52-->
- **Diseño experimental:** En el bloque 1 se compara el efecto de eliminar las cabezas del token anterior (puntuación $> 0.2$) con el de eliminar todas las *demás* cabezas del bloque. En el bloque 2 se eliminan de forma acumulativa las $k \in \{1, 2, 3, 4\}$ cabezas de inducción con mayor puntuación.

<!--en:dbf62909-->
::: {.slide title="Resultados de la ablación: necesidad, redundancia y efectos inesperados" layout="tall-output"}

<!--en:9396f57c-->
[Interpretación de las intervenciones]{.kicker}

<!--en:4e79ed2a-->
- **1. Las cabezas del token anterior del bloque 1 son necesarias:** Al eliminarlas, la exactitud cae de más de $0.9$ a menos de $0.2$.

<!--en:ec1d9ea7-->
- **2. Contra lo esperado, las cabezas «inertes» del bloque 1 también son necesarias:** Al eliminarlas, la exactitud cae por debajo de $0.15$. El circuito de copia valor-salida del bloque 2 depende de cómo estas cabezas transforman el flujo (la ablación por puesta a cero también desplaza las normas del flujo fuera de su distribución de entrenamiento).

<!--en:7e284b42-->
- **3. Redundancia en el bloque 2:** Al eliminar solo la cabeza de inducción con mayor puntuación, la exactitud se mantiene en $0.7$-$0.9$. Las cuatro cabezas del bloque 2 comparten la tarea de inducción y es necesario eliminarlas juntas para que la exactitud caiga al nivel del azar.

<!--en:feb78033-->
::: {.slide title="Aprendizaje en contexto: generalización a patrones no vistos"}

<!--en:aa006219-->
[Patrones completados tras una sola exposición]{.kicker}

<!--en:0f3c7333-->
- Con $64^{24} \approx 2.2 \times 10^{43}$ patrones posibles de longitud $24$, el modelo nunca ha visto durante el entrenamiento ninguno de los patrones de prueba. Todas las transiciones entre tokens son igualmente probables a priori.

<!--en:33c9b25f-->
- **Primera copia ($t < 24$):** La exactitud se mantiene en el nivel de referencia del azar, $1/64 \approx 0.016$.

<!--en:d253f70d-->
- **Segunda copia ($t \ge 25$):** La exactitud sube de inmediato a unos $0.8$ y supera $0.90$ unas posiciones después, tras *una sola* aparición previa del patrón en el contexto. (En el punto de reinicio $t = 24$, aún no se dispone del primer token de la segunda copia para buscar una coincidencia por contenido.)

<!--en:51737fdf-->
::: {.slide title="Análisis del error restante: tokens repetidos"}

<!--en:2362901c-->
[Más allá de la búsqueda de coincidencias con un solo token]{.kicker}

<!--en:1e62e7eb-->
¿Por qué, tras el reinicio, la exactitud se estanca unos puntos por debajo del $100\%$? Si un token aparece $K > 1$ veces en el patrón de $L$ tokens y tiene distintos sucesores, buscar coincidencias solo con el token actual resulta ambiguo:

<!--en:a5c9ca9c-->
En los tokens que aparecen una sola vez en el patrón ($K = 1$, el $70\%$ de las posiciones), `model_two` alcanza **una exactitud del $0.97$-$1.00$**. En los tokens repetidos ($K > 1$, el $30\%$ de las posiciones), alcanza aproximadamente **$0.7$-$0.9$**. Supera el nivel de referencia de $0.47$ que se obtiene al elegir con igual probabilidad entre las coincidencias con un solo token. Para ello combina información de varios tokens del prefijo con una preferencia por ciertos desplazamientos de RoPE.

<!--en:798a8699-->
::: {.slide title="Descenso de gradiente en contexto mediante atención lineal"}

<!--en:164612c3-->
[Más allá de la copia]{.kicker}

<!--en:799acb9d-->
- Una sola cabeza de atención lineal también puede dar **un paso de descenso de gradiente** en una tarea de regresión en contexto $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^n$ (Oswald et al., 2023):
  $$\mathbf{w}_1 = \eta \sum_{i=1}^n y_i\,\mathbf{x}_i \;\Longrightarrow\; \hat{y}_q = \sum_{i=1}^n (\mathbf{x}_q^\top \mathbf{x}_i)\,(\eta y_i)$$

<!--en:1beea685-->
- Al representar cada ejemplo como $\mathbf{z}_i = [\mathbf{x}_i; y_i]$ y la consulta como $\mathbf{z}_q = [\mathbf{x}_q; 0]$, se calcula $\hat{y}_q$ en una sola pasada hacia adelante sin actualizar los pesos del modelo.

<!--en:3dc26334-->
::: {.slide title="Jerarquía de pruebas sobre el mecanismo"}

<!--en:2f9a0648-->
[Métodos de interpretabilidad]{.kicker}

<!--en:ef6d62ff-->
El estudio de las cabezas de inducción muestra por qué, para determinar qué calcula un circuito, se necesitan pruebas de distintos niveles:

<!--en:2afb821a-->
| Prueba diagnóstica | Nivel de prueba | Qué demuestra | Pregunta abierta o limitación |

<!--en:165f6123-->
| **1. Pérdida en las copias posteriores** | Comportamiento | Dos bloques resuelven la tarea de repetición con período variable. Un solo bloque no puede resolverla | No identifica ningún componente interno ni algoritmo |

<!--en:198df1a6-->
| **2. Cambio de período ($32$ $\to$ $24$)** | Intervención en la entrada | Revela que el modelo de 1 bloque usa el desplazamiento fijo $-31$ como atajo | La prueba también altera la distribución de las entradas |

<!--en:ece3421d-->
| **3. Puntuaciones de las cabezas de atención** | Análisis de las activaciones | El bloque 1 atiende a la posición $i-1$ y el bloque 2 a la posición $i+1-L$ | Muestra *a qué posiciones* atienden las cabezas, pero deja sin aclarar *qué* transmiten sus valores |

<!--en:d67fa1b7-->
| **4. Matriz de copia del circuito valor-salida ($\mathbf{C}$)** | Pesos y flujo residual | El circuito valor-salida del bloque 2 aumenta el logit del token al que se presta atención | También en el modelo de control de 1 bloque, que falla en la tarea, la proporción de filas con máximo en la diagonal es $\approx 1.00$ |

<!--en:3fbcb68d-->
| **5. Ablación por puesta a cero o por sustitución con la media** | Intervención causal | La recuperación depende de los dos grupos de cabezas del bloque 1 y de las cabezas del bloque 2 | La ablación por puesta a cero altera las normas de los vectores del flujo residual (usar la ablación por sustitución con la media para verificar el resultado) |

<!--en:cb69810b-->
::: {.slide title="Repaso de conceptos: circuitos, composición y sumideros de atención"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:46d623a0-->
Comprobar lo aprendido sobre los circuitos consulta-clave y valor-salida y las intervenciones que ponen a prueba su funcionamiento:

<!--en:e0190e48-->
1. **Composición por consultas, claves y valores:** Cuando una cabeza del bloque 2 calcula la puntuación $\mathbf{h}_i^{(1)\top}\mathbf{W}_{\mathrm{QK}}^{2}\mathbf{h}_j^{(1)}$, ¿por qué depende el circuito de inducción de la **composición por claves** ($\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2} \mathbf{W}_{\mathrm{OV}}^{1} \mathbf{e}_{x_{j-1}}$) y no de la composición por consultas?

<!--en:be054e6e-->
2. **Sumideros de atención:** En los LLM preentrenados, muchas cabezas asignan al primer token (`<bos>`) una proporción $> 80\%$ de su peso de atención en casi todas las consultas. ¿Qué dos magnitudes se deben medir antes de afirmar que `<bos>` transmite información semántica esencial?

<!--en:80a9ac2a-->
3. **Ciclos de bigramas con cero bloques:** Un modelo de 0 bloques comparte pesos entre los embeddings y la proyección al vocabulario, y sus logits son $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$. ¿Por qué es imposible que el sucesor más probable de cada token sea el que indica la flecha en el ciclo `t` $\to$ `h` $\to$ `e` $\to$ `␣` $\to$ `t`?

<!--en:557b98b6-->
**Respuestas:**

<!--en:cb459024-->
1. Porque la consulta en la posición de destino $i$ es el embedding del propio token actual $x_i = [\mathrm{A}]$ ($\mathbf{e}_{x_i}$). En cambio, la *clave* en la posición de origen $j$ ($x_j = [\mathrm{B}]$) debe contener la salida del circuito valor-salida del bloque 1, que codifica que el token anterior era $x_{j-1} = [\mathrm{A}]$.

<!--en:5f082b48-->
2. (1) La norma del vector de salida del circuito valor-salida, $\|\mathbf{W}_{\mathrm{OV}}\mathbf{h}_{\langle\mathrm{bos}\rangle}\|$ (cercana a cero en un **sumidero de atención** que absorbe la masa de probabilidad no utilizada de la función softmax) y (2) el cambio en la pérdida al aplicar la ablación de cabezas.

<!--en:03759624-->
3. Para que el logit de $b \neq a$ supere al de $a$ como sucesor de sí mismo, $\mathbf{e}_a^\top\mathbf{e}_a$, la desigualdad de Cauchy-Schwarz exige que $\|\mathbf{e}_b\| > \|\mathbf{e}_a\|$. Es imposible que las normas aumenten en cada paso de un ciclo cerrado como $\|\mathbf{e}_{\texttt{t}}\| < \|\mathbf{e}_{\texttt{h}}\| < \|\mathbf{e}_{\texttt{e}}\| < \|\mathbf{e}_{\texttt{␣}}\| < \|\mathbf{e}_{\texttt{t}}\|$.

<!--en:983eec02-->
::: {.slide title="Resumen: circuitos de atención y cabezas de inducción"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:aeaee6e3-->
| Concepto o circuito | Expresión matemática | Requisito de rango o profundidad | Función en el mecanismo de los modelos de secuencias |

<!--en:1e60822f-->
| **Circuito consulta-clave** | $\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k$ (o $\mathbf{W}_q^\top \mathbf{R}_{j-i}\mathbf{W}_k$) | Rango $\le d_h$ ($d \times d$) | Determina *a qué posiciones* presta atención la cabeza ($\alpha_{ij}$) |

<!--en:fdced10b-->
| **Circuito valor-salida** | $\mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$ | Rango $\le d_h$ ($d \times d$) | Determina *qué* vector $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ se suma en la posición de destino $i$ |

<!--en:c27e0c05-->
| **Flujo residual** | $\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m, j \le i} \alpha_{ij}^{\ell m}\mathbf{W}_{\mathrm{OV}}^{\ell m}\mathbf{h}_j^{(\ell-1)}$ | Bus vectorial compartido de anchura $d$ | Permite que las capas posteriores lean y compongan las salidas de las cabezas anteriores |

<!--en:de8c0681-->
| **Trigrama con saltos** | $\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$ ponderado por $\alpha_{ij}^m$ | $N = 1$ capa de atención | Implementa la regla $x_j \ldots x_i \to x_{\textrm{next}}$ y la copia de un solo token |

<!--en:e6cb6b33-->
| **Circuito de inducción** | Composición por claves $\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2m'} \mathbf{W}_{\mathrm{OV}}^{1m} \mathbf{e}_{x_{j-1}}$ | **$N \ge 2$ capas de atención** | Completa patrones nuevos en el contexto $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ |

<!--en:e0c67418-->
| **Matriz de copia y ablación** | $C_{ab} = \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\bar{\mathbf{h}}_a$, ablación de la contribución asociada a $\mathbf{W}_o^m$ por puesta a cero o por sustitución con la media | Pesos e intervención | Distingue los circuitos con efecto causal de los sumideros de atención y los atajos |
