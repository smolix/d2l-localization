<!--en:075ae896-->
# Recurrencias lineales y barridos paralelos

<!--en:4ac014eb-->
Las redes recurrentes con puertas de la :numref:`sec_lstm` pueden conservar información durante cientos de pasos. Sin embargo, siguen procesando cada secuencia token a token porque las puertas y el estado candidato de cada paso dependen del estado anterior $\mathbf{h}_{t-1}$. Para una secuencia de $4{,}096$ tokens, una unidad recurrente con puertas (en inglés, gated recurrent unit, GRU) ejecuta $4{,}096$ actualizaciones secuenciales. Durante el entrenamiento, esta ejecución en serie deja inactiva gran parte de la GPU. En cambio, un Transformer procesa todas las posiciones en paralelo mediante grandes multiplicaciones de matrices. ¿Puede una red recurrente mantener un estado de tamaño $O(1)$ durante la generación autorregresiva y procesar todas las posiciones en paralelo durante el entrenamiento?

<!--en:67051a91-->
Sí, basta con que las puertas y el estado candidato dependan solo de la entrada actual $\mathbf{x}_t$. Así, la recurrencia es *lineal* (o, más precisamente, *afín*) respecto a $\mathbf{h}_{t-1}$. Las actualizaciones afines se pueden componer de forma asociativa, como en las sumas de prefijos :cite:`Hillis.Steele.1986`. De este modo se obtienen los $T$ estados en $\lceil \log_2 T \rceil$ rondas paralelas. Partiremos de un decaimiento escalar para llegar a la GRU mínima (`MinGRU`) de :citet:`Feng.Tung.Ahmed.ea.2024`. Implementaremos el barrido asociativo paralelo (en inglés, parallel associative scan) y evaluaremos `MinGRU` en el modelado del lenguaje byte a byte con WikiText-103. Para secuencias de hasta $16{,}384$ tokens, compararemos cómo varía con la longitud el tiempo transcurrido para este modelo, las GRU secuenciales y la atención causal.

<!--en:553186e2-->
## Recurrencias lineales

<!--en:2cb474b8-->
### Decaimiento de un solo número

<!--en:eb03fda8-->
Partamos de un estado escalar $h_t$ que conserva una fracción fija $a \in (0, 1)$ de su valor anterior y le suma la entrada $x_t$:

<!--en:2b4858d8-->
Al desenrollar la :eqref:`eq_lr-scalar`, expresamos $h_t$ directamente en función de las entradas anteriores:

<!--en:734ee400-->
Cada $h_t$ es una suma móvil con ponderación exponencial de las entradas hasta el paso actual. Los pesos tienen una semivida (en inglés, half-life) de $\ln 2 / \ln(1/a)$ pasos ($\approx 7$ pasos para $a = 0.9$ y $\approx 693$ pasos para $a = 0.999$). El gradiente $\partial h_t / \partial x_s = a^{t-s}$ decae exactamente al mismo ritmo.

<!--en:c91506e0-->
### Decaimiento dependiente de la entrada

<!--en:3f17df55-->
Generalicemos el cálculo a un estado vectorial $\mathbf{h}_t \in \mathbb{R}^d$. El vector de decaimiento $\mathbf{a}_t \in (0, 1)^d$ depende de la entrada y se aplica elemento a elemento. Con el vector de *escritura* $\mathbf{b}_t \in \mathbb{R}^d$ obtenemos la recurrencia afín:

<!--en:46afd3b3-->
Al desenrollar la :eqref:`eq_affine_recurrence`, la potencia $a^{t-s}$ se sustituye por el producto acumulado de los factores de decaimiento intermedios:

<!--en:87427059-->
Como $\mathbf{a}_t$ y $\mathbf{b}_t$ dependen solo de $\mathbf{x}_t$, podemos calcular en paralelo los vectores de decaimiento y de escritura de las $T$ posiciones antes de evaluar la recurrencia. Además, como cada vector cumple $\mathbf{a}_r \in (0, 1)^d$, podemos conservar selectivamente las escrituras anteriores ($\mathbf{a}_r \approx \mathbf{1}$) o borrarlas ($\mathbf{a}_r \approx \mathbf{0}$) sin que sus contribuciones crezcan sin límite.

<!--en:f9fd904b-->
### La GRU mínima

<!--en:e67efe9d-->
Veamos los tres términos en los que interviene el estado anterior $\mathbf{h}_{t-1}$ en la GRU estándar de la :numref:`sec_gru`:

<!--en:4f6d73de-->
y, a continuación, calculamos $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$. Al suprimir las tres dependencias recurrentes señaladas, desaparece por completo la puerta de reinicio (en inglés, reset gate) $\mathbf{r}_t$ y obtenemos la *GRU mínima* (*minGRU*) de :citet:`Feng.Tung.Ahmed.ea.2024`:

<!--en:cd1cdd19-->
Esta recurrencia afín tiene la forma de la :eqref:`eq_affine_recurrence`, con vector de decaimiento $\mathbf{a}_t = \mathbf{z}_t$ y vector de escritura $\mathbf{b}_t = (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$. Si contamos solo los pesos de las matrices, el número de parámetros de la capa pasa de $6d^2$ a $2d^2$. En una sola capa minGRU, la puerta no puede depender de la información que ya contiene $\mathbf{h}_{t-1}$. Al apilar varios bloques minGRU con perceptrones multicapa (en inglés, multilayer perceptron, MLP) aplicados por separado en cada posición, recuperamos parte de esa capacidad y mantenemos la evaluación en paralelo a lo largo de la secuencia. Las puertas de cada capa tienen acceso a los estados de la capa anterior. Así obtenemos una ronda de cálculo de puertas dependientes del estado por capa. En una GRU, hay una ronda en cada paso. En la :numref:`subsec_dn-state-tracking` medimos las limitaciones que impone un número fijo de rondas.

<!--en:ab53b684-->
## Barridos paralelos

<!--en:faccc20b-->
### Composición de pasos afines

<!--en:527f381a-->
Evaluar directamente la suma desarrollada de la :eqref:`eq_lr-unrolled-gated` para todos los valores de $t = 1, \ldots, T$ requeriría $O(T^2)$ operaciones. En su lugar, aprovechamos la asociatividad de la composición de funciones. Representemos la aplicación afín del paso $t$, $\mathbf{h} \mapsto \mathbf{a}_t \odot \mathbf{h} + \mathbf{b}_t$, mediante el par $(\mathbf{a}_t, \mathbf{b}_t)$. Al aplicar el paso 1 y luego el paso 2 obtenemos $\mathbf{a}_2 \odot (\mathbf{a}_1 \odot \mathbf{h} + \mathbf{b}_1) + \mathbf{b}_2$. Los coeficientes de esta nueva aplicación afín son:

<!--en:9b2f721a-->
La composición de funciones es asociativa. La composición de los pasos de cualquier segmento se representa con un único par $(\mathbf{a}, \mathbf{b})$ del mismo tamaño. Por tanto, calcular $\mathbf{h}_1, \ldots, \mathbf{h}_T$ a partir de $\mathbf{h}_0 = \mathbf{0}$ se reduce a un *barrido* asociativo de prefijos con la operación $\bullet$. El estado $\mathbf{h}_t$ se obtiene de la segunda componente del prefijo $t$-ésimo.

<!--en:048b650e-->
### Esquema de duplicación del stride

<!--en:9edab3e0-->
La :numref:`fig_scan_tree` ilustra el esquema paralelo de duplicación del stride que propusieron :citet:`Hillis.Steele.1986` para $T = 8$ pasos. En la ronda $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$, cada posición se combina con la que está a un stride de $2^r$ hacia atrás, si existe. Tras $\lceil \log_2 T \rceil$ rondas, cada posición contiene su prefijo completo.

<!--en:ea68843a-->
![Barrido paralelo de ocho pasos. Cada recuadro indica qué pasos se combinan para obtener su valor. La notación $(1{:}4)$ representa los pasos del 1 al 4. En cada ronda, cada posición se combina con la que está un stride fijo más atrás, si existe (flechas azules). El stride se duplica de una ronda a la siguiente. Las flechas discontinuas indican que el valor se copia sin cambios. Los recuadros de color verde azulado contienen prefijos completos. Tras $\log_2 8 = 3$ rondas, cada posición contiene su prefijo completo.](../img/mdl-modernrnn-scan-tree.svg)

<!--en:c677c2e4-->
El esquema de duplicación del stride de Hillis y Steele requiere $O(T \log_2 T)$ combinaciones en $\lceil \log_2 T \rceil$ rondas paralelas. El barrido en árbol *de trabajo óptimo* (en inglés, work-efficient) de :citet:`Blelloch.1990` requiere $\sim 2T$ combinaciones en $2\lceil \log_2 T \rceil$ rondas. El número de combinaciones por ronda disminuye durante el barrido ascendente y aumenta durante el descendente.

<!--en:507bf689-->
Implementamos el esquema de duplicación del stride en unas pocas líneas en `associative_scan`.

<!--en:e4af7dfc-->
Llamamos a `jax.lax.associative_scan`, la función integrada de XLA que implementa un barrido de trabajo óptimo.

<!--en:869d223f-->
### Implementación

<!--en:f2035749-->
`linear_scan` calcula todos los estados $\mathbf{h}_1, \ldots, \mathbf{h}_T$ de la :eqref:`eq_affine_recurrence` a lo largo del eje temporal (eje 1). Si se proporciona un estado inicial $\mathbf{h}_0$, lo incorpora a la primera escritura mediante la actualización $\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$.

<!--en:5701493e-->
Comprobemos que `linear_scan` da el mismo resultado que un bucle secuencial que avanza paso a paso, con una secuencia de longitud $T = 100$ (que no es una potencia de dos).

<!--en:1ecba678-->
Los resultados del barrido paralelo y del bucle secuencial coinciden dentro de la tolerancia de redondeo de float32 ($< 10^{-6}$).

<!--en:f8151318-->
## Un modelo de lenguaje recurrente lineal

<!--en:ac4e0e12-->
### La minGRU para el modelado de texto

<!--en:f66dc32e-->
Aplicamos `linear_scan` a los coeficientes que obtenemos con dos proyecciones lineales ($\mathbf{W}_\textrm{z}$ y $\mathbf{W}_\textrm{h}$). Así implementamos `MinGRU` según la :eqref:`eq_mingru` como sustituto directo de otros mezcladores de secuencias (en inglés, sequence mixer) en `d2l.SeqLM`.

<!--en:c39b4c56-->
En el modelado de WikiText-103 byte a byte, ¿cuánto disminuye la calidad del modelo si se elimina $\mathbf{h}_{t-1}$ de las entradas de las puertas? Usamos exactamente la configuración de la :numref:`subsec_deep-rnn` (4 bloques de `d2l.SeqLM`, ventanas de 128 bytes y 1000 pasos). Primero definimos `text_model` y agrupamos en `arms` las tres variantes de la comparación. Comparamos `GRU` ($d = 256$, $3.81\textrm{M}$ parámetros) con una `minGRU` de igual anchura ($d = 256$, $2.76\textrm{M}$ parámetros) y con una `minGRU` más ancha, de igual número de parámetros que la GRU (`minGRU, d=302`, $3.81\textrm{M}$ parámetros):

<!--en:516497af-->
Cargamos el conjunto de datos `WikiText103` con ventanas de 128 bytes, ejecutamos `d2l.text_table` con las tres variantes y conservamos el primer modelo `minGRU` entrenado para examinarlo:

<!--en:78a5f29d-->
A igual anchura ($d = 256$), la pérdida final de `minGRU` supera en $\sim 0.05$ nats por byte la de `GRU` ($1.35$ frente a $1.30$). Con el mismo número de parámetros (`minGRU, d=302`), la diferencia se reduce en unas dos quintas partes y la pérdida baja a $\sim 1.33$. Así, el modelo queda a la par de la red neuronal recurrente simple (en inglés, recurrent neural network, RNN) con activación $\tanh$ de la :numref:`subsec_deep-rnn`. Su pérdida queda por debajo de la del modelo de referencia con atención ($1.38$). Además, se entrena con un barrido paralelo en lugar de un bucle secuencial.

<!--en:6f13ac1c-->
### Análisis del modelo entrenado

<!--en:cd6d0c1b-->
Para comprobar en qué medida `minGRU` depende de su estado recurrente, evaluamos el modelo entrenado de anchura $d = 256$ con el estado puesto a cero antes de cada paso. Para ello usamos `StateReset`, de modo que $\mathbf{h}_t = \mathbf{b}_t$ depende solo del byte actual.

<!--en:83eff573-->
Al poner el estado a cero, la pérdida de validación aumenta de $1.35$ a $2.48$ nats por byte, casi los $2.45$ nats por byte del modelo de referencia empírico de bigramas de bytes de la :numref:`sec_gpt`. Esto confirma que el contexto que conserva el estado reduce la pérdida en más de $1.1$ nats por byte.

<!--en:5bfe6149-->
También podemos examinar la distribución de los factores de decaimiento $\mathbf{z}_t$ de las puertas de actualización del primer bloque antes y después del entrenamiento. Añadimos `first_mixer_input` a `d2l.SeqLM` para extraer los embeddings normalizados de los tokens que recibe el primer mezclador.

<!--en:4eaa1a18-->
Pasamos un minilote (en inglés, minibatch) de validación por `first_gates` tanto con una `minGRU` sin entrenar como con el modelo entrenado `model`. Para cada modelo, la tabla muestra qué fracción de las puertas de actualización supera cada umbral ($0.5$, $0.9$ y $0.99$):

<!--en:09683d25-->
El entrenamiento multiplica por más de diez la proporción de puertas con una semivida de $\ge 7$ bytes ($g > 0.9$), que pasa del $\sim 1\%$ a cerca del $18\%$. Estas semividas corresponden a las escalas temporales que se necesitan para captar palabras en ventanas de 128 bytes. En cambio, con los sesgos inicializados en cero, casi ninguna puerta llega a $g > 0.99$ (semivida de 69 bytes).

<!--en:bb396fe5-->
## Costo de la recurrencia frente al de la atención

<!--en:3ea1e294-->
### Trabajo, profundidad y memoria

<!--en:7a20e199-->
La :numref:`tab_linear-recurrence-cost` compara tres magnitudes asintóticas para una capa de anchura $d$ que procesa $T$ tokens: el trabajo de entrenamiento, la profundidad secuencial y el tamaño del estado que se conserva durante la generación autorregresiva.

<!--en:c098b47f-->
:Costo de una capa de anchura $d$ al procesar $T$ tokens, salvo factores constantes.

<!--en:ab2e7ff7-->
| Capa | Trabajo de entrenamiento | Pasos secuenciales | Memoria durante la generación |

<!--en:6c6b5287-->
| GRU, paso a paso | $T d^2$ | $T$ | $d$ |

<!--en:bdf03237-->
| minGRU, barrido por duplicación | $T d^2 + T d \log_2 T$ | $\log_2 T$ | $d$ |

<!--en:9229226f-->
| minGRU, barrido de trabajo óptimo | $T d^2 + T d$ | $2 \log_2 T$ | $d$ |

<!--en:884ea703-->
| Atención causal | $T d^2 + T^2 d$ | unos pocos productos matriciales | $2 T d$ |

<!--en:65d996a9-->
Tanto `GRU` como `minGRU` requieren $O(Td^2)$ operaciones para las proyecciones y mantienen un vector de estado de tamaño $O(d)$ durante la decodificación. Con `minGRU`, la profundidad secuencial del entrenamiento pasa de $T$ pasos de producto matriz-vector a $O(\log_2 T)$ rondas de barrido con operaciones elemento a elemento. Durante el entrenamiento, la atención causal tiene una profundidad secuencial de $O(1)$, pero el trabajo de calcular las puntuaciones de atención y combinar los valores crece como $O(T^2 d)$. Este costo alcanza el de las proyecciones ($8Td^2$ operaciones de punto flotante) alrededor de $T \approx 4d$. Durante la inferencia, el tamaño de la caché KV crece linealmente como $2Td$.

<!--en:709e074b-->
### Costo medido

<!--en:388695b3-->
Para ver dónde se cruzan estas leyes de escalado en hardware real, medimos el tiempo conjunto de una pasada hacia adelante y una pasada hacia atrás en float16 con una anchura de $d = 256$. Mantenemos fijo el número total de tokens por lote (en inglés, batch) en $B \times T = 65{,}536$ y variamos la longitud de secuencia $T$ de $512$ a $16{,}384$. Con un número total de tokens fijo, la curva de tiempo será horizontal para cualquier capa cuyo costo por secuencia sea estrictamente lineal en $T$. En cambio, si predominan los $O(T)$ pasos secuenciales o el trabajo de $O(T^2)$ en operaciones por pares, el tiempo de ejecución se duplicará cada vez que se duplique $T$.

<!--en:83efca2c-->
Ejecutamos `time_call` para las longitudes de secuencia $T \in \{512, 1024, 2048, 4096, 8192, 16384\}$ y comparamos el tiempo transcurrido de `GRU`, `minGRU` y `attention` en una gráfica con ambos ejes en escala logarítmica:

<!--en:3024f70d-->
Las curvas de escalado medidas concuerdan con las predicciones de la :numref:`tab_linear-recurrence-cost`:

<!--en:d00847cc-->
- **`GRU`:** Es la capa más lenta en todas las longitudes. Su tiempo de ejecución aumenta por un factor superior a $15\times$ al pasar de $T = 512$ a $16{,}384$ porque sus $T$ pasos secuenciales no se pueden paralelizar a lo largo del eje temporal.

<!--en:a2601424-->
- **`minGRU`:** El tiempo de ejecución se mantiene casi constante incluso al multiplicar por 32 la longitud de secuencia.

<!--en:9779167c-->
- **`attention`:** La curva es casi horizontal hasta $T \approx 2{,}048$, tramo en el que predominan el costo de las proyecciones, de orden $O(Td^2)$, y el tráfico de memoria. A partir de ahí, el factor de aumento del tiempo por cada duplicación de la longitud se acerca a $2\times$ a medida que pasa a dominar el término de atención de orden $O(T^2 d)$.

<!--en:76e47856-->
El tiempo del barrido por duplicación de `minGRU` aumenta menos del $50\%$. Para secuencias cortas, `attention` tarda menos que el barrido. Las curvas se cruzan cerca de $T = 4{,}096$. El tiempo de la atención es aproximadamente $2.5\times$ el del barrido para $T = 16{,}384$.

<!--en:96784ed1-->
El barrido de trabajo óptimo de `minGRU` tarda prácticamente lo mismo en todas las longitudes y siempre es más rápido que `attention`. La atención tarda aproximadamente $14\times$ lo que tarda el barrido cuando $T = 16{,}384$.

<!--en:cff0613c-->
A `minGRU` aún le falta un método estructurado para inicializar y controlar memorias con varias escalas temporales. En la :numref:`sec_ssm` abordamos esta cuestión con modelos de espacio de estados en tiempo continuo.

<!--en:30ac03ff-->
## Resumen

<!--en:2cde00c0-->
Al eliminar la dependencia del estado anterior $\mathbf{h}_{t-1}$ en el cálculo de las puertas y del estado candidato de una capa recurrente, obtenemos una recurrencia afín $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$. Sus pasos se componen de forma asociativa mediante la operación $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$. Durante el entrenamiento, un barrido asociativo calcula los $T$ estados en $O(\log_2 T)$ rondas paralelas. Durante la decodificación, las actualizaciones siguen siendo secuenciales y el tamaño del estado es $O(1)$ respecto a la longitud de la secuencia. Al aplicar esta simplificación a la GRU, obtenemos `MinGRU`. En WikiText-103, en la tarea de modelado del lenguaje byte a byte, su pérdida iguala la de una RNN simple de igual número de parámetros y supera en unos $0.03$ nats por byte la de una GRU completa. El tiempo de entrenamiento por token se mantiene casi constante para secuencias de hasta $16{,}384$ tokens. Con contextos largos, el modelo se entrena más de un orden de magnitud más rápido que una GRU secuencial y varias veces más rápido que un modelo con atención cuadrática.

<!--en:2294243a-->
## Ejercicios

<!--en:c6872e78-->
1. **Clausura bajo composición.** Un barrido paralelo requiere algo más que asociatividad. Para que cada combinación tenga el mismo costo, la composición de cualquier serie de pasos consecutivos debe poder representarse con tantos números como un solo paso.
    1. Generalice la :eqref:`eq_scan_combine` a la recurrencia $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$ con matrices densas $\mathbf{A}_t \in \mathbb{R}^{d \times d}$. Mantenga los factores de cada producto en el orden correcto. Cuente las operaciones de multiplicación y suma que requiere una combinación y las que requiere un paso secuencial. Compare el trabajo total del barrido por duplicación, unas $T \log_2 T$ combinaciones, con el del bucle para $T = 4096$ y $d = 64$. ¿Qué sugiere la comparación sobre las matrices de transición densas?
    1. Para el paso escalar $h \mapsto \tanh(w_t h + c_t)$, demuestre que la composición de dos pasos con $w_1, w_2 \neq 0$ no tiene la forma $h \mapsto \tanh(w h + c)$ para ningún par de valores de $w$ y $c$. ¿Qué tendría que almacenar un barrido para representar la composición de $k$ pasos?

<!--en:2ffdb390-->
1. [code] **Cálculo directo.** Con factores de decaimiento escalares, podemos evaluar la suma desarrollada de la :eqref:`eq_lr-unrolled-gated` sin un barrido, a partir de los productos acumulados $P_t = a_1 a_2 \cdots a_t$ y una suma acumulada.
    1. Demuestre que $h_t = P_t \sum_{s=1}^{t} b_s / P_s$. Implemente la fórmula con las funciones de biblioteca `cumprod` y `cumsum`. Compare el resultado con el de `linear_scan` en punto flotante de 32 bits con factores de decaimiento muestreados cerca de 0.9. ¿A partir de qué longitud falla el cálculo directo? ¿Por qué sigue funcionando el barrido a esa longitud?
    1. :citet:`Feng.Tung.Ahmed.ea.2024` corrigen la fórmula con los logaritmos de los factores de decaimiento y de las escrituras. Sustituyen la suma por una operación log-sum-exp acumulada. Implemente la corrección. ¿Qué condición deben cumplir los signos de las escrituras y cómo consiguen los autores que se cumpla?

<!--en:98fa5295-->
1. [code] **No linealidad del estado candidato.** `MinGRU` conserva la función $\tanh$ al calcular el estado candidato $\tilde{\mathbf{h}}_t$, mientras que :citet:`Feng.Tung.Ahmed.ea.2024` usan un estado candidato lineal.
    1. A partir de $\mathbf{h}_0 = \mathbf{0}$, exprese cada coordenada de $\mathbf{h}_t$ como una suma ponderada de las coordenadas correspondientes de los estados candidatos $\tilde{\mathbf{h}}_1, \ldots, \tilde{\mathbf{h}}_t$. Demuestre que los pesos son no negativos y que suman a lo sumo uno. Deduzca una cota para $|\mathbf{h}_t|$ válida para cualquier longitud, tanto con la función $\tanh$ como sin ella.
    1. Elimine la función $\tanh$ y entrene dos veces el modelo de lenguaje de esta sección con `d2l.train_text`. Compare la pérdida de validación con la de las dos ejecuciones de `MinGRU`. ¿Es la diferencia mayor que la variación entre ejecuciones? Relacione lo observado con la cota que dedujo.

<!--en:8351519d-->
1. [code] **Paso del estado entre segmentos.** `linear_scan` admite un estado inicial, lo que permite procesar una secuencia larga por segmentos.
    1. Divida una secuencia de longitud $T$ en segmentos de longitud $\tau$. Ejecute el barrido en cada segmento a partir del estado final del segmento anterior. Compruebe que, al concatenar los estados, obtiene los mismos que con una sola llamada para toda la secuencia.
    1. Ahora detenga, en cada límite entre segmentos, la propagación de los gradientes a través del estado que se pasa al segmento siguiente. Los estados no cambian. ¿Qué contribuciones al gradiente de la pérdida en el paso $t$ desaparecen? ¿Qué dependencias puede seguir aprovechando el modelo entrenado al generar texto? Compare este procedimiento con la retropropagación truncada a través del tiempo (:numref:`sec_bptt`).

<!--en:23b396e6-->
1. [code] **Barridos de trabajo óptimo.** ● Un esquema recursivo requiere menos trabajo que el esquema de duplicación del stride. Combine los elementos adyacentes por pares para reducir a la mitad la longitud de la secuencia. Aplique el barrido de forma recursiva a la secuencia resultante para obtener los prefijos de longitud par. Después, obtenga cada prefijo restante con una combinación más.
    1. Para $T = 2^k$, cuente las combinaciones y las rondas de combinaciones de cada esquema. Compare ambos recuentos con los $T - 1$ pasos de combinación del bucle para $T = 16384$.
    1. Implemente ambos esquemas mediante rebanadas, compruebe sus resultados con `sequential_scan` y mida sus tiempos para las longitudes empleadas en la :numref:`subsec_linear-recurrence-cost`. ¿Coincide la razón entre los tiempos con la razón entre los recuentos de combinaciones? Explique por qué podrían diferir para secuencias cortas.

<!--en:7b3a7b51-->
[Discusiones](https://d2l.discourse.group/t/36885)

<!--en:7ec304cd-->
Recurrencias lineales y barridos asociativos paralelos<br>**transiciones de estado afines · GRU mínima (minGRU) · barridos asociativos de prefijos · complejidad frente a la atención**

<!--en:1a0384ee-->
::: {.slide title="La recurrencia no lineal como cuello de botella para el paralelismo en GPU"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:b0232b52-->
- **Cuello de botella secuencial:** Para procesar $T = 4{,}096$ tokens, una GRU no lineal ejecuta $4{,}096$ pasos en serie porque el paso $t$ debe esperar a conocer $\mathbf{h}_{t-1}$ para evaluar $\tanh(\cdot)$.

<!--en:807e44a0-->
- **La clave de la linealización:** Al eliminar $\mathbf{h}_{t-1}$ de las entradas de las puertas y del estado candidato, la transición se vuelve afín ($\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$).

<!--en:9055e57b-->
- **Profundidad logarítmica:** Las transiciones afines se componen de forma asociativa en $\log_2 4{,}096 = 12$ rondas paralelas.

<!--en:81c26246-->
::: {.slide title="La recurrencia lineal escalar como suma móvil con ponderación exponencial"}

<!--en:1fc1aaf9-->
[Fundamentos de las recurrencias lineales]{.kicker}

<!--en:c805daee-->
- **Respuesta al impulso:** La contribución de un impulso unitario en $s=1$ decrece geométricamente como $a^{t-1}$, con una semivida de $\tau_{1/2} = \ln 2 / \ln(1/a)$.

<!--en:37c7dca9-->
- **Simetría entre las dos pasadas:** La sensibilidad en la pasada hacia atrás, $\partial h_t / \partial x_s = a^{t-s}$, coincide exactamente con el peso de retención en la pasada hacia adelante.

<!--en:da9ffc0e-->
::: {.slide title="Recurrencias vectoriales afines dependientes de la entrada"}

<!--en:ea2761b6-->
[Factores de decaimiento variables en el tiempo]{.kicker}

<!--en:1c2fa51f-->
- **Cálculo previo en paralelo:** Como $\mathbf{a}_t, \mathbf{b}_t$ dependen solo de $\mathbf{x}_t$, las proyecciones que intervienen en el cálculo de las puertas y las escrituras de los $T$ pasos pueden agruparse en una sola operación GEMM por lotes.

<!--en:0ad40049-->
- **Control selectivo de la memoria:** Los tokens relevantes fijan $a_{t,i} \approx 0$ para escribir información nueva. Los tokens de relleno fijan $a_{t,i} \approx 1$ para conservar la memoria con un decaimiento casi nulo.

<!--en:c6648962-->
::: {.slide title="Deducción de la GRU mínima (minGRU) a partir de la GRU estándar"}

<!--en:aa03a86b-->
[Arquitectura de la minGRU]{.kicker}

<!--en:3e07d0a3-->
- **Eliminación de dependencias recurrentes:** Se eliminan de la GRU estándar los términos $\mathbf{W}_{\textrm{hz}}\mathbf{h}_{t-1}$, $\mathbf{W}_{\textrm{hr}}\mathbf{h}_{t-1}$ y $\mathbf{W}_{\textrm{hh}}(\mathbf{r}_t \odot \mathbf{h}_{t-1})$ (Feng et al., 2024).

<!--en:6d936477-->
- **Arquitectura compacta y apta para el barrido:** El número de pesos de las matrices se divide por $3\times$ ($6d^2 \to 2d^2$). La actualización se ajusta directamente a la forma $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$.

<!--en:e46e2bbc-->
::: {.slide title="Qué pierde una sola capa lineal y qué se recupera con la profundidad"}

<!--en:141be7ae-->
[Compromiso entre paralelismo y capacidad expresiva]{.kicker}

<!--en:049372e0-->
- **Limitación de una sola capa:** Como la puerta $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$ no tiene acceso a $\mathbf{h}_{t-1}$, una `minGRU` de una sola capa no puede detectar si una posición de memoria ya está ocupada y sobrescribe su contenido al recibir los dígitos siguientes.

<!--en:db3a8eda-->
- **Cada capa añade una ronda de decisiones que dependen del estado:** Al apilar 2 bloques, el estado de la capa 1, $\mathbf{h}_t^{(1)}$, resume la historia de la secuencia. Así, la puerta de la capa 2, $\mathbf{z}_t^{(2)}$, puede bloquear la escritura en esa posición sin perder el barrido paralelo durante el entrenamiento.

<!--en:090aa603-->
::: {.slide title="Composición asociativa de transiciones de estado afines"}

<!--en:a33813a5-->
[Álgebra de los barridos paralelos]{.kicker}

<!--en:0cdb1536-->
- **Clausura bajo composición:** La composición de dos pasos afines $f_2(f_1(\mathbf{h}))$ se representa con un solo par de coeficientes afines $(\mathbf{A}, \mathbf{B})$ de anchura $d$ y requiere $O(d)$ operaciones elemento a elemento.

<!--en:802bff53-->
- **Composición asociativa, pero no conmutativa:** Los pasos se pueden agrupar de cualquier manera sin alterar su orden. Así se pueden calcular en paralelo las reducciones en árbol a lo largo del eje temporal.

<!--en:62fe75bb-->
::: {.slide title="Barrido paralelo por duplicación de Hillis y Steele"}

<!--en:20cd62bf-->
[Barrido paralelo de prefijos]{.kicker}

<!--en:bfe69a5b-->
- **Duplicación del stride (Hillis y Steele, 1986):** En la ronda $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$, cada posición $t > 2^r$ se combina con la posición $t - 2^r$ en paralelo:
  $$\text{stride } s = 1 \to 2 \to 4 \to \cdots \to 2^{\lceil\log_2 T\rceil - 1}$$

<!--en:d4230553-->
- **Barrido por duplicación frente a barrido en árbol de trabajo óptimo:** El algoritmo de Hillis y Steele requiere $O(T \log_2 T)$ combinaciones en $\lceil \log_2 T \rceil$ rondas. El barrido ascendente y descendente de Blelloch (Blelloch, 1990) requiere $\sim 2T$ combinaciones en $2\lceil \log_2 T \rceil$ rondas.

<!--en:5f503ad5-->
::: {.slide title="Implementación de associative_scan y linear_scan" only="pytorch"}

<!--en:48bd9be4-->
[Estructura del código del barrido]{.kicker}

<!--en:6c06d3df-->
`associative_scan` extrae las rebanadas `earlier = x[:, :-s]` y `later = x[:, s:]` con un stride que se duplica en cada ronda ($s = 1, 2, 4, \ldots$):

<!--en:4dcbf897-->
- **Estado inicial (`h0`):** `linear_scan(a, b, h0)` incorpora el estado inicial $\mathbf{h}_0$, si es distinto de cero, a la escritura del primer paso ($\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$) antes de iniciar el barrido de prefijos. Así se puede pasar el estado de un segmento al siguiente.

<!--en:858f2de0-->
::: {.slide title="Implementación de linear_scan con jax.lax.associative_scan" only="jax"}

<!--en:48bd9be4-2-->
[Estructura del código del barrido]{.kicker}

<!--en:9f7af8cc-->
`linear_scan` pasa la función de composición afín `combine` a `jax.lax.associative_scan`, que implementa el barrido de trabajo óptimo de XLA:

<!--en:4dcbf897-2-->
- **Estado inicial (`h0`):** `linear_scan(a, b, h0)` incorpora el estado inicial $\mathbf{h}_0$, si es distinto de cero, a la escritura del primer paso ($\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$) antes de iniciar el barrido de prefijos. Así se puede pasar el estado de un segmento al siguiente.

<!--en:cb638701-->
::: {.slide title="Verificación del barrido paralelo mediante un bucle secuencial"}

<!--en:eb538359-->
[Implementación del barrido]{.kicker}

<!--en:c7a6206d-->
`linear_scan(a, b, h0)` incorpora el estado inicial opcional $\mathbf{h}_0$ a la primera escritura ($\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$) y ejecuta el barrido asociativo de prefijos a lo largo del eje temporal:

<!--en:acd7ca6f-->
Incluso con una longitud que no es potencia de dos ($T = 100$), los resultados del barrido paralelo y del bucle secuencial coinciden salvo por el error de redondeo de `float32` ($\sim 10^{-7}$).

<!--en:4f904f63-->
::: {.slide title="Evaluación de minGRU en WikiText-103 byte a byte"}

<!--en:a94e4287-->
[Benchmark de modelado del lenguaje]{.kicker}

<!--en:794a17d9-->
En el benchmark con 4 bloques de `SeqLM` (ventanas de $128$ bytes y $1{,}000$ pasos de AdamW), se comparan `GRU` ($d = 256$), `minGRU` ($d = 256$) y la variante `minGRU, d=302`, con el mismo número de parámetros que la GRU ($3.81\text{M}$ parámetros):

<!--en:0b15c636-->
A igual anchura ($2.76\text{M}$ frente a $3.81\text{M}$ parámetros), la pérdida de `minGRU` supera la de `GRU` en $\sim 0.05$ nats por byte ($1.35$ frente a $1.30$). Al igualar el número de parámetros (`minGRU, d=302`), la diferencia se reduce a $\sim 0.03$ nats por byte y la pérdida queda por debajo de la del modelo de referencia con atención ($1.38$).

<!--en:a0640efe-->
::: {.slide title="Utilidad del estado recurrente: ablación al ponerlo a cero"}

<!--en:96625095-->
[Análisis del modelo entrenado]{.kicker}

<!--en:161af61f-->
¿Cuánto aporta a la calidad de las predicciones de `minGRU` el contexto que conserva $\mathbf{h}_{t-1}$ y cuánto aportan las características del token actual en el flujo residual? Para evaluar el modelo entrenado, se impone $\mathbf{h}_{t-1} = \mathbf{0}$ en cada paso (`StateReset`, de modo que $\mathbf{h}_t = \mathbf{b}_t$):

<!--en:6f59a5a9-->
- **La memoria recurrente reduce la pérdida en más de 1.1 nats por byte:** Al poner el estado a cero, la pérdida de validación sube de **$1.35$** a **$2.48$ nats por byte** y vuelve prácticamente al nivel del modelo empírico de referencia basado en bigramas de bytes ($2.45$ nats por byte).

<!--en:5a21db35-->
::: {.slide title="Efecto del entrenamiento en la distribución de las semividas de las puertas"}

<!--en:600183bc-->
[Escalas temporales de las puertas]{.kicker}

<!--en:7744a306-->
Se examinan las puertas de actualización $\mathbf{z}_t \in (0, 1)^d$ del primer bloque de `minGRU` con un lote de validación antes y después de $1{,}000$ pasos de entrenamiento:

<!--en:52dd5563-->
- **Aparición de memorias a escala de palabra:** En la inicialización ($\mathbf{b}_\textrm{z} = \mathbf{0}$), solo entre el $1\%$ y el $2\%$ de las puertas superan el umbral de $0.9$ (semivida $\ge 7$ bytes). Tras el entrenamiento, la proporción es más de diez veces la inicial y alcanza el $\sim 18\%$.

<!--en:e22d508e-->
- **Por qué casi ninguna puerta supera $0.99$ (semivida de $69$ bytes):** En ventanas de 128 bytes, el contexto local de palabras y frases domina la pérdida. La inicialización con sesgos a cero deja los valores de las puertas lejos del intervalo de $0.99$ a $0.999$. Los modelos de espacio de estados de §{sec_ssm} abordan esta limitación mediante la inicialización con múltiples escalas temporales.

<!--en:2eadb055-->
::: {.slide title="Comparación de la complejidad asintótica de la GRU, el barrido y la atención"}

<!--en:5c137d8c-->
[Trabajo, profundidad y memoria]{.kicker}

<!--en:dbe2df99-->
- **`GRU` secuencial:** Se ejecutan $\Theta(T d^2)$ operaciones de punto flotante en $\Theta(T)$ pasos secuenciales. Durante la generación se mantiene un estado de tamaño $\Theta(d)$.

<!--en:3a2801f0-->
- **Barrido paralelo de `minGRU`:** Las proyecciones requieren $\Theta(T d^2)$ operaciones de punto flotante. La profundidad del cálculo es $\Theta(\log_2 T)$ y durante la inferencia se mantiene un estado de tamaño $\Theta(d)$.

<!--en:3e5f4fff-->
- **Punto de cruce en la atención causal:** El costo de calcular las puntuaciones de atención entre pares de posiciones ($2T^2 d$) supera el de las proyecciones ($8Td^2$) cuando $\mathbf{T > 4d}$.

<!--en:587b593e-->
::: {.slide title="Tiempo transcurrido según la longitud de secuencia, hasta 16 384 tokens"}

<!--en:0240f3fd-->
[Benchmark de hardware]{.kicker}

<!--en:22e1273b-->
Tiempo total (ms) de las pasadas hacia adelante y hacia atrás en `float16`, con anchura $d = 256$ y un número fijo de tokens por lote ($B \times T = 65{,}536$), al variar $T$ de $512$ a $16{,}384$:

<!--en:65e987c8-->
::: {.slide title="Tráfico de memoria del barrido por duplicación frente a la atención cuadrática" only="pytorch"}

<!--en:430cb597-->
[Análisis del escalado en PyTorch]{.kicker}

<!--en:01a6b062-->
Con un total fijo de $B \times T = 65{,}536$ tokens por lote, una capa ideal cuyo tiempo por secuencia crece linealmente tiene una curva de tiempo completamente horizontal:

<!--en:437c2a0c-->
- **`GRU` secuencial (profundidad $O(T)$):** Es la más lenta en todas las longitudes. Su tiempo aumenta por un factor $>15\times$ al pasar de $T = 512$ a $16{,}384$. Duplicar $T$ duplica el número de ejecuciones de kernels encadenadas y reduce a la mitad el número de secuencias procesadas en paralelo en el lote, $B$.

<!--en:b207bae8-->
- **`minGRU` compilada (barrido por duplicación):** Hace $\lceil \log_2 T \rceil$ pasadas por la memoria (de $9$ rondas con $T = 512$ a $14$ con $T = 16{,}384$). El tiempo aumenta menos del $50\%$ ante un aumento de $32\times$ en la longitud de secuencia.

<!--en:8820fb37-->
- **`attention` causal (trabajo $O(T^2 d)$):** El tiempo se mantiene estable hasta $T = 2{,}048$, mientras predominan las proyecciones y los costos adicionales fijos. La curva cruza la del barrido por duplicación cerca de $T = 4{,}096$. A partir de ahí, el factor de aumento se acerca a $2\times$ cada vez que se duplica la longitud. El tiempo supera al de `minGRU` por un factor de **$2.5\times$ con $T = 16{,}384$**.

<!--en:aa6883e8-->
::: {.slide title="Barrido de trabajo óptimo de XLA frente a la atención fusionada de cuDNN" only="jax"}

<!--en:bb24bb81-->
[Análisis del escalado en JAX]{.kicker}

<!--en:01a6b062-2-->
Con un total fijo de $B \times T = 65{,}536$ tokens por lote, una capa ideal cuyo tiempo por secuencia crece linealmente tiene una curva de tiempo completamente horizontal:

<!--en:054a52bf-->
- **`GRU` secuencial (profundidad $O(T)$):** Es la más lenta en todas las longitudes. Su tiempo aumenta por un factor $>15\times$ al pasar de $T = 512$ a $16{,}384$ porque duplicar $T$ duplica el número de pasos secuenciales del barrido y reduce a la mitad el tamaño del lote $B$.

<!--en:4fa8a54c-->
- **`minGRU` con barrido de trabajo óptimo (`jax.lax.associative_scan`):** Requiere $\sim 2T$ combinaciones elemento a elemento para cualquier $T$. El tiempo **se mantiene constante ($\sim 1.2\text{ ms}$) en todo el intervalo, que abarca un aumento de $32\times$ en la longitud de secuencia**. El barrido es más rápido que la atención en todas las longitudes.

<!--en:facb1f20-->
- **`FusedAttention` de cuDNN (trabajo $O(T^2 d)$):** El tiempo se mantiene estable hasta $T = 2{,}048$. Después, el factor de aumento se acerca a $2\times$ cada vez que se duplica la longitud, al predominar el costo cuadrático de la mezcla por pares. El tiempo supera al de `minGRU` por un factor de **aproximadamente $14\times$ con $T = 16{,}384$**.

<!--en:54e3744e-->
::: {.slide title="Repaso de conceptos: profundidad del barrido, clausura bajo composición y punto de cruce"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:bac06233-->
Responder estas tres preguntas sobre recurrencias lineales y barridos paralelos:

<!--en:403d9a05-->
1. Para una secuencia de longitud $T = 16{,}384$, ¿cuántas rondas paralelas necesita el barrido por duplicación de Hillis y Steele y cuántos pasos de combinación necesita el barrido secuencial? ¿Cuál es el resultado de la combinación $(0.5, 1) \bullet (0.5, 2)$?

<!--en:dfa67805-->
2. ¿Por qué resulta prohibitivo el costo de aplicar un barrido a la transición $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$ con una matriz densa ($\mathbf{A}_t \in \mathbb{R}^{d \times d}$) cuando $d = 256$, aunque la composición de las transiciones sea asociativa?

<!--en:5918dffe-->
3. En el benchmark con un número fijo de tokens por lote ($B \times T = 65{,}536$, $d = 256$), ¿por qué se duplica el tiempo de ejecución de `GRU` cada vez que se duplica $T$, aunque el número total de operaciones de punto flotante $B T d^2$ sea constante?

<!--en:557b98b6-->
**Respuestas:**

<!--en:efc0d2c6-->
1. $\log_2 16{,}384 = \mathbf{14\text{ rounds}}$ (frente a $16{,}383$ pasos secuenciales de combinación). La combinación da $(0.5, 1) \bullet (0.5, 2) = (0.5 \times 0.5,\; 0.5 \times 1 + 2) = \mathbf{(0.25, 2.5)}$.

<!--en:42982fcb-->
2. Para componer dos transiciones densas se necesita el producto de matrices $\mathbf{A}_2 \mathbf{A}_1$, que requiere $O(d^3)$ operaciones de punto flotante frente a $O(d)$ multiplicaciones elemento a elemento ($d^2 = 65{,}536\times$ más trabajo por combinación).

<!--en:86ea1fb2-->
3. Cada paso de la `GRU` debe esperar a que esté disponible $\mathbf{h}_{t-1}$ y tiene una latencia fija por la ejecución del kernel y la sincronización. Por eso, al duplicar $T$ se duplica la latencia de la ruta crítica secuencial.

<!--en:a87e6336-->
::: {.slide title="Resumen: recurrencias lineales y barridos asociativos"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:635ac7f1-->
| Mecanismo o modelo | Definición matemática | Propiedad clave de escalado y modelado |

<!--en:6918e6c9-->
| **Recurrencia vectorial afín** | $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ | Al desenrollarla se obtiene $\sum_{s \le t} (\prod_{r=s+1}^t \mathbf{a}_r) \odot \mathbf{b}_s$. El peso de retención en la pasada hacia adelante y el gradiente decaen al mismo ritmo |

<!--en:4c1e8020-->
| **GRU mínima (`MinGRU`)** | $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$, $\mathbf{b}_t = (1-\mathbf{z}_t)\odot\tilde{\mathbf{h}}_t$ | Elimina la dependencia de $\mathbf{h}_{t-1}$ en el cálculo de las puertas y del estado candidato ($2d^2$ parámetros). A igual número de parámetros, su pérdida supera la de la GRU en $0.03$ nats por byte |

<!--en:36fa3d1f-->
| **Combinación asociativa ($\bullet$)** | $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$ | Representación de cualquier segmento de pasos mediante un solo par de vectores de anchura $d$, con $O(d)$ operaciones por combinación |

<!--en:031dfb5f-->
| **Barrido por duplicación frente a barrido en árbol** | $\lceil \log_2 T \rceil$ frente a $2\lceil \log_2 T \rceil$ rondas paralelas | $O(T \log T)$ frente a $O(T)$ combinaciones. El tiempo transcurrido del barrido en árbol se mantiene constante hasta $T = 16{,}384$ |

<!--en:d24f1f6b-->
| **Punto de cruce en la atención** | $8Td^2$ operaciones para las proyecciones frente a $2T^2 d$ para las puntuaciones de atención | El término cuadrático del costo de la atención predomina cuando $T \gtrsim 4d$. El costo de ese término por token crece linealmente con $T$ |
