<!--en:6a1d8dc7-->
# Redes recurrentes con puertas

<!--en:9be19792-->
La red recurrente simple de la :numref:`sec_rnn-scratch` genera palabras y signos de puntuación reconocibles, pero pierde la coherencia gramatical al cabo de unas pocas palabras. Pensemos en cómo predecir el verbo que sigue a *«las llaves del armario del pasillo»*. Para elegir *«son»* en vez de *«es»*, hay que recordar que *«llaves»*, 30 caracteres atrás, está en plural. En cada paso, una red neuronal recurrente simple (en inglés, recurrent neural network, RNN) sobrescribe todo su estado con la misma matriz recurrente y la misma no linealidad $\tanh$. Por eso, tanto la señal que se propaga hacia adelante como el gradiente que se propaga hacia atrás se atenúan con rapidez en unas decenas de pasos. ¿Cómo puede una red recurrente retener lo que ha leído durante cientos de pasos?

<!--en:627e119b-->
La solución que se propuso a finales de la década de 1990 consiste en dejar que la red decida, en cada unidad y en cada paso, qué fracción de su estado conservar. Para ello usa una *puerta* (en inglés, gate), un vector de valores en $(0, 1)$ que se calcula a partir de la entrada actual y del estado anterior. Si el valor de la puerta para una unidad se mantiene cerca de $1$, tanto el contenido almacenado como el gradiente que se propaga hacia atrás atraviesan ese paso casi sin cambios. A continuación construiremos las dos arquitecturas clásicas con puertas, la memoria larga a corto plazo (en inglés, long short-term memory, LSTM) y la unidad recurrente con puertas (en inglés, gated recurrent unit, GRU). Las evaluaremos en una tarea sintética de recuerdo diferido (en inglés, delayed recall) y en el benchmark de modelado del lenguaje byte a byte en WikiText-103 del :numref:`chap_transformers`. Las puertas resuelven el problema de la retención a largo plazo, pero su dependencia del estado anterior aún obliga a entrenar la red paso a paso. En la :numref:`sec_linear-recurrence` veremos cómo las recurrencias lineales eliminan ese cuello de botella.

<!--en:7ccd7d65-->
En todo este capítulo escribimos las ecuaciones para una sola secuencia con vectores columna, mientras que el código procesa minilotes (en inglés, minibatches) de secuencias con vectores fila.

<!--en:b19401fc-->
## Puertas

<!--en:609da68f-->
### Desvanecimiento del gradiente

<!--en:3c9e608e-->
En la :numref:`subsec_bptt_analysis` vimos cómo se propagan los gradientes en una RNN simple. Recordemos la recurrencia para el estado oculto (en inglés, hidden state) $\mathbf{h}_t \in \mathbb{R}^d$:

<!--en:eb3d6908-->
Una perturbación de $\mathbf{h}_{t-k}$ llega a $\mathbf{h}_t$ multiplicada por una cadena de $k$ matrices jacobianas, una por paso, de la forma $\mathbf{J}_s = \textrm{diag}(1 - \mathbf{h}_s^2)\,\mathbf{W}_\textrm{hh}$:

<!--en:4eb7b466-->
Para una sola unidad escalar, cada factor es $w(1 - h_s^2)$ y su valor absoluto es como máximo $|w|$. Cuando $|w| < 1$, el producto decrece al menos tan rápido como $|w|^k$. Con $w = 0.9$, queda como máximo cerca del $4\%$ de la perturbación inicial tras 30 pasos. Tras 100 pasos, la fracción restante es $\le 0.003\%$.

<!--en:71d5728c-->
Si el mayor valor singular de la matriz $\mathbf{W}_\textrm{hh}$ es menor que $1$, cada factor contrae todos los vectores y el producto tiende necesariamente a cero. Al cabo de muchos pasos, el factor exponencial que determina la escala de las potencias de la matriz es $\rho^k$, donde el *radio espectral* $\rho$ (el máximo de los valores absolutos de los valores propios) satisface $\rho \le \|\mathbf{W}_\textrm{hh}\|_2$. Si $\rho \approx 1$ y el estado se mantiene lo bastante pequeño para que $\tanh$ sea casi lineal, las componentes en las direcciones de los vectores propios dominantes pueden persistir durante muchos pasos. Más adelante observaremos este régimen límite en los experimentos. Lejos de $\rho \approx 1$, los gradientes pueden explotar o desvanecerse. El recorte de gradientes (en inglés, gradient clipping) puede limitar la explosión del gradiente, pero ningún cambio de escala posterior puede revertir su desvanecimiento.

<!--en:f1168068-->
### Una memoria aditiva

<!--en:a28f9280-->
La recurrencia más sencilla con matriz jacobiana igual a la identidad se reduce a una suma acumulada, $c_t = c_{t-1} + x_t$. En este caso escalar, $\partial c_t / \partial c_{t-k} = 1$ para cualquier retardo $k$. Sin embargo, una suma sin ponderar nunca olvida. Todas las entradas anteriores permanecen superpuestas con el mismo peso y la varianza del estado crece con la longitud de la secuencia.

<!--en:e095d906-->
### Decaimiento aprendido mediante puertas

<!--en:a7a5ccc1-->
Para retener las entradas relevantes y descartar las irrelevantes, dejamos que la red elija en cada paso una fracción de retención $f_t \in (0, 1)$ y una fracción de entrada $i_t \in (0, 1)$ que multiplica el nuevo contenido candidato $\tilde{c}_t$:

<!--en:d2da23ff-->
En el camino directo de la memoria, la derivada a $k$ pasos es el producto de las fracciones de retención, $\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s$. Si la fracción de retención $f$ es constante, un valor almacenado decae como $f^k$ y tiene una *semivida* (en inglés, half-life) de $\ln 2 / \ln(1/f)$ pasos. Esto equivale aproximadamente a 7 pasos con $f = 0.9$, 69 con $f = 0.99$ y 693 con $f = 0.999$. En el límite $f_t \to 1$ se conservan indefinidamente el valor y su gradiente. En el límite $f_t \to 0$ se borra el contenido anterior de la celda en un solo paso.

<!--en:54b03ac8-->
En una capa de anchura $d$, la memoria pasa a ser un vector $\mathbf{c}_t \in \mathbb{R}^d$ acompañado de un estado oculto $\mathbf{h}_t \in \mathbb{R}^d$ que sirve de salida. Cada *puerta* calcula un vector en $(0, 1)^d$ mediante una capa sigmoide que recibe la entrada actual $\mathbf{x}_t$ y la salida anterior $\mathbf{h}_{t-1}$:

<!--en:06da2577-->
En cada paso, una RNN simple multiplica todo el estado por una matriz densa $\mathbf{W}_\textrm{hh}$ y aplica $\tanh$. En la memoria con puertas, cada coordenada del estado anterior se multiplica por su propio factor aprendido $f_{t,j} \in (0, 1)$. Como $f_{t,j} \le 1$, los gradientes que se propagan por el camino directo de la memoria no pueden explotar. Mantener $f_{t,j}$ cerca de $1$ permite que esos gradientes persistan durante muchos pasos.

<!--en:dba65260-->
Quedan dos detalles prácticos. Primero, mientras $f_t \approx 1$, las escrituras repetidas pueden hacer que el valor almacenado $c_t$ siga creciendo. Por eso, la LSTM aplica $\tanh$ al leer $\mathbf{c}_t$ para obtener $\mathbf{h}_t$. Segundo, si inicializamos los sesgos en cero, los valores iniciales de las puertas sigmoides se sitúan cerca de $\sigma(0) = 1/2$, lo que corresponde a una semivida de un solo paso. Así, una red con puertas puede retener información durante muchos pasos, aunque con sesgos iniciales nulos parte de una semivida corta.

<!--en:0deed749-->
## Memoria larga a corto plazo

<!--en:bb7e7fd6-->
### La celda de memoria

<!--en:ad235184-->
La *memoria larga a corto plazo* (LSTM) de :citet:`Hochreiter.Schmidhuber.1997`, con la puerta de olvido (en inglés, forget gate) de :citet:`Gers.Schmidhuber.Cummins.2000`, utiliza la :eqref:`eq_lstm-gated-sum` como base de una capa recurrente. La capa mantiene dos vectores de anchura $d$. El primero es una *celda de memoria* interna (en inglés, memory cell) $\mathbf{c}_t$ que se actualiza solo mediante multiplicaciones por los valores de las puertas y sumas, elemento a elemento. El segundo es un *estado oculto* $\mathbf{h}_t$ que sirve de salida a las capas posteriores y a las puertas del paso siguiente. Para obtenerlo, se acota $\mathbf{c}_t$ con la tangente hiperbólica y se modula el resultado con la puerta de salida.

<!--en:f0a5121d-->
Tres puertas sigmoides controlan el acceso a la celda: la *puerta de entrada* (en inglés, input gate) $\mathbf{i}_t$, la *puerta de olvido* $\mathbf{f}_t$ y la *puerta de salida* (en inglés, output gate) $\mathbf{o}_t$:

<!--en:999ac456-->
Una cuarta proyección con activación $\tanh$ calcula el valor candidato del *nodo de entrada* (en inglés, input node) $\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc} \mathbf{x}_t + \mathbf{W}_\textrm{hc} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{c})$. A continuación, la celda y el estado oculto se actualizan mediante multiplicaciones elemento a elemento ($\odot$):

<!--en:3702a3c0-->
Al separar $\mathbf{c}_t$ de $\mathbf{h}_t$, una unidad puede conservar información sin mostrarla hasta que se necesite. Por ejemplo, si $c_{t-1} = 0.8$ con $f_t = 0.95$, $i_t = 0.1$, $\tilde{c}_t = -0.5$ y $o_t = 0.2$, el valor de la celda pasa a $c_t = 0.71$ y la salida queda en $h_t = 0.2\tanh(0.71) = 0.12$ (véase la :numref:`fig_lstm_cell`).

<!--en:625da204-->
![La celda de memoria de la LSTM. La salida anterior $\mathbf{h}_{t-1}$ y la entrada $\mathbf{x}_t$ alimentan cuatro capas: tres puertas sigmoides y un nodo de entrada con activación $\tanh$. Para actualizar la celda $\mathbf{c}_t$, se multiplica su valor anterior por la puerta de olvido y se suma el nuevo contenido que deja pasar la puerta de entrada. La puerta de salida controla qué parte del contenido ve el resto de la red.](../img/mdl-modernrnn-lstm-cell.svg)

<!--en:4d172920-->
Si consideramos fijos los valores de las puertas, la matriz jacobiana del camino directo entre pasos de la celda $\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1}$ es $\textrm{diag}(\mathbf{f}_t)$ (camino superior de la :numref:`fig_lstm_cell`). La derivada total incluye también términos indirectos a través de $\mathbf{h}_{t-1}$ y de las puertas. Mientras los componentes de $\mathbf{f}_t$ se mantengan cerca de $1$, el gradiente se propaga por el camino directo de la celda sin apenas atenuarse en cada paso.

<!--en:869d223f-->
### Implementación

<!--en:4ca59599-->
Como $\mathbf{i}_t$, $\mathbf{f}_t$, $\tilde{\mathbf{c}}_t$ y $\mathbf{o}_t$ reciben las mismas entradas $(\mathbf{x}_t, \mathbf{h}_{t-1})$, apilamos sus pesos en dos matrices, $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ y $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$. En cada paso calculamos un producto matricial para cada una de esas dos entradas, sumamos ambos productos y el sesgo, y dividimos el resultado en cuatro partes.

<!--en:a75d2644-->
Para comprobar que `LSTMScratch` calcula exactamente la misma recurrencia que la capa LSTM del framework, copiamos los pesos de la biblioteca en nuestra clase y comparamos las salidas de ambas implementaciones para un mismo lote aleatorio (en inglés, batch).

<!--en:3ac15281-->
La biblioteca proporciona la capa fusionada `nn.LSTM`.

<!--en:3797f97c-->
La biblioteca proporciona la capa `nnx.LSTMCell`.

<!--en:43ceb982-->
Las salidas coinciden salvo por el error de redondeo de float32 ($\sim 10^{-7}$). Por eso, en adelante usaremos las capas fusionadas de la biblioteca, que son más rápidas.

<!--en:dbaace24-->
## Unidades recurrentes con puertas

<!--en:a636cbdc-->
¿Hacen falta dos vectores de estado y tres puertas en una capa con puertas? La *unidad recurrente con puertas* (GRU) de :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` reúne el estado de la celda y el estado oculto en un único vector $\mathbf{h}_t$. Solo dos puertas controlan este vector: una *puerta de reinicio* (en inglés, reset gate) $\mathbf{r}_t$ y una *puerta de actualización* (en inglés, update gate) $\mathbf{z}_t$. Con estas dos puertas, la GRU iguala el rendimiento de la LSTM en muchas tareas con secuencias :cite:`Chung.Gulcehre.Cho.ea.2014`:

<!--en:dbe59dd3-->
La puerta de reinicio regula qué fracción de $\mathbf{h}_{t-1}$ interviene en el cálculo del *estado candidato*:

<!--en:2cd76dc6-->
A continuación, la puerta de actualización $\mathbf{z}_t$ determina la combinación convexa del estado anterior y el candidato:

<!--en:db300ba9-->
La :eqref:`gru_H` es la suma con puertas de la :eqref:`eq_lstm-gated-sum` con las puertas de olvido y de entrada acopladas ($f_t = z_t, i_t = 1 - z_t$). Como cada coordenada es una combinación convexa de dos valores del intervalo $[-1, 1]$, las coordenadas de $\mathbf{h}_t$ permanecen en $[-1, 1]$ sin necesidad de aplicar otra $\tanh$ a la salida (véase la :numref:`fig_gru_cell`). Una capa GRU necesita en total $6d^2$ pesos entre los recurrentes y los de entrada, frente a los $8d^2$ de una LSTM. (Las implementaciones fusionadas de la GRU que ofrecen las bibliotecas aplican $\mathbf{r}_t$ *después* de multiplicar por $\mathbf{W}_\textrm{hh}$. Así se pueden agrupar todos los productos matriciales recurrentes en una sola llamada, como se verá en los ejercicios.)

<!--en:fc2f9dbe-->
![La celda de la GRU. La puerta de reinicio filtra el estado anterior al calcular el candidato $\tilde{\mathbf{h}}_t$. La puerta de actualización combina el estado anterior y el candidato.](../img/mdl-modernrnn-gru-cell.svg)

<!--en:7e09b2af-->
## Entrenamiento de redes con puertas

<!--en:ed16f781-->
### Recuerdo diferido

<!--en:3854aee8-->
Las ecuaciones con puertas *permiten* retener información durante cientos de pasos, pero ¿puede el descenso de gradiente aprender a conservarla tanto tiempo? Medimos la retención directamente con una tarea sintética de *recuerdo diferido* (en inglés, delayed recall). Cada secuencia comienza con uno de los 8 símbolos objetivo (del 0 al 7). Le siguen $T - 1$ tokens de relleno que se eligen al azar entre otros 8 símbolos (del 8 al 15). En el paso $T$, el modelo debe clasificar el símbolo inicial (la exactitud al azar es $1/8 = 0.125$).

<!--en:670e68f9-->
El modelo que usamos para la evaluación (`RecallModel`) representa cada token mediante un embedding de 32 dimensiones, procesa la secuencia con una única capa recurrente de anchura 64 y aplica un clasificador lineal en el último paso. En todo el capítulo usamos la inicialización normal de LeCun (varianza $1 / n_\textrm{in}$) para todas las matrices de pesos de las capas lineales, convolucionales y recurrentes, e inicializamos los sesgos en cero (véase la :numref:`sec_numerical_stability`).

<!--en:e19f0d4a-->
`init_lecun` inicializa los pesos de los módulos lineales, convolucionales y recurrentes con la distribución normal de LeCun y fija sus sesgos en cero. `Recurrent` encapsula los módulos recurrentes de PyTorch para devolver solo el tensor de la secuencia de salida.

<!--en:bd91aa99-->
En Flax, las capas lineales y las proyecciones de entrada de las capas recurrentes ya usan por defecto la inicialización normal de LeCun. En cambio, las matrices de pesos recurrentes se inicializan por defecto como matrices ortogonales. Pasamos el argumento `recurrent_kernel_init` para usar también en ellas la inicialización normal de LeCun.

<!--en:e7e1a643-->
Comparamos seis configuraciones recurrentes agrupadas en tres pares:

<!--en:c7260d18-->
1. **RNN simples:** En una inicializamos los pesos recurrentes con la distribución normal de LeCun ($\sigma = 1/\sqrt{64} = 1/8$). En la otra, que sirve de control, los inicializamos con una distribución uniforme en $[-1/8, 1/8]$ (su varianza es $1/3$ de la varianza de la normal de LeCun).

<!--en:529aca41-->
2. **LSTM y GRU con inicialización predeterminada:** Los sesgos de las puertas son cero, por lo que todas las puertas empiezan con valores cercanos a $\sigma(0) = 1/2$ (semivida de 1 paso).

<!--en:517ea473-->
3. **LSTM y GRU con inicialización para la retención (`init_keep_gate`):** Inicializamos en $+5$ el sesgo de la puerta de olvido de la LSTM y el de la puerta de actualización de la GRU ($\sigma(5) = 0.993$, semivida de $\approx 100$ pasos). Fijamos en $-5$ el sesgo de la puerta de entrada de la LSTM ($\sigma(-5) = 1 - \sigma(5) = 0.007$). Al emparejar los sesgos como $b_\textrm{i} = -b_\textrm{f}$, si las puertas se mantienen en los valores que dan esos sesgos, la magnitud de la celda queda acotada por $\sigma(-5)/(1 - \sigma(5)) = 1$ incluso durante secuencias largas de tokens de relleno. En esas condiciones, la activación $\tanh$ de salida se mantiene fuera de la región de saturación. El emparejamiento reproduce en la inicialización el acoplamiento integrado $1 - \mathbf{z}_t$ de la GRU (véanse :citet:`Jozefowicz.Zaremba.Sutskever.2015` y la *inicialización crono* (en inglés, chrono initialization) de :citet:`Tallec.Ollivier.2018`).

<!--en:244c051e-->
La inicialización uniforme que usamos como control coincide con la inicialización predeterminada de `nn.RNN` en PyTorch.

<!--en:4c82f655-->
Un cálculo sencillo permite predecir qué ocurre en las redes con puertas cuyos sesgos se inicializan en cero de forma predeterminada. Si las puertas del camino directo se mantienen en su valor inicial de $1/2$, entre el paso $1$ y el paso $T$ tanto la señal hacia adelante como el gradiente hacia atrás se atenúan por un factor de $2^{-(T-1)}$. El factor es de unos $10^{-6}$ para $T = 20$ (todavía distinguible en float32), pero de apenas $10^{-15}$ para $T = 50$. En el estado del paso $T$, la contribución del símbolo se suma a las contribuciones de orden $O(1)$ de los pasos recientes. Si su magnitud relativa queda por debajo de la precisión de float32 ($\sim 10^{-7}$), el redondeo la elimina antes de la lectura. El gradiente que llega al embedding del símbolo es igual de pequeño. Por tanto, esperamos que la LSTM y la GRU con la inicialización predeterminada resuelvan la tarea para $T = 20$ y que ya fallen para $T = 50$. Las variantes con inicialización para la retención deberían resolverla con todos los retardos hasta $T = 200$.

<!--en:3b8b6a72-->
Guardamos las funciones auxiliares de entrenamiento `train_queries`, `query_accuracy` y `train_delayed_recall` para reutilizarlas en todas las tareas sintéticas de recuperación de información de este capítulo.

<!--en:2690f6f9-->
Antes del entrenamiento, comprobemos también el radio espectral y el mayor valor singular de la matriz recurrente de $64 \times 64$ de la RNN simple con cada una de las dos inicializaciones:

<!--en:26989872-->
Con la inicialización normal de LeCun, la matriz tiene un radio espectral de $1.02$. Está cerca del régimen límite de $\rho \approx 1$, en el que los modos propios dominantes apenas cambian de magnitud cuando los estados son pequeños. Con la inicialización uniforme a la escala predeterminada, el radio espectral es de $0.62$ y la magnitud de los modos dominantes decae a largo plazo por un factor de $\sim 0.6$ por paso. Entrenamos ahora cada uno de los seis modelos con dos semillas aleatorias para cada retardo $T \in \{20, 50, 100, 200\}$.

<!--en:110da650-->
Los resultados confirman las predicciones para la GRU y para todos los retardos $T \ge 50$, pero obligan a corregir la predicción para la LSTM:

<!--en:b5692cd5-->
- **LSTM y GRU con inicialización predeterminada o con inicialización para la retención:** Con los sesgos de las puertas en cero, la GRU resuelve la tarea para $T = 20$ y la exactitud de ambas celdas cae al nivel del azar ($0.12$) para $T \ge 50$. Sin embargo, la LSTM con inicialización predeterminada ya da resultados poco fiables para $T = 20$, aunque el cálculo predecía que resolvería la tarea. Esa estimación solo tenía en cuenta las puertas de olvido. No aislamos la causa, pero hay una explicación probable. En la LSTM, el símbolo también debe entrar en la celda por una puerta de entrada abierta a la mitad y salir a través de una puerta de salida abierta a la mitad y de una activación $\tanh$. Así, $T = 20$ estaría en el límite de lo que la red puede aprender a recuperar. Con `init_keep_gate`, ambas alcanzan una exactitud de $1.00$ en todas las ejecuciones para cada retardo hasta $T = 200$.

<!--en:eb3c656b-->
- **RNN simple en el régimen límite o en el de contracción:** Como la RNN con inicialización normal de LeCun parte de un radio espectral $\rho \approx 1$, con algunas semillas conserva el símbolo durante un número sorprendente de pasos (incluso hasta $T = 100$), aunque el resultado varía mucho de una semilla a otra. En cambio, la RNN con escala predeterminada y $\rho \approx 0.62$ da resultados dispares hasta $T = 50$ y falla con todas las semillas a partir de $T = 100$. Cuando los sesgos de las puertas se inicializan bien, la retención deja de depender de que el espectro de la matriz sea favorable y cada unidad puede controlar su memoria de forma fiable.

<!--en:7c259aa7-->
### Redes con puertas para el modelado de texto

<!--en:2975b648-->
En la :numref:`subsec_gpt-rnn-baseline`, una sola RNN simple de gran anchura quedó por detrás de un GPT de varios bloques tras los primeros bytes de contexto y nunca llegó a alcanzarlo. Para comparar los mezcladores de secuencias en igualdad de condiciones, usamos la misma red troncal residual con normalización previa (en inglés, pre-norm), `SeqLM`, para todos los mezcladores de este capítulo. Así distinguimos el efecto de la recurrencia de los efectos de la profundidad de la red residual y de los MLP que se aplican por separado en cada posición. La red sigue la estructura de la :numref:`sec_transformer-block`. Tras el embedding de tokens viene una pila de bloques. Cada bloque aplica `H = H + mixer(norm(H))` y, a continuación, un MLP de dos capas con activación GELU mediante `H = H + mlp(H)`. Por último, se aplica una normalización por capas y un cabezal lineal de salida (véase la :numref:`fig_seqlm_backbone`).

<!--en:5d939266-->
![Red troncal compartida `SeqLM`. Cada bloque suma al flujo residual primero la salida de un mezclador y luego la de un MLP. Tanto el mezclador como el MLP reciben su entrada tras su propia normalización por capas. De un modelo a otro de este capítulo solo cambia el mezclador. Los modelos de lenguaje apilan $L = 4$ bloques.](../img/mdl-modernrnn-seqlm-backbone.svg)

<!--en:5155b5ae-->
En `SeqLM`, el modelo de referencia con atención usa el mezclador `AttentionMixer`. Este módulo combina la atención multicabeza causal con RoPE (véanse la :numref:`sec_gpt` y la :numref:`sec_positional-information`), la inicialización normal de LeCun y, de forma opcional, una convolución causal por canal (en inglés, depthwise causal convolution) sobre $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$. Usaremos esa convolución más adelante en la :numref:`sec_hybrids`.

<!--en:5b9d52b2-->
Guardamos también tres funciones auxiliares de evaluación que usaremos a lo largo del capítulo. La primera, `loss_by_position`, calcula la entropía cruzada media en los datos de validación, en nats, para cada posición de la ventana de contexto:

<!--en:cf6ffb78-->
A continuación, `train_text` entrena un modelo durante 1000 pasos con AdamW. La tasa de aprendizaje aumenta hasta $2 \times 10^{-3}$ durante los 100 pasos de calentamiento y luego disminuye según un decaimiento cosenoidal. La función `text_table` realiza dos ejecuciones de entrenamiento por variante, cada una con una semilla distinta. Muestra el número de parámetros, la pérdida de validación global y por intervalos de posiciones (`0-15`, `16-63`, `64-127`) y la latencia por paso en milisegundos:

<!--en:8d04044e-->
Evaluamos ahora los mezcladores recurrentes y de atención en el modelado byte a byte de WikiText-103 (`d2l.WikiText103`, ventanas de 128 bytes y tamaño del lote de 64):

<!--en:60d57e3b-->
Cada modelo que construimos con `text_model` apila 4 bloques residuales. Con una anchura de $d = 256$, comparamos una `RNN` simple, una `LSTM`, una `GRU` y un mezclador de atención causal de 8 cabezas (`attention`). Incluimos también una RNN simple de mayor anchura, $d = 302$, con el mismo número de parámetros que el modelo con GRU ($3.81\textrm{M}$ parámetros):

<!--en:c908f717-->
Al llamar a `text_table`, se realizan dos ejecuciones de entrenamiento por variante y se muestran los resultados en una tabla comparativa:

<!--en:a8188d4f-->
En la tabla destacan tres resultados:

<!--en:42e577bd-->
1. **Apilamiento de bloques residuales y uso de puertas:** Con 4 capas RNN estrechas de activación $\tanh$ en una red troncal residual con normalización previa y MLP, la pérdida ya alcanza $\sim 1.35$ nats/byte. Este resultado iguala al del GPT de 6 bloques con SwiGLU de la :numref:`sec_gpt`. Al sustituir la RNN simple por una LSTM o una GRU como mezclador, la pérdida de validación baja otros $0.05$ nats/byte (hasta $\sim 1.30$). En cambio, al aumentar la anchura de la RNN simple para igualar el número de parámetros de la GRU (`RNN, d=302`), se recupera menos de un tercio de esa diferencia (la pérdida queda en unos $1.33$ nats/byte).

<!--en:888f5c11-->
2. **Aprovechamiento del contexto corto:** En todos los modelos entrenados durante 1000 pasos con ventanas de 128 bytes, la pérdida cae con fuerza al pasar del intervalo `0-15` al `16-63`. Más allá del byte 16, la pérdida varía en menos de $0.005$. La ventaja de las puertas se explica por un mejor aprovechamiento del contexto de los bytes cercanos, a una escala mucho menor que los 100 pasos del experimento de retención. Con este presupuesto de entrenamiento reducido, el modelo con bloques de atención (unos $1.38$ nats por byte) ya queda por detrás de los mezcladores recurrentes en los primeros 16 bytes.

<!--en:c62c5daf-->
3. **Costo por paso:** Incluso con los bucles fusionados de la biblioteca, el tiempo por paso de entrenamiento de la LSTM y la GRU es de $1.4\times$ a $3\times$ el de la RNN simple. La diferencia se debe al trabajo dentro de cada paso. Las capas con puertas calculan tres o cuatro productos matriciales para las puertas y el candidato, frente a un solo producto en la RNN simple. La evaluación secuencial es común a las tres arquitecturas, pues la RNN simple también debe esperar al estado oculto $\mathbf{h}_{t-1}$ del paso anterior. Con secuencias de 128 pasos, esa dependencia aún no domina el costo, por lo que la tabla no permite apreciar su efecto. El barrido de longitudes de la :numref:`subsec_linear-recurrence-cost` lo aísla. Allí, el tiempo por paso de la GRU se multiplica por más de quince al pasar de 512 a 16 384 tokens.

<!--en:30ac03ff-->
## Resumen

<!--en:293efa7e-->
En una red recurrente simple, las señales y los gradientes se propagan a través de un producto de matrices jacobianas, una por paso. Una sola matriz compartida $\mathbf{W}_\textrm{hh}$ rige ese producto. Las señales y los gradientes solo se conservan a largo plazo si el radio espectral de esa matriz es cercano a $1$. Las redes recurrentes con puertas incorporan un camino aditivo en la memoria que opera elemento a elemento según $c_t = f_t c_{t-1} + i_t \tilde{c}_t$. Las puertas sigmoides que lo controlan se aprenden durante el entrenamiento. La LSTM separa la celda de memoria interna $\mathbf{c}_t$ del estado que sirve de salida $\mathbf{h}_t$. La puerta de entrada, la puerta de olvido y la puerta de salida regulan el acceso a la celda. La GRU acopla las puertas de olvido y de entrada, de modo que el peso de la entrada es $1 - \mathbf{z}_t$. Una puerta de reinicio $\mathbf{r}_t$ filtra el estado recurrente, que consta de un solo vector. En la tarea sintética de recuerdo diferido, resulta decisivo inicializar la puerta de olvido o de actualización cerca de $1$ (`init_keep_gate`). Así se pasa de una exactitud de recuperación al nivel del azar para $T \ge 50$ a una del $100\%$ para $T = 200$. En el modelado byte a byte de WikiText-103 con la red troncal residual (`SeqLM`), los mezcladores LSTM y GRU reducen la pérdida de validación entre $0.03$ y $0.05$ nats por byte respecto a las RNN simples de igual anchura o de igual número de parámetros. Sin embargo, como las puertas dependen de $\mathbf{h}_{t-1}$, el entrenamiento aún requiere $T$ pasos secuenciales.

<!--en:2294243a-->
## Ejercicios

<!--en:ba88212b-->
1. **Conservación de un valor.** Suponga que el carácter del paso $s$ determina la predicción en un paso $t$ muy posterior y que una unidad LSTM debe conservarlo desde $s$ hasta $t$.
    1. Indique qué valor debe tomar cada puerta de esa unidad en la :eqref:`lstm_gates` en el paso $s$, en los pasos estrictamente comprendidos entre $s$ y $t$ y en el paso $t$. Haga lo mismo para la puerta de actualización de una unidad GRU en la :eqref:`gru_H`.
    1. Una puerta sigmoide nunca alcanza el valor 1. Suponga que la preactivación de la puerta de olvido se mantiene en un valor constante $b$, de modo que la puerta vale $\sigma(b)$ en cada paso. ¿Qué fracción del valor almacenado se conserva tras $k$ pasos por el camino directo? ¿Qué valor mínimo debe tener $b$ para que se conserve el 90 % del valor tras 1000 pasos?
    1. Demuestre que, con pesos nulos, un sesgo de $\log(T - 1)$ en la puerta de olvido le da un valor inicial de $1 - 1/T$. Así, para $T$ grande, el valor almacenado se reduce por un factor de aproximadamente $e$ en $T$ pasos. En la *inicialización crono* de :citet:`Tallec.Ollivier.2018`, el sesgo de la puerta de olvido de cada unidad toma el valor $\log u$, con $u$ extraído de una distribución uniforme en $[1, T_\textrm{max} - 1]$. El método fija además $\mathbf{b}_\textrm{i} =
       -\mathbf{b}_\textrm{f}$. Demuestre que, con pesos nulos, se cumple $\mathbf{f}_t + \mathbf{i}_t = 1$ y compare la actualización resultante de la celda con la :eqref:`gru_H`.

<!--en:36eb5965-->
1. **Acotación de la salida.** La función $\tanh$ ya acota el valor del nodo de entrada $\tilde{\mathbf{c}}_t$. Aun así, la :eqref:`lstm_update` vuelve a aplicar $\tanh$ a $\mathbf{c}_t$ antes de aplicar la puerta de salida.
    1. A partir de $\mathbf{c}_0 = \mathbf{0}$, demuestre que, en cada paso posterior al inicial, cada elemento de $\mathbf{c}_t$ tiene un valor absoluto menor que $t$. Suponga además que los valores de la puerta de olvido son como máximo $f_\textrm{max} < 1$ y los de la puerta de entrada son como máximo $i_\textrm{max}$. Demuestre que, en esas condiciones, el valor absoluto de cada elemento se mantiene por debajo de $i_\textrm{max} / (1 - f_\textrm{max})$ para cualquier $t$.
    1. Suponga ahora que la salida fuera $\mathbf{h}_t = \mathbf{o}_t \odot
       \mathbf{c}_t$. Tras muchos pasos de acumulación, ¿qué ocurre con las preactivaciones de las puertas en el paso siguiente? ¿Cómo afecta esto a los gradientes que pasan por las puertas?

<!--en:cca46e2b-->
1. **Reinicio antes o después del producto.** Las capas GRU fusionadas de los frameworks de aprendizaje profundo aplican la puerta de reinicio después del producto matricial recurrente. Si dejamos de lado la posición de los términos de sesgo, calculan el estado candidato mediante la expresión
   $$\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_\textrm{xh} \mathbf{x}_t + \mathbf{r}_t \odot (\mathbf{W}_\textrm{hh} \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h})$$
   en lugar de la :eqref:`gru_tilde_H`.
    1. Demuestre que los dos estados candidatos coinciden para todos los valores de $\mathbf{r}_t$ y $\mathbf{h}_{t-1}$ si y solo si $\mathbf{W}_\textrm{hh}$ es diagonal. Para una matriz $\mathbf{W}_\textrm{hh}$ cualquiera, ¿con qué valores de la puerta de reinicio coinciden los dos estados candidatos?
    1. Los productos de entrada $\mathbf{W}_{\textrm{x}\cdot} \mathbf{x}_t$ de todos los pasos se pueden calcular con un solo producto de mayor tamaño antes de iniciar la recurrencia. Para cada expresión del estado candidato, ¿cuántos productos matriciales que dependen del estado anterior se deben calcular en secuencia en cada paso? ¿Por qué los kernels fusionados de la GRU usan la expresión de este ejercicio?

<!--en:fc179a87-->
4. [code] **GRU desde cero.** Para escribir la clase `GRUScratch`, modifique `LSTMScratch`. Implemente tres cabezales según la :eqref:`gru_gates` y la :eqref:`gru_tilde_H`, use la actualización de la :eqref:`gru_H` y conserve solo $\mathbf{h}_t$ como estado.
    1. Copie los pesos de la capa GRU de la biblioteca en su capa, como hicimos con la LSTM, y compare las salidas. No coincidirán. Use el ejercicio anterior para modificar una línea de su capa de modo que coincidan. (Además, conserve el último tercio de `bias_hh_l0`, el sesgo recurrente del estado candidato, como vector separado dentro del término que multiplica la puerta de reinicio, o póngalo a cero antes de copiarlo.)
    1. Elimine la puerta de reinicio fijando $\mathbf{r}_t = \mathbf{1}$. En una segunda capa, elimine la puerta de actualización fijando $\mathbf{z}_t =
       \mathbf{0}$. Antes del entrenamiento, prediga a partir de la :eqref:`gru_H` cuál de las dos eliminaciones perjudica más el recuerdo diferido. Después, ejecute el experimento de la :numref:`subsec_delayed-recall` y compruebe su predicción.

<!--en:e6ee5b3c-->
4. [code] **GRU desde cero.** Para escribir la clase `GRUScratch`, modifique `LSTMScratch`. Implemente tres cabezales según la :eqref:`gru_gates` y la :eqref:`gru_tilde_H`, use la actualización de la :eqref:`gru_H` y conserve solo $\mathbf{h}_t$ como estado.
    1. Copie los pesos de la capa GRU de la biblioteca en su capa, como hicimos con la LSTM, y compare las salidas. No coincidirán. Use el ejercicio anterior para modificar una línea de su capa de modo que coincidan.
    1. Elimine la puerta de reinicio fijando $\mathbf{r}_t = \mathbf{1}$. En una segunda capa, elimine la puerta de actualización fijando $\mathbf{z}_t =
       \mathbf{0}$. Antes del entrenamiento, prediga a partir de la :eqref:`gru_H` cuál de las dos eliminaciones perjudica más el recuerdo diferido. Después, ejecute el experimento de la :numref:`subsec_delayed-recall` y compruebe su predicción.

<!--en:f4fc336c-->
5. [code] **Los demás caminos de la celda.** ● Considere una LSTM con una entrada y una unidad oculta, de modo que cada cantidad de la :eqref:`lstm_gates` y de la :eqref:`lstm_update` sea un escalar. Denote por $w_\textrm{hf}$, $w_\textrm{hi}$ y $w_\textrm{hc}$ los pesos recurrentes de la puerta de olvido, la puerta de entrada y el nodo de entrada, respectivamente.
    1. La puerta de salida $o_{t-1}$ depende de $h_{t-2}$, pero no de $c_{t-1}$. A partir de $h_{t-1} = o_{t-1} \tanh(c_{t-1})$, deduzca la derivada total $\textrm{d}c_t / \textrm{d}c_{t-1}$. Escríbala como la suma de la contribución del camino directo $f_t$ y una corrección. Exprese la corrección como el producto de un término del paso $t$ y la derivada $\textrm{d}h_{t-1} / \textrm{d}c_{t-1}$.
    1. ¿Para qué valores de las puertas, de $\tilde{c}_t$ y de $c_{t-1}$ se anula la corrección? ¿Cuáles de estas condiciones puede imponer la red mediante sus puertas mientras la celda conserva un valor?
    1. Entrene una LSTM en la tarea de recuerdo diferido con un retardo para el que el modelo resuelva la tarea. Para una secuencia de prueba, use diferenciación automática para calcular la norma del gradiente de la pérdida respecto a la celda $\mathbf{c}_{T-k}$ para cada $k$. Compárela con la norma del gradiente que se propaga solo por el camino directo. Obtenga el gradiente del camino directo al multiplicar, elemento a elemento, el gradiente en $\mathbf{c}_T$ por el producto de los valores de la puerta de olvido en los últimos $k$ pasos. ¿Dónde se separan las dos curvas? ¿Cuál alcanza valores mayores?

<!--en:7e0201f4-->
1. [code] **Fuga de información en una red bidireccional.** ● Una capa recurrente también puede leer la secuencia en orden inverso. Una red *bidireccional* :cite:`Schuster.Paliwal.1997` recorre la secuencia del último paso al primero con una segunda capa y concatena las salidas de ambas capas. Así, la representación de cada posición depende de toda la secuencia. Esto resulta útil cuando se dispone de la entrada completa, por ejemplo, al etiquetar las palabras de una oración o al codificarla para traducirla. En un modelo de lenguaje, el contexto causal condiciona el uso de este mecanismo.
    1. Construya un mezclador bidireccional. Aplique una segunda LSTM a la secuencia invertida e invierta el orden de sus salidas. Concatene esas salidas con las de una LSTM que lea en orden directo y proyecte el resultado de nuevo a una anchura de $d$. Entrene `SeqLM` con estos mezcladores en lugar de las LSTM de la :numref:`subsec_deep-rnn`. Use `train_text` y compare la pérdida de validación con la del modelo que solo lee en orden directo. Explique el valor obtenido. ¿Qué entrada lee la capa que recorre la secuencia en orden inverso en la posición $t$? ¿Qué podría hacer el modelo durante la generación, cuando los bytes siguientes aún no existen?
    1. Para predecir el byte $x_t$ sin fuga de información, un predictor bidireccional combina el estado de la capa que lee en orden directo tras el paso $t-1$ con el de la capa que lee en orden inverso tras el paso $t+1$. Así modela la probabilidad de $x_t$ dados todos los demás bytes de la ventana. Considere el caso de las secuencias de dos tokens binarios. Demuestre que, si se multiplican estas probabilidades condicionales para todas las posiciones $t$ y se suman los productos para todas las secuencias posibles, el resultado no tiene por qué ser uno. ¿Qué implica esto para el uso de ese producto como puntuación de una secuencia completa o para informar de un valor de perplejidad?

<!--en:922f4127-->
[Discusiones](https://d2l.discourse.group/t/1057)

<!--en:9ae4b930-->
[Discusiones](https://d2l.discourse.group/t/18016)

<!--en:ebf0985c-->
Redes recurrentes con puertas: LSTM y GRU<br>**desvanecimiento del gradiente · puertas sigmoides que regulan el decaimiento · celdas de memoria · inicialización de los sesgos de las puertas · mezcladores de secuencias en bloques residuales**

<!--en:108647b1-->
::: {.slide title="Por qué las RNN simples pierden el contexto gramatical a larga distancia"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:7103ba49-->
- **Sobrescritura de todo el estado:** En cada paso se multiplica $\mathbf{h}_{t-1}$ por la matriz $\mathbf{W}_\textrm{hh}$ y se aplica $\tanh$ para acotar el resultado.

<!--en:3bb174bc-->
- **Decaimiento geométrico de la señal:** Con $w = 0.9$, queda como máximo un $0.9^{30} \approx 4\%$ de la perturbación inicial tras $30$ pasos y un $0.9^{100} \approx 0.003\%$ tras $100$ pasos.

<!--en:8520e448-->
::: {.slide title="Productos de matrices jacobianas y régimen límite del radio espectral"}

<!--en:3f6eb9b2-->
[Desvanecimiento y explosión del gradiente]{.kicker}

<!--en:a4717ead-->
- **Regímenes de contracción y expansión:** El factor de la activación cumple $|1 - h_s^2| \le 1$. En la aproximación lineal, el factor exponencial de las potencias de la matriz recurrente es $\rho^k$ ($\rho = \max_i |\lambda_i(\mathbf{W}_\textrm{hh})|$). Los modos dominantes se desvanecen si $\rho < 1$ y crecen sin cota si $\rho > 1$.

<!--en:0a9d68d6-->
- **Asimetría entre ambos fallos:** El recorte de gradientes limita la explosión del gradiente, pero no recupera los gradientes que se pierden por subdesbordamiento tras muchos pasos.

<!--en:0cfd9f2e-->
::: {.slide title="De las sumas acumuladas sin cota al decaimiento aprendido mediante puertas"}

<!--en:1eb1f3ff-->
[Principio de funcionamiento de las puertas]{.kicker}

<!--en:49379e14-->
- **Camino directo del gradiente por coordenada:** En el camino directo de la memoria, $\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s \le 1$, sin multiplicaciones por la matriz $\mathbf{W}_\textrm{hh}$.

<!--en:9ff7eb72-->
- **Horizonte ajustable:** Al mantener $f_t \approx 0.99$-$0.999$, la semivida de la memoria pasa de $1$ paso a $69$-$693$ pasos.

<!--en:62e78e80-->
::: {.slide title="Arquitectura de la memoria larga a corto plazo (LSTM)"}

<!--en:3c66796d-->
[Funcionamiento de la LSTM]{.kicker}

<!--en:fdb4f04c-->
La LSTM (Hochreiter y Schmidhuber, 1997; Gers et al., 2000) mantiene una **celda de memoria** interna $\mathbf{c}_t \in \mathbb{R}^d$ y un **estado oculto** $\mathbf{h}_t \in \mathbb{R}^d$ que sirve de salida:

<!--en:4af7bd2e-->
- **Tres puertas sigmoides en $(0, 1)^d$:** La puerta de entrada $\mathbf{i}_t$, la puerta de olvido $\mathbf{f}_t$ y la puerta de salida $\mathbf{o}_t$ aplican, cada una con sus propios parámetros, $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$.

<!--en:a58daf49-->
- **Valor candidato del nodo de entrada:** $\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc}\mathbf{x}_t + \mathbf{W}_\textrm{hc}\mathbf{h}_{t-1} + \mathbf{b}_\textrm{c}) \in (-1, 1)^d$.

<!--en:05d8fa3b-->
- **Actualización aditiva de la celda y lectura mediante la puerta de salida:**
  $$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$$
  con el estado oculto $\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$ como salida.

<!--en:7633d7f4-->
::: {.slide title="Separación entre el almacenamiento interno y la salida"}

<!--en:e37170a7-->
[Retención interna y camino directo del gradiente]{.kicker}

<!--en:fded6141-->
- **Retención interna hasta que se necesite el valor:** Con $f_t = 0.95, i_t = 0.1$, el valor de la celda queda en $c_t = 0.71$. La puerta de salida, casi cerrada ($o_t = 0.2$), limita la señal que reciben las capas siguientes ($h_t = 0.12$).

<!--en:50056636-->
- **Cota del estado oculto:** Al aplicar $\tanh(\mathbf{c}_t)$ en la lectura, se mantiene $\mathbf{h}_t \in (-1, 1)^d$ incluso cuando las escrituras repetidas hacen que $|c_t| > 1$.

<!--en:fb0eeaa3-->
- **Matriz jacobiana del camino directo entre pasos de la celda:** En el camino superior se cumple $\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1} = \textrm{diag}(\mathbf{f}_t)$.

<!--en:ed1edc1f-->
::: {.slide title="Proyección matricial conjunta de las 4 preactivaciones y verificación" only="pytorch"}

<!--en:61aefc63-->
[Implementación de la LSTM]{.kicker}

<!--en:f933c041-->
Como $\mathbf{i}_t$, $\mathbf{f}_t$, $\tilde{\mathbf{c}}_t$ y $\mathbf{o}_t$ reciben el mismo par $(\mathbf{x}_t, \mathbf{h}_{t-1})$, sus pesos se apilan en dos matrices, $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ y $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$. En cada paso se calculan las cuatro preactivaciones a la vez para todo el lote, con un producto matricial para la entrada y otro para el estado anterior:

<!--en:adcf8cc0-->
El bucle implementado desde cero y la capa fusionada `nn.LSTM` dan los mismos resultados salvo el error de redondeo de `float32` ($\sim 10^{-7}$). Por eso se usan los kernels fusionados de la biblioteca para el entrenamiento.

<!--en:2ef06a9a-->
::: {.slide title="Proyección matricial conjunta de las 4 preactivaciones y verificación" only="jax"}

<!--en:61aefc63-2-->
[Implementación de la LSTM]{.kicker}

<!--en:f933c041-2-->
Como $\mathbf{i}_t$, $\mathbf{f}_t$, $\tilde{\mathbf{c}}_t$ y $\mathbf{o}_t$ reciben el mismo par $(\mathbf{x}_t, \mathbf{h}_{t-1})$, sus pesos se apilan en dos matrices, $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ y $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$. En cada paso se calculan las cuatro preactivaciones a la vez para todo el lote, con un producto matricial para la entrada y otro para el estado anterior:

<!--en:0b6a34a6-->
El bucle implementado desde cero y `nnx.LSTMCell` dan los mismos resultados salvo el error de redondeo de `float32` ($\sim 10^{-7}$). Por eso se usan los kernels fusionados de la biblioteca para el entrenamiento.

<!--en:7a6217cd-->
::: {.slide title="Unidades recurrentes con puertas (GRU): interacción entre reinicio y actualización"}

<!--en:72ee2d92-->
[Arquitectura de la GRU]{.kicker}

<!--en:9987a487-->
La GRU (Cho et al., 2014) combina la celda y el estado oculto en un único vector $\mathbf{h}_t \in \mathbb{R}^d$. Dos puertas regulan la actualización de ese vector:

<!--en:9a4bdf79-->
- **Puerta de reinicio $\mathbf{r}_t$ y puerta de actualización $\mathbf{z}_t$:** Ambas se calculan mediante $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$.

<!--en:981a5fec-->
- **Estado candidato filtrado por la puerta de reinicio:** La puerta $\mathbf{r}_t$ regula qué fracción del estado anterior interviene en el cálculo no lineal del candidato:
  $$\tilde{\mathbf{h}}_t = \tanh\big(\mathbf{W}_\textrm{xh}\mathbf{x}_t + \mathbf{W}_\textrm{hh}(\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h}\big)$$

<!--en:0c562117-->
- **Interpolación convexa ($i_t = 1 - f_t$):**
  $$\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$$

<!--en:dbe0dff9-->
::: {.slide title="LSTM frente a GRU: ventajas y desventajas de estructura e implementación"}

<!--en:61810873-->
[Comparación de arquitecturas]{.kicker}

<!--en:1c126ac6-->
- **Recuento de vectores de estado y puertas:** La LSTM mantiene dos vectores $(\mathbf{c}_t, \mathbf{h}_t)$ regulados por 3 puertas independientes ($8d^2$ pesos). La GRU mantiene un vector $\mathbf{h}_t$ regulado por 2 puertas ($6d^2$ pesos, un $25\%$ menos).

<!--en:ebb04294-->
- **Cotas del estado oculto:** La LSTM acota $\mathbf{h}_t$ al aplicar $\tanh(\mathbf{c}_t)$ en la lectura. En la GRU, la combinación convexa $\mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$ mantiene $\mathbf{h}_t \in [-1, 1]^d$ si el estado inicial pertenece a ese conjunto.

<!--en:cb528d8a-->
::: {.slide title="Prueba de estrés sintética con el benchmark de recuerdo diferido"}

<!--en:5e7332f1-->
[Diseño del experimento]{.kicker}

<!--en:2f678452-->
Las ecuaciones con puertas *pueden representar* memorias de larga duración, pero ¿puede el descenso de gradiente aprender a conservar información durante tantos pasos? La retención se evalúa con una tarea sintética de **recuerdo diferido**:

<!--en:56caead4-->
- **Estructura de la tarea:** En el paso $1$ se presenta un símbolo objetivo elegido al azar de $\{0, \ldots, 7\}$. Le siguen $T - 1$ tokens de relleno elegidos al azar de $\{8, \ldots, 15\}$. En el paso $T$, la red debe clasificar el símbolo inicial (exactitud al azar $= 1/8 = 0.125$).

<!--en:44e65bed-->
- **Arquitectura (`RecallModel`):** Embedding de tokens ($d_\textrm{in} = 32$) $\to$ una sola capa recurrente ($d = 64$, pesos con inicialización normal de LeCun) $\to$ clasificador lineal en el paso $T$. El modelo se entrena durante $1{,}500$ pasos con Adam ($\text{lr} = 3 \times 10^{-3}$, tamaño del lote $128$).

<!--en:e28e7fc3-->
::: {.slide title="Riesgo del sesgo nulo en las puertas: semivida inicial de 1 paso"}

<!--en:4f4ec00e-->
[Riesgo de inicialización]{.kicker}

<!--en:60de47a1-->
- **Semivida inicial de un paso:** Si con $\mathbf{b}_\textrm{f} = \mathbf{0}$ las puertas se mantienen en su valor inicial de $\sigma(0) = 1/2$, el gradiente del camino directo del paso $T$ al paso $1$ se atenúa por un factor de $2^{-(T-1)}$.

<!--en:44b8bb72-->
- **Límite de precisión para $T \ge 50$:** La contribución de $2^{-19} \approx 1.9 \times 10^{-6}$ para $T=20$ se conserva en `float32`. En cambio, la de $2^{-49} \approx 1.8 \times 10^{-15}$ para $T=50$ se pierde por redondeo cuando se suma en el estado a las contribuciones de orden $O(1)$ de los pasos recientes.

<!--en:7b1b562c-->
::: {.slide title="Inicialización para la retención y cota de la magnitud de la celda"}

<!--en:e33612ff-->
[Inicialización crono y sesgo de retención]{.kicker}

<!--en:7c18aee3-->
- **Horizonte inicial de 100 pasos:** Con $b_\textrm{f} = +5$, las puertas parten de $\sigma(5) \approx 0.9933$. Si mantienen ese valor, la semivida es de $\tau_{1/2} \approx 103$ pasos y se conserva el $0.9933^{50} \approx 71\%$ del gradiente tras $50$ pasos.

<!--en:d27dfe23-->
- **Sesgo de entrada acoplado al de olvido ($b_\textrm{i} = -5$):** Si las puertas se mantienen en los valores que dan los sesgos, con $b_\textrm{i} = 0$ la magnitud de la celda LSTM puede crecer hasta la cota $|c_t| \le 0.5 / 0.0067 \approx 75$. Con $b_\textrm{i} = -b_\textrm{f} = -5$, se cumple $i_t = 1 - f_t$ y la cota se reduce a $|c_t| \le 1$.

<!--en:a4fea71a-->
::: {.slide title="Inicialización de la RNN simple: régimen límite frente a régimen de contracción"}

<!--en:fa72b027-->
[Análisis del radio espectral]{.kicker}

<!--en:ea14933f-->
Antes del entrenamiento también se comparan dos inicializaciones de la matriz recurrente $\mathbf{W}_\textrm{hh}$ de una RNN simple, de dimensiones $64 \times 64$:

<!--en:2432fe21-->
- **Normal de LeCun ($\mathcal{N}(0, 1/64)$):** Según la ley circular de la teoría de matrices aleatorias, los valores propios se distribuyen por todo el disco unitario ($\rho \approx 1.02$), aunque el mayor valor singular es $\approx 2.0$. Los estados pequeños alineados con los modos propios dominantes no se desvanecen ni explotan.

<!--en:445b54d6-->
- **Uniforme predeterminada ($\mathcal{U}[-1/8, 1/8]$):** Su varianza es $1/3$ de la varianza de la normal de LeCun. El radio espectral es $\rho \approx 0.62$ y, tras muchos pasos, las componentes dominantes de la señal decaen con un factor de $\sim 0.6^k$.

<!--en:2ea6e4f5-->
::: {.slide title="Resultados del recuerdo diferido (retardos de 20-200 pasos)"}

<!--en:dfdf448d-->
[Resultados empíricos]{.kicker}

<!--en:f3e35938-->
Exactitud con dos semillas aleatorias para retardos $T \in \{20, 50, 100, 200\}$ (exactitud al azar $= 0.125$):

<!--en:7646dc3b-->
Al inicializar en $+5$ el sesgo de la puerta de olvido o de actualización (`keep gate`), se pasa de una exactitud al azar ($0.12$) para $T \ge 50$ a una exactitud de $1.00$ con ambas semillas y en todos los retardos hasta $T = 200$.

<!--en:b248e9d2-->
::: {.slide title="Por qué la inicialización de las puertas determina el recuerdo a largo plazo"}

<!--en:c77cc3d1-->
[Interpretación del barrido de retardos]{.kicker}

<!--en:6fada77c-->
Al comparar los tres pares de modelos de la tabla de recuerdo diferido, se distingue el efecto de la arquitectura del de la inicialización:

<!--en:f02ff73c-->
- **LSTM y GRU con sesgos nulos:** Con un retardo de $T = 20$, la GRU resuelve la tarea ($1.00$), mientras que la exactitud de la LSTM varía entre ejecuciones ($0.2$-$1.00$). Ambas caen al nivel del azar ($0.12$-$0.14$) para $T \in \{50, 100, 200\}$ porque una contribución de $2^{-49}$ se pierde por redondeo al sumarla a las contribuciones recientes en `float32`.

<!--en:8b469768-->
- **LSTM y GRU con inicialización para la retención:** Cada modelo conserva su arquitectura y su número de parámetros. Al inicializar la puerta de retención en $\sigma(5) = 0.993$, ambos alcanzan **una exactitud de $1.00$ en todas las ejecuciones**, desde $T = 20$ hasta $T = 200$.

<!--en:29f7f6f1-->
- **RNN simple en el régimen límite y en el de contracción:** Con la inicialización normal de LeCun ($\rho \approx 1.02$), la RNN a veces conserva el símbolo hasta $T = 100$, con grandes diferencias entre semillas. Con la inicialización uniforme ($\rho \approx 0.62$), los resultados son irregulares hasta $T = 50$ y la RNN falla a partir de $T = 100$.

<!--en:143507d0-->
Las puertas sustituyen el delicado ajuste de los valores propios de toda la matriz por un **decaimiento aprendido por separado en cada unidad**, siempre que los sesgos iniciales permitan que el gradiente se propague a larga distancia.

<!--en:671fc43b-->
::: {.slide title="Comparación de modelos de lenguaje en igualdad de condiciones con una pila compartida de bloques residuales"}

<!--en:7a563f94-->
[La red troncal SeqLM]{.kicker}

<!--en:16332701-->
- **Arquitectura controlada:** Embedding de bytes $\to$ $4$ bloques residuales con normalización previa ($d = 256$, MLP de anchura interna $4d$ con activación GELU) $\to$ normalización por capas y cabezal de salida, con ventanas de 128 bytes de WikiText-103.

<!--en:c0c2dc4d-->
- **Efecto del mezclador:** Solo cambia `mixer(·)` a lo largo de §§{sec_lstm}–§{num:sec_hybrids}.

<!--en:99503069-->
::: {.slide title="Comparación directa de mezcladores en WikiText-103 byte a byte"}

<!--en:a94e4287-->
[Benchmark de modelado del lenguaje]{.kicker}

<!--en:71a0f821-->
Dos ejecuciones de entrenamiento por variante. Se presentan el número de parámetros, la pérdida de validación global (nats/byte), la pérdida por intervalo de posiciones de la ventana (`0-15`, `16-63`, `64-127`) y la latencia por paso de entrenamiento:

<!--en:376d2625-->
::: {.slide title="Análisis de los resultados en WikiText-103 y de la latencia por paso"}

<!--en:8d68a0f4-->
[Calidad frente a costo por paso]{.kicker}

<!--en:5b9a50d9-->
Del benchmark en WikiText-103 se extraen tres conclusiones sobre los modelos y su costo computacional:

<!--en:554bcf87-->
1. **La pila de bloques residuales cierra la brecha entre la RNN simple y el GPT:** Con $4$ capas RNN estrechas con activación $\tanh$ en `SeqLM`, la pérdida baja a $\sim 1.35$ nats/byte. Esa pérdida iguala la del GPT de 6 bloques con SwiGLU del capítulo §{num:chap_transformers} y queda por debajo de la del modelo `attention` de 4 bloques con GELU ($1.38$) con este presupuesto de $1{,}000$ pasos.

<!--en:2fbf567c-->
2. **Las puertas reducen la pérdida más que el aumento del número de parámetros:** Al sustituir la RNN simple por una `LSTM` o una `GRU`, la pérdida baja $0.05$ nats/byte, hasta $\sim 1.30$. Al aumentar la anchura de la RNN simple para igualar los $3.81\text{M}$ parámetros de la GRU (`RNN, d=302`), se cierra menos de un tercio de la brecha ($\sim 1.33$).

<!--en:f849879b-->
3. **Costo por paso:** La `LSTM` y la `GRU` tardan **entre $1.4\times$ y $3\times$ el tiempo por paso** de la RNN simple. En cada paso calculan tres o cuatro productos para las puertas y el candidato, frente a un solo producto en la RNN simple. Las tres esperan a $\mathbf{h}_{t-1}$. El barrido de longitudes de §{sec_linear-recurrence} aísla el costo de esa dependencia.

<!--en:7f673778-->
::: {.slide title="Repaso de conceptos: semividas de las puertas y cotas de saturación"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:38a668a3-->
Resolver estas tres cuestiones de diseño:

<!--en:a945c0d7-->
1. Si la puerta de olvido de una LSTM se mantiene en $f_t = 0.99$, ¿cuál es la semivida de la memoria en pasos? ¿Qué fracción del gradiente que se propaga por el camino directo de la celda se conserva tras $k = 100$ pasos?

<!--en:34910dc4-->
2. ¿Por qué `init_keep_gate` fija el sesgo de la puerta de entrada de la LSTM en $b_\textrm{i} = -5$ y el de la puerta de olvido en $b_\textrm{f} = +5$, mientras que en la GRU basta con fijar $b_\textrm{z} = +5$?

<!--en:0aa2aab7-->
3. ¿Por qué el recorte de gradientes puede estabilizar una RNN con radio espectral $\rho = 1.3$ pero no resuelve el problema de una LSTM con sesgos nulos en la tarea de recuerdo diferido a $100$ pasos?

<!--en:557b98b6-->
**Respuestas:**

<!--en:7b6e0fba-->
1. La semivida es $\tau_{1/2} = \ln 2 / \ln(1/0.99) \approx \mathbf{69\text{ steps}}$. Tras $100$ pasos, se conserva un $0.99^{100} \approx \mathbf{36.6\%}$ del gradiente directo.

<!--en:16a6fdb9-->
2. En la GRU, el peso de la entrada queda acoplado al de la retención. Con el valor inicial de la puerta, el peso de la entrada es $1 - z_t = 1 - \sigma(5) = \sigma(-5)$. En una LSTM, si se deja $b_\textrm{i} = 0$ ($i_t = 0.5$) y las puertas mantienen sus valores iniciales, la magnitud del estado de la celda puede crecer hasta $0.5 / (1 - 0.9933) \approx 75$ y saturar $\tanh(c_t)$.

<!--en:b02d74d4-->
3. El recorte reduce la magnitud de los gradientes demasiado grandes. Al sumar una contribución de $2^{-99} \approx 1.6 \times 10^{-30}$ a los gradientes de los pasos recientes en `float32`, el redondeo deja la suma igual que antes. Así se pierde la información direccional de esa contribución.

<!--en:850eef61-->
::: {.slide title="Resumen: arquitecturas recurrentes simples y con puertas"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:d9461fc0-->
| Arquitectura / configuración | Camino directo de la memoria | Parámetros recurrentes ($d_\textrm{in}=d$) | Exactitud en recuerdo diferido para $T=200$ | WikiText-103 (nats/byte) | Profundidad del cálculo durante el entrenamiento |

<!--en:05f7c249-->
| **RNN simple (inicialización uniforme a la escala predeterminada)** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$, $\rho \approx 0.62$ | $2d^2$ | $0.12$ (nivel del azar) | — | $T$ pasos secuenciales |

<!--en:448fd2e5-->
| **RNN simple (normal de LeCun)** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$, $\rho \approx 1.02$ | $2d^2$ | $0.12$-$0.24$ (hasta $1.00$ con $T=100$) | $1.346$-$1.349$ ($1.332$-$1.337$ con $d=302$) | $T$ pasos secuenciales |

<!--en:9bf0431c-->
| **LSTM (sesgos nulos en las puertas)** | $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$, $f_0 = 0.5$ | $8d^2$ | $0.12$ (nivel del azar con $T \ge 50$) | **$1.292$-$1.296$** | $T$ pasos secuenciales |

<!--en:10618da9-->
| **GRU (sesgos nulos en las puertas)** | $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1-\mathbf{z}_t)\odot \tilde{\mathbf{h}}_t$ | $6d^2$ | $0.12$-$0.13$ (nivel del azar con $T \ge 50$) | **$1.297$-$1.300$** | $T$ pasos secuenciales |

<!--en:47cfde43-->
| **LSTM / GRU (sesgo de retención de $+5$)** | Valor inicial de la puerta $\sigma(5) = 0.993$ ($\tau_{1/2} \approx 103$) | $8d^2$ / $6d^2$ | **$1.00$** (todas las semillas) | — | $T$ pasos secuenciales |
