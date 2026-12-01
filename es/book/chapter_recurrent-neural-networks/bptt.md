<!--en:7c88427c-->
# Retropropagación a través del tiempo

<!--en:b330af27-->
En los experimentos con el modelo de lenguaje con RNN de la :numref:`sec_rnn-scratch`, observamos dos resultados empíricos llamativos. Sin recorte de gradientes (en inglés, gradient clipping), la mayoría de las ejecuciones de entrenamiento se desestabilizaron. Con el recorte, el entrenamiento convergió de forma fiable, pero la red entrenada solo aprovechó los últimos tokens de su ventana de contexto de 32 tokens. Ambos fenómenos tienen exactamente el mismo origen matemático. Como la red recurrente aplica la misma matriz de pesos en cada paso temporal, todo gradiente que se propaga hacia atrás por la secuencia se multiplica en cada paso por una matriz jacobiana del estado. A lo largo de muchos pasos, el efecto de estos factores se acumula como en el interés compuesto y el gradiente crece o decrece en progresión geométrica.

<!--en:fd67a699-->
Basta una recurrencia escalar $h_t = w_\textrm{h} h_{t-1} + x_t$ para ver por qué. Al desenrollarla, obtenemos $h_t = \sum_{s \leq t} w_\textrm{h}^{t-s} x_s$, de donde se deduce que $\partial h_t / \partial h_{t-k} = w_\textrm{h}^k$. En cuarenta pasos, con $w_\textrm{h} = 0.9$ el gradiente se reduce a $0.9^{40} \approx 0.015$ veces su valor inicial, mientras que con $w_\textrm{h} = 1.1$ aumenta a $1.1^{40} \approx 45$ veces ese valor. La explosión del gradiente (en inglés, exploding gradient) desestabiliza de inmediato la optimización y nos obliga a recortar las actualizaciones. El desvanecimiento del gradiente (en inglés, vanishing gradient) es más difícil de detectar. Atenúa las señales de error procedentes de tokens lejanos hasta impedir que el modelo aprenda dependencias de largo alcance.

<!--en:0e1ad48c-->
Para calcular los gradientes de una RNN basta con desenrollar la recurrencia a lo largo del tiempo. Así obtenemos una red prealimentada profunda (en inglés, feedforward network) con pesos compartidos y aplicamos la retropropagación habitual (véase la :numref:`sec_backprop`). Este procedimiento se conoce como *retropropagación a través del tiempo* (en inglés, backpropagation through time, BPTT) :cite:`Werbos.1990`. A continuación, deducimos la recurrencia hacia atrás directamente en forma matricial. Luego medimos hasta dónde se propagan los gradientes en la RNN que entrenamos en la :numref:`sec_rnn-scratch` y examinamos la retropropagación truncada a través del tiempo (en inglés, truncated backpropagation through time).

<!--en:599549e0-->
## Desvanecimiento y explosión del gradiente

<!--en:aad65e67-->
Consideremos una RNN desenrollada a lo largo de $T$ pasos, con parámetros recurrentes compartidos y una pérdida de la secuencia promediada sobre los pasos $L = \frac{1}{T}\sum_{t=1}^T l(\mathbf{y}_t,
\mathbf{o}_t)$. En la compartición de pesos (en inglés, weight sharing), la retropropagación suma las contribuciones locales al gradiente de cada matriz de pesos en todos los pasos temporales en que interviene. Para ver con claridad la estructura de la pasada hacia atrás, tomemos la RNN de la :numref:`sec_rnn` y omitamos por un momento los sesgos y la no linealidad $\tanh$ (enseguida volveremos a introducir $\tanh$). Para un minilote (en inglés, minibatch) de $b$ secuencias con entradas $\mathbf{X}_t \in \mathbb{R}^{b\times d}$ en cada paso, la RNN lineal calcula

<!--en:c8d44cc2-->
donde $\mathbf{W}_\textrm{xh}\in\mathbb{R}^{d\times h}$, $\mathbf{W}_\textrm{hh}\in\mathbb{R}^{h\times h}$ y $\mathbf{W}_\textrm{hq}\in\mathbb{R}^{h\times q}$. La :numref:`fig_rnn_bptt` muestra la red desenrollada a lo largo de tres pasos temporales, con la pasada hacia adelante en gris y la pasada hacia atrás en rojo.

<!--en:cc9edc8c-->
![Pasada hacia adelante (gris) y pasada hacia atrás (rojo) de una RNN lineal desenrollada a lo largo de tres pasos temporales. El gradiente que llega a cada estado oculto, salvo al último, es la suma de las contribuciones que representan dos flechas rojas. Una procede de la salida del propio estado, a través de $\mathbf{W}_\textrm{hq}^\top$, y la otra procede del estado siguiente, a través de $\mathbf{W}_\textrm{hh}^\top$.](../img/mdl-rnn-bptt.svg)

<!--en:483c38e1-->
Sea $\mathbf{G}_t = \partial L/\partial \mathbf{H}_t$ el gradiente de la pérdida total respecto a $\mathbf{H}_t$. El estado $\mathbf{H}_t$ interviene tanto en el cálculo de su salida inmediata $\mathbf{O}_t$ como en el del siguiente estado oculto $\mathbf{H}_{t+1}$. Al retropropagar el gradiente a través de una multiplicación por la derecha, lo multiplicamos por la matriz de pesos transpuesta (véase la :numref:`sec_backprop`). Por tanto, $\mathbf{G}_t$ satisface la recurrencia hacia atrás

<!--en:73cf4fb4-->
que corresponde a las flechas rojas que llegan a los estados ocultos en la :numref:`fig_rnn_bptt`. A cada estado le llegan dos flechas, salvo al último, al que solo le llega una. Al desenrollar la recurrencia de la :eqref:`eq_bptt_partial_L_ht_recur` hacia atrás desde $\mathbf{G}_T$ hasta $\mathbf{G}_t$, obtenemos

<!--en:8dd8a3d1-->
Así, la señal de la pérdida en el paso futuro $j$ llega al estado situado $k = j - t$ pasos antes a través de la potencia $k^\textrm{th}$ de $\mathbf{W}_\textrm{hh}^\top$. Para una transición no lineal general $\mathbf{H}_t = g(\mathbf{H}_{t-1}, \mathbf{X}_t, \mathbf{W}_\textrm{hh})$, esa potencia se sustituye por el producto de las $j - t$ matrices jacobianas de las transiciones intermedias, $\prod_{i=t+1}^j \partial \mathbf{H}_i / \partial \mathbf{H}_{i-1}$. Una vez calculados $\mathbf{G}_1, \ldots, \mathbf{G}_T$ en un único barrido hacia atrás, sumamos un producto matricial por paso para obtener el gradiente de cada matriz de parámetros. Cada producto matricial reúne un producto exterior por secuencia del minilote.

<!--en:d041f7cf-->
Como vimos en la :numref:`subsec_lin-alg-eigenvalues` y la :numref:`sec_numerical_stability`, elevar una matriz a la potencia $k^\textrm{th}$ equivale a multiplicar cada vector propio por $\lambda^k$, donde la base es el valor propio asociado. Sea $\rho$ el *radio espectral* (el mayor valor de $|\lambda|$) de $\mathbf{W}_\textrm{hh}$. El factor exponencial que determina el comportamiento asintótico de la norma de $(\mathbf{W}_\textrm{hh}^\top)^k$ es $\rho^k$. Cuando $\rho < 1$, las contribuciones de los pasos lejanos se desvanecen exponencialmente. Cuando $\rho > 1$, pueden crecer exponencialmente. Al reintroducir la activación $\tanh$, en cada paso hacia atrás multiplicamos el gradiente elemento a elemento por la derivada local de la activación, $1 - \mathbf{H}_t^2 \in (0, 1]$, antes de multiplicarlo por $\mathbf{W}_\textrm{hh}^\top$. Como $1 - h^2 \leq 1$, la función $\tanh$ nunca amplifica el gradiente y lo atenúa con fuerza cuando las unidades ocultas se saturan cerca de $\pm 1$. Aun así, el gradiente puede explotar si $\mathbf{W}_\textrm{hh}$ es grande y las activaciones se mantienen cerca de cero.

<!--en:7c396b80-->
Midamos qué ocurre con el gradiente en el modelo de lenguaje que entrenamos en la :numref:`sec_rnn-scratch`. Primero cargamos el conjunto de datos `TimeMachine` con ventanas de 32 tokens.

<!--en:5361699a-->
A continuación, creamos una instancia de `RNNLMScratch`, el modelo de lenguaje con RNN que implementamos desde cero, con dimensión del embedding $d = 512$, dimensión oculta $h = 128$ y dropout.

<!--en:d30b4af5-->
Entrenamos `model` durante 10 épocas con una tasa de aprendizaje `lr=4` y recorte de gradientes por norma global con umbral `gradient_clip_val=1`.

<!--en:a1dd3f4d-->
Para estudiar el flujo del gradiente en un horizonte más largo, extraemos al azar 256 segmentos de validación `seqs` de longitud $L = 64$ (el doble de la longitud de la ventana de entrenamiento). En `targets` guardamos el token que sigue a cada segmento.

<!--en:5ad30106-->
Ejecutamos ahora la pasada hacia adelante de `model.rnn` sobre `seqs`. Guardamos los 64 estados ocultos, uno por paso, en `H`. También recogemos los logits del último paso en `logits` y las matrices de pesos en `W_hh` y `W_hq`.

<!--en:a90e6313-->
Partimos del gradiente de la pérdida en el último paso, $\partial L_L / \partial
\mathbf{O}_L = \textrm{softmax}(\mathbf{O}_L) - \mathbf{Y}_L$, y retrocedemos paso a paso mediante $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 -
\mathbf{H}_t^2))\mathbf{W}_\textrm{hh}^\top$. Representamos la media geométrica de la norma relativa del gradiente $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ en función del retardo (en inglés, lag) $k$.

<!--en:ba77ea2b-->
Tras el entrenamiento, la matriz $\mathbf{W}_\textrm{hh}$ tiene un radio espectral cercano a $1.8$. Aunque ese valor provocaría una explosión del gradiente en una recurrencia puramente lineal, en la red entrenada el gradiente se desvanece rápidamente. En unos ocho pasos, su norma cae por debajo del 1 % del valor inicial y, al retroceder 32 tokens, apenas conserva unas pocas milmillonésimas de ese valor. En cada paso hacia atrás se conserva algo más de la mitad de la norma del gradiente (el valor que imprime el código para el retardo 8 da $0.008^{1/8} \approx 0.55$). Este factor se aproxima a la estimación $1.8 \times 0.27 \approx 0.5$, que obtenemos al multiplicar el radio espectral por la derivada media de $\tanh$. Esta atenuación concuerda con lo que observamos en la :numref:`sec_rnn-scratch`, donde la pérdida de validación por posición se estabilizaba a partir de dos o tres tokens de contexto. Sin embargo, eso no demuestra que el desvanecimiento del gradiente sea la causa. Para los retardos 2 y 4, el gradiente aún conserva aproximadamente un tercio y un décimo de su norma inicial, respectivamente. Con una atenuación de ese orden, el modelo suele poder aprender mediante descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD). Además, los recuentos de Kneser–Ney de la :numref:`sec_rnn-scratch` se saturan con la misma longitud del contexto sin usar gradientes. Lo que sí descarta esta atenuación es que el modelo aprenda de tokens mucho más lejanos, sea cual sea la información que contengan los datos.

<!--en:60d339e6-->
### Soluciones para la explosión y el desvanecimiento del gradiente

<!--en:0742aa08-->
La explosión y el desvanecimiento del gradiente exigen soluciones muy distintas. Una sola actualización demasiado grande puede dañar los parámetros si el gradiente explota. El recorte de gradientes por norma global (véase la :numref:`sec_rnn`) ofrece una protección sencilla frente a ese riesgo. Sin embargo, multiplicar por un escalar toda la suma de gradientes de la :eqref:`eq_bptt_partial_L_ht` nunca cambia el peso *relativo* de los retardos largos frente a los cortos. Por tanto, para evitar el desvanecimiento del gradiente hay que modificar la recurrencia. Así, las matrices jacobianas del estado pueden mantenerse cerca de la identidad en las direcciones que conservan la memoria. Las celdas recurrentes *con puertas*, como las de las LSTM y las GRU, crean un camino aditivo para la memoria que regulan las puertas aprendidas. Las *recurrencias lineales estructuradas* y los modelos de espacio de estados (en inglés, state space models) eliminan la no linealidad del estado y restringen los valores propios a una región próxima a la circunferencia unitaria. Estudiaremos ambas familias en el :numref:`chap_modern_rnn`.

<!--en:412f1bb0-->
## Retropropagación truncada a través del tiempo

<!--en:7d0508f3-->
Evaluar la :eqref:`eq_bptt_partial_L_ht_recur` en un corpus completo de $T$ tokens exige conservar en memoria los $T$ estados ocultos de la pasada hacia adelante y recorrer los $T$ pasos para una sola actualización de parámetros. La *retropropagación truncada a través del tiempo* limita el uso de memoria y el costo de cálculo por actualización. Para ello, divide las secuencias largas en segmentos de longitud fija $T_0$ y detiene la retropropagación en cada límite entre segmentos (:numref:`fig_truncated_bptt`).

<!--en:172987d3-->
![Retropropagación completa y truncada a través del tiempo en una secuencia de tokens. En ambos casos, la pasada hacia adelante es la misma (en gris). En la retropropagación completa, el gradiente (en rojo) recorre toda la secuencia hacia atrás. La retropropagación truncada divide la secuencia en segmentos de cuatro tokens y desvincula el estado al final de cada segmento. El valor del estado pasa al segmento siguiente, pero el gradiente se detiene en el límite entre ambos.](../img/mdl-rnn-truncated-bptt.svg)

<!--en:e641541f-->
Al comenzar cada ventana, podemos reiniciar el estado con $\mathbf{H}_0 = \mathbf{0}$ (como en la :numref:`sec_rnn-scratch`) o reutilizar el estado final del segmento anterior tras *desvincularlo* del grafo computacional (como en la :numref:`fig_truncated_bptt`). En ambos casos, el gradiente se detiene en el límite entre segmentos. Esto impone un límite estricto de $T_0$ pasos al horizonte de aprendizaje :cite:`Jaeger.2002`. Sin embargo, en una RNN básica, el desvanecimiento del gradiente reduce la señal que se propaga hacia atrás a un valor casi nulo tras unos ocho pasos, mucho antes de recorrer la ventana de 32 tokens. Por tanto, ampliar la ventana por sí solo no basta para extender la memoria efectiva del modelo.

<!--en:30ac03ff-->
## Resumen

<!--en:2a0b99a0-->
La retropropagación a través del tiempo aplica la retropropagación habitual a una RNN desenrollada. Propaga hacia atrás las derivadas de la pérdida mediante la :eqref:`eq_bptt_partial_L_ht_recur` y suma las contribuciones de todos los pasos temporales al gradiente respecto a cada parámetro (:eqref:`eq_bptt_param_grads`). Al retroceder $k$ pasos, el gradiente se multiplica por un producto de $k$ matrices jacobianas del estado. En una RNN lineal, ese producto se reduce a una potencia de la transpuesta de la matriz de pesos recurrentes. El radio espectral determina la tasa exponencial de esas potencias, como indica $(\mathbf{W}_\textrm{hh}^\top)^k \sim \rho^k$. Los gradientes pueden explotar cuando $\rho > 1$ y se desvanecen cuando $\rho < 1$. Con la activación $\tanh$, el gradiente se multiplica en cada paso por $1 - \mathbf{H}_t^2 \in (0, 1]$. En la RNN que entrenamos, la norma del gradiente cae así por debajo del 1 % de su valor inicial en unos ocho pasos, pese a que $\rho \approx 1.8$. El recorte de gradientes limita los picos debidos a la explosión del gradiente. La BPTT truncada limita el uso de memoria y el costo de cálculo por actualización. Para conservar los gradientes a lo largo de muchos pasos, se necesitan cambios en la arquitectura, como los que veremos en el :numref:`chap_modern_rnn`.

<!--en:2294243a-->
## Ejercicios

<!--en:2e4e3622-->
1. **Pasada hacia atrás a mano.** Un paso de `RNNScratch` (:numref:`sec_rnn-scratch`) calcula
   $$\mathbf{H}_t = \tanh(\mathbf{X}_t \mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}} + \mathbf{b}_\textrm{h}).$$
   Sea $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ el gradiente que recibe contribuciones de los pasos posteriores y de la salida del paso $t$.
    1. Deduzca las contribuciones de este paso a $\partial L / \partial \mathbf{W}_{\textrm{xh}}$, $\partial L / \partial \mathbf{W}_{\textrm{hh}}$, $\partial L / \partial \mathbf{b}_\textrm{h}$ y $\partial L / \partial \mathbf{H}_{t-1}$ en función de $\mathbf{G}_t$, $\mathbf{X}_t$, $\mathbf{H}_t$, $\mathbf{H}_{t-1}$ y $\mathbf{W}_{\textrm{hh}}$.
    1. Al sumar la contribución de la salida del paso $t-1$ al término de $\partial L / \partial \mathbf{H}_{t-1}$ deducido antes, se obtiene una recurrencia para $\mathbf{G}_{t-1}$. Demuestre que se reduce a la :eqref:`eq_bptt_partial_L_ht_recur` al omitir la activación $\tanh$ y el sesgo. Indique qué factor introduce $\tanh$ en cada paso. Explique también cómo se acumulan los gradientes respecto a los parámetros a lo largo de los $T$ pasos de una ventana y compare el resultado con la :eqref:`eq_bptt_param_grads`.

    *Adaptado de CMU 11-785, [Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf).*
   :exlabel:`ex_bptt-backward-pass-hand`

<!--en:d6b83c5d-->
1. **Iteración de la potencia y alineación.** Sea $\mathbf{M} \in \mathbb{R}^{h \times h}$ una matriz simétrica con valores propios $\lambda_i$ y sus correspondientes vectores propios $\mathbf{v}_i$, para $i = 1, \ldots, h$. Los índices siguen el orden $|\lambda_i| \geq |\lambda_{i+1}|$.
    1. Demuestre que $\mathbf{M}^k$ tiene valores propios $\lambda_i^k$ con los mismos vectores propios.
    1. Demuestre que, para un vector aleatorio $\mathbf{x} \in \mathbb{R}^h$ cuyos elementos son independientes y siguen una distribución normal estándar, $\mathbf{M}^k \mathbf{x}$ se alinea con $\mathbf{v}_1$ al aumentar $k$. Indique qué condición deben cumplir los valores propios y en qué sentido se produce la alineación.
    1. Además del cambio en la norma, ¿qué implica este resultado para el gradiente de una RNN que se expresa en la :eqref:`eq_bptt_partial_L_ht`?

<!--en:1eb79e18-->
1. [code] **Pasada hacia atrás en código.** ● Entrene `d2l.RNNLMScratch` con `d2l.TimeMachine` como en la :numref:`sec_rnn-scratch`. A partir de los gradientes de un solo paso y de la recurrencia del ejercicio :exref:`ex_bptt-backward-pass-hand`, implemente la pasada hacia atrás de la celda `RNNScratch` del modelo para una ventana completa. Use solo operaciones con tensores y parta del gradiente de la pérdida respecto a los logits (:numref:`subsec_softmax_and_derivatives`). Ejecute la implementación con un minilote de entrenamiento y compare los gradientes respecto a `W_xh`, `W_hh` y `b_h` con los obtenidos por diferenciación automática.

    *Adaptado de CMU 11-785, [Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf).*

<!--en:657be6de-->
1. [code] **Matrices jacobianas de transiciones no lineales.** ● Genere una matriz simétrica aleatoria de $100 \times 100$ y cambie su escala para obtener cada radio espectral $\rho \in \{0.9, 1.0, 1.1\}$. Represente la norma de la potencia $k^\textrm{th}$, $\|\mathbf{J}^k\|$, en función de $k$, con el eje vertical en escala logarítmica. Obtendrá tres rectas, tal como predicen los valores propios. Considere ahora otros casos.
    1. Sustituya la matriz simétrica por una matriz general no simétrica $\mathbf{W}_\textrm{hh}$, cambie su escala para obtener cada radio y represente $\|\mathbf{J}^k\|$ en función de $k$. Indique el valor máximo de $\|\mathbf{J}^k\|$ para $\rho = 0.9$ y el retardo para el que se alcanza. Explique por qué el cociente $\|\mathbf{J}^k\| / \rho^k$ puede superar la unidad y por qué se mantiene acotado al aumentar $k$ (una matriz aleatoria cuyos elementos tienen densidad conjunta es diagonalizable sobre los complejos con probabilidad uno).
    1. Vuelva a la matriz simétrica $\mathbf{W}_\textrm{hh}$ y ejecute la RNN con activación $\tanh$
       $$\mathbf{H}_t = \tanh(\mathbf{H}_{t-1}\mathbf{W}_\textrm{hh} + \mathbf{X}_t), \qquad \mathbf{H}_0 = \mathbf{0},$$
       para una sola secuencia ($\mathbf{H}_t \in \mathbb{R}^{1 \times h}$) con entradas $\mathbf{X}_t$ cuyos elementos se muestrean de forma independiente según $\mathcal{N}(0, s^2)$. Represente la norma del producto de las matrices jacobianas $\partial \mathbf{H}_j / \partial \mathbf{H}_{j-1}$ a lo largo de la trayectoria para $s = 0.1$ y $s = 1$. ¿Cómo cambian la no linealidad y la escala de las entradas el crecimiento de la norma? ¿Por qué?
    1. Explique por qué basta con que el mayor valor singular de $\mathbf{W}_\textrm{hh}$ sea menor que uno para que disminuya la norma del producto. Explique también por qué un valor singular máximo mayor que uno es necesario para que crezca la norma, aunque esa condición por sí sola no garantice el crecimiento :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`. Relacione el argumento con las curvas que obtuvo con $\tanh$ para $\rho = 0.9$ y $\rho = 1.1$.

<!--en:28c06f49-->
1. [code] **Longitud de la ventana y horizonte de memoria.** ● En el modelo de la :numref:`subsec_bptt_analysis`, la norma del gradiente de la pérdida del último paso cae por debajo del 1 % de su valor inicial en unos ocho pasos, mucho antes de recorrer la ventana de entrenamiento de 32 tokens.
    1. Antes de ejecutar el código, ¿espera que cambie este horizonte si vuelve a entrenar el modelo con `num_steps=128`? Justifique su predicción a partir del producto de matrices jacobianas del estado en la :eqref:`eq_bptt_partial_L_ht`.
    1. Vuelva a entrenar el modelo con `num_steps` igual a 128, mida la norma del gradiente en función del retardo en segmentos de 256 tokens de validación y compare el resultado con su predicción.
    1. Repita con el modelo reentrenado la medición de la pérdida por posición de la :numref:`sec_rnn-scratch`. ¿Sigue disminuyendo ahora la pérdida más allá del tercer token de contexto?

<!--en:a44b5276-->
[Discusiones](https://d2l.discourse.group/t/334)

<!--en:e035fd62-->
Retropropagación a través del tiempo<br>**grafos computacionales desenrollados · productos de matrices jacobianas · potencias de matrices y radio espectral · desvanecimiento frente a explosión del gradiente · BPTT truncada**

<!--en:15559302-->
::: {.slide title="Dos enigmas empíricos con una misma raíz matemática"}

<!--en:cb967ea7-->
[Motivación e intuición en el caso escalar]{.kicker}

<!--en:4523d2e4-->
- **Multiplicación sucesiva a lo largo del tiempo:** En una recurrencia lineal 1D $h_t = w_{\textrm{h}} h_{t-1} + x_t$, el factor que determina la sensibilidad a un retardo $k$ es $w_{\textrm{h}}^k$.

<!--en:9e2d85dd-->
- **Dos extremos en 40 pasos:** Con $w_{\textrm{h}} = 0.9$, un gradiente que retrocede 40 pasos se reduce a $0.9^{40} \approx 0.015$ veces su valor inicial (**desvanecimiento**). Con $w_{\textrm{h}} = 1.1$, alcanza $1.1^{40} \approx 45.3$ veces ese valor (**explosión**).

<!--en:3e74c16d-->
- **Retropropagación a través del tiempo (BPTT):** Al desenrollar la recurrencia a lo largo de $T$ pasos y aplicar la diferenciación automática en modo inverso, se obtiene una explicación matricial de ambos fenómenos.

<!--en:4ea3f0f1-->
::: {.slide title="De la recurrencia al grafo desenrollado con pesos compartidos"}

<!--en:51621992-->
[Estructura del grafo computacional]{.kicker}

<!--en:8c779f72-->
- **Vinculación de pesos entre capas:** Al desenrollar la recurrencia a lo largo de $T$ pasos, se obtiene una red de profundidad $T$ que comparte el peso $w_{\textrm{h}}$ en todos los pasos $t \in \{1, \ldots, T\}$.

<!--en:2ef4b4e3-->
- **Derivada total con compartición de pesos:** Por la regla de la cadena para funciones de varias variables, el gradiente respecto a $w_{\textrm{h}}$ es la **suma** de las contribuciones locales de los distintos caminos a lo largo de los $T$ pasos.

<!--en:cf96696c-->
- **Sensibilidad recursiva:** Un cambio en $w_{\textrm{h}}$ modifica $h_t = g(h_{t-1}, x_t, w_{\textrm{h}})$ tanto de forma directa en el paso $t$ como de forma indirecta a través de $h_{t-1}$.

<!--en:a2ad175a-->
::: {.slide title="Regla de la cadena a través del tiempo: recurrencia hacia adelante para la sensibilidad"}

<!--en:fb14519d-->
[Desarrollo en productos de matrices jacobianas]{.kicker}

<!--en:786394d0-->
- **Recurrencia de primer orden para la sensibilidad:** Al aplicar la regla de la cadena se obtiene $\frac{\partial h_t}{\partial w_{\textrm{h}}} = u_t + c_t \frac{\partial h_{t-1}}{\partial w_{\textrm{h}}}$, donde $u_t = \partial g_t / \partial w_{\textrm{h}}$ es el efecto inmediato y $c_t = \partial g_t / \partial h_{t-1}$ es la matriz jacobiana del paso.

<!--en:a795fbbb-->
- **Ventaja de la BPTT en modo inverso:** Calcular $\prod_{j=i+1}^t c_j$ por separado para cada par $(i, t)$ requeriría $O(T^2)$ productos de matrices jacobianas. La diferenciación automática en modo inverso factoriza la suma en un solo barrido hacia atrás de costo $O(T)$.

<!--en:feea68f2-->
::: {.slide title="Flujos hacia adelante y hacia atrás en una RNN lineal desenrollada"}

<!--en:59e69589-->
[Formulación matricial de la BPTT]{.kicker}

<!--en:1732734a-->
Para ver la estructura matricial exacta del barrido hacia atrás, se considera una RNN lineal ($\phi = \textrm{id}$, sesgos nulos) que procesa un minilote con entradas $\mathbf{X}_t \in \mathbb{R}^{b \times d}$, estados $\mathbf{H}_t \in \mathbb{R}^{b \times h}$ y salidas $\mathbf{O}_t \in \mathbb{R}^{b \times q}$:

<!--en:cad8d85e-->
- **Ecuaciones de la pasada hacia adelante (flechas grises):**
  $$\mathbf{H}_t = \mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$$
  $$\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}}$$

<!--en:c94ed2a5-->
- **Dos nodos hijos por estado oculto:** En el grafo desenrollado, cada estado $\mathbf{H}_t$ (para $t < T$) sirve de entrada a dos nodos: su salida inmediata $\mathbf{O}_t$ (a través de $\mathbf{W}_{\textrm{hq}}$) y el estado siguiente $\mathbf{H}_{t+1}$ (a través de $\mathbf{W}_{\textrm{hh}}$).

<!--en:27d22530-->
- **Flujo hacia atrás (flechas rojas):** En la diferenciación en modo inverso, el adjunto $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ suma las contribuciones de las flechas rojas que llegan al nodo $\mathbf{H}_t$. Llegan dos flechas a cada estado oculto salvo al último, que recibe una.

<!--en:1765444d-->
::: {.slide title="Recurrencia hacia atrás para los gradientes respecto a los estados ocultos"}

<!--en:a925d76d-->
[Programación dinámica en modo inverso]{.kicker}

<!--en:d60d608c-->
- **Dos caminos que llegan a $\mathbf{H}_t$:** Como $\mathbf{H}_t$ sirve de entrada tanto a $\mathbf{O}_t$ como a $\mathbf{H}_{t+1}$, su adjunto $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t \in \mathbb{R}^{b \times h}$ suma la sensibilidad local de la salida y el adjunto retropropagado desde el paso siguiente (con $\mathbf{G}_{T+1} = \mathbf{0}$).

<!--en:bb10d0ce-->
- **Un solo barrido hacia atrás de costo $O(T)$:** De $t = T$ a $1$, cada paso requiere una sola GEMM recurrente de dimensiones $(b \times h) \times (h \times h)$ para multiplicar por $\mathbf{W}_{\textrm{hh}}^\top$.

<!--en:3cc52e3f-->
::: {.slide title="Desarrollo de G_t: potencias de la matriz recurrente para distintos retardos"}

<!--en:1c69ce36-->
[Desarrollo explícito en potencias de matrices]{.kicker}

<!--en:ba8f388f-->
- **Operador para un retardo de $k$ pasos:** La señal de pérdida del paso $j$ se multiplica por la potencia $k^\textrm{th}$ de la matriz, $(\mathbf{W}_{\textrm{hh}}^\top)^k$ ($k = j - t$), para llegar a $\mathbf{H}_t$.

<!--en:e8de1fc6-->
- **Acumulación de productos exteriores:** Una vez calculados los gradientes $\mathbf{G}_{1:T}$, se suma un producto matricial por paso para obtener el gradiente de cada matriz de pesos. Cada producto matricial reúne un producto exterior por secuencia del minilote.

<!--en:1ca26e94-->
::: {.slide title="Radio espectral y crecimiento de las potencias de una matriz"}

<!--en:6de34a91-->
[Análisis de valores propios y valores singulares]{.kicker}

<!--en:4c93226c-->
- **Comportamiento exponencial asintótico ($\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho^k$):** Sea $\rho = \max_i |\lambda_i(\mathbf{W}_{\textrm{hh}})|$ el **radio espectral**. Elevar $\mathbf{W}_{\textrm{hh}}^\top$ a la potencia $k^\textrm{th}$ multiplica cada vector propio por $\lambda_i^k$.
  - **Desvanecimiento ($\rho < 1$):** $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \to 0$ de forma exponencial.
  - **Explosión ($\rho > 1$):** La norma de los vectores del espacio propio dominante crece como $\rho^k \to \infty$.
  - **Umbral crítico ($\rho = 1$):** Solo las direcciones propias con $|\lambda_i| = 1$ conservan la norma a largo plazo.

<!--en:d26f64dd-->
- **Crecimiento transitorio en matrices no normales:** Si $\mathbf{W}_{\textrm{hh}}$ es asimétrica y $\sigma_{\max}(\mathbf{W}_{\textrm{hh}}) > 1 > \rho$, la norma puede alcanzar un máximo con retardos pequeños antes de disminuir al ritmo de $\rho^k$.

<!--en:446273d8-->
::: {.slide title="BPTT con la no linealidad tanh frente a BPTT lineal"}

<!--en:ebd463cf-->
[Matrices jacobianas de la transición de estado no lineal]{.kicker}

<!--en:249fccea-->
- **Contracción local:** Como $H_{t,i} \in (-1, 1)$, cada elemento de $\tanh'(z) = 1 - \mathbf{H}_t^2$ pertenece a $(0, 1]$. La activación puede conservar o atenuar el gradiente.

<!--en:e6891d48-->
- **La saturación acelera el desvanecimiento del gradiente:** Cuando una unidad oculta se satura cerca de $\pm 1$, el factor $1 - H_{t,i}^2 \approx 0$ casi anula el flujo del gradiente hacia atrás a través de esa unidad.

<!--en:ec353276-->
- **Factor multiplicativo efectivo por paso:** Incluso si $\rho(\mathbf{W}_{\textrm{hh}}) > 1$, el factor neto por paso $\overline{(1 - H^2)} \cdot \rho(\mathbf{W}_{\textrm{hh}})$ puede quedar muy por debajo de $1$.

<!--en:200ac4fa-->
::: {.slide title="Preparación del experimento sobre el horizonte del gradiente (L = 64)"}

<!--en:ff4f0b47-->
[Medición en la RNN entrenada]{.kicker}

<!--en:250e4d3a-->
Para medir hasta dónde se propagan los gradientes en el modelo de lenguaje con RNN entrenado en §{sec_rnn} ($d = 512, h = 128$, tasa de dropout de $0.5$ y umbral de recorte de gradientes $\theta = 1$), se ejecuta la pasada hacia adelante con 256 segmentos de validación de $L = 64$ tokens:

<!--en:627e7c1f-->
- **Medición aislada de la sensibilidad con un retardo de $k$ pasos:** Se toma la pérdida de entropía cruzada en la posición final $t = L$ y se propaga $\mathbf{G}_t$ hacia atrás 64 pasos mediante $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$, sin sumar las pérdidas de las salidas intermedias.

<!--en:7ca5c6b8-->
::: {.slide title="Atenuación del gradiente observada en la RNN entrenada"}

<!--en:84c7aa8a-->
[Resultados del experimento]{.kicker}

<!--en:2f5122d5-->
La gráfica de la media geométrica de la norma relativa del gradiente $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ en función del retardo $k \in \{0, \ldots, 63\}$ ayuda a explicar el horizonte corto observado en §{sec_rnn}.

<!--en:ae347504-->
- **Pesos grandes, desvanecimiento rápido:** Aunque $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$, la saturación de $\tanh$ reduce la derivada media a $\overline{1 - H^2} \approx 0.27$.

<!--en:9551ad91-->
- **$\approx 0.55\times$ por paso:** La norma del gradiente se reduce casi a la mitad en cada paso ($1.80 \times 0.27 \approx 0.49$). Cae **por debajo del $1\%$ en el retardo $k = 8$** y llega a $\sim 10^{-9}$ de su valor inicial en el retardo 32.

<!--en:8d6f10ae-->
- **Memoria efectiva corta:** En los retardos 2-4 se conserva el $10\text{--}35\%$ de la señal. Kneser–Ney también se satura en ese intervalo. Más allá del retardo 8, la contribución de esas posiciones al gradiente de $\mathbf{W}_{\textrm{hh}}$ es mínima.

<!--en:7e351ec2-->
::: {.slide title="Por qué el recorte de gradientes controla la explosión, pero no el desvanecimiento"}

<!--en:0b812df0-->
[Asimetría entre los dos problemas del gradiente]{.kicker}

<!--en:e9eb2e91-->
- **Qué corrige el recorte (picos del gradiente):** Si una trayectoria sin saturación da lugar a $\|\mathbf{g}\| \gg \theta$, multiplicar el gradiente por $\theta/\|\mathbf{g}\|$ limita el tamaño de paso a $\eta\theta$. Así se protege a los parámetros frente a una actualización desmesurada.

<!--en:3b61fa10-->
- **Qué no corrige el recorte (atenuación relativa):** Multiplicar la suma completa de gradientes $\mathbf{g}$ por un único escalar aplica el mismo factor a los términos con retardo $0$ y retardo $20$. La proporción $1 : 10^{-6}$ entre las señales de corto y largo alcance se mantiene.

<!--en:3bf611a7-->
::: {.slide title="Soluciones arquitectónicas: puertas y recurrencias lineales"}

<!--en:2e595180-->
[Avance del capítulo sobre modelos de espacio de estados]{.kicker}

<!--en:5bd64a85-->
Para evitar el desvanecimiento del gradiente, hay que rediseñar la transición de estado recurrente $g$ de modo que la matriz jacobiana entre pasos consecutivos $\mathbf{J}_t = \partial \mathbf{H}_t / \partial \mathbf{H}_{t-1}$ tenga valores propios cercanos a $1$ en las direcciones que conservan la memoria:

<!--en:d4306b64-->
| Familia de arquitecturas | Mecanismo principal de transición de estado | Comportamiento de las matrices jacobianas del estado respecto a la identidad ($\mathbf{J}_t \approx \mathbf{I}$) |

<!--en:4308db6a-->
| **RNN básica con $\tanh$ (§{sec_rnn})** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | $\mathbf{J}_t = \textrm{diag}(1 - \mathbf{H}_t^2)\mathbf{W}_{\textrm{hh}}^\top$ atenúa el gradiente cuando las unidades se saturan. En la RNN del experimento, el factor estimado por paso es de $\sim 0.5\times$ |

<!--en:2e2b0097-->
| **RNN con puertas (LSTM y GRU, sección «Redes recurrentes con puertas»)** | En la LSTM, actualización aditiva del estado de la celda $\mathbf{C}_t = \mathbf{F}_t \odot \mathbf{C}_{t-1} + \mathbf{I}_t \odot \tilde{\mathbf{C}}_t$ con puertas sigmoides aprendidas $\mathbf{F}_t \in (0, 1)^h$ | Cuando la puerta de olvido cumple $\mathbf{F}_t \approx \mathbf{1}$, el camino directo da $\partial \mathbf{C}_t / \partial \mathbf{C}_{t-1} = \textrm{diag}(\mathbf{F}_t) \approx \mathbf{I}$. Por ese camino el gradiente se propaga casi sin atenuarse |

<!--en:566c7afb-->
| **Modelos estructurados de espacio de estados (SSM / RNN lineales, secciones «Recurrencias lineales» y «Modelos de espacio de estados»)** | Recurrencia lineal del estado $\mathbf{h}_t = \mathbf{A}\mathbf{h}_{t-1} + \mathbf{B}\mathbf{x}_t$ con capas de lectura no lineales | Elimina por completo la saturación de $\tanh$ en la recurrencia y restringe los valores propios de $\mathbf{A}$ al disco unidad ($|\lambda_i| \le 1$) |

<!--en:6830b809-->
::: {.slide title="Costo de la BPTT en memoria y cómputo para una secuencia completa"}

<!--en:1076c29f-->
[Cuello de botella del sistema al procesar secuencias largas]{.kicker}

<!--en:e83275d1-->
- **La memoria de activaciones crece linealmente con $T$ ($O(Tbh)$):** La pasada hacia atrás en el paso $t$ requiere tanto $\mathbf{H}_t$ (para calcular $1 - \mathbf{H}_t^2$) como $\mathbf{H}_{t-1}$ (para calcular $\mathbf{H}_{t-1}^\top \mathbf{G}_t$). La diferenciación automática en modo inverso debe conservar los $T$ estados en la VRAM hasta que termine el barrido hacia atrás.

<!--en:29396e09-->
- **La latencia de cada actualización crece como $O(T)$:** Aplicar la BPTT completa a *The Time Machine* ($T = 65{,}741$ tokens) requeriría $65{,}741$ pasos hacia adelante y $65{,}741$ pasos hacia atrás para **una sola actualización de los pesos**.

<!--en:4801353c-->
::: {.slide title="BPTT truncada: desvinculación del estado entre segmentos"}

<!--en:60f8f826-->
[Límites de memoria y cálculo por actualización]{.kicker}

<!--en:957d7954-->
La **retropropagación truncada a través del tiempo (TBPTT)** divide una secuencia larga en segmentos de longitud fija $T_0$ (p. ej., $T_0 = 32$ tokens) y detiene la pasada hacia atrás en cada límite entre segmentos:

<!--en:d7729d4b-->
- **El estado avanza y el gradiente se detiene en el límite:** Al procesar segmentos contiguos, el estado final $\mathbf{H}_{T_0}$ se usa como estado inicial del segmento siguiente después de **desvincularlo** del grafo de diferenciación automática (lo que detiene su gradiente).

<!--en:81dfcba7-->
- **Memoria de $O(T_0 bh)$ y actualizaciones frecuentes:** La diferenciación automática libera el grafo de cálculo de cada segmento en cuanto termina la actualización correspondiente. Así, solo hace falta guardar $T_0$ estados.

<!--en:dda28e5c-->
::: {.slide title="Compromisos estadísticos al elegir el horizonte de truncamiento"}

<!--en:2f19acaa-->
[Qué se pierde con el truncamiento]{.kicker}

<!--en:3e5ef95a-->
Al truncar la retropropagación a ventanas de longitud $T_0$, se limita la memoria y se pueden barajar los minilotes en paralelo, a costa de la asignación de crédito a larga distancia mediante el gradiente:

<!--en:c7e246ec-->
- **Horizonte máximo de asignación de crédito de $T_0$ pasos:** En un segmento de longitud $T_0 = 32$, el gradiente de la pérdida en la posición $j \in \{1, \ldots, 32\}$ retrocede $j - 1$ pasos dentro del segmento (como máximo $31$ pasos, $15.5$ en promedio) y **nunca cruza el límite donde se desvinculó el estado** para llegar al segmento anterior.

<!--en:8fb22010-->
- **Ventanas con estado inicial cero frente a procesamiento continuo con desvinculación:** En §{sec_rnn}, `d2l.TimeMachine` muestreó ventanas barajadas de 32 tokens con estado inicial $\mathbf{H}_0 = \mathbf{0}$ y se trataron los minilotes como independientes e idénticamente distribuidos (i.i.d.) para el SGD. El procesamiento continuo con estado transmite $\mathbf{H}_{T_0}$ al segmento siguiente para conservar el contexto durante la inferencia y sigue bloqueando los gradientes en el límite de $T_0$ pasos.

<!--en:9a9cb213-->
- **¿Qué horizonte limita primero el aprendizaje?** En la RNN básica con $\tanh$, la norma del gradiente ya cae por debajo del $1\%$ de su valor inicial con un retardo de $k = 8 \ll T_0 = 32$. El producto de las matrices jacobianas de la celda atenúa el gradiente mucho antes de que la ventana de 32 tokens limite su propagación.

<!--en:ed072157-->
::: {.slide title="Repaso de conceptos: matrices jacobianas, recorte de gradientes y desvinculación del grafo en la BPTT"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:de28a550-->
Comprobar lo aprendido sobre las potencias de matrices, la desvinculación del grafo y el horizonte del gradiente:

<!--en:83dedc98-->
1. **Sensibilidad a lo largo de una ventana de 32 tokens:** En una RNN lineal con una ventana de $T_0 = 32$ tokens, ¿cuántas matrices jacobianas entre pasos consecutivos separan la pérdida final en $t = 32$ del estado inicial $\mathbf{H}_1$? En una dirección propia dominante, ¿por qué factor se multiplica la sensibilidad si $\rho(\mathbf{W}_{\textrm{hh}}) = 0.9$? ¿Y si $\rho(\mathbf{W}_{\textrm{hh}}) = 1.1$?

<!--en:6e08b242-->
2. **Error al omitir la desvinculación:** Se entrena una RNN en una GPU con 1000 segmentos consecutivos de 32 tokens. Se pasa `state` del segmento $s$ al segmento $s+1$, pero se omite al final de cada segmento la operación que desvincula `state` y detiene así su gradiente. ¿Qué ocurre con el consumo de memoria de la GPU y con el tiempo de la pasada hacia atrás en cada segmento $s = 1, 2, 3, \ldots$?

<!--en:41775312-->
3. **Ampliación de la ventana en una RNN básica:** Si se vuelve a entrenar la RNN básica con $\tanh$ de §{sec_rnn} con `num_steps = 128` en lugar de `num_steps = 32`, ¿seguirá bajando la curva de pérdida de validación por posición después del token 3? ¿Por qué?

<!--en:c48c9bf0-->
::: {.slide title="Repaso de conceptos: matrices jacobianas, recorte de gradientes y desvinculación del grafo en la BPTT (respuestas)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:85faa7e0-->
1. **$31$ matrices jacobianas:** En una dirección propia dominante, con $\rho = 0.9$ el factor es $0.9^{31} \approx 0.038$ (se pierde el $96\%$). Con $\rho = 1.1$, es $1.1^{31} \approx 19.2$. Al variar $\rho$ en $\pm 10\%$ respecto a $1.0$, las normas del gradiente en esa dirección para la ventana de 32 pasos difieren por un factor de **$500\times$**.

<!--en:c0b51654-->
2. **Crecimiento ilimitado del grafo hasta agotar la memoria (OOM):** Sin la desvinculación, el segmento $s$ sigue conectado a los grafos computacionales de todos los segmentos anteriores $1, \ldots, s-1$. Si se conserva el grafo para volver a recorrerlo, el tiempo de la pasada hacia atrás y el consumo de memoria de la GPU crecen linealmente con cada segmento, como $O(s \cdot T_0)$, hasta que se agota la memoria durante la pasada hacia atrás.

<!--en:8593d284-->
3. **No, si se mantiene la atenuación medida:** Con un factor de $\approx 0.55$ por paso, la norma del gradiente cae por debajo del $1\%$ de su valor inicial en 8 pasos, independientemente de la longitud de la ventana. Si ese factor se mantiene al ampliar la ventana $T_0$ ($32 \to 128$), la ampliación no aporta ninguna señal de gradiente aprovechable a larga distancia.

<!--en:e91860ab-->
::: {.slide title="Resumen: retropropagación a través del tiempo (BPTT)"}

<!--en:408fcbdb-->
[Puntos clave de la sección]{.kicker}

<!--en:45722085-->
| Concepto o mecanismo | Expresión matemática | Escala o comportamiento asintótico | Consecuencia práctica |

<!--en:7a492e95-->
| **Recurrencia lineal hacia atrás** | $\mathbf{G}_t = \nabla_{\mathbf{O}_t} L\,\mathbf{W}_{\textrm{hq}}^\top + \mathbf{G}_{t+1}\mathbf{W}_{\textrm{hh}}^\top$ | Barrido hacia atrás de costo $O(T)$ ($1$ GEMM recurrente por paso) | Diferenciación automática exacta en modo inverso sobre el grafo desenrollado |

<!--en:411a1b53-->
| **Desarrollo de la recurrencia para un retardo de $k$ pasos** | $\mathbf{G}_t = \sum_{j=t}^T \nabla_{\mathbf{O}_j} L\,\mathbf{W}_{\textrm{hq}}^\top (\mathbf{W}_{\textrm{hh}}^\top)^{j-t}$ | $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho(\mathbf{W}_{\textrm{hh}})^k$ | $\rho < 1 \implies$ desvanecimiento del gradiente, $\rho > 1 \implies$ explosión del gradiente |

<!--en:629e20c2-->
| **BPTT no lineal con $\tanh$** | $\mathbf{G}_{t-1} = \nabla_{\mathbf{O}_{t-1}} L\,\mathbf{W}_{\textrm{hq}}^\top + (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ | Factor de atenuación medido de $\approx 0.55$ por paso (estimación aproximada de $\overline{(1 - H^2)}\,\rho \approx 0.49$) | La norma del gradiente cae por debajo del $1\%$ de su valor inicial en $\sim 8$ pasos pese a que $\rho \approx 1.8$ |

<!--en:d8f2b09c-->
| **Gradientes de los parámetros compartidos** | $\nabla_{\mathbf{W}_{\textrm{hh}}} L = \sum_{t=1}^T \mathbf{H}_{t-1}^\top \mathbf{G}_t$, $\nabla_{\mathbf{W}_{\textrm{xh}}} L = \sum_{t=1}^T \mathbf{X}_t^\top \mathbf{G}_t$ | Suma de $T$ productos matriciales, cada uno con un producto exterior por secuencia del minilote. Se requiere almacenar $\mathbf{H}_{1:T}$ | Cuando el gradiente se desvanece, predominan los términos con retardos cortos ($j - t \le 3$) |

<!--en:a5323c02-->
| **Recorte de gradientes por norma global** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | Un mismo factor escalar para toda la suma $\mathbf{g}$ | Limita los picos de las actualizaciones y conserva la proporción entre las contribuciones de retardos cortos y largos |

<!--en:4adf1b16-->
| **BPTT truncada (`detach`)** | Detención del gradiente en los límites entre segmentos de longitud $T_0$ | Limita el uso de memoria a $O(T_0 bh)$ por actualización | Horizonte de asignación de crédito limitado a $k < T_0$. El truncamiento es imprescindible para secuencias largas |
