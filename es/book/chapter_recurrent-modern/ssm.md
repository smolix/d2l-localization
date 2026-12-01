<!--en:e79c11de-->
# Modelos de espacio de estados

<!--en:2ee9485f-->
¿Cuánto tiempo debe durar un recuerdo? El sujeto de una oración importa durante unas pocas palabras, el tema de un párrafo durante unos cientos de palabras y la identidad de un personaje durante toda la novela. En principio, la minGRU de la :numref:`sec_linear-recurrence` puede aprender cualquiera de estas escalas temporales, pero sus puertas parten de valores cercanos a $\sigma(0) = 1/2$. Eso corresponde a una semivida (en inglés, half-life) de un paso. Para retener un símbolo durante 1000 pasos se necesita un factor de decaimiento cercano a $0.999$ (una semivida de 693 pasos). Si retropropagamos un gradiente a través de 1000 pasos con factores de decaimiento iniciales de $1/2$, su magnitud se multiplica por $2^{-1000}$. En precisión simple, este factor se redondea a cero por subdesbordamiento. Inicializar todas las puertas de la misma manera tampoco proporciona a cada canal un conjunto variado de escalas temporales desde el principio.

<!--en:74f4035f-->
Los sistemas dinámicos en tiempo continuo ofrecen una forma natural de parametrizar el decaimiento en múltiples escalas temporales. En un *modelo de espacio de estados* (en inglés, state space model, SSM), la memoria de cada canal se representa mediante un banco de ecuaciones diferenciales lineales en tiempo continuo con distintas tasas de decaimiento. Muestreamos el sistema con un tamaño de paso $\Delta$. Al discretizarlo, obtenemos una recurrencia lineal en la que el producto de la tasa de decaimiento del estado y el tamaño de paso del canal determina el factor de decaimiento por paso. Así podemos dotar a cada canal de $N$ escalas temporales con semividas que abarcan un amplio intervalo desde la inicialización. También podemos evaluar en paralelo la dinámica invariante en el tiempo como una convolución causal mediante la transformada rápida de Fourier (en inglés, fast Fourier transform, FFT). A continuación deducimos la discretización exacta mediante retención de orden cero (en inglés, zero-order hold, ZOH) e implementamos la capa diagonal S4D de :citet:`Gu.Gupta.Goel.Re.2022`. Con una tarea de recuerdo diferido con un retardo de 1000 pasos, comprobamos si la inicialización con múltiples escalas temporales es el factor decisivo para la memoria a largo plazo.

<!--en:3e48283b-->
## Del tiempo continuo a una recurrencia

<!--en:527c09ea-->
### Dinámica en tiempo continuo

<!--en:e642048b-->
Partamos de un estado escalar $h(t)$ que decae a una tasa $\lambda$ bajo la acción de una señal de entrada $x(t)$:

<!--en:6c79490d-->
Si $x(t) = 0$, la solución es $h(t) = e^{\lambda t} h(0)$. La estabilidad asintótica requiere $\lambda < 0$. En ese caso, $h(t)$ decae exponencialmente hasta cero. Con $\lambda = -1$, queda una fracción $e^{-1} \approx 0.37$ del valor inicial tras una unidad de tiempo continuo. En cambio, con $\lambda > 0$, la magnitud de un estado inicial distinto de cero crece sin límite. Es importante distinguir las dos escalas. La tasa de decaimiento $\lambda$ se expresa *por unidad de tiempo*, no por paso de la secuencia de tokens.

<!--en:99e10c8a-->
Un *modelo de espacio de estados* (SSM) generaliza la :eqref:`eq_ssm_scalar` al caso de dimensión $N$. El vector de estado $\mathbf{h}(t) \in \mathbb{R}^N$ evoluciona bajo la acción de una entrada escalar $x(t)$ y se proyecta para obtener una salida escalar $y(t)$:

<!--en:f3fe1487-->
donde $\mathbf{B} \in \mathbb{R}^N$ proyecta la entrada en el espacio de estados y la *matriz de estado* $\mathbf{A} \in \mathbb{R}^{N \times N}$ determina la evolución del estado. El operador de lectura $\mathbf{C} \in \mathbb{R}^{1 \times N}$ proyecta el estado en la salida y $D \in \mathbb{R}$ es una conexión de salto directa.

<!--en:2ff4dddd-->
Tomamos una matriz diagonal $\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$. Así, la :eqref:`eq_ssm_cont` se reduce a $N$ copias independientes de la :eqref:`eq_ssm_scalar`. Los estados evolucionan a tasas $\lambda_1, \ldots, \lambda_N$ y se combinan linealmente mediante $\mathbf{C}$. Con una matriz $\mathbf{A}$ densa, el costo es de $O(N^2)$ por paso y de $O(N^3)$ por combinación en un barrido asociativo. Con una matriz $\mathbf{A}$ diagonal, bastan $O(N)$ operaciones escalares en cada caso. En el campo de los números complejos, casi toda matriz es diagonalizable y $\mathbf{B}, \mathbf{C}$ absorben el cambio a la base de vectores propios. Por tanto, la estructura diagonal conserva casi toda la capacidad expresiva :cite:`Gu.Gupta.Goel.Re.2022`. Al usar tasas *reales* $\lambda_n < 0$, prescindimos de los modos oscilatorios ($\lambda = -\alpha + i\omega$, que estudiaremos en los ejercicios). A cambio, toda la aritmética es real.

<!--en:53018e88-->
Una capa SSM procesa una secuencia de vectores de entrada de dimensión $d$ con un sistema de $N$ estados de este tipo por cada coordenada (*canal*). Los sistemas funcionan de forma independiente. En total, el estado de la capa contiene $d \times N$ números, es decir, $N$ veces la cantidad que contiene el estado de una minGRU de anchura $d$.

<!--en:4dd71554-->
### Discretización

<!--en:964492d5-->
Para aplicar la :eqref:`eq_ssm_cont` a una secuencia discreta de tokens, muestreamos el sistema con un tamaño de paso $\Delta$. Así, el paso $t$ corresponde al instante $t\Delta$ en tiempo continuo. Si mantenemos la entrada en un valor constante $x_t$ durante el intervalo $((t-1)\Delta, t\Delta]$ (supuesto de *retención de orden cero* o ZOH), podemos integrar la :eqref:`eq_ssm_scalar` de forma exacta. Como $\frac{\textrm{d}}{\textrm{d}t}(h + x_t/\lambda) = \lambda(h + x_t/\lambda)$, el estado desplazado $h + x_t/\lambda$ se multiplica por $e^{\Delta\lambda}$ en un paso. Por tanto, $h_t + x_t/\lambda = e^{\Delta\lambda}(h_{t-1} + x_t/\lambda)$. Al reagrupar los términos, obtenemos la recurrencia lineal discreta exacta:

<!--en:7e0658bd-->
Cuando $\lambda = -1$, se cumple $\bar{b} = 1 - \bar{a}$. La :eqref:`eq_zoh` se convierte entonces en la combinación convexa $h_t = \bar{a}\, h_{t-1} + (1 - \bar{a})\, x_t$. Coincide con la actualización de la GRU mínima (:numref:`subsec_mingru`), con $\bar{a} = e^{-\Delta}$ como puerta de retención del estado anterior. El tamaño de paso $\Delta$ controla directamente la duración de la memoria. Para $\lambda = -1$, con $\Delta = 0.01$ se obtiene $\bar{a} = 0.990$ (una semivida de 69 pasos), con $\Delta = 0.1$ se obtiene $\bar{a} = 0.905$ (una semivida de 7 pasos) y con $\Delta = 1$ se obtiene $\bar{a} = 0.37$.

<!--en:3b561892-->
La parametrización $\lambda = -e^\theta < 0$ con $\Delta > 0$ garantiza que $\bar{a} = e^{\Delta\lambda} \in (0, 1)$, al igual que en una puerta sigmoide. La novedad está en la forma factorizada de la semivida $\ln 2 / (\Delta|\lambda|)$ (:numref:`fig_ssm_discretization`). Las $N$ tasas $\lambda_1, \ldots, \lambda_N$ asignan a los estados de un canal distintas escalas temporales relativas. El tamaño de paso $\Delta$, común a todo el canal, dilata o comprime las $N$ escalas a la vez.

<!--en:ef08f5bb-->
![La retención de orden cero convierte una tasa real $\lambda < 0$ en un factor de decaimiento por paso $\bar{a} = e^{-\Delta|\lambda|}$ que solo depende del producto $\Delta|\lambda|$. Las etiquetas indican la semivida en pasos, $\ln 2 / (\Delta|\lambda|)$. La franja sombreada muestra el intervalo que abarca la inicialización de S4D, con $\Delta$ entre 0.001 y 0.1 y $|\lambda|$ entre 1 y 16.](../img/mdl-modernrnn-discretization.svg)

<!--en:a8e4daf6-->
Si la matriz $\mathbf{A}$ es diagonal, la retención de orden cero (ZOH) se aplica elemento a elemento. Así obtenemos $\bar{a}_n = e^{\Delta \lambda_n}$ y $\bar{b}_n = (e^{\Delta \lambda_n} - 1) b_n / \lambda_n$. Calculamos este último coeficiente con `expm1` para evitar la cancelación catastrófica cuando $\Delta\lambda_n$ es pequeño en valor absoluto. Para la exponencial de una matriz densa, $\bar{\mathbf{A}} = e^{\Delta\mathbf{A}}$, véase la :numref:`subsec_mdl-ode-driven-linear`.

<!--en:775ff312-->
La variante de S4D con valores reales inicializa las tasas con $\lambda_n = -n$ para $n = 1, \ldots, N$ (la diagonal de la matriz de proyección de Legendre de HiPPO :cite:`Gu.Dao.Ermon.ea.2020`). Para cada canal, extrae el tamaño de paso $\Delta$ de una distribución loguniforme en $[0.001, 0.1]$. Con $N = 16$, las semividas iniciales van de menos de medio paso ($\Delta = 0.1, \lambda = -16$) a 693 pasos ($\Delta = 0.001, \lambda = -1$). Así cubren la banda sombreada de la :numref:`fig_ssm_discretization` antes del primer paso de gradiente.

<!--en:cce5006f-->
### Forma convolucional

<!--en:b85c3a7c-->
Cuando $\bar{a}_n$, $\bar{b}_n$ y $\mathbf{C}$ no varían con la posición $t$ del token, el sistema es *lineal e invariante en el tiempo* (en inglés, linear time-invariant, LTI). Al desenrollar la :eqref:`eq_zoh` a partir de $\mathbf{h}_0 = \mathbf{0}$, vemos que el estado $n$ acumula $\sum_{k \ge 0} \bar{a}_n^k \bar{b}_n x_{t-k}$. La matriz de lectura $\mathbf{C}$ suma las contribuciones de los $N$ estados y da lugar a una sola *convolución causal*:

<!--en:119e6caa-->
La respuesta al impulso de cada canal, $\mathbf{K} = (K_0, K_1, \ldots)$, es una combinación lineal de $N$ exponenciales decrecientes. Por tanto, un SSM invariante en el tiempo admite tres representaciones equivalentes (:numref:`fig_ssm_views`):

<!--en:bed05dd0-->
1. **Ecuación diferencial ordinaria en tiempo continuo** (en inglés, ordinary differential equation, ODE), cuyos parámetros especifican las tasas de decaimiento y los tamaños de paso.

<!--en:1fc07a07-->
2. **Recurrencia discreta**, que se usa en la generación autorregresiva con tiempo de cálculo y tamaño de estado $O(1)$ por token.

<!--en:51f52739-->
3. **Convolución causal**, que se evalúa en las $T$ posiciones de entrenamiento con $O(T \log T)$ operaciones mediante la transformada rápida de Fourier (FFT). S4 :cite:`Gu.Goel.Re.2022` utilizó esta representación convolucional para resolver el benchmark Path-X de 16 384 pasos. La representación convolucional requiere una dinámica invariante en el tiempo, mientras que el barrido paralelo de la :numref:`sec_linear-recurrence` funciona incluso cuando los factores de decaimiento varían de un token a otro.

<!--en:615bdadf-->
![Tres representaciones de un mismo modelo de espacio de estados. A la izquierda, el estado en tiempo continuo responde a un pulso de entrada. En el centro, el sistema discretizado es una recurrencia lineal con un paso por token. A la derecha, al desenrollar la recurrencia, el mismo sistema toma la forma de una convolución causal cuyo núcleo es la respuesta a un solo pulso.](../img/mdl-modernrnn-ssm-views.svg)

<!--en:fce48777-->
### Escalas temporales y núcleos aprendidos

<!--en:f87a2adf-->
Si podemos ajustar los sesgos iniciales de las puertas de una minGRU para reproducir los factores de decaimiento de S4D, ¿qué aporta un SSM diagonal con varios estados? En primer lugar, cada canal tiene un único tamaño de paso $\Delta$ que modifica en la misma proporción las $N$ escalas temporales. En la :numref:`sec_mamba` haremos que ese tamaño de paso dependa de la entrada. En segundo lugar, al combinar $N$ estados mediante la matriz de lectura $\mathbf{C}$, cada canal puede dar forma a un núcleo de convolución (en inglés, kernel) $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$. Este núcleo es una suma de $N$ exponenciales en lugar de una única función monótona decreciente.

<!--en:cb864c26-->
¿Con qué precisión pueden $N$ exponenciales reales aproximar un núcleo de retardo no monótono? Supongamos que un canal necesita leer la entrada de hace 20 pasos. Consideremos dos núcleos posibles, uno con un pico estrecho ($K_{20} = 1$, cero en los demás retardos) y otro con una campana gaussiana suave centrada en el retardo 20. Con un solo estado ($N = 1$), el máximo siempre se alcanza en el retardo $0$. A continuación ajustamos por mínimos cuadrados los pesos de lectura $\mathbf{c}$ de $N \in \{1, 4, 16\}$ estados, con las tasas de S4D $\lambda_n = -n$ y un tamaño de paso fijo $\Delta = 0.05$. Examinamos tanto el error residual relativo $\|\mathbf{K} - \textrm{target}\| / \|\textrm{target}\|$ como la magnitud de los pesos de lectura necesarios $|\mathbf{c}|_\infty$.

<!--en:6c5e8e17-->
Con $N = 1$, el núcleo alcanza su máximo en el retardo 0 y no se aproxima bien a ninguno de los dos núcleos objetivo. Con $N = 16$, el máximo se desplaza al retardo 20. El ajuste a la campana suave tiene un error relativo de 0.03, mientras que la aproximación al pico estrecho sigue siendo deficiente (error de 0.89). Sin embargo, observemos `|c|`. Para lograr ese ajuste con exponenciales reales se necesitan pesos de lectura de magnitud cercana a $10^{11}$ y de signos alternos, cuyas contribuciones casi se cancelan. Esto se debe a que las exponenciales reales $e^{-n\Delta k}$ forman una base muy mal condicionada. Si los pesos iniciales son del orden de la unidad, el descenso de gradiente no puede alcanzar ese grado de cancelación. Por eso, los núcleos de los SSM con valores reales se limitan a promediar la entrada en ventanas temporales amplias. En cambio, las tasas complejas oscilatorias $\lambda = -\alpha + i\omega$ proporcionan una base ortogonal similar a la de Fourier (véase el ejercicio 3).

<!--en:8b3a515e-->
## Una capa diagonal de espacio de estados

<!--en:8533ca20-->
### La capa S4D

<!--en:68f9d1f9-->
La capa `S4D` mantiene $N$ estados reales por cada uno de sus $d$ canales. Parametriza las tasas de decaimiento como $\lambda_n = -e^{\theta_n} < 0$ (`log_neg_rate`) y los tamaños de paso mediante `log_dt`. Fija $\mathbf{B} = \mathbf{1}$ porque solo el producto $b_n c_n$ interviene en la :eqref:`eq_ssm_kernel` y la matriz $\mathbf{C}$ se aprende durante el entrenamiento. Calcula $(\bar{\mathbf{a}}, \bar{\mathbf{b}})$ en `discretize` mediante la :eqref:`eq_zoh`.

<!--en:25cd3c62-->
Durante el entrenamiento, la pasada hacia adelante construye para cada canal el núcleo de longitud $T$ de la :eqref:`eq_ssm_kernel`. Para calcular la convolución causal mediante la FFT, aplica relleno con ceros (en inglés, zero padding) hasta alcanzar una longitud de $2T$. Así se evita que la periodicidad de la convolución circular haga que las contribuciones del final se sumen a las primeras salidas.

<!--en:e7479483-->
Durante la generación autorregresiva, `step` actualiza el estado recurrente, de tamaño $d \times N$, al procesar un token. La actualización lleva un tiempo $O(dN)$ y usa memoria constante.

<!--en:457429a8-->
Comprobemos que la convolución mediante FFT, el barrido paralelo con `linear_scan` y la evaluación paso a paso con `step` dan el mismo resultado dentro de la tolerancia de la aritmética de punto flotante de precisión simple.

<!--en:452fa502-->
Los resultados de las tres representaciones coinciden con diferencias del orden de $\sim 10^{-7}$. En las capas LTI, la convolución mediante FFT evita materializar el tensor intermedio de estados de cuatro dimensiones $(B, T, d, N)$ para todo el lote (en inglés, batch). Solo necesita el tensor de potencias de forma $(d, N, T)$ con el que se calcula el núcleo.

<!--en:9ba405fa-->
### Recuerdo a largo plazo

<!--en:f96efe62-->
Para comprobar si las escalas temporales iniciales determinan la memoria a largo plazo, retomamos el benchmark de recuerdo diferido de la :numref:`sec_lstm` con retardos de $T = 100$ y $T = 1{,}000$ pasos. Usamos tokens de relleno en blanco idénticos (`blank_fillers=True`) para que la tarea mida cuánto tiempo se conserva la información. El filtrado de tokens por su contenido se estudia en la :numref:`sec_mamba`.

<!--en:574f60f4-->
Comparamos cuatro configuraciones que cruzan dos tipos de capa con dos configuraciones de escalas temporales iniciales (:numref:`fig_ssm-recall-design`):

<!--en:d46724b2-->
1. **`minGRU` con la configuración predeterminada**, con puertas cuyos valores iniciales son cercanos a $1/2$.

<!--en:f95d7602-->
2. **`S4D` con la configuración predeterminada** ($d = 64, N = 16$, $\Delta \in [0.001, 0.1]$, semividas de hasta 693 pasos).

<!--en:7a3b1b74-->
3. **`S4D, short timescales`**, que se inicializa con $\Delta \in [0.1, 1.0]$ para que ninguna semivida inicial supere los 7 pasos.

<!--en:eecfeee3-->
4. **`minGRU, S4D timescales`**, cuyos sesgos de la puerta de actualización se inicializan mediante `init_timescales` de modo que $\sigma(b) = e^{-\Delta}$ con $\Delta \in [0.001, 0.1]$ ($b = -\log(e^\Delta - 1)$). Así, el factor de decaimiento inicial de cada puerta coincide con el del estado más lento del canal correspondiente de S4D.

<!--en:5fe7d3d1-->
![Las cuatro configuraciones del experimento de recuerdo a largo plazo combinan dos tipos de capa (minGRU y S4D) con escalas temporales iniciales cortas o largas. Cada celda indica la semivida del estado más lento en la inicialización y la fracción del valor almacenado que ese estado conserva tras un retardo de 1000 pasos. Si las escalas temporales determinan el resultado, las diferencias aparecerán entre las columnas. Si lo determina el tipo de capa, aparecerán entre las filas.](../img/mdl-modernrnn-recall-grid.svg)

<!--en:0ccbeca0-->
Entrenamos cada modelo con dos semillas aleatorias mediante `d2l.train_delayed_recall` (1500 pasos de Adam con una tasa de aprendizaje de $3 \times 10^{-3}$). Para las dos variantes de S4D, también imprimimos la semivida del estado más lento, $\ln 2 / \min_{d,n}(\Delta|\lambda_n|)$, al terminar el entrenamiento.

<!--en:c35c7df7-->
En ambos tipos de capa, la exactitud sigue el patrón de las escalas temporales iniciales. Para $T = 1{,}000$, tanto `S4D` como `minGRU, S4D timescales` alcanzan una exactitud del 100 % en todas las ejecuciones. En cambio, `minGRU` con la configuración predeterminada y `S4D, short timescales` se mantienen en el nivel del azar ($0.12$). ¿Por qué funciona `S4D, short timescales` con $T = 100$? Aunque la semivida inicial máxima es de 7 pasos, tras 99 pasos aún queda una fracción $e^{-0.1 \times 99} \approx 5 \times 10^{-5}$ de la señal. Esta fracción supera la precisión relativa de float32. En el experimento, el gradiente basta para que Adam prolongue la semivida máxima hasta situarla entre 100 y 200 pasos. Sin embargo, tras 999 pasos solo queda una fracción $e^{-100} \approx 10^{-44}$ de la señal. En este caso, la semivida máxima se mantiene cerca de 7 pasos.

<!--en:d5817aad-->
La dinámica invariante en el tiempo tiene una limitación fundamental. A un retardo $k$, todos los tokens reciben el mismo peso $K_k$, tanto si son símbolos relevantes como si son tokens de relleno sin información. En la :numref:`sec_mamba` combinaremos el banco de estados de S4D, con sus múltiples escalas temporales, y la selección basada en el contenido. Para ello, haremos que el tamaño de paso $\Delta_t$ dependa del token de entrada.

<!--en:30ac03ff-->
## Resumen

<!--en:d59e130a-->
Consideremos un modelo diagonal de espacio de estados en tiempo continuo $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$ con tasas de decaimiento $\lambda_n < 0$. Al discretizarlo mediante retención de orden cero con tamaño de paso $\Delta$, obtenemos una recurrencia lineal con factores de decaimiento $\bar{a}_n = e^{\Delta\lambda_n}$ y semividas $\ln 2 / (\Delta|\lambda_n|)$. Inicializamos las tasas con $\lambda_n = -n$ y extraemos $\Delta$ de una distribución loguniforme en $[0.001, 0.1]$. Así, cada canal de `S4D` dispone de $N$ estados que decaen exponencialmente, con semividas que van de menos de un paso a casi 700 pasos. Como sus parámetros son invariantes en el tiempo, podemos evaluar `S4D` de dos formas equivalentes. Durante la inferencia usamos una recurrencia con un estado de tamaño $O(1)$ y durante el entrenamiento calculamos una convolución causal mediante la FFT. En la tarea de recuerdo diferido a 1000 pasos, el factor decisivo para el aprendizaje es empezar con escalas temporales largas, ya sea al inicializar `S4D` o al reproducir esas escalas mediante los sesgos de las puertas de `minGRU`. Aun así, una dinámica fija no puede ignorar de forma selectiva las entradas irrelevantes.

<!--en:2294243a-->
## Ejercicios

<!--en:92b9e130-->
1. [code] **Reglas de discretización.** La retención de orden cero es una de las formas de convertir la :eqref:`eq_ssm_scalar` en una recurrencia. El método de Euler explícito usa $\bar{a} = 1 + \Delta\lambda$, el de Euler implícito usa $\bar{a} = 1/(1 - \Delta\lambda)$ y la regla bilineal usa $\bar{a} = (1 +
   \Delta\lambda/2)/(1 - \Delta\lambda/2)$. En la :numref:`sec_mdl-stiffness-implicit` se estudian los dos métodos de Euler para resolver una ecuación diferencial.
    1. Para cada regla, determine los tamaños de paso $\Delta$ para los que todo $\lambda < 0$ da como resultado $|\bar{a}| < 1$. ¿Qué regla puede volver inestable un sistema continuo estable?
    1. Demuestre que el método de Euler implícito con $\lambda = -1$ da la actualización $h_t =
       z h_{t-1} + (1 - z) x_t$ con $z = \sigma(-\log\Delta)$. Esta es la combinación que produce una GRU cuando la preactivación de su puerta de actualización es el logaritmo del tamaño de paso con signo cambiado.
    1. Simule la respuesta de cada regla a una entrada en escalón unitario para $\lambda = -1$ y $\Delta \in \{0.1, 1, 3\}$ y compárela con la solución exacta $1 - e^{-t}$.

<!--en:215647ef-->
1. [code] **Retardos y núcleos.** Use `fit_kernel` para estudiar qué tipos de memoria pueden representar $N$ exponenciales reales.
    1. Ajuste un pico unitario en cada uno de los retardos 5, 20 y 50 con $N = 16$ estados y $\Delta = 0.05$. ¿Cómo cambia el error con el retardo? Relacione su respuesta con las semividas del estado más lento y del más rápido.
    1. Ajuste el pico en el retardo 20 con tamaños de paso $\Delta$ entre 0.01 y 0.2. ¿Qué valor de $\Delta$ da el mejor ajuste? ¿Qué sugiere esto sobre cómo debería fijar una capa S4D entrenada el tamaño de paso de un canal que necesita conservar información durante un tiempo determinado?
    1. Ajuste $\mathbf{c}$ por descenso de gradiente a partir de cero (unos miles de pasos de Adam) en lugar de usar mínimos cuadrados. ¿Cuánto se acerca al error de mínimos cuadrados para la campana gaussiana? ¿Y para el pico? ¿Qué permiten predecir los pesos de los ajustes por mínimos cuadrados?

<!--en:f62ddc7b-->
1. [code] **Tasas complejas.** Un estado con tasa compleja $\lambda =
   -\alpha + i\omega$, con $\alpha > 0$, gira mientras disminuye su magnitud.
    1. Demuestre que la retención de orden cero da $\bar{a} = e^{-\alpha\Delta}
       e^{i\omega\Delta}$. Demuestre también que dos estados cuyas tasas, pesos de entrada y pesos de lectura son conjugados por pares aportan un núcleo real $K_k = r\,
       e^{-\alpha\Delta k} \cos(\omega\Delta k + \varphi)$ para ciertos valores de $r \ge 0$ y $\varphi$. ¿Cuántos parámetros reales tiene un par de este tipo? ¿Y un par de estados reales?
    1. ¿Qué núcleos pueden representar estos pares que no se puedan representar con tasas reales? Piense en una entrada que se repite con un periodo fijo.
    1. Modifique `fit_kernel` para que use las tasas complejas $\lambda_m = -1/2 + i\pi
       m$ para $m = 0, \ldots, N-1$ (la inicialización S4D-Lin de :citet:`Gu.Gupta.Goel.Re.2022`) y ajuste la parte real del núcleo. Para el pico en el retardo 20, compare el error y la magnitud de los pesos con los del ajuste con tasas reales. Explique la diferencia.

<!--en:f23f14ba-->
1. [code] **Convolución mediante la FFT.** En la pasada hacia adelante de `S4D` se rellenan con ceros la secuencia y el núcleo hasta alcanzar una longitud de $2T$ antes de aplicar la FFT.
    1. Elimine el relleno para que la FFT tenga longitud $T$ y compare las salidas con las de `step`. ¿Qué salidas son incorrectas? ¿Qué se les ha sumado?
    1. ¿Cuál es la longitud mínima que se debe alcanzar con el relleno para obtener la convolución causal exacta? ¿Por qué suelen redondear las implementaciones esa longitud hacia arriba hasta una potencia de dos?

<!--en:bb1cffb5-->
[Discusiones](https://d2l.discourse.group/t/36781)

<!--en:7e974109-->
Modelos estructurados de espacio de estados (S4D)<br>**dinámica en tiempo continuo · discretización con retención de orden cero · tres representaciones: ODE, recurrencia y convolución · inicialización con múltiples escalas temporales**

<!--en:7707b282-->
::: {.slide title="Por qué la memoria con múltiples escalas temporales necesita factores de decaimiento estructurados"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:c5811638-->
- **Tres órdenes de magnitud:** En el lenguaje, la sintaxis abarca 10 tokens, el tema de un párrafo se mantiene durante 200 tokens y una entidad sigue siendo relevante durante 1000 tokens o más.

<!--en:a8b45d49-->
- **Subdesbordamiento con sesgo cero:** Las puertas con valor $\sigma(0) = 0.5$ atenúan la señal a lo largo de 1000 pasos por un factor de $2^{-1000} = 0$ en `float32`.

<!--en:2b72389f-->
- **Banco estructurado de estados:** En un SSM en tiempo continuo, cada canal tiene $N$ tasas de decaimiento $\lambda_n = -n$, todas multiplicadas por un tamaño de paso $\Delta$ de distribución loguniforme.

<!--en:18322994-->
::: {.slide title="Modelos lineales de espacio de estados en tiempo continuo (formulación con ODE)"}

<!--en:921fe6a0-->
[Dinámica en tiempo continuo]{.kicker}

<!--en:99303edb-->
- **Estabilidad exponencial:** Las partes reales negativas $\textrm{Re}(\lambda_n) < 0$ garantizan que las soluciones homogéneas $e^{\lambda_n t}$ decaigan suavemente sin crecer de forma ilimitada.

<!--en:a4bb8231-->
- **Cuatro operadores:** Vector de escritura $\mathbf{B}$, matriz de estado $\mathbf{A} \in \mathbb{C}^{N \times N}$, operador de lectura $\mathbf{C}$ y conexión de salto directa $D$.

<!--en:6b9a2f12-->
::: {.slide title="Matrices de estado diagonales: N integradores con fuga por canal"}

<!--en:c7674127-->
[Estructura diagonal]{.kicker}

<!--en:2bdd717c-->
- **Banco desacoplado de costo $O(N)$:** Con la matriz diagonal $\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$, la ecuación diferencial ordinaria matricial de costo $O(N^2)$ se reduce a $N$ integradores escalares con fuga en paralelo por canal ($d \times N$ valores de estado en total).

<!--en:3eecd81a-->
- **Diagonal real frente a compleja:** Las tasas reales $\lambda_n = -e^{\theta_n}$ producen ventanas de decaimiento suave. Las tasas complejas añaden oscilaciones.

<!--en:6d2b3497-->
::: {.slide title="Discretización exacta mediante retención de orden cero (ZOH)"}

<!--en:9fe1a3e7-->
[De lo continuo a lo discreto]{.kicker}

<!--en:18a871ee-->
- **Retención de orden cero:** Al mantener constante la entrada $x(\tau) \equiv x_t$ en $((t-1)\Delta, t\Delta]$, se puede integrar la ecuación diferencial ordinaria lineal en forma cerrada.

<!--en:dfa42e42-->
- **Estabilidad numérica:** Calcular $\bar{b}$ con `expm1(dt * rate) / rate` para evitar la cancelación cuando $\Delta|\lambda| \ll 1$.

<!--en:d66403c7-->
::: {.slide title="El tamaño de paso Δ como puerta que dilata la escala temporal"}

<!--en:ab5225f7-->
[Tamaño de paso frente a puerta de actualización]{.kicker}

<!--en:6daaceda-->
- **Combinación convexa exacta ($\lambda = -1$):** La discretización por retención de orden cero coincide con la actualización de la GRU y la `minGRU`, con $\bar{a} = e^{-\Delta}$ como puerta de retención.

<!--en:5fbf05a1-->
- **Relación inversa entre el tamaño de paso y la escala temporal:** Al reducir $\Delta$ de $1.0$ a $0.001$, la semivida de la memoria en tiempo discreto pasa de $0.7$ a $693$ pasos.

<!--en:ec27d088-->
::: {.slide title="Semividas factorizadas y banda de inicialización de S4D"}

<!--en:0fbf111a-->
[Inicialización con múltiples escalas temporales]{.kicker}

<!--en:974aec87-->
- **Semivida factorizada:** Con $\lambda_n < 0$ y un tamaño de paso por canal $\Delta_c > 0$, la semivida del estado $(c, n)$ es
  $$\tau_{1/2}(c, n) = \frac{\ln 2}{\Delta_c\, |\lambda_n|}$$

<!--en:881bea9d-->
- **Inicialización de S4D con valores reales:** Se fija $\lambda_n = -n$ para $n = 1, \ldots, 16$ (la diagonal de la matriz de Legendre de HiPPO, Gu et al., 2020) y se extrae $\Delta_c$ de una distribución loguniforme en $[0.001, 0.1]$.

<!--en:46988ad1-->
- **Espectro en el paso 0:** Las semividas iniciales van de $\ln 2 / (0.1 \times 16) = \mathbf{0.43\text{ steps}}$ a $\ln 2 / (0.001 \times 1) = \mathbf{693\text{ steps}}$.

<!--en:ad169f10-->
::: {.slide title="Representación convolucional de los SSM invariantes en el tiempo"}

<!--en:78aa2b6e-->
[Dualidad de los sistemas LTI]{.kicker}

<!--en:affc721a-->
- **Filtro dado por la respuesta al impulso:** Cuando $(\bar{a}_n, \bar{b}_n, c_n)$ son invariantes en el tiempo, al desenrollar la recurrencia se obtiene el filtro causal $\mathbf{K}$ de longitud $T$.

<!--en:c821ec5e-->
- **Entrenamiento con FFT y $O(T \log T)$ operaciones:** Tras rellenar con ceros $\mathbf{X}$ y $\mathbf{K}$ hasta la longitud $2T$, se calculan las $T$ salidas en paralelo con `rfft` e `irfft`.

<!--en:a616463a-->
::: {.slide title="Tres representaciones de un sistema: ODE, recurrencia y convolución"}

<!--en:44822927-->
[Tres representaciones de un SSM]{.kicker}

<!--en:3511b1ee-->
| Representación | Forma matemática | Función principal en el aprendizaje profundo |

<!--en:411a20aa-->
| **1. Ecuación diferencial ordinaria en tiempo continuo** | $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$ | Inicialización con múltiples escalas temporales a partir de la dinámica ($\lambda_n, \Delta$) e invariancia respecto a la resolución |

<!--en:07755cb0-->
| **2. Recurrencia discreta** | $\mathbf{h}_t = \bar{\mathbf{a}} \odot \mathbf{h}_{t-1} + \bar{\mathbf{b}} x_t$ | Generación autorregresiva rápida de tokens con un estado de tamaño $O(1)$ y $O(dN)$ operaciones por token (`step`) |

<!--en:b43be6a6-->
| **3. Convolución causal** | $y = \mathbf{K} * x + D x$ | Entrenamiento paralelo de sistemas LTI con $O(Td\log T)$ operaciones mediante una FFT de longitud $2T$ tras rellenar con ceros |

<!--en:15d1b09d-->
::: {.slide title="Alcance y límites de la aproximación con N exponenciales reales"}

<!--en:3f6a346f-->
[Capacidad expresiva del núcleo y condicionamiento de la base]{.kicker}

<!--en:baa5f505-->
¿Puede la suma de $N$ exponenciales reales monótonas $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$ ($\lambda_n = -n, \Delta = 0.05$) alcanzar su máximo en el retardo $k = 20$ para leer un token anterior? Se ajustan los pesos $\mathbf{c} \in \mathbb{R}^N$ por mínimos cuadrados a dos perfiles: un **pico** estrecho en el retardo 20 y una **campana gaussiana** suave centrada en el mismo retardo 20:

<!--en:45106644-->
**Observar `bump |c|` ($\mathbf{8 \times 10^{10}}$):** Con $N = 16$ exponenciales reales, el ajuste por mínimos cuadrados de la campana centrada en el retardo 20 da un error de $0.03$. El ajuste requiere pesos de lectura de magnitud $\sim 10^{11}$ y signos alternos, cuyas contribuciones se cancelan entre sí en $10$ cifras significativas.

<!--en:43f24a52-->
::: {.slide title="El problema del mal condicionamiento de las bases de exponenciales reales"}

<!--en:482d49ef-->
[Por qué los SSM con valores reales promedian la entrada en ventanas temporales]{.kicker}

<!--en:7a421645-->
- **Mal condicionamiento de la matriz de Vandermonde:** Los modos reales $e^{-n\Delta k}$ decrecen de forma monótona. Para formar una campana en el retardo $k^*=20$, se deben restar curvas casi colineales con pesos de lectura tales que $\|\mathbf{c}\|_\infty \sim 10^{11}$.

<!--en:24d6c5c2-->
- **Tasas complejas conjugadas (`S4D-Lin`):** Con partes imaginarias en las tasas, $\lambda_m = -1/2 \pm i\pi m$, se obtienen cosenos amortiguados ortogonales $e^{-\Delta k/2}\cos(\omega_m \Delta k)$ que permiten ajustar picos retardados con pesos de magnitud $O(1)$.

<!--en:e3432875-->
::: {.slide title="Implementación de S4D: discretización, FFT y evaluación paso a paso"}

<!--en:4b336367-->
[Estructura del código de S4D]{.kicker}

<!--en:1745f88b-->
`S4D` usa `log_neg_rate` para parametrizar las tasas de decaimiento ($\lambda_n = -e^{\theta_n} < 0$) y `log_dt` para los tamaños de paso ($\Delta = e^\phi > 0$). Fija $\mathbf{B} = \mathbf{1}$ porque solo el producto $b_n c_n$ interviene en $K_k$. Admite tanto el entrenamiento mediante FFT como la generación con un estado de tamaño $O(1)$:

<!--en:24c722e9-->
- **Ahorro de memoria durante el entrenamiento de sistemas LTI:** Con la FFT solo se construye el tensor de potencias de forma $(d, N, T)$ una vez por lote. Así se evita almacenar el estado 4D de forma $(B, T, d, N)$ para todas las secuencias.

<!--en:1e976f6f-->
::: {.slide title="Equivalencia numérica de la convolución, el barrido y la evaluación paso a paso"}

<!--en:76eb996f-->
[Verificación de la capa S4D]{.kicker}

<!--en:15c10c38-->
El módulo `S4D` almacena `log_neg_rate` ($\lambda_n = -e^{\theta_n} < 0$), `log_dt` ($\Delta = e^{\phi} > 0$), el operador de lectura `C` y el coeficiente de la conexión directa `D`. Se fija $\mathbf{B} = \mathbf{1}$ porque solo el producto $b_n c_n$ interviene en $K_k$. Para $T = 50$ se comparan `forward` mediante FFT, `linear_scan` y `step` token a token:

<!--en:7342022b-->
Los tres algoritmos evalúan exactamente la misma función matemática. Sus resultados coinciden salvo por el redondeo de `float32` ($\sim 10^{-7}$).

<!--en:15881a62-->
::: {.slide title="Efectos por separado de las escalas temporales y de la arquitectura en el recuerdo diferido"}

<!--en:5fc3bff8-->
[Diseño del estudio de ablación controlado]{.kicker}

<!--en:04ba46d0-->
- **Matriz experimental 2×2:** En la tarea de recuerdo diferido se cruzan dos arquitecturas (`minGRU` con $N=1$ y `S4D` con $N=16$) con dos configuraciones de semividas iniciales (semivida máxima de $\le 7$ pasos o de $693$ pasos) para $T \in \{100, 1{,}000\}$.

<!--en:bda7ebd7-->
- **Transferencia de las escalas temporales de S4D a las puertas:** Al fijar $b_c = -\log(e^{\Delta_c} - 1)$, el valor inicial de la puerta de `minGRU`, $\sigma(b_c) = e^{-\Delta_c}$, reproduce el horizonte de memoria de S4D, de distribución loguniforme.

<!--en:27b81d22-->
::: {.slide title="Recuerdo diferido a 1000 pasos: el papel decisivo de las escalas temporales iniciales"}

<!--en:935fbeb2-->
[Resultados del recuerdo a largo plazo]{.kicker}

<!--en:1b486384-->
Exactitud en la prueba (nivel del azar $= 0.125$) y semivida máxima después del entrenamiento ($\ln 2 / \min(\Delta|\lambda_n|)$) con dos semillas aleatorias para $T = 100$ y $T = 1{,}000$:

<!--en:7ec9d66c-->
**Los resultados de los controles se invierten:** Para $T = 1{,}000$, `minGRU` con las escalas temporales iniciales de S4D alcanza una **exactitud de $1.00$**, mientras que la exactitud de `S4D` con escalas temporales iniciales cortas ($\le 7$ pasos) cae a **$0.12$ (nivel del azar)**.

<!--en:a5233211-->
::: {.slide title="Semivida inicial máxima de 7 pasos: ¿por qué basta a 100 pasos y falla a 1000?"}

<!--en:48906f30-->
[Alcance temporal del gradiente en punto flotante]{.kicker}

<!--en:56026645-->
Examinar las últimas filas de la tabla de resultados (`slowest half-life after training`):

<!--en:f90ef5bc-->
- **Con $T = 100$ (`S4D, short timescales` aprende):** Para la menor tasa inicial, $\Delta|\lambda_1| = 0.1$, el factor de atenuación inicial de la señal a lo largo de $99$ pasos de relleno es $e^{-0.1 \times 99} = e^{-9.9} \approx \mathbf{5 \times 10^{-5}}$. El valor $5 \times 10^{-5}$ supera ampliamente la precisión relativa de `float32` ($\sim 10^{-7}$). En el experimento, Adam recibe suficiente señal de gradiente para prolongar la semivida máxima de **$7$ pasos a unos $100$-$200$ pasos**.

<!--en:20ffc36d-->
- **Con $T = 1{,}000$ (`S4D, short timescales` se estanca):** En $999$ pasos, el factor de atenuación inicial es $e^{-0.1 \times 999} \approx \mathbf{4 \times 10^{-44}}$. Con una señal tan débil, la acumulación de gradientes en `float32` resulta insuficiente para modificar la semivida máxima, que permanece en **$7$ pasos**.

<!--en:f270d9d8-->
::: {.slide title="Limitación de los modelos LTI: pesos independientes del contenido"}

<!--en:3ad8870e-->
[De los sistemas LTI a la selectividad]{.kicker}

<!--en:2a010b17-->
¿Por qué se usaron *tokens de relleno en blanco idénticos* (`blank_fillers=True`) en la prueba de recuerdo diferido de S4D con un retardo de $1{,}000$ pasos?

<!--en:1d3ffda7-->
- **Pesos fijos para cada retardo:** En una convolución invariante en el tiempo $y_t = \sum_{k=0}^{t-1} K_k x_{t-k} + D x_t$, el peso $K_k$ depende **solo de la distancia $k$** y nunca del propio token $x_{t-k}$.

<!--en:1fa20c86-->
- **El filtro no puede ignorar el ruido del relleno ni adaptarse a retardos variables:** Si los tokens relevantes aparecen en posiciones impredecibles entre distintos tokens de relleno, cualquier filtro fijo $K_k$ mezcla los tokens objetivo y el ruido del relleno con pesos fijos.

<!--en:45663d15-->
**A continuación (§{sec_mamba} Modelos selectivos de espacio de estados):** Hacer que el tamaño de paso $\boldsymbol{\Delta}_t$, el vector de escritura $\mathbf{B}_t$ y el vector de lectura $\mathbf{C}_t$ dependan del token de entrada $\mathbf{x}_t$. Así se reúnen las múltiples escalas temporales del banco de estados de S4D y la selección basada en el contenido de las puertas de `minGRU`.

<!--en:c0622270-->
::: {.slide title="Repaso de conceptos: discretización con ZOH y relleno para la FFT"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:a3845fe0-->
Tres preguntas para comprobar lo aprendido sobre los modelos de espacio de estados en tiempo continuo:

<!--en:a5c7c573-->
1. Para un estado en tiempo continuo con tasa de decaimiento $\lambda = -2$, ¿qué tamaño de paso $\Delta$ da una semivida discreta de $500$ pasos, uno por token, con retención de orden cero?

<!--en:7a7bd16f-->
2. ¿Por qué `S4D.forward` rellena con ceros tanto la secuencia de entrada $\mathbf{X}$ como el núcleo $\mathbf{K}$ para pasar de la longitud $T$ a la longitud $2T$ antes de llamar a `rfft` e `irfft`?

<!--en:f044c02b-->
3. ¿Cómo se puede transferir el espectro inicial de factores de decaimiento de S4D, $\bar{a} = e^{-\Delta}$ ($\Delta \in [0.001, 0.1]$), al sesgo $b$ de una puerta de actualización sigmoide estándar $\sigma(b)$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:975df078-->
2. La multiplicación en el dominio de la frecuencia de la DFT calcula la **convolución circular** de período $N_{\text{FFT}}$. Sin relleno con ceros hasta una longitud de al menos $2T - 1$ (que se redondea a $2T$), las contribuciones de los tokens finales, en $t \approx T$, se suman a las primeras salidas, en $t \approx 0$, lo que viola la causalidad.

<!--en:a66f8a13-->
3. Despejar el sesgo: $\sigma(b) = 1/(1 + e^{-b}) = e^{-\Delta} \implies e^{-b} = e^\Delta - 1 \implies \mathbf{b = -\log(e^\Delta - 1)}$ (se calcula con `-log(expm1(dt))`).

<!--en:835f3573-->
::: {.slide title="Resumen: modelos estructurados de espacio de estados (S4D)"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:3d797bd1-->
| Concepto o componente | Forma matemática | Función en la práctica y en la implementación |

<!--en:52257ad4-->
| **Banco diagonal de ecuaciones diferenciales ordinarias** | $h_n'(t) = \lambda_n h_n(t) + x(t)$, $\lambda_n = -e^{\theta_n} < 0$ | $N$ tasas independientes por canal. Tanto el tamaño del estado como el número de operaciones por paso son de orden $O(dN)$ |

<!--en:bf8440a8-->
| **Retención de orden cero (ZOH)** | $\bar{a}_n = e^{\Delta \lambda_n}$, $\bar{b}_n = (e^{\Delta \lambda_n} - 1)/\lambda_n$ | Recurrencia discreta exacta para entradas constantes en cada intervalo de duración $\Delta$ |

<!--en:e71670cb-->
| **Semivida factorizada** | $\tau_{1/2} = \ln 2 / (\Delta|\lambda_n|)$ | Las tasas $\lambda_n = -n$ dan a cada estado una escala temporal distinta. El tamaño de paso $\Delta \in [10^{-3}, 10^{-1}]$ ajusta todas las semividas en la misma proporción, con un máximo de $693$ pasos |

<!--en:3370971e-->
| **Dualidad convolucional** | $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$, $y = \mathbf{K} * x + D x$ | Con relleno con ceros hasta alcanzar una longitud de $2T$, la FFT calcula la pasada hacia adelante de la capa LTI durante el entrenamiento en $O(Td\log T)$ operaciones |

<!--en:2cfab0d0-->
| **Tasas reales frente a complejas** | $\lambda_n \in \mathbb{R}_-$ frente a $\lambda_n = -\alpha + i\omega$ | Las tasas reales promedian la entrada en ventanas de perfil suave. Las complejas permiten ajustar picos estrechos en retardos concretos |

<!--en:6c4ee562-->
| **Limitación de los modelos LTI** | Pesos fijos por retardo $K_k$, independientes de $x_{t-k}$ | Resuelve el recuerdo diferido con un retardo fijo de $1{,}000$ pasos, pero falla cuando varían las posiciones de los tokens objetivo (§{sec_mamba}) |
