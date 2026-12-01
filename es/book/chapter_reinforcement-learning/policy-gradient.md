<!--en:765ae55e-->
# Gradiente de política

<!--en:18a2f980-->
En la :numref:`sec_imitation`, ajustamos una política (en inglés, policy) a partir de las demostraciones de un experto. Dimos un paso de ascenso sobre la log-probabilidad de cada acción demostrada, con peso uno para todas. En la :numref:`sec_optimal_control`, un planificador diferenció las ecuaciones de transición conocidas $f(\mathbf{x}_t, \mathbf{u}_t)$ para calcular hacia atrás las ganancias de Riccati. Supongamos ahora que solo disponemos de los intentos del propio agente y de la recompensa que obtuvo en cada uno, sin un experto ni un modelo diferenciable conocido del entorno. Una idea natural es conservar la regla de actualización de la clonación de comportamiento y cambiar los pesos. Aumentamos la log-probabilidad de cada acción que tomó el agente en proporción al retorno de su episodio. Así aumentamos la probabilidad de las acciones de los episodios que dieron buen resultado. ¿Qué fundamento tiene esta idea? ¿Cómo cambia el retorno esperado al variar los parámetros $\theta$ de la política?

<!--en:9ac3789b-->
Ronald Williams respondió a esta pregunta en 1992 :cite:`Williams.1992`. La media de la actualización propuesta es el gradiente del retorno esperado, por lo que la propuesta equivale al ascenso de gradiente estocástico. Williams llamó REINFORCE al algoritmo. El retorno de un episodio depende de las probabilidades de transición del entorno, que el agente desconoce. Sin embargo, para estimar el gradiente bastan los episodios muestreados y las log-probabilidades de la propia política. Expresar la política como una función $\pi_\theta(a \mid s)$ también elimina una limitación de las tablas de valores de la :numref:`sec_qlearning`. Para actuar de forma voraz con una tabla, hay que buscar un máximo entre un número finito de acciones. Una política parametrizada, en cambio, puede producir un par de torsión o una distribución sobre un vocabulario de tokens. Al aplicar la misma identidad a la distribución del siguiente token de un modelo de lenguaje, podemos entrenar modelos de razonamiento con una única recompensa por la respuesta completa.

<!--en:5fee8714-->
Deducimos el estimador a partir del problema más sencillo que tiene un gradiente de política. Lo aplicamos a la tarea del verificador de la :numref:`sec_mdp`, donde podemos calcular cada gradiente de forma exacta, y al problema del lago. El estimador es insesgado, pero necesita episodios nuevos después de cada actualización. Con un lote (en inglés, batch) pequeño, el ruido de muestreo es considerable.

<!--en:1e5b5377-->
## Parametrización de la política

<!--en:3d1e860b-->
El ascenso de gradiente requiere una política que varíe de forma suave con sus parámetros. Una política determinista que elige por argmax entre acciones discretas es constante por tramos. Ante un pequeño cambio de los parámetros, la acción elegida se mantiene o cambia de golpe. En una política estocástica, las probabilidades pueden variar en cantidades arbitrariamente pequeñas.

<!--en:a84cd6be-->
### Preferencias de la política softmax

<!--en:ad4dd53f-->
`Policy.tabular`, que presentamos en la :numref:`sec_imitation`, almacena un parámetro $\theta_{s,a}$, llamado *preferencia*, para cada par estado-acción. Aplicamos la función softmax a las preferencias de las acciones en el estado $s$ para convertirlas en probabilidades:

<!--en:62e0dc01-->
Se trata de la regresión softmax de la :numref:`sec_softmax`, con un índice de estado como entrada. Es la misma política que ajustamos mediante la clonación de comportamiento (en inglés, behavior cloning). Una tabla de ceros da la política uniforme. A diferencia de $Q(s,a)$, una preferencia no estima el retorno. Si sumamos la misma constante a todas las preferencias de un estado, las probabilidades de la política se conservan.

<!--en:32c59112-->
### La función score

<!--en:a2491da0-->
Es fácil diferenciar la función softmax. Como $\log \pi_\theta(a \mid s) = \theta_{s,a} - \log \sum_{a''} e^{\theta_{s,a''}}$, la derivada respecto a la preferencia $\theta_{s,a'}$ de cualquier acción $a'$ en el mismo estado es

<!--en:ba65204a-->
y la derivada respecto a las preferencias de cualquier otro estado es cero. El vector $\nabla_\theta\log\pi_\theta(a\mid s)$ se llama *función score*. Para aumentar la log-probabilidad de $a$, se suma un incremento a su propia preferencia y se resta de cada preferencia en $s$ una cantidad proporcional a la probabilidad de la acción correspondiente. Si denotamos por $e_a$ el vector indicador de la acción $a$, la fila del score correspondiente a $s$ es $e_a - \pi_\theta(\cdot \mid s)$. Sus componentes suman cero, de modo que el score es ortogonal a la dirección que corresponde a sumar una misma constante a todas las preferencias de $s$. Ese desplazamiento deja intacta la política. Comprobamos la fórmula con el resultado de aplicar la diferenciación automática a `Policy.log_prob` en una tabla de preferencias aleatoria:

<!--en:868aa8cb-->
JAX diferencia una función sin modificar el módulo en la misma zona de memoria. Para comprobar la fórmula, volvemos a pasar la red de política como argumento a `log_prob` y calculamos el gradiente respecto a esa red con `nnx.grad`, como hace `policy_step`.

<!--en:dd27cf6c-->
El gradiente de la función `log_prob` de la biblioteca para el estado 6 y la acción 2 coincide con la :eqref:`eq_softmax_score` y es cero en todas las demás filas de la tabla.

<!--en:d6236e11-->
## El gradiente de política

<!--en:dcef83f6-->
¿Cuál es el gradiente del retorno esperado? ¿Podemos estimarlo a partir de los episodios del propio agente? La respuesta se ve con mayor claridad en el caso de un solo estado y conserva la misma forma para las trayectorias.

<!--en:c392d439-->
### El caso más sencillo

<!--en:74e9b017-->
Consideremos un estado y dos acciones con preferencias $\theta_1$ y $\theta_2$. La acción 1 obtiene una recompensa de $1$ y la acción 2 obtiene $0$. Escribamos $p = \pi_\theta(1)$. La recompensa esperada es $J(\theta) = p$ y, por la :eqref:`eq_softmax_score`, su derivada respecto a $\theta_1$ es $p(1 - p)$. Supongamos que no podemos calcular $p$ y solo podemos probar acciones. Aun así, podemos expresar la derivada como una media sobre las acciones que elige la propia política. Multipliquemos y dividamos cada término por $\pi_\theta(a)$:

<!--en:e1f13b10-->
Así, basta con muestrear una acción y multiplicar su recompensa por su score para obtener una estimación de la derivada. Con probabilidad $p$ obtenemos la acción 1, cuya recompensa es $1$ y cuyo score es $1 - p$. Con probabilidad $1 - p$, tanto la recompensa como la estimación valen cero. La media es $p(1 - p)$, la propia derivada. El segundo momento es $p(1-p)^2$, por lo que la desviación estándar es $(1-p)\sqrt{p(1-p)}$, que equivale a

<!--en:778347fc-->
veces la media. Cuando la acción que da una recompensa es poco frecuente, la estimación es correcta en promedio, pero resulta inútil en casi todas las realizaciones aleatorias. Por lo general vale cero y, en ocasiones, alcanza unas $1/p$ veces el valor de la derivada. Al promediar $n$ realizaciones aleatorias independientes, el cociente entre la desviación estándar y la media se divide por $\sqrt n$.

<!--en:0522dfdd-->
Al comienzo del aprendizaje, el problema del lago tiene la misma estructura. Tanto en el hielo sin deslizamientos como en el hielo resbaladizo, la política uniforme alcanza la meta en aproximadamente el $1.4\%$ de los episodios (véase la :numref:`sec_valueiter`). Esto ocurre porque elegir una orden con distribución uniforme produce un movimiento con distribución uniforme. Los episodios que no llegan a la meta dan una recompensa nula. Cuando $p = 0.014$, el cociente es $8.4$ y la probabilidad de que ninguno de los 16 episodios de un lote llegue a la meta es $(1 - 0.014)^{16} \approx 0.80$. Por tanto, cuatro de cada cinco lotes dan una estimación de cero. En el resto de esta sección repetimos el cálculo con trayectorias en lugar de las dos acciones.

<!--en:1fe0f284-->
### Un problema de optimización sobre trayectorias

<!--en:3dbf5358-->
En el lago, un episodio es una trayectoria $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots, s_T)$ que termina al llegar al primer estado terminal $s_T$. Por tanto, su longitud $T$ es aleatoria. El agente elige cada acción y el entorno determina el siguiente estado. La probabilidad de la trayectoria es el producto de los factores de la política y los del núcleo de transición (en inglés, transition kernel), multiplicado por la probabilidad del estado inicial según la distribución del estado inicial $\mu_0$ de la :numref:`sec_mdp`:

<!--en:ace8c561-->
Solo los factores de la política dependen de $\theta$. La función objetivo es el retorno esperado sobre estas trayectorias, con $R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t$:

<!--en:e285f867-->
En el lago, el estado inicial es fijo, por lo que $J(\theta) = V^{\pi_\theta}(s_0)$ en la notación de la :numref:`sec_valueiter`. En la tarea del verificador, $\mu_0$ es la distribución uniforme sobre los cuatro prompts.

<!--en:32c1454d-->
### El truco de la derivada logarítmica

<!--en:ae8d4541-->
Podemos aplicar el mismo paso que en el caso más sencillo. El retorno $R(\tau)$ de una trayectoria fija no depende de $\theta$. Solo su probabilidad depende de ese parámetro. Al introducir el gradiente en la suma y multiplicar y dividir por $P(\tau;\theta)$, obtenemos

<!--en:5647e274-->
es decir,

<!--en:8b503aba-->
La identidad $\nabla \log P = \nabla P / P$ se conoce como el *truco de la derivada logarítmica* (en inglés, log-derivative trick). Con ella volvemos a expresar el gradiente como una esperanza que podemos estimar con trayectorias muestreadas de la política actual. La suma sobre las trayectorias es infinita porque un episodio puede durar cualquier número de pasos. Aun así, podemos introducir el gradiente en la suma. En el lago, con una política softmax, desde cualquier estado hay una probabilidad positiva de alcanzar un estado terminal en pocos pasos. Por tanto, la probabilidad de que un episodio supere cierta longitud decrece exponencialmente con esa longitud. Además, cada paso añade un score de norma acotada.

<!--en:168894b0-->
### Cancelación de las probabilidades de transición

<!--en:aaab4077-->
El gradiente aún contiene $\log P(\tau;\theta)$, y $P(\tau;\theta)$ contiene el núcleo de transición, que el agente desconoce. El logaritmo del producto de la :eqref:`eq_traj_prob` es una suma. Al derivarla, solo quedan los términos de la política:

<!--en:44af7ec5-->
La :numref:`fig_rl_trajectory_chain` muestra la cadena de factores. La distribución del estado inicial y el núcleo de transición no dependen de $\theta$, de modo que sus logaritmos tienen gradiente cero. El núcleo sigue determinando qué trayectorias muestreamos, pero el estimador nunca lo evalúa. Por eso el método es *sin modelo* (en inglés, model-free). La deducción supone que la dinámica es independiente de los parámetros de la política. En el ejercicio :exref:`ex_policy-gradient-parameter-dependent-dynamics` se prescinde de este supuesto.

<!--en:4a3306a9-->
![La probabilidad de una trayectoria como producto de sus factores, $P(\tau;\theta) = \mu_0(s_0)\prod_t \pi_\theta(a_t \mid s_t)\,P(s_{t+1} \mid s_t, a_t)$. Solo los factores de la política (en azul, por encima de la cadena) dependen de $\theta$. La distribución del estado inicial y el núcleo de transición (en gris, por debajo) son independientes de ese parámetro, por lo que sus logaritmos tienen gradiente cero. El score de una trayectoria es la suma de los scores de la política en cada paso, que se pueden calcular sin conocer $P$.](../img/mdl-rl-trajectory-chain.svg)

<!--en:a0ec3c86-->
### El estimador REINFORCE

<!--en:3095db29-->
Al introducir la suma de los scores en la :eqref:`eq_pg_gradient` y reemplazar la esperanza por la media sobre $n$ trayectorias $\tau_1, \ldots, \tau_n$ que muestreamos con la política actual, obtenemos

<!--en:707b56f1-->
Por cada acción que tomó el agente, la trayectoria aporta un término de ascenso de su log-probabilidad, ponderado por el retorno de esa trayectoria. Esta es la idea que propusimos al principio. Cada sumando del promedio sobre trayectorias tiene esperanza $\nabla_\theta J(\theta)$, por lo que $\hat u$ es una estimación insesgada del gradiente. REINFORCE :cite:`Williams.1992` da el paso de ascenso $\theta \leftarrow \theta + \eta\, \hat u$ con tamaño de paso $\eta$ y luego muestrea un nuevo lote con la política actualizada. En el lago, todos los retornos son no negativos, de modo que la contribución de cada acción muestreada favorece su propia probabilidad o la deja igual. En esa contribución, el término $-\pi_\theta(\cdot\mid s)$ del score reduce las preferencias de las demás acciones del estado. Un episodio con retorno cero no cambia nada.

<!--en:25cd73a9-->
La :numref:`fig_rl_score_ascent` muestra una actualización en un problema de un solo paso con una acción continua. Así podemos representar la política como una curva, algo que no permite la función softmax sobre cuatro acciones. La política es una distribución gaussiana $\mathcal{N}(a; \mu, 1)$ cuyo score respecto a la media es $a - \mu$. Un episodio consta de una sola acción $a$, por lo que su retorno $R(a)$ es la recompensa de esa acción. El paso de actualización es $\mu \leftarrow \mu + \eta\, \frac{1}{n}\sum_i R(a_i)(a_i - \mu)$. La media se desplaza hacia las acciones muestreadas que obtuvieron mayor recompensa. Con doce muestras, la media pasa a $0.32$. Con el gradiente exacto, pasaría a $0.52$.

<!--en:0668dbbe-->
![Una actualización de REINFORCE en un problema de un solo paso. La política es $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$ con $\mu = 0$ y la recompensa es $R(a) = 0.4 + 2e^{-(a-2)^2/2}$. Por tanto, la recompensa esperada es $J = 0.92$ y el gradiente exacto es $\mathrm{d}J/\mathrm{d}\mu = 0.52$. (a) Cada una de las doce acciones muestreadas contribuye a aumentar su propia log-probabilidad en proporción a su recompensa. Todas las recompensas son positivas, por lo que todas las flechas apuntan hacia arriba. (b) El paso $\mu \leftarrow \mu + \eta\,\frac{1}{12}\sum_i R(a_i)(a_i - \mu)$ con $\eta = 1$ desplaza la media de $0$ a $0.32$, hacia las acciones con mayor recompensa. El gradiente exacto la habría llevado a $0.52$.](../img/mdl-rl-score-ascent.svg)

<!--en:7130dbbc-->
## REINFORCE en los ejemplos a lo largo del capítulo

<!--en:27b4451a-->
En la tarea del verificador, cada episodio consta de un solo paso y no hay transiciones. Por tanto, podemos calcular todas las magnitudes con exactitud. En el lago, los episodios duran varios pasos y la actualización prescinde del núcleo de transición.

<!--en:b5194d2b-->
### La tarea del verificador

<!--en:42eabb80-->
En la tarea del verificador de la :numref:`sec_mdp` hay cuatro prompts aritméticos $x$ y nueve respuestas candidatas $y$ comunes a los cuatro. La política se representa mediante una tabla $\theta$ con una fila de preferencias por prompt. Obtenemos $\pi_\theta(y \mid x)$ al aplicar la función softmax a la fila $x$. El verificador asigna la recompensa $r(x, y) = 1$ si la respuesta es correcta y $0$ en caso contrario. Una trayectoria consta de una sola respuesta a un prompt y tiene probabilidad $\mu_0(x)\,\pi_\theta(y \mid x)$. No interviene ningún núcleo de transición. La fila $x$ de $\theta$ solo afecta a la puntuación esperada del prompt $x$, que es $J_x(\theta) = \sum_y \pi_\theta(y \mid x)\, r(x, y)$. Si aplicamos la :eqref:`eq_softmax_score` con el prompt en lugar del estado, obtenemos el gradiente exacto como una suma de nueve términos:

<!--en:47445218-->
REINFORCE sustituye esta suma por la media sobre $K$ respuestas muestreadas. Para cada prompt, `verifier_step` muestrea $K$ respuestas y convierte sus recompensas en pesos con la función `weighting`. A la fila correspondiente de $\theta$ le suma el producto de `lr` $= \eta$ por la media ponderada de los $K$ scores. Con `weighting = lambda r: r`, los pesos son las recompensas y el paso coincide con el de la :eqref:`eq_reinforce`. En la :numref:`sec_baselines` usaremos otras funciones de ponderación. El argumento `reward` especifica el verificador, de modo que podemos usar el mismo paso para entrenar con otro verificador.

<!--en:4237cb5f-->
El verificador de coincidencia exacta solo recompensa la respuesta correcta $y^*$. Por tanto, la estimación para el prompt $x$ es $\frac{c}{K}\big(e_{y^*} - \pi_\theta(\cdot \mid x)\big)$, donde $c$ cuenta las respuestas correctas entre las $K$ muestreadas. El recuento $c$ sigue una distribución binomial con probabilidad de éxito $p = \pi_\theta(y^* \mid x)$. La media de la estimación es $p\,(e_{y^*} - \pi_\theta(\cdot\mid x))$, que coincide con el gradiente exacto. Su desviación estándar relativa es $\sqrt{(1-p)/(Kp)}$, la del caso más sencillo dividida por $\sqrt K$. Con la tabla de referencia, $p \approx 1/8$ en los dos prompts que admiten una respuesta correcta. Para un grupo de $K = 16$, esperamos que la raíz del error cuadrático medio sea aproximadamente $0.66$ veces la norma del gradiente.

<!--en:22a2b4d7-->
La siguiente celda comprueba esta predicción. Genera por muestreo 10 000 estimaciones con la tabla de referencia (con `lr=1.0`, al restar $\theta$ de la tabla actualizada se obtiene la estimación) y da un paso con $\eta = 2$:

<!--en:80aadcfb-->
Tal como predijimos, el error típico de una estimación individual es de unas $0.66$ veces la norma del gradiente. El error de la media de $M$ estimaciones sigue disminuyendo a medida que crece $M$, aproximadamente como $0.66/\sqrt M$. No se observa un mínimo positivo, en consonancia con la ausencia de sesgo del estimador. Cada estimación equivale a un recuento binomial por cada prompt que admite una respuesta correcta. Por eso, el error de una media concreta puede quedar muy por debajo del valor previsto o llegar a ser aproximadamente el doble. Para cada uno de esos prompts, cerca del $12\%$ de los grupos carecen de respuestas correctas, de acuerdo con $(7/8)^{16} \approx 0.12$, y aportan una estimación nula. Para `8*8` y `9*9`, ninguna respuesta candidata pasa la verificación y todos los grupos carecen de aciertos. Por mucho que muestreemos, el gradiente para esos prompts siempre es cero. Un paso con el gradiente exacto y $\eta = 2$ eleva la probabilidad de éxito de $0.062$ a $0.077$. La mediana de la probabilidad de éxito tras un paso por muestreo es similar. En esta tarea, un paso por muestreo nunca reduce la probabilidad de éxito porque solo el score de la respuesta correcta puede recibir un peso distinto de cero.

<!--en:453924d2-->
### El lago

<!--en:4e0afc88-->
En el lago, cada episodio consta de varios pasos y entra en juego el núcleo de transición. Usamos el lago sin deslizamientos, donde cada orden mueve al agente en la dirección indicada, en lugar del hielo resbaladizo de las secciones anteriores. La elección depende de cuánta información aporta un episodio sobre una acción. Con la política uniforme inicial, ambas variantes dan lugar al mismo paseo aleatorio y a la misma probabilidad de éxito, de aproximadamente el $1.4\%$. Sin embargo, en el hielo resbaladizo una orden mueve al agente en la dirección indicada o en una de las dos direcciones perpendiculares, con probabilidad $1/3$ en cada caso. Lo único que garantiza la orden es que el agente no se moverá en la dirección opuesta. Con la política uniforme inicial, la norma del gradiente exacto en el hielo resbaladizo es un tercio de la que se obtiene en el hielo sin deslizamientos. El ruido de una estimación basada en un episodio es casi el mismo en ambas variantes. Por tanto, para alcanzar la misma precisión relativa, el lote debe contener nueve veces más episodios (en el ejercicio :exref:`ex_policy-gradient-theorem-table` se deduce este factor).

<!--en:f8eaf0dd-->
A medida que mejora la política, la diferencia aumenta. En el hielo resbaladizo, los episodios que alcanzan la meta duran decenas de pasos en lugar de seis. Por eso, cada éxito aporta señal a muchas más acciones y la recompensa se descuenta por un factor de $\gamma^{T-1}$. REINFORCE también aprende en el hielo resbaladizo, aunque despacio (ejercicio :exref:`ex_policy-gradient-softmax-plateaus`).

<!--en:f45789b7-->
Eliminamos el límite predeterminado de 100 pasos que Gymnasium fija para este mapa. La función objetivo de la :eqref:`eq_pg_objective` se define sobre episodios completos. Si se trunca un episodio, la suma de las recompensas registradas no da el retorno del episodio completo (véase la :numref:`sec_mdp`). La política basada en la función softmax asigna una probabilidad positiva a cada acción. Por tanto, en este mapa todo episodio termina con probabilidad uno. El límite de 10 000 pasos es solo una precaución y supera con creces la duración de cualquier episodio de estas ejecuciones:

<!--en:acee10d6-->
`Batch` almacena las transiciones de varios episodios en arrays unidimensionales y guarda, para cada episodio, el índice que sigue al de su último paso. El método `episode_returns` calcula $R(\tau)$ para cada episodio, y `per_step` repite el valor de cada episodio en todos sus pasos. Así, el retorno de un episodio pasa a ser el peso de cada una de sus acciones. El contenedor registra también el estado siguiente y un indicador `term` que solo se activa cuando el episodio ha *terminado*, nunca cuando se ha *truncado*. Según la regla de la :numref:`sec_mdp`, un episodio truncado no ha llegado a un estado terminal. Aquí todos los episodios del lago llegan a un estado terminal, de modo que la distinción solo importa cuando se truncan episodios.

<!--en:5ac47bc4-->
`rollout` llena un lote. Ejecuta episodios completos con cualquier política que se exprese como una función `policy(obs, rng) -> action`, la interfaz que usa `evaluate` en la :numref:`sec_valueiter` para elegir acciones. En cada paso añade al lote el estado, la acción, la recompensa, el estado siguiente y el indicador de terminación. Todo el azar del agente proviene del generador de números aleatorios `rng` de NumPy, de modo que la semilla determina cada episodio muestreado.

<!--en:90526c54-->
El bucle de entrenamiento reutiliza la función `policy_step` de la :numref:`sec_imitation`. Esta función da un paso de optimización para maximizar $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ sobre los $N$ pasos de un lote. En la clonación de comportamiento usábamos $w_t = 1$. REINFORCE usa el retorno del episodio que contiene el paso $t$. Internamente, `policy_step` minimiza el opuesto de esta expresión, una *pérdida sustituta* (en inglés, surrogate loss). Su valor no indica qué rendimiento tiene la política. La estimación del gradiente de ascenso se obtiene al invertir el signo del gradiente de la pérdida en el valor actual de $\theta$.

<!--en:7d7ef581-->
Hay dos diferencias respecto a la :eqref:`eq_reinforce`. Primero, `policy_step` divide por el número de pasos $N$ en lugar de por el número de episodios $n$. Esto equivale a dividir la estimación por la duración media de los episodios del lote, un factor que varía de un lote a otro. Segundo, usamos el optimizador Adam con la tasa de aprendizaje de $0.1$ de `Policy.tabular` en lugar del paso de ascenso de gradiente básico $\theta \leftarrow \theta + \eta\hat u$. El ascenso de gradiente básico avanza muy despacio cuando una acción tiene poca probabilidad porque, según la :eqref:`eq_softmax_score`, el gradiente de su preferencia contiene esa probabilidad como factor. Con Adam, el cambio en cada coordenada es de magnitud similar a la tasa de aprendizaje (en el ejercicio :exref:`ex_policy-gradient-softmax-plateaus` se comparan ambos métodos). En cada iteración, el bucle recoge un lote nuevo, pondera cada paso por el retorno de su episodio, da un paso de optimización y devuelve el retorno medio del lote y el número de pasos que contiene:

<!--en:41092905-->
Entrenamos doce agentes a partir de la política uniforme, cada uno con su propia semilla. Representamos el retorno medio de cada lote de entrenamiento, una estimación de $J(\theta)$, y lo comparamos con el máximo $\gamma^5 \approx 0.774$ que se alcanza con un camino de seis pasos:

<!--en:10013f4a-->
La gráfica muestra la mediana de las doce ejecuciones, con una banda que abarca desde la más lenta hasta la más rápida. Al principio, la mediana se mantiene constante porque, como predijimos en el caso más sencillo, la mayoría de los primeros lotes no contienen ningún episodio que llegue a la meta y dan una estimación de cero. En cuanto un episodio de un lote llega a la meta, sus acciones se vuelven más probables, los éxitos se hacen más frecuentes y el retorno medio aumenta con rapidez. En unas pocas decenas de actualizaciones, todas las ejecuciones se acercan al máximo que indica la línea discontinua. Se mantienen un poco por debajo porque la política sigue siendo estocástica y el agente a veces se desvía del camino más corto. La siguiente celda muestra la política que aprendió el primer agente e indica la acción más probable y su probabilidad en cada casilla:

<!--en:d00085a8-->
La política se concentra en uno de los tres caminos más cortos a la meta. El camino elegido depende de los episodios que llegaron primero a la meta por azar. En los agujeros y en la meta, la política sigue siendo uniforme porque allí nunca se toma ninguna acción. Las casillas fuera del camino elegido conservan la mayoría de las preferencias adquiridas en los primeros episodios que pasaron por ellas y llegaron a la meta. Estas preferencias reciben una nueva señal solo si un episodio se desvía y pasa por esas casillas. Esto ocurre cada vez con menos frecuencia a medida que se afianza el camino. Entre visitas, el momentum de Adam prolonga el efecto de la última actualización durante unas pocas decenas de pasos de optimización. Después, las preferencias se mantienen fijas. El bucle no evalúa el núcleo de transición. `rollout` registra los estados siguientes que muestrea el simulador y la actualización solo usa los estados, las acciones y los retornos. Aquí vemos en la práctica la cancelación de las probabilidades de transición que dedujimos en la :numref:`subsec_pg-cancellation`. En la tarea del verificador no podíamos observarla porque esa tarea carece de núcleo de transición.

<!--en:33fb9e4b-->
## El teorema del gradiente de política

<!--en:c978f12f-->
REINFORCE pondera el score de cada acción por el retorno de toda la trayectoria, incluidas las recompensas que el agente recibió antes de tomar esa acción. Una acción no puede afectar a las recompensas ya recibidas. Por tanto, la contribución de esas recompensas debe ser cero en promedio. El teorema del gradiente de política :cite:`Sutton.McAllester.Singh.ea.2000` formaliza este resultado. El teorema también permite pasar de un promedio sobre trayectorias completas a un promedio sobre los estados que visita la política. Para enunciarlo, supongamos que, una vez terminado el episodio, la cadena permanece en el estado terminal y la recompensa es cero. Así, $s_t$ queda definido para todo $t$. Escribimos $d^{\pi_\theta}_t(s) = \Pr(s_t = s)$ para denotar la distribución de $s_t$ bajo la política $\pi_\theta$, y

<!--en:22311afe-->
para denotar su promedio temporal con descuento, la *distribución de ocupación de estados con descuento* (en inglés, discounted state-occupancy distribution). El factor $1-\gamma$ normaliza los pesos $\gamma^t$ para que sumen uno. Por tanto, $d^{\pi_\theta}_\gamma$ es una distribución de probabilidad sobre los estados.

<!--en:fa871d2e-->
### Enunciado y demostración

<!--en:25143585-->
**Proposición (teorema del gradiente de política).** *Para la función objetivo $J(\theta) = \mathbb{E}_{s_0 \sim \mu_0} [V^{\pi_\theta}(s_0)]$,*

<!--en:8d37cafc-->
**Demostración.** Por la :eqref:`eq_pg_gradient` y la cancelación del núcleo de transición, $\nabla_\theta J = \mathbb{E}\big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, R(\tau)\big]$. En cada paso $t$, separamos en el retorno las recompensas anteriores a $t$ de las que se reciben a partir de $t$. Las recompensas anteriores a $t$ quedan fijadas al condicionar al historial del agente hasta su llegada a $s_t$. La acción $a_t$ aún está por muestrear. El score de $a_t$ tiene media cero dado $s_t$, pues $\sum_a \pi_\theta(a \mid s)\nabla_\theta \log\pi_\theta(a\mid s) = \sum_a \nabla_\theta \pi_\theta(a\mid s) = \nabla_\theta 1 = 0$. La media también es cero dado el historial, porque la política elige la acción a partir del estado actual. Por tanto, la contribución de las recompensas anteriores es cero en esperanza. Para las recompensas que se reciben a partir de $t$, condicionamos a $(s_t, a_t)$. Por la propiedad de Markov, la esperanza de su suma con descuento es $\gamma^t Q^{\pi_\theta}(s_t, a_t)$. Así obtenemos la primera expresión. Para obtener la segunda, agrupamos los términos de la suma sobre $t$ por estado visitado. Para cualquier función $f$, se cumple que $\mathbb{E}\big[\sum_t \gamma^t f(s_t, a_t)\big] = \sum_s \sum_t \gamma^t d^{\pi_\theta}_t(s)\ \mathbb{E}_{a \sim \pi_\theta(\cdot\mid s)} f(s, a)$. Basta entonces con aplicar la definición de $d^{\pi_\theta}_\gamma$. En los estados terminales, $Q^{\pi_\theta} = 0$. Por tanto, los pasos posteriores al final del episodio no contribuyen a la suma. $\blacksquare$

<!--en:a089e776-->
### Consecuencias

<!--en:ab46ed47-->
El teorema tiene tres consecuencias. En primer lugar, para ponderar el score en el instante $t$ solo necesitamos las recompensas que se reciben a partir de $t$. En la demostración descartamos las anteriores porque solo aportan ruido de media cero. Por tanto, un estimador que las omite tiene la misma media y, por lo general, menos ruido. En segundo lugar, el gradiente es un promedio sobre los estados que visita la política. Cada estado recibe más peso cuanto más frecuentes y tempranas son sus visitas. Por eso, el gradiente es pequeño en la fila de un estado que la política rara vez alcanza. Si ningún episodio de un lote visita ese estado, la estimación para su fila es exactamente cero. Esto explica por qué apenas cambian las casillas que quedan fuera del camino aprendido en el ejemplo anterior. En tercer lugar, muchas implementaciones omiten el factor $\gamma^t$ de la primera expresión. Así se sustituye $d^{\pi_\theta}_\gamma$ por la ocupación de estados sin descuento. Esto cambia el peso relativo de los estados que se visitan tarde y, en general, da lugar a una actualización que no es el gradiente de ninguna función objetivo :cite:`Nota.Thomas.2020`. En el ejercicio :exref:`ex_policy-gradient-discount-that-implementations-drop` se examina la diferencia.

<!--en:7ccd180d-->
## Costos y limitaciones

<!--en:b0b86ca3-->
### Necesidad de datos de la política actual

<!--en:ab017358-->
El estimador de la :eqref:`eq_reinforce` promedia las contribuciones de trayectorias muestreadas con la política *actual*. En cuanto se actualizan los parámetros, las trayectorias ya recogidas dejan de seguir la distribución $P(\tau;\theta)$ de la política actual. Los métodos que exigen datos de la política actual se denominan *on-policy* y recogen un lote nuevo para cada actualización. Q-learning es un método *off-policy*. En cada actualización aprende sobre la política voraz a partir de transiciones que puede generar cualquier política de comportamiento (véase la :numref:`sec_qlearning`). Medimos la cantidad de datos que usa REINFORCE en pasos de interacción con el entorno:

<!--en:c49c7657-->
El retorno medio por lote alcanza por primera vez $0.7$, aproximadamente el $90\%$ del máximo, tras entre 25 y 50 actualizaciones. Esto equivale a entre 3000 y 7000 pasos de interacción con el entorno. La ejecución completa de 256 actualizaciones requiere unos 27 000 pasos porque se sigue recogiendo un lote nuevo en cada actualización mucho después de que la política haya dejado de mejorar. En el mismo mapa, el Q-learning tabular con $\alpha = 0.9$ encontró en casi todas las ejecuciones una tabla cuya política voraz llega a la meta. Cada ejecución completa requirió unos 3500 pasos (véase la :numref:`sec_qlearning`). La solución más evidente es reutilizar un lote en varias actualizaciones. Para que el procedimiento sea válido, hace falta una corrección (ejercicio :exref:`ex_policy-gradient-breaking-policy-rule-purpose`).

<!--en:f19bfe1b-->
### Ausencia de sesgo y varianza

<!--en:47ab1d45-->
En el lago, como en la tarea del verificador, conocemos el modelo y por eso podemos comparar la estimación con el gradiente exacto. En la :numref:`sec_valueiter` vimos que el valor de una política es la solución del sistema lineal $V^\pi = r_\pi + \gamma P_\pi V^\pi$, donde $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$ y $r_\pi(s) = \sum_a \pi(a \mid s)\, r(s, a)$. Por tanto, la función objetivo es

<!--en:996939ee-->
Cada elemento de $P_{\pi_\theta}$ y de $r_{\pi_\theta}$ es una función suave de $\theta$. Por tanto, al aplicar la diferenciación automática a la resolución del sistema lineal obtenemos el gradiente exacto $\nabla_\theta J$. En `TabularMDP.from_gym`, los agujeros y la meta son estados absorbentes con recompensa cero, de modo que la solución tiene en cuenta la terminación de los episodios. Tomamos como política de prueba `probe` la que obtenemos tras 16 actualizaciones en la ejecución con semilla 3 y la mantenemos fija. Para entonces, el retorno medio ya ha empezado a aumentar:

<!--en:4c00875a-->
`policy_objective` calcula $J(\theta)$ mediante la :eqref:`eq_pg_exact_objective` a partir de una tabla de preferencias, un núcleo de transición `P[s, a, s']` y las recompensas `r[s, a]`. La función `grad` del framework deriva la función objetivo a través de la operación que resuelve el sistema lineal. Calculamos $J$ y su gradiente exacto en los parámetros de la política de prueba:

<!--en:05409cb8-->
El retorno esperado de la política de prueba está entre el de la política uniforme y el máximo. Ahora mantenemos fijo $\theta$ y obtenemos muchas realizaciones aleatorias del estimador. `tabular_score` suma los scores ponderados $w_t\,(e_{a_t} - \pi_\theta(\cdot \mid s_t))$ de un lote, cada uno en la fila de su estado, según la :eqref:`eq_softmax_score`. Con esta función, `reinforce_estimate` calcula una realización de la :eqref:`eq_reinforce` del mismo modo que `verifier_step`. Pondera cada paso por el retorno de su episodio y divide la suma por $n$. Para cada tamaño del lote $n$, obtenemos cincuenta estimaciones y mostramos tres medidas de error relativas a $\|\nabla_\theta J\|$. La primera es la raíz del error cuadrático medio de una estimación por lote. Para calcularla, elevamos al cuadrado la norma del error de cada estimación, promediamos los cuadrados y tomamos la raíz. La segunda medida es el error de la media de las cincuenta estimaciones. La tercera es el error en esa media que cabría esperar con un estimador insesgado. Se obtiene al dividir la primera medida por $\sqrt{50}$:

<!--en:df10ab1e-->
Con $n = 4$, la raíz del error cuadrático medio de una estimación por lote supera tres veces la norma del gradiente que se estima. Algunas realizaciones pueden dar cero porque ningún episodio del lote llegó a la meta. Cada vez que $n$ se cuadruplica, el error se reduce aproximadamente a la mitad, de acuerdo con la ley $1/\sqrt n$ del caso más sencillo. Para cada valor de $n$, el error de la media de cincuenta realizaciones es aproximadamente el que cabría esperar con un estimador insesgado. Por tanto, la prueba no detecta sesgo. En el ejercicio :exref:`ex_policy-gradient-testing-unbiasedness` se repite la prueba con muchas más realizaciones para detectar un posible sesgo pequeño.

<!--en:f82d046d-->
### Mesetas y convergencia

<!--en:6430a96e-->
La función objetivo no es cóncava en $\theta$. Ya en el caso más sencillo, $J = p$ es una función logística de $\theta_1 - \theta_2$ que se aplana en ambos extremos. En general, el ascenso de gradiente en una función no cóncava puede detenerse en un punto estacionario subóptimo. Para la política softmax tabular no hay puntos estacionarios subóptimos. Si la distribución del estado inicial asigna una probabilidad positiva a cada estado, el ascenso de gradiente exacto con un tamaño de paso suficientemente pequeño converge a una política óptima :cite:`Agarwal.Kakade.Lee.ea.2021,Mei.Xiao.Szepesvari.ea.2020`. Aun así, la convergencia puede ser lenta. Cuando la mejor acción en un estado tiene poca probabilidad, esa probabilidad aparece como factor en el gradiente de su preferencia. Por eso, el ascenso avanza muy despacio por una meseta. En algunos MDP, el ascenso de gradiente exacto con una política softmax necesita un número de pasos que crece exponencialmente con el número de estados :cite:`Li.Wei.Chi.ea.2021`.

<!--en:ad72a7f9-->
Las actualizaciones por muestreo con un tamaño de paso fijo introducen un segundo riesgo. Por azar, unos pocos lotes pueden hacer que la política elija casi siempre una acción peor en algún estado. A partir de entonces, el gradiente que permitiría corregir esa elección es tan pequeño que la política la mantiene durante mucho tiempo :cite:`Mei.Dai.Xiao.ea.2021`. En el lago sin deslizamientos, las doce ejecuciones terminaron a unas pocas centésimas del máximo. En el hielo resbaladizo, el mismo procedimiento se estabiliza en niveles que varían con la semilla, algunos muy por debajo del óptimo. En el ejercicio :exref:`ex_policy-gradient-softmax-plateaus` se investiga por qué.

<!--en:d8e2142c-->
Ya podemos mejorar una política solo con sus propios episodios y las recompensas que recibe en ellos, sin necesidad de un modelo, un experto ni una tabla de valores. En la tarea del verificador, la misma actualización sigue el esquema del postentrenamiento de un modelo de lenguaje. Cada respuesta es una trayectoria y la recompensa llega al final. El estimador del gradiente es insesgado. Sin embargo, con la política de prueba y cuatro episodios por lote, la raíz del error cuadrático medio de una estimación por lote supera tres veces la norma del gradiente. Los episodios fallidos aportan cero a la estimación. En la :numref:`sec_baselines` veremos cuánto ruido podemos eliminar mediante niveles de referencia sin alterar la media.

<!--en:30ac03ff-->
## Resumen

<!--en:9ebc28cf-->
Los métodos de gradiente de política mejoran directamente una política parametrizada $\pi_\theta$ mediante el ascenso de gradiente aplicado al retorno esperado $J(\theta)$. Con el truco de la derivada logarítmica, expresamos $\nabla_\theta J$ como la media del producto del retorno por el score de cada trayectoria. Esta media se toma sobre las trayectorias de la propia política. El núcleo de transición se cancela al calcular el score. Así podemos estimar el gradiente a partir de episodios muestreados sin necesidad de un modelo. REINFORCE pondera el score de cada acción por el retorno de su episodio. Es la misma actualización que en la clonación de comportamiento, con los retornos en lugar de los pesos unitarios. Tanto en la tarea del verificador como en el lago sin deslizamientos, la estimación coincide en promedio con el gradiente exacto. Sin embargo, en el lago, la raíz del error cuadrático medio de la estimación con un lote pequeño equivale a varias veces la norma del gradiente. Ese error solo disminuye en proporción a $1/\sqrt n$. El teorema del gradiente de política muestra que las recompensas recibidas antes de una acción solo aportan ruido. Cada actualización requiere un lote nuevo de episodios de la política actual.

<!--en:2294243a-->
## Ejercicios

<!--en:87bbf6a5-->
1. **Dinámica que depende de los parámetros.** En la deducción que se presenta en la :numref:`subsec_pg-cancellation` se supone que las probabilidades de transición no dependen de $\theta$. Un sistema de recomendación incumple este supuesto si quienes ven un artículo con mayor frecuencia hacen clic en él con menor frecuencia.
    1. Suponga que la dinámica viene dada por $P_\theta(s_{t+1} \mid s_t, a_t)$. Repita la deducción de $\nabla_\theta \log P(\tau; \theta)$ e indique qué término deja de anularse. ¿Qué tendría que conocer el agente para calcularlo?
    1. En un modelo de un solo paso, el sistema de recomendación muestra el artículo 1 con probabilidad $\pi_\theta(1) = \sigma(\theta)$ y el artículo 0 en caso contrario. Aquí $\sigma$ es la función logística. Si se muestra el artículo 1, la probabilidad de que el usuario haga clic es $1 - \sigma(\theta)$. El artículo 0 nunca recibe clics. Cada clic da una recompensa de $1$. Calcule $J(\theta)$ y $\mathrm{d}J/\mathrm{d}\theta$. Compare la derivada con la esperanza del estimador REINFORCE de la :eqref:`eq_reinforce`, que omite ese término. ¿A qué valor converge el ascenso de gradiente básico en cada caso?
   :exlabel:`ex_policy-gradient-parameter-dependent-dynamics`

<!--en:a1353787-->
1. [code] **Recompensas dispersas.** En el caso más sencillo del texto hay un estado y dos acciones. La recompensa es $1$ para la acción 1 y $0$ para la acción 2, y $p = \pi_\theta(1)$. La desviación estándar de una estimación basada en una sola muestra es $\sqrt{(1-p)/p}$ veces su media. En el lago, la magnitud análoga es la probabilidad $p_0 \approx 0.014$ de alcanzar la meta en un episodio con la política uniforme. En la :numref:`subsec_vi_slippery_ice` se calcula esta probabilidad mediante la evaluación de políticas con $\gamma = 1$.
    1. Si ningún episodio del lote llega a la meta, la estimación vale cero y `policy_step` deja en cero todos los elementos de la tabla. Por eso, la política se mantiene uniforme hasta el primer éxito. ¿Qué distribución sigue el número de actualizaciones hasta la primera estimación distinta de cero, incluida esa actualización? ¿Cuál es su media para lotes de 16 episodios? Registre ese número en cada una de las doce ejecuciones de entrenamiento y compárelo con la predicción y con la duración del tramo plano inicial de la curva de entrenamiento.
    1. Demuestre que, al promediar $n$ estimaciones independientes basadas en una sola muestra cada una, la desviación estándar del promedio es $\sqrt{(1-p)/(np)}$ veces su media. ¿Cuántos episodios por lote se necesitarían para que la desviación estándar fuera igual a la media cuando $p = p_0$? ¿Cómo cambia la respuesta a medida que aumenta la probabilidad de éxito durante el entrenamiento?
   :exlabel:`ex_policy-gradient-sparse-rewards`

<!--en:294f3897-->
1. [code] **El teorema en una tabla.** ● Para la política tabular con función softmax, denote por $\rho_\gamma(s) = \sum_{t \geq 0} \gamma^t d^{\pi_\theta}_t(s)$ el número esperado de visitas a $s$ ponderadas por el descuento. Así, $d^{\pi_\theta}_\gamma = (1 - \gamma)\rho_\gamma$ en la :eqref:`eq_pg_theorem`.
    1. Combine la forma de la :eqref:`eq_pg_theorem` que usa la ocupación de estados con la :eqref:`eq_softmax_score` para demostrar que
       $$\frac{\partial J}{\partial \theta_{s,a'}} = \rho_\gamma(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big).$$
    1. Según el apartado b del ejercicio :exref:`ex_value-iter-linear-system` de la :numref:`sec_valueiter`, $\rho_\gamma^\top$ es la fila de $(I - \gamma P_{\pi_\theta})^{-1}$ que corresponde a $s_0$. Calcule $\rho_\gamma$, $V^{\pi_\theta}$ y $Q^{\pi_\theta}$ para los parámetros de `probe`. Para ello, resuelva los sistemas lineales con `mdp.P` y `mdp.r`. Sustituya esos valores en la fórmula y compare el resultado con `g_exact`.
    1. En el hielo resbaladizo, una orden $a$ mueve al agente en la dirección $a$ o en una de las dos direcciones perpendiculares, con probabilidad $1/3$ en cada caso. Demuestre que, con la política uniforme, ambos mapas inducen la misma cadena y, por tanto, dan los mismos valores de $\rho_\gamma$ y $V$. Demuestre también que, en el hielo resbaladizo, $Q(s, a)$ satisface $Q_\textrm{slip}(s,a) - V(s) =
       -\tfrac{1}{3}\big(Q_\textrm{calm}(s, \bar a) - V(s)\big)$, donde $\bar a$ es la orden opuesta a $a$. Deduzca que, en $\theta = 0$, la norma del gradiente exacto en el hielo resbaladizo es un tercio de la que tiene en el hielo sin deslizamientos. Compruébelo con `policy_objective` en ambas tablas de transiciones.
   :exlabel:`ex_policy-gradient-theorem-table`

<!--en:695b3000-->
1. [code] **Reutilización de un lote.** ● Modifique `train_reinforce_tabular` para que llame a `policy_step` $k$ veces por lote sin aplicar ninguna corrección, para $k \in \{1, 2, 5, 20\}$. Denote por $\theta_\textrm{old}$ los parámetros de la política con la que se obtuvo el lote.
    1. En el lago sin deslizamientos, registre el retorno medio del lote. Tras el $k$-ésimo paso, registre también la media y el máximo del cociente $\pi_\theta(a_t \mid s_t) / \pi_{\theta_\textrm{old}}(a_t \mid s_t)$ en el lote. Puede evaluar ambas políticas con `log_prob_np`. ¿Cuántos pasos de interacción con el entorno se necesitan para cada $k$ hasta que el retorno medio del lote alcance $0.7$? ¿Hasta qué valor crece el cociente?
    1. A medida que aumenta $k$, las actualizaciones acercan la política a un maximizador de la función objetivo sustituta $\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ para el lote fijo. Aquí $w_t$ es el retorno del episodio que contiene el paso $t$. Halle en forma cerrada la política tabular que maximiza esa función y úsela para explicar el resultado del apartado a.
    1. Compare $k = 1$ con $k = 20$ en el mapa de hielo resbaladizo (`is_slippery=True`). Para ello, calcule el valor final de $J(\theta)$ con la :eqref:`eq_pg_exact_objective` a partir de la tabla de transiciones de ese mapa. Cada ejecución tarda unos segundos. Explique la diferencia respecto al lago sin deslizamientos con la expresión en forma cerrada del apartado b.
   :exlabel:`ex_policy-gradient-breaking-policy-rule-purpose`

<!--en:1c0a1669-->
1. [code] **Comprobación de la ausencia de sesgo.** ● La prueba del texto usa cincuenta realizaciones aleatorias y no permite detectar un sesgo menor que el ruido de su media. Una prueba más sensible consiste en promediar $M$ estimaciones. Si el estimador es insesgado, el error del promedio sigue disminuyendo al aumentar $M$. Si tiene sesgo, el error se estabiliza en la magnitud del sesgo.
    1. Con los parámetros de `probe`, genere por muestreo $M = 25{,}600$ estimaciones con `reinforce_estimate` para $n = 1$. Represente el error de la media acumulada, relativo a $\|$`g_exact`$\|$, en función de $M$ con ambos ejes en escala logarítmica. Explique la pendiente de la curva.
    1. Repita la medición con dos versiones del entorno. Para crearlas, reduzca `max_episode_steps` a $20$ y a $10$, respectivamente. Pase cada entorno a `reinforce_estimate` para que `rollout` interrumpa algunos episodios al alcanzar el límite de tiempo. ¿En qué nivel se estabiliza cada curva? ¿Para qué función objetivo son insesgadas las estimaciones del gradiente que se obtienen con truncamiento?
   :exlabel:`ex_policy-gradient-testing-unbiasedness`

<!--en:3ea06591-->
1. **Mesetas de la política softmax.** ● Considere un único estado con dos acciones, con recompensas $1$ y $0$, respectivamente. Las preferencias iniciales son $\theta = (0, L)$ con $L > 0$, de modo que la probabilidad inicial de la mejor acción es $1/(1 + e^L)$. Este es el caso más sencillo de la meseta descrita en la :numref:`subsec_pg-nonconcavity`.
    1. Demuestre que $J$ depende de $\theta$ solo a través de $x = \theta_1 - \theta_2$. En efecto, $J = \sigma(x)$, donde $\sigma$ es la función logística. Deduzca que $J$ no es cóncava.
    1. Demuestre que un paso del ascenso de gradiente básico con tamaño de paso $\eta$ incrementa $x$ en $2\eta\, \sigma(x)(1 - \sigma(x))$. Trate esta relación como una ecuación diferencial. Demuestre que alcanzar $\pi_\theta(1) = 1/2$ a partir de $x = -L$ requiere unos $e^L / (2\eta)$ pasos para valores grandes de $L$.
    1. Con los mismos gradientes exactos, Adam desplaza cada coordenada una distancia aproximadamente igual a la tasa de aprendizaje $\eta$ en cada paso mientras se mantenga el signo de la componente correspondiente del gradiente. Estime el número de pasos que necesita y compárelo con el resultado del apartado b para $L = 10$ y $\eta = 0.1$. ¿Qué sugiere la comparación sobre el uso de Adam en `Policy.tabular`?
    1. [code] Ejecute `train_reinforce_tabular` durante 1024 actualizaciones en el mapa de hielo resbaladizo con varias semillas y calcule el valor final de $J(\theta)$ mediante la :eqref:`eq_pg_exact_objective`. Si el retorno esperado de una ejecución termina muy por debajo de $V^*(s_0)$, ¿en qué estados elige la política final una acción con probabilidad casi uno? ¿Qué acción elige en cada uno? Calcule $\|\nabla_\theta J\|$ tanto para esa política final como para la política uniforme inicial. ¿Es el valor final de $\theta$ un punto estacionario? Aplique el ascenso de gradiente con el gradiente exacto a partir de ese valor y a partir de $\theta = 0$. Relacione lo que observe con los apartados b y c.
   :exlabel:`ex_policy-gradient-softmax-plateaus`

<!--en:04ec64f2-->
1. [code] **Omisión del factor de descuento.** ●● Muchas implementaciones omiten el factor $\gamma^t$ en la forma de la :eqref:`eq_pg_theorem` expresada mediante trayectorias. Así se obtiene el campo de actualización

   $$F(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t \geq 0} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\ Q^{\pi_\theta}(s_t, a_t) \Big].$$

   :citet:`Nota.Thomas.2020` demuestran que $F$ puede no ser el gradiente de ninguna función. También construyen un MDP en el que las actualizaciones exactas en la dirección de $F$ acercan la política a la peor política posible. Compruebe el primer resultado en FrozenLake. Luego construya un MDP pequeño en el que un paso en la dirección de $F$ reduzca $J$. Esta reducción es el punto de partida del segundo resultado.
    1. Siga el razonamiento del apartado a del ejercicio :exref:`ex_policy-gradient-theorem-table` y demuestre que

       $$F_{s,a'}(\theta) = \rho_1(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big),$$

       donde $\rho_1(s) = \sum_{t \geq 0} \Pr(s_t = s,\ t < T)$ es el número esperado de visitas a $s$ antes de que termine el episodio. Para calcular $\rho_1$, ponga a cero las filas de la matriz de transición de la política que corresponden a estados terminales y resuelva el sistema lineal resultante.
    1. La matriz jacobiana de un campo gradiente continuamente diferenciable es una hessiana y, por tanto, es simétrica. Calcule mediante diferenciación automática la matriz jacobiana $DF$ en la tabla de ceros y en los parámetros de `probe`. Indique el valor de $\|DF - DF^\top\| / \|DF\|$ con la norma de Frobenius. Como control, repita la comprobación con $\nabla_\theta J$.
    1. Mida el coseno del ángulo entre $F$ y $\nabla_\theta J$ en esos mismos puntos. Dé una razón práctica por la que las implementaciones utilizan $F$ de todos modos.
    1. Demuestre que $F(\theta)^\top \nabla_\theta J(\theta) \geq 0$ para la política tabular con función softmax en todo $\theta$. Así, un paso suficientemente pequeño en la dirección de $F$ nunca reduce $J$ en FrozenLake. Construya luego un MDP episódico pequeño en el que un solo parámetro controle la política en dos estados que se visitan en secuencia. Dé un valor de $\theta$ para el que se cumpla $F(\theta)\, \mathrm{d}J/\mathrm{d}\theta < 0$.
   :exlabel:`ex_policy-gradient-discount-that-implementations-drop`

<!--en:d3d8dcd9-->
[Discusiones](https://d2l.discourse.group/t/36798)

<!--en:64a6a941-->
Gradiente de política y REINFORCE<br>**preferencias de la política softmax y función score · truco de la derivada logarítmica · cancelación del núcleo de transición · REINFORCE · teorema del gradiente de política · varianza de la estimación on-policy**

<!--en:2e41d95c-->
::: {.slide title="Aprendizaje directo de una política a partir de los retornos de los episodios"}

<!--en:b0445376-->
[Motivación y modelo mental]{.kicker}

<!--en:423fc5cc-->
- **De los pesos de la clonación a los pesos basados en el retorno:** La clonación de comportamiento aplicó ascenso de gradiente a $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ con $w_t = 1$ en los datos del experto. REINFORCE obtiene trayectorias al ejecutar la propia política $\pi_\theta$ y fija $w_t = R(\tau)$.

<!--en:74d22bcc-->
- **La idea de Williams (1992):** Se pondera el score $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ de cada acción muestreada por $R(\tau)$ y se suman las contribuciones de la trayectoria. Así se obtiene una estimación estocástica insesgada del gradiente de $J(\theta) = \mathbb{E}[R(\tau)]$.

<!--en:81b6237c-->
::: {.slide title="Preferencias de la política softmax y función score"}

<!--en:8507060c-->
[Diferenciación de una política estocástica]{.kicker}

<!--en:e2aebfbd-->
Una política determinista que elige entre acciones discretas mediante $\mathrm{argmax}$ tiene gradiente cero en casi todas partes y presenta saltos. Por eso, los métodos de gradiente de política parametrizan una política estocástica suave $\pi_\theta(a \mid s)$:

<!--en:99fa7700-->
- **El vector score $\nabla_\theta \log \pi_\theta(a \mid s)$:** En el estado $s$, el gradiente es $\mathbf{e}_a - \pi_\theta(\cdot \mid s)$. En esa dirección, la preferencia por la acción elegida aumenta en $1 - \pi_\theta(a \mid s)$ y la preferencia por cada una de las demás acciones disminuye en proporción a su probabilidad actual.

<!--en:5be8ce5e-->
- **Los elementos de la fila suman cero:** Como $\sum_{a'} (\mathbf{1}(a' = a) - \pi_\theta(a' \mid s)) = 0$, el score es ortogonal a la dirección que corresponde a sumar una misma constante a toda la fila.

<!--en:fd7a3d0e-->
::: {.slide title="El caso más sencillo: las recompensas poco frecuentes elevan la varianza"}

<!--en:627804ee-->
[Sesgo y varianza del estimador con un solo estado]{.kicker}

<!--en:d061d047-->
- **Insesgado, pero con picos:** Con probabilidad $p$, se elige la acción $1$ y la estimación vale $1 - p$. Con probabilidad $1 - p$, se elige la acción $2$ y la estimación vale $0$.

<!--en:944a00b9-->
- **Desviación estándar relativa $\sqrt{(1 - p)/p}$:** Con $p \approx 0.014$ en FrozenLake, la desviación estándar con un solo episodio es $8.4\times$ la norma del gradiente exacto.

<!--en:b8602f4a-->
::: {.slide title="Probabilidades de las trayectorias y truco de la derivada logarítmica"}

<!--en:deb34594-->
[Derivación de una esperanza]{.kicker}

<!--en:385fdd82-->
- **Truco de la derivada logarítmica ($\nabla_\theta P = P\,\nabla_\theta \log P$):** Al multiplicar y dividir por $P(\tau; \theta)$, se expresa $\nabla_\theta \sum_\tau P(\tau; \theta)R(\tau)$ como una esperanza estimable por muestreo, $\mathbb{E}_{\tau \sim P}[R(\tau)\,\nabla_\theta \log P(\tau; \theta)]$.

<!--en:fe8778b4-->
::: {.slide title="Por qué el núcleo de transición desconocido desaparece del gradiente"}

<!--en:e351748a-->
[Cancelación del núcleo en el método sin modelo]{.kicker}

<!--en:b242f332-->
Al tomar el logaritmo del producto que expresa la probabilidad $P(\tau; \theta)$ de la trayectoria, se obtiene una suma. Solo los términos de la política dependen de $\theta$:

<!--en:de9d12e3-->
- **Estimación del gradiente sin modelo:** La dinámica del entorno $P(s_{t+1} \mid s_t, a_t)$ determina qué trayectorias se muestrean, pero sus derivadas respecto a $\theta$ son idénticamente nulas.

<!--en:2024699c-->
::: {.slide title="El estimador REINFORCE y su interpretación geométrica"}

<!--en:d8cf329d-->
[Gradiente de política por el método de Monte Carlo]{.kicker}

<!--en:c44ab3eb-->
Al promediar $R(\tau)\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ sobre $n$ trayectorias muestreadas $\tau_1, \ldots, \tau_n$, se obtiene el estimador **REINFORCE** de Williams:

<!--en:f69a7b68-->
- **Ejemplo gaussiano de 1 paso:** Para $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$, la función score es $\partial_\mu \log \pi_\theta(a) = a - \mu$.

<!--en:088f8b7c-->
- **Desplazamiento ponderado por la recompensa:** Cada acción muestreada $a_i$ aporta un desplazamiento de la media $\mu$ hacia $a_i$ en proporción a $R(a_i)$. Con 12 muestras, $\mu$ pasa de $0$ a $0.32$ (con el gradiente exacto llegaría a $0.52$).

<!--en:15c2166b-->
::: {.slide title="REINFORCE en la tarea del verificador"}

<!--en:140a50c6-->
[Postentrenamiento de un modelo de lenguaje con episodios de un paso]{.kicker}

<!--en:e34f39a5-->
En `VerifierTask` (4 prompts, 9 respuestas), una trayectoria consta de una sola respuesta $y \sim \pi_\theta(\cdot \mid x)$. Por cada prompt, `verifier_step` promedia $K$ scores $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$ ponderados por sus recompensas:

<!--en:5c9eac0b-->
- **Punto de extensión para la ponderación:** Con `weighting = lambda r: r` se ejecuta la versión básica de REINFORCE. En §{sec_baselines}, la misma función implementa GRPO al recibir recompensas estandarizadas dentro de cada grupo.

<!--en:7c97a577-->
::: {.slide title="Comprobación de la ausencia de sesgo en la tarea del verificador"}

<!--en:b8503742-->
[Estimaciones por muestreo frente al gradiente exacto de nueve términos]{.kicker}

<!--en:d781f7f7-->
Se comparan $10{,}000$ estimaciones independientes, cada una obtenida con un grupo de $K = 16$ respuestas, con el gradiente exacto de 9 términos $\nabla_{\theta_x} J_x = \sum_y \pi_\theta(y \mid x)r(x, y)(\mathbf{e}_y - \pi_\theta(\cdot \mid x))$. El resultado confirma la fórmula teórica de la varianza:

<!--en:a1a57a15-->
- **Coincidencia exacta con $\sqrt{(1-p)/(Kp)}$:** Para $p \approx 1/8$ y $K = 16$, la raíz del error cuadrático medio relativo de una estimación con un solo grupo es $\sqrt{7 / 16} = 0.66$. Al promediar $M$ grupos, el error disminuye aproximadamente como $0.66/\sqrt{M}$. Como el estimador es insesgado, el error puede seguir disminuyendo. En un promedio concreto, el error puede llegar a ser aproximadamente el doble del valor previsto.

<!--en:a534dee4-->
- **Gradiente cero para prompts sin respuesta válida:** Para `8*8` y `9*9` ($r = 0$ para todas las respuestas candidatas), el $100\%$ de los grupos produce $\hat{u} = \mathbf{0}$.

<!--en:44ba988c-->
::: {.slide title="Implementación de REINFORCE episódico en FrozenLake"}

<!--en:deaa8662-->
[Recogida de trayectorias por lotes y minimización de la pérdida sustituta]{.kicker}

<!--en:a86d8671-->
`train_reinforce_tabular` reúne $n = 16$ episodios completos en un `Batch` con arrays unidimensionales, repite el retorno $R(\tau_i)$ de cada episodio en todos sus pasos mediante `batch.per_step(R)` y llama a `d2l.policy_step`:

<!--en:4ba31ea3-->
- **Por qué empezar con hielo sin deslizamientos:** Con la política uniforme inicial, el hielo resbaladizo reduce a $1/3$ el control de cada acción sobre la dirección del movimiento. La norma $\|\nabla_\theta J\|$ también se reduce a un tercio. Para mantener la misma relación señal-ruido, el tamaño del lote debe ser $9\times$ el del lago sin deslizamientos.

<!--en:127fa4ff-->
::: {.slide title="Curvas de entrenamiento y cuadrícula de la política aprendida" layout="tight"}

<!--en:b47186a7-->
[De la exploración uniforme a la elección casi determinista de un camino más corto]{.kicker}

<!--en:4408ef86-->
Al entrenar `Policy.tabular(16, 4)` con 12 semillas durante 256 actualizaciones en FrozenLake sin deslizamientos, se observa la curva en S característica del aprendizaje por gradiente de política:

<!--en:bab91dd8-->
- **Salida de la meseta inicial:** En la mayoría de los primeros lotes, ningún episodio llega a la meta ($\hat{u} = \mathbf{0}$). Cuando un episodio llega a la meta, Adam aumenta la probabilidad de las acciones de ese episodio y la política acaba concentrándose en uno de los caminos más cortos de 6 movimientos ($\gamma^5 \approx 0.774$).

<!--en:148f264f-->
::: {.slide title="El teorema del gradiente de política"}

<!--en:854a8a69-->
[Causalidad y ocupación de estados con descuento]{.kicker}

<!--en:e6c17e94-->
- **Cancelación por causalidad:** Al llegar a $s_t$, las recompensas pasadas $r_{<t}$ ya están determinadas. Al promediar sobre la acción actual se obtiene $\mathbb{E}_{a_t}[\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = \mathbf{0}$.

<!--en:343ca8de-->
- **Ponderación por ocupación de estados:** Las actualizaciones en $s$ se ponderan por $d_\gamma^{\pi_\theta}(s) = (1-\gamma)\sum_{t \geq 0} \gamma^t \Pr(s_t = s)$.

<!--en:c1e56a51-->
::: {.slide title="Costo en muestras de la recogida de datos on-policy"}

<!--en:ffe7c45f-->
[Necesidad de episodios nuevos en cada actualización de REINFORCE]{.kicker}

<!--en:c64ff3a7-->
Como la esperanza $\mathbb{E}_{\tau \sim P(\cdot; \theta)}$ se calcula con los parámetros *actuales* $\theta$, basta una actualización de parámetros para que las trayectorias anteriores dejen de seguir la distribución actual:

<!--en:61eb1b37-->
- **Costo adicional en muestras del método on-policy:** Para alcanzar un retorno medio por lote de $0.70$ se necesita una mediana de $32$ actualizaciones ($4{,}313$ pasos de interacción con el entorno). Las 256 actualizaciones requieren $\approx 27{,}000$ pasos, frente a los $\approx 3{,}500$ pasos de Q-learning off-policy en el mismo lago sin deslizamientos.

<!--en:6476c0b5-->
::: {.slide title="Gradiente de política exacto al diferenciar la solución del sistema lineal"}

<!--en:69cbf500-->
[Gradiente exacto de referencia en FrozenLake]{.kicker}

<!--en:581a899e-->
Como $J(\theta) = V^{\pi_\theta}(s_0) = [(I - \gamma P_{\pi_\theta})^{-1}r_{\pi_\theta}]_{s_0}$ es una función racional suave de $\theta$, al diferenciar el cálculo de `linalg.solve` se obtiene el gradiente exacto $\nabla_\theta J(\theta)$:

<!--en:0a770f6d-->
- **Política de prueba fija:** Tras 16 actualizaciones con la semilla 3, la política de prueba alcanza $J(\theta) = 0.313$, entre el valor de la política uniforme ($0.008$) y el máximo ($0.774$). Este punto sirve de referencia para medir el ruido del estimador.

<!--en:d8a526b8-->
::: {.slide title="Varianza de REINFORCE con el gradiente exacto de J como referencia"}

<!--en:0d4983c6-->
[Ley de escalado 1/sqrt(n)]{.kicker}

<!--en:b436f8f8-->
Con la política de prueba fija, se obtienen 50 estimaciones independientes de REINFORCE para cada tamaño del lote $n \in \{4, 16, 64\}$. Así se cuantifica el elevado ruido que resulta de ponderar cada score por el retorno bruto del episodio:

<!--en:da96fc11-->
- **Con $n = 4$, el ruido es casi cuatro veces la norma del gradiente:** Al estimar $\nabla_\theta J$ con un solo lote de 4 episodios, la raíz del error cuadrático medio es **$3.85\times$ la norma del gradiente**. En $3/50$ de los lotes, la estimación es exactamente cero. Al cuadruplicar $n$, el error se reduce aproximadamente a la mitad ($3.85 \to 1.78 \to 0.96$). El error de la media de 50 estimaciones concuerda con $\textrm{one}/\sqrt{50}$, como se espera en ausencia de sesgo.

<!--en:98fdb748-->
::: {.slide title="Falta de concavidad, mesetas de la política softmax y fijación en una acción"}

<!--en:7507dbc1-->
[Paisaje de optimización de los métodos de gradiente de política]{.kicker}

<!--en:6671bdc4-->
La función $J(\theta)$ no es cóncava en $\theta$. Incluso con 1 estado y 2 acciones, la sigmoide $J(\theta) = \sigma(\theta_1 - \theta_2)$ se aplana en ambos extremos. Aun así, la geometría global favorece el ascenso de gradiente con una política softmax tabular, aunque en la práctica hay limitaciones:

<!--en:52c16c49-->
- **Ausencia de puntos estacionarios subóptimos (Agarwal et al., 2021, y Mei et al., 2020):** Si $\mu_0(s) > 0$ en todos los estados, el ascenso de gradiente exacto con una política softmax tabular y un tamaño de paso suficientemente pequeño converge globalmente a $\pi^*$.

<!--en:c9dd684f-->
- **Desvanecimiento del gradiente para acciones óptimas de baja probabilidad (Li et al., 2021):** El gradiente cumple $\partial_{\theta_{s,a}} J \propto \pi_\theta(a \mid s)$. Si la acción óptima $a^*$ tiene una probabilidad muy baja con la política actual ($\pi_\theta(a^* \mid s) \ll 1$), el SGD básico puede necesitar un número exponencial de pasos para atravesar la meseta. La normalización de Adam basada en el segundo momento atenúa este efecto.

<!--en:4f000344-->
- **Fijación prematura en una acción por efecto del ruido (Mei et al., 2021):** Los pasos grandes y ruidosos pueden hacer que $\pi_\theta(\cdot \mid s)$ elija una acción subóptima con probabilidad casi uno antes de que se reúnan suficientes muestras para corregir la elección.

<!--en:120a0d51-->
::: {.slide title="Repaso de conceptos: gradiente de política y REINFORCE"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:bd583f31-->
Repasar la función score, la cancelación del núcleo en la derivada logarítmica y la relación entre la varianza y el tamaño del lote:

<!--en:8e494dc7-->
1. **Una trayectoria afortunada:** Con la política uniforme ($\pi_\theta(a \mid s) = 1/4$) y un tamaño del lote de $n = 16$, supóngase que el agente cae en un agujero en 15 episodios ($R = 0$) y llega a la meta en 6 pasos en 1 episodio ($R = \gamma^5 \approx 0.774$). ¿Cuál es el vector de actualización $\hat{u}$ de REINFORCE en cada uno de los 6 estados visitados en ese episodio?

<!--en:021e2b8c-->
2. **Estimación sin modelo:** ¿Dónde intervienen las probabilidades de transición $P(s_{t+1} \mid s_t, a_t)$ en $\nabla_\theta J(\theta)$ si desaparecen de $\nabla_\theta \log P(\tau; \theta)$?

<!--en:2741072b-->
3. **Efecto del tamaño del lote:** Con la política de prueba fija y lotes de $n = 4$ episodios, la raíz del error cuadrático medio relativo es $3.85$. ¿Cuántos episodios por lote se necesitan aproximadamente para que esa medida del error de una estimación por lote quede por debajo de $0.50$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:d09d7faa-->
1. Solo contribuye el episodio que llega a la meta. En cada uno de los 6 estados visitados, el vector de actualización es $\hat{u}_s = \frac{\gamma^5}{16}(\mathbf{e}_{a_t} - \frac{1}{4}\mathbf{1})$. La componente de la acción elegida vale $+0.0363$ y la de cada una de las otras tres acciones vale $-0.0121$.

<!--en:e14650cc-->
2. $P(s_{t+1} \mid s_t, a_t)$ determina la distribución de las trayectorias $P(\tau; \theta)$, respecto a la cual se calcula la esperanza $\mathbb{E}_{\tau \sim P(\cdot; \theta)}[\cdots]$. El simulador del entorno muestrea las trayectorias de esa distribución.

<!--en:e3fd949f-->
3. Como la raíz del error cuadrático medio es proporcional a $1/\sqrt{n}$, se necesitan $n \approx 4 \times (3.85 / 0.50)^2 \approx 4 \times 59.3 \approx 237$ episodios por lote. De ahí el interés de reducir la varianza mediante niveles de referencia en §{sec_baselines}.

<!--en:42735f67-->
::: {.slide title="Resumen: fundamentos del gradiente de política"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:207d291d-->
| Concepto | Fórmula matemática | Función e implicación práctica |

<!--en:79184098-->
| **Función score de la política softmax** | $\nabla_{\theta_s} \log \pi_\theta(a \mid s) = \mathbf{e}_a - \pi_\theta(\cdot \mid s)$ | Vector de suma cero que aumenta la preferencia por la acción elegida $a$ y reduce las preferencias por las demás |

<!--en:966f2914-->
| **Truco de la derivada logarítmica** | $\nabla_\theta P(\tau; \theta) = P(\tau; \theta)\,\nabla_\theta \log P(\tau; \theta)$ | Expresión del gradiente del retorno esperado como la esperanza del producto del retorno por el score |

<!--en:dabb4fd1-->
| **Cancelación del núcleo de transición** | $\nabla_\theta \log P(\tau; \theta) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ | Eliminación de la dinámica desconocida $P(s' \mid s, a)$ de la fórmula del estimador del gradiente |

<!--en:c2aae91d-->
| **Estimador REINFORCE** | $\hat{u} = \frac{1}{n}\sum_{i=1}^n R(\tau_i)\sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$ | Estimador on-policy de Monte Carlo del gradiente, insesgado, con varianza alta y desviación estándar de orden $O(1/\sqrt{n})$ |

<!--en:1222f89c-->
| **Teorema del gradiente de política** | $\nabla_\theta J = \mathbb{E}_\tau[\sum_{t \geq 0} \gamma^t \nabla_\theta \log \pi_\theta(a_t \mid s_t) Q^{\pi_\theta}(s_t, a_t)]$ | Demostración de que el producto de las recompensas pasadas $r_{<t}$ por el score del paso $t$ tiene esperanza cero |
