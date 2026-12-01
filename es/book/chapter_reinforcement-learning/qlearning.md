<!--en:4fb31a04-->
# Aprendizaje por diferencias temporales

<!--en:b1663aa0-->
En la sección anterior encontramos la mejor forma de cruzar el lago resbaladizo con la tabla de transiciones. Para cada casilla y cada orden, sumamos las contribuciones de los tres destinos posibles tras el deslizamiento. Un agente situado en un lago real carece de esa tabla. Solo puede actuar, observar adónde llega y recibir la recompensa correspondiente. En cada paso, el entorno le muestra un único estado sucesor. La lista de sucesores posibles y sus probabilidades queda fuera de su alcance. ¿Puede aun así aprender cuánto vale cada orden a partir de esas realizaciones aleatorias y deducir la mejor política (en inglés, policy)?

<!--en:2f632049-->
Richard Sutton encontró la respuesta para la predicción de valores en 1988 y Chris Watkins para la elección de acciones en 1989 :cite:`Sutton.1988,Watkins.1989,Watkins.Dayan.1992`. Usemos el único estado sucesor observado para estimar, con una sola muestra, la suma que el agente no puede calcular. Acerquemos el elemento de la tabla a esa estimación con un paso pequeño. Al cabo de muchas visitas, los pasos promedian las muestras. Su media corresponde a la actualización de Bellman (en inglés, backup) de la programación dinámica. El método resultante, *Q-learning*, no necesita un modelo del entorno. Si sustituimos la tabla por una red neuronal, obtenemos el Q-learning profundo, que estudiaremos más adelante.

<!--en:b4e04cad-->
Aprender a partir de muestras plantea dos preguntas. Las muestras contienen ruido, por lo que los pasos deben hacerse más pequeños a medida que se acumulan las visitas. ¿A qué ritmo? Además, si el agente nunca prueba una orden, el elemento correspondiente nunca se actualiza. Por tanto, el agente debe seguir probando órdenes a las que la tabla asigna poco valor. En esta sección respondemos a la primera pregunta y abordamos la segunda con la regla más sencilla. El agente actúa al azar con una probabilidad pequeña. En la :numref:`sec_exploration` estudiaremos el costo de esta regla. Al final de la sección usaremos las mismas transiciones para estimar la propia tabla de transiciones y planificar con esa estimación.

<!--en:4daebbe4-->
## Actualización por muestreo

<!--en:b77db790-->
Partimos de la ecuación que resolvimos mediante la iteración de valores y nos preguntamos qué parte requiere el modelo.

<!--en:cd00a1e3-->
### Del operador de Bellman a una sola muestra

<!--en:25694936-->
En la :numref:`sec_valueiter`, la iteración de valores repetía una operación, la actualización de optimalidad de Bellman. En la formulación para valores de acción en vez de valores de estado, el operador de Bellman $\mathcal{T}$ transforma una tabla $Q$ en la tabla

<!--en:808dd994-->
Cada elemento de $\mathcal{T}Q$ es la esperanza de la suma de la recompensa inmediata y el valor descontado de actuar de forma voraz según $Q$ a partir del estado sucesor. El punto fijo del operador es $Q^*$. Si lo aplicamos repetidamente a partir de cualquier tabla, convergemos a $Q^*$. En cada aplicación, $\mathcal{T}$ reduce la máxima diferencia absoluta entre dos tablas a lo sumo a una fracción $\gamma$ de su valor anterior. Así se aplica a los valores de acción el argumento de contracción de la :numref:`sec_valueiter`.

<!--en:72090934-->
La actualización solo necesita el modelo para calcular la media respecto al sucesor $s'$. Podemos estimar una media a partir de muestras. Supongamos que el agente se encuentra en $s$, da la orden $a$, recibe la recompensa $r$ y llega a $s'$. El número $r + \gamma \max_{a'} Q(s', a')$ es aleatorio. En el lago, la recompensa también depende de la casilla a la que llega el agente. La media de ese número respecto al sucesor y a la recompensa es $(\mathcal{T}Q)(s, a)$. Por tanto, una sola transición basta para obtener una estimación insesgada de un elemento de la actualización.

<!--en:9f0bcfa7-->
Por eso el control sin modelo aprende $Q$ en vez de $V$. En la actualización de los valores de estado $V(s) \leftarrow \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')]$, el máximo queda fuera de la media respecto a $s'$. Una transición muestra el resultado de una sola acción. No aporta información sobre la expresión entre corchetes para las demás acciones, por lo que no basta para estimar el máximo. En la formulación con $Q$, calculamos la media por separado para el elemento de cada acción. El máximo se toma solo sobre valores que ya figuran en la tabla. Así, para aplicar la política voraz (en inglés, greedy policy) $\mathrm{argmax}_a Q(s, a)$, basta consultar una fila de la tabla, de nuevo sin recurrir al modelo.

<!--en:79d5761f-->
Q-learning acerca el elemento visitado a la muestra en una fracción $\alpha$ de la distancia que los separa. Llamamos a esa muestra el *valor objetivo* (en inglés, target):

<!--en:c5d39adc-->
El tamaño de paso (en inglés, step size) $\alpha \in (0, 1]$ indica qué fracción de la distancia al valor objetivo recorre la actualización. Con $\alpha = 1$, el valor objetivo sustituye al valor anterior. Con un $\alpha$ pequeño, se promedian muchos valores objetivo. Como el valor objetivo se calcula a partir de la estimación de la propia tabla en el estado siguiente, decimos que la actualización usa *bootstrapping*. Al reordenar los términos, vemos que el cambio es proporcional a un solo número,

<!--en:f043993a-->
El número $\delta$ es el *error de diferencia temporal* (en inglés, temporal-difference error) :cite:`Sutton.1988`. Se obtiene al restar del valor que parece tener el par un paso después el valor que le asignaba la tabla antes del paso. El panel (d) de la :numref:`fig_rl_backups` ilustra la sustitución. La actualización exacta suma las contribuciones de todos los sucesores. La actualización por muestreo sigue la única transición observada y conserva el máximo en el estado siguiente.

<!--en:a989c960-->
El bootstrapping es opcional. La estimación de *Monte Carlo* espera hasta el final del episodio y usa el retorno observado como valor objetivo para $Q(s_t, a_t)$. Ese valor objetivo estima sin sesgo el valor de la política que generó el episodio, pero incorpora la aleatoriedad de todas las transiciones posteriores. Un valor objetivo de *diferencia temporal* tiene en cuenta un solo paso y se basa en la tabla para el resto. Presenta sesgo mientras la tabla contenga errores y suele ser mucho menos variable :cite:`Sutton.1988,Sutton.Barto.2018`. Q-learning incorpora el máximo al valor objetivo de un paso y con él estima $Q^*$ en vez del valor de la política con la que se recogen los datos.

<!--en:8cc3e9a3-->
### Actualización a mano con una transición

<!--en:08c4aa20-->
Partamos de una tabla de ceros en el lago resbaladizo, con $\gamma = 0.95$ y, para simplificar los cálculos, $\alpha = 0.5$. Hasta que el agente llega por primera vez a la meta, todos los valores objetivo son cero, porque la recompensa es cero en cualquier otra casilla y todos los elementos de la tabla que podrían intervenir en el bootstrapping también valen cero. Supongamos que el agente llega por primera vez a la meta desde la casilla $14$. Allí, con la orden *derecha*, el agente se desliza hasta la meta, la casilla $15$, con probabilidad $1/3$. Como la meta es un estado terminal, el valor objetivo se reduce a la recompensa y obtenemos

<!--en:dcdaea37-->
Ningún otro elemento de la tabla cambia. Más adelante, el agente se encuentra en la casilla $13$, da la orden *derecha* y se desliza hasta la casilla $14$. El valor objetivo es $0 + 0.95 \cdot \max_{a'} Q(14, a') = 0.95 \cdot 0.5 = 0.475$, por lo que $Q(13, \textrm{right}) \leftarrow 0.5 \cdot 0.475 \approx 0.24$. Antes de la actualización en la casilla $14$, la misma transición desde la casilla $13$ no habría enseñado nada al agente. Así, el valor se propaga hacia atrás desde la meta, una casilla por visita, a lo largo de las transiciones que el agente llega a recorrer. En la iteración de valores, se propagaba una casilla por barrido a lo largo de todas las transiciones a la vez.

<!--en:50e0bd8c-->
Los valores objetivo contienen ruido. Supongamos que el agente vuelve a dar la orden *derecha* en la casilla $14$, pero se desliza hacia arriba hasta la casilla $10$, cuyos valores siguen siendo cero. En ese caso, el valor objetivo es $0$ y la actualización da $Q(14, \textrm{right}) \leftarrow 0.25$. Según la transición observada, el elemento de la tabla da un paso hacia el valor objetivo de $1$ o de $0$ y, más adelante, hacia valores objetivo calculados por bootstrapping a partir de las casillas $10$ y $14$. Solo la media de esos valores objetivo coincide con la actualización de Bellman. Al estudiar los tamaños de paso veremos con qué rapidez deben disminuir para que se promedien los valores objetivo.

<!--en:cb983037-->
### Mínimos cuadrados y doble muestreo

<!--en:e3b7ae62-->
¿Por qué cabe esperar que pasos con tanto ruido nos acerquen a la solución? Mantengamos fija la tabla y promediemos el error de diferencia temporal respecto al estado sucesor y a la recompensa:

<!--en:d22e6f56-->
La actualización esperada, $Q(s, a) \leftarrow Q(s, a) + \alpha \big((\mathcal{T}Q)(s, a) - Q(s, a)\big)$, es un paso amortiguado de la iteración de valores que solo modifica ese elemento. Q-learning ejecuta la iteración de valores sobre un solo elemento por paso, el que determina la muestra. En cada paso interviene una perturbación de media cero.

<!--en:201cf635-->
Quien haya ajustado modelos de regresión objetará que la forma natural de ajustar una tabla a los valores objetivo es el método de mínimos cuadrados. Dadas $N$ transiciones registradas $(s_i, a_i, r_i, s_i')$, podríamos usar el descenso de gradiente para minimizar la media de los cuadrados de los errores de diferencia temporal,

<!--en:adac7b82-->
El gradiente de cada término tiene dos partes. Una proviene de derivar $Q(s_i, a_i)$ y la otra, de derivar el máximo que aparece en el valor objetivo. La actualización de la :eqref:`eq_td_error` conserva la primera y descarta la segunda, pues mantiene fijo el valor objetivo. Por eso recibe el nombre de paso de *semigradiente* y no equivale a aplicar descenso de gradiente a $\ell$.

<!--en:23f30319-->
Q-learning funciona correctamente precisamente porque descarta la segunda parte. Supongamos que disponemos de infinitas observaciones y que cada par $(s, a)$ aparece con frecuencia $d(s, a)$ en los datos. Estas frecuencias describen la distribución de visitas de la política que recoge los datos. Condicionada al par $(s, a)$, la esperanza del cuadrado de cada error se descompone en la suma del cuadrado de la media del error y la varianza del valor objetivo:

<!--en:eefb0cad-->
El primer término es el cuadrado del residuo de Bellman y se anula en $Q^*$. El segundo es la varianza del valor objetivo respecto al estado sucesor y a la recompensa. Siempre que las transiciones sean aleatorias, este término depende de $Q$. Minimizar $L$ exige un compromiso entre reducir el residuo y reducir la variabilidad del valor objetivo, por lo que el minimizador no tiene por qué ser $Q^*$. Un ejemplo con tres estados muestra en qué dirección se distorsionan los valores. Desde $s$, la única acción conduce con probabilidad $1/2$ a cada uno de los dos estados sucesores. Desde $u_1$, el episodio termina con una recompensa de $1$. Desde $u_2$, termina con una recompensa de $0$. Por tanto, $Q^*(u_1) = 1$, $Q^*(u_2) = 0$ y $Q^*(s) = \gamma/2$. La varianza del valor objetivo en $s$ es $\gamma^2 (Q(u_1) - Q(u_2))^2/4$. El minimizador de $L$ la reduce al acercar entre sí los valores de los dos sucesores, que se alejan así de $1$ y $0$, respectivamente. En el ejercicio :exref:`ex_qlearning-double-sampling-counterexample` se calcula cuánto se alejan.

<!--en:2c90a146-->
Los métodos de gradiente del residuo usan el gradiente completo del cuadrado del residuo para dar un paso de descenso y se encuentran con la misma dificultad :cite:`Baird.1995`. Una estimación insesgada de ese gradiente requiere dos muestras independientes del estado sucesor para el mismo par, una para el valor objetivo y otra para la derivada. En cada transición de una trayectoria, el agente solo observa un sucesor. Este es el *problema del doble muestreo* (en inglés, double-sampling problem). Si las transiciones y las recompensas son deterministas, el término de varianza se anula y los dos métodos coinciden. Con redes neuronales se retoma la idea de mantener fijo el valor objetivo. Para calcular los valores objetivo se usa una segunda copia de la red que se actualiza lentamente. Es la red objetivo de la :numref:`sec_dqn`.

<!--en:ca1b4742-->
### Tamaños de paso y convergencia

<!--en:8902acb0-->
En el ejemplo de la transición vimos cómo un mismo elemento de la tabla recibe una sucesión de valores objetivo con ruido $y_1, y_2, \ldots$. La forma más sencilla de combinarlos es promediarlos. Con un tamaño de paso $\alpha_n = 1/n$ en la visita $n$-ésima al par, la actualización se escribe $Q_n = Q_{n-1} + (y_n - Q_{n-1})/n = \big((n-1) Q_{n-1} + y_n\big)/n$. Por inducción obtenemos

<!--en:d0e9f938-->
la media muestral de los valores objetivo, cualquiera que sea el valor inicial. Si los valores objetivo fueran realizaciones aleatorias independientes con una media fija, el elemento de la tabla convergería a esa media por la ley de los grandes números. Robbins y Monro establecieron las condiciones bajo las cuales un tamaño de paso decreciente produce este efecto en general :cite:`Robbins.Monro.1951`:

<!--en:d2b12f99-->
La primera condición permite que los pasos recorran en conjunto cualquier distancia, de modo que el valor inicial deja de influir. La segunda garantiza que el ruido acumulado sea finito. El tamaño de paso $\alpha_n = 1/n$ de la media muestral satisface ambas condiciones. Un tamaño de paso constante incumple la segunda. En ese caso, el elemento de la tabla sigue fluctuando alrededor de la media con una varianza de orden $\alpha$ cuando $\alpha$ es pequeño.

<!--en:9d0da42b-->
**Proposición (convergencia de Q-learning tabular).** *Supongamos que los conjuntos de estados y de acciones son finitos, que las recompensas están acotadas y que $\gamma < 1$. Si cada par $(s, a)$ se actualiza infinitas veces y sus tamaños de paso satisfacen las condiciones de Robbins-Monro, entonces $Q$ converge a $Q^*$ con probabilidad uno* :cite:`Watkins.Dayan.1992,Jaakkola.Jordan.Singh.1994,Tsitsiklis.1994`.

<!--en:337d4354-->
El promedio por sí solo no demuestra la convergencia. Los valores objetivo se calculan a partir de la tabla que vamos actualizando, por lo que su media cambia. En el descenso por el gradiente del residuo, el paso esperado también se anula en un punto fijo, que puede ser distinto de la solución buscada. Q-learning se apoya en la contracción. El operador de Bellman reduce el error máximo de la tabla, y cada paso de Q-learning aproxima en esperanza la actualización correspondiente a un solo elemento. Las condiciones sobre los tamaños de paso hacen que el ruido de esos pasos se compense al promediar.

<!--en:a4fd3e94-->
En el hielo sin deslizamientos, cada orden mueve al agente en la dirección indicada. Cada par tiene entonces un único sucesor y el valor objetivo está libre de ruido de transición. Con un $\alpha$ constante, obtenemos una actualización de Bellman amortiguada, $Q(s, a) \leftarrow (1 - \alpha) Q(s, a) + \alpha (\mathcal{T}Q)(s, a)$. Al aplicarla a todos los elementos, obtenemos una contracción de factor $(1 - \alpha) + \alpha \gamma < 1$. En estas condiciones, incluso un tamaño de paso tan grande como $\alpha = 0.9$ es seguro.

<!--en:ba485de8-->
Estas condiciones describen el comportamiento en el límite y dejan abierta la cuestión de qué ocurre con un número finito de actualizaciones. La media muestral da el mismo peso a todos los valores objetivo, incluso a los primeros, que se calculan cuando casi todos los elementos de la tabla aún valen cero. En el lago, esos primeros valores objetivo son demasiado bajos. Con $\alpha_n = 1/n$, el número de actualizaciones que necesita Q-learning puede crecer exponencialmente en función de $1/(1 - \gamma)$, que aquí vale $20$. Con $\alpha_n = 1/n^\omega$ y $1/2 < \omega < 1$, el crecimiento es solo polinómico :cite:`EvenDar.Mansour.2003`. Más adelante probamos $\alpha_n = 1/(1 + n)$, que da la media muestral si contamos el valor inicial cero como un valor objetivo más. La regla que usamos por defecto, $\alpha_n = 1/(1 + 0.1\, n)$, también satisface ambas condiciones. Su tamaño de paso se aproxima al décuplo del que corresponde a la media muestral. Esta regla da más peso a los valores objetivo posteriores. El peso del $k$-ésimo es aproximadamente proporcional a $k^9$ (ejercicio :exref:`ex_qlearning-step-sizes`), de modo que la estimación sigue a los valores objetivo a medida que mejoran.

<!--en:04feb20a-->
### Enmascaramiento en estados terminales

<!--en:c124d2c4-->
En una tarea episódica hay que corregir el valor objetivo. Tras un estado terminal, que en el lago corresponde a un agujero o a la meta, no hay más pasos. Por tanto, el valor de continuación es cero y el valor objetivo se reduce a la recompensa inmediata:

<!--en:bc0244f5-->
Solo `terminated` activa la máscara. Si se activa `truncated` por el límite de tiempo, el registro se interrumpe en un estado desde el que el proceso continuaría, como vimos en la :numref:`sec_mdp`. El truncamiento por sí solo no justifica fijar el valor de continuación en cero. Si tratáramos el truncamiento como una terminación, la tabla aprendería que la última casilla de cada episodio largo carece de valor. En el código, un solo factor anula el término de bootstrapping al terminar el proceso. El término completo es `gamma * (1 - terminated) * Q[s_next].max()`.

<!--en:dc02fb55-->
## Q-learning en el lago resbaladizo

<!--en:b1653528-->
Aplicamos ahora la actualización al lago resbaladizo de la :numref:`sec_mdp` con $\gamma = 0.95$ y comparamos el resultado con la solución exacta de la :numref:`sec_valueiter`. El agente solo interactúa con el entorno mediante `reset` y `step`. El modelo `mdp`, los valores óptimos `V_star`, los valores de acción óptimos `Q_star` (obtenidos con una actualización de Bellman a partir de $V^*$) y la política óptima `pi_star` sirven únicamente para evaluar el resultado.

<!--en:1a5e768e-->
### La política de comportamiento

<!--en:d884c02c-->
Q-learning necesita una regla para elegir acciones mientras aprende. Esa regla es su *política de comportamiento* (en inglés, behavior policy) $\pi_e$. Elegir siempre una acción de valor máximo según la tabla actual plantea dos problemas. En una tabla de ceros, las cuatro acciones empatan en cada fila y `np.argmax` devuelve el primer índice. Por tanto, un agente voraz daría siempre la orden *izquierda* y nunca encontraría la meta. Además, si una estimación demasiado baja impide que se elija una acción, el elemento correspondiente de la tabla queda sin actualizar y la subestimación persiste. La solución más sencilla consiste en actuar al azar con una pequeña probabilidad $\epsilon$:

<!--en:6da01a76-->
Esta es la política *$\epsilon$-voraz* (en inglés, epsilon-greedy). Explora con probabilidad $\epsilon$ y, en caso contrario, elige una acción voraz. Si varias acciones alcanzan el máximo, elige entre ellas al azar con igual probabilidad. Para decidir si explora, la función extrae un número de una distribución uniforme. Según el resultado, elige al azar entre todas las acciones o solo entre las que alcanzan el máximo:

<!--en:6e07d801-->
Cuando la tabla aún no contiene información, conviene explorar mucho. Cuando las estimaciones ya son casi correctas, conviene dedicar la mayor parte de los pasos a la explotación. Por eso reducimos $\epsilon$ a lo largo del entrenamiento. A partir de un valor inicial, un valor final y un número de pasos, `linear_schedule` construye una función que interpola linealmente entre ambos valores y después mantiene el valor final:

<!--en:f0852b4a-->
### El bucle de aprendizaje

<!--en:605dc9dd-->
`q_learning` aplica la actualización de la :eqref:`q_learning` con la máscara de estados terminales. La máscara anula el valor de continuación solo cuando termina el episodio por alcanzar un estado terminal. La función recibe la tabla `Q` y la tabla de recuentos de visitas `visits`, y actualiza cada una en la misma zona de memoria. Los recuentos determinan el tamaño de paso de cada par mediante la función `alpha(n)` y, al final, indican qué pares se probaron. La tasa de exploración es una función `epsilon(k)` del número de episodio. Por defecto, baja de $1$ a $0.05$ durante la primera mitad del entrenamiento y luego se mantiene en $0.05$. En cada iteración del bucle se elige una acción, se observa una transición y se suma $\alpha\delta$ a un elemento de la tabla. La función produce el retorno de cada episodio al terminar este:

<!--en:efd8d8aa-->
Todas las celdas de esta sección usan solo NumPy porque, para trabajar con una tabla, basta con la aritmética de índices. Entrenamos una tabla por semilla durante $4{,}000$ episodios y representamos el retorno de cada episodio:

<!--en:10fd7323-->
Cada punto de la curva muestra el retorno medio de los últimos $200$ episodios hasta ese punto inclusive. Por eso la curva empieza en el episodio $200$. La banda abarca los resultados de las distintas semillas. El retorno se mantiene cerca de cero mientras los éxitos son poco frecuentes y aumenta a medida que el valor se propaga hacia atrás desde la meta. Se estabiliza cerca de $0.5$ una vez que la tasa de exploración alcanza su mínimo en el episodio $2{,}000$.

<!--en:6ea8a72c-->
### La tabla aprendida y la solución exacta

<!--en:523fcfc0-->
¿Es bueno un retorno cercano a $0.5$? La política óptima de la :numref:`sec_valueiter` alcanza la meta dentro del límite de $100$ pasos aproximadamente el $73\%$ de las veces. Esta política maximiza el retorno descontado, que premia la rapidez. Una política que prescinde del descuento logra por ello una tasa de éxito aproximadamente un punto porcentual mayor. Además, la curva de entrenamiento mide el rendimiento de la política de comportamiento, que todavía actúa al azar en uno de cada veinte pasos. Por tanto, la curva no evalúa directamente la tabla aprendida.

<!--en:51a44728-->
Como aquí conocemos el modelo, podemos evaluar la tabla con exactitud. Con $\gamma = 1$ y una recompensa de $1$ solo en la meta, el valor del estado inicial es la probabilidad de llegar a ella. Si partimos de valores nulos y ejecutamos $100$ barridos, la función `policy_evaluation` de la :numref:`sec_valueiter` calcula la probabilidad de llegar a la meta en un máximo de $100$ pasos. La función `success` utiliza ese cálculo para una política que especificamos con una fila de probabilidades de acción por estado. La máscara `live` marca las casillas en las que actúa el agente, y `greedy` contiene la política voraz de cada tabla. Para cada tabla, la celda muestra el error de los valores de estado, el error de los valores de acción y la mayor pérdida de valor que supone elegir una acción voraz según $Q^*$. También muestra las tasas de éxito exactas, la tasa de éxito de $\pi^*$ cuando actúa al azar con probabilidad $0.05$ y la mediana del número de pasos por ejecución:

<!--en:1499f299-->
La tercera línea da cero para todas las semillas de la comparación. En ninguna casilla se pierde valor según $Q^*$ al elegir la acción voraz aprendida. Por tanto, cada política voraz es óptima, con posibles diferencias en los desempates, y su tasa de éxito coincide exactamente con el $73\%$ de $\pi^*$. Este es el resultado habitual con ese número de episodios. En aproximadamente una de cada ocho ejecuciones, alguna acción voraz sigue siendo subóptima después de $4{,}000$ episodios. Por lo general, el costo es pequeño (la tasa de éxito se sitúa entre el $71\%$ y el $74\%$). En el peor caso, poco frecuente, el agente sigue prefiriendo la orden *derecha* en la casilla inicial y llega a la meta menos de la mitad de las veces. En esa casilla, los valores de las dos mejores acciones difieren en menos de $0.01$ según $Q^*$. En esa ejecución las estimaciones eran bajas. Una subestimación se corrige despacio porque el agente solo prueba esa acción cuando explora. Entre las semillas, el error de los valores de estado se mantiene como máximo en torno a $0.03$ respecto a $V^*$. El error de los valores de acción es varias veces mayor, aproximadamente entre $0.05$ y $0.17$. Los elementos de la tabla que corresponden a acciones que la política voraz no elige se actualizan principalmente cuando el agente explora, de modo que sus estimaciones se calculan con menos valores objetivo.

<!--en:27ce36d7-->
Si se obliga a la propia política $\pi^*$ a actuar al azar en uno de cada veinte pasos, solo llega a la meta aproximadamente el $54\%$ de las veces. Ese costo de exploración explica la meseta de la curva de entrenamiento cerca de $0.5$, incluso cuando la tabla aprendida induce una política voraz óptima.

<!--en:e8049ffc-->
Una ejecución suele requerir unos $96{,}000$ pasos de interacción con el entorno. La iteración de valores certificó $V^*$ tras $164$ barridos de $64$ actualizaciones de Bellman cada uno, unas $10{,}500$ actualizaciones en total. Cada actualización de Bellman lee una fila entera de la tabla de transiciones. Cada paso de interacción con el entorno revela un solo estado sucesor muestreado. El ejercicio :exref:`ex_qlearning-samples-backups` compara ambos recuentos y especifica qué información requiere cada operación.

<!--en:33fcf77e-->
Veamos los valores y las flechas que se obtuvieron con la primera semilla, junto a la solución exacta:

<!--en:a15af705-->
Las flechas de la política aprendida reproducen la estrategia de la :numref:`sec_valueiter`, que tiene en cuenta los deslizamientos, salvo en la casilla $6$, donde Q-learning da la orden *derecha* y $\pi^*$ da la orden *izquierda*. La casilla $6$ está entre los agujeros $5$ y $7$. Las dos órdenes tienen el mismo valor según $Q^*$, así que la diferencia entre las flechas se debe a que el empate exacto se resuelve de dos maneras distintas. Las estimaciones son más exactas en las casillas que el agente visita a menudo y menos exactas en la esquina superior derecha, que visita pocas veces.

<!--en:038b30e9-->
### Comparación de reglas para el tamaño de paso

<!--en:6ad62b70-->
En el hielo sin deslizamientos, los valores objetivo están libres de ruido de transición y el argumento de contracción anterior permite usar un tamaño de paso constante $\alpha = 0.9$. En estas condiciones, casi siempre basta con una octava parte de los episodios disponibles. En esta ejecución, la política voraz de la tabla final alcanza la meta en todos los episodios:

<!--en:3b3678ee-->
La ejecución en el hielo sin deslizamientos requiere unos $3{,}500$ pasos de interacción con el entorno, frente a unos $96{,}000$ en el hielo resbaladizo. En las pocas ejecuciones que fallan, el agente ha llegado a la meta tan pocas veces que su valor aún no se ha propagado hacia atrás hasta el estado inicial. En la :numref:`sec_exploration` estudiaremos este fallo de exploración. El ruido de transición determina la mayor parte del costo. En el hielo resbaladizo importa el tamaño de paso. Comparamos tres reglas con las mismas semillas y seguimos la evolución de un elemento de la tabla, $Q(s_0, \textrm{left})$. Su valor exacto, $0.180$, es el valor del estado inicial bajo $\pi^*$. El gráfico muestra la mediana de las estimaciones obtenidas con las distintas semillas y una banda que va del mínimo al máximo:

<!--en:d6f1a061-->
Con un tamaño de paso constante, la estimación nunca se estabiliza. En cada actualización, la estimación recorre el $90\%$ de la distancia que la separa del valor objetivo. Por eso, tras $4{,}000$ episodios, las estimaciones finales quedan muy dispersas alrededor de $0.180$, desde valores cercanos a $0.05$ hasta valores superiores a $0.25$. Con la regla por defecto, la diferencia final respecto al valor exacto suele ser de unos $0.02$ como máximo. La regla $1/(1 + n)$ también satisface las condiciones de Robbins-Monro. Sin embargo, con este número de episodios, la estimación queda por debajo de $0.03$ en todas las ejecuciones, una sexta parte del valor exacto. Los primeros valores objetivo, calculados a partir de una tabla de ceros, conservan el mismo peso que los posteriores. Esta convergencia lenta coincide con la predicción de Even-Dar y Mansour. Las condiciones garantizan la convergencia al límite. Para elegir una regla con un número finito de episodios también importa la rapidez de convergencia.

<!--en:06619221-->
### Realimentación entre la estimación y la recopilación de datos

<!--en:61cd5ba2-->
La política de comportamiento depende de las estimaciones actuales. Por eso, los errores de estimación cambian qué datos se recopilan a continuación. Si $Q(s, a)$ es demasiado alto, la política $\epsilon$-voraz elige $a$ con más frecuencia y recoge transiciones cuyos valores objetivo hacen bajar la estimación. Si $Q(s, a)$ es demasiado bajo, la acción solo se prueba cuando el agente explora. Como vimos en la ejecución anterior, en ese caso el error se corrige despacio. Así, las sobreestimaciones tienden a corregirse por sí solas, pero las subestimaciones carecen de ese mecanismo. Por eso, en la ejecución anterior con estimaciones bajas, el agente tardó tanto en cambiar la acción que elegía en el estado inicial.

<!--en:cf3e4aa1-->
En un punto fijo de la actualización, la corrección esperada se anula para cada par que visita la política de comportamiento. En esos pares se cumple $Q(s, a) = (\mathcal{T}Q)(s, a)$. El máximo en $\mathcal{T}Q$ también se calcula sobre elementos de pares que nunca se visitan. Sus valores quedan sin restringir, así que la tabla puede satisfacer las ecuaciones de los pares visitados y aun así contener valores incorrectos. Por eso, el resultado de convergencia exige que se prueben todos los pares. Cuando el agente aprende de un registro fijo de transiciones, desaparece la realimentación entre las estimaciones y los datos que se recogen. Volveremos a ese caso en el capítulo siguiente.

<!--en:453a9043-->
## Aprendizaje off-policy

<!--en:449b7134-->
Al tomar el máximo en el valor objetivo, Q-learning estima los valores de una política mientras sigue otra. En las dos subsecciones siguientes veremos por qué este aprendizaje es off-policy y qué sesgo introduce el máximo.

<!--en:7ea44568-->
### El valor objetivo off-policy y SARSA

<!--en:5c7f78da-->
El término $\max_{a'}$ de la :eqref:`eq_td_error` evalúa lo que ocurriría si se siguiera la política voraz a partir de $s'$, con independencia de la siguiente acción de la política de comportamiento. Por eso, Q-learning es un método *off-policy*. Estima los valores de la política voraz con datos que genera la política de exploración $\pi_e$. En la alternativa on-policy, el término de bootstrapping usa el valor de la acción $a'$ que la política de comportamiento elige en $s'$,

<!--en:3dd16099-->
El nombre *SARSA* proviene de la tupla $(s, a, r, s', a')$ que se usa en cada actualización :cite:`Rummery.Niranjan.1994,Sutton.Barto.2018`. Con una política de comportamiento fija, el punto fijo de la actualización esperada de SARSA es la solución de la ecuación de esperanza de Bellman para $\pi_e$. Así, SARSA aprende $Q^{\pi_e}$, los valores de la política de exploración que incorporan el efecto de sus acciones aleatorias. En el lago resbaladizo, un agente SARSA que mantuviera $\epsilon = 0.05$ asignaría a las casillas contiguas a los agujeros valores inferiores a los que alcanza allí $\pi^*$, porque algunos pasos al azar lo harían caer en un agujero. Q-learning puede seguir explorando y aun así obtener una política voraz que coincida con $\pi^*$, como vimos antes. Esa misma propiedad le permite aprender de experiencias anteriores, de otro agente o de un registro fijo, siempre que los datos cubran los pares estado-acción que necesita la política voraz. Al sustituir la tabla por redes, esta flexibilidad puede volver inestable el aprendizaje, como veremos en «Aproximación de funciones en el aprendizaje por refuerzo».

<!--en:9d46ae7f-->
### Sesgo de maximización

<!--en:286a23f0-->
El máximo de varias estimaciones ruidosas tiende a superar el máximo de sus medias, porque favorece los elementos cuyo error resulta positivo. Como el máximo es una función convexa, $\mathbb{E}[\max_{a'} \hat{Q}(s', a')] \geq \max_{a'} \mathbb{E}[\hat{Q}(s', a')]$. Todo valor objetivo cuyo término de bootstrapping se calcula a partir de una fila con estimaciones ruidosas hereda este *sesgo de maximización*. Lo vemos en las curvas anteriores para las distintas reglas del tamaño de paso. Con la regla predeterminada, la estimación de $Q(s_0, \textrm{left})$ primero supera $0.180$ y solo después se estabiliza. Sin ruido, esto no podría ocurrir. Si partimos de una tabla de ceros y las recompensas nunca son negativas, cada actualización exacta de Bellman mantiene los valores o los eleva hacia $Q^*$. Por tanto, la iteración de valores se acerca a $0.180$ desde abajo. En cambio, la curva de la mediana se mantiene en torno a $0.22$ o por encima desde el episodio $500$ hasta el episodio $1{,}500$. El ruido eleva la estimación al tomar el máximo. Los máximos de las ejecuciones que se muestran están entre $0.2$ y $0.33$, aproximadamente. De las doce ejecuciones con distintas semillas, la mayoría supera el valor exacto por un margen que va de unas centésimas a más de una décima. Con un tamaño de paso constante, las estimaciones son más ruidosas y superan el valor exacto por un margen aún mayor. Rondan $0.5$ durante buena parte de los primeros mil episodios.

<!--en:536f2e19-->
El sesgo disminuye a medida que convergen las estimaciones de la tabla, pero puede persistir con la aproximación de funciones, donde el ruido no desaparece. Double Q-learning mantiene dos estimadores. Usa uno para elegir la acción de mayor valor estimado y el otro para evaluarla. Así elimina el sesgo al alza, aunque sus estimaciones pueden quedar por debajo del valor real :cite:`vanHasselt.2010`. En el ejercicio :exref:`ex_qlearning-maximization-bias` se implementa el método para una tarea en la que el sesgo lleva al agente a elegir la acción equivocada.

<!--en:1e62898a-->
## Planificación en un modelo aprendido

<!--en:a4135651-->
Q-learning usa cada transición una sola vez. Actualiza un elemento de la tabla y descarta la muestra. La próxima vez que cambie el valor de la meta, esa transición ya no estará disponible para propagar el cambio hacia atrás. También podemos contar esas mismas transiciones. Sea $N(s, a, s')$ el recuento de transiciones observadas desde $s$ con la acción $a$ y destino $s'$, y sea $N(s, a) = \sum_{s'} N(s, a, s')$. A partir de estos recuentos estimamos el modelo,

<!--en:f68165ab-->
donde las dos cantidades son la frecuencia empírica de cada estado sucesor y la recompensa media de cada par estado-acción. El método de *equivalencia de certeza* (en inglés, certainty equivalence) aplica la iteración de valores a $(\hat{P}, \hat{r})$ como si la estimación fuera exacta. Así podemos resolver el problema sin modelo con el método de la :numref:`sec_valueiter`.

<!--en:798fb7e3-->
`Counts` actúa como intermediario con el entorno. Deja que cada paso transcurra sin cambios, registra $N(s, a, s')$ y acumula las recompensas. Como `q_learning` solo interactúa con el entorno mediante `reset` y `step`, se ejecuta sin cambios con el intermediario y aprende la misma tabla que aprendería sin él. Para cada par visitado, `learned_model` divide los recuentos de transiciones y la suma de las recompensas por el número de visitas al par para obtener $\hat{P}$ y $\hat{r}$. Devuelve el modelo como un objeto `d2l.TabularMDP`. Las filas de los pares que nunca se probaron quedan en cero, por lo que el planificador trata esos pares como callejones sin salida de valor nulo:

<!--en:270c1e87-->
¿Cuánto mejor aprovecha el modelo los datos? Damos a Q-learning un presupuesto de $500$ episodios y otro de $2{,}000$. Cada presupuesto corresponde a una ejecución completa con su propia regla para la tasa de exploración. Con las transiciones de cada ejecución comparamos dos tablas. Una es la que aprendió Q-learning. La otra contiene los valores de acción del modelo estimado, que obtenemos con una actualización de Bellman a partir de la solución de la iteración de valores en ese modelo. `grade` devuelve el error en la norma del supremo de los valores de estado respecto a `V_star` y la probabilidad exacta de éxito de la política voraz de la tabla, calculada por `success`:

<!--en:c43df607-->
Con pocos datos, unos $10{,}000$ pasos de interacción con el entorno, la planificación produce la mejor de las dos políticas voraces. Esta política suele alcanzar la meta unas dos de cada tres veces, frente a aproximadamente una de cada dos con la política de Q-learning. En unas nueve de cada diez ejecuciones, la política obtenida por planificación fue al menos tan buena como la de Q-learning. Con este presupuesto, unas pocas casillas que apenas se visitan determinan el error máximo de los valores de estado. Ese error suele ser menor con el modelo, aunque en las cinco ejecuciones que se muestran aquí fue menor con Q-learning. Con unos $47{,}000$ pasos, ambas políticas voraces son óptimas en la mayoría de las ejecuciones y los valores obtenidos por planificación presentan aproximadamente la mitad del error. Con casi todas las semillas, esos valores fueron más exactos que los de Q-learning y tuvieron un error similar al de las tablas de Q-learning tras el doble de episodios. La transición que calculamos a mano muestra por qué. En cada visita, Q-learning propaga el valor hacia atrás una sola transición. Para calcular el valor objetivo usa la tabla, que aún contiene errores cuando se observa la transición. El modelo incorpora todas las transiciones en sus recuentos. En cada uno de los pocos cientos de barridos de la iteración de valores, la recompensa de la meta se propaga a través de todas ellas. El ejercicio :exref:`ex_qlearning-batch-td-monte-carlo` muestra el mismo efecto en un proceso con dos estados.

<!--en:8f429352-->
El modelo tiene sus propios costos. Almacena $|\mathcal{S}|^2 |\mathcal{A}|$ recuentos. Aquí son unos mil números, pero con un espacio de estados grande serían demasiados. Además, cada nuevo lote (en inglés, batch) de datos obliga a resolver de nuevo el problema de planificación con el modelo actualizado. El planificador confía por completo en la estimación. Un par que nunca se ha probado parece carecer de valor. Si un par se probó una sola vez y dio un resultado favorable por azar, parece mejor de lo que es. En la :numref:`sec_model_based` ajustamos un modelo de Pendulum mediante regresión y lo usamos para planificar. Allí la regresión cumple la función que aquí tienen los recuentos.

<!--en:3364ec8f-->
El agente ya puede aprender los valores de acción óptimos solo a partir de muestras y usarlos para actuar. También puede construir un modelo con esas mismas muestras y usarlo para planificar. Ambas opciones dependen de cómo se recopilen los datos. La regla $\epsilon$-voraz que usamos aquí es rudimentaria. Cuando el agente sigue incluso la política $\pi^*$, la tasa de éxito baja de su valor habitual si se le obliga a actuar al azar en uno de cada veinte pasos. Con esos pasos al azar, alcanza la meta en torno al $54\%$ de las veces, frente al $73\%$ que alcanza al seguir la política voraz en todos los pasos. Además, para elegir una acción voraz a partir de una tabla se necesita un conjunto finito de acciones sobre el que calcular el máximo. En la :numref:`sec_exploration` veremos si otra regla de exploración permite aprender lo mismo con un costo menor. Más adelante en el capítulo aprenderemos directamente la política.

<!--en:30ac03ff-->
## Resumen

<!--en:4b56f23f-->
Q-learning sustituye la esperanza de la actualización de Bellman por una estimación basada en una sola transición observada. Al elemento de la tabla que corresponde al par visitado se le suma el producto del tamaño de paso $\alpha$ por el error de diferencia temporal $\delta$. En esperanza, esta actualización equivale a un paso amortiguado de iteración de valores. Como el operador de Bellman es una contracción, Q-learning tabular converge a $Q^*$ si se prueba cada par estado-acción infinitas veces y los tamaños de paso satisfacen las condiciones de Robbins-Monro. Q-learning es un método que usa el semigradiente. Cuando las transiciones son aleatorias, el descenso de gradiente sobre el cuadrado del error de diferencia temporal converge a otro punto. Esta diferencia se debe al problema del doble muestreo. En el lago resbaladizo, la política voraz que se obtiene de la tabla aprendida suele ser óptima al final de una ejecución. La regla para el tamaño de paso determina la rapidez con que se alcanza esa política. El máximo en el valor objetivo hace que el método sea off-policy e introduce un sesgo al alza mientras las estimaciones estén sujetas a ruido. Si contamos las mismas transiciones y planificamos con el modelo estimado, obtenemos valores más exactos con los mismos datos, a costa de almacenar y resolver el modelo.

<!--en:2294243a-->
## Ejercicios

<!--en:82cde62d-->
1. **TD por lotes frente a Monte Carlo.** Un proceso de recompensa de Markov es un MDP sin acciones. Cada estado tiene una distribución conjunta fija para la recompensa y el estado sucesor. Considere un proceso de este tipo con dos estados no terminales, $x$ e $y$, y con $\gamma = 1$. Un lote contiene ocho episodios. Uno pasa de $x$ a $y$ con recompensa $0$ y luego termina con recompensa $0$. Seis comienzan en $y$ y terminan con recompensa $1$. El último comienza en $y$ y termina con recompensa $0$. Para los valores de estado, TD(0) aplica la variante sin máximo de la :eqref:`eq_td_error`. La actualización es $V(s) \leftarrow V(s) + \alpha \big(r + \gamma V(s') - V(s)\big)$.
    1. Calcule a partir del lote las estimaciones de Monte Carlo de $V(x)$ y $V(y)$. Calcule también los valores a los que converge TD(0) cuando vuelve a procesar el mismo lote muchas veces con un tamaño de paso pequeño.
    1. ¿Qué par de estimaciones tiene menor error cuadrático en los ocho retornos observados?
    1. Estime las probabilidades de transición y las recompensas esperadas del proceso a partir de los recuentos y resuelva exactamente su ecuación de Bellman. ¿Cuál de los dos pares de estimaciones reproduce la solución?
    1. ¿Qué par esperaría que predijera mejor los retornos de futuros episodios que comiencen en $x$? ¿Bajo qué supuesto sobre el proceso?

    *Adaptado de Richard S. Sutton y Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    ejemplo 6.4.*
   :exlabel:`ex_qlearning-batch-td-monte-carlo`

<!--en:c788c1fe-->
1. **El truncamiento tratado como terminación.** Una tarea tiene un estado y una acción, da una recompensa de $1$ en cada paso y nunca termina. Un límite de tiempo trunca cada episodio tras $H$ pasos, como hace `FrozenLake-v1` tras $100$ pasos. Una implementación incorrecta usa `terminated or truncated` en lugar de `terminated` para anular el término de bootstrapping.
    1. Con tamaños de paso decrecientes, la estimación converge al valor para el cual se anula la actualización esperada al promediar sobre las $H$ transiciones de un episodio. Halle ese valor en función de $\gamma$ y $H$ y compárelo con el valor correcto $1/(1 - \gamma)$ para $\gamma = 0.95$ y $H = 100$. ¿Cuál es el factor de descuento efectivo de la implementación incorrecta?
    1. Suponga ahora que el límite de tiempo forma parte de la tarea, de modo que el retorno sí deja de acumularse tras $H$ pasos. Demuestre que ningún número por sí solo da el valor correcto del estado en todos los pasos. Añada al estado el número $h$ de pasos restantes, como en el ejercicio :exref:`ex_mdp-time-limits` de la :numref:`sec_mdp`. Halle el valor de cada estado $(s, h)$ y demuestre que la máscara `terminated or truncated` es correcta en ese caso.
   :exlabel:`ex_qlearning-truncation-termination`

<!--en:221a3720-->
1. **SARSA y Q-learning con selección voraz.** SARSA sustituye el máximo de la :eqref:`eq_td_error` por el valor de la acción $a'$ que la política de comportamiento elige en $s'$, como en la :eqref:`eq_qlearning_sarsa`. Una implementación de SARSA elige $a'$ antes de actualizar $Q(s, a)$ y ejecuta $a'$ en el paso siguiente. Suponga que ambos métodos eligen de forma voraz las acciones según sus tablas actuales y aplican la misma regla fija de desempate. ¿Son entonces SARSA y Q-learning el mismo algoritmo? ¿Eligen siempre las mismas acciones y hacen las mismas actualizaciones? Si difieren, construya un ejemplo con una transición del lago sin deslizamientos y valores de la tabla tales que los dos métodos elijan acciones distintas en el paso siguiente.

    *Adaptado de Richard S. Sutton y Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    ejercicio 6.12.*
   :exlabel:`ex_qlearning-greedy-sarsa`

<!--en:61ee3bbd-->
1. [code] **El contraejemplo del doble muestreo.** ● Construya un MDP con tres estados y una acción por estado. Desde el estado $s$, la acción da una recompensa de $0$ y lleva a $u_1$ o a $u_2$ con probabilidad $1/2$ en cada caso. Desde $u_1$, la acción da una recompensa de $1$ y el episodio termina. Desde $u_2$, da una recompensa de $0$ y el episodio también termina. Denote los tres elementos de la tabla por $Q(s)$, $Q(u_1)$ y $Q(u_2)$.
    1. Calcule las derivadas de un término de la función objetivo muestral de la :eqref:`q_learning_optimization_problem` respecto a los elementos de la tabla. ¿Para qué elementos son distintas de cero las derivadas? ¿Cuáles de esas derivadas omite la actualización de semigradiente de la :eqref:`eq_td_error`?
    1. Escriba los valores de $Q^*$ para los tres elementos.
    1. Con una distribución $d$ uniforme sobre los tres pares, escriba explícitamente la función objetivo poblacional de la :eqref:`eq_double_sampling` y halle su minimizador en forma cerrada en función de $\gamma$. En el minimizador, ¿qué elementos quedan por encima o por debajo de sus valores en $Q^*$?
    1. Visite los tres pares con la misma frecuencia. Con un tamaño de paso decreciente, aplique la actualización de semigradiente y, por separado, el descenso de gradiente estocástico con la derivada completa del apartado (a). Compruebe que los dos métodos convergen a los puntos predichos en los apartados (b) y (c), respectivamente.
    1. Suponga que se puede reiniciar el entorno en $s$ para obtener dos sucesores independientes en cada visita a $s$. Use uno en el valor objetivo y el otro en la derivada del apartado (a). Demuestre que el gradiente estocástico resultante es un estimador insesgado del gradiente del cuadrado del residuo de Bellman. Compruebe mediante una simulación que el método converge a $Q^*$.
   :exlabel:`ex_qlearning-double-sampling-counterexample`

<!--en:ab077ea7-->
1. [code] **Tamaños de paso con un presupuesto finito.** ● En esta sección comparamos un tamaño de paso constante con las reglas $\alpha = 1/(1 + c\, n)$ para $c = 0.1$ y $c = 1$, donde $n$ cuenta las visitas al elemento de la tabla, incluida la actual. Para el análisis, trate los valores objetivo que recibe un elemento como realizaciones aleatorias independientes con media $m$ y varianza $\sigma^2$.
    1. Para un tamaño de paso $\alpha$ constante, halle la varianza de la estimación tras muchas actualizaciones. Evalúela para $\alpha = 0.9$ en el elemento $Q(s_0, \textrm{left})$. Tome como valores objetivo $r + \gamma V^*(s')$, con $s'$ extraído de la distribución `mdp.P[0, a0]`, y use `V_star` de la sección. Compare la desviación estándar resultante con la dispersión de las estimaciones finales con tamaño de paso constante que se muestran en la sección, en torno al valor exacto $0.180$. ¿Qué supuesto del análisis deja de cumplirse para este elemento y de dónde procede el resto de la dispersión?
    1. Para $c = 1$, exprese la estimación tras $n$ visitas como una suma ponderada del valor inicial y los $n$ valores objetivo. ¿Qué peso recibe la inicialización en cero?
    1. Para un valor cualquiera de $c$, exprese como producto el peso del $k$-ésimo valor objetivo tras $n$ visitas. Compare el logaritmo del producto con una integral para demostrar que el peso varía como $k^{1/c - 1}$ en función de $k$ para índices grandes con $k \leq n$. Con $c = 0.1$, ¿cómo se ponderan los primeros valores objetivo, que se calcularon cuando la tabla aún era poco exacta?
    1. Haga un barrido con $c \in \{0.01, 0.03, 0.1, 0.3, 1\}$ en el lago resbaladizo, con cinco semillas por valor. Represente en función de $c$ tanto el error final $|\hat{Q}(s_0, \textrm{left}) - Q^*(s_0, \textrm{left})|$ como el error en la norma del supremo $\|\hat{Q} - Q^*\|_\infty$ sobre todos los elementos de la tabla. Explique la forma de las curvas a partir de los apartados (a) y (c). ¿Se elige el mismo valor de $c$ con las dos medidas de error?
   :exlabel:`ex_qlearning-step-sizes`

<!--en:0467eb2c-->
1. [code] **Muestras frente a actualizaciones de Bellman.** ● Tome `Q_star` como referencia exacta.
    1. Registre $\|\hat{Q} - Q^*\|_\infty$ después de cada episodio de `q_learning` en el lago resbaladizo y represente ese error en función del número de pasos de interacción con el entorno que contabiliza `visits`. En los mismos ejes, represente el error de la iteración de valores. Para obtener $Q_k$, aplique `mdp.backup` al resultado de la $k$-ésima iteración de `d2l.value_iteration`. Use como coordenada horizontal el número de actualizaciones de Bellman, a razón de $64$ por barrido. ¿Cuántas actualizaciones necesita la iteración de valores para alcanzar el error de Q-learning tras $4000$ episodios?
    1. Ejecute `q_learning` en `Counts(env)` y, tras $100$, $400$, $1000$ y $4000$ episodios, resuelva el modelo que devuelve `learned_model` mediante `d2l.value_iteration`, como en la sección. Añada al gráfico el error de los valores de acción del modelo en los puntos correspondientes a esos recuentos de pasos de interacción con el entorno. ¿Cuántos pasos de interacción con el entorno necesita el método con el modelo estimado para alcanzar el error de Q-learning tras $4000$ episodios? ¿Cuántas actualizaciones de Bellman cuesta resolver el modelo cada vez?
    1. La iteración de valores requiere actualizaciones de Bellman con el modelo. Q-learning requiere pasos de interacción con el entorno. El método con el modelo estimado del apartado (b) requiere ambas cosas. Suponga que un paso de interacción con el entorno tiene el mismo costo de cálculo que $b$ actualizaciones de Bellman. A partir de sus mediciones, determine para qué intervalo de $b$ alcanza cada uno de los tres métodos el error de Q-learning tras $4000$ episodios con el menor costo total. ¿Cuáles de los métodos puede usar un agente sin acceso al núcleo de transición?
   :exlabel:`ex_qlearning-samples-backups`

<!--en:631dde7a-->
1. [code] **Sesgo de maximización en una tarea con dos estados.** ● Cada episodio comienza en el estado $s_0$, que ofrece dos acciones. Con *derecha*, el episodio termina con recompensa $0$. Con *izquierda*, el agente pasa al estado $s_1$ con recompensa $0$. En $s_1$, cada una de las $m$ acciones termina el episodio con una recompensa que se extrae de $\mathcal{N}(-0.1, 1)$, por lo que elegir *izquierda* es un error. Use $\gamma = 1$, un tamaño de paso constante $\alpha = 0.1$, valores iniciales nulos y `epsilon_greedy` con $\epsilon = 0.1$.
    1. Implemente Q-learning tabular para $m = 10$. Represente en función del índice del episodio la fracción de ejecuciones en las que el agente elige *izquierda* en $s_0$. Calcule esa fracción sobre $1000$ ejecuciones de $300$ episodios cada una. ¿Qué fracción se observaría con un agente $\epsilon$-voraz que eligiera sus acciones a partir de $Q^*$?
    1. Double Q-learning :cite:`vanHasselt.2010` mantiene dos tablas $Q_1$ y $Q_2$, elige las acciones con la regla $\epsilon$-voraz aplicada a $Q_1 + Q_2$ y lanza una moneda equilibrada en cada transición. Si sale cara, aplica la actualización
       $$Q_1(s, a) \leftarrow Q_1(s, a) + \alpha \big( r + \gamma\, Q_2(s', \mathrm{argmax}_{a'} Q_1(s', a')) - Q_1(s, a) \big),$$
       y, si sale cruz, aplica la misma actualización con los papeles de las dos tablas intercambiados. Añada al gráfico la curva de Double Q-learning.
    1. Tras elegir *izquierda*, la recompensa de cada acción en el estado sucesor tiene media negativa. Explique cómo, pese a ello, la estimación de $Q(s_0, \textrm{left})$ que obtiene Q-learning llega a ser positiva. Prediga cómo cambia la curva de Q-learning para $m = 1$ y para $m = 100$, y compruebe su predicción. Para $m = 100$, ¿qué parte del efecto se debe al ruido de las estimaciones y qué parte a las acciones que nunca se han probado?

    *Adaptado de Richard S. Sutton y Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    ejemplo 6.7.*
   :exlabel:`ex_qlearning-maximization-bias`

<!--en:1eaf2b87-->
1. [code] **SARSA y Q-learning en el acantilado.** ● En `CliffWalking-v1`, el agente recorre una cuadrícula de $4 \times 12$ desde la esquina inferior izquierda hasta la inferior derecha. Cada paso da una recompensa de $-1$, salvo que el agente caiga por el acantilado que se extiende a lo largo del borde inferior. En ese caso, recibe $-100$ y vuelve al inicio. Use $\gamma = 1$ y un tamaño de paso constante $\alpha = 0.5$. Mantenga fijo $\epsilon = 0.1$.
    1. Escriba `sarsa` a partir de una copia de `q_learning`. La función debe elegir la siguiente acción $a'$ con `d2l.epsilon_greedy` antes de actualizar la tabla, usarla en el valor objetivo de la :eqref:`eq_qlearning_sarsa` y ejecutarla después de la actualización. Entrene ambos métodos durante $500$ episodios con cada una de diez semillas y represente el retorno por episodio.
    1. Siga desde el inicio la política voraz de cada tabla final. ¿Qué camino aprende cada método y qué longitud tiene? ¿Qué método acumula más recompensa mientras aprende? ¿Por qué el método que aprende el camino más corto y el que acumula más recompensa durante el entrenamiento son distintos?
    1. Haga que $\epsilon$ disminuya hasta cero durante el entrenamiento. ¿Qué ocurre con los dos caminos aprendidos y qué valores aprende cada método en el límite?

    *Adaptado de Richard S. Sutton y Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    ejemplo 6.6.*
   :exlabel:`ex_qlearning-cliff-walking`

<!--en:f8c6172a-->
[Discusiones](https://d2l.discourse.group/t/36797)

<!--en:356fdf80-->
Aprendizaje por diferencias temporales<br>**actualizaciones de Bellman por muestreo · Q-learning y SARSA · sesgo asociado al problema del doble muestreo · tamaños de paso de Robbins-Monro · sesgo de maximización · planificación por equivalencia de certeza**

<!--en:2f1f4b17-->
::: {.slide title="Aprendizaje de una política sin la tabla de transiciones P"}

<!--en:b0445376-->
[Motivación y modelo mental]{.kicker}

<!--en:0ab460ad-->
La programación dinámica sumaba las contribuciones de todos los deslizamientos posibles con el tensor conocido $P(s' \mid s, a)$. En cambio, en un lago desconocido, el agente solo observa la transición que ocurre en cada paso:

<!--en:13ec2826-->
- **Una sola muestra:** Al dar la orden *abajo* en la casilla 9, se observa una sola realización aleatoria $(r, s')$ del entorno. La distribución completa $(1/3, 1/3, 1/3)$ sobre las casillas 8, 13 y 10 queda fuera del alcance del agente.

<!--en:fe810973-->
- **Aproximación estocástica:** Sutton (1988) y Watkins (1989) sustituyeron la esperanza exacta de la actualización de Bellman por una estimación basada en un único sucesor observado y dieron un pequeño paso amortiguado $\alpha$ hacia esa estimación.

<!--en:d826ecad-->
::: {.slide title="Por qué el control sin modelo aprende los valores de acción Q"}

<!--en:1825611e-->
[Valores de estado frente a valores de acción]{.kicker}

<!--en:498c3c69-->
- **Por qué no basta una muestra para la actualización de $V^*(s)$:** En $\max_a \mathbb{E}_{s'}[r + \gamma V(s')]$, el máximo $\max_a$ queda *fuera* de la esperanza.

<!--en:28382a73-->
- **Por qué basta una muestra para la actualización de $Q^*(s, a)$:** Para un par fijo $(s, a)$, la esperanza $\mathbb{E}_{s'}$ queda *fuera* del máximo $\max_{a'} Q(s', a')$. Por tanto, $r + \gamma \max_{a'} Q(s', a')$ es una estimación insesgada de $(\mathcal{T}Q)(s, a)$ basada en una sola muestra.

<!--en:fafe2110-->
::: {.slide title="De las actualizaciones exactas de Bellman a los valores objetivo por muestreo"}

<!--en:ecb9103a-->
[La actualización de Q-learning]{.kicker}

<!--en:0ba3b488-->
Al comparar los paneles (c) y (d), se ve cómo Q-learning sustituye el promedio sobre las transiciones posibles del entorno por la única transición observada y conserva la maximización voraz en el estado siguiente $s'$:

<!--en:6aa19915-->
- **Error de diferencia temporal (TD) $\delta_t$:** Mide la diferencia entre el valor objetivo a un paso obtenido por bootstrapping, $y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$, y la estimación actual $Q(s_t, a_t)$.

<!--en:c732830b-->
::: {.slide title="Bootstrapping frente a estimación de Monte Carlo"}

<!--en:eb86dc8c-->
[Compromiso entre sesgo y varianza en los valores objetivo]{.kicker}

<!--en:b7bc5ff4-->
- **Valor objetivo de Monte Carlo ($R_t = \sum_{k \geq 0} \gamma^k r_{t+k}$):** Solo se obtiene al terminar el episodio. Estima sin sesgo los valores de acción $Q^{\pi_e}$ de la política de comportamiento, pero su varianza es alta por la aleatoriedad de todas las transiciones restantes.

<!--en:6f880448-->
- **Valor objetivo de TD a un paso ($y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$):** Permite actualizar la tabla en línea tras cada transición, con poca varianza por paso. Al estimar $Q^*$ de forma off-policy, se sustituye el ruido del resto del episodio por el sesgo actual de la tabla.

<!--en:c7041c83-->
::: {.slide title="Propagación del valor hacia atrás de una visita a otra"}

<!--en:5111126b-->
[Ejemplo de cálculo a mano]{.kicker}

<!--en:c1eba7bf-->
- **Primera llegada a la meta ($14 \xrightarrow{\textrm{right}} 15$):** Con el valor objetivo terminal $y = 1$, la actualización da $Q(14, \textrm{right}) \leftarrow 0.500$.

<!--en:7076647d-->
- **Paso a la casilla 14 ($13 \xrightarrow{\textrm{right}} 14$):** Por bootstrapping se obtiene $y = 0.95(0.500) = 0.475$ y se actualiza $Q(13, \textrm{right}) \leftarrow 0.238$.

<!--en:cefdc94f-->
- **Deslizamiento hasta la casilla 10, aún sin visitar ($14 \xrightarrow{\textrm{right}} 10$):** Con el valor objetivo $y = 0$, la estimación baja a $Q(14, \textrm{right}) \leftarrow 0.250$. Esto muestra por qué $\alpha_n$ debe disminuir.

<!--en:1f050bb8-->
::: {.slide title="Por qué Q-learning usa el semigradiente en lugar de mínimos cuadrados"}

<!--en:d229612b-->
[El problema del doble muestreo]{.kicker}

<!--en:9733aff9-->
- **Por qué falla el gradiente completo de $\delta^2$ (Baird, 1995):** Minimizar la media empírica de $\delta_i^2$ penaliza la varianza del valor objetivo debida a la transición, $\textrm{Var}(y \mid s, a)$. Así se acercan entre sí los valores de las dos ramas aleatorias, $Q(u_1), Q(u_2)$.

<!--en:bff111d8-->
- **Solución con semigradiente:** Mantener fijo el valor objetivo $y_i = r_i + \gamma \max_{a'} Q(s_i', a')$ durante el paso. La corrección esperada es proporcional al error medio $\mathbb{E}[\delta \mid s, a] = (\mathcal{T}Q)(s, a) - Q(s, a)$.

<!--en:91a7e54a-->
::: {.slide title="Tamaños de paso de Robbins-Monro y convergencia"}

<!--en:92092676-->
[Reducción del ruido de transición mediante el promedio]{.kicker}

<!--en:d74843d6-->
En la $n$-ésima visita al par $(s, a)$, con $\alpha_n = 1/n$ se obtiene la media muestral exacta de los valores objetivo. En el caso general, Robbins y Monro (1951) exigen dos condiciones:

<!--en:d593e228-->
- **Teorema de convergencia asintótica (Watkins y Dayan, 1992):** En un MDP finito con $\gamma < 1$, si cada par $(s, a)$ se visita infinitas veces y $\alpha_n(s, a)$ satisface las condiciones de Robbins-Monro, entonces $Q_n \to Q^*$ con probabilidad $1$.

<!--en:9bf2ec86-->
- **Limitación de $\alpha_n = 1/n$ con un número finito de pasos:** Se da el mismo peso a los valores objetivo iniciales (obtenidos por bootstrapping cuando casi todos los elementos de $Q$ aún valían cero) y a los posteriores. El número de actualizaciones necesarias puede crecer exponencialmente con $1/(1-\gamma)$ (Even-Dar y Mansour, 2003).

<!--en:debee8b2-->
- **Ponderación polinómica por defecto:** La regla $\alpha_n = 1/(1 + 0.1\,n)$ satisface las condiciones de Robbins-Monro. El peso del $k$-ésimo valor objetivo es proporcional, en el límite, a $\approx k^9$. Así, los primeros valores objetivo iguales a cero pierden peso rápidamente.

<!--en:b0f73b5f-->
::: {.slide title="Enmascaramiento del término de bootstrapping solo al terminar el proceso"}

<!--en:8f52446a-->
[Tratamiento correcto del final de los episodios]{.kicker}

<!--en:a1f09f98-->
Al llegar al estado $s'$, se anula el término de bootstrapping $\max_{a'} Q(s', a')$ si el proceso termina (`terminated=True`), pero se conserva si el episodio se trunca por el límite de tiempo (`truncated=True`):

<!--en:0290dce9-->
- **Agujeros y meta:** Son estados terminales con retorno futuro cero, por lo que la máscara `(1 - terminated)` anula la contribución de `Q[s_next].max()`.

<!--en:74bd13bc-->
- **Límite de tiempo de 100 pasos:** El registro se interrumpe en una casilla desde la que el agente aún puede actuar. Aplicar la máscara en caso de `truncated` acercaría erróneamente a cero los valores estimados cerca del paso 100.

<!--en:c66251ee-->
::: {.slide title="Política de comportamiento épsilon-voraz con desempate"}

<!--en:1d01f36f-->
[Cobertura de todos los pares estado-acción]{.kicker}

<!--en:69ef0087-->
La política de comportamiento $\pi_e$ explora con probabilidad $\epsilon$ para evitar que la selección voraz se atasque en una tabla de ceros aún sin visitas o descarte para siempre una acción subestimada:

<!--en:2ae3818e-->
- **Por qué es esencial el desempate aleatorio:** En una tabla de ceros, `np.argmax` siempre devuelve el índice `0` (*izquierda*). Si las acciones empatadas se eligen con igual probabilidad, se exploran distintas acciones incluso cuando $\epsilon$ es pequeño.

<!--en:76759ca2-->
::: {.slide title="Bucle de entrenamiento de Q-learning tabular"}

<!--en:908271a0-->
[Implementación en NumPy]{.kicker}

<!--en:fcfdcd06-->
`q_learning` reduce $\epsilon$ linealmente de $1.0$ a $0.05$ durante la primera mitad del entrenamiento y ajusta el tamaño de paso de cada par según su recuento de visitas `visits[s, a]`:

<!--en:30342af8-->
- **Solo aritmética de índices:** En cada paso de interacción con el entorno se actualiza un solo elemento de la tabla, `Q[s, a]`, en tiempo $O(|\mathcal{A}|)$. Para ello basta con `(s, a, r, s_next, terminated)`.

<!--en:46ea1a8f-->
::: {.slide title="Por qué la curva de entrenamiento alcanza una meseta cerca de 0.50"}

<!--en:2b4e4bb4-->
[Retorno de la política de comportamiento frente a evaluación de la política voraz]{.kicker}

<!--en:4e6e9d05-->
Con 5 semillas y $4{,}000$ episodios por semilla en FrozenLake con hielo resbaladizo, la media móvil de los retornos de entrenamiento, calculada sobre 200 episodios, sube y se estabiliza cerca de $0.50$:

<!--en:ded4fb6a-->
- **Qué mide la curva:** Los retornos de entrenamiento miden el rendimiento de la *política de comportamiento* $\pi_e$, que sigue eligiendo una acción al azar en uno de cada veinte pasos ($\epsilon = 0.05$) después del episodio $2{,}000$.

<!--en:c3220adb-->
- **Costo de la exploración:** Incluso para la política óptima exacta $\pi^*$, imponer la exploración al azar con $\epsilon = 0.05$ reduce la tasa de éxito en un máximo de 100 pasos del **$73.0\%$ al $53.7\%$**.

<!--en:0a8bd8c1-->
::: {.slide title="Evaluación de las tablas aprendidas respecto a V* y Q* exactos"}

<!--en:7d16f0b2-->
[Evaluación exacta con el modelo]{.kicker}

<!--en:12205e5f-->
La evaluación exacta de las políticas voraces aprendidas $\mathrm{argmax}_a \hat{Q}(s, a)$ con $\epsilon = 0$ muestra que se recuperó una política óptima con cada semilla de la comparación:

<!--en:4a420ff4-->
- **Arrepentimiento nulo de la política voraz:** Con cada semilla de la comparación, el arrepentimiento según $Q^*$ es de $0.000$ y la política voraz alcanza la tasa de éxito óptima del **$73.0\%$** para el criterio con descuento. La mediana es de $\approx 96{,}000$ pasos de interacción con el entorno.

<!--en:f5b9cabf-->
- **Error asimétrico:** Los valores de estado $\max_a \hat{Q}(s, a)$ difieren de $V^*$ a lo sumo en $0.03$. Los elementos de la tabla correspondientes a acciones subóptimas presentan errores mayores ($0.05$-$0.17$). Esas acciones se prueban sobre todo durante la exploración aleatoria.

<!--en:f11a23a3-->
::: {.slide title="Tabla Q aprendida frente a iteración de valores exacta"}

<!--en:775e9956-->
[Visualización de la política voraz]{.kicker}

<!--en:0263a7de-->
Al comparar los valores aprendidos $\max_a \hat{Q}(s, a)$ y las órdenes de la política voraz de la semilla 0 con los resultados de la iteración de valores exacta, se confirma que la estrategia tiene en cuenta los deslizamientos:

<!--en:7e587962-->
- **Resolución de un empate exacto en la casilla 6:** Con la semilla 0, la orden en la casilla 6 es *derecha* (`>`). La iteración de valores eligió *izquierda* (`<`). Las dos acciones tienen el mismo valor, $Q^*(6, \textrm{left}) = Q^*(6, \textrm{right})$, y la misma probabilidad de caer en un agujero, $1/3$.

<!--en:2ec0fa29-->
::: {.slide title="Reglas para el tamaño de paso en hielo sin deslizamientos y en hielo resbaladizo" layout="tight"}

<!--en:6ba35433-->
[Dinámica de la convergencia con un número finito de episodios]{.kicker}

<!--en:f553becf-->
En el hielo sin deslizamientos, las transiciones son deterministas y no aportan varianza a los valores objetivo. Con un tamaño de paso constante $\alpha = 0.9$, se aprende a resolver la tarea en $3{,}500$ pasos de interacción con el entorno. En el hielo resbaladizo, comparar la evolución de $Q(s_0, \textrm{left})$ con el valor exacto $Q^*(s_0, \textrm{left}) = 0.180$ permite distinguir tres reglas para el tamaño de paso:

<!--en:05564744-->
- **Tamaño de paso constante $\alpha = 0.9$:** La estimación nunca se estabiliza. Los sucesivos deslizamientos provocan grandes oscilaciones entre $0.05$ y $0.25+$.

<!--en:f1846d16-->
- **Media muestral $1/(1+n)$:** La estimación se mantiene por debajo de $0.03$ porque los primeros valores objetivo nulos conservan el mismo peso que los posteriores, del orden de $1/n$.

<!--en:439d7d74-->
- **Regla por defecto $1/(1+0.1n)$:** El tamaño de paso disminuye lo bastante despacio para que los ceros iniciales pierdan influencia y la estimación se estabilice cerca de $0.180$.

<!--en:39b3f45a-->
::: {.slide title="Q-learning off-policy frente a SARSA on-policy"}

<!--en:1e9febfa-->
[Política objetivo frente a política de comportamiento]{.kicker}

<!--en:39bc8a82-->
- **Off-policy (Q-learning):** Para aprender $Q^*$, el valor objetivo usa la acción voraz con independencia de la política de comportamiento que generó $(s, a, r, s')$. La convergencia requiere que se prueben todos los pares y que los tamaños de paso cumplan las condiciones de convergencia.

<!--en:41d76097-->
- **On-policy (SARSA):** El término de bootstrapping usa el valor de la acción $a' \sim \pi_e(\cdot \mid s')$ que se toma en el paso siguiente. Si la política de comportamiento se mantiene fija y se cumplen las condiciones de convergencia, la estimación converge a $Q^{\pi_e}$.

<!--en:a95a8b96-->
::: {.slide title="Sesgo de maximización y Double Q-learning"}

<!--en:a0420b05-->
[Por qué el máximo de estimaciones ruidosas tiende a ser demasiado alto]{.kicker}

<!--en:6445e5cf-->
En la gráfica anterior de $Q(s_0, \textrm{left})$ para distintos tamaños de paso, las actualizaciones exactas de Bellman parten de cero y se acercan de forma monótona a $0.180$ desde abajo. En cambio, Q-learning supera ese valor y alcanza estimaciones de $0.22$-$0.33$ entre los episodios 500 y 1500:

<!--en:d0e3f35c-->
- **Desigualdad de Jensen aplicada a $\max$:** Al tomar el máximo de estimaciones insesgadas, la esperanza del máximo es al menos el máximo de los valores verdaderos. Esto explica el sesgo al alza en los valores objetivo calculados por bootstrapping.

<!--en:2faf54a9-->
- **Double Q-learning (van Hasselt, 2010):** Mantiene dos tablas independientes, $\hat{Q}_A$ y $\hat{Q}_B$. Usa $\hat{Q}_A$ para elegir $a^* = \mathrm{argmax}_{a'} \hat{Q}_A(s', a')$ y $\hat{Q}_B(s', a^*)$ para evaluar esa acción al calcular el valor objetivo. Así elimina el sesgo de maximización al alza.

<!--en:f9a73ce6-->
::: {.slide title="Planificación por equivalencia de certeza en un modelo aprendido"}

<!--en:afa21842-->
[Eficiencia muestral de los métodos sin modelo frente a los métodos con modelo]{.kicker}

<!--en:5290c04b-->
Cada transición $(s, a, r, s')$ puede aportar datos más allá de una sola actualización de TD. Se pueden acumular los recuentos de transiciones observadas $N(s, a, s')$, estimar $\hat{P}(s' \mid s, a) = N(s, a, s')/N(s, a)$ y aplicar la iteración de valores a $(\hat{P}, \hat{r})$:

<!--en:5cac4c79-->
- **Propagación global frente a local:** Tras 500 episodios ($\approx 10{,}000$ pasos), la mediana de la tasa de éxito de la política obtenida al planificar con $\hat{P}$ es del $63.9\%$, frente al $48.6\%$ de la política voraz de Q-learning. Cada barrido de la iteración de valores propaga las recompensas por todas las transiciones registradas a la vez.

<!--en:7cd8a964-->
::: {.slide title="Repaso de conceptos: control por diferencias temporales"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:9da0f1b0-->
Comprobar lo aprendido sobre las actualizaciones de TD, los tamaños de paso y los modelos empíricos:

<!--en:d5a2d7fa-->
1. **Actualización de TD a mano:** Supóngase que $Q(14, \textrm{right}) = 0.25$. En la siguiente visita, al dar la orden *derecha*, el agente se desliza hasta la meta terminal ($r = 1$). Con $\alpha = 0.5$, ¿cuánto vale el error de TD $\delta$ y qué valor toma el elemento actualizado?

<!--en:9c0deb6d-->
2. **Condiciones de Robbins-Monro:** ¿Por qué $\alpha_n = 1/(1 + n)$ cumple las condiciones del teorema de convergencia de Robbins-Monro y, aun así, da malos resultados tras $4{,}000$ episodios en FrozenLake con hielo resbaladizo?

<!--en:7f8b737e-->
3. **Riesgo de planificar con un modelo:** En la planificación por equivalencia de certeza, ¿qué predice el núcleo de transición empírico $\hat{P}$ para un par estado-acción $(s, a)$ si solo se probó una vez y el agente se deslizó hasta caer en un agujero?

<!--en:557b98b6-->
**Respuestas:**

<!--en:a6beb8c3-->
1. Como la meta es un estado terminal, el valor objetivo es $y = 1.0$, el error de TD es $\delta = 1.0 - 0.25 = +0.75$ y la actualización da $Q(14, \textrm{right}) \leftarrow 0.25 + 0.5(0.75) = 0.625$.

<!--en:ba413a81-->
2. Con $\alpha_n = 1/(1+n)$, todos los valores objetivo contribuyen por igual a su media muestral, con peso $1/n$ dentro de esa media. Los primeros valores objetivo usan un término de bootstrapping calculado a partir de una tabla de ceros. El número de visitas necesario para atenuar el efecto de esos ceros crece exponencialmente con $1/(1-\gamma) = 20$.

<!--en:c37e56e5-->
3. Con $N(s, a) = 1$, se obtiene $\hat{P}(\textrm{hole} \mid s, a) = 1/1 = 1.0$. El planificador confía por completo en la estimación empírica y da por seguro que el par $(s, a)$ conduce al agujero hasta que la exploración lleva a probar ese par de nuevo.

<!--en:492b4da4-->
::: {.slide title="Resumen: control tabular sin modelo y con modelo"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:59a03092-->
| Método | Valor objetivo o regla de actualización | Tipo de política y propiedades clave |

<!--en:1868d39f-->
| **Monte Carlo** | $Q(s_t, a_t) \leftarrow Q + \alpha(R_t - Q(s_t, a_t))$ | Valor objetivo insesgado, con varianza alta al acumular recompensas hasta el final del episodio |

<!--en:b285a5c7-->
| **SARSA** | $Q(s, a) \leftarrow Q + \alpha(r + \gamma Q(s', a') - Q(s, a))$ | TD on-policy. Aprende $Q^{\pi_e}$, que incluye el riesgo de la exploración |

<!--en:7bc3bc82-->
| **Q-learning** | $Q(s, a) \leftarrow Q + \alpha(r + \gamma \max_{a'} Q(s', a') - Q(s, a))$ | TD off-policy con semigradiente. Converge a $Q^*$ bajo las condiciones de Robbins-Monro |

<!--en:e037837b-->
| **Double Q-learning** | $y = r + \gamma Q_B(s', \mathrm{argmax}_{a'} Q_A(s', a'))$ | Separa la selección de la acción de su evaluación para eliminar el sesgo de maximización |

<!--en:d03f4730-->
| **Planificación con un modelo empírico** | Resolver $V = \mathcal{T}_{\hat{P}, \hat{r}} V$ con $\hat{P} = N(s,a,s')/N(s,a)$ | Alta eficiencia muestral. Requiere $O(|\mathcal{S}|^2|\mathcal{A}|)$ de memoria para almacenar el modelo |
