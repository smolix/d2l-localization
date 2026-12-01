<!--en:9ab3c867-->
# Programación dinámica

<!--en:730c0ea3-->
En la sección anterior representamos el lago helado mediante dos arrays y un factor de descuento. Quedó una pregunta abierta. En la casilla 9, *abajo* es la única orden que evita cualquier riesgo de caer en el agujero contiguo, pero dos de cada tres veces el agente se desliza hacia un lado. ¿Compensa esa seguridad los movimientos perdidos? En el hielo sin deslizamientos, lo mejor es seguir el camino más corto hasta la meta, que requiere seis movimientos. En el hielo resbaladizo, ese camino pasa junto a los agujeros. Una orden que permitiría avanzar una casilla puede poner fin al episodio si el agente resbala. Para saber qué orden conviene dar, hay que considerar todas las casillas a las que podría llegar el agente. Desde cada una, importa cuánta recompensa puede esperar si sigue eligiendo bien sus acciones.

<!--en:c7da81f1-->
En la década de 1950, Richard Bellman estudió este tipo de decisiones en varias etapas y descubrió que esta puntuación, el *valor* de un estado, satisface una ecuación local :cite:`BellmanDPBook`. Para cada posible resultado de un movimiento, sumamos la recompensa del movimiento y el valor descontado de la casilla a la que conduce. El valor de la casilla de partida es la media de esas sumas sobre los posibles deslizamientos. Los valores se definen a partir de todo el futuro, pero cada uno se relaciona directamente solo con los valores de las casillas vecinas. Por eso podemos calcularlos todos a la vez mediante evaluaciones repetidas a un paso. Bellman llamó *programación dinámica* a este método. Sus soluciones son exactas y los métodos de aprendizaje de las secciones posteriores intentan aproximarse a ellas. En problemas pequeños podemos usar estas soluciones para comprobar los métodos de aprendizaje.

<!--en:a05bff06-->
En esta sección definimos los valores de una política fija (en inglés, policy) y de una política óptima. Deducimos las ecuaciones de Bellman y demostramos que el cálculo converge al repetir la evaluación a un paso. También damos un criterio de parada. En el lago resbaladizo, la tasa de éxito de la política óptima es unas dieciséis veces la de la política del camino más corto. En cuatro casillas, la política óptima ordena alejarse de la meta. Veremos cómo se explican ambos resultados. Al final retomamos la bonificación por acercarse a la meta de la sección anterior y calculamos cómo afecta a la política óptima. Todos estos cálculos utilizan la tabla de transiciones conocida $P$.

<!--en:63c44335-->
## Los valores y las ecuaciones de Bellman

<!--en:d1ffe34a-->
### Políticas y valores

<!--en:960b970d-->
En la :numref:`sec_mdp` llamamos política a cualquier regla para elegir acciones. En general, una *política* $\pi(a \mid s)$ es una distribución condicional sobre las acciones $a \in \mathcal{A}$ dado el estado $s \in \mathcal{S}$. En una casilla del lago, las probabilidades de elegir *izquierda*, *abajo*, *derecha* y *arriba* podrían ser $(0.4, 0.2, 0.1, 0.3)$. Escribimos $\pi(\cdot \mid s)$ para denotar la distribución completa en $s$. Una política *determinista* asigna toda la probabilidad a una sola acción, que denotamos por $\pi(s)$.

<!--en:e6a57176-->
Fijemos una política. Un agente que parte de $s_0$ elige al azar una acción $a_t \sim \pi(\cdot \mid s_t)$ en cada paso, pasa al estado $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ y obtiene el retorno descontado $\sum_t \gamma^t r(s_t, a_t)$ definido en la :numref:`sec_mdp`. Distintas ejecuciones dan lugar a distintas trayectorias, por lo que valoramos el estado inicial mediante el retorno medio,

<!--en:32a62b72-->
Esta es la *función de valor* de $\pi$. El estado inicial es arbitrario. Por tanto, $V^\pi$ asigna a cada estado el retorno esperado al seguir $\pi$ desde allí. En el lago, la única recompensa se obtiene al entrar en la meta. Así, $V^\pi(s)$ es la probabilidad de llegar a la meta desde $s$ con cada llegada ponderada por $\gamma^t$, donde $t$ es el paso en que ocurre.

<!--en:1acd58c0-->
La pregunta sobre la casilla 9 exige comparar órdenes, mientras que $V^\pi$ promedia sobre ellas. Para calcular el *valor de acción*, fijamos la primera acción y a partir de entonces seguimos la política:

<!--en:c32989e7-->
La suma empieza en $t = 1$ porque, dado el estado inicial, $a_0$ determina la primera recompensa. El agente toma la acción indicada en el primer paso y sigue la política en todos los pasos posteriores. Al promediar los valores de acción con las probabilidades que la política asigna a las primeras acciones, recuperamos el valor del estado,

<!--en:975432be-->
Así, $V^\pi(s)$ es una media ponderada de los números $Q^\pi(s, \cdot)$ y nunca supera al mayor de ellos. Por tanto, $\max_a Q^\pi(s, a) \geq V^\pi(s)$, y la igualdad se cumple solo si la política asigna toda la probabilidad a acciones que alcanzan el máximo. Cada paso de mejora de esta sección parte de esta desigualdad.

<!--en:75970310-->
### La forma en esperanza

<!--en:7b600de9-->
Los valores se definen mediante sumas infinitas, pero la propiedad de Markov relaciona el valor de cada estado con los de sus vecinos. Dividamos una trayectoria en dos tras la primera transición. La primera parte contiene la acción $a_0$, la recompensa $r(s_0, a_0)$ y el estado siguiente $s_1$. El resto es una trayectoria que empieza en $s_1$. Por la propiedad de Markov, el retorno esperado de este tramo depende del pasado solo a través de $s_1$ y es igual a $V^\pi(s_1)$. Por tanto, el valor en $s_0$ es la suma de la recompensa inmediata esperada y el valor esperado descontado del estado siguiente:

<!--en:49fd169b-->
La esperanza exterior promedia sobre las posibles elecciones de $a_0$ según la política. La interior promedia sobre los posibles estados siguientes $s_1$ del entorno, dada esa acción. Cuando los espacios de estados y de acciones son finitos, las esperanzas se expresan como sumas:

<!--en:18d825df-->
Si condicionamos también a la primera acción, obtenemos la ecuación correspondiente al valor de acción:

<!--en:2db2357b-->
Estas son las *ecuaciones de esperanza de Bellman*. Para una política fija, la :eqref:`eq_dynamic_programming_val` es un sistema de $|\mathcal{S}|$ ecuaciones lineales con $|\mathcal{S}|$ incógnitas $V^\pi(s)$. El horizonte infinito queda implícito en la relación recursiva.

<!--en:a2ff5392-->
Una casilla del lago ilustra de qué tipo de sistema se trata. Consideremos una política que elige *abajo* en la casilla 14, junto a la meta. Si el agente va *abajo* sin desviarse, choca con la pared inferior y permanece en la casilla 14. Si resbala, se desplaza a la izquierda, hasta la casilla 13, o a la derecha, hasta la meta, donde recibe una unidad de recompensa. Cada resultado tiene probabilidad $1/3$ y la meta, un estado terminal, tiene valor cero. Por tanto, en la casilla 14 la :eqref:`eq_dynamic_programming_val` toma la forma

<!--en:b6e924d6-->
La incógnita $V^\pi(14)$ aparece en ambos miembros porque el agente puede chocar con la pared y quedarse en la misma casilla. A su vez, $V^\pi(13)$ depende de los valores de las casillas vecinas, entre ellas la 14. En un árbol de juego podríamos calcular los valores uno a uno desde las hojas hasta la raíz. En el lago resbaladizo hay bucles, de modo que debemos resolver las ecuaciones en conjunto. Podemos resolver un único sistema lineal o partir de una estimación inicial y aplicar repetidamente el miembro derecho. A continuación veremos ambos métodos.

<!--en:8af570d1-->
En cada miembro derecho se evalúa la misma expresión entre corchetes para un par estado-acción. Esta expresión suma la recompensa inmediata y el valor esperado del estado siguiente con el descuento aplicado. Llamamos *actualización de Bellman* (en inglés, backup) a esta evaluación a un paso porque propaga los valores desde los estados sucesores hasta el estado actual. Con los arrays de `TabularMDP` de la :numref:`sec_mdp`, un solo producto matricial calcula el valor esperado del estado siguiente para todos los pares estado-acción. El producto contrae el último eje de `P[s, a, s']` con un vector de valores `V`. Para completar la actualización, aplicamos el descuento al resultado y sumamos la recompensa inmediata. Añadimos esta operación a la clase mediante el método `backup`, que devuelve un array con el resultado de la expresión entre corchetes para cada índice $(s, a)$:

<!--en:2e4fbddf-->
### La ecuación de optimalidad

<!--en:3d871996-->
Una política *óptima* maximiza el valor. En principio, la mejor política podría depender del estado inicial, tener en cuenta toda la historia del episodio o elegir acciones al azar. En un proceso de decisión de Markov (en inglés, Markov decision process, MDP) finito con descuento, nada de esto es necesario, como vimos en la :numref:`sec_mdp`:

<!--en:36afc271-->
**Proposición (existencia de una política uniformemente óptima).** *En un MDP finito con factor de descuento $0 \leq \gamma < 1$ existe una política determinista y estacionaria $\pi^*$ que es óptima en todos los estados a la vez. Se cumple $V^{\pi^*}(s) \geq V^\pi(s)$ para todo $s \in \mathcal{S}$ y toda política $\pi$, incluidas las políticas estocásticas y las que dependen de la historia* :cite:`Puterman.1994`.

<!--en:e865eeec-->
El valor de una política que depende de la historia se define mediante el mismo retorno esperado. Escribimos $V^* \equiv V^{\pi^*}$ y $Q^* \equiv Q^{\pi^*}$, y nos preguntamos qué ecuación satisface $V^*$. Dos comparaciones dan la respuesta. Primero, según la ecuación de esperanza de $\pi^*$, $V^*(s)$ es igual a la expresión $r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^*(s')$ correspondiente a la acción $a = \pi^*(s)$. Por tanto, $V^*(s)$ no puede superar el máximo de esa expresión entre todas las acciones. Segundo, consideremos una política que empieza por tomar una acción $a$ en $s$ y luego sigue $\pi^*$. Su valor es el de la expresión correspondiente a $a$. Según la proposición, ninguna política supera a $\pi^*$. Por tanto, el valor de la expresión para cualquier acción es como máximo $V^*(s)$. De ambas comparaciones se deduce que $V^*(s)$ es el máximo de la expresión sobre las acciones:

<!--en:6dd0deb2-->
Esta es la *ecuación de optimalidad de Bellman* :cite:`BellmanDPPaper,BellmanDPBook`. El valor óptimo de un estado se obtiene al elegir el mejor primer movimiento y seguir actuando de manera óptima desde el estado al que se llegue. A diferencia de la forma en esperanza, esta ecuación no menciona ninguna política. La incógnita es la tabla $V^*$ y el máximo hace que la ecuación sea no lineal. La primera comparación también muestra que la acción $\pi^*(s)$ alcanza el máximo. Dado $V^*$, basta con una evaluación a un paso con el modelo para encontrar una acción óptima:

<!--en:d7ccc7ef-->
Obtenemos la versión de la :eqref:`eq_bellman_optimality` para los valores de acción al usar $V^*(s') = \max_{a'} Q^*(s', a')$ en la expresión entre corchetes:

<!--en:ea432ab6-->
Los datos que necesitamos para extraer la política óptima dependen de cuál de las dos formas usemos. A partir de $Q^*$ obtenemos la acción óptima $\pi^*(s) = \mathrm{argmax}_a Q^*(s, a)$ sin usar el modelo. Para obtenerla a partir de $V^*$ mediante la :eqref:`eq_optimal_policy` necesitamos $P$ y $r$. Esta diferencia importa cuando se desconoce el modelo. Cuando lo conocemos, podemos extender a varios pasos la evaluación a un paso de la :eqref:`eq_optimal_policy`. Los programas de juegos de mesa exploran muchos movimientos por adelantado. Pueden usar las reglas del juego como modelo :cite:`Silver.Hubert.Schrittwieser.ea.2018` o aprender un modelo :cite:`Schrittwieser.Antonoglou.Hubert.ea.2020`.

<!--en:f667fe8f-->
### Diagramas de actualización de Bellman

<!--en:72553858-->
Las cuatro ecuaciones comparten la misma estructura. El valor de la raíz se calcula a partir de los valores del nivel inmediatamente inferior. La :numref:`fig_rl_backups` muestra sus diagramas uno junto a otro. El último muestra qué debe hacer el agente cuando aprende sin el modelo. Como no puede promediar sobre los posibles estados siguientes del entorno, usa la única transición que observó.

<!--en:8a29f13b-->
![Diagramas de actualización de Bellman. Los círculos vacíos representan estados y los puntos rellenos, pares estado-acción. Cada diagrama muestra cómo se calcula el valor de la raíz a partir de los valores del nivel inmediatamente inferior. De izquierda a derecha, (a) la función de valor promedia sobre las acciones de la política y los posibles estados siguientes del entorno. En (b), la función de valor de acción fija la primera acción y promedia a partir de entonces. En (c), el operador de optimalidad sustituye la media sobre las acciones por un máximo, representado por el arco. En (d), una actualización por muestreo no puede calcular la media sobre los estados siguientes del entorno, por lo que usa la única transición observada, en azul, y conserva el máximo en el siguiente estado.](../img/mdl-rl-backups.svg)

<!--en:f7a40e5e-->
## Iteración de valores

<!--en:df8e6716-->
Cargamos el lago resbaladizo de la :numref:`sec_mdp` como un `TabularMDP` con $\gamma = 0.95$, junto con una flecha por acción para mostrar las órdenes en pantalla:

<!--en:23685785-->
### El algoritmo

<!--en:a4600db9-->
La ecuación de optimalidad define $V^*$ solo de forma implícita. Para calcularlo, interpretamos el miembro derecho de la :eqref:`eq_bellman_optimality` como una aplicación. El *operador de optimalidad de Bellman* $\mathcal{T}$ toma cualquier tabla $V: \mathcal{S} \to \mathbb{R}$ y devuelve una tabla con el máximo de la expresión entre corchetes para cada estado:

<!--en:29325f5a-->
Según la ecuación de optimalidad, $V^* = \mathcal{T}V^*$. Es decir, la función de valor óptima es un *punto fijo* de $\mathcal{T}$. La forma más sencilla de buscar un punto fijo es aplicar la misma función una y otra vez. Partimos de $V_0 = 0$ y en cada barrido calculamos

<!--en:86594dc2-->
es decir, $V_{k+1} = \mathcal{T}V_k$. Este método se llama *iteración de valores* (en inglés, value iteration) :cite:`BellmanDPBook`. En cada barrido se calcula una actualización de Bellman por par estado-acción y se conserva el mayor valor para cada estado. En el código basta una línea por barrido porque `backup` evalúa todas las expresiones entre corchetes a la vez. La función devuelve la tabla de cada iteración para que podamos observar cómo cambian los valores:

<!--en:829ba9f6-->
Cada tabla intermedia nos acerca a $V^*$ y, además, responde a una pregunta distinta. Supongamos que al agente solo le quedan $k$ pasos para actuar y que después no recibe ninguna recompensa. Si no le quedan pasos, el retorno es cero, de ahí que $V_0 = 0$. Si le queda un paso, el mejor retorno es la mayor recompensa inmediata esperada, $\mathcal{T}V_0$. Por inducción, $V_k = \mathcal{T}V_{k-1}$ es el mejor retorno esperado en $k$ pasos. Esta es la programación dinámica de *horizonte finito*. Un problema que termina al cabo de $H$ pasos se resuelve hacia atrás desde el final. Sea $V_t$ el mejor retorno a partir del paso $t$. Al final del horizonte, $V_H = 0$ si no hay recompensa terminal. Si la hay, el valor final coincide con esa recompensa. Para los pasos anteriores se cumple $V_t = \mathcal{T}V_{t+1}$. A diferencia del caso estacionario, tanto el valor como la mejor acción dependen del tiempo además del estado. Un desvío seguro que resulta óptimo a largo plazo puede no valer la pena cuando quedan pocos pasos. En la :numref:`sec_optimal_control` aplicamos este cálculo hacia atrás a los problemas de control.

<!--en:abc63e25-->
### Hielo sin deslizamientos

<!--en:e5fe5e44-->
El caso más sencillo es el lago sin deslizamientos, donde el agente siempre se mueve según la orden. Como recibe la recompensa en el movimiento que lo lleva a la meta, una casilla a un movimiento de la meta tiene valor 1. Una casilla a dos movimientos tiene valor $\gamma$, porque el mejor movimiento lleva al agente a una casilla de valor 1 un paso después. En general, si el camino más corto desde una casilla hasta la meta evita los agujeros y requiere $j$ movimientos, la casilla tiene valor $V^*(s) = \gamma^{j-1}$. Al partir de $V_0 = 0$, la iteración de valores encuentra estos valores anillo por anillo. Tras el barrido $k$, ya tienen su valor definitivo, distinto de cero, las casillas desde las que se llega a la meta con un máximo de $k$ movimientos, excluida la propia meta. Las demás aún tienen valor cero. La :numref:`fig_rl_value_wavefront` muestra los primeros seis barridos.

<!--en:33a1636c-->
![Iteración de valores en FrozenLake sin deslizamientos, donde los valores tienen una forma cerrada. El barrido $k$ alcanza las casillas desde las que se llega a la meta con un máximo de $k$ movimientos. El contorno naranja señala las que se alcanzan por primera vez en ese barrido. Una casilla a $j$ movimientos de la meta tiene valor $\gamma^{j-1}$. La casilla inicial está a seis movimientos de la meta, por lo que su valor estimado permanece en cero durante cinco barridos y es igual a $\gamma^5 = 0.774$ a partir del sexto.](../img/mdl-rl-value-wavefront.svg)

<!--en:ba1678be-->
La siguiente celda ejecuta diez barridos en el lago sin deslizamientos, cuenta las casillas con valor distinto de cero después de cada barrido y extrae la política voraz (en inglés, greedy policy) `shortest` mediante la :eqref:`eq_optimal_policy`:

<!--en:93d99de8-->
El recuento pasa por 1, 3, 5, 7, 10 y 11 y se mantiene en 11, el número de casillas de hielo sin contar la meta. Al cabo de seis barridos, todos los valores son definitivos y el de la casilla inicial es $\gamma^5 = 0.774$. En el hielo sin deslizamientos, la iteración de valores es un algoritmo de camino más corto. Los valores se propagan hacia atrás desde la meta a razón de un movimiento por barrido. La política voraz `shortest` sigue un camino de longitud mínima desde cada casilla. En las casillas 0 y 9 hay dos movimientos que dan caminos de igual longitud mínima, y `argmax` elige el primero de ellos, *abajo*.

<!--en:899a5917-->
Los deslizamientos cambian un aspecto del problema. Un deslizamiento puede devolver al agente a la casilla de la que venía o dejarlo donde está, como vimos en la casilla 14. Por eso los valores dependen unos de otros. En este caso, ningún número finito de barridos basta para alcanzar todos los valores definitivos. Debemos preguntarnos si la iteración converge y, en tal caso, con qué rapidez y cuándo detenerla.

<!--en:3888aabb-->
### Convergencia por contracción

<!--en:d95e0fd2-->
Las tres respuestas se basan en una propiedad de $\mathcal{T}$, que acerca entre sí dos tablas cualesquiera. Medimos la distancia entre tablas con la norma del supremo $\|V\|_\infty = \max_{s} |V(s)|$. Esta distancia es la mayor diferencia absoluta entre los valores que las dos tablas asignan a un mismo estado.

<!--en:f6386d48-->
**Proposición (el operador de Bellman es una contracción de factor $\gamma$).** *Para cualesquiera dos tablas $V, V': \mathcal{S} \to \mathbb{R}$,*

<!--en:f9d4939d-->
**Demostración.** Fijemos $s$ y denotemos por $f(a)$ y $g(a)$ las expresiones entre corchetes de $(\mathcal{T}V)(s)$ y $(\mathcal{T}V')(s)$, respectivamente. Para toda acción $a$, se cumple $|f(a) - g(a)| = \gamma\, |\sum_{s'} P(s' \mid s, a)(V(s') - V'(s'))| \leq \gamma \|V - V'\|_\infty$, porque las probabilidades son no negativas y suman uno. El valor absoluto de la diferencia entre dos máximos no supera la mayor diferencia absoluta entre los valores correspondientes, es decir, $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$. Por tanto, $|(\mathcal{T}V)(s) - (\mathcal{T}V')(s)| \leq \gamma \|V - V'\|_\infty$ para todo $s$. $\blacksquare$

<!--en:ed92fe7f-->
Así, para dos tablas cualesquiera, la mayor diferencia absoluta después de un barrido es como máximo $\gamma$ veces la mayor diferencia absoluta antes del barrido. Apliquemos esta propiedad a $V_k$ y a $V^*$. Como $\mathcal{T}$ deja fijo el valor óptimo, el error de la iteración de valores después de cada barrido es como máximo $\gamma$ veces el error anterior. La :numref:`fig_rl_contraction` lo ilustra con un MDP de dos estados, en el que cada tabla corresponde a un punto del plano.

<!--en:c2e0ea41-->
![La iteración de valores converge porque el operador de Bellman $\mathcal T$ es una contracción en la norma del supremo. El MDP tiene dos estados. En cada uno, el agente puede quedarse o pasar al otro. Quedarse en $s_1$ da una recompensa de 1 y cualquier otra elección da 0. Como $\gamma = 0.8$, se obtiene $V^* = (5, 4)$. Los cuadrados son las bolas de la norma del supremo con radio $\gamma^k r_0$ y centro en $V^*$. El radio inicial es $r_0 = \|V_0 - V^*\|_\infty = 7$ para el punto de partida $V_0 = (-2, 3)$. Tras el barrido $k$, el punto queda en el $k$-ésimo cuadrado.](../img/mdl-rl-contraction.svg)

<!--en:b0df4595-->
De esta propiedad se deducen cuatro consecuencias. La primera es que el punto fijo es único. Si $V$ y $V'$ son puntos fijos, entonces $\|V - V'\|_\infty = \|\mathcal{T}V - \mathcal{T}V'\|_\infty \leq \gamma \|V - V'\|_\infty$. Para $\gamma < 1$, esta desigualdad obliga a que $V = V'$. Por tanto, $V^*$ es la única solución de la ecuación de optimalidad.

<!--en:2f50204d-->
La segunda es que la iteración de valores converge geométricamente desde cualquier tabla inicial. Denotemos por $e_k = \|V_k - V^*\|_\infty$ el error tras $k$ barridos. Entonces

<!--en:e906e8b6-->
de modo que, para que el error sea inferior a $10^{-6}$, basta con superar el umbral de $\log(e_0/10^{-6})/\log(1/\gamma)$ barridos. Cuando $\gamma$ se acerca a uno, el denominador es aproximadamente $1-\gamma$ y el número de barridos crece en proporción al horizonte efectivo $1/(1-\gamma)$ de la :numref:`sec_mdp`.

<!--en:e78824b7-->
La tercera es que las propias aproximaciones permiten certificar su exactitud. No podemos observar el error $e_k$ porque $V^*$ es precisamente lo que queremos calcular. Sí podemos observar el cambio entre dos aproximaciones consecutivas y usarlo para acotar el error. En el ejercicio :exref:`ex_value-iter-certificate` se deduce la siguiente cota:

<!--en:a77270fc-->
El miembro derecho depende solo de las dos últimas aproximaciones. Por tanto, podemos detener la iteración de valores en cuanto esta cota sea inferior a la tolerancia deseada.

<!--en:a8709a0c-->
La cuarta consecuencia se refiere a las políticas. Si en $\mathcal{T}$ sustituimos el máximo por la media según una política fija $\pi$, obtenemos el operador $\mathcal{T}^\pi$. A una tabla $V$, este operador le asigna el miembro derecho de la ecuación de esperanza de Bellman, la :eqref:`eq_dynamic_programming_val`, con $V$ en el lugar de $V^\pi$. Si en la demostración anterior usamos una media en lugar del máximo, vemos que $\mathcal{T}^\pi$ también es una contracción de factor $\gamma$. Por tanto, $V^\pi$ es su único punto fijo :cite:`Puterman.1994,Bertsekas.2025`. Sea ahora $\pi$ una política voraz respecto a $V^*$, como en la :eqref:`eq_optimal_policy`. Entonces $\mathcal{T}^\pi V^* = \mathcal{T}V^* = V^*$, de modo que $V^*$ es el punto fijo de $\mathcal{T}^\pi$ y, por tanto, coincide con $V^\pi$. Toda política voraz respecto a $V^*$ es óptima, sea cual sea el criterio de desempate entre las acciones que alcanzan el máximo. Por eso, `argmax` siempre permite extraer una política óptima.

<!--en:4185711a-->
Las cuatro consecuencias requieren que $\gamma < 1$. Si $\gamma = 1$, la demostración solo garantiza que $\mathcal{T}$ no aumenta las distancias. Pueden fallar tanto la unicidad como la convergencia (ejercicio :exref:`ex_value-iter-undiscounted-lake`). Un ejemplo es la política que elige siempre *arriba* en la :numref:`sec_mdp`, con la que el episodio nunca termina. Con una recompensa de $0.05$ por paso, sus valores sin descuento aumentarían en $0.05$ en cada barrido y nunca convergerían. Los problemas en los que los episodios terminan con probabilidad uno bajo cualquier política se llaman problemas estocásticos de camino más corto. Para $\gamma = 1$, estos problemas siguen teniendo una solución única si se fijan en cero los valores de los estados terminales :cite:`Bertsekas.2025`.

<!--en:d729abbf-->
### Hielo resbaladizo

<!--en:71d82027-->
Aplicamos ahora la iteración de valores al lago resbaladizo. Tras 1000 barridos, la cota $\gamma^{1000} e_0$ es inferior a $10^{-22}$, así que tomamos la última aproximación como $V^*$ y extraemos su política voraz $\pi^*$ mediante la :eqref:`eq_optimal_policy`. La siguiente celda comprueba con los valores calculados la ecuación de la casilla 14. También imprime los valores de acción $Q^*(9, \cdot)$ que responden a la pregunta sobre la casilla 9 y representa los valores y las órdenes voraces para cada uno de los dos lagos:

<!--en:054e5584-->
La ecuación de la casilla 14 se cumple con $V^*(13) = 0.509$. Con los valores redondeados, $\tfrac13 + 0.95\,(0.509 + 0.724)/3 = 0.724$, de modo que ambos miembros coinciden a tres decimales. Ya podemos responder a la pregunta sobre la casilla 9. La orden *abajo* tiene un valor de $0.375$, frente a $0.289$ para *derecha*, la mejor de las órdenes con las que el agente corre el riesgo de caer en el agujero. La seguridad de elegir *abajo* compensa los deslizamientos laterales. En comparación con el hielo sin deslizamientos, los deslizamientos reducen el valor de todas las casillas no terminales. El de la casilla inicial pasa de $0.774$ a $0.180$, e incluso la casilla 14, junto a la meta, vale $0.724$ en lugar de $1$. Las órdenes también cambian. En cuatro casillas, la orden óptima en el hielo resbaladizo apunta en dirección opuesta a la meta. En varias más, apunta hacia una pared. En la :numref:`subsec_vi_slippery_ice` explicamos cada caso.

<!--en:4ca16f33-->
¿Con qué rapidez convergió la iteración? La siguiente celda representa el error $e_k$ de los primeros 170 barridos junto con la cota $\gamma^k e_0$. Una línea discontinua indica la tolerancia $10^{-6}$. El código comprueba mediante una aserción que el error nunca supera la cota:

<!--en:12791b6b-->
En una escala logarítmica, un decrecimiento geométrico se representa con una recta. En cada barrido, la cota se multiplica por $\gamma = 0.95$. Parte de $e_0 = V^*(14) = 0.724$ y cae por debajo de $10^{-6}$ en el barrido 264. El error medido disminuye más deprisa. En cada barrido se multiplica por un factor de aproximadamente $0.92$ y cruza la línea discontinua en el barrido 158. La cota es válida para cualquier MDP con este factor de descuento, por lo que no depende del número de casillas ni de su distancia a la meta. En el ejercicio :exref:`ex_value-iter-contraction-rate` se explica por qué el error medido disminuye más deprisa.

<!--en:e030a58e-->
### Criterios de parada

<!--en:edde3ee9-->
Como la implementación desconoce $V^*$, no puede observar el error real. Debe decidir cuándo detenerse a partir de una magnitud observable. La siguiente celda muestra el error real en el barrido en que se cumple cada criterio de parada. El primero se cumple cuando el cambio entre barridos consecutivos $\|V_k - V_{k-1}\|_\infty$ cae por debajo de $10^{-6}$. El segundo se cumple cuando el certificado de parada de la :eqref:`eq_vi_certificate` cae por debajo del mismo umbral:

<!--en:9d227453-->
El criterio basado en el cambio detiene la iteración en el barrido 128. En ese punto, el error real aún es de $1.1 \times 10^{-5}$, más de once veces la tolerancia, y el cambio observado no permite advertirlo. Con el certificado, la iteración se detiene en el barrido 164, seis barridos después de que el error real cayera por primera vez por debajo de $10^{-6}$ en el barrido 158. El criterio del certificado es solo ligeramente conservador.

<!--en:e0aeac20-->
## Evaluación de políticas e iteración de políticas

<!--en:d91f88e6-->
La iteración de valores mejora la política de forma implícita en cada barrido. Una segunda familia de métodos separa las dos tareas. Primero evaluamos la política y después la mejoramos. La evaluación también sirve por sí sola para calcular el valor de cualquier política, incluso de una que no hayamos optimizado.

<!--en:fd6fea82-->
### Evaluación de políticas

<!--en:7e44746e-->
Sustituyamos el máximo del barrido por la media ponderada según las probabilidades de la propia política. Es decir, apliquemos $\mathcal{T}^\pi$ en lugar de $\mathcal{T}$:

<!--en:43139aca-->
Este procedimiento se llama *evaluación de políticas* (en inglés, policy evaluation). Converge a $V^\pi$ desde cualquier tabla inicial porque $\mathcal{T}^\pi$ es una contracción de factor $\gamma$. El código usa el mismo barrido que la iteración de valores, con una media ponderada por `pi[s, a]` en lugar del máximo. Lo aplicamos a la política uniforme, que elige todas las acciones con igual probabilidad:

<!--en:93bafc7f-->
En el estado inicial, la política uniforme tiene un valor de $0.0078$, aproximadamente el cuatro por ciento del valor óptimo $0.180$. Un agente que elige sus órdenes al azar rara vez llega a la meta y, cuando llega, tarda en hacerlo.

<!--en:5f82ae4d-->
Al quitar el máximo, obtenemos ecuaciones lineales y podemos calcular la tabla de valores directamente. La expresión $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$ define el núcleo de transición bajo la política $\pi$. Este núcleo da la probabilidad de pasar de $s$ a $s'$ en un paso cuando se elige la acción según $\pi$. La expresión $r_\pi(s) = \sum_a \pi(a \mid s) r(s, a)$ define la recompensa esperada bajo esa política. Entonces la :eqref:`eq_dynamic_programming_val` se escribe $V^\pi = r_\pi + \gamma P_\pi V^\pi$, cuya solución es

<!--en:df83b985-->
La matriz $I - \gamma P_\pi$ es invertible para $\gamma < 1$ porque $\gamma P_\pi$ reduce la norma del supremo de todo vector no nulo. En el ejercicio :exref:`ex_value-iter-linear-system` se interpretan los elementos de la matriz inversa como recuentos de visitas con descuento. En el caso de una tabla, basta con resolver un sistema lineal una vez para obtener $V^\pi$ exactamente. Los barridos hacen el mismo cálculo mediante contracciones sucesivas y se pueden aplicar a problemas demasiado grandes para resolver el sistema directamente. Añadimos a `TabularMDP` un método que resuelve el sistema:

<!--en:f181f6ec-->
Ambos métodos dan $0.0078$. Para obtener $P_\pi$, la operación `einsum` promedia en cada estado las filas del núcleo de transición asociadas a las acciones. Los pesos son las probabilidades de la política. Con estos arrays, la resolución directa requiere $\gamma < 1$. En la representación que genera `from_gym`, todas las acciones de un estado terminal conducen de vuelta a ese estado. Así, cuando $\gamma = 1$, la matriz $I - P_\pi$ tiene una fila de ceros por cada estado terminal y es singular. Por tanto, usamos los barridos para calcular magnitudes con $\gamma = 1$, como las probabilidades de llegar a la meta.

<!--en:5f4d239c-->
### Iteración de políticas e iteración generalizada de políticas

<!--en:fa649ff4-->
Al combinar la evaluación con el paso voraz, obtenemos un algoritmo propuesto por :citet:`Howard.1960`. Evaluamos exactamente la política actual, elegimos las acciones de forma voraz según sus valores y repetimos el proceso. El paso voraz se basa en aplicar a todos los estados a la vez la desigualdad $\max_a Q^\pi(s, a) \geq V^\pi(s)$ que vimos al principio de la sección.

<!--en:3de83b04-->
**Proposición (mejora de políticas).** *Sea $\pi$ una política cualquiera y sea $\pi'$ una política voraz respecto a $V^\pi$, es decir, $\pi'(s) = \mathrm{argmax}_a \big[ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^\pi(s') \big]$. Entonces $V^{\pi'}(s) \geq V^\pi(s)$ en cada estado. Si se cumple la igualdad en todos los estados, ambas políticas son óptimas.*

<!--en:9f69dd47-->
**Demostración.** Por la elección voraz, dar un paso según $\pi'$ y usar los valores de $\pi$ para los estados sucesores da un valor al menos tan alto como dar ese paso según $\pi$. En efecto, $\mathcal{T}^{\pi'} V^\pi = \mathcal{T} V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$. El operador $\mathcal{T}^{\pi'}$ es monótono porque sus coeficientes son probabilidades. Por tanto, si $V \leq U$ en todos los estados, entonces $\mathcal{T}^{\pi'} V \leq \mathcal{T}^{\pi'} U$. Al aplicar el operador repetidamente, obtenemos $V^\pi \leq \mathcal{T}^{\pi'} V^\pi \leq (\mathcal{T}^{\pi'})^2 V^\pi \leq \cdots$. Esta sucesión no decreciente converge al único punto fijo de $\mathcal{T}^{\pi'}$, que es $V^{\pi'}$. Si $V^{\pi'} = V^\pi$, todos los términos de la sucesión son iguales. La primera relación da entonces $\mathcal{T}V^\pi = V^\pi$. Por tanto, $V^\pi$ satisface la ecuación de optimalidad. La única solución es $V^*$, así que $\pi$ es óptima. La otra política tiene los mismos valores y, por tanto, también es óptima. $\blacksquare$

<!--en:a225ecce-->
Por tanto, cada ronda de la *iteración de políticas* (en inglés, policy iteration) aumenta el valor en algún estado o deja todos los valores sin cambios. En el segundo caso, la política ya es óptima. Como los valores nunca disminuyen, ninguna política se repite antes de alcanzar el óptimo. Un MDP finito tiene un número finito de políticas deterministas, así que la iteración de políticas termina tras un número finito de rondas :cite:`Puterman.1994`. El criterio de parada es la condición de igualdad de la proposición. Se cumple cuando el paso voraz no aumenta el valor en ningún estado. Comprobar si la política voraz ha dejado de cambiar puede fallar cuando hay empates, como ocurre en el lago resbaladizo. En la casilla 6, *izquierda* y *derecha* tienen el mismo valor de acción. El redondeo puede hacer que `argmax` alterne entre ellas de una ronda a la siguiente. El siguiente bucle parte de la política uniforme y evalúa cada política con `policy_value`. Se detiene cuando ninguna acción supera el valor actual por un margen mayor que el error de redondeo:

<!--en:8f359bfc-->
La aserción comprueba que la iteración de políticas y la iteración de valores coinciden en $V^*$ con doce cifras decimales de precisión. En la siguiente celda cuantificamos el trabajo de cada método. Una actualización de Bellman consiste en evaluar una vez la expresión entre corchetes para un par estado-acción. Por tanto, cada barrido de la iteración de valores requiere $|\mathcal{S}||\mathcal{A}| = 64$ actualizaciones de Bellman:

<!--en:67311b3f-->
La iteración de políticas necesitó resolver el sistema de forma exacta dos veces. La política voraz respecto a los valores de la política uniforme ya es $\pi^*$. La segunda ronda solo confirma que el paso voraz no mejora ningún valor. La iteración de valores necesitó 10 496 actualizaciones de Bellman para certificar sus valores, aunque su política voraz ya coincidía con $\pi^*$ tras 14 barridos, equivalentes a 896 actualizaciones. La política voraz solo depende de qué acción tiene el valor más alto en cada estado, de modo que puede estabilizarse mucho antes que los valores. En cada ronda de la iteración de políticas se resuelve un sistema lineal con 16 incógnitas, lo que aquí tiene un costo bajo. Cuando hay muchos estados, el costo cúbico de resolver el sistema hace preferibles los barridos. En el ejercicio :exref:`ex_value-iter-backup-budgets` se comparan ambos costos.

<!--en:ea16b9c7-->
La evaluación y la mejora se pueden intercalar sin completar cada fase. Llamamos *iteración generalizada de políticas* (en inglés, generalized policy iteration, GPI) a cualquier esquema que intercale pasos de evaluación, que acercan los valores a $V^\pi$, con pasos de mejora, que acercan la política a la política voraz :cite:`Sutton.Barto.2018`. La iteración de políticas completa cada evaluación antes de mejorar la política. La iteración de valores mejora la política tras un solo barrido de evaluación. Los métodos que aprenden de la experiencia dan pasos de ambos tipos, pero más pequeños y con más ruido. Para calcularlos, usan transiciones muestreadas en lugar del modelo. La :numref:`fig_rl_gpi` ilustra cuatro de estos esquemas.

<!--en:e2226811-->
![Iteración generalizada de políticas. En la recta $V = V^\pi$ están las estimaciones de valor exactas para la política correspondiente. En la recta $\pi = \mathrm{greedy}(V)$ están las políticas voraces respecto a la estimación correspondiente. Ambas condiciones se cumplen a la vez solo en $(V^*, \pi^*)$. Los cuatro métodos parten del mismo punto. Antes de cada mejora, la iteración de políticas evalúa la política hasta alcanzar la primera recta, mientras que la iteración de valores avanza hacia ella con un solo barrido. Las actualizaciones por muestreo dan pasos cortos y ruidosos. Los métodos que actualizan a la vez la política y su estimación de valor desplazan un poco ambas coordenadas en cada paso. Los ejes representan los espacios de funciones de valor y de políticas. La figura es esquemática.](../img/mdl-rl-gpi.svg)

<!--en:a819bbae-->
## La política óptima sobre hielo resbaladizo

<!--en:770c4729-->
Los valores muestran que $\pi^*$ es la mejor política. ¿Cuánto mejora la tasa de éxito respecto a la alternativa más evidente, la política del camino más corto sobre hielo sin deslizamientos? ¿Por qué la política óptima indica en cuatro casillas un movimiento que se aleja de la meta? Obtenemos del modelo la respuesta exacta a ambas preguntas y las comprobamos mediante simulación.

<!--en:2662cbd9-->
### Evaluación de Monte Carlo

<!--en:ea5e5cd0-->
Para comprobar los resultados sin usar el modelo, ejecutamos la política en el simulador y promediamos los retornos. Para ello, representamos la política mediante una función `policy(obs, rng)` que asigna una acción a cada observación. Si la política es estocástica, la función muestrea la acción con el generador de números aleatorios `rng`. La función `evaluate` devuelve la media de los retornos descontados de varios episodios:

<!--en:0f52be98-->
La variable `discount` contiene $\gamma^t$ para el paso actual. La simulación del episodio se detiene al activarse el indicador de terminación `terminated` o el de truncamiento `truncated`. Con el valor predeterminado $\gamma = 1$, el retorno medio coincide con la fracción de episodios en los que se alcanza la meta en un máximo de 100 pasos, el límite del simulador. En el lago, la única recompensa se obtiene al entrar en la meta.

<!--en:501fa7cd-->
### Tasas de éxito

<!--en:c182f26c-->
Podemos calcular la misma probabilidad a partir del modelo. Con $\gamma = 1$, tras $k$ barridos de evaluación de políticas a partir de $V_0 = 0$, obtenemos la suma de las recompensas esperadas de los primeros $k$ pasos. La única recompensa se obtiene al entrar en la meta. Por tanto, el valor tras el barrido $k$ en $s_0$ es la probabilidad de llegar a la meta en un máximo de $k$ pasos. Con $k = 100$ reproducimos el límite del simulador. Construimos el modelo con $\gamma = 1$ como `lake1` y calculamos la probabilidad para $\pi^*$, para `shortest` y para la política uniforme. Junto a cada resultado mostramos una estimación de Monte Carlo obtenida con 2000 episodios:

<!--en:ccede963-->
La política óptima llega a la meta en un máximo de 100 pasos con probabilidad $0.730$. Para la política del camino más corto, la probabilidad es $0.045$, aproximadamente la decimosexta parte, y para la política uniforme es $0.014$. El ruido de muestreo basta para explicar la diferencia entre cada estimación de Monte Carlo y su valor exacto. Con 2000 episodios, el error estándar es de aproximadamente un punto porcentual para una probabilidad de $0.73$ y de un cuarto de punto porcentual para una de $0.014$. El límite de tiempo reduce un poco la tasa de éxito de $\pi^*$. Sus órdenes cautelosas alargan los episodios. El simulador trunca algunos en los que el agente habría llegado a la meta después de más de 100 pasos.

<!--en:95e449f1-->
### Órdenes que indican movimientos de alejamiento de la meta

<!--en:4a7bea43-->
¿Por qué da tan mal resultado la política del camino más corto? En cada una de las once casillas heladas donde actúa el agente, examinamos la dirección que indica la orden de $\pi^*$ y la probabilidad de que la orden de cada política lleve al agente a un agujero en el paso siguiente. Para clasificar la dirección de la orden, usamos los valores sobre hielo sin deslizamientos. Si el movimiento indicado lleva a una casilla con un valor `V_calm` mayor que el de la casilla actual, la orden apunta hacia la meta. Si el agente permanece en la misma casilla, la orden apunta contra una pared. En los demás casos, la orden indica un movimiento que se aleja de la meta. En esta clasificación, entrar en un agujero o en la propia meta cuenta como alejarse, pues ambos tienen valor cero sobre hielo sin deslizamientos. El array `risk[s, a]` contiene la probabilidad de caer en un agujero en un solo paso, $\sum_{s' \textrm{ a hole}} P(s' \mid s, a)$:

<!--en:af0e6889-->
La política óptima solo da la orden de avanzar hacia la meta en dos casillas, la 9 y la 13. En cinco casillas (0, 1, 3, 4 y 14), da la orden de avanzar contra una pared. La pared bloquea el movimiento en la dirección indicada, de modo que el agente se queda en la casilla salvo que se deslice hacia un lado. En la casilla 4, por ejemplo, con la orden *izquierda* el agente puede deslizarse hacia arriba o hacia abajo a lo largo de la pared, pero nunca hacia la derecha, donde está el agujero de la casilla 5. En la casilla 14, tanto con *abajo* como con *derecha*, el agente llega a la meta una de cada tres veces y permanece en la casilla 14 una de cada tres veces. El tercer resultado es la casilla 13 con *abajo* y la casilla 10 con *derecha*. La casilla 10 vale menos (0.40 frente a 0.51 en la cuadrícula anterior).

<!--en:bfcc6397-->
En cuatro casillas (2, 6, 8 y 10), la política óptima indica un movimiento que se aleja de la meta. En las casillas 8 y 10, las órdenes que apuntan hacia la meta pueden llevar al agente a un agujero, el de la casilla 12 debajo de la 8 o el de la casilla 11 junto a la 10. Con *arriba* en la 8 y *izquierda* en la 10, el riesgo de caer en un agujero es cero. Además, con *izquierda* en la 10, el agente se desliza hacia abajo hasta la casilla 14 una de cada tres veces. En la casilla 6, cualquier orden entraña riesgo de caída porque hay agujeros a ambos lados. Con *izquierda* y *derecha* el riesgo es de un tercio y con *arriba* y *abajo* es de dos tercios. La política $\pi^*$ elige una de las dos órdenes de menor riesgo, que empatan en valor. La función `argmax` elige *izquierda*, aunque *derecha* apuntaría hacia la meta. La orden elegida apunta al agujero de la casilla 5 y el agente cae en él una de cada tres veces. Los otros dos resultados posibles son deslizamientos hacia casillas seguras. En cambio, con *arriba* o *abajo*, ambos deslizamientos llevan a agujeros. En la casilla 2, ninguna orden entraña riesgo de caída. La mejor orden es *izquierda* porque evita que un deslizamiento lleve al agente a la casilla 3, situada en la esquina. Es la casilla de menor valor de la fila superior. Desde allí, cualquier camino vuelve a pasar por la casilla 2.

<!--en:3f49937f-->
En cada una de las once casillas, la orden óptima tiene el menor riesgo posible, y ese riesgo es cero salvo en la casilla 6. Con la política del camino más corto, el riesgo de caída es de un tercio en las casillas 1, 3, 4, 8 y 10, y de dos tercios en la casilla 6. Estos riesgos a un paso aún no bastan para determinar dónde terminan los episodios, porque eso también depende de la frecuencia con que se visita cada casilla. Para una política determinista $\pi$, sea $P_\pi$ el núcleo de transición bajo $\pi$ con ceros en las filas de los estados terminales, de modo que el proceso se detenga al llegar a ellos. Con ambas políticas, cada episodio termina con probabilidad uno, por lo que $I - P_\pi$ es invertible. Si partimos de $s_0 = 0$, el número esperado de visitas a cada estado se obtiene de la fila de $(I - P_\pi)^{-1}$ correspondiente a $s_0$. La función `falls` obtiene esa fila al resolver el sistema transpuesto. Si multiplicamos el número esperado de visitas a cada casilla por el riesgo de caída asociado a la orden que se da allí, obtenemos la probabilidad de que el episodio termine con una caída en un agujero desde esa casilla:

<!--en:daf624df-->
Sin límite de tiempo, el agente que sigue la política óptima cae en un agujero con probabilidad $0.22$. Todas esas caídas se producen desde la casilla 6. En el $78$ % restante de los episodios llega a la meta. El límite de 100 pasos reduce la probabilidad de llegar a la meta al valor de $0.730$ que obtuvimos antes. Con la política del camino más corto, el agente cae en un agujero en el $96$ % de los episodios. Aproximadamente un tercio de las caídas se producen desde la casilla 4, que está en la ruta, y otro tercio desde la casilla 1, que queda fuera de ella. Con la primera orden, *abajo* en la casilla 0, el agente se desliza hacia la derecha hasta la casilla 1 una de cada tres veces. Allí `shortest` da la orden *derecha*, y una de cada tres veces el agente se desliza hacia abajo y cae en el agujero de la casilla 5. Las demás caídas se producen desde las casillas 8, 6, 3 y 10. La política del camino más corto falla menos en su propia ruta que en las casillas a las que los deslizamientos desvían al agente. La política óptima evita los agujeros en todas las casillas donde alguna orden permite evitarlos.

<!--en:4075de2a-->
## Moldeado de la recompensa y política óptima

<!--en:40c0ad6b-->
En la :numref:`sec_mdp` propusimos facilitar el aprendizaje en el lago con recompensas dispersas mediante una bonificación de $0.3$ por cada movimiento que reduzca la distancia de Manhattan $\ell(s)$ a la meta. Los cálculos para el hielo sin deslizamientos mostraron que la bonificación premia al agente por dar vueltas. Con la iteración de valores y la evaluación exacta de políticas, ahora podemos calcular cómo afecta esta bonificación a la política óptima en hielo resbaladizo. También podemos demostrar que el moldeado de la recompensa (en inglés, reward shaping) mediante el potencial propuesto en esa sección conserva la política óptima.

<!--en:a93e1c84-->
### Bonificación por acercarse a la meta

<!--en:06be0f27-->
Al promediar sobre los posibles estados sucesores, la bonificación añade a la recompensa esperada el producto de $0.3$ por la probabilidad de acercarse a la meta:

<!--en:114450e4-->
En la siguiente celda calculamos la recompensa modificada para bonificaciones de $0.3$, $0.1$ y $0$. Para cada MDP con la recompensa modificada, obtenemos la política óptima mediante la iteración de valores y la evaluamos con `policy_value` bajo la recompensa original. La fila con bonificación $0$ corresponde al problema original:

<!--en:f8689aee-->
Con una bonificación de $0.3$, la política óptima para la recompensa modificada da la orden *izquierda* en la casilla 14. Esa orden lleva al agente a la casilla 13, 10 o 14. Ninguno de esos movimientos lo lleva a la meta. Con la recompensa modificada, el valor de esta política en el estado inicial es $2.15$, muy superior al $0.180$ de la política óptima original. Con la recompensa original, el valor es cero porque el agente nunca alcanza la meta. Los valores con la recompensa modificada explican por qué. La casilla 13 vale más que la 14 ($1.71$ frente a $1.52$) porque el agente cobra la bonificación al pasar de la 13 a la 14. Desde la 14 siempre puede volver a la 13 para cobrarla de nuevo. Es el bucle de la :numref:`sec_mdp`, ahora con valores numéricos. Al ir y venir entre las casillas 13 y 14, el agente cobra la bonificación en cada vuelta. El valor de repetir el bucle supera al de cobrar una sola vez la recompensa y la bonificación al entrar en la meta. Con una bonificación de $0.1$, el bucle vale menos que la meta y el agente vuelve a alcanzarla si sigue la política óptima para la recompensa modificada. Sin embargo, el valor de esa política con la recompensa original es $0.115$ frente a $0.180$. Por tanto, sigue siendo una política distinta y peor. Una bonificación que parece razonable cambia por completo la política óptima. Incluso una bonificación menor la cambia.

<!--en:dc46e414-->
### Moldeado de la recompensa mediante un potencial

<!--en:ef661e97-->
La bonificación que propusimos como alternativa en la :numref:`sec_mdp` es una diferencia de potenciales,

<!--en:51bb53d5-->
donde $\Phi$ es una función acotada definida sobre los estados. Al recorrer un bucle, los términos del potencial se cancelan salvo por el efecto del descuento. La siguiente proposición muestra que la bonificación cambia en la misma cantidad el valor de cada política.

<!--en:9c803deb-->
**Proposición (moldeado de la recompensa mediante un potencial).** *Supongamos que $0 \leq \gamma < 1$ y que los estados terminales son absorbentes, como en `TabularMDP`. Sean $\tilde V^\pi$ y $\tilde Q^\pi$ los valores con la recompensa modificada. Entonces, para toda política $\pi$, todo estado $s$ y toda acción $a$,*

<!--en:ae21837e-->
*En particular, se cumplen $\tilde V^* = V^* - \Phi$ y $\tilde Q^*(s, a) = Q^*(s, a) - \Phi(s)$, y el MDP con la recompensa modificada tiene las mismas políticas óptimas que el MDP original* :cite:`Ng.Harada.Russell.1999`.

<!--en:7e381f09-->
**Demostración.** En cualquier trayectoria, los términos que el potencial añade en los primeros $T$ pasos forman una suma telescópica:

<!--en:8144ab1b-->
En el límite $T \to \infty$, el primer término tiende a cero porque $\Phi$ está acotada y $\gamma < 1$. Por tanto, el retorno de cada trayectoria con la recompensa modificada es el retorno original menos $\Phi(s_0)$. Al tomar la esperanza bajo $\pi$ desde $s$, obtenemos la primera identidad. Si partimos de $(s, a)$, obtenemos la segunda. En cada estado se resta la misma cantidad $\Phi(s)$ para todas las políticas y todas las acciones. Por tanto, se conservan tanto el orden de las políticas como las acciones que maximizan $Q^*(s, \cdot)$. $\blacksquare$

<!--en:7ac37a39-->
El potencial desplaza todos los valores por igual en cada estado. Por tanto, se conserva el orden entre políticas, que es lo único que importa para la optimización. En el ejercicio :exref:`ex_mdp-reward-design-its-failure`c comprobamos que $\tilde V^* = V^* - \Phi$ en el lago. :citet:`Ng.Harada.Russell.1999` también demostraron un resultado recíproco. Si el término añadido $F(s, a, s')$ no es una diferencia de potenciales, existen un núcleo de transición y una recompensa sobre los mismos estados y acciones para los que ninguna política óptima del MDP con la recompensa modificada es óptima en el MDP original. La bonificación por acercarse a la meta es un término de ese tipo y el lago resbaladizo es un ejemplo de ese MDP.

<!--en:1bda9a3a-->
Si el potencial conserva la política óptima, ¿para qué usarlo? En la planificación exacta no hace falta, pues la iteración de valores encuentra la misma política. El potencial ayuda a un agente que aprende solo de las transiciones muestreadas. Un potencial que aumenta al acercarse a la meta, como $\Phi = -0.3\,\ell$, distribuye la recompensa de la meta a lo largo del camino. Así, el agente recibe una señal en cada movimiento.

<!--en:9d3d887d-->
En la demostración usamos una propiedad de `TabularMDP`. Sus estados terminales son absorbentes, por lo que las trayectorias continúan indefinidamente y el término $\gamma^T \Phi(s_T)$ tiende a cero. En cambio, un simulador se detiene en el primer estado terminal. Si esto ocurre al cabo de $T$ pasos, el retorno del episodio con la recompensa modificada es el retorno original más $\gamma^T \Phi(s_T) - \Phi(s_0)$. El término $\gamma^T \Phi(s_T)$ depende del estado terminal y del paso en que se alcanza. Por eso puede cambiar cuál es la política óptima, salvo que $\Phi$ sea cero en todos los estados terminales. Esta es la condición que expresamos con palabras en la :numref:`sec_mdp`. El potencial $\Phi = -0.3\,\ell$ vale cero en la meta y toma valores negativos en los agujeros. En un simulador, el agente recibiría por ello una penalización adicional al caer en un agujero. Cuanto antes cayera, mayor sería la penalización. La tarea original no incluye esa penalización.

<!--en:9ca2e4b1-->
En todos los cálculos de esta sección usamos la tabla $P$. En cada actualización de Bellman promediamos los valores de los estados sucesores con sus probabilidades exactas. Con un modelo conocido de un MDP finito, ya podemos calcular los valores de estado y de acción, obtener una política óptima y comprobar cómo la afecta un cambio en la recompensa. También podemos certificar una cota del error de la iteración de valores. Un agente que aprende rara vez dispone de la tabla. Solo observa una transición a la vez, la que resulta de la acción que tomó. En la :numref:`sec_qlearning` veremos si se pueden aprender los valores y una política óptima solo a partir de esas muestras.

<!--en:30ac03ff-->
## Resumen

<!--en:a4f5ad35-->
La programación dinámica calcula la política óptima de un MDP conocido a partir de los valores de sus estados. El valor $V^\pi(s)$ es el retorno descontado esperado al partir de $s$ y seguir $\pi$. Las ecuaciones de Bellman relacionan el valor de cada estado con los de sus sucesores. Para una política fija se toma una media ponderada sobre las acciones. Para la política óptima se toma el máximo. Si $\gamma < 1$, el operador de Bellman $\mathcal{T}$ es una contracción de factor $\gamma$. Por tanto, la iteración de valores converge geométricamente a la única tabla óptima $V^*$ desde cualquier tabla inicial. El cambio entre barridos consecutivos permite certificar una cota del error. La iteración de políticas alterna una evaluación exacta, que requiere resolver un sistema lineal, con una mejora voraz. En el lago resbaladizo, la política óptima alcanza la meta con una frecuencia unas dieciséis veces mayor que la de la política del camino más corto. En cada casilla elige la orden con el menor riesgo de caer en un agujero, incluso si apunta en dirección contraria a la meta. Una bonificación por acercarse a la meta puede cambiar la política óptima. En el modelo con estados terminales absorbentes, una bonificación basada en una diferencia de potenciales conserva la política óptima.

<!--en:2294243a-->
## Ejercicios

<!--en:e3d5ef90-->
1. [code] **Evaluación de políticas mediante un sistema lineal.** Según la :eqref:`eq_policy_value_solve`, se cumple $V^\pi = M_\pi r_\pi$, con $M_\pi = (I - \gamma P_\pi)^{-1}$.
    1. Demuestre que $I - \gamma P_\pi$ es invertible para $0 \leq \gamma < 1$ y que $M_\pi = \sum_{t \geq 0} \gamma^t P_\pi^t$.
    1. Interprete el elemento $M_\pi(s, s')$ en función de las visitas a $s'$ de un agente que parte de $s$ y sigue $\pi$ en el proceso con terminación del ejercicio :exref:`ex_mdp-discount-as-termination`b de la :numref:`sec_mdp`. Deduzca que los elementos de cada fila de $M_\pi$ suman $1/(1-\gamma)$. Por tanto, $(1 - \gamma) M_\pi(s, \cdot)$ es una distribución sobre los estados, la *distribución con descuento de las visitas a los estados* al seguir $\pi$ desde $s$. Exprese $V^\pi(s)$ como el producto de $1/(1-\gamma)$ por la esperanza de $r_\pi$ bajo esta distribución.
    1. Calcule $M_\pi$ para la política `uniform` en el lago resbaladizo y compruebe que $M_\pi r_\pi$ reproduce el valor del estado inicial, $0.0078$, que muestra `policy_evaluation`. Los episodios de esta política duran menos de ocho pasos en promedio. Sin embargo, los elementos de la fila del estado inicial suman $20$. ¿Dónde queda el resto de la masa?
   :exlabel:`ex_value-iter-linear-system`

<!--en:0ef2dd89-->
1. **Certificado de parada.** El certificado de la :eqref:`eq_vi_certificate` acota el error no observable $\|V_k - V^*\|_\infty$ en función del cambio observable $\|V_k - V_{k-1}\|_\infty$.
    1. Deduzca el certificado a partir de la proposición sobre la contracción de la :numref:`subsec_vi_contraction`. Para ello, acote la cola $\sum_{j \geq k} \|V_{j+1} - V_j\|_\infty$ que se obtiene al aplicar la desigualdad triangular a una suma telescópica. ¿Qué tan pequeño debe ser el cambio entre barridos consecutivos para garantizar un error inferior a una tolerancia dada?
    1. Deduzca una cota a priori que fije el número de barridos antes de iniciar la iteración de valores y que dependa solo de $\gamma$, de la tolerancia y de $\|V_1 - V_0\|_\infty$. Evalúela para el lago resbaladizo con $V_0 = 0$ y una tolerancia de $10^{-6}$. Compare el resultado con los $164$ barridos que necesitó el certificado al aplicar la iteración de valores a este lago en la :numref:`subsec_vi_value_iteration`.
   :exlabel:`ex_value-iter-certificate`

<!--en:ee0d0cd3-->
1. **El lago sin descuento.** La proposición sobre la contracción de la :numref:`subsec_vi_contraction` requiere que $\gamma < 1$. Sin embargo, en FrozenLake la iteración de valores también converge con $\gamma = 1$. Los agujeros y la meta son estados absorbentes con recompensa cero. La única recompensa distinta de cero, $1$, se obtiene al entrar en la meta.
    1. Repita la demostración de la proposición con $\gamma = 1$. ¿Qué permite concluir la demostración en este caso? Demuestre luego que, si el operador $\mathcal{T}$ de la :eqref:`eq_bellman_operator` tiene un punto fijo con $\gamma = 1$, tiene infinitos puntos fijos.
    1. Demuestre que la iteración de valores a partir de $V_0 = 0$ con $\gamma = 1$ produce una sucesión no decreciente $V_0 \leq V_1 \leq V_2 \leq \cdots$ acotada superiormente por uno y que, por tanto, converge. ¿Qué mide $V_k(s)$?
    1. Construya un MDP de dos estados con una sola acción en el que $V_k$ crezca sin límite cuando $\gamma = 1$. ¿Qué propiedad de FrozenLake, utilizada en el apartado b, falta en este MDP?
   :exlabel:`ex_value-iter-undiscounted-lake`

<!--en:926237fa-->
1. [code] **Barridos en la misma memoria.** ● `value_iteration` calcula todos los elementos de $V_{k+1}$ a partir de $V_k$. En cambio, un barrido *en la misma zona de memoria* recorre los estados en un orden fijo y sobrescribe $V(s)$ de inmediato. Así, al actualizar los estados siguientes del mismo barrido, ya se usan los nuevos valores.
    1. Demuestre que, para cualquier orden de los estados, un barrido en la misma zona de memoria es una contracción de factor $\gamma$ en la norma del supremo y tiene el mismo punto fijo que el operador $\mathcal{T}$ de la :eqref:`eq_bellman_operator`. Deduzca que el certificado de la :eqref:`eq_vi_certificate` sigue siendo válido para las tablas de valores que producen estos barridos.
    1. Implemente el barrido en la misma zona de memoria y cuente cuántos barridos se necesitan para que el certificado garantice una tolerancia de $10^{-6}$. Haga el recuento para los órdenes ascendente y descendente en los mapas de $4 \times 4$ y de $8 \times 8$, tanto con hielo resbaladizo como con hielo sin deslizamientos. Compare los recuentos con los de `value_iteration`.
    1. ¿Por qué influye mucho más el orden en el hielo sin deslizamientos que en el hielo resbaladizo? Explique los recuentos para el hielo sin deslizamientos con ayuda de la :numref:`fig_rl_value_wavefront`.

    *Adaptado de Sutton y Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    segunda edición, secciones 4.1 y 4.5.*

<!--en:f9baee31-->
1. [code] **Factor de contracción observado.** ● En la :numref:`subsec_vi_value_iteration`, cada barrido multiplica el error de la iteración de valores por un factor de aproximadamente $0.92$. La disminución es más rápida que la garantizada por $\gamma = 0.95$. Desde el barrido 14, la política voraz de cada tabla de valores es `pi_star`.
    1. Demuestre que, a partir de ese barrido, el error satisface la recurrencia lineal $V_{k+1} - V^* = \gamma P_{\pi^*} (V_k - V^*)$, donde $P_{\pi^*}$ es el núcleo de transición de la política $\pi^*$ en la :eqref:`eq_policy_value_solve`. Demuestre también que el error es cero en los agujeros y en la meta. Deduzca que el factor asintótico de contracción es el radio espectral $\rho$ de la matriz $\gamma P_{\pi^*}$ restringida a los estados no terminales y calcule $\rho$.
    1. Calcule $\rho$ para $\gamma = 0.999$ con la política óptima para ese factor de descuento y prediga cuántos barridos necesita la iteración de valores para alcanzar un error de $10^{-6}$. La cota $\gamma^k \|V_0 - V^*\|_\infty$ exige más de $13{,}000$ barridos para garantizar ese error. Compruebe la predicción con `value_iteration`. ¿Qué propiedad de FrozenLake hace que $\rho$ sea menor que $\gamma$?
    1. El criterio $\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ de la :numref:`subsec_vi_value_iteration` detiene la iteración en el barrido 128. En ese punto, el error real era $11.7$ veces el cambio entre barridos consecutivos, un factor muy inferior al del certificado, $\gamma/(1-\gamma) = 19$. Demuestre que, si el error disminuye geométricamente con razón $\rho$, se obtiene el factor $\rho/(1-\rho)$. ¿Por qué el certificado de la :eqref:`eq_vi_certificate` no puede usar $\rho$ en lugar de $\gamma$?
   :exlabel:`ex_value-iter-contraction-rate`

<!--en:2c72df1b-->
1. [code] **Cuantificación de la mejora.** ● La proposición sobre la mejora de políticas de la :numref:`subsec_vi_policy_iteration` establece que un paso voraz no reduce el valor. La siguiente identidad, una forma matricial del lema de la diferencia de rendimiento :cite:`Kakade.Langford.2002`, cuantifica la mejora. Para una política $\pi'$, sea $\mathcal{T}^{\pi'}$ el operador de evaluación de políticas de la :eqref:`eq_policy_eval` para $\pi'$, y sea $M_{\pi'}$ la matriz del ejercicio :exref:`ex_value-iter-linear-system`.
    1. Demuestre que, para dos políticas cualesquiera $\pi$ y $\pi'$, se cumple

       $$V^{\pi'} - V^\pi = M_{\pi'} \big( \mathcal{T}^{\pi'} V^\pi - V^\pi \big),$$

       y que $(\mathcal{T}^{\pi'} V^\pi - V^\pi)(s) = \sum_a \pi'(a \mid s)\, \big[ Q^\pi(s, a) - V^\pi(s) \big]$.
    1. Use la identidad para dar otra demostración de la proposición sobre la mejora de políticas. Demuestre que la mejora es estricta en todo estado $s$ tal que $Q^\pi(s, \pi'(s)) > V^\pi(s)$.
    1. Aplique la identidad con $\pi^*$ en el lugar de $\pi$ para demostrar que $V^{\pi'} \leq V^*$ para toda política estacionaria $\pi'$, incluidas las estocásticas.
    1. Compruebe la identidad numéricamente en el estado inicial para $\pi$ = `uniform` y $\pi' = \pi^*$.
   :exlabel:`ex_value-iter-improvement-quantified`

<!--en:bbfc3b9e-->
1. [code] **Moldeado de la recompensa mediante un potencial.** ● La proposición de la :numref:`subsec_vi_shaping` se cumple para cualquier potencial cuando los estados terminales son absorbentes, como en `TabularMDP`. Cuando los episodios terminan al llegar a uno de esos estados, como en el simulador, la proposición solo se cumple para los potenciales que valen cero en todos los estados terminales.
    1. Sume una constante $c$ a cada elemento de `mdp.r`, incluidos los que corresponden a los estados absorbentes. Demuestre que el retorno descontado de todas las trayectorias cambia en la misma cantidad y calcule esa cantidad. ¿Qué potencial constante $\Phi$ satisface $\gamma \Phi(s') - \Phi(s) = c$?
    1. Aplique ahora la constante solo mientras dure el episodio. Para ello, sume $c$ a $r(s, a)$ únicamente en los estados no terminales. Para cada $c \in \{-0.02, -0.01, 0.01, 0.05\}$, calcule la política óptima con `value_iteration`. Indique qué acción elige en el estado 0, qué valor tiene con la recompensa original según `mdp.policy_value` y con qué probabilidad llega a la meta en un máximo de 100 pasos. Calcule esta probabilidad como en la :numref:`subsec_vi_slippery_ice`. Explique el efecto de cada signo de $c$ a partir del potencial constante y de la condición en los estados terminales.
    1. Sustituya la bonificación por acercarse a la meta de `shaped` por el moldeado mediante el potencial $\Phi(s) = -0.3\, \ell(s)$, donde $\ell$ es la distancia de Manhattan `dist`. Promedie la recompensa modificada sobre los posibles estados sucesores para obtener en cada estado

        $$\tilde r(s, a) = r(s, a) + \sum_{s'} P(s' \mid s, a)\,[\gamma \Phi(s') - \Phi(s)].$$

       Compruebe que los valores $\tilde V$ que devuelve `value_iteration` satisfacen $\tilde V(s) = V^*(s) - \Phi(s)$ en cada estado. Compruebe también que, al evaluar con la recompensa original la política óptima para la recompensa modificada, se obtiene el mismo valor que con `pi_star`. En la casilla 6, las acciones *izquierda* y *derecha* tienen el mismo valor. Allí las dos políticas pueden diferir. A continuación, elimine el término de moldeado en los estados terminales, como haría un simulador que se detuviera al llegar a ellos, y vuelva a calcular el valor de la política óptima con la recompensa original. Por último, fije $\Phi$ en cero en los estados terminales y repita el cálculo.

    *Adaptado de Sutton y Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf), ejercicios 3.15 y 3.16.*
   :exlabel:`ex_mdp-reward-design-its-failure`

<!--en:9a9f64f2-->
1. [extended] **Presupuesto de actualizaciones de Bellman.** ●● En la :numref:`subsec_vi_policy_iteration`, la iteración de políticas solo necesitó dos rondas, en cada una de las cuales se resolvió un sistema lineal de forma exacta. La iteración de valores necesitó 164 barridos para certificar sus valores. Si hay muchos estados, resolver el sistema resulta demasiado costoso y la política se evalúa mediante barridos. Mida el costo en *actualizaciones de Bellman*. Cada actualización evalúa la expresión entre corchetes de la :eqref:`eq_value_iteration` para un par estado-acción. Por tanto, un barrido de iteración de valores cuesta $|\mathcal{S}||\mathcal{A}|$ actualizaciones y un barrido de evaluación de una política determinista cuesta $|\mathcal{S}|$. La *iteración modificada de políticas* :cite:`Puterman.1994` interpola entre los dos algoritmos. Parte de $U_0 = 0$. En la ronda $k$ se hace un barrido de iteración de valores, que también da la política voraz $\pi_k$ correspondiente a $U_k$. A partir de la tabla resultante se hacen $m$ barridos de la :eqref:`eq_policy_eval` para $\pi_k$. Con el operador $\mathcal{T}^{\pi_k}$ de la :eqref:`eq_policy_eval`, una ronda se expresa como $U_{k+1} = (\mathcal{T}^{\pi_k})^{m+1} U_k$. Con $m = 0$ se obtiene la iteración de valores y, cuando $m \to \infty$, la iteración de políticas.
    1. Sean $V_k = \mathcal{T}^k U_0$ las tablas que produce la iteración de valores. Demuestre que $\mathcal{T} U_0 \geq U_0$ implica $V_k \leq U_k \leq U_{k+1} \leq V^*$ para todo $k$ y todo $m$, y compruebe que la premisa se cumple en FrozenLake. Deduzca que, tras el mismo número de rondas, la iteración modificada de políticas nunca queda más lejos de $V^*$ que la iteración de valores.
    1. Implemente la iteración modificada de políticas. Después de cada barrido, represente el error $\|U - V^*\|_\infty$ de la tabla actual $U$ en función del número acumulado de actualizaciones de Bellman. Hágalo para $m \in \{0, 1, 5, 20, 100\}$ en los mapas de hielo resbaladizo de $4 \times 4$ y $8 \times 8$, con $\gamma = 0.95$.
    1. Explique la forma de las curvas para valores grandes de $m$. ¿Por qué se estanca el error entre pasos voraces?
    1. Repita el apartado b con $\gamma = 0.99$. ¿Cómo cambia el valor de $m$ que permite alcanzar un error de $10^{-6}$ con el menor número de actualizaciones de Bellman cuando $\gamma \to 1$?
   :exlabel:`ex_value-iter-backup-budgets`

<!--en:ce0b2b04-->
[Discusiones](https://d2l.discourse.group/t/36795)

<!--en:1b62fa42-->
Programación dinámica<br>**valores de estado y de acción · ecuaciones de esperanza y de optimalidad de Bellman · contracción y certificados de error · iteración de políticas · control con aversión al riesgo**

<!--en:555c188b-->
::: {.slide title="Por qué la distancia local no basta en el hielo resbaladizo"}

<!--en:b0445376-->
[Motivación y modelo mental]{.kicker}

<!--en:8da6cdaa-->
En el hielo sin deslizamientos, el camino más corto siempre lleva a la meta en 6 movimientos. En el hielo resbaladizo, con esa misma política solo se llega a la meta en el **$4.5\%$** de los episodios:

<!--en:bf686d10-->
- **Decisiones interdependientes en varias etapas:** En la casilla 9, la orden *derecha* acerca al agente a la meta en el hielo sin deslizamientos. En el hielo resbaladizo, lo lleva al agujero 5 una de cada tres veces.

<!--en:b83836a8-->
- **Seguridad frente a demora:** Con la orden *abajo*, el agente nunca cae en el agujero 5, pero se desliza hacia un lado y acaba en la casilla 8 o 10 dos de cada tres veces.

<!--en:322d3848-->
- **Idea central de Bellman:** La distancia a la meta tras un solo paso no basta para ordenar las acciones. Cada casilla se valora por el retorno total que se espera obtener al actuar de forma óptima desde ella.

<!--en:3bb12176-->
::: {.slide title="Funciones de valor de estado y de valor de acción"}

<!--en:92fe9cf1-->
[Valoración de estados y órdenes]{.kicker}

<!--en:3889dc13-->
- **Interpretación en FrozenLake:** $V^\pi(s)$ es la probabilidad de llegar a la meta desde $s$ con cada llegada ponderada por $\gamma^t$, donde $t$ es el paso en que ocurre.

<!--en:cde3de2b-->
- **Valor de acción $Q^\pi(s, a)$:** Se fija la acción $a$ en el paso $0$ y a partir de entonces se sigue la política $\pi$. Se cumple $V^\pi(s) = \sum_a \pi(a \mid s) Q^\pi(s, a)$.

<!--en:66b77e0a-->
::: {.slide title="Ecuaciones de esperanza de Bellman y actualización tensorial"}

<!--en:34c79b0f-->
[Evaluación recursiva a un paso]{.kicker}

<!--en:ac872332-->
Al dividir una trayectoria después del primer paso y aplicar la propiedad de Markov, la suma de horizonte infinito se convierte en un sistema lineal que relaciona los valores de estados vecinos:

<!--en:2ce38032-->
- **Expresión entre corchetes de la actualización a un paso:** Para cualquier vector de valores $\mathbf{V} \in \mathbb{R}^{|\mathcal{S}|}$, un solo producto matriz-vector da el valor esperado del estado siguiente para todos los pares $(s, a)$. Luego se aplica el descuento y se suma la recompensa inmediata:

<!--en:f651b358-->
::: {.slide title="Ecuaciones de optimalidad de Bellman"}

<!--en:dcdc949b-->
[Caracterización de la actuación óptima]{.kicker}

<!--en:d7967fea-->
- **Optimalidad de los valores de acción:** $Q^*(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \max_{a'} Q^*(s', a')$.

<!--en:51cf7fc7-->
- **Extracción de la política con y sin modelo:** Obtener $\pi^*$ a partir de $V^*$ requiere una evaluación a un paso con $P$ y $r$. En cambio, $\pi^*(s) = \mathrm{argmax}_a Q^*(s, a)$ no requiere un modelo.

<!--en:087c261e-->
::: {.slide title="Visualización de las actualizaciones de Bellman exactas y por muestreo"}

<!--en:2f96d869-->
[Árboles de actualización de Bellman]{.kicker}

<!--en:54c6716a-->
Cada ecuación de Bellman calcula el valor del nodo raíz a partir de los valores de los nodos del nivel inmediatamente inferior:

<!--en:d1e1c032-->
- **Esperanza frente a optimalidad (a-c):** En $V^\pi$ se promedia desde la primera acción. En $Q^\pi$ se fija la primera acción y se promedian las posteriores. En ambos casos, la media sobre las acciones usa las probabilidades $\pi(a \mid s)$. El operador de optimalidad sustituye esa media por $\max_a$ (representado por un arco).

<!--en:60cb5163-->
- **Actualización por muestreo (d):** Cuando se desconoce $P$ (§{sec_qlearning}), el agente usa una sola transición observada en el entorno (en azul) en lugar de sumar sobre los estados sucesores con probabilidades $P(s' \mid s, a)$.

<!--en:664cb022-->
::: {.slide title="Iteración de valores mediante barridos con el operador de Bellman"}

<!--en:19e495e0-->
[Iteración de punto fijo]{.kicker}

<!--en:eb14323f-->
El **operador de optimalidad de Bellman** $\mathcal{T}$ transforma cualquier tabla de valores $V$ tomando, para cada estado, el máximo sobre las acciones en la evaluación a un paso $(\mathcal{T}V)(s) = \max_a \big[r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V(s')\big]$:

<!--en:0712e503-->
- **Caracterización por punto fijo:** La tabla de valores óptimos $V^*$ satisface $V^* = \mathcal{T}V^*$. La iteración de valores parte de $V_0 = \mathbf{0}$ y aplica repetidamente la actualización $V_{k+1} = \mathcal{T}V_k$.

<!--en:aed428c2-->
::: {.slide title="Propagación del frente de onda en el hielo sin deslizamientos"}

<!--en:7293394c-->
[El camino más corto en el límite determinista]{.kicker}

<!--en:d537fd9b-->
Cuando las transiciones son deterministas, la iteración de valores propaga los valores exactos hacia atrás desde la meta y alcanza un nuevo anillo de casillas en cada barrido:

<!--en:a84e6853-->
- **Valores en forma cerrada para el hielo sin deslizamientos:** Si desde una casilla el camino más corto hasta la meta que evita los agujeros requiere $j$ movimientos, su valor exacto es $V^*(s) = \gamma^{j-1}$.

<!--en:64155355-->
- **Terminación en 6 barridos:** En el barrido $k$ quedan fijados los valores de todas las casillas a distancia $k$ de la meta. El valor de la casilla inicial ($j = 6$) permanece en $0$ durante cinco barridos y alcanza su valor definitivo $\gamma^5 = 0.774$ en el barrido 6.

<!--en:052ba08a-->
- **Por qué hay que analizar los deslizamientos:** Los deslizamientos aleatorios crean ciclos (como $14 \leftrightarrow 13$) que acoplan los valores de las casillas conectadas. Esos valores pueden seguir cambiando tras cualquier número finito de barridos.

<!--en:d2d8b543-->
::: {.slide title="Contracción del operador de Bellman en la norma del supremo"}

<!--en:d1b75494-->
[Convergencia de la iteración de valores con descuento]{.kicker}

<!--en:67832d9a-->
En la norma del supremo $\|V\|_\infty = \max_s |V(s)|$, al aplicar $\mathcal{T}$ a dos tablas de valores cualesquiera, la distancia resultante es como máximo $\gamma$ veces la distancia inicial:

<!--en:9ad3ea62-->
- **Demostración en dos desigualdades:** Primero, el valor absoluto de la diferencia media según $P(\cdot \mid s, a)$ no supera $\max_{s'} |V(s') - V'(s')|$. Segundo, $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$.

<!--en:45740789-->
- **Bolas anidadas de radio decreciente en progresión geométrica:** Con distancia inicial $r_0 = \|V_0 - V^*\|_\infty$, tras el barrido $k$ la tabla queda en el cuadrado de radio $\gamma^k r_0$ en la norma del supremo, centrado en $V^*$.

<!--en:792cbb83-->
::: {.slide title="Unicidad, tasa de convergencia y certificados de error"}

<!--en:52f43092-->
[Cuatro consecuencias de la contracción]{.kicker}

<!--en:f7f52528-->
1. **Punto fijo único:** Si $V = \mathcal{T}V$ y $V' = \mathcal{T}V'$, entonces $V = V' = V^*$.

<!--en:f403a5dc-->
2. **Decaimiento geométrico:** El error satisface $e_k \leq \gamma^k e_0$. En cada barrido, la cota se multiplica por $\gamma$.

<!--en:c01a676b-->
3. **Certificado de parada observable:** La distancia real al punto fijo se acota con el cambio entre dos aproximaciones consecutivas y el factor de horizonte $\gamma/(1-\gamma)$.

<!--en:e217d5e1-->
::: {.slide title="Valores y políticas óptimos en hielo sin deslizamientos y en hielo resbaladizo" layout="tight"}

<!--en:7194fcf9-->
[Solución exacta de FrozenLake]{.kicker}

<!--en:227b84e0-->
La iteración de valores en la versión resbaladiza de FrozenLake responde a la pregunta sobre la casilla 9 y muestra hasta qué punto los deslizamientos aleatorios cambian el comportamiento óptimo:

<!--en:5a4d2891-->
- **La seguridad prima en la casilla 9:** $Q^*(9, \textrm{down}) = 0.375$ supera a $Q^*(9, \textrm{right}) = 0.289$. La ventaja de evitar el agujero 5 compensa los deslizamientos laterales, que ocurren dos de cada tres veces.

<!--en:bd399c64-->
- **Valores más bajos en las casillas no terminales:** Los deslizamientos reducen el valor del estado inicial $V^*(s_0)$ de $0.774$ a $0.180$. Incluso en la casilla 14, junto a la meta, el valor baja de $1.000$ a $0.724$.

<!--en:91639a44-->
::: {.slide title="Convergencia observada frente a criterios de parada" layout="tight"}

<!--en:5293367e-->
[Certificación de la exactitud]{.kicker}

<!--en:5ac981b8-->
Al comparar la distancia real $\|V_k - V^*\|_\infty$ con la cota a priori $\gamma^k e_0$ y el certificado observable, se aprecia un error frecuente al decidir cuándo detenerse:

<!--en:e568236a-->
- **El cambio por sí solo lleva a una parada prematura:** El criterio $\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ detiene la iteración en el barrido 128, cuando el error real aún es de $1.1 \times 10^{-5}$ ($11\times$ la tolerancia).

<!--en:e2bcfc15-->
- **Fiabilidad del certificado:** Si se espera a que $\frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$, la iteración se detiene en el barrido 164, solo 6 barridos después de que el error real caiga por debajo de $10^{-6}$ en el barrido 158.

<!--en:8e5a53e1-->
::: {.slide title="Evaluación de políticas: barridos frente a resolución directa del sistema lineal" layout="tight"}

<!--en:5ceb004b-->
[Cálculo del valor de una política fija]{.kicker}

<!--en:7b898573-->
- **Sistema lineal de Bellman:** Para una política fija $\pi$, se cumple $V^\pi = r_\pi + \gamma P_\pi V^\pi$, donde $P_\pi(s' \mid s) = \sum_a \pi(a \mid s)P(s' \mid s, a)$.

<!--en:f74ed5d1-->
- **Solución matricial exacta:** Para $\gamma < 1$, la expresión $V^\pi = (I - \gamma P_\pi)^{-1}r_\pi$ da el valor de la política uniforme en el estado inicial, $V(s_0) = 0.0078$. Basta con resolver el sistema una vez, con un costo de $O(|\mathcal{S}|^3)$.

<!--en:34bf1fdc-->
::: {.slide title="Evaluación de políticas: barridos frente a resolución directa del sistema lineal (código)" layout="tight"}

<!--en:5ceb004b-2-->
[Cálculo del valor de una política fija]{.kicker}

<!--en:1ef322e5-->
::: {.slide title="Mejora de políticas e iteración de políticas"}

<!--en:a68c6885-->
[Bucle de mejora monótona de Howard]{.kicker}

<!--en:b2d65eab-->
Al elegir las acciones de forma voraz respecto a $V^\pi$ mediante $\pi'(s) = \mathrm{argmax}_a Q^\pi(s, a)$, se obtiene una mejora monótona en todos los estados, $V^{\pi'}(s) \geq V^\pi(s)$:

<!--en:ffe9bd9d-->
- **Demostración por monotonía:** La elección voraz garantiza que $\mathcal{T}^{\pi'}V^\pi = \mathcal{T}V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$. Al aplicar repetidamente el operador monótono $\mathcal{T}^{\pi'}$, se obtiene $V^\pi \leq (\mathcal{T}^{\pi'})^k V^\pi \to V^{\pi'}$.

<!--en:c9296845-->
- **Criterio de parada válido en caso de empate:** Detener la iteración cuando $\max_a Q^\pi(s, a) \leq V^\pi(s) + \varepsilon$ en todos los estados. Comprobar si cambiaron los índices de `argmax` puede impedir que el bucle se detenga si se alterna entre acciones empatadas, como en la casilla 6.

<!--en:089ab257-->
::: {.slide title="Iteración generalizada de políticas (GPI)"}

<!--en:e8a031aa-->
[Alternancia de pasos de evaluación y mejora]{.kicker}

<!--en:e8e7fa98-->
La iteración de políticas y la iteración de valores son dos extremos de la **iteración generalizada de políticas**, que alterna pasos de evaluación que acercan los valores a $V^\pi$ con pasos de mejora voraz que acercan la política a $\textrm{greedy}(V)$:

<!--en:2e221f6d-->
- **Iteración de políticas:** Completa la evaluación exacta ($V = V^\pi$) antes de cada paso voraz. En FrozenLake, el primer paso voraz a partir de los valores de la política uniforme ya da $\pi^*$ (se resuelve el sistema lineal 2 veces en total).

<!--en:e7b054f2-->
- **Iteración de valores:** Completa un solo barrido de evaluación antes de mejorar la política. Certificar $V^*$ requiere 164 barridos ($10{,}496$ actualizaciones de Bellman), pero la política voraz ya coincide con $\pi^*$ desde el barrido 14 ($896$ actualizaciones de Bellman).

<!--en:3966e81e-->
::: {.slide title="Tasas de éxito en hielo resbaladizo: 16 a 1 a favor de la política óptima frente a la del camino más corto"}

<!--en:f45c4686-->
[Tasas de éxito exactas frente a estimaciones de Monte Carlo]{.kicker}

<!--en:96b69d9c-->
Con 100 barridos de evaluación de políticas y $\gamma = 1$ se obtienen las probabilidades exactas de llegar a la meta en un máximo de 100 pasos, el límite de Gymnasium. Las estimaciones de Monte Carlo, con 2000 episodios simulados por política, concuerdan con los valores exactos:

<!--en:020fd65c-->
- **Gran diferencia en las tasas de éxito:** En hielo resbaladizo, la política óptima $\pi^*$ llega a la meta en el **$73.0\%$** de los episodios, frente al **$4.5\%$** con la política del camino más corto sobre hielo sin deslizamientos y al **$1.4\%$** con la política uniforme.

<!--en:6efb5c1a-->
::: {.slide title="Por qué la política óptima elige alejarse de la meta"}

<!--en:319135b6-->
[Análisis del riesgo por casilla]{.kicker}

<!--en:2c7b8016-->
Al resolver $(I - P_\pi^\top)\,\mathbf{v} = \mathbf{e}_{s_0}$ se obtiene el número esperado de visitas a cada casilla antes de la terminación del episodio. Esos valores permiten calcular la probabilidad de que el episodio termine con una caída en un agujero desde cada casilla:

<!--en:890dbc6a-->
- **Protección de la pared:** En cinco casillas (0, 1, 3, 4 y 14), $\pi^*$ ordena avanzar *contra una pared*. La pared bloquea el movimiento indicado, por lo que el agente permanece en la casilla si no se desliza. Los dos deslizamientos perpendiculares llevan a casillas sin agujeros.

<!--en:027d43c0-->
- **Alejamiento de la meta:** En cuatro casillas (2, 6, 8 y 10), $\pi^*$ indica un movimiento que se aleja de la meta. Con esta política, el riesgo de caer en un agujero en el paso siguiente es de $0$ en todas las casillas donde se puede actuar salvo en la 6, entre los agujeros 5 y 7. Sin límite de pasos, el $22\%$ de los episodios termina en una caída y todas las caídas parten de esa casilla.

<!--en:9b643a1a-->
::: {.slide title="Pérdida de optimalidad con bonificaciones ingenuas por acercarse a la meta"}

<!--en:b6946204-->
[Comprobación del efecto del moldeado de la recompensa]{.kicker}

<!--en:1795567c-->
Al aplicar la iteración de valores al MDP con la recompensa modificada $\tilde{r}(s, a) = r(s, a) + b \sum_{s'} P(s' \mid s, a)\mathbf{1}(\ell(s') < \ell(s))$, se comprueba que una bonificación ingenua por acercarse a la meta hace que la política original $\pi^*$ deje de ser óptima en hielo resbaladizo:

<!--en:e4faffb7-->
- **Bucle que impide llegar a la meta ($b = 0.3$):** La política óptima para la recompensa modificada da la orden *izquierda* (`<`) en la casilla 14 para volver a la 13 y cobrar la bonificación en cada vuelta. Desde el estado inicial, su valor es $2.15$ con la recompensa modificada y **$0.000$ con la recompensa original**.

<!--en:d001c7e5-->
- **Invariancia con un potencial (Ng et al., 1999):** Con estados terminales absorbentes, el moldeado mediante $\tilde{r} = r + \gamma\Phi(s') - \Phi(s)$ desplaza en $-\Phi(s)$ el valor de cada política ($\tilde{V}^\pi = V^\pi - \Phi$). Por tanto, $\pi^*$ sigue siendo óptima.

<!--en:95ccbec2-->
::: {.slide title="Repaso de conceptos: ecuaciones de Bellman y contracción"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:7e2f748c-->
Responder a estas tres preguntas sobre programación dinámica:

<!--en:279e30a8-->
1. **Ecuación de Bellman en la casilla 14:** La casilla 14 está a la izquierda de la meta, junto a la pared inferior. Para una política $\pi$ que da la orden *abajo* en la casilla 14, escribir la ecuación de esperanza de Bellman para $V^\pi(14)$ en función de $V^\pi(13)$ y $V^\pi(14)$.

<!--en:09bf1316-->
2. **Contracción y certificados:** Si $\gamma = 0.95$ y dos barridos consecutivos de la iteración de valores satisfacen $\|V_k - V_{k-1}\|_\infty = 10^{-5}$, ¿qué cota superior da el certificado para $\|V_k - V^*\|_\infty$?

<!--en:37a95d2a-->
3. **Valores de acción frente a valores de estado:** Tras la convergencia a las tablas óptimas, ¿por qué puede un agente actuar de forma óptima a partir de $Q^*$ sin conocer $P(s' \mid s, a)$, mientras que para hacerlo a partir de $V^*$ aún necesita $P$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:8f71996d-->
1. Con la orden *abajo*, el agente choca contra la pared inferior y permanece en la casilla 14, se desliza a la izquierda hasta la 13 o se desliza a la derecha y entra en la meta (recompensa 1, valor 0). Cada resultado tiene probabilidad $1/3$, por lo que $V^\pi(14) = \frac{1}{3} + \frac{\gamma}{3}[V^\pi(13) + V^\pi(14)]$.

<!--en:b1dfe87c-->
2. El certificado da la cota $\|V_k - V^*\|_\infty \leq \frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty = 19 \times 10^{-5} = 1.9 \times 10^{-4}$.

<!--en:b1226b0e-->
3. Como $Q^*(s, a)$ ya incorpora el promedio sobre la distribución de transición $P(\cdot \mid s, a)$, basta con elegir la acción voraz $\mathrm{argmax}_a Q^*(s, a)$. Con $V^*$, en cambio, se necesita calcular $r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V^*(s')$.

<!--en:ab5fb31e-->
::: {.slide title="Resumen: métodos de programación dinámica"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:4f8b270a-->
| Método u operador | Fórmula de actualización | Costo computacional y garantía |

<!--en:075d9f66-->
| **Operador de esperanza de Bellman $\mathcal{T}^\pi$** | $(\mathcal{T}^\pi V)(s) = \sum_a \pi(a \mid s)[r + \gamma \sum_{s'} P V(s')]$ | Contracción afín de factor $\gamma$ con punto fijo $V^\pi = (I - \gamma P_\pi)^{-1}r_\pi$ |

<!--en:c0cccee4-->
| **Operador de optimalidad de Bellman $\mathcal{T}$** | $(\mathcal{T}V)(s) = \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V(s')]$ | Contracción no lineal de factor $\gamma$ en la norma $\|\cdot\|_\infty$, con un único punto fijo $V^*$ |

<!--en:d9315a92-->
| **Iteración de valores** | $V_{k+1} = \mathcal{T}V_k$ a partir de $V_0 = \mathbf{0}$ | $O(|\mathcal{S}|^2|\mathcal{A}|)$ por barrido, con error $\leq \frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty$ |

<!--en:e0ca16e9-->
| **Iteración de políticas** | Resolver $V^{\pi_k} = \mathcal{T}^{\pi_k}V^{\pi_k}$ y fijar $\pi_{k+1} = \mathrm{argmax}_a Q^{\pi_k}$ | $O(|\mathcal{S}|^3)$ por resolución exacta del sistema, con convergencia en 2 rondas externas en el lago |

<!--en:93c77c3d-->
| **Moldeado de la recompensa mediante un potencial** | $\tilde{r}(s, a, s') = r(s, a) + \gamma\Phi(s') - \Phi(s)$ | Con estados terminales absorbentes, desplaza los valores de acción según $\tilde{Q}^*(s, a) = Q^*(s, a) - \Phi(s)$ y conserva exactamente $\pi^*$ |
