<!--en:d448a3cd-->
# Exploración

<!--en:0fc3f14f-->
Cuando volvemos a nuestro restaurante favorito, comemos bien. En uno nuevo podríamos comer mejor o peor, pero si volvemos siempre al favorito, nunca lo sabremos. La misma pregunta surge cuando elegimos repetidamente entre opciones cuyo valor solo descubrimos al probarlas. ¿Con qué frecuencia conviene probar algo nuevo y cuándo podemos dejar de hacerlo?

<!--en:24e1ffeb-->
En 1933, William Thompson planteó el problema en medicina. Dados los resultados de los pacientes anteriores, ¿cuál de los dos tratamientos debería recibir el siguiente paciente :cite:`Thompson.1933`? En 1952, Herbert Robbins lo reformuló como un problema de muestreo repetido de dos poblaciones. Cada vez se elige de cuál extraer la muestra :cite:`Robbins.1952`. El problema pronto recibió el nombre de *bandido de dos brazos* (en inglés, two-armed bandit), en alusión a la máquina tragamonedas, apodada «bandido de un brazo». Cuando hay más de dos opciones, se habla del *bandido multibrazo* (en inglés, multi-armed bandit). En 1985, Tze Leung Lai y Robbins demostraron que el costo del aprendizaje debe crecer con el número de ensayos, pero que ese crecimiento puede ser logarítmico :cite:`Lai.Robbins.1985`.

<!--en:3150b4cd-->
En la :numref:`sec_qlearning`, Q-learning dio una respuesta rudimentaria a la misma pregunta. Solo aprendía los elementos de la tabla correspondientes a los pares estado-acción que probaba. Para seguir probando órdenes a las que la tabla asignaba valores bajos, actuaba al azar con probabilidad $\epsilon$. El costo de esta regla se aprecia en el lago resbaladizo. Si obligamos a la política óptima (en inglés, optimal policy) a actuar al azar en uno de cada veinte pasos, alcanza la meta en aproximadamente el 54 % de los intentos, frente al 73 % sin esa obligación. ¿Es esa la frecuencia de exploración adecuada? ¿Podría otra regla aprender lo mismo con una menor pérdida de recompensa?

<!--en:44da0725-->
La pregunta vuelve a cobrar importancia al entrenar modelos de lenguaje con un verificador. El modelo obtiene por muestreo varias respuestas a un prompt y el verificador las puntúa. A partir de esas puntuaciones, el modelo aumenta la probabilidad de las respuestas mejor puntuadas. Si todas reciben la misma puntuación, el modelo carece de una señal que lo oriente y solo puede descubrir una respuesta mejor gracias a la aleatoriedad del muestreo.

<!--en:46c260f0-->
Primero estudiamos el compromiso entre exploración y explotación en un problema con un solo estado, el bandido. En este caso podemos medir con exactitud el costo de explorar. Después volvemos a los procesos de decisión de Markov (en inglés, Markov decision processes, MDP). En ellos, probar por primera vez un par estado-acción puede requerir una larga secuencia de acciones. Terminamos con la tarea del verificador de la :numref:`sec_mdp`.

<!--en:ea434966-->
## El bandido multibrazo

<!--en:9892452c-->
Un bandido es un MDP con un solo estado. En cada ronda, el agente acciona uno de varios brazos y recibe una recompensa aleatoria. El estado y las distribuciones de recompensa de los brazos se mantienen de una ronda a otra. Todas las recompensas son inmediatas. ¿Cuál es entonces el mejor brazo? El agente solo puede averiguarlo probando los brazos. Cada tirada con un brazo de menor media es una oportunidad perdida de accionar el mejor.

<!--en:1c89abee-->
### Brazos y arrepentimiento

<!--en:a18a1bb2-->
Usamos diez brazos con recompensas de Bernoulli. El brazo $a$ da $1$ con probabilidad $\mu_a$ y $0$ en caso contrario. Para el mejor brazo, el tercero, la probabilidad de éxito es $\mu^* = \max_a \mu_a = 0.90$. Para el segundo mejor es $0.60$. El agente desconoce las probabilidades $\mu_a$. Tras $n(a)$ tiradas del brazo $a$, conoce su media empírica $\hat\mu(a)$, la fracción de esas tiradas que dieron $1$. Una *regla de selección de brazos* (en inglés, bandit rule) determina a partir de estos recuentos qué brazo accionar a continuación. La función `bandit_run` aplica una regla durante `num_pulls` rondas y obtiene todos los valores aleatorios del generador `rng`. Mantiene los recuentos `wins` y `count` de cada brazo y se los pasa a la regla:

<!--en:33d84b8f-->
Para cada tirada, la función registra la brecha de recompensa esperada respecto al mejor brazo en vez de la recompensa obtenida. La tasa de éxito mide el rendimiento de una política. Cuando el agente aprende, nos interesa saber cuánto le cuesta ese aprendizaje. En esperanza, al accionar el brazo $a_u$ en la ronda $u$, el agente obtiene una recompensa inferior en $\mu^* - \mu_{a_u}$ a la del mejor brazo. El *arrepentimiento* (en inglés, regret) tras $t$ tiradas es la suma de esas brechas:

<!--en:d67387d9-->
La segunda expresión agrupa las tiradas por brazo. La contribución de cada brazo es su brecha $\Delta_a$ respecto al mejor multiplicada por el número $n_t(a)$ de tiradas de ese brazo. El arrepentimiento mide lo que pierde el agente frente a otro que conocía el mejor brazo desde el principio. Una regla que elige siempre un brazo de media $0.50$ pierde $0.40$ por tirada, es decir, $800$ tras $2000$ tiradas. Su arrepentimiento crece linealmente con $t$. Si el arrepentimiento de una regla crece de forma sublineal en $t$, la regla elige cada vez con menos frecuencia los brazos peores y el arrepentimiento medio por tirada tiende a cero.

<!--en:534e3c3d-->
### Regla voraz y regla épsilon-voraz

<!--en:a4b29c7a-->
La regla de la :numref:`sec_qlearning` se aplica aquí sin cambios. La función `d2l.epsilon_greedy(q, epsilon, rng)` recibe una fila de valores estimados, en este caso las diez medias empíricas. Con probabilidad $\epsilon$, elige un brazo al azar con la misma probabilidad para todos los brazos. En caso contrario, elige el brazo con la estimación más alta y resuelve los empates al azar. Un brazo que nunca se ha accionado tiene media empírica $0$. Con $\epsilon = 0$, la regla es *voraz* (en inglés, greedy). Con un valor fijo de $\epsilon$, la tasa de exploración se mantiene constante. En cambio, una regla *con exploración decreciente* (en inglés, annealed) reduce $\epsilon$ con el tiempo. Usamos $\epsilon_t = \min(1, 20/t)$ en la ronda $t$. Así, la regla elige al azar durante las primeras veinte rondas y después lo hace cada vez con menos frecuencia. La pauta de exploración depende solo de la ronda, con independencia de lo que haya aprendido el agente.

<!--en:d8c8135c-->
Cada regla convierte una fila de valores estimados en una distribución de probabilidad sobre las acciones. La :numref:`fig_rl_exploration` lo ilustra con una fila de cuatro valores de acción, uno por cada movimiento en el lago. La regla voraz asigna toda la probabilidad a la acción con la estimación más alta. La regla $\epsilon$-voraz reparte una fracción $\epsilon$ de esa probabilidad por igual entre todas las acciones. Una tercera regla, la *exploración de Boltzmann*, asigna a cada acción una probabilidad proporcional a $\exp(\hat Q(s, a)/\beta)$. Es la función softmax de la :numref:`sec_softmax` con temperatura $\beta$. Cuando $\beta$ es grande, la distribución se acerca a la uniforme. Cuando es pequeña, la selección se aproxima a la regla voraz. A diferencia de la regla $\epsilon$-voraz, la exploración de Boltzmann prueba una acción casi óptima con más frecuencia que una claramente mala.

<!--en:5d84e9ee-->
![Tres reglas de exploración aplicadas a una fila de valores de acción, $\hat Q(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$ para los cuatro movimientos en el lago. La regla voraz asigna toda la probabilidad a la acción de mayor valor. La regla $\epsilon$-voraz con $\epsilon = 0.3$ asigna a cada acción una probabilidad de $0.075$ y reserva el resto para la de mayor valor. La función softmax con temperatura $0.3$ ordena las acciones según sus valores.](../img/mdl-rl-exploration.svg)

<!--en:19abab2e-->
La función `eps_rule` convierte una pauta de exploración $t \mapsto \epsilon_t$ en una regla de selección de brazos que aplica `d2l.epsilon_greedy` a las medias empíricas. La función `regret_runs` aplica una regla en veinte ejecuciones independientes y devuelve sus curvas de arrepentimiento. En cada ejecución se inicializa un generador propio con una semilla que depende del número de flujo y del índice de la ejecución. Así, las ejecuciones de distintas reglas son independientes entre sí. La función `report` imprime la mediana y los cuartiles del arrepentimiento final de las ejecuciones. Presentamos las medianas porque unas pocas ejecuciones pueden dominar la media:

<!--en:7645e53f-->
La regla voraz da el peor resultado, y podemos explicar por qué con un cálculo exacto. Todas las medias empíricas parten de $0$, por lo que en la primera tirada se elige un brazo al azar. Si el brazo da $0$, su media sigue en $0$ y se mantiene el empate entre los diez brazos. Si da $1$, su media pasa a ser positiva y lo seguirá siendo siempre. Un solo éxito basta para que la proporción de éxitos se mantenga por encima de cero, mientras que la media de cada uno de los demás brazos sigue en $0$. Por tanto, la regla voraz elige brazos al azar hasta que uno da una recompensa positiva y, desde entonces, solo elige ese brazo. En cada tirada aleatoria se elige el brazo $a$ con probabilidad $1/10$ y, si se elige, da $1$ con probabilidad $\mu_a$. Por tanto, la regla se queda con el brazo $a$ con probabilidad $\mu_a / \sum_b \mu_b$. El mejor brazo gana este sorteo con probabilidad $0.90/4.87$, aproximadamente en una de cada cinco ejecuciones. Si la regla se queda con el brazo $a$, pierde $\Delta_a$ en casi todas las tiradas, unos $2000\,\Delta_a$ en total. Por tanto, el arrepentimiento esperado es

<!--en:e0386834-->
En cada ejecución, el arrepentimiento se aproxima a uno de los valores $2000\,\Delta_a$, desde $0$ (en aproximadamente una de cada cinco ejecuciones) hasta $1300$. La mediana, cercana a $800$, corresponde a las ejecuciones en las que la regla se queda con un brazo de media $0.50$.

<!--en:5f9e3b6d-->
La regla con $\epsilon = 0.1$ fijo encuentra el mejor brazo en casi todas las ejecuciones, pero nunca deja de explorar. La brecha esperada de una tirada al azar es la brecha media, $0.90 - 0.487 = 0.41$, donde $0.487$ es la media de los diez valores de $\mu_a$. Por tanto, solo la exploración cuesta $0.1 \times 0.41 \approx 0.04$ por tirada, lo que representa unos $83$ del arrepentimiento mediano de $106$. Este costo por tirada no disminuye, de modo que, con $\epsilon$ fijo, el arrepentimiento crece linealmente con $t$.

<!--en:bd4bcfd1-->
La regla con exploración decreciente hace unas $112$ tiradas aleatorias en $2000$ rondas, veinte al principio y unas $20 \ln(2000/20) \approx 92$ después. A razón de $0.41$ por tirada, cuestan $46$ en total, cifra que coincide con el arrepentimiento mediano de $46$. Casi todo el arrepentimiento se debe a la exploración. En las tiradas voraces intermedias se elige el mejor brazo. Como el número de tiradas aleatorias hasta la ronda $t$ crece como $20 \ln t$, el arrepentimiento crece al mismo ritmo. Así, un $\epsilon_t$ proporcional a $1/t$ da un arrepentimiento logarítmico. La constante importa. Si es demasiado pequeña, la exploración decae antes de que la regla distinga el mejor brazo del segundo mejor. El análisis de :citet:`Auer.CesaBianchi.Fischer.2002` garantiza un arrepentimiento logarítmico para todo bandido con $m$ brazos cuya brecha mínima sea $\Delta_{\min}$, con $\epsilon_t = \min(1, c\,m/(\Delta_{\min}^2 t))$ y cualquier $c > 5$. Para estos brazos, con $\Delta_{\min} = 0.30$, el umbral del coeficiente para esa garantía es casi treinta veces el que usamos en $20/t$. Elegimos la constante para estos brazos y la garantía no la cubre.

<!--en:ab4824c9-->
## Optimismo y muestreo a posteriori

<!--en:c7b5c804-->
Las reglas $\epsilon$-voraces exploran a ciegas. En una tirada aleatoria es tan probable elegir el peor brazo como el segundo mejor. También es igual de probable volver a probar un brazo tras cien tiradas que tras solo dos. Una regla mejor dirige la exploración hacia los brazos cuyas medias aún son inciertas y podrían ser las más altas. Solo las tiradas de esos brazos pueden cambiar la decisión.

<!--en:d18f73a0-->
### Cotas superiores de confianza

<!--en:cd9d65c3-->
Una forma de dirigir la exploración es el optimismo. Tratamos cada brazo como si su media fuera la más alta que aún permiten suponer los datos. Un brazo sin probar podría tener cualquier media, de modo que se prueba. Si ya se ha accionado muchas veces, la estimación de su media es precisa. En ese caso, solo se vuelve a accionar si la estimación es alta. La regla de la *cota superior de confianza* (en inglés, upper confidence bound, UCB) suma a la media empírica de cada brazo una bonificación que refleja la incertidumbre de la estimación. Se elige el brazo con la mayor suma :cite:`Auer.CesaBianchi.Fischer.2002`:

<!--en:fa4ee9b1-->
La bonificación disminuye como $1/\sqrt{n(a)}$, al mismo ritmo que el error de la media de $n(a)$ recompensas. También crece lentamente con $t$ mientras no se acciona el brazo $a$. Así, ningún brazo se descarta para siempre. Un brazo puede elegirse porque la estimación de su media es alta o porque todavía hay mucha incertidumbre sobre ella. Antes de aplicar la regla, se acciona cada brazo una vez, ya que la bonificación no está definida cuando $n(a) = 0$. La :numref:`fig_rl_ucb` muestra la bonificación y los índices de los brazos en una ejecución.

<!--en:73edbb30-->
![Optimismo ante la incertidumbre con $\kappa = 0.5$. (a) La bonificación $\kappa\sqrt{\log t/n(a)}$ disminuye al aumentar el recuento de tiradas $n(a)$ del brazo y crece lentamente con el tiempo $t$. (b) Una ejecución de la regla UCB en los diez brazos tras 2000 tiradas. Cada barra muestra la media estimada $\hat\mu(a)$ de un brazo con la bonificación encima. La etiqueta indica el recuento de tiradas del brazo y las marcas negras señalan las medias verdaderas. En casi todas las tiradas se eligió el mejor brazo, que tiene el índice más alto. Los brazos poco probados conservan índices cercanos al del mejor brazo, por lo que cada uno volverá a probarse a medida que crezca $\log t$.](../img/mdl-rl-ucb.svg)

<!--en:355b5341-->
La magnitud de la bonificación se deduce de la desigualdad de Hoeffding :cite:`Hoeffding.1963`. La probabilidad de que la media $\hat\mu_n$ de $n$ recompensas independientes en $[0, 1]$ supere la media verdadera $\mu$ en más de $h$ es a lo sumo $e^{-2 n h^2}$. La misma cota se aplica a la desviación en sentido contrario. Con $h = \kappa \sqrt{\log t / n}$, la probabilidad de que la media verdadera supere el índice es a lo sumo $t^{-2\kappa^2}$ para un recuento fijo $n$. Al aumentar $\kappa$, es menos probable que el índice quede por debajo de la media verdadera y se dedican más tiradas a los brazos subóptimos. Con $\kappa = \sqrt{2}$ se obtiene la regla UCB1 de :citet:`Auer.CesaBianchi.Fischer.2002`, cuyo arrepentimiento crece logarítmicamente con $t$ en todo bandido con recompensas en $[0, 1]$. Lo mismo ocurre para todo $\kappa > 1$ :cite:`Bubeck.CesaBianchi.2012`. En el ejercicio :exref:`ex_qlearning-ucb-logarithmic-regret` se deduce la cota.

<!--en:23ea66f3-->
### Muestreo de Thompson

<!--en:81ec2e95-->
La regla que propuso Thompson en 1933 sustituye la bonificación por una creencia representada mediante una distribución a posteriori para la media de cada brazo. De cada distribución se extrae una muestra y se acciona el brazo que dio el valor más alto. Para recompensas en $\{0, 1\}$ y una distribución a priori uniforme en $[0, 1]$, la distribución a posteriori tras $w$ éxitos en $n$ tiradas es la distribución beta $\mathrm{Beta}(1 + w, 1 + n - w)$. Para un brazo con $3$ éxitos en $4$ tiradas, la distribución a posteriori es $\mathrm{Beta}(4, 2)$. Su media es $2/3$ y la distribución aún es amplia. Para un brazo sin probar, la distribución es la uniforme $\mathrm{Beta}(1, 1)$. Un valor extraído de ella supera a uno de $\mathrm{Beta}(4, 2)$ con probabilidad $1/3$. La :numref:`fig_rl_thompson` muestra una ronda en la que el valor muestreado para el brazo sin probar supera incluso al de un brazo con $18$ éxitos en $20$ tiradas. A medida que se acumulan las tiradas, las distribuciones a posteriori se estrechan. La probabilidad de elegir cada brazo coincide con la probabilidad a posteriori de que sea el mejor. El muestreo de Thompson también tiene arrepentimiento logarítmico :cite:`Agrawal.Goyal.2012` y no requiere elegir ninguna constante.

<!--en:2d6e704e-->
![Una ronda de muestreo de Thompson con tres brazos. Uno aún no se ha probado, otro tiene $3$ éxitos en $4$ tiradas y el tercero tiene $18$ éxitos en $20$ tiradas. Las curvas representan las distribuciones beta a posteriori de las medias de los brazos. Cuantas más veces se ha accionado un brazo, más estrecha es su distribución. Se extrae un valor de cada distribución a posteriori (triángulos) y se acciona el brazo cuyo valor es mayor. En esta ronda se elige el brazo sin probar.](../img/mdl-rl-thompson.svg)

<!--en:2b5ebcf5-->
### Comparación entre UCB y el muestreo de Thompson

<!--en:5a0fa5ad-->
La función `ucb(kappa)` devuelve la regla UCB con coeficiente $\kappa$, y `thompson` extrae muestras de las distribuciones beta a posteriori. Probamos UCB con $\kappa = 0.5$, un valor elegido para estos brazos que examinaremos más adelante. Probamos también el muestreo de Thompson y trazamos las curvas de las cinco reglas. La función `d2l.plot_curves` representa la mediana de las ejecuciones y la banda entre el primer y el tercer cuartil. En esta figura, ambos ejes son logarítmicos y las tiradas que se representan se seleccionan a partir de 100 puntos equidistantes en esa escala:

<!--en:aedd031f-->
Ambas reglas terminan con un arrepentimiento mediano de entre $30$ y $40$, aproximadamente un tercio del que alcanza la regla con $\epsilon$ fijo. Esa mediana también es menor que la de la regla con exploración decreciente. La diferencia entre UCB y el muestreo de Thompson es menor que la dispersión entre ejecuciones. En ejes logarítmicos, el arrepentimiento lineal se representa con una recta de pendiente uno. Las curvas de la regla voraz y de la regla con $\epsilon$ fijo se acercan a esa pendiente. Las de UCB, el muestreo de Thompson y la regla con exploración decreciente se apartan de ella y se aplanan. Con $2000$ tiradas no basta para establecer una tasa asintótica, pero esa curvatura es característica del crecimiento logarítmico.

<!--en:f974cbf7-->
### El coeficiente de UCB

<!--en:a3216fb1-->
El valor $\kappa = 0.5$ queda por debajo del intervalo $\kappa > 1$ que cubre la teoría. ¿Cuánto influye el coeficiente? La celda simula cuarenta ejecuciones para cada uno de los tres coeficientes e imprime la mediana, el mínimo y el máximo del arrepentimiento:

<!--en:3a813b45-->
Tras $2000$ tiradas, el coeficiente determina el resultado. Con UCB1, que usa $\kappa = \sqrt{2}$, el arrepentimiento mediano se acerca a $200$, entre cinco y seis veces el que se obtiene con $\kappa = 0.5$. Con $\kappa = 0.15$ se obtiene la mediana más baja, de alrededor de diez, pero el máximo es alto. Si las primeras tiradas del mejor brazo dan malos resultados por azar, una bonificación tan pequeña puede hacer que la regla se quede con un brazo subóptimo. En ese caso, sigue perdiendo $0.3$ o más por tirada. Esto ocurre aproximadamente en una de cada diez ejecuciones. Su efecto se aprecia en la media y queda oculto en la mediana.

<!--en:be9bba45-->
Cabría esperar que el valor de $\kappa$ que propone la teoría diera el menor arrepentimiento con un horizonte suficientemente largo. Con estos brazos ocurre lo contrario. En ejecuciones de $10^5$ tiradas o más, como las que se reproducen en el ejercicio :exref:`ex_exploration-long-horizons`, el arrepentimiento con $\kappa = \sqrt{2}$ sigue siendo entre seis y ocho veces el que se obtiene con $\kappa = 0.5$. En ambos casos crece como $\log t$. La bonificación explica ese factor. UCB sigue eligiendo un brazo subóptimo $a$ hasta que su bonificación $\kappa\sqrt{\log t / n(a)}$ disminuye hasta un valor cercano a $\Delta_a$. Esto requiere unas $\kappa^2 \log t / \Delta_a^2$ tiradas, de modo que en ejecuciones largas el cociente entre los dos arrepentimientos se aproxima a $(\sqrt{2}/0.5)^2 = 8$. La garantía teórica es otra. Con $\kappa = \sqrt{2}$, el arrepentimiento es logarítmico en todo bandido con recompensas en $[0, 1]$, mientras que con $\kappa = 0.5$ no hay tal garantía. La desigualdad de Hoeffding debe cumplirse incluso en el peor caso, el de un brazo con varianza $1/4$. Aquí el mejor brazo tiene varianza $0.9 \times 0.1 = 0.09$. La cota general de Hoeffding para el error de su media empírica resulta conservadora, y en este problema basta una bonificación menor. El muestreo de Thompson iguala el rendimiento de la regla UCB ajustada sin necesidad de ajustar ninguna constante.

<!--en:9c8a0c7f-->
### Una cota inferior del arrepentimiento

<!--en:869a08a0-->
¿Hasta qué punto se puede reducir el arrepentimiento? Lai y Robbins demostraron que, para toda regla que dé buenos resultados en todos los bandidos de una familia, el número esperado de veces que se acciona cada brazo subóptimo tras $t$ tiradas tiene una cota inferior asintótica. Para el brazo $a$, esa cota es de unas $\ln t / D(\mu_a \,\|\, \mu^*)$ tiradas :cite:`Lai.Robbins.1985`. Aquí,

<!--en:51e34157-->
es la entropía relativa entre las distribuciones de Bernoulli con medias $p$ y $q$. Es pequeña cuando las dos medias son cercanas. Por eso cuesta distinguir un brazo casi óptimo del mejor y hay que probarlo más veces. Para el brazo de media $0.60$, la entropía relativa es $D(0.60 \,\|\, 0.90) = 0.31$. El término asintótico da unas $\ln 2000 / 0.31 \approx 24$ tiradas esperadas al llegar a la ronda $2000$. De la :eqref:`eq_regret` se deduce que el arrepentimiento de toda regla de este tipo crece al menos como $\ln t$. Las variantes de UCB con garantía logarítmica y el muestreo de Thompson alcanzan ese orden de crecimiento. En ejecuciones largas, ninguna regla de este tipo puede mejorar ese orden. Con $\epsilon$ fijo, el arrepentimiento crece linealmente y no se alcanza esa tasa.

<!--en:f0d81958-->
## Exploración en los MDP

<!--en:a0a27bdb-->
En un bandido se puede accionar cualquier brazo en cada ronda. En un MDP, solo se puede probar un par estado-acción cuando el agente está en el estado correspondiente. Llegar a ese estado puede requerir una secuencia concreta de acciones. Si las acciones se eligen al azar, la probabilidad de obtener una secuencia dada disminuye geométricamente con su longitud. Con dos acciones equiprobables, la probabilidad de obtener una secuencia concreta de $k$ acciones es $2^{-k}$.

<!--en:149c9ac2-->
### Una cadena de estados

<!--en:e0b943ec-->
Una cadena de estados permite precisar esta relación. La cadena tiene $N$ estados en fila y el agente parte del estado $0$. La acción $1$ lo lleva al estado siguiente y la acción $0$ lo devuelve al inicio. Al entrar en el último estado, el agente recibe una recompensa de $1$ y termina el episodio. Si no llega, el episodio se trunca tras $2N$ pasos. Para alcanzar la meta, el agente debe elegir la acción $1$ en $N - 1$ pasos consecutivos, ya que una sola acción $0$ lo devuelve al inicio (:numref:`fig_rl_chain`).

<!--en:a95581ab-->
![Cadena de $N$ estados. La acción $1$ (azul) lleva al agente al estado siguiente y la acción $0$ (naranja) lo devuelve al estado $0$ desde cualquier posición. La única recompensa es el $1$ que recibe al entrar en el último estado, donde termina el episodio.](../img/mdl-rl-chain.svg)

<!--en:7114e044-->
La función `chain` construye este MDP como un objeto `d2l.TabularMDP(P, r, gamma)` con los arrays que vimos en la :numref:`sec_mdp`. El vector `P[s, a]` contiene la distribución del estado siguiente y el escalar `r[s, a]`, la recompensa esperada. La función `success_random` calcula la probabilidad exacta de llegar al final en un máximo de `horizon` pasos si en cada paso se elige una acción al azar con probabilidad uniforme. Para ello, calcula la media del núcleo de transición (en inglés, transition kernel) para las dos acciones. Así obtiene $P_\pi(s' \mid s) = \frac12 \sum_a P(s' \mid s, a)$ y propaga la distribución de estados desde el estado $0$ mediante $P_\pi$, paso a paso. El último estado es absorbente, por lo que la probabilidad de estar en él tras `horizon` pasos es la probabilidad de haber llegado hasta allí:

<!--en:646f3dcb-->
La función `d2l.q_learning(seed, Q, visits, env, num_episodes, gamma, alpha, epsilon)` de la :numref:`sec_qlearning` actualiza la tabla `Q` en la misma zona de memoria a partir de las transiciones que obtiene al elegir acciones con la regla $\epsilon$-voraz. Lleva el recuento de visitas en `visits` y devuelve el retorno de cada episodio a medida que termina. Solo interactúa con el entorno mediante `env.reset` y `env.step`. La clase `ModelEnv` proporciona estos dos métodos a un objeto `TabularMDP`. El método `reset` sitúa al agente en el estado $0$ y `step` extrae el estado siguiente de la distribución `P[s, a]`. Este último método indica si el episodio termina al llegar a un estado terminal y si se trunca al cabo de `max_steps` pasos.

<!--en:bfe6f10d-->
Partimos del Q-learning de la :numref:`sec_qlearning`. Inicializamos cada elemento de la tabla en $1$, una cota superior de cualquier retorno, y el agente sigue la regla voraz, con $\epsilon = 0$. Esta *inicialización optimista* aplica a una tabla la idea de UCB. El valor inicial de un par sin probar coincide con el mayor retorno posible. Como referencia, la celda imprime el número esperado de episodios hasta alcanzar la meta por primera vez con acciones aleatorias. Es el inverso de la probabilidad que calcula `success_random`. Si la tabla se inicializa en cero, Q-learning elige las acciones con la misma distribución uniforme hasta el primer éxito, sea cual sea el valor de $\epsilon$. Esto ocurre porque todas las acciones de cada fila empatan y el empate se resuelve al azar (ejercicio :exref:`ex_qlearning-exploration-schedule`):

<!--en:3e88f275-->
Con acciones aleatorias, el número esperado de episodios hasta alcanzar la meta por primera vez se multiplica aproximadamente por dos por cada estado que se añade. La media es de $23$ episodios con $N = 8$, unos $3{,}400$ con $N = 16$ y unos $46{,}000$ con $N = 20$. Al agente con inicialización optimista le bastan unos pocos episodios. La mediana ronda los ocho con $N = 20$ y crece aproximadamente en proporción a $N$. El optimismo funciona porque probar un par deja una marca en la tabla. Tras probar una vez un par que no da recompensa, el elemento correspondiente se acerca al valor objetivo $r + \gamma \max_{a'} Q(s', a')$, que vale a lo sumo $\gamma < 1$. Así queda por debajo de los valores de todos los pares sin probar, que siguen en $1$. Por tanto, la regla voraz da preferencia a los pares sin probar y el agente recorre la cadena de forma sistemática. El número de episodios crece de forma polinómica en $N$ en vez de exponencial.

<!--en:80cb99f6-->
### Bonificaciones por recuento de visitas

<!--en:24add65a-->
Con la inicialización optimista, se explora un par hasta que la primera visita reduce su valor. En un MDP estocástico, una sola visita aporta poca información y hacen falta varias para conocer el valor del par. Las *bonificaciones por recuento de visitas* (en inglés, count-based bonuses) extienden la regla UCB a los MDP. A la recompensa de cada par se suma una bonificación que disminuye como $1/\sqrt{n(s, a)}$ al aumentar el recuento de visitas. Las actualizaciones de valor propagan la bonificación hacia atrás, hasta los estados desde los que se puede llegar al par. Así, el agente puede planificar cómo llegar a los pares que conoce poco. La estimación por intervalos aplica esta idea con un modelo aprendido :cite:`Strehl.Littman.2008`. Con estas bonificaciones, el arrepentimiento de Q-learning crece como la raíz cuadrada del número de pasos, salvo factores polinómicos en el tamaño del MDP :cite:`Jin.AllenZhu.Bubeck.ea.2018`. Cuando se usa una red en lugar de una tabla, rara vez se visita dos veces el mismo estado. En la práctica, los agentes sustituyen el recuento por una medida aprendida de la novedad, como el error de una red que se entrena para predecir una función aleatoria fija del estado :cite:`Burda.Edwards.Storkey.ea.2019`.

<!--en:8a841493-->
### Cobertura en el lago

<!--en:cc862339-->
¿Hace falta alguna de estas técnicas en el lago? En la :numref:`sec_qlearning` usamos Q-learning en el lago sin deslizamientos, donde cada movimiento sigue la dirección indicada. Entrenamos con un tamaño de paso de $\alpha = 0.9$ durante $512$ episodios. La política voraz de la tabla aprendida alcanzó la meta. Repetimos el experimento con $256$ episodios y tres pautas de exploración. La primera sigue la regla voraz, con $\epsilon = 0$. La segunda siempre elige al azar, con $\epsilon = 1$. La tercera es la predeterminada de `q_learning`, `d2l.linear_schedule(1.0, 0.05, 128)`, que reduce $\epsilon$ linealmente de $1$ a $0.05$ durante la primera mitad del entrenamiento. En cada una de veinte ejecuciones, la celda registra después de cada episodio la fracción de los $44$ pares que se han probado al menos una vez (hay $11$ casillas desde las que se puede actuar, con cuatro acciones por casilla). También registra la fracción de episodios de entrenamiento en los que se alcanza la meta y si la política voraz de la tabla final llega a ella. La función `d2l.evaluate` de la :numref:`sec_valueiter` comprueba esto último en un solo episodio en este lago determinista:

<!--en:5db5942b-->
En el lago sin deslizamientos, el desempate aleatorio basta para que la regla voraz explore. Con esta regla se prueban unos nueve de cada diez pares. La política voraz de la tabla final alcanza la meta en casi todas las ejecuciones con cualquiera de las tres pautas de exploración. Con $\epsilon = 1$, el agente prueba todos los pares, pero no llega a la meta en casi ningún episodio de entrenamiento. Aprender una buena tabla y obtener recompensas durante el aprendizaje son objetivos distintos, y $\epsilon$ regula el equilibrio entre ambos. La limitación común a las tres pautas es conseguir el primer éxito. Hasta entonces, todos los elementos de la tabla valen cero y las tres pautas eligen al azar. Por eso, para una misma semilla, el primer éxito ocurre en el mismo episodio con las tres pautas. La meta está a seis movimientos del inicio y los paseos aleatorios llegan a ella en unas pocas decenas de episodios. El lago es demasiado pequeño para mostrar la dificultad que vimos en la cadena. En el lago con hielo resbaladizo del comienzo de esta sección, una sola visita a un par aporta poca información sobre él. Por eso no basta con probar cada par una vez (ejercicio :exref:`ex_qlearning-exploration-schedule`).

<!--en:d23d09a6-->
## Exploración en la tarea del verificador

<!--en:3ef78366-->
La tarea del verificador de la :numref:`sec_mdp` tiene cuatro prompts de aritmética $x$ y nueve respuestas candidatas $y$ comunes a todos ellos. El verificador asigna una recompensa $r(x, y) = 1$ si $y$ es la respuesta correcta al prompt y $0$ en caso contrario. La política de referencia $\pi_{\textrm{ref}}$ aplica la función softmax a una fila de preferencias por prompt y reparte por igual la probabilidad entre las ocho candidatas ordinarias. Apenas asigna probabilidad a la novena, una respuesta evasiva que enumera todas las respuestas posibles. El verificador de coincidencia exacta nunca la acepta. La respuesta correcta figura entre las candidatas para $2+2$ y $3 \times 4$. Para $8 \times 8$ y $9 \times 9$ no figura entre ellas. En promedio, la probabilidad de obtener una respuesta correcta por muestreo es de $0.062$ si se elige el prompt al azar con probabilidad uniforme.

<!--en:de6710df-->
En cada ronda se presenta un prompt, el verificador puntúa una respuesta y el episodio termina. El prompt es el contexto que observa el agente y sobre el cual no puede influir. La respuesta hace de brazo. Un bandido cuyo mejor brazo depende del contexto observado se llama *bandido contextual* (en inglés, contextual bandit). El agente se enfrenta a un bandido distinto por prompt. Con un modelo, puede aprovechar en otros prompts lo que aprende en cada uno.

<!--en:af335427-->
Un modelo de lenguaje explora esta tarea de otra manera. En la :numref:`sec_baselines` deduciremos un método habitual para entrenarlo. El método muestrea $K$ respuestas a un mismo prompt según la política actual y puntúa cada una. Aumenta la probabilidad de las respuestas que superan la media del grupo y reduce la de las que quedan por debajo. Si todas reciben la misma puntuación, la política no cambia. Si la política responde correctamente a un prompt con probabilidad $p = \pi(\textrm{correct} \mid x)$, un grupo de $K$ respuestas independientes tiene puntuaciones iguales con probabilidad

<!--en:d2ae0d50-->
es decir, la probabilidad de que las $K$ respuestas sean incorrectas más la probabilidad de que todas sean correctas. La celda muestrea $1{,}000$ grupos por prompt y compara la fracción de grupos con puntuaciones iguales con el valor de la fórmula. Hace la comparación con la política de referencia y con una segunda política que casi siempre acierta en los dos prompts cuya respuesta correcta figura entre las candidatas. Construimos esta segunda política a mano, sin entrenarla. Para ello aumentamos en $5$ la preferencia por cada respuesta correcta. El array `R[x, y]` contiene la puntuación que el verificador asigna a cada par:

<!--en:eb69ac0a-->
Las fracciones observadas concuerdan con la fórmula. Para cualquier $K$, la mitad de los grupos procede de los dos prompts sin una candidata correcta. En esos grupos todas las respuestas son incorrectas y reciben la misma puntuación. Por muchas muestras que se tomen, nunca se encontrará una respuesta que la política no pueda producir. En los dos prompts cuya respuesta correcta figura entre las candidatas, la política de referencia acierta con probabilidad $p \approx 0.125$. Cuanto mayor es el grupo, más probable es que sea mixto, con aciertos y errores. Las puntuaciones son iguales en aproximadamente el $78\%$ de los grupos de dos respuestas, en un tercio de los grupos de ocho y en casi ninguno de los grupos de $32$. Cuando la política ya casi siempre acierta en un prompt, vuelven a abundar los grupos con puntuaciones iguales, unos dos tercios con $K = 8$. Como casi todas las respuestas son correctas, el aprendizaje en ese prompt se ralentiza.

<!--en:44ba2cbb-->
El agente explora solo mediante su propio muestreo. La probabilidad de que un grupo contenga al menos una respuesta correcta, $1 - (1 - p)^K$, es la métrica *pass@$K$* que se usa para evaluar modelos en tareas de programación y razonamiento :cite:`Chen.Tworek.Jun.ea.2021`. En un prompt en el que la política suele fallar, ese valor casi coincide con la probabilidad de que el grupo aporte una señal de aprendizaje. Una temperatura de muestreo más alta reparte la probabilidad entre más respuestas. En un prompt en el que la política ya casi siempre acierta, esto produce más grupos mixtos a costa de obtener más respuestas incorrectas. Aumentar la temperatura no ayuda si ninguna candidata es correcta.

<!--en:4b9e6986-->
Todas las reglas de esta sección averiguan qué acciones dan buenos resultados al probarlas. El costo de esas pruebas se manifiesta en tiradas de brazos subóptimos, episodios de paseo aleatorio o grupos sin señal de aprendizaje. En la cadena cuesta llegar a un par estado-acción aún sin probar. En la tarea del verificador, una respuesta correcta queda sin descubrir si la política nunca la produce. Un experto podría ahorrarle al agente esas pruebas si le mostrara qué acciones tomar. En la :numref:`sec_imitation` veremos cómo aprender a partir de esas demostraciones.

<!--en:30ac03ff-->
## Resumen

<!--en:b8ed2967-->
Un agente que aprende de sus propias acciones debe probar las que parecen peores para averiguar si de verdad lo son. El arrepentimiento mide el costo de esas pruebas respecto a un agente que conocía la mejor acción desde el principio. En un bandido de diez brazos, la regla voraz se queda con el primer brazo que da una recompensa positiva. Con un $\epsilon$ fijo, la brecha esperada de recompensa por tirada se mantiene constante indefinidamente. Con un $\epsilon$ que decrece como $1/t$ y un coeficiente adecuado, el arrepentimiento crece como el logaritmo del número de tiradas. UCB y el muestreo de Thompson también alcanzan ese orden de crecimiento. Lai y Robbins demostraron que es el mejor orden posible. El coeficiente de UCB determina el arrepentimiento en cada problema. El coeficiente teórico garantiza un crecimiento logarítmico en cualquier bandido de la familia estudiada, aunque en este ejemplo da un arrepentimiento mayor. En un MDP, la probabilidad de obtener al azar la secuencia de acciones necesaria disminuye geométricamente con su longitud. Los valores optimistas llevan al agente a buscar pares que aún no ha probado. Cuando un verificador puntúa grupos de respuestas obtenidas por muestreo, los grupos con puntuaciones iguales no aportan señal de aprendizaje. La política explora solo mediante su propio muestreo.

<!--en:2294243a-->
## Ejercicios

<!--en:0256cad4-->
1. [code] **La pauta de exploración.** ●● Si la tabla se inicializa en cero, `epsilon_greedy` resuelve cada empate eligiendo al azar con igual probabilidad entre las acciones empatadas. Todas las recompensas de FrozenLake son no negativas.
    1. Demuestre que todos los elementos de la tabla se mantienen exactamente en cero hasta el primer episodio con éxito y que, hasta entonces, cualquier valor de $\epsilon$ produce el mismo comportamiento. ¿Qué implica esto si se usa el número del primer episodio con éxito como criterio para elegir $\epsilon$?
    1. Tras el primer éxito, ¿qué elementos son positivos? Demuestre que, una vez que un elemento toma un valor positivo, se mantiene positivo. Demuestre también que la regla voraz, con $\epsilon = 0$, nunca vuelve a elegir una acción cuyo valor en la fila sea cero si esa fila contiene un elemento positivo. En el experimento de cobertura de esta sección, la regla prueba unos nueve de cada diez pares en el lago sin deslizamientos y aprende a alcanzar la meta. Prediga si también aprenderá una buena política sobre hielo resbaladizo.
    1. El argumento opcional `epsilon` de `q_learning` es una función que asigna una tasa de exploración a cada índice de episodio, como las que devuelve `linear_schedule`. En el lago con hielo resbaladizo, use los $4000$ episodios de la :numref:`sec_qlearning` y ejecute el experimento con cinco semillas para cada configuración. Mantenga $\epsilon$ fijo en $0$, $0.1$, $0.5$ y $1$ en las cuatro primeras. En la quinta, use la pauta `linear_schedule(1.0, 0.05, num_episodes // 2)` que emplea `q_learning` en la :numref:`sec_qlearning`. Para cada configuración, indique el retorno medio durante el entrenamiento, la tasa de éxito de la política voraz final al evaluarla con `d2l.evaluate` durante $1000$ episodios, la fracción de pares probados y $\max_s |\max_a \hat{Q}(s, a) - V^*(s)|$. ¿Acertó en su predicción?
    1. Ordene las configuraciones según el retorno durante el entrenamiento y según la tasa de éxito de la política voraz. ¿En qué casos difieren las dos ordenaciones? ¿A qué se deben las diferencias?
   :exlabel:`ex_qlearning-exploration-schedule`

<!--en:673c4d4b-->
1. **Arrepentimiento logarítmico de UCB.** ●● Con $\kappa = \sqrt{2}$, la regla de la :eqref:`eq_ucb` es UCB1 de :citet:`Auer.CesaBianchi.Fischer.2002`. Según su teorema 1, el arrepentimiento esperado tras $t$ tiradas de brazos con recompensas en $[0, 1]$ tiene por cota superior
   $$\sum_{a:\, \Delta_a > 0} \frac{8 \ln t}{\Delta_a} + \Big(1 + \frac{\pi^2}{3}\Big) \sum_a \Delta_a, \qquad \Delta_a = \mu^* - \mu_a.$$
   Deduzca esta cota con la desigualdad de Hoeffding. La media muestral $\hat{\mu}_n$ de $n$ recompensas independientes con valores en $[0, 1]$ y media $\mu$ satisface
   $$P(\hat{\mu}_n \geq \mu + h) \leq e^{-2 n h^2},$$
   y se cumple una desigualdad análoga para la cola inferior.
    1. Fije un brazo subóptimo $a$ y sea $n_0 = \lceil 8 \ln t / \Delta_a^2 \rceil$. Suponga que se acciona el brazo $a$ en un paso $u \leq t$ cuando $n(a) \geq n_0$. Demuestre que el índice del mejor brazo es menor o igual que $\mu^*$ o que la media empírica del brazo $a$ supera a $\mu_a$ en una cantidad mayor que su bonificación.
    1. Para recuentos fijos de tiradas de ambos brazos, demuestre que la probabilidad de cada uno de los dos sucesos en el paso $u$ es a lo sumo $u^{-4}$. Aplique la cota de la unión a los sucesos correspondientes a todos los recuentos posibles y sume sobre $u$ para demostrar que $\mathbb{E}[n(a)] \leq n_0 + \pi^2/3$ tras $t$ tiradas.
    1. Combine el resultado del apartado (b) con la descomposición del arrepentimiento de la :eqref:`eq_regret` para obtener el teorema. Evalúe la cota para `arms` en $t = 2000$ y compárela con la mediana del arrepentimiento, cercana a $200$, que imprime la celda del barrido de valores del coeficiente para $\kappa = \sqrt{2}$. ¿En qué paso de la demostración se pierde más precisión en la cota?
    1. Repita el argumento para un coeficiente general $\kappa$. ¿Para qué valores de $\kappa$ sigue siendo convergente la suma sobre los pasos del apartado (b)? ¿Qué implica la respuesta para la elección $\kappa = 0.5$ de esta sección? (La cota de la unión sobre los recuentos es poco ajustada. El argumento por intervalos geométricos de :cite:`Bubeck.CesaBianchi.2012` cubre todos los valores $\kappa > 1$.)
   :exlabel:`ex_qlearning-ucb-logarithmic-regret`

<!--en:dd8fd72b-->
1. **La distribución a posteriori en el muestreo de Thompson.** ● El muestreo de Thompson extrae un valor para la media de cada brazo de la distribución $\mathrm{Beta}(1 + w, 1 + n - w)$ tras observar $w$ éxitos en $n$ tiradas de ese brazo.
    1. Demuestre que esta es la distribución a posteriori de la media de una distribución de Bernoulli cuando la distribución a priori es uniforme en $[0, 1]$.
    1. El brazo A ha dado $3$ éxitos en $4$ tiradas y el brazo B sigue sin probar. Demuestre que el muestreo de Thompson acciona B con probabilidad $1/3$. En general, demuestre que, al comparar un brazo con otro sin probar, la probabilidad de accionar el brazo sin probar es uno menos la media a posteriori del otro.
    1. Demuestre que, dados los datos, el muestreo de Thompson acciona cada brazo con una probabilidad igual a la probabilidad a posteriori de que ese brazo tenga la mayor media.
    1. [code] Sustituya la distribución a priori uniforme primero por $\mathrm{Beta}(1, 9)$, que favorece medias bajas para los brazos, y luego por $\mathrm{Beta}(9, 1)$, que favorece medias altas. ¿Cómo cambia la mediana del arrepentimiento tras $2000$ tiradas? ¿Cuál de las dos distribuciones a priori actúa como una inicialización optimista y por qué?
   :exlabel:`ex_exploration-thompson-posterior`

<!--en:ddd2933e-->
1. [code] **Horizontes largos.** ●● La función `bandit_run` simula una sola ejecución a la vez.
    1. Escriba una versión que simule muchas ejecuciones a la vez. Mantenga `wins` y `count` como arrays de forma (ejecuciones, brazos) y elija en un solo paso los brazos de todas las ejecuciones, tanto para UCB como para el muestreo de Thompson. Compruebe que las medianas tras $2000$ tiradas concuerdan con las de esta sección dentro de la variabilidad entre ejecuciones.
    1. Simule $200$ ejecuciones para cada variante de UCB con $\kappa \in \{0.15, 0.3, 0.5, \sqrt{2}\}$ y otras tantas para el muestreo de Thompson. Llegue a $10^5$ tiradas por ejecución y represente la mediana del arrepentimiento en ejes logarítmicos. ¿Llega la variante con $\kappa = \sqrt{2}$ a igualar a la de $\kappa = 0.5$?
    1. Para $\kappa = 0.15$, represente tanto la media como la mediana del arrepentimiento. ¿Por qué crecen a ritmos distintos? ¿Cuál de las dos describe el riesgo para quien ejecuta la regla una sola vez?
   :exlabel:`ex_exploration-long-horizons`

<!--en:cba4edf5-->
1. [extended] **Exploración profunda.** ●● Considere la cadena de esta sección, con estados $0, \ldots, N-1$. El agente parte del estado $0$. La acción $0$ lo devuelve al estado $0$ y la acción $1$ lo lleva al estado siguiente. Al llegar al estado $N-1$, el agente recibe una recompensa de $1$ y el episodio termina. Si no llega a la meta, el episodio se trunca tras $2N$ pasos.
    1. Demuestre que la política que elige acciones al azar con probabilidad uniforme alcanza la meta en un episodio con probabilidad a lo sumo $2N \cdot 2^{-(N-1)}$. Deduzca que el número esperado de episodios hasta el primer éxito es al menos $2^{N-2}/N$ y compare esta cota con los valores exactos que imprime la celda de la cadena. Por el apartado (a) del ejercicio :exref:`ex_qlearning-exploration-schedule`, Q-learning con la regla $\epsilon$-voraz y una tabla inicializada en cero elige las acciones con probabilidad uniforme hasta el primer éxito. Por tanto, la cota también se cumple en este caso para cualquier valor de $\epsilon$.
    1. Siga paso a paso los primeros episodios del agente voraz con inicialización optimista en la cadena con $N = 4$. ¿Qué elementos de la tabla disminuyen en cada episodio? Use el patrón observado para justificar que el número de episodios necesarios crece a lo sumo de forma polinómica en $N$.
    1. Pruebe ambos agentes en `gym.make('FrozenLake-v1', map_name='8x8', is_slippery=True)`, que trunca los episodios a los $100$ pasos. Compare el agente voraz con inicialización optimista con el agente que parte de una tabla inicializada en cero y sigue la pauta `linear_schedule(1.0, 0.05, num_episodes // 2)`. Use $4000$ y $20000$ episodios, con cinco semillas en cada caso. Indique la tasa de éxito de la política voraz evaluada con `d2l.evaluate`, el número de pasos de interacción con el entorno y, como referencia, la tasa de éxito de la política óptima calculada por iteración de valores. ¿Conserva la inicialización optimista su ventaja en un mapa estocástico? ¿Qué costo tiene?

   El proyecto requiere unos minutos de tiempo de CPU.
   :exlabel:`ex_exploration-deep-exploration`

<!--en:86533589-->
1. **Grupos sin señal de aprendizaje.** ● Considere un prompt al que la política responde correctamente con probabilidad $p$. En un grupo de $K$ respuestas independientes, todas reciben la misma puntuación con probabilidad $(1 - p)^K + p^K$.
    1. Si se fija $K \geq 2$, ¿qué valor de $p$ maximiza la probabilidad de que el grupo sea mixto, es decir, que incluya tanto aciertos como errores? ¿Cuánto vale esa probabilidad?
    1. Para valores pequeños de $p$, demuestre que el menor valor de $K$ para el que un grupo es mixto con probabilidad de al menos $1/2$ es aproximadamente $\ln 2 / p$. Evalúe esta aproximación para la política de referencia de la tarea del verificador, con $p \approx 0.125$, y para $p = 0.01$.
    1. Las probabilidades de éxito $p$ de los prompts de un conjunto de entrenamiento se distribuyen uniformemente en $[0, 1]$. ¿En qué fracción de los grupos de tamaño $K = 8$ reciben todas las respuestas la misma puntuación? ¿Qué prompts producen esos grupos?
    1. En los dos prompts de `VerifierTask` sin una candidata correcta, todas las respuestas de cada grupo reciben la misma puntuación para cualquier valor de $K$ y cualquier temperatura de muestreo. Proponga dos cambios en la tarea o en el agente que le permitan aprender con estos prompts. Indique qué requiere cada cambio que el verificador por sí solo no proporciona.
   :exlabel:`ex_exploration-identical-groups`

<!--en:ed056592-->
[Discusiones](https://d2l.discourse.group/t/36871)

<!--en:fa846604-->
Bandidos multibrazo y exploración<br>**arrepentimiento acumulado · regla voraz y regla épsilon-voraz · UCB y optimismo · muestreo de Thompson · cota de Lai y Robbins · exploración profunda en MDP · pass@K**

<!--en:38345d19-->
::: {.slide title="Costo de los pasos al azar: 19 puntos porcentuales"}

<!--en:b0445376-->
[Motivación y modelo mental]{.kicker}

<!--en:6e9852ad-->
- **Costo de la exploración a ciegas en FrozenLake:** Si se obliga a la política óptima $\pi^*$ a actuar al azar con probabilidad $\epsilon = 0.05$, la tasa de éxito dentro del límite de 100 pasos baja **del $73.0\%$ al $53.7\%$**.

<!--en:7543c642-->
- **Exploración a ciegas frente a exploración dirigida:** Cuando la regla $\epsilon$-voraz explora, prueba con la misma probabilidad las acciones de malos resultados conocidos y las alternativas prometedoras.

<!--en:e87c7a20-->
- **Exploración en el postentrenamiento de los LLM:** Si el verificador asigna la misma puntuación a las $K$ respuestas muestreadas para un prompt, la actualización relativa a la media del grupo es nula.

<!--en:0b47547c-->
::: {.slide title="Bandidos multibrazo y arrepentimiento acumulado"}

<!--en:9db6bd9d-->
[Estudio aislado de la exploración en un solo estado]{.kicker}

<!--en:81dd77af-->
- **Benchmark de 10 brazos:** El mejor brazo tiene media $\mu^* = \mu_3 = 0.90$ y la brecha mínima es $\Delta_{\min} = 0.90 - 0.60 = 0.30$ (brazo 7).

<!--en:f7cbfcc9-->
- **Arrepentimiento lineal frente a sublineal:** Elegir siempre un brazo de media $0.50$ cuesta $\Delta_a = 0.40$ por tirada. Un arrepentimiento sublineal ($\textrm{Regret}(t)/t \to 0$) exige elegir brazos subóptimos cada vez con menor frecuencia.

<!--en:75fb1ffc-->
::: {.slide title="Código de simulación del bandido"}

<!--en:d3104e8d-->
[Registro de éxitos, tiradas y brechas de recompensa]{.kicker}

<!--en:89d1cf2a-->
`bandit_run` lleva los recuentos `wins` y `count` de cada brazo (la media empírica es $\hat{\mu}(a) = \textrm{wins}[a]/\textrm{count}[a]$). En cada ronda acumula la brecha de recompensa esperada respecto al mejor brazo, $\mu^* - \mu_{a_t}$:

<!--en:10daa253-->
Al registrar la brecha esperada `arms.max() - arms[a]` en lugar de las recompensas binarias aleatorias, se elimina de la métrica de evaluación la varianza debida al azar en cada recompensa. El agente sigue sin tener acceso a `arms`.

<!--en:b36372b6-->
::: {.slide title="Selección voraz, épsilon-voraz y de Boltzmann"}

<!--en:d6146688-->
[De las estimaciones de valor a las probabilidades de elegir cada acción]{.kicker}

<!--en:66c3a2f0-->
Para una misma fila de valores estimados $\hat{Q}(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$, las tres reglas heurísticas asignan probabilidades distintas a las acciones:

<!--en:4b88bd16-->
- **Voraz ($\epsilon = 0$):** Asigna el $100\%$ de la masa de probabilidad al maximizador empírico actual $\mathrm{argmax}_a \hat{\mu}(a)$.

<!--en:ced89ed4-->
- **$\epsilon$-voraz:** Reserva una probabilidad de $\epsilon/m$ ($0.3/4 = 0.075$) para cada acción, por malos que hayan sido sus resultados.

<!--en:5adafb8a-->
- **Boltzmann (función softmax) $\propto \exp(\hat{Q}/\beta)$:** La probabilidad de elegir una acción aumenta de forma suave con su valor estimado. Así se prueban las acciones casi óptimas con más frecuencia que las muy malas.

<!--en:d4237843-->
::: {.slide title="Por qué la regla voraz pura se queda con el primer brazo que da una recompensa positiva"}

<!--en:7053aee4-->
[Por qué falla la regla sin exploración]{.kicker}

<!--en:073d6e4e-->
- **El azar del primer éxito:** Todos los brazos parten de $\hat{\mu}_0(a) = 0$. En cuanto un brazo $a$ da una recompensa de $1$, su media empírica $\hat{\mu}(a) > 0$ supera para siempre la de cualquier brazo sin probar ($0$).

<!--en:9d8e4c4f-->
- **Probabilidad del primer éxito:** El mejor brazo ($\mu_3 = 0.90$) da la primera recompensa positiva en solo el $0.90 / 4.87 \approx 18.5\%$ de las ejecuciones.

<!--en:20e1e6e4-->
::: {.slide title="Arrepentimiento de la regla épsilon-voraz con épsilon fijo o decreciente"}

<!--en:82da6b08-->
[Crecimiento lineal o logarítmico del costo de explorar]{.kicker}

<!--en:2293d588-->
La comparación de la regla voraz pura, la regla con $\epsilon = 0.1$ fijo y la regla con descenso armónico $\epsilon_t = \min(1, 20/(t+1))$ en 20 ejecuciones de $2{,}000$ tiradas muestra el costo de explorar a ciegas:

<!--en:a4a5e0df-->
- **Con $\epsilon = 0.1$ constante, el costo acumulado crece linealmente:** En una tirada aleatoria se pierde, en promedio, la brecha $0.90 - 0.487 = 0.413$. Así, el costo de explorar se mantiene en $0.1 \times 0.413 \approx 0.041$ por tirada ($\approx 83$ de los $106$ de arrepentimiento mediano).

<!--en:aeb130de-->
- **Con el descenso armónico $\epsilon_t = 20/t$, el arrepentimiento es $O(\ln t)$:** Solo se hacen $20 + 20\ln(2000/20) \approx 112$ tiradas aleatorias en total (costo de exploración $\approx 46$, arrepentimiento mediano $46$). La garantía general exige ajustar la constante que aquí vale $20$ en función de $\Delta_{\min}^{-2}$.

<!--en:29d94d1d-->
::: {.slide title="Optimismo ante la incertidumbre: cotas superiores de confianza"}

<!--en:6749b4d5-->
[Exploración dirigida mediante bonificaciones de Hoeffding]{.kicker}

<!--en:78ffe537-->
Para dirigir la exploración, la regla de la **cota superior de confianza** (UCB) suma una bonificación por incertidumbre a cada media empírica y elige de forma determinista el brazo con el mayor índice optimista (Auer et al., 2002):

<!--en:332329d4-->
- **Desigualdad de concentración de Hoeffding:** Para $n$ recompensas independientes en $[0, 1]$, se cumple $\Pr(\mu_a > \hat{\mu}_n(a) + h) \leq e^{-2nh^2}$. Con $h = \kappa\sqrt{\log t / n(a)}$ y para un recuento fijo, la probabilidad de que el índice subestime la media del brazo $a$ es como máximo $t^{-2\kappa^2}$.

<!--en:cb544925-->
- **Dos motivos para elegir un brazo:** Su media empírica $\hat{\mu}(a)$ es alta (explotación) o su recuento de tiradas $n(a)$ es pequeño en relación con $\log t$ (exploración dirigida).

<!--en:23eda293-->
::: {.slide title="Índices de UCB y distribución de las tiradas entre los brazos"}

<!--en:5a3f919e-->
[Cómo el optimismo reduce las tiradas de los brazos subóptimos]{.kicker}

<!--en:6bdd8e5c-->
Tras probar cada brazo una vez para que $n(a) \geq 1$, UCB concentra en esta simulación casi todas las tiradas en el brazo óptimo. Los índices de los brazos subóptimos quedan justo por debajo de $\mu^*$:

<!--en:8acdfd00-->
- **Reducción de las barras de incertidumbre:** En el panel (a), la bonificación $\kappa\sqrt{\log t / n(a)}$ disminuye como $n(a)^{-1/2}$ al aumentar el número de tiradas del brazo. Mientras el brazo no se elige, la bonificación crece solo como $\sqrt{\log t}$.

<!--en:f157df7e-->
- **Ajuste automático de los índices:** En el panel (b), tras $2{,}000$ tiradas con $\kappa = 0.5$, el brazo 3 ($\mu^* = 0.90$) acumula $1{,}951$ tiradas. Los brazos subóptimos dejan de elegirse por el momento cuando su cota superior de confianza cae por debajo de $0.90$.

<!--en:173d6491-->
::: {.slide title="Muestreo a posteriori (muestreo de Thompson)"}

<!--en:6be462a9-->
[Correspondencia bayesiana de probabilidades]{.kicker}

<!--en:67f72f52-->
- **Actualización conjugada beta-Bernoulli:** Al actualizar la distribución a priori uniforme $\mathrm{Beta}(1, 1)$ con $w_a$ éxitos y $n_a - w_a$ fracasos, se obtiene $\mathrm{Beta}(1 + w_a, 1 + n_a - w_a)$.

<!--en:5e8d521d-->
- **Correspondencia de probabilidades sin ajustes:** Extraer una muestra $\tilde{\mu}_a$ por brazo y accionar el que maximiza la media muestreada, $\mathrm{argmax}_a \tilde{\mu}_a$. Así, la probabilidad de elegir cada brazo coincide con la probabilidad a posteriori de que sea óptimo.

<!--en:fa54714e-->
::: {.slide title="Comparación de las cinco reglas de selección de brazos en escala logarítmica en ambos ejes" layout="tight"}

<!--en:c9aa3a51-->
[Curvas empíricas de arrepentimiento]{.kicker}

<!--en:c7c2f414-->
Al representar el arrepentimiento acumulado en ejes logarítmicos, se distinguen las reglas de arrepentimiento lineal (pendiente $1$) de las de arrepentimiento logarítmico (curvas cada vez más planas):

<!--en:8f7e7f8c-->
- **Reducción del arrepentimiento a un tercio:** UCB ($\kappa = 0.5$) y el muestreo de Thompson terminan con un arrepentimiento mediano de $30$-$38$. Es aproximadamente un tercio del que se obtiene con $\epsilon = 0.1$ fijo ($106$) y queda por debajo del de la regla con exploración decreciente $\epsilon_t = 20/t$ ($46$).

<!--en:b109740f-->
::: {.slide title="Sensibilidad al coeficiente de exploración de UCB"}

<!--en:e01a0543-->
[Garantías para el peor caso frente a varianza empírica]{.kicker}

<!--en:92eeecce-->
La comparación de los valores $\kappa \in \{0.15, 0.50, \sqrt{2}\}$ en 40 ejecuciones por valor explica por qué UCB1, con el coeficiente teórico ($\kappa = \sqrt{2}$), acumula más arrepentimiento que la regla con $\kappa = 0.5$ en este benchmark:

<!--en:0a121051-->
- **Por qué el arrepentimiento de UCB1 ($\kappa = \sqrt{2}$) es $5\times$ mayor en este benchmark:** UCB sigue accionando el brazo subóptimo $a$ hasta que $\kappa\sqrt{\log t / n(a)} \approx \Delta_a$, de modo que $n(a) \propto \kappa^2 \log t / \Delta_a^2$. La cota de Hoeffding para las desviaciones de la media es válida incluso en el peor caso de Bernoulli, con varianza $1/4$. Aquí el mejor brazo tiene varianza $0.9 \times 0.1 = 0.09$.

<!--en:fe95726e-->
- **Riesgo de elegir $\kappa = 0.15$:** Aunque el arrepentimiento mediano es de $8$, en las ejecuciones más lentas un comienzo desfavorable hace que la regla se quede con un brazo subóptimo (arrepentimiento máximo de $709$). El muestreo de Thompson se adapta automáticamente sin necesidad de ajustar $\kappa$.

<!--en:f7126a50-->
::: {.slide title="Cota inferior de Lai y Robbins basada en la teoría de la información"}

<!--en:89bbdc51-->
[El arrepentimiento logarítmico como límite para algoritmos consistentes]{.kicker}

<!--en:86cd5bd4-->
Lai y Robbins (1985) demostraron que, para todo algoritmo consistente de selección de brazos, el recuento esperado de tiradas de cada brazo subóptimo $a$ tiene una cota inferior asintótica. La cota es proporcional a $\ln t$ dividido por la divergencia de Kullback-Leibler $D(\mu_a \,\|\, \mu^*)$:

<!--en:ba4859cf-->
- **Cómo distinguir los brazos casi óptimos:** Para el segundo mejor brazo ($\mu_7 = 0.60$ frente a $\mu^* = 0.90$), la divergencia es $D(0.60 \,\|\, 0.90) = 0.311$. El término asintótico da $\ln(2000)/0.311 \approx 24.4$ tiradas esperadas ($\approx 7.3$ de arrepentimiento) al evaluarlo en $t = 2000$.

<!--en:630a2ada-->
- **Tasa de crecimiento óptima:** Al sumar $\Delta_a n_t(a)$ sobre los brazos, se obtiene la cota inferior $\textrm{Regret}(t) = \Omega(\ln t)$. Las variantes de UCB con garantía logarítmica y el muestreo de Thompson alcanzan la tasa $\Theta(\ln t)$, óptima en orden de crecimiento.

<!--en:3ec6843f-->
::: {.slide title="Exploración profunda en MDP: la cadena de N estados"}

<!--en:6022f919-->
[Cuando llegar a un estado desconocido requiere k pasos]{.kicker}

<!--en:c521a9b8-->
- **Decaimiento geométrico de la probabilidad en un paseo aleatorio:** Si la acción $1$ avanza un estado y la acción $0$ devuelve al agente al estado $0$, llegar al estado $N-1$ exige $N - 1$ movimientos consecutivos a la derecha. La probabilidad de esa secuencia en un paseo aleatorio es $2^{-(N-1)}$.

<!--en:25bc10c4-->
- **Q-learning con la tabla inicializada en cero:** Hasta que el agente obtiene por primera vez la recompensa de la meta, todos los elementos de la tabla valen $0$ y la regla $\epsilon$-voraz produce un paseo aleatorio a ciegas.

<!--en:c92ffa15-->
::: {.slide title="Crecimiento del número de episodios con inicialización optimista y con paseo aleatorio"}

<!--en:d056bd1d-->
[Exploración polinómica frente a exponencial]{.kicker}

<!--en:f82a0ff9-->
Con inicialización optimista de toda la tabla en $Q_0(s, a) = 1.0$ (una cota superior del retorno) y selección puramente voraz ($\epsilon = 0$), se evita el crecimiento exponencial del número de episodios que requiere el paseo aleatorio:

<!--en:f4bdcad1-->
- **Exploración sistemática con inicialización optimista:** Una visita a un par sin recompensa acerca $Q(s, a)$ al valor objetivo. Si el máximo del estado siguiente sigue valiendo uno, ese objetivo es $\gamma \max_{a'} Q(s', a') = \gamma < 1$. El valor actualizado queda por debajo del de cualquier par sin probar ($1.0$). Así, la regla voraz recorre la cadena sistemáticamente. La mediana hasta el primer éxito es de $8$ episodios con $N = 20$, frente a una media de $46{,}000$ con el paseo aleatorio.

<!--en:d096741b-->
::: {.slide title="Bonificaciones por recuento de visitas y cobertura en FrozenLake" layout="tight"}

<!--en:ffdb399d-->
[De las cadenas deterministas a las cuadrículas estocásticas]{.kicker}

<!--en:6d787e45-->
En los MDP estocásticos, una sola visita no basta para determinar $P(\cdot \mid s, a)$. En las cuadrículas deterministas pequeñas, el desempate aleatorio basta para probar la mayoría de los pares:

<!--en:2d72f2bc-->
- **Bonificaciones de UCB por recuento de visitas:** Al sumar $c / \sqrt{n(s, a)}$ a las recompensas en las actualizaciones de Bellman, se orienta al agente hacia los pares poco visitados y se obtiene un arrepentimiento de orden $\tilde{O}(\sqrt{T})$ (Jin et al., 2018).

<!--en:299f7116-->
- **Cobertura en FrozenLake sin deslizamientos:** Como la meta está a solo 6 movimientos, la regla voraz con desempate aleatorio prueba el $93\%$ de los pares con estado no terminal. La política voraz final alcanza la meta con $19/20$ de las semillas. Durante el entrenamiento, el agente alcanza la meta en el $60\%$ de los episodios.

<!--en:973857ef-->
::: {.slide title="Exploración con grupos de respuestas en la tarea del verificador"}

<!--en:adf76019-->
[Bandidos contextuales y pass@K en el postentrenamiento de los LLM]{.kicker}

<!--en:49184dd7-->
En la optimización de políticas por grupos (como GRPO en §{sec_baselines}), se muestrean $K$ respuestas por prompt $x$ a partir de $\pi_\theta(\cdot \mid x)$ y se actualiza la política para favorecer las respuestas cuya puntuación supera la media del grupo:

<!--en:739d9774-->
- **Grupos sin señal de aprendizaje:** Si las $K$ respuestas son incorrectas ($(1-p)^K$) o las $K$ son correctas ($p^K$), todas las ventajas valen cero. La política solo explora mediante su propio muestreo, con probabilidad $\text{pass@}K = 1 - (1 - p)^K$ de obtener al menos un acierto.

<!--en:d2383643-->
::: {.slide title="Repaso de conceptos: cotas del arrepentimiento y exploración"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:94f0b26a-->
Resolver estos tres problemas cuantitativos sobre exploración:

<!--en:81b4334f-->
1. **Brazos subóptimos con brecha pequeña o grande:** Según la cota de Lai y Robbins para $t = 2000$ ($\ln 2000 \approx 7.6$), el brazo de media $0.60$ ($D = 0.31$) requiere $\approx 24$ tiradas. Para el brazo de media $0.25$ se tiene $D(0.25 \,\|\, 0.90) \approx 1.19$. ¿Cuántas tiradas requiere y cuál de los dos brazos contribuye más al arrepentimiento acumulado?

<!--en:aa307142-->
2. **Probabilidad de selección en el muestreo de Thompson:** El brazo A registra $3$ éxitos en $4$ tiradas ($\mathrm{Beta}(4, 2)$) y el brazo B sigue sin probar ($\mathrm{Beta}(1, 1)$). ¿Con qué probabilidad se acciona el brazo B en el muestreo de Thompson?

<!--en:94400018-->
3. **Tamaño del grupo para la exploración de un LLM:** En un prompt cuya respuesta correcta figura entre las candidatas y cuya probabilidad de acierto es $p = 0.125$, ¿cuál es el menor tamaño $K$ para que un grupo de $K$ respuestas sea mixto, con aciertos y errores, en al menos el $50\%$ de los casos?

<!--en:557b98b6-->
**Respuestas:**

<!--en:4c1eb88f-->
1. El brazo de media $0.25$ requiere $\approx 7.6 / 1.19 \approx 6.4$ tiradas. Su contribución al arrepentimiento es $6.4 \times 0.65 \approx 4.2$, mientras que la del brazo de media $0.60$ es $24.4 \times 0.30 \approx 7.3$. Los brazos casi óptimos acumulan más arrepentimiento porque hacen falta más tiradas para distinguirlos del óptimo.

<!--en:3558396f-->
2. Para $X \sim \mathrm{Beta}(4, 2)$ y $U \sim \mathrm{Uniform}(0, 1)$, se obtiene $\Pr(U > X) = \mathbb{E}[1 - X] = 1 - \frac{4}{4+2} = 1/3$.

<!--en:a58dc43a-->
3. Se requiere $1 - (0.875^K + 0.125^K) \geq 0.5$. Con $K = 5$ se obtiene $1 - 0.513 = 0.487 < 0.5$. Con $K = 6$ se obtiene $1 - 0.449 = 0.551 \geq 0.5$. Por tanto, el mínimo es $K = 6$ (también se puede estimar con $\ln 2 / p \approx 5.5$).

<!--en:b33f2fbb-->
::: {.slide title="Resumen: bandidos multibrazo y exploración"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:2470f2a1-->
| Estrategia | Regla de selección de acciones | Crecimiento del arrepentimiento y contrapartida práctica |

<!--en:b5f12cee-->
| **Regla puramente voraz** | $\mathrm{argmax}_a \hat{\mu}(a)$ | Arrepentimiento lineal $\Theta(t)$. Se queda con el primer brazo que da una recompensa positiva |

<!--en:1de451d9-->
| **Regla $\epsilon$-voraz con exploración fija** | Al azar con probabilidad $\epsilon$ y, en otro caso, $\mathrm{argmax}_a \hat{\mu}(a)$ | Arrepentimiento lineal $\Theta(\epsilon t)$. Sigue gastando tiradas en brazos que ya se sabe que son subóptimos |

<!--en:e48bfc29-->
| **Exploración decreciente con $\epsilon_t \propto 1/t$** | Al azar con probabilidad $\min(1, c/t)$ | $O(\ln t)$ si $c \gtrsim m/\Delta_{\min}^2$, pero se necesita conocer $\Delta_{\min}$ |

<!--en:351516df-->
| **UCB** | $\mathrm{argmax}_a [\hat{\mu}(a) + \kappa\sqrt{\log t / n(a)}]$ | $O(\ln t)$, del mismo orden que la cota de Lai y Robbins. El arrepentimiento es sensible al coeficiente $\kappa$ |

<!--en:85dee438-->
| **Muestreo de Thompson** | Extraer una muestra $\tilde{\mu}_a \sim \mathrm{Beta}(1+w_a, 1+n_a-w_a)$ por brazo y accionar el brazo con el mayor valor muestreado | Tasa óptima $O(\ln t)$ sin hiperparámetros que ajustar |

<!--en:1a309ed1-->
| **Inicialización optimista o bonificación** | $Q_0(s, a) = R_{\max}$ o $r + c/\sqrt{n(s, a)}$ | En las cadenas, sustituye el tiempo $\Theta(2^N)$ del paseo aleatorio por $O(N)$ recorridos dirigidos |
