<!--en:b69328c5-->
# Aprendizaje a partir de demostraciones

<!--en:6b6b50e3-->
Todos los modelos de la parte Fundamentos aprendieron a partir de ejemplos etiquetados, como una imagen con su clase o una oración con la palabra que le sigue. En la sección anterior vimos cuánto pierde un agente cuando nadie le proporciona etiquetas y tiene que probar acciones que dan malos resultados para descubrir cuáles funcionan bien. A menudo, alguien puede mostrarnos qué hacer. Supongamos que registramos lo que ve y hace un conductor experto. En cada instante guardamos la imagen de la cámara y el ángulo de dirección que elige en respuesta. ¿Podríamos entrenar una política (en inglés, policy) de conducción con estos pares del mismo modo que entrenamos un clasificador con Fashion-MNIST, con la imagen como entrada y el ángulo de dirección como etiqueta?

<!--en:9d6af0a1-->
Dean Pomerleau construyó una red de este tipo en Carnegie Mellon a finales de la década de 1980. Su red ALVINN, con una sola capa oculta, determinaba en qué dirección girar a partir de imágenes de la carretera y condujo una furgoneta por una de esas carreteras :cite:`Pomerleau.1989`. Una versión posterior aprendió a conducir en unos minutos al observar cómo lo hacía una persona :cite:`Pomerleau.1991`. Hoy llamamos *clonación de comportamiento* (en inglés, behavior cloning) a este método. Basta con poder registrar las decisiones de un experto. El método prescinde de un modelo del entorno y de una recompensa, y es la forma más común de aprender de un experto. El ajuste fino (en inglés, fine-tuning) de un modelo de lenguaje con respuestas seleccionadas es un caso de clonación de comportamiento. El texto generado hasta el momento es el estado y el siguiente token es la acción.

<!--en:c92bd798-->
Pomerleau también detectó el punto débil del método. El conductor mantenía la furgoneta en el centro del carril, así que las grabaciones no mostraban el borde de la carretera ni cómo girar para volver al centro. Cuando la furgoneta se desviaba bajo el control de la red, esta recibía imágenes que nunca había visto. Pomerleau tuvo que generar vistas de la carretera desplazadas lateralmente y etiquetarlas con el ángulo de dirección necesario para volver al centro del carril. Evaluamos un clasificador con entradas similares a las que recibió durante el entrenamiento. Las acciones que elige una política, en cambio, determinan qué entradas recibe después. En esta sección medimos el costo de esa diferencia en el lago y mostramos cómo puede crecer con la duración de la tarea. Después cambiamos los datos para que el experto etiquete los estados a los que llega el aprendiz por su cuenta.

<!--en:986d80b0-->
## Clonación de comportamiento

<!--en:6afad21b-->
Una *demostración* es una trayectoria que registramos al observar a un experto. La clonación de comportamiento conserva solo los estados que visitó el experto y las acciones que eligió en ellos. No utiliza recompensas ni un modelo de transición. En el lago, el experto es la política óptima $\pi^*$ que calculamos mediante iteración de valores en la :numref:`sec_valueiter`. Por eso, en esta sección $\pi^*$ designa tanto la política óptima como al experto. Usamos hielo sin deslizamientos, en el que cada orden mueve al agente en la dirección indicada. Así, en cada episodio el experto sigue el mismo camino de seis movimientos desde el inicio hasta la meta. Los estados que visita forman un corredor estrecho que atraviesa el lago, como el centro del carril en las grabaciones de Pomerleau. Como conocemos el modelo del lago, podemos calcular con exactitud cada tasa de éxito y comparar al aprendiz con el experto sin ruido de muestreo.

<!--en:25d83aba-->
### Reducción a un problema de clasificación

<!--en:35a34e73-->
En la siguiente celda representamos el lago sin deslizamientos mediante un `TabularMDP` con los arrays $P$ y $r$ y el factor de descuento $\gamma$ de la :numref:`sec_mdp`. Resolvemos el problema con `d2l.value_iteration`. Para obtener la política del experto, aplicamos el operador de Bellman `mdp.backup` a $V^*$ y elegimos la mejor acción en cada estado. La función `demonstrations` ejecuta la política del experto en el entorno y registra solo los estados que visita y las acciones que toma:

<!--en:9fce0f97-->
Con tres episodios obtenemos 18 pares etiquetados. Son los mismos seis pares repetidos tres veces, porque sobre hielo sin deslizamientos el experto siempre sigue la misma secuencia de acciones: *abajo*, *abajo*, *derecha*, *abajo*, *derecha*, *derecha*. En los estados 0 y 9, tanto *abajo* como *derecha* llevan a la meta por caminos igual de cortos, y el empate se resuelve a favor de *abajo*. El experto nunca visita las casillas de hielo 1, 2, 3, 6 y 10.

<!--en:e0f8a284-->
La clonación de comportamiento trata estos pares como tratamos las imágenes y sus etiquetas en la :numref:`sec_softmax`. El estado es la entrada y la acción del experto es la clase. Ajustamos una distribución condicional $\pi_\theta(a \mid s)$ con parámetros $\theta$. Para ello maximizamos la log-verosimilitud $\sum_i \log \pi_\theta(a_i \mid s_i)$, lo que equivale a minimizar la entropía cruzada. Solo necesitamos una política con parámetros y una forma de actualizarlos mediante pasos de gradiente.

<!--en:87eac8f6-->
### El contenedor de la política

<!--en:800c18c8-->
`Policy` contiene una red `policy` que, dado un estado, asigna una puntuación a cada acción. Así, $\pi_\theta(\cdot \mid s)$ es el resultado de aplicar la función softmax a las puntuaciones en $s$. El contenedor incluye también un optimizador Adam `opt_pi` para los parámetros de la red. Para un lote (en inglés, batch) de estados y las acciones elegidas en ellos, `log_prob` devuelve los valores de $\log \pi_\theta(a \mid s)$. La clonación de comportamiento maximiza la media de esos valores:

<!--en:ecb2886a-->
El constructor `tabular` crea un modelo de regresión softmax. Una tabla de embeddings almacena una preferencia $\theta_{s,a}$ por cada par estado-acción. El entero que representa el estado sirve de índice de fila y la función softmax transforma esa fila en $\pi_\theta(\cdot\mid s)$. Al inicializar la tabla con ceros, obtenemos una política inicial uniforme.

<!--en:56149477-->
El argumento `seed` fija la inicialización aleatoria de las redes que crean este constructor y los que veremos más adelante. `seeded` inicializa el generador de números aleatorios de PyTorch para CPU con `seed` dentro de un bloque `with`. Al salir del bloque, restablece el estado anterior del generador, de modo que la semilla no afecta a ninguna realización aleatoria fuera del constructor.

<!--en:8e8cfc6e-->
La tabla es una instancia de `d2l.Embed` (véase la :numref:`subsec_utils_embed`), una variante de `nnx.Embed` que calcula el gradiente mediante un solo producto de matrices en lugar de sumas atómicas en un acelerador. En una misma fila, las sumas atómicas se efectúan en un orden que puede variar de una ejecución a otra. Esa variación alteraría los bits menos significativos del resultado de un paso. Tras muchos pasos con un tamaño de paso grande, podría afectar a ejecuciones de entrenamiento enteras.

<!--en:a578aee7-->
El entorno intercambia enteros y arrays de NumPy con el modelo, por lo que tres métodos convierten los datos al pasar de uno a otro. `act` muestrea una acción de $\pi_\theta(\cdot \mid s)$ con un generador de NumPy que recibe como argumento. Así, toda la aleatoriedad que llega al entorno tiene una única fuente explícita. El método sigue el protocolo de selección de acciones de `d2l.evaluate`, que vimos en la :numref:`sec_valueiter`. Esa función promedia los retornos de los episodios muestreados. `act_greedy` devuelve la acción más probable y `log_prob_np` devuelve los logaritmos de las probabilidades en un array de NumPy:

<!--en:19c129d1-->
Los tres métodos se ejecutan en `torch.inference_mode` porque no se calcula la derivada de ninguno de sus resultados.

<!--en:599c107e-->
`act` y `act_greedy` ejecutan la red mediante `d2l.forward_np`. Tanto `log_prob_np` como `policy_step`, que veremos más adelante, rellenan cada lote hasta la longitud del grupo correspondiente con `d2l.padded`. Así se reutiliza el código compilado con distintos tamaños de lote. Con `d2l.shared_adam`, los agentes con la misma tasa de aprendizaje comparten un optimizador y, por tanto, el código compilado de las actualizaciones. Estas funciones auxiliares se encuentran en la :numref:`sec_utils`. `log_prob` acepta el argumento opcional `policy` porque `nnx.value_and_grad` calcula las derivadas respecto al módulo que recibe. Durante la actualización, ese mismo módulo se pasa de nuevo como valor de ese argumento. JAX solo calcula gradientes dentro de una transformación de este tipo.

<!--en:c169ca01-->
Cuando la política abarca un conjunto pequeño de estados, `probs` extrae del aprendiz la tabla completa $\pi_\theta(a \mid s)$ en forma de array para los cálculos exactos de este capítulo:

<!--en:68fa13d0-->
### Ajuste del clon

<!--en:6e72879f-->
Para ajustar el clon, aplicamos ascenso de gradiente a $\frac{1}{n}\sum_i w_i \log \pi_\theta(a_i \mid s_i)$ con cada peso $w_i$ igual a uno. `policy_step` ejecuta un paso del optimizador sobre esta función objetivo para un lote de estados, acciones y pesos:

<!--en:480f0f64-->
Los pesos llegan en un array de NumPy, es decir, como datos, y ningún gradiente se propaga hacia ellos. En la clonación de comportamiento, todos valen uno.

<!--en:fd83b020-->
¿Cuánto debe durar el ajuste? Si entrenáramos hasta la convergencia una tabla con una fila por estado, copiaría exactamente las seis acciones de las demostraciones. En hielo sin deslizamientos, el clon seguiría entonces el camino del experto en todos los episodios. En la práctica, los clasificadores cometen errores. Las entradas parecidas entre sí, la capacidad limitada y el ruido en las etiquetas hacen que persista cierto error en la distribución de entrenamiento. Para que el clon tenga un error de este tipo, `clone` llama a `policy_step` con pesos unitarios hasta que la probabilidad de que $\pi_\theta$ elija una acción distinta de la demostrada, promediada sobre los pares, sea como máximo $\varepsilon = 0.2$. El criterio de parada fija $\varepsilon$, de modo que el error de ajuste se mantiene constante en todas las comparaciones de esta sección:

<!--en:4216b5ce-->
Catorce pasos de Adam reducen la tasa de desacuerdo a 0.182. Todos los estados de las demostraciones aparecen con la misma frecuencia y reciben el mismo gradiente salvo por el orden de sus componentes. Por eso, cada una de las seis filas termina con una probabilidad de 0.818 para la acción del experto y de 0.061 para cada una de las otras tres, como muestra la fila del estado 9. El estado 10 nunca aparece en las demostraciones. Su fila no recibe gradiente y mantiene una distribución uniforme, de modo que en ese estado el clon discrepa del experto tres de cada cuatro veces. Repetir los datos no cambia el ajuste. La pérdida media sobre tres copias de los seis pares es igual a la media sobre una sola copia. Por tanto, el clon entrenado con un episodio del experto y el entrenado con cien tienen la misma tabla.

<!--en:94193d26-->
## Cambio de distribución

<!--en:6a40f976-->
### Entrenamiento y despliegue

<!--en:417e3491-->
La garantía de un clasificador se refiere a la distribución de la que proceden sus datos de entrenamiento. En la clonación de comportamiento, el clon se entrena con los estados que visita el experto. Durante el despliegue, visita los estados a los que lo llevan sus propias acciones. Lo desplegamos de dos maneras. Con la regla voraz, elige siempre la acción más probable. Con el muestreo, extrae una acción de $\pi_\theta$ mediante `act`, igual que un modelo de lenguaje muestrea el siguiente token.

<!--en:3fbc8f76-->
Como conocemos el modelo del lago, podemos calcular la distribución de estados de una política sin recurrir al muestreo. Sea $d^\pi_t(s)$ la probabilidad de que el agente que sigue la política $\pi$ esté en el estado $s$ después de $t$ pasos. Al principio, toda la masa de probabilidad se concentra en el estado inicial. En cada paso, la masa se redistribuye según la política y el núcleo de transición:

<!--en:15a42a7f-->
La masa en $s'$ en el paso siguiente es la suma de las contribuciones que llegan desde cada estado según las acciones que elige la política. `visitation` aplica esta recurrencia hasta el límite de 100 pasos del lago. Al llegar a la meta o caer en un agujero, el episodio termina y la masa permanece allí. Por tanto, la masa en la meta después de 100 pasos es la probabilidad de éxito. Para el clon que muestrea sus acciones, contrastamos la probabilidad exacta con una estimación de Monte Carlo obtenida con `d2l.evaluate`:

<!--en:7c9ff1fd-->
Tanto el experto como el clon voraz llegan siempre a la meta. En cada estado de las demostraciones, la acción más probable es la del experto. Por eso, el clon voraz sigue el camino del experto. El clon que muestrea sus acciones llega a la meta en el 66 % de los episodios y cae en un agujero en los demás. La tasa estimada con 1000 episodios muestreados concuerda con ese valor dentro de la variación atribuible al muestreo. En el hielo sin deslizamientos, las decisiones del clon son la única fuente de azar. Por eso, cada paso que lo aparta del camino se debe a una acción equivocada del propio clon.

<!--en:92d1bf5b-->
¿Se debe el fallo al clasificador? En la siguiente celda medimos con qué frecuencia discrepa el clon del experto en tres conjuntos de estados. El primero contiene los estados de los pares de entrenamiento y el segundo, los de 100 episodios nuevos del experto. El tercero contiene los estados que visita el propio clon, cada uno ponderado por su frecuencia de visita. Después entrenamos clones con 1, 10 y 100 episodios del experto:

<!--en:02dfcbe6-->
En episodios nuevos del experto, la tasa de error del clon es la misma que en los pares de entrenamiento, un 18 %. Por tanto, no se observa una brecha de generalización. Las demostraciones cubren la distribución del experto. Obtener más datos del experto en este lago solo añade repeticiones de los seis pares. El clon aprende siempre la misma tabla y alcanza la meta en el 66 % de los episodios. En los estados que visita el propio clon, la tasa de error aumenta al 22 %. En algunas de esas casillas, el clon carece de datos y discrepa del experto con probabilidad $3/4$. Las propias acciones del clon cambian la distribución de los estados en los que se evalúa su política. A esto lo llamamos *cambio de distribución* (en inglés, distribution shift). En una tarea de seis pasos, el cambio es pequeño. En la :numref:`subsec_il_state_divergence` medimos cuánto reduce la tasa de éxito.

<!--en:c28616b4-->
### Falta de cobertura

<!--en:c837160f-->
La falta de cobertura es un problema distinto. En hielo resbaladizo, hasta el experto se desliza, de modo que el conjunto de estados que visita es aleatorio. Si recogemos pocos episodios, puede quedar sin visitar un estado en el que sea decisivo elegir la acción correcta. En la siguiente celda construimos el lago con hielo resbaladizo y calculamos su política óptima. Generamos al azar 200 conjuntos de datos de $n$ episodios del experto para cada valor de $n$ y evaluamos de forma exacta el clon voraz de cada conjunto. En cada estado de las demostraciones, ese clon elige la acción del experto. En los demás estados, la distribución de la fila es uniforme y el empate se resuelve a favor de la acción 0. La celda construye directamente esta tabla sin necesidad de ajustar 600 clones:

<!--en:8f888116-->
Con un solo episodio, aproximadamente uno de cada tres conjuntos de datos produce un clon cuya tasa de éxito es inferior a la mitad de la del experto. Con tres episodios, esto ocurre en uno o dos de cada cien conjuntos y, con diez episodios, en ninguno de los 200. La falta de cobertura desaparece a medida que se acumulan datos del experto. El cambio de distribución persiste porque los errores del clon lo llevan a estados que el experto nunca visita.

<!--en:97eac60b-->
## Error acumulado

<!--en:e48dbf40-->
### Crecimiento cuadrático y lineal del error

<!--en:0d4ab126-->
En el lago sin deslizamientos, el camino del experto consta de seis movimientos. ¿Cómo crece el costo de un error por paso cuando la tarea es más larga? El aprendizaje supervisado acota la probabilidad de equivocarse en una decisión. En una tarea secuencial, un error temprano cambia todos los estados posteriores y puede hacer que se pierdan todas las recompensas restantes. Las demostraciones aportan muestras de estados de las distribuciones del experto $d^{\pi^*}_t$, de modo que la clonación de comportamiento solo controla la tasa de error del clon en esas distribuciones.

<!--en:f6d9ac75-->
**Proposición (error acumulado).** *Consideremos una tarea episódica de $T$ pasos con recompensas en $[0, 1]$ en cada paso. Sea $\hat\pi$ una política que, en cada paso $t$, discrepa del experto con probabilidad a lo sumo $\varepsilon$ cuando el estado se extrae de la distribución del experto $d^{\pi^*}_t$. (i) El retorno esperado del experto supera al de $\hat\pi$ en como máximo $\varepsilon T(T+1)/2 \leq \varepsilon T^2$. Existen tareas en las que la pérdida de retorno es de este orden siempre que $\varepsilon T \leq 1$. (ii) Supongamos ahora que $\hat\pi$ discrepa del experto con probabilidad a lo sumo $\varepsilon$ cuando el estado se extrae de su propia distribución $d^{\hat\pi}_t$. Si tomar una acción equivocada y seguir después la política del experto cuesta como máximo $u$, la pérdida de retorno es como máximo $u \varepsilon T$* :cite:`Ross.Bagnell.2010`.

<!--en:e717e562-->
**Demostración.** (i) Ejecutemos $\hat\pi$ y la política del experto desde el mismo estado inicial y con la misma realización del azar del entorno. Así, las trayectorias coinciden hasta que $\hat\pi$ elige por primera vez una acción que el experto no elegiría. El estado del experto en el paso $t$ sigue la distribución $d^{\pi^*}_t$. El primer desacuerdo puede ocurrir en el paso $t$ solo si $\hat\pi$ discrepa del experto en ese estado, lo que ocurre con probabilidad a lo sumo $\varepsilon$. A partir de entonces, $\hat\pi$ puede perder como máximo las recompensas de los pasos $t, \ldots, T$, que son $T-t+1$ en total. Al sumar sobre $t$, obtenemos una diferencia de retorno de a lo sumo $\sum_{t=1}^{T} \varepsilon (T-t+1) = \varepsilon T(T+1)/2$. (ii) Sea $\pi_k$ la política que sigue a $\hat\pi$ durante los primeros $k$ pasos y al experto a partir de entonces. Así, $\pi_0$ es la política del experto y $\pi_T$ es $\hat\pi$. Dos políticas híbridas consecutivas, $\pi_{k-1}$ y $\pi_k$, solo difieren en la elección de la acción del paso $k$, cuyo estado sigue la distribución $d^{\hat\pi}_k$. La probabilidad de que esa acción difiera de la del experto es a lo sumo $\varepsilon$. Si se sigue después la política del experto, el desacuerdo cuesta a lo sumo $u$. El retorno del experto menos el de $\hat\pi$ es la suma de las $T$ diferencias de retorno entre políticas híbridas consecutivas. Por tanto, esa diferencia total es a lo sumo $u \varepsilon T$. $\blacksquare$

<!--en:56768b55-->
La segunda parte utiliza el argumento de la suma telescópica de :citet:`Kakade.Langford.2002`. Si $\varepsilon$ es la media de las tasas de error por paso a lo largo de los $T$ pasos en vez de su máximo, la suma de la parte (i) sigue siendo como máximo $\varepsilon T^2$. La parte (i) atribuye al primer error toda la pérdida posterior, porque a partir de ese momento la política visita estados donde nada acota su error. En la parte (ii), $\varepsilon$ se mide en los estados que visita la propia política. Esta cota solo es útil cuando $u$ es pequeño, es decir, cuando la tarea permite recuperarse de una sola acción incorrecta. Si basta un error para fracasar, $u$ es tan grande como el horizonte restante y la parte (ii) vuelve a dar una cota de orden $\varepsilon T^2$.

<!--en:330cdd33-->
Como el horizonte del lago es fijo, estudiamos cómo crece la pérdida de retorno con $T$ en una cadena de $T$ pasos. En cada paso, el experto se mueve hacia la derecha y obtiene una unidad de recompensa. Cada uno de los dos imitadores discrepa del experto con probabilidad $\varepsilon$ en cada paso, de forma independiente de un paso a otro. Para el imitador *clonado*, un error tiene consecuencias permanentes. Sale de la cadena y pasa a estados que nunca vio en las demostraciones, donde ya no obtiene ninguna recompensa. Por tanto, obtiene la recompensa del paso $t$ con probabilidad $(1-\varepsilon)^t$. El imitador *que se recupera* vuelve a la cadena al cabo de un paso. Cada error le cuesta exactamente una unidad de recompensa, como en la parte (ii) con $u = 1$. Obtiene la recompensa del paso $t$ con probabilidad $1-\varepsilon$. La celda calcula exactamente la pérdida de retorno para $\varepsilon = 0.01$ y valores de $T$ de hasta 64:

<!--en:fcb2ad1a-->
En la gráfica con ejes logarítmicos, la curva del imitador clonado se mantiene cerca de la referencia cuadrática $\varepsilon T(T+1)/2$. La diferencia es como máximo del 3 % para $T = 10$ y del 10 % para $T = 30$. A medida que aumenta $\varepsilon T$, la curva queda cada vez más por debajo de la referencia, porque el primer error solo puede ocurrir una vez. La probabilidad de que el primer desacuerdo ocurra en el paso $t$ es $\varepsilon(1-\varepsilon)^{t-1}$. A partir del segundo paso, esta probabilidad es menor que el valor $\varepsilon$ que se usa en la cota. La curva nunca supera la referencia, tal como exige la parte (i). El imitador que se recupera pierde exactamente $\varepsilon T$. Para $T = 64$, el imitador clonado pierde unas 17 unidades de recompensa y el que se recupera pierde 0.64, unas 27 veces menos. En el ejercicio :exref:`ex_imitation-chain-closed-form` se deducen las expresiones en forma cerrada de ambas curvas.

<!--en:8c4c625c-->
### Descomposición de la caída en la tasa de éxito del clon

<!--en:4f23af7c-->
Volvamos al lago sin deslizamientos. De los 34 puntos porcentuales que pierde el clon, ¿cuántos se deben al cambio de distribución? El clon puede fallar de dos maneras. Puede caer en un agujero directamente desde el camino del experto si elige una acción incorrecta en uno de los seis estados con los que se entrenó. Ese es el error $\varepsilon$ en la distribución del experto, que solo se elimina con un mejor ajuste. También puede desviarse hacia una casilla para la que no tiene datos y fallar desde allí. Ahí interviene el cambio de distribución. La siguiente celda convierte en absorbentes las casillas no terminales fuera del camino. Así, `visitation` mide con qué frecuencia el clon se desvía. Luego comparamos la tasa de éxito de los episodios en los que el clon permanece en el camino con la de aquellos en los que se desvía. La última línea evalúa a un aprendiz con una tasa de error del 18 % en todas las casillas, igual a la del clon en los estados de las demostraciones:

<!--en:a8d93a85-->
El clon sale del camino en el 17 % de los episodios, siempre por una acción incorrecta que lo lleva del estado 0 a la casilla 1 o del estado 9 o 14 a la casilla 10 (:numref:`fig_rl_compounding_error`). Alcanza la meta en el 72 % de los episodios en que sigue en el camino y en el 39 % de aquellos en que sale de él. Así se descompone la pérdida. De los 34 puntos, 24 corresponden a caídas en agujeros desde el propio camino ($0.828 \times 0.285$) y 10 a fracasos después de salir de él ($0.172 \times 0.606$). Un aprendiz con la tasa de error del clon en todas las casillas alcanzaría la meta el 73.5 % de las veces. Por tanto, etiquetar las casillas que están fuera del camino permite recuperar unos 7.5 de los 34 puntos. Se recuperan menos de 10 porque, incluso en una casilla etiquetada, el clon se equivoca el 18 % de las veces. En este lago, el cambio de distribución explica alrededor de una quinta parte de la pérdida del clon. El resto se debe al propio error del 18 %, tanto dentro como fuera del camino, que ningún cambio en los datos elimina. Cuando el camino es más largo, el clon sale de él con mucha más frecuencia. En el ejercicio :exref:`ex_imitation-dagger-s-budget` se determina cómo afecta esto a las dos partes de la pérdida en el lago de $8 \times 8$.

<!--en:d28756ab-->
![Casillas que visita el clon de esta sección en el lago sin deslizamientos. Las flechas azules indican el camino de seis movimientos del experto. Durante el despliegue, el clon muestrea sus acciones y discrepa del experto con probabilidad $\varepsilon = 0.18$ en los estados que visita el experto. El color de cada casilla indica la probabilidad de que el clon entre en ella al menos una vez dentro del límite de 100 pasos. Un color más oscuro indica una probabilidad mayor. Las flechas discontinuas indican por dónde sale el clon del camino hacia casillas para las que no tiene datos y en las que elige todas las acciones con igual probabilidad. Pasa de la casilla 0 a la 1 o de la 9 o la 14 a la 10. El clon alcanza la meta con probabilidad $0.66$. La mayor parte de la probabilidad restante corresponde a caídas en los agujeros 5 y 12, junto al camino.](../img/mdl-rl-compounding-error.svg)

<!--en:1c571f9c-->
## Recopilación interactiva de datos

<!--en:a81a5e9e-->
### Agregación de conjuntos de datos

<!--en:fa9487b6-->
Añadir más demostraciones no corrige el cambio de distribución porque el experto nunca visita las casillas donde el clon se equivoca. El aprendiz tiene que visitarlas y el experto tiene que etiquetarlas. Eso es lo que hace *DAgger*, abreviatura de agregación de conjuntos de datos (en inglés, dataset aggregation) :cite:`Ross.Gordon.Bagnell.2011`. En cada ronda se ejecuta la política actual del aprendiz. Para cada estado visitado, se pregunta al experto qué acción habría elegido. Los pares estado-acción se añaden al conjunto de datos y se vuelve a ajustar la política del aprendiz (véase la :numref:`fig_rl_dagger_loop`). Se mantienen el modelo, la pérdida, el optimizador y el criterio de parada. Solo cambian los datos.

<!--en:71585537-->
![Una ronda de DAgger. El aprendiz determina qué estados se visitan y el experto proporciona las etiquetas. Al ejecutar la política del aprendiz, el experto indica qué acción elegiría en cada estado visitado. Los pares resultantes se incorporan al conjunto de datos con el que se vuelve a ajustar la política del aprendiz. El conjunto de datos inicial consta de las demostraciones del experto.](../img/mdl-rl-dagger-loop.svg)

<!--en:5d92c5f0-->
`relabel` ejecuta la política del aprendiz con `act` y muestrea las acciones como en el despliegue. Luego etiqueta los estados visitados con las acciones del experto:

<!--en:4d3d38e4-->
`dagger` parte de las tres demostraciones y ejecuta cuatro rondas de diez episodios del aprendiz cada una. Después de cada ronda, vuelve a ajustar la política con `clone` y calcula su tasa de éxito de forma exacta. La función `d2l.run_seeds` de la :numref:`sec_utils` ejecuta el procedimiento con diez semillas y apila los resultados:

<!--en:96c9c87f-->
La ronda 0 corresponde a la clonación de comportamiento, con una tasa de éxito de 0.66. Cada ronda añade unas 65 etiquetas, la mayoría en los seis estados del camino y alguna, de vez en cuando, en una casilla fuera de él. En cuatro rondas como máximo, tras añadir unos cientos de etiquetas, la mediana de la tasa de éxito se sitúa entre 0.70 y 0.735, según las diez semillas elegidas. La mediana alcanza o se acerca a la tasa de éxito de 0.735 de un aprendiz con la misma tasa de error que el clon en todas las casillas. Con cada semilla, el aprendiz de la cuarta ronda supera al clon inicial. La clonación de comportamiento se mantiene en 0.66 con cualquier número de etiquetas del experto. DAgger recupera la parte de la caída en la tasa de éxito que se debía a los estados fuera del camino. La brecha restante respecto al experto se debe al error de ajuste del 18 %, que DAgger no modifica. Al alcanzar la cobertura completa, la tasa de éxito es exactamente 0.735. Adam divide el paso de cada parámetro por la magnitud de sus propios gradientes. El gradiente de cada fila etiquetada es el producto de su recuento de etiquetas por un factor común a todas las filas etiquetadas. Por eso, al terminar el ajuste, cada una de esas filas asigna la misma probabilidad de 0.818 a la acción del experto, con independencia del recuento de etiquetas. Las casillas etiquetadas determinan así la política del aprendiz. En cuanto se etiquetan todas las casillas alcanzables en las que el aprendiz debe actuar, su tasa de éxito es 0.735.

<!--en:21049617-->
La tasa de éxito no tiene por qué aumentar de forma monótona. Con algunas semillas, una ronda la reduce ligeramente, hasta 0.649 en el peor caso. En el ejercicio :exref:`ex_imitation-dagger-guarantee` se determina la causa. La garantía de :citet:`Ross.Gordon.Bagnell.2011` se refiere al mejor de los aprendices obtenidos a lo largo de las rondas o a uno elegido al azar entre ellos. No ofrece una garantía específica para el último. La garantía presupone muchas rondas de recopilación de datos y un aprendiz sin arrepentimiento (en inglés, no-regret learner) que se entrena con el conjunto de datos acumulado. El análisis original supone, además, que durante la recopilación se combinan acciones del experto y del aprendiz. También se necesita un experto disponible para etiquetar cualquier estado al que llegue el aprendiz. Conservar los datos de todas las rondas anteriores evita que la política ajustada dependa solo de sus trayectorias más recientes.

<!--en:eb460ec4-->
### Ajuste fino supervisado como clonación de comportamiento

<!--en:c267efa5-->
El MDP de la :numref:`sec_mdp`, en el que cada acción corresponde a un token, permite interpretar el ajuste fino supervisado (en inglés, supervised fine-tuning) de un modelo de lenguaje como un caso de clonación de comportamiento. El estado es el contexto, formado por el prompt y los tokens escritos hasta el momento. La acción es el siguiente token y la transición lo añade al contexto con probabilidad uno. Las respuestas seleccionadas son las demostraciones del experto. La entropía cruzada del ajuste fino coincide con la log-verosimilitud negativa de la clonación de comportamiento, sumada sobre los tokens de cada respuesta. El horizonte $T$ es la longitud de la respuesta y $u$ es el costo de un token incorrecto si el modelo continúa correctamente a partir de ahí. El costo es bajo si el modelo elige una palabra inusual pero inofensiva. Puede ser alto si equivoca un dígito al principio de un cálculo y todos los pasos posteriores dependen de ese dígito. Durante el despliegue, el modelo muestrea cada token según la distribución condicionada por los tokens que ya generó. A medida que avanza la respuesta, el contexto se aparta del que ofrecen las respuestas seleccionadas.

<!--en:f1db1044-->
Aplicar DAgger a un modelo de lenguaje requiere un experto que etiquete los prefijos generados por el propio modelo. Para cada contexto generado por el estudiante, el experto debe indicar qué token debería venir a continuación. Las personas no pueden etiquetar así millones de prefijos, pero un modelo más grande sí puede hacerlo. En la destilación on-policy se entrena al estudiante con sus propias muestras y se usan como etiquetas las distribuciones del siguiente token que proporciona el modelo maestro :cite:`Agarwal.Vieillard.Zhou.ea.2024`. Así, el maestro actúa como el experto disponible para consultas en DAgger. La clonación de comportamiento también es el método de referencia inicial habitual en el aprendizaje por refuerzo fuera de línea (en inglés, offline reinforcement learning), donde solo se dispone de un conjunto de datos fijo. En la :numref:`sec_offline` comparamos con esa referencia los métodos que aprenden sin interacción con el entorno.

<!--en:8db2ea81-->
A la clonación de comportamiento le basta un clasificador para convertir las decisiones registradas de un experto en una política. DAgger corrige, con solo cambiar los datos, la parte de la pérdida atribuible a los estados que visita el aprendiz y que quedan fuera de las demostraciones. Ambos métodos necesitan demostraciones de un experto. DAgger también requiere que el experto esté disponible para etiquetar cualquier estado que visite el aprendiz. Si no se dispone de un experto, quedan dos posibilidades. Cuando se conocen las reglas del entorno y son diferenciables, podemos usarlas para calcular buenas acciones. En la :numref:`sec_optimal_control` lo hacemos para estados y acciones continuos. Si tampoco conocemos las reglas, aún podemos aplicar la actualización de la clonación si sustituimos el peso $w_i = 1$ por un valor que mida el resultado de la acción. En la :numref:`sec_policygradient` deducimos ese peso a partir de la recompensa.

<!--en:30ac03ff-->
## Resumen

<!--en:8ef07467-->
La clonación de comportamiento ajusta una política $\pi_\theta(a \mid s)$ a los pares estado-acción de un experto mediante regresión softmax con una pérdida de entropía cruzada. El método prescinde de un modelo de transición y de una recompensa. Cada paso de ajuste es un paso de ascenso de gradiente sobre los logaritmos de las probabilidades, con pesos unitarios. El ajuste controla el error en la distribución de estados que visita el experto. Durante el despliegue, en cambio, la política visita los estados a los que la llevan sus propias acciones. Un error por paso de $\varepsilon$ en los estados que visita el experto puede suponer una pérdida de retorno de hasta $\varepsilon T(T+1)/2$ en $T$ pasos. El mismo error en los estados que visita la política desplegada cuesta como máximo $u \varepsilon T$ si un error individual cuesta como máximo $u$. En el lago sin deslizamientos, añadir demostraciones del experto por el mismo camino de seis movimientos no cambia el clon. El cambio de distribución hacia estados que el experto nunca visita explica cerca de una quinta parte de la caída de la tasa de éxito del clon. DAgger etiqueta los estados que visita el aprendiz con las acciones del experto y recupera esa parte de la caída con solo cambiar los datos.

<!--en:2294243a-->
## Ejercicios

<!--en:709f0dd5-->
1. **La cadena en forma cerrada.** En el experimento de la cadena de la :numref:`subsec_il_error_bounds`, un imitador discrepa del experto con probabilidad $\varepsilon$ en cada paso $t = 1, \ldots, T$, independientemente de lo ocurrido en los demás pasos. El imitador clonado obtiene la recompensa del paso $t$ solo si ha coincidido con el experto en todos los pasos hasta $t$ inclusive. El imitador que se recupera obtiene esa recompensa siempre que coincida con el experto en el paso $t$.
    1. Deduzca en forma cerrada la pérdida esperada de retorno $G(T)$ del imitador clonado respecto al experto. Demuestre que el imitador que se recupera pierde $\varepsilon T$. Compare ambas pérdidas con los valores que muestra el código para $\varepsilon = 0.01$ y $T = 64$.
    1. Desarrolle $G(T)$ hasta el segundo orden en $\varepsilon$. Demuestre que el término de primer orden es la cota $\varepsilon T(T+1)/2$ de la proposición y halle el término de segundo orden. ¿Qué indica su signo sobre la posición de la curva del imitador clonado respecto a la de referencia? Para $\varepsilon = 0.01$, ¿hasta qué horizonte difiere el término de primer orden de $G(T)$ en un 10 % como máximo?
    1. ¿Cómo crece $G(T)$ cuando $\varepsilon T \gg 1$? Por tanto, ¿qué condición debe cumplir $\varepsilon T$ para que el régimen sea cuadrático? Calcule el cociente entre las dos pérdidas para $\varepsilon = 0.01$ y $T = 64$, en el extremo derecho del gráfico, y compárelo con el cociente $(T+1)/2$ entre las dos referencias.
   :exlabel:`ex_imitation-chain-closed-form`

<!--en:12ae6aa0-->
1. **El ajuste fino como clonación de comportamiento.** En la :numref:`subsec_il_sft` vimos que el ajuste fino supervisado de un modelo de lenguaje es un caso de clonación de comportamiento. El contexto es el estado, el siguiente token es la acción y las respuestas seleccionadas son las demostraciones.
    1. Según la consigna, la proposición de la :numref:`subsec_il_error_bounds` supone que la tasa de error es la misma, $\varepsilon$, en todos los pasos. Un modelo ajustado puede tener una tasa de error baja y constante a lo largo de las respuestas seleccionadas. En sus propias respuestas, en cambio, la tasa de error puede aumentar con la posición del token. Explique por qué e indique qué parte de la proposición describe al modelo en ese caso.
    1. Aparte de la cantidad de etiquetas necesarias, ¿por qué resulta poco adecuado recurrir a personas para proporcionar las etiquetas de DAgger en un modelo de lenguaje? En la destilación on-policy, el maestro etiqueta cada prefijo del estudiante con la distribución completa del siguiente token en lugar de un único token. Escriba la pérdida resultante y demuestre que se reduce a la pérdida de la clonación de comportamiento cuando el maestro asigna toda la probabilidad a un solo token.

<!--en:8caec13f-->
1. [code] **Demostraciones necesarias para la cobertura.** ● La celda que analiza la cobertura en la :numref:`subsec_il_distribution_shift` construye el modelo `mdp_ice` del lago con hielo resbaladizo y calcula su política óptima `pi_ice`. La probabilidad de que una política determinista `pi` alcance la meta es la masa de probabilidad en la meta tras ejecutar `visitation(mdp_ice, one_hot[pi])`.
    1. Para cada estado no terminal $s$, calcule la probabilidad de éxito de la política que sigue `pi_ice` excepto en $s$, donde toma la acción 0. Considere crítico el estado $s$ si esta desviación reduce la probabilidad de éxito a menos de la mitad de la de `pi_ice`. ¿Qué estados son críticos?
    1. Sea $q_s$ la probabilidad de que el experto visite $s$ en un episodio. Calcule $q_s$ exactamente con el argumento `absorbing` de `visitation`. Para ello, convierta $s$ en un estado absorbente y lea la masa de probabilidad en $s$ al cabo de 100 pasos. ¿En qué estado no terminal se cumple $q_s = 0$? ¿Qué implica esto, sea cual sea la cantidad de datos del experto? ¿Cuál es la probabilidad de que ninguno de los tres episodios de un conjunto de datos incluya una visita al estado 13?
    1. Suponga que las visitas a los distintos estados críticos son independientes. A partir de sus probabilidades $q_s$, prediga la probabilidad de que algún estado crítico quede sin visitar en los $n \in \{1, 3, 10\}$ episodios del experto. Compare la predicción con las tasas que muestra la celda. ¿Es la predicción demasiado alta o demasiado baja? ¿Qué indica esto sobre las visitas a los distintos estados críticos?
   :exlabel:`ex_imitation-demonstrations-coverage`

<!--en:9e1e5755-->
1. [code] **DAgger en un camino más largo.** ● En el lago de $4 \times 4$ sin deslizamientos, el cambio de distribución explica alrededor de una quinta parte de la pérdida del clon. Repita el experimento en el lago de $8 \times 8$ sin deslizamientos, `gym.make('FrozenLake-v1', map_name='8x8', is_slippery=False)`, cuyo camino óptimo requiere 14 movimientos. Vuelva a construir `env`, `mdp`, `pi_star`, `demo_s` y `demo_a` y a ejecutar las celdas de esta sección.
    1. Calcule la probabilidad de éxito del clon que muestrea sus acciones, la probabilidad de que abandone el camino del experto y la probabilidad de éxito de un aprendiz que tenga en cada casilla la misma tasa de error que el clon tiene en el camino. ¿Qué proporción de la pérdida total del clon se produce después de que abandona el camino? ¿Qué proporción de la pérdida total se puede recuperar al etiquetar las casillas fuera del camino? ¿Por qué la primera proporción crece con la longitud del camino mientras que la segunda no aumenta?
    1. Ejecute DAgger con diez semillas y represente la tasa de éxito en función del número de consultas al experto. En el mismo gráfico, represente la tasa de éxito de la clonación de comportamiento con al menos tantas etiquetas del experto como consultas.
    1. Una política tabular necesita como máximo una etiqueta por estado. Cuente los estados distintos que DAgger ha etiquetado hasta el final de cada ronda y estime cuántas consultas necesitaría si solo consultara al experto en estados sin etiqueta.
   :exlabel:`ex_imitation-dagger-s-budget`

<!--en:2a7f3bd8-->
1. **La garantía de DAgger.** ● En el análisis de :citet:`Ross.Gordon.Bagnell.2011`, la política $\pi_i$ que recoge los datos en la iteración $i$ elige en cada paso la acción del experto con probabilidad $\beta_i$ y la del aprendiz actual $\hat\pi_i$ en caso contrario. El siguiente aprendiz $\hat\pi_{i+1}$ minimiza la pérdida en los datos acumulados de las iteraciones $1, \ldots, i$, como ocurre al repetir el ajuste con `clone`. Denote por $d_\pi = \frac{1}{T}\sum_{t=1}^T d^\pi_t$ la distribución media de estados de $\pi$. Sea $c(s, \pi) \in [0, c_{\max}]$ una pérdida de clasificación de $\pi$ en el estado $s$, por ejemplo $\mathbf{1}(\pi(s) \neq \pi^*(s))$. Defina $c_i(\pi) = \mathbb{E}_{s \sim d_{\pi_i}}[c(s, \pi)]$.
    1. Demuestre que $\|d_{\pi_i} - d_{\hat\pi_i}\|_1 \leq 2\min(1, T\beta_i)$.
    1. Sea $\varepsilon_N = \min_\pi \frac{1}{N}\sum_{i=1}^N c_i(\pi)$ la pérdida de la mejor política elegida en retrospectiva. Suponga que el arrepentimiento medio de los aprendices es como máximo $\delta_N$:
       $$\frac{1}{N}\sum_{i=1}^N c_i(\hat\pi_i) - \varepsilon_N \leq \delta_N.$$
       Demuestre que algún aprendiz $\hat\pi_j$ de la secuencia satisface
       $$\mathbb{E}_{s \sim d_{\hat\pi_j}}[c(s, \hat\pi_j)] \leq \varepsilon_N + \delta_N + \frac{2c_{\max}}{N}\sum_{i=1}^N \min(1, T\beta_i).$$
       En la demostración del teorema 4.1 del artículo se deduce esta cota antes de simplificar la última suma.
    1. El bucle de la :numref:`subsec_il_dagger` usa $\beta_1 = 1$ y $\beta_i = 0$ para $i \geq 2$. Particularice la cota para esta secuencia de probabilidades y para la pérdida 0-1. Combine el resultado con la parte (ii) de la proposición de la :numref:`subsec_il_error_bounds`. ¿Cómo debe crecer $N$ con $T$ para que el término que no depende de $\varepsilon_N$ ni de $\delta_N$ se mantenga acotado?
    1. Para algunas semillas de la ejecución cuyos resultados se muestran, el aprendiz de la primera ronda tiene una tasa de éxito inferior a la de la clonación de comportamiento. Demuestre que etiquetar únicamente el estado 1 reduce la tasa de éxito exacta del clon en el lago sin deslizamientos. Explique esta caída a partir de la acción del experto en el estado 1 y de las filas de la tabla del aprendiz correspondientes a los estados 1 y 2, antes y después de añadir la etiqueta. ¿Qué se necesitaría para identificar al mejor aprendiz de una secuencia?
   :exlabel:`ex_imitation-dagger-guarantee`

<!--en:0804f968-->
1. **Recompensas que explican las demostraciones.** ● En esta sección aprendimos a partir de las acciones del experto. El *aprendizaje por refuerzo inverso*, en cambio, infiere una función de recompensa para la cual las demostraciones son óptimas y luego planifica con esa función.
    1. Por el argumento de la suma telescópica de la :numref:`subsec_vi_shaping`, el moldeado de la recompensa mediante un potencial preserva la optimalidad de la política del experto si la recompensa modificada tiene la forma $\tilde r(s, a, s') = r(s, a) + \gamma
       \Phi(s') - \Phi(s)$, con recompensa original $r$ y con $\Phi = 0$ en los estados terminales. Demuestre que la política del experto también es óptima cuando la recompensa es siempre cero. ¿Qué implican estos dos hechos para la posibilidad de recuperar $r$ a partir de las demostraciones?
    1. El aprendizaje por refuerzo inverso de entropía máxima :cite:`Ziebart.Maas.Bagnell.ea.2008` modela las trayectorias de una tarea episódica determinista con un estado inicial fijo mediante la distribución $P_\theta(\tau) \propto \exp\big(\sum_t r_\theta(s_t, a_t)\big)$ sobre las trayectorias factibles. Para ajustar $\theta$, maximiza la verosimilitud de las demostraciones. ¿Por qué descarta este criterio la recompensa nula para un experto que alcanza la meta? Suponga que toda trayectoria factible termina en un estado terminal. ¿Por qué en ese caso el criterio no puede distinguir $r$ de la recompensa modificada mediante un potencial con $\gamma = 1$? ¿Qué paso de su argumento deja de ser válido para las trayectorias que se truncan por un límite de tiempo?

<!--en:98c64ec1-->
[Discusiones](https://d2l.discourse.group/t/36796)

<!--en:2c4e9eab-->
Aprendizaje a partir de demostraciones<br>**clonación de comportamiento · cambio en la distribución de las covariables y cambio de distribución · crecimiento cuadrático del error acumulado · DAgger · ajuste fino supervisado y destilación**

<!--en:61882b83-->
::: {.slide title="Por qué un clon con un 82 % de exactitud solo alcanza la meta en el 66 % de los episodios"}

<!--en:b0445376-->
[Motivación y modelo mental]{.kicker}

<!--en:7466c255-->
- **ALVINN de Pomerleau (1989):** El conductor mantenía el vehículo en el centro del carril. Por eso, las grabaciones de la cámara no incluían ejemplos de cómo volver al centro desde el borde de la carretera.

<!--en:a1707bed-->
- **Benchmark de FrozenLake sin deslizamientos:** Un clon que elige la misma acción que $\pi^*$ con probabilidad $0.818$ en los estados de las demostraciones solo alcanza la meta en el **$66.0\%$** de los episodios, tanto si se entrena con $3$ episodios del experto como con $1{,}000$.

<!--en:047aee1b-->
::: {.slide title="Registro de demostraciones del experto en hielo sin deslizamientos"}

<!--en:d3bf98f8-->
[Reducción a la clasificación supervisada]{.kicker}

<!--en:81a21615-->
Una **demostración** es una trayectoria del experto $(s_0, a_0^*, s_1, a_1^*, \ldots)$. La **clonación de comportamiento** descarta las recompensas y la dinámica y conserva solo los pares $(s_i, a_i^*)$:

<!--en:51722905-->
- **Corredor estrecho en el espacio de estados:** Sobre hielo sin deslizamientos, en cada episodio el experto recorre las mismas 6 casillas $[0, 4, 8, 9, 13, 14]$ antes de alcanzar la meta. La secuencia de acciones es *abajo, abajo, derecha, abajo, derecha, derecha*. Nunca visita las casillas de hielo $1, 2, 3, 6, 10$.

<!--en:76e8cf7b-->
::: {.slide title="Contenedor de la política diferenciable" only="pytorch"}

<!--en:360bda5c-->
[Regresión softmax sobre las preferencias de cada par estado-acción]{.kicker}

<!--en:1a87b3e6-->
`Policy` reúne un modelo neuronal o tabular que asigna puntuaciones y un optimizador Adam. Calcula $\log \pi_\theta(a \mid s)$ mediante `log_softmax`:

<!--en:b9e2573c-->
- **Especialización tabular (`Policy.tabular`):** Usa una tabla de embeddings de $16 \times 4$ e inicializa en cero todas las preferencias $\theta_{s,a}$. Así, $\pi_\theta(a \mid s) = \exp(\theta_{s,a}) / \sum_{a'} \exp(\theta_{s,a'})$ asigna al principio una probabilidad de $1/4$ a cada acción.

<!--en:4794fdbe-->
::: {.slide title="Contenedor de la política diferenciable" only="jax"}

<!--en:360bda5c-2-->
[Regresión softmax sobre las preferencias de cada par estado-acción]{.kicker}

<!--en:1a87b3e6-2-->
`Policy` reúne un modelo neuronal o tabular que asigna puntuaciones y un optimizador Adam. Calcula $\log \pi_\theta(a \mid s)$ mediante `log_softmax`:

<!--en:b9e2573c-2-->
- **Especialización tabular (`Policy.tabular`):** Usa una tabla de embeddings de $16 \times 4$ e inicializa en cero todas las preferencias $\theta_{s,a}$. Así, $\pi_\theta(a \mid s) = \exp(\theta_{s,a}) / \sum_{a'} \exp(\theta_{s,a'})$ asigna al principio una probabilidad de $1/4$ a cada acción.

<!--en:06b636c4-->
::: {.slide title="Paso de ascenso en la log-verosimilitud ponderada"}

<!--en:cbdfc1b3-->
[Operación básica común para optimizar la política]{.kicker}

<!--en:628ece46-->
Tanto la clonación de comportamiento como los métodos de gradiente de política (§{sec_policygradient}–§{sec_deeprl}) usan `policy_step` para dar un paso de ascenso que maximiza la función objetivo $\frac{1}{n}\sum_{i=1}^n w_i \log \pi_\theta(a_i \mid s_i)$:

<!--en:2ef2cb89-->
- **Pesos unitarios para la clonación:** La clonación de comportamiento usa $w_i = 1$ para cada par de las demostraciones y así minimiza la pérdida de entropía cruzada estándar para la clasificación multiclase.

<!--en:d99fd3c9-->
::: {.slide title="Ajuste del clon con un umbral fijo para la tasa de desacuerdo"}

<!--en:75dd128a-->
[Control del error de clasificación en el conjunto de entrenamiento]{.kicker}

<!--en:963d33d3-->
Para reproducir errores propios de los clasificadores reales (capacidad limitada, estados indistinguibles por sus características o ruido en las etiquetas asignadas por personas), `clone` se detiene cuando la tasa media de desacuerdo en el conjunto de entrenamiento es menor o igual que $\varepsilon = 0.20$:

<!--en:77dca41a-->
- **Filas con y sin demostraciones:** Tras catorce pasos de Adam, en cada casilla con demostraciones (como $s = 9$) se obtiene $\pi_{\textrm{bc}}(a^* \mid s) = 0.818$ ($\varepsilon = 0.182$). En la casilla sin demostraciones $s = 10$, el gradiente es cero y la distribución sigue siendo uniforme ($0.250$ por acción). Allí, el clon elige una acción distinta de la de $\pi^*$ en $3/4$ de los casos.

<!--en:28e0cd74-->
::: {.slide title="Propagación exacta de la distribución de estados en cada paso"}

<!--en:ac0cee2b-->
[Evaluación de políticas sin ruido de muestreo]{.kicker}

<!--en:f13559ca-->
- **Probabilidad exacta de éxito en un máximo de 100 pasos:** Si en $P_\pi$ los agujeros terminales y la meta se tratan como estados absorbentes, $d_{100}^\pi(\textrm{goal})$ coincide con la tasa exacta de éxito en un máximo de 100 pasos.

<!--en:427a392f-->
::: {.slide title="Despliegue del clon: selección voraz frente a muestreo de acciones"}

<!--en:31ed7e26-->
[Medición de la tasa de éxito en el despliegue]{.kicker}

<!--en:74721f19-->
Al desplegar el clon ajustado, pasar de elegir la acción más probable ($\mathrm{argmax}_a \pi_{\textrm{bc}}(a \mid s)$) a muestrearla ($a_t \sim \pi_{\textrm{bc}}(\cdot \mid s)$, como hacen los modelos de lenguaje con los tokens) reduce la tasa de éxito en $34$ puntos porcentuales:

<!--en:cf2ae308-->
- **Por qué elegir la acción más probable da un $100\%$ de éxito:** En cada casilla del camino de 6 movimientos, la acción del experto tiene la mayor probabilidad ($0.818 > 0.061$). Por eso, con `argmax` el clon nunca sale del camino.

<!--en:3c8ae140-->
- **Por qué con el muestreo la tasa de éxito baja al $66.0\%$:** Desde el camino del experto, una acción incorrecta ($\varepsilon = 0.182$ por paso) solo es fatal junto a los agujeros 5 y 12. Las demás hacen que el clon choque con una pared, retroceda por el camino o se desvíe hacia las casillas 1 y 10. En esas dos casillas, cada acción tiene probabilidad $1/4$.

<!--en:f3ee12e5-->
::: {.slide title="Diagnóstico del cambio de distribución que provoca la política"}

<!--en:efb18f6b-->
[Por qué más datos del experto no ayudan]{.kicker}

<!--en:6a6e8950-->
La comparación de la tasa de desacuerdo del clon $1 - \pi_{\textrm{bc}}(\pi^*(s) \mid s)$ en tres distribuciones de estados atribuye el aumento del error durante el despliegue al **cambio de distribución**. La tasa de desacuerdo en los episodios nuevos del experto coincide con la de entrenamiento, así que la comparación descarta el sobreajuste a las demostraciones:

<!--en:24ccee18-->
- **Brecha de generalización nula en $d^{\pi^*}$:** El clon se equivoca el $18.2\%$ de las veces en los 18 pares de entrenamiento y el $18.2\%$ en 100 episodios nuevos del experto. Al clonar 1, 10 o 100 episodios del experto se obtiene exactamente la misma tabla, con una tasa de éxito del $66.0\%$.

<!--en:cd800605-->
- **Mayor error en $d^{\pi_{\textrm{bc}}}$:** Al ponderar el error de cada estado por la frecuencia con que el clon lo visita, la tasa de error sube al **$21.6\%$**. Los errores del clon lo llevan a casillas que el experto nunca visitó y donde la tasa de error es del $75\%$.

<!--en:d5c52488-->
::: {.slide title="Cambio de distribución frente a falta de cobertura en las demostraciones"}

<!--en:49105e94-->
[Dos limitaciones distintas de los datos]{.kicker}

<!--en:5a76f01c-->
Sobre hielo *resbaladizo*, el propio experto se desliza hasta casillas distintas de un episodio a otro. Así se puede distinguir la falta de cobertura debida al tamaño finito de la muestra del cambio de distribución:

<!--en:a70a6879-->
- **Menos fallos por falta de cobertura al aumentar $n$:** En hielo resbaladizo, con $1$ episodio del experto, el clon queda por debajo de la mitad de la tasa de éxito del experto en el $32.0\%$ de los conjuntos de datos. Con $3$ episodios, esto ocurre en el $1.5\%$ de los conjuntos. Con $10$ episodios, no se observa ningún fallo según ese criterio ($0.0\%$).

<!--en:6dbbf56d-->
- **El cambio de distribución persiste para todo $n$:** Incluso con infinitos datos del experto ($n \to \infty$), los estados fuera del soporte de su distribución ($d^{\pi^*}(s) = 0$) nunca reciben etiquetas.

<!--en:a36a2b43-->
::: {.slide title="Teorema del error acumulado"}

<!--en:4d30d636-->
[Crecimiento cuadrático o lineal de la pérdida de retorno con el horizonte]{.kicker}

<!--en:a3cd7cc3-->
- **$O(\varepsilon T^2)$ con clonación de comportamiento:** Si el primer error ocurre en el paso $t$, se pueden perder las recompensas de los $T - t + 1$ pasos restantes.

<!--en:4e8282e0-->
- **$O(u\varepsilon T)$ por suma telescópica:** Dos políticas híbridas consecutivas $\pi_{k-1}, \pi_k$ solo difieren en la acción del paso $k$, cuyo estado sigue la distribución $d_k^{\hat{\pi}}$. La pérdida de retorno esperado es como máximo $u\varepsilon$ por paso.

<!--en:cd2d5070-->
::: {.slide title="Crecimiento cuadrático y lineal del error en una cadena de 64 pasos"}

<!--en:5e8f4a2f-->
[Pérdida de retorno en función del horizonte]{.kicker}

<!--en:92fecc07-->
En una cadena de $T$ pasos, el experto recibe $1$ por paso y los imitadores se equivocan con probabilidad $\varepsilon = 0.01$ en cada paso. La pérdida de retorno crece de forma distinta para el imitador clonado y para el que se recupera ($u = 1$):

<!--en:4757eb80-->
- **Imitador clonado:** Obtiene la recompensa del paso $t$ con probabilidad $(1-\varepsilon)^t$ y pierde **$17.03$** unidades de recompensa para $T = 64$. La pérdida se mantiene cerca de la referencia cuadrática $\varepsilon T(T+1)/2 = 20.80$.

<!--en:92243490-->
- **Imitador que se recupera:** Vuelve al camino tras perder la recompensa de 1 paso ($u = 1$). Pierde exactamente $\varepsilon T = \mathbf{0.64}$ unidades de recompensa, una **reducción de aproximadamente $27\times$**.

<!--en:3b9b41e8-->
::: {.slide title="Por dónde se desvía el clon en FrozenLake sin deslizamientos"}

<!--en:c28ab8f7-->
[Mapa de probabilidades de visita a los estados]{.kicker}

<!--en:a036ea11-->
El mapa muestra la probabilidad de que el clon que muestrea sus acciones entre en cada una de las 16 casillas dentro del límite de pasos. Las flechas discontinuas indican dónde sale del camino de 6 movimientos del experto:

<!--en:73de3916-->
- **Tres salidas del camino (flechas discontinuas):** El clon sale del camino azul del experto en el **$17.2\%$** de los episodios. Va a la derecha de la casilla 0 a la 1 o llega a la casilla 10 al moverse a la derecha desde la 9 o hacia arriba desde la 14.

<!--en:0b819fe4-->
- **Desplazamiento al azar en casillas sin etiquetas:** En la casilla 1 o en la 10, el clon elige al azar entre las direcciones con igual probabilidad ($1/4$ por dirección) y a menudo acaba en uno de los agujeros 5, 7 y 11.

<!--en:e68e0353-->
::: {.slide title="Desglose de la caída de 34 puntos porcentuales en la tasa de éxito del clon"}

<!--en:ccc6dce7-->
[Error de ajuste en el camino frente a cambio de distribución fuera del camino]{.kicker}

<!--en:8e9c777e-->
Al convertir en absorbentes las casillas no terminales fuera del camino, se identifican los episodios en los que el clon se desvía. Así se desglosa la caída de $34.0$ puntos porcentuales en la tasa de éxito ($1.000 \to 0.660$) entre los fallos que se originan en el camino y los que ocurren después de salir de él:

<!--en:7f04a97f-->
- **Caídas en agujeros desde el camino ($23.6$ puntos):** En el $82.8\%$ de los episodios, el clon nunca se desvía del camino. De esos episodios, el $71.5\%$ termina en la meta (una fracción $0.828 \times 0.285 = 0.236$ del total termina en los agujeros adyacentes 5 y 12).

<!--en:dbde9acd-->
- **Fallos fuera del camino ($10.4$ puntos):** El clon se desvía en el $17.2\%$ de los episodios. De esos episodios, solo el $39.4\%$ termina en la meta (los fallos representan una fracción $0.172 \times 0.606 = 0.104$ del total). Si el aprendiz dispone de etiquetas fuera del camino y tiene la misma tasa de error del $18.2\%$ en todas las casillas, la probabilidad total de éxito sube **de $0.660$ a $0.735$**.

<!--en:4cf2d70b-->
::: {.slide title="DAgger: agregación de conjuntos de datos"}

<!--en:26b4af2b-->
[Estados que visita el aprendiz y etiquetas que proporciona el experto]{.kicker}

<!--en:f910b1f9-->
- **Reetiquetado interactivo (Ross et al., 2011):** Ejecutar la política actual del aprendiz $\hat{\pi}_k$ y preguntar al experto $\pi^*$ qué acción tomaría en cada estado visitado.

<!--en:be67064f-->
- **Datos acumulados de todas las rondas:** Incorporar los pares reetiquetados al conjunto acumulado $\mathcal{D}_k = \mathcal{D}_{k-1} \cup \mathcal{D}_{\textrm{new}}$ y volver a ajustar $\hat{\pi}_{k+1}$ con los datos de todas las rondas.

<!--en:d985e8e8-->
::: {.slide title="Cuatro rondas de DAgger compensan la caída de la tasa de éxito por los desvíos del camino"}

<!--en:fbcd4abc-->
[Convergencia empírica a la tasa máxima de éxito con cobertura completa]{.kicker}

<!--en:2def91f0-->
Tras 4 rondas de DAgger (10 episodios del aprendiz por ronda para cada una de las 10 semillas), la tasa de éxito pasa de $0.660$ al máximo de $0.735$ con cobertura completa. Así se cierra la brecha debida al cambio de distribución:

<!--en:90efa0ec-->
- **Por qué la tasa de éxito de DAgger alcanza $0.735$ y se estabiliza:** Una vez que el aprendiz visita las casillas 1, 2, 3, 6 y 10 y el experto las etiqueta, la tasa de error en cada estado alcanzable donde se elige una acción es $\varepsilon = 0.182$. La brecha restante ($0.735$ frente a $1.000$) se debe al error por paso del clasificador, $\varepsilon$.

<!--en:a02cd973-->
::: {.slide title="Ajuste fino supervisado y destilación on-policy"}

<!--en:ef2970b1-->
[Aprendizaje por imitación en modelos de lenguaje de gran tamaño]{.kicker}

<!--en:b8f3919f-->
En el MDP de §{sec_mdp}, donde cada acción es un token, las etapas habituales del postentrenamiento de los modelos de lenguaje de gran tamaño se corresponden directamente con la clonación de comportamiento y DAgger:

<!--en:caa2f926-->
| Concepto del aprendizaje por imitación | Equivalente en el postentrenamiento de modelos de lenguaje |

<!--en:450f4710-->
| **Estado $s_t$ y acción $a_t$** | El prompt junto con el prefijo generado $(x, y_{<t})$ y el siguiente token $y_t$, respectivamente |

<!--en:44572b2c-->
| **Clonación de comportamiento con $\mathcal{D}^*$** | **Ajuste fino supervisado (SFT):** Entropía cruzada sobre las respuestas seleccionadas del experto |

<!--en:ec50c1a1-->
| **Cambio de distribución durante el despliegue** | Sesgo de exposición autorregresivo al predecir el siguiente token a partir de los tokens que el propio modelo ha muestreado |

<!--en:59ef564c-->
| **Costo de recuperación $u$ frente al horizonte $T$** | $u$ es pequeño si se elige un sinónimo por razones de estilo, pero $u \approx T - t$ si se comete un error de signo al principio de un cálculo |

<!--en:971925b9-->
| **DAgger con un experto disponible para consultas** | **Destilación on-policy:** El estudiante genera los prefijos $y_{<t} \sim \pi_\theta$ y el maestro etiqueta cada uno con la distribución $\pi^*(\cdot \mid x, y_{<t})$ |

<!--en:2c49e808-->
::: {.slide title="Repaso de conceptos: aprendizaje por imitación y DAgger"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:7a1a4355-->
Preguntas para comprobar lo aprendido sobre el cambio de distribución, el error acumulado y DAgger:

<!--en:2ca377af-->
1. **Aumento del conjunto de datos:** En FrozenLake sin deslizamientos, ¿por qué al ampliar de $3$ a $1{,}000$ episodios del experto el conjunto de datos de la clonación de comportamiento, la tasa de éxito del clon que muestrea sus acciones sigue siendo exactamente $0.660$?

<!--en:5eb90420-->
2. **Cota cuadrática frente a cota lineal:** ¿En qué condiciones de la tarea la cota de la parte (ii) de la proposición sobre el error acumulado ($u\,\varepsilon\,T$) vuelve a ser de orden cuadrático $O(\varepsilon\,T^2)$, incluso si la tasa de error $\varepsilon$ es baja bajo la distribución $d_t^{\hat{\pi}}$?

<!--en:1bf2b8bd-->
3. **Cómo reducir la diferencia restante:** Tras 4 rondas de DAgger en FrozenLake sin deslizamientos, la tasa de éxito del aprendiz se estabiliza en $0.735$. ¿Qué debe cambiar para que la tasa de éxito pase de $0.735$ a un valor más cercano a $1.000$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:6235286f-->
1. En el hielo sin deslizamientos, la dinámica es determinista y el experto sigue el mismo camino de 6 casillas en cada episodio. Ampliar el conjunto a $1{,}000$ episodios solo repite esos 6 pares. Las casillas $1, 2, 3, 6, 10$, fuera del camino, siguen sin etiqueta.

<!--en:4a68f0ae-->
2. Cuando un solo error es fatal o impide la recuperación (p. ej., caer en un agujero), el costo de ese error $u$ puede abarcar todas las recompensas del horizonte restante ($\approx T - t$). Para un error temprano cuyo costo es de ese orden, $u\,\varepsilon\,T = \Theta(\varepsilon\,T^2)$.

<!--en:325b514d-->
3. La tasa de error por paso del clasificador, $\varepsilon$, debe bajar de $0.182$. Entrenar durante más pasos puede reducir el error de ajuste. Elegir siempre la acción más probable también puede reducir el error durante el despliegue. DAgger solo elimina el cambio de distribución. El error de clasificación de partida $\varepsilon$ persiste.

<!--en:0e99ede7-->
::: {.slide title="Resumen: métodos de aprendizaje por imitación"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:0d3fd178-->
| Método o régimen | Distribución de entrenamiento | Brecha respecto al retorno esperado del experto y propiedades principales |

<!--en:c1c97352-->
| **Clonación de comportamiento (BC)** | Estados del experto $s \sim d_t^{\pi^*}$ | $\leq \varepsilon T(T+1)/2 = O(\varepsilon T^2)$. No requiere interacción con el entorno ni recompensa |

<!--en:e889f802-->
| **Despliegue del clon voraz (BC)** | Estados del experto $s \sim d_t^{\pi^*}$ | Éxito en tareas deterministas si $\mathrm{argmax}_a \hat{\pi}(a \mid s) = \pi^*(s)$ en todos los estados del camino del experto en los que se elige una acción |

<!--en:6cf19062-->
| **DAgger** | Estados del aprendiz acumulados en las rondas, $s \sim d_t^{\hat{\pi}_k}$ | $\leq u\,\varepsilon\,T = O(u\varepsilon T)$ en tareas que permiten recuperarse de un error. Requiere un experto disponible para responder a las consultas |

<!--en:a6815f37-->
| **Ajuste fino supervisado (SFT) de modelos de lenguaje** | Prefijos seleccionados de respuestas de personas o de un modelo maestro | Presenta sesgo de exposición en cadenas de razonamiento largas porque los errores alteran el contexto |

<!--en:ce713421-->
| **Destilación on-policy** | Prefijos del estudiante que el maestro vuelve a etiquetar | Implementa DAgger para los LLM con la distribución del siguiente token $\pi^*(\cdot \mid x, y_{<t})$, que se obtiene de los logits del maestro |

<!--en:4da0c222-->
**A continuación (§{sec_optimal_control} Control óptimo y §{sec_policygradient} Gradiente de política):** En ausencia de un experto, se puede diferenciar directamente la dinámica física continua conocida $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ mediante LQR, iLQR y MPC (§{sec_optimal_control}). También se puede optimizar una política parametrizada $\pi_\theta(a \mid s)$ a partir de muestras de recompensas escalares mediante el gradiente de política basado en la función score (§{sec_policygradient}).
