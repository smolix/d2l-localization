<!--en:2f930a8b-->
# Aprendizaje por refuerzo fuera de línea

<!--en:0cc7f509-->
Todos los métodos vistos hasta ahora en este capítulo podían poner a prueba sus decisiones. Cuando Q-learning sobreestimaba una acción, el agente acababa eligiéndola, veía qué ocurría y corregía su tabla; el planificador de la :numref:`sec_model_based` confiaba en su modelo aprendido solo cerca de los estados que sus propios episodios habían visitado, y recopilaba más episodios cuando los necesitaba. Supongamos ahora que no hay más episodios. Un hospital dispone de años de historiales de tratamientos, pero no experimentará con sus pacientes. Una empresa tiene los registros del sistema de recomendación que desplegó el año pasado. Un laboratorio de robótica cuenta con horas de demostraciones teleoperadas. ¿Se puede aprender una política únicamente a partir de un registro fijo como este, y qué tan buena puede llegar a ser?

<!--en:ef2bae7f-->
El registro fue recopilado por alguna *política de comportamiento* (en inglés, behavior policy) $\pi_e$, y el objetivo de Q-learning no depende de quién eligió la acción, por lo que podemos ejecutar Q-learning sobre las transiciones registradas. La dificultad llega después. Para superar a la política de comportamiento, la política aprendida debe preferir acciones que esta tomó pocas veces, y esas son precisamente las acciones cuyos valores descansan sobre menos muestras. El máximo en el objetivo elige las estimaciones más altas, que suelen ser las más afortunadas, y ningún ensayo nuevo las pondrá jamás a prueba. El remedio, llamado *pesimismo*, desconfía de una estimación en proporción a lo escasos que sean los datos en los que se apoya. Es la imagen especular del optimismo que impulsaba la exploración en la :numref:`sec_exploration`.

<!--en:63bd9e2f-->
Trabajamos en el lago resbaladizo de la :numref:`sec_valueiter`, donde se conoce el óptimo exacto, de modo que cada valor que predice una tabla aprendida se puede comprobar frente al valor verdadero. Primero nos preguntamos qué reglas de actualización pueden utilizar los datos de otra política. Después aprendemos a partir de dos registros fijos, medimos hasta qué punto las predicciones superan lo que cualquier política puede obtener y vemos qué corrige el pesimismo y cuándo resulta innecesario.

<!--en:f42c105a-->
## Aprendizaje a partir de un registro fijo

<!--en:b3c53532-->
### Objetivos que pueden usar los datos de otra política

<!--en:3954d209-->
Las reglas de actualización de los dos últimos capítulos se dividen en dos familias. Un gradiente de política es una esperanza sobre las trayectorias propias de la política actual, de modo que las muestras de otra política estiman una cantidad distinta. Por tanto, REINFORCE y los métodos actor-crítico son *on-policy*, y PPO extiende un lote a unas pocas épocas solo porque corrige la probabilidad de cada acción mediante un cociente. El objetivo de Q-learning $r + \gamma \max_{a'} \hat{Q}(s', a')$ depende de cómo respondió el entorno a $(s, a)$, pero no de la política que eligió $a$. Una transición recopilada por una política anterior, por otro agente o en un registro fijo es, por consiguiente, una muestra válida de la misma actualización de Bellman, y Q-learning es *off-policy*. La :numref:`fig_rl_data_rules` muestra juntas las tres formas de utilizar los datos.

<!--en:b5a22b83-->
![Tres regímenes de datos. (a) On-policy: cada lote proviene de la política actual y queda obsoleto tras la actualización; los cocientes de PPO permiten reutilizarlo durante unas pocas épocas. (b) Off-policy: un búfer conserva transiciones anteriores, porque el objetivo de Bellman no depende de la política que las recopiló. (c) Fuera de línea: un conjunto de datos fijo se recorre repetidamente, y ninguna transición nueva pone a prueba las acciones que elige la política desplegada.](../img/mdl-rl-data-rules.svg)

<!--en:ddf5883c-->
SARSA, el pariente on-policy de Q-learning de la :numref:`sec_qlearning`, aplica bootstrap sobre la acción $a'$ que la política de comportamiento tomó realmente en $s'$ en lugar de la mejor acción. Recordamos su error de diferencia temporal de la :numref:`sec_qlearning`:

<!--en:8ac89a88-->
Promediado sobre $a' \sim \pi_e(\cdot \mid s')$, este objetivo es la actualización de esperanza de Bellman de $\pi_e$, por lo que SARSA aprende $Q^{\pi_e}$, los valores de la política que recopiló los datos. Un registro ajeno solo enseña a SARSA cómo actúa quien lo recopiló. Q-learning aprende $Q^*$ a partir de cualquier registro, y el ejercicio :exref:`ex_qlearning-cliff-walking` de la :numref:`sec_qlearning` compara ambos métodos en el acantilado.

<!--en:06b062ee-->
Ser off-policy no significa que sirva cualquier conjunto de datos. Un elemento de la tabla de Q-learning solo es tan bueno como las transiciones que lo respaldan, de modo que los pares que elige la política voraz, en cada estado que alcanza, deben haberse probado, y con la frecuencia suficiente para poder estimarlos. Este requisito se denomina *condición de cobertura* (en inglés, coverage condition). En línea, un agente remedia una cobertura deficiente acudiendo allí donde sus estimaciones son inciertas. En el *aprendizaje por refuerzo fuera de línea* (en inglés, offline reinforcement learning), el agente recibe un conjunto de datos fijo y nada más :cite:`Levine.Kumar.Tucker.ea.2020`, así que la cobertura del registro es todo lo que tiene.

<!--en:382edc4e-->
### Dos registros del lago resbaladizo

<!--en:cb0e9a43-->
El lago resbaladizo tiene 16 casillas y 4 acciones. Once casillas no son ni un agujero ni la meta, de modo que el agente puede actuar en 44 pares estado-acción, y cada movimiento se desliza hacia un lado dos de cada tres veces. Quien realiza el experimento conoce la tabla de transiciones del lago y la carga en un `d2l.TabularMDP`, los arrays $P(s' \mid s, a)$ y $r(s, a)$ de la :numref:`sec_mdp`; los algoritmos que entrenamos a continuación nunca la ven. Generamos 40 registros de cada tipo:

<!--en:0ebe2ebe-->
La iteración de valores de la :numref:`sec_valueiter` sobre el modelo verdadero proporciona la referencia: ninguna política puede obtener más de $V^*(s_0)$ desde la casilla inicial. `greedy` convierte una tabla de valores de acción en su política voraz, escrita como una tabla de probabilidades de acción, y reparte los empates a partes iguales, como hace `d2l.epsilon_greedy`; una regla que asignara siempre el empate a la primera acción caminaría hacia la izquierda desde toda fila de ceros. `mdp.policy_value` evalúa una tabla así de forma exacta resolviendo las ecuaciones lineales de Bellman $V^\pi = (I - \gamma P_\pi)^{-1} r_\pi$ de la :numref:`sec_valueiter`. Cada valor que se indica más adelante como lo que una política *obtiene* se calcula de este modo, sin simulaciones.

<!--en:4dbcc763-->
El primer tipo de registro proviene de un agente sin competencia alguna: 500 episodios de acciones uniformemente aleatorias. Prueba todas las acciones en todas partes, pero rara vez alcanza la meta. El segundo proviene de un operador competente aunque imperfecto: 100 episodios de acciones $\epsilon$-voraces sobre $Q^*$ con $\epsilon = 0.2$, de modo que el operador elige la mejor acción con probabilidad $0.8 + 0.2/4 = 0.85$ y una aleatoria en el resto de los casos. Lo llamamos el registro *estrecho*, porque concentra sus muestras en las elecciones del operador. `make_log` recopila un registro con `d2l.rollout`, que ejecuta una política durante episodios completos y devuelve las transiciones como un `d2l.Batch` con los campos `obs`, `act`, `rew`, `next_obs` y `term`; la semilla fija el registro. `count` calcula el recuento $n(s, a)$ de cuántas veces el registro probó cada par. Cada elemento de `logs` incluye también la tabla de probabilidades de acción de la política de comportamiento, para que podamos evaluarla directamente:

<!--en:42c3e24e-->
El agente aleatorio obtiene $0.008$ desde la casilla inicial, aproximadamente una vigésima parte del óptimo $0.180$, pero sus 500 episodios prueban todos los pares activos, unas cuarenta veces por par típico. El operador obtiene $0.087$, cerca de la mitad del óptimo, con un registro de la mitad de longitud. Acumula sus muestras en sus propias elecciones, deja dos pares sin probar y asigna a un par típico solo ocho muestras. La cobertura y la competencia tiran en direcciones opuestas, y ambos registros se sitúan en los dos extremos.

<!--en:a1df4a35-->
### El cambio de distribución frente al óptimo exacto

<!--en:30505c11-->
Q-learning se ejecuta sobre un registro igual que sobre un entorno. `offline_q_sweeps` baraja las transiciones registradas, aplica la actualización de la :numref:`sec_qlearning` con el tamaño de paso decreciente $1/(1 + 0.1\, n)$ de `d2l.q_learning`, donde $n$ cuenta las actualizaciones del par hasta ese momento, y repite el proceso durante 200 pasadas:

<!--en:1de5e643-->
Cada pasada vuelve a recorrer las mismas transiciones, por lo que la tabla se estabiliza en un punto fijo que depende únicamente del registro. Si resumimos el registro en un modelo estimado mediante recuentos, $\hat{P}(s' \mid s, a)$ es la fracción de intentos de $(s, a)$ que desembocaron en $s'$, y $\hat{r}(s, a)$ su recompensa media. El punto fijo es la tabla de valores de acción óptimos de este *MDP empírico*, la tabla equivalente de certeza de la :numref:`sec_qlearning`. `offline_q` la calcula directamente mediante iteración de valores sobre el modelo obtenido por recuento. Su argumento `kappa` es una penalización por par que se resta dentro de cada actualización y permanece en cero hasta que abordemos el pesimismo más adelante. Un par no probado tiene una fila de ceros, de modo que no conduce a ninguna parte y no vale nada. El recorte en cero (el menor valor que puede tener cualquier política en este lago, ya que las recompensas nunca son negativas) impide que la penalización lleve los valores por debajo de ese mínimo. Con un valor positivo de `kappa`, la función aplica también una penalización infinita a todo par no probado, pero el recorte lo devuelve al mismo mínimo de cero, de modo que el pesimismo deja los pares no probados donde ya los situaba la tabla ingenua:

<!--en:f948b945-->
¿Coinciden el bucle y la solución directa? Ejecutamos ambos en el primer registro uniforme:

<!--en:2942d193-->
Ambas tablas difieren en menos de una centésima en cada elemento y sus políticas voraces obtienen lo mismo. El bucle tarda segundos por registro y la solución directa milisegundos, por lo que los experimentos siguientes llaman a `offline_q`. El ejercicio :exref:`ex_offline-rl-dataset-size` analiza cómo se reduce el error restante de la tabla al aumentar el tamaño del registro.

<!--en:e7c62b4e-->
El segundo método es la clonación de comportamiento (en inglés, behavior cloning) de la :numref:`sec_imitation`, que ajusta la política que recopiló el registro. En una tabla, el entrenamiento con entropía cruzada recupera las frecuencias de acción del registro en cada estado, por lo que `clone_policy` las cuenta y actúa de forma uniforme en cualquier estado que el registro nunca visitó. El clon predice lo que obtuvo el registro, es decir, la media del retorno descontado de sus episodios:

<!--en:26db761b-->
En cada uno de los 40 registros de cada tipo ajustamos la tabla ingenua (la que no tiene penalización) y el clon, y registramos lo que cada uno predice en la casilla inicial y lo que obtiene allí su política. `fit_and_score` hace esto para la tabla, con cualquier penalización `kappa`, y el método `episode_returns` de `Batch` devuelve el retorno descontado de cada episodio registrado, que constituye la predicción del clon:

<!--en:1cdc9338-->
`summary` imprime las medianas sobre los 40 registros, así como en cuántos registros la predicción supera el óptimo y el valor exacto de la propia política; `tally` cuenta en cuántos registros la política de un método obtiene más, menos o lo mismo que la de otro:

<!--en:d495e091-->
En los registros uniformes, la tabla ingenua predice más de lo que su propia política obtiene en 36 de 40 registros, y más de lo que cualquier política puede obtener en 28; la predicción mediana es de unos $0.20$, por encima del óptimo $0.18$. En los registros estrechos la brecha es mayor: la predicción supera $V^*$ en 39 de 40 registros, con una mediana de $0.25$, mientras que las políticas obtienen solo alrededor de $0.1$. Comparar lo que un método predice con lo que su política obtiene es el diagnóstico estándar del aprendizaje por refuerzo fuera de línea, y con redes profundas la brecha puede ser mucho mayor :cite:`Fujimoto.Meger.Precup.2019`.

<!--en:193df6b7-->
¿De dónde proceden las predicciones infladas? Tomamos el primer registro estrecho, representamos cada par activo probado según su soporte $n(s, a)$ frente al error $\hat{Q}(s, a) - Q^*(s, a)$ de la tabla ingenua y marcamos el par que elige la política voraz en cada casilla (cuando dos acciones empatan, `argmax` marca la primera, mientras que `greedy` reparte el empate; los empates entre las elecciones son poco frecuentes en estos registros):

<!--en:5b305700-->
Todos los pares con más de veinte muestras yerran al alza, en aproximadamente $0.05$ a $0.15$. Sus propias transiciones están bien estimadas, pero sus objetivos aplican bootstrap a partir de los valores de casillas posteriores, y estos arrastran los errores de las casillas que les siguen, sesgados al alza por el máximo de cada actualización. Por debajo de unas diez muestras, los errores se dispersan en ambas direcciones, de $-0.15$ a $+0.26$, y las elecciones con poco soporte de la política voraz incluyen los dos mayores errores de la gráfica: dos elecciones descansan en dos muestras y una en cinco, y dos de ellas están sobreestimadas en $0.26$ y $0.20$, más que el propio óptimo. Un solo registro podría ser casualidad, así que agrupamos las elecciones de los 40 registros estrechos y comparamos las que se apoyan en entre una y cinco muestras con todos los pares que tienen tan poco soporte:

<!--en:6587a646-->
Aproximadamente una cuarta parte de las elecciones de la política voraz descansan en cinco o menos muestras, y estas elecciones están sobreestimadas en alrededor de $0.2$, de dos a tres veces el error típico de los pares con tan poco soporte. El máximo no elige al azar entre los pares con poco soporte: elige aquellos cuyos errores resultan ser positivos —el sesgo de maximización de la :numref:`subsec_dqn-max-bias`—, y la siguiente actualización transmite sus valores inflados a las casillas anteriores. El desajuste resultante entre las acciones que contiene el registro y las acciones que toma la política aprendida se denomina *cambio de distribución* (en inglés, distribution shift). En línea se corregiría por sí solo: el agente tomaría la acción sobreestimada, recopilaría las transiciones que rebajan su valor y seguiría adelante. Fuera de línea el registro nunca cambia, por lo que el error permanece.

<!--en:ec50538d-->
### El clon y el empalme

<!--en:f6326055-->
El clon está casi calibrado. Su predicción es el retorno medio del propio registro, una estimación insesgada del valor de la política de comportamiento, al que el valor del clon se aproxima estrechamente; la predicción queda por encima del valor del clon en aproximadamente la mitad de los registros y por debajo en el resto. En los registros uniformes esa misma propiedad es su debilidad: reproduce un paseo aleatorio y obtiene $0.01$.

<!--en:afd2fd00-->
La tabla ingenua supera al clon en los 40 registros uniformes y obtiene unos $0.14$, tres cuartas partes del óptimo, a partir de datos cuyo recolector obtuvo $0.008$. El motivo es la actualización por transición. Supongamos que un episodio aleatorio llega a la casilla 10 y luego cae en un agujero, mientras que otro llega a la casilla 10 por una ruta distinta y se desliza hasta la meta (:numref:`fig_rl_stitching`). La actualización valora la casilla 10 según la continuación del segundo episodio y propaga ese valor hacia atrás por la ruta del primero, y compone así un camino que ningún episodio siguió por sí solo. Esta composición se denomina *empalme* (en inglés, stitching), y es lo que permite a Q-learning fuera de línea superar a la política que recopiló sus datos. En los registros estrechos, el clon se convierte en un sólido modelo de referencia: imita a un operador que obtiene $0.087$ y alcanza él mismo unos $0.09$, mientras que la tabla ingenua, engañada por sus elecciones con poco soporte, solo lo supera en 27 de 40 registros.

<!--en:78161965-->
![Empalme en el lago. (a) Dos episodios registrados pasan por la casilla 10 (resaltada). El primero (azul) baja por el borde izquierdo y termina en el agujero 11; el segundo (naranja) recorre la fila superior y continúa hasta la meta. (b) La actualización por transición une la ruta del primer episodio con la continuación del segundo, un camino que ningún episodio registrado siguió.](../img/mdl-rl-stitching.svg)

<!--en:8fa19aaa-->
## Pesimismo

<!--en:4f4d0fa3-->
### Un bandido de dos brazos a mano

<!--en:e25527a6-->
Antes de modificar el algoritmo del lago, analizamos el caso más pequeño. Un registro fuera de línea para un bandido de dos brazos contiene 100 tiradas del brazo 1, que siempre paga $1/2$, y una sola tirada del brazo 2, que paga $1$ con probabilidad $1/4$ y $0$ en caso contrario. Supongamos que esa única tirada pagó $1$, lo cual ocurre una vez de cada cuatro. El brazo con la mejor media empírica es entonces el brazo 2, con $1$ frente a $0.5$, y elegirlo obtiene $0.25$ en promedio.

<!--en:a8864dce-->
Una *cota inferior de confianza* (en inglés, lower confidence bound) resta a cada media empírica $\hat{r}(a)$ un radio que disminuye con el recuento $n(a)$ del brazo. Con recompensas en $[0, 1]$, la desigualdad de Hoeffding da el radio

<!--en:cc4828e8-->
para $K$ brazos y una probabilidad de fallo $q$: con probabilidad de al menos $1 - q$, la media verdadera de cada brazo se encuentra a una distancia máxima $b(a)$ de su media empírica. Con $K = 2$ y $q = 0.1$, $b(1) = \sqrt{\log 40 / 200} \approx 0.136$ y $b(2) = \sqrt{\log 40 / 2} \approx 1.358$. Las cotas inferiores son $0.5 - 0.136 = 0.364$ para el brazo 1 y $1 - 1.358 = -0.358$ para el brazo 2, por lo que la regla elige el brazo 1 :cite:`Rashidinejad.Zhu.Ma.ea.2021`. Al promediar sobre lo que habría podido pagar esa única tirada, el mejor brazo empírico obtiene $\frac34 \cdot 0.5 + \frac14 \cdot 0.25 \approx 0.44$, mientras que la regla de la cota inferior obtiene $0.5$ siempre.

<!--en:878254ba-->
El pesimismo tiene un costo. Si el brazo 2 pagara $0.7$ en promedio y su media empírica fuera $0.7$, la regla seguiría rechazándolo hasta que $0.7 - \sqrt{\log 40 / (2 n_2)}$ superara $0.364$, lo cual ocurre por primera vez con $n_2 = 17$ tiradas. Un algoritmo pesimista renuncia a buenas acciones hasta que los datos las respaldan.

<!--en:e09a48e7-->
### La penalización en una sola línea

<!--en:5e9272b0-->
El algoritmo del lago recibe el mismo tratamiento. Cada elemento de la tabla ingenua promedia $n(s, a)$ valores objetivo ruidosos, de modo que su error de muestreo disminuye como $1/\sqrt{n(s, a)}$. Con $\kappa > 0$, `offline_q` resta $\kappa/\sqrt{n(s, a)}$ en cada actualización y recorta el resultado en cero,

<!--en:11af50cb-->
La actualización es la ingenua; la única diferencia es la penalización, que alcanza sus valores mayores donde el registro es más escaso. Un par que nunca se probó permanece en el mínimo de cero, con o sin penalización. Esta forma es la versión tabular de la iteración de valores pesimista :cite:`Jin.Yang.Wang.2021`. Aquí $\kappa$ es una escala libre en lugar de la constante de la desigualdad de Hoeffding, porque los valores objetivo de un mismo par se calculan mediante bootstrap a partir de los mismos sucesores estimados y no son independientes.

<!--en:c577d488-->
La penalización refleja la bonificación de la regla de la cota superior de confianza de la :numref:`sec_exploration`, que elige el brazo con el mayor valor de $\hat{\mu}(a) + \kappa\sqrt{\log t / n(a)}$. Ambos términos disminuyen como $1/\sqrt{n}$; difieren en el signo porque difieren en la retroalimentación. En línea, una estimación optimista lleva al agente a probar la acción, y la prueba corrige la estimación. Fuera de línea no es posible ninguna prueba, de modo que se resta la misma incertidumbre y una acción solo se elige cuando los datos la respaldan.

<!--en:a78be2ac-->
### Datos estrechos y datos uniformes

<!--en:5c2eeed9-->
Volvemos a ejecutar `offline_q`, la actualización de la :eqref:`eq_offline_pessimistic` con $\kappa = 0.1$, sobre los mismos 80 registros:

<!--en:bb964254-->
En los registros estrechos, el pesimismo cumple lo que prometía el bandido. La predicción baja de $0.25$ a aproximadamente $0.13$ y supera el óptimo en solo 4 registros. La política obtiene más que la tabla ingenua en 29 de 40 registros y menos en 1, con una mediana de unos $0.14$, y supera al clon en 39 de 40.

<!--en:97b68437-->
En los registros uniformes, la misma penalización elimina la sobreestimación, sin ninguna predicción por encima del óptimo, pero reduce el retorno en 28 de 40 registros y lo aumenta en 4. Cuando cada acción se ha probado decenas de veces, hay pocas estimaciones afortunadas de las que protegerse, y una penalización que varía de un par a otro solo altera qué acción bien respaldada parece mejor. La teoría del aprendizaje pesimista fuera de línea indica cuándo esperar cada resultado: la garantía del algoritmo de cota inferior de confianza exige que el registro cubra los pares de la política *óptima*, no todos los pares :cite:`Rashidinejad.Zhu.Ma.ea.2021`. El registro estrecho cubre densamente las elecciones de la política óptima y de forma escasa todo lo demás, que es donde el pesimismo ayuda; un registro uniforme lo cubre todo y la tabla ingenua no necesita protección.

<!--en:7cc44447-->
### Elección de la penalización

<!--en:e7d8e68d-->
¿Qué magnitud debe tener $\kappa$? Un valor mayor vuelve la tabla más cautelosa; probamos $\kappa = 0.3$ en los mismos registros:

<!--en:d4261d1b-->
Con $\kappa = 0.3$, el valor inicial cae a cero en casi todos los registros, y la política pierde frente a la tabla ingenua en 36 de los 40 registros estrechos y en los 40 registros uniformes. La razón es que la penalización se aplica en cada actualización y un valor es una suma descontada a lo largo de un camino. En un camino cuyos pares tienen unas $n$ muestras cada uno, las penalizaciones se acumulan hasta un máximo aproximado de $\kappa / (\sqrt{n}\,(1 - \gamma))$, veinte veces la penalización por paso con $\gamma = 0.95$; los episodios terminan en la meta o en un agujero, por lo que las penalizaciones acumuladas en la práctica a lo largo de un camino son menores. Incluso esa cota se mantiene por debajo de $V^*(s_0) = 0.18$ con $\kappa = 0.3$ en cuanto cada par del camino supera las mil muestras, mientras que los registros de 100 episodios reúnen varios cientos de muestras en la casilla inicial y muchas menos más adelante. Con cinco veces más datos del mismo operador, la penalización por paso se reduce en un factor de $\sqrt{5}$. La mayoría de los pares a lo largo del camino óptimo acumulan entonces unos pocos cientos de muestras, lejos de las mil que exige la cota, y aun así, como muestra el ejercicio :exref:`ex_offline-rl-how-much-pessimism`, $\kappa = 0.3$ apenas perjudica en ese caso: la penalización acumulada en la práctica ya es suficientemente pequeña. La penalización debe ajustarse a la cantidad de datos, por lo que elegir $\kappa$ es un problema de selección de modelos.

<!--en:49991b7b-->
### Calibración y selección de modelos

<!--en:75a22ff4-->
Todas las comparaciones anteriores utilizaron el modelo exacto del lago que conoce quien realiza el experimento, del que no dispone ningún despliegue fuera de línea. Un despliegue solo cuenta con el registro y debe estimar, únicamente a partir de él, qué rendimiento lograría una política candidata para cada valor de $\kappa$ o cada tabla aprendida. Un estimador repondera los episodios registrados mediante la razón de probabilidades de cada acción bajo la política candidata y la política de comportamiento. Su peso es el producto de estas razones a lo largo de un episodio —el producto cuya varianza crece con el horizonte en la :numref:`sec_ppo`—, y para una candidata voraz la mayoría de los episodios reciben peso cero. Otro estimador evalúa la candidata en el MDP empírico de una parte reservada del registro, lo que solo resulta fiable allí donde esa parte cubre las elecciones de la candidata. La calibración se puede comprobar en parte: una tabla que predice más que el mejor retorno descontado de su propio registro resulta sospechosa. En el lago esta comprobación nunca se activa: el mejor episodio de cada registro obtiene alrededor de $0.5$ o más, por encima de todas las predicciones de esta sección. El ejercicio :exref:`ex_offline-rl-what-you-cannot-measure` prueba ambos estimadores en los registros uniformes.

<!--en:c25fbbb0-->
## Más allá de la tabla

<!--en:6d4ab51b-->
### Restricción de la política o de los valores

<!--en:2591873f-->
Con estados y acciones continuos no hay recuentos, pero se mantienen las dos respuestas de esta sección: mantener la política cerca de las acciones que el registro respalda o reducir los valores de las que no respalda. La primera es la función objetivo con regularización KL de la :numref:`sec_regularized`, tomando la política de comportamiento como referencia. En cada estado, la política maximiza

<!--en:3b7c239b-->
y una acción que el registro nunca tomó conlleva una penalización infinita. En la práctica, $\pi_e$ no se conoce y se sustituye por el registro. Por ejemplo, TD3+BC añade a la función objetivo del actor la distancia al cuadrado entre la acción de la política y la registrada :cite:`Fujimoto.Gu.2021`. Salvo una constante, esta distancia al cuadrado es la log-verosimilitud negativa de la acción registrada bajo una distribución gaussiana centrada en la acción de la política, de modo que el término es una estimación muestral de la divergencia en la otra dirección, $D_{\textrm{KL}}(\pi_e \Vert \pi)$. La optimización directa de preferencias (en inglés, direct preference optimization), que cierra la sección siguiente, aprende de un conjunto de datos fijo de preferencias entre pares de respuestas bajo la misma restricción, con una política de referencia en el papel de $\pi_e$.

<!--en:cdaba0ae-->
La segunda respuesta sustituye $\kappa/\sqrt{n}$, que requiere recuentos, por una penalización que solo necesita las salidas de la red. El Q-learning conservador (en inglés, conservative Q-learning, CQL) añade a la pérdida de diferencia temporal un término que reduce los valores de todas las acciones en un estado registrado y aumenta el valor de la acción registrada; con acciones discretas, ese término es $\alpha_{\textrm{c}}\big(\log\sum_{a'} e^{Q(s, a')} - Q(s, a)\big)$ :cite:`Kumar.Zhou.Tucker.ea.2020`. La primera parte es un máximo suavizado sobre las acciones, de modo que su gradiente reduce cada valor en proporción a su peso softmax: las acciones que parecen mejores son las que más se reducen, estén o no respaldadas por el registro, y solo aumenta la acción registrada (:numref:`fig_rl_cql_push_pull`). La :numref:`tab_rl_offline_families` compara ambas familias con lo que hicimos en esta sección mediante recuentos.

<!--en:c1c09b85-->
![La penalización conservadora en un estado registrado, con seis acciones de las cuales el registro contiene $a_3$. (a) La penalización es la diferencia entre el máximo suavizado $\log\sum_{a'} e^{Q(s, a')}$ de los valores (línea discontinua) y el valor de la acción registrada. (b) Un paso de gradiente de tamaño uno sobre la penalización reduce cada valor en su peso softmax, en mayor medida los valores más altos, y suma uno al valor registrado, el único que sube. Los cambios suman cero.](../img/mdl-rl-cql-push-pull.svg)

<!--en:9595701d-->
:Dos familias de métodos fuera de línea y sus equivalentes en el lago.

<!--en:c8f9ef2c-->
| familia | qué restringe | en esta sección | representante |

<!--en:6918034d-->
| restricción de la política | la política se mantiene cerca de las acciones registradas | el clon, en el extremo | TD3+BC |

<!--en:23c2e267-->
| penalización de valores | se reducen los valores de las acciones sin respaldo | $\kappa/\sqrt{n}$ en `offline_q` | CQL |

<!--en:eb2221b0-->
Una regla estricta que solo admitiera acciones registradas dentro del máximo no cambiaría nada en el lago: un par nunca probado ya tiene valor cero, el límite inferior, por lo que nunca gana un máximo. La dificultad allí era el escaso soporte, no la falta de soporte. Las lecturas adicionales de este capítulo (:numref:`sec_deep_rl-further-reading`) comparan los métodos profundos construidos sobre estas dos ideas.

<!--en:b381d1ed-->
### Condicionamiento por el retorno

<!--en:83e46a25-->
Un tercer enfoque evita por completo el máximo. Decision Transformer trata cada trayectoria registrada como una secuencia de retornos restantes (en inglés, returns-to-go), estados y acciones, entrena un modelo autorregresivo para predecir cada acción y, en el momento de la evaluación, lo condiciona a un retorno deseado alto :cite:`Chen.Lu.Rajeswaran.ea.2021`. Una red pequeña que se condiciona al retorno mediante aprendizaje supervisado ordinario recupera gran parte de su rendimiento, de modo que buena parte de la mejora proviene del condicionamiento por el retorno y no de la arquitectura de secuencias :cite:`Emmons.Eysenbach.Kostrikov.ea.2022`. Los métodos condicionados por el retorno obtienen resultados similares a los basados en valores en benchmarks donde el registro contiene buenas trayectorias. Sin embargo, quedan rezagados cuando una buena política debe empalmarse a partir de fragmentos de distintos episodios, y pueden fallar en entornos estocásticos, donde un retorno alto en el registro puede deberse a la suerte :cite:`Paster.McIlraith.Ba.2022,Brandfonbrener.Bietti.Buckman.ea.2022`.

<!--en:894ffea5-->
El caso más pequeño muestra este fallo. En una tarea de un solo paso, la acción A paga $1$ con probabilidad $1/2$ y $0$ en caso contrario, mientras que la acción B siempre paga $0.6$; una política de comportamiento uniformemente aleatoria ha registrado ambas muchas veces. Todos los episodios registrados con retorno $1$ eligieron la acción A, de modo que una política condicionada al retorno más alto del registro siempre elige A y obtiene $0.5$, menos que el $0.6$ de B. La política condicionada por el retorno imita los episodios afortunados, mientras que un algoritmo de Q-learning promedia los resultados de cada acción y elige B.

<!--en:2d03aff7-->
Ya podemos aprender una política a partir de un registro fijo, comparar lo que predice con lo que obtiene y distinguir una estimación bien respaldada de una afortunada. El pesimismo mejora la tabla ingenua cuando el registro es estrecho y conviene omitirlo cuando el registro lo cubre todo. Los recuentos muestran con qué uniformidad cubre el registro los pares, pero no si cubre los de la política óptima, y nada en el registro fija $\kappa$. La respuesta práctica habitual consiste en dejar de trabajar únicamente fuera de línea: aprender del registro, recopilar después unos pocos datos nuevos y aplicar un ajuste fino. Una idea de esta sección llega hasta la :numref:`sec_rl_sequences`: allí, DPO entrena un modelo de lenguaje a partir de un conjunto de datos fijo de preferencias bajo la restricción KL anterior.

<!--en:30ac03ff-->
## Resumen

<!--en:acb0f7d6-->
El aprendizaje por refuerzo fuera de línea aprende una política a partir de un registro fijo, algo que solo pueden aprovechar los objetivos off-policy, como el de Q-learning, y únicamente allí donde el registro cubre los pares que elige la política aprendida. Sin interacción, el máximo en la actualización selecciona las acciones con escaso soporte cuyas estimaciones resultan demasiado altas, y ningún ensayo nuevo las corrige: en el lago resbaladizo, la tabla ingenua predice más que el óptimo en la mayoría de los registros y obtiene mucho menos de lo que predice. El pesimismo resta una penalización por incertidumbre $\kappa/\sqrt{n}$ dentro de la actualización, el reflejo inverso de la bonificación de exploración. Mejora la política cuando el registro es estrecho y reduce el retorno cuando el registro ya cubre todas las acciones, y su escala debe elegirse sin la evaluación exacta en la que se apoyaron estos experimentos. Los métodos profundos fuera de línea restringen la política hacia las acciones registradas o penalizan los valores sin respaldo, mientras que los métodos condicionados por el retorno evitan el máximo a costa de renunciar al empalme y de confiar en episodios afortunados.

<!--en:2294243a-->
## Ejercicios

<!--en:59fd218d-->
1. [code] **Cuánto pesimismo.** Vuelva a ejecutar `offline_q` con
   $\kappa \in \{0, 0.02, 0.05, 0.1, 0.2, 0.3, 1\}$ en los registros
   uniformes y estrechos, y en otros dos tipos de 40 registros cada uno:
   500 episodios del operador con $\epsilon = 0.2$ y 100 episodios de un
   operador con $\epsilon = 0.1$.
    1. Para cada tipo de registro, represente la mediana del valor exacto
       de la política voraz frente a $\kappa$, con el valor del clon como
       una línea horizontal. ¿Dónde ayuda la penalización, dónde es
       inofensiva y dónde perjudica?
    1. ¿Qué hace la política voraz en $\kappa = 1$ y qué tan bien
       calibrada está su predicción? ¿Qué indica este caso sobre la
       calibración como criterio para elegir $\kappa$?
    1. ¿Cómo cambia el mejor $\kappa$ cuando el registro pasa de 100 a
       500 episodios del mismo operador? Relacione su respuesta con la
       cota $\kappa / (\sqrt{n}\,(1 - \gamma))$ sobre la penalización
       acumulada y explique por qué la penalización efectivamente aplicada
       es menor.
    1. ¿Qué información utilizó para encontrar el mejor $\kappa$ de la que
       no dispone un despliegue fuera de línea?
   :exlabel:`ex_offline-rl-how-much-pessimism`

<!--en:ddbfa5ec-->
1. **Condicionamiento en la suerte.** El aprendizaje supervisado
   condicionado por el retorno, la forma tabular más sencilla de Decision
   Transformer, actúa en el estado $s$ para un retorno objetivo $g$ según
   la distribución de acciones del registro entre los episodios que
   alcanzaron $g$, $\pi(a \mid s, g) = P_{\mathcal{D}}(a \mid s, G = g)$
   :cite:`Brandfonbrener.Bietti.Buckman.ea.2022`. Tome la tarea de un solo
   paso del texto, pero haga que la acción A pague $1$ con probabilidad
   $p$.
    1. ¿Para qué valores de $p$ el condicionamiento al retorno más alto
       del registro selecciona la acción óptima?
    1. ¿Qué aprende el Q-learning fuera de línea a partir
       de los mismos datos y por qué no lo engañan los episodios
       afortunados?
    1. [code] En el lago resbaladizo, conserve únicamente los episodios de
       cada registro uniforme que llegaron a la meta, clónelos con
       `clone_policy` y evalúe el resultado de forma exacta. ¿Cómo se
       compara con el clon del registro completo y con la tabla ingenua?
       ¿Cuál de las dos limitaciones del condicionamiento por el retorno
       mencionadas en el texto muestra esta comparación?

<!--en:b4fba1bc-->
1. [code] **Tamaño del conjunto de datos y límite inferior del error.**
   Cada elemento de la tabla ingenua promedia $n(s, a)$ valores objetivo,
   lo que sugiere errores que disminuyen como $1/\sqrt{n}$. Genere cinco
   registros uniformes de $100$, $500$ y $2{,}000$ episodios cada uno.
   Reúna los soportes $n$ y los errores absolutos $e = |\hat{Q} - Q^*|$ de
   los pares activos y calcule la mediana de $e\sqrt{n}$ para $n$ en
   $[1, 10)$, $[10, 30)$, $[30, 100)$ y $[100, \infty)$. ¿Permanece
   constante $e\sqrt{n}$? Si aumenta con $n$, los errores disminuyen más
   lentamente que $1/\sqrt{n}$. Explique el residuo a partir del valor
   objetivo de un par bien muestreado: ¿qué contiene ese valor objetivo
   además de las propias muestras del par y cómo se reduce su error a
   medida que crece el registro?
   :exlabel:`ex_offline-rl-dataset-size`

<!--en:3ef72739-->
1. **Pesimismo en un bandido de dos brazos.** ● Un registro fuera de línea
   para un bandido de dos brazos contiene $n_1$
   tiradas del brazo 1, que siempre paga $1/2$, y $n_2$ tiradas del brazo
   2, que paga $1$ con probabilidad $1/4$ y $0$ en caso contrario. Escriba
   $r(a)$ para la recompensa media del brazo $a$, $\hat{r}(a)$ para su
   media empírica y $a^*$ para el mejor brazo. Los empates se resuelven a
   favor del brazo 1.
    1. El mejor brazo empírico maximiza $\hat{r}(a)$. Calcule la
       probabilidad de que sea el brazo 2 y el déficit esperado
       $r(a^*) - r(\hat{a})$ para $n_2 \in \{1, 5, 20\}$. ¿Cómo depende la
       respuesta de $n_1$?
    1. La regla de cota inferior de confianza del texto selecciona
       $\hat{a} = \operatorname{argmax}_a \hat{r}(a) - b(a)$ con
       $b(a) = \sqrt{\log(2K/q) / (2 n(a))}$. Suponga que cada brazo tiene
       al menos una tirada. Utilice la desigualdad de Hoeffding, tal como
       se enuncia en el ejercicio :exref:`ex_qlearning-ucb-logarithmic-regret`
       de la :numref:`sec_exploration`, junto con una cota de la unión para
       demostrar que $r(a^*) - r(\hat{a}) \leq 2 b(a^*)$ con probabilidad
       al menos $1 - q$.
    1. La regla optimista $\operatorname{argmax}_a \hat{r}(a) + b(a)$
       tiene la forma de la regla de cota superior de confianza. Deduzca
       la cota análoga para ella. ¿De qué recuento depende ahora la cota y
       por qué esta dependencia es inofensiva en línea pero perjudicial
       fuera de línea?
    1. Haga que el brazo 2 pague $1$ con probabilidad $0.7$ en su lugar y
       tome $n_1 = 100$ y $q = 0.1$. Para $n_2 \in \{5, 10, 17, 30\}$,
       calcule la probabilidad exacta de que cada regla (el mejor brazo
       empírico y la cota inferior) seleccione el brazo 2, así como la
       recompensa esperada de cada regla. Compare el resultado con el
       apartado (a), donde el brazo 2 era el peor: ¿contra qué protege el
       pesimismo y cuál es su costo?

<!--en:3768d179-->
1. [code] **Evaluación sin simulador.** ● Todas las comparaciones de esta
   sección evaluaron las políticas aprendidas de forma exacta en el modelo
   verdadero, algo que un despliegue real fuera de línea no
   puede hacer. El muestreo por importancia ordinario estima el valor de
   una política objetivo $\pi$ a partir de $m$ episodios de una política de
   comportamiento $\pi_e$ mediante $\frac{1}{m} \sum_i w_i G_i$, y el
   muestreo por importancia ponderado mediante
   $\sum_i w_i G_i / \sum_i w_i$, donde $G_i$ es el retorno descontado del
   episodio $i$ y $w_i = \prod_t \pi(a_t \mid s_t) / \pi_e(a_t \mid s_t)$
   es el producto a lo largo de sus pasos.
    1. Para la política voraz de la tabla ingenua del primer registro
       uniforme, ¿cuántos de los 500 episodios del registro reciben un peso
       distinto de cero? Explique esa cifra a partir de la longitud de los
       episodios.
    1. Evalúe en su lugar la versión $\epsilon$-voraz de la tabla ingenua
       de cada registro uniforme, con $\epsilon = 0.3$, en el registro con
       el que se entrenó. Calcule ambas estimaciones y el tamaño efectivo
       de la muestra $(\sum_i w_i)^2 / \sum_i w_i^2$ de los pesos, y
       compare las estimaciones con el valor exacto
       `mdp.policy_value(pi)[0]`, que solo puede calcular quien diseña el
       experimento. Para una política objetivo fija, el muestreo por
       importancia ordinario es insesgado. ¿Cómo explica la dispersión de
       los pesos los errores de ambas estimaciones?
    1. ¿Habría podido alguno de los dos estimadores seleccionar $\kappa$ de
       forma fiable en el ejercicio :exref:`ex_offline-rl-how-much-pessimism`?

    *Adaptado de Richard S. Sutton y Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    sección 5.5.*
   :exlabel:`ex_offline-rl-what-you-cannot-measure`

<!--en:ee3f6dde-->
1. **Q-learning conservador en una tabla.** ●● El Q-learning conservador
   :cite:`Kumar.Zhou.Tucker.ea.2020` añade al error cuadrático de Bellman
   un término que reduce los valores bajo una distribución de acciones
   elegida $\mu(a \mid s)$ y los aumenta bajo la distribución empírica de
   acciones del registro $\hat{\pi}_e(a \mid s) = n(s, a) / n(s)$, donde
   $n(s) = \sum_a n(s, a)$. En una tabla, cada iteración elige
   $$
   \begin{aligned}
   \hat{Q}_{k+1} &= \operatorname*{argmin}_Q\; \alpha_{\textrm{c}} \Big( \mathbb{E}_{s \sim \mathcal{D},\, a \sim \mu(\cdot \mid s)}\big[Q(s, a)\big] - \mathbb{E}_{(s, a) \sim \mathcal{D}}\big[Q(s, a)\big] \Big) \\
   &\quad + \frac{1}{2} \mathbb{E}_{(s, a) \sim \mathcal{D}} \Big[ \big( Q(s, a) - \hat{\mathcal{T}} \hat{Q}_k(s, a) \big)^2 \Big],
   \end{aligned}
   $$
   donde $\mathbb{E}_{\mathcal{D}}$ promedia sobre las transiciones del
   registro, $\alpha_{\textrm{c}} > 0$ fija la intensidad de la
   penalización y $\hat{\mathcal{T}} \hat{Q}_k(s, a)$ promedia el objetivo
   de Q-learning $r + \gamma \max_{a'} \hat{Q}_k(s', a')$ sobre las
   transiciones desde $(s, a)$ en el registro. Suponga que
   $\mu(a \mid s) > 0$ solo donde $n(s, a) > 0$; de lo contrario, la
   función objetivo no está acotada inferiormente.
    1. Demuestre que todo par con $n(s, a) > 0$ satisface
       $$\hat{Q}_{k+1}(s, a) = \hat{\mathcal{T}} \hat{Q}_k(s, a) - \alpha_{\textrm{c}} \Big( \frac{\mu(a \mid s)}{\hat{\pi}_e(a \mid s)} - 1 \Big).$$
       ¿Qué pares reduce la penalización y cuáles aumenta?
    1. Sea $\mu = \pi$ para alguna política $\pi$. Demuestre que una
       iteración reduce $\sum_a \pi(a \mid s) \hat{Q}_{k+1}(s, a)$ en
       $\alpha_{\textrm{c}} \big( \sum_a \pi(a \mid s)^2 / \hat{\pi}_e(a \mid s) - 1 \big)$
       respecto al mismo promedio de la actualización, y que esta cantidad
       es no negativa.
    1. Tome como $\mu$ la política voraz de la tabla ingenua del primer
       registro estrecho. Para sus pares activos, represente la
       penalización de CQL del apartado (a) y la penalización
       $\kappa / \sqrt{n(s, a)}$ de `offline_q` frente a $n(s, a)$. ¿A qué
       propiedad de los datos responde cada penalización y qué pares tratan
       de manera distinta?

<!--en:020c9d61-->
[Discusiones](https://d2l.discourse.group/t/36806)

<!--en:00f52c3d-->
Aprendizaje por refuerzo fuera de línea: cambio de distribución y pesimismo<br>**conjuntos de datos fijos · empalme de trayectorias · extrapolación fuera de distribución · cotas inferiores de confianza · CQL y restricciones de política**

<!--en:a480379a-->
::: {.slide title="Aprender cuando no se puede probar ninguna acción nueva"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:2b5ccfa1-->
- **Entornos puramente fuera de línea:** Los historiales clínicos, los sistemas de recomendación y los registros de teleoperación robótica proporcionan un conjunto de datos fijo $\mathcal{D}$ **sin ninguna interacción adicional con el entorno**.

<!--en:8ebf5f4e-->
- **Sesgo de maximización sin control:** En 100 episodios estrechos de FrozenLake ($V^*(s_0) = 0.180$), Q-learning ingenuo fuera de línea predice **$0.25$** mientras obtiene solo **$0.11$**, porque ninguna simulación refuta las acciones afortunadas con poco soporte.

<!--en:7434d8f9-->
::: {.slide title="Tres regímenes de datos: on-policy, off-policy y fuera de línea"}

<!--en:9bcb4542-->
[Compatibilidad entre datos y objetivos]{.kicker}

<!--en:8f4d4475-->
- **On-policy (REINFORCE, A2C, PPO):** Requiere trayectorias de la política actual $\pi_\theta$; los cocientes $\rho_t$ solo extienden un lote durante unas pocas épocas.

<!--en:6c181ba6-->
- **TD on-policy ($\delta_{\textrm{SARSA}} = r + \gamma Q(s', a') - Q(s, a)$):** Como $a' \sim \pi_e(\cdot \mid s')$, SARSA sobre un registro fijo converge a $Q^{\pi_e}$ (evalúa al recolector, no lo mejora).

<!--en:f5c0a2be-->
- **Optimalidad off-policy ($r + \gamma \max_{a'} Q(s', a')$):** No depende de $\pi_e$ y apunta a $Q^*$, siempre que $\mathcal{D}$ cumpla la **condición de cobertura** sobre todos los pares visitados por la política voraz.

<!--en:b35c598f-->
::: {.slide title="Dos registros fijos en FrozenLake resbaladizo"}

<!--en:1d93fbaf-->
[Benchmark experimental]{.kicker}

<!--en:d925f941-->
En el entorno resbaladizo FrozenLake de $4 \times 4$ ($11$ casillas no terminales $\times 4$ acciones $= 44$ pares activos, valor óptimo exacto en el inicio $V^*(s_0) = 0.180$), se generan 40 conjuntos de datos de cada una de dos políticas de comportamiento contrapuestas:

<!--en:b6bba99b-->
- **Compromiso entre cobertura y competencia:**
  - **Registro uniforme (500 episodios aleatorios):** Retorno de comportamiento muy bajo ($0.008$), pero prueba los $44/44$ pares activos con un soporte mediano de $n(s, a) = 42$.
  - **Registro estrecho (100 episodios de un experto $\epsilon$-voraz, $\epsilon = 0.2$):** Buen retorno de comportamiento ($0.087$), pero concentra el $85\%$ de sus acciones en $\pi^*$ y deja el soporte mediano en solo $8$ muestras por par.

<!--en:d0c882ba-->
::: {.slide title="Pasadas de Q-learning tabular sobre un registro fijo"}

<!--en:dfd24976-->
[Q incremental fuera de línea]{.kicker}

<!--en:97670018-->
Se puede ejecutar Q-learning tabular estándar (`offline_q_sweeps`) sobre un registro fijo $\mathcal{D}$ barajando las transiciones registradas durante 200 épocas con tamaño de paso decreciente $\alpha_n = 1/(1 + 0.1 n(s, a))$:

<!--en:5563fa44-->
::: {.slide title="Equivalencia de certeza: resolución del MDP empírico"}

<!--en:634596ab-->
[El punto fijo empírico]{.kicker}

<!--en:8db10f11-->
Como cada pasada vuelve a recorrer exactamente las mismas transiciones registradas, Q-learning incremental converge a la tabla de valores óptimos del **MDP empírico** del registro ($\hat{P}(s' \mid s, a) = n(s, a, s')/n(s, a)$, $\hat{r}(s, a) = \sum r / n(s, a)$):

<!--en:a0b2de32-->
::: {.slide title="Equivalencia de certeza: resolución del MDP empírico (comprobación)"}

<!--en:634596ab-2-->
[El punto fijo empírico]{.kicker}

<!--en:119ffd2d-->
En un registro de 500 episodios (unas 4000 transiciones) de la política uniforme, las pasadas incrementales y la resolución directa coinciden:

<!--en:5c02a558-->
::: {.slide title="Clonación de comportamiento y empalme de trayectorias"}

<!--en:2d32e5c8-->
[Empalme de subtrayectorias]{.kicker}

<!--en:deba1571-->
- **Clonación de comportamiento (`clone_policy`):** Copia las frecuencias empíricas $\hat{\pi}_e(a \mid s) = n(s, a)/n(s)$ sin mejorar la política.

<!--en:5dbdfd65-->
- **Empalme de trayectorias:** Las actualizaciones de Bellman propagan hacia atrás, por el prefijo rápido del episodio 1, la continuación hacia la meta del episodio 2 desde la casilla 10.

<!--en:e7372c1b-->
::: {.slide title="Q-learning ingenuo fuera de línea frente a clonación de comportamiento"}

<!--en:343fa0a9-->
[Comparación empírica]{.kicker}

<!--en:f89024af-->
Comparación entre lo que cada método **predice** en la casilla inicial ($\max_a \hat{Q}(s_0, a)$) y lo que su política **obtiene realmente** ($V^\pi(s_0)$ resuelto de forma exacta en el MDP verdadero) en 40 registros uniformes y 40 estrechos:

<!--en:146425cf-->
- **Empalme de trayectorias en registros uniformes:** La clonación de comportamiento copia un paseo aleatorio y obtiene **$0.01$**, mientras que Q-learning ingenuo empalma buenos segmentos de distintos episodios aleatorios para obtener **$0.14$** (supera al clon en $40/40$ registros).

<!--en:c67f6ffc-->
- **Sobreestimación en registros estrechos:** Q-learning ingenuo predice **$0.25 > V^* = 0.18$** en $39/40$ registros estrechos mientras obtiene solo **$0.11$** (supera por poco el $0.09$ del clon en $27/40$ registros).

<!--en:bd1aa539-->
::: {.slide title="Origen de las predicciones infladas"}

<!--en:ef4e9d12-->
[Elecciones fuera de distribución]{.kicker}

<!--en:25b030e0-->
- Representar el error de estimación $\hat{Q}(s, a) - Q^*(s, a)$ frente al recuento de muestras del par $n(s, a)$ en el primer registro estrecho revela por qué falla Q-learning ingenuo:

<!--en:d23c2d9c-->
- En los pares poco muestreados ($n \le 10$), las transiciones empíricas tienen una varianza enorme y los errores se dispersan de $-0.15$ a **$+0.26$**.

<!--en:5074c256-->
- El operador voraz $\operatorname{argmax}_a \hat{Q}(s, a)$ selecciona sistemáticamente los pares con poco soporte ($n = 2$ o $n = 5$) que tuvieron errores positivos afortunados.

<!--en:0f2fb0e9-->
::: {.slide title="Agrupación de las elecciones voraces en los 40 registros estrechos"}

<!--en:17b075e2-->
[Medición del cambio de distribución]{.kicker}

<!--en:87400ca6-->
Agrupar los pares estado-acción elegidos por la política voraz en los 40 conjuntos de datos estrechos confirma que el operador $\max_a$ actúa como un filtro que selecciona acciones sobreestimadas con poco soporte:

<!--en:2d926f7b-->
**Cambio de distribución fuera de línea:** Un **$23\%$ de las elecciones de la política voraz** descansa en $1$ a $5$ transiciones registradas, con un error mediano al alza de **$+0.22$** (mayor que el propio valor óptimo verdadero $V^*(s_0) = 0.180$). Como el registro es fijo, ninguna simulación en línea refuta estos valores fantasma.

<!--en:32ec57e8-->
::: {.slide title="Pesimismo bajo incertidumbre: un bandido de dos brazos"}

<!--en:95a92155-->
[Cotas inferiores de confianza]{.kicker}

<!--en:709237c1-->
- **Argmax empírico ingenuo:** Engañado por 1 realización aleatoria afortunada del brazo 2 ($\hat{r}(2) = 1.0$, media verdadera $0.25$), con un retorno esperado de $0.4375$.

<!--en:bea038e5-->
- **Cota inferior de confianza (LCB):** Resta un radio de incertidumbre $b(1) = 0.136$ frente a $b(2) = 1.358$, y elige con seguridad el brazo 1, bien respaldado ($+0.364 > -0.358$).

<!--en:bdd5a639-->
::: {.slide title="Iteración de valores pesimista en el lago"}

<!--en:5b80a234-->
[Pesimismo tabular]{.kicker}

<!--en:18af06c9-->
En un MDP, la **iteración de valores pesimista** (Jin, Yang y Wang, 2021) resta una penalización inversamente proporcional a la raíz cuadrada del recuento, $\kappa / \sqrt{n(s, a)}$, en cada actualización de Bellman (con recorte en el mínimo conocido $0$ del entorno):

<!--en:28aef53f-->
- **Imagen especular de la exploración UCB (§{sec_exploration}):** En línea, UCB *suma* $+\kappa \sqrt{\log t / n(s, a)}$ para incitar al agente a visitar pares inciertos y recopilar datos correctivos; fuera de línea, LCB *resta* $-\kappa / \sqrt{n(s, a)}$ para apartar la política de los pares sin soporte, donde nunca llegarán datos nuevos.

<!--en:09bec38a-->
::: {.slide title="Cuándo ayuda el pesimismo y cuándo perjudica"}

<!--en:764d8e2e-->
[Registros estrechos frente a uniformes]{.kicker}

<!--en:810bc883-->
Al ejecutar la iteración de valores pesimista con $\kappa = 0.1$ en los 40 registros estrechos y los 40 uniformes se observa la frontera teórica exacta del pesimismo fuera de línea (Rashidinejad et al., 2021):

<!--en:c55c2199-->
- **En registros estrechos del experto ($\kappa = 0.1$ gana):** Elimina la sobreestimación ($0.25 \to 0.13$), supera al Q-learning ingenuo en **$29/40$ registros** (pierde solo en $1$) y supera a la clonación de comportamiento en **$39/40$ registros**.

<!--en:dd957bca-->
- **En registros aleatorios uniformes ($\kappa = 0.1$ perjudica):** Cuando todos los pares están bien cubiertos ($n \approx 42$), no hay valores atípicos afortunados de bajo soporte que descartar, y las penalizaciones desiguales por recuento distorsionan diferencias de valor válidas (pierde frente a Q ingenuo en $28/40$ registros).

<!--en:ee723c4f-->
::: {.slide title="Exceso de pesimismo y selección de modelos fuera de línea"}

<!--en:34a4af66-->
[Elección de kappa]{.kicker}

<!--en:811385d1-->
¿Qué ocurre si se eleva la penalización a $\kappa = 0.3$ en los registros estrechos de 100 episodios?

<!--en:58ae8850-->
- **Penalización acumulada en el horizonte:** Como $-\kappa/\sqrt{n(s,a)}$ se resta en *cada* paso de actualización, las penalizaciones se acumulan a lo largo de una trayectoria hasta $\sim \frac{\kappa}{\sqrt{n}(1 - \gamma)} = 20 \frac{\kappa}{\sqrt{n}}$, lo que lleva los valores iniciales a $0.00$ con $\kappa = 0.3$.

<!--en:508d448f-->
- **Por qué es difícil ajustar $\kappa$ fuera de línea:** Sin un simulador, la evaluación off-policy mediante pesos de importancia de trayectoria $\prod_t \frac{\pi(a_t \mid s_t)}{\pi_e(a_t \mid s_t)}$ asigna peso $0$ a la mayoría de los episodios bajo una política determinista y dispara la varianza en el resto.

<!--en:f6e78aab-->
::: {.slide title="RL profundo fuera de línea: restricciones de política y penalizaciones de valor"}

<!--en:0c75face-->
[Más allá de los recuentos tabulares]{.kicker}

<!--en:e31b8e4f-->
- **1. Restricciones de política (TD3+BC, IQL, DPO):** Mantener $\pi(\cdot \mid s)$ cerca de la política de comportamiento $\pi_e(\cdot \mid s)$ mediante penalizaciones KL o $L_2$ sobre las acciones.

<!--en:820058ca-->
- **2. Q-learning conservador (CQL; Kumar et al., 2020):** Añade $\alpha_{\textrm{c}}\mathbb{E}_s[\log\sum_{a'} e^{Q_w(s,a')} - Q_w(s, a_{\textrm{log}})]$ para reducir todos los valores de acción (y suprimir los picos fuera de distribución) mientras eleva las acciones registradas en proporción a $\hat{\pi}_e(a \mid s)$.

<!--en:a5736104-->
::: {.slide title="Modelado de secuencias condicionado por el retorno y sus trampas"}

<!--en:7c1baf25-->
[Condicionamiento por retorno]{.kicker}

<!--en:0ff26c1e-->
**Decision Transformer** (Chen et al., 2021) prescinde por completo de las actualizaciones de Bellman y de $\max_{a'}$: entrena un modelo autorregresivo de secuencias sobre $(g_0, s_0, a_0, g_1, s_1, a_1, \dots)$ para predecir $a_t$ dado un retorno restante deseado $g_t$:

<!--en:23915724-->
- **Ventaja (sin tríada mortal):** Pérdida supervisada pura de entropía cruzada o MSE sobre secuencias registradas, sin bootstrap ni divergencia de valores fuera de distribución.

<!--en:1be4844d-->
- **Limitación 1 (empalme débil):** Condicionado a un retorno alto $g$, el modelo imita trayectorias completas que alcanzaron $g$ en lugar de empalmar subtrayectorias de episodios fallidos.

<!--en:b1b9095f-->
- **Limitación 2 (la trampa de la suerte estocástica):** En un bandido de 1 paso donde la **acción A** paga $1$ con probabilidad $0.5$ ($0$ en caso contrario, media $0.5$) y la **acción B** paga $0.6$ de forma determinista:
  - Todos los episodios registrados con retorno $g = 1.0$ eligieron la acción A.
  - Por tanto, condicionar al retorno máximo $g = 1.0$ selecciona la acción A ($0.50$) en lugar de la acción óptima B ($0.60$).

<!--en:fc9fefcc-->
::: {.slide title="Repaso de conceptos: empalme, umbrales de LCB y CQL"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:9e55f275-->
Comprobación de los fundamentos del aprendizaje por refuerzo fuera de línea:

<!--en:b32c4788-->
1. **Calibración frente a retorno:** En los registros aleatorios uniformes de FrozenLake, ¿por qué la clonación de comportamiento está perfectamente calibrada ($\text{pred } 0.01 \approx \text{earned } 0.01$) y, sin embargo, es más de diez veces peor que el Q-learning ingenuo fuera de línea ($\text{earned } 0.14$)?

<!--en:a4167b05-->
2. **Soporte mínimo para LCB:** En el bandido de 2 brazos ($b(a) = \sqrt{\log 40 / (2n(a))}$, LCB del brazo 1 $= 0.364$), si el brazo 2 tiene media empírica $\hat{r}(2) = 0.70$, ¿por qué LCB rechaza el brazo 2 con $n(2) = 10$ tiradas y lo acepta con $n(2) = 17$ tiradas?

<!--en:f22563cb-->
3. **Punto fijo de CQL tabular:** En CQL tabular, un paso fija $\hat{Q}(s, a) = \hat{\mathcal{T}}\hat{Q}(s, a) - \alpha_{\textrm{c}}\big(\frac{\mu(a \mid s)}{\hat{\pi}_e(a \mid s)} - 1\big)$. ¿A qué pares estado-acción se les reduce el valor y a cuáles se les aumenta?

<!--en:557b98b6-->
**Respuestas:**

<!--en:4b6eb8ff-->
1. La clonación de comportamiento estima el retorno medio del recolector aleatorio sin ningún sesgo por $\max_a$; el Q-learning fuera de línea **empalma** un episodio aleatorio que llegó a una casilla intermedia con un episodio *distinto* que alcanzó la meta desde esa casilla.

<!--en:0c6e0ed9-->
2. Con $n(2) = 10$, $0.70 - \sqrt{\log 40 / 20} = 0.70 - 0.430 = \mathbf{0.270 < 0.364}$; con $n(2) = 17$, $0.70 - \sqrt{\log 40 / 34} = 0.70 - 0.329 = \mathbf{0.371 > 0.364}$.

<!--en:b38d171d-->
3. Las acciones que $\mu$ elige *con más frecuencia* que el registro de comportamiento ($\mu(a \mid s) > \hat{\pi}_e(a \mid s)$) **se reducen**, mientras que las acciones frecuentes en el registro ($\mu(a \mid s) < \hat{\pi}_e(a \mid s)$) **se elevan**.

<!--en:6789a403-->
::: {.slide title="Resumen: métodos de aprendizaje por refuerzo fuera de línea"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:1d065aef-->
| Método | Qué optimiza | Capacidad de empalme | Protección contra acciones fuera de distribución | Comportamiento en registros estrechos frente a uniformes |

<!--en:5d1edee0-->
| **Clonación de comportamiento (BC)** | Supervisado $\max_\pi \mathbb{E}_{\mathcal{D}}[\log \pi(a \mid s)]$ | **Ninguna** | Completa (permanece en $\hat{\pi}_e$) | Sólido en registros estrechos del experto ($0.09$), falla en uniformes ($0.01$) |

<!--en:4944aef5-->
| **SARSA fuera de línea** | TD on-policy $r + \gamma Q(s', a'_{\textrm{log}})$ | **Ninguna** | Solo evalúa $Q^{\pi_e}$ | Converge al valor del recolector sin mejora |

<!--en:da9fc920-->
| **Q ingenuo fuera de línea** | Bellman empírico $\max_{a'} \hat{Q}(s', a')$ | **Alta** | **Ninguna** (elige pares afortunados de bajo soporte) | Destaca en uniformes ($0.14$), sobreestima en estrechos ($0.25$ frente a $0.11$) |

<!--en:626dd8a7-->
| **Q pesimista / CQL** | Penaliza la actualización con $-\kappa/\sqrt{n}$ o log-sum-exp | **Alta** | **Fuerte** (suprime pares de bajo soporte) | Gana en registros estrechos ($0.14$, supera a BC en $39/40$); perjudica si se aplica en exceso |

<!--en:8cf430c7-->
| **Condicionamiento por retorno (DT)** | Autorregresivo $\pi(a_t \mid s_{\le t}, g_{\le t})$ | **Limitada** | Evita el operador $\max_{a'}$ | Vulnerable al sesgo estocástico de «trayectoria afortunada» |
